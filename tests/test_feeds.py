import json
from itertools import islice
from time import perf_counter_ns

import pytest

from vol25.feeds import SYMBOL, Cursor, MinuteDecisions, Quote, deriv_quotes, mt5_quotes


class Socket:
    def __init__(self, frames):
        self.frames = iter(
            [
                {"active_symbols": [{"underlying_symbol": "v25s", "underlying_symbol_name": SYMBOL}]},
                *frames,
            ]
        )
        self.requests = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def recv(self, timeout):
        data = next(self.frames)
        if data is None:
            raise OSError("disconnect")
        return json.dumps(data)

    def send(self, msg):
        self.requests.append(json.loads(msg))


def test_default_offline():
    for factory in (deriv_quotes, mt5_quotes):
        with pytest.raises(PermissionError):
            next(factory())


def test_deriv_resubscribe():
    def tick(sec):
        return {"msg_type": "tick", "tick": {"epoch": sec, "quote": 100.0}}

    one = Socket([tick(1), None])
    two = Socket(
        [
            {"msg_type": "history", "history": {"times": [1, 2, 3], "prices": [100.0, 102.0, 102.0]}},
            tick(4),
        ]
    )
    sockets = iter([one, two])
    cursor = Cursor(clock=lambda: 4.0)
    live = deriv_quotes(
        enabled=True, connect=lambda *a, **kw: next(sockets), cursor=cursor, wait=lambda _: None
    )
    result = list(islice(live, 4))
    assert [q.epoch_ms for q in result] == [1000, 2000, 3000, 4000]
    assert [q.recovered for q in result] == [False, True, True, False]
    assert cursor.duplicates == 1 and two.requests[1]["start"] == 1


def test_mt5_resubscribe():
    class Client:
        COPY_TICKS_ALL = 0
        sessions = 0
        stops = 0

        def initialize(self):
            self.sessions += 1
            return self.sessions > 1

        def shutdown(self):
            self.stops += 1

        def symbol_info(self, symbol):
            return object() if symbol == SYMBOL else None

        def copy_ticks_range(self, symbol, start, end, flags):
            assert start.tzname() == "UTC" and end.tzname() == "UTC"
            return [
                {"time_msc": 9000, "bid": 101, "ask": 102},
                {"time_msc": 10000, "bid": 100, "ask": 101},
            ]

    client = Client()
    stream = mt5_quotes(
        enabled=True, client=client, cursor=Cursor(clock=lambda: 10.0), wait=lambda _: None
    )
    result = list(islice(stream, 2))
    stream.close()
    assert client.sessions == client.stops == 2
    assert result[-1].price == 100 and result[-1].ask == 101


def test_no_stale_partial_or_future():
    engine = MinuteDecisions(lambda df: df.M1_close.iloc[0])

    def push(sec, live=True):
        return engine.append(Quote(sec * 1000, 100.0 + sec, perf_counter_ns(), "mock", live))

    for sec in range(5, 61):
        assert push(sec) is None
    assert engine.missing_minutes == 1
    for sec in range(61, 120):
        assert push(sec) is None
    assert push(120)["decision"] == 219.0
    for sec in range(121, 180):
        push(sec)
    assert push(180, False) is None
    assert engine.latency()["count"] == 1
    assert engine.latency()["p50_ms"] > 0
    with pytest.raises(ValueError):
        engine.append(Quote(181000, 100, perf_counter_ns(), "another", True))


def test_ask_and_clock():
    cursor = Cursor(clock=lambda: 4.0)
    for t, ask in [(1000, float("nan")), (1500, 90.0), (float("inf"), 101.0), (-1, 120.0)]:
        with pytest.raises(ValueError):
            cursor.ingest(t, 100.0, perf_counter_ns(), "mt5_bid", ask=ask)
    assert cursor.last_ms is None
