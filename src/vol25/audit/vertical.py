"""Premier cas local, avant les calculs d'attribution."""

import html
import inspect
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from vol25.core import save, sha
from vol25.v2 import portfolio_engine as pe
from vol25.v2 import scoring
from vol25.v2.prospective import frozen

from .common import WEB, A, R, load


def utc(t):
    return datetime.fromtimestamp(int(t), UTC).strftime("%d/%m/%Y %H:%M")


def build():
    assert (A / "checks/vertical.json").exists()
    path = R / "portfolio/2024/42/trades.parquet"
    row = pd.read_parquet(path).iloc[0]
    assert row["name"] == "consensus"
    base = R / "scores/2024/42"
    dec = pd.read_parquet(base / "decisions.parquet")
    i = int(row.decision)
    d = dec.iloc[i]
    assert (
        d.signal == row.side == -1
        and d.decision_time == row.decision_time
        and not dec.signal.iloc[:i].any()
    )
    assert row.fill_time - d.decision_time == 60
    bars = pd.read_parquet(
        R / "bars.parquet",
        filters=[("time", ">=", int(d.decision_time) - 60), ("time", "<", int(row.exit_time))],
    )
    assert bars.time.iat[2] == row.fill_time and bars.open.iat[2] == row.entry_price
    assert (bars.high.to_numpy()[2:-1] < row.entry_price + 8000).all() and bars.high.iat[
        -1
    ] >= row.entry_price + 8000
    assert row.exit_price == row.entry_price + 8000 and row.gross == -8000 and row.net == -8100
    with np.load(R / "splits/2024.npz") as f:
        j = np.searchsorted(f["infer"], d.i)
    raw = {}
    for name in scoring.MEMBERS:
        file = next(R.glob(f"*/2024/42/{name}.npy"))
        raw[name] = np.load(file, mmap_mode="r")[j : j + 1]
    ss, act = frozen(raw, load(base / "calibration.json"), load(base / "thresholds.json"))
    np.testing.assert_allclose(ss[0], [d.down, d.up], rtol=0, atol=1e-13)
    assert act[0] == d.signal

    def plot(to):
        edges = np.load(R / "native/H4_edges.npy")[1:]
        prices = np.load(R / "native/H4_ohlc.npy")[edges <= to][-48:]
        low = np.nanmin(prices)
        high = np.nanmax(prices)

        def y(v):
            return 18 + 224 * (high - v) / (high - low)

        parts = ['<svg viewBox="0 0 800 270" aria-label="H4 clôturées">']
        for k, (o, h, l, c) in enumerate(prices):
            if not np.isfinite(o):
                continue
            color = "#68e3c2" if c >= o else "#ff9684"
            parts.append(
                f'<path stroke="{color}" d="M{16 + k * 15} {y(h)}V{y(l)}"/><rect fill="{color}" x="{11 + k * 15}" y="{min(y(o), y(c))}" width="10" height="{max(1, abs(y(c) - y(o)))}"/>'
            )
        parts.append(
            f'<g fill="white" font-size="12"><text x="727" y="20">{high:.2f}</text><text x="727" y="242">{low:.2f}</text></g></svg>'
        )
        return "".join(parts)

    def code(fn):
        src, line = inspect.getsourcelines(fn)
        return (
            f"<h3>{fn.__module__} · {fn.__name__} · L{line}</h3><pre>"
            + html.escape("".join(src))
            + "</pre>"
        )

    body = f"""<!doctype html><html lang=fr><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Volatility 25 · Cas 2024-42-0</title>
    <style>body{{margin:4vh auto;width:min(94%,900px);background:#f4f7f6;color:#143b40;font:16px/1.55 system-ui}}svg,pre{{display:block;background:#102b36;border-radius:12px;color:white;overflow:auto}}pre,button{{padding:14px}}button{{background:#126554;border:0;border-radius:8px;color:#fff;cursor:pointer}}h1{{line-height:1.1}}a{{color:#156456}}[hidden]{{display:none!important}}</style>
    <a href="index.html">← Atelier</a> · Trace initiale · 2024-42-0 · UTC
    <h1>Pourquoi vendre à {utc(d.decision_time)} ?</h1>
    <p>48 créneaux H4 clôturés. Les trous sont laissés vides.</p><div id="before">{plot(d.decision_time)}</div>
    <p>La minute vient de clôturer à {bars.close.iat[0]:.2f}. Corps signé {bars.close.iat[0] - bars.open.iat[0]:+.2f}, mèche haute {bars.high.iat[0] - max(bars.open.iat[0], bars.close.iat[0]):.2f}, mèche basse {min(bars.open.iat[0], bars.close.iat[0]) - bars.low.iat[0]:.2f}.</p>
    <p id="reason">Moyenne de dix scores ajustés. Baisse {ss[0, 0]:.9f} &gt; {d.threshold_down:.9f}. Hausse {ss[0, 1]:.9f} ≤ {d.threshold_up:.9f}. Position libre. Signal de vente, une minute de latence.</p>
    <button onclick="document.getElementById('after').hidden=false">Révéler l’exécution</button>
    <div id="after" hidden>{plot(row.exit_time)}<p>Entrée {utc(row.fill_time)} à {row.entry_price:.2f}. Excursion favorable {row.mfe:.2f}. Invalidation {utc(row.exit_time)} à {row.exit_price:.2f}. Brut −8 000. Coût unique 100. Net −8 100 unités de prix provisoires.</p></div>
    <details><summary>Voir les fonctions exécutées et les preuves</summary>{code(scoring.decide)}{code(pe.ledger)}{code(pe.net_cents)}<p>{path} · ligne 0 · SHA-256 {sha(path)}</p><p>{base}/decisions.parquet · ligne {i} · index M1 {int(d.i)}</p></details></html>"""
    (WEB / "verticale.html").write_text(body)
    save(
        A / "checks/trace.json",
        {
            "id": "2024-42-0",
            "archive": str(path),
            "row": 0,
            "decision": int(d.i),
            "scores": ss[0].tolist(),
            "net": row.net,
            "time": row.decision_time,
            "html": sha(WEB / "verticale.html"),
        },
    )


if __name__ == "__main__":
    build()
