"""Premier rejeu A puis B. L'interface ne charge la suite que sur demande."""

import json
from pathlib import Path

import pandas as pd

from vol25.core import save, sha

from .paths import A, D, R, W, bars, ensure, utc, write
from .reference import PILOT_END


def window(b, t, n=30):
    part = b[(b.time < t) & (b.time >= t - 14400 * n)]
    df = part.groupby(part.time // 14400).agg(
        o=("open", "first"),
        h=("high", "max"),
        l=("low", "min"),
        c=("close", "last"),
        n=("time", "count"),
    )
    return [
        [utc((i + 1) * 14400), *x]
        for i, x in zip(df.index, df.to_numpy().tolist(), strict=True)
        if x[-1] == 240
    ]


def build():
    ensure()
    b = bars(PILOT_END)
    m = pd.read_csv(A / "data/marks.csv")
    scores = pd.read_parquet(A / "pilot/inputs/signals.parquet").set_index("t")
    source = Path(__file__).with_name("reference.py")
    log = []
    for j, (code, direction) in enumerate([("A1", -1), ("B6", 1)]):
        t = int(m.loc[m.id.eq(code), "closed"].iloc[0])
        x = scores.loc[t]
        subsequent = b[(b.time >= t + 60) & (b.time < t + 172800)]
        alternative = "vente indépendante" if j == 0 else "achat additionnel si un panier existe"
        signal = ["vente", "aucun accord", "achat"][int(x.signal) + 1]
        p = x.p_down if j == 0 else x.p_up
        why = f"Signal de marché · {signal}. Cote estimée pour la direction étudiée {p:.6f} contre un minimum strict de 0,33."
        refusal = (x.signal != direction if not j else x.continuation != direction) or p <= 0.33
        log.append({"t": t, "refus": bool(refusal), "p": float(p), "signal": int(x.signal), "id": code})
        visible = {
            "refus": bool(refusal),
            "title": utc(t),
            "before": window(b, t),
            "why": why,
            "choice": alternative,
            "motif": x.motif,
            "source": str(source),
            "line": next(
                i
                for i, s in enumerate(source.read_text().splitlines(), 1)
                if s.startswith("def observations")
            ),
            "hash": sha(source),
            "m60": x.move60,
            "m240": x.move240,
            "scale": x.scale,
            "price": x.price,
        }
        later = {
            "after": window(b, t + 172800, 42),
            "open": float(subsequent.open.iloc[0]),
            "at": utc(subsequent.time.iloc[0]),
            "move": direction * (float(subsequent.close.iloc[-1]) - float(subsequent.open.iloc[0])),
        }
        write(
            W / f"pilot/p{j}.js",
            "show(" + json.dumps(visible, ensure_ascii=False, allow_nan=False) + ")",
        )
        write(
            W / f"pilot/r{j}.js",
            "reveal(" + json.dumps(later, ensure_ascii=False, allow_nan=False) + ")",
        )
    write(W / "pilote.html", Path(__file__).with_suffix(".html").read_text())
    save(
        A / "pilot/vertical.json",
        {
            "points": log,
            "source": sha(source),
            "price_archive": str(R / "bars.parquet"),
            "protocol": sha(D / "GEL.sha256"),
        },
    )


if __name__ == "__main__":
    build()
