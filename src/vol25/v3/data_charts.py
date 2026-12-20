"""Planche descriptive révélée, à garder séparée du rejeu sans futur."""

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from vol25.core import atomic

from .data_marks import H4, A, h4_window, iso


def render():
    bars = h4_window()
    rules = pd.read_csv(A / "rulers.csv")
    marks = pd.read_csv(A / "marks.csv")
    mpl.rcParams["svg.hashsalt"] = "v3-vol25"
    fig = Figure(figsize=(14, 12), facecolor="#faf8f3")
    fig.text(0.067, 0.956, "Les quatre mouvements en H4", size=23, color="#162d3c", weight="bold")
    fig.text(
        0.067,
        0.927,
        "Lecture rétrospective  /  UTC supposé pour l’écran  /  chaque bougie débute à l’heure indiquée",
        size=12,
    )
    fig.text(
        0.067,
        0.902,
        "Les tirets indiquent les niveaux de la règle. Les bandes grises signalent les H4 incomplètes. Aucun prix d’exécution.",
        size=11,
        color="#495f6a",
    )
    axes = fig.subplots(4, 1)
    fig.subplots_adjust(top=0.846, bottom=0.05, left=0.095, right=0.95, hspace=0.78)
    for ax, (case, ref) in zip(axes, rules.groupby("cas"), strict=True):
        row = ref.iloc[-1]
        start = row.from_t
        end = row.to_t
        b = bars.loc[start:end]
        ax.set_facecolor("#faf8f3")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(color="#dfe3e3")
        ax.tick_params(axis="both", labelsize=9, length=0, pad=7)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
        ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:.0f}"))
        for t, r in b.iterrows():
            x = (t - start) // H4
            if not np.isfinite(r.open):
                ax.axvspan(x - 0.45, x + 0.45, color="#afbac1")
                continue
            color = "#07836f" if r.close >= r.open else "#ae3f23"
            ax.vlines(x, r.low, r.high, color=color, lw=1)
            ax.add_patch(
                Rectangle(
                    (x - 0.32, min(r.open, r.close)), 0.64, abs(r.close - r.open), color=color, lw=0.5
                )
            )
        for y in (row.cursor_start, row.cursor_end):
            ax.axhline(y, color="#475d96", ls="--", lw=1)
        ticks = np.unique(np.linspace(0, len(b) - 1, 6, dtype=int))
        labels = [iso(t)[5:16].replace("T", " · ") for t in b.index[ticks]]
        ax.set_xticks(ticks, labels)
        ax.set_xlim(-0.75, len(b) - 0.25)
        ax.margins(y=0.15)
        for mark in marks.loc[marks.pointed.between(start, end)].itertuples():
            x = (mark.pointed - start) // H4
            ax.annotate(
                mark.id,
                (x, mark.high),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                bbox={"facecolor": "#faf8f3", "edgecolor": "none", "pad": 0.35},
                weight="bold",
            )
        counts = " ou ".join(ref.intervals.astype(str))
        ax.set_title(
            f"{case}     {counts} intervalles mesurés  ·  dernière bougie affichée en repère",
            loc="left",
            fontsize=12,
            color="#162d3c",
            weight="bold",
            pad=12,
        )
        ax.set_title(
            f"Règle   {row.cursor_start:.2f}   →   {row.cursor_end:.2f}",
            loc="right",
            fontsize=11,
            color="#475d96",
            pad=12,
        )
    atomic(A / "movements.svg", lambda p: fig.savefig(p, format="svg", metadata={"Date": None}))
