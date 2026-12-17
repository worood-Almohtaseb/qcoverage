"""Figure 4 (alternative): cumulative coverage models, with the two gaps shown directly.

Panel a: the three curves for the primary configuration (6-shot), with the two gaps shaded:
         observed - exact  = chronological advantage
         exact - independent = underestimate of the independent model
Panel b: both gaps for all three configurations, relative to the exact model (zero line).

Reads the task-3 tables written by `make all` and writes PDF + PNG.
Usage (from the project folder, in the qcoverage environment):
    python scripts/fig4_cumulative_gaps.py [tables_dir] [figures_dir]
Defaults: outputs/tables and outputs/figures.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from qcoverage import figures  # noqa: F401  (applies the journal style: Arial, font sizes)

TABLES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/Users/dr.worood/Desktop/qcoverage/outputs/tables")
FIGURES = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/Users/dr.worood/Desktop/qcoverage/outputs/figures")

# Same colour-blind-safe palette as the other figures
COLOURS = {"zero_shot": "#4C72B0", "three_shot": "#D9773A", "six_shot": "#2A9D8F"}
NAMES = {"zero_shot": "Zero-shot", "three_shot": "3-shot", "six_shot": "6-shot"}
PRIMARY = "six_shot"
GREY, BLACK = "#8a8a8a", "#222222"


def load_curves() -> dict[str, pd.DataFrame]:
    curves = {}
    for conf in COLOURS:
        path = TABLES / f"task3_curves_{conf}.csv"
        if not path.exists():
            sys.exit(f"Missing {path}. Run `make all` first.")
        curves[conf] = pd.read_csv(path)
    return curves


def panel_curves(ax, d: pd.DataFrame) -> None:
    k = d["k"]
    colour = COLOURS[PRIMARY]
    ax.fill_between(k, d["F_ind"], d["F_comb"], color=GREY, alpha=0.25, lw=0)
    ax.fill_between(k, d["F_comb"], d["F_emp"], color=colour, alpha=0.22, lw=0)
    ax.plot(k, d["F_ind"], "--s", color=GREY, ms=3.5, lw=1.4, label="Independent model")
    ax.plot(k, d["F_comb"], "-o", color=BLACK, ms=3.5, lw=1.6, label="Exact model (random order)")
    ax.plot(k, d["F_emp"], "-^", color=colour, ms=4, lw=1.6, label="Observed (chronological order)")

    # Label the two shaded gaps where they are widest
    y1 = (d.loc[d.k == 1, "F_comb"].item() + d.loc[d.k == 1, "F_emp"].item()) / 2
    ax.annotate("chronological\nadvantage", xy=(1, y1), xytext=(1.55, 0.11), fontsize=6.8,
                color=colour, arrowprops={"arrowstyle": "-", "color": colour, "lw": 0.7})
    k_last = d["k"].max()
    y5 = (d.loc[d.k == k_last, "F_ind"].item() + d.loc[d.k == k_last, "F_comb"].item()) / 2
    ax.annotate("independent model\nunderestimates", xy=(k_last - 0.5, y5 + 0.003), xytext=(3.35, 0.372),
                fontsize=6.8, color="#6a6a6a", arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.7})

    n_users = int(d["cohort_size"].iloc[0])
    ax.text(0.02, 0.97, f"{NAMES[PRIMARY]}, n = {n_users} users", transform=ax.transAxes,
            va="top", fontsize=7, color="#444444")
    ax.set(xlabel="Posts analysed per user, $k$", ylabel="Expected questionnaire coverage",
           xlim=(-0.15, k_last + 0.15), ylim=(0, 0.4))
    ax.legend(loc="lower right", frameon=False, fontsize=6.6, handlelength=2.4)


def panel_gaps(ax, curves: dict[str, pd.DataFrame]) -> None:
    ax.axhline(0, color=BLACK, lw=1)
    for conf, d in curves.items():
        ax.plot(d["k"], d["F_emp"] - d["F_comb"], "-^", color=COLOURS[conf], ms=3.6, lw=1.5)
        ax.plot(d["k"], d["F_ind"] - d["F_comb"], "--s", color=COLOURS[conf], ms=3.2, lw=1.3)
    k_last = max(d["k"].max() for d in curves.values())
    ax.text(2.6, 0.0015, "exact model", fontsize=6.6, va="bottom", ha="center", color=BLACK)
    ax.text(0.25, 0.038, "observed \u2212 exact\n(chronological advantage)", fontsize=6.6,
            color="#444444", va="center")
    ax.text(1.55, -0.033, "independent \u2212 exact\n(underestimate)", fontsize=6.6,
            color="#444444", va="center")
    ax.set(xlabel="Posts analysed per user, $k$", ylabel="Difference from the exact model",
           xlim=(-0.15, k_last + 0.15), ylim=(-0.045, 0.048))
    handles = [Line2D([], [], color=COLOURS[c], lw=1.6, label=NAMES[c]) for c in COLOURS]
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=6.6, ncol=3,
              bbox_to_anchor=(0, -0.02))


def main() -> None:
    curves = load_curves()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9),
                               gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.32})
    panel_curves(a, curves[PRIMARY])
    panel_gaps(b, curves)
    for ax, letter in [(a, "a"), (b, "b")]:
        ax.text(-0.13, 1.04, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
        ax.spines[["top", "right"]].set_visible(False)

    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "fig3_cumulative_models_gaps"
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"Saved {out}.pdf and .png")


if __name__ == "__main__":
    main()