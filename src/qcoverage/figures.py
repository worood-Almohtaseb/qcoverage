"""All manuscript figures. Static images for print: one light theme, 300 dpi PNG + PDF.

Colours follow a validated colour-blind-safe categorical order (blue, orange, aqua),
always assigned to the same configuration or model, never by rank.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LABELS = {"zero_shot": "Zero-shot", "three_shot": "3-shot", "six_shot": "6-shot"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300,
})


def _save(fig, out: Path, name: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    for p in paths:
        fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return paths


def _color(conf: str, confs: list[str]) -> str:
    return SERIES[confs.index(conf) % len(SERIES)]


def items_per_post_and_user(matrices: dict[str, pd.DataFrame], users: pd.Series, out: Path):
    confs = list(matrices)
    m = next(iter(matrices.values())).shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    bins = np.arange(m + 2) - 0.5
    width = 0.8 / len(confs)
    for i, c in enumerate(confs):
        A = matrices[c]
        per_post = np.bincount(A.sum(axis=1), minlength=m + 1)[: m + 1] / len(A)
        per_user = (A.groupby(users.reindex(A.index).values).max().sum(axis=1))
        per_user = np.bincount(per_user, minlength=m + 1)[: m + 1] / len(per_user)
        x = np.arange(m + 1) + (i - (len(confs) - 1) / 2) * width
        axes[0].bar(x, per_post, width=width * 0.92, color=_color(c, confs), label=LABELS.get(c, c))
        axes[1].bar(x, per_user, width=width * 0.92, color=_color(c, confs), label=LABELS.get(c, c))
    for ax, t in zip(axes, ["Items covered per post", "Items covered per user"]):
        ax.set_xlim(bins[0], bins[-1])
        ax.set_xticks(range(m + 1))
        ax.set_xlabel(t)
        ax.set_ylabel("Share")
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper right")
    return _save(fig, out, "fig_items_per_post_user")


def item_coverage_ci(items_df: pd.DataFrame, out: Path):
    confs = list(dict.fromkeys(items_df["config"]))
    items = list(dict.fromkeys(items_df["item"]))
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    width = 0.8 / len(confs)
    for i, c in enumerate(confs):
        d = items_df[items_df["config"] == c].set_index("item").loc[items]
        x = np.arange(len(items)) + (i - (len(confs) - 1) / 2) * width
        ax.errorbar(x, 100 * d["coverage"],
                    yerr=[100 * (d["coverage"] - d["ci_low"]), 100 * (d["ci_high"] - d["coverage"])],
                    fmt="o", ms=4.5, lw=1.2, capsize=2, color=_color(c, confs),
                    label=LABELS.get(c, c))
    ax.set_xticks(range(len(items)), items)
    ax.set_ylabel("Item coverage (%)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=len(confs), loc="upper right", fontsize=8)
    ax.set_ylim(top=max(ax.get_ylim()[1], 100 * float(items_df["ci_high"].max()) * 1.08))
    ax.set_title("Item-level coverage with 95% user-level bootstrap CIs", fontsize=9,
                 color=INK, loc="left")
    return _save(fig, out, "fig_item_coverage_ci")


def cumulative_models(curves: pd.DataFrame, cohort_size: int, out: Path, tag: str):
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    spec = [("F_ind", "With replacement (independent)", SERIES[0], "s"),
            ("F_comb", "Without replacement (exact)", SERIES[1], "o"),
            ("F_emp", "Chronological (observed)", SERIES[2], "^")]
    for col, lab, colr, mk in spec:
        ax.plot(curves["k"], curves[col], lw=2, marker=mk, ms=5, color=colr, label=lab)
    ax.set_xlabel("Posts analysed per user, k")
    ax.set_ylabel("Expected questionnaire coverage")
    ax.set_xticks(curves["k"])
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right", fontsize=7.5)
    ax.set_title(f"Cohort: {cohort_size} users with n_u >= {int(curves['k'].max())}",
                 fontsize=8, color=INK2, loc="left")
    return _save(fig, out, f"fig_cumulative_models_{tag}")


def per_item_curves(per_item: pd.DataFrame, out: Path, tag: str):
    items = [c for c in per_item.columns if c != "k"]
    last = per_item.iloc[-1][items].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for it in items:
        ax.plot(per_item["k"], per_item[it], lw=1.4, color="#9c9c9c", zorder=1)
    # highlight the most and least covered items; the rest stay grey context
    for it, colr in [(last.index[0], SERIES[0]), (last.index[-1], SERIES[1])]:
        ax.plot(per_item["k"], per_item[it], lw=2.2, color=colr, zorder=2)
    # end labels, nudged apart so they never overlap
    ends = per_item.iloc[-1][items].sort_values()
    gap = 0.035 * max(float(per_item[items].to_numpy().max()), 1e-9)
    ypos, prev = {}, -np.inf
    for it, v in ends.items():
        ypos[it] = max(float(v), prev + gap)
        prev = ypos[it]
    x_end = per_item["k"].iloc[-1]
    for it in items:
        ax.annotate(it, (x_end, per_item[it].iloc[-1]), xytext=(x_end + 0.12, ypos[it]),
                    textcoords="data", va="center", fontsize=7, color=INK2,
                    arrowprops={"arrowstyle": "-", "color": GRID, "lw": 0.6})
    ax.set_xlim(right=x_end + 0.5)
    ax.set_xlabel("Posts analysed per user, k")
    ax.set_ylabel("P(item covered), exact model")
    ax.set_xticks(per_item["k"])
    ax.set_ylim(bottom=0)
    ax.set_title("Per-item cumulative coverage (highlighted: most and least covered)",
                 fontsize=8, color=INK2, loc="left")
    return _save(fig, out, f"fig_per_item_curves_{tag}")
