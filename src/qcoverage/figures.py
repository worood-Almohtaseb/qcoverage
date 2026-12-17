"""Journal figures in Nature/Science style.

Conventions
  * Arial (Helvetica / Liberation Sans as fallbacks), 7-8 pt at final size.
  * Open axes (no top/right frame), outward ticks, no grid; no titles inside figures
    (the caption carries the message); panels labelled a, b, c in bold.
  * Each prompt configuration keeps one colour in every figure:
    zero-shot blue, 3-shot orange, 6-shot teal (checked for colour-blind safety).
  * Heatmaps use one sequential hue (light = low, dark = high) with values printed
    in every cell, so no information depends on colour alone.
  * Sizes match journal columns: double column 7.0 in, single column 3.5 in.
  * Vector PDF for submission plus 600-dpi PNG.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

DOUBLE, SINGLE = 7.0, 3.5
CONFIG = {                                   # colour, marker, legend label
    "zero_shot": ("#4C72B0", "o", "Zero-shot"),
    "three_shot": ("#D9773A", "s", "3-shot"),
    "six_shot": ("#2A9D8F", "^", "6-shot"),
}
INK, MUTED = "#222222", "#8C8C8C"
# single-hue sequential ramp (white -> deep blue) for both heatmaps
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#F4F8FC", "#BDD3EA", "#6A9BCB", "#2F5E96", "#173A63"])

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
    "font.size": 7.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": False, "legend.frameon": False,
    "lines.linewidth": 1.3, "lines.markersize": 4,
    "savefig.dpi": 600, "figure.dpi": 150,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def _cfg(conf: str):
    return CONFIG.get(conf, (INK, "o", conf))


def _panel(ax, letter: str, x: float = -0.12) -> None:
    ax.text(x, 1.04, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom", ha="left", color=INK)


def _save(fig, out: Path, name: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    for p in paths:
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return paths


def _cell_text_color(value: float, vmax: float) -> str:
    return "white" if value > 0.55 * vmax else INK


# ---- Figure 1: items covered per post and per user ---------------------------------
def items_per_post_and_user(matrices: dict[str, pd.DataFrame], users: pd.Series, out: Path):
    confs = list(matrices)
    m = next(iter(matrices.values())).shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.3), constrained_layout=True)
    width = 0.8 / len(confs)
    for i, c in enumerate(confs):
        A = matrices[c]
        col, _, lab = _cfg(c)
        per_post = np.bincount(A.sum(axis=1), minlength=m + 1)[: m + 1] / len(A)
        per_user_counts = A.groupby(users.reindex(A.index).values).max().sum(axis=1)
        per_user = np.bincount(per_user_counts, minlength=m + 1)[: m + 1] / len(per_user_counts)
        x = np.arange(m + 1) + (i - (len(confs) - 1) / 2) * width
        for ax, vals in zip(axes, [per_post, per_user]):
            ax.bar(x, 100 * vals, width=width, color=col, edgecolor="white", linewidth=0.5,
                   label=lab)
    for ax, xl, letter in zip(axes, ["Items covered by a post", "Items covered by a user"], "ab"):
        ax.set_xticks(range(m + 1))
        ax.set_xlim(-0.6, m + 0.6)
        ax.set_xlabel(xl)
        ax.set_ylabel("Share (%)")
        ax.set_ylim(bottom=0)
        _panel(ax, letter)
    axes[0].legend(loc="upper right", handlelength=1.2)
    return _save(fig, out, "fig1_items_per_post_user")


# ---- Figure 2: heatmap of item coverage with 95% CIs --------------------------------
def item_coverage_ci(items_df: pd.DataFrame, out: Path):
    confs = list(dict.fromkeys(items_df["config"]))
    items = list(dict.fromkeys(items_df["item"]))
    val = items_df.pivot(index="config", columns="item", values="coverage").loc[confs, items] * 100
    lo = items_df.pivot(index="config", columns="item", values="ci_low").loc[confs, items] * 100
    hi = items_df.pivot(index="config", columns="item", values="ci_high").loc[confs, items] * 100
    vmax = float(np.ceil(val.to_numpy().max() / 10) * 10)

    fig, ax = plt.subplots(figsize=(DOUBLE, 1.85), constrained_layout=True)
    mesh = ax.pcolormesh(val.to_numpy(), cmap=SEQ, vmin=0, vmax=vmax,
                         edgecolors="white", linewidth=1.5)
    for r in range(len(confs)):
        for c in range(len(items)):
            v = float(val.iat[r, c])
            tc = _cell_text_color(v, vmax)
            ax.text(c + 0.5, r + 0.42, f"{v:.1f}", ha="center", va="center",
                    fontsize=7.5, fontweight="bold", color=tc)
            ax.text(c + 0.5, r + 0.74, f"{lo.iat[r, c]:.1f}–{hi.iat[r, c]:.1f}",
                    ha="center", va="center", fontsize=5.6, color=tc)
    ax.set_xticks(np.arange(len(items)) + 0.5, items)
    ax.set_yticks(np.arange(len(confs)) + 0.5, [_cfg(c)[2] for c in confs])
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Questionnaire item")
    cb = fig.colorbar(mesh, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Item coverage (%)", fontsize=7)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6.5, width=0.5, length=2)
    return _save(fig, out, "fig2_item_coverage_ci")


# ---- Figure 3: three cumulative coverage models, one panel per configuration --------
def cumulative_models(models_by_conf: dict[str, dict], out: Path):
    confs = list(models_by_conf)
    fig, axes = plt.subplots(1, len(confs), figsize=(DOUBLE, 2.6), sharey=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    top = max(float(r["curves"][["F_ind", "F_comb", "F_emp"]].to_numpy().max())
              for r in models_by_conf.values())
    for ax, c, letter in zip(axes, confs, "abcdef"):
        r = models_by_conf[c]
        cur = r["curves"]
        col, _, lab = _cfg(c)
        ax.plot(cur["k"], cur["F_ind"], color=MUTED, ls="--", marker="s", ms=3.2,
                label="Independent (with replacement)")
        ax.plot(cur["k"], cur["F_comb"], color=INK, ls="-", marker="o", ms=3.4,
                label="Exact combinatorial")
        ax.plot(cur["k"], cur["F_emp"], color=col, ls="-", marker="^", ms=4,
                label="Observed (chronological)")
        ax.set_xticks(cur["k"])
        ax.set_xlabel("Posts analysed per user, $k$")
        ax.set_ylim(0, top * 1.12)
        ax.text(0.03, 0.97, lab, transform=ax.transAxes, va="top", fontsize=8,
                fontweight="bold", color=col)
        ax.text(0.03, 0.87, f"n = {r['cohort_size']} users", transform=ax.transAxes,
                va="top", fontsize=7, color=MUTED)
        _panel(ax, letter, x=-0.16)
    axes[0].set_ylabel("Expected questionnaire coverage")
    # one shared legend; the observed line takes each panel's colour, so show it in black
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=MUTED, ls="--", marker="s", ms=3.2,
                      label="Independent model (with replacement)"),
               Line2D([], [], color=INK, ls="-", marker="o", ms=3.4,
                      label="Exact combinatorial model"),
               Line2D([], [], color=INK, ls="-", marker="^", ms=4, mfc="white",
                      label="Observed, chronological order (panel colour)")]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=7,
               handlelength=2.4, columnspacing=1.8)
    return _save(fig, out, "fig3_cumulative_models")


# ---- Figure 4: heatmap of per-item cumulative coverage (exact model) ----------------
def per_item_curves(per_item: pd.DataFrame, out: Path, conf: str):
    items = [c for c in per_item.columns if c != "k"]
    tab = per_item[per_item["k"] > 0].set_index("k")[items].T        # items x k
    vmax = 1.0
    fig, ax = plt.subplots(figsize=(SINGLE, 3.3), constrained_layout=True)
    mesh = ax.pcolormesh(tab.to_numpy(), cmap=SEQ, vmin=0, vmax=vmax,
                         edgecolors="white", linewidth=1.2)
    for r in range(tab.shape[0]):
        for c in range(tab.shape[1]):
            v = float(tab.iat[r, c])
            ax.text(c + 0.5, r + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=6.8,
                    color=_cell_text_color(v, vmax))
    ax.set_xticks(np.arange(tab.shape[1]) + 0.5, tab.columns.astype(int))
    ax.set_yticks(np.arange(tab.shape[0]) + 0.5, tab.index)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Posts analysed per user, $k$")
    ax.set_ylabel("Questionnaire item")
    cb = fig.colorbar(mesh, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("Probability item is covered", fontsize=7)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6.5, width=0.5, length=2)
    return _save(fig, out, f"fig4_per_item_curves_{conf}")
