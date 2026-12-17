"""Figure 1: pipeline-style overview of the study (data -> LLM labelling -> coverage framework).

Draws every icon with vector shapes, so the PDF stays sharp and needs no image files.
Usage:  python scripts/framework_figure_pipeline.py [output_dir]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

BLUE = "#4F86EC"        # icon fill
BLUE_D = "#2B63C9"      # dark blue (icon detail, strong borders)
BLUE_L = "#8DB3F5"      # light borders
PANEL = "#F7FAFF"       # LLM panel fill
CARD = "#F2F4F7"        # dashed card fill
STICKY = "#FBF6C6"
INK = "#1F2937"
MUTED = "#4B5563"
ACCENT = "#C8442F"      # related / unrelated labels
CHECKS = ["#F2B92D", "#C9DBFB", "#2E8B74"]
FS_T, FS_B, FS_S = 8.6, 7.2, 6.4  # title, body, small


# ---------------------------------------------------------------- primitives
def box(ax, x, y, w, h, *, fc="white", ec=BLUE_L, lw=1.2, ls="-", r=1.2, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def arrow(ax, pts, *, color=INK, lw=0.9):
    """Poly-line through pts with an arrowhead at the last point."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=lw, zorder=5,
            solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.28",
                                color=color, lw=lw, shrinkA=0, shrinkB=0), zorder=6)


def text(ax, x, y, s, *, size=FS_B, weight="normal", color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, zorder=8, **kw)


# ---------------------------------------------------------------- icons
def icon_document(ax, cx, cy, s=8):
    for dx, dy in [(0.9, -0.9), (0, 0)]:
        ax.add_patch(Rectangle((cx - s * 0.36 + dx, cy - s * 0.48 + dy), s * 0.72, s * 0.96,
                               fc="white", ec=BLUE, lw=2.2, zorder=6))
    for i, frac in enumerate([0.75, 0.55, 0.75, 0.62, 0.7]):
        y = cy + s * 0.30 - i * s * 0.16
        ax.plot([cx - s * 0.24, cx - s * 0.24 + s * 0.48 * frac], [y, y], color=BLUE, lw=2.0,
                zorder=7, solid_capstyle="butt")


def icon_gear(ax, cx, cy, s=10):
    ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s, fc=BLUE, ec="none", zorder=6))
    for a in np.arange(0, 360, 45):
        t = np.deg2rad(a)
        ax.add_patch(Rectangle((cx + np.cos(t) * s * 0.17 - s * 0.055, cy + np.sin(t) * s * 0.17 - s * 0.055),
                               s * 0.11, s * 0.11, angle=0, fc="white", ec="none", zorder=7,
                               transform=mpl.transforms.Affine2D().rotate_deg_around(
                                   cx + np.cos(t) * s * 0.17, cy + np.sin(t) * s * 0.17, a) + ax.transData))
    ax.add_patch(Circle((cx, cy), s * 0.17, fc="white", ec="none", zorder=7))
    ax.add_patch(Circle((cx, cy), s * 0.07, fc=BLUE, ec="none", zorder=8))
    for th1, th2 in [(20, 160), (200, 340)]:
        ax.add_patch(Arc((cx, cy), s * 0.66, s * 0.66, theta1=th1, theta2=th2, color="white",
                         lw=1.6, zorder=7))
    for ang in (160, 340):
        t = np.deg2rad(ang)
        px, py = cx + np.cos(t) * s * 0.33, cy + np.sin(t) * s * 0.33
        d = np.array([np.cos(t - np.pi / 2), np.sin(t - np.pi / 2)]) * s * 0.07
        ax.add_patch(Polygon([[px - d[0] * 0 - np.cos(t) * s * 0.06, py - np.sin(t) * s * 0.06],
                              [px + np.cos(t) * s * 0.06, py + np.sin(t) * s * 0.06],
                              [px + d[0] * 1.3, py + d[1] * 1.3]], closed=True, fc="white",
                             ec="none", zorder=7))


def icon_database(ax, cx, cy, s=9):
    w, h = s * 0.8, s
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc="white", ec="none", zorder=6))
    ax.plot([cx - w / 2] * 2, [cy - h / 2, cy + h / 2], color=BLUE, lw=2.2, zorder=7)
    ax.plot([cx + w / 2] * 2, [cy - h / 2, cy + h / 2], color=BLUE, lw=2.2, zorder=7)
    ax.add_patch(Ellipse((cx, cy + h / 2), w, h * 0.22, fc="white", ec=BLUE, lw=2.2, zorder=8))
    for k, yy in enumerate([cy + h / 6, cy - h / 6, cy - h / 2]):
        ax.add_patch(Arc((cx, yy), w, h * 0.22, theta1=180, theta2=360, color=BLUE, lw=2.2, zorder=7))
        y_mark = yy + h / 6 - h * 0.02
        for dx in (-0.25, -0.12):
            ax.plot([cx + dx * w, cx + (dx + 0.08) * w], [y_mark] * 2, color=BLUE, lw=2.0, zorder=7)


def icon_chat(ax, cx, cy, s=9):
    ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s, fc=BLUE_D, ec="none", zorder=6))
    box(ax, cx - s * 0.36, cy - s * 0.02, s * 0.62, s * 0.34, fc=BLUE_D, ec="white", lw=1.3, r=s * 0.1, z=7)
    ax.add_patch(Circle((cx - s * 0.22, cy + s * 0.18), s * 0.06, fc="none", ec="white", lw=1.2, zorder=8))
    for yy, ln in [(cy + s * 0.22, 0.26), (cy + s * 0.11, 0.2)]:
        ax.plot([cx - s * 0.08, cx - s * 0.08 + s * ln], [yy] * 2, color="white", lw=1.3, zorder=8)
    box(ax, cx - s * 0.14, cy - s * 0.38, s * 0.48, s * 0.28, fc=BLUE_D, ec="white", lw=1.3, r=s * 0.1, z=7)
    ax.add_patch(Circle((cx + s * 0.18, cy - s * 0.2), s * 0.06, fc="none", ec="white", lw=1.2, zorder=8))
    ax.plot([cx - s * 0.06, cx + s * 0.08], [cy - s * 0.24] * 2, color="white", lw=1.3, zorder=8)


def icon_magnifier(ax, cx, cy, s=9, label="Stage 1"):
    box(ax, cx - s / 2, cy - s / 2, s, s, fc="white", ec=BLUE_D, lw=2.0, r=s * 0.08, z=6)
    text(ax, cx, cy + s * 0.34, label, size=FS_S, weight="bold", color=INK)
    ax.add_patch(Circle((cx - s * 0.06, cy - s * 0.04), s * 0.2, fc="white", ec=BLUE_D, lw=2.0, zorder=7))
    ax.plot([cx + s * 0.08, cx + s * 0.28], [cy - s * 0.18, cy - s * 0.38], color=BLUE_D, lw=2.6,
            zorder=7, solid_capstyle="round")


def icon_prompts(ax, cx, cy, s=8):
    w, h = s, s * 0.8
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc="#EEF0FB", ec="none", zorder=6))
    ax.add_patch(Rectangle((cx - w / 2, cy + h / 2 - h * 0.18), w, h * 0.18, fc="#9C8ADB", ec="none", zorder=7))
    ax.add_patch(Rectangle((cx - w * 0.3, cy - h * 0.36), w * 0.6, h * 0.48, fc="white", ec="none", zorder=7))
    ax.add_patch(Polygon([[cx - w * 0.3, cy + h * 0.12], [cx - w * 0.3, cy + h * 0.02],
                          [cx - w * 0.05, cy + h * 0.02], [cx - w * 0.0, cy + h * 0.07],
                          [cx - w * 0.05, cy + h * 0.12]], closed=True, fc="#F0A030", ec="none", zorder=8))


def icon_terminal(ax, cx, cy, s=2.6, fc=BLUE):
    ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s, fc=fc, ec=BLUE_D, lw=0.6, zorder=7))
    text(ax, cx - s * 0.05, cy, ">_", size=4.6, weight="bold", color="white")


def icon_check(ax, cx, cy, color, s=2.4):
    ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s, fc=color, ec="none", zorder=7))
    ax.add_patch(Circle((cx, cy), s * 0.32, fc="none", ec="white", lw=0.9, zorder=8))
    ax.plot([cx - s * 0.14, cx - s * 0.03, cx + s * 0.16], [cy, cy - s * 0.11, cy + s * 0.12],
            color="white", lw=0.9, zorder=8)


def icon_matrix(ax, cx, cy, s=7, rows=5, cols=6):
    rng = np.random.default_rng(3)
    cw, ch = s / cols, s * 0.8 / rows
    for i in range(rows):
        for j in range(cols):
            on = rng.random() < (0.55 if j == 1 else 0.18)
            ax.add_patch(Rectangle((cx - s / 2 + j * cw, cy + s * 0.4 - (i + 1) * ch), cw, ch,
                                   fc=BLUE if on else "white", ec=BLUE_D, lw=0.5, zorder=7))


def icon_rq(ax, cx, cy, kind, s=5.5):
    ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s, fc="white", ec=BLUE_L, lw=0.8, zorder=6))
    b = cy - s * 0.34
    if kind == "bars":
        for k, hgt in enumerate([0.62, 0.22, 0.4, 0.1]):
            ax.add_patch(Rectangle((cx - s * 0.33 + k * s * 0.18, b), s * 0.12, s * hgt, fc=BLUE, zorder=7))
    elif kind == "balance":
        for k, hgt in enumerate([0.4, 0.36, 0.42, 0.38]):
            ax.add_patch(Rectangle((cx - s * 0.33 + k * s * 0.18, b), s * 0.12, s * hgt, fc="#2E8B74", zorder=7))
        ax.plot([cx - s * 0.38, cx + s * 0.38], [b + s * 0.44] * 2, color=INK, lw=0.6, ls=(0, (2, 1.5)), zorder=8)
    elif kind == "curve":
        x = np.linspace(0, 1, 30)
        ax.plot(cx - s * 0.36 + x * s * 0.72, b + (1 - (1 - x) ** 2.5) * s * 0.62, color=BLUE_D, lw=1.4, zorder=7)
        ax.plot(cx - s * 0.36 + x * s * 0.72, b + (1 - (1 - x * 0.8) ** 1.8) * s * 0.5, color="#D9773A",
                lw=1.1, ls=(0, (2, 1.2)), zorder=7)
    elif kind == "interval":
        for k, (m, e) in enumerate([(0.42, 0.08), (0.3, 0.12), (0.18, 0.1)]):
            xx = cx - s * 0.22 + k * s * 0.22
            ax.plot([xx, xx], [b + s * (m - e), b + s * (m + e)], color=INK, lw=0.9, zorder=7)
            ax.add_patch(Circle((xx, b + s * m), s * 0.06, fc=BLUE_D, ec="none", zorder=8))


# ---------------------------------------------------------------- figure
def draw(out_dir: Path) -> None:
    fig = plt.figure(figsize=(7.2, 6.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(-6, 90)
    ax.set_aspect("equal")
    ax.axis("off")

    # --- left column: data pipeline
    xc = 22
    icon_document(ax, xc, 83.5, s=8.5)
    text(ax, xc, 76.5, "Data collection", size=FS_T, weight="bold")
    text(ax, xc, 74.0, "Reddit API, 2013–2025", size=FS_B, color=MUTED)
    text(ax, xc, 71.7, "15,543 posts · 8,639 users", size=FS_B, color=MUTED)
    arrow(ax, [(xc, 70.2), (xc, 66.6)])

    icon_gear(ax, xc, 61.3, s=10)
    text(ax, xc, 54.4, "Preprocessing", size=FS_T, weight="bold")
    arrow(ax, [(xc, 52.8), (xc, 47.6)])

    # sticky note
    ax.add_patch(Rectangle((1.6, 47.7), 13.0, 17.2, fc="#E3DEB0", ec="none", zorder=2,
                           transform=mpl.transforms.Affine2D().translate(0.35, -0.45) + ax.transData))
    ax.add_patch(Rectangle((1.6, 47.7), 13.0, 17.2, fc=STICKY, ec="none", zorder=3))
    for i, ln in enumerate(["Remove posts:", "≤ 2 words, empty,", "duplicate, bots", "", "Keep users with", "> 6 posts"]):
        text(ax, 8.1, 62.6 - i * 2.35, ln, size=FS_S, weight="bold" if i in (0, 4) else "normal")
    arrow(ax, [(14.6, 61.3), (xc - 5.2, 61.3)])

    icon_database(ax, xc, 41.3, s=10)
    text(ax, xc, 33.9, "Analysis set", size=FS_T, weight="bold")
    text(ax, xc, 31.5, "3,274 posts · 295 users", size=FS_B, color=MUTED)

    # --- OGD-Q questionnaire
    box(ax, 58, 73.2, 41, 16.0, fc=CARD, ec=BLUE_L, lw=1.4, ls=(0, (5, 3)), r=1.6)
    text(ax, 60.2, 86.6, "OGD-Q questionnaire", size=FS_T + 0.6, ha="left", weight="bold")
    items = ["Spends more money to get the desired high (tolerance)",
             "Tried to cut down or stop without success",
             "Often thinks about online gambling (preoccupation)"]
    for k, (it, col) in enumerate(zip(items, CHECKS)):
        y = 83.0 - k * 3.2
        icon_check(ax, 61.6, y, col)
        text(ax, 63.6, y, it, size=FS_S, ha="left")
    text(ax, 97.6, 74.6, "11 items · 9 DSM-5 criteria", size=FS_S, ha="right", weight="bold")

    # --- LLM panel
    box(ax, 33, 64.6, 26.5, 5.6, fc=BLUE_L, ec="none", r=0.9, z=2)
    text(ax, 34.6, 67.4, "LLM · Mistral-7B-Instruct-v0.2", size=FS_B + 0.3, weight="bold", ha="left")
    box(ax, 33, 22.0, 64.0, 43.2, fc=PANEL, ec=BLUE_L, lw=1.4, r=1.2, z=1)
    arrow(ax, [(xc + 4.6, 41.3), (30.5, 41.3), (30.5, 56.5), (36.9, 56.5)])

    # stage 1
    icon_chat(ax, 41.5, 56.5, s=9)
    text(ax, 41.5, 49.8, "Post", size=FS_B)
    arrow(ax, [(46.3, 56.5), (52.4, 56.5)])
    icon_magnifier(ax, 57.2, 56.5, s=9)
    text(ax, 57.2, 49.8, "Personal-experience", size=FS_B)
    text(ax, 57.2, 47.6, "detection", size=FS_B)
    ax.plot([61.9, 74.0, 74.0], [56.5, 56.5, 52.2], color=INK, lw=0.9, zorder=5)
    text(ax, 75.0, 55.0, "if yes", size=FS_T, weight="bold", ha="left")
    text(ax, 75.0, 52.6, "1,972 posts · 285 users", size=FS_S, ha="left", color=MUTED)
    arrow(ax, [(74.0, 52.2), (74.0, 45.9)])

    # stage 2
    box(ax, 35, 24.0, 60.0, 21.9, fc="white", ec=INK, lw=1.4, r=0.8, z=2)
    text(ax, 37.0, 43.4, "Stage 2 · OGD-Q item-level labelling", size=FS_T + 0.4, weight="bold", ha="left")
    icon_prompts(ax, 44.0, 33.6, s=8)
    text(ax, 44.0, 27.6, "11 item prompts", size=FS_B)
    arrow(ax, [(48.3, 33.6), (63.2, 33.6)])
    text(ax, 55.7, 35.2, "post × item", size=FS_B, weight="bold")

    box(ax, 63.4, 25.6, 30.0, 15.6, fc="white", ec=BLUE_D, lw=1.4, r=1.0, z=3)
    text(ax, 65.4, 38.8, "Prompt configurations", size=FS_T, weight="bold", ha="left")
    for k, (name, fc) in enumerate([("Zero-shot", BLUE), ("3-shot", BLUE_L), ("6-shot (primary)", BLUE_D)]):
        y = 35.4 - k * 3.2
        icon_terminal(ax, 67.0, y, fc=fc)
        text(ax, 69.4, y, name, size=FS_B, ha="left")
    text(ax, 92.6, 27.9, "related / unrelated", size=FS_S, ha="right", color=ACCENT)
    text(ax, 92.6, 26.5, "per post and item", size=FS_S, ha="right", color=ACCENT)

    # questionnaire feeds the prompts
    ax.plot([99.0, 99.6, 99.6], [81.2, 81.2, 33.4], color=INK, lw=0.9, zorder=5)
    arrow(ax, [(99.6, 33.4), (93.4, 33.4)])

    # --- outputs of stage 2
    ax.plot([78.4, 78.4], [25.6, 22.0], color=INK, lw=0.9, zorder=5)
    ax.plot([16.0, 78.4], [19.6, 19.6], color=INK, lw=0.9, zorder=5)
    ax.plot([78.4, 78.4], [22.0, 19.6], color=INK, lw=0.9, zorder=5)
    arrow(ax, [(16.0, 19.6), (16.0, 18.1)])
    arrow(ax, [(66.0, 19.6), (66.0, 18.1)])

    box(ax, 2, 10.2, 28.0, 7.9, fc=CARD, ec=BLUE_L, lw=1.4, ls=(0, (5, 3)), r=1.2)
    text(ax, 16.0, 15.8, "Validation against human labels", size=FS_T, weight="bold")
    text(ax, 16.0, 13.4, "210 posts × 11 items", size=FS_B, color=MUTED)
    text(ax, 16.0, 11.4, "F1 (related), Cohen's κ, McNemar", size=FS_B, color=MUTED)

    box(ax, 35, 10.2, 62.0, 7.9, fc=CARD, ec=BLUE_L, lw=1.4, ls=(0, (5, 3)), r=1.2)
    icon_matrix(ax, 41.0, 14.0, s=6.2)
    text(ax, 47.0, 15.6, "Coverage matrix", size=FS_T, weight="bold", ha="left")
    text(ax, 47.0, 12.6, r"$A \in \{0,1\}^{1972 \times 11}$ per configuration;  $a_{ij}=1$ if post $i$ can answer item $j$",
         size=FS_B, ha="left", color=MUTED)

    # --- four analyses (RQ1-RQ4)
    cards = [("RQ1", "Coverage", r"$C_j,\ R_i,\ C_G,\ C_u$", "bars"),
             ("RQ2", "Balance", r"entropy $H(Q),\ m^{H}$", "balance"),
             ("RQ3", "Growth", r"$F^{\rm ind},\ F^{\rm comb},\ F^{\rm emp}$", "curve"),
             ("RQ4", "Uncertainty", r"$B=2{,}000$ resamples", "interval")]
    ax.plot([66.0, 66.0], [10.2, 8.7], color=INK, lw=0.9, zorder=5)
    w, gap, x0 = 22.75, 2.0, 2.0
    centers = [x0 + w / 2 + k * (w + gap) for k in range(4)]
    ax.plot([centers[0], centers[-1]], [8.7, 8.7], color=INK, lw=0.9, zorder=5)
    for (tag, title, sub, kind), cx in zip(cards, centers):
        arrow(ax, [(cx, 8.7), (cx, 7.3)])
        x = cx - w / 2
        box(ax, x, 0.3, w, 7.0, fc="white", ec=BLUE_D, lw=1.2, r=1.0)
        icon_rq(ax, x + 3.9, 3.8, kind, s=5.0)
        text(ax, x + 7.3, 5.4, f"{tag} · {title}", size=FS_B, weight="bold", ha="left")
        text(ax, x + 7.3, 2.6, sub, size=FS_B, ha="left", color=MUTED)

    # --- verification layer
    box(ax, 2, -5.4, 95.0, 4.4, fc=BLUE_D, ec="none", r=0.8)
    text(ax, 49.5, -3.2,
         "Verification:  property-based tests  ·  data contract  ·  "
         "run manifest  ·  independent re-implementation  ·  CI and Docker",
         size=FS_B, color="white", weight="bold")

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig0_framework_pipeline.{ext}", dpi=400 if ext == "png" else None)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/figures"))