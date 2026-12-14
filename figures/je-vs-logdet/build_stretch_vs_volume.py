"""Stretch vs volume: three 2-D Jacobians. Energy E = ||J||_F^2 = sum sigma_i^2 sees every deformation;
log-det L = sum log sigma_i (the likelihood's Jacobian term) cannot tell no deformation from stretch-and-contract.
    python figures/je-vs-logdet/build_stretch_vs_volume.py [--axes] -> figures/stretch_vs_volume.pdf (+ png here)
--axes (variant): arrows along the
singular directions labelled sigma_1, sigma_2, and their values above JE -> stretch_vs_volume_axes.png here (the paper PDF is untouched)."""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import paper_fonts as pf
pf.setup()
AXES = "--plain" not in sys.argv   #the singular-axes + table layout for the paper; --plain = the earlier version
CASES = [("no deformation", (1, 1)), ("stretch / contract", (2, .5)), ("expansion", (2, 2))]
IO = "--io" in sys.argv   #an Input (noise) panel and an arrow, with Input / Output headers   # one line each
INK, GREEN, FILL, GREY = "#24292f", "#57606a", "#eaeef2", "#8c959f"
AXIS = "#6e7781"
SAME, SAME_FILL = "#a40e26", "#ffe2e0"
ROW_Y = (-2.85, -3.7, -4.55)   # table rows (data units, identical in every panel)
ROW_NAMES = (r"$\sigma_1,\ \sigma_2$", r"$\mathrm{JE}$", r"$\log|\det J|$")
t = np.linspace(0, 2 * np.pi, 400)
if IO:
    fig, all_axes = plt.subplots(1, 4, figsize=(pf.COLUMN_IN, 1.4), gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
    src, axes = all_axes[0], all_axes[1:]
    src.fill(np.cos(t), np.sin(t), color=FILL, zorder=1); src.plot(np.cos(t), np.sin(t), color=GREEN, lw=1.4, zorder=2)
    for (dx, dy), lab in (((1, 0), r"$\sigma_1$"), ((0, 1), r"$\sigma_2$")):
        src.annotate("", xy=(dx, dy), xytext=(0, 0), zorder=4, arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.12", color=AXIS, lw=.6, shrinkA=0, shrinkB=0))
        if dy == 0: src.text(dx + .18, 0, lab, fontsize=pf.size("annotation"), color=AXIS, ha="left", va="center", zorder=5)
        else: src.text(.14, dy - .12, lab, fontsize=pf.size("annotation"), color=AXIS, ha="left", va="top", zorder=5)
    src.set_title("noise", fontsize=pf.size("annotation"), fontweight="normal", pad=3, linespacing=1.0)
    src.set_xlim(-2.3, 2.85); src.set_ylim(-2.15, 2.3); src.set_aspect("equal"); src.axis("off")
else:
    fig, axes = plt.subplots(1, 3, figsize=(pf.COLUMN_IN, 1.75 if AXES else 1.45))
for ax, (name, (a, b)) in zip(axes, CASES):
    ax.fill(a * np.cos(t), b * np.sin(t), color=FILL, zorder=1)
    ax.plot(a * np.cos(t), b * np.sin(t), color=GREEN, lw=1.4, zorder=2)
    if (a, b) != (1, 1):
        ax.plot(np.cos(t), np.sin(t), color=GREY, lw=.9, ls=(0, (2, 2)), zorder=3)
    JE, LD = (a * a + b * b) / 2, np.log(a * b)   # JE = ||J||_F^2 / d with d = 2, as in the paper; log|det J| spelled out
    ld = "0" if abs(LD) < 1e-9 else f"{LD:.2f}"
    if AXES:   # singular directions: thin semi-axes from the centre, small heads; labels just past the tip, off every outline
        for (dx, dy), lab in (((a, 0), r"$\sigma_1$"), ((0, b), r"$\sigma_2$")):
            ax.annotate("", xy=(dx, dy), xytext=(0, 0), zorder=4,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.12", color=AXIS, lw=.6, shrinkA=0, shrinkB=0))
            if dy == 0: ax.text(dx + .18, 0, lab, fontsize=pf.size("annotation"), color=AXIS, ha="left", va="center", zorder=5)
            elif b >= 1: ax.text(.14, dy - .12, lab, fontsize=pf.size("annotation"), color=AXIS, ha="left", va="top", zorder=5)   # inside, beside the tip: clear of the title
            else: ax.text(0, dy + .14, lab, fontsize=pf.size("annotation"), color=AXIS, ha="center", va="bottom", zorder=5,
                          bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none") if b < 1 else None)
    ax.set_title(name.replace(" / ", " /\n").replace("no deformation", "no\ndeformation") if IO else name, fontsize=pf.size("annotation"), fontweight="normal", pad=3, linespacing=1.0)
    if AXES and not IO:   #: a small table, one value per row under each shape; row names once, at the left
        for k, (val, hl) in enumerate(((f"{a:g}, {b:g}", False), (f"{JE:g}", False), (ld, abs(LD) < 1e-9))):
            ax.text(0, ROW_Y[k], f"${val}$", ha="center", va="center", fontsize=pf.size("annotation"), color=SAME if hl else INK,
                    bbox=dict(boxstyle="round,pad=0.2", fc=SAME_FILL, ec="none") if hl else None)
    elif not IO:
        ax.text(0, -2.55, f"$\\mathrm{{JE}}={JE:g}$\n$\\log|\\det J|={ld}$", ha="center", va="top", fontsize=pf.size("annotation"), color=INK, linespacing=1.15)
    ax.set_xlim(-2.3, 2.85); ax.set_ylim(-2.15 if IO else -5.05 if AXES else -4.0, 2.3 if IO else 2.5 if AXES else 2.3); ax.set_aspect("equal"); ax.axis("off")
if IO:
    fig.subplots_adjust(left=.0, right=.95, top=.71, bottom=.0, wspace=.0)
    from matplotlib.patches import FancyArrowPatch
    p0, p1 = src.get_position(), axes[0].get_position(); ymid = (p0.y0 + p0.y1) / 2 - 0.02 * (p0.y1 - p0.y0)
    fig.add_artist(FancyArrowPatch((p0.x0 + 0.86 * p0.width, ymid), (p1.x0 + 0.2 * p1.width, ymid), transform=fig.transFigure, arrowstyle="-|>,head_length=4,head_width=2.5", color=INK, lw=1.2))
    head = dict(fontsize=pf.size("annotation") + 1, fontweight="bold", ha="center", va="bottom", color=INK)
    fig.text(np.mean([src.get_position().x0, src.get_position().x1]), .9, "Input", **head)
    fig.text(np.mean([axes[0].get_position().x0, axes[-1].get_position().x1]), .9, "Output", **head)
    pf.save(fig, HERE.parent / "stretch_vs_volume_io.pdf"); fig.savefig(HERE / "stretch_vs_volume_io.png", dpi=300, facecolor="white"); sys.exit(0)
fig.subplots_adjust(left=.15 if AXES else .01, right=.99, top=.88, bottom=.04, wspace=.0)
if AXES:
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(fig.transFigure, axes[0].transData)
    from matplotlib.lines import Line2D   # booktabs-style rules: top, mid (inputs | outputs), bottom
    gap = (ROW_Y[0] - ROW_Y[1]) / 2
    for y, lw in ((ROW_Y[0] + gap, .8), (ROW_Y[0] - gap, .4), (ROW_Y[1] - gap, .4), (ROW_Y[-1] - gap, .8)):   # + a rule between JE and log-det
        fig.add_artist(Line2D([.02, .99], [y, y], transform=tr, color=INK, lw=lw))
    for y, name in zip(ROW_Y, ROW_NAMES):
        fig.text(.15, y, name, transform=tr, ha="right", va="center", fontsize=pf.size("annotation"), color=AXIS)
    pf.save(fig, HERE.parent / "stretch_vs_volume.pdf")
    fig.savefig(HERE / "stretch_vs_volume.png", dpi=300, facecolor="white")
else:
    pf.save(fig, HERE.parent / "stretch_vs_volume.pdf")
    fig.savefig(HERE / "stretch_vs_volume.png", dpi=300, facecolor="white")
