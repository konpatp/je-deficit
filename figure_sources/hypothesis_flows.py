"""Figure 1 (the intro's hypothesis figure, one column wide): the two flows side by side, each half the width. Left, "Push-forward flow" (blue): the stretch the exact map
needs; right, "A smooth network" (green): the stretch the model provides. Each flow carries its d bracket at the input and a JE / JE_theta bracket at the output, as in the
lever grid, and a label under it that states which JE it shows ("Large JE demanded by the task", "Small JE supplied by the model"), in the flow's colour.


Drawing follows figure_sources/mapping_smoothness_bias.py split_figure (the paper's Figure 2 density: modes at +-1.8, width 0.5, bridge 0.16) and
lever_grid.py; schematic, not a measured network.

    python make_figures.py lipschitz-paradox      # the paper asset figures/hypothesis_flows.{pdf,png,svg} + two reveal steps
    python figure_sources/hypothesis_flows.py [--output DIR]     # the draft: hypothesis_flows_draft.{pdf,png}
"""
import argparse
import sys
from math import erf, sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matplotlib import font_manager

_erf = np.vectorize(erf)
ndtr = lambda x: 0.5 * (1 + _erf(np.asarray(x) / sqrt(2)))
npdf = lambda x, m=0.0, s=1.0: np.exp(-0.5 * ((np.asarray(x) - m) / s) ** 2) / (s * sqrt(2 * np.pi))


def blur(y, sigma):
    k = np.arange(-int(4 * sigma), int(4 * sigma) + 1); k = np.exp(-0.5 * (k / sigma) ** 2); pad = len(k) // 2
    return np.convolve(np.pad(y, pad, mode="edge"), k / k.sum(), mode="valid")


INK, MUTED, FILL = "#15171b", "#858a92", "#e9ebe7"
ACCENT, PLAIN = "#2f5bd3", "#17946a"
BLUE_L, GREEN_L = "#b9c8ee", "#b5dccb"
HERE = Path(__file__).resolve().parent
# Use the bundled copies of the original paper fonts on every rendering machine.
for _font_path in (HERE / "fonts").glob("*.otf"):
    font_manager.fontManager.addfont(str(_font_path))
sys.path.insert(0, str(HERE.parent / "tools")); import paper_fonts as pf
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                     "axes.unicode_minus": False})
pf.setup()
A, S, WB = 1.8, 0.5, 0.16                       # the paper's Figure 2 data density
ZS = np.linspace(-3.4, 3.4, 6801); XG = np.linspace(-4.0, 4.0, 20001)
pdf = lambda x: (1 - WB) / 2 * (npdf(x, -A, S) + npdf(x, A, S)) + WB * npdf(x, 0, 1.0)
cdf = lambda x: (1 - WB) / 2 * (ndtr((np.asarray(x) + A) / S) + ndtr((np.asarray(x) - A) / S)) + WB * ndtr(x)
EXACT = np.interp(ndtr(ZS), cdf(XG), XG)        # exact transport map z -> x
SMOOTH = blur(EXACT, 0.5 / (ZS[1] - ZS[0]))     # the smooth network: the blurred map


def flow(ax, model):
    """One flow panel; returns the y (data) of the bracket's two ends. model=False: the exact map (blue, 'data'); True: the smooth network (green, 'generation')."""
    m = SMOOTH if model else EXACT; hue, light = (PLAIN, GREEN_L) if model else (ACCENT, BLUE_L)
    t = np.linspace(0, 1, 100); ease = 3 * t ** 2 - 2 * t ** 3
    W, G, GR, YL = 0.20, 0.24, 0.50, 3.2; peak = pdf(A); yy = np.linspace(-YL, YL, 600)
    ax.fill_betweenx(yy, -G - W * npdf(yy) / npdf(0), -G, color=FILL, ec=MUTED, lw=0.8, zorder=1)
    for z in np.linspace(-2.7, 2.7, 23):
        ax.plot(t, z + ease * (np.interp(z, ZS, m) - z), color=light, lw=0.7, zorder=2)
    za, zb = -0.15, 0.15; ends = [float(np.interp(z, ZS, m)) for z in (za, zb)]
    for z, e in zip((za, zb), ends):
        ax.plot(t, z + ease * (e - z), color=hue, lw=1.6, zorder=4); ax.plot(0, z, "o", ms=4.0, color=hue, mec="white", mew=0.7, zorder=6)
    if model:   # the network's own output density
        d = np.gradient(m, ZS); ok = (d > 1e-3) & (np.abs(m) < YL); o = np.argsort(m[ok]); yv, xv = m[ok][o], 1 + GR + W * (npdf(ZS[ok]) / d[ok])[o] / peak
        ax.fill_betweenx(yv, 1 + GR, xv, color=PLAIN, alpha=0.3, lw=0, zorder=3); ax.plot(xv, yv, color=PLAIN, lw=1.0, zorder=3)
    else:
        ax.fill_betweenx(yy, 1 + GR, 1 + GR + W * pdf(yy) / peak, color=ACCENT, alpha=0.25, lw=0, zorder=3); ax.plot(1 + GR + W * pdf(yy) / peak, yy, color=ACCENT, lw=1.0, zorder=3)
    ax.plot([1 + GR, 1 + GR], [-YL, YL], color=hue, lw=1.0, zorder=3)

    def bracket(x, y0, y1, side):
        k = 0.03 * side; ax.plot([x + k, x, x, x + k], [y0, y0, y1, y1], color=INK, lw=0.9, zorder=6)
    bracket(-0.05, za, zb, 1)
    import matplotlib.patheffects as pe
    ax.text(-0.075, (za + zb) / 2, r"$d$", ha="right", va="center", fontsize=pf.size("label"), color=INK, zorder=6, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    bracket(1.04, ends[0], ends[1], -1)
    ax.text(1.07, (ends[0] + ends[1]) / 2, r"JE$_\theta$" if model else "JE", ha="left", va="center", fontsize=pf.size("label") * (1.0 if model else 1.35), color=INK, zorder=6)
    fs = pf.size("annotation")
    ax.text(-G - W, -YL - 0.12, r"$\mathcal{N}(0,I)$", ha="left", va="top", color=INK, fontsize=fs)
    ax.text(0.5, -YL - 0.12, r"$G_\theta: z\mapsto x$" if model else r"$G: z\mapsto x$", ha="center", va="top", color=INK, fontsize=fs)
    ax.text(1 + GR + W, -YL - 0.12, "generation" if model else "data", ha="right", va="top", color=INK, fontsize=fs)
    ax.set_xlim(-G - W - 0.03, 1 + GR + W + 0.03); ax.set_ylim(-YL - 0.05, YL + 0.05); ax.axis("off")
    return ends


# Printed inches from the figure top. FLOW_HEIGHT and all font roles remain unchanged.
TITLE_TOP = 0.03
FLOW_TOP, FLOW_HEIGHT = 0.22, 1.00
LABEL_GAP = 0.09                 # air between the row of N(0, I) / G / data (generation) and the labels under it
BOTTOM_MARGIN = 0.03
DIVIDER_BOTTOM_GAP = 0.12
LABELS = ("Large JE demanded\nby the task", "Small JE supplied\nby the model")


def figure():
    Wi = pf.COLUMN_IN; Hi = FLOW_TOP + FLOW_HEIGHT + 0.165 + LABEL_GAP + 0.27 + BOTTOM_MARGIN   # the row under the flows is 0.165 in tall, a two-line label 0.27 in
    fig = plt.figure(figsize=(Wi, Hi)); fig._groups = [[], []]   # artists of reveal steps 1 (left flow) and 2 (right flow, = the paper figure)
    fx = lambda inch: inch / Wi; fy = lambda inch: 1 - inch / Hi          # inches from the top-left to figure fractions
    half = (Wi - 0.04) / 2; fig._labels = []
    for i, model in enumerate((False, True)):
        x0 = 0.02 + i * half
        hue = PLAIN if model else ACCENT
        g = fig._groups[i]
        g.append(fig.text(fx(x0 + half / 2), fy(TITLE_TOP), "A smooth network" if model else "Push-forward flow", ha="center", va="top", fontsize=pf.size("label"), color=hue))
        pad = 0.06   # inches kept free at each side, so 'data' of the left flow and N(0, I) of the right one do not meet
        ax = fig.add_axes([fx(x0 + pad), fy(FLOW_TOP + FLOW_HEIGHT), fx(half - 2 * pad), FLOW_HEIGHT / Hi]); flow(ax, model); g.append(ax)
        label = fig.text(fx(x0 + half / 2), fy(FLOW_TOP + FLOW_HEIGHT + 0.165 + LABEL_GAP), LABELS[i], ha="center", va="top", fontsize=pf.size("title"), fontweight="bold", color=hue, linespacing=1.15)
        g.append(label); fig._labels.append(label)
    fig._groups[1].append(fig.add_artist(plt.Line2D([0.5, 0.5], [fy(TITLE_TOP), fy(FLOW_TOP + FLOW_HEIGHT + 0.12)], color="#d8dadf", lw=0.8)))
    return fig


def label_air(fig):
    """Smallest vertical distance (pt) from each label to the text above it (N(0, I), G, data / generation) and the flow axes' content: a 'clear air' check."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); pt = 72 / fig.dpi; out = []
    for i, label in enumerate(fig._labels):
        lb = label.get_window_extent(r); gaps = {}
        for t in fig.axes[i].texts:
            b = t.get_window_extent(r)
            if t.get_text().startswith("$d$") or t.get_text() in ("JE", r"JE$_\theta$"): continue
            if b.x1 > lb.x0 and b.x0 < lb.x1: gaps[t.get_text()[:14]] = round((b.y0 - lb.y1) * pt, 1)   # only texts above the label's span
        out.append(gaps)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--output", type=Path, default=HERE.parent / "figures")
    ap.add_argument("--paper", action="store_true", help="the paper asset: hypothesis_flows.{pdf,png,svg} plus two reveal steps (registered as 'hypothesis-flows')")
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    fig = figure()
    print("air between each label and the text row above it (pt):", label_air(fig))
    if args.paper:
        print(pf.save(fig, args.output / "hypothesis_flows.pdf", transparent=True)); fig.savefig(args.output / "hypothesis_flows.png", dpi=300, facecolor="white"); fig.savefig(args.output / "hypothesis_flows.svg")
        for k in (1, 2):   # presentation steps, same frame: left flow, + right flow (= the paper figure)
            for n, group in enumerate(fig._groups):
                for a in group: a.set_visible(n < k)
            fig.savefig(args.output / f"hypothesis_flows_step{k}.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
        sys.exit(0)
    try: pf.save(fig, args.output / "hypothesis_flows_draft.pdf", transparent=True)
    except ValueError as err: print("gate:", str(err)[:400]); fig.savefig(args.output / "hypothesis_flows_draft.pdf", transparent=True)   # draft: written anyway
    fig.savefig(args.output / "hypothesis_flows_draft.png", dpi=300, facecolor="white")
    print("wrote", args.output / "hypothesis_flows_draft.png")
