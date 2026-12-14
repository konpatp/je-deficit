"""The three-lever grid: columns = Simpler data / Stretchier model /
Easier noise z (with a 2 x 2 grid of real noise-optimisation endpoints, broken above and repaired below, beside the noise column), rows = the before and after of each lever. Each panel: N(0, I), faint flow trails, two highlighted trails with a
'd' bracket at the input, a right bracket labelled JE (JE_theta for the network column) and the data or generation density.

Exploration: the right-hand label's FONT SIZE follows
its bracket's gap, the output separation of the two highlighted trails: size = K * gap, K set so the widest gap reaches
SIZE_RANGE x the label size (linear in the gap: smallest gap 1.0x, largest 1.5x). --uniform draws every label at the label size.

Drawing primitives (densities, colours, bracket, the blurred "smooth network" map) follow figure_sources/mapping_smoothness_bias.py;
schematic, not a measured network.

    python make_figures.py hypothesis-levers         # the paper asset figures/lever_grid.{pdf,png,svg} + six reveal steps
    python figure_sources/lever_grid.py [--output DIR]     # exploration: lever_grid_je_scaled.{pdf,png} and lever_grid_je_uniform.{pdf,png}
Editable parts: PANELS (the six panels: map, data, highlighted inputs), COLS (column order), IMAGE_NOISES / IMAGE_DIR (the eight endpoint images), SIZE_RANGE, the titles, the colours INK/ACCENT/PLAIN.
"""
import argparse
import sys
from math import erf, sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np

_erf = np.vectorize(erf)
ndtr = lambda x: 0.5 * (1 + _erf(np.asarray(x) / sqrt(2)))
npdf = lambda x, m=0.0, s=1.0: np.exp(-0.5 * ((np.asarray(x) - m) / s) ** 2) / (s * sqrt(2 * np.pi))


def blur(y, sigma):
    k = np.arange(-int(4 * sigma), int(4 * sigma) + 1); k = np.exp(-0.5 * (k / sigma) ** 2); pad = len(k) // 2
    return np.convolve(np.pad(y, pad, mode="edge"), k / k.sum(), mode="valid")


INK, MUTED, CURVE, FILL = "#15171b", "#858a92", "#d4d7d2", "#e9ebe7"
ACCENT, PLAIN, PINK = "#2f5bd3", "#17946a", "#f2c4c0"
BLUE_L, GREEN_L = "#b9c8ee", "#b5dccb"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools")); import paper_fonts as pf
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                     "axes.unicode_minus": False})
pf.setup()
SIZE_RANGE = (1.0, 1.5)   # JE font size, in label sizes: the smallest gap maps to 1.0x, the largest to 1.5x
ZS = np.linspace(-3.4, 3.4, 6801); XG = np.linspace(-4.0, 4.0, 20001)


def data_model(A, S, WB=0.0):
    """Two overlapping modes at +-A (width S) plus a shallow bridge N(0, 1) of weight WB: the paper's Figure 2 density
    (mapping_smoothness_bias.py split_figure: A = 1.8, S = 0.5, WB = 0.16), so the valley is shallow, not empty."""
    pdf = lambda x: (1 - WB) / 2 * (npdf(x, -A, S) + npdf(x, A, S)) + WB * npdf(x, 0, 1.0)
    cdf = lambda x: (1 - WB) / 2 * (ndtr((np.asarray(x) + A) / S) + ndtr((np.asarray(x) - A) / S)) + WB * ndtr(x)
    return pdf, np.interp(ndtr(ZS), cdf(XG), XG)   # density and the exact transport map z -> x


PAPER = (1.8, 0.5, 0.16)   # the paper's Figure 2 data density
# one entry per panel: (title, kind, data (A, S), network blur sigma or None, the two highlighted inputs)
PANELS = [
    [("High-stretch noise", "flow", PAPER, None, (-0.15, 0.15)),
     ("Low-stretch noise", "flow", PAPER, None, (1.0, 1.32))],
    [("A smooth network", "net", PAPER, 0.5, (-0.15, 0.15)),
     ("A stretchier network", "net", PAPER, 0.05, (-0.15, 0.15))],
    [("Separated modes", "flow", PAPER, None, (-0.15, 0.15)),
     ("Simpler data", "flow", (0.55, 0.62, 0.0), None, (-0.15, 0.15))],
]
HEAD = [("Easier noise $z$", "lowers JE demand($z$)"), ("Stretchier model", "raises JE supply"), ("Simpler data", "lowers JE demand")]   #demand and supply
BOTTOM = [(r"$G: z\mapsto x$", "data"), (r"$G_\theta: z\mapsto x$", "generation"), (r"$G: z\mapsto x$", "data")]


def panel(ax, spec, col, row, room=0.40):
    """Draw one panel; returns (right-bracket gap in x units, function placing the JE label with a given font size)."""
    title, kind, dens, sigma, (za, zb) = spec
    pdf, g = data_model(*dens); A = dens[0]
    m = blur(g, sigma / (ZS[1] - ZS[0])) if kind == "net" else g
    hue, light = (PLAIN, GREEN_L) if kind == "net" else (ACCENT, BLUE_L)
    t = np.linspace(0, 1, 100); ease = 3 * t ** 2 - 2 * t ** 3
    W, G, GR, YL = 0.20, 0.24, 0.58, 3.2   # G: gap between the N(0, I) curve and the trails, wide enough for the 'd' bracket and label   # GR: room between the right bracket and the density for the (possibly large) JE label
    yy = np.linspace(-YL, YL, 600); peak = pdf(A)
    ax.fill_betweenx(yy, -G - W * npdf(yy) / npdf(0), -G, color=FILL, ec=MUTED, lw=0.8, zorder=1)
    if kind == "flow" and row == 1 and col == 0:   # the input band of the two highlighted noises, on the N(0, I) curve
        band = (yy >= za) & (yy <= zb); ax.fill_betweenx(yy[band], -G - W * npdf(yy[band]) / npdf(0), -G, color=ACCENT, lw=0, zorder=2)
    if kind == "flow" and row == 0 and col == 0:
        band = (yy >= za) & (yy <= zb); ax.fill_betweenx(yy[band], -G - W * npdf(yy[band]) / npdf(0), -G, color=ACCENT, lw=0, zorder=2)
    for z in np.linspace(-2.7, 2.7, 25):
        ax.plot(t, z + ease * (np.interp(z, ZS, m) - z), color=light, lw=0.7, zorder=2)
    ends = [float(np.interp(z, ZS, m)) for z in (za, zb)]
    for z, e in zip((za, zb), ends):
        ax.plot(t, z + ease * (e - z), color=hue, lw=1.6, zorder=4); ax.plot(0, z, "o", ms=4.0, color=hue, mec="white", mew=0.7, zorder=6)
    if kind == "net":   # generation density (solid, green), the data (dashed blue) and the error between them (pink)
        d = np.gradient(m, ZS); ok = (d > 1e-3) & (np.abs(m) < YL); o = np.argsort(m[ok]); yv = m[ok][o]
        gen = np.interp(yy, yv, npdf(ZS[ok][o]) / d[ok][o], left=0, right=0) / peak
        dat = pdf(yy) / peak
        ax.fill_betweenx(yy, 1 + GR + W * gen, 1 + GR + W * np.maximum(gen, dat), color=PINK, lw=0, zorder=2)   # error: data the network misses
        ax.fill_betweenx(yy, 1 + GR, 1 + GR + W * gen, color=PLAIN, alpha=0.3, lw=0, zorder=3)
        ax.plot(1 + GR + W * gen, yy, color=PLAIN, lw=1.1, zorder=4); ax.plot(1 + GR + W * dat, yy, color=ACCENT, lw=0.9, ls=(0, (3, 2)), zorder=4)
        ax.plot([1 + GR, 1 + GR], [-YL, YL], color=PLAIN, lw=1.0, zorder=3)
    else:
        ax.fill_betweenx(yy, 1 + GR, 1 + GR + W * pdf(yy) / peak, color=ACCENT, alpha=0.25, lw=0, zorder=3)
        ax.plot(1 + GR + W * pdf(yy) / peak, yy, color=ACCENT, lw=1.1, zorder=3); ax.plot([1 + GR, 1 + GR], [-YL, YL], color=ACCENT, lw=1.0, zorder=3)

    def bracket(x, y0, y1, side):   # ticks point toward the paths
        k = 0.03 * side; ax.plot([x + k, x, x, x + k], [y0, y0, y1, y1], color=INK, lw=0.9, zorder=6)
    bracket(-0.05, za, zb, 1)
    ax.text(-0.075, (za + zb) / 2, r"$d$", ha="right", va="center", fontsize=pf.size("label"), color=INK, zorder=6,
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])   # clear of the curve, the bar and the dots
    bracket(1.04, ends[0], ends[1], -1)
    label = r"JE$_\theta$" if kind == "net" else "JE"
    place = lambda size: ax.text(1.07, (ends[0] + ends[1]) / 2, label, ha="left", va="center", fontsize=size, color=INK, zorder=6)
    ax.text(-G - W, -YL - 0.12, r"$\mathcal{N}(0,I)$", ha="left", va="top", color=INK, fontsize=pf.size("annotation")) if row == 1 else None   # starts at the curve's left edge: clear of the column separator
    if row == 1:
        ax.text(0.5, -YL - 0.12, BOTTOM[col][0], ha="center", va="top", color=INK, fontsize=pf.size("annotation"))
        ax.text(1 + GR + W, -YL - 0.12, BOTTOM[col][1], ha="right", va="top", color=INK, fontsize=pf.size("annotation"))
    if kind == "net" and row == 0:   # direct labels with thin leaders: the pink error at the upper peak, the dashed data at the lower peak
        miss = np.where(yy > 0, dat - gen, -1); iu = int(np.argmax(miss)); xe = 1 + GR + W * (gen[iu] + dat[iu]) / 2
        ax.annotate("error", (xe, yy[iu]), xytext=(1 + GR + W + 0.07, yy[iu] + 0.55), ha="left", va="center", fontsize=pf.size("annotation"), color="#b5483f",
                    arrowprops=dict(arrowstyle="-", lw=.6, color="#b5483f", shrinkA=1, shrinkB=0), zorder=7)
        miss = np.where(yy < 0, dat, -1); il = int(np.argmax(miss))
        ax.annotate("data", (1 + GR + W * dat[il], yy[il]), xytext=(1 + GR + W + 0.07, yy[il] - 0.55), ha="left", va="center", fontsize=pf.size("annotation"), color=ACCENT,
                    arrowprops=dict(arrowstyle="-", lw=.6, color=ACCENT, shrinkA=1, shrinkB=0), zorder=7)
    ax.set_title(title, color=hue, pad=3, fontsize=pf.size("label"), fontweight="normal")
    ax.set_xlim(-G - W - 0.03, 1 + GR + W + room); ax.set_ylim(-YL - 0.05, YL + 0.05); ax.axis("off")
    drawn = abs(ends[1] - ends[0]) * ax.get_window_extent().height * 72 / ax.figure.dpi / (ax.get_ylim()[1] - ax.get_ylim()[0])   # drawn bracket height, points
    return drawn, place


#columns Simpler data | Stretchier model | Easier noise z, and real noise-optimisation endpoints (the headline's
# figures/headline/noiseoptmix pairs: same start noise, high-JE = broken, low-JE = repaired) as a 2 x 2 grid to the right of each noise panel.
COLS = (0, 1, 2)                          # display order of the PANELS/HEAD/BOTTOM columns: noise | model | data
IMAGE_NOISES = ("90-0023", "417-0003", "u-0209", "u-0217")      # reading order of the 2 x 2 grid: lorikeet + person, melted balloon (class-noise ids from headline/noiseoptmix: guided, w = 8), golden-retriever mush and dog melting into water (noise ids from headline/noiseopt6, no guidance): the most obviously broken high-JE endpoints; the bottom grid is the low-JE endpoint of the same noises
IMAGE_DIR = HERE / "data/lever-grid-images"                      # <id>-high.webp / <id>-low.webp (256 px; copied from figures/headline/noiseoptmix/images and noiseopt6/images)
ROOM = {0: 0.40, 1: 0.40, 2: 0.16}        # data units of room right of the density, per source column: the noise column's arrow and the model column's 'error' / 'data' pointers need 0.40; the data column's last column keeps only a margin
IMAGE_IN, IMAGE_GAP = 0.44, 0.02          # image side and the gap between the four, inches
GRID_TOP, GRID_BOTTOM = 0.36, 0.03        # the two grids span the figure from GRID_TOP below its top (under the header) to GRID_BOTTOM above its bottom, inches


def image_grid(fig, ax, kind, center):
    """2 x 2 grid of endpoints beside a noise panel (kind 'high' = broken, 'low' = repaired, same start noises) plus the arrow from the panel's output."""
    from PIL import Image
    from matplotlib.patches import FancyArrowPatch, Rectangle
    W, H = fig.get_size_inches(); pos = ax.get_position(); x0, x1 = ax.get_xlim()
    side = 2 * IMAGE_IN + IMAGE_GAP; xl = pos.x1 * W + 0.06; yc = (pos.y0 + pos.height / 2) * H   # centre of the grid and the arrow, inches from the bottom: the panel's vertical middle, where its output density is centred (symmetric ylim), so the arrow leaves the density at its middle and meets the grid at its middle
    out = []
    for i, nid in enumerate(IMAGE_NOISES):
        r, c = divmod(i, 2); fx, fy = xl + c * (IMAGE_IN + IMAGE_GAP), yc + side / 2 - (r + 1) * IMAGE_IN - r * IMAGE_GAP
        ia = fig.add_axes([fx / W, fy / H, IMAGE_IN / W, IMAGE_IN / H]); ia.set_axis_off()
        ia.imshow(np.asarray(Image.open(IMAGE_DIR / f"{nid}-{kind}.webp").convert("RGB")), interpolation="none", aspect="equal")   # native pixels: the vector backends embed the raw 256 x 256 array (any other interpolation resamples it to the figure dpi before embedding)
        ia.add_patch(Rectangle((0, 0), 1, 1, transform=ia.transAxes, fill=False, ec="#4a4d55", lw=0.5, clip_on=False))   # hairline frame (the headline's)
        out.append(ia)
    xa = pos.x0 + (1 + 0.58 + 0.20 + 0.05 - x0) / (x1 - x0) * pos.width    # just right of the density
    out.append(fig.add_artist(FancyArrowPatch((xa, yc / H), ((xl - 0.04) / W, yc / H), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=8, lw=1.2, color=INK, shrinkA=0, shrinkB=0)))
    return out


def figure(scaled):
    H = 2.5   # inches
    fig = plt.figure(figsize=(pf.TEXT_IN, H))
    left, right, top, bottom, gapx = 0.015, 0.995, 1 - 0.37 / H, 0.19 / H, 0.025
    SIDE = 2 * IMAGE_IN + IMAGE_GAP
    stack_w = (SIDE + 0.06) / pf.TEXT_IN   # figure fraction the image grid takes beside the noise column
    rh = (top - bottom) / 2
    span = [0.24 + 0.20 + 0.03 + 1.0 + 0.58 + 0.20 + ROOM[s] for s in COLS]   # x range (data units) each column draws: the same inches per data unit in every column
    unit = (right - left - stack_w - 2 * gapx) / sum(span)            # figure fraction per data unit
    cwd = [unit * x for x in span]                                    # axes widths
    wcol = [w_ + (stack_w if s == 0 else 0) for w_, s in zip(cwd, COLS)]; xs = [left]   # column widths (the noise column carries its image grids) and left edges
    for w_ in wcol[:-1]: xs.append(xs[-1] + w_ + gapx)
    placed = []; fig._groups = {}   # (column, row) -> the artists that appear with that panel (reveal steps)
    def baseline(top_in, size, weight):   # the baseline a plain-text line with its top 'top_in' below the figure top sits on: header lines share it whatever their glyphs (a math z must not shift a column)
        t = fig.text(0, 0, "Hl", fontsize=size, fontweight=weight); _, h, d = fig.canvas.get_renderer().get_text_width_height_descent("Hl", t.get_fontproperties(), False); t.remove()
        return 1 - top_in / H - (h - d) / fig.dpi / H   # h, d in pixels: ascent = h - d
    base = (baseline(0.035, pf.size("title"), "bold"), baseline(0.205, pf.size("label"), "normal"))
    for c in range(3):
        s = COLS[c]   # source column (spec, header, bottom labels) shown at display position c
        for r in range(2):
            ax = fig.add_axes([xs[c], top - (r + 1) * rh, cwd[c], rh * 0.86])
            placed.append(panel(ax, PANELS[s][r], s, r, ROOM[s])); fig._groups[(c, r)] = [ax]
            if s == 0: fig._groups[(c, r)] += image_grid(fig, ax, ("high", "low")[r], (GRID_TOP + SIDE / 2, H - GRID_BOTTOM - SIDE / 2)[r])
        x0 = xs[c] + wcol[c] / 2
        fig._groups[(c, 0)] += [fig.text(x0, base[0], HEAD[s][0], ha="center", va="baseline", fontsize=pf.size("title"), fontweight="bold", color=INK),
                                fig.text(x0, base[1], HEAD[s][1], ha="center", va="baseline", fontsize=pf.size("label"), color=INK)]   # black, regular
        if c: fig._groups[(c, 0)].append(fig.add_artist(plt.Line2D([xs[c] - gapx / 2] * 2, [0.02, 0.985], color="#d8dadf", lw=0.8)))
    gaps = [g for g, _ in placed]; L = pf.size("label"); lo_g, hi_g = min(gaps), max(gaps)
    sizes = [L * (SIZE_RANGE[0] + (SIZE_RANGE[1] - SIZE_RANGE[0]) * (g - lo_g) / (hi_g - lo_g)) if scaled else L for g in gaps]   # linear in the gap
    for (g, place), s in zip(placed, sizes): place(s)
    return fig, gaps, sizes


ORDER = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]   # reveal order: one panel per step, left to right, top before bottom


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--output", type=Path); ap.add_argument("--paper", action="store_true", help="the paper asset: figures/lever_grid.* (scaled JE) plus the six reveal steps")
    ap.add_argument("--draft", help="write the figure as a draft named NAME into figures/hypothesis_levers/variants (NAME.pdf and NAME.png), not the paper asset")
    args = ap.parse_args(); out = args.output or (HERE.parent / ("figures" if args.paper else "figures/hypothesis_levers/variants")); out.mkdir(parents=True, exist_ok=True)
    if args.paper:   # full text width, JE sized by its gap; gate strict, no exploration fallbacks
        fig, gaps, sizes = figure(True)
        print(pf.save(fig, out / "lever_grid.pdf", transparent=True)); fig.savefig(out / "lever_grid.svg")
        fig.savefig(out / "lever_grid.png", dpi=600, facecolor="white")   # 600 dpi: the 0.49 in images (256 px) are shown at native pixels, not resampled
        for k in range(1, 7):   # presentation steps: same frame, a panel appears per step (the last is the paper figure)
            for n, key in enumerate(ORDER):
                for a in fig._groups[key]: a.set_visible(n < k)
            fig.savefig(out / f"lever_grid_step{k}.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
        print("JE pt", [round(x, 1) for x in sizes])
        sys.exit(0)
    if args.draft:
        fig, gaps, sizes = figure(True); name = args.draft
        try: pf.save(fig, out / f"{name}.pdf", transparent=True)
        except ValueError as err: print("gate:", str(err)[:400]); fig.savefig(out / f"{name}.pdf", transparent=True)   # draft: written anyway
        fig.savefig(out / f"{name}.png", dpi=300, facecolor="white"); print(name, "JE pt", [round(x, 1) for x in sizes]); sys.exit(0)
    for scaled, name in ((True, "lever_grid_je_scaled"), (False, "lever_grid_je_uniform")):
        fig, gaps, sizes = figure(scaled)
        try: pf.save(fig, out / f"{name}.pdf", transparent=True)
        except ValueError as err: print("gate:", str(err)[:300]); fig.savefig(out / f"{name}.pdf", transparent=True)   # exploration: written anyway
        fig.savefig(out / f"{name}.png", dpi=300, facecolor="white")
        print(name, "gaps", [round(g, 2) for g in gaps], "JE pt", [round(x, 1) for x in sizes])
