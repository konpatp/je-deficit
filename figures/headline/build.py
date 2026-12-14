"""Six guided iMF-XL/2 noise optimization examples."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.patches import Circle, PathPatch, Rectangle
from matplotlib.path import Path as MPath
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import paper_style as style  # noqa: E402
import paper_fonts as pf  # noqa: E402
pf.setup()
PX = 6.875 / 1070
GAP_IN = 4 * PX
MOCKUP_BADGE_IN = {1: 18 * PX, 2: 24 * PX, 3: 30 * PX}
BADGE_INSET_IN = {1: 4 * PX, 2: 6 * PX, 3: 6 * PX}
LEGEND_PT = pf.size("legend")
LABEL_PT_BY_UNITS = {z: pf.size("annotation") for z in (1, 2, 3)}
LABEL_INSET_X_IN = 3 * PX
LEGEND_IN = 24 * PX + 5 * PX
LABEL_TEXT = {}
LOW, HIGH = style.BLUE, style.CORAL
START_FRAC = .38


def glyph(side, ax, cx, cy, d):
    """The mockup's 24-unit SVG glyph, centred on (cx, cy) inches, disc diameter d inches."""
    k = d / 24
    pt = lambda x, y: (cx + (x - 12) * k, cy - (y - 12) * k)
    if side == "low":
        pts = [(5, 13), (8, 7), (11, 7), (12, 12), (13, 17), (16, 17), (19, 11)]
        codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4]
        hue, width = LOW[1], 2.2
    else:
        pts = [(4, 14), (7.5, 7), (10, 15), (13, 6), (15.5, 14), (19.5, 8)]
        codes = [MPath.MOVETO] + [MPath.LINETO] * 5
        hue, width = HIGH[1], 2.1
    ax.add_patch(PathPatch(MPath([pt(*p) for p in pts], codes), fill=False, edgecolor=hue,
                           linewidth=width * k * 72, capstyle="round", joinstyle="round", zorder=6))


def badge(ax, side, cx, cy, d):
    shadow = Circle((cx, cy - 0.006), d / 2 * 1.04, facecolor=(0, 0, 0, .28), edgecolor="none", zorder=4)
    ax.add_patch(shadow)
    ax.add_patch(Circle((cx, cy), d / 2, facecolor=(1, 1, 1, .88), edgecolor="none", zorder=5))
    glyph(side, ax, cx, cy, d)


def draw_grid(meta, src, PICKS):
    """Each pair shares a starting image, shown in a white frame at the seam."""
    rows, cols = meta["rows_cols"]; width = 6.875
    PG = 1.5 * GAP_IN
    s = (width - cols * GAP_IN - (cols - 1) * PG) / (2 * cols)
    mosaic = rows * s + (rows - 1) * PG; height = LEGEND_IN + mosaic
    fig = plt.figure(figsize=(width, height), dpi=300)
    ov = fig.add_axes([0, 0, 1, 1], zorder=10); ov.set_xlim(0, width); ov.set_ylim(0, height); ov.set_axis_off(); ov.patch.set_alpha(0)
    top = fig.add_axes([0, 0, 1, 1], zorder=30); top.set_xlim(0, width); top.set_ylim(0, height); top.set_axis_off(); top.patch.set_alpha(0)
    d, inset, frame = MOCKUP_BADGE_IN[2], BADGE_INSET_IN[2], 3 * PX
    def image(file, x0, y0, size, z=1):
        ax = fig.add_axes([x0 / width, y0 / height, size / width, size / height], zorder=z)
        ax.imshow(np.asarray(Image.open(PICKS / file).convert("RGB")), interpolation="none", aspect="equal"); ax.set_axis_off()
    for k, row in enumerate(meta["rows"]):
        r, q = divmod(k, cols); x = q * (2 * s + GAP_IN + PG); y = mosaic - r * (s + PG) - s
        for side, x0 in (("low", x), ("high", x + s + GAP_IN)):
            image(row[side]["file"], x0, y, s)
            ov.add_patch(Rectangle((x0, y), s, s, fill=False, edgecolor="#E2E6EE", linewidth=.5, zorder=3))
            cx = x0 + inset + d / 2 if side == "low" else x0 + s - inset - d / 2
            badge(ov, side, cx, y + inset + d / 2, d)
        i = START_FRAC * s; seam = x + s + GAP_IN / 2
        ov.add_patch(Rectangle((seam - i / 2 - frame, y), i + 2 * frame, i + frame, facecolor="white", edgecolor="none", zorder=4))
        image(row["start"]["file"], seam - i / 2, y, i, z=20)
        t = top.text(seam, y + 2.5 * PX, "start", ha="center", va="bottom", color="white", fontsize=LABEL_PT_BY_UNITS[1], fontweight="bold", zorder=7)
        t.set_path_effects([effects.withStroke(linewidth=1.0, foreground=(0, 0, 0, .55))])
        if k == 0 or row.get("name"):
            t = ov.text(x + LABEL_INSET_X_IN + PX, y + s - 3 * PX, row.get("name") or meta["name"], ha="left", va="top", color="white",
                        fontsize=LABEL_PT_BY_UNITS[2], fontweight="bold", zorder=7)
            t.set_path_effects([effects.withStroke(linewidth=1.0, foreground=(0, 0, 0, .55))])

    items = (("start", None, "start"), ("low", LOW, src["legend"][0]), ("high", HIGH, src["legend"][1]))
    renderer = fig.canvas.get_renderer(); widths = []
    for _, _, text in items:
        t = ov.text(0, 0, text, fontsize=LEGEND_PT, fontweight="bold"); widths.append(t.get_window_extent(renderer).width / fig.dpi); t.remove()
    gap, between = 5 * PX, 22 * PX; x = (width - sum(d + gap + w for w in widths) - 2 * between) / 2; cy = mosaic + LEGEND_IN / 2 + 2.5 * PX
    for (side, hue, text), w in zip(items, widths):
        if hue is None:
            ov.add_patch(Rectangle((x + 3 * PX, cy - d / 2 + 3 * PX), d - 6 * PX, d - 6 * PX, fill=False, edgecolor="#1B2030", linewidth=1.0, zorder=5))
            col = "#57606a"
        else:
            ov.add_patch(Circle((x + d / 2, cy), d / 2, facecolor=(1, 1, 1), edgecolor=(0, 0, 0, .18), linewidth=.5, zorder=5)); glyph(side, ov, x + d / 2, cy, d); col = hue[1]
        ov.text(x + d + gap, cy, text, ha="left", va="center", fontsize=LEGEND_PT, fontweight="bold", color=col)
        x += d + gap + w + between
    return fig


parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
meta = json.loads((HERE / "picks.json").read_text())
fig = draw_grid(meta, {"legend": ("low JE", "high JE")}, HERE)
pf.save(fig, args.output / "headline.pdf")
