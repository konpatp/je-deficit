"""Render the existing 20-encoder comparison at the paper's column width."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np


import argparse
from d1_imagenet_figures import calibrate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
paper = Path(__file__).resolve().parents[1]
output = args.output
color = 'red'
palettes = {
    "blue": ("#143d6b", "#2875a8", "#72b5c8"),
    "red": ("#792331", "#be3536", "#e48576"),
}
output.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(paper / "tools"))
sys.path.insert(0, str(paper / "figure_sources"))
import paper_fonts as fonts

fonts._OTF = paper / "figure_sources" / "fonts"
fonts.FONTS["cmu"]["files"] = ["cmunrm.otf", "cmunbx.otf"]
fonts.setup("cmu")

measurements = args.data
records = json.loads(measurements.read_text())["rows"]
rows = [r for r in records if r["published_b"] is not None and r["published_xl"] is not None]
assert len(rows) == len({row["tag"] for row in rows}) == 20
x = np.array([r["stretch"] for r in rows])
y = np.array([r["published_xl"] for r in rows])
dimensions = np.array([r["latent_dimension"] for r in rows])
rho = calibrate(rows, 'published_xl', cutoff=None)['metrics']['stretch']['loo']['mean_spearman']
# Label anchors are tuned for this frozen 20-encoder comparison, in axes coordinates.
# Only label positions move; marker positions are the measured values.
labels = {
    "sdvae": ("SD-VAE", .752, .815, "left"),
    "repae": ("REPA-E", .592, .469, "left"),
    "invae": ("IN-VAE", .452, .803, "right"),
    "vavae": ("VA-VAE", .487, .301, "left"),
    "dmvae": ("DM-VAE", .263, .049, "left"),
    "flux-shift": ("FLUX-shift", .862, .942, "center"),
    "eqvae": ("EQ-VAE", .815, .617, "center"),
    "vavae64": ("VA-VAE-64", .472, .572, "left"),
    "maetok": ("MAETok", .320, .190, "left"),
    "detok": ("DeTok", .224, .473, "right"),
    "softvq": ("SoftVQ", .339, .587, "right"),
    "vtps": ("VTP-S", .113, .370, "right"),
    "vtpl": ("VTP-L", .315, .117, "left"),
    "dcae": ("DC-AE", .564, .869, "center"),
    "qw-shift": ("Qwen-Image", .655, .667, "right"),
    "sd3": ("SD3-VAE", .662, .943, "center"),
    "flux2vae": ("FLUX.2-VAE", .367, .404, "left"),
    "pae-dinov2": ("PAE DINOv2", .025, .202, "left"),
    "svg": ("SVG", .178, .263, "left"),
    "svgt2iP": ("SVG-T2I", .026, .089, "left"),
}
assert set(labels) == {row["tag"] for row in rows}


def marker_area(dimensions):
    """Use a visible minimum area and logarithmic growth with latent size."""
    return 17.0 + 5.9 * np.log2(np.asarray(dimensions) / 2048)

width, height = fonts.COLUMN_IN, 2.82
fig = plt.figure(figsize=(width, height), facecolor="white")
ax = fig.add_axes([.12, .257, .868, .720])
ax.set(
    xscale="log", yscale="log", xlim=(40, 91), ylim=(4.05, 46),
    xlabel="Path stretch", ylabel="Published SiT-XL FID",
)
ax.set_xticks([45, 55, 65, 80])
ax.set_yticks([5, 10, 20, 35])
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_formatter(NullFormatter())
ax.tick_params(which="minor", length=0)
ax.tick_params(which="major", length=3.0, width=.8, pad=2, labelsize=7.5)
ax.set_xlabel("Path stretch", fontsize=9, labelpad=3)
ax.set_ylabel("Published SiT-XL FID", fontsize=9, labelpad=3)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_linewidth(1.0)
ax.set_axisbelow(True)
ax.grid(color="#dce4ec", linewidth=.72)

palette = LinearSegmentedColormap.from_list(f"fid_{color}", palettes[color])
norm = Normalize(0, 35)
sort = np.argsort(-dimensions, kind="stable")
size = marker_area(dimensions)
ax.scatter(x[sort], y[sort], s=size[sort], c=y[sort], cmap=palette, norm=norm,
           edgecolor="white", linewidth=.60, zorder=3)
fit = np.polyfit(np.log(x), np.log(y), 1)
grid = np.geomspace(x.min(), x.max(), 100)
ax.plot(grid, np.exp(np.polyval(fit, np.log(grid))), color="#657481",
        linestyle=(0, (4, 3)), linewidth=1.1, zorder=2)
ax.text(.036, .964, rf"LOO Spearman $\rho={rho:.2f}$", transform=ax.transAxes,
        ha="left", va="top", fontsize=8.5, color="#253b50")
callouts = {"sdvae", "flux-shift", "dcae", "qw-shift", "sd3", "pae-dinov2", "svgt2iP"}
for row, sx, sy, area in zip(rows, x, y, size):
    name, lx, ly, align = labels[row["tag"]]
    arrow = None
    if row["tag"] in callouts:
        arrow = {"arrowstyle": "-", "color": "#667b8c", "lw": .60,
                 "shrinkA": 1.4, "shrinkB": np.sqrt(area) / 2 + .75}
    background = None
    if row["tag"] in {"qw-shift", "vavae64", "flux2vae", "sdvae", "pae-dinov2"}:
        background = {"facecolor": "white", "edgecolor": "none", "pad": .45}
    ax.annotate(name, xy=(sx, sy), xytext=(lx, ly),
                       textcoords="axes fraction", ha=align, va="center",
                       fontsize=6.9, color="#172b3c", zorder=5,
                       arrowprops=arrow, bbox=background)

bar = fig.add_axes([.135, .058, .29, .022])
bar.set_gid("ignore-covered")
colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=palette),
                        cax=bar, orientation="horizontal", ticks=[0, 15, 30])
colorbar.outline.set_visible(False)
colorbar.ax.tick_params(length=2.1, width=.65, pad=1.0, labelsize=7.0)
fig.text(.28, .095, "FID", ha="center", va="bottom", fontsize=7.3)

sizes = [2048, 16384, 100352]
handles = [Line2D([], [], marker="o", linestyle="none", markersize=np.sqrt(float(marker_area(n))),
                  mfc="#be3536" if color == "red" else "#516779", mec="none", label=f"{n:,}") for n in sizes]
fig.text(.732, .095, "Latent dimension", ha="center", va="bottom", fontsize=7.3)
fig.legend(handles=handles, loc="center", bbox_to_anchor=(.732,.058), ncol=3, frameon=False,
           fontsize=7.3, columnspacing=.65, handletextpad=.22, borderaxespad=0,
           handlelength=1.2)

path = output / "path_stretch_single_leaderboard20.pdf"
fig.savefig(output / "path-stretch-review.png", dpi=300)
fonts.save(fig, path)
from leaderboard_type import standardize
standardize(path)
print(f"Verified {len(rows)} encoders, published SiT-XL LOO Spearman {rho:.2f}, printed canvas {width:.2f} × {height:.2f} in.")
