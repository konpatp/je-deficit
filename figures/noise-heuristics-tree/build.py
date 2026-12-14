"""Rank the scores on the noise plane and use those ranks to color generated points."""
import argparse
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import paper_fonts as pf  # noqa: E402  (paper mode: printed role sizes; PAPER_FONT=heros|cmu writes a font option)
# One hue per score in the paper figure: the palette's categorical slots 1-3, as one-hue ramps.
HUES = {
    "je": ("#cde2fb", "#2a78d6", "#0d366b"),
    "weight_spread": ("#fbe0d4", "#eb6834", "#6e2a0f"),
    "density": ("#fbdcdf", "#cf222e", "#6e0b14"),
    "inversion": ("#fbf0cd", "#e3b23c", "#7d5a05"),
}
INSET_X, INSET_Y, INSET_SIZE = 0.0, -0.09, 0.40
# Four-column paper layout only: keep the existing printed canvas and panel (b).
PAPER_GRID = dict(inset_y=-0.035, outer_x_in=0.035,
                  top_clear_pt=2.0, bottom_clear_pt=2.0, row_clear_pt=3.5,
                  min_column_gap_pt=8.0, title_pad_pt=7.0, raster_dpi=600,
                  row_label_in=0.13, row_label_pt=7.5)

INK, MUTED, REST, HIGHLIGHT, SURFACE = "black", "black", "#c3c2b7", "#1c5cab", "#fcfcfb"
SCORES = (  # key, title, colorbar label, log scale
    ("je", "Jacobian\nenergy", "log10 JE", True),
    ("weight_spread", "Weight\nsensitivity", "log10 variance", True),
    ("density", "Image likelihood\n−log p(x)", "−log p(x)", False),
    ("inversion", "Inversion\nstability", "log10 (1 / instability)", True),
)

def score(arrays: dict, split: str, key: str) -> np.ndarray:
    values = arrays[f"{split}_{key}"]

    if key == "inversion":
        return 1.0 / np.maximum(values, 1e-30)
    return values


def boundaries(regions: np.ndarray) -> np.ndarray:
    """Pixels whose region differs from the next one to the right or above."""
    edge = np.zeros(regions.shape, dtype=bool)
    edge[:, :-1] |= regions[:, :-1] != regions[:, 1:]
    edge[:-1, :] |= regions[:-1, :] != regions[1:, :]
    return edge


def inset(ax, image, style, edge, window, points=None, dot=1.0) -> None:
    """A zoom of `window` (x0, x1, y0, y1) in the lower-left corner, outlined on the panel."""
    child = ax.inset_axes([INSET_X, INSET_Y, INSET_SIZE, INSET_SIZE])  # in its own column, hanging below the panel
    if points is None:
        child.imshow(image, **style)
        child.imshow(np.ma.masked_where(~edge, edge), origin="lower", extent=style["extent"],
                     cmap=ListedColormap([INK]), interpolation="none", alpha=0.8)
    else:
        if len(points) == 2:
            xy, style = points
            child.scatter(*xy.T, s=0.8 * dot, linewidths=0, rasterized=True, **style)
        else:
            rest, top, color = points
            child.scatter(*rest.T, s=0.4 * dot, c=REST, linewidths=0, rasterized=True)
            child.scatter(*top.T, s=1.2 * dot, c=color, linewidths=0, rasterized=True)
    child.set_xlim(window[:2])
    child.set_ylim(window[2:])
    child.set_xticks([])
    child.set_yticks([])
    for spine in child.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.5)
    ax.indicate_inset_zoom(child, edgecolor=INK, linewidth=0.4, alpha=0.8)
    return child

def recessive(ax) -> None:
    for spine in ax.spines.values():
        spine.set_color(REST)
        spine.set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelsize=7, width=0.6, length=2)



def pack_paper_grid(fig, axes):
    """Maximise square panels on the same canvas, retaining clear gaps around insets."""
    fig.canvas.draw();renderer=fig.canvas.get_renderer();width,height=fig.get_size_inches()
    old=[a.get_window_extent(renderer).width/fig.dpi for a in axes.flat]

    title_extra=max((a.title.get_window_extent(renderer).y1-a.get_window_extent(renderer).y1)/fig.dpi for a in axes[0])
    heading=title_extra+PAPER_GRID['top_clear_pt']/72
    drop=max(0,-INSET_Y);fixed=(PAPER_GRID['bottom_clear_pt']+PAPER_GRID['row_clear_pt'])/72
    side=(height-heading-fixed)/(2+2*drop)
    n=axes.shape[1];outer=PAPER_GRID['outer_x_in'];label=PAPER_GRID['row_label_in']
    side=min(side,(width-2*outer-label-(n-1)*PAPER_GRID['min_column_gap_pt']/72)/n)
    stride=(width-2*outer-label-side)/(n-1)
    bottom=drop*side+PAPER_GRID['bottom_clear_pt']/72
    top=bottom+side+drop*side+PAPER_GRID['row_clear_pt']/72
    for col in range(n):
        for row,y in [(0,top),(1,bottom)]:
            axes[row,col].set_position([(outer+label+col*stride)/width,y/height,side/width,side/height])
    for text,y in [('Noise',top),('Target',bottom)]:
        fig.text((outer+label*0.45)/width,(y+side/2)/height,text,rotation=90,ha='center',va='center',
                 fontsize=PAPER_GRID['row_label_pt'],color=INK)
    fig.canvas.draw()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(HERE / "tree.npz") as archive:
        arrays = dict(archive)
    x = arrays["eval_x"]
    rows = SCORES
    side = int(round(np.sqrt(len(arrays["grid_z"]))))
    axis = arrays["grid_z"][:side, 0]
    edge = boundaries(arrays["grid_region"].reshape(side, side).astype(np.int64))


    cx, cy, w = .27, .32, .3
    z = arrays["eval_z"][(np.abs(x[:, 0] - cx) < w) & (np.abs(x[:, 1] - cy) < w)]
    nz = np.median(z, 0)
    nw = max(np.quantile(np.abs(z - nz), 0.95), 0.6)
    zoom = {"sample": (cx-w, cx+w, cy-w, cy+w),
            "noise": (nz[0]-nw, nz[0]+nw, nz[1]-nw, nz[1]+nw)}
    global INSET_Y
    INSET_Y = PAPER_GRID["inset_y"]
    plt.rcParams.update({"font.family": "cmr10", "axes.unicode_minus": False,
                         "axes.formatter.use_mathtext": True, "mathtext.fontset": "cm"})

    from matplotlib import font_manager
    for font in (HERE.parents[1]/"figure_sources/fonts").glob("*.otf"):
        font_manager.fontManager.addfont(str(font))
    pf.setup()
    plt.rcParams.update({"font.size": pf.size("annotation"), "axes.titlesize": pf.size("annotation"), "axes.titleweight": pf.weight("title")})

    plt.rcParams.update({"text.color": INK})
    fig, axes = plt.subplots(2, 4, figsize=(pf.NOISE_ROW_TOY_IN, pf.ROW_HEIGHT_IN), facecolor=SURFACE)
    for column, (key, title, label, log) in enumerate(rows):
        values, plane = score(arrays, "eval", key), score(arrays, "grid", key)
        plane = np.log10(np.maximum(plane, 1e-30)) if log else plane
        ranked = np.sort(plane)
        shown = np.searchsorted(ranked, plane, side="right") / len(ranked) * 100
        low, high = 0, 100
        cmap = LinearSegmentedColormap.from_list(key, HUES[key])
        cmap = ListedColormap(cmap(np.linspace(0, .75, 256)))

        ax = axes[0, column]
        extent = [axis[0], axis[-1], axis[0], axis[-1]]
        image = ax.imshow(shown.reshape(side, side), origin="lower", cmap=cmap, vmin=low, vmax=high,
                          extent=extent, interpolation="none")
        ax.imshow(np.ma.masked_where(~edge, edge), origin="lower", extent=extent,
                  cmap=ListedColormap([INK]), interpolation="none", alpha=0.8)
        ax.set_title(title, color=INK)
        child = inset(ax, shown.reshape(side, side), dict(cmap=cmap, vmin=low, vmax=high, origin="lower",
              extent=extent, interpolation="none"), edge, zoom["noise"])
        bar = fig.colorbar(image, cax=ax.inset_axes([0, 1.03, 1, 0.05]), orientation="horizontal")
        ax.set_title(ax.get_title(), color=INK, pad=PAPER_GRID["title_pad_pt"] if len(rows)==4 else 9)
        bar.set_ticks([])
        bar.set_label("", color=MUTED, fontsize=7)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=MUTED, labelsize=7, width=0.6, length=2)
        recessive(ax)

        ax = axes[1, column]
        dots = np.log10(np.maximum(values, 1e-30)) if log else values
        dots = np.searchsorted(ranked, dots, side="right") / len(ranked) * 100
        order = np.argsort(dots)
        style = dict(c=dots[order], cmap=cmap, vmin=low, vmax=high)
        ax.scatter(*x[order].T, s=(0.3) * 0.25, linewidths=0, rasterized=True, **style)
        inset(ax, None, None, None, zoom["sample"], points=(x[order], style), dot=0.25)

        ax.set_xlim(-.62, 1.42)
        ax.set_ylim(-.62, 1.42)
        ax.set_aspect("equal")
        recessive(ax)
    for column in range(len(rows)):
        axes[0, column].set_zorder(3); axes[1, column].set_zorder(1)
    for ax in fig.axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.tight_layout(h_pad=1.7, w_pad=0.2)

    pack_paper_grid(fig, axes)
    pf.save(fig, args.output / "noise_heuristics_tree_rank_light.pdf", dpi=600, transparent=True)


if __name__ == "__main__":
    main()
