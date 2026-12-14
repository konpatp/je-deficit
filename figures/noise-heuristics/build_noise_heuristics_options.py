"""Guided SiT-B/2 or one-step iMF-XL/2, 100,000 noises in five within-class buckets."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

HERE = Path(__file__).resolve().parent
legacy = os.environ.get("PAPER_FONTS_SIZES") == "2026-11"
if legacy:
    sys.path.insert(0, str(HERE.parents[1] / "tools"))
    import paper_fonts as pf
else:
    sys.path.insert(0, str(HERE.parents[1] / "figure_sources"))
    import d1_paper_fonts as pf
    from leaderboard_type import standardize
    pf._OTF = HERE.parents[1] / 'figure_sources/fonts'
    pf.FONTS['cmu']['files'] = ['cmunrm.otf', 'cmunbx.otf']


def use(path):
    """Load an options file into the module globals the builders read."""
    global R, K, PER, NSCORE, INTERIM, UNEQUAL, TICKS, SCORES, SC, ENDS, FLIP, HIST_CLIP, HIST_LABEL
    R = json.loads(path.read_text()); K = R["K"]; PER = R["n"] // K
    METRICS[1] = ("fid", f"FID-{PER / 1000:g}k ↓")
    own = path.with_name("scores.npz")   # another pool (e.g. t1-pool-cfg2) ships its per-noise scores beside its options file
    SCORES = own if own.is_file() else HERE / ("data/scores_100k.npz" if K == 10 else "data/scores_10k.npz")
    NSCORE = R.get("n_score")   # interim runs: the noises each score has so far (bucket sizes differ by score, so FID is not comparable across them)
    INTERIM = NSCORE is not None and min(NSCORE.values()) < R["n"]
    UNEQUAL = INTERIM   # bucket sizes differ by score, so each FID column keeps its own range; a complete pool shares one FID axis
    TICKS = [1, 3, 5] if K == 5 else [1, 5, 10]
    # A pool may show other scores (2026-11-23: one-step iMF-XL/2 shows JE, JE_Delta, Lipschitz, likelihood): panels.json beside its
    # options file gives {"scores": [[key, title, colour], ...], "ends": {key: [first, last]}, "flip": [...], "hist_clip": bool}.
    spec = path.with_name("panels.json"); spec = json.loads(spec.read_text()) if spec.is_file() else {}
    SC = [tuple(x) for x in spec["scores"]] if "scores" in spec else DEFAULT_SC
    ENDS = {k: tuple(v) for k, v in spec["ends"].items()} if "ends" in spec else DEFAULT_ENDS
    FLIP = set(spec.get("flip", [])) if spec else DEFAULT_FLIP
    HIST_CLIP = spec.get("hist_clip", False)
    HIST_LABEL = {**DEFAULT_HIST_LABEL, **spec.get("hist_labels", {})}   # e.g. a shorter axis label where the column title already names it   # linear histograms over the central 99.6% (a few extreme -log p values flatten them)
    for _src in ("buckets", "select"):
        for _k in FLIP: R[_src][_k] = R[_src][_k][::-1]   # stability = -instability: bucket order reversed


def count_note(key):
    """'96,500 noises' (and ', 10k only' for a score that has only the 10k stage), or '' for the standard 10k set."""
    if not INTERIM or all(v >= 100000 for v in NSCORE.values()): return ""
    n = NSCORE[key]; return "10k only" if n <= 10000 else f"{n:,} noises"
SC = [("je", "Jacobian energy", "#0969da"), ("weight_sensitivity", "Weight sensitivity", "#eb6834"),
      ("negative_log_density", "Image likelihood", "#cf222e"), ("inversion_instability", "Inversion stability", "#d19a14")]   # data key = the stored instability; plotted flipped
FLIP = {"inversion_instability"}   # stability = -instability: bucket order reversed
# The noises at the first (bucket 1, hollow) and the last (filled) end of each score, in plain words (figures/STYLE.md: never "lowest/highest <score>");
# likelihood is -log p, so its low end is the most likely images, and stability is plotted flipped, so its first end is the least stable inversions.
ENDS = {"je": ("lowest-JE noises", "highest-JE noises"), "weight_sensitivity": ("least weight-sensitive noises", "most weight-sensitive noises"),
        "negative_log_density": ("most likely images", "least likely images"), "inversion_instability": ("least stable inversions", "most stable inversions")}
DEFAULT_SC, DEFAULT_FLIP, DEFAULT_ENDS = SC, FLIP, ENDS
DEFAULT_HIST_LABEL = {"inversion_instability": "Inversion stability"}
METRICS = [("nn", pf.DIST_NN_2LINE + " ↓"), ("fid", "FID-2k ↓"), ("precision", "precision ↑"), ("recall", "recall ↑")]   # FID-2k as Figure 6 writes FID-10k; the caption says 2,000 images per bucket

NN = pf.DIST_NN + " ↓"
GREY = "#8c959f"
mix = lambda c, t: tuple((1 - t) * x + t * 1 for x in to_rgb(c))   # pastel fill: the hue toward white; its deep edge is the hue itself


def series(src, k, m):
    """(value, low, high) per bucket; FID, precision and recall are point estimates (low = high = value), distance has class-bootstrap intervals."""
    a = [x[m] for x in R[src][k]]
    if np.ndim(a[0]) == 0: y = np.array(a, float); return y, y, y
    a = np.array(a); return a[:, 0], a[:, 1], a[:, 2]


def style(ax):
    ax.grid(alpha=.25)   # as figures/noise-selection
    for s in ("top", "right"): ax.spines[s].set_visible(False)


def option_c():
    """Figure 6(b): per score, the RANGE it spans in raw units (figures/STYLE.md dumbbell): hollow dot = the lowest 20% of the score, filled dot = the highest 20%
    (mean of the two lowest / two highest of the ten within-class buckets, 100k pool), bar between; for the distance to the nearest training image (with
    95% class-bootstrap intervals on both dots) and FID (point estimates). Drawn at the size it prints in the shared row (pf.NOISE_ROW_BARS_IN x pf.ROW_HEIGHT_IN):
    every font is a pf role at scale 1. Image likelihood is -log p(x): its lowest 20% are the most likely images. Inversion is plotted as stability."""
    from matplotlib.lines import Line2D
    w = max(1, K // 5)   # buckets in the lowest / highest 20%: 2 of 10
    PANELS = [("nn", "Distance to NN")]
    fig, ax = plt.subplots(1, len(PANELS), figsize=(pf.NOISE_ROW_BARS_IN, pf.ROW_HEIGHT_IN), sharey=True, squeeze=False); ax = ax[0]
    for a, (m, title) in zip(ax, PANELS):
        for i, (k, name, c) in enumerate(SC):
            y, lo, hi = series("buckets", k, m)
            ends = []
            for sl in (slice(0, w), slice(K - w, K)):   # lowest 20%, highest 20% of the score
                v = y[sl].mean(); e = np.sqrt((((hi - lo) / 2)[sl] ** 2).sum()) / w   # half-width of the mean of w independent buckets; 0 for a point estimate
                ends.append((v, e))
            (l, el), (h, eh) = ends
            a.plot([l, h], [i, i], "-", color=c, lw=1.6, alpha=.6, zorder=2, solid_capstyle="butt")
            for v, e, filled in ((l, el, False), (h, eh, True)):
                if e: a.errorbar([v], [i], xerr=[[e], [e]], fmt="none", ecolor=c, elinewidth=1, capsize=1.6, zorder=3)   # thin and capped
                a.plot([v], [i], "o", ms=4, mfc=c if filled else "white", mec=c, mew=1.2, zorder=4 if filled else 5)   # the hollow dot on top: its ring stays whole where the two overlap
        a.set_title(title, fontsize=pf.size("title"), fontweight="bold", pad=3)
        lo_, hi_ = a.get_xlim(); a.set_xlim(lo_ - .04 * (hi_ - lo_), hi_ + .06 * (hi_ - lo_))   # air beyond the outermost dot or cap
        style(a); a.grid(axis="y", visible=False)
    ax[0].set_yticks(range(4), [""] * 4); ax[0].set_ylim(3.5, -0.5)   # first score on top; each row is named by its two ends, which carry the score's name
    fig.subplots_adjust(left=.575, right=.96, top=.905, bottom=.14, wspace=.14); fig.canvas.draw()
    for i, (k, name, c) in enumerate(SC):   # the row's legend sits left of the spine, centered on its dumbbell: hollow = first end (bucket 1), filled = last
        y_fig = fig.transFigure.inverted().transform(ax[0].transData.transform((0, i)))[1]
        ax[0].legend(handles=[Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=c, mew=1.2), Line2D([], [], marker="o", ls="", ms=4, color=c)], labels=ENDS[k], loc="center right",
                     bbox_to_anchor=(.555, y_fig), bbox_transform=fig.transFigure, ncol=1, frameon=False, fontsize=pf.size("legend"), handlelength=.5, handletextpad=.3, labelspacing=.25, borderpad=0, borderaxespad=0)
        if i < 3: ax[0].add_artist(ax[0].get_legend())   # a later legend() call replaces the axes' own: keep each row's
    return fig


# HIST_LABEL: set by use() (DEFAULT_HIST_LABEL plus the pool's hist_labels)


def option_d():
    fig = plt.figure(figsize=(pf.TEXT_IN, 5.6))
    outer = fig.add_gridspec(2, 4, height_ratios=[4.4, .8], hspace=.5, wspace=.3, left=.13, right=.975, top=(.915 if INTERIM else .95), bottom=.12)
    pool = np.load(SCORES); x = np.arange(1, K + 1)
    def span(m):   # the point too: a bootstrap interval can sit off it
        parts = [series("buckets", k, m) for k, _, _ in SC]
        return min(np.minimum(y, lo).min() for y, lo, _ in parts), max(np.maximum(y, hi).max() for y, _, hi in parts)
    lim = {m: span(m) for m, _ in METRICS}
    ownlim = lambda k, m: (series("buckets", k, m)[1].min(), series("buckets", k, m)[2].max())   # interim: FID differs in size and bias per score, so each column keeps its own FID range
    for j, (k, name, c) in enumerate(SC):
        inner = outer[0, j].subgridspec(len(METRICS), 1, hspace=.14)
        axes = [fig.add_subplot(inner[0])]; axes += [fig.add_subplot(inner[i], sharex=axes[0]) for i in range(1, len(METRICS))]
        for a, (m, lab) in zip(axes, METRICS):
            y, lo, hi = series("buckets", k, m)
            if m == "nn":
                for xi, l_, h_ in zip(x, lo, hi): a.plot([xi, xi], [l_, h_], color=c, lw=1.0, zorder=2)
            a.plot(x, y, "o-", color=c, lw=1.6, ms=3, zorder=3); style(a); a.set_xticks(TICKS); lo_, hi_ = ownlim(k, m) if (UNEQUAL and m == "fid") else lim[m]; span = hi_ - lo_; a.set_ylim(lo_ - .1 * span, hi_ + .06 * span)   # the lowest dot must not sit on the spine
            if j and not (UNEQUAL and m == "fid"): a.tick_params(labelleft=False)
            if not j: a.set_ylabel("FID ↓" if INTERIM and m == "fid" else lab)
        for a in axes[:-1]: a.tick_params(labelbottom=False)
        axes[0].set_title(name + (f"\n{count_note(k)}" if count_note(k) else ""), fontsize=pf.size("title"), fontweight="bold", pad=4)
        first = ENDS[k][0].replace("weight-sensitive", "weight-\nsensitive") if k == "weight_sensitivity" else ENDS[k][0]   # the longest name wraps inside its column
        axes[-1].set_xlabel(f"Bucket within class\n(1 = {first})" + (f", {K} buckets" if INTERIM else ""))
        h = fig.add_subplot(outer[1, j]); style(h); h.grid(False)
        v = pool[k]; v = -np.log10(v) if k in FLIP else v; pos = bool((v > 0).all()) and k not in FLIP
        h.hist(v, bins=np.logspace(*np.log10(np.percentile(v, [.2, 99.8])), 50) if pos else (np.linspace(*np.percentile(v, [.2, 99.8]), 50) if HIST_CLIP else 50), histtype="step", lw=1.5, color=c)
        h.axvline(np.median(v), color=c, lw=.8, ls=":"); h.set_yticks([])
        if pos: h.set_xscale("log")
        h.set_xlabel(HIST_LABEL.get(k, f"{name} (log)" if pos else f"{name}, −log p(x)"))   # the pool column is −log p up to a constant (t1-pool README), so its values may be negative
        if j == 0:
            h.set_ylabel("noises")
            for a, (m, _) in zip(axes, METRICS): a.yaxis.set_label_coords(-.36 if m == "nn" else -.31, .5)   # one column of y labels as in Figure 6 (the two-line distance label sits one half-line further left)
            h.yaxis.set_label_coords(-.31, .5)
    return fig



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["C", "D"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    pf.setup("cmu")
    use(args.data)
    assert R["n"] == 100_000 and K == 5
    args.output.mkdir(parents=True, exist_ok=True)
    fig = option_c() if args.panel == "C" else option_d()
    pdf = pf.save(fig, args.output / f"{args.name}.pdf")
    if not legacy:
        standardize(pdf)
    plt.close(fig)
