"""BigGAN-deep truncation as two steps (appendix figure).

E40's 10,000 paired identities per cell: A normal noise + default batch-norm -> C truncated noise (psi 0.4) + default
batch-norm (pure noise selection) -> D the same truncated noise + the truncation batch-norm (the official psi = 0.4).
Top: median pixel JE relative to A, precision (k = 3), mean DreamSim distance to the nearest ImageNet-train image, with
95% paired bootstrap intervals over identities where per-image values exist. Bottom: two classes from the truncation
gallery, same noises in each column. Data: data/per_image.csv (DreamSim + JE per identity; images replayed exactly from
E40, min feature cosine 1.000000), data/e40-precision.json, data/gallery/.
    python figures/biggan-trunc-steps/build_biggan_trunc_steps.py   -> figures/biggan_trunc_steps.pdf
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import paper_fonts as pf
import paper_style as ps
pf.setup()
STEPS = [("A", "normal\nnoise"), ("C", "truncated\nnoise"), ("D", "+ truncation\nbatch-norm")]
COL = ["#8c959f", "#1a7f37", "#0969da"]
rows = list(csv.DictReader(open(HERE / "data/per_image.csv")))
by = {c: sorted([r for r in rows if r["cell"] == c], key=lambda r: int(r["identity"])) for c, _ in STEPS}
je = {c: np.array([float(r["je_pixel"]) for r in by[c]]) for c in by}
ds = {c: np.array([float(r["dreamsim_nn"]) for r in by[c]]) for c in by}
prec = json.loads((HERE / "data/e40-precision.json").read_text())
rng = np.random.default_rng(20261114); B = 2000; n = len(je["A"]); idx = rng.integers(0, n, (B, n))
def ci(f):
    v = np.array([f(i) for i in idx]); return np.percentile(v, [2.5, 97.5])
je_rel = {c: np.median(je[c]) / np.median(je["A"]) for c in je}
je_ci = {c: ci(lambda i: np.median(je[c][i]) / np.median(je["A"][i])) for c in je}
ds_m = {c: ds[c].mean() for c in ds}; ds_ci = {c: ci(lambda i: ds[c][i].mean()) for c in ds}
qual = json.loads((HERE / "data/e40-quality.json").read_text())["cells"]
def original():
    # one 3 x 3 grid: JE (two rows tall) at left; precision and distance on top, recall under precision and FID-10k under distance; the gallery below
    fig = plt.figure(figsize=(pf.TEXT_IN, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[2, .78], hspace=.5, wspace=.42, left=.085, right=.99, top=.955, bottom=.02)
    col1 = gs[0, 1].subgridspec(2, 1, hspace=.32); col2 = gs[0, 2].subgridspec(2, 1, hspace=.32)   # precision/recall and distance/FID-10k: step labels only on the lower panel
    x = np.arange(3); labels = [s for _, s in STEPS]
    panels = [("median Jacobian energy\n(relative to normal noise)", [je_rel[c] for c, _ in STEPS], [je_ci[c] for c, _ in STEPS]),
              ("precision", [prec[c]["precision"] for c, _ in STEPS], None),
              (pf.DIST_NN_2LINE, [ds_m[c] for c, _ in STEPS], [ds_ci[c] for c, _ in STEPS])]
    panels += [("recall", [qual[c]["recall"] for c, _ in STEPS], None), ("FID-10k", [qual[c]["fid10k"] for c, _ in STEPS], None)]   # E40 result.json cells A, C, D; no intervals in the source
    SLOT = [gs[0, 0], col1[0], col2[0], col1[1], col2[1]]   # the Jacobian-energy panel is as tall as the 2 x 2 block
    for k, (lab, vals, cis) in enumerate(panels):
        ax = fig.add_subplot(SLOT[k])
        ax.plot(x, vals, "-", color="#57606a", lw=1.0, zorder=1)
        for i in range(3):
            if cis is not None:
                ax.plot([i, i], cis[i], color=COL[i], lw=1.6, zorder=2)
            ax.scatter(i, vals[i], s=30, color=COL[i], zorder=3, edgecolor="none")
        ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel(lab); ax.grid(alpha=.25, lw=.5); ax.set_xlim(-.4, 2.4)
        if k in (1, 2): ax.tick_params(labelbottom=False)   # precision and distance share their step labels with recall and FID-10k below
        pts = list(vals) + ([v for c in cis for v in c] if cis is not None else []); lo, hi = min(pts), max(pts); span = hi - lo
        ax.set_ylim(lo - .08 * span, hi + .06 * span)       # the lowest dot must not sit on the spine
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        if k == 0: ax.axhline(1, color="#8c959f", lw=.6, ls=(0, (2, 2)), zorder=0)
    # image strip: two classes, three images each, same noises across columns
    cat = json.loads((HERE / "data/gallery/catalog.json").read_text())["images"]
    CELLS = ["normal", "trunc-defaultbn", "trunc-official"]; CLASSES = [258, 967]; PICK = [0, 1, 2]   # Samoyed, espresso
    for k, cell in enumerate(CELLS):
        sub = gs[1, k].subgridspec(2, 3, wspace=.03, hspace=.03)
        for r, cls in enumerate(CLASSES):
            for j, ix in enumerate:
                im = next(e for e in cat if e["class"] == cls and e["cell"] == cell and e["index"] == ix)
                a = fig.add_subplot(sub[r, j]); a.imshow(Image.open(HERE / "data/gallery" / im["src"]).convert("RGB")); a.axis("off")
                if r == 0 and j == 1: a.set_title(labels[k].replace("\n", " "), fontsize=pf.size("label"), color=COL[k])
    return fig


def compact(bars=False, letters=False, colors=COL):
    """Variant `compact`: one block of six small panels (five metrics + the colour key) beside a
    block of images, ~2.2 in tall at the full text width. The three steps keep their colours (gray / green / blue) instead of repeating x tick labels five
    times; each image column header carries the same colour. Images are drawn at their 256 px (interpolation 'none') on exact-size tiles.
    Variant `bars`: the three steps are separate conditions,
    so each is a bar from 0 in its colour, with thin 95% whiskers on JE and distance only; no connecting line."""
    W, T, TG = pf.TEXT_IN, .45, .02                                    # figure width; tile edge and tile gap (inches)
    SG, CG, HEAD = .10, .06, .30                                       # gap between step groups, between the two classes, header height
    BW = 6 * T + 3 * TG + 2 * SG                                       # image block: three steps x two tiles wide
    BH = 4 * T + 2 * TG + CG
    H = HEAD + BH + .02
    fig = plt.figure(figsize=(W, H))
    left, right = .052, (W - BW - .24) / W                              # panel block spans [left, right] of the figure width
    gs = fig.add_gridspec(2, 3, left=left, right=right, top=1 - .33 / H, bottom=(.09 if bars else .03) / H, wspace=(.78 if letters else .62), hspace=.78)   # bars: room for the 0 tick
    x = np.arange(3)
    titles = [("Jacobian energy\n(relative to normal)", [je_rel[c] for c, _ in STEPS], [je_ci[c] for c, _ in STEPS]),
              ("precision ↑", [prec[c]["precision"] for c, _ in STEPS], None),
              ("recall ↑", [qual[c]["recall"] for c, _ in STEPS], None),
              ("Distance to NN ↓\n(DreamSim)", [ds_m[c] for c, _ in STEPS], [ds_ci[c] for c, _ in STEPS]),
              ("FID-10k ↓", [qual[c]["fid10k"] for c, _ in STEPS], None)]
    panels = []
    for k, (lab, vals, cis) in enumerate(titles):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        if bars:   # separate conditions: bars from 0, honest heights; whiskers only where intervals exist
            ax.bar(x, vals, width=.68, color=colors, edgecolor="none", zorder=2)
            if cis is not None:
                for i in range(3):
                    if cis[i][1] - cis[i][0] <= 0: continue   # the reference itself (JE of normal noise is 1 by definition)
                    ax.plot([i, i], cis[i], color="#24292f", lw=.7, zorder=3)
                    for y in cis[i]: ax.plot([i - .1, i + .1], [y, y], color="#24292f", lw=.7, zorder=3)
        else:
            ax.plot(x, vals, "-", color="#57606a", lw=1.0, zorder=1)
            for i in range(3):
                if cis is not None: ax.plot([i, i], cis[i], color=colors[i], lw=1.6, zorder=2)
                ax.scatter(i, vals[i], s=22, color=colors[i], zorder=3, edgecolor="none")
        ax.set_title(lab, fontsize=pf.size("label"), loc="left", pad=5, linespacing=1.05); panels.append(ax)
        ax.set_xticks([]); ax.set_xlim(-.55, 2.55) if bars else ax.set_xlim(-.4, 2.4); ax.grid(axis="y", alpha=.25, lw=.5)
        pts = list(vals) + ([v for c in cis for v in c] if cis is not None else []); lo, hi = min(pts), max(pts); span = hi - lo
        ax.set_ylim(0, hi * 1.08) if bars else ax.set_ylim(lo - .12 * span, hi + .10 * span)
        for sp in ("top", "right", "bottom"): ax.spines[sp].set_visible(False)
        ax.tick_params(axis="x", length=0)
        if k == 0: ax.axhline(1, color="#8c959f", lw=.6, ls=(0, (2, 2)), zorder=0)
    key = fig.add_subplot(gs[1, 2]); key.axis("off")                    # the colour key fills the sixth cell
    for i, (_, lab) in enumerate(STEPS):
        yy = .86 - i * .36
        key.scatter([.03], [yy], s=30 if bars else 22, color=colors[i], marker="s" if bars else "o", transform=key.transAxes, clip_on=False)
        key.text(.12, yy, lab.replace("\n", " ").replace("+ truncation batch-norm", "+ truncation\nbatch-norm"), transform=key.transAxes, va="center", fontsize=pf.size("legend"), color="#24292f", linespacing=1.0)
    cat = json.loads((HERE / "data/gallery/catalog.json").read_text())["images"]
    CELLS = ["normal", "trunc-defaultbn", "trunc-official"]; CLASSES = [258, 967]   # Samoyed, espresso; the same four noises (0 to 3) in every column
    x0 = (W - BW - .01)
    for k, cell in enumerate(CELLS):
        gx = x0 + k * (2 * T + TG + SG)
        fig.text((gx + T + TG / 2) / W, 1 - (HEAD - .04) / H, STEPS[k][1].replace("\n", " ").replace("+ truncation batch-norm", "+ truncation\nbatch-norm") if k == 2 else STEPS[k][1].replace("\n", " "), ha="center", va="bottom",
                 fontsize=pf.size("label"), fontweight="bold", color=colors[k], linespacing=1.0)
        for r, cls in enumerate(CLASSES):
            for j in range(4):
                im = next(e for e in cat if e["class"] == cls and e["cell"] == cell and e["index"] == j)
                top = HEAD + r * (2 * T + TG + CG) + (j // 2) * (T + TG)
                a = fig.add_axes([(gx + (j % 2) * (T + TG)) / W, 1 - (top + T) / H, T / W, T / H]); a.axis("off")
                a.imshow(Image.open(HERE / "data/gallery" / im["src"]).convert("RGB"), interpolation="none", aspect="equal")
    if letters:   # variant `lettered`: bold (a) to (f), the caption refers to them
        fig.canvas.draw(); r = fig.canvas.get_renderer(); to_fig = fig.transFigure.inverted().transform
        for k, ax in enumerate(panels):   # the letter takes the title's top-left corner and the title moves right of it
            tb = ax._left_title.get_window_extent(r); lab = ax._left_title.get_text(); ax.set_title("", loc="left")
            letter = fig.text(*to_fig((tb.x0, tb.y1)), f"({'abcde'[k]})", ha="left", va="top", fontsize=pf.size("label"), fontweight="bold")
            shift = letter.get_window_extent(r).width + .3 * pf.size("label") * fig.dpi / 72
            fig.text(*to_fig((tb.x0 + shift, tb.y1)), lab, ha="left", va="top", fontsize=pf.size("label"), linespacing=1.05)
        fig.text(x0 / W - .006, 1 - (HEAD - .04) / H, "(f)", ha="right", va="bottom", fontsize=pf.size("label"), fontweight="bold")   # the image block
    return fig


VARIANTS = {"original": original, "compact": compact, "bars": lambda: compact(bars=True),
            "lettered": lambda: compact(bars=True, letters=True),
            "lettered-paper-palette": lambda: compact(
                bars=True, letters=True, colors=[ps.BLUE[0], ps.CORAL[0], ps.VIOLET[0]])}
CHOSEN = "original"   # the paper asset until the writer proposes the swap


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", nargs="*", choices=list(VARIANTS)); args = ap.parse_args()
    out = HERE / "variants"; out.mkdir(exist_ok=True)
    for name in args.variant or [CHOSEN]:
        fig = VARIANTS[name]()
        if args.variant:
            pf.save(fig, out / f"biggan_trunc_steps_{name}.pdf"); fig.savefig(out / f"biggan_trunc_steps_{name}.png", dpi=300)
        else:
            pf.save(fig, HERE.parent / "biggan_trunc_steps.pdf"); fig.savefig(HERE / "biggan_trunc_steps.png", dpi=200)
        plt.close(fig)
    print({c: (round(je_rel[c], 3), round(ds_m[c], 4)) for c in je_rel})
