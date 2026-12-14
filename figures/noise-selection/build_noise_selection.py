"""Redraw within-class JE deciles and JE histograms for unguided models."""
import argparse, csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
# The same bundled CMU faces as the rest of the paper; no system TeX install is required.
from matplotlib import font_manager
for _face in ("cmunrm.otf", "cmunbx.otf"):
    _font = ROOT / "figure_sources/fonts" / _face
    if _font.exists(): font_manager.fontManager.addfont(str(_font))
sys.path.insert(0, str(ROOT / 'tools'))
import paper_fonts as pf
# The SiT histogram in the CSV is a sum over the latent, Eq. 1 uses the mean.
SIT_DIM = 4 * 32 * 32
# Registry-friendly paths; defaults retain the original standalone build command.
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
models = {
    "imf-xl": "iMF-XL/2", "imf-b": "iMF-B/2",
    "sit-b-25": "25 steps, CFG 1", "sit-b-50": "50 steps, CFG 1",
    "biggan": "BigGAN-deep (pixel JE)", "gat-xl": "GAT-XL/2",
    "drifting-b": "Drifting-B", "drifting-l": "Drifting-L",
}
parser.add_argument("--model", choices=[*models, "list"])
args = parser.parse_args()
if args.model == "list":
    for slug, name in models.items():
        print(slug, "SiT-B/2" if slug.startswith("sit-") else "", name)
    sys.exit(0)
selected = models.get(args.model)
DATA = args.data.parent
OUTPUT = args.output
OUTPUT.mkdir(parents=True, exist_ok=True)
rows = defaultdict(list)
for r in csv.DictReader(open(DATA / "deciles.csv")): rows[r["model"]].append(r)
JEZ = np.load(DATA / "je_per_image.npz")
key = lambda n: n.replace(" ", "_").replace(",", "").replace("/", "-").replace("(", "").replace(")", "").replace("ψ", "psi").replace("ω", "omega")
# model -> (family, colour); identical to the artifact page's choices
STYLE = {"iMF-B/2": ("iMF", "#d8c4ff"), "iMF-B/2, ω 8": ("iMF", "#a371f7"), "iMF-XL/2": ("iMF", "#b392f0"), "iMF-XL/2, ω 8": ("iMF", "#4c2889"),
         "BigGAN-deep (pixel JE)": ("GAN", "#fb8f44"), "BigGAN-deep, ψ 0.4": ("GAN", "#bc4c00"), "GAT-XL/2": ("GAN", "#cf222e"), "GAT-XL/2, ψ 0.3": ("GAN", "#82071e"), "GAT-S/2 (ours, 20 ep)": ("GAN", "#ff8182"),
         "Drifting-B": ("Drifting", "#57ab5a"), "Drifting-L": ("Drifting", "#1a7f37")}
MODELS = [m for m in STYLE if m in models.values() and (not selected or m == selected)]
M = {m: dict(fam=STYLE[m][0], c=STYLE[m][1], ds=[float(r["dreamsim_nn"]) for r in rows[m]], precision=[float(r["precision"]) for r in rows[m]],
             fid=[float(r["fid10k"]) for r in rows[m]], je=JEZ[key(m)]) for m in MODELS}
# Jorge's source contains exact histogram bins, not per-image energies. Keep
# those bins intact; its alternative Frobenius-norm histogram is the same bank.
sit_rows = [] if selected in STYLE else list(csv.DictReader(open(DATA / "sit_jorge.csv")))
for bank, label, color in [("b50_cfg1", "50 steps, CFG 1", "#0969da"),
                            ("b50_cfg2", "50 steps, CFG 2", "#053b75"),
                            ("b25_cfg1", "25 steps, CFG 1", "#7eb5e9")]:
    if label not in models.values() or (selected and label != selected):
        continue
    source = [r for r in sit_rows if r["bank"] == bank]
    values = {}
    sit_ds = sorted((r for r in csv.DictReader(open(DATA / "sit_dreamsim_mean_deciles.csv")) if r["bank"] == bank), key=lambda r: int(r["decile"]))
    assert not sit_ds or (len(sit_ds) == 10 and all(int(r["images"]) == 10000 for r in sit_ds)), bank   # CFG 2 (guided variants only) has no per-noise scores yet
    for metric, field in [("dreamsim_nn_median", "ds"), ("precision", "precision"), ("fid_10k", "fid")]:
        if field == "ds" and sit_ds: continue
        deciles = sorted((r for r in source if r["metric"] == metric), key=lambda r: float(r["x"]))
        assert [float(r["x"]) for r in deciles] == list(range(1, 11)), (bank, metric)
        assert all(int(r["images"]) == 10000 for r in deciles), bank
        values[field] = [float(r["value"]) for r in deciles]
    hist = sorted((r for r in source if r["metric"] == "histogram_count" and r["je_convention"] == "je_latent_raw"),
                  key=lambda r: float(r["x_left"]))
    left = np.array([float(r["x_left"]) for r in hist]); right = np.array([float(r["x_right"]) for r in hist])
    counts = np.array([int(r["value"]) for r in hist])
    assert len(hist) == 60 and counts.sum() == 100000 and np.all(left > 0), bank
    assert np.allclose(right[:-1], left[1:], rtol=1e-12), bank
    medians = {float(r["median_x"]) for r in hist}
    assert len(medians) == 1, bank
    if sit_ds: values["ds"] = [float(r["dreamsim_nn_mean"]) for r in sit_ds]
    M[label] = dict(fam="SiT", c=color, **values, hist_edges=np.r_[left, right[-1]] / SIT_DIM,
                    hist_counts=counts, median=medians.pop() / SIT_DIM)
FAMS = [("SiT", "Diffusion"), ("iMF", "One-step diffusion"), ("GAN", "GAN"), ("Drifting", "Drifting")]
if selected:
    FAMS = [(family, title) for family, title in FAMS if family == M[selected]["fam"]]
ROWS = [("ds", "Dist. to NN ↓"),
        ("precision", "precision ↑"), ("fid", "FID-10k ↓"), ("je", "images")]
DEC = [i for i, (k, _) in enumerate(ROWS) if k != "je"]; H = [i for i, (k, _) in enumerate(ROWS) if k == "je"][0]
pf.setup('cmu'); plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
# Compact main-paper layout. All dimensions below are inches at printed text width.
# Keep role fonts and measured values unchanged; remove repeated text and empty bands.
HEIGHT = 3.74
fig = plt.figure(figsize=(pf.TEXT_IN, HEIGHT))
# Three .62in decile panels, .03in row gaps; .38in for shared ticks/label;
# .36in histogram, with only enough bottom margin for its tick labels.
outer = fig.add_gridspec(2, len(FAMS), height_ratios=[2.12, .36],
                        left=.168, right=.965, top=(HEIGHT-.46)/HEIGHT,
                        bottom=.36/HEIGHT, hspace=.35/1.14, wspace=.42)
ax = np.empty((len(ROWS), len(FAMS)), dtype=object)
for j in range(len(FAMS)):
    inner = outer[0, j].subgridspec(len(DEC), 1, hspace=.10/.64)
    for r, i in enumerate(DEC): ax[i, j] = fig.add_subplot(inner[r], sharex=ax[DEC[0], j] if r else None)
    ax[H, j] = fig.add_subplot(outer[1, j])
legend_artists = []
x = np.arange(1, 11)
for j, (fam, title) in enumerate(FAMS):
    ms = [(n, v) for n, v in M.items() if v["fam"] == fam]
    bounds = ax[0, j].get_position(); center = (bounds.x0+bounds.x1)/2
    fig.text(center, (HEIGHT-.02)/HEIGHT, title, ha="center", va="top",
             fontsize=pf.size("title"), fontweight=pf.weight("title"))
    if fam != "SiT":
        allje = np.concatenate([v["je"] for _, v in ms]); bins = np.logspace(*np.log10(np.percentile(allje, [0.2, 99.8])), 50)
    for n, v in ms:
        if "hist_counts" in v:
            ax[H, j].stairs(v["hist_counts"], v["hist_edges"], lw=1.5, color=v["c"])
            median = v["median"]
        else:
            ax[H, j].hist(v["je"], bins=bins, histtype="step", lw=1.5, color=v["c"])
            median = np.median(v["je"])
        ax[H, j].axvline(median, color=v["c"], lw=.8, ls=":")
        for i in DEC:
            k = ROWS[i][0]
            lab = n if i == 0 else None
            ax[i, j].plot(x, v[k], "o-", color=v["c"], lw=1.6, ms=3, label=lab)
    ax[H, j].set_xscale("log"); ax[H, j].set_yticks([])
    ax[H, j].set_xlabel("per-image JE (log)", labelpad=1)   # every histogram labelled (reviewer 11-16)
    if fam == "SiT":
        # Match the central-range view used for the other families. Retain every
        # source bin, including the sparse high-energy tail, in the data files.
        bounds = []
        for _, v in ms:
            cdf = np.cumsum(v["hist_counts"]) / v["hist_counts"].sum()
            bounds.append((v["hist_edges"][np.searchsorted(cdf, .002)],
                           v["hist_edges"][np.searchsorted(cdf, .998) + 1]))
        ax[H, j].set_xlim(min(lo for lo, hi in bounds), max(hi for lo, hi in bounds))
    lo, hi = ax[H, j].get_xlim()
    powers = list(range(int(np.ceil(np.log10(lo))), int(np.floor(np.log10(hi)))+1))
    stride = max(1, int(np.ceil(len(powers)/3)))
    if powers: ax[H, j].set_xticks([10.**p for p in powers[::stride]])
    ax[H, j].set_xlim(lo, hi)
    # One horizontal legend row, with SiT's model name IN the legend.
    # CFG=1 and pixel-JE qualifications remain explicit in the unchanged caption.
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, DrawingArea
    from matplotlib.lines import Line2D
    handles, names = ax[0, j].get_legend_handles_labels()
    pieces = []
    if fam == "SiT":
        pieces.append(TextArea("SiT-B/2 steps:", textprops={"fontsize": pf.size("legend")}))
        names = [name.split()[0] for name in names]
    elif fam == "GAN" and not selected:
        names = [name.replace(" (pixel JE)", "") for name in names]
    for handle, name in zip(handles, names):
        swatch = DrawingArea(7, pf.size("legend"), 0, 0)
        swatch.add_artist(Line2D([0, 7], [pf.size("legend")/2]*2,
                                color=handle.get_color(), lw=1.6))
        swatch.add_artist(Line2D([3.5], [pf.size("legend")/2],
                                color=handle.get_color(), marker="o", ms=3))
        pieces.append(HPacker(children=[swatch, TextArea(name, textprops={"fontsize": pf.size("legend")})],
                              align="center", pad=0, sep=1.5))
    from matplotlib.offsetbox import VPacker

    entries = [x for x in pieces if isinstance(x, HPacker)]; head = [x for x in pieces if not isinstance(x, HPacker)]
    stack = VPacker(children=entries, align="left", pad=0, sep=1.2)
    packed = HPacker(children=head + [stack], align="center", pad=0, sep=3) if head else stack
    legend = AnchoredOffsetbox(loc="upper center", child=packed, frameon=False,
                             bbox_to_anchor=(center, (HEIGHT-.19)/HEIGHT),
                             bbox_transform=fig.transFigure, borderpad=0, pad=0)
    fig.add_artist(legend); legend_artists.append(legend)
    for i in DEC:
        ax[i, j].set_xticks([1, 5, 10]); ax[i, j].grid(alpha=.25)
        if i != DEC[-1]: ax[i, j].tick_params(labelbottom=False)
    ax[DEC[-1], j].set_xlabel("")
for i, (_, lab) in enumerate(ROWS):
    ax[i, 0].set_ylabel(lab, rotation=0,
                         ha="right", va="center")
    ax[i, 0].yaxis.set_label_coords(-.08 if selected else -.30, .5)
for i in DEC:   # pad every decile panel (8% below, 7% above its data span): the lowest dot must not sit on the spine
    for j in range(len(FAMS)):
        ys = [y for ln in ax[i, j].get_lines() for y in ln.get_ydata()]
        if ys:
            lo, hi = min(ys), max(ys); ax[i, j].set_ylim(lo - .08 * (hi - lo), hi + .07 * (hi - lo))
center = (ax[0, 0].get_position().x0 + ax[0, -1].get_position().x1)/2
decile_label = fig.text(center, .86/HEIGHT, "JE decile within class (1 = lowest-JE noises)",
                        ha="center", va="center", fontsize=pf.size("label"))
if selected:
    pdf = OUTPUT / f"{args.model}.pdf"
    pf.save(fig, pdf)
    table = pdf.with_suffix(".csv")
    values = M[selected]
    with table.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["decile", "dreamsim_nn", "precision", "fid10k"])
        writer.writerows(zip(x, values["ds"], values["precision"], values["fid"], strict=True))
    print(f"Saved {pdf} and {table}")
else:
    pf.save(fig, OUTPUT / "noise_selection_arxiv.pdf")
