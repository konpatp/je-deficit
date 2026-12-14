"""Show six examples from each tail. Numbers average all sixteen selected noises."""
import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools")); import paper_fonts as pf
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.unicode_minus": False})
pf.setup()
CLASSES = {207: ("golden_retriever", "Golden retriever"), 90: ("lorikeet", "Lorikeet"), 409: ("analog_clock", "Analog clock"), 181: ("bedlington_terrier", "Bedlington terrier")}   # the unguided setting has only the first two
# (key, pool column, (title of the 16 lowest values, title of the 16 highest values)); in the pool every column is "higher = more of the score's name",
# except that low negative log density = likely and low inversion instability = stable, so those two titles name the property of the LOW end.
SCORES = [("je", "je", ("Lowest-JE noises", "Highest-JE noises")),
          ("weight_sensitivity", "weight_sensitivity", ("Least weight-sensitive noises", "Most weight-sensitive noises")),
          ("likelihood", "negative_log_density", ("Most likely images", "Least likely images")),
          ("stability", "inversion_instability", ("Most stable inversions", "Least stable inversions"))]   # figures/STYLE.md: name the noises, never "lowest/highest <score>"
def groups():
    return [(f"{key}_{side}", titles[i]) for key, _, titles in SCORES for i, side in enumerate(("low", "high"))]


LABEL_LINES = {t: t.replace(" noises", "\nnoises") for _, _, ts in SCORES for t in ts}   # the row labels wrap at the label column's width
LABEL_LINES.update({"Least weight-sensitive noises": "Least weight-\nsensitive noises", "Most weight-sensitive noises": "Most weight-\nsensitive noises",
                    "Most likely images": "Most likely\nimages", "Least likely images": "Least likely\nimages", "Most stable inversions": "Most stable\ninversions", "Least stable inversions": "Least stable\ninversions"})


def onepage():
    cols, rows, max_height = 3, 2, 7.7
    data = HERE.parent / "figures/score-picks/data-cfg2"
    archive = zipfile.ZipFile(data / "images.zip")
    sel = {}
    for r in csv.DictReader(open(data / "selection.csv")): sel.setdefault((int(r["cls"]), r["group"]), []).append(r)
    classes = sorted({c for c, _ in sel}, key=list(CLASSES).index)
    W, LAB, CG, TG2, NUMH, RG, HEAD, MG = pf.TEXT_IN, .98, .12, .012, .12, .055, .26, .02
    nc, ng = len(classes), len(groups())
    tile = min(((W - 2 * MG - LAB - (nc - 1) * CG) / nc - (cols - 1) * TG2) / cols,
               (max_height - 2 * MG - HEAD - ng * (NUMH + RG) - ng * (rows - 1) * TG2) / (ng * rows))
    colw = cols * tile + (cols - 1) * TG2; rowh = NUMH + rows * tile + (rows - 1) * TG2 + RG
    H = 2 * MG + HEAD + ng * rowh
    fig = plt.figure(figsize=(W, H)); fx = lambda inch: inch / W; fy = lambda inch: inch / H
    CG = (W - 2 * MG - LAB - nc * colw) / (nc - 1)   # spread the columns over the width the tiles leave free
    x0 = MG + LAB
    HUE = {"je": "#0969da", "weight_sensitivity": "#eb6834", "likelihood": "#cf222e", "stability": "#d19a14"}
    fig.text(fx(MG), fy(H - MG - HEAD), "avg. NN distance", ha="left", va="top", fontsize=pf.size("annotation"), color="#57606a")
    for c, cls in enumerate(classes):
        gx = x0 + c * (colw + CG)
        last = c == nc - 1   # a class name wider than its column is right-aligned at the figure edge
        fig.text(fx(gx + (colw if last else colw / 2)), fy(H - MG), CLASSES[cls][1], ha="right" if last else "center", va="top", fontsize=pf.size("title"), fontweight="bold")
        for n, (key, title) in enumerate(groups()):
            top = H - MG - HEAD - n * rowh
            rws = sel[(cls, key)]; assert len(rws) == 16, (cls, key, len(rws))
            mean = np.mean([float(r["dreamsim_nn"]) for r in rws])
            fig.text(fx(gx + colw), fy(top), f"{mean:.3f}", ha="right", va="top", fontsize=pf.size("annotation"), color="#57606a")
            for i, r in enumerate(rws[: cols * rows]):
                ax = fig.add_axes([fx(gx + (i % cols) * (tile + TG2)), fy(top - NUMH - (i // cols + 1) * tile - (i // cols) * TG2), tile / W, tile / H]); ax.set_axis_off()
                ax.imshow(np.asarray(Image.open(io.BytesIO(archive.read(f"{int(r['noise_id']):06d}.webp"))).convert("RGB")), interpolation="none", aspect="equal")
    for n, (key, title) in enumerate(groups()):   # row labels: the group's name, with the score's colour as a bar
        top = H - MG - HEAD - n * rowh; mid = top - NUMH - (rows * tile + (rows - 1) * TG2) / 2
        fig.add_artist(matplotlib.patches.Rectangle((fx(MG), fy(mid - (rows * tile) / 2)), fx(.035), fy(rows * tile + (rows - 1) * TG2), color=HUE[key.rsplit("_", 1)[0]], transform=fig.transFigure, lw=0))
        fig.text(fx(MG + .075), fy(mid), LABEL_LINES.get(title, title), ha="left", va="center", fontsize=pf.size("label"), linespacing=1.12)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pf.save(onepage(), args.output / "score_picks_cfg2_onepage_3x2.pdf", transparent=True)
