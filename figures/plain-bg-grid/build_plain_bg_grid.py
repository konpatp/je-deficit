"""Place each class’s six selected images per score and outline the blind judgments."""
import argparse
import io
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools")); import paper_fonts as pf
pf.setup()
PLAIN_EDGE = (("white", 1.0), ("black", 0.5))


def figure(data):
    spec = json.loads((data / "groups.json").read_text())
    groups = spec["groups"]
    height = 7.869
    sel = json.load(open(data / "selection.json")); calls = json.load(open(data / "judgments_blind.json"))
    names = json.load(open(data / "classes.json")); archive = zipfile.ZipFile(data / "images.zip")
    order = sorted(sel, key=int)
    blocks = [order[:5], order[5:]]
    W, MG, TG, CG, RG, BG = pf.TEXT_IN, .02, .012, .07, .07, .22
    LAB, HEAD, CNT = (1.0, .32, .16)
    nc, ng, nb = 5, len(groups), len(blocks)
    room = height
    tile = min((W - 2 * MG - LAB - (nc - 1) * CG - nc * 2 * TG) / (3 * nc),
               (room - 2 * MG - nb * HEAD - (nb - 1) * BG - nb * ng * (TG + CNT + RG) + nb * RG) / (2 * ng * nb))
    colw = 3 * tile + 2 * TG
    if height:  # Spread the spare room evenly across row gaps.
        RG += (height - (2 * MG + nb * (HEAD + ng * (2 * tile + TG + CNT + RG) - RG) + (nb - 1) * BG)) / (nb * (ng - 1) + (nb - 1))
    rowh = 2 * tile + TG + CNT + RG; blockh = HEAD + ng * rowh - RG
    H = 2 * MG + nb * blockh + (nb - 1) * BG
    CG = (W - 2 * MG - LAB - nc * colw) / (nc - 1)   # spread the columns over the width the tiles leave free
    fig = plt.figure(figsize=(W, H)); fx = lambda v: v / W; fy = lambda v: v / H
    for b, classes in enumerate(blocks):
        btop = H - MG - b * (blockh + BG)
        for c, cls in enumerate(classes):   # class names over their columns
            x0 = MG + LAB + c * (colw + CG)
            fig.text(fx(x0 + colw / 2), fy(btop), names[cls], ha="center", va="top", fontsize=9, fontweight="bold")
        for g, (title, colour) in enumerate(groups):
            top = btop - HEAD - g * rowh; mid = top - tile - TG / 2
            fig.add_artist(matplotlib.patches.Rectangle((fx(MG), fy(mid - tile)), fx(.035), fy(2 * tile + TG), color=colour, lw=0, transform=fig.transFigure))
            fig.text(fx(MG + .075), fy(mid), title, ha="left", va="center", fontsize=9, linespacing=1.12)
            for c, cls in enumerate(classes):
                x0 = MG + LAB + c * (colw + CG)
                for j, i in enumerate(sel[cls][g]):
                    ax = fig.add_axes([fx(x0 + (j % 3) * (tile + TG)), fy(top - (j // 3 + 1) * tile - (j // 3) * TG), fx(tile), fy(tile)]); ax.set_axis_off()
                    ax.imshow(np.asarray(Image.open(io.BytesIO(archive.read(f"{i:06d}.webp"))).convert("RGB")), interpolation="none", aspect="equal")
                    if calls[cls][g][j] == "1":   # judged plain: bands drawn inside the tile, so the layout does not move
                        inset = 0.0
                        for edge, width in PLAIN_EDGE:
                            d = (inset + width / 2) / (tile * 72)
                            ax.add_patch(matplotlib.patches.Rectangle((d, d), 1 - 2 * d, 1 - 2 * d, transform=ax.transAxes, fill=False,
                                                                      edgecolor=edge, lw=width, joinstyle="miter", clip_on=True))
                            inset += width
                n = calls[cls][g].count("1")
                fig.text(fx(x0 + colw / 2), fy(top - 2 * tile - TG - .015), f"plain {n}/6", ha="center", va="top",
                         fontsize=9, color="#1b2030" if n else "#8c959f")
    return fig, tile


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not shutil.which("gs"):
        parser.error("Install Ghostscript (gs) to build the plain-background grids.")
    args.output.mkdir(parents=True, exist_ok=True)
    fig, _ = figure(args.data)
    pdf = args.output / "plain-grid.pdf"
    pf.save(fig, pdf, transparent=True)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "dct.pdf"
        subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.5", "-dAutoFilterColorImages=false",
                        "-dColorImageFilter=/DCTEncode", "-dJPEGQ=92", "-dDownsampleColorImages=false", f"-sOutputFile={out}", str(pdf)], check=True)
        out.replace(pdf)
