"""Draw the nine classes using the original low- and high-energy selections."""
import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import paper_fonts as pf  # noqa: E402


LOW, HIGH = ("#5B84D6", "#2C4F9E"), ("#DD8A60", "#A8461C")     # smooth end blue, sharp end coral (as precision / recall)
IMG_IN, GAP_IN, SEP_IN, HEAD_IN = 0.69, 0.045, 0.20, 0.30
LABEL_IN = pf.TEXT_IN - (8 * IMG_IN + 6 * GAP_IN + SEP_IN)   # the figure is drawn at exactly the text width
ROW_GAP_IN = 0.045



def draw():
    rows = json.loads((HERE / "picks.json").read_text())["rows"]
    assert len(rows) == 9 and all(len(r["low"]) == len(r["high"]) == 4 for r in rows)
    width = LABEL_IN + 8 * IMG_IN + 6 * GAP_IN + SEP_IN
    height = HEAD_IN + 9 * IMG_IN + 8 * ROW_GAP_IN
    fig = plt.figure(figsize=(width, height))
    x_of = lambda inches: inches / width
    y_of = lambda inches: inches / height
    for i, row in enumerate(rows):
        top = height - HEAD_IN - i * (IMG_IN + ROW_GAP_IN)
        fig.text(x_of(LABEL_IN - .08), y_of(top - IMG_IN / 2), row["name"],
                 ha="right", va="center", fontsize=pf.size("label"), color="#1B2030")
        for side, hue in (("low", LOW), ("high", HIGH)):
            start = LABEL_IN + (0 if side == "low" else 4 * IMG_IN + 3 * GAP_IN + SEP_IN)
            for j, entry in enumerate(row[side]):
                ax = fig.add_axes([x_of(start + j * (IMG_IN + GAP_IN)), y_of(top - IMG_IN),
                                   x_of(IMG_IN), y_of(IMG_IN)])
                ax.imshow(np.asarray(Image.open(HERE / entry["file"]).convert("RGB")),
                          interpolation="none", aspect="equal")
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
    for side, hue, title in (("low", LOW, "Lowest-JE noises"), ("high", HIGH, "Highest-JE noises")):
        start = LABEL_IN + (0 if side == "low" else 4 * IMG_IN + 3 * GAP_IN + SEP_IN)
        span = 4 * IMG_IN + 3 * GAP_IN
        fig.text(x_of(start + span / 2), y_of(height - .10), title, ha="center", va="center",
                 fontsize=pf.size("title"), fontweight=pf.weight("title"), color=hue[1])
        fig.add_artist(plt.Line2D([x_of(start), x_of(start + span)], [y_of(height - .21)] * 2,
                                  color=hue[0], linewidth=1.6, solid_capstyle="butt"))
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pf.setup()
    pf.save(draw(), args.output / "je_extremes.pdf")
