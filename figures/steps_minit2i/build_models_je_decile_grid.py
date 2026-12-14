"""Redraw lock-in time from chart-transcribed decile means, with uncertainties in the data file."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools")); import paper_fonts as pf
SERIES = {"MiniT2I-B/16, GenEval": ("#2a63c9", "GenEval"), "MiniT2I-B/16, class names": ("#8db6e9", "classes"),
          "SiT-XL/2": ("#9b87e0", None), "JiT-L/16": ("#c8402f", "L/16"), "JiT-B/16": ("#eda16b", "B/16")}
COLS = [("MiniT2I-B/16", ["MiniT2I-B/16, GenEval", "MiniT2I-B/16, class names"], "prompt", .02),
        ("SiT-XL/2", ["SiT-XL/2"], "class", .01), ("JiT", ["JiT-L/16", "JiT-B/16"], "class", .01)]   # last: the y tick step
ROWS = [("raw", "Lock-in time $t$"), ("adjusted", "Lock-in time $t$,\nimage statistics\nremoved")]


def figure():
    pf.setup()
    vals = {(v["panel"], v["series"]): v["value"] for v in json.loads((HERE / "data/models_je_decile_values.json").read_text())["values"]}
    fig, axes = plt.subplots(2, 3, figsize=(pf.COLUMN_IN, 2.05), sharex=True)   # the original's height: the figure sits in the text ([H]), so a taller one moves the columns
    fig.subplots_adjust(left=.225, right=.975, top=.9, bottom=.18, wspace=.5, hspace=.3)
    for i, (row, ylabel) in enumerate(ROWS):
        for j, (title, series, within, step) in enumerate(COLS):
            ax = axes[i, j]
            for s in series:
                colour, key = SERIES[s]
                ax.plot(range(1, 11), vals[(row, s)], "o-", color=colour, lw=1.3, ms=2.6, label=key)
            ax.set_xticks([1, 5, 10]); ax.grid(alpha=.25, lw=.5)
            for sp in ("top", "right"): ax.spines[sp].set_visible(False)
            ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step)); ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))   # ticks ON the printed values
            if i == 0:
                ax.set_title(title, fontsize=pf.size("title"), fontweight=pf.weight("title"), pad=4)
                if len(series) > 1:
                    ax.legend(frameon=False, fontsize=pf.size("legend"), handlelength=.8, handletextpad=.3, borderpad=.1, borderaxespad=0, labelspacing=.2,
                              loc="center left" if j == 0 else "upper right", bbox_to_anchor=(.02, .5) if j == 0 else None)
            if j == 0: ax.set_ylabel(ylabel)
            if i == 1: ax.set_xlabel("JE decile")   # ranked within each prompt or class: the caption says so
    fig.align_ylabels(axes[:, 0])
    return fig


if __name__ == "__main__":
    fig = figure()
    print(pf.save(fig, HERE / "lockin_je_deciles.pdf"))
