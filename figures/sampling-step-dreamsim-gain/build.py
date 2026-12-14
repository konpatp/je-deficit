"""Build the full-width sampling-step gain figure from retained decile means."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import paper_fonts as pf

PANELS = (
    ('(a) iMF-XL/2', 'iMF-XL/2', (1, 2, 4, 8)),
    ('(b) Shortcut-XL', 'Shortcut-XL', (1, 2, 4, 8)),
    ('(c) SiT-B/2', 'SiT-B/2', (5, 10, 20, 25, 50)),
)
# The Figure 22 purple ramp. Darker lines represent later steps in each sampler.
BASELINE = '#d8c4ff'
PURPLE = ('#a371f7', '#6639ba', '#2e1461')
DENSE_PURPLE = ('#a371f7', '#8053d1', '#6639ba', '#2e1461')


def load():
    with (HERE / 'gain_by_decile.csv').open() as source:
        rows = csv.DictReader(source)
        return {
            (row['model'], int(row['steps']), int(row['decile'])): float(row['dreamsim_decrease'])
            for row in rows
        }


def main():
    data = load()
    pf.setup('cmu')
    plt.rcParams.update({'axes.spines.right': False, 'axes.spines.top': False})
    fig, axes = plt.subplots(1, 3, figsize=(pf.TEXT_IN, 2.23), sharey=True)
    fig.subplots_adjust(left=.097, right=.987, bottom=.229, top=.762, wspace=.135)
    deciles = range(1, 11)
    for ax, (title, model, steps) in zip(axes, PANELS, strict=True):
        colors = (BASELINE, *(PURPLE if len(steps) == 4 else DENSE_PURPLE))
        for n, (step, color) in enumerate(zip(steps, colors, strict=True)):
            ys = [data[model, step, decile] for decile in deciles]
            ax.plot(deciles, ys, color=color, marker='o' if n else None, ms=3.0, lw=1.5,
                    markeredgewidth=0.25, markeredgecolor='#2e1461',
                    label=str(step), solid_capstyle='round', zorder=2 + n)
        ax.set_title(title, loc='left', x=0, y=1.22)
        ax.set(xlim=(.65, 10.35), xticks=(1, 5, 10), ylim=(-.0035, .080),
               yticks=(0, .02, .04, .06, .08))
        ax.grid(axis='y', alpha=.28, lw=.5, zorder=0)
        ax.legend(title=f'{steps[0]}-step baseline', title_fontsize=pf.size('legend'),
                  loc='lower center', bbox_to_anchor=(.50, 1.01),
                  ncol=len(steps), frameon=False, handlelength=1.05, columnspacing=.58,
                  handletextpad=.22, labelspacing=.24, borderpad=0)
    axes[0].set_ylabel('Decrease in DreamSim distance')
    fig.supxlabel('JE decile (1 = lowest)', x=.542, y=.072, fontsize=pf.size('label'))
    pf.save(fig, HERE / 'sampling_step_dreamsim_gain.pdf')


if __name__ == "__main__":
    main()
