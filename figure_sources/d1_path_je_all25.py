"""All 20 matched-path comparisons from portable, measured scalar banks.

From the paper root:
  python figure_sources/d1_path_je_all25.py --output figures
No models, training data, or original cluster paths are required to render.
"""
from pathlib import Path
import argparse
from leaderboard_type import leaderboard_tags, standardize
import json
import string

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
import d1_paper_fonts as pf

# Canvas is the native manuscript text width; all text uses paper-wide roles.
ROWS, COLUMNS, HEIGHT_IN = 4, 5, 6.10
LEFT, RIGHT, BOTTOM, TOP = .090, .994, .067, .955
WSPACE, HSPACE = .12, .54
XLIM, YLIM = (10, 200), (4, 100000)
POINT_COLOR, POINT_AREA, POINT_ALPHA = '#0969da', 1.0, .20
FIT_COLOR = '#57606a'
DISPLAY_NAMES = {
    'raet2i_siglip2': 'RAE-T2I\nSigLIP2',
    'raet2i_webssl': 'RAE-T2I\nWebSSL',
}


def render(data, source, output):
    with np.load(source / 'paths.npz') as bank:
        cohort = leaderboard_tags()
        mask = np.isin(bank['tags'], sorted(cohort))
        tags = bank['tags'][mask].tolist()
        stretch, root = bank['stretch'][mask], bank['root_je'][mask]
    assert len(tags) == 20 and stretch.shape == root.shape == (20, 4999)
    rows = {r['tag']: r for r in data['rows']}
    fig, axes = plt.subplots(ROWS, COLUMNS, figsize=(pf.TEXT_IN, HEIGHT_IN),
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=LEFT, right=RIGHT, bottom=BOTTOM, top=TOP,
                        wspace=WSPACE, hspace=HSPACE)
    for i, (tag, ax) in enumerate(zip(tags, axes.flat)):
        x, y = stretch[i], root[i]
        assert np.all(np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0))
        assert np.all((x >= XLIM[0]) & (x <= XLIM[1]) & (y >= YLIM[0]) & (y <= YLIM[1]))
        ax.scatter(x, y, c=POINT_COLOR, s=POINT_AREA, alpha=POINT_ALPHA,
                   linewidths=0, rasterized=True, zorder=3)
        slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
        grid = np.geomspace(x.min(), x.max(), 80)
        ax.plot(grid, np.exp(intercept) * grid**slope, color=FIT_COLOR,
                linewidth=.85, linestyle=(0, (3, 2)), zorder=4)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set(xlim=XLIM, ylim=YLIM, xticks=[20, 50, 100], yticks=[10, 100, 1000, 10000])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda value, position: {10: '10', 100: '100', 1000: '1k', 10000: '10k'}.get(value, '')))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=[2, 5]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=[]))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which='major', length=2.3, width=.55, pad=2)
        ax.tick_params(which='minor', length=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_linewidth(.6)
        ax.grid(alpha=.22, linewidth=.45)
        ax.set_axisbelow(True)
        title = f"({string.ascii_lowercase[i]}) {DISPLAY_NAMES.get(tag, rows[tag]['name'])}"
        ax.set_title(title, loc='left', pad=5)
        ax.text(.04, .96, f"Spearman {rows[tag]['within_spearman']:.3f}",
                ha='left', va='top', transform=ax.transAxes,
                fontsize=pf.size('annotation'),
                bbox=dict(facecolor='white', edgecolor='none', pad=.8, alpha=.9), zorder=5)
    fig.text(.018, (BOTTOM+TOP)/2, 'All-direction stretch', ha='center', va='center',
             rotation=90, fontsize=pf.size('label'))
    fig.text((LEFT+RIGHT)/2, .015, 'Path stretch', ha='center', va='bottom',
             fontsize=pf.size('label'))
    output.mkdir(parents=True, exist_ok=True)
    pf.save(fig, output / 'd1_path_je.pdf')
    standardize(output / 'd1_path_je.pdf')
    fig.savefig(output / 'd1_path_je.png', dpi=220)
    fig.savefig(output / 'd1_path_je.svg', metadata={'Date': None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE.parent / 'data/d1-path-je-all25/measurements.json')
    parser.add_argument('--output', type=Path, default=HERE.parent / 'figures')
    args = parser.parse_args()
    pf._OTF = HERE / 'fonts'
    pf.FONTS['cmu']['files'] = ['cmunrm.otf', 'cmunbx.otf']
    pf.setup('cmu')
    plt.rcParams['svg.hashsalt'] = 'd1-path-je-all25'
    render(json.loads(args.data.read_text()), args.data.parent, args.output)


if __name__ == '__main__':
    main()
