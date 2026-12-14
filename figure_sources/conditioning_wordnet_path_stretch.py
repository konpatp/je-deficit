"""Appendix D.3 figure (fig:app-wordnet-path-stretch): path stretch on pixels against median JE and FID for every
conditioning hierarchy of the main-text conditioning figure and Appendix D.4 (WordNet, permuted labels, MAE, iBOT-L,
DINOv2-L), one point per cut; cut 1 is the shared unconditional root.

x: path stretch on pixels per hierarchy and cut (data/conditioning-path-stretch-on-pixels.json).
y: median generator JE per output dimension on 100,000 noises and FID on 50,000 samples
   (data/conditioning-representations-100k.json, the same run as the main-text figure and Appendix D.4).

Render with: python make_figures.py wordnet-path-stretch
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'tools'))
import paper_fonts as pf

ASSET_STEM = 'conditioning_endpoint_je_median_d3'
WIDTH, HEIGHT = pf.COLUMN_IN, 1.95
AXES_IN = [(0.40, 0.30, 1.20, 1.08), (2.05, 0.30, 1.20, 1.08)]
CUTS = [1, 25, 115, 252, 589, 1000]
ROOT_COLOR = '#24292f'
# The colors and labels of the Appendix D.4 figure (conditioning_representations_100k.py STYLES).
STYLES = [('wordnet', 'WordNet', '#0969da'), ('permuted', 'Random', '#fb8f44'), ('mae', 'MAE', '#bd345c'),
          ('ibot', 'iBOT-L', '#238636'), ('dinov2', 'DINOv2-L', '#7c3aed')]
X_LABEL = 'Path stretch on pixels'


def load(stretch_path, je_path):
    je = json.loads(je_path.read_text())
    assert je['status'] == 'complete' and je['JE_samples'] == 100000 and je['FID_samples'] == 50000
    stretch = {(r['method'], r['cut']): r['stretch'] for r in json.loads(stretch_path.read_text())['rows']}
    series = {}
    for key, _, _ in STYLES:
        rows = sorted((r for r in je['rows'] if r['summary'] == 'median' and r['assignment'] == key),
                      key=lambda r: r['conditions'])
        assert [r['conditions'] for r in rows] == CUTS, key
        series[key] = dict(S=np.array([stretch[key, c] for c in CUTS]),
                           JE=np.array([r['JE_per_dim'] for r in rows]),
                           FID=np.array([r['FID50K'] for r in rows]))
    roots = {(float(s['S'][0]), float(s['JE'][0]), float(s['FID'][0])) for s in series.values()}
    assert len(roots) == 1, 'the unconditional root is shared'
    return series


def render(series, output):
    plt.rcParams.update(plt.rcParamsDefault)
    for font in (ROOT/'fonts').glob('*.otf'):
        font_manager.fontManager.addfont(str(font))
    pf.setup('cmu')
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'savefig.facecolor': 'white',
                         'svg.hashsalt': ASSET_STEM, 'xtick.labelsize': pf.size('tick'), 'ytick.labelsize': pf.size('tick'),
                         'axes.labelsize': pf.size('label'), 'xtick.major.pad': 1.2, 'ytick.major.pad': 1.2,
                         'axes.labelpad': 2.0})
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    axes = [fig.add_axes([l/WIDTH, b/HEIGHT, w/WIDTH, h/HEIGHT]) for l, b, w, h in AXES_IN]
    for ax, quantity, title in zip(axes, ['JE', 'FID'], ['(a) Median JE', '(b) FID@50K']):
        for key, _, color in STYLES:
            s = series[key]   # each hierarchy from the root through its finest cut
            ax.plot(s['S'], s[quantity], '-', color=color, lw=.8, alpha=.75, zorder=2)
            ax.plot(s['S'][1:], s[quantity][1:], 'o', color=color, ms=3, mew=0, zorder=3)
        root = series['wordnet']
        ax.plot(root['S'][0], root[quantity][0], 'o', color=ROOT_COLOR, ms=3.6, mew=0, zorder=4)
        ax.set_title(title, fontsize=pf.size('title'), fontweight=pf.weight('title'), pad=3)
        ax.set_xlabel(X_LABEL)
        ax.grid(alpha=.25, linewidth=.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.2, width=.6)
    handles = [Line2D([], [], color=c, marker='o', ms=3, mew=0, lw=.8, label=l) for _, l, c in STYLES]
    handles.append(Line2D([], [], color=ROOT_COLOR, marker='o', ms=3.6, mew=0, ls='none', label='Shared root'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 1), ncol=3, frameon=False,
               fontsize=pf.size('legend'), handlelength=1.4, handletextpad=.3, columnspacing=.9, labelspacing=.25,
               borderaxespad=0)
    output.mkdir(parents=True, exist_ok=True)
    pf.save(fig, output/f'{ASSET_STEM}.pdf')   # refuses text spilling past the figure edge
    fig.savefig(output/f'{ASSET_STEM}.png', dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stretch', type=Path, default=ROOT/'data/conditioning-path-stretch-on-pixels.json')
    parser.add_argument('--je', type=Path, default=ROOT/'data/conditioning-representations-100k.json')
    parser.add_argument('--output', type=Path, default=ROOT.parent/'figures')
    args = parser.parse_args()
    series = load(args.stretch, args.je)
    render(series, args.output)
    print(json.dumps({key: dict(S=[round(float(s['S'][0]), 1), round(float(s['S'][-1]), 1)],
                                JE=[round(float(s['JE'][0]), 3), round(float(s['JE'][-1]), 3)],
                                FID50K=[round(float(s['FID'][0]), 1), round(float(s['FID'][-1]), 1)])
                      for key, s in series.items()}))


if __name__ == '__main__':
    main()
