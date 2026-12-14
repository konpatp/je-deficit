"""D.1.5 feature-space transfer, from portable per-encoder measurements.

Regenerate from the repository root:
    python make_figures.py d1-feature-geometries
Requires NumPy, Matplotlib, and FontTools; no models or image banks.
FEATURES and EVALUATORS control labels/order, PANELS controls cohort/architecture,
and AXES_PT controls the exact printed-size layout. No fitting or sign selection.
"""
from pathlib import Path
import argparse
from leaderboard_type import leaderboard_tags, standardize
import csv

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb

HERE = Path(__file__).resolve().parent
import d1_paper_fonts as pf

pf._OTF = HERE / 'fonts'
pf.FONTS['cmu']['files'] = ['cmunrm.otf', 'cmunbx.otf']

# Global image features, mean-pooled patches, then controls.
FEATURES = [
    ('inception', 'Inception'),
    ('dinov2_cls', 'DINOv2 CLS'),
    ('mae_cls', 'MAE CLS'),
    ('dreamsim', 'DreamSim'),
    ('dinov2_patch_mean', 'DINOv2 patches'),
    ('mae_patch_mean', 'MAE patches'),
    ('pixels', 'Pixels'),
    ('random_cls', 'Random CLS'),
    ('random_patch_mean', 'Random patches'),
]
EVALUATORS = [
    ('FID', 'Inception'),
    ('FD_DINOv2_CLS', 'DINOv2 CLS'),
    ('FD_MAE_CLS', 'MAE CLS'),
    ('FD_DreamSim', 'DreamSim'),
    ('FD_DINOv2_patch_mean', 'DINOv2'),
    ('FD_MAE_patch_mean', 'MAE'),
]
PANELS = [('a', 'B', False, 'SiT-B'), ('b', 'XL', False, 'SiT-XL')]
WIDTH, HEIGHT = pf.TEXT_IN, 2.9
AXES_PT = [(76, 68, 156, 108), (331, 68, 156, 108)]
INK, GRAY = '#17202a', '#57606a'
CMAP = LinearSegmentedColormap.from_list('signed_stretch', ['#be5427', '#fafafa', '#0969da'])
NORM = Normalize(-1, 1)


def rank(values):
    _, inverse, counts = np.unique(np.asarray(values, float), return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def spearman(left, right):
    if not np.isfinite([left, right]).all():
        raise ValueError('All cohort measurements must be finite.')
    return float(np.corrcoef(rank(left), rank(right))[0, 1])


def matrix(rows, architecture, selected):
    cohort = [r for r in rows if r['architecture'] == architecture
              and (not selected or r['fixed_B_FID_below60'].lower() == 'true')]
    assert len(cohort) == 20
    assert len({r['tag'] for r in cohort}) == len(cohort)
    return np.array([[spearman([float(r[x]) for r in cohort], [float(r[y]) for r in cohort])
                      for y, _ in EVALUATORS] for x, _ in FEATURES])


def text_color(value):
    def luminance(color):
        rgb = np.asarray(to_rgb(color))
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        return float(linear @ [.2126, .7152, .0722])
    background = luminance(CMAP(NORM(value))[:3])
    dark = (background + .05) / (luminance(INK) + .05)
    light = 1.05 / (background + .05)
    return 'white' if light > dark else INK


def point_text(fig, x, y, text, role='label', **kwargs):
    kwargs.setdefault('color', INK)
    return fig.text(x / (WIDTH * 72), y / (HEIGHT * 72), text,
                    fontsize=pf.size(role), **kwargs)


def render(rows, output):
    pf.setup()
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    for (letter, arch, selected, title), (x, y, w, h) in zip(PANELS, AXES_PT):
        values = matrix(rows, arch, selected)
        ax = fig.add_axes([x / (WIDTH * 72), y / (HEIGHT * 72), w / (WIDTH * 72), h / (HEIGHT * 72)])
        ax.imshow(values, cmap=CMAP, norm=NORM, aspect='auto', interpolation='none')
        ax.set_xticks(range(len(EVALUATORS)), [label for _, label in EVALUATORS],
                      rotation=90, ha='right', rotation_mode='anchor')
        ax.set_yticks(range(len(FEATURES)), [label for _, label in FEATURES])
        ax.tick_params(axis='both', length=0, pad=4, colors=INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
        # White separators identify the conceptual groups without changing data.
        for boundary in [3.5, 5.5]:
            ax.axhline(boundary, color='white', lw=2.5)
        ax.axvline(3.5, color='white', lw=2.5)
        for row in range(len(FEATURES)):
            for col in range(len(EVALUATORS)):
                value = values[row, col]
                label = f'{value:.3f}'.replace('-0.', '\N{MINUS SIGN}.').replace('0.', '.')
                ax.text(col, row, label, ha='center', va='center', color=text_color(value),
                        fontsize=pf.size('annotation'))
        point_text(fig, x - 60, y + h + 20, f'({letter}) {title}', role='title',
                   fontweight=pf.weight('title'))
        point_text(fig, x - 4, y + h + 5, 'Stretch map', role='tick', ha='right', color=GRAY)
        point_text(fig, x + w / 3, y + h + 5, 'Global evaluation', role='tick', ha='center', color=GRAY)
        point_text(fig, x + 5 * w / 6, y + h + 5, 'Patch means', role='tick', ha='center', color=GRAY)
    bar = fig.add_axes([218 / (WIDTH * 72), 13 / (HEIGHT * 72),
                        142 / (WIDTH * 72), 5 / (HEIGHT * 72)])
    colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=bar, orientation='horizontal')
    colorbar.set_ticks([-1, -.5, 0, .5, 1])
    colorbar.set_ticklabels(['\N{MINUS SIGN}1', '\N{MINUS SIGN}.5', '0', '.5', '1'])
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=2, width=.5, pad=2)
    point_text(fig, 205, 13, 'Spearman correlation', ha='right', va='bottom')
    output.mkdir(parents=True, exist_ok=True)
    pf.save(fig, output / 'd1_feature_geometries.pdf')
    standardize(output / 'd1_feature_geometries.pdf')
    fig.savefig(output / 'd1_feature_geometries.png', dpi=220, metadata={'Software': 'Matplotlib'})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE.parent / 'data/d1-feature-geometries.csv')
    parser.add_argument('--output', type=Path, default=HERE.parent / 'figures')
    args = parser.parse_args()
    with args.data.open(newline='') as source:
        rows = [r for r in csv.DictReader(source) if r['tag'] in leaderboard_tags()]
    render(rows, args.output)


if __name__ == '__main__':
    main()
