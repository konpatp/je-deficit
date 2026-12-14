"""Render D.2 comparisons from bundled scalar measurements, without model access.

Run from the paper root:
  python figure_sources/d2_figures.py --output figures
The four registered make_figures.py entries select one comparison each.
Layout, labels, colors, and ticks are controlled below. The palette, dimension
areas, selected encoder callouts, and font roles match the D.1 stretch figures.
"""
from pathlib import Path
import argparse
from leaderboard_type import leaderboard_tags, standardize
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter
import numpy as np
from scipy.stats import rankdata

import d1_paper_fonts as pf
import representation_stretch_compact as stretch_style

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = pf.COLUMN_IN, 2.85
# Physical positions in points: left raw column, right rank-residual column.
AXES_PT = [(28, 80, 79, 79), (153, 80, 79, 79)]
COLORBAR_PT = (28, 43, 204, 3)
BLUE, GRAY = '#0969da', '#57606a'
COHORTS = [('B', 'published_sit_b_fid', 'SiT-B FID')]
COMPARISONS = {
    'on-policy-je': dict(stem='d2_on_policy_je', x='Decoder stretch', y='Generator JE'),
    'on-policy-stretch': dict(stem='d2_on_policy_stretch', x='Decoder stretch', y='Generator stretch'),
    'inception-je': dict(stem='d2_inception_je', x='Decoder JE, Inception', y='Generator JE'),
    'pixel-je': dict(stem='d2_pixel_je', x='Decoder JE, pixels', y='Generator JE'),
}
RAW_TICKS = {
    'decoder_perceptual_stretch': [30, 50, 80],
    'generator_je': [.5, 2, 8],
    'generator_stretch': [1, 2, 3],
    'decoder_inception_je': [.2, 2, 20],
    'decoder_pixel_je': [.2, 2, 20],
}
ENCODER_NAMES = {'flux-shift': 'FLUX-shift'}


def rect(x, y, w, h):
    return [x / (72 * WIDTH), y / (72 * HEIGHT),
            w / (72 * WIDTH), h / (72 * HEIGHT)]


def residual(values, control):
    design = np.column_stack([np.ones(len(control)), control])
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def measure(rows, xkey, ykey, fidkey):
    x, y, fid = [np.array([r[k] for r in rows]) for k in (xkey, ykey, fidkey)]
    if not all(np.isfinite(a).all() and (a > 0).all() for a in (x, y, fid)):
        raise ValueError('Expected finite positive measurements')
    rx, ry, rf = [rankdata(a) for a in (x, y, fid)]
    ex, ey = residual(rx, rf), residual(ry, rf)
    return dict(x=x, y=y, fid=fid, ex=ex, ey=ey,
                spearman=float(np.corrcoef(rx, ry)[0, 1]),
                partial_spearman=float(np.corrcoef(ex, ey)[0, 1]))


def limits(values, logarithmic=False):
    if logarithmic:
        a = np.log(values)
        span = np.ptp(a)
        return np.exp([a.min() - .14 * span, a.max() + .22 * span])
    extent = max(abs(np.asarray(values))) * 1.20
    return [-extent, extent]


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(.7)
    ax.set_axisbelow(True)
    ax.grid(alpha=.25, linewidth=.5)
    ax.tick_params(length=2, width=.6, pad=1.5)
    ax.xaxis.labelpad = 3
    ax.yaxis.labelpad = 3


def raw_axis(ax, xkey, ykey):
    ax.set_xscale('log')
    ax.set_yscale('log')
    for axis, key in [(ax.xaxis, xkey), (ax.yaxis, ykey)]:
        axis.set_major_locator(FixedLocator(RAW_TICKS[key]))
        axis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
        axis.set_minor_formatter(NullFormatter())
    ax.tick_params(which='minor', length=0)


def dimension_legend(fig):
    fig.text(.50, 24 / (72 * HEIGHT), 'Latent dimensions:', ha='center',
             va='center', fontsize=pf.size('legend'))
    pieces = []
    for n in [2048, 16384, 196608]:
        swatch = DrawingArea(12, 11, 0, 0)
        swatch.add_artist(Line2D([6], [5.5], marker='o',
                                ms=np.sqrt(stretch_style.area(n)), ls='none',
                                mfc='#8c959f', mec='none'))
        pieces.append(HPacker(children=[swatch, TextArea(f'{n:,}',
                              textprops={'fontsize': pf.size('legend')})],
                              align='center', pad=0, sep=1.5))
    fig.add_artist(AnchoredOffsetbox(loc='center',
                   child=HPacker(children=pieces, align='center', pad=0, sep=8),
                   frameon=False, bbox_to_anchor=(.50, 11 / (72 * HEIGHT)),
                   bbox_transform=fig.transFigure, pad=0, borderpad=0))


def render(data, key, output):
    definition = data['comparisons'][key]
    labels = COMPARISONS[key]
    groups = []
    for model, fidkey, title in COHORTS:
        cohort = data['rows']
        assert len(cohort) == 20 and len({r['tag'] for r in cohort}) == 20
        stats = measure(cohort, definition['x'], definition['y'], fidkey)
        groups.append((cohort, stats, title))

    # Equal y ranges down each column make the two FID-reference cohorts comparable.
    shared = {}
    for axis in ['x', 'y', 'ex', 'ey']:
        shared[axis] = limits(np.concatenate([g[1][axis] for g in groups]),
                              logarithmic=axis in ('x', 'y'))
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    cmap = LinearSegmentedColormap.from_list('stretch_fid', stretch_style.COLORS)
    norm = Normalize(0, max(r['published_sit_b_fid'] for r in data['rows']))
    panel_records = []
    original_names = stretch_style.NAMES
    stretch_style.NAMES = ENCODER_NAMES if key.startswith('on-policy-') else {}
    try:
        for row_index, (cohort, stats, title) in enumerate(groups):
            dim = np.array([r['latent_dimension'] for r in cohort])
            order = np.argsort(-dim, kind='stable')
            for adjusted in (False, True):
                panel = 2 * row_index + int(adjusted)
                ax = fig.add_axes(rect(*AXES_PT[panel]))
                x, y = [stats[a] for a in (('ex', 'ey') if adjusted else ('x', 'y'))]
                if adjusted:
                    for axis, name in [(ax.xaxis, 'ex'), (ax.yaxis, 'ey')]:
                        lo, hi = shared[name]
                        ticks = MaxNLocator(3, symmetric=True).tick_values(lo, hi)
                        axis.set_major_locator(FixedLocator(ticks[(ticks >= lo) & (ticks <= hi)]))
                    ax.axhline(0, color='#dce2e8', lw=.55, zorder=0)
                    ax.axvline(0, color='#dce2e8', lw=.55, zorder=0)
                    ax.set(xlim=shared['ex'], ylim=shared['ey'],
                           xlabel=labels['x'] + '\n(rank residual)',
                           ylabel=labels['y'] + '\n(rank residual)')
                    grid = np.array([min(x), max(x)])
                    slope = float(x @ y / (x @ x))
                    line = slope * grid
                else:
                    raw_axis(ax, definition['x'], definition['y'])
                    ax.set(xlim=shared['x'], ylim=shared['y'],
                           xlabel=labels['x'], ylabel=labels['y'])
                    grid = np.geomspace(min(x), max(x), 100)
                    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
                    line = np.exp(intercept) * grid**slope
                ax.scatter(x[order], y[order], s=stretch_style.area(dim[order]),
                           c=stats['fid'][order], cmap=cmap, norm=norm,
                           linewidths=0, zorder=3)
                ax.plot(grid, line, color=GRAY, lw=.8, ls=(0, (4, 3)),
                        alpha=.65, zorder=2)
                style(ax)

                value = stats['partial_spearman' if adjusted else 'spearman']
                kind = 'Adjusted' if adjusted else 'Raw'
                heading = f"({'ab'[panel]}) {kind}" + chr(10) + f"ρ = {value:.3f}"
                ax.set_title(heading, loc='left', pad=6)
                fig.canvas.draw()
                occupied = []
                callouts = stretch_style.label_models(fig, ax, cohort, x, y, dim,
                            stats['fid'], lambda _: '#25476c', norm, occupied)
                panel_records.append(dict(panel='abcd'[panel], cohort=title,
                    n=len(cohort), adjusted=adjusted, correlation=value,
                    tags=[r['tag'] for r in cohort], label_placements=callouts))
    finally:
        stretch_style.NAMES = original_names

    cax = fig.add_axes(rect(*COLORBAR_PT))
    colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                           cax=cax, orientation='horizontal', ticks=[0, 30, 60])
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=1.5, width=.5, pad=1)
    colorbar.ax.set_title('FID', fontsize=pf.size('legend'), pad=3)
    dimension_legend(fig)
    stem = labels['stem']
    pf.save(fig, output / f'{stem}.pdf')
    standardize(output / f'{stem}.pdf')
    fig.savefig(output / f'{stem}.png', dpi=220)
    fig.savefig(output / f'{stem}.svg', metadata={'Date': None})
    plt.close(fig)
    audit = dict(comparison=key, canvas_inches=[WIDTH, HEIGHT], panels=panel_records,
                 font_roles_pt={role: pf.size(role) for role in pf.ROLES},
                 shared_ranges={k: np.asarray(v).tolist() for k, v in shared.items()},
                 generator_measurement='SiT-B in every panel; rows identify the FID reference.',
                 generated_path_resolution='Unresolved at 33 points; retained without exclusions.')
    (output / f'{stem}.layout.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(f'Rendered {stem}: ' + ', '.join(f"{r['correlation']:.3f}" for r in panel_records))



def fid_source_table(data):
    """Return the D.2 raw/adjusted comparison table from the bundled scalars."""
    controls = ['reproduced_sit_b_fid', 'published_sit_b_fid',
                'reproduced_sit_xl_fid', 'published_sit_xl_fid']
    lines=[r'\begin{tabular}{@{}lrrrr@{}}',r'\toprule',
           r' & \multicolumn{2}{c}{SiT-B FID reference} & \multicolumn{2}{c}{SiT-XL FID reference}\\',
           r'\cmidrule(lr){2-3}\cmidrule(l){4-5}',
           r'Comparison & Reproduced & Published & Reproduced & Published\\',
           r'\midrule']
    pairs = [('Pixel decoder JE', 'real_pixel'), ('Inception decoder JE', 'real_inception')]
    comparisons = [(label + ' vs. ' + model + ' JE', key, y)
                   for model, y in [('SiT-B', 'b_generator'), ('SiT-XL', 'xl_generator')]
                   for label, key in pairs]
    comparisons.extend([('Generated-path decoder stretch vs. SiT-B JE', 'decoder_perceptual_stretch', 'b_generator'),
                        ('Generated-path decoder stretch vs. generator stretch', 'decoder_perceptual_stretch', 'generator_stretch')])
    for label, x, y in comparisons:
        cells = []
        for fidkey in controls:
            result = measure(data['rows'], x, y, fidkey)
            cells.append('$'+f"{result['spearman']:.3f}/{result['partial_spearman']:.3f}"+'$')
        lines.append(label+' & '+' & '.join(cells)+r'\\')
    return '\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE.parent / 'data/d2-measurements.json')
    parser.add_argument('--comparison', choices=['all', *COMPARISONS], default='all')
    parser.add_argument('--output', type=Path, default=HERE.parent / 'figures')
    parser.add_argument('--table-output', type=Path, help='Write the raw/adjusted FID-source comparison as a LaTeX tabular.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pf._OTF = HERE / 'fonts'
    pf.FONTS['cmu']['files'] = ['cmunrm.otf', 'cmunbx.otf']
    pf.ROLES = {role: .90 * size for role, size in pf.ROLES.items()}
    pf.setup('cmu')
    plt.rcParams['svg.hashsalt'] = 'd2-decoder-generator-stretch'
    data = json.loads(args.data.read_text())
    cohort = leaderboard_tags()
    data['rows'] = [r for r in data['rows'] if r['tag'] in cohort]
    if len(data['rows']) != 20 or {r['tag'] for r in data['rows']} != cohort:
        raise ValueError('Expected the 20 leaderboard encoders')
    for row in data['rows']:
        # These measurements already use the output units in Eq. 1.
        assert row['decoder_pixel_je'] == row['real_pixel']
        assert row['decoder_inception_je'] == row['real_inception']
        assert row['generator_je'] == row['b_generator']
    if args.table_output is not None:
        args.table_output.parent.mkdir(parents=True, exist_ok=True)
        args.table_output.write_text(fid_source_table(data))
    for key in COMPARISONS if args.comparison == 'all' else [args.comparison]:
        render(data, key, args.output)


if __name__ == '__main__':
    main()
