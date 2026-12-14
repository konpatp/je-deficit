"""Portable toy figures from saved measurements; no model evaluation required."""
from pathlib import Path
import argparse
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib import font_manager, patheffects
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import paper_fonts as pf

# Editable layout, panel order, labels and colors; numerical inputs are separate.
ORDER = ['gaussian', 'two', 'eight', 'grid16', 'grid64', 'nested',
         'ring', 'arcs', 'moons', 'spiral', 'square', 'checker',
         'cross', 'pinwheel', 'flower', 'ellipses', 'triangle', 'two-rings']
NAMES = ['Gaussian', 'Two clusters', 'Eight clusters', 'Grid of 16 clusters',
         'Grid of 64 clusters', 'Nested clusters', 'Ring', 'Separated arcs',
         'Two moons', 'Spiral', 'Square', 'Checkerboard', 'Cross', 'Pinwheel',
         'Flower', 'Ellipses', 'Triangular grid', 'Two rings']
REPS = ['identity', 'bend-0.5', 'bend-1.5', 'sine-shear', 'radial-twist', 'sinh-0.5', 'anisotropic']
REP_COLORS = ['#0969da', '#eb6834', '#b78105', '#1a7f37', '#8250df', '#cf222e', '#087f8c']
ARCHES = ['w32x2', 'w64x3']
ARCH_COLORS = ['#0969da', '#eb6834']
ARCH_LABELS = ['Smaller generator', 'Larger generator']
GRID_HEIGHT = 7.00
ROW_PITCH = 1.03
CLOUD_WIDTH, CLOUD_GAP, CLOUD_LEFT = .385, .035, .025
CLOUD_ROW_GAP = .025
CLOUD_LABELS = [['Target', 'R0', 'R1', 'R2'], ['R3', 'R4', 'R5', 'R6']]
SCATTER_LEFT = [2.10, 4.70]
SCATTER_WIDTH = 2.03
SCATTER_HEIGHT = .70
X_LIMIT = (1.30, 3.62)
Y_LIMITS = {'K': (.5, 180.), 'sw2': (1.e-5, .06)}


def spearman(x, y):
    def ranks(a):
        _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts - 1)/2)[inv]
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def save(fig, output, stem):
    pf.save(fig, output / (stem + '.pdf'), dpi=600)
    fig.savefig(output / (stem + '.png'), dpi=300, facecolor='white')
    plt.close(fig)


def ink(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_linewidth(.6)
    ax.tick_params(length=2, width=.6, pad=1.8)
    ax.set_axisbelow(True)
    ax.grid(alpha=.25, lw=.5)


def format_tick(value, _):
    if value >= 1:
        return f'{value:g}'
    if value >= .001:
        return f'{value:g}'
    exponent = int(round(np.log10(value)))
    return f'1e{exponent}'


def point_cloud(fig, x, y, width, values, colors, label):
    ax = fig.add_axes([x/pf.TEXT_IN, y/GRID_HEIGHT, width/pf.TEXT_IN, width/GRID_HEIGHT])
    ax.scatter(values[:, 0], values[:, 1], c=colors, cmap='viridis', vmin=-2.5, vmax=2.5,
               s=.23, alpha=.65, linewidths=0, rasterized=True)
    ax.set(xlim=(-3.5, 3.5), ylim=(-3.5, 3.5), aspect='equal')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor('#fafbfd')
    for spine in ax.spines.values():
        spine.set_color('#c7cdd4'); spine.set_linewidth(.45)
    ax.text(.04, .96, label, transform=ax.transAxes, ha='left', va='top',
            fontsize=pf.size('annotation'),
            path_effects=[patheffects.withStroke(linewidth=1.1, foreground='white')])


def row_scatter(fig, bottom, metric, records, coefficients):
    col = 0 if metric == 'K' else 1
    ax = fig.add_axes([SCATTER_LEFT[col]/pf.TEXT_IN, bottom/GRID_HEIGHT,
                       SCATTER_WIDTH/pf.TEXT_IN, SCATTER_HEIGHT/GRID_HEIGHT])
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set(xlim=X_LIMIT, ylim=Y_LIMITS[metric])
    ax.xaxis.set_major_locator(FixedLocator([1.5, 2., 3.]))
    ax.xaxis.set_major_formatter(FuncFormatter(format_tick))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator([1., 10., 100.] if metric == 'K' else [1.e-5, 1.e-3, 1.e-2]))
    ax.yaxis.set_major_formatter(FuncFormatter(format_tick))
    ax.yaxis.set_minor_locator(NullLocator())
    ink(ax)
    for ai, arch in enumerate(ARCHES):
        rows = sorted([r for r in records if r['architecture'] == arch], key=lambda r: REPS.index(r['representation']))
        x = np.array([r['score'] for r in rows])
        key = 'amplification' if metric == 'K' else 'generation_error'
        y = np.array([r[key] for r in rows])
        expected = [r['spearman'] for r in coefficients if r['architecture'] == arch and r['metric'] == metric]
        assert len(expected) == 1 and abs(spearman(x, y)-expected[0]) < 1e-12
        # These in-sample fits illustrate the trends; they are not calibrated forecasts.
        slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
        domain = np.linspace(x.min(), x.max(), 120)
        ax.plot(domain, np.exp(intercept)*domain**slope, color=ARCH_COLORS[ai],
                lw=1.6, linestyle=(0, (4, 3)), alpha=.65, zorder=1)
        for index, r in enumerate(rows):
            xx, yy, color = r['score'], r[key], REP_COLORS[index]
            low = r['amplification_seed_min'] if metric == 'K' else r['quality_seed_min']
            high = r['amplification_seed_max'] if metric == 'K' else r['quality_seed_max']
            ax.errorbar(xx, yy,
                        xerr=[[max(0,xx-r['score_min'])],[max(0,r['score_max']-xx)]],
                        yerr=[[max(0,yy-low)],[max(0,high-yy)]], color=color,
                        fmt='none', elinewidth=.55, capsize=1.5, alpha=.35, zorder=2)
            ax.plot(xx, yy, marker='o' if ai == 0 else '^', ls='none', ms=3.5,
                    color=color, mfc=color if ai == 0 else 'white', mew=.65, zorder=3)
            if metric == 'K' and r['numerical_flag']:
                # Above-right for the smaller generator, below-right for the larger: their points can coincide.
                ax.annotate('*', (xx,yy), xytext=(3,3) if ai == 0 else (3,-3), textcoords='offset points',
                            va='bottom' if ai == 0 else 'top',
                            fontsize=pf.size('annotation'), color='#333333', zorder=4)
    values = [next(r['spearman'] for r in coefficients if r['architecture']==arch and r['metric']==metric) for arch in ARCHES]
    fig.text((SCATTER_LEFT[col]+SCATTER_WIDTH/2)/pf.TEXT_IN, (bottom+SCATTER_HEIGHT+.055)/GRID_HEIGHT,
             f'Spearman {values[0]:.2f} / {values[1]:.2f}', ha='center', va='bottom', fontsize=pf.size('annotation'))


def grid_page(data, samples, output, part):
    fig = plt.figure(figsize=(pf.TEXT_IN, GRID_HEIGHT))
    for col, label in enumerate(['Error amplification', 'Generation error']):
        fig.text((SCATTER_LEFT[col]+SCATTER_WIDTH/2)/pf.TEXT_IN, (GRID_HEIGHT-.12)/GRID_HEIGHT,
                 label, ha='center', va='center', fontsize=pf.size('label'), fontweight='bold')
    subset = ORDER[(part-1)*6:part*6]
    for index, target in enumerate(subset):
        row_top = GRID_HEIGHT-.32-index*ROW_PITCH
        fig.text(CLOUD_LEFT/pf.TEXT_IN, (row_top+.02)/GRID_HEIGHT,
                 f'({chr(97+ORDER.index(target))}) {NAMES[ORDER.index(target)]}',
                 ha='left', va='center', fontsize=pf.size('panel'), fontweight='bold')
        x = samples[f'{target}__target'][:1024]
        latents = samples[f'{target}__latents'][:, :1024]
        for tile, values in enumerate([x] + list(latents)):
            tile_row, tile_col = divmod(tile, 4)
            bottom = row_top-.10-CLOUD_WIDTH-tile_row*(CLOUD_WIDTH+CLOUD_ROW_GAP)
            point_cloud(fig, CLOUD_LEFT+tile_col*(CLOUD_WIDTH+CLOUD_GAP), bottom,
                        CLOUD_WIDTH, values, x[:, 0], CLOUD_LABELS[tile_row][tile_col])
        rows = [r for r in data['points'] if r['target'] == target]
        cs = [r for r in data['correlations'] if r['target'] == target]
        for metric in ['K','sw2']:
            row_scatter(fig, row_top-.95, metric, rows, cs)
    fig.text(.64, .042, 'Pretraining decoder-only RMS stretch', ha='center', fontsize=pf.size('label'))
    handles = [Line2D([], [], ls='none', marker='o', color=c, ms=3, label=f'R{i}') for i,c in enumerate(REP_COLORS)]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(.0,.004), ncol=7,
               frameon=False, columnspacing=.7, handletextpad=.3, borderpad=0., borderaxespad=0.)
    handles = [Line2D([], [], marker='o' if i==0 else '^', color=c, mfc=c if i==0 else 'white',
                      linestyle=(0,(4,3)), lw=1.2, ms=3.3, label=ARCH_LABELS[i]) for i,c in enumerate(ARCH_COLORS)]
    fig.legend(handles=handles, loc='lower right', bbox_to_anchor=(.985,.004), ncol=2,
               frameon=False, columnspacing=1.2, handletextpad=.4, borderpad=0., borderaxespad=0.)
    save(fig, output, f'toy_stretch_grid_{part}')


def summary(data, output):
    fig, axes = plt.subplots(1,2,figsize=(pf.TEXT_IN, 4.60),sharey=True)
    fig.subplots_adjust(left=.205,right=.98,bottom=.16,top=.84,wspace=.18)
    y = np.arange(18)
    for col, metric in enumerate(['K','sw2']):
        ax = axes[col]
        series = []
        for ai, arch in enumerate(ARCHES):
            values = np.array([next(r['spearman'] for r in data['correlations']
                                   if r['target']==target and r['architecture']==arch and r['metric']==metric) for target in ORDER])
            series.append(values)
            ax.axvline(values.mean(),color=ARCH_COLORS[ai],lw=1.2,ls=(0,(6,3)),alpha=.70,zorder=1)
            ax.axvline(np.median(values),color=ARCH_COLORS[ai],lw=1.2,
                       ls=(0 if ai==0 else 2.5,(2,3)),alpha=.80,zorder=1)
        for index in range(18):
            ax.plot([series[0][index],series[1][index]],[y[index],y[index]],c='#b8c1cc',lw=.7,zorder=2)
        for ai in range(2):
            ax.plot(series[ai],y,ls='none',marker='o' if ai==0 else '^',ms=3.5,color=ARCH_COLORS[ai],zorder=3)
        means=[v.mean() for v in series]; medians=[np.median(v) for v in series]
        title = '(a) Error amplification' if col==0 else '(b) Generation error'
        ax.set_title(title+'\n'+f'Mean {means[0]:.3f} / {means[1]:.3f}\n'+
                     f'Median {medians[0]:.3f} / {medians[1]:.3f}',pad=8,fontsize=pf.size('title'))
        ax.set(xlim=(-.03,1.04),ylim=(17.6,-.6),xticks=[0,.25,.5,.75,1.],yticks=y)
        ax.set_yticklabels(NAMES,fontsize=pf.size('label'))
        ax.set_xlabel('Within-target Spearman correlation',fontsize=pf.size('label'))
        ax.axhspan(11.5,17.5,color='#8250df',alpha=.045,zorder=0)
        ink(ax)
    handles=[Line2D([],[],ls='none',marker='o' if i==0 else '^',color=c,ms=3.5,label=ARCH_LABELS[i]) for i,c in enumerate(ARCH_COLORS)]
    handles += [Line2D([],[],color='#57606a',lw=1.2,ls=(0,(6,3)),label='Mean'),
                Line2D([],[],color='#57606a',lw=1.2,ls=(0,(2,3)),label='Median')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.56,.025),ncol=4,frameon=False,
               columnspacing=1.2,handletextpad=.5)
    save(fig,output,'toy_stretch_summary')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'figure_sources/data/toy-stretch/measurements.json')
    parser.add_argument('--output',type=Path,default=ROOT/'figures')
    parser.add_argument('--only',choices=['all','grids','grid-1','grid-2','grid-3','summary'],default='all')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for name in ['cmunrm.otf','cmunbx.otf','cmunti.otf','cmunbi.otf']:
        path=ROOT/'figure_sources/fonts'/name
        if path.exists(): font_manager.fontManager.addfont(str(path))
    pf.setup()
    data=json.loads(args.data.read_text())
    with np.load(args.data.with_name('samples.npz')) as samples:
        for part in range(1,4):
            if args.only in {'all','grids',f'grid-{part}'}:
                grid_page(data,samples,args.output,part)
                print(f'Rendered grid {part}.',flush=True)
    if args.only in {'all','summary'}:
        summary(data,args.output)
        print('Rendered summary.',flush=True)


if __name__=='__main__':
    main()
