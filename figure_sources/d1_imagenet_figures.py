"""Portable D.1.4 figures and univariate calibration from saved scalar scores.

No model evaluation is needed. All cohort rules, panel positions, colors, and
labels are explicit below. Run with --data INPUT --output DIRECTORY.
"""
from __future__ import annotations

import argparse
from leaderboard_type import leaderboard_tags, standardize
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, ScalarFormatter
import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, RED, GRAY = '#0969da', '#eb6834', '#cf222e', '#57606a'
ALPHAS = np.array([.01, .1, 1., 10., 100.])
CUTOFFS = [50, 60, 70, 80, None]


def fonts():
    import d1_paper_fonts as pf
    pf._OTF = HERE/'fonts'
    pf.FONTS['cmu']['files'] = ['cmunrm.otf', 'cmunbx.otf']
    pf.setup('cmu')
    return pf


def statistics(x, y):
    return dict(n=len(x), spearman=float(spearmanr(x, y).statistic),
                pearson_log=float(pearsonr(np.log(x), np.log(y)).statistic))


def cohort(rows, target, cutoff=None):
    return [r for r in rows if r[target] is not None and
            (cutoff is None or r['reproduced_b'] < cutoff)]


def predict_grid(x, y, xt):
    """Nonnegative ridge; intercept unpenalized; population training std."""
    mean, sd = x.mean(), x.std()
    sd = sd if sd > 1e-12 else 1.
    z, zt = (x-mean)/sd, (xt-mean)/sd
    slope = np.maximum(z @ (y-y.mean())/(z @ z+ALPHAS), 0.)
    return y.mean()+slope[:, None]*zt[None, :]


def calibrate(rows, target, cutoff=None, *, loo_only=False):
    rr = cohort(rows, target, cutoff)
    y = np.log([r[target] for r in rr])
    answer = dict(tags=[r['tag'] for r in rr], observed=np.exp(y).tolist(), metrics={})
    for metric in ['ifid', 'stretch']:
        x = np.log([r[metric] for r in rr])
        records = {}
        splits = [(len(rr), 1)] if loo_only else [(len(rr), 1), (3, 100)]
        for folds, repeats in splits:
            rng = np.random.default_rng(1927+folds)
            predictions = []
            for _ in range(repeats):
                prediction = np.empty(len(rr))
                for test in np.array_split(rng.permutation(len(rr)), folds):
                    train = np.setdiff1d(np.arange(len(rr)), test)
                    errors = np.zeros(len(ALPHAS))
                    for inner in train:
                        keep = train[train != inner]
                        errors += (predict_grid(x[keep], y[keep], x[[inner]])[:, 0]-y[inner])**2
                    prediction[test] = predict_grid(x[train], y[train], x[test])[errors.argmin()]
                predictions.append(prediction)
            predictions = np.asarray(predictions)
            records['loo' if folds == len(rr) else 'threefold'] = dict(
                mean_spearman=float(np.mean([spearmanr(p, y).statistic for p in predictions])),
                mean_log_rmse=float(np.mean(np.sqrt(np.mean((predictions-y)**2, axis=1)))),
                log_predictions=predictions.tolist())
        answer['metrics'][metric] = records
    return answer


def summarize(data):
    rows = data['rows']
    direct = {}
    table = []
    for source in ['reproduced', 'published']:
        for arch in ['b', 'xl']:
            key = f'{source}_{arch}'
            direct[key] = {}
            for cutoff in CUTOFFS:
                rr = cohort(rows, key, cutoff)
                rec = dict(architecture=arch, source=source, cutoff=cutoff, n=len(rr))
                for metric in ['ifid', 'stretch']:
                    rec[metric] = statistics([r[metric] for r in rr], [r[key] for r in rr])
                direct[key][str(cutoff)] = rec
                table.append(rec)
    return dict(direct=direct, table=table,
                calibration={key: calibrate(rows, key) for key in ['published_b', 'published_xl']})


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=.22, linewidth=.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.2, width=.6, pad=1.5)


def log_axes(ax, xlim, ylim, xticks, yticks):
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set(xlim=xlim, ylim=ylim, xticks=xticks, yticks=yticks)
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(NullFormatter())
    style(ax)


def fit(ax, x, y, color):
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    grid = np.geomspace(min(x), max(x), 100)
    ax.plot(grid, np.exp(intercept)*grid**slope, c=color, lw=.8,
            ls=(0, (4, 3)), alpha=.8, zorder=2)


def save(fig, output, stem, pf):
    pf.save(fig, output/f'{stem}.pdf')
    standardize(output/f'{stem}.pdf')
    fig.savefig(output/f'{stem}.png', dpi=260)
    fig.savefig(output/f'{stem}.svg', metadata={'Date': None})
    plt.close(fig)


def grid(pf, height=3.50):
    """Column-width 2x2: 1.02-inch panels with room for printed role fonts."""
    width = pf.COLUMN_IN
    fig = plt.figure(figsize=(width, height))
    axes = np.empty((2, 2), dtype=object)
    for i in range(2):
        for j in range(2):
            axes[i, j] = fig.add_axes([(.46+1.46*j)/width,
                                     (.47+1.64*(1-i))/height, 1.02/width, 1.02/height])
    for j, title in enumerate(['SiT-B', 'SiT-XL']):
        fig.text((.97+1.46*j)/width, (height-.09)/height, title,
                 ha='center', va='top', fontsize=pf.size('title'), fontweight='bold')
    return fig, axes


def panel(ax, index, pf):
    ax.text(0, 1.05, f'({"abcd"[index]})', transform=ax.transAxes,
            va='bottom', fontsize=pf.size('panel'), fontweight='bold')


def annotate(ax, lines, pf, bottom=False):
    ax.text(.96 if bottom else .04, .04 if bottom else .96, lines,
            transform=ax.transAxes, va='bottom' if bottom else 'top',
            ha='right' if bottom else 'left',
            fontsize=pf.size('annotation'), color=GRAY,
            bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=.5), zorder=5)


def replication(data, summary, output, pf):
    fig, axes = grid(pf)
    for i, source in enumerate(['reproduced', 'published']):
        for j, arch in enumerate(['b', 'xl']):
            key = f'{source}_{arch}'
            rr = cohort(data['rows'], key)
            x = np.array([r['stretch'] for r in rr]); y = np.array([r[key] for r in rr])
            ax = axes[i, j]
            ax.scatter(x, y, c=BLUE, s=14, edgecolor='white', lw=.35, zorder=3)
            fit(ax, x, y, GRAY)
            log_axes(ax, (32, 88), (3, 75), [40, 60, 80], [5, 10, 20, 40])
            ax.set_xlabel('Path stretch', labelpad=2)
            if j == 0: ax.set_ylabel(('Reproduced FID', 'Published FID')[i], labelpad=2)
            stat = summary['direct'][key]['None']['stretch']
            annotate(ax, f"Spearman {stat['spearman']:.3f}", pf)
            panel(ax, 2*i+j, pf)
    save(fig, output, 'd1_fid_replication', pf)


def baseline(data, summary, output, pf):
    fig, axes = grid(pf)
    for i, metric in enumerate(['ifid', 'stretch']):
        for j, arch in enumerate(['b', 'xl']):
            key = f'published_{arch}'
            rr = cohort(data['rows'], key)
            x = np.array([r[metric] for r in rr]); y = np.array([r[key] for r in rr])
            ax = axes[i, j]; color = ORANGE if metric == 'ifid' else BLUE
            ax.scatter(x, y, c=color, s=14, edgecolor='white', lw=.35, zorder=3)
            fit(ax, x, y, GRAY)
            log_axes(ax, (4, 90) if metric == 'ifid' else (32, 88),
                     (3, 75), [5, 20, 80] if metric == 'ifid' else [40, 60, 80], [5, 10, 20, 40])
            ax.set_xlabel('iFID' if metric == 'ifid' else 'Path stretch', labelpad=2)
            if j == 0: ax.set_ylabel('Published FID', labelpad=2)
            stat = summary['direct'][key]['None'][metric]
            annotate(ax, f"Spearman {stat['spearman']:.3f}", pf)
            panel(ax, 2*i+j, pf)
    save(fig, output, 'd1_ifid_comparison', pf)


def full_cohorts(data, summary, output, pf):
    width, height = pf.COLUMN_IN, 2.27
    fig = plt.figure(figsize=(width, height))
    axes = [fig.add_axes([(.46+1.46*j)/width, .74/height,
                         1.02/width, 1.02/height]) for j in range(2)]
    names = {'flux-shift': 'FLUX', 'uae': 'UAE',
             'raet2i_siglip2': 'SigLIP2', 'raet2i_webssl': 'WebSSL'}
    # Point offsets and alignment keep the four cutoff callouts separate.
    positions = {
        'b': {'flux-shift': (-4, -6, 'right'), 'uae': (4, -18, 'left'),
              'raet2i_siglip2': (4, -13, 'left'), 'raet2i_webssl': (5, -3, 'left')},
        'xl': {'flux-shift': (-4, -5, 'right'), 'uae': (5, -8, 'left'),
               'raet2i_siglip2': (5, 8, 'left'), 'raet2i_webssl': (5, 5, 'left')},
    }
    for j, arch in enumerate(['b', 'xl']):
        key = f'reproduced_{arch}'; rr = cohort(data['rows'], key, None)
        assert len(rr) == 25
        x = np.array([r['stretch'] for r in rr]); y = np.array([r[key] for r in rr])
        outside = np.array([r['reproduced_b'] >= 60 for r in rr])
        assert np.count_nonzero(~outside) == 21
        dim = np.array([r['latent_dimension'] for r in rr])
        sizes = 8+2*np.log2(dim/2048)
        ax = axes[j]
        ax.scatter(x, y, c=np.where(outside, RED, BLUE), s=sizes,
                   edgecolor='white', lw=.4, zorder=3)
        fit(ax, x[~outside], y[~outside], GRAY)
        for k, r in enumerate(rr):
            if outside[k]:
                dx, dy, align = positions[arch][r['tag']]
                ax.annotate(names[r['tag']], (x[k], y[k]),
                            xytext=(dx, dy), textcoords='offset points',
                            ha=align, va='top', color=RED,
                            fontsize=pf.size('annotation'),
                            bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=.3),
                            arrowprops=dict(arrowstyle='-', color=RED, lw=.45,
                                            shrinkA=1, shrinkB=2), zorder=5)
        log_axes(ax, (31, 90), (3, 350), [35, 55, 85], [5, 20, 80, 300])
        ax.set_xlabel('Path stretch', labelpad=2)
        if j == 0: ax.set_ylabel('Reproduced FID', labelpad=2)
        ax.set_title(f'({"ab"[j]}) SiT-{arch.upper()}', loc='left', pad=6)
        full = summary['direct'][key]['None']['stretch']['spearman']
        selected = summary['direct'][key]['None']['stretch']['spearman']
        fig.text((.97+1.46*j)/width, .31/height,
                 f'Spearman {full:.3f} / {selected:.3f}', ha='center', va='center',
                 fontsize=pf.size('annotation'), color=GRAY)
    handles = [Line2D([], [], marker='o', ls='none', ms=4, mfc=color, mec='none', label=label)
               for color, label in [(BLUE, 'Selected encoders'), (RED, 'Outside the SiT-B cutoff')]]
    fig.legend(handles=handles, ncol=2, loc='lower center', bbox_to_anchor=(.52, .015),
               frameon=False, borderaxespad=0, handletextpad=.3, columnspacing=.8)
    save(fig, output, 'd1_fid_cohorts', pf)


def holdouts(summary, output, pf):
    fig, axes = grid(pf)
    for i, metric in enumerate(['ifid', 'stretch']):
        for j, key in enumerate(['published_b', 'published_xl']):
            rec = summary['calibration'][key]; stats = rec['metrics'][metric]
            x = np.array(rec['observed']); y = np.exp(stats['loo']['log_predictions'][0])
            ax = axes[i, j]; color = ORANGE if metric == 'ifid' else BLUE
            ax.scatter(x, y, c=color, s=14, edgecolor='white', lw=.35, zorder=3)
            ax.plot([0, 80], [0, 80], ls=(0, (4, 3)), lw=.8, c=GRAY, zorder=2)
            style(ax)
            ax.set(xlim=(0, 80), ylim=(0, 80), xticks=[0, 40, 80], yticks=[0, 40, 80])
            ax.set_xlabel('Observed FID', labelpad=2)
            if j == 0: ax.set_ylabel('iFID prediction' if metric == 'ifid' else 'Stretch prediction', labelpad=2)
            annotate(ax, f"LOO {stats['loo']['mean_spearman']:.3f}\n3-fold {stats['threefold']['mean_spearman']:.3f}", pf)
            panel(ax, 2*i+j, pf)
    save(fig, output, 'd1_heldout', pf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE.parent/'data/d1-imagenet.json')
    parser.add_argument('--output', type=Path, default=HERE.parent/'figures')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.data.read_text())
    data['rows'] = [r for r in data['rows'] if r['published_b'] is not None and r['published_xl'] is not None]
    assert len(data['rows']) == 20
    summary = summarize(data)
    (args.output/'d1_imagenet_analysis.json').write_text(json.dumps(summary, indent=2)+'\n')
    pf = fonts(); plt.rcParams['svg.hashsalt'] = 'd1-imagenet'
    for renderer in [replication, baseline]:
        renderer(data, summary, args.output, pf)
    holdouts(summary, args.output, pf)
    print('Rendered three D.1.4 figures from saved scalar measurements.')


if __name__ == '__main__':
    main()
