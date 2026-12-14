"""Draw one series from the same measurements as a paper figure."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from tools import paper_fonts

ROOT = Path(__file__).resolve().parents[1]
# The standalone paper builders import sibling modules by name.
sys.path.insert(0, str(ROOT/'figure_sources'))
SIT = {'sit-b': 'SiT-B', 'sit-xl': 'SiT-XL'}
LABELS = {'wordnet': 'WordNet', 'random': 'Random', 'ibot': 'iBOT-L', 'mae': 'MAE', 'dinov2': 'DINOv2-L'}
SCORES = {'je': 'je', 'weight': 'weight_sensitivity', 'likelihood': 'negative_log_density',
          'stability': 'inversion_instability'}
IMF = {'je': 'je', 'delta': 'je_delta', 'lipschitz': 'sigma_max', 'likelihood': 'negative_log_density'}
MODELS = {'sit-s': 'SiT-S/2', 'sit-b': 'SiT-B/2', 'sit-xl': 'SiT-XL/2',
          'imf-b': 'iMF-B/2', 'imf-xl': 'iMF-XL/2', 'gat-s': 'GAT-S/2',
          'gat-b': 'GAT-B/2', 'gat-xl': 'GAT-XL/2', 'drifting-b': 'Drifting-B',
          'drifting-l': 'Drifting-L'}
STEPS = {'sit-b': 'SiT-B/2', 'imf-xl': 'iMF-XL/2', 'shortcut-xl': 'Shortcut-XL'}
LOCK = {'sit-xl': 'SiT-XL/2', 'jit-b': 'JiT-B/16', 'jit-l': 'JiT-L/16',
        'minit2i-geneval': 'MiniT2I-B/16, GenEval', 'minit2i-classes': 'MiniT2I-B/16, class names'}


def read(path):
    return json.loads((ROOT/path).read_text())


def table(path):
    with (ROOT/path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def panels(title, count=1):
    fig, axes = plt.subplots(1, count, figsize=(5.4 if count == 1 else 3.6*count, 3.6),
                             layout='constrained', squeeze=False)
    fig.suptitle(title, fontweight='bold')
    for ax in axes[0]:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
    return fig, axes[0]


def labels(key, choice, spec):
    family = 'permuted' if choice == 'random' else choice
    rows = read('data/conditioning-representations-100k.json')['rows']
    rows = sorted((r for r in rows if r['assignment'] == family and r['summary'] == 'median'),
                  key=lambda r: r['conditions'])
    data = [dict(conditions=r['conditions'], median_je=r['JE_per_dim'], fid50k=r['FID50K']) for r in rows]
    if key == 'wordnet-path-stretch':
        stretch = {r['cut']: r['stretch'] for r in read(spec['input'])['rows'] if r['method'] == family}
        for row in data:
            row['path_stretch'] = stretch[row['conditions']]
    fig, axes = panels('SiT-S · ' + LABELS[choice], len(data[0])-1)
    color = {'wordnet': '#0969da', 'random': '#fb8f44', 'ibot': '#238636',
             'mae': '#bd345c', 'dinov2': '#7c3aed'}[choice]
    for ax, metric in zip(axes, list(data[0])[1:]):
        ax.plot([str(r['conditions']) for r in data], [r[metric] for r in data], 'o-', color=color)
        ax.set(xlabel='Number of conditions', ylabel={'median_je':'Median JE', 'fid50k':'FID-50k',
                                                     'path_stretch':'Path stretch'}[metric])
    return fig, data


def scores(key, choice, spec):
    imf = key == 'imfxl-score-buckets'
    field = (IMF if imf else SCORES)[choice]
    args = spec['arguments']
    groups = read(args[args.index('--data')+1])['buckets'][field]
    if choice == 'stability':
        groups = groups[::-1]
    data = [dict(group=i, dreamsim_nn=g['nn'][0], low=g['nn'][1], high=g['nn'][2],
                 fid20k=g['fid'][0], precision=g['precision'], recall=g['recall'])
            for i, g in enumerate(groups, 1)]
    title = 'iMF-XL/2' if imf else 'SiT-B/2 · CFG 2'
    names = {'je': 'Jacobian energy', 'delta': 'JE of the change from identity', 'lipschitz': 'Lipschitz constant',
             'weight': 'Weight sensitivity', 'likelihood': 'Image likelihood', 'stability': 'Inversion stability'}
    fig, (ax,) = panels(title + ' · ' + names[choice])
    y = np.array([r['dreamsim_nn'] for r in data])
    bounds = np.array([[r['low'], r['high']] for r in data])
    color = {'je': '#0969da', 'weight': '#eb6834', 'likelihood': '#cf222e',
             'stability': '#d19a14', 'delta': '#1a7f37', 'lipschitz': '#8250df'}[choice]
    ax.errorbar(range(1, 6), y, yerr=np.abs(bounds.T-y), fmt='o-', capsize=4, color=color)
    direction = 'most likely to least likely' if choice == 'likelihood' else 'low to high'
    ax.set(xticks=range(1, 6), xlabel=f'Within-class fifth ({direction})', ylabel='Nearest-image distance')
    return fig, data


def size(key, choice, spec):
    from size_guidance_split import load
    name = MODELS[choice]
    fig, (ax,) = panels(name)
    data = []
    for line in load(ROOT/spec['input']):
        if line['name'] != name:
            continue
        x, y = zip(*line['pts'])
        description = {'train': 'Training checkpoints', 'steps': 'Sampling steps', 'cfg': 'Guidance',
                       'base': 'Base model', 'correction': 'Correction', 'truncation': 'Truncation'}
        ax.plot(x, y, 'o-', label=description[line['kind']])
        data.extend(dict(series=line['kind'], point=i, median_je=a, dreamsim_nn=b)
                    for i, (a, b) in enumerate(line['pts'], 1))
    ax.set(xlabel='Median JE', ylabel='Nearest-image distance', xscale='log')
    ax.xaxis.set_major_formatter('{x:g}')
    ax.xaxis.set_minor_formatter('{x:g}')
    ax.legend(frameon=False)
    return fig, data


def stretch(key, choice, spec):
    from d1_imagenet_figures import calibrate
    target = 'published_' + choice.split('-')[1]
    rows = [r for r in read(spec['input'])['rows'] if None not in (r['published_b'], r['published_xl'])]
    data = [dict(encoder=r['name'], stretch=r['stretch'], ifid=r['ifid'], fid=r[target]) for r in rows]
    pairs = [('stretch', 'fid', 'Path stretch', 'Published FID')]
    if key == 'path-stretch-ifid-direct':
        pairs.append(('ifid', 'fid', 'iFID', 'Published FID'))
    if key == 'path-stretch-fid-replication':
        for row, source in zip(data, rows):
            row['reproduced'] = source[target.replace('published', 'reproduced')]
        pairs.append(('stretch', 'reproduced', 'Path stretch', 'Reproduced FID'))
    if key in ('path-stretch-fid', 'path-stretch-ifid-holdouts'):
        metrics = calibrate(rows, target, loo_only=True)['metrics']
        for field in ('stretch', 'ifid'):
            preds = np.exp(metrics[field]['loo']['log_predictions'][0])
            for row, value in zip(data, preds, strict=True):
                row[field+'_prediction'] = value
        if key == 'path-stretch-ifid-holdouts':
            pairs = [('fid', field+'_prediction', 'Published FID', 'Held-out FID from '+field)
                     for field in ('stretch', 'ifid')]
    fig, axes = panels(SIT[choice]+' · 20 autoencoders', len(pairs))
    for ax, (a, b, xlabel, ylabel) in zip(axes, pairs):
        x, y = np.array([(r[a], r[b]) for r in data]).T
        ax.scatter(x, y, color='#be3536' if key == 'path-stretch-fid' else '#0969da')
        if a != 'fid':
            grid = np.geomspace(x.min(), x.max(), 100)
            ax.plot(grid, np.exp(np.polyval(np.polyfit(np.log(x), np.log(y), 1), np.log(grid))), '--', color='#657481')
        ax.set(xlabel=xlabel, ylabel=ylabel, yscale='log')
        ax.yaxis.set_major_locator(plt.LogLocator(subs=(1, 2, 3, 5, 7)))
        ax.yaxis.set_major_formatter('{x:g}')
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        if key == 'path-stretch-fid':
            ax.set_title(f"Held-out Spearman ρ = {metrics['stretch']['loo']['mean_spearman']:.2f}")
        else:
            ax.set_title(f"Spearman ρ = {spearmanr(x, y).statistic:.2f}")
    return fig, data


def deciles(key, choice, spec):
    data = []
    ylabel = 'Nearest-image distance'
    if key == 'sampling-step-gain':
        name = STEPS[choice]
        ylabel = 'Decrease in nearest-image distance'
        for r in table('figures/sampling-step-dreamsim-gain/gain_by_decile.csv'):
            if r['model'] == name:
                data.append(dict(series=r['steps']+(' step' if r['steps']=='1' else ' steps'), decile=int(r['decile']), value=float(r['dreamsim_decrease'])))
    elif key == 'lockin-deciles':
        name = LOCK[choice]
        ylabel = 'Lock-in time (transcribed)'
        for r in read('figures/steps_minit2i/data/models_je_decile_values.json')['values']:
            if r['series'] == name:
                data.extend(dict(series=r['panel'], decile=i, value=v) for i,v in zip(r['decile'],r['value'],strict=True))
    else:
        name = MODELS[choice]
        for kind in ('joint', 'noise'):
            for r in table(f'figures/drift-codes/data/buckets_by_{kind}_{choice[-1]}.csv'):
                if r['bucket'].isdigit():
                    data.append(dict(series=kind+' JE', decile=int(r['bucket']), value=float(r['dreamsim_nn'])))
    fig, (ax,) = panels(name)
    for label in dict.fromkeys(r['series'] for r in data):
        points = sorted((r['decile'], r['value']) for r in data if r['series'] == label)
        ax.plot(*zip(*points), 'o-', label=label)
    ax.set(xlabel='JE decile', ylabel=ylabel, xticks=range(1,11))
    ax.legend(frameon=False)
    return fig, data


def geometries(key, choice, spec):
    from d1_feature_geometries import matrix, FEATURES, EVALUATORS, leaderboard_tags
    tags = leaderboard_tags()
    rows = [r for r in table(spec['input']) if r['tag'] in tags]
    values = matrix(rows, choice.split('-')[1].upper(), False)
    fig, (ax,) = panels(SIT[choice]+' · Spearman correlation')
    im = ax.imshow(values, cmap='RdBu', vmin=-1, vmax=1, aspect='auto')
    ax.grid(False)
    ax.set_xticks(range(len(EVALUATORS)), [v for k,v in EVALUATORS], rotation=30, ha='right')
    ax.set_yticks(range(len(FEATURES)), [v for k,v in FEATURES])
    fig.colorbar(im, ax=ax)
    return fig, [dict(feature=k, **{a: v for (a,_),v in zip(EVALUATORS,row)}) for (k,_),row in zip(FEATURES,values)]


# The selectable dimension is different for each experiment.
OPTIONS = {
    'size-guidance': ('model', MODELS, size),
    'conditioning-endpoint': ('labels', ('wordnet', 'random', 'ibot'), labels),
    'conditioning-representations-100k': ('labels', LABELS, labels),
    'wordnet-path-stretch': ('labels', LABELS, labels),
    'noise-heuristics-guided-100k': ('score', SCORES, scores),
    'noise-heuristics-buckets-guided-100k': ('score', SCORES, scores),
    'imfxl-score-buckets': ('score', IMF, scores),
    'path-stretch-fid': ('model', SIT, stretch),
    'path-stretch-fid-replication': ('model', SIT, stretch),
    'path-stretch-ifid-holdouts': ('model', SIT, stretch),
    'path-stretch-ifid-direct': ('model', SIT, stretch),
    'd1-feature-geometries': ('model', SIT, geometries),
    'sampling-step-gain': ('model', STEPS, deciles),
    'lockin-deciles': ('model', LOCK, deciles),
    'drift-codes': ('model', ('drifting-b','drifting-l'), deciles),
}


def export(key, choice, spec, directory):
    _, choices, draw = OPTIONS[key]
    if choice not in choices:
        raise ValueError(f'Choose one of {", ".join(choices)}')
    with plt.rc_context():
        paper_fonts.setup('cmu')
        plt.rcParams['axes.prop_cycle'] = plt.cycler(color=[
            '#0969da', '#eb6834', '#238636', '#8250df', '#cf222e', '#57606a'])
        fig, rows = draw(key, choice, spec)
        if not rows:
            raise ValueError(f'No measurements for {choice}')
        directory.mkdir(parents=True, exist_ok=True)
        pdf = directory/f'{choice}.pdf'
        fig.savefig(pdf)
        plt.close(fig)
    path = pdf.with_suffix('.csv')
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {pdf} and {path}')
