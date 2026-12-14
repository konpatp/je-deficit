"""One function per paper result. Each returns the numbers the paper prints, computed from data/."""
import json
import numpy as np
from pathlib import Path

from scipy.stats import spearmanr

from .stats import heldout

DATA = Path(__file__).resolve().parent.parent/'data'


def _load(name):
    return json.loads((DATA/name).read_text())


def path_stretch_leaderboard():
    """Fig. 10 and the D.1 held-out table: 20 iFID-leaderboard encoders with published SiT-B and SiT-XL FID."""
    rows = [r for r in _load('d1-imagenet.json')['rows'] if r['published_b'] is not None and r['published_xl'] is not None]
    out = dict(n=len(rows))
    for size in ['b', 'xl']:
        fid = [r[f'published_{size}'] for r in rows]
        for metric, name in [('stretch', 'S'), ('ifid', 'iFID')]:
            h = heldout([r[metric] for r in rows], fid)
            out[f'{size}_{name}_loo_spearman'] = h['spearman']
            out[f'{size}_{name}_loo_log_rmse'] = h['log_rmse']
    out['xl_S_direct_spearman'] = float(spearmanr([r['stretch'] for r in rows], [r['published_xl'] for r in rows]).statistic)
    return out


def _conditioning(family):
    data = _load('conditioning-representations-100k.json')
    assert data['JE_samples'] == 100000 and data['FID_samples'] == 50000
    rows = sorted((r for r in data['rows'] if r['summary'] == 'median' and r['assignment'] == family), key=lambda r: r['depth'])
    return rows


def conditioning_endpoint():
    """Fig. 12 (main) and Fig. 39: median JE on 100K noises vs FID-50K per conditioning family."""
    out = {}
    for family in ['wordnet', 'permuted', 'ibot', 'mae', 'dinov2']:
        rows = _conditioning(family)
        out[f'{family}_je_fid_spearman'] = float(spearmanr([r['JE_per_dim'] for r in rows], [r['FID50K'] for r in rows]).statistic)
    return out


def wordnet_path_stretch():
    """Appendix D.3 text and Fig. 40: path stretch, median JE and FID-50K from depth 0 to depth 16."""
    stretch = {(r['assignment'], r['depth']): r['S'] for r in _load('d1-measurements.json')['conditioning']['rows']}
    w = _conditioning('wordnet')
    p = _conditioning('permuted')
    ps = [stretch['permuted', r['depth']] for r in p]
    return dict(wordnet_S_root=stretch['wordnet', 0], wordnet_S_depth16=stretch['wordnet', 16],
                wordnet_JE_root=w[0]['JE_per_dim'], wordnet_JE_depth16=w[-1]['JE_per_dim'],
                wordnet_FID50K_root=w[0]['FID50K'], wordnet_FID50K_depth16=w[-1]['FID50K'],
                permuted_S_min=min(ps), permuted_S_max=max(ps))


def learned_path_stretch():
    """App. D.4 table: path stretch on pixels per hierarchy and cut, and its Spearman with median JE / FID-50K across the five cuts."""
    stretch = {(r['method'], r['cut']): r['stretch'] for r in _load('conditioning-path-stretch-on-pixels.json')['rows']}
    out = {}
    for family in ['wordnet', 'permuted', 'mae', 'ibot', 'dinov2']:
        rows = [r for r in _conditioning(family) if r['conditions'] > 1]
        if family == "ibot":
            out.update({f"ibot_{r['conditions']}": r["JE_per_dim"] for r in rows})
        s = [stretch[family, r['conditions']] for r in rows]
        for r, v in zip(rows, s):
            out[f"{family}_S_{r['conditions']}"] = v
        out[f'{family}_S_JE_spearman'] = float(spearmanr(s, [r['JE_per_dim'] for r in rows]).statistic)
        out[f'{family}_S_FID_spearman'] = float(spearmanr(s, [r['FID50K'] for r in rows]).statistic)
    return out


def model_size_vs_training():
    """Sec. 4 text (Fig. 7): SiT-B/2 after 500K updates vs SiT-S/2 after 2M updates.

    Both: Euler 50 steps, unguided, 10,000 class-balanced samples, JE = 8 Rademacher probes / 4096 latent dims."""
    b = next(r for r in _load('../figure_sources/data/sit-training.json')['rows'] if r['model'] == 'SiT-B/2' and r['checkpoint_step'] == 500000)
    s = next(r for r in _load('../figure_sources/data/sit-jorge.json')['rows'] if r['model'] == 'SiT-S/2' and r['steps'] == 50 and r['cfg'] == 1.0)
    assert b['steps'] == 50 and b['cfg'] == 1.0 and b['samples'] == s['samples'] == 10000
    return dict(b500k_je_median=b['je_median'], s2m_je_median=s['je_median'],
                b500k_higher_je=float(b['je_median'] > s['je_median']), b500k_fid10k=b['fid_10k'], s2m_fid10k=s['fid_10k'])


def encoder_cutoffs():
    """D.1 selects on reproduced B once, then drops missing outcomes per column."""
    rows = _load('d1-imagenet.json')['rows']
    out = {}
    for cutoff in (50, 60, 70, 80):
        cohort = [r for r in rows if r['reproduced_b'] < cutoff]
        for size in ('b', 'xl'):
            for source in ('reproduced', 'published'):
                key = f'{source}_{size}'
                selected = [r for r in cohort if r[key] is not None]
                prefix = f'{key}_{cutoff}'
                out[prefix + '_n'] = len(selected)
                for metric in ('ifid', 'stretch'):
                    out[f'{prefix}_{metric}'] = spearmanr(
                        [r[metric] for r in selected], [r[key] for r in selected]).statistic
    return out


def direction_ablation():
    rows = {r['tag']: r for r in _load('d1-imagenet.json')['rows']
            if r['published_b'] is not None and r['published_xl'] is not None}
    with np.load(DATA/'d1-path-je-all25/paths.npz') as paths:
        indices = [paths['tags'].tolist().index(tag) for tag in rows]
        x, y = paths['stretch'][indices], paths['root_je'][indices]
    out = {'within': np.median([spearmanr(a, b).statistic for a, b in zip(x, y)])}
    for size in ('b', 'xl'):
        for source in ('reproduced', 'published'):
            fid = [r[f'{source}_{size}'] for r in rows.values()]
            out[f'{source}_{size}'] = spearmanr(np.median(x, axis=1), fid).statistic
        published = [r[f'published_{size}'] for r in rows.values()]
        out[f'all_{size}'] = spearmanr(np.median(y, axis=1), published).statistic
    return out


def decoder_sensitivity():
    """D.2. Independently check the plotted rank residuals by partial correlation."""
    rows = _load('d2-measurements.json')['rows']
    def column(key):
        return np.array([row[key] for row in rows])

    out = {}
    def compare(name, x, y, control, keep=slice(None)):
        ranks = spearmanr(np.column_stack((x, y, control))[keep]).statistic
        xy, xc, yc = ranks[0, 1], ranks[0, 2], ranks[1, 2]
        out[name] = xy
        out[name + '_adjusted'] = (xy - xc*yc) / np.sqrt((1 - xc**2)*(1 - yc**2))

    variance = column('latent_variance')
    path = column('decoder_perceptual_stretch')
    je, stretch = column('b_generator'), column('generator_stretch')
    fid = column('published_sit_b_fid')
    for size in ('b', 'xl'):
        control = column(f'published_sit_{size}_fid')
        generator = column(size + '_generator')
        for metric in ('pixel', 'inception'):
            decoder = column('real_' + metric)
            compare(f'scaled_{size}_{metric}', decoder*variance, generator/variance, control)
        for source in ('reproduced', 'published'):
            control = column(f'{source}_sit_{size}_fid')
            suffix = f'_{source}_{size}'
            for model in ('b', 'xl'):
                for metric in ('pixel', 'inception'):
                    compare(f'{model}_{metric}' + suffix, column('real_' + metric),
                            column(model + '_generator'), control)
            compare('path_je' + suffix, path, je, control)
            compare('path_stretch' + suffix, path, stretch, control)
    for metric in ('pixel', 'inception'):
        compare('generated_' + metric, column('b_' + metric), je, fid)
    flux = column('tag') == 'flux-shift'
    compare('without_flux', path, je, fid, ~flux)
    out['flux_stretch'] = stretch[flux].item()
    out['flux_root_je'] = np.sqrt(je[flux]).item()
    return out


def noise_selection():
    from .selection import imf, guided
    out = imf(DATA) | guided(DATA)
    measurements = _load('evaluation.json')
    fid = measurements['imf_fid']
    out.update(je_first=fid['je'][0], je_last=fid['je'][-1],
               nll_first=fid['negative_log_density'][0], nll_second=fid['negative_log_density'][1],
               nll_last=fid['negative_log_density'][-1])
    for model, calls in measurements['plain'].items():
        for key, group in zip(('low_je','high_je','likely','unlikely'), zip(*calls.values())):
            out[f'{model}_{key}'] = sum(bits.count('1') for bits in group)
    return out


def drifting():
    out = {}
    for model in ('b', 'l'):
        with np.load(DATA/f'drift-{model}.npz') as run:
            scores = run['clip']
            centered = scores - scores.mean((1,2), keepdims=True)
            for axis, key in [(1,'code'), (2,'noise')]:
                out[f'{model}_{key}'] = 100 * np.mean(centered.mean(axis).var(1) / centered.var((1,2)))
            out[model + '_ratio'] = run['finite'].mean() / run['linear'].mean()
            out[model + '_rank'] = spearmanr(run['finite'], run['linear']).statistic
    fid = _load('evaluation.json')['drift_fid']
    out.update(first=fid[0], best=min(fid), last=fid[-1])
    return out


def sampling_steps():
    d = _load('evaluation.json')
    out = {}
    for model, gains in d['gain'].items():
        out[model + '_gap'] = gains[-1] - gains[0]
        out[model + '_mean'] = np.mean(gains)
    from .selection import ranked
    for model, fid in d['fid'].items():
        with np.load(DATA/('shortcut-' + model.split('-')[1].lower() + '.npz')) as runs:
            gain = ranked(runs['one'] - runs['eight'], runs['je'])
        delta = gain[:, -1] - gain[:, 0]
        out[model + '_gap'] = delta.mean()
        out[model + '_mean'] = gain.mean()
        if model == 'Shortcut-B':
            samples = np.random.default_rng(20261210).integers(1000, size=(5000, 1000))
            out['low'], out['high'] = np.quantile(delta[samples].mean(1), [.025, .975])
        out[model + '_fid'] = fid['1'] - fid['8']
    return out


def toy():
    points = _load('../figure_sources/data/toy-stretch/measurements.json')['points']
    out = {}
    for model in ('w32x2','w64x3'):
        rows = [p for p in points if p['architecture'] == model]
        for metric in ('amplification','generation_error'):
            values = []
            for target in sorted({p['target'] for p in rows}):
                group = [p for p in rows if p['target'] == target]
                values.append(spearmanr([p['score'] for p in group], [p[metric] for p in group]).statistic)
            out[model + '_' + metric] = np.mean(values)
        for p in rows:
            if p['numerical_flag']:
                for edge in ('low', 'high'):
                    out[model + '_' + edge] = p['amplification_numerical_' + edge]
    return out


def original_cohort():
    """Table 1 of Xu et al. (arXiv:2603.05630). RAE lacks published SiT-B FID."""
    tags = 'sdvae invae flux-shift qw-shift sd3 eqvae vavae softvq maetok detok dmvae repae rae-shift'.split()
    out = {}
    for size in ('b', 'xl'):
        target = 'published_' + size
        rows = [r for r in _load('d1-imagenet.json')['rows'] if r['tag'] in tags and r[target] is not None]
        out[size + '_n'] = len(rows)
        for key in ('ifid', 'stretch'):
            scores = heldout([r[key] for r in rows], [r[target] for r in rows])
            for metric, value in scores.items():
                out[f'{size}_{key}_{metric}'] = value
    return out


def reference_geometries():
    import csv
    from collections import defaultdict
    with (DATA/'activation-alignment.csv').open() as f:
        layers = list(csv.DictReader(f))
    out = {feature: np.mean([float(r['cka_debiased']) for r in layers if r['feature'] == feature])
           for feature in ('inception','mae/cls')}
    cohort = [r for r in _load('d1-imagenet.json')['rows'] if r['reproduced_b'] < 60]
    fid = [r['reproduced_b'] for r in cohort]
    out['baseline'] = spearmanr([r['stretch'] for r in cohort], fid).statistic
    scores = defaultdict(lambda: defaultdict(list))
    with (DATA/'reference-stretch.csv').open() as f:
        for r in csv.DictReader(f):
            key = r['reference'] + '_' + r['kind'] + '_' + r['timestep']
            scores[key][r['tag']].append(float(r['score']))
    for key, by_tag in scores.items():
        # Average log scores across the three seeds of the random control.
        values = [np.mean(np.log(by_tag[r['tag']])) for r in cohort]
        out[key] = spearmanr(values, fid).statistic
    return out
