"""One function per paper result. Each returns the numbers the paper prints, computed from data/."""
import json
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
        s = [stretch[family, r['conditions']] for r in rows]
        for r, v in zip(rows, s):
            out[f"{family}_S_{r['conditions']}"] = v
        out[f'{family}_S_JE_spearman'] = float(spearmanr(s, [r['JE_per_dim'] for r in rows]).statistic)
        out[f'{family}_S_FID_spearman'] = float(spearmanr(s, [r['FID50K'] for r in rows]).statistic)
    return out


def model_size_vs_training():
    """Sec. 4 text (Fig. 7): SiT-B/2 after 500K updates vs SiT-S/2 after 2M updates.

    Both: Euler 50 steps, unguided, 10,000 class-balanced samples, JE = 8 Rademacher probes / 4096 latent dims."""
    b = next(r for r in _load('sit-training.json')['rows'] if r['model'] == 'SiT-B/2' and r['checkpoint_step'] == 500000)
    s = next(r for r in _load('sit-jorge.json')['rows'] if r['model'] == 'SiT-S/2' and r['steps'] == 50 and r['cfg'] == 1.0)
    assert b['steps'] == 50 and b['cfg'] == 1.0 and b['samples'] == s['samples'] == 10000
    return dict(b500k_je_median=b['je_median'], s2m_je_median=s['je_median'],
                b500k_higher_je=float(b['je_median'] > s['je_median']), b500k_fid10k=b['fid_10k'], s2m_fid10k=s['fid_10k'])
