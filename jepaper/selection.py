"""Recompute the selection results. Rows are classes and columns are noises."""
import numpy as np
from scipy.stats import rankdata, spearmanr


def correlations(x, y):
    """Spearman by class, with average ranks for ties."""
    a, b = [rankdata(t, axis=1) - (t.shape[1]+1)/2 for t in (x, y)]
    return (a*b).sum(1) / np.sqrt((a*a).sum(1)*(b*b).sum(1))


def ranked(values, scores):
    return np.take_along_axis(values, scores.argsort(axis=1, kind='stable'), axis=1)


def imf(data):
    out = {}
    with np.load(data/'imf-xl.npz') as pool:
        distance = pool['dreamsim']
        out['all'] = distance.mean()
        out['trace'] = np.median(pool['trace_over_d'])
        out['delta_rank'] = spearmanr(pool['je_jvp'].ravel(), pool['je_delta'].ravel()).statistic
        means = {}
        for name, key in [('je','je_vjp8_stored'), ('delta','je_delta'), ('lip','sigma'), ('nll','nll')]:
            score = pool[key]
            ordered = ranked(distance, score)
            means[name] = ordered[:, :10].mean(1)
            out[name + '_best10'] = means[name].mean()
            out[name + '_within'] = correlations(score, distance).mean()
            if name in ('je', 'nll'):
                out[name + '_pooled'] = spearmanr(score.ravel(), distance.ravel()).statistic
            if name == 'je':
                out['best20'], out['worst20'] = ordered[:, :20].mean(), ordered[:, -20:].mean()
        out['xl1_rank'] = spearmanr(pool['je_vjp8_stored'].ravel(), pool['sigma'].ravel()).statistic
        samples = np.random.default_rng(42).integers(1000, size=(10000, 1000), dtype=np.int32)
        for key in ('lip','nll'):
            difference = means[key] - means['je']
            out[key + '_gap'] = difference.mean()
            out[key + '_low'], out[key + '_high'] = np.quantile(
                difference[samples].mean(1), [.025, .975])
    for name in ('b1','b8','xl8','gan'):
        with np.load(data/f'selection-{name}.npz') as pool:
            d = pool['dreamsim_nn']
            out[name + '_gap'] = (ranked(d, pool['sigma_max'])[:, :10] -
                                  ranked(d, pool['je'])[:, :10]).mean()
            out[name + '_rank'] = spearmanr(pool['je'].ravel(), pool['sigma_max'].ravel()).statistic
    return out


def guided(data):
    out = {}
    # SiT noise i has class 337*i mod 1000. Keep increasing noise IDs within class.
    order = np.argsort(337*np.arange(100000) % 1000, kind='stable')
    with np.load(data/'guided100k/images.npz') as images, np.load(data/'guided100k/scores.npz') as scores:
        likelihood = -scores['negative_log_density'][order].reshape(1000, 100)
        instability = scores['inversion_instability'][order].reshape(1000, 100)
        out['agreement'] = np.median(correlations(likelihood, instability))
        top = [a.argsort(axis=1)[:, -20:] for a in (likelihood, instability)]
        out['shared_percent'] = 100 * np.mean([len(set(a) & set(b))/20 for a, b in zip(*top)])
        for key in ('je', 'negative_log_density', 'inversion_instability'):
            score = scores[key][order].reshape(1000, 100)
            d = ranked(images['dreamsim_nn'], score)
            gap = d[:, -20:].mean(1) - d[:, :20].mean(1)
            out[key + '_gap'] = gap.mean()
            out[key + '_classes'] = 100*(gap > 0).mean()
            if key == 'negative_log_density':
                out['log_likelihood_webp'] = np.median(correlations(-score, images['webp']))
            else:
                out[key + '_webp'] = np.median(correlations(score, images['webp']))
    with np.load(data/'guided-pair.npz') as pair:
        je, nll = pair['je'], pair['negative_log_density']
        out['lorikeet'], out['retriever'] = correlations(je, nll)
        out['overlap'] = max(len(set(a[:16]) & set(b[:16])) for a, b in zip(
            je.argsort(axis=1), nll.argsort(axis=1)))
    return out
