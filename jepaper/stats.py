"""Statistics used in the paper: rank correlation and the ridge-calibrated held-out prediction (Appendix D.1)."""
import numpy as np
from scipy.stats import spearmanr

ALPHAS = np.array([.01, .1, 1., 10., 100.])


def predict(x, y, xt):
    """log FID = mean + nonnegative ridge slope * standardized log metric, for every ridge strength in ALPHAS.

    The intercept is unpenalized; x is standardized with the training mean and population std."""
    mean, sd = x.mean(), x.std()
    sd = sd if sd > 1e-12 else 1.
    z, zt = (x-mean)/sd, (xt-mean)/sd
    slope = np.maximum(z @ (y-y.mean())/(z @ z+ALPHAS), 0.)
    return y.mean()+slope[:, None]*zt[None, :]


def heldout(metric, fid, folds=None, repeats=1, seed=None):
    """Held-out Spearman and log-RMSE of FID predicted from one metric.

    Each fold's ridge strength is chosen by leave-one-out error inside its training encoders only.
    folds=None is leave-one-out."""
    x, y = np.log(metric), np.log(fid)
    n = len(y)
    folds = folds or n
    rng = np.random.default_rng(1927+folds if seed is None else seed)
    spearman, rmse = [], []
    for _ in range(repeats):
        prediction = np.empty(n)
        for test in np.array_split(rng.permutation(n), folds):
            train = np.setdiff1d(np.arange(n), test)
            errors = np.zeros(len(ALPHAS))
            for inner in train:
                keep = train[train != inner]
                errors += (predict(x[keep], y[keep], x[[inner]])[:, 0]-y[inner])**2
            prediction[test] = predict(x[train], y[train], x[test])[errors.argmin()]
        spearman.append(spearmanr(prediction, y).statistic)
        rmse.append(np.sqrt(np.mean((prediction-y)**2)))
    return dict(spearman=float(np.mean(spearman)), log_rmse=float(np.mean(rmse)))
