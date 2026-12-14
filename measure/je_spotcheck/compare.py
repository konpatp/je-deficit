"""Compare a spot-check rerun (sit_xl_cfg.py) with the saved per-probe energies of the paper's measurement.

    python compare.py RERUN.json [RERUN.json ...] --saved sit-xl-cfg-10k-raw.npz

Same seeds should give the same probe energies up to floating-point batching: the median per-probe relative
difference is below 1e-3. (The largest differences sit at the highest-JE noises, where the sampling map amplifies
rounding from a different batch size; they are reported, not judged.) If the
probe recipe differs, the 8-probe estimates are independent draws of the same per-noise JE: then the median
log-ratio over noises must be near zero (bootstrap 95% interval contains 0) and per-noise ranks must agree."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reruns', type=Path, nargs='+')
    parser.add_argument('--saved', type=Path, required=True)
    args = parser.parse_args()
    saved = np.load(args.saved)
    index = {(int(i), float(c)): n for n, (i, c) in enumerate(zip(saved['ids'], saved['cfg']))}
    rows = [r for path in args.reruns for r in json.loads(path.read_text())['rows']]
    verdict = {}
    for cfg in sorted({r['cfg'] for r in rows}):
        new = np.array([r['probe_energy'] for r in rows if r['cfg'] == cfg])
        old = saved['probe_energy'][[index[r['id'], cfg] for r in rows if r['cfg'] == cfg]]
        rel = np.abs(new - old) / np.abs(old)
        ratio = np.log(new.mean(1) / old.mean(1))
        rng = np.random.default_rng(0)
        boot = np.median(rng.choice(ratio, (10000, len(ratio))), axis=1)
        low, high = np.percentile(boot, [2.5, 97.5])
        rho = float(spearmanr(new.mean(1), old.mean(1)).statistic)
        exact = float(np.median(rel)) < 1e-3
        verdict[cfg] = dict(noises=len(new), median_rel_diff_per_probe=float(np.median(rel)),
                            max_rel_diff_per_probe=float(rel.max()), median_log_ratio=float(np.median(ratio)),
                            ci95=[float(low), float(high)], spearman=rho,
                            passed=bool(exact or (low <= 0 <= high and rho >= 0.9)),
                            match='same probes' if exact else 'independent probes')
    print(json.dumps(verdict, indent=1))
    return 0 if all(v['passed'] for v in verdict.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
