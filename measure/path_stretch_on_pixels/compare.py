"""Join frozen-hierarchy stretch with the existing 100K JE and FID-50K."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


METHODS = ("wordnet", "permuted", "mae", "ibot", "dinov2")
CUTS = (1, 25, 115, 252, 589, 1000)
WORDNET_DEPTHS = dict(zip((0, 4, 6, 7, 9, 16), CUTS))


def correlate(rows, key):
    values = np.asarray([[row["stretch"], row[key]] for row in rows])
    rho = spearmanr(values[:, 0], values[:, 1]).statistic
    return float(rho) if np.isfinite(rho) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("learned", type=Path, help="learned-hierarchy summary.json")
    parser.add_argument("wordnet", type=Path, help="retained WordNet depth-scores.csv")
    parser.add_argument("targets", type=Path, help="retained noise-count-summary.json")
    args = parser.parse_args()
    targets = json.loads(args.targets.read_text())
    if targets["FID_samples"] != 50_000 or 100_000 not in targets["JE_samples"]:
        raise ValueError("Expected the paper's 100K JE and FID-50K measurements")
    reference = {(row["family"], row["k"]): row for row in targets["rows"]}
    measurements = {(row["method"], row["cut"]): row for row in json.loads(args.learned.read_text())}
    with args.wordnet.open() as stream:
        for row in csv.DictReader(stream):
            method, cut = row["assignment"], WORDNET_DEPTHS[int(row["depth"])]
            measurements[method, cut] = dict(method=method, cut=cut, stretch=float(row["S"]))
    rows = []
    for method in METHODS:
        for cut in CUTS:
            # Every hierarchy shares the original unconditional model and pixel-path point.
            key = ("wordnet", 1) if cut == 1 else (method, cut)
            data, target = measurements[key], reference[key]
            row = dict(method=method, cut=cut, stretch=data["stretch"],
                       generator_je=target["median100K"], fid50k=target["FID50K"])
            if "replicates" in data:
                reps = data["replicates"]
                row["full_bank_queries"] = [rep["full_reference_queries"] for rep in reps]
                row["scored_queries"] = [rep["queries_scored"] for rep in reps]
                full_bank = [rep["stretch_full_bank"] for rep in reps]
                row["stretch_full_bank"] = (float(np.exp(np.mean(np.log(full_bank))))
                                            if all(value is not None for value in full_bank) else None)
            rows.append(row)
    correlations = {}
    for method in METHODS:
        family = [row for row in rows if row["method"] == method]
        correlations[method] = {
            label: {key: correlate(group, key) for key in ("generator_je", "fid50k")}
            for label, group in (("including_root", family), ("nontrivial_cuts", family[1:]))
        }
    print(json.dumps(dict(rows=rows, spearman=correlations), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
