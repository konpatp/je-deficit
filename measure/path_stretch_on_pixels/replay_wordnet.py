"""Replay Jorge's exact 25-condition WordNet pixel-stretch point."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


# The retained WordNet run (frozen source, protocol, pixel cache, pairs); set by --run.
ORIGINAL = None


def set_run(path):
    global ORIGINAL
    ORIGINAL = Path(path).resolve()
    if not (ORIGINAL / "protocol.json").is_file():
        raise SystemExit(f"{ORIGINAL}: not a retained pixel path-stretch run (no protocol.json)")


class SharedPixelSubset:
    """Keep the needed views in RAM after a sequential read of each source block."""

    def __init__(self, path, cache_ids, ids, block_size):
        self.ids = ids
        rows = np.searchsorted(cache_ids, ids)
        if np.any(rows >= len(cache_ids)) or not np.array_equal(cache_ids[rows], ids):
            raise ValueError("A requested image is absent from the shared pixel cache")
        blocks = rows // block_size
        self.pixels = np.empty((len(rows), 3, 256, 256), dtype=np.uint8)

        def load(number):
            source = path / f"{number:04d}.npy"
            receipt = json.loads(source.with_suffix(".json").read_text())
            pixels = np.load(source, allow_pickle=False)
            if hashlib.sha256(memoryview(pixels)).hexdigest() != receipt["pixel_sha256"]:
                raise ValueError(f"{source.name}: pixel cache checksum mismatch")
            selection = blocks == number
            self.pixels[selection] = pixels[rows[selection] % block_size]

        with ThreadPoolExecutor(max_workers=4) as readers:
            for _ in readers.map(load, np.unique(blocks)):
                pass

    def get(self, ids):
        rows = np.searchsorted(self.ids, ids)
        if np.any(rows >= len(self.ids)) or not np.array_equal(self.ids[rows], ids):
            raise ValueError("A requested image is absent from the resident pixel subset")
        return self.pixels[rows]


def median_stretch(distances, feature_steps, radial):
    keep = distances > 1e-6 * np.median(distances)
    stretch = radial * feature_steps[keep].sum(axis=1) / distances[keep]
    return float(np.exp(np.median(np.log(stretch))))


def measured_stretch(path, pairs, radial, mask=slice(None)):
    chunks = []
    for part in sorted(path.glob("*.npz")):
        with np.load(part, allow_pickle=False) as data:
            chunks.append(tuple(data[k] for k in ("query_ids", "neighbor_ids", "feat_steps")))
    queries, neighbors, steps = (np.concatenate(column) for column in zip(*chunks))
    np.testing.assert_array_equal(queries, pairs["query_ids"])
    np.testing.assert_array_equal(neighbors, pairs["neighbor_ids"])
    return median_stretch(pairs["pixel_distance"][mask], steps[mask], radial)


def load_frozen_original():
    frozen = ORIGINAL / "source"
    sys.path[:0] = [str(frozen), str(frozen / "runtime")]
    import conditioning_pixel_path_stretch as original

    protocol = original.read(ORIGINAL / "protocol.json")
    for path, digest in (
        (frozen / "conditioning_pixel_path_stretch.py", "source_sha256"),
        (frozen / "conditioning_path_stretch.py", "helper_sha256"),
        (frozen / "runtime/lipschitz_diffusion/evaluation/inception.py", "inception_source_sha256"),
        (original.SCREEN / "cohort.npz", "cohort_sha256"),
    ):
        if original.sha(path) != protocol[digest]:
            raise ValueError(f"{path.name}: input differs from the original WordNet protocol")
    return original, protocol


def load_frozen_inception(rank=0):
    import torch
    from lipschitz_diffusion.evaluation.inception import load_inception

    torch.set_num_threads(7)
    torch.cuda.set_device(rank)
    if hasattr(torch.backends.cudnn, "conv"):
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.cudnn.conv.fp32_precision = "tf32"
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return load_inception("cuda", root=Path.home() / ".cache/inception")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="retained WordNet run directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    set_run(args.run)
    if args.out.resolve().is_relative_to(ORIGINAL.resolve()):
        parser.error("--out must be separate from Jorge's retained run")
    args.out.mkdir(parents=True, exist_ok=True)

    original, protocol = load_frozen_original()
    args.queries = protocol["queries"]
    args.batch = protocol["inception_batch"]
    args.chunk = protocol["path_chunk"]
    radial = original.read(ORIGINAL / "normalization.json")["global_radial_rms"]
    cohort, meta = original.load_cohort(), original.read(original.SCREEN / "cohort.json")
    needed = [cohort["wordnet_query_ids"][:args.queries]]
    for record in original.condition_records(cohort, meta, 4, args.queries):
        needed.extend(original.references(cohort, record, "wordnet", rep)
                      for rep in range(protocol["replicates"]))
    with np.load(ORIGINAL / "image-identities.npz", allow_pickle=False) as data:
        cache_ids = data["image_ids"]
    bank = SharedPixelSubset(ORIGINAL / "pixel-cache", cache_ids, np.unique(np.concatenate(needed)),
                             protocol["cache"]["block_size"])

    model = load_frozen_inception()

    medians = []
    for replicate in range(protocol["replicates"]):
        name = original.case_name("wordnet", 4, replicate)
        pairs = original.select_pairs(args, 0, bank, cohort, meta, "wordnet", 4, replicate)
        with np.load(ORIGINAL / "pairs" / f"{name}.npz", allow_pickle=False) as data:
            for key in ("query_ids", "neighbor_ids", "pixel_distance"):
                np.testing.assert_array_equal(pairs[key], data[key])
        original.measure(args, 0, bank, model, pairs, name)
        medians.append(measured_stretch(args.out / "chunks" / name, pairs, radial))

    with (ORIGINAL / "depth-scores.csv").open() as stream:
        target = next(float(row["S"]) for row in csv.DictReader(stream)
                      if row["assignment"] == "wordnet" and row["depth"] == "4")
    replayed = float(np.exp(np.mean(np.log(medians))))
    np.testing.assert_allclose(replayed, target, rtol=0.001, atol=0)
    result = dict(conditions=25, original=target, replayed=replayed, replicate_medians=medians)
    original.write(args.out / "wordnet-replay.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
