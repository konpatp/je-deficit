"""Extend the WordNet pixel path-stretch protocol to learned hierarchies."""

import argparse
from multiprocessing import shared_memory
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import replay_wordnet
from replay_wordnet import load_frozen_inception, load_frozen_original, measured_stretch


# The retained learned-label cohort (label-provenance.json, cohort.npz, labels.npz); set by --labels.
LABEL_DATA = None
METHODS = ("mae", "ibot", "dinov2")
CUTS = (1000, 589, 252, 115, 25)
SEED = 20261116


def load_inputs(original):
    with np.load(replay_wordnet.ORIGINAL / "image-identities.npz", allow_pickle=False) as data:
        cache_ids = data["image_ids"]
    with np.load(replay_wordnet.ORIGINAL / "pairs/wordnet-d04-r0.npz", allow_pickle=False) as data:
        query_ids = data["query_ids"]
    radial = original.read(replay_wordnet.ORIGINAL / "normalization.json")["global_radial_rms"]
    return cache_ids, query_ids, radial


def label_inputs(original):
    provenance = original.read(LABEL_DATA / "label-provenance.json")
    if original.sha(LABEL_DATA / "cohort.npz") != provenance["cohort_sha256"]:
        raise ValueError("The learned-label validation cohort differs from its manifest")
    with np.load(LABEL_DATA / "cohort.npz", allow_pickle=False) as data:
        image_ids = data["image_ids"]
    specs = {}
    with np.load(LABEL_DATA / "labels.npz", allow_pickle=False) as retained:
        for info in provenance["source_files"]:
            tag = info["kind"].split()[0]
            if tag not in METHODS:
                continue
            path = Path(info["path"])
            cut = int(path.stem.removeprefix("labels-k"))
            if cut not in CUTS:
                continue
            if original.sha(path) != info["sha256"]:
                raise ValueError(f"{tag}/{cut}: source labels differ from the manifest")
            full = np.load(path, allow_pickle=False, mmap_mode="r")
            source = full[image_ids]
            published = retained[f"{tag}_k{cut}"]
            mappings = np.unique(np.column_stack((source, published)), axis=0)
            if not (len(mappings) == len(np.unique(source)) == len(np.unique(published))):
                raise ValueError(f"{tag}/{cut}: labels disagree at the retained image IDs")
            specs[f"{tag}-{cut}"] = info
    if len(specs) != len(METHODS) * len(CUTS):
        raise ValueError("The label manifest does not cover every learned cut")
    return specs


def reference_groups(labels, cache_ids, query_ids):
    reference_ids = np.setdiff1d(cache_ids, query_ids, assume_unique=True)
    groups = labels[reference_ids]
    order = np.argsort(groups, kind="stable")
    sizes = np.bincount(groups, minlength=int(labels.max()) + 1)
    offsets = np.concatenate(([0], np.cumsum(sizes)))
    return reference_ids[order], offsets


def select_pairs(bank, labels, query_ids, refs, offsets, rng, limit):
    import torch

    groups = labels[query_ids]
    neighbors = np.full(len(query_ids), -1, dtype=np.int32)
    distances = np.zeros(len(query_ids), dtype=np.float64)
    bank_sizes = np.zeros(len(query_ids), dtype=np.int32)
    for group in np.unique(groups):
        candidates = refs[offsets[group]:offsets[group + 1]]
        if not len(candidates):
            continue
        references = rng.choice(candidates, min(limit, len(candidates)), replace=False)
        reference = torch.as_tensor(bank.get(references), device="cuda", dtype=torch.float64).flatten(1)
        ref_norms = reference.square().sum(1)
        positions = np.flatnonzero(groups == group)
        for start in range(0, len(positions), 64):
            pos = positions[start:start + 64]
            query = torch.as_tensor(bank.get(query_ids[pos]), device="cuda", dtype=torch.float64).flatten(1)
            squared = query.square().sum(1)[:, None] + ref_norms[None, :] - 2 * query @ reference.T
            nearest = squared.argmin(1)
            neighbors[pos] = references[nearest.cpu().numpy()]
            distances[pos] = (query - reference[nearest]).norm(dim=1).cpu().numpy()
            bank_sizes[pos] = len(references)
    keep = bank_sizes > 0
    return dict(query_ids=query_ids[keep], neighbor_ids=neighbors[keep],
                pixel_distance=distances[keep], reference_counts=bank_sizes[keep])


def score_case(original, protocol, args, rank, bank, model, method, cut, labels, query_ids, radial):
    refs, offsets = reference_groups(labels, bank.ids, query_ids)
    for replicate in range(protocol["replicates"]):
        name = f"{method}-k{cut:04d}-r{replicate}"
        result = args.out / "replicates" / f"{name}.json"
        if result.exists():
            continue
        pair_path = args.out / "pairs" / f"{name}.npz"
        if pair_path.exists():
            with np.load(pair_path, allow_pickle=False) as data:
                pairs = {key: data[key] for key in data.files}
        else:
            rng = np.random.default_rng([SEED, METHODS.index(method), cut, replicate])
            pairs = select_pairs(bank, labels, query_ids, refs, offsets, rng, protocol["references"])
            original.save(pair_path, **pairs)
        count = len(pairs["query_ids"])
        if not count:
            raise ValueError(f"{name}: no query has an available same-group reference")
        measure_args = SimpleNamespace(out=args.out, queries=count, batch=protocol["inception_batch"],
                                       chunk=protocol["path_chunk"])
        original.measure(measure_args, rank, bank, model, pairs, name)
        chunks = args.out / "chunks" / name
        full = pairs["reference_counts"] == protocol["references"]
        row = dict(method=method, cut=cut, replicate=replicate, queries_requested=len(query_ids),
                   queries_scored=count, full_reference_queries=int(full.sum()),
                   stretch=measured_stretch(chunks, pairs, radial),
                   stretch_full_bank=measured_stretch(chunks, pairs, radial, full) if full.any() else None)
        original.write(result, row)
        print(row, flush=True)


def worker(rank, args, barrier, cache_name, labels_by_case):
    replay_wordnet.set_run(args.run)  # spawned processes start with fresh module state
    original, protocol = load_frozen_original()
    cache_ids, query_ids, radial = load_inputs(original)
    bank = original.PixelBank(cache_ids, cache_name)
    try:
        bank.load(args, rank)
        barrier.wait()
        model = load_frozen_inception(rank)
        cases = [(method, cut) for cut in CUTS for method in METHODS]
        for method, cut in cases[rank::args.workers]:
            labels = np.load(labels_by_case[f"{method}-{cut}"]["path"], allow_pickle=False, mmap_mode="r")
            score_case(original, protocol, args, rank, bank, model, method, cut, labels, query_ids, radial)
    finally:
        bank.close()


def main():
    import torch.multiprocessing as mp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="retained WordNet run directory")
    parser.add_argument("--labels", type=Path, required=True, help="retained learned-label cohort")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    global LABEL_DATA
    replay_wordnet.set_run(args.run)
    LABEL_DATA = args.labels.resolve()
    if args.workers < 1 or args.out.resolve().is_relative_to(replay_wordnet.ORIGINAL.resolve()):
        parser.error("Use positive workers and an output path separate from Jorge's retained run")
    args.out.mkdir(parents=True, exist_ok=True)
    original, reference_protocol = load_frozen_original()
    labels = label_inputs(original)
    cache = args.out / "pixel-cache"
    if not cache.is_symlink() and not cache.exists():
        cache.symlink_to(replay_wordnet.ORIGINAL / "pixel-cache", target_is_directory=True)
    if cache.resolve() != (replay_wordnet.ORIGINAL / "pixel-cache").resolve():
        raise ValueError("Output directory points at a different pixel cache")
    protocol = dict(schema="conditioning-frozen-pixel-stretch/1", labels=labels, seed=SEED,
                    query_pairs_sha256=original.sha(replay_wordnet.ORIGINAL / "pairs/wordnet-d04-r0.npz"),
                    original_protocol_sha256=original.sha(replay_wordnet.ORIGINAL / "protocol.json"),
                    source_sha256=original.sha(__file__),
                    references="Uniform without replacement, up to 512 same-group cached images; exclude all queries.")
    manifest = args.out / "protocol.json"
    if manifest.exists() and original.read(manifest) != protocol:
        raise ValueError("The output directory belongs to another scoring protocol")
    original.write(manifest, protocol)
    memory = shared_memory.SharedMemory(create=True, size=reference_protocol["cache"]["raw_bytes"])
    try:
        barrier = mp.get_context("spawn").Barrier(args.workers, timeout=600)
        mp.spawn(worker, args=(args, barrier, memory.name, labels), nprocs=args.workers)
    finally:
        memory.close()
        memory.unlink()
    summary = []
    for method in METHODS:
        for cut in sorted(CUTS):
            rows = [original.read(args.out / "replicates" / f"{method}-k{cut:04d}-r{r}.json")
                    for r in range(reference_protocol["replicates"])]
            summary.append(dict(method=method, cut=cut, replicates=rows,
                                stretch=float(np.exp(np.mean(np.log([r["stretch"] for r in rows]))))))
    original.write(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
