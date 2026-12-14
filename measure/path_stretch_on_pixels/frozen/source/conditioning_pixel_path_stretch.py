"""Condition-restricted pixel neighbours and pixel paths, measured by Inception.

Uses the exact query/reference identities and fixed image views of the latent
experiment. Four workers share a resumable scratch cache of original RGB crops.
No VAE, generator evaluation, or fitting is performed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import multiprocessing as mp
from multiprocessing import shared_memory
import os
from pathlib import Path
import time

import numpy as np

from conditioning_path_stretch import (
    ASSIGNMENTS, BASE, DEPTHS, SCREEN, case_name, cases, correlation, read, save as save_arrays, sha, write,
)

DATA = Path('<cluster path>')
MOMENTS = Path('<cluster path>')
CALIBRATION = BASE / 'imagenet-data-L-20261113/calibration-ids.npz'
DEFAULT_OUT = Path('<cluster path>')
DIMENSION = 3 * 256 * 256
CACHE_BLOCK = 2048


def save(path, **arrays):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_arrays(path, **arrays)


def progress(args, rank, phase, **values):
    record = dict(rank=rank, phase=phase, unix_time=time.time(), **values)
    write(args.out / f'progress-{rank}.json', record)
    os.write(1, (json.dumps(record) + '\n').encode())


def load_cohort():
    with np.load(SCREEN / 'cohort.npz') as archive:
        return {k: archive[k] for k in archive.files if k != 'endpoint_slot_ids'}


def condition_records(cohort, meta, depth, queries):
    groups = cohort[f'condition_{depth:02d}'][:queries]
    return [r for r in meta['records'] if r['depth'] == depth
            and np.any(groups == r['condition'])]


def references(cohort, record, assignment, replicate):
    slots = cohort['reference_slot_ids'][record['index'], replicate, :512]
    refs = slots if assignment == 'wordnet' else cohort['permutation_inverse'][slots]
    assert len(refs) == 512 and np.all(refs >= 0) and len(np.unique(refs)) == 512
    assert not np.isin(refs, cohort[f'{assignment}_query_ids']).any()
    return refs


def initialize(args):
    args.out.mkdir(parents=True, exist_ok=True)
    cohort, meta = load_cohort(), read(SCREEN / 'cohort.json')
    manifest = read(DATA / 'dataset.json')
    assert manifest == read(MOMENTS / 'latents.json')['source']
    index = np.load(DATA / 'index.npy')
    assert np.array_equal(index[:, 2], np.load(MOMENTS / 'labels.npy'))
    with np.load(CALIBRATION) as archive:
        calibration_ids = archive['image_ids']
    needed = [calibration_ids]
    for assignment, depth, replicate in cases(args.replicates):
        needed.append(cohort[f'{assignment}_query_ids'][:args.queries])
        needed.extend(references(cohort, r, assignment, replicate)
                      for r in condition_records(cohort, meta, depth, args.queries))
    ids = np.unique(np.concatenate(needed)).astype(np.int32)
    protocol = dict(
        schema='conditioning-pixel-path-stretch/2',
        source_sha256=sha(__file__), helper_sha256=sha(Path(__file__).with_name('conditioning_path_stretch.py')),
        inception_source_sha256=sha(args.inception_source),
        cohort_sha256=sha(SCREEN / 'cohort.npz'), target_sha256=sha(SCREEN / 'model-targets.npz'),
        calibration_sha256=sha(CALIBRATION), image_manifest_sha256=sha(DATA / 'dataset.json'),
        image_index_sha256=sha(DATA / 'index.npy'), archive=dict(path=str(DATA / 'ILSVRC2012_img_train.tar'),
            bytes=(DATA / 'ILSVRC2012_img_train.tar').stat().st_size,
            recorded_sha256=manifest['archive_sha256'], rehashed=False),
        needed_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
        queries=args.queries, references=512, replicates=args.replicates, depths=DEPTHS,
        assignments=ASSIGNMENTS, path_nodes=9, workers=args.workers,
        inception_batch=args.batch, path_chunk=args.chunk,
        preprocessing='Original indexed JPEG -> RGB -> ADM antialiased center crop 256 -> saved fixed horizontal flip.',
        input='Original image pixels, not VAE reconstructions; uint8 RGB coordinates 0..255.',
        pairing='Euclidean nearest among the same 512 query-excluded references per condition and replicate.',
        path='Straight pixel interpolation at t=0,1/8,...,1; floor to uint8 for the existing FID Inception.',
        primary='S = global pixel radial RMS * Inception path length / Euclidean pixel endpoint distance; geometric mean of replicate medians.',
        normalization='Population sum of coordinate variances on the same fixed 16384 calibration images; no condition-specific rescaling.',
        numerics='FP64 exact integer-valued dot products for pixel neighbours and distances; FP32 Inception with TF32; FP64 feature norms.',
        exclusion='Distances <= 1e-6 times the case median excluded as numerical duplicates.',
        targets='Existing latent-generator median JE/d and FID5K; no new generators or FID evaluations.',
        evaluation='Pearson, log-log Pearson and Spearman across six depths, also excluding shared depth zero; no outcome-based selection.',
        cache=dict(images=len(ids), raw_bytes=int(len(ids) * DIMENSION), block_size=CACHE_BLOCK),
        memory='One shared RAM array, filled by sequential cache reads on four workers; no random scratch mmap reads during measurement.',
        cache_source=str(args.reuse_pixel_cache_from) if args.reuse_pixel_cache_from else None,
    )
    if args.reuse_pixel_cache_from:
        previous = read(args.reuse_pixel_cache_from / 'protocol.json')
        for key, value in protocol.items():
            if key not in {'schema', 'source_sha256', 'memory', 'cache_source'}:
                assert previous[key] == value, f'Cache source protocol differs: {key}'
        with np.load(args.reuse_pixel_cache_from / 'image-identities.npz') as archive:
            assert np.array_equal(archive['image_ids'], ids)
            assert np.array_equal(archive['calibration_ids'], calibration_ids)
        cache_source = args.reuse_pixel_cache_from / 'pixel-cache'
        for start in range(0, len(ids), CACHE_BLOCK):
            path = cache_source / f'{start // CACHE_BLOCK:04d}.npy'
            receipt = read(path.with_suffix('.json'))
            assert receipt['start'] == start and receipt['stop'] == min(start + CACHE_BLOCK, len(ids))
            assert path.stat().st_size == receipt['bytes']
        cache_link = args.out / 'pixel-cache'
        if not cache_link.exists():
            cache_link.symlink_to(cache_source, target_is_directory=True)
        assert cache_link.resolve() == cache_source.resolve()
    if (args.out / 'protocol.json').exists():
        assert read(args.out / 'protocol.json') == protocol, 'Protocol changed; use a new output directory.'
    else:
        write(args.out / 'protocol.json', protocol)
    save(args.out / 'image-identities.npz', image_ids=ids, calibration_ids=calibration_ids)
    return protocol


def prepare_pixels(args, rank, cohort, ids):
    from PIL import Image
    index = np.load(DATA / 'index.npy', mmap_mode='r')
    fd = os.open(DATA / 'ILSVRC2012_img_train.tar', os.O_RDONLY)
    views = cohort['fixed_views']

    def crop(image_id):
        offset, size, _ = map(int, index[image_id])
        encoded = os.pread(fd, size, offset)
        assert len(encoded) == size
        with Image.open(io.BytesIO(encoded)) as original:
            image = original.convert('RGB')
            while min(image.size) >= 512:
                image = image.resize(tuple(x // 2 for x in image.size), Image.Resampling.BOX)
            scale = 256 / min(image.size)
            image = image.resize(tuple(round(x * scale) for x in image.size), Image.Resampling.BICUBIC)
            pixels = np.asarray(image)
            y, x = (pixels.shape[0] - 256) // 2, (pixels.shape[1] - 256) // 2
            pixels = pixels[y:y + 256, x:x + 256]
            assert views[image_id] in (0, 1)
            if views[image_id]:
                pixels = pixels[:, ::-1]
            return np.ascontiguousarray(pixels.transpose(2, 0, 1))

    folder = args.out / 'pixel-cache'
    folder.mkdir(exist_ok=True)
    starts = list(range(0, len(ids), CACHE_BLOCK))[rank::args.workers]
    total = sum(min(CACHE_BLOCK, len(ids) - s) for s in starts)
    completed = fresh = 0
    started = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for start in starts:
                stop = min(start + CACHE_BLOCK, len(ids))
                path = folder / f'{start // CACHE_BLOCK:04d}.npy'
                receipt = path.with_suffix('.json')
                if receipt.exists():
                    state = read(receipt)
                    assert path.stat().st_size == state['bytes']
                    assert state['start'] == start and state['stop'] == stop
                    completed += stop - start
                    continue
                temporary = path.with_suffix('.partial.npy')
                array = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint8,
                                                  shape=(stop - start, 3, 256, 256))
                digest = hashlib.sha256()
                for offset in range(start, stop, 64):
                    block = np.stack(list(pool.map(crop, ids[offset:min(offset + 64, stop)])))
                    array[offset - start:offset - start + len(block)] = block
                    digest.update(block.tobytes())
                array.flush()
                del array
                temporary.replace(path)
                write(receipt, dict(start=start, stop=stop, bytes=path.stat().st_size,
                                    pixel_sha256=digest.hexdigest()))
                completed += stop - start
                fresh += stop - start
                elapsed = time.monotonic() - started
                rate = fresh / elapsed
                progress(args, rank, 'preparing matched pixel crops', images=completed, total=total,
                         new_images_per_second=rate, remaining_preparation_seconds=(total - completed) / rate)
    finally:
        os.close(fd)


class PixelBank:
    def __init__(self, ids, memory_name):
        self.ids = ids
        self.memory = shared_memory.SharedMemory(name=memory_name)
        self.array = np.ndarray((len(ids), 3, 256, 256), dtype=np.uint8, buffer=self.memory.buf)

    def load(self, args, rank):
        starts = list(range(0, len(self.ids), CACHE_BLOCK))[rank::args.workers]
        total = sum(min(CACHE_BLOCK, len(self.ids) - s) for s in starts)
        completed, started = 0, time.monotonic()
        for start in starts:
            stop = min(start + CACHE_BLOCK, len(self.ids))
            path = args.out / 'pixel-cache' / f'{start // CACHE_BLOCK:04d}.npy'
            pixels = np.load(path)
            assert pixels.dtype == np.uint8 and pixels.shape == (stop - start, 3, 256, 256)
            assert hashlib.sha256(memoryview(pixels)).hexdigest() == read(path.with_suffix('.json'))['pixel_sha256']
            self.array[start:stop] = pixels
            del pixels
            completed += stop - start
            elapsed = time.monotonic() - started
            progress(args, rank, 'loading pixel cache into shared RAM', images=completed, total=total,
                     images_per_second=completed / elapsed,
                     remaining_loading_seconds=(total - completed) * elapsed / completed)

    def close(self):
        del self.array
        self.memory.close()

    def get(self, ids):
        rows = np.searchsorted(self.ids, ids)
        assert np.all(rows < len(self.ids)) and np.array_equal(self.ids[rows], ids)
        return self.array[rows]


def normalize(args, bank, calibration_ids):
    import torch
    sums = torch.zeros(DIMENSION, device='cuda', dtype=torch.float64)
    squares = torch.zeros_like(sums)
    for start in range(0, len(calibration_ids), 64):
        x = torch.as_tensor(bank.get(calibration_ids[start:start + 64]), device='cuda',
                            dtype=torch.float64).flatten(1)
        sums += x.sum(0)
        squares += x.square().sum(0)
    variance = squares / len(calibration_ids) - (sums / len(calibration_ids)).square()
    assert torch.all(variance >= 0)
    write(args.out / 'normalization.json', dict(
        dimension=DIMENSION, global_variance=float(variance.mean()),
        global_radial_rms=float(variance.sum().sqrt()), calibration_images=len(calibration_ids),
        units='RGB pixel coordinates 0..255; uniform scale and offset cancel in normalized stretch.'))


def select_pairs(args, rank, bank, cohort, meta, assignment, depth, rep):
    import torch
    path = args.out / 'pairs' / (case_name(assignment, depth, rep) + '.npz')
    if path.exists():
        with np.load(path) as archive:
            return {k: archive[k] for k in archive.files}
    qi = cohort[f'{assignment}_query_ids'][:args.queries]
    groups = cohort[f'condition_{depth:02d}'][:args.queries]
    neighbors = np.full(len(qi), -1, dtype=np.int32)
    distances = np.zeros(len(qi), dtype=np.float64)
    records = condition_records(cohort, meta, depth, args.queries)
    started = time.monotonic()
    for j, record in enumerate(records):
        refs = references(cohort, record, assignment, rep)
        reference = torch.as_tensor(bank.get(refs), device='cuda', dtype=torch.float64).flatten(1)
        reference_norm = reference.square().sum(1)
        positions = np.flatnonzero(groups == record['condition'])
        for start in range(0, len(positions), 64):
            pos = positions[start:start + 64]
            query = torch.as_tensor(bank.get(qi[pos]), device='cuda', dtype=torch.float64).flatten(1)
            square_dist = query.square().sum(1)[:, None] + reference_norm[None] - 2 * query @ reference.T
            ix = square_dist.argmin(1)
            dist = (query - reference[ix]).norm(dim=1)
            neighbors[pos] = refs[ix.cpu().numpy()]
            distances[pos] = dist.cpu().numpy()
        if j % 50 == 0 or j + 1 == len(records):
            progress(args, rank, 'selecting pixel neighbours', case=case_name(assignment, depth, rep),
                     conditions=j + 1, total_conditions=len(records), seconds=time.monotonic() - started)
    assert np.all(neighbors >= 0) and np.isfinite(distances).all()
    result = dict(query_ids=qi, neighbor_ids=neighbors, condition=groups, pixel_distance=distances)
    save(path, **result)
    return result


def measure(args, rank, bank, model, pairs, name):
    import torch
    started, measured = time.monotonic(), 0
    with torch.inference_mode():
        for start in range(0, args.queries, args.chunk):
            stop = min(start + args.chunk, args.queries)
            path = args.out / 'chunks' / name / f'{start:05d}.npz'
            if path.exists():
                continue
            steps, coarse, chords = [], [], []
            for offset in range(start, stop, args.batch):
                end = min(offset + args.batch, stop)
                x0 = torch.as_tensor(bank.get(pairs['query_ids'][offset:end]), device='cuda', dtype=torch.float32)
                x1 = torch.as_tensor(bank.get(pairs['neighbor_ids'][offset:end]), device='cuda', dtype=torch.float32)
                features = []
                for j in range(9):
                    pixels = (x0 + (j / 8) * (x1 - x0)).clamp(0, 255).to(torch.uint8)
                    features.append(model(pixels).double())
                f = torch.stack(features, dim=1)
                steps.append((f[:, 1:] - f[:, :-1]).norm(dim=2).cpu().numpy())
                coarse.append((f[:, 2::2] - f[:, :-2:2]).norm(dim=2).cpu().numpy())
                chords.append((f[:, -1] - f[:, 0]).norm(dim=1).cpu().numpy())
            values = dict(feat_steps=np.concatenate(steps), feat_steps_5=np.concatenate(coarse),
                          feat_chord=np.concatenate(chords))
            assert all(np.isfinite(v).all() for v in values.values())
            save(path, query_ids=pairs['query_ids'][start:stop], neighbor_ids=pairs['neighbor_ids'][start:stop], **values)
            measured += stop - start
            progress(args, rank, 'measuring Inception pixel paths', case=name, query_prefix=stop,
                     new_paths=measured, paths_per_second=measured / (time.monotonic() - started))


def worker(rank, args, barrier):
    import torch
    from lipschitz_diffusion.evaluation.inception import load_inception
    torch.set_num_threads(7)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.fp32_precision = 'tf32'
    torch.backends.cudnn.conv.fp32_precision = 'tf32'
    progress(args, rank, 'worker started', gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    cohort, meta = load_cohort(), read(SCREEN / 'cohort.json')
    with np.load(args.out / 'image-identities.npz') as archive:
        ids, calibration_ids = archive['image_ids'], archive['calibration_ids']
    prepare_pixels(args, rank, cohort, ids)
    bank = PixelBank(ids, args.memory_name)
    bank.load(args, rank)
    barrier.wait(timeout=7000)
    if rank == 0:
        progress(args, rank, 'computing pixel normalization', calibration_images=len(calibration_ids))
        normalize(args, bank, calibration_ids)
    barrier.wait(timeout=7000)
    model = load_inception('cuda')
    progress(args, rank, 'Inception loaded', assigned_cases=len(cases(args.replicates)[rank::args.workers]))
    for assignment, depth, rep in cases(args.replicates)[rank::args.workers]:
        name = case_name(assignment, depth, rep)
        pairs = select_pairs(args, rank, bank, cohort, meta, assignment, depth, rep)
        measure(args, rank, bank, model, pairs, name)
    progress(args, rank, 'complete')
    bank.close()


def report(args):
    import csv
    radial = read(args.out / 'normalization.json')['global_radial_rms']
    replicate_rows = []
    for assignment, depth, rep in cases(args.replicates):
        name = case_name(assignment, depth, rep)
        with np.load(args.out / 'pairs' / (name + '.npz')) as archive:
            pairs = {k: archive[k] for k in archive.files}
        parts = []
        for start in range(0, args.queries, args.chunk):
            with np.load(args.out / 'chunks' / name / f'{start:05d}.npz') as archive:
                parts.append({k: archive[k] for k in archive.files})
        data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        assert len(data['query_ids']) == args.queries
        assert np.array_equal(data['query_ids'], pairs['query_ids'])
        assert np.array_equal(data['neighbor_ids'], pairs['neighbor_ids'])
        dist = pairs['pixel_distance']
        good = dist > 1e-6 * np.median(dist)
        assert good.any()
        fs, dist = data['feat_steps'][good], dist[good]
        values = dict(S=radial * fs.sum(1) / dist,
                      R=radial * np.sqrt(8 * np.square(fs).sum(1)) / dist,
                      S_5=radial * data['feat_steps_5'][good].sum(1) / dist,
                      chord_stretch=radial * data['feat_chord'][good] / dist,
                      neighbor_radius=dist, perceptual_path_length=fs.sum(1))
        assert np.all(values['R'] >= values['S'] - 1e-9)
        assert np.all(values['S'] >= values['S_5'] - 1e-9)
        row = dict(assignment=assignment, depth=depth, replicate=rep,
                   queries=args.queries, valid_paths=int(good.sum()))
        for key, value in values.items():
            assert np.isfinite(value).all() and (value > 0).all()
            row[key] = float(np.exp(np.median(np.log(value))))
            row[key + '_mean'] = float(value.mean())
        replicate_rows.append(row)
        save(args.out / 'per-path' / f'{name}.npz', query_ids=data['query_ids'][good],
             neighbor_ids=data['neighbor_ids'][good], **values)
    with np.load(SCREEN / 'model-targets.npz') as archive:
        targets = {k: archive[k] for k in archive.files}
    assert np.array_equal(targets['depths'], DEPTHS)
    rows = []
    for ai, assignment in enumerate(ASSIGNMENTS):
        for di, depth in enumerate(DEPTHS):
            source = [r for r in replicate_rows if r['depth'] == depth
                      and r['assignment'] == ('wordnet' if depth == 0 else assignment)]
            assert len(source) == args.replicates
            row = dict(assignment=assignment, depth=depth, queries_per_replicate=args.queries,
                       JE=float(np.median(targets['JE_per_dim'][ai, di])), FID=float(targets['FID'][ai, di]),
                       shared_root=depth == 0)
            for key in values:
                row[key] = float(np.exp(np.mean(np.log([r[key] for r in source]))))
                row[key + '_min_rep'] = min(r[key] for r in source)
                row[key + '_max_rep'] = max(r[key] for r in source)
            rows.append(row)
    correlations = []
    for assignment in ASSIGNMENTS:
        for root in (True, False):
            subset = [r for r in rows if r['assignment'] == assignment and (root or r['depth'] > 0)]
            for metric in values:
                for target in ('depth', 'JE', 'FID'):
                    correlations.append(dict(assignment=assignment, include_root=root, metric=metric, target=target,
                        **correlation(np.array([r[metric] for r in subset]), np.array([r[target] for r in subset]))))
    result = dict(status='complete', primary='Global-normalized Inception path stretch along pixel-neighbour pixel paths',
                  queries_per_replicate=args.queries, replicates=args.replicates, rows=rows,
                  replicate_rows=replicate_rows, correlations=correlations,
                  limitations=['Six depths per assignment; unconditional root shared.',
                      'Descriptive associations with existing latent-generator JE and FID, not pixel-generator outcomes.',
                      'Pixel neighbours, pixel paths and pixel radial normalization all replace their VAE-space counterparts.',
                      'Original RGB images replace VAE reconstructions; this does not isolate decoder effects alone.',
                      'Reference banks can overlap; their range is not a confidence interval.',
                      'Nine quantized nodes approximate path length; five-node sensitivity does not establish convergence.'])
    for name, table in [('depth-scores', rows), ('replicate-scores', replicate_rows), ('correlations', correlations)]:
        with (args.out / f'{name}.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    plot(args, rows)
    write(args.out / 'summary.json', result)


def plot(args, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    for assignment, color in [('wordnet', '#267469'), ('permuted', '#b06442')]:
        subset = [r for r in rows if r['assignment'] == assignment]
        for ax, (key, label) in zip(axes, [('S', 'Normalized pixel-path stretch S'), ('JE', 'Generator JE / d'), ('FID', 'FID (5k)')]):
            ax.plot(DEPTHS, [r[key] for r in subset], 'o-', color=color, label=assignment)
            if key == 'S':
                ax.fill_between(DEPTHS, [r['S_min_rep'] for r in subset], [r['S_max_rep'] for r in subset], color=color, alpha=.15)
            ax.set(xlabel='Conditioning depth', ylabel=label, xticks=DEPTHS)
            ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle('Pixel neighbours and pixel paths · Inception length · same saved generator outcomes')
    fig.tight_layout()
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(args.out / f'pixel-path-stretch-conditioning.{ext}', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--queries', type=int, default=5000)
    parser.add_argument('--replicates', type=int, default=2)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--chunk', type=int, default=250)
    parser.add_argument('--reuse-pixel-cache-from', type=Path)
    parser.add_argument('--inception-source', type=Path, default=Path('<cluster path>'))
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    assert args.workers == 4 and args.queries == 5000 and args.replicates == 2
    if args.report_only:
        report(args)
        return
    protocol = initialize(args)
    context = mp.get_context('spawn')
    barrier = context.Barrier(args.workers)
    memory = shared_memory.SharedMemory(create=True, size=protocol['cache']['raw_bytes'])
    args.memory_name = memory.name
    processes = [context.Process(target=worker, args=(rank, args, barrier)) for rank in range(args.workers)]
    try:
        for process in processes:
            process.start()
        while any(process.is_alive() for process in processes):
            for process in processes:
                if process.exitcode not in (None, 0):
                    raise RuntimeError(f'Worker {process.pid} failed with exit code {process.exitcode}')
            time.sleep(1)
        assert all(process.exitcode == 0 for process in processes)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None:
                process.join()
        memory.close()
        memory.unlink()
    report(args)
    progress(args, 'all', 'complete', paths=args.queries * len(cases(args.replicates)))


if __name__ == '__main__':
    main()
