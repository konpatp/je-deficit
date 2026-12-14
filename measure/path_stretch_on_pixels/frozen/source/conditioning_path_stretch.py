"""Measure the existing decoder path-stretch functional within saved conditions.

The decoder and global radial normalization are fixed across depths. Only the
condition-restricted paths change. No generator is evaluated or fitted here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

BASE = Path('<cluster path>')
SCREEN = BASE / 'imagenet-metric-screen-20261113'
CACHE = BASE / 'conditioning-within-cluster-share-20261114'
VAE = Path('<cluster path>')
DEFAULT_OUT = Path('<cluster path>')
DEPTHS = [0, 4, 6, 7, 9, 16]
ASSIGNMENTS = ['wordnet', 'permuted']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def save(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def progress(out, phase, **values):
    value = dict(phase=phase, unix_time=time.time(), **values)
    write(out / 'progress.json', value)
    print(json.dumps(value), flush=True)


def cases(replicates):
    return [(a, d, r) for d in DEPTHS for a in ASSIGNMENTS
            if d != 0 or a == 'wordnet' for r in range(replicates)]


def case_name(a, d, r):
    return f'{a}-d{d:02d}-r{r}'


def prepare(args, cohort, meta, native):
    """Exact Euclidean neighbors in the existing, query-excluded references."""
    import torch
    out = args.out
    with np.load(BASE / 'imagenet-data-L-20261113/calibration-ids.npz') as a:
        calibration = native[a['image_ids']].astype(np.float64)
    # Same global coordinatewise variance definition as the encoder analysis.
    variance = float(calibration.var(axis=0).mean())
    del calibration
    write(out / 'normalization.json', dict(dimension=4096, global_variance=variance,
          global_radial_rms=float(np.sqrt(4096 * variance)), calibration_images=16384,
          units='Original unscaled posterior means; scale cancels in S and R',
          calibration_sha256=sha(BASE / 'imagenet-data-L-20261113/calibration-ids.npz')))
    query_ids = {a: cohort[f'{a}_query_ids'][:args.queries] for a in ASSIGNMENTS}
    for assignment, depth, replicate in cases(args.replicates):
        name = case_name(assignment, depth, replicate)
        target = out / 'pairs' / (name + '.npz')
        if target.exists():
            continue
        qi = query_ids[assignment]
        groups = cohort[f'condition_{depth:02d}'][:args.queries]
        neighbor = np.full(args.queries, -1, dtype=np.int32)
        radius = np.zeros(args.queries, dtype=np.float64)
        condition_variance = np.zeros(args.queries, dtype=np.float64)
        for record in meta['records']:
            if record['depth'] != depth:
                continue
            select = np.flatnonzero(groups == record['condition'])
            if not len(select):
                continue
            slots = cohort['reference_slot_ids'][record['index'], replicate, :args.references]
            assert len(slots) == args.references and np.all(slots >= 0)
            refs = slots if assignment == 'wordnet' else cohort['permutation_inverse'][slots]
            assert len(np.unique(refs)) == args.references
            assert not np.isin(refs, cohort[f'{assignment}_query_ids']).any()
            ref = torch.as_tensor(native[refs], device='cuda', dtype=torch.float64)
            q = torch.as_tensor(native[qi[select]], device='cuda', dtype=torch.float64)
            rn = ref.square().sum(1)
            condition_variance[select] = float(ref.var(0, unbiased=False).mean())
            for start in range(0, len(q), 128):
                part = q[start:start + 128]
                dist = part.square().sum(1)[:, None] + rn[None] - 2 * part @ ref.T
                ix = dist.argmin(1)
                # Direct norm avoids cancellation in almost-duplicate neighbors.
                true_dist = (part - ref[ix]).norm(dim=1)
                pos = select[start:start + len(part)]
                neighbor[pos] = refs[ix.cpu().numpy()]
                radius[pos] = true_dist.cpu().numpy()
        assert np.all(neighbor >= 0) and np.all(np.isfinite(radius))
        save(target, query_ids=qi, neighbor_ids=neighbor, condition=groups,
             latent_distance=radius, condition_variance=condition_variance)
        progress(out, 'selected conditional paths', case=name, pairs=len(qi))


def measure(args, native):
    import torch
    from diffusers import AutoencoderKL
    from lipschitz_diffusion.evaluation.inception import load_inception
    vae = AutoencoderKL.from_pretrained(str(VAE), local_files_only=True).to('cuda').eval()
    vae.requires_grad_(False)
    inception = load_inception('cuda')
    # Match the existing representation survey's decoder/feature measurements.
    torch.backends.cuda.matmul.fp32_precision = 'tf32'
    torch.backends.cudnn.conv.fp32_precision = 'tf32'
    progress(args.out, 'decoder and Inception loaded', gpu=torch.cuda.get_device_name())
    started = time.monotonic()
    measured = 0
    # Complete a shared prefix at every depth before extending any one case.
    with torch.inference_mode():
        for start in range(0, args.queries, args.chunk):
            stop = min(start + args.chunk, args.queries)
            for assignment, depth, replicate in cases(args.replicates):
                name = case_name(assignment, depth, replicate)
                target = args.out / 'chunks' / name / f'{start:05d}.npz'
                if target.exists():
                    continue
                with np.load(args.out / 'pairs' / (name + '.npz')) as a:
                    qi, ni = a['query_ids'][start:stop], a['neighbor_ids'][start:stop]
                records = []
                for i in range(0, len(qi), args.batch):
                    z0 = torch.as_tensor(native[qi[i:i + args.batch]], device='cuda').reshape(-1, 4, 32, 32)
                    z1 = torch.as_tensor(native[ni[i:i + args.batch]], device='cuda').reshape(-1, 4, 32, 32)
                    features, pix_steps = [], []
                    first = previous = None
                    for t in np.linspace(0., 1., 9):
                        pixels = vae.decode(z0 + float(t) * (z1 - z0)).sample.clamp(-1, 1)
                        if first is None:
                            first = pixels
                        if previous is not None:
                            pix_steps.append((pixels - previous).double().flatten(1).norm(dim=1))
                        previous = pixels
                        uint8 = (255. * ((pixels + 1.) / 2.)).clamp(0, 255).to(torch.uint8)
                        features.append(inception(uint8).double())
                    f = torch.stack(features, dim=1)
                    fs = (f[:, 1:] - f[:, :-1]).norm(dim=2)
                    coarse = (f[:, 2::2] - f[:, :-2:2]).norm(dim=2)
                    records.append(dict(feat_steps=fs.cpu().numpy(),
                                        feat_steps_5=coarse.cpu().numpy(),
                                        feat_chord=(f[:, -1] - f[:, 0]).norm(dim=1).cpu().numpy(),
                                        pix_steps=torch.stack(pix_steps, 1).cpu().numpy(),
                                        pix_chord=(pixels - first).double().flatten(1).norm(dim=1).cpu().numpy()))
                arrays = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
                assert all(np.all(np.isfinite(x)) for x in arrays.values())
                save(target, query_ids=qi, neighbor_ids=ni, **arrays)
                measured += len(qi)
                elapsed = time.monotonic() - started
                progress(args.out, 'measuring paths', case=name, query_prefix=stop,
                         new_paths=measured, paths_per_second=measured / elapsed)
            report(args, partial=True)


def correlation(x, y):
    from scipy.stats import pearsonr, spearmanr
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(n=len(x), spearman=None, pearson=None, pearson_log=None)
    return dict(n=len(x), spearman=float(spearmanr(x, y).statistic),
                pearson=float(pearsonr(x, y).statistic),
                pearson_log=float(pearsonr(np.log(x), np.log(y)).statistic)
                if np.all(x > 0) and np.all(y > 0) else None)


def report(args, partial=False):
    out = args.out
    norm = read(out / 'normalization.json')
    radial = norm['global_radial_rms']
    with np.load(SCREEN / 'model-targets.npz') as a:
        targets = {k: a[k] for k in a.files}
    rows, lengths = [], []
    for assignment, depth, rep in cases(args.replicates):
        name = case_name(assignment, depth, rep)
        parts = []
        for start in range(0, args.queries, args.chunk):
            path = out / 'chunks' / name / f'{start:05d}.npz'
            if not path.exists():
                break
            with np.load(path) as a:
                parts.append({k: a[k] for k in a.files})
        if not parts:
            return
        n = sum(len(p['query_ids']) for p in parts)
        lengths.append(n)
    # Never correlate estimates based on different-sized prefixes.
    prefix = min(lengths)
    if not partial:
        assert prefix == args.queries, (prefix, args.queries)
    metric_rows = {}
    for assignment, depth, rep in cases(args.replicates):
        name = case_name(assignment, depth, rep)
        parts = []
        for start in range(0, prefix, args.chunk):
            with np.load(out / 'chunks' / name / f'{start:05d}.npz') as a:
                parts.append({k: a[k] for k in a.files})
        data = {k: np.concatenate([p[k] for p in parts])[:prefix] for k in parts[0]}
        with np.load(out / 'pairs' / (name + '.npz')) as a:
            distance = a['latent_distance'][:prefix]
            cvar = a['condition_variance'][:prefix]
            assert np.array_equal(data['query_ids'], a['query_ids'][:prefix])
            assert np.array_equal(data['neighbor_ids'], a['neighbor_ids'][:prefix])
        good = distance > 1e-6 * np.median(distance)
        fs = data['feat_steps'][good]
        dist = distance[good]
        values = dict(S=radial * fs.sum(1) / dist,
                      R=radial * np.sqrt(8 * (fs ** 2).sum(1)) / dist,
                      S_5=radial * data['feat_steps_5'][good].sum(1) / dist,
                      chord_stretch=radial * data['feat_chord'][good] / dist,
                      pixel_S=radial * data['pix_steps'][good].sum(1) / dist,
                      conditional_S=np.sqrt(4096 * cvar[good]) * fs.sum(1) / dist,
                      neighbor_radius=dist)
        assert np.all(values['R'] >= values['S'] - 1e-9)
        assert np.all(values['S'] >= values['S_5'] - 1e-9)
        row = dict(assignment=assignment, depth=depth, replicate=rep,
                   queries=prefix, valid_paths=int(good.sum()))
        for key, value in values.items():
            assert np.all(value > 0) and np.all(np.isfinite(value))
            row[key] = float(np.exp(np.median(np.log(value))))
            row[key + '_mean'] = float(value.mean())
        rows.append(row)
        metric_rows.setdefault((assignment, depth), []).append(row)
        save(out / 'per-path' / (name + '.npz'), query_ids=data['query_ids'][good], **values)
    summary = []
    for ai, assignment in enumerate(ASSIGNMENTS):
        for di, depth in enumerate(DEPTHS):
            source = metric_rows[('wordnet' if depth == 0 else assignment, depth)]
            row = dict(assignment=assignment, depth=depth, queries_per_replicate=prefix,
                       JE=float(np.median(targets['JE_per_dim'][ai, di])),
                       FID=float(targets['FID'][ai, di]), shared_root=depth == 0)
            for key in values:
                row[key] = float(np.exp(np.mean(np.log([s[key] for s in source]))))
                row[key + '_min_rep'] = min(s[key] for s in source)
                row[key + '_max_rep'] = max(s[key] for s in source)
            summary.append(row)
    correlations = []
    for assignment in ASSIGNMENTS:
        for root in [True, False]:
            subset = [r for r in summary if r['assignment'] == assignment and (root or r['depth'] > 0)]
            for metric in values:
                x = np.array([r[metric] for r in subset])
                for target in ['depth', 'JE', 'FID']:
                    y = np.array([r[target] for r in subset])
                    correlations.append(dict(assignment=assignment, include_root=root,
                                             metric=metric, target=target, **correlation(x, y)))
    result = dict(status='complete' if prefix == args.queries else 'partial',
                  queries_per_replicate=prefix, replicates=args.replicates,
                  primary='S: global-normalized nine-point perceptual path stretch; geometric mean of replicate medians',
                  rows=summary, replicate_rows=rows, correlations=correlations,
                  limitations=['Six depth observations per assignment; root is shared.',
                               'Descriptive correlations, not held-out predictive validation.',
                               'Fixed decoder: this tests condition-restricted paths, not variation between decoders.',
                               'Reference replicates can overlap; their range is not a confidence interval.',
                               'conditional_S uses a different, condition-specific normalization and is diagnostic only.',
                               'Five-point paths reuse nine-point outputs; they do not establish continuous-path convergence.'])
    write(out / 'summary.json', result)
    for filename, table in [('depth-scores.csv', summary), ('correlations.csv', correlations),
                            ('replicate-scores.csv', rows)]:
        with (out / filename).open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    plot(out, result)


def plot(out, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 11})
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.4), layout='constrained')
    for assignment, color, label in [('wordnet', '#2677b8', 'WordNet'), ('permuted', '#d47a36', 'Shuffled images')]:
        rows = [r for r in result['rows'] if r['assignment'] == assignment]
        y = np.array([r['S'] for r in rows])
        low = y - np.array([r['S_min_rep'] for r in rows])
        high = np.array([r['S_max_rep'] for r in rows]) - y
        for ax, key, xlabel in zip(axes, ['depth', 'JE', 'FID'],
                                  ['Conditioning depth', 'Generator JE / latent dimension', 'Generator FID (5k)']):
            x = [r[key] for r in rows]
            ax.errorbar(x, y, yerr=np.array([low, high]), color=color, marker='o',
                        lw=1.3, ms=5, capsize=3, label=label)
            if key != 'depth':
                for r in rows:
                    ax.annotate(str(r['depth']), (r[key], r['S']), xytext=(4, 4),
                                textcoords='offset points', fontsize=9, color=color)
            ax.set_xlabel(xlabel)
            ax.grid(alpha=.15)
    axes[0].set_ylabel('Normalized perceptual path stretch S')
    axes[0].set_xticks(DEPTHS)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Conditional path stretch · {result['queries_per_replicate']:,} paths × {result['replicates']} reference banks per depth"
                 + (' · PARTIAL' if result['status'] != 'complete' else ''), fontsize=13)
    fig.get_layout_engine().set(rect=(0, .075, 1, 1))
    fig.text(.5, .025, 'Same decoder and global normalization; 512 references per condition; bars show reference-bank range. Root shared.',
             ha='center', fontsize=9, color='#555555')
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(out / ('path-stretch-conditioning.' + ext), dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--queries', type=int, default=5000)
    parser.add_argument('--references', type=int, default=512)
    parser.add_argument('--replicates', type=int, default=2)
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--chunk', type=int, default=250)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    assert 0 < args.queries <= 10000 and args.references == 512 and args.replicates in (1, 2)
    if args.report_only:
        report(args)
        return
    import torch
    torch.set_num_threads(7)
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    torch.backends.cudnn.conv.fp32_precision = 'ieee'
    assert torch.cuda.is_available()
    args.out.mkdir(parents=True, exist_ok=True)
    native_path = CACHE / 'native-means-unscaled.npy'
    receipt = read(CACHE / 'native-cache.json')
    assert native_path.stat().st_size == receipt['bytes']
    protocol = dict(schema='conditioning-path-stretch/1', source_sha256=sha(__file__),
                    cohort_sha256=sha(SCREEN / 'cohort.npz'), native_cache_receipt=receipt,
                    vae_config_sha256=sha(VAE / 'config.json'),
                    vae_weights_sha256=sha(VAE / 'diffusion_pytorch_model.safetensors'),
                    target_sha256=sha(SCREEN / 'model-targets.npz'),
                    queries=args.queries, references=args.references, replicates=args.replicates,
                    depths=DEPTHS, assignments=ASSIGNMENTS, path_nodes=9,
                    primary='median log(sqrt(d V_global) * perceptual path length / latent distance), averaged over reference replicates',
                    secondary=['RMS directional stretch R', 'five-point path S', 'feature chord stretch',
                               'pixel path stretch', 'condition-normalized S (different metric)', 'neighbor radius'],
                    pairing='First query slots from the existing cohort; matched permutation inverse; nearest of512 existing held-out references per condition',
                    normalization='Fixed16384-image calibration; global per-coordinate variance; no conditional rescaling in primary S',
                    aggregation='Image-proportional query cohort, not equal-weighted condition medians',
                    numerics='FP32 decoder/Inception with TF32 as in existing S; FP64 nearest-neighbor and path-norm arithmetic; same clamp and uint8 conversion',
                    exclusion='Distances <=1e-6 times median distance excluded as numerical duplicates',
                    evaluation='No fit or selection by JE/FID; Pearson and Spearman across6 depths and excluding shared root')
    path = args.out / 'protocol.json'
    if path.exists():
        assert read(path) == protocol, 'Refuse to mix different measurement protocols'
    else:
        write(path, protocol)
    with np.load(SCREEN / 'cohort.npz') as a:
        cohort = {k: a[k] for k in a.files}
    meta = read(SCREEN / 'cohort.json')
    progress(args.out, 'loading existing20GB native bank')
    # Sequential read avoids repeated random Lustre faults. Nothing is written to the shared bank.
    native = np.load(native_path)
    assert native.shape == (1281167, 4096) and native.dtype == np.float32
    prepare(args, cohort, meta, native)
    del cohort
    measure(args, native)
    report(args)
    progress(args.out, 'complete', queries=args.queries, cases=11, replicates=args.replicates)


if __name__ == '__main__':
    main()
