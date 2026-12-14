# Conditioning paths in pixel space

This measurement repeats the conditional VAE path-stretch protocol with original
RGB pixels as the input space. The output map is the existing frozen FID Inception
network. There is no encoder or decoder in the measurement.

For each saved query, select the exact Euclidean pixel neighbour among the same
512 reference identities in its condition. Use the original 256-pixel ADM crop
and the same saved horizontal-flip view as the VAE bank. Interpolate the two RGB
images at nine evenly spaced points, floor to uint8, and measure the eight
successive Inception feature distances. Multiply their sum by the global pixel
radial RMS and divide by the pixel endpoint distance. The normalization uses the
same 16,384 calibration image identities, with population coordinate variance.

There are 5,000 queries per depth, two reference replicates, WordNet and permuted
assignments, and depths 0, 4, 6, 7, 9, 16. Depth zero is measured once and shared.
The total is 110,000 paths and 990,000 Inception image evaluations. Medians and
geometric averaging over reference replicates match the original protocol.

Correlate with the existing latent-generator JE/d and FID5k, retaining Pearson,
log-log Pearson and Spearman with and without the shared unconditional root.
These are descriptive depth associations. This changes neighbour selection,
interpolation, normalization and reconstructed versus original endpoints together;
it does not isolate one of those changes or evaluate a pixel-trained generator.

`conditioning_pixel_path_stretch.py` runs four workers in `lipdiff`. Each first
prepares its share of the required original-image crops in resumable scratch
blocks; all workers then load and checksum those blocks sequentially into one
shared RAM array. GPU neighbour selection uses FP64
integer-valued pixel dot products. Inception uses the same FP32/TF32 settings as
the latent-path measurement. Pair lists and measured path chunks are resumable.
The source, cohort, image index, normalization identities and target hashes are
recorded. A protocol mismatch requires a new output directory.

Submit `conditioning_pixel_path_stretch_job.sh` with a frozen source directory,
four GPUs, 28 CPUs, 640 GiB RAM, a two-hour limit and `--requeue`.
The output directory is `runs/conditioning-pixel-path-stretch-20261116-resident-v2`,
backed by project scratch. Main results are `summary.json`, `depth-scores.csv`,
`correlations.csv`, and `pixel-path-stretch-conditioning.{png,pdf,svg}`.

Revision 2 fixes slow random Lustre mmap reads observed after the original job
finished cropping. `--reuse-pixel-cache-from` reuses the completed original cache
after matching the full scientific protocol and image identities. Crop hashes
are checked while loading RAM. Sampling, normalization, distances, Inception
evaluation and reporting remain identical; no crops are redrawn. The shared RAM
allocation is temporary and released when the parent and workers exit.
