"""Reconstruct Figure 12's two surfaces in the author's fixed projection.

The author supplied the PDF, with vector ground contours, surface contours,
trajectories and labels, plus separately rasterized surface layers. The
original world-space model is unavailable. Rebuild a smooth projected relief
from the published silhouette and lighting, retaining the original vector
geometry and where it is occluded. No new density or trajectory data is used.
"""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom
import pymupdf

ORIGINAL_SHA256 = "cf60e5bdfdc8677641c3eeb69faa7af2276c07c63199c16f9601363bb2f69570"
UPPER_FILL = "#0969da"
LOWER_FILL = "#fb8f44"
UPPER_EDGE = "#0969da"
LOWER_EDGE = "#bc4c00"
CLASS_ONE = "#bc4c00"
CLASS_TWO = "#cf222e"
ORIGINAL_CONTOUR = "#2f5bd3"
LOWER_CLIP = b"1.7212506102 0.576 112.32 112.32 re W n"
TRAJECTORY = "#4a5364"
GRID = "#d8dadf"

NUMBER = rb"(?:\d+(?:\.\d*)?|\.\d+)"
RGB_OPERATOR = re.compile(rb"(?<![\w.])(" + NUMBER + rb")\s+(" + NUMBER + rb")\s+(" + NUMBER + rb")\s+(r[gG]|RG)(?!\w)")


def rgb(hex_color):
    return tuple(bytes.fromhex(hex_color.lstrip("#")))


def recolor_operators(document, page, colors):
    palette = {rgb(old): rgb(new) for old, new in colors.items()}

    def replace(match):
        source = tuple(round(float(value) * 255) for value in match.groups()[:3])
        destination = palette.get(source)
        if source == rgb(ORIGINAL_CONTOUR):
            destination = rgb(LOWER_EDGE if match.start() >= lower else UPPER_EDGE)
        if destination is None:
            return match.group()
        return b" ".join(format(value / 255, ".10g").encode() for value in destination) + b" " + match[4]

    contents = page.get_contents()
    assert len(contents) == 1, "The original Figure 12 layout changed"
    for xref in contents:
        before = document.xref_stream(xref)
        lower = before.index(LOWER_CLIP)
        assert before.index(b"/I1 Do") < lower < before.index(b"/I2 Do")
        after = RGB_OPERATOR.sub(replace, before)
        assert RGB_OPERATOR.sub(b"COLOR", before) == RGB_OPERATOR.sub(b"COLOR", after)
        document.update_stream(xref, after)


def rebuild_surfaces(document, page):
    """Render a continuous relief and a supersampled edge for each source silhouette."""
    weights = np.array([.2126, .7152, .0722])
    fills = {"I1": (UPPER_FILL, (404, 215)), "I2": (LOWER_FILL, (193, 622))}
    scale = 2
    for xref, alpha, width, height, _, _, _, name, *_ in page.get_images(full=True):
        color, (sample_x, sample_y) = fills[name]
        picked = np.array(rgb(color), dtype=float)
        old = np.asarray(Image.open(BytesIO(document.extract_image(xref)["image"])).convert("RGB"), dtype=float)
        mask = np.asarray(Image.open(BytesIO(document.extract_image(alpha)["image"]))) == 255
        assert old.shape == (height, width, 3) and np.any(mask)
        # The source relief carries lightness but no world-space heights. Blur
        # only within each silhouette, extending the nearest interior shade
        # into the antialias margin so the skirts blend in hue, never in gray.
        nearest = distance_transform_edt(~mask, return_distances=False, return_indices=True)
        light = gaussian_filter((old @ weights)[tuple(nearest)], sigma=3.0)
        low, dark, shoulder, high = np.percentile(light[mask], [1, 10, 87, 99])
        rect = page.get_image_rects(xref)[0]
        x = round((sample_x / 5 - rect.x0) / rect.width * width)
        y = round((sample_y / 5 - rect.y0) / rect.height * height)
        middle = light[y, x]
        assert low < dark < middle < shoulder < high
        shade = np.interp(light, [low, dark, middle, shoulder, high], [.05, -.27, 0, .34, .57])

        # Move the silhouette to a continuous signed-distance representation.
        # The wider source sampling makes the visible edge smooth at print size.
        distance = distance_transform_edt(mask) - distance_transform_edt(~mask)
        edge = zoom(gaussian_filter(distance, sigma=1.35), scale, order=3)
        coverage = np.rint(255 * np.clip(.5 + edge, 0, 1)).astype(np.uint8)
        shade = zoom(shade, scale, order=1)[..., None]
        pixels = np.rint(picked + shade * np.where(shade < 0, picked, 255 - picked)).clip(0, 255).astype(np.uint8)
        for ref, stream in [(xref, pixels), (alpha, coverage)]:
            out_h, out_w = stream.shape[:2]
            document.xref_set_key(ref, "Width", str(out_w))
            document.xref_set_key(ref, "Height", str(out_h))
            document.xref_set_key(ref, "DecodeParms", "null")
            document.update_stream(ref, stream.tobytes())


def render(original, destination, colors, surface=False):
    with pymupdf.open(original) as document:
        assert len(document) == 1
        page = document[0]
        recolor_operators(document, page, colors)
        if surface:
            rebuild_surfaces(document, page)
        document.save(destination, deflate=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    conditioning = "conditioning_density_flow_pair_3d.pdf"
    original = args.originals / conditioning
    if sha256(original.read_bytes()).hexdigest() != ORIGINAL_SHA256:
        parser.error("Figure 12 needs the original author-uploaded PDF")
    render(original, args.output / conditioning, {
        "#3d4c60": TRAJECTORY, "#dce1e7": GRID, "#dce2eb": GRID, "#8965ae": UPPER_EDGE,
        "#bd733f": CLASS_ONE, "#348d82": CLASS_TWO,
    }, surface=True)


if __name__ == "__main__":
    main()
