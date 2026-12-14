"""Re-letter a figure PDF to the paper's type sizes (7, 8, 9 and 10 pt), keeping its geometry, fonts and images.

    python tools/lettering.py FIGURE.pdf NAME

Figures drawn before the 2026-12-12 type standard were re-lettered this way rather than redrawn: each Matplotlib text
group is scaled about its own centre to the nearest standard size. NAME is the paper's file name for the figure; it
selects the few per-figure exceptions below. The PDF is rewritten in place.
"""
import collections
import re
import sys
from pathlib import Path

import pymupdf

SIZES = (7, 8, 9, 10)


def _groups(page):
    groups = collections.defaultdict(list)
    for row in page.get_texttrace():
        groups[row['seqno']].append(row)
    return list(groups.values())


def _text(rows):
    return ''.join(chr(c[0]) for span in rows for c in span['chars'])


def _target(name, label, size):
    """The standard size for one text group, with the paper's per-figure exceptions."""
    target = min(SIZES, key=lambda t: abs(t - size))
    if name.startswith('wordnet_training') and label in ['One model', 'per depth', 'WordNet hierarchy']:
        target = 8
    if name.startswith(('noise_selection', 'cfg-final', 'path_stretch', 'cfg2_range')):
        if size >= 9.6:
            target = 9
        elif size > 8.35:
            target = 8
    if name.startswith('conditioning_endpoint'):
        if label in ['(a)', '(b)', '(c)']:
            target = 9
        if size > 8.35:
            target = 8
    if name.startswith('noise_heuristics'):
        target = 8
    if label in ('JE', 'JEµ'):
        target = 9
    if name.startswith('stretch_vs') and label in ('no deformation', 'stretch / contract', 'expansion'):
        target = 9
    if name.startswith('cfg-final') and label in ['Median', 'Mean']:
        target = 7
    if name.startswith('biggan_trunc_steps') and 8.35 < size < 9.6:
        target = 8   # dense panel titles: 9 pt would collide (a) with (b)
    if size < 5.6:
        target = .7 * 7
    return target


def _scale(name):
    """How much LaTeX shrinks the figure when it is placed (labels are sized as printed)."""
    if name.startswith('wordnet_training'):
        return .93 * .85
    if name.startswith('conditioning_density'):
        return .93 * .48 * 2
    return 1


def letter(path, name):
    name = Path(name).stem
    document = pymupdf.open(path)
    page = document[0]
    height = page.rect.height
    groups = _groups(page)
    data = page.read_contents()
    runs = list(re.finditer(rb'(?<![-0-9.])((?:-?[0-9.]+\s+){5}-?[0-9.]+)\s+cm\n(BT\n.*?\nET)', data, re.S))
    if len(runs) != len(groups):
        raise ValueError(f'{name}: {len(runs)} text runs but {len(groups)} text groups')
    out, start = [], 0
    for run, rows in zip(runs, groups):
        a, b, c, e, x, y = map(float, run[1].split())
        label, size = _text(rows), max(span['size'] for span in rows) * _scale(name)
        ratio = _target(name, label, size) / size
        box = pymupdf.Rect()
        for span in rows:
            box |= pymupdf.Rect(span['bbox'])
        cx, cy = (box.x0 + box.x1) / 2, height - (box.y0 + box.y1) / 2
        text = run[2]
        if label in ('Labrador', 'retriever'):
            tracking = .08 * box.width / (len(label) - 1)
            text = text.replace(b'BT\n', f'BT\n{-tracking:.5f} Tc\n'.encode())
            x += tracking * (len(label) - 1) / 2
        x, y = cx + ratio * (x - cx), cy + ratio * (y - cy)
        if label == 'Depth':
            x += 2.2
        if label in ['One model', 'per depth']:
            x -= 2
        matrix = ' '.join(f'{v:.8f}' for v in (a * ratio, b * ratio, c * ratio, e * ratio, x, y))
        out += [data[start:run.start()], (matrix + ' cm\n').encode(), text]
        start = run.end()
    out.append(data[start:])
    if len(page.get_contents()) != 1:
        raise ValueError(f'{name}: expected one content stream')
    document.update_stream(page.get_contents()[0], b''.join(out))
    document.save(str(path) + '.tmp', deflate=True)
    Path(str(path) + '.tmp').replace(path)


if __name__ == '__main__':
    letter(Path(sys.argv[1]), sys.argv[2])
