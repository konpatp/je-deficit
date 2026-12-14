"""Redraw the registered paper figures and compare each with the file the paper includes.

    python make_figures.py [KEY ...]

figures.json lists each figure's script, input and arguments, and the sha256 of the paper's asset.
Builds are byte-deterministic (SOURCE_DATE_EPOCH=0). A figure matches when its bytes equal the paper's asset or an open proposal's
asset (figures.json). Exits nonzero when a figure matches neither."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE/'out/figures'
REFERENCE = HERE/'reference'   # the paper's figure files, and each open proposal's, as checked


def build(key, figure):
    """Build in an empty directory holding only the figure's declared files, so an undeclared input fails."""
    output = OUT/key
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        for name in figure['files']:
            (root/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HERE/name, root/name)
        command = [sys.executable, str(root/figure['source'])]
        if 'input' in figure:
            command += [figure['input_option'], figure['input']]
        command += figure.get('arguments', []) + ['--output', str(output)]
        home = root/'.home'   # empty: nothing from this machine (TeX fonts, caches, credentials) can stand in
        home.mkdir()
        env = dict(PATH=os.environ['PATH'], HOME=str(home), MPLCONFIGDIR=str(home/'mpl'), SOURCE_DATE_EPOCH='0')
        subprocess.run(command, cwd=root, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pdf = output/(figure['generated_stem']+'.pdf')
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    targets = [('the paper', figure['paper_sha256'], REFERENCE/'paper'/figure['paper_asset'])]
    if 'proposal' in figure:
        proposal = figure['proposal']
        targets.append((f"proposal {proposal['id']}", proposal['sha256'], REFERENCE/proposal['id']/figure['paper_asset']))
    for name, sha, _ in targets:
        if digest == sha:
            return pdf, f'same bytes as {name}'
    for name, _, reference in targets:   # bytes also encode font file paths; the drawing is what must match
        if reference.exists() and render(pdf) == render(reference):
            return pdf, f'same pixels as {name} (300 dpi)'
    return pdf, None


def render(pdf):
    """The PDF's pixels at 300 dpi (poppler's pdftoppm), as PNG bytes."""
    with tempfile.TemporaryDirectory() as directory:
        stem = Path(directory)/'page'
        subprocess.run(['pdftoppm', '-r', '300', '-png', '-singlefile', str(pdf), str(stem)],
                       check=True, capture_output=True)
        pixels = stem.with_suffix('.png').read_bytes()
    if not pixels:
        raise RuntimeError(f'{pdf}: empty render')
    return pixels


def main(keys):
    figures = json.loads((HERE/'figures.json').read_text())['figures']
    differs = 0
    for key in keys or figures:
        try:
            pdf, match = build(key, figures[key])
        except subprocess.CalledProcessError:
            match = None
            print(f"{key:36s} FAILED (an input is missing from its declared files?)")
            differs += 1
            continue
        differs += match is None
        print(f"{key:36s} {match or 'DIFFERS'}")
    print('every figure matches the paper or its open proposal' if not differs else f'{differs} figures differ from the paper')
    return 1 if differs else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
