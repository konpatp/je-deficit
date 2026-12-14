"""Redraw the registered paper figures and compare each with the file the paper includes.

    python make_figures.py [KEY ...]

figures.json lists each figure's script, input and arguments, and the sha256 of the paper's asset.
A build must match the published reference by hash or by rendered pixels.
"""
import argparse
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
REFERENCE = HERE/'reference'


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
        command += figure.get('arguments', [])
        home = root/'.home'   # empty: nothing from this machine (TeX fonts, caches, credentials) can stand in
        home.mkdir()
        env = dict(PATH=os.environ['PATH'], HOME=str(home), MPLCONFIGDIR=str(home/'mpl'), SOURCE_DATE_EPOCH='0',
                   **figure.get('env', {}))
        # A previous output must never count as a successful rebuild: an --output directory starts empty, and a
        # script that writes a fixed path ('writes') has no copy of that file among its declared inputs.
        if 'writes' in figure:
            pdf = root/figure['writes']
        else:
            command += ['--output', str(root/'output')]
            pdf = root/'output'/(figure['generated_stem']+'.pdf')
        subprocess.run(command, cwd=root, env=env, check=True, stdout=subprocess.DEVNULL)
        if not pdf.is_file() or not pdf.stat().st_size:
            raise ValueError(f'{key}: missing or empty output')
        if figure.get('lettering'):   # drawn before the 2026-12-12 type standard, then re-lettered as the paper was
            subprocess.run([sys.executable, str(HERE/'tools/lettering.py'), str(pdf), figure['paper_asset']], check=True)
        output.mkdir(exist_ok=True, parents=True)
        files = [(pdf, figure)]
        if 'overlay' in figure:
            files.append((pdf.with_name(pdf.stem + '_type.pdf'), figure['overlay']))
        matches = []
        for source, spec in files:
            shutil.copyfile(source, output/source.name)
            matches.append(compare(source, spec))
        if None in matches:
            return output/pdf.name, None
        return output/pdf.name, ' + '.join(matches)


def compare(pdf, spec):
    """Large grids use the reference render hash to avoid shipping duplicate images."""
    expected = spec['paper_sha256']
    pixels = spec.get('render_sha256')
    if not pixels:
        reference = REFERENCE/'paper'/spec['paper_asset']
        if hashlib.sha256(reference.read_bytes()).hexdigest() != expected:
            raise ValueError(f'{reference}: reference hash mismatch')
    if hashlib.sha256(pdf.read_bytes()).hexdigest() == expected:
        return 'same bytes as the paper'
    if not pixels:
        pixels = hashlib.sha256(render(reference)).hexdigest()
    if hashlib.sha256(render(pdf)).hexdigest() == pixels:
        return 'same pixels as the paper (300 dpi)'
    return None


def render(pdf):
    """The PDF's pixels at 300 dpi (poppler's pdftoppm), as PNG bytes."""
    if not shutil.which('pdftoppm'):
        raise RuntimeError(f'{pdf.name} needs a pixel comparison. Install Poppler (pdftoppm) and retry.')
    with tempfile.TemporaryDirectory() as directory:
        stem = Path(directory)/'page'
        subprocess.run(['pdftoppm', '-r', '300', '-png', '-singlefile', str(pdf), str(stem)],
                       check=True, capture_output=True)
        pixels = stem.with_suffix('.png').read_bytes()
    if not pixels:
        raise RuntimeError(f'{pdf}: empty render')
    return pixels


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys', nargs='*', metavar='KEY')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--list', action='store_true', help='Show figures and their available selections')
    for flag in ('model', 'labels', 'score'):
        group.add_argument('--'+flag, help=f'Plot one {flag} choice and save its measurements')
    args = parser.parse_args(argv)
    keys = args.keys
    registry = json.loads((HERE/'figures.json').read_text())
    figures = registry['figures']
    if not figures or set(keys) - figures.keys():
        raise ValueError(f'Empty registry or unknown figure IDs: {sorted(set(keys) - figures.keys())}')
    if args.list or args.model or args.labels or args.score:
        from figure_sources.series import OPTIONS, export
        if args.list:
            for key in keys or figures:
                print(f'python make_figures.py {key}')
                if 'models' in figures[key]:
                    print('    --model ' + ', '.join(figures[key]['models']))
                elif key in OPTIONS:
                    flag, choices, _ = OPTIONS[key]
                    print(f'    --{flag} ' + ', '.join(choices))
            return 0
        if len(keys) != 1:
            parser.error('Choose one figure. Use --list to see the available commands.')
        key = keys[0]
        if key == 'noise-selection-families' and args.model:
            figure = figures[key]
            return subprocess.call([sys.executable, str(HERE/figure['source']),
                                    '--data', str(HERE/figure['input']), '--output', str(OUT/key),
                                    '--model', args.model])
        if key not in OPTIONS:
            parser.error(f'{key} is a standalone figure. Run it without a selector.')
        flag, choices, _ = OPTIONS[key]
        choice = getattr(args, flag)
        if choice == 'list':
            print(', '.join(choices))
            return 0
        if choice not in choices:
            parser.error(f'{key} takes --{flag} with one of {", ".join(choices)}')
        export(key, choice, figures[key], OUT/key)
        return 0
    if not keys:
        for name, digest in registry['supplied_artwork'].items():
            if hashlib.sha256((HERE/name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'{name}: supplied artwork changed')
            print(f'{name}  supplied PNG verified by hash only')
    differs = 0
    for key in keys or figures:
        try:
            pdf, match = build(key, figures[key])
        except (RuntimeError, subprocess.CalledProcessError) as error:
            print(f"{key:36s} FAILED  {error}", file=sys.stderr)
            differs += 1
            continue
        differs += match is None
        print(f"{key:36s} {match or 'DIFFERS'}  {pdf}")
    print('every selected figure matches the paper' if not differs else f'{differs} figures differ from the paper')
    return 1 if differs else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
