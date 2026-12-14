"""Place the supplied D.1 illustration at native column width with editable titles.

Run from the paper root:
  python make_figures.py path-stretch-geometry

The supplied PNG is embedded intact, at its original pixel resolution.
Panel titles and their positions are controlled by the portable layout JSON.
"""
from pathlib import Path
import argparse
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
import paper_fonts as pf


def render(layout, source, output):
    image = Image.open(source / layout['image'])
    width = pf.COLUMN_IN
    image_height = width * image.height / image.width
    height = image_height + layout['header_inches']
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, image_height / height])
    ax.imshow(image, interpolation='none')
    ax.axis('off')
    for panel in layout['panels']:
        fig.text(panel['center_fraction'],
                 (image_height + layout['title_baseline_inches']) / height,
                 panel['title'], ha='center', va='center',
                 fontsize=layout['title_pt'], fontweight=pf.weight('title'))
    output.mkdir(parents=True, exist_ok=True)
    pf.save(fig, output / 'd1_sensitivity.pdf')
    fig.savefig(output / 'd1_sensitivity.png', dpi=300)
    fig.savefig(output / 'd1_sensitivity.svg', metadata={'Date': None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path,
                        default=HERE / 'data/d1-sensitivity-layout.json')
    parser.add_argument('--output', type=Path, default=HERE.parent / 'figures')
    args = parser.parse_args()
    pf._OTF = HERE / 'fonts'
    pf.FONTS['cmu']['files'] = ['cmunrm.otf', 'cmunbx.otf']
    pf.setup('cmu')
    plt.rcParams['svg.hashsalt'] = 'd1-sensitivity-illustration'
    render(json.loads(args.data.read_text()), args.data.parent, args.output)


if __name__ == '__main__':
    main()
