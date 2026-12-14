"""Single-column, five-level schematic; preview asset, not manuscript text."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import paper_fonts as pf   # one printed size per role; PAPER_FONT=heros|cmu draws a font option into figures/font-options/
ASSET_STEM = 'wordnet_training_hierarchy'   # figures/<ASSET_STEM>.pdf, the paper asset this script renders
WIDTH, HEIGHT = 3.25, 2.22   # layout coordinates in inches; the canvas is pf.COLUMN_IN wide (the spare 0.03 in stays empty)
Y = [1.72, 1.34, .96, .58, .20]
NODE_HEIGHT, MODEL_HEIGHT, BAND_HEIGHT = .265, .325, .295
EDGE_OFFSET = NODE_HEIGHT / 2 + .005
COLORS = ['#4a5364', '#0969da', '#6d28d9', '#bc4c00', '#cf222e']   # the paper palette, one color per depth row (Fig. 11/12)
INK, MUTED = '#15171b', '#858a92'
PRINT_SCALE = .93 * .85   # main.tex prints this figure at .85 of a .93\linewidth minipage
TEXT_PT = lambda role: pf.size(role) / PRINT_SCALE   # drawn size that prints at the role's size
# Rows = the study's depth cuts: depth 0, 4, 6, then a gap row for depths 7 and 9, then depth 16 (the full
# ImageNet labels); one SiT-S per depth, theta_1..theta_6. Node depths are WordNet path depths from `entity`.
DEPTHS = ['0', '4', '6', None, '16']           # None = the "depths 7, 9" gap row
THETAS = ['1', '2', '3', None, '6']
NODES = [
    ('entity', 'entity', 0, 1.34, .80),
    ('living thing', 'living thing', 1, .95, .78),
    ('artifact', 'artifact', 1, 2.04, .61),
    ('animal', 'animal', 2, .95, .62),
    ('device', 'device', 2, 2.04, .58),
    ('golden retriever', 'golden\nretriever', 4, .57, .48),
    ('Labrador retriever', 'Labrador\nretriever', 4, 1.09, .48),
    ('cocker spaniel', 'cocker\nspaniel', 4, 1.61, .48),
    ('acoustic guitar', 'acoustic\nguitar', 4, 2.13, .48),
]
EDGES = [('entity', 'living thing'), ('entity', 'artifact'), ('living thing', 'animal'), ('artifact', 'device'),
         ('animal', 'golden retriever'), ('animal', 'Labrador retriever'), ('animal', 'cocker spaniel'),
         ('device', 'acoustic guitar')]


# Random-hierarchy control: the same tree shape, depths and models, but each image is assigned to a
# random leaf, so every group is an arbitrary cluster of images rather than a WordNet concept.
RANDOM_LABELS = {'entity': 'all images', 'living thing': 'cluster 17', 'artifact': 'cluster 52', 'animal': 'cluster 203',
                 'device': 'cluster 38', 'golden retriever': 'set 412', 'Labrador retriever': 'set 77',
                 'cocker spaniel': 'set 930', 'acoustic guitar': 'set 268'}


def render(output, hierarchy, random=False):
    raw = json.loads(hierarchy.read_text()); nodes = raw['nodes']
    by_name = {name: next(k for k, n in nodes.items() if n['name'] == name and k.startswith('n'))
               for name, *_ in NODES}

    def is_ancestor(parent, child):
        seen = set(); pending = [by_name[child]]
        while pending:
            node = pending.pop()
            if node == by_name[parent]: return True
            if node in seen: continue
            seen.add(node); pending.extend(nodes[node]['parents'])
        return False

    for parent, child in EDGES: assert is_ancestor(parent, child), (parent, child)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'savefig.facecolor': 'white'})
    pf.setup()   # role sizes; replaces the family only for a font option (PAPER_FONT set)
    fig = plt.figure(figsize=(pf.COLUMN_IN, HEIGHT))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, pf.COLUMN_IN), ylim=(0, HEIGHT)); ax.axis('off')
    texts = []

    def text(x, y, value, size=None, **kwargs):
        size = size or pf.size('annotation')
        item = ax.text(x, y, value, fontsize=size, va='center', ha='center', **kwargs)
        texts.append(item); return item

    text(.18, 2.05, 'Depth', TEXT_PT('tick'), color=MUTED)
    text(1.31, 2.05, 'Random hierarchy' if random else 'WordNet hierarchy', TEXT_PT('label'), weight=pf.weight('title'), color=INK)
    text(2.885, 2.04, 'One model\nper depth', TEXT_PT('label'), weight=pf.weight('title'), color=INK, linespacing=1.08)
    for row, (y, color) in enumerate(zip(Y, COLORS)):
        depth, theta = DEPTHS[row], THETAS[row]
        if depth is None:   # the gap row: depths 7 and 9 (two more models) are not drawn
            text(.13, y, '7, 9', TEXT_PT('tick'), color=color, weight='bold')
            pass   # the dotted edges already show the skipped depths
            text(2.91, y, r'$\theta_4, \theta_5$', TEXT_PT('tick'), color=color)
            continue
        ax.add_patch(Rectangle((.30, y-BAND_HEIGHT/2), 2.11, BAND_HEIGHT, facecolor=color, alpha=.055, linewidth=0, zorder=0))
        text(.13, y, depth, TEXT_PT('tick'), color=color, weight='bold')
        # The bracket gathers the entire cut, rather than training one model per node.
        ax.plot([2.42, 2.46, 2.46, 2.42], [y+EDGE_OFFSET, y+EDGE_OFFSET, y-EDGE_OFFSET, y-EDGE_OFFSET], color=color, lw=.7, zorder=3)
        ax.add_patch(FancyArrowPatch((2.48, y), (2.61, y), arrowstyle='-|>', mutation_scale=5.5,
                                    color=color, linewidth=.8, zorder=3))
        ax.add_patch(FancyBboxPatch((2.63, y-MODEL_HEIGHT/2), .56, MODEL_HEIGHT, boxstyle='round,pad=0.012,rounding_size=0.035',
                                   facecolor='white', edgecolor=color, linewidth=.85, zorder=4))
        text(2.91, y+.08, 'SiT', TEXT_PT('tick'), color=INK, weight='bold', zorder=5)
        text(2.91, y-.075, rf'$\theta_{theta}$', TEXT_PT('tick'), color=color, zorder=5)
    lookup = {name: (level, x, width) for name, _, level, x, width in NODES}
    edge_provenance = []
    for parent, child in EDGES:
        pl, px, _ = lookup[parent]; cl, cx, _ = lookup[child]
        direct = by_name[parent] in nodes[by_name[child]]['parents']
        ax.plot([px, cx], [Y[pl]-EDGE_OFFSET, Y[cl]+EDGE_OFFSET], color=MUTED, linewidth=.75,
                linestyle='-' if direct else (0, (1.4, 1.5)), zorder=1)
        edge_provenance.append(dict(parent=by_name[parent], child=by_name[child], direct=direct))
    for name, label, level, x, width in NODES:
        y = Y[level]; color = COLORS[level]
        ax.add_patch(FancyBboxPatch((x-width/2, y-NODE_HEIGHT/2), width, NODE_HEIGHT,
                                   boxstyle='round,pad=0.008,rounding_size=0.025',
                                   facecolor='white', edgecolor=color, linewidth=.7, zorder=4))
        text(x, y, RANDOM_LABELS[name] if random else label, TEXT_PT('tick'), color=INK, linespacing=1.04, zorder=5)
    for row in (1, 2):
        text(.36, Y[row], '⋯', TEXT_PT('tick'), color=MUTED, zorder=5)
    ax.plot([1.34, .36], [Y[0]-EDGE_OFFSET, Y[1]+EDGE_OFFSET], color='#B4BCC5', lw=.65, ls=(0, (1.4, 1.5)), zorder=1)
    output.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw(); renderer = fig.canvas.get_renderer()
    for item in texts:
        box = item.get_window_extent(renderer)
        assert box.x0 >= fig.bbox.x0 and box.x1 <= fig.bbox.x1, item.get_text()
        assert box.y0 >= fig.bbox.y0 and box.y1 <= fig.bbox.y1, item.get_text()
    if os.environ.get('PAPER_FONT'):   # a font option: only the paper figure, into figures/font-options/
        if not random: pf.save(fig, output/'wordnet-training-single-column.pdf', asset_stem=ASSET_STEM)
        plt.close(fig); return
    pf.save(fig, output/('wordnet-training-random.pdf' if random else 'wordnet-training-single-column.pdf'))
    for ext in ['svg', 'png']:
        fig.savefig(output/(f'wordnet-training-random.{ext}' if random else f'wordnet-training-single-column.{ext}'), dpi=600)
    if random: return
    plt.close(fig)
    manifest = dict(width_inches=WIDTH, height_inches=HEIGHT, selected_levels=6, shown_depths=[0, 4, 6, 16], elided_depths=[7, 9],
                    previous_height_inches=3.65, height_reduction_percent=(1-HEIGHT/3.65)*100,
                    footer=False, font_sizes_preserved=True,
                    meaning='Illustrative hierarchy cuts; actual experiment depths are 0,4,6,7,9,16.',
                    training='One independent SiT-S per selected cut; same images with depth-dependent labels.',
                    edge_provenance=edge_provenance,
                    hierarchy_file=str(hierarchy), hierarchy_sha256=hashlib.sha256(hierarchy.read_bytes()).hexdigest(),
                    manuscript_changed=False)
    (output/'wordnet-training-single-column.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(output=str(output), width_inches=WIDTH, height_inches=HEIGHT)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--hierarchy', required=True, type=Path); args = parser.parse_args()
    render(args.output, args.hierarchy)
    render(args.output, args.hierarchy, random=True)
