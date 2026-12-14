"""Render all ImageNet WordNet conditioning depths at two-column paper width.

Appearance controls: SIZE, AXIS, FONT, TRAINED_COLOR, MIN_LABEL_PERCENT.
render() controls the row layout; fit_name() controls labels in narrow blocks.
Only saved partition identities, counts and colours are needed; no GPU/dataset.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
import paper_fonts as pf   # one printed size per role; PAPER_FONT=heros|cmu draws a font option into figures/font-options/
plt.rcParams['font.family'] = 'DejaVu Sans'   # this figure's own family; a font option replaces it in pf.setup()
pf.setup()
ASSET_STEM = 'wordnet_depth_proportions'   # figures/<ASSET_STEM>.pdf, the paper asset this script renders
SIZE = (pf.TEXT_IN, 6.30)
AXIS = [.105, .088, .865, .825]
FONT = pf.size('annotation')   # block names, percentages, row labels
TRAINED_COLOR = '#a46610'
MIN_LABEL_PERCENT = 5.6


def fit_name(name, width_pt, renderer):
    """Fit a name inside its actual vector-space width, adding an ellipsis."""
    from matplotlib.font_manager import FontProperties
    font = FontProperties(family=pf.family('DejaVu Sans'), size=FONT)
    def width(text):
        # Renderer reports pixels, so convert with the figure's 100 dpi scale.
        return renderer.get_text_width_height_descent(text, font, False)[0]*72/100
    if width(name) <= width_pt-3:
        return name
    while name and width(name+'…') > width_pt-3:
        name = name[:-1]
    return name+'…' if name else ''


def render(data, output):
    total = data['total_images']
    nodes = data['nodes']
    levels = data['levels']
    trained = set(data['evaluated_depths'])
    assert [x['depth'] for x in levels] == list(range(17))
    assert total == 1281167 and data['total_leaves'] == 1000
    assert len(levels[-1]['nodes']) == 1000
    plt.rcParams.update({'ps.fonttype':42,'axes.linewidth':.5,
                         'savefig.facecolor':'white'})
    fig = plt.figure(figsize=SIZE, dpi=100)
    ax = fig.add_axes(AXIS)
    ax.set_xlim(0,100);ax.set_ylim(len(levels),0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_yticks([])
    ax.set_xticks(range(0,101,10))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.tick_params(axis='x',length=0,pad=3,labelsize=pf.size('tick'),color='#536477',labelcolor='#536477')
    ax.set_xlabel('Proportion of ImageNet training images',labelpad=5)
    fig.text(AXIS[0],.969,'WordNet conditioning partitions · ImageNet-1K',
             fontsize=pf.size('title'),weight=pf.weight('title'),color='#243c53',va='top')
    fig.text(AXIS[0],.941,f'Unary nodes skipped · {total:,} images · 1,000 leaf classes',
             fontsize=FONT,color='#526477',va='top')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width_pt = SIZE[0]*72*AXIS[2]
    for row,level in enumerate(levels):
        groups = [nodes[n] for n in level['nodes']]
        groups.sort(key=lambda n:n['ilo'])
        assert len(groups) == level['conditions']
        assert sum(g['images'] for g in groups) == total
        assert groups[0]['ilo'] == 0 and groups[-1]['ihi'] == total
        assert all(a['ihi'] == b['ilo'] for a,b in zip(groups,groups[1:]))
        selected = level['depth'] in trained
        if selected:
            ax.add_patch(Rectangle((-11.7,row),11.7,.975,facecolor='#fff4d9',
                                   edgecolor='none',clip_on=False,zorder=0))
        marker = '★ ' if selected else ''
        ax.text(-1.55,row+.36,marker+f"d={level['depth']}",
                ha='right',va='center',fontsize=FONT,
                weight='bold' if selected else 'normal',
                color=TRAINED_COLOR if selected else '#3d536c',clip_on=False)
        ax.text(-1.55,row+.73,f"C={len(groups):,}",ha='right',va='center',
                fontsize=FONT,color='#586d85',clip_on=False)
        for group in groups:
            x = group['ilo']/total*100
            w = group['images']/total*100
            ax.add_patch(Rectangle((x,row),w,.95,facecolor=group['color'],
                                   edgecolor='white',linewidth=.16))
            if w < MIN_LABEL_PERCENT:
                continue
            name = fit_name(group['name'],width_pt*w/100,renderer)
            rgb = [int(group['color'][i:i+2],16)/255 for i in (1,3,5)]
            ink = 'white' if sum(c*v for c,v in zip(rgb,[.2126,.7152,.0722])) < .48 else '#132c3c'
            ax.text(x+w/2,row+.34,name,ha='center',va='center',fontsize=FONT,color=ink)
            ax.text(x+w/2,row+.72,f'{w:.2f}%',ha='center',va='center',fontsize=FONT,color=ink)
    fig.text(AXIS[0],.016,'★ Evaluated depths: 0, 4, 6, 7, 9, 16.  Terminal classes are carried forward.',
             fontsize=FONT,color='#526477',va='bottom')
    fig.canvas.draw()
    for text in list(fig.texts)+list(ax.texts)+ax.get_xticklabels()+[ax.xaxis.label]:
        if text.get_visible() and text.get_text():
            box = text.get_window_extent(fig.canvas.get_renderer())
            assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height, text.get_text()
    output.mkdir(parents=True,exist_ok=True)
    metadata = {'input_schema':data['schema'],'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'total_images':total,'depths':[x['depth'] for x in levels],
                'conditions':[x['conditions'] for x in levels],
                'evaluated_depths':sorted(trained),'size_inches':SIZE,
                'analysis_sha256':data['provenance']['analysis_sha256']}
    if os.environ.get('PAPER_FONT'):   # a font option: only the one figure, into figures/font-options/
        pf.save(fig, output/'wordnet-depth-proportions.pdf', asset_stem=ASSET_STEM)
        plt.close(fig)
        return
    pf.save(fig, output/'wordnet-depth-proportions.pdf')
    for ext in ['svg','png']:
        fig.savefig(output/('wordnet-depth-proportions.'+ext),dpi=240)
    plt.close(fig)
    (output/'wordnet-depth-proportions.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=HERE/'data/wordnet-depth-proportions.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    render(json.loads(args.data.read_text()),args.output)


if __name__ == '__main__':
    main()
