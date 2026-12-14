"""Render the complete five-family JE100K / FID50K appendix comparison.

Derived from the current registered conditioning_ibot.py renderer.

Text sizes come from tools/paper_fonts.py (printed pt per role). PAPER_FONT=heros|cmu draws the font option into
figures/font-options/ instead of the paper asset."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullLocator, ScalarFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'tools'))
import paper_fonts as pf
ASSET_STEM = 'conditioning_representations_100k'
WIDTH = pf.TEXT_IN
HEIGHT = 2.15
# Inches at printed text width: horizontal headers save three rotated-label gutters.
# Keep left/centre/right panel order, all measured values and a linear/linear final panel.
AXES_IN = [(0.43, 0.57, 1.61, 1.20),
           (2.72, 0.57, 1.61, 1.20),
           (4.94, 0.57, 1.82, 1.20)]
HEADER_Y_IN = 1.84
DEPTH_LABEL_Y_IN = 0.25
CORRELATION_Y_IN = 0.02
DEPTHS = [0, 4, 6, 7, 9, 16]
COUNTS = [1, 25, 115, 252, 589, 1000]
# (key, label, (stroke, dark edge/text), marker, line): the paper's blue/coral pairs
STYLES = [('wordnet', 'WordNet', ('#0969da', '#0969da'), 'o', '-'),
          ('permuted', 'Random', ('#fb8f44', '#bc4c00'), 'o', '-'),
          ('mae', 'MAE', ('#bd345c', '#a5274a'), 'o', '-'),
          ('ibot', 'iBOT-L', ('#238636', '#1a6328'), 'o', '-'),
          ('dinov2', 'DINOv2-L', ('#7c3aed', '#6d28d9'), 'o', '-')]


def spearman(x, y):
    def ranks(values):
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts-1)/2)[inverse]
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def render(summary, rows, destination, styles=None, root_label='Shared root'):
    # sans, black axes without top/right spines, saturated hues, 'o-' lines lw 1.6 / ms 3, grid alpha .25.
    # Sizes: one printed size per role (tools/paper_fonts.py), drawn at the printed text width.
    INK, INK_2 = 'black', 'black'
    plt.rcParams.update(plt.rcParamsDefault)
    for font in (ROOT/'fonts').glob('*.otf'):font_manager.fontManager.addfont(str(font))
    pf.setup()
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'savefig.facecolor': 'white'})
    plt.rcParams['svg.hashsalt'] = 'conditioning-representations-100k-euler20'
    plt.rcParams.update({'xtick.major.pad':1.2,'ytick.major.pad':1.2,'axes.labelpad':2.0})
    fig=plt.figure(figsize=(WIDTH,HEIGHT))
    axes=[fig.add_axes([left/WIDTH,bottom/HEIGHT,width/WIDTH,height/HEIGHT])
          for left,bottom,width,height in AXES_IN]
    x = np.arange(len(DEPTHS))
    root_score = root_fid = None
    handles = []
    correlations = []
    for family, label, color, marker, line in (styles or STYLES):
        selected = sorted([r for r in rows if r['summary'] == summary
                           and r['assignment'] == family], key=lambda r: r['depth'])
        if not selected:
            continue
        assert [r['depth'] for r in selected] == DEPTHS
        scores = np.array([r['JE_per_dim'] for r in selected])
        lo = np.array([r['low'] for r in selected])
        hi = np.array([r['high'] for r in selected])
        fids = np.array([r['FID50K'] for r in selected])
        fill, dark = color
        correlations.append((label, dark, spearman(scores, fids)))
        errors = np.maximum(0, np.stack([scores-lo, hi-scores]))
        style = dict(color=fill, marker=marker, markersize=3, linewidth=1.6, linestyle=line)
        axes[0].fill_between(x, lo, hi, color=fill, alpha=.15, linewidth=0, zorder=1)
        axes[0].plot(x, scores, **style)
        axes[1].plot(x, fids, **style)
        # Plot the shared root only once in the JE–FID scatter.
        start = 0 if family == 'wordnet' else 1
        axes[2].errorbar(scores[start:], fids[start:], xerr=errors[:, start:],
                         capsize=0, elinewidth=1.0, ecolor=fill, alpha=.9,
                         linestyle='none', color=fill, marker=marker, markersize=3)
        if root_score is None:
            root_score, root_fid = scores[0], fids[0]
        else:
            assert scores[0] == root_score and fids[0] == root_fid
        handles.append(Line2D([], [], label=label, **style))
    axes[0].plot(0, root_score, marker='o', color='#24292f', ms=3.6, mew=0, zorder=10)
    axes[1].plot(0, root_fid, marker='o', color='#24292f', ms=3.6, mew=0, zorder=10)
    axes[2].plot(root_score, root_fid, marker='o', color='#24292f', ms=3.6, mew=0, zorder=10)
    handles.append(Line2D([], [], color='#24292f', marker='o', ms=3.6,
                          linestyle='none', label=root_label))
    for ax in axes[:2]:
        ax.set_xticks(x, COUNTS)
        ax.set_xlim(-.35, 5.35)
        ax.set_xlabel('')
    axes[0].set_ylabel(f'{summary.capitalize()} JE')
    axes[1].set_ylabel('FID@50K')
    axes[2].set_xlabel(f'{summary.capitalize()} JE')
    axes[2].set_ylabel('FID@50K')
    families = {style[0] for style in (styles or STYLES)}
    measured = [r for r in rows if r['summary'] == summary and r['assignment'] in families]
    lower = min(r['low'] for r in measured)
    upper = max(r['high'] for r in measured)
    margin = max((upper-lower)*.08, .002)
    axes[0].set_ylim(lower-margin, upper+margin)
    axes[2].set_xlim(lower-margin, upper+margin)
    axes[0].yaxis.set_major_locator(MaxNLocator(4))
    axes[2].xaxis.set_major_locator(MaxNLocator(3))
    low_fid = min(r['FID50K'] for r in measured)
    high_fid = max(r['FID50K'] for r in measured)
    pad_fid = max((high_fid-low_fid)*.08, 1.)
    for ax in axes[1:]:
        ax.set_ylim(low_fid-pad_fid, high_fid+pad_fid)
        ax.yaxis.set_major_locator(MaxNLocator(4))
    for ax in axes:
        ax.grid(alpha=.25)
        ax.set_axisbelow(True)
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    axes[2].ticklabel_format(axis='x', style='plain', useOffset=False)
    if summary == 'median':
        axes[0].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        axes[2].xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    else:
        axes[0].yaxis.set_major_locator(MaxNLocator(4))
        axes[0].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        axes[2].xaxis.set_major_locator(MaxNLocator(3))
        axes[2].xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    # Preserve panel order and all measured values; only the JE–FID axes change.
    axes[2].set_xscale('linear'); axes[2].set_yscale('linear')
    axes[2].yaxis.set_major_formatter(ScalarFormatter())
    axes[2].xaxis.set_minor_locator(NullLocator()); axes[2].yaxis.set_minor_locator(NullLocator())
    axes[2].set_xlabel(f'{summary.capitalize()} JE')
    axes[2].set_ylabel('FID@50K')
    # Move the existing Y labels above their panels, preserving their wording.
    # The two condition-count axes share an X label instead of repeating it.
    panel_titles=[]
    for letter,ax,(left,bottom,width,height) in zip('abc',axes,AXES_IN):
        label=ax.get_ylabel();ax.set_ylabel('')
        title_x = left + width / 2
        panel_titles.append(fig.text(title_x/WIDTH,HEADER_Y_IN/HEIGHT,f'({letter}) {label}',
                           ha='center',va='bottom',fontsize=pf.size('title'),fontweight=pf.weight('title')))
    depth_centre=(AXES_IN[0][0]+AXES_IN[1][0]+AXES_IN[1][2])/2
    depth_label=fig.text(depth_centre/WIDTH,DEPTH_LABEL_Y_IN/HEIGHT,
                        'Number of conditions',ha='center',va='center',fontsize=pf.size('label'))
    # Native X-axis label: centred immediately beneath the third panel.
    right_label=axes[2].set_xlabel(f'{summary.capitalize()} JE',labelpad=1.5)
    # One tight, full-width footer replaces three notes drawn over the scatter.
    notes=[TextArea('Spearman',textprops=dict(size=pf.size('annotation'),color='#57606a'))]
    for label,color,rho in correlations:
        notes.append(TextArea(f'{label}: {rho:.2f}',textprops=dict(size=pf.size('annotation'),color=color)))
    note_row=HPacker(children=notes,align='center',pad=0,sep=4)
    footer=AnchoredOffsetbox(loc='lower center',child=note_row,pad=0,borderpad=0,
                            frameon=False,bbox_to_anchor=(.5,CORRELATION_Y_IN/HEIGHT),bbox_transform=fig.transFigure)
    fig.add_artist(footer)
    legend=fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.985),
               ncol=len(handles),frameon=False,handlelength=1.1,handletextpad=.3,
               columnspacing=.8,borderaxespad=0,borderpad=0,labelspacing=0)
    fig.canvas.draw()
    # A fixed canvas preserves actual type size when included at \textwidth.
    renderer = fig.canvas.get_renderer()
    # A last tick close to the right edge is aligned inward (not removed).
    # This also keeps the optional mean variant's 3.2 tick inside the same frame.
    for ax in axes:
        lo,hi=ax.get_xlim()
        for value,label in zip(ax.get_xticks(),ax.get_xticklabels()):
            if lo<=value<=hi and label.get_window_extent(renderer).x1>fig.bbox.x1-1:
                label.set_horizontalalignment('right')
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    boundary = fig.bbox
    for index, ax in enumerate(axes):
        box = ax.get_tightbbox(renderer)
        assert box.x0 >= boundary.x0 and box.x1 <= boundary.x1, f'Horizontal clipping: panel {index}, {box.bounds}'
        assert box.y0 >= boundary.y0 and box.y1 <= boundary.y1, f'Vertical clipping: panel {index}, {box.bounds}'
    font_option = bool(os.environ.get('PAPER_FONT'))
    if font_option:
        if summary == 'median':
            pf.save(fig, destination / f'conditioning-representations-100k.pdf', asset_stem=ASSET_STEM)
        plt.close(fig)
        return
    pf.save(fig, destination / f'conditioning-representations-100k.pdf')
    for extension in ['svg', 'png']:
        metadata = {'Creator': 'Matplotlib'}
        if extension == 'svg':
            metadata['Date'] = None
        fig.savefig(destination / f'conditioning-representations-100k.{extension}',
                    dpi=600, metadata=metadata)
    if summary == 'median':
        for k in (1, 2, 3):
            for i, ax in enumerate(axes): ax.set_visible(i < k);panel_titles[i].set_visible(i < k)
            footer.set_visible(k==3);right_label.set_visible(k==3)
            fig.savefig(destination / f'cvpr-comparison-{summary}_step{k}.pdf', metadata={'Creator': 'Matplotlib'})
        for ax in axes: ax.set_visible(True)
        for title in panel_titles:title.set_visible(True)
        footer.set_visible(True);right_label.set_visible(True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/conditioning-representations-100k.json')
    parser.add_argument('--output', type=Path, default=ROOT.parent/'figures')
    parser.add_argument('--families', help="comma list of STYLES keys (main-text Figure 12: wordnet,permuted,ibot)")
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    assert data['status'] == 'complete'
    assert data['JE_samples'] == 100000 and data['FID_samples'] == 50000
    args.output.mkdir(parents=True, exist_ok=True)
    styles = None
    if args.families is not None:
        chosen = args.families.split(',')
        unknown = sorted(set(chosen) - {s[0] for s in STYLES})
        if unknown or not chosen:
            parser.error(f"unknown --families {unknown}; choose from {[s[0] for s in STYLES]}")
        styles = [s for s in STYLES if s[0] in chosen]
    render('median', data['rows'], args.output, styles)


if __name__ == '__main__':
    main()
