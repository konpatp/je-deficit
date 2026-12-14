"""Fig9: paired CFG final displacement,only w2/w4;no report titles/footnotes."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator,LogLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import cfg_figure_style as style

ROOT=Path(__file__).resolve().parent
SCALES=(2,4)
# Paper palette: SiT's family colour from fig:size-guidance, darker at the stronger setting (as there).
COLOR_OVERRIDE={2:'#d97a00',4:'#7a3f00'}
# Y axis: 'mse' = ||x_CFG - x_noCFG||^2/d (the report's); 'rms' = its square root, the typical per-dimension change;
# 'relative' = each noise's change norm divided by the median change at that scale (1 = a typical noise).
YMODE='mse'
YLABEL={'mse':r'$\|x_{\mathrm{CFG}}(z)-x_{\mathrm{no\,CFG}}(z)\|^2/d$',
        'rms':r'RMS change from CFG',
        'relative':r'Change from CFG ($\times$ median)'}
HEIGHT=1.90
AXES=([.18,.25,.36,.57],[.61,.25,.36,.57])
BINS=20
STEM='cfg-final-intervention'

def ranks(a):
    _,inv,n=np.unique(a,return_inverse=True,return_counts=True)
    return (np.cumsum(n)-(n-1)/2)[inv]

def yvalues(mse):
    if YMODE=='rms':return np.sqrt(mse)
    if YMODE=='relative':return np.sqrt(mse)/np.median(np.sqrt(mse))
    return mse

def render(data,out):
    pf=style.setup();x=data['JE_w1_per_dim'];n=len(x);assert n==10000
    percentile=(ranks(x)-.5)/n*100;groups=np.array_split(np.argsort(x,kind='stable'),BINS)
    assert all(len(g)==500 for g in groups)
    ys={w:yvalues(data[f'displacement_w{w}_per_dim']) for w in SCALES};all_y=np.concatenate(list(ys.values()));assert (all_y>0).all()
    fig=plt.figure(figsize=(pf.COLUMN_IN,HEIGHT))
    for i,w in enumerate(SCALES):
        ax=fig.add_axes(AXES[i]);y=ys[w];color=COLOR_OVERRIDE.get(w) or str(data[f'color_w{w}'])
        ax.scatter(percentile,y,s=.75,color=color,alpha=.14,linewidths=0,rasterized=True)
        bx=np.array([np.median(percentile[g]) for g in groups]);median=np.array([np.median(y[g]) for g in groups]);mean=np.array([y[g].mean() for g in groups]);lo=np.array([np.quantile(y[g],.25) for g in groups]);hi=np.array([np.quantile(y[g],.75) for g in groups])
        # no interquartile band: under 10,000 dots it is invisible, and the dots already show the spread
        ax.plot(bx,median,color=color,lw=1.05,marker='o',ms=1.6,mew=0)
        ax.plot(bx,mean,color=color,lw=.8,ls=(0,(3,2)))
        ax.set(xlim=(0,100),xticks=[0,50,100],yscale='log',ylim=(all_y.min()/1.15,all_y.max()*1.15))
        ax.yaxis.set_minor_locator(NullLocator());ax.grid(alpha=.65)
        if YMODE=='mse':ax.yaxis.set_major_locator(LogLocator(base=10,numticks=4))
        else:
            ticks=[.1,.2,.5,1] if YMODE=='rms' else [.25,.5,1,2,4]
            ticks=[t for t in ticks if all_y.min()/1.15<=t<=all_y.max()*1.15];ax.set_yticks(ticks);ax.set_yticklabels([f'{t:g}' for t in ticks])
        ax.set_title(rf'$w={w}$',pad=3)
        if i==0:ax.set_ylabel(YLABEL[YMODE],labelpad=2)
        else:ax.tick_params(axis='y',labelleft=False)
        if i==0:
            # One neutral-color key applies to both guidance-color panels.
            summary_handles=[
                Line2D([],[],color='#444444',lw=1.05,marker='o',ms=1.6,mew=0,label='Median'),
                Line2D([],[],color='#444444',lw=.8,ls=(0,(3,2)),label='Mean')]
            ax.legend(handles=summary_handles,loc='upper left',fontsize=pf.size('tick'),
                      handlelength=1.45,handletextpad=.5,borderpad=.35,labelspacing=.3,
                      framealpha=.95,edgecolor='none')
    fig.text(.575,.055,r'Supplied $\mathrm{JE}(z)$ percentile',ha='center',va='bottom',fontsize=pf.size('label'))
    style.save(fig,out,STEM,pf);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'data/cfg-final-intervention.npz');p.add_argument('--output',type=Path,required=True);p.add_argument('--y',choices=sorted(YLABEL),default=YMODE);p.add_argument('--stem',default=STEM);a=p.parse_args()
    globals().update(YMODE=a.y,STEM=a.stem)
    with np.load(a.data) as data:render(data,a.output)
if __name__=='__main__':main()
