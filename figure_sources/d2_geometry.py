"""Editable qualitative D.2 diagram: generated paths, real-neighbor paths, local JE.

Run: python figure_sources/d2_geometry.py --output figures
All coordinates are illustrative and live in this file; no measured data are used.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse,FancyArrowPatch
import d1_paper_fonts as pf

HERE=Path(__file__).resolve().parent
WIDTH,HEIGHT=pf.TEXT_IN,2.45
BLUE,GREEN,GRAY,GOLD='#0969da','#25836b','#6e7781','#b47b15'
LIGHT_BLUE,LIGHT_GRAY='#eaf2fb','#f0f2f4'
AXES=[(.015,.24,.27,.64),(.365,.24,.27,.64),(.715,.24,.27,.64)]
# Corresponding points along a fixed-class Gaussian arc and its two image maps.
NOISE=np.array([[.14,.53],[.31,.76],[.57,.81],[.81,.64]])
LATENT=np.array([[.12,.61],[.36,.76],[.52,.49],[.85,.63]])
OUTPUT=np.array([[.12,.58],[.30,.84],[.59,.63],[.86,.77]])
NEIGHBOR_LATENT=np.column_stack([np.linspace(.61,.80,5),np.full(5,.20)])
t=np.linspace(0,1,100)
NEIGHBOR_OUTPUT=np.column_stack([.56+.32*t,.17+.12*np.sin(np.pi*t)])


def probes(ax,center,dx,dy,color):
    # Four local directions illustrate, rather than estimate, the two JEs.
    directions=np.array([[1,.25],[-.7,.8],[.3,-.9],[-.9,-.35]])
    for u in directions:
        end=np.asarray(center)+np.array([dx,dy])*u
        ax.plot([center[0],end[0]],[center[1],end[1]],c=color,lw=.8,zorder=7)
        ax.scatter(*end,s=7,facecolor='white',edgecolor=color,linewidth=.6,zorder=8)


def smooth(points,n=100):
    from scipy.interpolate import CubicSpline
    u=np.linspace(0,1,len(points));q=np.linspace(0,1,n)
    return CubicSpline(u,points,bc_type='natural')(q)


def render(output):
    fig=plt.figure(figsize=(WIDTH,HEIGHT))
    axes=[fig.add_axes(rect) for rect in AXES]
    for i,(ax,title,points) in enumerate(zip(axes,['(a) Gaussian noise','(b) Latent space','(c) Decoded features'],[NOISE,LATENT,OUTPUT])):
        ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
        ax.set_title(title,loc='left',pad=6)
        if i==0:
            ax.add_patch(Ellipse((.46,.63),.88,.57,facecolor=LIGHT_BLUE,edgecolor='#c1d5ea',lw=.6))
        else:
            ax.add_patch(Ellipse((.30,.65),.61,.51,facecolor=LIGHT_GRAY,edgecolor='#d4d9df',lw=.6))
            ax.add_patch(Ellipse((.74,.24),.48,.30,facecolor=LIGHT_GRAY,edgecolor='#d4d9df',lw=.6))
        curve=smooth(points)
        ax.plot(*curve.T,c=BLUE,lw=1.6,zorder=3)
        ax.scatter(*points.T,c=['#a1bced','#7199df','#3b73cc','#154b96'],s=24,edgecolor='white',linewidth=.7,zorder=6)
    # The same local generator probe is followed through the noise-to-latent map.
    probes(axes[0],NOISE[1],.075,.075,GRAY)
    probes(axes[1],LATENT[1],.11,.045,GRAY)
    axes[0].text(.08,.19,'Gaussian arc',color=GRAY,fontsize=pf.size('annotation'))
    # Real neighbors start in the encoded training set, independently of the noise arc.
    for ax,points in [(axes[1],NEIGHBOR_LATENT),(axes[2],NEIGHBOR_OUTPUT)]:
        ax.plot(*points.T,c=GREEN,lw=1.6,zorder=3)
        ax.scatter(*points[[0,-1]].T,s=24,c=GREEN,edgecolor='white',linewidth=.7,zorder=6)
    axes[1].scatter([.12,.24,.46,.87,.91],[.42,.59,.37,.12,.37],s=9,c='#b4bdc7',zorder=2)
    axes[1].text(.03,.03,'Encoded real images',color=GRAY,fontsize=pf.size('annotation'))
    axes[2].text(.37,.03,'Decoded real images',color=GRAY,fontsize=pf.size('annotation'))
    probes(axes[1],NEIGHBOR_LATENT[0],.040,.055,GOLD)
    probes(axes[2],NEIGHBOR_OUTPUT[0],.065,.09,GOLD)
    for x0,x1,label in [(.292,.355,'Generator'),(.642,.705,'Decoder +\nfeatures')]:
        fig.add_artist(FancyArrowPatch((x0,.62),(x1,.62),transform=fig.transFigure,arrowstyle='->',mutation_scale=8,lw=.8,color=GRAY))
        fig.text((x0+x1)/2,.69,label,ha='center',va='bottom',fontsize=pf.size('annotation'),color=GRAY)
    path_handles=[Line2D([],[],c=BLUE,lw=1.6,marker='o',markersize=3,label='Generated path (on policy)'),Line2D([],[],c=GREEN,lw=1.6,marker='o',markersize=3,label='Real-neighbor connection')]
    local_handles=[Line2D([],[],c=GRAY,lw=.8,marker='o',mfc='white',markersize=3,label='Generator JE probes'),Line2D([],[],c=GOLD,lw=.8,marker='o',mfc='white',markersize=3,label='Decoder JE probes')]
    fig.legend(handles=path_handles,loc='center',bbox_to_anchor=(.5,.14),frameon=False,ncol=2,handlelength=1.7,columnspacing=2.3,borderaxespad=0)
    fig.legend(handles=local_handles,loc='center',bbox_to_anchor=(.5,.045),frameon=False,ncol=2,handlelength=1.7,columnspacing=3.5,borderaxespad=0)
    output.mkdir(parents=True,exist_ok=True)
    pf.save(fig,output/'d2_geometry.pdf')
    fig.savefig(output/'d2_geometry.png',dpi=220)
    fig.savefig(output/'d2_geometry.svg',metadata={'Date':None})
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE.parent/'figures');args=parser.parse_args()
    pf._OTF=HERE/'fonts';pf.FONTS['cmu']['files']=['cmunrm.otf','cmunbx.otf']
    pf.ROLES={role:.90*size for role,size in pf.ROLES.items()};pf.setup('cmu')
    plt.rcParams['svg.hashsalt']='d2-path-geometry'
    render(args.output)

if __name__=='__main__': main()
