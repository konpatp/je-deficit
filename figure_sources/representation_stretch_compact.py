"""Figure 11: two square panels side by side within one CVPR column.

Portable regeneration from the repository root:
  python make_figures.py path-stretch-fid
The representation-je registry key is an alias for this combined figure.
Both compact JSON inputs are included under figure_sources/data. No models or
external datasets are required. WIDTH/HEIGHT, AXES_PT and COLORBAR_PT control
layout; NAMES/LABEL_PT control callouts; COLORS controls the fixed FID palette.
"""
from pathlib import Path
import argparse,importlib.util,json,hashlib,os,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager,patheffects
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox,HPacker,TextArea,DrawingArea
from matplotlib.transforms import Bbox

HERE=Path(__file__).resolve().parent
WIDTH=237.13594/72.27
HEIGHT=2.25
# Physical axes and bars in points. Fonts are the shared paper roles,not scaled PDFs.
AXES_PT=[(23,58,89,89),(142,58,89,89)]
COLORBAR_PT=[(23,20,89,3),(142,20,89,3)]
MARKER_FACTOR=.65
COLORS=['#0a3069','#0969da','#54aeff','#b6e3ff']
NAMES={'rae-shift':'RAE','flux2vae':'FLUX.2','sd3':'SD3','sdvae':'SD-VAE','repae':'REPA-E','dcae':'DC-AE','maetok':'MAETok'}
LABEL_PT=5.85   # original encoder annotations are explicitly6.5pt in the source

def area(dim):return MARKER_FACTOR*1.44*(4+8*np.log2(np.asarray(dim)/2048))
def ranks(a):
 _,inv,n=np.unique(a,return_inverse=True,return_counts=True);return (np.cumsum(n)-(n-1)/2)[inv]
def residual(a,fid):
 design=np.column_stack([np.ones(len(fid)),fid]);return a-design@np.linalg.lstsq(design,a,rcond=None)[0]
def box_pt(x,y,w,h):return [x/(WIDTH*72),y/(HEIGHT*72),w/(WIDTH*72),h/(HEIGHT*72)]
def overlap(a,b):
 return max(0,min(a.x1,b.x1)-max(a.x0,b.x0))*max(0,min(a.y1,b.y1)-max(a.y0,b.y0))

def label_models(fig,ax,rows,x,y,dim,fid,cmap,norm,occupied):
 """Place all seven original encoder callouts in available space at original font size."""
 fig.canvas.draw();renderer=fig.canvas.get_renderer();ppp=fig.dpi/72
 xy=ax.transData.transform(np.column_stack([x,y]));radii=np.sqrt(area(dim))/2*ppp
 bounds=ax.get_window_extent(renderer);taken=list(occupied);labels=[]
 # Densest labels first; search text placements without changing any data coordinates.
 selected=[i for i,r in enumerate(rows) if r['tag'] in NAMES]
 selected.sort(key=lambda i:-sum(np.linalg.norm(xy[i]-p)<25*ppp for p in xy))
 offsets=[(dx,dy,ha) for dy in [7,-7,12,-12,18,-18,24,-24,3,-3] for dx in [4,-4,10,-10,16,-16,22,-22,28,-28] for ha in ['left','right']]
 for i in selected:
  name=NAMES[rows[i]['tag']];candidates=[]
  for dx,dy,ha in offsets:
   tx=xy[i][0]+dx*ppp;ty=xy[i][1]+dy*ppp
   w,h,desc=renderer.get_text_width_height_descent(name,font_manager.FontProperties(family='CMU Serif',size=LABEL_PT),False)
   rect=Bbox.from_bounds(tx if ha=='left' else tx-w,ty-h/2,w,h)
   outside=max(0,bounds.x0-rect.x0)+max(0,rect.x1-bounds.x1)+max(0,bounds.y0-rect.y0)+max(0,rect.y1-bounds.y1)
   clash=sum(overlap(rect.expanded(1.10,1.20),b) for b in taken)
   hits=0
   for j,(p,r) in enumerate(zip(xy,radii)):
    # A label cannot sit on any point,including its own marker.
    nx=min(max(p[0],rect.x0-1*ppp),rect.x1+1*ppp);ny=min(max(p[1],rect.y0-1*ppp),rect.y1+1*ppp)
    if np.hypot(p[0]-nx,p[1]-ny)<r+1*ppp:hits+=1
   score=outside*10000+clash*50+hits*400+np.hypot(dx,dy)
   candidates.append((score,dx,dy,ha,rect))
  score,dx,dy,ha,rect=min(candidates,key=lambda a:a[0]);color=cmap(norm(fid[i]))
  a=ax.annotate(name,(x[i],y[i]),xytext=(dx,dy),textcoords='offset points',ha=ha,va='center',fontsize=LABEL_PT,color=color,zorder=5,
                arrowprops=dict(arrowstyle='-',color=color,lw=.45,shrinkA=1.5,shrinkB=np.sqrt(area(dim[i]))/2+1),
                path_effects=[patheffects.withStroke(linewidth=1.2,foreground='white')])
  taken.append(rect);labels.append({'tag':rows[i]['tag'],'label':name,'offset_pt':[dx,dy],'placement_score':float(score)})
 return labels

def main():
 os.umask(0o002)
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--path-data',type=Path,default=HERE.parent/'data/path-stretch-published-fid.json')
 parser.add_argument('--representation-data',type=Path,default=HERE.parent/'data/representation-je-fid60.json')
 parser.add_argument('--output',type=Path,required=True)
 args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
 for font in (HERE/'fonts').glob('*.otf'):font_manager.fontManager.addfont(str(font))
 spec=importlib.util.spec_from_file_location('preview_paper_fonts',HERE.parent/'tools/paper_fonts.py');pf=importlib.util.module_from_spec(spec);spec.loader.exec_module(pf);pf.ROLES={role:.90*size for role,size in pf.ROLES.items()};pf.setup()
 plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'svg.hashsalt':'figure11-one-column-redraw'})
 data=[json.loads(p.read_text()) for p in [args.path_data,args.representation_data]]
 rows0=data[0]['rows'];x0=np.array([r['log_path_stretch'] for r in rows0]);f0=np.array([r['published_fid'] for r in rows0]);y0=np.log(f0);d0=np.array([r['latent_dim'] for r in rows0]);r0=np.corrcoef(x0,y0)[0,1];rho0=np.corrcoef(ranks(x0),ranks(y0))[0,1]
 rows1=data[1]['rows'];f1=np.array([r['fid_10k'] for r in rows1]);dec=np.array([r['dec_je'] for r in rows1]);gen=np.array([r['gen_je'] for r in rows1]);d1=np.array([r['latent_dim'] for r in rows1]);x1=residual(np.log(dec),f1);y1=residual(np.log(gen),f1);r1=np.corrcoef(x1,y1)[0,1];rho1=np.corrcoef(residual(ranks(dec),ranks(f1)),residual(ranks(gen),ranks(f1)))[0,1]
 assert len(rows0)==20 and len(rows1)==21
 assert np.isclose(r1,-.6800830175847323,atol=1e-12) and np.isclose(rho1,-.7452726002480169,atol=1e-12)
 fig=plt.figure(figsize=(WIDTH,HEIGHT));cmap=LinearSegmentedColormap.from_list('fid',COLORS);alllabels=[];axes=[]
 cohorts=[(rows0,x0,y0,d0,f0,Normalize(0,30),r0,rho0),(rows1,x1,y1,d1,f1,Normalize(10,60),r1,rho1)]
 for i,(rows,x,y,dim,fid,norm,r,rho) in enumerate(cohorts):
  ax=fig.add_axes(box_pt(*AXES_PT[i]));axes.append(ax);order=np.argsort(-dim,kind='stable')
  ax.scatter(x[order],y[order],s=area(dim[order]),c=fid[order],cmap=cmap,norm=norm,linewidths=0,zorder=3)
  if i==1:ax.axhline(0,color='#e2e6ea',lw=.5,zorder=0);ax.axvline(0,color='#e2e6ea',lw=.5,zorder=0)
  xx=np.array([x.min(),x.max()]);slope,intercept=np.polyfit(x,y,1) if i==0 else (float(x@y/(x@x)),0)
  ax.plot(xx,intercept+slope*xx,color='#57606a',lw=.8,ls=(0,(4,3)),alpha=.65,zorder=2)
  ax.set(xlim=(x.min()-.12*np.ptp(x),x.max()+.12*np.ptp(x)),ylim=(y.min()-.16*np.ptp(y),y.max()+.22*np.ptp(y)))
  if i==0:ax.set(xticks=[3.75,4.,4.25],yticks=[1.6,2.4,3.2],xlabel='Normalized path stretch',ylabel='Published FID')
  else:ax.set(xticks=[-3,0,3],yticks=[-2,-1,0,1],xlabel='Decoder log-JE',ylabel='Generator log-JE')
  ax.set_box_aspect(1)
  ax.tick_params(length=2,width=.6,pad=1.5);ax.xaxis.labelpad=2;ax.yaxis.labelpad=2
  for sp in ax.spines.values():sp.set_linewidth(.7)
  ax.set_axisbelow(True);ax.grid(alpha=.25)
  title=['(a) Path stretch','(b) FID-adjusted JE'][i];cx=(AXES_PT[i][0]+AXES_PT[i][2]/2)/(WIDTH*72)
  fig.text(cx,(HEIGHT*72-2)/(HEIGHT*72),title,ha='center',va='top',fontsize=pf.size('title'),fontweight=pf.weight('title'))
  stats=ax.text(.03,.97 if i==0 else .03,rf'$r={r:.3f}$'+'\n'+rf'$\rho={rho:.3f}$',transform=ax.transAxes,va='top' if i==0 else 'bottom',ha='left',fontsize=pf.size('annotation'),color='#57606a',zorder=4)
  fig.canvas.draw();occupied=[stats.get_window_extent(fig.canvas.get_renderer())]
  alllabels.append(label_models(fig,ax,rows,x,y,dim,fid,cmap,norm,occupied))
  cb=fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes(box_pt(*COLORBAR_PT[i])),orientation='horizontal',ticks=[0,15,30] if i==0 else [10,35,60])
  cb.outline.set_visible(False);cb.ax.tick_params(length=1.5,width=.5,pad=1)
  fig.text(cx,26/(HEIGHT*72),['Published FID','FID-10k'][i],ha='center',va='bottom',fontsize=pf.size('legend'))
 # One small inline marker-size legend; same dimension-area encoding as the panels.
 pieces=[TextArea('Latent dims:',textprops={'fontsize':pf.size('legend')})]
 for n in [2048,16384,196608]:
  sw=DrawingArea(9,pf.size('legend'),0,0);sw.add_artist(Line2D([4.5],[pf.size('legend')/2],marker='o',ms=np.sqrt(area(n)),ls='none',mfc='#8c959f',mec='none'))
  pieces.append(HPacker(children=[sw,TextArea(f'{n:,}',textprops={'fontsize':pf.size('legend')})],align='center',pad=0,sep=1.5))
 legend=AnchoredOffsetbox(loc='center',child=HPacker(children=pieces,align='center',pad=0,sep=5),frameon=False,bbox_to_anchor=(.5,5.1/(HEIGHT*72)),bbox_transform=fig.transFigure,pad=0,borderpad=0);fig.add_artist(legend)
 pf.save(fig,args.output/'latent_representations_stretch.pdf')
 fig.savefig(args.output/'latent_representations_stretch.png',dpi=400)
 fig.savefig(args.output/'latent_representations_stretch.svg',metadata={'Date':None})
 fig.canvas.draw()
 for a in axes:
  bounds=a.get_window_extent().transformed(fig.dpi_scale_trans.inverted());assert np.isclose(bounds.width,bounds.height,atol=1e-10)
  assert '\n' not in a.get_ylabel()
 record={'status':'approved one-column horizontal Figure 11','canvas_inches':[WIDTH,HEIGHT],'font_family':pf.active_family(),'font_roles_pt':{k:pf.size(k) for k in ['title','label','tick','legend','annotation']},'encoder_label_pt':LABEL_PT,'encoder_labels':alllabels,'points':[len(rows0),len(rows1)],'statistics':[{'r':float(r0),'rho':float(rho0)},{'r':float(r1),'rho':float(rho1)}],'changes':'Tighter left/right exterior margins;two square axes enlarged from83pt to89pt inside unchanged one-column canvas;fonts,data,colors,axis wording and statistics unchanged','input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (HERE/'data').glob('*.json')},'registered_labels':['fig:path-stretch-fid','fig:repa-je']}
 (args.output/'latent_representations_stretch.validation.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps({k:v for k,v in record.items() if k not in ['encoder_labels','input_sha256']},indent=2))
if __name__=='__main__':main()
