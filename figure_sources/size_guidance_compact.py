"""Compact fig:size-guidance: typography, tight footer and optional direction arrows.

Called by the registered size_guidance_split.py; no GPU or absolute paths.
Regenerate: python make_figures.py size-guidance
Editable layout: WIDTH, LAYOUTS['stacked'], SIZE_FACTOR and font scale in the
caller's render() branch. Direct label anchors come from size_guidance_split_labels.py;
place() adjusts only text positions. Scientific coordinates come from load().
"""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager,patheffects
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox,HPacker,TextArea,DrawingArea
WIDTH=237.13594/72.27
SIZE_FACTOR=.65
SHOW_DIRECTION_ARROWS=True  # User-requested trial: False restores the same layout without arrowheads.
LAYOUTS={'stacked':dict(height=251.2/72,axes=[(34,156,196,80),(34,35,196,105)],titles=[(132,245),(132,147)],ylabel=(4,134),xlabel_y=15,legend_y=.6)}
def area(p):return SIZE_FACTOR*.5*(8+4.5*np.sqrt(np.asarray(p)))

def mix(a,b,t):return tuple((1-t)*x+t*y for x,y in zip(to_rgb(a),to_rgb(b)))

def ramp(fam,u,colors,dark):return mix(mix(colors[fam],'white',.62),dark[fam],u) if u<.5 else mix(colors[fam],dark[fam],(u-.5)*2)

def rect(x,y,w,h,height):return [x/(WIDTH*72),y/(height*72),w/(WIDTH*72),h/(height*72)]

def overlaps(boxes,one):
 return np.maximum(0,np.minimum(boxes[:,2],one[2])-np.maximum(boxes[:,0],one[0]))*np.maximum(0,np.minimum(boxes[:,3],one[3])-np.maximum(boxes[:,1],one[1]))

def legend(fig,pf,payload,layout):
 fs=pf.size('legend');pieces=[]
 line=DrawingArea(12,fs,0,0);line.add_artist(Line2D([1,11],[fs/2,fs/2],color='#222222',lw=.9));pieces.append(HPacker(children=[line,TextArea('training',textprops={'size':fs})],align='center',pad=0,sep=2))
 dots=DrawingArea(15,fs,0,0)
 for x,u in [(4,0),(11,1)]:dots.add_artist(Line2D([x],[fs/2],marker='o',ms=3.4,color=ramp('GAT',u,payload['family_colors'],payload['family_dark']),ls=''))
 pieces.append(HPacker(children=[dots,TextArea('later / stronger',textprops={'size':fs})],align='center',pad=0,sep=2))
 size=DrawingArea(17,fs,0,0)
 for x,p in [(4,30),(12,600)]:size.add_artist(Line2D([x],[fs/2],marker='o',ms=np.sqrt(area(p)),color='#8c959f',ls='',mec='none'))
 pieces.append(HPacker(children=[size,TextArea('model size',textprops={'size':fs})],align='center',pad=0,sep=2))
 a=AnchoredOffsetbox(loc='lower center',child=HPacker(children=pieces,align='center',pad=0,sep=8),frameon=False,pad=0,borderpad=0,bbox_to_anchor=(.5,layout['legend_y']/(layout['height']*72)),bbox_transform=fig.transFigure);fig.add_artist(a)

base=SimpleNamespace(WIDTH=WIDTH,area=area,mix=mix,ramp=ramp,rect=rect,overlaps=overlaps,legend=legend)

def place(fig,ax,items,points,radii,obstacles=()):
 fig.canvas.draw();r=fig.canvas.get_renderer();scale=72/fig.dpi;bounds=np.array(ax.get_window_extent().extents)*scale;points=ax.transData.transform(points)*scale
 candidates=[]
 for item in items:
  f=font_manager.FontProperties(family='CMU Serif',size=item['size'],weight='bold' if item['bold'] else 'normal')
  dims=[r.get_text_width_height_descent(line,f,False) for line in item['text'].split('\n')];w=max(z[0] for z in dims)*scale+1.2;h=max(z[1] for z in dims)*scale*len(dims)+1.7
  boxes=[];costs=[];params=[]
  px,py,pha=item.get('preferred',(5,4,'left'))
  for anchor in item['anchors']:
   pt=ax.transData.transform(anchor)*scale
   for ha in ['left','right','center']:
    for ddy in [0,2,-2,4,-4,7,-7,11,-11,16,-16,23,-23]:
     for ddx in [0,2,-2,4,-4,7,-7,11,-11,16,-16,23,-23]:
      dx,dy=px+ddx,py+ddy;x,y=pt+[dx,dy];x0=x if ha=='left' else x-w if ha=='right' else x-w/2;b=np.array([x0,y-h/2,x0+w,y+h/2])
      outside=np.maximum(0,bounds[:2]+.3-b[:2]).sum()+np.maximum(0,b[2:]-bounds[2:]+.3).sum()
      nx=np.clip(points[:,0],b[0]-.2,b[2]+.2);ny=np.clip(points[:,1],b[1]-.2,b[3]+.2);hits=np.count_nonzero(np.hypot(points[:,0]-nx,points[:,1]-ny)<radii+.2)
      reserved=sum(float(overlaps(np.array([b]),reserved)[0]) for reserved in obstacles)
      penalty=outside*20000+hits*90+reserved*1000+.85*np.hypot(ddx,ddy)+.40*np.hypot(dx,dy)+(3 if ha!=pha else 0)
      boxes.append(b);costs.append(penalty);params.append((anchor,dx,dy,ha))
  candidates.append((np.asarray(boxes),np.asarray(costs),params))
 selected=[];indices=[]
 for boxes,cost,params in candidates:
  cost=cost.copy()
  for bb in selected:cost+=base.overlaps(boxes,bb)*2000
  k=int(np.argmin(cost));selected.append(boxes[k]);indices.append(k)
 for _ in range(6):
  for i,(boxes,cost,params) in enumerate(candidates):
   c=cost.copy()
   for j,bb in enumerate(selected):
    if i!=j:c+=base.overlaps(boxes,bb)*2000
   k=int(np.argmin(c));selected[i]=boxes[k];indices[i]=k
 records=[];artists=[]
 for item,(boxes,cost,params),k,bb in zip(items,candidates,indices,selected):
  anchor,dx,dy,ha=params[k]
  arrow=dict(arrowstyle='-',color=item['color'],lw=.34,shrinkA=1,shrinkB=3) if (item.get('leader') or np.hypot(dx,dy)>18) else None
  a=ax.annotate(item['text'],anchor,xytext=(dx,dy),textcoords='offset points',ha=ha,va='center',fontsize=item['size'],fontweight='bold' if item['bold'] else 'normal',color=item['color'],zorder=6,arrowprops=arrow,path_effects=[patheffects.withStroke(linewidth=1.25,foreground='white')],annotation_clip=False)
  artists.append(a);records.append(dict(text=item['text'],anchor=anchor,offset=[dx,dy],ha=ha))
 fig.canvas.draw();actual=[np.array(a.get_window_extent(r).extents)*scale for a in artists]
 # Annotation bounds may include leaders. Text-placement boxes separately measure text-only overlaps.
 clashes=[(items[i]['text'],items[j]['text']) for i in range(len(items)) for j in range(i+1,len(items)) if base.overlaps(np.array([selected[i]]),selected[j])[0]>.25]
 return records,clashes,artists


def direction_arrows(fig,ax,series,payload):
 """One small arrowhead along a measured trail, toward later/stronger settings.
 No new trend or fitted vector is introduced. Skip segments too short to fit
 an arrowhead between their endpoint marker discs.
 """
 from matplotlib.patches import FancyArrowPatch
 fig.canvas.draw();scale=72/fig.dpi;reserved=[];records=[]
 for s in series:
  pts=np.array(s['pts'])
  if len(pts)<2:continue
  xy=ax.transData.transform(pts)*scale;params=s['params'] if isinstance(s['params'],list) else [s['params']]*len(pts);r=np.sqrt(area(params))/2
  candidates=[]
  for i in range(len(pts)-1):
   vec=xy[i+1]-xy[i];length=np.linalg.norm(vec)
   if length<1e-8:continue
   free=length-r[i]-r[i+1]-2
   if free<4.5:continue
   direction=vec/length;tip=xy[i+1]-direction*(r[i+1]+1);tail=tip-direction*min(8,free)
   candidates.append((free,i,tail,tip))
  if not candidates:continue
  _,i,tail,tip=max(candidates,key=lambda c:c[0]);inverse=ax.transData.inverted();start=inverse.transform(tail/scale);end=inverse.transform(tip/scale)
  a=FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=6,linewidth=.75,color=payload['family_dark'][s['fam']],shrinkA=0,shrinkB=0,zorder=4,clip_on=True)
  ax.add_patch(a);fig.canvas.draw();bb=np.array(a.get_window_extent(fig.canvas.get_renderer()).extents)*scale;reserved.append(bb+np.array([-1,-1,1,1]));fig._parts[len(fig.axes)-1].append((a,s['name'],s['kind']))
  records.append({'name':s['name'],'kind':s['kind'],'from_index':int(i),'to_index':int(i+1),'tail_data':start.tolist(),'head_data':end.tolist(),'direction':'toward the next measured later/stronger setting'})
 return reserved,records

def draw(which,p,pf):
 l=LAYOUTS[which];h=l['height'];fig=plt.figure(figsize=(base.WIDTH,h));axes=[];recs=[];clashes=[];raw=[];counts=[];arrow_records=[];fig._parts={};fig._compact_bottom_decoration=[]
 picks=[lambda s:s['kind'] in ['base','train'],lambda s:s['kind'] in ['cfg','truncation','correction','steps']]
 for col,pick in enumerate(picks):
  ax=fig.add_axes(base.rect(*l['axes'][col],h));axes.append(ax);series=[s for s in p['series'] if pick(s)];points=[];radii=[];labels=[];fig._parts[col]=[]
  for s in series:
   artists_before=set(ax.get_children());pts=np.asarray(s['pts']);params=s['params'] if isinstance(s['params'],list) else [s['params']]*len(pts);fam=s['fam'];kind=s['kind']
   if len(pts)>1:ax.plot(pts[:,0],pts[:,1],color=p['family_colors'][fam],lw=.85,ls=(0,(3,1.8)) if kind=='correction' else '-',zorder=1)
   for i,pt in enumerate(pts):
    color=p['family_colors'][fam] if kind=='base' else base.ramp(fam,i/max(1,len(pts)+('base' in s)-1),p['family_colors'],p['family_dark']);size=float(base.area(params[i]));ax.scatter([pt[0]],[pt[1]],s=size,color=color,edgecolor='none',zorder=3 if kind=='base' else 2+1/(1+size/10),clip_on=False);points.append(pt);radii.append(np.sqrt(size)/2)
   if 'base' in s:
    pt=np.array(s['base']);size=float(base.area(s['params']));ax.scatter([pt[0]],[pt[1]],s=size,color=base.ramp(fam,1,p['family_colors'],p['family_dark']),edgecolor='none',zorder=3,clip_on=False);points.append(pt);radii.append(np.sqrt(size)/2)
   raw.append(dict(panel=col,name=s['name'],kind=kind,pts=s['pts'],base=s.get('base')));fig._parts[col].extend((a,s['name'],kind) for a in ax.get_children() if a not in artists_before)
  ax.set_xscale('log');ax.set_xlim(*([.09,900] if which=='stacked' else p['original_xlims'][col]));ax.set_ylim(*p['original_ylims'][col]);ax.grid(alpha=.22,lw=.45);ax.set_axisbelow(True);ax.tick_params(length=2,width=.6,pad=1.4);ax.spines[['top','right']].set_visible(False)
  for sp in ax.spines.values():sp.set_linewidth(.65)
  ax.set_xticks([.1,1,10,100] if which=='stacked' else [.1,10,1000] if col==0 else [.1,10,100]);ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
  if which=='stacked' and col==0:ax.tick_params(labelbottom=False)
  ax.set_yticks([.30,.35,.40] if col==0 else [.25,.35,.45]);ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f'))
  reserved,arrow_info=direction_arrows(fig,ax,series,p) if SHOW_DIRECTION_ARROWS else ([],[])
  arrow_records.append(arrow_info)
  if which=='horizontal' and col==1:
   letters='abcdefg'
   for letter,s in zip(letters,series):
    labels.append(dict(text=letter,anchors=[s['pts'][-1],s['pts'][0]],size=6.1,bold=True,color=p['family_colors'][s['fam']],preferred=(5,4,'left')))
  else:
   title='Training longer & model size' if col==0 else 'Inference tricks'
   for key,value in p['labels'][title].items():
    val='@' in key;bold=key.endswith('#n');model,kind=key.split('#')[0].split('@')[0].split('|');s=next(q for q in series if q['name']==model and q['kind']==kind)
    idx=int(key.split('@')[1]) if val else value[3];txt=s['vals'][idx] if val else s['name'] if bold else s.get('tag','')
    if txt is None:continue
    fs=pf.size('annotation') if bold else pf.size('tick')
    labels.append(dict(text=str(txt).replace('CFG (released)','CFG'),anchors=[s['pts'][idx]],size=fs,bold=bold,color=p['family_dark'][s['fam']],preferred=(value[0]*.85,value[1]*.8,value[2]),leader='leader' in value,series_name=s['name'],series_kind=kind))
  records,cc,label_artists=place(fig,ax,labels,np.asarray(points),np.asarray(radii),reserved);recs.append(records);clashes+=cc;counts.append(len(points));fig._parts[col].extend((artist,item['series_name'],item['series_kind']) for artist,item in zip(label_artists,labels))
  tx,ty=l['titles'][col];title_artist=fig.text(tx/(base.WIDTH*72),ty/(h*72),['(a) Training / size','(b) Inference tricks'][col],ha='center',va='center',fontsize=pf.size('title'),fontweight='bold')
  if col==1:fig._compact_bottom_decoration.append(title_artist)
 x,y=l['ylabel'];fig.text(x/(base.WIDTH*72),y/(h*72),'Distance to NN (DreamSim)',rotation=90,ha='left',va='center',fontsize=pf.size('label'))
 fig.text(.55,l['xlabel_y']/(h*72),'Jacobian energy (median, log)',ha='center',va='center',fontsize=pf.size('label'))
 if which=='horizontal':
  specs=[('a','iMF-B/2: CFG 1–8','iMF'),('b','iMF-XL/2: CFG 1–8','iMF'),('c','GAT-XL/2: ψ 1–0.3','GAT'),('d','SiT-XL/2: correction K 0–4','SiT'),('e','SiT-S/2: steps 5–50','SiT'),('f','SiT-B/2: steps 5–50','SiT'),('g','SiT-XL/2: CFG 1–4','SiT')]
  # A separate compact series key preserves every model and setting range without crowding the data.
  for j,(letter,text,fam) in enumerate(specs):
   x=14 if j<4 else 126;y=49-(j if j<4 else j-4)*10
   fig.text(x/(base.WIDTH*72),y/(h*72),letter,fontsize=5.9,fontweight='bold',color=p['family_colors'][fam],ha='left',va='center');fig.text((x+9)/(base.WIDTH*72),y/(h*72),text,fontsize=5.5,color=p['family_dark'][fam],ha='left',va='center')
 base.legend(fig,pf,p,l);fig.canvas.draw()
 fig._compact_validation={'direction_arrows':arrow_records,'font_roles_pt':{k:pf.size(k) for k in ['title','label','tick','legend','annotation']},'model_label_pt':pf.size('annotation'),'setting_label_pt':pf.size('tick'),'point_counts':counts,'height_inches':h,'width_inches':base.WIDTH,'label_overlap_pairs':clashes,'labels':recs,'plotted_series':raw}
 return fig

def render(series,labels,colors,dark,pf):
 payload={'series':series,'labels':labels,'family_colors':colors,'family_dark':dark,'original_xlims':[[.06,2200],[.09,900]],'original_ylims':[[.285,.43],[.205,.475]]}
 plt.rcParams.update({'text.color':'black','axes.labelcolor':'black','axes.edgecolor':'black','xtick.color':'black','ytick.color':'black'})
 return draw('stacked',payload,pf)
