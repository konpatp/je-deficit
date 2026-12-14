"""Low-JE SLERP images only,two rows labeled w1 and w8;current example:leopard."""
from pathlib import Path
import argparse,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import cfg_figure_style as style

ROOT=Path(__file__).resolve().parent
STEM='cfg-lowje-interpolation'
ROW_WEIGHTS=(1,8)
INDICES=[0,2,5,7,9,11,14,16]  # Eight near-uniform saved positions;all17 inputs are bundled
EDGE_IN=.004
GAP_IN=.004
ROW_GAP_IN=.012
LABEL_PT=7.0
PREVIEW_DPI=1200

def render(data,base,out):
    pf=style.setup();columns=len(INDICES);tile=(pf.COLUMN_IN-2*EDGE_IN-GAP_IN*(columns-1))/columns;height=2*tile+ROW_GAP_IN+2*EDGE_IN
    fig=plt.figure(figsize=(pf.COLUMN_IN,height))
    for row,w in enumerate(ROW_WEIGHTS):
        y=EDGE_IN+(1-row)*(tile+ROW_GAP_IN)
        for col,index in enumerate(INDICES):
            file=data['rows'][str(w)][index]
            x=EDGE_IN+col*(tile+GAP_IN);ax=fig.add_axes([x/pf.COLUMN_IN,y/height,tile/pf.COLUMN_IN,tile/height])
            # PDF/SVG backends embed the original pixels without resampling.
            # 'nearest' would render each256px image at the figure's default
            # screen DPI before embedding,which previously reduced it to31px.
            ax.imshow(Image.open(base/file),interpolation='none',resample=False);ax.set_axis_off()
        fig.text((EDGE_IN+.012)/pf.COLUMN_IN,(y+tile-.012)/height,rf'$w={w}$',ha='left',va='top',fontsize=LABEL_PT,zorder=30,bbox=dict(facecolor='white',edgecolor='none',alpha=.88,pad=.6))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pf.save(fig,out/(STEM+'.pdf'),dpi=PREVIEW_DPI)
    fig.savefig(out/(STEM+'.svg'),dpi=PREVIEW_DPI,metadata={'Date':None})
    fig.savefig(out/(STEM+'.png'),dpi=PREVIEW_DPI)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'data/cfg-lowje-interpolation.json');p.add_argument('--output',type=Path,required=True);a=p.parse_args();render(json.loads(a.data.read_text()),a.data.parent,a.output)
if __name__=='__main__':main()
