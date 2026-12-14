"""Use the manuscript's current shared font roles and bundled CMU fonts."""
from pathlib import Path
import importlib.util
import matplotlib as mpl
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parent

def setup():
    for p in (ROOT/'fonts').glob('*.otf'):font_manager.fontManager.addfont(str(p))
    tools=ROOT.parent/'tools'/'paper_fonts.py'
    spec=importlib.util.spec_from_file_location('paper_fonts',tools)
    pf=importlib.util.module_from_spec(spec);spec.loader.exec_module(pf);pf.setup()
    mpl.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.6,'axes.edgecolor':'#777777','axes.labelcolor':'#1B2030',
        'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.3,'ytick.major.size':2.3,
        'xtick.color':'#4A5364','ytick.color':'#4A5364','grid.color':'#E2E6EE',
        'grid.linewidth':.45,'axes.axisbelow':True,'svg.hashsalt':'cfg-paper-20261116',
        'savefig.facecolor':'white'})
    return pf

def save(fig,out,stem,pf):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pf.save(fig,out/(stem+'.pdf'),dpi=600)
    fig.savefig(out/(stem+'.svg'),dpi=600,metadata={'Date':None})
    fig.savefig(out/(stem+'.png'),dpi=600)
