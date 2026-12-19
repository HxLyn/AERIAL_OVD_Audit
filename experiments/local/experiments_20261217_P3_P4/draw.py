from pathlib import Path
import os, csv, sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
os.chdir(Path(__file__).resolve().parent)
mpl.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#c3ced5','text.color':'#132e42','axes.labelcolor':'#132e42','xtick.color':'#405e70','ytick.color':'#132e42'})
rows=list(csv.DictReader(open('contrasts.csv')));data={(r['set'],r['comparison'],r['seed']):r for r in rows if r['metric']=='J800'}
blue='#166796';orange='#b64f25';teal='#097563';ink='#183649'

def plot(ax,items,title,xlab,xlim=None):
    ax.set_title(title,loc='left',pad=12,fontsize=10,fontweight='bold',color=ink);ax.grid(axis='x',color='#e3e8eb',lw=.7);ax.set_axisbelow(True)
    ax.axvline(0,c='#80909d',lw=.9);ax.set_xlabel(xlab,labelpad=7);labels=[]
    for i,(group,k,txt,col) in enumerate(items):
        r=data[group,k,'mean'];x=float(r['estimate']);labels.append(txt)
        if r['lo']:
            ax.plot([float(r['lo']),float(r['hi'])],[i,i],color=col,lw=1.7,solid_capstyle='round')
        ax.plot(x,i,'o',mfc=col if r['lo'] else 'white',mec=col,ms=6,mew=1.4)
        for seed,off,mark in [('1',-.20,'^'),('2',.20,'v')]:
            ax.plot(float(data[group,k,seed]['estimate']),i+off,mark,ms=4.4,c=col,alpha=.78,mew=0)
        ax.text(1.025,i,f'{x:+.2f}',ha='left',va='center',transform=ax.get_yaxis_transform(),fontsize=8.5,color=col)
    ax.tick_params(axis='y',length=0,pad=6);ax.set_yticks(range(len(labels)),labels);ax.set_ylim(len(labels)-.45,-.55)
    if xlim:ax.set_xlim(*xlim)

def footer(fig,tag):
    def symbol(m,face=ink):return Line2D([],[],marker=m,ls='none',mec=ink,mfc=face,ms=5)
    items=[symbol('^'),symbol('v'),Line2D([],[],lw=1.6,color=ink,marker='o',ms=5),symbol('o','white')]
    fig.legend(items,['Seed 1','Seed 2','Mean and central 95% range','Mean only (<1,900 complete draws)'],loc='lower center',ncols=4,frameon=False,fontsize=8,columnspacing=1.6,handletextpad=.6,bbox_to_anchor=(.5,.005))
    for ext in ['pdf','png']:fig.savefig(tag+'.'+ext,dpi=200,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9.1,4.35));fig.subplots_adjust(left=.133,right=.925,wspace=.66,bottom=.24,top=.88)
plot(axes[0],[('C9',k,l,blue) for k,l in [('fine','Fine'),('mid','Middle'),('coarse','Coarse'),('coarse-fine','Coarse - fine'),('linked','Linked'),('missing','Unlinked'),('linked-missing','Link contrast')]],'a   GSD and linkage  /  9 classes','Gap shift or contrast (AP points)',(-2.6,5.6))
plot(axes[1],[('C8',k+'_'+s,k.title()+' / '+s,teal if s=='low' else orange) for k in ['fine','mid','coarse'] for s in ['low','high']],'b   Density within GSD  /  8 classes','Gap shift (AP points)',(-.4,8.1))
footer(fig,'gsd_density')
if '--p4' in sys.argv:
    fig,axes=plt.subplots(1,2,figsize=(9.1,3.65));fig.subplots_adjust(left=.13,right=.92,wspace=.6,bottom=.29,top=.865)
    axislabel='Gap shift or contrast (AP points)'
    plot(axes[0],[('SM',k,l,blue) for k,l in [('S','Small'),('M','Medium'),('S-M','Small - med.')]],'a   Primary comparison  /  12 classes',axislabel)
    plot(axes[1],[('SML',k,l,teal) for k,l in [('S','Small'),('M','Medium'),('L','Large'),('S-L','Small - large')]],'b   Three-bin overlap  /  7 classes',axislabel)
    footer(fig,'object_size')
