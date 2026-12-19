"""Render source-image comparisons. The optional input is a private evidence directory.
See REPRODUCE.md. The shipped vector panels suffice for manuscript compilation.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from PIL import Image
from case_metrics import annotate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/cases'
FIGS = ROOT/'revised/figures'
INK, MUTED, RULE = '#152e40', '#435e70', '#a5b8c2'
HIT, ERR, ANNO = '#39ffdc', '#ff7647', '#ffe96e'
STYLE = {'font.family':'DejaVu Sans', 'pdf.fonttype':42, 'svg.fonttype':'none',
         'text.color': INK, 'font.size':10, 'axes.unicode_minus':True}
SHA = lambda x:hashlib.sha256(x).hexdigest()

def load_inputs(folder, name, meta):
    path = folder/name
    boxes = json.loads((path/'boxes.json').read_bytes())
    for item, row in zip(meta['examples'], boxes, strict=True):
        assert row['image'] == item['image'] and len(row['gt']) == meta['top']
        f = path/item['image']
        assert SHA(f.read_bytes()) == item['file_sha256']
        with Image.open(f) as im:
            im = im.convert('RGB').crop(item['crop'])
        assert SHA(im.tobytes()) == item['crop_rgb_sha256']
        results = annotate(row)
        for key, v in results.items():
            checks = item['check'][key]
            assert v['hits'] == checks['hits']
            np.testing.assert_allclose([x['iou'] for x in v['pred']], checks['ious'],
                                       rtol=0, atol=5.01e-7)
            assert [x['hit'] for x in v['pred']] == checks['matched']
        yield item, row['gt'], im, results

def frame(ax, xywh, color, ls='solid', thickness=1.38):
    x,y,w,h = xywh
    patch = Rectangle((x,y),w,h,edgecolor=color,linestyle=ls,lw=thickness,facecolor='none',
                      zorder=3, joinstyle='miter')
    patch.set_path_effects([pe.Stroke(linewidth=thickness+1.6,foreground='#000000',
                                      alpha=.77), pe.Normal()])
    ax.add_patch(patch)

def comparison(folder, output, name, meta):
    dota = name == 'dota'
    rows = list(load_inputs(folder, name, meta))
    labels = {'dota':['D0','D1','D0','D1'], 'dior':['L-ft','ZS'],
              'visdrone':['YOLO-World','ITC-OVAD']}[name]
    n = len(labels)+1
    side = 98 if dota else 150
    gap, groupgap = 5,11
    pos = [0]+[side + groupgap + i*(side+gap) + (groupgap-gap if dota and i>=2 else 0)
                for i in range(n-1)]
    width = pos[-1]+side
    top = 42 if dota else 21
    below, middle, footer = 18,6,23
    height = top + 2*(side+below)+middle+footer
    fig = plt.figure(figsize=(width/72,height/72),dpi=140)
    def label(x,y,t,fs=10,bold=False,color=INK,ha='center'):
        fig.text(x/width,1-y/height,t,ha=ha,va='center',fontsize=fs,color=color,
                 weight='bold' if bold else 'normal')
    def rule(a,b,y,col=RULE,dash='solid',lw=.7):
        fig.add_artist(Line2D([a/width,b/width],[1-y/height]*2,transform=fig.transFigure,
                              color=col,lw=lw,ls=dash,solid_capstyle='butt'))
    if dota:
        for i,k in [(1,'800 px'),(3,'1280 px')]:
            label((pos[i]+pos[i+1]+side)/2,8,k,11,True)
            rule(pos[i],pos[i+1]+side,19)
    for x,key in zip(pos,['Annotation']+labels):
        label(x+side/2,top-11,key,10.8,True)
    for r,(item,gt,im,results) in enumerate(rows):
        topedge=top+r*(side+below+middle)
        x1,y1,x2,y2=item['crop']
        for j,x in enumerate(pos):
            ax=fig.add_axes([x/width,1-(topedge+side)/height,side/width,side/height])
            ax.imshow(im,extent=[x1,x2,y2,y1],interpolation='none',origin='upper')
            ax.set_xlim(x1,x2)
            ax.set_ylim(y2,y1)
            ax.set_axis_off()
            if j==0:
                for g in gt:
                    frame(ax,g,ANNO)
                caption='('+('ab'[r])+')  '+(Path(item['image']).stem if name!='visdrone'
                                             else ('Van 1' if r==0 else 'Van 2'))
                color=INK
            else:
                output0=results[meta['labels'][j-1]]
                for box in output0['pred']:
                    frame(ax,box['box'],HIT if box['hit'] else ERR,
                          'solid' if box['hit'] else (0,(3,1.4)),1.55)
                if dota:
                    caption=f"{output0['hits']} of 2"
                    color=INK
                else:
                    caption=f"IoU {output0['pred'][0]['iou']:.2f}"
                    color='#006b5d' if output0['hits'] else '#a23c16'
            label(x+side/2,topedge+side+9,caption,9.3 if dota else 10.4,
                  bold=(j==0),color=color)
    rule(0,width,height-20)
    keys=[('Annotation',ANNO,'solid'),('Matched',HIT,'solid'),('Unmatched',ERR,(0,(3,1.4)))]
    for idx,(title,col,sty) in enumerate(keys):
        x=width/2+(idx-1)*116-40
        rule(x,x+17,height-8,'#071522',sty,3.2)
        rule(x,x+17,height-8,col,sty,1.75)
        label(x+24,height-8,title,9.8,ha='left')
    output.mkdir(exist_ok=True,parents=True)
    fig.savefig(output/(name+'_detections.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    print(name,'checks passed and figure rendered')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('inputs',type=Path)
    ap.add_argument('--out',type=Path,default=FIGS)
    opts=ap.parse_args()
    manifest=json.loads((DATA/'manifest.json').read_bytes())
    with mpl.rc_context(STYLE):
        for name,meta in manifest.items():
            comparison(opts.inputs,opts.out,name,meta)
