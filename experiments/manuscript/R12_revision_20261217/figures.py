import csv, json, itertools,shutil
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
p=Path(__file__).resolve().parents[1];r=p/'revised';f=r/'figures';d=p/'data';d.mkdir(exist_ok=True)
def read(path):
 with (d/path).open(encoding='utf-8-sig') as file:return list(csv.DictReader(file))
data=read('per_class.csv');primary=json.loads((d/'analysis.json').read_text())['primary'];a=read('by_class.csv')
rows=[q for q in read('scale.csv') if q['cap']=='100'];tbl=[];absolute=[]
yolo=read('yolo.csv');ys=['20261030','20261031','equal_mean']
for c in ('C16','C18'):
 for family in ('DINO','YOLO'):
  for i,t in enumerate(['1','2','mean']):
   if family=='DINO':
    z=[q for q in rows if q['classes']==c and q['seed']==t]
    w={q['metric']:float(q['gap']) for q in z};j=next(q for q in z if q['metric']=='J800')
    perf={m:[float(next(q[m] for q in z if q['metric']=='G'+x)) for x in ('640','800','1280')] for m in ('D0','D1')}
   else:
    z=[q for q in yolo if q['classes']==c and q['seed']==ys[i]]
    w={q['metric']:float(q['value']) for q in z};w['J800']=w['J'];j=next(q for q in z if q['metric']=='J')
    perf={m:[w[m+'_'+x] for x in ('640','800','1280')] for m in ('Y640','Y960')}
   if c=='C16':
    for m,v in perf.items():absolute.append(m+' & '+t+' & '+' & '.join('%.3f'%x for x in v)+r' & $%+.3f$\\'%(v[2]-v[1]))
   assert abs(w['G1280']-w['G800']-w['J800'])<1e-8
   rng=('$[%+.3f,%+.3f]$'%(float(j['lo']),float(j['hi']))) if int(j['valid'])>=1900 else '---'
   tbl.append(c+' & '+family+' '+t+' & '+' & '.join('$%+.3f$'%w[k] for k in ['G640','G800','G1280','J800'])+' & '+rng+r'\\')
 if c=='C16':tbl.append(r'\midrule')
(r/'absolute.tex').write_text('\n'.join(absolute)+'\n')
(r/'scale.tex').write_text('\n'.join(tbl)+'\n')
blue='#145878';red='#B64C26';ink='#192F40';green='#00796F';gray='#D5DFE3';mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':gray,'text.color':ink,'axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink,'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlesize':10.5})
def save(fig,name):
 fig.savefig(f/(name+'.pdf'),bbox_inches='tight',pad_inches=.05);fig.savefig(p/(name+'.png'),bbox_inches='tight',pad_inches=.05,dpi=145)
def style(ax):
 ax.grid(axis='y',color=gray,linewidth=.55);ax.set_axisbelow(True);ax.tick_params(length=0,pad=5);ax.axhline(0,color=ink,lw=.8)
fig,(left,right,b)=plt.subplots(1,3,figsize=(8.6,3.08),gridspec_kw={'width_ratios':[1,1,1.4]});fig.subplots_adjust(wspace=.4)
yclass=read('yolo_classes.csv')
for ax,dataset,title in [(left,a,'(a)  Grounding DINO'),(right,yclass,'(b)  YOLO-World')]:
 for i,t in enumerate(['1','2']):
  z=[q for q in dataset if q['seed']==t and q['cap']=='100' and q['C16']=='1'] if ax==left else [q for q in dataset if q['seed']==ys[i] and q['category'] not in ('container crane','helipad')]
  v=np.array([[float(q[k]) for k in ['G800','G1280']] for q in z]);assert (v[:,1]>v[:,0]).all() and len(v)==16
  ax.plot([0,1],v.T,color='#c7d3db',lw=.92,alpha=.85,zorder=1);ax.plot([0,1],v.mean(0),marker=['o','s'][i],ls=['-','--'][i],color=[blue,red][i],lw=1.7,label='Seed '+t,zorder=3)
 style(ax);ax.set(xticks=[0,1],xticklabels=['800','1280'],xlabel='Input side (px)',xlim=(-.12,1.12));ax.set_title(title,loc='left',pad=10)
left.set_ylabel('AP gap (points)');left.legend(frameon=False,fontsize=8.8,loc='upper left')
for val,col,label,marker in [('D0',blue,'D0','o'),('D1',red,'D1','s'),('Y640',green,'Y640','^'),('Y960','#794A8A','Y960','D')]:
 x=[640,800,1280];v=[float(next(q[val] for q in rows if q['metric']=='G'+str(k) and q['seed']=='mean' and q['classes']=='C16')) if val.startswith('D') else float(next(q['value'] for q in yolo if q['classes']=='C16' and q['seed']=='equal_mean' and q['metric']==val+'_'+str(k))) for k in x];b.plot(x,v,color=col,lw=1.65,marker=marker,ms=5);b.text(1310,v[-1],label,va='center',color=col,fontweight='bold',fontsize=9)
b.grid(axis='y',color=gray,lw=.6);b.tick_params(length=0,pad=5);b.set(xticks=x,xlim=(600,1570),ylim=(34,54),yticks=[35,40,45,50],ylabel='Mean AP',xlabel='Input side (px)');b.set_title('(c)  Absolute performance',loc='left',pad=10);save(fig,'scale')
Q=np.array(list(itertools.combinations(range(20),5))); v=[]
for s in ['dev','test']:
 z=sorted([row for row in data if row['split']==s and row['content']=='400'],key=lambda q:int(q['category_id']));v.append(np.array([float(q['ZS'])-float(q['L-ft']) for q in z])[Q].mean(1))
x,y=v;keep=x>0;assert keep.sum()==3479 and sum(y[keep]<0)==2919 and abs(y[keep].sum()/len(Q)-primary['gain'])<1e-10
fig,(ax,b)=plt.subplots(1,2,figsize=(7.5,3.25),gridspec_kw={'width_ratios':[1.05,1]});fig.subplots_adjust(wspace=.38)
style(ax);ax.set_title('(a)  The same 3,479 switches',loc='left',pad=10)
for ids,col in [(keep&(y<0),red),(keep&(y>0),green)]:ax.scatter(x[ids],y[ids],s=5,alpha=.46,color=col,edgecolors='none',rasterized=False)
ax.set_ylim(-8.2,4.2);ax.set(xlabel='Development gain (AP points)',ylabel='Test gain (AP points)',xlim=(-.15,x[keep].max()+.4));ax.text(.97,.92,'560 gains',transform=ax.transAxes,color=green,ha='right',fontweight='bold');ax.text(.97,.08,'2,919 losses',transform=ax.transAxes,color=red,ha='right',fontweight='bold')
style(b); b.set_title('(b)  All 15,504 inventories',loc='left',pad=10);vals=[x[keep].sum()/len(Q),primary['gain']];assert abs(vals[0]-.272229)<1e-6
b.bar([0,1],vals,color=[blue,red],width=.58);b.plot([1,1],primary['ci95'],color=ink,lw=1.6);b.plot([1,1],primary['ci95'],'_',color=ink,ms=10);b.set(xticks=[0,1],xticklabels=['Development','Held-out test'],ylabel='Mean gain (AP points)',ylim=(-.65,.43),xlim=(-.6,1.6));b.text(0,.305,'%+.3f'%vals[0],ha='center',color=blue,fontweight='bold');b.text(1,-.585,'%+.3f'%vals[1],ha='center',color=red,fontweight='bold');save(fig,'value')
print('Gains verified',vals,'Test conditional',y[keep].mean());print('x/y limits',x[keep].max(),y[keep].min(),y[keep].max());print([row['category'] for row in z]);



fig,axes=plt.subplots(1,2,figsize=(7.45,3.22),gridspec_kw={'width_ratios':[1.27,1]})
fig.subplots_adjust(wspace=.26,bottom=.23,top=.87)
for ax,dataset,title,K in zip(axes,['P6P7','P8'],['(a)  DIOR','(b)  VisDrone'],[20,10]):
 z=read(dataset+'/sizes.csv');style(ax);ax.set_title(title,loc='left',pad=9)
 ax.axvline(5,color='#94a4ad',ls=':',lw=1.1)
 for pool,col,marker,ls in [('3',blue,'o','--'),('4',red,'s','-')]:
  x,v,lo,hi=np.array([[float(row[k]) for k in ['k','B','B_lo','B_hi']] for row in z if row['pool']==pool and row['scale']=='400']).T
  ax.fill_between(x,lo,hi,color=col,alpha=.16,linewidth=0)
  ax.plot(x,v,color=col,lw=1.4,ls=ls,marker=marker,ms=3.6,markerfacecolor='white' if pool=='3' else col,label=pool+' candidates')
 ax.set(xticks=[1,5,10,15,20] if K==20 else [1,3,5,7,10],xlabel='Categories per inventory',xlim=(.5,K+.5))
 if K==20:ax.set_ylabel('Mean test gain (AP points)');ax.legend(loc='upper right',frameon=False,fontsize=8.7)
 else:ax.set_ylim(-.06,.72);ax.annotate('+0.010',xy=(5,.01015),xytext=(5.45,.24),color=red,arrowprops=dict(arrowstyle='->',color=red,lw=.95))
save(fig,'inventory')
