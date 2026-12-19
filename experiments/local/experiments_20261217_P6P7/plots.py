from analyze import ROOT,P8,np,csv,sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.7,'axes.titlesize':10.3,'axes.titleweight':'bold','axes.titlepad':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#243340','text.color':'#192d3d','xtick.color':'#344a59','ytick.color':'#344a59','xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'pdf.fonttype':42,'ps.fonttype':42,'legend.frameon':False})
blue='#176192';orange='#bc4a20';teal='#16836f';dark='#192d3d';slate='#4c6271';gray='#dee5ea';col=[blue,orange];markers=['o','D']
def readrows(folder,key):
 with (folder/'results'/(key+'.csv')).open() as f:return list(csv.DictReader(f))
def save(f,folder,name):
 for ext in ('pdf','png'):f.savefig(folder/'results'/(name+'.'+ext),dpi=230,bbox_inches='tight',pad_inches=.13,facecolor='white')
 plt.close(f)
def array(rows,k):return np.asarray([float(x[k]) for x in rows])
def curves(vis):
 root=P8 if vis else ROOT;n=10 if vis else 20;rows=readrows(root,'sizes');rows=[x for x in rows if x['scale']=='400'];fig,ax=plt.subplots(1,2,figsize=(8.15,3.08));fig.subplots_adjust(wspace=.29,bottom=.23,top=.78)
 for i,a in enumerate(ax):
  a.set_title(['a   Gain from development-set selection','b   Opportunity on the observed test set'][i],loc='left');a.set_xlabel('Number of categories, $k$');a.set_ylabel(['Mean test gain $B$ (AP)','Mean opportunity $O$ (AP)'][i]);a.grid(axis='y',color=gray,lw=.62);a.axhline(0,color='#73818c',lw=.8);a.axvline(5,color=slate,ls=':',lw=1);a.set_xlim(.65,n+.35);a.set_xticks(range(1,11) if vis else [1,3,5,7,9,11,13,15,17,20]);a.ticklabel_format(style='plain',axis='y')
  for j in (0,1):
   sub=[x for x in rows if int(x['pool'])==j+3];k=array(sub,'k');v=array(sub,['B','O'][i]);assert i==0 or np.max(np.diff(v))<1.e-9
   if i==0 and sub[0]['B_lo']:a.fill_between(k,array(sub,'B_lo'),array(sub,'B_hi'),color=col[j],alpha=.15,lw=0)
   a.plot(k,v,marker=markers[j],ms=3.35,lw=1.4,color=col[j],markeredgewidth=.43,mec='white',zorder=4-j,ls=['-','--'][j],label=['Three candidates','Four candidates (with ITC-OVAD)'][j]);a.plot(5,v[4],marker=markers[j],ms=5.5,color=col[j],mec='white',mew=.5,zorder=6-j)
 if vis:
  fig.subplots_adjust(bottom=.34);fig.legend(*ax[1].get_legend_handles_labels(),loc='lower center',ncol=2,fontsize=8.2,handlelength=2.5)
 else:ax[1].legend(loc='upper right',fontsize=7.7,handlelength=2.5)
 save(fig,root,'inventory_curves')
def dior():
 curves(False);rows=[x for x in readrows(ROOT,'decomposition') if x['scale']=='400'];fig,(a,b)=plt.subplots(1,2,figsize=(8.35,3.0),gridspec_kw={'width_ratios':[.9,1.11]});fig.subplots_adjust(wspace=.42,bottom=.26,top=.83)
 a.set_title('a   What did switching deliver?',loc='left');b.set_title('b   Where did regret arise?',loc='left')
 for i,axis in enumerate([a,b]):
  axis.grid(axis='x',color=gray,lw=.7);axis.set_yticks([1,0],['Three','Four']);axis.set_ylabel('Candidates');axis.set_ylim(-.45,1.45);axis.axvline(0,lw=.8,color=slate);axis.set_xlabel(['Mean contribution to gain (AP)','Mean contribution to regret (AP)'][i])
 for i,r in enumerate(rows):
  y=1-i;pos,neg=float(r['positive']),-float(r['harm_loss']);net=float(r['B']);left=0
  for val,c in [(neg,orange),(pos,teal)]:a.barh(y,val,height=.40,color=c);a.text(val+.016*np.sign(val),y,f'{val:+.3f}'.replace('-','−'),color=c,ha='left' if val>0 else 'right',va='center',fontsize=8)
  a.plot([float(r['B_lo']),float(r['B_hi'])],[y-.31]*2,color=dark,lw=1.1);a.plot(net,y-.31,'D',color=dark,ms=4)
  for key,c in zip(['harm_loss','miss_no_switch','shortfall_switched'],[orange,blue,'#86bdce']):
   v=float(r[key]);b.barh(y,v,left=left,height=.40,color=c)
   if v>.1:b.text(left+v/2,y,f'{v:.3f}',ha='center',va='center',color=dark if key=='shortfall_switched' else 'white',fontsize=8)
   left+=v
  b.text(left+.015,y,f'{left:.3f}',va='center',color=dark,fontsize=8.1)
 a.set_xlim(-.70,.45);b.set_xlim(0,.97);a.set_xticks([-.6,-.4,-.2,0,.2,.4]);b.set_xticks([0,.2,.4,.6,.8]);fig.legend(handles=[Patch(color=orange,label='Harmful switch'),Patch(color=teal,label='Beneficial switch'),Line2D([],[],marker='D',ms=4,lw=1,color=dark,label='Net gain (95% interval)'),Patch(color=blue,label='Missed by staying'),Patch(color='#86bdce',label='Shortfall after switching')],loc='lower center',ncol=5,handlelength=1.1,columnspacing=1.4,fontsize=7.6);save(fig,ROOT,'selection_breakdown')
if __name__=='__main__':
 if sys.argv[1]=='DIOR':dior()
 else:curves(True)
