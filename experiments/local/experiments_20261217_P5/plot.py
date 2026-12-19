import numpy as np,csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#94A3B8','axes.labelcolor':'#24374a','text.color':'#172c3d','xtick.color':'#44586b','ytick.color':'#44586b','pdf.fonttype':42})
r=list(csv.DictReader(open('summary.csv')))
def val(key,i=0):return np.array([float(t[key] or 'nan') for t in r[i::2]])
f,ax=plt.subplots(1,3,figsize=(11,3.6));f.subplots_adjust(left=.07,right=.99,bottom=.245,top=.83,wspace=.34)
x=np.arange(5);teal='#007c79';brick='#b44a32';gray='#68798c'
for a,title in zip(ax,['a   Test gain over Global','b   Harmful switches','c   Task coverage']):
    a.set_title(title,loc='left',pad=11,fontsize=11,weight='bold');a.grid(axis='y',color='#dce3e8',lw=.65);a.set_axisbelow(True);a.set_xticks(x,['50','100','200','400','586']);a.set_xlim(-.28,4.29);a.tick_params(length=2)
ax[0].axhline(0,color=gray,lw=.8);ax[0].set_ylabel('Mean gain (AP points)');ax[1].set_ylabel('Harmful / switched (%)');ax[2].set_ylabel('Eligible / all tasks (%)')
for i,col,m,name in [(0,brick,'o','Task-aware'),(1,teal,'s','Conservative')]:
    g=val('gain',i);ax[0].plot(x,g,color=col,marker=m,ms=5,label=name);ax[0].vlines(x[:-1],val('q025',i)[:-1],val('q975',i)[:-1],color=col,lw=1.4);ax[1].plot(x,val('harm_switched',i)*100,color=col,marker=m,ms=5)
ax[0].set_ylim(-2.3,.18);ax[0].legend(frameon=False,loc='lower right',fontsize=8)
for a in ax[1:]:a.set_ylim(-3,105)
ax[2].plot(x,val('covered')*100,color=brick,marker='o',ms=5,label='All five labels present');ax[2].plot(x,val('eligible')*100,color=teal,marker='s',fillstyle='none',ms=7,ls='--',label='Bootstrap support');ax[2].legend(frameon=False,loc='lower right',fontsize=8)
f.text(.51,.111,'Development images per draw',ha='center',fontsize=10);f.text(.51,.032,'DIOR, 400 px content. Bars show the central 95% of 500 development draws. The full set (586) gives one fixed reference.',ha='center',fontsize=8,color='#44586b')
f.savefig('sensitivity.pdf');f.savefig('sensitivity.png',dpi=165)
