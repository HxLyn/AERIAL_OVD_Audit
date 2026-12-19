from design import *
def win(x):
    return np.argmax(x>=np.max(x,axis=-1,keepdims=True)-1e-10,axis=-1)
def ap(split,k,m,q):
    p=getfile(split,k,m,q);return np.load(p)['ap'][:1 if split=='dev' else 2001]
def cube(split,m,q):
    return np.stack([ap(split,k,m,q) for k in MODELS],-1)
def lock():
    plan=verify();files={f:h for f,h in plan['reuse'].items() if '/dev/' in f}
    for k,mode in plan['tasks']:
        for ext in ['.ok','.ap.npz','.score.json']:
            p=dest('dev',k,mode).with_suffix(ext);files[str(p)]=sha(p)
    groups={k:v for k,v in plan['groups'].items() if k!='full'}
    ref=np.stack([np.load(legacy('dev',k,'ref','full'))['ap'][0] for k in MODELS],-1)
    global_ref=int(win(ref.mean(0)));decisions={}
    for m in MODES:
        dev=np.stack([cube('dev',m,q)[0,np.array(ids)-1].mean(0) for q,ids in groups.items()])
        full=np.stack([cube('dev',m,'full')[0,np.array(ids)-1].mean(0) for ids in groups.values()])
        for query,x in [('short',dev),('full',full)]:
            fixed=int(win(x.mean(0)));geometry_fixed=int(win(cube('dev',m,'full')[0].mean(0)))
            ordered=np.sort(x,axis=-1)
            decisions[m+'_'+query]=dict(chosen=win(x).tolist(),aggregate_default=fixed,geometry_full_default=geometry_fixed,
                global800_default=global_ref,dev_scores=x.tolist(),margins=(ordered[:,-1]-ordered[:,-2]).tolist())
    for f in ['PLAN.json','EXECUTION.json']:files[str(A/f)]=sha(A/f)
    save(A/'dev_lock.json',dict(at=now(),decisions=decisions,files=files))
    (A/'dev_lock.sha256').write_text(sha(A/'dev_lock.json'))
    print(now(),'DEVELOPMENT_LOCKED',flush=True)
def est(x):
    return dict(point=float(x[0]),ci95=np.quantile(x[1:],[.025,.975]).tolist())
def summarize():
    plan=verify();locked=read(A/'dev_lock.json');groups={k:v for k,v in plan['groups'].items() if k!='full'}
    curves={};rows={};perlist={}
    for m in MODES:
        for query in ['full','short']:
            key=m+'_'+query;d=locked['decisions'][key];xs=[]
            for q,ids in groups.items():
                x=cube('test',m,'full' if query=='full' else q)[:,np.array(ids)-1].mean(1);xs.append(x)
            x=np.stack(xs,1);ch=np.array(d['chosen']);selected=x[:,np.arange(12),ch]
            arrays=dict(selected=selected)
            for ref in ['global800_default','geometry_full_default','aggregate_default']:
                f=x[:,:,d[ref]];arrays['gain_vs_'+ref]=selected-f;arrays['fixed_'+ref]=f
            curves[key]=arrays
            rows[key]=dict(choices=[MODELS[i] for i in ch],defaults={ref:MODELS[d[ref]] for ref in ['global800_default','geometry_full_default','aggregate_default']},
                summaries={s:{k:est(v[:,ii].mean(1)) for k,v in arrays.items()} for s,ii in [('all12',np.arange(12)),('original4',np.arange(4)),('additional8',np.arange(4,12))]})
            perlist[key]={q:{k:est(v[:,i]) for k,v in arrays.items()} for i,q in enumerate(groups)}
    contrasts={}
    for m in MODES:
        for metric in curves[m+'_full']:
            contrasts[m+'_short_minus_full_'+metric]=est((curves[m+'_short'][metric]-curves[m+'_full'][metric]).mean(1))
    for m in ['native400','lowres800']:
        for query in ['full','short']:
            for metric in curves[m+'_'+query]:
                contrasts[m+'_minus_padded_'+query+'_'+metric]=est((curves[m+'_'+query][metric]-curves['padded_'+query][metric]).mean(1))
        for metric in curves[m+'_full']:
            v=curves[m+'_short'][metric]-curves[m+'_full'][metric]-curves['padded_short'][metric]+curves['padded_full'][metric]
            contrasts[m+'_prompt_geometry_interaction_'+metric]=est(v.mean(1))
    save(A/'RESULTS.json',dict(at=now(),scope=plan['scope'],groups=groups,cells=rows,per_inventory=perlist,contrasts=contrasts,
        intervals='2000 paired image-group resamples, conditional on these inventories and frozen development choices. No multiple-comparison adjustment.'))
    np.savez_compressed(A/'curves.npz',**{cell+'__'+key:v for cell,vals in curves.items() for key,v in vals.items()})
    save(A/'COMPLETE.json',dict(at=now(),result_sha256=sha(A/'RESULTS.json'),curves_sha256=sha(A/'curves.npz')))
    print(now(),'COMPLETE',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:summarize()

