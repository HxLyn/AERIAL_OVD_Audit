"""R14 crossed DIOR diagnostic. Existing DIOR splits are already observed."""
from pathlib import Path as P
import os, sys, json, hashlib, time, subprocess, copy, itertools
from datetime import datetime
import numpy as np
import cv2

A = P(__file__).resolve().parent
C = A.parent
D = C / '_p1_20261217'
R = C / '_r5_20261213'
I = C / '_p1b_20261217'
PY_DINO = '/opt/conda/envs/lae/bin/python'
PY_OTHER = '/opt/conda/envs/lae_torch2/bin/python'
MODELS = ['lft', 'zs', 'itc', 'ota']
MODES = ['padded','native400', 'lowres800']
WEIGHTS = [C/'weights/lae_dino_swint_fintune_dior-e612b298.pth',
           C/'weights/lae_dino_swint_lae1m-28ca3a15.pth',
           I/'weights/itc_ovad_lae1m.pth', C/'_r13_ota_20261218_v1/ckpts/OTA-Det-L.pth']
cv2.setNumThreads(1)
os.environ.update(YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true', HF_HUB_OFFLINE='1',
                  TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled')

def now():
    return datetime.now().astimezone().isoformat()

def read(p):
    return json.loads(P(p).read_bytes())

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(4194304), b''):
            h.update(b)
    return h.hexdigest()

def save(p, value):
    p = P(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open('x') as f:
        json.dump(value, f, allow_nan=False, separators=(',', ':'))

def source(split):
    return R/'canvas/400_800' if split == 'dev' else D/'canvas/400'

G=C/'_r13_20261218_v3'
S=C/'_r13_short_20261218_v3'
O=C/'_r13_ota_20261218_v1'
def folder(split,m):
    return source(split) if m=='padded' else G/'images'/split/m
def dest(split,k,mode,smoke=False):
    return A/('smoke' if smoke else split)/(k+'_'+mode)
def verify():
    assert sha(A/'PLAN.json')==(A/'PLAN.sha256').read_text().strip()
    plan=read(A/'PLAN.json')
    for f,h in plan['code'].items():assert sha(A/f)==h,f
    return plan
def build(k):
    import torch
    torch.manual_seed(20261218)
    root=I if k=='itc' else O
    os.chdir(root);sys.path.insert(0,str(root))
    if k=='itc':
        import itc
        net,post=itc.model()
    else:
        import adapter
        net,post=adapter.load()
    assert post.num_top_queries==300
    return net,post
def resize_cache(net,actual):
    import torch
    enc,dec=net.encoder,net.decoder
    signature=lambda:[(n,p.data_ptr(),p._version,tuple(p.shape)) for n,p in net.named_parameters()]
    sig=signature()
    enc.eval_spatial_size=[actual]*2
    enc._reset_parameters()
    dec.eval_spatial_size=[actual]*2
    device=dec.anchors.device
    dec.anchors,dec.valid_mask=[x.to(device) for x in dec._generate_anchors()]
    assert sig==signature()
def batch_predict(k,net,post,paths,words,side):
    import torch
    actual=416 if side==400 else 800
    xs=[cv2.imread(str(p)) for p in paths]
    assert all(x.shape==(side,side,3) for x in xs)
    if side==400:xs=[cv2.copyMakeBorder(x,8,8,8,8,cv2.BORDER_CONSTANT,value=(128,128,128)) for x in xs]
    xs=[cv2.cvtColor(x,cv2.COLOR_BGR2RGB) for x in xs]
    n=len(xs);nc=len(words)
    with torch.no_grad():
        if k=='itc':
            inp=torch.from_numpy(np.stack(xs)).permute(0,3,1,2).contiguous().cuda().float()/255
            y=net(inp,None,[words]*n);z=y['pred_logits']
            assert z.shape[1]==500 and z.shape[2] in (nc,nc+1) and torch.isfinite(z).all(),z.shape
            y['pred_logits']=z[:,:,:nc]
            p=post(y,torch.full((n,2),float(actual),device='cuda'))
            bb=torch.stack([torch.cat([v['boxes'],v['scores'][:,None],v['labels'][:,None]],1) for v in p])
        else:
            import adapter
            from PIL import Image
            inp=torch.stack([adapter.tf.transforms[2](adapter.tf.transforms[1](Image.fromarray(x))) for x in xs])
            out=net(inp.cuda(),captions_batch=[words[:] for _ in xs],caption_padding_mask=[torch.ones(nc,dtype=torch.bool,device='cuda') for _ in xs])
            assert out['pred_logits'].shape[-1]==nc,out['pred_logits'].shape
            labels,boxes,scores=post(out,torch.full((n,2),actual,device='cuda'))
            bb=torch.cat([boxes,scores.unsqueeze(-1),labels.unsqueeze(-1)],-1)
    assert bb.shape==(n,300,6) and torch.isfinite(bb).all() and bb[:,:,5].min()>=0 and bb[:,:,5].max()<nc
    return bb.cpu().tolist()

def probe(k):
    net,post=build(k)
    for m in MODES:
        side=400 if m=='native400' else 800
        resize_cache(net,416 if side==400 else 800)
        dr=folder('dev',m);gt=read(dr/'val.json')
        paths=[dr/im['file_name'] for im in gt['images'][:8]]
        for ids in [list(range(1,21)),read(S/'PLAN.json')['groups']['q0']]:
            words=[gt['categories'][i-1]['name'] for i in ids]
            b=batch_predict(k,net,post,paths,words,side)
            print(now(),k,m,len(ids),b[0][0],flush=True)
            if k=='ota' and m=='padded' and len(ids)==20:
                import adapter
                l,x,s=adapter.predict(net,post,[adapter.prep(p) for p in paths],words)
                np.testing.assert_allclose(b,np.concatenate([x.cpu().numpy(),s.cpu().numpy()[...,None],l.cpu().numpy()[...,None]],-1),rtol=0,atol=1e-6)
    print('PASS',k)

