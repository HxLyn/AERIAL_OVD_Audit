from pathlib import Path as P
src=P('../candidate_ota/candidate.py').read_text(encoding='utf-8-sig')
src=src.replace('OTA-Det-L','YOLO-World-v2.1-L').replace("MODELS=['lft','zs','yolo','itc','ota']","MODELS=['lft','zs','yw','itc','ota']")
src=src.replace("f'ota{u}'","f'yw{u}'").replace("['YOLO-World-v2.1-L.pth']","['l_stage2-b3e3dc3f.pth']")
src=src[:src.index(' net,pp=')]+""" net,tokens=adapter.load(words)
 opts=dict(batch=8,precision='fp32',score_thr=.001,iou=.7,max_per_img=300,multi_label=False,nms_pre=30000)
"""+src[src.index(' shard=int'):]
src=src[:src.index('   labels,boxes')]+"""   block=[]
   for im,bb in zip(batch,adapter.predict(net,xs,words)):
"""+src[src.index("    cover.append"):]
src=src.replace(" part.rename(target)"," if smoke:assert total>0\n part.rename(target)")
src=src.replace("geometry.score(split,'ota'","geometry.score(split,'yw'").replace("if k=='ota':return dest","if k=='ota':return C/'_r13_ota_20261218_v1'/split/f'ota{u}.ap.npz'\n if k=='yw':return dest")
src=src.replace('for count in [4,5]:','for count in [3,4,5]:')
src=src[:src.index('  original=np.array')]+"""  for k in ['yolo','lft']:
   ref=np.load(apfile('test',k,u))['ap'][:2001]
   gap=(x[:,:,2]-ref).mean(1)
   results[f'yw_minus_{k}_{u}']=dict(point=float(gap[0]),ci95=np.quantile(gap[1:],[.025,.975]).tolist())
  results[f'test_best_{u}']={str(j):np.bincount(winner(Q@x[0,:,:j]),minlength=j).tolist() for j in [3,4,5]}
 np.savez_compressed(A/'paired_ap.npz',**{f'{s}{u}':np.concatenate([arrays(s,u),np.load(apfile(s,'yolo',u))['ap'][:1 if s=='dev' else 2001,:,None]],axis=2) for s in ['dev','test'] for u in SIDES})
"""+src[src.index(" save(A/'candidate_results.json'"):]
P('candidate.py').write_text(src,encoding='utf8')
c=P('../candidate_ota/controller.py').read_text(encoding='utf-8-sig').replace("assert covered==[[im['id'],im['file_name'],300] for im in gt['images']]","assert [r[:2] for r in covered]==[[im['id'],im['file_name']] for im in gt['images']] and all(0<=r[2]<=300 for r in covered)")
c=c.replace("f.write(b'[' if i==0 else b',')","f.write(b'[' if i==0 else (b',' if data[1:-1] and any(r[2] for r in parts[0]['covered']) else b''))")
P('controller.py').write_text(c,encoding='utf8')
