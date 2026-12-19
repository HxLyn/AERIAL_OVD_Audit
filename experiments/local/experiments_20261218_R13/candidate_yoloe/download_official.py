from pathlib import Path as P
import urllib.request,json,hashlib,time,traceback
A=P(__file__).resolve().parent
receipt=[]
for name in ['yoloe-v8s-seg.pt','mobileclip_blt.ts']:
 url='https://github.com/ultralytics/assets/releases/download/v8.3.0/'+name
 entry=dict(name=name,url=url,started=time.time(),limit_bytes=650000000)
 try:
  request=urllib.request.Request(url,headers={'User-Agent':'AERIAL-OVD-research/1.0'})
  with urllib.request.urlopen(request,timeout=60) as r, (A/(name+'.part')).open('xb') as f:
   entry.update(final_url=r.url,status=r.status,content_length=r.headers.get('Content-Length'))
   total=0;h=hashlib.sha256()
   while True:
    b=r.read(1024*1024)
    if not b:break
    total+=len(b);assert total<=650000000
    f.write(b);h.update(b)
  (A/(name+'.part')).rename(A/name)
  entry.update(bytes=total,sha256=h.hexdigest(),state='DOWNLOADED')
 except Exception as e:
  entry.update(state='FAILED',error=repr(e));print(traceback.format_exc(),flush=True)
 entry['finished']=time.time();receipt.append(entry);print(json.dumps(entry),flush=True)
with (A/'download_receipt.json').open('x') as f:json.dump(receipt,f,indent=2)
