from public_share import *
def listing(folder):
 r=s.get('https://pan.baidu.com/share/list',params=dict(shareid=68648347122,uk=3876568756,dir=folder,page=1,num=100,order='name',web=1),timeout=25);print('list',r.status_code,r.json().get('errno'),r.json().get('errmsg'));return r.json().get('list',[])
files=listing('/OpenRSD_Ckpoint_pkl');
for f in files:print(f['path'],f['size'],f.get('md5'),f.get('isdir'),bool(f.get('dlink')))
