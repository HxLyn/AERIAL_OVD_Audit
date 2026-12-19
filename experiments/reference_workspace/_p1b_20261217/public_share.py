import requests,re,json
url='https://pan.baidu.com/s/1qJJb6NW5DW1hpXpxWOdrOg?pwd=cwy9'
s=requests.Session();s.headers.update({'User-Agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36'})
r=s.get(url,timeout=25);s.headers.update({'Referer':r.url});r=s.post('https://pan.baidu.com/share/verify?surl=qJJb6NW5DW1hpXpxWOdrOg',data={'pwd':'cwy9'},timeout=25);assert r.json()['errno']==0, r.json()['errno']
r=s.get(url,timeout=25);s.headers.update({'Referer':url});data=r.content.decode();
for key in ['shareid','share_uk','uk','share_id','SHARE_ID','SHARE_UK','path','server_filename']:
 print(key,re.findall('"'+key+'":\\s*"?([^",}]+)',data)[:3])
