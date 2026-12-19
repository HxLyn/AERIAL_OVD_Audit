import requests,concurrent.futures as cf
urls=['https://api.github.com/repos/floatingstarZ/OpenRSD/issues?state=all&per_page=100','https://huggingface.co/api/models?search=OpenRSD','https://huggingface.co/api/datasets?search=OpenRSD','https://api.github.com/repos/floatingstarZ/OpenRSD/releases']
def get(url):
 try:
  r=requests.get(url,timeout=15);print(url,r.status_code)
  if r.ok:
   if 'issues' in url:
    for i in r.json():print(i['number'],i['title'][:140]);
   else:print(url,[i.get('id') for i in r.json()][:35])
 except Exception as e:print(type(e).__name__)
with cf.ThreadPoolExecutor(4) as t:list(t.map(get,urls))
