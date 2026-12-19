import sys,pathlib
sys.path.insert(0,'../../../.pylibs/P1B.browserlib')
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='msedge',headless=True)
 p=b.new_page(locale='zh-CN');p.set_default_timeout(15000)
 downloads=[];p.on('download',lambda d:downloads.append(d))
 p.goto('https://pan.baidu.com/s/1qJJb6NW5DW1hpXpxWOdrOg?pwd=cwy9',wait_until='domcontentloaded',timeout=40000)
 p.get_by_text('下载',exact=True).first.wait_for(timeout=26000)
 def dump():print(p.locator('body').inner_text()[:650],flush=True)
 dump()
 if p.get_by_text('提取文件',exact=True).count():
  p.get_by_text('提取文件',exact=True).first.click();p.wait_for_timeout(4200);dump()
 print([(a.inner_text(),a.get_attribute('title')) for a in p.locator('a:visible').all() if '下载' in a.inner_text()][:8],flush=True)
 if 'OpenRSD_Ckpoint_pkl' in p.locator('body').inner_text():
  p.get_by_text('下载',exact=True).first.click();p.wait_for_timeout(3000);dump()
  for d in downloads:
   print('download',d.suggested_filename);d.save_as('OpenRSD_guest_download.zip')
 b.close()



