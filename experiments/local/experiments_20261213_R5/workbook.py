# -*- coding: utf-8 -*-
"""Optional human-readable view of the R5 CSVs. Requires XlsxWriter."""
import xlsxwriter,csv,math,xml.etree.ElementTree as ET,zipfile,hashlib
from pathlib import Path
A=Path(__file__).resolve().parent; S=A/'tables';E=A/'evidence';dest=A/'R5_results.xlsx'
sets=[
 ('dota_paired','双种子统计','先筛选 unit=prefix、cap=100、seed=mean。18 类为完整重复条件区间，16 类为不同估计量。'),
 ('dota_strata','重叠分层','每一对分层取共同有 GT 的类别。检出与否不是独立外验；不同分层的类别集见 ids。'),
 ('cap','上限对照','对同一份框将每图每类评估上限从 100 调至 300；y800、y1152 为配方别名。'),
 ('partition','固定预测分组','h/u：5 类减其余 15 类；h-u：同一图像抽样中的两差之差。overall 为 20 类总体 AP。'),
 ('vocabulary','词表干预','每行只统计固定的目标 5 类。point 为该词表的 AP5 减完整 20 词提示下的 AP5。'),
 ('vocab_interaction','词表尺度交互','同一目标类内，词表相对完整词表的差在 1280 减 800。'),
 ('canvas','同内容画布','内容不变、画布 1024 减 800；灰值 128，中心填充。'),
 ('oracle','真值注入','以 1152 的 AP 为基准。joint 为双漏联合注入，五组增益不可相加。'),
 ('vis','VisDrone','point 为 AP，AR 和 AP50 为不同指标。仅转换验证集，非官方评测。'),
 ('vis_paired','Vis配对差','test 减 ref；仅图像重采样，未按序列分簇。'),
 ('vis_categories','Vis逐类','类别 ID 固定。替代提示词只替换第 8 和第 10 类名称。'),
 ('cap_categories','上限逐类','over100 表示该类别导出超过 100 个预测框的图片数。'),
 ('vocab_categories','词表逐类','候选数是导出后、评估截断前的数量。'),
 ('dota_missing','缺类检查','横向核对每类在 2,000 次重采样中完全缺失的次数。'),
 ('calibration','重跑校准','比较本轮与 R4 存量锚点，检查逐类 AP 最大绝对误差与 GT 哈希。'),
 ('r4_replay','存量重放','对登记的 AP 验证与旧表的差距。空白表示未登记。'),
 ('pixel_coverage','重叠逐图','验证切片匹配和 GT 对应；逐图面积已取并集，未检出不是独立证明。'),
 ('vis_images','Vis逐图','tp50 是按每图每类上限 100 匹配的 IoU=.50 真阳性数，不是逐图 AP。'),
 ('r5_registry','注册表','内部记录，含服务器路径。只在固定 5 类评价局部提示，故其总体 AP 留空。')]
w=xlsxwriter.Workbook(dest,{'strings_to_urls':False,'strings_to_formulas':False});w.set_properties({'title':'JPRS / R5 · 2026-12-13'})
def fmt(**z):return w.add_format(dict(font_name='Microsoft YaHei',font_size=10,valign='vcenter',**z))
title=fmt(bold=True,font_color='white',bg_color='#16364F');hint=fmt(font_color='#1B5362',bg_color='#E9F5F3');head=fmt(bold=True,font_color='white',bg_color='#167672');link=fmt(font_color='#036490',underline=1);dtex=[fmt(bg_color=c) for c in ['#FFFFFF','#F1F6F9']];dfloat=[fmt(bg_color=c,num_format='0.0000####') for c in ['#FFFFFF','#F1F6F9']];dsci=[fmt(bg_color=c,num_format='0.000E+00') for c in ['#FFFFFF','#F1F6F9']]
idx=w.add_worksheet('目录');idx.hide_gridlines(2);idx.set_column(0,0,21);idx.set_column(1,1,9);idx.set_column(2,2,100);idx.set_default_row(22);idx.merge_range('A1:C1','JPRS    /    R5    ·    冻结权重补充实验    /    2026-12-13',title);idx.set_row(0,34)
idx.merge_range('A2:C2','38 组新推理    ·    23 份 R4 预测重放    ·    6 份 YOLO-World 重评分    ·    结果限于当前划分',hint)
idx.merge_range('A3:C3','AP 和 AR 均为百分制。lo / hi 为 2,000 次配对抽样中有效重复的 2.5% / 97.5% 分位数。详见 REPORT_R5.md。',hint)
idx.write_row(4,0,['打开结果表','行数','读取说明'],head);idx.freeze_panes(5,0)
for j,(stem,name,note) in enumerate(sets,5):
 path=S/(stem+'.csv');path=path if path.exists() else E/(stem+'.csv');cols,*rows=list(csv.reader(path.open(encoding='utf-8-sig')))
 idx.write_url(j,0,"internal:'"+name+"'!A1",link,name);idx.write(j,1,len(rows),dtex[j%2]);idx.write(j,2,note,dtex[j%2]);sheet=w.add_worksheet(name);sheet.hide_gridlines(2);sheet.set_default_row(19);sheet.set_row(0,26);sheet.set_row(1,26);sheet.freeze_panes(3,1);sheet.set_tab_color('#167672' if j<14 else '#617C97')
 sheet.write_url(0,0,"internal:'目录'!A1",link,'返回目录');sheet.merge_range(0,1,0,max(4,len(cols)-1),name+'     /     '+path.name,title);sheet.merge_range(1,0,1,max(6,len(cols)-1),note,hint);sheet.write_row(2,0,cols,head);sheet.autofilter(2,0,len(rows)+2,len(cols)-1)
 for k,c in enumerate(cols):sheet.set_column(k,k,min(56,max([14,len(c)+5]+[len(r[k])+2 for r in rows[:100]])))
 for l,row in enumerate(rows,3):
  for k,v in enumerate(row):
   if not v:continue
   try:
    if cols[k] in ['seed','cap','sha','trainseed','ids','file']:raise ValueError
    if v.lstrip('-').isdigit():sheet.write_number(l,k,int(v),dtex[l%2]);continue
    x=float(v);assert math.isfinite(x);sheet.write_number(l,k,x,(dsci if 0<abs(x)<0.0001 else dfloat)[l%2])
   except ValueError:sheet.write_string(l,k,v,dtex[l%2])
w.close()
with zipfile.ZipFile(dest) as z:
 assert z.testzip() is None
 sheets=[n for n in z.namelist() if n.startswith('xl/worksheets/sheet') and n.endswith('.xml')];assert len(sheets)==len(sets)+1
 for p in sheets:ET.fromstring(z.read(p))
print(dest,len(sheets),'worksheets checked')
