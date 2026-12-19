from pathlib import Path as P
p=P('padded_v2')
for f in ['adapter.py','candidate.py','controller.py','freeze.py','source.zip']:
 if f!='source.zip': (p/f).write_bytes(P(f).read_bytes())
s=(p/'adapter.py').read_text(encoding='utf-8-sig')
s=s.replace(' init_default_scope', " words=words+[' ']\n init_default_scope",1)
s=s.replace('==len(words)==20','==len(words)==21').replace('==(1,20,512)','==(1,21,512)')
s=s.replace('def predict(net,xs,words):','def predict(net,xs,words):\n words=words+[\' \']')
s=s.replace('net.bbox_head.num_classes==20','net.bbox_head.num_classes==21')
s=s.replace('  assert len(data)<=300', '  data=data[data[:,5]<20]\n  assert len(data)<=300')
(p/'adapter.py').write_text(s,encoding='utf8')
s=(p/'freeze.py').read_text(encoding='utf-8-sig').replace("plan.update(at=now()", "plan.update(padding='Append one space background token as in official demo. Discard category21 boxes after official decoding and NMS. Preserve full20 semantic vocabulary. Previous run omitted this requirement and is diagnostic only.',at=now()")
(p/'freeze.py').write_text(s,encoding='utf8')
