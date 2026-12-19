from candidate import *
old=read(C/'_r13_yoloe_eval_20261218_v1/PLAN.json')
plan={k:old[k] for k in ['task_id','objective','canvas','prompts','helpers','selection','reporting','bootstrap','scope','stop']}
paths=list(A.glob('engine/**/*.py'))+list(A.glob('configs/**/*.yml'))+list(A.glob('*.py'))+list(A.glob('compat_siglip/*.json'))+[A/'reference_tokens.json']
assets=list(ASSETS.glob('*.pth'))+list(ASSETS.glob('*/*.safetensors'))+list(ASSETS.glob('*/*.json'))
plan.update(at=now(),models_tie_order=MODELS,sides=SIDES,assets={str(f.relative_to(ASSETS)):sha(f) for f in assets},
 code={str(f.relative_to(A)):sha(f) for f in paths},source='GT-Wei/OTA-Det@72acecf76d06f6b45532e2222648065b355c2096',
 authorization='2026-12-18 user approved existing ModelScope OTA-Det-L checkpoint for direct use.',
 exposure='DIOR-RSVG membership unresolved. Diagnostic only.',
 processing='Strict EMA, official 800 RGB normalization and caption postprocessor top 300. Batch 8. No visualization filters. Original canvases and paired scorer.',
 runtime='lae_torch2, eager mode, no training registration. Omit unsupported Dynamo cache setting. BPE pairs serialized in legacy form with token ID comparison.',
 design='Additional contrasts of expanded policy vs fixed original default and vs four-way policy on all inventories and OTA-selected inventories. Fixed decisions throughout paired resampling.')
assert plan['assets']['OTA-Det-L.pth']=='df0b8c015c5bf48b186400452ff56fb2cbb65a094f256e5d5b3349d17d70bc42'
save(A/'PLAN.json',plan)
(A/'PLAN.sha256').write_text(sha(A/'PLAN.json'))
