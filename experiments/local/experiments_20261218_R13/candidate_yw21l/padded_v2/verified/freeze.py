from candidate import *
import adapter
old=read(C/'_r13_ota_20261218_v1/PLAN.json')
plan={k:old[k] for k in ['task_id','objective','canvas','prompts','helpers','selection','bootstrap','scope']}
paths=list(A.glob('YOLO-World-master/yolo_world/**/*.py'))+list(A.glob('YOLO-World-master/third_party/mmyolo/configs/yolov8/*.py'))+[adapter.cfgfile]+list(A.glob('*.py'))
plan.update(padding='Append one space background token as in official demo. Discard category21 boxes after official decoding and NMS. Preserve full20 semantic vocabulary. Previous run omitted this requirement and is diagnostic only.',at=now(),models_tie_order=MODELS,sides=SIDES,assets={adapter.W.name:sha(adapter.W)},
 code={str(f.relative_to(A)):sha(f) for f in paths},source='AILab-CVC/YOLO-World master ZIP with invalid tuple assignment corrected. MMYOLO 0.6.0. CLIP-B/32.',
 source_sha256=sha(A/'source.zip'),weights_url='https://huggingface.co/wondervictor/YOLO-World-V2.1/resolve/main/l_stage2-b3e3dc3f.pth',
 processing='Original 800x800 RGB/255 FP32. Class-aware NMS IoU .7, .001 confidence, max300. Single-label per location as in S. Released config uses multi_label=True by default.',
 design='Replace S at the same tie priority in the three, four and five model pools. Paired contrasts vs S and L-ft. All choices retained regardless of performance. Conditional inference. OTA-Mix overlap unclear.')
assert plan['assets'][adapter.W.name]==adapter.H
save(A/'PLAN.json',plan)
(A/'PLAN.sha256').write_text(sha(A/'PLAN.json'))
