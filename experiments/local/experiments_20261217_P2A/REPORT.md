# P2-A | YOLOv8s-Worldv2，DOTAv2 父图隔离尺度对照

本轮只做一个配对训练种子 20261030。服务器 `/opt/aerial-audit/LAE-DINO-clean/_p2a_20261217`，`p2.py` 在本地执行只读查询示例：

```powershell
python p2.py 'date -Is; tail -10 logs/pipeline3; cat 640/status3 960/status3; tail -1 640/steps.jsonl; tail -1 960/steps.jsonl; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv'
```

## 事先固定的对照

- GPU 0：Y0=640；GPU 2：Y1=960。新建工作目录，官方基础模型 `yolov8s-worldv2.pt`，不复用旧 DOTAv2 训练权重。两组独立配置与缓存。32 轮，单卡 batch 8，nbs=64，预热后累积 8 个批次，AdamW，初始学习率 0.000455。固定最终轮 `last.pt`，不以验证集 AP 选轮次。`val=False` 关闭每轮例行验证，框架内部验证不作论文分数。输入和版本见 [inputs.json](evidence/inputs.json)。
- R6 已封存清单：训练 1,829 父图/13,447 切片/473,548 框，验证 593 父图/4,033 切片/139,607 框；父图交集为零。R6 训练数据的 14,222 分块记录按切片文件名合并，不把每 200 框一次的分块当作独立图。YOLO 格式仅对越界框裁到图内（训练 12,828、验证 3,887），未删除框。评分使用 **未裁剪的原 R6 验证 JSON**。分组隔离不等于地域独立。
- 每套权重测试 640、800、1280，18 个固定类别，conf 0.001、类别内 NMS IoU 0.7、每图最多 300 个导出框。`export.py` 记录逐图覆盖和无效框；`evaluate3.py` 从原始框按 COCO bbox AP 0.50:0.95、每图每类 100 框重匹配。主集 C16（至少 10 张父图支持，去掉 16、18），另报 C18。主比较 J=[Y1−Y0]1280−[Y1−Y0]800，AP 点；另报各端点及 640。不以反转为成功条件。
- 复用 R6 的父图抽样权重生成顺序（随机数种子 20261213），2,000 次配对重采样，少于 1,900 次有效不报区间。先确认全样本逐类 AP 和 pycocotools 误差不高于 1e-8。区间仅描述固定权重、固定验证划分下的抽样敏感性。不能将差异单独归因于架构，也不改 DIOR P1 的候选池或决策。
- 以两组 `trained.json`、六组 `pred_*.ok`、`stats/summary.json` 和 `finished.json` 全部通过为完成标志。训练中不要重复提交。此处不含完成结果。

## 启动核验

- 初版 `launch.sh` 在首批记录 loss 时发现当前框架返回字典，第二次尝试被旧目录保护阻断；两者都没有产生供本次使用的权重。保留初始脚本、日志和失败记录。正式运行入口为 `pipeline3.sh` → `setup3.py` → `train2.py` → `export.py` → `evaluate3.py`，脚本哈希已对照 [scripts3.sha256](evidence/scripts3.sha256)。远程队列 PID 2669352，启动时间 16:43:03（北京时间）。两个训练进程均从原始基础模型启动，运行目录分别为 `640/fit2` 和 `960/fit2`。
- 实际加载器都通过训练与验证图数、框数核验；比较两份 `args.yaml`，只有输入尺度和目录路径不同。数据集中单图最多 2,831 框，框架自动提高内部验证的 max_det，**不得使用内部验证分数**。独立导出重新显式设置 300，并逐图断言，评分上限另为每图每类 100。
- 启动快照（非实时）：[640 训练记录](evidence/640/steps.jsonl)、[960 训练记录](evidence/960/steps.jsonl)。
