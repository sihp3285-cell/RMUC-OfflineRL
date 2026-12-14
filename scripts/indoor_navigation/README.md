# 独立室内导航模型

完整包从解压后的顶层目录运行，使用 Python 3.10、NumPy 2.2.6、PyTorch 2.5.1 CPU。仅依赖这两个第三方库。报告在 rm_runs/indoor_navigation/indoor_v1/review.md。每个模型索引下的 17、43、89 为独立训练种子，不是集成模型。N3 单独包从解压目录直接加载，例如下面的命令。

```python
import torch
from indoor import load
net = load("models/N3/17/model.pt")
with torch.inference_mode():
    logits, state = net(torch.zeros(1,1,64))
print(logits.shape)
```

上面仅检查形状。实际使用室内模拟器产生的 64 维输入，详见完整报告。输入布局为批次、时间、特征。五个 logits 顺序为上、下、左、右、停留。独立室内接口与比赛模型不兼容。

完整包检查所有权重并复现开发集：

```bash
python scripts/indoor_navigation/check_release.py
```

如要重做全部实验，在新空目录下复制 scripts 子目录后依次运行以下命令。不要在现有实验目录重复生成保留集。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/indoor_navigation/indoor.py
python scripts/indoor_navigation/train.py
python scripts/indoor_navigation/evaluate.py
python scripts/indoor_navigation/recheck.py
python scripts/indoor_navigation/report.py
python scripts/indoor_navigation/check_release.py
```

准备脚本记录 git 提交号，重新生成实验前请在有提交的 Git 工作区执行。报告为随包静态文档，重做实验后以新生成的 summary.json 为准。
