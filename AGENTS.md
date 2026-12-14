# RMUC-OfflineRL 协作约定

继续旧任务前，先读仓库根目录日期最新的 `HANDOVER_YYYY-MM-DD.md`，再按任务查阅 [README](README.md) 和 [历史交接](docs/HANDOVER.md)。

## 开始修改前

- 从根目录运行 `git status --short`，核对已有修改、删除和未跟踪文件。保留他人的工作，先确认当前路径再引用历史命令。
- 离线数据处理见 `rm_rl/data/`，协议定义见 `rm_rl/waypoint/protocol27.py`，单车实验见 `scripts/station_experiment/`，回放检查见 [SKILL.md](skills/replay-audit/SKILL.md)。
- 区分整场基线、单车导航实验和历史回放。比较结果前核对数据版本、样本范围、配置和指标口径。训练和评测分别使用新目录，保留原始数据与已有结果。

## 验证与交接

激活 README 中的环境，按改动选择命令。不同 Arena 运行时的测试分进程执行。

```bash
git diff --check
python -m unittest discover -s tests -p 'test_protocol27.py'
python -m unittest discover -s tests/station_experiment
python skills/replay-audit/scripts/check.py viz/replays/aux_noair_demo.json
```

回放命令需要本地样例。记录实际执行的命令、解释器、结果和缺失依赖。测试导入失败时标明尚未执行的部分。

交接时按上海日期新建或更新当天文档，写明提交、工作区差异、证据路径、未验证项和下一步。长期约定留在本文件。

## 验证范围

分别标注离线回放、仿真和实机证据。涉及实机控制、发射机构或安全联锁时，单列适用场景、责任人和现场安全评审状态。缺少证据的项目记为“未验证”，离线结果只支持对应数据和环境下的结论。
