# 无射击单车恢复导航实验

这组模块只在本地 Arena 单车环境运行。需要工作区保留的原始轨迹、第三方运动执行器、历史模型与运行目录。实验方案见[首轮计划](../../docs/STATION_BRANCH_PLAN_20261212.md)和[冻结扩样计划](../../docs/STATION_CONFIRM_PLAN_20261212.md)。

## 复核已有结果

从项目根目录运行。复核使用 CPU，无需训练。

```bash
export PATH="$HOME/miniconda3/envs/dl_env/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests/station_experiment
python -m scripts.station_experiment.verify rm_runs/station_branches_20261212_v1 rm_runs/station_confirm_20261212_v1
```

## 复现完整实验

以下目录必须是新目录。开发阶段会生成预先固定的全部布局，保留集只在生成选择清单后才启动。预测器训练需可见的 CUDA 设备。训练覆盖门槛未过时不会创建权重，首轮未获得扩样资格时不执行 confirm。

```bash
run=rm_runs/station_branch_replication
expand=rm_runs/station_confirm_replication
python -m scripts.station_experiment.collect "${run}_smoke" --stage smoke
python -m scripts.station_experiment.collect "$run" --stage development --workers 7
python -m scripts.station_experiment.selector "$run" --check
python -m scripts.station_experiment.selector "$run"
python -m scripts.station_experiment.collect "$run" --stage holdout --workers 7
python -m scripts.station_experiment.report "$run"
python -m scripts.station_experiment.confirm "$run" "$expand"
python -m scripts.station_experiment.verify "$run" "$expand"
```

已有数据全部属于已使用条件。复现不能增加独立样本量。新研究应更换布局、种子和输出目录，并预先固定指标。原始回合用 JSON 保存，选择模型只保存网络参数与标准化统计量。文件索引见[结果与限制](../../docs/STATION_BRANCH_RESULTS_20261212.md)。
