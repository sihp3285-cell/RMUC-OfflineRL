# 三个版本的位置

## A · 8192＋修复稳定版

[稳定版历史验证索引](../rm_runs/radar_stability_20261124/validated.json) · [架构审查](ARCHITECTURE_REVIEW_20261212.md) · [8192 恢复权重](../rm_runs/radar27_goal_contract7_near_ppo_resume3/recovery/ppo/step-8192.pt)

整套稳定版包含主网络和规则。单车实验的 ppo8192 只代表其中的恢复模型。

## B · 简单距离规则

[配对重算逻辑](../scripts/station_experiment/confirm.py#L77) · [距离分档](../scripts/station_experiment/cases.py) · [汇总中的 distance](../rm_runs/station_confirm_20261212_v1/summary.json)

根据起始距离档从已有配对轨迹取结果。近、中取 direct，远取 ppo8192。没有独立权重或整场入口。

## C · Selector＋多专家

[选择器](../scripts/station_experiment/selector.py) · [单车在线选择](../scripts/station_experiment/confirm.py#L18) · [候选实现](../scripts/station_experiment/collect.py#L50) · [冻结权重](../rm_runs/station_branches_20261212_v1/predictor.pt) · [选择配置](../rm_runs/station_branches_20261212_v1/selection.json)

五个候选共用两个神经网络专家。仅在单车实验中接入。

[B 与 C 的配对评测说明](STATION_BRANCH_RESULTS_20261212.md) · [逐场结果](../rm_runs/station_confirm_20261212_v1/results.json)
