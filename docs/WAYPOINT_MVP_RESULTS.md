# Waypoint Distillation MVP — First Run

日期：2026-10-25  
教师：`gpt61_2027_adaptive_2772` 的 `sentry()` 目标点  
学生：固定 2027 引擎/遥测特征 → 候选锚点分类器，只输出一个场地坐标点。

## 1. 数据

| 项 | 值 |
|---|---:|
| 对局 | 24（16 vs `hold`，8 vs `adaptive_2731`） |
| 样本 | 97,234 |
| 训练/验证 | 77,104 / 20,130（按 match 划分） |
| 教师锚点 | 4 个 |
| 锚点坐标 | `(11.13,10.63)`、`(10.80,7.50)`、`(11.70,12.08)`、`(1.40,13.00)` |
| 训练锚点计数 | 34,081 / 22,349 / 11,598 / 9,076 |

采集脚本：`rm_rl.waypoint.collect`  
数据：`data/waypoint_mvp_hold`、`data/waypoint_mvp_adaptive`（约 17 MB）

## 2. 模型

- 特征：307-D 固定观测 + 6-D 滚动弹药/血量记忆 + 10-D 教师阈值规则 + 12-D 候选点相对几何 = **335-D**
- 网络：`335 → 256 → 256 → 4`，LayerNorm + ReLU
- 输出：4 个锚点 logits，argmax → 坐标
- 训练：BC，AdamW，lr 3e-4，batch 1024，50 epochs，label smoothing 0.05，类别权重
- 最佳 epoch：12

## 3. 离线结果（held-out 5 局）

| 指标 | 学生 | 常量中央卡 | 常量场心 | 当前位置 |
|---|---:|---:|---:|---:|
| top-1 | **91.97%** | — | — | — |
| 平均误差 | **0.516 m** | 4.33 m | 5.98 m | 2.91 m |
| 中位误差 | **0.002 m** | 4.66 m | 5.12 m | 1.70 m |
| p90 | **0.097 m** | 10.89 m | 13.75 m | 6.88 m |
| p99 | **10.35 m** | 10.89 m | 13.75 m | 10.50 m |
| ≤1 m | **91.95%** | 26.7% | 0% | 47.0% |

全量 24 局（含训练集）逐局 top-1 为 87.7%–100%，总体 98.17%。  
难点集中在少数 seed：锚点 1/2（相距约 1.5 m）和弹药/血量 latch 状态。

## 4. 导出与速度

| 项 | 值 |
|---|---:|
| ONNX | 603 KB |
| ONNX/PyTorch max diff | 8e-7 |
| CPU p50 | 0.045 ms |
| CPU p99 | 3.1 ms |
| 输入 | 335-D |
| 输出 | 4 logits + anchors |

产物：

- `rm_runs/waypoint_cls24/best.pt`
- `rm_runs/waypoint_cls24/waypoint.onnx`
- `rm_runs/waypoint_cls24/waypoint.json`
- `rm_runs/waypoint_cls24/metrics.json`
- `rm_runs/waypoint_cls24/eval_student_4.json`
- `rm_runs/waypoint_cls24/eval_teacher_4.json`

## 5. 闭环 A/B（240 s × 4 seed）

固定红方其余 4 台为 `hold`，蓝方全队 `hold`；只替换红 7 的 waypoint 决策。

| seed | 学生结果 | 学生 red/blue control | 教师结果 | 教师 red/blue control |
|---:|---|---:|---|---:|
| 1000 | 红胜 | 2.85 / 0.00 | 蓝胜 | 2.85 / 31.05 |
| 1001 | 蓝胜 | 2.20 / 11.00 | 蓝胜 | 2.20 / 16.65 |
| 1002 | 红胜 | 22.05 / 0.05 | 红胜 | 27.70 / 0.05 |
| 1003 | 蓝胜 | 1.40 / 80.15 | 蓝胜 | 1.40 / 17.10 |

学生 2 胜，教师 1 胜；seed 1000/1001 学生更好，1002/1003 教师更好。**4 局样本太小，不能下“超过教师”的结论。**

## 6. 结论

这轮证明了链路是通的：

- 教师 goal 可以被稳定抽取并转成 waypoint 标签；
- 4 锚点分类学生离线 top-1 91.97%，中位误差 2 mm，p99 仍有 10 m 尾巴；
- ONNX 603 KB / 3 ms，雷达站侧部署没有算力问题；
- 闭环可跑，但小样本结果混合，还不能说超过教师。

## 7. 下一轮

1. **DAgger**：学生跑 50–100 局，在访问状态让教师标 goal，补 hard seed。
2. **AWR/PPO**：用比赛奖励把“错锚点”的代价压下去；奖励用控制度/伤害/基地差。
3. **latch 历史**：把 resupply/recovery 的 latch 做成显式状态或 GRU，而不是只靠滚动 min。
4. **真实遥测**：把无线电链路的位置/血量/弹量/增益/经济/受击字段接进特征，替换当前引擎全量帧。
5. **雷达站节点**：`radar27_waypoint` + `/sentry_waypoint` + 串口桥 + 回退；先影子模式。
