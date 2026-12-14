# 雷达选点模型蒸馏与滞回评测 SOP

> 2026-11-18说明：本文是早期315维、四固定点分类蒸馏的历史SOP。当前334/366维连续坐标、示范＋强化学习分支请读[训练SOP](/home/delphine/rm/RMUC-OfflineRL-main/docs/TRAINING_SOP.md)和[最新交接](/home/delphine/rm/RMUC-OfflineRL-main/docs/HANDOVER_20261118.md)，不要直接套用下文命令、滞回或运行版本。

版本：v1，2026-10-27。范围：当前仓库中的 Arena 教师策略 → 雷达观测学生 → 坐标选择 → 滞回 → 仿真哨兵执行。

> **当前用户约定（2026-11-02）**：以后蒸馏的学生默认部署并评测带滞回版本（新目标确认 1 秒、旧目标最短保持 2 秒）；不再自动安排无滞回学生对照。模型权重与滞回仍是两个组成部分，训练不重复生成“有/无滞回”权重。后文无滞回命令仅作为历史记录，不作为新实验默认。后续 Arena 使用 0.8.0-beta.2。

## 1. 目标与产物

将一个教师 agent 的“选择目标位置”行为，通过监督学习训练成小型神经网络。网络只负责选点；导航、姿态、瞄准、射击由执行器负责。当前学生不是强化学习算法，闭环测试不会更新权重。

最终版本必须是一套文件与配置，而非单独一个 `best.pt`：

- 教师入口、依赖及版本/哈希；
- 数据集、采集 manifest、训练/验证对局清单；
- 输入字段合同、候选坐标表、归一化参数；
- `best.pt`、`metrics.json`、分类诊断；
- 滞回参数、回退策略、执行器版本；
- 独立测试的 manifest、逐场结果、轨迹、配对统计；
- 已验证范围与未解决问题。

流程：冻结合同 → 教师兼容检查 → 小规模采集 → 数据审计 → 正式采集 → 训练 → 离线诊断 → 固定滞回 → 小规模闭环 → 冻结版本 → 独立大样本测试 → 归档。

## 2. 已有最新版本的准确记录

| 项目 | 已有版本 |
|---|---|
| 教师 | `gpt61_2027_adaptive_2772/strategy.py`；Python 策略，不是运行时调用 LLM |
| 学生权重 | `rm_runs/radar27_cls_v1/best.pt` |
| 学习方式 | 硬目标标签的行为克隆；随机初始化学生，不是继承旧 Arena 学生权重 |
| 输入 | `radar27-ground-v1`；105 字段 × 数值/有效性/信息年龄 = 315 个 float32 |
| 网络 | 315 → 256 → 256 → 4；隐藏层 Linear、LayerNorm、ReLU；148,740 参数 |
| 输出 | 四个固定候选点的分数；取 argmax，再查坐标 |
| 数据 | `data/radar27_pilot_v2`；红方 8 场，种子 8100–8107 |
| 训练/验证 | 6 场 23,793 条 / 2 场 8,399 条；验证对局 8100、8105 |
| 采集扰动 | 额外延迟 0、丢包 0、位置噪声 0；仍保留通道采样频率 |
| 训练 | 40 epoch，batch 1024，lr 0.0003，AdamW，weight_decay 0.0001，余弦学习率，类别加权、0.05 标签平滑、梯度裁剪 1.0 |
| 权重选择 | 验证 top1 最大，平手比较坐标误差中位数；保留第 5 epoch |
| 滞回 | 新目标连续 1 秒且旧目标保持至少 2 秒；与原雷达模型共用权重 |
| 独立测试 | 种子 8400–8429 × 红蓝 × 4 策略，240 场；420 秒；延迟 0.13 秒、丢包 0.01、位置噪声 0 |
| 测试目录 | `rm_runs/radar27_matrix30_v1` |

候选点（红方统一坐标，米）：中央 `(10.8,7.5)`、A `(11.13,10.64)`、B `(11.71,12.08)`、补给 `(1.4,13.0)`。蓝方通过 `(28-x,15-y)` 变换。

历史结果：验证 top1 82.3%，恒选中央点为 86.3%；验证集没有 A 类，补给召回约 55.7%。240 场中滞回减少约 83% 切点，但没有确认相对原模型的伤害/生存收益。此前 4 种子中 +18.8% 伤害未复现。不得把这些结果作为所有新教师的验收阈值或保证。

## 3. 开始前必须确认的边界

### 3.1 输入合同

当前合同在 `rm_rl/waypoint/radar.py` 的 `FIELDS`、`contract()` 中。它是暂定语义合同，不是已验证的 2027 串口协议。包含假设的哨兵回传、全场敌方信息及仿真代理字段。

若任务目标是实机部署，必须先建立逐字段来源表：字段、协议/ROS 消息出处、原始类型、单位、坐标系、更新频率、时间戳依据、无效/过期条件。没有来源的字段不能因为仿真可读就加入输入。接收端生成的有效标记与年龄，应与额外战场状态区分。

若仅进行算法研究，可继续使用现合同，但所有结果须标注“暂定雷达输入条件下的仿真结果”。字段、顺序、单位、年龄编码、槽位或坐标语义变化时，升级 schema、重新采集和训练；不能只补零或改维度继续使用旧权重。

### 3.2 教师兼容性

现有采集器 `TracedSentryTeacher` 要求：

- 教师是可导入的策略模块，提供 `act(observation, state)`，返回动作和新状态；
- 教师通过模块级 `drive(robot, goal, obs, memory, tolerance)` 传递哨兵目标；
- 跟踪器只记录 slot 7、role sentry 调用中的目标；每次 act 前清空旧目标；
- 采集时教师控制哨兵，其他己方机器人由普通策略控制；不是原教师控制全队的完整行为蒸馏；
- 教师依赖自己的观测和记忆；学生只有当前雷达向量。必须记录教师独有信息与历史状态可能导致的不可模仿性。

新 agent 不调用这个 drive、内部缓存了函数引用、直接输出速度、一次为哨兵调用多个候选目标，或返回不同接口时，先做专用适配与测试。不能直接给路径并假设标签正确。对多个 drive 调用，当前采集器会保存最后一个匹配目标，要确认它确实是实际执行目标。

更换教师后，先查输出目标是否被四点覆盖。当前雷达训练器始终使用 `radar.ANCHORS`；`--max-anchors` 不会让雷达分支自动学新锚点。所有目标都会被映射到最近锚点，映射误差过大必须处理，不能继续训练后当作完整复制教师。

### 3.3 执行器已知问题

当前 `Candidate.drive` 替换导航目标，但普通哨兵在函数外的部分移动/姿态判断仍引用原策略目标。这一不一致已确认，尚未修复。进行新的可归因性能结论或实机准备前，应修复并测试，建立新版本；历史 240 场保留原样，不覆盖或混算。

教师采集使用教师执行逻辑，学生测试使用普通执行逻辑。因此教师目标相同不保证效果相同。现有 CLI 没有教师评测 mode；需要比较教师原版或“教师只选点＋同一执行器”时，先实现明确的评测适配，不把 baseline 冒充教师。

## 4. 准备一个新实验

以下命令在仓库根目录执行。`teacher_path` 必须换成真实的新教师入口，`run_id` 必须唯一。对同一教师公平比较时，其他实验条件保持一致。不同版本的数据、权重与评测目录不可覆盖。

```bash
cd /home/delphine/rm/RMUC-OfflineRL-main
py=/home/delphine/miniconda3/envs/dl_env/bin/python
run_id=agent_b_v1
teacher_path=/absolute/path/to/new_agent/strategy.py
baseline_path=/home/delphine/rm/arena_strategy_backup/strategy3_baseline.py
opponent_path=/home/delphine/rm/arena-runtime/squashfs-root/resources/runtime/app/examples/claude_opus55_xhigh_2027_hold/strategy.py
"$py" -m unittest discover -s tests -v
```

保留教师依赖和配置：现有采集 manifest 记录入口文件 SHA，但不会自动递归锁定教师所有外部依赖。新 agent 若依赖其他模块、模型文件或随机状态，另存这些版本/哈希，并固定相应随机种子。

预先约定：训练/验证场景、开发测试种子、最终测试种子、扰动设置、对手、候选点、主指标与可接受退化范围。不要看最终测试结果后回头改通过标准。

## 5. 教师采集与数据审计

### 5.1 短采集检查

```bash
"$py" -m rm_rl.waypoint.radar_sim collect \
  --teacher "$teacher_path" --baseline "$baseline_path" --opponent "$opponent_path" \
  --side red --matches 1 --duration 30 --workers 1 --seed-start 9990 \
  --latency 0.13 --loss 0.01 --noise 0 \
  --out "data/${run_id}_smoke"
```

短测试只验证能运行和生成标签，不能说明教师覆盖了补给/死亡/恢复等场景。检查 teacher drive 的实际目标、标签数、坐标合法性，并留意教师内部异常是否被它自己吞掉；现有采集器没有完整的教师异常计数。

### 5.2 正式采集模板

下面是新实验模板，不是历史 8 场的复现参数。每侧 20 场只是起始规模，不是“数据足够”的保证；根据类别和场景覆盖追加采集。这里主动加入与主要评测一致的输入扰动，最终仍需单独测试其他扰动条件。

```bash
"$py" -m rm_rl.waypoint.radar_sim collect \
  --teacher "$teacher_path" --baseline "$baseline_path" --opponent "$opponent_path" \
  --side red --matches 20 --duration 420 --workers 4 --seed-start 10000 \
  --latency 0.13 --loss 0.01 --noise 0 \
  --out "data/${run_id}_red"

"$py" -m rm_rl.waypoint.radar_sim collect \
  --teacher "$teacher_path" --baseline "$baseline_path" --opponent "$opponent_path" \
  --side blue --matches 20 --duration 420 --workers 4 --seed-start 10100 \
  --latency 0.13 --loss 0.01 --noise 0 \
  --out "data/${run_id}_blue"
```

当前采集器每约 0.1 秒记录雷达特征与同一时刻教师的目标，有有效目标才保存。教师答案是当前决策，输入可能因通信而较旧；不会偷偷给学生补未来信息。

采集后、训练前检查：

1. 每个 shard 的 schema、维度、时间顺序与传感器配置正确，特征/目标没有 NaN 或无穷。
2. 红蓝输入与输出坐标成对验证；不是仅把蓝方目标旋转、忘记输入朝向与位置。
3. 统计四类标签、每场分布、缺失率与信息年龄；训练和验证都要覆盖关键行为。相邻帧高度相关，样本数不等于独立场景数。
4. 计算教师目标到最近候选点的均值、P95、最大误差，并检查超出预先允许误差的比例。阈值应根据场地/导航容差制定；目标不被覆盖时先改输出设计，不接受静默最近点替代。
5. 训练/验证按整场隔离。当前训练器按传入目录顺序收集文件，每第 5 个文件进入验证；检查实际 `train_files` / `val_files`。同一原始对局的扰动副本、重放副本和同 seed 的关联换边数据应放在同一分组；当前自动分割不负责识别这种关联，需要在数据组织或分割代码中显式处理。
6. 当前模板红蓝使用不同采集种子，降低同 seed 关联分割风险；开发测试与最终测试使用全新种子。

不得仅因“训练能启动”而跳过这些检查。

## 6. 训练学生

```bash
"$py" -m rm_rl.waypoint.train_cls \
  --data "data/${run_id}_red" "data/${run_id}_blue" \
  --out "rm_runs/${run_id}_cls" \
  --epochs 40 --batch 1024 --lr 0.0003 --hidden 256 --depth 2 \
  --val-every 5 --seed 0
```

确保输出目录未被使用：训练器不像采集器那样拒绝非空目录，会覆盖同名产物。

训练器从训练集计算归一化参数，将目标映射到候选点，使用加权交叉熵训练。实际批次、损失与权重选择以 `metrics.json` 为准。训练 40 轮不意味着保留第 40 轮。

必须检查：

- 训练/验证文件与样本数；类别计数；目标映射误差；
- 混淆矩阵、每类支持数/召回率，特别是补给类；某类零样本应写“无法评估”，不是证明召回差；
- 与恒选中央点/多数类等简单基准比较，避免多数类制造高准确率；
- 准确率和坐标误差只代表模仿程度，不代表胜率或目标到达率；
- `best.pt` 内的 schema、完整合同、anchors、mean/std、网络维度与预期一致。

当前训练 CLI 自动生成 `metrics.json` 与 `norm_stats.npz`，不会自动生成历史目录中的 `diagnostics.json`；混淆矩阵等需另行计算，不能以为运行上述命令就已经做完诊断。

## 7. 加上固定滞回

不是另训一个网络：`radar` 与 `radar_hysteresis` 使用同一 `--ckpt`。

- 初始目标立即接受。
- 新目标连续提出 ≥1 秒，且当前目标已保持 ≥2 秒，才接受普通切换。
- 新目标变化或返回当前目标时，连续确认被重置。
- 仅当模型提出补给点，且有效信息显示弹量 <30 或血量比例 <24%，才立即放行；不是强制撤退策略。
- 定位缺失或预测失败清空滞回并由普通策略接管；观测到死亡会重置滞回。真实通信超时与哨兵端接管尚未实现。
- 滞回使用仿真时间，不以程序运行耗时计时；当前普通推理不按网络置信度设门槛。

新教师若改变候选表，需要重新检查补给点标识。当前紧急逻辑依赖 `ANCHORS[3]`；不能随意调换类别顺序。

## 8. 先做开发闭环，再冻结版本

红蓝短测试与 4 种子完整开发测试使用不同目录。开发阶段允许调整参数，但不能把这里的数据当最终泛化证据。

```bash
for side in red blue; do
  "$py" -m rm_rl.waypoint.radar_sim evaluate \
    --ckpt "rm_runs/${run_id}_cls/best.pt" \
    --baseline "$baseline_path" --opponent "$opponent_path" \
    --modes baseline rule radar radar_hysteresis \
    --confirm-s 1 --min-hold-s 2 --side "$side" \
    --matches 1 --duration 10 --workers 2 --seed-start 10900 \
    --latency 0.13 --loss 0.01 --noise 0 \
    --out "rm_runs/${run_id}_smoke_${side}"
done

for side in red blue; do
  "$py" -m rm_rl.waypoint.radar_sim evaluate \
    --ckpt "rm_runs/${run_id}_cls/best.pt" \
    --baseline "$baseline_path" --opponent "$opponent_path" \
    --modes baseline rule radar radar_hysteresis \
    --confirm-s 1 --min-hold-s 2 --side "$side" \
    --matches 4 --duration 420 --workers 4 --seed-start 11000 \
    --latency 0.13 --loss 0.01 --noise 0 \
    --out "rm_runs/${run_id}_dev_${side}"
done
```

检查：预测/控制器异常为零，输出合法，回退次数与预期输入缺失一致；查看轨迹中的模型提议和实际目标，检查补给响应、抖动、卡住、死亡恢复。只有这些检查合理后才进行长跑。

## 9. 独立大样本评测

下面模板用种子 12000–12029，红蓝双方各 30 × 4 场，总计 240 场。同一对比实验保持执行器、队友、对手、通信条件、时长一致，只改变待比较策略。

**必须显式指定 checkpoint。** `radar_matrix.py` 现已支持 checkpoint、教师、对手、执行器、滞回与通信参数，以及哈希校验的断点续跑。以下旧模板采用 `radar_sim`，其输出目录必须为空。不同代码版本不要共用输出目录，也不要篡改旧 manifest 来绕过版本校验。

```bash
for side in red blue; do
  "$py" -m rm_rl.waypoint.radar_sim evaluate \
    --ckpt "rm_runs/${run_id}_cls/best.pt" \
    --baseline "$baseline_path" --opponent "$opponent_path" \
    --modes baseline rule radar radar_hysteresis \
    --confirm-s 1 --min-hold-s 2 --side "$side" \
    --matches 30 --duration 420 --workers 6 --seed-start 12000 \
    --latency 0.13 --loss 0.01 --noise 0 \
    --out "rm_runs/${run_id}_test_${side}"
done
```

同一组候选教师的公平评比可共用预先封存的测试种子；一旦根据这些测试结果修改模型，它们就成为开发数据，下一轮最终结论要用新的留出集合。

汇总两侧（调用现有聚合函数，按 seed 合并红蓝后 bootstrap，不把 60 场当成 60 个独立 seed）：

```bash
"$py" - "$run_id" <<'PY'
import json, sys
from pathlib import Path
from rm_rl.waypoint.radar_matrix import aggregate
run_id = sys.argv[1]
rows = []
for side in ('red', 'blue'):
    p = Path('rm_runs') / f'{run_id}_test_{side}'
    rows.extend(json.loads((p / 'results.json').read_text()))
expected = {(seed, side, mode) for seed in range(12000, 12030)
            for side in ('red', 'blue')
            for mode in ('baseline', 'rule', 'radar', 'radar_hysteresis')}
actual = {(r['seed'], r['side'], r['mode']) for r in rows}
assert actual == expected and len(rows) == len(expected), '不完整或存在重复场次'
assert all(r['duration_s'] == 420 for r in rows), '存在非完整时长对局，需单独审查'
assert len({r['engine_hash'] for r in rows}) == 1
assert len({r['rules_hash'] for r in rows}) == 1
out = Path('rm_runs') / f'{run_id}_test_summary.json'
assert not out.exists(), '汇总已存在，先检查版本，不覆盖'
out.write_text(json.dumps(aggregate(rows), ensure_ascii=False, indent=2))
print(out)
PY
```

该汇总检查身份/数量/引擎一致性；还需检查两侧 manifest 的 checkpoint、执行器、对手及传感器配置一致，确认不是拿了别的实验目录。若合法规则允许提前结束，对时长断言的失败应审查而非强行补齐时间。

## 10. 如何判读与决策

主指标在开跑前指定。历史实验以造成伤害为主，死亡、存活、胜率、切点等为辅助；未来若以守点为主，应先在仿真中实现相应指标，不得把伤害默认当作最终任务目标。

- 展示红蓝分别结果与合并结果，并报告按 seed 配对的差值和置信区间。
- 滞回与原学生共用权重与输入，主要用于判断输出稳定机制的影响。
- 普通哨兵使用原 Arena 观测，其比较是系统级比较；规则与学生共用雷达边界。
- 均值更好但置信区间跨零，写“收益未确认”；不能写“效果相同”或“已证明不劣”。非劣性需要预先指定允许差值。
- 到达率分母是实际目标段，减少切点会改变分母。联合查看目标附近停留时间、到达段数、成功段耗时、伤害、生存，不把到达率单独当导航进步。
- 成功段到达耗时不包含失败段；`stuck_cmd_s` 是距离目标 >1m 且速度 <0.1m/s 的代理，不是经过验证的所有卡死事件。
- 净 HP 损失只是受伤代理，可能漏掉同一时间的治疗/伤害抵消。
- 当前 matrix 聚合不提供胜率差置信区间，需要额外按 seed 计算，不能把胜率点估计直接解释为统计优势。
- 当前固定对手与固定扰动不能证明所有局势泛化。后续追加不同对手、延迟/丢包、位置误差、关闭回传/敌方通道等独立评测；先确认哪些字段本来就能获取。

验收结论应选明确层级：管线已跑通 / 学会部分教师行为 / 指定仿真条件下有收益 / ROS 消息回放一致 / 实机链路验证通过。当前历史版本只达到仿真研究范围，未通过真实协议、ROS 2 回放或实机部署验收。

## 11. 下次更换 agent 的最短检查单

- [ ] 教师路径、依赖、观测条件、控制对象与目标提取方式已验证。
- [ ] 输入有来源；暂定字段明确标注；schema 和坐标合同冻结。
- [ ] 新教师目标被候选点覆盖，或输出设计已经升级。
- [ ] 已处理执行目标与底层移动/姿态判断不一致问题；不混入旧版结果。
- [ ] 数据覆盖红蓝、补给、守点、死亡恢复和关键转移，整场分割且无重放泄漏。
- [ ] 分类诊断完成，不仅看总体准确率。
- [ ] 原学生和滞回版引用同一新权重；补给类别标识正确。
- [ ] 开发测试通过后冻结参数，最终测试无调参污染。
- [ ] 新权重被显式传给评测器，没有误跑硬编码旧模型。
- [ ] 逐场轨迹、完整版本记录、配对统计与局限已归档。

历史相关规划文档中的协议速率、字段归属或验收阈值，不应自动视为已核实事实。实际实现以代码与各实验 manifest 为准；真实来源以正式协议及 radar27 的解析/消息发布实现核对。

## 12. 当前清理后的保留范围（2026-10-29）

当前只保留 `rm_runs/radar27_cls_v1/best.pt` 的原始权重及其训练产物，输入仍为 `radar27-ground-v1`，滞回仍为确认 1 秒、最短保持 2 秒。保留 `data/radar27_pilot_v2` 和 `rm_runs/radar27_matrix30_v1`，权重没有重新训练或修改。

前压模型、前哨归属 v2/v3 状态机、前压动作 JSON、专用蒸馏流水线及专用测试已移出项目。103 场实验记录与分析位于 `rm_runs/reports/opus55_s27o_assault`，不含前压权重。其他历史模型和冒烟产物也已移出。

保留通用训练器、动作合同校验、教师异常检查、参数化 matrix，以及 `goal-before-posture-v2` 执行器修复。`radar_sim evaluate` 默认指向保守模型并启用滞回。旧 240 场评测使用 legacy 执行器；复现历史必须显式 `--executor legacy`，使用修正版的结果需另行记录，不能冒充旧版复现。

当前单一模型入口和依赖说明见 `rm_rl/waypoint/README.md`。以后增加教师时，应重新建立独立的输入/输出合同，不能重新混入已清理实验的 schema。

## 13. 普通哨兵蒸馏执行记录（2026-10-29）

本次教师为 `/home/delphine/rm/arena_strategy_backup/strategy3_baseline.py`，`TACTIC=balanced`，仅蒸馏 slot 7 选点。源代码分支确认只有己方中央高地与己方补给两个点。动作合同为 `configs/radar/baseline_two_points.json`，补给索引 1。学生使用 `radar27-protocol-20261029-v1`（318 维）和修正执行器 `goal-before-posture-v2`，不改变已完成的新协议保守模型及旧 315 维权重。

教师的己方/队友虚弱状态在学生输入中不可得；这项可模仿性限制必须保留，不能从 Arena 偷补。红蓝 30 秒短采集共 600 条，目标映射误差为 0，教师异常为 0。正式采集 15000–15019 红蓝共 40 场，整种子分组验证；严格要求两类在训练与验证中都有样本、最大目标偏差不超过 0.05 m，失败即停，不过滤标签。训练 40 轮，滞回确认 1 秒、最短保持 2 秒。

流水线 `scripts/arena/distill_baseline27.py` 依次采集、审计、训练、开发和测试。开发种子 15100–15101，共 8 场；最终种子 15200–15204，四策略共 40 场，加现有新协议保守滞回模型参考 10 场，总计 50 场。测试种子没有用于本次训练/开发。双方使用相同输入合同、执行器和对手；参考模型也在这些新种子上重跑。状态、数据哈希、教师与保留模型哈希、各阶段日志见 `rm_runs/radar27_baseline_v1/`。

前文部分段落记录的是早期实现：目前已支持自定义动作表、checkpoint 中的补给索引、同 seed 红蓝分组验证、教师内部异常计数、自动分类诊断及修正后的执行器。本次以本节的固定配置、实际代码及 manifest 为准。

## 14. 多教师试验入口（2026-10-31）

多教师试验实现见 `scripts/arena/distill_multiteacher27.py` 和 `rm_rl/waypoint/README.md` 的多教师章节。必须先验证组合教师，再蒸馏学生。所有老师在同一实际轨迹上连续维护独立记忆；混合答案由可记录的规则选择，不用多数投票宣称最优。

本次增加独立 321 维 schema、五点动作合同与任务门控。旧 318 维与 315 维 checkpoint 不改动。采集必须保存各教师建议及选择原因；三任务、五动作覆盖不足时停止，不为了凑类别注入虚构目标。短测试和 pilot 属于开发，不能混入正式评测结果。任务门控仅使用协议缓存信息，不能读取仿真控制真值；真值用于评测指标计算。

### 14.1 V1 覆盖失败后的 V2 修订

V1 停止于数据审计，不能跳过缺失类别检查。V2 使用独立 schema 和新目录，具体门控阈值、回放局限、12 场开发对照及覆盖门槛见 waypoint README 的 V2 小节。不得把反事实回放当作闭环提升证据。最终评测维持用户指定的 100 场；既有单教师 checkpoint 保持不变。

### 14.2 V3：细分控制状态（2026-11-01）

用户要求优化原门控，不更换教师。独立模块 `multiteacher_v3.py`、schema `radar27-multiteacher-v3` 保留 V2 的血量/弹量滞回和 10 秒稳定要求。己方临时控制且敌方明确未控制时，可累计稳定时间；己方明确未控制、敌方完全/临时控制立即否决。未知不允许首次前压；已经前压时，仅允许距离最后一次有效控制观测不超过 0.5 秒的宽限。短暂未知暂停稳定时间累计，超时重置。这个宽限是在协议有效期检查之后的额外宽限，不等于数据总年龄只有 0.5 秒。临时控制并不证明有队友留守，仍须以闭环效果判断能否采用。

保持原三教师、五点输出及 318 维协议输入，附加三个本地任务状态位；所有控制判断只读协议特征。V1/V2 模块、数据和既有模型保持原样。trace 新增控制分类及双方控制字段证据。

`analyze_multiteacher_control.py` 用同一批 V1 轨迹比较 V2、仅临时控制放宽、仅未知宽限、完整 V3。149,498 条有效样本中，敌方中央点选择分别为 289/473/362/556 条，涉及 4/20/4/21 个红蓝对局文件；对局文件不等同于独立种子，连续帧不等同于独立样本。305 处缺帧重置门控，回放不能作为战绩提升证据。

70 项单元测试通过，6 场 30 秒检查无策略错误。完整 pilot 为种子 16000–16001 × 红蓝 × composite/composite_v2/baseline，共 12 场，每场 420 秒，12 workers。目录 `rm_runs/radar27_multiteacher_v3/pilot`，状态以 progress.json 为准。本阶段没有训练新学生。继续前检查守点完全控制时间、死亡、伤害和五点标签覆盖；完全控制下降不直接等于被敌方夺占。正式学生评测仍为 100 场，pilot 不计入。

V3 蒸馏已接入 `scripts/arena/distill_multiteacher27_v3.py`：校验并等待已启动的 pilot，通过守点/生存和前压覆盖检查后，自动采集种子 18100–18119 红蓝 40 场；覆盖审计后训练 40 轮；开发 18200–18201 共 8 场；正式评测 18300–18309 共 100 场。12 workers，独立数据目录 `data/radar27_multiteacher_v3` 和模型目录 `rm_runs/radar27_multiteacher_v3/model`。以 `pipeline_status.json` 和各阶段日志为准，等待 pilot 不表示已开始权重训练。覆盖不足或 pilot 明显退化时保留审计结果并停止，不补造标签。启动带文件锁以防重复流水线；已有实验用 `--resume`，中断训练不自动覆盖旧模型目录。

### Arena 版本切换（2026-11-01）

用户指定后续使用 `/home/delphine/下载/Arena-1-0.8.0-beta.2-linux-x86_64.AppImage`，SHA-256 `31e51e21fabc0e21c71794971ecf1cd67e39567643ea559b41dad4d45706b4e1`。其仿真 app 解压于本地忽略目录 `arena_ref/arena-0.8.0-beta.2/app`，`radar_sim.APP` 和多教师/matrix runner 默认指向此处。之前 V3 100 场使用旧运行时，不能当成新版本结果。两版规则文件和二进制哈希均不同。

新版 examples 不含旧版前压教师和 hold 对手；当前仍从旧 runtime 路径明确加载这些策略代码，在新版引擎及 SDK 上运行，需保留来源和哈希，不应说它们是新版内置策略。新版本两批各 4 场 10 秒的组合教师/普通哨兵及学生滞回/普通哨兵冒烟完成，策略无异常；70 项单元测试通过。这只验证基础接口，不能证明完整比赛兼容或效果不变。后续正式实验需使用新版本重新评测，仔细核对阵容与规则。旧实验 manifest 源码哈希变更后不可直接 resume；应创建新目录。

### 2772 教师选点对照（2026-11-02）

用户授权比较现有 GPT 2772 与新版 Opus 2772 中央高地哨卫、固守。入口 `scripts/arena/compare_2772_teachers.py`，产物 `rm_runs/arena080beta2_2772_teacher_compare_v1`。固定新 Arena 0.8.0-beta.2、双方哨兵 2772、其余阵容 2711/2731/2732/2761、普通 balanced 执行器和队友。对手使用固定旧版 guard/assault 策略，避免更新对手混入变量。两个新种子 19400/19401 × 红蓝 × 三教师 × 两对手，共 24 场 420 秒比赛；另有种子 19399 的 12 场 10 秒冒烟。12 workers。

每位教师收到相同的原生 Arena 观测，在各自状态中连续执行；当前选中教师只提供目标坐标，其余动作丢弃，坐标交给统一执行器。无多教师门控、无目标滞回、无五点量化，未蒸馏或更新学生。影子教师也在同一轨迹上提出建议，用于比较真正的选点分歧。允许范围外的固定点映射标为 other_coordinate，不修改原坐标。记录己方前哨被敌方 full/temporary 控制的时间、进入敌方控制的次数、己方完全/临时控制时间、哨兵伤害和死亡及目标分布。初始已被敌方控制不计作本场新夺取事件；持续时间照计。原生教师比雷达学生知道更多，不能把本对照解释为雷达输入下的学生效果，也不能解释为三教师完整原生控制器的强弱。每教师每对手仅 4 场，结论属探索性。状态见 status.json 和 comparison/progress.json。


### V4 三教师与扩展评测（2026-11-02）

用户指定三教师：新版库 d91ddf… 中的 Opus 2772 assault、Opus 2772 guard，以及冻结的普通 balanced 基准代码。入口 `scripts/arena/distill_multiteacher27_v4.py`；明确配置 `configs/radar/multiteacher_v4_experiment.json`；通用 runner `rm_rl/waypoint/research_run.py`。三教师只给己方中央/补给/敌方中央三个目标，采用新 schema `radar27-multiteacher-opus-v4`、321 维输入和三点输出，不伪造 A/B 标签。复用冻结 V3 门控及原先三个防守威胁检测锚点，输出缩减不会改变威胁区域。只采纳教师建议；教师名多样性不等同于目标多样性，单独统计同局面两两分歧。

三类对手：新版库 Opus guard、Opus assault、新版内置 GPT-6.1-Sol-Max 三叉戟。双方固定使用 2711/2731/2732/2761/2772 阵容和同一普通底层执行器；三叉戟未使用其原生推荐阵容，这属于固定硬件下的策略比较。原生基准策略知道完整自身信息；旧 315 维学生也与新协议学生的信息条件不同，结果应分别标注。

流程：36 场 10 秒兼容短测（最初一次因旧 schema 缺少新字段的日志读取错误而失败，修复后 smoke2 全部通过）；24 场 pilot（20000–20001）；60 场采集（20100–20109 × 三对手 × 红蓝）；40 轮训练；12 场开发（20200–20201）；180 场正式测试（20300–20304 × 三对手 × 红蓝 × 六策略）。六策略为新 V4 学生、旧 V3 多教师学生、新协议保守学生、普通两点学生、早期 315 维保守学生以及原生普通基准。所有学生只使用带滞回模式。pilot 每对手平均敌控时间占比恶化超过 15 个百分点或平均死亡增加超过 1.5 时停止复查；前压建议不足 10 次亦停止。数据按种子整体划分，保持同种子红蓝/所有对手在同一集合；要求三动作三任务训练/验证均覆盖、前压标签至少训练 100/验证 30 条且各来自至少两个种子，未通过时不造样本。

守点评估 `defense_audit.py` 仅用真值做统计：敌方 full/temporary 控制时间与比例、独立进入敌控次数、恢复己方控制耗时及未恢复事件、威胁出现后发出回防坐标及到达的延迟、危险期间己方中央无人覆盖的位置代理指标、前压时长及前压期间/后 10 秒被夺点的关联事件。己方临时控制不算被敌方夺取；实际比赛可能早结束，因此同时报告时长和比例。回防机会包含死亡期间发生的威胁，不等同于纯推理反应时间；未回防不能从均值中隐去。前压与失守关联不作为因果证明。

trace 保存原始模型评分、门控后评分、提议/执行坐标、任务/滞回理由、雷达血量和弹量、真值威胁及阵地状态（真值不入网络）。`analyze_research_eval.py` 按对手分别比较，按种子聚类的配对 bootstrap 给描述性区间；每对手仅 5 个种子，不能把连续帧当独立样本。输出目标/任务/血量分布、选点片段及选取敌控比例中位对局的轨迹图。四份旧权重通过哈希保护，归档前压学生没有可用权重，不列入对照。正式产物在 `rm_runs/radar27_multiteacher_v4`，数据在 `data/radar27_multiteacher_v4`，状态以 pipeline_status.json 为准。

### V3 雷达信息对齐版（2026-11-04）

用户要求按“真实可得信息对齐教师/学生、显式补足历史记忆”的原则重训 V3。独立入口 `scripts/arena/distill_multiteacher27_v3_aligned.py`，配置 `configs/radar/multiteacher_v3_aligned_experiment.json`，产物 `rm_runs/radar27_multiteacher_v3_aligned`，数据 `data/radar27_multiteacher_v3_aligned`。原五份权重通过哈希保护。此版本是原 V3 三教师**选点逻辑的协议化适配**，不是原生教师不变的重新训练，也不是 V4 三点模型。

保持 V3 五点坐标、任务门控、动作屏蔽和 1 秒确认/2 秒保持滞回；不借此修改已发现靠近新版卡区外侧的 B 点。输入 schema 为 `radar27-multiteacher-v3-aligned-v1`：318 个原协议特征 + recovery/resupply 两个本地记忆位 + 三任务位，共 323 维。恢复记忆进入血量 <24%，退出 ≥85%；补弹记忆在已接收比赛时间超过 20 秒且允许发弹量 <30 时进入，≥100 时退出。有效死亡信息清空两位，未知保持已有记忆，不伪造新观测。两个位由 `InputState` 从收到的协议缓存生成，在采集和学生运行时使用同一实现。

标签只由 `teacher_suggestions(features)` 产生，不执行原生教师的 Arena `act()`。源教师文件只用于记录来源哈希。适配差异：

- 原 balanced/assault 的己方虚弱条件无法取得，明确移除；不向观测填入伪造的 `weak=false`。
- 队友掩护改为有效位置与正血量的几何近邻近似；没有己方队友 max_hp、虚弱、翻倒或真实卡区激活，不能声称近邻等于有效占卡。
- GPT 的中央卡 owner 分支改为双方对整个前哨阵地的明确控制报告；未知不当成已失控，冲突不当成安全。
- GPT 恢复只在固定己方 A/补给之间按距离选择；原地恢复和敌方前哨恢复不在既有五点词表内，明确不复刻。所有最终标签仍须来自适配教师建议，不能为凑覆盖补造样本。
- 不增加未实测的原始协议字段，不改变字节格式或假装已完成 ROS/串口接入。当前己方状态仍依赖回传；底层执行器、队友和对手保留 Arena 信息；定位缺失的原生回退仍只适用于仿真。

流程：12 场 10 秒 smoke；12 场完整 pilot，组合教师与旧 V3 在 Opus guard/assault、三叉戟上同种子换边对比；通过粗筛后采集三对手 × 十种子 × 红蓝共 60 场；按整种子分割。审计逐条从学生向量重建教师标签、检查五动作/三任务覆盖，前压至少训练 100/验证 30 条且各至少两种子。40 轮训练后开发 12 场，最后五对手（再加 Gemini hunter、Step echo）× 五个新种子 × 红蓝 × 新旧两个学生共 100 场。两学生均强制滞回。主指标敌控时间比例，辅助生存、恢复、到点与伤害；旧 V3 在旧引擎训练，因此对照衡量完整系统差异，不能独立归因于教师信息对齐。详细种子和停止条件见配置/入口脚本。85 项测试通过；是否完成训练须查流水线状态，不能将适配教师成绩称为学生成绩。

2026-11-04 扩量继续：用户明确要求直接采集、训练和对照，预检表现退化改为警示，不再据此终止。历史预检保留并校验源文件哈希；数据有效性、标签复现、样本覆盖检查仍执行。新配置 `configs/radar/multiteacher_v3_aligned_expanded_experiment.json`，独立产物 `rm_runs/radar27_multiteacher_v3_aligned_expanded`、数据 `data/radar27_multiteacher_v3_aligned_expanded`。20 个采集种子 × 3 对手 × 红蓝 = 120 场，按种子隔离训练/验证；训练 60 epoch，取验证集最佳权重。开发对照 12 场，正式对照 100 场（新旧各 50；5 对手 × 5 种子 × 红蓝 × 2 学生），保持 12 workers 和滞回。正式评测种子不进入采集，hunter/echo 不进入本轮采集。通过 `--pilot-performance-advisory --prior-pilot rm_runs/radar27_multiteacher_v3_aligned/pilot` 记录继续理由；不改变原始停止记录、不覆盖旧权重。

### V3 recovery-v2（2026-11-04）

依据输入对齐版的低血量中央标签占比 74.8% 诊断，新增 `multiteacher_v3_recovery.py` 和 schema `radar27-multiteacher-v3-recovery-v2`。仍为 323 维和原五点。恢复记忆与任务门控统一为血量 <25% 进入、≥60% 退出；有效自车信息下，恢复教师标签统一为补给，恢复动作屏蔽仅放行补给。恢复不再要求己方完全控点或队友掩护。不将此规则保护描述成网络独立学会撤退；缺失自车信息仍不生成标签。旧 v1 模块和权重保持不变。

入口 `scripts/arena/distill_multiteacher27_v3_recovery.py`，配置 `configs/radar/multiteacher_v3_recovery_v2_experiment.json`，独立产物/数据路径后缀 `radar27_multiteacher_v3_recovery_v2`。12 workers，重新采集 120 场、训练 30 epoch，验证集选最佳。先复演旧 V3 的 10 场已存评测；只有条件和依赖哈希一致、注册表仅追加新 schema、确定性结果逐项一致才复用旧 V3 的 50 场，否则重跑全部参考场。旧代码注册表快照保存在 `rm_runs/radar27_multiteacher_v3_recovery_v2_setup`。6 场新组合教师预检记录低血量补给指令时间占比及与原组合教师/旧 V3 差值；表现为警示，实际恢复行为和数据完整性为检查项。正式 100 场为已观察种子的回归比较（新 50 + 旧 50），另跑新种子 21000/21001 的 40 场新旧配对并单独报告，不用该组结果调整本轮权重。训练/验证按整种子隔离，五动作/三任务覆盖、全量标签复现检查保留。

### 新版 V3 执行专项研究（2026-11-06）

用户授权在约两到三小时内诊断、复现、单项优化和回归，仅研究 recovery-v2。入口 `scripts/arena/run_v3_execution_study.py`，配置 `configs/radar/v3_execution_study.json`，结果 `rm_runs/v3_execution_study`；12 workers，流水线运行上限 9600 秒，支持 --resume。当前/候选均用同一 recovery-v2 权重；不比较旧 V3、不改输入合同或恢复门槛、不自动替换生产候选。独立 runner `execution_study_run.py` 记录实际动作、车体朝向、姿态、脱困次数与地形包围盒信息，真值仅供评估。候选仅对哨兵的 unstick 判据作一项实验：车体转向不再豁免平移停滞，小于 0.2 的对正移动命令豁免；这是待验证假设，并未证明它是历史不到位事件的根因。

8 场诊断/重复（20900，两对手双阵营），16 场固定中央/补给 180 秒有敌人场景（22000，两对手、当前/候选执行器），8 场开发（22010），40 场五对手新种子回归（22100–22101）。固定目标仅为执行测试，不视作模型表现；从正常出生状态开始，未声称支持任意状态恢复或无敌人场景。完整阶段为 4+4+16+8+40=72，另有8场10秒冒烟。93项测试通过。逐阶段 diagnosis.json 与 final_analysis.json 保存结果；任何收益须归于执行器修改，不能冒充网络训练提升。
