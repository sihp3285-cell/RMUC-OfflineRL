# 雷达站 → 哨兵 waypoint 决策模型：蒸馏方案

> 口径：模型输入雷达/裁判/己方遥测，输出**一个前往坐标点** `(x, y)`；哨兵的导航、避障、瞄准、开火由既有下游控制器负责，不在本模型范围内。
>
> 这份是“蒸馏方案”，不是完整 RL 训练方案。先做纯蒸馏（BC + DAgger），跑通闭环与导出；如果还要超过教师，再接可选的 IQL/AWR + PPO+KD（第 8 节）。

---

## 0. 一页结论

| 项 | 选择 |
|---|---|
| 教师 | `gpt61_2027_adaptive_2772` 的 `sentry()` 内 `goal`，加 2–3 个策略库教师做集成 |
| 标签 | 教师目标点 → 最近**可通行候选点**；集成投票/中位数；低置信样本降权 |
| 学生 | 候选点打分器（K=32–64），输出 argmax 的坐标；可选连续残差 |
| 观测 | 雷达全局航迹（带噪声/延迟/丢帧）+ 己方遥测 + 地图锚点特征；不用车载 `enemies` 真值 |
| 训练 | BC 2–5 万步 → DAgger 2 轮 →（可选）AWR/PPO+KD |
| 部署 | 纯 Python 小 MLP，<50 KB，1–10 Hz，p99 <20 ms；雷达站侧可用 PyTorch |
| 验收 | 离线 top-1 ≥85%、点误差 ≤0.8 m；闭环到达率 ≥95%、卡墙 <1%、控制度不低于教师 −2 pp |

**一句话**：教师给“去哪”的标签，学生学“在当前雷达局面下选哪个锚点”，下游控制器不动；先蒸馏，再谈 RL。

---

## 1. 目标与边界

### 1.1 输入

- 雷达航迹：每个敌方槽位的全局位置、速度、最后更新时间、置信度/协方差、是否丢失；
- 预测：敌方 1 s / 3 s 预测位置；
- 己方：哨兵/队友位置、血量、弹量、存活、姿态、是否被压制；
- 地图：控制点归属/进度、基地/前哨血量、制高点/掩体/隘口/补给锚点；
- 宏观：时间、控制度差、伤害差、经济、剩余时间。

### 1.2 输出

- 场地坐标 `(x, y)`，`x∈[0,28], y∈[0,15]`；
- 红方坐标系；蓝方镜像；
- 输出必须可通行、可到达；禁入区/墙内点由候选集或投影保证。

### 1.3 下游

固定不动：

- 导航/避障：`drive()` 或实际哨兵路径规划；
- 云台/弹道：`firing_solution()` / 自瞄；
- 开火/热量/弹量：既有门控；
- 姿态/跳跃：既有控制器。

**只在训练和评测中固定下游，才能把 waypoint 的收益单独归因。**

### 1.4 成功标准

- 离线：候选点 top-1 一致率、点误差、ECE；
- 闭环：胜率、控制度、制高点时间、暴露时间、到达率、卡墙率、转点距离；
- 工程：纯 Python 延迟、源码体积、异常回退。

### 1.5 雷达信息波字段（按 radar27 消息契约）

信息波能进模型，但**优先用 `FusedTargetArray` / `FusedTarget`，不要直接拿 `RadarMap` 的像素坐标**。

#### A. 首选：FusedTargetArray

`FusedTarget` 的字段（`radar27_interfaces/msg/FusedTarget.msg`）：

| 字段 | 语义 | 进模型怎么用 |
|---|---|---|
| `slot_idx` | 固定 10 槽位（红 0–4，蓝 5–9；0=英雄…5=哨兵） | 槽位 one-hot / 固定列 |
| `team_id` | 1=红，2=蓝 | 只取敌方；己方用于态势 |
| `class_id` | 英雄/工程/步兵3/步兵4/哨兵 | class one-hot；不要和 2027 槽位号混用 |
| `valid` | false 时**不得使用坐标** | mask；无效置零 |
| `source` | TRACKED / PREDICTED / PRIOR | one-hot；PRIOR 是猜点，不是实测 |
| `world_x/world_z` | 雷达世界坐标，米；`world_y` 固定 0 | 转 field/canonical 后再进网络 |
| `confidence` | 跟踪/先验置信度 | 连续特征；低置信降权 |
| `lost_duration_s` | 丢失时长 | 连续特征；越大越不可信 |
| `source_stamp` | 原始观测时间戳 | 算 age；串口限频/延迟检查 |

`FusedTargetArray` 的 `header.stamp` 是最新 `world_targets` 的图像时间戳；`targets` 固定 10 个槽位。串口节点应按协议限频，并检查每个目标的 `source_stamp`。

#### B. 更全：WorldTarget

如果信息波能带 `WorldTarget`，再加：

- `velocity_x/velocity_z`：做 1 s / 3 s 预测；
- `state_covariance` / `measurement_covariance`：不确定度；
- `observed`、`tracking_state`、`position_source`：区分实测/跟踪/预测；
- `detection_confidence`、`tracking_confidence`；
- `last_observed_time`、`lost_duration_s`；
- `measurement_x/z`：原始测量。

#### C. 先验/战术：PriorPrediction + MapTactics

- `PriorPrediction`：`prior_confidence`、`normalized_entropy`、`reachable_probability_mass`、`blind_zone_probability_mass`、`lost_duration_s`、`candidates`。这些对“敌方可能藏在哪”很有价值。
- `MapTactics`：`engineer_on_island`、`opponent_attack`、`our_attack`、`opponent_near_fortress`，4 个布尔量直接进全局特征。
- `MatchState.own_team`：1=红、2=蓝；用于镜像，不要从坐标猜。

#### D. 兜底：RadarMap（不推荐直接进网络）

`RadarMap` 的注释写得很清楚：

- 坐标是 **map.png 像素**，不是米制 world/field；
- 缺失目标以 **0 填充**，不能把 0 当成真实地图原点；
- 固定 6 槽：1–5 号 + 哨兵（索引 5），索引 4 为空；
- 没有每目标的时间戳/置信度，只有 header。

如果信息波只有 `RadarMap`，必须先反算：

```python
# decision_node.cpp 的正变换：
# px = world_x * W / 15 + W/2
# py = world_z * H / 28 + H/2
world_x = (px - W / 2.0) * 15.0 / W
world_z = (py - H / 2.0) * 28.0 / H
field_x = world_z + 14.0 if world_z_toward_blue else 14.0 - world_z
field_y = world_x + 7.5
```

然后按 `team_id` 做 canonical 镜像。**不要**把像素值直接喂给 MLP；也不要用 `x==0 and y==0` 判断缺失（0,0 是合法像素），应按协议把 0 当缺失。

#### E. 统一坐标变换

`radar27` 的唯一实现是 `rm_field/field_geometry.hpp`：

```cpp
world_to_field(world_x, world_z, world_z_toward_blue, 28.0, 15.0, field_x, field_y);
field_to_canonical(field_x, field_y, team_id, 28.0, 15.0, canonical_x, canonical_y);
```

Python 侧照抄同一公式：

```python
def world_to_canonical(wx, wz, team_id, world_z_toward_blue=True):
    field_x = wz + 14.0 if world_z_toward_blue else 14.0 - wz
    field_y = wx + 7.5
    if team_id == 2:  # blue -> red canonical
        field_x, field_y = 28.0 - field_x, 15.0 - field_y
    return field_x, field_y
```

注意：

- `world_z_toward_blue` 来自标定，不能每帧变；
- `calibration_version` 不同的消息不能混；
- `world_y` 固定 0，不是高度；
- 红蓝镜像只做一次，避免“镜像的镜像”。

#### F. 建议的雷达特征块

每个敌方槽位 16–20 维：

- `valid`、`source` one-hot(3)、`class` one-hot(5)；
- canonical 相对位置（ego 局部系）、距离；
- `vx/vy`（或 1 s / 3 s 预测位移）；
- `confidence`、`lost_duration_s`、`age = now - source_stamp`；
- `cov_trace`（有则用，无则 0）；
- `predicted_occupied`（是否落在候选点附近）。

全局 8–12 维：

- 有效目标数、平均置信度、最大 age、`source` 分布；
- 雷达在线/丢包/延迟、`header.age`；
- `MapTactics` 4 个布尔；
- 敌方最近距离/威胁总和。

候选点特征再加：

- 每个雷达目标到候选点的距离/到达时间；
- 目标预测位置对候选点的覆盖；
- 雷达置信度加权的威胁。

#### G. 训练时怎么合成

不要只加高斯噪声；按真实信息波字段合成：

- `valid` 概率、`source` 分布（TRACKED/PREDICTED/PRIOR）；
- `confidence` 分布、`lost_duration_s` 分布；
- `source_stamp` 延迟（0–1.5 s）；
- 槽位丢失/错类/红蓝混淆；
- `RadarMap` 的像素量化与 0 填充（如果只能用它）。

最好直接录一段真实 `FusedTargetArray`，统计字段分布后再合成；这比拍脑袋设噪声参数可靠。

### 1.6 无线电链路全量遥测（比雷达航迹更强）

如果无线电链路能给到下面这些字段，**主输入就从“雷达航迹”升级为“全量遥测”**；`FusedTargetArray` 只作为位置缺失时的兜底。问题从部分可观测变成“近似全观测 + 链路延迟”，蒸馏主流程不变，变的是观测编码。

#### A. 单机器人遥测

| 块 | 字段 | 用途 |
|---|---|---|
| 身份 | `team_id`、`slot`、`role`、`model` | 固定槽位/兵种编码；2027 无工程、6 号是空中 |
| 位姿 | `x/y/z`、`vx/vy`、`yaw`、`quaternion`（可选） | 候选点距离/到达时间/朝向；蓝方镜像到红方 canonical |
| 生存 | `hp/max_hp`、`alive`、`respawn_at`、`level` | 威胁/可击杀性/复活节奏 |
| 火力 | `ammo`、`heat/max_heat`、`launcher_state`、`cooldown` | 对手是否还有火力；己方是否需要回补 |
| 增益 | `buffs[]`（id、层数、剩余时间）、`attack_multiplier`、`defense`、`vulnerability`、`speed`、`cooling` | 目标威胁/承伤；增益点争夺价值 |
| 装甲 | 4 块装甲的 `hp/state`、`last_hit_time`、`last_attacker` | 受击方向、集火对象、绕后收益 |
| 运动 | `chassis_power`、`supercap`、`grounded/tipped`、`leg_height` | 机动能力/是否可救援 |

#### B. 队伍遥测

- `economy_remaining`：当前可花金币；
- `economy_total`：本局累计获得/总经济；
- `income_rate`、`next_income_at`：节奏；
- `tech_level`、`upgrade_progress`；
- `control_points`：四个控制点归属/进度；
- `base_hp`、`outpost_hp`、`outpost_owner`；
- `buff_points`：己方/对方各增益点的 `owner/active/progress/remaining_time`；
- `kills/deaths`、`damage_dealt/taken`、`ammo_purchased`。

**对方各增益点被激活状态**单独作为全局特征：它决定“去争夺/去防守/去换家”的收益，直接进候选点打分。

#### C. 装甲受击事件

每条事件建议字段：

```text
t, attacker_id, victim_id, plate_id, damage, projectile_type,
hp_before, hp_after, is_kill, x, y, z
```

用法：

- 最近 8–16 条事件做事件编码（时间衰减）；
- 每个机器人聚合：最近 2 s / 5 s 受击次数、伤害、最后攻击者、最后受击方向；
- 攻击者-受害者矩阵：谁在打谁、集火目标、被压制队友；
- 候选点特征：该点是否在最近受击方向/火力线上、支援队友的到达时间；
- 奖励：伤害交换、受击风险、救援收益；
- 辅助任务：预测下一 1 s 是否受击/哪个装甲板受击，提升表征。

#### D. 链路元数据

- `seq`、`send_time`、`recv_time`、`rate_hz`；
- `loss_rate`、`latency_ms`、`stale_fields`；
- 每个字段/事件的 `age`；
- 事件时间用 `t`，不要用接收时间；训练时只允许 `t <= now` 的事件。

#### E. 编码建议

- 10 个机器人 token，每个 32–40 维；共享 MLP → mean/max pooling（或 10-token 小 attention）；
- 全局队伍向量 30–40 维（经济、控制点、增益点、基地/前哨）；
- 事件摘要 20–30 维（最近受击、攻击者矩阵、增益激活）；
- 候选点特征 20–24 维（距离、到达时间、威胁、掩体、控制压力、支援）；
- 总输入 300–500 维；hidden 128–192；纯 Python 仍 <50 KB；
- 训练时做 **field dropout**（随机屏蔽经济/增益/受击/敌方血量），保证链路降级时还能用。

#### F. 与雷达方案的关系

- 位置：优先用无线电全量位置；缺失/超时再用 `FusedTargetArray` 兜底；
- 血量/弹量/增益/经济/受击：无线电独有，雷达没有；
- 教师 2772 仍用车载视野，标签仍有效；学生信息更强，不要求复制教师的信息劣势；
- 可选：用全量遥测做一个“全观测脚本教师”（候选点打分/一步 rollout），生成比 2772 更强的 waypoint 标签，再蒸馏给学生。

#### G. 主要坑

- **可见性不对称**：己方全量、对方可能只有位置/血量/弹量；缺字段要 mask，不要补 0 当真实值。
- **经济语义**：`remaining` 是可花费，`total` 是累计；不要混成一个特征。
- **增益**：层数、剩余时间、刷新/叠加规则要区分；只给 bool 会丢信息。
- **装甲受击**：事件要去重/排序；装甲板编号与车体朝向要统一；没有 attacker 时只能做风险特征，不能做归因。
- **坐标**：`x/z` 是雷达/场地坐标，`y` 可能是高度或固定 0；统一到 field/canonical 后再进网络。
- **延迟**：位置 10 Hz、事件可能更高；所有特征带 `age`，训练加 0–500 ms 延迟。
- **未来泄漏**：训练样本在 `t` 时刻只能看到 `t` 之前的事件；不要把整局统计量当输入。
- **链路降级**：训练做字段 dropout；评测分别跑“全量/无经济/无受击/仅位置”四档。

---

## 2. 教师与标签

### 2.1 主教师

`gpt61_2027_adaptive_2772` 的 `sentry()` 里已有：

```python
goal = ...  # 中央高地 / 前哨卡 / 补给 / 回血点 / 敌方中央
fields.update(drive(robot, goal, obs, ctx.memory, .3))
```

复制一份带 trace 的教师：

```
rm_rl/waypoint/teachers/gpt61_2027_adaptive_2772_traced.py
```

只在 `sentry()` 里加：

```python
memory["goal"] = [float(goal[0]), float(goal[1])]
memory["goal_reason"] = reason   # central / outpost_card / supply / recovery / pressure
```

`act()` 返回前把 `state["sentry"]["goal"]` 暴露出来。

**parity**：原版 vs traced 各跑 20 局同 seed，逐 tick 比较 `move/aim/pitch/fire/posture`，要求 100% 一致；trace 不能改变动作。

### 2.2 集成教师

- `gpt61_2027_adaptive_2772`
- `claude_opus55_xhigh_2027_adaptive_2772`
- `gpt61_2027_adaptive_2771`（仅 2771 平台）
- `gpt61_2027_control` / `gpt61_2027_pressure`（风格互补）

每个状态跑 K=3 个教师即可。标签融合：

- 点：中位数；
- 若教师间距离 >3 m：视为歧义，权重降到 0.3–0.5；
- 候选点：投票分布 + label smoothing 0.05；
- 记录每个教师的 `goal_reason`，用于分项评估。

### 2.3 教师观测的局限

教师用的是车载 `obs["enemies"]`，不是雷达全局。**标签仍然有效**，但要记住：

- 不要拿雷达真值去喂教师标签生成器；
- 学生观测更强，不要求它复制教师的“信息劣势”；
- 训练时教师只看合法车载观测，学生只看合成雷达观测；两者分开，避免泄漏。

### 2.4 标签清洗

- 教师点不在场地/禁入区：丢弃或投影；
- 教师点到最近可通行候选点的**路网距离** >2 m：标记低置信，权重 0.3；
- 教师点与候选点距离 >1.5 m：增加一个“教师点附近”的临时候选，或只用连续残差头；
- 同一局内目标点高频抖动：按 0.5 s 窗口做中值滤波，避免教学生抖动。

---

## 3. 候选点设计

### 3.1 为什么用候选点

直接回归 `(x,y)` 的三大问题：

- 输出墙内/场外/禁入区；
- 输出不可达点，哨兵原地打转；
- 目标抖动，下游控制器反复掉头。

候选点打分把动作变成 K 类分类，天然规避前两个问题；第三个用转点代价/迟滞解决。

### 3.2 候选集构成

固定锚点（红方坐标，蓝方镜像）：

- 己方中央卡 `(10.80, 7.50)`、敌方中央卡 `(17.20, 7.50)`；
- 己方前哨卡 `(10.98, 11.40)`、敌方前哨卡 `(17.02, 3.60)`；
- 己方制高点 `(1.30, 2.90)`、敌方制高点 `(26.70, 12.10)`；
- 己方补给 `(1.40, 13.00)`、己方基地防守点 `(2.41, 7.50)`；
- 中央高地坡道口、隧道口、隘口、掩体点、侧翼点、撤退点。

动态候选：

- 以哨兵当前位置为中心，1 m 栅格采样可通行点；
- 过滤：禁入区、墙内、路网距离 >15 m、无退路；
- 取 16–32 个，按“到控制点/掩体/队友”的多样性筛选。

总数 K=32–64。太多会稀释标签；太少会限制战术。

### 3.3 候选特征

每个候选点 16–24 维：

| 特征 | 说明 |
|---|---|
| 路网距离 / 直线距离 / 预计到达时间 | 可达性 |
| 地形高度 / 是否制高点 | 射界优势 |
| 到四个控制点的距离 / 控制压力 | 占点收益 |
| 掩体分 / 暴露分 | 生存 |
| 到最近敌方距离 / 被射界覆盖 | 威胁 |
| 到队友距离 / 队友覆盖 | 协同 |
| 撤退路线长度 / 退路数量 | 安全 |
| 是否在禁入区 / 是否可站立 | 合法性 |
| 最近 5 s 是否被占据 | 反蹲 |
| 与当前目标点的距离 | 转点代价 |

全局特征 24–32 维：

- 时间、控制度差、伤害差、基地/前哨血量；
- 己方哨兵 HP/弹量/姿态/被压制；
- 敌方数量/可见数/最近距离/威胁总和；
- 雷达航迹年龄/置信度统计；
- 经济/剩余时间。

### 3.4 可选连续残差

```
point = candidate_point + tanh(residual) * 0.5 m
```

残差头只在“候选点不够细”时启用；第一版不用，先把候选点跑通。

---

## 4. 数据管线

### 4.1 本地引擎

用 Arena 安装包内 `rmuc_arena.engine.Match`：

```python
m = Match(seed=seed, duration=420, map_name="rmuc2027", lineups=lineups)
obs = m.observation("red", [7])
frame = m.step({"red": red_cmd, "blue": blue_cmd})
```

- 物理 20 Hz，决策 10 Hz；
- 每局 420 s ≈ 8400 physics steps；
- 单环境 75–95 s/局；8 并行约 50–60 min/300 局。

### 4.2 合成无线电链路（雷达作为兜底）

训练时学生**不能**看 `frame["robots"]` 的逐帧真值；它只能看“经过链路模拟的遥测快照”。优先合成 1.6 的全量遥测；如果该局/该字段不可用，再退化为雷达航迹。

全量遥测的合成：

- 位置/速度：10 Hz，加 0–500 ms 延迟、0–20% 丢包；
- 血量/弹量/增益：按真实链路频率，允许 1–2 帧滞后；
- 经济：剩余/总额/收入分开，按帧更新；
- 增益点：owner/active/progress/remaining_time，含对方激活状态；
- 装甲受击：事件流，含 `t/attacker/victim/plate/damage/projectile`，随机丢事件、乱序、重复；
- 字段 dropout：训练时随机屏蔽经济/增益/受击/敌方血量，评测分档验证。

雷达兜底时，对每个敌方目标：

- 检测概率 `p_detect` 随距离/遮挡下降（0.7–0.95）；
- 位置噪声 `N(0, σ²)`，σ 从 0 逐步加到 0.5 m；
- 延迟 0–1.5 s；
- 随机丢帧 0–30%；
- 丢失后用速度外推，记录 `age` 和 `confidence`；
- 不注入假目标（第一版），避免学偏；
- **按信息波字段合成**：`valid`、`source`（TRACKED/PREDICTED/PRIOR）、`confidence`、`lost_duration_s`、`source_stamp`、`class_id`、`team_id`、`slot_idx`；有 `WorldTarget` 时再加 `velocity`、`covariance`、`observed`、`tracking_state`；
- 若只能拿 `RadarMap`：按像素反算 field 坐标，显式模拟 0 填充和 6 槽缺口（索引 4 空、哨兵索引 5），并保留“缺失/无效”mask；
- 训练/评测的雷达字段分布尽量从真实 `FusedTargetArray` 日志统计，不要只拍脑袋设噪声。

学生特征只使用链路遥测 + 己方状态 + 地图；教师标签使用车载合法观测。两条链路分开。

### 4.3 采样

- 300–500 局；种子 0–N；每局换边；
- 对手池：`hold`、`adaptive_2731`、`gpt61_2027_adaptive_2771`、`claude_..._2772`、`gpt61_2027_control`；
- 红 7 = 教师/学生；红 1/3/4/6 = 固定基线；蓝 = 对手全队；
- 每 0.1 s 记录一条：全局特征、候选特征、候选 mask、教师点/候选、教师置信度、下游动作、奖励、done；
- 按 **match** 划分 train/val（8:2），不能按 transition 随机分。

### 4.4 存储

```
data/waypoint_2772/
  train-000.npz
  val-000.npz
  meta.json
```

字段：

| 字段 | 形状 | 类型 |
|---|---|---|
| `global` | [N, G] | float16 |
| `cand` | [N, K, F] | float16 |
| `mask` | [N, K] | uint8 |
| `label` | [N] | int16 |
| `teacher_point` | [N, 2] | float16 |
| `weight` | [N] | float16 |
| `reward` | [N] | float16 |
| `done` | [N] | bool |
| `meta` | [N, 4] | int32（seed/side/opponent/phase） |

- 1M 样本、K=48、F=20：约 2 GB；float16 可接受；
- 若磁盘紧，存“全局特征 + 候选点坐标 + 状态摘要”，在 `__getitem__` 里现算候选特征。

---

## 5. 学生模型

### 5.1 结构

```
global_encoder:  MLP(G → 64)
candidate_encoder: MLP(F + 64 → 64)
score_head:      Linear(64 → 1)
p = softmax(scores over valid candidates)
输出 argmax 候选点
```

- 参数量约 1–2 万；
- 纯 Python 导出 <50 KB；
- K=48 时每次前向约 48×64×64 ≈ 20 万 MAC，p99 远低于 20 ms；
- 可选 frame stack H=4（把上一帧全局特征拼进来），处理雷达延迟。

### 5.2 输出接口

```python
def choose_point(obs, state):
    feats, cand, mask = encode(obs, state)
    scores = model(feats, cand, mask)
    i = argmax(scores)
    return cand[i]  # (x, y)
```

- 下游 `drive(robot, point, ...)`；
- 若模型跑在雷达站侧，直接返回坐标；若跑在哨兵侧，再转 `move`；
- 异常/无合法候选：回退教师点或“己方中央卡”。

### 5.3 坐标与镜像

- 统一红方坐标系；蓝方输入先镜像到红方，输出再镜像回去；
- 浮点误差/越界：clip 到 `[0,28]×[0,15]`；
- 禁入区：候选集预过滤 + 输出后投影到最近可通行点。

---

## 6. 蒸馏损失与训练

### 6.1 BC

候选分类：

```text
L_BC = -Σ_i q_i log p_i
```

- `q`：教师集成投票分布；单教师用 one-hot + smoothing 0.05；
- 类别不平衡：按教师选择频率的倒数做 capped weight（上限 3×）；
- 低置信样本权重 0.3；
- 优化：AdamW，lr 3e-4，batch 1024，2–5 万步，warmup 1k，grad clip 1.0；
- 验证：top-1、点误差、ECE、分 `goal_reason` 的准确率。

连续点回归（对照）：

```text
L_BC = ||μθ(s) - g_T||² / (2σ²) + log σ
```

### 6.2 DAgger

1. 用 BC 学生跑 50–100 局（带雷达噪声）；
2. 在学生访问的状态上让教师打 `goal` 标签；
3. 合并数据，重训；
4. 重复 2 轮。

重点采集：

- 学生偏离教师路线的状态；
- 多候选点分数接近的歧义状态；
- 雷达丢帧/延迟大的状态；
- 低血量/低弹量/被压制状态。

DAgger 数据权重：新数据 1.0，旧数据 0.7；歧义状态 0.5。

### 6.3 蒸馏温度与校准

- 教师集成分布先做温度 τ=1.5–2 软化，再蒸馏；
- 训练后在验证集做 temperature scaling，降低 ECE；
- 输出置信度低于阈值时回退教师点，避免低置信乱走。

### 6.4 超参

| 项 | 值 |
|---|---|
| K | 32–64 |
| F | 16–24 |
| hidden | 64–128 |
| batch | 1024 |
| lr | 3e-4 |
| BC steps | 20k–50k |
| DAgger rounds | 2 |
| DAgger games/round | 50–100 |
| label smoothing | 0.05 |
| teacher ensemble | 3 |
| radar σ | 0→0.5 m 课程 |
| radar delay | 0→1.5 s 课程 |
| dropout | 0→30% 课程 |

---

## 7. 评测

### 7.1 离线

- 候选 top-1 / top-3；
- 点误差中位数/90 分位；
- NLL / ECE；
- 分项：`central / outpost_card / supply / recovery / pressure`；
- 歧义子集（教师间 >3 m）单独看。

### 7.2 闭环

固定下游控制器，只换 waypoint 策略：

- 50 seed × 换边 × 3 对手；
- 指标：胜率、控制度、制高点时间、暴露时间、受伤/死亡、平均转点距离、到达率、卡墙率；
- 雷达条件：无噪声 / σ=0.3 m / 1 s 延迟 / 20% 丢帧 / 组合；
- 同 seed 配对比较；报告 Wilson 95% CI。

### 7.3 Gate

| Gate | 标准 |
|---|---|
| G0 | 教师 trace parity 100%；本地引擎与 Arena 服务端同 seed 趋势一致 |
| G1 | 离线 top-1 ≥85%；点误差中位数 ≤0.8 m；ECE ≤0.05 |
| G2 | 闭环到达率 ≥95%；卡墙率 <1%；控制度 ≥教师 −2 pp |
| G3 | 雷达噪声组合下控制度下降 <10%；胜率 ≥教师 −3 pp |
| G4 | 纯 Python <50 KB；p99 <20 ms；无异常/非法点 |

### 7.4 消融

- 候选点 vs 连续回归；
- 单教师 vs 集成；
- 有无 DAgger；
- 雷达噪声课程 vs 固定噪声；
- 候选特征删减（掩体/威胁/转点代价）；
- 帧堆叠 H=1/4；
- 低置信回退阈值。

---

## 8. 可选：蒸馏后继续超过教师

纯蒸馏的上限是教师。若闭环指标已经接近教师，再考虑：

1. **IQL/AWR**：`Q(s, candidate)`，AWR 权重 `exp((Q−V)/β)`，教师 CE 辅助；
2. **PPO + KD**：候选分类 PPO，`L = L_PPO + λ_kd·CE(p_T, p_θ) + β·KL(πθ||π_ref)`；
3. 奖励用团队 potential（控制度/伤害/基地/前哨/存活），加位置项（制高点、暴露、转点代价）；
4. 对手池加教师/历史学生；PFSP。

动作只有 K 类，PPO 很稳；1–2M steps 即可看到增益。但**先把纯蒸馏跑通**，不要一上来就 PPO。

---

## 9. 部署

### 9.1 跑在雷达站/边缘侧

- 可用 PyTorch，不受 512 KiB/200 ms 限制；
- 固定接口：输入 schema、输出场地坐标、时间戳、红蓝镜像；
- 建议 1–2 Hz 输出；下游缓存最近点。

### 9.2 跑在哨兵容器内

- 纯 Python：权重 FP16 + zlib + base85；候选特征现算；
- <50 KB；p99 <20 ms；
- `act` 内只输出 `move` 或把点交给 `drive()`；
- 异常回退教师点/己方中央卡；
- `state` 只存上一帧点、滤波窗口、候选缓存，<256 KiB。

### 9.3 接口约定

- 坐标：场地米制，红方坐标系；
- 蓝方：输入镜像，输出反镜像；
- 时间：`obs["time"]`，雷达帧带 `age`；
- 禁入区：候选预过滤；连续输出投影；
- 无合法候选：返回 `None` 或中央卡，不要返回 `(0,0)`。

### 9.4 落到 radar27 实际链路：节点与验收

**结论：能落地，雷达站侧比哨兵侧更合适。** 雷达站有 x86 + CUDA/TensorRT、ROS2 和完整消息链；模型本身很小，瓶颈不在推理，而在“特征契约 + 链路协议 + 真实数据域”。

推荐新增独立包，不动现有 `decision_node`：

```
radar27_waypoint/
  src/waypoint_node.cpp      # 订阅/同步/特征/推理/发布
  src/feature_builder.cpp    # 与训练完全同一套特征
  src/candidate_set.cpp      # 候选点 + 可通行过滤
  include/...
  config/params.yaml
  models/waypoint.onnx       # 或 TensorRT engine / 纯 C++ MLP 权重
```

数据流：

```
/fused_targets  ─┐
/world_targets  ─┤
/map_tactics    ─┼─> waypoint_node ─> /sentry_waypoint ─> serial_bridge ─> 哨兵
/match_state    ─┤        (PointStamped + valid + confidence + stamp)
无线电遥测       ─┘
```

关键点：

- **不要直接在 `decision_node` 里跑 PyTorch**；生产用 ONNX/TensorRT 或纯 C++ MLP，避免把训练依赖带进实时链。
- 输入用 `ApproximateTime`/latest-sample 同步；所有特征带 `age`，过期即回退。
- 输出 `geometry_msgs/PointStamped`（`frame_id="field"`）+ `valid/confidence/source`；串口桥按协议限频、加 CRC/序号。
- 候选点用 `navgrid`/`rm_field` 预过滤；输出前投影到可通行区；禁入区/墙内点绝不下发。
- 回退：模型异常/输入过期/置信度低 → 脚本教师 waypoint 或上一有效点； watchdog 超时清空。
- 记录：输入摘要、特征、输出、回退原因、模型版本；用于回放和再训练。

**上线顺序**：

1. **离线回放**：ROS bag 回放 100 局，验证特征 parity、输出合法率、p99 延迟；
2. **影子模式**：节点只发布不消费，和现有决策对比，跑 10 场训练赛；
3. **闭环**：接入串口桥，设置回退；跑 20 场，统计到达率/卡墙/控制度；
4. **冻结**：模型/权重/候选集/归一化参数版本化，赛前只做参数冻结与回滚。

**验收 gate**：

- 输出合法率 ≥99.9%；p99 推理 <5 ms（CPU）/ <2 ms（TensorRT）；
- 输入过期/链路丢包时回退率 <1%，无 NaN/无越界；
- 影子模式与脚本教师 waypoint 的偏差在可解释范围；
- 闭环到达率 ≥95%、卡墙 <1%、控制度不低于教师 −2 pp；
- 连续 2 h 无崩溃/无内存增长；串口断连可恢复。

---

## 10. 时间表

### 10.1 最小版（2–3 天）

| 天 | 任务 | 产出 |
|---|---|---|
| D1 | 教师 trace、候选集、合成雷达、100 局数据 | 数据 + BC |
| D2 | BC 调参、DAgger 1 轮、闭环评测 | BC/DAgger ckpt |
| D3 | 噪声鲁棒性、导出、接口联调 | 可交付模型 |

### 10.2 完整版（5–7 天）

- D1–D2：环境/雷达/候选/数据 300–500 局；
- D3：BC + DAgger 2 轮 + 离线评测；
- D4：闭环调参 + 消融；
- D5：可选 AWR/PPO；
- D6：噪声/延迟压力测试；
- D7：导出、接口、文档。

---

## 11. 风险与对策

| 风险 | 表现 | 对策 |
|---|---|---|
| 教师车载视野 vs 雷达全局 | 学生学到教师的信息劣势 | 标签只取 goal；学生观测独立；分开链路 |
| 雷达 sim2real | 仿真好、实赛崩 | 噪声/延迟/丢帧课程；实测数据校准 |
| 下游控制器不跟随 | 点好但到不了 | 闭环训练；到达率/卡墙率 gate |
| 候选点不足 | 战术受限 | 固定锚点 + 动态栅格 + 教师点临时候选 |
| 目标抖动 | 反复掉头 | 转点代价/迟滞/中值滤波 |
| 标签歧义 | 多教师不一致 | 降权/软标签/歧义子集评估 |
| 类别不平衡 | 只学中央卡 | 频率倒数权重（cap 3×） |
| 低置信乱走 | 雷达丢帧时乱选 | 置信度阈值 + 回退教师 |
| 过拟合验证集 | 线上掉点 | 按 match 划分；50 seed；换边 |
| 坐标语义不一致 | 红蓝/镜像错 | 接口写死；单测镜像 |

---

## 12. 代码骨架

```
rm_rl/waypoint/
  arena_env.py      # Match 封装、10 Hz 决策、奖励
  radar.py          # 合成雷达：噪声/延迟/丢帧/航迹
  candidates.py     # 锚点 + 动态栅格 + 可通行过滤 + 特征
  features.py       # 全局/候选特征、归一化、mask
  teachers.py       # 教师加载、trace、集成、标签清洗
  model.py          # candidate scorer
  dataset.py        # npz 分片、按 match 划分
  train_bc.py
  dagger.py
  evaluate.py
  export.py
configs/waypoint_2772.yaml
```

### 12.1 数据采集伪代码

```python
for match in range(n_matches):
    env = ArenaEnv(seed=..., lineups=...)
    obs = env.reset()
    teacher_state = {}
    while not done:
        radar = synth_radar(env.frame, t, noise_cfg)
        t_goal = teacher_goal(obs_legal, teacher_state)
        cand, cand_feat, mask = build_candidates(env.frame, radar)
        label = nearest_reachable(cand, t_goal)
        student_obs = encode(radar, env.frame, cand_feat)
        action = downstream(obs_legal, t_goal)  # 固定控制器
        next_obs, reward, done, frame = env.step(action)
        record(student_obs, cand_feat, mask, label, t_goal, reward)
```

### 12.2 训练命令

```bash
python -m rm_rl.waypoint.collect --teacher gpt61_2772 --games 300 \
    --opponents hold,adaptive_2731,gpt61_2771,claude_2772 \
    --radar curriculum --workers 8 --out data/waypoint_2772

python -m rm_rl.waypoint.train_bc --data data/waypoint_2772 \
    --out rm_runs/waypoint_bc --steps 30000

python -m rm_rl.waypoint.dagger --init rm_runs/waypoint_bc \
    --games 80 --rounds 2 --out data/waypoint_2772_dagger

python -m rm_rl.waypoint.evaluate --policy rm_runs/waypoint_bc/best.pt \
    --seeds 0-49 --opponents hold,adaptive_2731,gpt61_2772 --swap-sides

python -m rm_rl.waypoint.export --ckpt rm_runs/waypoint_bc/best.pt \
    --out ~/waypoint_policy.py
```

---

## 13. 验收清单

- [ ] 教师 trace 与原版逐 tick 动作一致；
- [ ] 学生观测不含全局真值；雷达噪声/延迟/丢帧可配；
- [ ] 候选点全部可通行；禁入区/墙内过滤；
- [ ] 离线 top-1 ≥85%、点误差 ≤0.8 m；
- [ ] 闭环到达率 ≥95%、卡墙 <1%；
- [ ] 控制度不低于教师 −2 pp；
- [ ] 雷达噪声组合下不崩；
- [ ] 纯 Python <50 KB、p99 <20 ms；
- [ ] 异常回退教师点；
- [ ] 红蓝镜像单测通过；
- [ ] 接口文档（坐标、频率、时间戳、丢帧语义）交付。

---

## 14. 一句话

**教师给“去哪”的标签，学生学“在雷达局面下选哪个锚点”，下游控制器固定不动；BC + DAgger 先跑通，闭环验收到达率/控制度，再决定要不要上 AWR/PPO。**
