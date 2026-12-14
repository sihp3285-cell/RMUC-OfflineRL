# 哨兵决策 KPI（雷达站 → 坐标 → 哨兵）

> 原则：**控制度是全队结果，不作为哨兵模型的主指标。** 哨兵只对自己的站位、生存、输出、执行质量负责；团队控制度/胜负只作为上下文，用来解释局面，不用来给哨兵归因。

---

## 1. 评测设计

### 1.1 配对 A/B

同一局只换哨兵策略，其他全部固定：

- 同 seed、同 side、同 lineup；
- 同 4 台队友策略；
- 同对手策略；
- 同 420 s 时长。

对照建议：

| 组 | 哨兵策略 |
|---|---|
| A | 普通哨兵（hold / 当前 baseline） |
| B | 教师 2772 的 goal |
| C | 蒸馏学生（纯模型） |
| D | 蒸馏学生 + 安全门控 |

每组 50 seed × 换边 = 100 局；至少 30 seed 先做预实验。  
报告 **paired difference**（同 seed 相对 A 的差值）和 bootstrap 95% CI，不只看均值。

### 1.2 分阶段

哨兵在 0–60、60–180、180–300、300–420 s 的职责不同，KPI 分阶段统计：

- 0–60：落位、开场交战；
- 60–180：守点/换位；
- 180–300：前哨/堡垒阶段；
- 300–420：终局控制度/基地。

### 1.3 分母

- 时间类：按 **存活分钟** 或 **比赛分钟** 归一化，二者都报；
- 伤害类：按 **存活分钟** 归一化，避免早死少送伤害；
- 事件类：按 **每局** 或 **每 10 分钟**；
- 到达率：按 **指令数**，不是按 tick。

---

## 2. KPI 树

### L0 安全/合法性（硬门槛）

| KPI | 定义 | 目标 |
|---|---|---|
| `policy_errors` | 异常/超时/非法动作次数 | 0 |
| `invalid_point_rate` | 场外/禁入/不可达坐标占比 | 0 |
| `decision_latency_p99` | 单次决策 p99 | < 50 ms（雷达站侧 < 10 ms） |
| `fallback_rate` | 模型异常/低置信/输入过期回退占比 | < 1% |
| `stuck_time` | 存活且 commanded>1 m 时速度<0.1 m/s 的时长 | < 3 s/局 |
| `nan_or_illegal` | NaN/Inf/越界/非有限动作 | 0 |

### L1 站位与 waypoint 执行（核心）

| KPI | 定义 | 方向 |
|---|---|---|
| `arrival_rate` | 指令点在下一次决策前/到达时限内进入 0.8 m 的比例 | ↑ |
| `point_error_m` | 下一次决策时哨兵到指令点的距离；中位数 | ↓ |
| `time_to_reach_s` | 到达指令点耗时 / 路程 | ↓ |
| `path_efficiency` | 直线距离 / 实际行驶距离 | ↑ |
| `high_ground_time_pm` | 中央高地/制高点多边形内时间/分钟 | ↑ |
| `outpost_card_time_pm` | 前哨卡区域时间/分钟 | ↑ |
| `supply_time_pm` | 补给区时间/分钟（低血低弹时才有意义） | 情境 |
| `cover_time_pm` | 掩体/低暴露位置时间/分钟 | ↑ |
| `exposure_time_pm` | 处于敌方射界/有效射程内时间/分钟 | ↓ |
| `mean_enemy_distance_m` | 到最近可见敌方距离均值 | 情境 |
| `goal_switch_per_10s` | 指令锚点切换次数/10 s | ↓ |
| `mean_goal_jump_m` | 相邻指令点位移均值 | ↓ |
| `zone_presence_pm` | 在控制点/卡上的时间/分钟 | ↑ |

> 对 waypoint 模型，**L1 是第一优先级**；L2 是结果，L3 是上下文。

### L2 哨兵战斗/生存

| KPI | 定义 | 方向 |
|---|---|---|
| `damage_dealt_pm` | 哨兵累计 `damage` 增量 / 存活分钟 | ↑ |
| `damage_taken_pm` | 哨兵 HP 损失 / 存活分钟 | ↓ |
| `damage_ratio` | dealt / taken | ↑ |
| `kills` / `deaths` | 哨兵击杀/死亡 | ↑/↓ |
| `alive_time_s` | 存活时长 | ↑ |
| `dead_time_s` | 死亡/复活等待时长 | ↓ |
| `shots_pm` | 发弹数/分钟 | 情境 |
| `accuracy` | 命中数/发弹数；无事件时用 `damage/(20*shots)` 近似 | ↑ |
| `ammo_efficiency` | 每 100 发造成的伤害 | ↑ |
| `time_ammo_zero` | 弹量为 0 的存活时长 | ↓ |
| `overheat_time_s` | 热量≥95% 上限时长 | ↓ |
| `engagement_uptime` | 有目标在射程/射界内的时间占比 | ↑ |
| `fire_uptime` | 实际开火时间占比 | 情境 |
| `damage_share` | 哨兵伤害 / 全队伤害 | 情境 |

### L3 团队上下文（不作为哨兵主指标）

| KPI | 用途 |
|---|---|
| `team_control` | 解释局面；不归因哨兵 |
| `team_damage` | 同上 |
| `win/loss` | 同上 |
| `base/outpost_hp` | 同上 |
| `sentry_control_contribution` | 哨兵单独在卡/控制点上的时间，作为“贡献”参考 |

报告时明确写：**“团队 control 1.2 vs 96.5” 不能说明哨兵差；只能说明这局团队崩了。**

### L4 模型/链路诊断

| KPI | 定义 |
|---|---|
| `top1_anchor` | 离线/影子与教师锚点一致率 |
| `point_error_offline_m` | 与教师点的中位误差 |
| `confidence_ece` | 置信度校准误差 |
| `ood_rate` | 输入分布外比例 |
| `input_age_p99_ms` | 决策时雷达/遥测字段 age |
| `end_to_end_latency_p99_ms` | 雷达时间戳 → waypoint 发布 → 哨兵收到 |
| `link_loss_rate` | 丢包/丢帧 |
| `stale_field_rate` | 过期字段比例 |
| `output_valid_rate` | 合法坐标比例 |
| `serial_crc_error` | 串口 CRC 错误 |
| `fallback_reason` | 回退原因分布 |

---

## 3. 必须记录的原始字段

每 tick 记录：

```text
t, tick
sentry: x, y, z, vx, vy, hp, max_hp, alive, ammo, heat, max_heat,
        damage, kills, posture, last_shot_time, last_damage_time
command: goal_x, goal_y, anchor_id, confidence, valid, input_age
team: control, attack_damage, resources, kills
enemies: visible count, nearest distance, in_range_count
events: armor_hit (attacker, victim, plate, damage), death, respawn
```

雷达站链路额外记录：

```text
source_stamp, recv_stamp, seq, source(TRACKED/PREDICTED/PRIOR),
valid, confidence, lost_duration_s, calibration_version
```

---

## 4. 评分方式

### 4.1 不做单一总分

先过 L0 门槛，再看 L1/L2 向量；L3 只做上下文。  
如果一定要一个 composite，只能作为辅助：

```text
score = 0.35 * z(damage_dealt_pm)
      + 0.20 * z(damage_ratio)
      + 0.20 * z(high_ground_time_pm)
      + 0.15 * z(alive_time_s)
      - 0.10 * z(exposure_time_pm)
      - penalties(stuck, fallback, invalid)
```

权重是主观的，必须同时报告各分项，避免“刷伤害/龟缩”把总分刷高。

### 4.2 判定“蒸馏有意义”的最低条件

相对普通哨兵/教师，同 seed 配对：

- `damage_dealt_pm` +10% 或 `damage_taken_pm` −10%；
- `high_ground_time_pm` +15% 或 `exposure_time_pm` −15%；
- `deaths` 不增加；
- `arrival_rate` ≥95%，`stuck_time` 不增加；
- L0 全过。

即使团队 control/win 没提升，只要哨兵 KPI 提升，蒸馏对“哨兵决策”仍有意义；反之，团队赢了但哨兵 KPI 变差，也不能说模型好。

---

## 5. 数据来源

### Arena

- `frames[*].robots`：red-7 的 hp/ammo/heat/damage/kills/x/y/vx/vy/posture；
- `frames[*].teams`：team control/damage（上下文）；
- `frames[*].events` / `projectiles`：命中、发弹、死亡；
- `actions`：每 tick 指令；
- replay 可用 `arena.py replay <job>` 下载。

### 雷达站

- `/fused_targets`、`/world_targets`、`/map_tactics`、`/match_state`；
- 无线电遥测：位置/血量/弹量/增益/经济/增益点/装甲受击；
- 串口发送日志：seq、CRC、stamp、ack；
- ROS bag 回放。

---

## 6. 最小实验矩阵

| 组 | 哨兵 | 目的 |
|---|---|---|
| A | hold/baseline | 对照 |
| B | 教师 goal | 教师上限 |
| C | 学生纯模型 | 蒸馏效果 |
| D | 学生+门控 | 安全版 |

- 30 seed 预实验；50 seed 正式；
- 420 s；换边；
- 对手：hold + adaptive + 一个 aggressive；
- 指标按 L0–L4 输出；
- 报告 paired Δ 和 CI，不报单一 control。

---

## 7. 一句话

**哨兵模型看“站位、生存、输出、执行”，团队控制度只看作背景。**  
控制度 1.2 vs 96.5 不能判哨兵死刑；要看哨兵自己的 `high_ground_time`、`damage_dealt_pm`、`damage_taken_pm`、`deaths`、`arrival_rate`、`stuck_time`。
