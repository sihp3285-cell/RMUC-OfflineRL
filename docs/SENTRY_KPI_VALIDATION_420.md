# 哨兵 KPI 验证：420 s × 6 seed × 4 策略

日期：2026-10-26  
口径：只看哨兵；团队 control 仅作上下文，不作为哨兵主指标。

## 1. 设置

- 本地 Arena 2027，420 s，seed 6000–6005；
- 红 1/3/4/6 = hold，蓝 1/3/4/6/7 = hold；
- 只换红 7：
  - `baseline`：workspace 3 规则哨兵；
  - `gated`：蒸馏 waypoint + 安全门控 + 同一普通哨兵底层；
  - `pure`：蒸馏 waypoint，无门控，同一底层；
  - `teacher`：2772 原始策略（底层不同，仅参考）。

## 2. 哨兵 KPI 均值

| KPI | baseline | gated | pure | teacher |
|---|---:|---:|---:|---:|
| damage_dealt | 1525.8 | 1483.7 | **1530.0** | 1042.5 |
| damage_taken | 1062.5 | 749.3 | **713.3** | 977.0 |
| kills | 0.83 | 0.50 | 0.50 | 0.67 |
| deaths | 2.67 | 0.50 | **0.33** | 0.50 |
| alive_time_s | 332.0 | 402.8 | **413.5** | 407.6 |
| time_central_s | **252.6** | 141.9 | 136.1 | 54.5 |
| time_outpost_card_s | 31.8 | 124.9 | 101.6 | **262.7** |
| overheat_s | **58.4** | 127.0 | 143.8 | 56.5 |
| exposure_time_s | 287.1 | 269.2 | **239.9** | 321.2 |
| arrival_rate | — | 0.26 | 0.16 | — |
| point_error_m | — | 2.88 | 3.22 | — |
| goal_switches | 0 | 92.2 | 120.0 | 0 |
| stuck_cmd_s | 0 | 10.4 | 13.9 | 0 |

团队上下文：

| 策略 | 红胜局 | red control 均值 | blue control 均值 |
|---|---:|---:|---:|
| baseline | **5/6** | 18.43 | 10.53 |
| gated | 2/6 | 22.07 | 11.27 |
| pure | 4/6 | 21.97 | **6.46** |
| teacher | 1/6 | 11.35 | 35.27 |

## 3. 关键发现

1. **pure 是四组里最有希望的哨兵版本**：
   - damage_dealt 1530 ≈ baseline 1526；
   - damage_taken 713，比 baseline 低 **33%**；
   - deaths 0.33 vs 2.67；
   - alive 413 s vs 332 s；
   - exposure 240 s vs 287 s；
   - 但 arrival 只有 16%，goal_switches 120，说明指令抖、到达差。

2. **gated 不如 pure**：
   - 门控把哨兵拉回中央，但 damage/taken/wins 都没有优于 pure；
   - 说明当前“中央卡完全控制就不许走”的门控过强，可能压掉了前哨卡/换位收益。

3. **teacher 不是这套场景的强教师**：
   - 420 s 只赢 1/6，damage 1042，前哨卡 263 s；
   - 它把哨兵长期放在前哨卡，但输出和承伤都不如 pure/baseline；
   - 继续纯 BC 复制 2772 的收益有限。

4. **团队 control 只作背景**：
   - pure 的 blue control 6.46、red 21.97，团队表现不差；
   - 但真正支持 pure 的是哨兵 damage/taken/deaths/exposure，而不是 control。

## 4. 结论

- **蒸馏在哨兵 KPI 上有初步价值**：pure 做到“伤害不降、承伤/死亡明显下降、暴露下降”；
- **但执行质量不够**：arrival 16%、goal_switches 120、overheat 144 s；
- **门控当前有害**：gated 不如 pure，先别默认开；
- **教师选择有问题**：2772 在这个阵容/对手下不是强教师，继续纯 BC 它的上限有限。

## 5. 下一轮

1. 以 `pure` 为基线，加 **goal hysteresis**（连续 N tick/置信度 margin 才切换），目标 `goal_switches <20/420 s`、`arrival >80%`；
2. 加 **arrival/reachability gate**，不可达点不持续下发；
3. 过热：把 heat/冷却加入候选点特征或动作门控；
4. 用 pure 做 DAgger + AWR/PPO，奖励以 `damage_dealt - damage_taken - deaths` 为主，控制度为辅；
5. 30–50 seed 正式验证；当前 6 seed 只作方向。
