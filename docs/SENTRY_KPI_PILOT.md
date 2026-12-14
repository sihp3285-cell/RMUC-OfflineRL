# 哨兵 KPI 试点（240 s × 4 seed）

日期：2026-10-26  
目的：按“只看哨兵、不看全队控制度”的口径做第一批 A/B/C/D。

## 1. 设置

- 引擎：本地 Arena 2027，240 s；
- seed：5000–5003，红方；
- 红 1/3/4/6：hold；蓝 1/3/4/6/7：hold；
- 只换红 7：
  - `baseline`：workspace 3 规则哨兵；
  - `gated`：蒸馏 waypoint + 安全门控 + workspace 3 普通哨兵底层；
  - `pure`：蒸馏 waypoint，无门控，同一底层；
  - `teacher`：2772 原始策略（不同底层，作参考）。

## 2. 哨兵 KPI 均值（4 局）

| KPI | baseline | gated | pure | teacher |
|---|---:|---:|---:|---:|
| damage_dealt | **1156** | 1034 | 853 | 1015 |
| damage_taken | 615 | **420** | 557 | **410** |
| kills | 0.50 | **0.75** | 0.00 | 0.50 |
| deaths | 0.75 | **0.00** | **0.00** | **0.00** |
| alive_time_s | 233 | **240** | **240** | **240** |
| time_central_s | **157** | 81 | 71 | 29 |
| time_outpost_card_s | 19 | 77 | 67 | **103** |
| time_supply_s | 3.1 | 4.2 | 6.3 | **1.8** |
| overheat_s | **57** | 91 | 88 | 64 |
| ammo_end | 43.5 | 47.0 | 48.5 | 32.0 |

团队上下文（不作为哨兵主指标）：

| 策略 | 红胜局 | red control 均值 | blue control 均值 |
|---|---:|---:|---:|
| baseline | 2/4 | 1.25 | 5.28 |
| gated | 1/4 | 1.25 | 19.58 |
| pure | 1/4 | 7.73 | 6.53 |
| teacher | 1/4 | 4.88 | 21.10 |

## 3. 读法

1. **gated 相对 baseline**：
   - 承伤 −32%（615→420）；
   - 死亡 0.75→0；
   - 但伤害 −11%（1156→1034）；
   - 中央卡时间 −49%（157→81 s），前哨卡时间 +296%（19→77 s）；
   - 过热 +59%（57→91 s）。

   这是一个“更保守、更多去前哨卡、少死但少输出”的哨兵，不是明显更强。

2. **gated 相对 teacher**：
   - 伤害 +2%，承伤 +2%，死亡同为 0；
   - 中央卡时间 81 vs 29 s，前哨卡 77 vs 103 s；
   - 过热 91 vs 64 s。

   gated 比 teacher 更靠近 baseline 的中央卡站位，但过热更高。

3. **pure 相对 gated**：
   - 伤害 853 vs 1034，kills 0 vs 0.75；
   - 说明门控在“少犯错”上有价值，但当前纯模型输出仍偏弱。

4. **团队控制度**只作背景：gated/pure 的 blue control 更高，但不能直接归因哨兵；哨兵 KPI 才是主表。

## 4. 这轮不能说明什么

- 只有 4 seed，不能做统计结论；
- `stuck_s` 当前定义过宽（把驻守/瞄准也计为 stuck），本轮不报；
- `arrival_rate`、`point_error`、`exposure_time` 还没接入；
- teacher 的底层与 baseline/gated 不同，teacher 只作参考，不是严格同底层对照；
- 240 s 不是完整 420 s，后期控制/基地阶段未覆盖。

## 5. 下一轮

1. 修 KPI：`stuck` 改为“命令点>1 m 且 2 s 无位移”；加 `arrival_rate/point_error/exposure`；
2. 420 s × 30–50 seed × 4 策略，paired bootstrap；
3. 加“同底层 teacher goal”对照，隔离 goal 与低层差异；
4. 如果 gated 的“少死少输出”成立，再决定是走防守型哨兵还是加 DAgger/RL 提升输出。
