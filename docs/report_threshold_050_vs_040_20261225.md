# 2026-12-25 双专家深区回补阈值 0.50 vs 0.40 全新种子配对实测报告

## 通俗结论

**将深区回补门槛从 `50%` 降到 `40%` 并未带来收益，建议保留 `0.50`，暂不把 `0.40` 扩大到 `full52`。**

在 16 组全新随机种子（`27171000–27171015`，与历史测试零重叠）、**固定基线队友（`strategy3_baseline.py`）**、同对手同阵营同配置的严格配对实测中（注：原定多队友排期验收因 24/32 场标签与实载脚本不符而未通过，详见下文）：
- **胜场**：`0.50`（A）赢 **4/16（25.0%）**，`0.40`（B）赢 **3/16（18.8%）**；15 局结果完全一致，仅 1 局胜负互换（`tunnel_camper_ambush` 蓝方，种子 `27171013`，`0.50` 以 `4561` 伤 2 死取胜，`0.40` 以 `2055` 伤 3 死落败）。
- **统计显著性**：净胜差 `B − A = −1`，双侧精确 McNemar 检验 **`p = 1.0`**（远大于预设显著性水平 `0.05`），当前 `quick16` 样本不足以证明两者存在统计显著胜率差异，但 `0.40` 未展现任何胜率、伤害或流畅度优势。
- **综合指标（`B − A`）**：`0.40` 场均伤害下降 **`−307.875`**（`1746.9` vs `2054.8`，DPM `340.5` vs `399.8`），卡滞均值略增 **`+0.50625s`**（中位数 `0.0s`），总阵亡持平（`54` vs `54`，均值差 `0.0`）。
- **后续建议**：维持默认 `deep_hp_enter = 0.50`，不将 `0.40` 升级至 `full52`；若后续继续深挖 `D_dual_v1_primary_2773` 与单网 `v1` 的差异，建议转向“多队友脚本实际生效修复（解除 `run.py` 固定传入 `baseline`）”或对手池针对性策略，而非继续下调回补血线。

---

## 实验配置与可复现证据

- **验证范围**：Arena 2027 隔离分支 `arena-tunnel-sentry-v1`（`2773 S27-T` 可折叠全向哨兵 + 非对称真实射程：哨兵 `7m` / 步兵 `10m` / 英雄 `14m`）纯仿真证据；**实机底盘、折叠机构、发射联锁及现场安全评审均为“未验证”**。
- **解释器**：`/home/delphine/miniconda3/envs/dl_env/bin/python`（Python `3.10.20`）
- **实际运行命令**：
  ```bash
  PYTHONPATH=. /home/delphine/miniconda3/envs/dl_env/bin/python scripts/arena/eval_tunnel_sentry7.py \
    --out rm_runs/eval_tunnel_2773_hp50_vs_hp40_s27171000_20261225 \
    --ckpt rm_runs/tunnel_multiroute7_v3_2773_35k_20261224/tunnel_forward_best.pt \
    --ckpt-v1 rm_runs/tunnel_forward7_2773_32k_20261223/tunnel_forward_best.pt \
    --pool configs/league/pool_2773_v2.json \
    --mode quick16 --seed-base 27171000 \
    --systems D_dual_v1_primary_2773 D_dual_v1_primary_2773_hp40 \
    --audit-pair D_dual_v1_primary_2773 D_dual_v1_primary_2773_hp40 \
    --workers 14
  ```
- **独立对账复核命令**：
  ```bash
  /usr/bin/python3 -m rm_rl.tunnel_sentry7.paired_audit rm_runs/eval_tunnel_2773_hp50_vs_hp40_s27171000_20261225 \
    --sys-a D_dual_v1_primary_2773 --sys-b D_dual_v1_primary_2773_hp40
  ```
- **总耗时与完赛时长**：总耗时 `1128.6s`（14 核并发，零报错）；**32 场均完赛（单局时限 `420` 秒，实际时长 `380.7–419.8` 秒**，其中种子 `27171007` 两系统各运行 `384.7s`、种子 `27171008` 两系统各运行 `380.7s`）。
- **关键文件 SHA256**：

| 文件 | SHA256 |
|---|---|
| `rm_runs/eval_tunnel_2773_hp50_vs_hp40_s27171000_20261225/episodes.json` | `29432cdde9366e1745c278d6ed7e648217c7b264194f44d739c014a3160410ed` |
| `rm_runs/eval_tunnel_2773_hp50_vs_hp40_s27171000_20261225/specs.json` | `1ea807438f4149acc816e7abfb307c4cf1aedd1d12cd50781cca9ccdb625ff13` |
| `rm_runs/tunnel_forward7_2773_32k_20261223/tunnel_forward_best.pt`（主/突袭专家 `v1`） | `e55c4d79b1b764634b3a29e9a58d38fa892f782fd72bdf6bc3bc92d500f7cf28` |
| `rm_runs/tunnel_multiroute7_v3_2773_35k_20261224/tunnel_forward_best.pt`（换路专家 `v3`） | `745073992b7e8a1ca3473e9e4038c1b95655d35522bd776ada1d17eb3ffd4ae1` |

---

## 配对完整性、种子零重叠与队友边界核验

1. **16/16 严格 1:1 配对通过**：`paired_audit` 返回 `exit 0`，`is_complete_paired = true`，`paired_count = 16`，`missing_in_a = 0`，`missing_in_b = 0`，`duplicate_keys = 0`，32 局全部完赛，卡滞/伤害/阵亡三个差值指标均具备全部 16 对有效样本。
2. **新旧种子严格零重叠**：本次 `specs.json` 种子范围为 `27171000..27171015`（16 个唯一整数），与 `full52` 历史种子（`rm_runs/eval_tunnel_2773_full52_final_20261224/specs.json`）重叠数为 **`0`**，与默认 `quick16` 种子（`26171000..`）重叠数为 **`0`**。
3. **队友加载边界与原定验收口径核验（对应 `docs/audit_full52_20261224.md#L62`）**：
   - **原定多队友排期验收未通过**：32 场中有 **24/32 场**的排期队友标签与实际加载的队友脚本名不符（因既有运行入口 `rm_rl/recovery_supervisor7/run.py#L50` 显式传入 `baseline`，全部 32 场 `metrics.teammate` 均实际加载 `strategy3_baseline.py`）。
   - **固定基线条件下的单变量配对成立**：逐局核查确认 A 与 B 两侧逐对加载了完全一致的实际队友脚本（`paired_identical = True`，均为 `strategy3_baseline.py`），故本报告结论**仅在固定基线队友（`strategy3_baseline.py`）条件下成立，不代表多队友排期泛化结论**。

---

## 核心配对审计表（A = `0.50`，B = `0.40`，差值均为 `B − A`）

### 1. 系统总览（16 局/系统）

| 系统 | `deep_hp_enter` | 胜率 | 场均伤害 | DPM | 总阵亡(窝内) | 敌方占控 | 敌半场% | `p90_X` | 窝点% | 空间熵 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D_dual_v1_primary_2773`（A） | `0.50` | **25.0% (4/16)** | **2054.8** | **399.8** | 54 (0p) | **71.6%** | **24.1%** | 16.08m | 14.3% | **5.13b** |
| `D_dual_v1_primary_2773_hp40`（B） | `0.40` | 18.8% (3/16) | 1746.9 | 340.5 | 54 (0p) | 75.4% | 22.8% | 16.12m | 13.7% | 5.10b |

### 2. 分组配对审计（精确复现 `paired_audit.py` 输出）

| 分组 | 配对 | A 缺 | B 缺 | 重复键 | 同胜 | 同负 | 仅 A 胜 | 仅 B 胜 | 净胜差 | 精确 p | 卡滞差 均值/中位数 (s) | 伤害差 均值/中位数 | 阵亡差 均值/中位数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 全部 | 16 | 0 | 0 | 0 | 3 | 12 | 1 | 0 | -1 | 1.0 | +0.50625 / 0.0 (16) | -307.875 / 0.0 (16) | 0.0 / 0.0 (16) |
| `t2773_anti_tunnel_exploiter` | 4 | 0 | 0 | 0 | 2 | 1 | 1 | 0 | -1 | 1.0 | +3.6 / +4.6 (4) | -845.25 / -437.5 (4) | -0.25 / 0.0 (4) |
| `t2773_base_strong` | 6 | 0 | 0 | 0 | 1 | 5 | 0 | 0 | 0 | 1.0 | +0.616667 / 0.0 (6) | +63.3333 / 0.0 (6) | +0.166667 / 0.0 (6) |
| `t2773_expanded_builtin` | 4 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 1.0 | +0.1 / 0.0 (4) | -295.0 / 0.0 (4) | -0.25 / 0.0 (4) |
| `t2773_historical_exploiter` | 2 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 1.0 | -5.2 / -5.2 (2) | -372.5 / -372.5 (2) | +0.5 / +0.5 (2) |

### 3. 胜负互换局明细（共 1 局）

| 分组 | 对手 | 排期队友 | 阵营 | 共同种子 | 链路 | 独胜方 | A (`0.50`) 伤害/阵亡 | B (`0.40`) 伤害/阵亡 |
|---|---|---|---|---:|---|---|---:|---:|
| `t2773_anti_tunnel_exploiter` | `tunnel_camper_ambush` | `aggressive_wingman_ally` | `blue` | `27171013` | `reference` | **A · `D_dual_v1_primary_2773` (`0.50`)** | `4561` / `2` | `2055` / `3` |

---

## 原始落盘产物路径

- `rm_runs/eval_tunnel_2773_hp50_vs_hp40_s27171000_20261225/episodes.json`
- `rm_runs/eval_tunnel_2773_hp50_vs_hp40_s27171000_20261225/specs.json`
- `rm_runs/eval_tunnel_2773_hp50_vs_hp40_s27171000_20261225/REPORT.md`
- `rm_runs/eval_tunnel_2773_hp50_vs_hp40_s27171000_20261225/paired_audit.json`
- `rm_runs/eval_tunnel_2773_hp50_vs_hp40_s27171000_20261225/paired_audit.md`
