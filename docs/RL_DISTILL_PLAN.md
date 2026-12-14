# 从 GPT·2772 到学生策略：Arena RMUC 2027 的 RL 蒸馏方案

> 目标：把 `gpt61_2027_adaptive_2772`（下称“2772 教师”）的战术能力，蒸馏成一个可训练、可导出、能在 Arena 单机器人赛里以纯 Python 跑 10 Hz 的学生策略；再用强化学习把它推到教师之上，而不是只做行为克隆。

---

## 0. 结论摘要

**不要把它做成“先蒸馏、再 RL”的两段式，而要做成“蒸馏提供先验、RL 提供目标”的同一套训练循环。**

推荐四阶段：

1. **环境层**：直接用 Arena 安装包里的 Rust 引擎 `rmuc-sim` + Python `Match` API 做本地闭环。它暴露 `step(commands)` / `observation(team, slots)`，可以绕开 `arena.py test` 的 90 分钟窗口，做真正的 on-policy 采样。
2. **教师层**：以 2772 为主教师，2771/2762/claude-2772 等为集成教师；给教师加轻量 trace，导出 `goal / target / fire / posture / enhanced` 五类战术标签。
3. **学生层**：分层策略。学生只学“去哪、打谁、何时开火、什么姿态”，底层 `drive()`、`firing_solution()`、`barrel_angles()` 直接复用教师技能库。这样样本效率高、导出小、瞄准精度不掉。
4. **训练层**：
   - **Stage 1**：DAgger/BC 冷启动；
   - **Stage 2**：离线 RL（IQL + AWR）+ 教师 CE，做 advantage-weighted distillation；
   - **Stage 3**：在线 PPO + on-policy 教师 KD/信任域，真正让 RL 超过教师；
   - **Stage 4**：PFSP/self-play 联赛 + 导出纯 Python。

**本机实测可行性**（来自当前 Arena 安装包）：

- `Match.step()` 直连：60 个 physics step 约 0.52 s；带 2772 教师推理时 2400 step 约 26.4 s。
- 约 90–115 physics steps/s；420 s 一局 8400 step，单环境约 75–95 s。
- 8–16 个环境并行即可在数小时内产出百万级 transition，不需要下载 400 MB 的完整回放。

**关键约束**：比赛容器只有标准库 + `sdk.py`，10 Hz、200 ms/决策、源码 ≤512 KiB、状态 ≤256 KiB。学生最终必须导出成纯 Python 推理（FP16/int8 权重 + 内嵌技能库），不能带 PyTorch/NumPy。

---

## 1. 资产与现状

| 资产 | 位置 | 用途 |
|---|---|---|
| 2772 教师 | `~/.config/Arena-1/.arena_data/strategy-library/versions/17978d64.../strategies/gpt61_2027_adaptive_2772/strategy.py` | 主教师；771 行，`STYLE="control"` |
| 策略库 | 同上 `strategies/` | 集成教师、对手池、基线 |
| Arena 工作区 | `~/.config/Arena-1/workspaces/22` | 最终 `strategy.py` 提交 |
| 离线 RL 仓库 | `/home/delphine/rm/RMUC-OfflineRL-main` | IQL/BC/DT、数据管线、导出器 |
| 本地引擎 | `rmuc_arena.engine.Match`（Arena AppImage 内） | 训练环境；`step` / `observation` / `snapshot` |
| 训练服务 | `http://127.0.0.1:60025` | 最终 `arena.py test/submit` 验证 |
| 2026 日志 | `dataset/rmuc_2026_region_dataset.sqlite` | 可选预训练/表征学习；观测契约不同，不能直接混训 |

### 1.1 2772 教师的行为结构

`act(obs, state)` → `decide(robot, ctx)` → `sentry(robot, ctx)`：

- `goal`：中央高地 / 己方前哨卡 / 补给区 / 回血点 / 敌方中央；
- `drive(robot, goal, ...)`：底层导航，输出 `move=[x,y]`；
- `weapon(robot, ctx, reach=10)`：先地面敌方，再无人机，再建筑；输出 `aim / pitch / fire`；
- `posture`：`attack / defense / move`，以及 `posture_enhanced`；
- `ammo_fields` / `remote_heal`：补弹与远程回血；
- 偶尔输出 `power=200`、`buy_ammo`。

也就是说，教师的“战术决策”可以拆成五个离散/低维量，而“瞄准解算”和“底盘驱动”是解析技能，不需要神经网络去学。

### 1.2 2772 与工作区 2771 的坑

`gpt61_2027_adaptive_2772` 的 manifest 是 `robot: 2772`（S27-L 串联腿哨兵），而当前工作区 `workspaces/22` 的默认 lineup 是 `2771`（S27-O 全向哨兵）。两者底盘/腿不同，教师的 `posture` 和运动学参数会偏。

**先定死平台**：

- 若最终提交用 2772：训练 lineup 固定 `{1:2711, 3:2731, 4:2732, 6:2761, 7:2772}`，教师/学生/评测全部用 2772。
- 若最终提交用 2771：换 `gpt61_2027_adaptive_2771` 作主教师，不要拿 2772 的行为标签硬套 2771。
- 不要在一个实验里混 lineup；lineup 是实验因子，不是噪声。

---

## 2. 总体架构

```
                    ┌──────────────────────────────┐
                    │  Teacher ensemble            │
                    │  2772 + 2771/2762/claude     │
                    │  trace: goal/target/fire/... │
                    └──────────────┬───────────────┘
                                   │ labels / soft targets
                                   ▼
┌──────────────┐    obs     ┌──────────────┐   actions   ┌──────────────┐
│ ArenaEnv     │──────────▶│ Student      │────────────▶│ Rust engine  │
│ (Match API)  │◀──────────│ hybrid policy│◀────────────│ rmuc-sim     │
└──────┬───────┘   reward  └──────┬───────┘   frame     └──────────────┘
       │                          │
       │ transitions              │ PPO + KD + AWR
       ▼                          ▼
┌──────────────┐          ┌──────────────┐
│ Replay/NPZ   │─────────▶│ Trainers     │
│ dataset      │          │ BC/IQL/PPO   │
└──────────────┘          └──────┬───────┘
                                 │ export
                                 ▼
                       ┌────────────────────┐
                       │ pure-Python policy │
                       │ strategy.py ≤512KiB│
                       └────────────────────┘
```

核心原则：

- **教师是先验，不是上限**。BC 只能逼近教师；AWR/PPO 用比赛奖励把学生推过教师。
- **学生不重复造轮子**。导航、弹道、云台角全部复用教师技能；网络只学战术。
- **离线与在线共用一套标签/特征**。避免“离线一套 obs、线上一套 obs”的经典翻车。

---

## 3. 环境层：本地 Rust 引擎直连

### 3.1 已验证的 API

Arena AppImage 内的 `rmuc_arena/engine.py`：

```python
from rmuc_arena.engine import Match

m = Match(seed=1, duration=420, map_name="rmuc2027", lineups=lineups)
obs = m.observation("red", [7])          # 合法观测（enemies 只含可见）
frame = m.step({"red": {"7": action}, "blue": {"7": action}})
# frame["teams"]["red"]["control"], frame["bases"], frame["robots"], ...
m.status, m.winner, m.reason, m.tick, m.time
m.close()
```

- `DT=0.05`，`POLICY_INTERVAL=2`，即物理 20 Hz、决策 10 Hz。
- 每个 `Match` 是一个独立 Rust 子进程；可并行。
- `observation()` 返回的 `enemies` 已经过视野过滤，是合法观测；`referee` 只给公开血量/存活。
- `step()` 接受每队每槽位的动作 dict；未控制的槽位可以留空或用基线策略补。

### 3.2 环境封装

建议新增 `rm_rl/distill/arena_env.py`：

```python
class ArenaEnv:
    def __init__(self, app_root, seed, duration=420, map_name="rmuc2027",
                 lineups=None, red_team=None, blue_team=None):
        ...
    def reset(self):
        self.match = Match(seed=self.seed, duration=self.duration,
                           map_name=self.map_name, lineups=self.lineups)
        self.prev = self.match.snapshot()
        return self.observe()
    def observe(self):
        return {
            "red":  self.match.observation("red",  [7]),
            "blue": self.match.observation("blue", [7]),
        }
    def step(self, red_cmd, blue_cmd):
        # 10 Hz：同一动作保持 2 个 physics step
        # red_cmd/blue_cmd 由每槽位策略合成，例如 {"7": {...}, "1": {...}, ...}
        cmd = {"red": red_cmd, "blue": blue_cmd}
        for _ in range(2):
            frame = self.match.step(cmd)
            if self.match.status == "finished":
                break
        reward = self.reward(self.prev, frame)
        self.prev = frame
        return self.observe(), reward, self.match.status == "finished", frame
```

`red_team` / `blue_team` 是“每槽位策略”的组合器：

- 红 7：学生或教师；
- 红 1/3/4/6：固定基线（`hold` 或 `adaptive_2731`），保证单人赛设定；
- 蓝 1/3/4/6/7：对手全队策略（策略库或历史学生）。

每槽位调用 `strategy.act({... "controlled_ids":[slot] ...}, state)`，合并返回的 actions。

### 3.3 并行与吞吐

- 一个 `Match` 进程约 90–115 physics steps/s（含 Python 教师推理时约 91 steps/s）。
- 420 s × 20 Hz = 8400 physics steps → 单局 75–95 s。
- 8 个环境并行：约 8 局 / 80 s；300 局约 50–60 min。
- PPO 1M physics steps ≈ 119 局；8 环境约 20–30 min 采样。5M steps 约 2–3 h（含更新）。
- 16 环境需要 16 个 Rust 进程 + 1 个 GPU 推理；先测 CPU 核数，不要盲目开 32。

### 3.4 稳定路径

AppImage 的 `/tmp/.mount_Arena-*` 在 GUI 退出后会消失。训练期间：

- 保持 Arena GUI 运行；或
- `Arena-*.AppImage --appimage-extract` 到固定目录，设置 `ARENA_APP=.../squashfs-root/resources/runtime/app`；
- 记录 `engine_hash` / `rules_hash`（`frame` 里有），训练/评测/提交必须同 hash。

---

## 4. 教师层：标签、集成与 trace

### 4.1 需要哪些标签

学生只学五类战术量：

| 标签 | 类型 | 来源 | 备注 |
|---|---|---|---|
| `goal` | 2D 世界坐标 | `sentry()` 里的 `goal` | 用 `drive()` 转成 `move` |
| `target` | 8 类 | `weapon()` 选中的 target | 5 个敌方槽位 + 前哨 + 基地 + 无 |
| `fire` | Bernoulli | `weapon()` 的 `fire` | 含对准/热量/弹量门控 |
| `posture` | 3 类 | `sentry()` 的 `wanted` | attack/defense/move |
| `enhanced` | Bernoulli | `sentry()` 的 `enhanced` | 强化姿态 |

可选：`jump`、`leg_height`（2772 串联腿）、`remote_heal`、`buy_ammo`。第一版建议保持规则，不增加学习维度。

### 4.2 教师 trace 的正确做法

不要改库里的原文件。复制一份到：

```
rm_rl/distill/teachers/gpt61_2027_adaptive_2772_traced.py
```

只加三处：

```python
# sentry() 内，goal 确定后
memory["goal"] = [float(goal[0]), float(goal[1])]
memory["wanted"] = wanted
memory["enhanced"] = bool(enhanced)

# weapon() 内，target 确定后
if robot["role"] == "sentry":
    ctx.state.setdefault("trace", {})["target"] = target_key(target)

# act() 返回前
state["trace"] = {
    "target": state.get("trace", {}).get("target", "none"),
    "goal": state.get("sentry", {}).get("goal"),
    "posture": state.get("sentry", {}).get("wanted"),
    "enhanced": state.get("sentry", {}).get("enhanced"),
}
```

`target_key(target)` 映射：

- 敌方机器人：`enemy:{slot}`（1/3/4/6/7）；
- 无人机：`drone:{id}`；
- 前哨：`outpost:{site}`；
- 基地：`base`；
- 无：`none`。

**行为 parity 检查**：原版 vs traced 各跑 20 局同 seed，逐 tick 比较 `move/aim/pitch/fire/posture`，要求 100% 一致；trace 只增加 `state` 字段，不能改变动作。

### 4.3 集成教师

主教师 2772 是确定性的，直接做 KL 会退化成无穷大。用集成构造“软标签”：

- 成员：`gpt61_2027_adaptive_2772`、`claude_opus55_xhigh_2027_adaptive_2772`、`gpt61_2027_adaptive_2771`（仅 2771 平台）、`gpt61_2027_control`、`gpt61_2027_pressure`。
- `target`：投票分布；平票时均匀；温度 τ 软化。
- `goal`：中位数；离散度作为不确定性。
- `fire/posture/enhanced`：多数票 + label smoothing 0.05。
- 训练时每个状态跑 K=3 个教师即可；K 太大会拖慢采样。

如果只用单教师：`target` 用 one-hot + smoothing 0.05；`goal` 用高斯 NLL；`fire` 用 BCE。不要对确定性教师直接算 reverse KL。

---

## 5. 学生层：分层战术策略

### 5.1 观测契约（2027 原生）

固定槽位，避免“谁在场”改变列语义：

| 块 | 维度 | 内容 |
|---|---:|---|
| ego | 24 | x/28, y/15, z, vx, vy, heading sin/cos, aim sin/cos, hp 比, heat 比, ammo/700, alive, posture one-hot(3), enhanced, jump cd, leg height, speed, power, time/420, remaining/420, control diff, coins/4000 |
| allies | 4×12 | 槽位 1/3/4/6；相对位置（ego 坐标系）、距离、hp 比、alive、ammo 比、heat 比、posture、model 标志、last seen |
| enemies | 5×14 | 槽位 1/3/4/6/7；visible、相对位置、距离、hp 比、alive、vulnerability、defense、role one-hot、last seen age、速度（可见时） |
| structures | 12 | 双方前哨 hp/owner/rotation、双方基地 hp/护甲、四控制点 owner/progress |
| zones/econ | 12 | 中央卡、前哨卡、补给、增益、金币、击杀、伤害差 |
| history | H×D | 最近 H 帧堆叠（H=4–8），处理部分可观测 |

- 所有相对位置用 ego 朝向旋转到局部系；蓝方镜像到红方坐标系，训练时两侧共享。
- 不可见敌人：位置置 0、距离置 1、`visible=0`；不要用全图状态泄漏。
- 归一化统计量随 checkpoint 保存；导出时内嵌。

### 5.2 动作空间

| 头 | 维度 | 分布 | 说明 |
|---|---:|---|---|
| `goal` | 2 | Gaussian / tanh | 世界坐标 (x/28, y/15)；`drive()` 转 `move` |
| `target` | 8 | Categorical | 1/3/4/6/7 + outpost + base + none；mask 非法 |
| `fire` | 1 | Bernoulli | 与对准/热量/弹量门控相与 |
| `posture` | 3 | Categorical | attack/defense/move |
| `enhanced` | 1 | Bernoulli | 强化姿态 |
| optional `jump` | 1 | Bernoulli | 2772 串联腿；第一版可关 |

动作组装（部署时同样）：

```python
goal_world = (g[0] * 28.0, g[1] * 15.0)
fields = drive(robot, goal_world, obs, memory, tolerance=0.3)
target = decode_target(target_logits, obs, masks)
if target is None:
    fields.update(aim=aim_at(robot, ctx.zone(ctx.enemy, "central")), fire=False)
else:
    aim, pitch = firing_solution(robot, target)
    fields.update(aim=aim, pitch=pitch,
                  fire=bool(fire_head and aligned(robot, aim, pitch)
                            and can_fire(robot) and heat_ok(robot)))
fields.update(posture=POSTURES[posture_id],
              posture_enhanced=bool(enhanced_head))
fields.update(ammo_fields(robot, ctx, 40, 100, 100, 50))
```

### 5.3 网络

- trunk：`LayerNorm → Linear(obs_dim, 256) → ReLU → Linear(256, 256) → ReLU`；
- heads：`goal(2)`、`target(8)`、`fire(1)`、`posture(3)`、`enhanced(1)`；
- 参数量：H=4 约 12–18 万，H=8 约 35–40 万；FP16 约 0.25–0.8 MB，压缩后约 0.15–0.4 MB。若超 512 KiB，降为 192×2、H=4 或 int8。
- 纯 Python 推理：matmul + ReLU + softmax；10 Hz 下 p99 目标 <50 ms（200 ms 限额）。

**为什么分层**：

- 教师的瞄准是解析解，学它只会引入误差；
- 战术决策的样本效率远高于 6 维连续动作；
- 导出小，纯 Python 可跑；
- 失败可回退到教师规则。

**对照方案（B 计划）**：端到端克隆 `move/aim/pitch/fire/power` 六维。实现简单，但瞄准精度和泛化通常更差；只作为消融，不作为主方案。

---

## 6. 数据管线

### 6.1 教师轨迹

- 300–500 局 × 420 s × 10 Hz ≈ 126–210 万条 sentry transition。
- 对手池：`hold`、`adaptive_2731`、`gpt61_2027_adaptive_2771`、`claude_..._2772`、`gpt61_2027_control`、`gpt61_2027_pressure`；教师自己也可作为对手（20%）。
- 种子 0–N；每局换边；红 7 = 教师，红 1/3/4/6 = 基线，蓝 = 对手全队。
- 每局记录：`obs` 特征、五类标签、mask、reward、done、`match_id/seed/opponent/side`。
- 按 **match** 划分 train/val，不能按 transition 随机划分（同局高度相关）。

### 6.2 DAgger

1. 用教师数据训 BC；
2. 学生跑 50–100 局，遇到学生状态时让教师标注；
3. 合并，重训；
4. 重复 2–3 轮。

这是处理“学生走到教师没走过的状态”的关键；只做离线 BC 会在 OOD 状态崩。

### 6.3 存储

```
data/distill_2772/
  train-000.npz  # obs float16, goal float16, target int8, fire int8,
                 # posture int8, enhanced int8, reward float16, done bool,
                 # mask uint8, meta int32
  val-000.npz
  meta.json      # obs_dim, action spec, norm stats, teacher hash, engine hash
```

- 每条 ~500 B；200 万条 ~1 GB；分片 10 万条。
- 不存完整 400 MB replay；只存特征和标签。
- 记录教师文件 SHA-256、lineup、rules/engine hash，保证可复现。

---

## 7. 训练配方

### 7.1 Stage 0：环境与评测底座

- `ArenaEnv` 冒烟：教师 vs `hold` 30 s、420 s 各 1 局；
- 教师原版 vs traced 动作 parity；
- 观测合法性检查：不可见敌人位置必须为 0；
- 评测脚本：固定 20 seed × 换边 × 3 对手，输出胜率/控制度/伤害/存活/延迟。

**Gate G0**：本地引擎结果与 `arena.py test` 同 seed 同 lineup 的胜负/控制度趋势一致；engine/rules hash 一致。

### 7.2 Stage 1：BC / DAgger 冷启动

损失：

```
L_BC = -[ log N(g_T; μ, σ²)
        + log Cat(c_T; logits)
        + BCE(f_T; logit_f)
        + log Cat(p_T; logits_p)
        + BCE(e_T; logit_e) ]
```

- 优化：AdamW，lr 3e-4，batch 1024，50k–100k steps，warmup 1k，grad clip 1.0；
- 类别标签 smoothing 0.05；goal 用 Gaussian NLL（σ 可学习，初值 0.1）；
- 验证：target top-1 一致率、goal 中位误差、fire F1、posture 准确率；
- 早停按验证综合分数，不按训练 loss。

**Gate G1**：

- target top-1 ≥ 85%；
- goal 中位误差 ≤ 0.8 m；
- fire F1 ≥ 0.80；
- posture ≥ 90%；
- 闭环 vs `hold` 胜率 ≥ 教师 − 10 pp（允许 BC 初期掉点）。

### 7.3 Stage 2：离线 RL（IQL + AWR + 教师 CE）

在现有 `rm_rl/algos/iql.py` 上改：

- critic：`Q(s,a)` 双 Q + `V(s)`；a 为五类动作的拼接/嵌入；
- IQL：
  - `L_V = expectile_τ(V(s) - Q_target(s,a))`；
  - `L_Q = MSE(Q(s,a), r + γ V(s'))`；
  - `L_π = -exp(clip((Q(s,a_T) - V(s))/β, max=100)) · log πθ(a_T|s)`；
- 加教师 CE：`L = L_IQL + λ_bc · L_BC`，λ_bc=0.1–0.3；
- 可选 CQL 保守项，若混合行为（教师 + 基线 + 噪声）导致 OOD。

超参：γ=0.99，expectile=0.7，β=1.0，polyak=0.005，lr 3e-4，batch 1024，100k steps。

**这是“RL 蒸馏”的第一层**：不是简单模仿教师，而是按 `exp(A/β)` 给教师动作加权——教师做得好的状态多学，教师动作在 Q 下变差的状态少学。

**Gate G2**：闭环 vs `hold` 比 BC 提升 ≥5 pp 胜率，或控制度 +10%；对教师一致率不崩（≥80%）。

### 7.4 Stage 3：在线 PPO + on-policy KD

#### PPO

- 环境：8–16 个 `ArenaEnv`；
- 回合：先 120–180 s 课程，再 420 s；
- rollout：每环境 2048 policy steps；GAE(γ=0.995, λ=0.95)；
- 更新：4 epochs，minibatch 4096，clip 0.2，lr 3e-4，entropy 0.005，value coef 0.5，grad clip 0.5；
- 动作：混合分布联合 log-prob；mask 非法 target；
- 奖励：见 7.5；回报归一化。

#### 教师 KD / 信任域

学生自己采样状态，教师在同一状态打标签（DAgger + on-policy distillation）：

```
L_KD = -[ Σ_c p_T(c|s) log p_θ(c|s)          # target, soft
        + BCE(f_T, f_θ)
        + Σ_p p_T(p|s) log p_θ(p|s)          # posture
        + BCE(e_T, e_θ)
        + ||μ_θ(s) - g_T(s)||² / (2σ²) ]     # goal
```

总损失：

```
L = L_PPO
  + λ_bc(t) · L_BC
  + λ_kd(t) · L_KD
  + β_kl · KL(π_θ || π_ref)
  + c_v · L_VF
  - c_e · H(π_θ)
```

- `π_ref`：BC checkpoint 或教师软分布；**不要**对确定性教师直接算 KL。
- `λ_bc`：0.5 → 0.1 线性退火；`λ_kd`：1.0 → 0.2。
- `β_kl` 自适应：KL > 1.5×target 时 ×1.5；< target/1.5 时 ÷1.5；target 0.01–0.03。
- 探索：goal σ 下限 0.05；fire/target 温度；前 20% 步数提高熵。
- 课程：先固定对手 `hold`，再加入策略库，最后加教师/历史学生。

**Gate G3**：

- vs `hold` 胜率 ≥ 教师 − 3 pp；
- vs 策略库平均 ≥ 教师 − 5 pp；
- 决策延迟 p99 < 50 ms（PyTorch 训练环境不计，导出后测）；
- 无非法动作、无 NaN、无持续回退。

### 7.5 奖励

用 **potential-based shaping**，保证不改最优策略：

```
Φ(s) = 0.6 * tanh((control_red - control_blue) / 40)
     + 0.2 * tanh((damage_red - damage_blue) / 2000)
     + 0.1 * (base_hp_red - base_hp_blue) / 10000
     + 0.1 * (outpost_hp_red - outpost_hp_blue) / 2500
     + 0.05 * sentry_hp_ratio
r_t = γ * Φ(s_{t+1}) - Φ(s_t)
terminal: +5 胜 / -5 负 / 0 平
```

- 2027 到时先比控制度，再比伤害，再比存活；Φ 的权重要与这个优先级一致。
- 不要给“开火”本身正奖励；否则学生会刷弹。
- 不要给“移动距离”正奖励；否则会转圈。
- 终局奖励与 Φ 都保留；Φ 只做稠密引导。

### 7.6 Stage 4：联赛 / self-play

- 对手池：`hold`、`adaptive_2731`、策略库 Top-K、教师、历史学生快照（每 50 更新冻结一个）。
- PFSP 权重 ∝ `(1 - win_rate)^2`；教师占比 20%，历史学生 30%，策略库 50%。
- 每 200 更新做一次 20 seed × 换边评测；只保留“对池平均不降、对教师不降”的 checkpoint。
- 防止“只赢基线”：评测集必须含教师和 3 个以上风格不同的策略库对手。

### 7.7 超参总表

| 项 | 值 |
|---|---|
| γ / GAE λ | 0.995 / 0.95 |
| PPO clip | 0.2 |
| PPO epochs | 4 |
| rollout / env | 2048 policy steps |
| minibatch | 4096 |
| lr | 3e-4（BC/IQL/PPO 同量级） |
| entropy | 0.005 |
| value coef | 0.5 |
| grad clip | 0.5 |
| BC steps | 50k–100k |
| IQL steps | 100k |
| PPO steps | 3M–5M physics steps |
| frame stack H | 4–8 |
| hidden / depth | 256 / 2（超 512 KiB 则 192/2） |
| KD τ | 2.0 |
| λ_bc / λ_kd | 0.5→0.1 / 1.0→0.2 |
| KL target | 0.01–0.03 |
| envs | 8–16 |

---

## 8. 评测与验收

### 8.1 本地闭环

- 50 个 seed × 换边 × 5 个对手 = 500 局；8 并行约 1–1.5 h。
- 指标：
  - 胜率（Wilson 95% CI）；
  - 终局控制度差、伤害差、基地/前哨血量差；
  - 哨兵存活时间、死亡次数、命中率、弹量效率；
  - `policy_errors`、非法动作、NaN、决策延迟 p50/p99。
- 对照：教师、BC、IQL、PPO、PPO+KD、无 KD 消融。
- 同 seed 配对比较；换边消除侧别偏差。

### 8.2 蒸馏保真度

在 held-out 教师轨迹上：

- target top-1 / top-3 一致率；
- goal 中位误差、90 分位误差；
- fire F1、posture 准确率；
- 与教师集成分布的 KL/CE；
- 在“多目标歧义”“无目标”“低弹量”“被压制”子集上的分项。

### 8.3 Arena 服务端

```bash
python3 -B arena.py status
python3 -B arena.py test --opponent baseline --duration 30 --games 1
python3 -B arena.py results <JOB_ID>
python3 -B arena.py test --opponent baseline --duration 420 --games 5 --seed 100 --swap-sides
python3 -B arena.py results <JOB_ID>
```

判读顺序：

1. `policy_errors` 是否为 0；
2. 胜负/控制度；
3. 哨兵分项；
4. 延迟与日志。

**Gate G4**：

- 420 s × 5 × 换边无 `policy_errors`；
- 对 baseline 胜率 ≥ 教师同条件 − 3 pp；
- 源码 ≤512 KiB；
- `python3 -S` 下可导入、可 `act`；
- p99 决策 <50 ms（保守目标），最坏 <200 ms。

### 8.4 消融

| 消融 | 目的 |
|---|---|
| BC only | 蒸馏下限 |
| +IQL/AWR | 离线 RL 增益 |
| +PPO | 在线探索增益 |
| +KD | 教师锚定增益 |
| 分层 vs 端到端 | 动作抽象是否值得 |
| H=1/4/8 | 历史长度 |
| 单教师 vs 集成 | 软标签收益 |
| Φ 有无 | 奖励塑形是否有效 |
| 对手池大小 | 泛化/过拟合 |

---

## 9. 导出与部署

### 9.1 纯 Python 运行时

复用 `scripts/export_arena_policy.py` 的思路：

- 权重 FP16 → `struct.pack('<e')` → zlib → base85；
- 内嵌 `mean/std`、obs 维度、动作 spec、target mask；
- 纯 Python `linear/norm/relu/softmax`；
- 技能库直接复制教师函数：`drive / firing_solution / barrel_angles / ammo_fields / aim_at / can_fire`；
- 状态：frame stack、`stuck` memory、`sentry` memory；JSON <256 KiB；
- 回退：推理异常/obs 非法 → 教师规则（最近可攻击地面目标）→ 保证不空转。

### 9.2 体积与延迟

- 先导 256×2；若 >512 KiB：
  - 降 192×2；
  - 权重 int8 + 每通道 scale；
  - 只导出必要 heads；
  - 技能库函数去重/精简。
- 本机用 `python3 -S`（无 site-packages）测 10k 次推理，记录 p50/p99/max；目标 p99 <80 ms，硬上限 200 ms。若 256×2 + H=8 超目标，降 H=4 或 192×2。
- 注意：比赛容器 1 CPU、1 GiB；不要在 `act` 里做全图搜索/大列表排序。

### 9.3 动作合法性

导出前用 SDK 校验：

- `controlled_ids` 只含 `"7"`；
- 动作字段在 `Action` 允许集合；
- 数值有限；
- target 不指向不可见/死亡/无敌/空中非法目标；
- 动作 JSON <16 KiB，state <256 KiB。

---

## 10. 执行计划

### 10.1 最小可行版（MVP，1–2 天）

1. `ArenaEnv` + 教师 trace + parity（0.5 天）；
2. 100–150 局教师数据 + BC（0.5 天）；
3. IQL/AWR 微调（0.5 天）；
4. 导出纯 Python + 本地 30/120/420 s 验证（0.5 天）。

MVP 不追求超过教师，先保证“学生能跑、不掉点、可提交”。

### 10.2 完整版（5–7 天）

| 阶段 | 时间 | 产出 | Gate |
|---|---|---|---|
| P0 环境/评测 | 0.5 d | `arena_env.py`、`evaluate.py` | G0 |
| P1 教师数据/BC | 1 d | 300–500 局、BC ckpt | G1 |
| P2 离线 RL | 1 d | IQL/AWR ckpt | G2 |
| P3 在线 PPO+KD | 2 d | PPO ckpt、消融 | G3 |
| P4 联赛/导出 | 1 d | 最终 `strategy.py` | G4 |
| P5 服务端验证 | 0.5 d | Arena 测试报告 | 提交 |

### 10.3 90 分钟比赛窗口

训练在窗口外完成；窗口内只做部署与验证：

- 0–5 min：`status`、安装 `strategy.py`、`python3 -S` 自检；
- 5–10 min：先提交教师版兜底；
- 10–20 min：30 s 冒烟，查 `policy_errors`；
- 20–40 min：120 s × 2 局；
- 40–80 min：420 s × 5 × 换边；
- 80–90 min：提交学生版；若异常，回退教师版。

不要在 90 分钟内训练；不要把调试和提交挤在最后 5 分钟。

---

## 11. 风险与对策

| 风险 | 表现 | 对策 |
|---|---|---|
| 教师/平台不匹配 | 2772 教师跑 2771，姿态/运动异常 | 固定 lineup；换对应教师 |
| trace 改变行为 | 标签对了但动作变了 | 复制文件 + parity 20 局逐 tick |
| 标签歧义 | 多目标/遮挡时 target 噪声 | 集成投票 + smoothing；歧义样本降权 |
| 分布漂移 | BC 到 OOD 状态崩 | DAgger 2–3 轮；PPO 探索；KL 锚 |
| 奖励作弊 | 刷弹/转圈/送死 | potential-based；终局+控制度；消融 |
| 只赢基线 | 对教师/策略库掉点 | 对手池含教师；PFSP；多风格评测 |
| 导出超限 | >512 KiB / >200 ms | 192×2、int8、剪枝、技能库精简 |
| 纯 Python 慢 | p99 超限 | 预计算、少层、状态缓存、早退 |
| 引擎版本漂移 | 本地与服务器不一致 | 记录 engine/rules hash；同版本评测 |
| 过拟合验证集 | 线上掉点 | 按 match 划分；50 seed；换边 |
| 时间不够 | 没导出/没提交 | MVP 先走 BC+AWR；教师兜底 |

---

## 12. 代码骨架

### 12.1 目录

```
rm_rl/distill/
  arena_env.py        # Match 封装、向量环境、奖励
  teachers.py         # 教师加载、trace、集成
  features.py         # 2027 obs → 固定向量、mask、frame stack
  actions.py          # 动作 spec、技能组装、合法性
  policy.py           # HybridTacticalPolicy
  losses.py           # PPO / KD / AWR
  collect.py          # 教师/学生轨迹 → npz
  train_bc.py
  train_iql.py
  train_ppo.py
  league.py
  evaluate.py
  export_strategy.py
configs/distill_2772.yaml
docs/RL_DISTILL_PLAN.md
```

### 12.2 环境核心

```python
# rm_rl/distill/arena_env.py
import sys, json
from pathlib import Path

class ArenaEnv:
    def __init__(self, app_root, seed, duration=420, map_name="rmuc2027",
                 lineups=None, red=None, blue=None):
        sys.path.insert(0, str(app_root))
        from rmuc_arena.engine import Match
        self.Match = Match
        self.seed, self.duration, self.map_name = seed, duration, map_name
        self.lineups, self.red, self.blue = lineups, red, blue

    def reset(self):
        self.match = self.Match(seed=self.seed, duration=self.duration,
                                map_name=self.map_name, lineups=self.lineups)
        self.prev = self.match.snapshot()
        return self.observe()

    def observe(self):
        return {"red": self.match.observation("red", [7]),
                "blue": self.match.observation("blue", [7])}

    def step(self, red_cmd, blue_cmd):
        # red_cmd/blue_cmd 由每槽位策略合成，例如 {"7": {...}, "1": {...}, ...}
        cmd = {"red": red_cmd, "blue": blue_cmd}
        frame = self.prev
        for _ in range(2):
            frame = self.match.step(cmd)
            if self.match.status == "finished":
                break
        reward = self.reward(self.prev, frame)
        self.prev = frame
        return self.observe(), reward, self.match.status == "finished", frame

    def reward(self, prev, cur):
        # potential-based; 见 7.5
        ...
```

### 12.3 策略头

```python
class HybridTacticalPolicy(nn.Module):
    def __init__(self, obs_dim, hidden=256, depth=2):
        super().__init__()
        self.trunk = mlp([obs_dim] + [hidden] * depth)
        self.goal = nn.Linear(hidden, 2)
        self.log_std = nn.Parameter(torch.full((2,), -2.0))
        self.target = nn.Linear(hidden, 8)
        self.fire = nn.Linear(hidden, 1)
        self.posture = nn.Linear(hidden, 3)
        self.enhanced = nn.Linear(hidden, 1)

    def forward(self, obs, mask):
        h = self.trunk(obs)
        tgt = self.target(h).masked_fill(mask < 0.5, -1e9)
        return self.goal(h), self.log_std.exp(), tgt, \
               self.fire(h).squeeze(-1), self.posture(h), self.enhanced(h).squeeze(-1)
```

### 12.4 损失

```python
# PPO + KD + AWR 的组合
loss = ppo_loss(logp, logp_old, adv, value, ret, entropy)
loss = loss + lam_bc * bc_loss(...) + lam_kd * kd_loss(...)
loss = loss + beta_kl * kl_divergence(dist, ref_dist)
```

### 12.5 命令

```bash
# 0) 环境冒烟
python -m rm_rl.distill.collect --teacher gpt61_2772 --opponent hold \
    --games 1 --duration 30 --workers 1 --out /tmp/distill_smoke

# 1) 教师数据
python -m rm_rl.distill.collect --teacher gpt61_2772 \
    --opponents hold,adaptive_2731,gpt61_2771,claude_2772 \
    --games 300 --duration 420 --workers 8 --out data/distill_2772

# 2) BC
python -m rm_rl.distill.train_bc --data data/distill_2772 \
    --out rm_runs/distill_2772_bc --steps 80000

# 3) 离线 RL
python -m rm_rl.distill.train_iql --data data/distill_2772 \
    --init rm_runs/distill_2772_bc --out rm_runs/distill_2772_iql --steps 100000

# 4) 在线 PPO + KD
python -m rm_rl.distill.train_ppo --init rm_runs/distill_2772_iql \
    --envs 8 --steps 5e6 --kd 1.0 --out rm_runs/distill_2772_ppo

# 5) 评测
python -m rm_rl.distill.evaluate --policy rm_runs/distill_2772_ppo/best.pt \
    --seeds 0-49 --opponents hold,adaptive_2731,gpt61_2772 --swap-sides

# 6) 导出
python -m rm_rl.distill.export_strategy --ckpt rm_runs/distill_2772_ppo/best.pt \
    --out ~/.config/Arena-1/workspaces/22/strategy.py
```

---

## 13. 与现有 RMUC-OfflineRL 的复用

| 现有模块 | 复用方式 | 需要改 |
|---|---|---|
| `rm_rl/algos/iql.py` | 离线 RL 主干 | obs/action spec 换 2027；加 KD |
| `rm_rl/algos/networks.py` | trunk/heads 参考 | 增加 goal/posture/enhanced 头 |
| `rm_rl/data/dataset.py` | npz 分片/归一化 | 新 schema；按 match 划分 |
| `scripts/export_arena_policy.py` | 纯 Python 导出 | 多 head、frame stack、技能库 |
| `scripts/arena/runtime.py` | Arena obs 适配 | 2027 原生特征；不要硬套 161-D |
| `scripts/arena/test_runtime.py` | 纯 Python 自检 | 新动作/状态 |
| 2026 日志 | 可选表征预训练 | 观测契约不同；只做 aux，不混主训练 |

**不要**直接把 2026 的 161-D 观测硬接到 2027 引擎上；槽位（2026 有工程 2，2027 没有）、空中系统、控制点都不同。要么重训 2027 原生特征，要么用适配器并做严格对齐。

---

## 14. 一句话总结

**用本地 Rust 引擎做真环境，用 2772 教师做先验，用分层动作空间把“学什么”缩小到战术层；BC 冷启动、IQL/AWR 做离线 RL 蒸馏、PPO+KD 做在线 RL 蒸馏，最后导出纯 Python。** 这样既能在 200 ms/512 KiB 的部署约束内落地，又有真实的 RL 增益，而不是把 3600 行规则压成一个只会模仿的网络。

---

# 附录 A：雷达站 → 哨兵“只输出坐标点”变体

## A.1 结论

**有作用，而且这个场景比全策略蒸馏更适合用这套方案。**

原因：

- 动作从 15 维混合动作塌缩成 **2 维坐标点**（或“候选点分类”），样本复杂度低一个数量级；
- 2772 教师的 `sentry()` 里本来就直接算了一个 `goal` 点，**天然就是 waypoint 标签**，不需要从 `aim` 反推目标；
- 底层导航、瞄准、开火由哨兵既有控制器负责，学生只学“去哪”，职责边界清楚；
- 导出体积极小，纯 Python 的 2D 输出几乎不可能超 200 ms/512 KiB；
- RL 的收益点很明确：控制度、制高点、暴露度、转点时机，这些都是教师启发式难以手调最优的。

但要 **做减法 + 三点增强**，不能原样照搬：

| 原方案组件 | waypoint-only 是否保留 | 调整 |
|---|---|---|
| 本地 Rust 引擎 | 保留 | 注入“雷达观测”（全局敌方位置 + 噪声/延迟/丢帧） |
| 教师 trace | 保留，但只取 `goal` | `target/fire/posture/enhanced` 全部不要 |
| 学生 heads | 只保留 `goal` | 连续 2D，或候选点分类 |
| BC/IQL/AWR | 保留 | 动作换成 2D/候选点，损失换成 MSE/CE |
| PPO + KD | 保留 | 动作空间小，PPO 更稳；KD 只对 `goal` |
| 奖励 | 保留团队 potential | 增加“位置质量”项：控制度、制高点、暴露、转点代价 |
| 导出 | 保留 | 更简单：小 MLP 或候选打分器，<50 KB |
| 评测 | 保留 | 固定下游哨兵控制器，只 A/B waypoint 策略 |

## A.2 两种动作形式，优先选候选点分类

### 方案 1（推荐）：候选点打分

不让网络直接回归任意 `(x, y)`，而是预生成一组 **战术锚点/候选点**：

- 四个控制点/前哨卡：己方中央、敌方中央、己方前哨卡、敌方前哨卡；
- 制高点、补给区、装配区附近、掩体点、隘口、隧道口、撤退点、侧翼点；
- 以哨兵当前位置为中心的局部可通行栅格采样（或 A* 路网节点）；
- 每个候选点带特征：路网距离、到控制点距离、高度、掩体/暴露、敌方威胁、队友距离、撤退路线、是否在禁入区。

策略对 K 个候选点打分：

```
score_i = MLP([global_features, candidate_features_i])
p_i = softmax(score_i)
输出 argmax_i 的 (x_i, y_i)
```

优点：

- 输出一定可通行/可到达（候选点预过滤）；
- 不会出现网络输出场外/墙内点；
- 动作是离散 K 类，PPO/BC/KD 都更稳；
- 纯 Python 导出只是 K 次小 MLP 前向，K=32–128 也很快；
- 教师 `goal` 可以映射到最近候选点做标签。

### 方案 2：连续 2D 回归

`goal ~ N(μθ(s), σ²)`，输出后做投影/裁剪到可通行区域。实现简单，但容易出现：

- 输出墙内/场外/禁入区；
- 目标抖动；
- 不可达点导致下游控制器原地打转。

只作为对照。

## A.3 观测：雷达视角

雷达站模型和车载策略的观测不同，建议固定特征：

| 块 | 内容 |
|---|---|
| 敌方雷达 | 每个敌方槽位的全局位置、速度、最后更新时间、置信度/协方差、是否丢失 |
| 预测 | 敌方 1–3 s 预测位置（用于提前占位） |
| 己方 | 哨兵/队友位置、血量、弹量、存活、姿态、是否被压制 |
| 地图 | 控制点归属/进度、基地/前哨血量、制高点/掩体/隘口锚点特征 |
| 威胁 | 敌方到候选点的距离/射界、己方暴露度、被集火风险 |
| 宏观 | 时间、控制度差、伤害差、经济、剩余时间 |

关键：**训练时要显式模拟雷达噪声**——位置高斯噪声、1–3 s 延迟、随机丢帧、覆盖盲区。否则仿真里用全图真值训练，实车/实赛一上雷达就崩。

## A.4 教师标签

- 2772 教师的 `sentry()` 里有现成 `goal`；trace 出来即可。
- 教师用的是车载视野，不是雷达全局；**标签仍然有效**（它表达“这个局面该去哪”），但学生观测更强，不要强迫学生复制教师的“信息劣势”。
- 集成教师：对多个教师的 `goal` 取中位数/聚类中心；若差异大，说明局面歧义，降低该样本权重。
- 教师 `goal` 若不在候选点集合内：映射到最近候选点；或保留一个连续残差头（候选点 + 小 offset）。

## A.5 训练配方（在 A.2 方案 1 下）

1. **BC**：`L = CE(teacher_candidate, p)`；教师点映射到候选点；2–5 万步足够。
2. **IQL/AWR**：`Q(s, candidate)` 或 `Q(s, point)`；AWR 权重 `exp((Q−V)/β)`；教师 CE 辅助。
3. **PPO + KD**：离散 K 类 PPO；`L_KD = CE(p_T, p_θ)`；KL 锚到 BC/教师软分布；动作空间小，2–3M steps 即可。
4. **课程**：先固定对手 `hold`，再加策略库，最后加教师/历史学生；雷达噪声从 0 逐步加到实战水平。
5. **稳定性**：加“转点代价”——目标切换时惩罚 `||p_new − p_old||` 或加迟滞；否则策略会在两个点之间抖动。

## A.6 奖励

在原有团队 potential 基础上，增加 waypoint 相关项：

```
Φ_pos = w1 * control_pressure(goal)
      + w2 * high_ground(goal)
      - w3 * exposure(goal)
      - w4 * travel_time(goal)
      - w5 * threat(goal)
```

- `control_pressure`：候选点对控制点/前哨卡的占领贡献；
- `high_ground`：制高点/射界优势；
- `exposure`：到敌方可见火力/集火区的暴露；
- `travel_time`：到达时间，避免“看起来好但到不了”；
- `threat`：敌方到该点的射界/距离。

终局仍用 +5/−5；控制度是 2027 第一判据，权重要压过伤害。

## A.7 评测

固定下游哨兵控制器（导航/瞄准/开火不变），只换 waypoint 策略：

- 对照：教师 goal、BC、IQL、PPO、PPO+KD；
- 指标：胜率、控制度、制高点时间、暴露时间、受伤/死亡、平均转点距离、卡墙率、到达率；
- 雷达条件：无噪声 / 0.3 m 噪声 / 1 s 延迟 / 20% 丢帧 / 组合；
- 50 seed × 换边 × 3 对手；同 seed 配对。

**关键 gate**：学生 waypoint 在“到达率 ≥95%、卡墙率 <1%”前提下，控制度不低于教师；否则先修候选点/下游控制器，不要怪 RL。

## A.8 部署

- 若模型跑在哨兵容器内：小 MLP/候选打分器，纯 Python，<50 KB，1–10 Hz，p99 <20 ms；输出 `(x, y)` 给 `drive()`；异常回退教师 goal。
- 若模型跑在雷达站/边缘服务器：可用 PyTorch，不受 512 KiB 限制；但接口必须固定：输入观测 schema、输出场地坐标、红蓝镜像约定、时间戳/延迟字段。
- 无论哪种，坐标语义要写死：场地坐标 `x∈[0,28], y∈[0,15]`，红方坐标系；蓝方镜像；禁入区/墙内点必须投影。

## A.9 主要坑

1. **雷达全图 vs 教师车载视野**：不要拿雷达真值去喂教师标签生成器；标签是“去哪”，不是“看见了谁”。
2. **下游控制器耦合**：waypoint 再好，哨兵导航/避障跟不上也白搭；必须闭环训练，不能只做离线点预测。
3. **坐标抖动**：加转点代价/迟滞；否则 1 Hz 输出会在两个锚点间跳。
4. **不可达点**：候选点预过滤 + 路网距离；连续回归必须投影。
5. **奖励信用分配**：位置收益是长期的；用 potential-based shaping，别给“到达点”一次性大奖励。
6. **雷达延迟**：训练加延迟/丢帧；部署用预测位置，不要用过期帧。
7. **过拟合教师**：教师 goal 是启发式，不是最优；PPO 阶段要允许偏离，KD 权重退火。

## A.10 最小实验（2–3 天）

1. 从 2772 教师 trace 出 `goal`，映射到 32–64 个候选点；
2. 本地引擎 + 合成雷达（噪声/延迟/丢帧），固定下游哨兵控制器；
3. BC 2 万步 → IQL 5 万步 → PPO 1–2M steps + KD；
4. 评测：控制度、制高点时间、到达率、卡墙率；
5. 导出 2D 输出接口，先在雷达站侧跑，不急着上车。

这个变体不需要原方案里的 target/fire/posture 头和教师瞄准技能，落地成本更低，RL 收益也更直接。
