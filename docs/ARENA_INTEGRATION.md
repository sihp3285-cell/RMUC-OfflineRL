# Arena 接入记录：distilled waypoint → 普通哨兵

日期：2026-10-25  
工作区：`/home/delphine/.config/Arena-1/workspaces/22`

## 1. 已接入什么

`strategy.py` 已经替换为：

```
distilled waypoint model (legal observation)
        ↓  one field point
2772 sentry low-level (drive / aim / fire / posture / ammo)
```

- 模型：`rm_runs/waypoint_legal_cls/best.pt`，4 锚点分类器；
- 输入：Arena 合法 `observation`（己方 5 台 + 可见敌方），不依赖全帧真值；
- 输出：一个场地坐标点；
- 下游：`gpt61_2027_adaptive_2772` 的哨兵底层逻辑；模型只替换 `drive()` 的目标点；
- 纯 Python：无 numpy/torch/onnxruntime，只用标准库 + `sdk`；
- 源码：**444,951 bytes**（<512 KiB）；
- 决策延迟（本地 2 核并发）：p50 **7.9 ms**，p99 **14.2 ms**，max **24.7 ms**；
- 安全门控：中央卡完全控制时不因远端锚点放弃；满弹满血时不去补给。

原 `strategy.py` 备份在：

`/home/delphine/rm/arena_strategy_backup/strategy.py.bak-waypoint`

## 2. Arena 服务端状态

当前 session：

```text
session_id: 6cd2fd72a7bee900
phase: expired
deadline_utc: 2026-10-25T10:15:57Z
```

`arena.py test` 返回：

```text
Error: Development deadline expired; tests and submissions are closed
```

工作区已通过文件校验（只有 `strategy.py` 可编辑；`__pycache__` 已清理），**需要新的计时窗口才能跑 Arena 服务端测试**。

启动新窗口后：

```bash
cd /home/delphine/.config/Arena-1/workspaces/22
python3 -B arena.py status
python3 -B arena.py test --opponent baseline --duration 30 --games 1
python3 -B arena.py results <JOB_ID>
python3 -B arena.py test --opponent baseline --duration 420 --games 5 --seed 100 --swap-sides
python3 -B arena.py results <JOB_ID>
python3 -B arena.py submit
```

注意：不要在工作区里直接 `python3` import `strategy.py`，会生成 `__pycache__` 导致 Arena 拒绝；用 `python3 -B` 或在外部目录 import。

## 3. 本地 Arena 等价测试

因为服务端窗口已过期，用同一个 Rust 引擎 + 同一份 `strategy.py` 做了本地全队测试（红 7 = 候选，红 1/3/4/6 = hold，蓝 = hold）。

### 60 s

| seed | 结果 | red/blue control | damage red/blue |
|---:|---|---:|---:|
| 2000 | 红胜 | 1.20 / 1.20 | 2855 / 2620 |
| 2001 | 红胜 | 0.75 / 0.35 | 2600 / 2790 |

### 420 s

| seed | 候选 | red/blue control | 对照 hold red/blue | 结果 |
|---:|---|---:|---:|---|
| 3000 | waypoint | 15.75 / 21.50 | 30.75 / 19.15 | 蓝胜（不如 hold） |
| 3001 | waypoint | 40.15 / 0.95 | 45.15 / 14.75 | 红胜（接近 hold） |

**结论：接入和推理链路正常，但当前学生不等于更强。** seed 3000 上模型离开中央卡导致控制度明显低于 hold；seed 3001 正常。根因是教师 2772 的 goal 策略在 `hold` 对手下并不总优于普通哨兵，而 BC 学生忠实复制了它。

## 4. 这版的可调项

在 `strategy.py` 顶部附近（生成模板里）：

```python
_WP_SAFE = True
```

- `True`：保守门控，中央卡完全控制时不轻易去远端锚点；满弹满血不去补给。
- `False`：纯模型坐标，不做门控。

下游切换：

- 当前是 2772 哨兵底层；若要 hold 底层，重新导出：

```bash
cd /home/delphine/rm/RMUC-OfflineRL-main
/home/delphine/miniconda3/envs/dl_env/bin/python -m rm_rl.waypoint.export_arena_strategy \
  --ckpt rm_runs/waypoint_legal_cls/best.pt \
  --hold /home/delphine/rm/arena-runtime/squashfs-root/resources/runtime/app/examples/claude_opus55_xhigh_2027_hold/strategy.py \
  --out /home/delphine/.config/Arena-1/workspaces/22/strategy.py
```

## 5. 下一步

1. 先在新 Arena 窗口跑 30 s + 420 s × 5 换边，确认 `policy_errors=0`、延迟、控制度；
2. 如果 seed 3000 类局面仍掉控制度，把 `_WP_SAFE` 门控加强，或只在“中央卡丢失/低血低弹”时启用模型；
3. 第二轮训练用 DAgger/AWR/PPO，把“离开中央卡”的代价写进奖励，而不是继续纯 BC；
4. 真实无线电遥测接入后，用 `radar27_waypoint` 节点替换当前 `strategy.py` 内嵌推理。
