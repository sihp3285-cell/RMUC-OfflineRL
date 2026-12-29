# RMUC-OfflineRL

当前工作区以 RMUC 2027 雷达端连续坐标决策为主。哨兵下层执行坐标，训练、专项验证与 Arena 整场评测分别运行。

## 安装与首次运行

项目包含离线数据分析、模型训练和仿真评测，各任务有独立入口。以下命令都在仓库根目录执行。

只想检查已有回放时，使用 Python 3 标准库即可。本机示例文件未纳入 Git，其他工作区可替换为自己的同格式 JSON。

```bash
python3 skills/replay-audit/scripts/check.py viz/replays/aux_noair_demo.json
```

输出中的 `issues=0` 表示所有机器人的 x、y 数组长度均与声明帧数一致。详细步骤见[回放检查流程](skills/replay-audit/SKILL.md)。

要运行项目回归，按 [requirements.txt](requirements.txt) 使用 Python 3.10 或 3.11。需要 GPU 时，先在虚拟环境中安装与驱动匹配的 PyTorch。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -p 'test_protocol27.py'
```

最后一条命令应显示 `OK`。完整实验还需准备对应数据、运行时和权重，先核对下方入口依赖。接手开发请读[仓库约定](AGENTS.md)和根目录最新的 `HANDOVER_YYYY-MM-DD.md`。

## Arena-1 运行时

当前项目固定使用 [Arena-1 v1.0.0](https://github.com/RM-Arena/Arena-1/releases/tag/v1.0.0)（`0ae3ea18`）。在仓库根目录用项目 Python 环境、Git、Rust 和 Cargo 执行

```bash
python scripts/arena/install_arena_100.py
python -m unittest discover -s tests -p 'test_arena100.py'
python -m unittest discover -s tests -p 'test_tunnel_sentry7.py'
```

三个入口须分进程运行。官方源码及原版引擎位于 `arena_ref/arena-1.0.0/app`，专项版 `arena-specialist7-1.0.0/app` 保留精确地形缓存，折叠版 `arena-tunnel-sentry-1.0.0/app` 在新版 2771 上应用 [2773 差异](configs/arena/2773_delta.json)，并单独设置折叠 2773 的地形边缘导航余量为 0.25 m。两个项目版均沿用官方碰撞物理。各目录都在本地 `arena_ref/` 下，不随 Git 提交。

安装脚本从旧工作区校验并复制四个已下架策略到 `arena_ref/legacy-strategies/`。新机器需要另备这些策略、其他本地策略库和权重。冻结池保留历史路径和摘要。旧赛果、逐帧复算和历史地图沿用当时的引擎与代码，禁止跨版本拼接缓存。整场评测可用 `--mode smoke1` 对每个系统跑完整排期的首局检查兼容性，不能用于胜率排名。

## 当前基线

**8192＋修复**由冻结的 334 维追击网络、366 维恢复网络和规则调度组成。补给确认与回位由规则处理。权重和配置以 [11 月 24 日整场版本清单](rm_runs/sentryweave_paired_arena_20261124/plan.json) 为准。 [输入与通信协议逐项对照](docs/RADAR_8192_REPAIR_INPUT_AUDIT_20261124.md)

## 稳定版与 GitHub 发布

稳定版沿用基线权重，增加首拍调度、链路降级、无进展检测和目标过期处理。本地使用 [稳定版运行入口](rm_rl/radar_stability/runtime.py) 和 [验证报告](rm_runs/radar_stability_20261124/REPORT.md)。GitHub 发布版提供两个独立运行入口、检查点路径示例和回归测试。 [发布版 README](https://github.com/sihp3285-cell/RMUC-OfflineRL/blob/aa12900/README.md)

## 核心入口

| 用途 | 入口 |
|---|---|
| 连续坐标训练与课程续训 | [goal_contract7](rm_rl/goal_contract7/run.py)、[恢复 PPO 续训](scripts/arena/train_recovery_online.py) |
| 近程补给、到站与停止验证 | [原生运动验证](scripts/arena/validate_recovery_motion.py)、[停止验证](scripts/arena/bench_recovery_stop.py)、[闭环与到站配对](scripts/arena/evaluate_service_feedback.py) |
| 2027 遥测编码及有效性回归 | [协议解码](rm_rl/waypoint/protocol27.py)、[协议测试](tests/test_protocol27.py)、[反馈接入验证](scripts/arena/audit_service_feedback.py) |
| 8192＋修复、固定对手与整场对照 | [整场执行入口](rm_rl/recovery_supervisor7/run.py)、[四版本对照](rm_rl/recovery_fullcompare7/run.py)、[SentryWeave 配对整场](rm_runs/sentryweave_paired_arena_20261124/run.py) |
| 8192＋修复的本机耗时和掉线基准 | [基准入口](scripts/arena/benchmark_radar_baseline.py)、[本机实测报告](rm_runs/radar_baseline_benchmark_20261124/REPORT.md) |
| 2026 公开日志离线训练 | [基础离线训练和 OPE](scripts/run_all.sh) |

近程训练和整场评测使用不同入口，训练和评测应各自使用独立运行目录。示范数据、Arena 引擎、检查点及评测记录是各入口的运行依赖。运行流程见 [训练 SOP](docs/TRAINING_SOP.md)，实验背景见 [交接记录](docs/HANDOVER.md)。

## 基础检查

从项目根目录使用同一个 Python 环境。以下命令执行协议和任务回归，以及无需完整比赛的输入接入核验。

涉及不同 Arena 运行时版本的测试模块分别用独立 Python 进程执行。

```bash
python -m unittest discover -s tests -p 'test_protocol27.py'
python -m unittest discover -s tests/goal_contract7
python -m unittest discover -s tests/recovery_supervisor7
PYTHONPATH=. python rm_runs/sentryweave_paired_arena_20261124/run.py --smoke
```

## 历史文件与复现

2026-11-24 清理归档存放在 [workspace_cleanup_20261124](rm_runs/workspace_cleanup_20261124/receipt.json)。旧 README 在该目录的 [README.before.md](rm_runs/workspace_cleanup_20261124/README.before.md)。当前主线输入、权重与 Arena 评测已冻结的路径仍可核对。早期实验需要源码时，从项目根目录恢复对应文件，或在独立副本中恢复整份归档。

```bash
tar --keep-old-files -xzf rm_runs/workspace_cleanup_20261124/legacy-source.tar.gz
```

项目派生自 [Harkerbest/RMUC-OfflineRL](https://github.com/Harkerbest/RMUC-OfflineRL)（MIT）。RoboMaster 赛事数据版权归大疆创新／RoboMaster 组委会。详见 [许可证](LICENSE) 和 [第三方说明](THIRD_PARTY_NOTICES.md)。
