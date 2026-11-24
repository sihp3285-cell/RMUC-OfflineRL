# RMUC-OfflineRL

RMUC 2027 雷达端连续坐标决策。雷达接收已校验的遥测载荷，输出哨兵目标坐标或空输出。哨兵端负责导航和执行。

## 当前架构

| 版本 | 运行入口 | 架构 |
|---|---|---|
| 8192＋修复基线 | `BaselineRadarRuntime` | 334 维追击网络、366 维恢复网络，以及补给确认与回位规则 |
| 稳定候选版 | `StableRadarRuntime` | 共用同一套权重和任务规则，加入首拍调度、链路降级、无进展检测与有限脱困 |
| 车端参考接收器 | `SafeCoordinateReceiver` | 检查比赛阶段、车端状态、坐标和签发时刻。默认目标有效期为 1.5 秒 |

```text
已验帧载荷 → 最新帧缓存／协议解码 → 决策调度 → 追击／恢复／回位
          → 路线和坐标检查 → 目标 (x, y) 或空输出
```

| 职责 | 文件 |
|---|---|
| Python 入口和接收器 | [radar_stability/runtime.py](rm_rl/radar_stability/runtime.py) |
| 数据有效性和链路降级 | [handoff.py](rm_rl/radar_resilience/handoff.py)、[radar_resilience/policy.py](rm_rl/radar_resilience/policy.py)、[protocol27.py](rm_rl/waypoint/protocol27.py) |
| 追击、恢复和回位切换 | [recovery_supervisor7/policy.py](rm_rl/recovery_supervisor7/policy.py) |
| 网络定义和检查点读取 | [追击网络](rm_rl/continuous_recovery/model.py)、[恢复网络](rm_rl/goal_contract7/model.py) |
| 首拍、卡滞处理和地图检查 | [schedule.py](rm_rl/radar_stability/schedule.py)、[progress.py](rm_rl/radar_stability/progress.py)、[navigation.py](rm_rl/goal_contract7/navigation.py) |

## 快速开始

需要 Python 3.10+、NumPy 和 PyTorch。运行时使用 CPU。按 [配置示例](configs/radar/core_example.json) 填写自己持有的检查点路径，追击使用 `best.pt`，恢复使用 `step-8192.pt`。GitHub 发布范围为核心源码、示例配置和小型回归测试。检查点、Arena 引擎及地图、赛事实录和整场轨迹由使用者按需提供。历史离线训练入口仍在 [scripts/run_all.sh](scripts/run_all.sh)。

```bash
python -m pip install "numpy>=1.24" "torch>=2.1"
python -m unittest discover -s tests -p 'test_radar_core.py'
python -m unittest discover -s tests -p 'test_protocol27.py'
python -m unittest discover -s tests -p 'test_radar_link_sim.py'
python -m unittest discover -s tests -p 'test_radar_resilience.py'
python -m unittest discover -s tests -p 'test_radar_stability.py'
```

## 接入 radar27

1. 在 `radar27` 的决策节点创建 `StableRadarRuntime(config, team, geometry, field_to_arena, arena_to_field)`。`geometry` 需要提供地图、边界、碰撞盒、终点判定 `valid(point)` 和地形高度 `height(point)`。补给区和前哨按红方规范坐标提供 `red_supply` 和 `red_outpost`。
2. 将每条已验帧数据构造成 `ReceivedFrame(command, payload, source_s, received_s, route)` 交给 `offer()`。接收与决策使用同一场次的单调时间基准，回传保留原始源时间。
3. 每 50 ms 调用 `poll(now)`，由运行时限制决策频率为 1 Hz。有坐标时将其与 `issued_s` 交给下发模块。车端使用本地阶段和可用状态复核，并在目标到期后接回控制权。
4. 先回放核对坐标系、首拍和停发，再连接实车验证接收器。发布代码已覆盖软件级超时和停发测试，实车回传与本地接管需要联调。

## 来源与许可

项目派生自 [Harkerbest/RMUC-OfflineRL](https://github.com/Harkerbest/RMUC-OfflineRL)（MIT）。RoboMaster 赛事数据版权归大疆创新及 RoboMaster 组委会。详见 [许可证](LICENSE) 和 [第三方说明](THIRD_PARTY_NOTICES.md)。
