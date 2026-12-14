# Arena 哨兵选敌模型接入

本文记录早期选敌模型接入。当前连续坐标基线的入口见 [项目首页](../../README.md)。下文的旧构建脚本可按 [归档清单](../../rm_runs/workspace_cleanup_20261124/receipt.json) 恢复。

已生成的交付物是仓库根目录的 `arena_ref/strategy.py`。把该文件放进实际 Arena 工作区作为 `strategy.py` 即可；运行时只需要 Arena 提供的标准库和 `sdk.py`，不需要 PyTorch、NumPy、checkpoint 或额外数据文件。私有 Arena 参考材料继续保持 gitignore，不随工具提交。

当前接入 `infantry_iql_tactical_cone25_aux_noair/best.pt`（step 18000），只替换哨兵的地面选敌。原模板的移动、姿态、补弹、复活、弹道预测、射击门控以及无地面目标时的无人机/建筑处理保持原逻辑。只返回 `controlled_ids` 允许的机器人动作。

## 构建与本地验证

在仓库根目录运行，使用已安装 PyTorch 的解释器：

```bash
/home/delphine/miniconda3/envs/dl_env/bin/python scripts/export_arena_policy.py
python -S scripts/arena/test_runtime.py
/home/delphine/miniconda3/envs/dl_env/bin/python scripts/verify_arena_policy.py
```

导出器保留模板原始代码，在末尾追加运行时和权重；重复导出会替换已生成部分，不重复追加。要修改适配逻辑，应修改 `scripts/arena/runtime.py` 再导出。可以用 `--template` 指定独立的原始 Arena 模板，用 `--out` 指定交付文件。

权重采用 FP16 序列化、压缩与 Base85 内嵌，计算在 Python 浮点数中完成；仅导出共享 trunk 与 target head。LayerNorm、ReLU、Softmax 与当前网络对应，空中类别固定屏蔽。训练均值与标准差随同内嵌。文件中记录原 checkpoint SHA-256、run 名称和训练步数。

`validation.json` 保存固定种子随机抽样的 PyTorch/标准库推理一致性和本机耗时；它不是 Arena 对战结果。标准库测试覆盖红蓝镜像、固定槽位、不可见位置屏蔽、目标失效、无目标、1 Hz 缓存、异常回退、实际 SDK 动作、移动、死亡、无弹及 JSON 限制。

## 观测与执行约定

- 161 维特征顺序固定为训练契约；红蓝按场地中心镜像，枪口方向用弧度转换 sin/cos。
- 只使用合法 observation。敌方位置只取 `enemies`；裁判快照可补血量与存活，不能补不可见敌人的位置。
- 2027 无工程且空中系统不同，工程和空中槽位置为结构性缺席；不能删除槽位或移动其他列。
- 未观测敌人的位置置零、距离置 1、`pos_known=0`。不存在公开信息的其他字段保留训练均值。
- 实际功率、队伍历史先验、不可获取的经济总量和可见敌人的旧地图交火先验使用训练均值；不把 `power_limit` 冒充实际功耗。
- 当前金币取己方 `resources`。累计发弹由相邻存活帧的剩余弹量减少近似累计，购买/重生不当作射击；同帧补弹与射击可能抵消，属于近似特征。进入半局时也没有此前的累计发弹量。
- 每秒推理一次并缓存概率；每个 Arena 帧重新过滤死亡、不可见、无敌、不可攻击、超射程和弹道不可达目标，然后比较候选与“无目标”的概率。
- 模型只决定地面选敌；模板的姿态、补给及目标之外的战术行为不由模型学习。
- 推理异常回退最近敌人规则。`state['rl_target']` 记录 `errors`、`last_error`、`inferences`、`selected_slot`；对战分析应检查回退，不能把持续回退算作模型正常运行。
- 本机耗时不能保证服务器限额，必须先进行 Arena 短局冒烟测试。源文件满足 512 KiB 上限；测试按更保守的 32 KiB state 上限检查。

## 同条件 A/B/C

导出规则对照（模型运行时保留，但不参与选敌）：

```bash
python scripts/export_arena_policy.py --mode baseline --out /tmp/arena_rule_strategy.py
```

导出旧模型对照，同样过滤空中目标，使用同一个适配器：

```bash
python scripts/export_arena_policy.py --run rm_runs/infantry_iql_tactical --out /tmp/arena_v1_strategy.py
```

默认输出为优化模型 C。所有版本在 2027 中使用同一候选合法性过滤与其余模板规则；旧模型 B 与 C 都不选择空中槽。规则 A 仍是模板最近可攻击地面目标逻辑；模型还可能主动选择“无目标”，这是被测试行为的一部分。

在真正包含 `arena.py` 的 Arena 工作区装入对应 `strategy.py` 后：

```bash
python3 -B arena.py status
python3 -B arena.py test --opponent baseline --duration 30 --games 1
python3 -B arena.py results JOB_ID
python3 -B arena.py test --opponent baseline --duration 420 --games 5 --seed 100 --swap-sides
python3 -B arena.py results JOB_ID
python3 -B arena.py replay JOB_ID --game 0
```

同种子、同阵营比较 A/B/C；最后一个命令下载第 0 局回放，完整回放可能很大。完整测试为 10 局，每种子换边。记录胜负、控制度、有效伤害、死亡、策略错误；哨兵分项从回放提取。不能只依赖 30 秒短局判断效果。

当前仓库只有 Arena 参考材料，没有 `arena.py`、参赛凭证或正式主机连接，因此本次未运行服务端对局、未提交参赛版本。实际任务摘要和通用手册的开发时间不同，应以 `status` 为准。若实际主机要求 `showcase.json`，需依据该主机 `SHOWCASE.md` 填写；本地没有该 schema，导出器不会伪造提交资料。

## 在 Arena 客户端开跑

拿到组织者工作区（含 `arena.py`、`agent.json`、`sdk.py`、`arena.json`）后，用 `start_arena.sh` 分阶段推进。它只写 `strategy.py` / `showcase.json`，其余受保护文件一律不碰。

```bash
WS=~/rm/arena_workspace                 # 组织者给的工作区
bash scripts/arena/start_arena.sh install   "$WS"   # 只登记交付文件
bash scripts/arena/start_arena.sh preflight "$WS"   # 约束自检 + arena.py status
bash scripts/arena/start_arena.sh smoke     "$WS"   # 30 s × 1 局
bash scripts/arena/start_arena.sh full      "$WS"   # 420 s × 5 局换边 = 10 局
bash scripts/arena/start_arena.sh submit    "$WS"   # 交当前 strategy.py
```

`preflight` 检查四件事：工作区四个受保护文件齐备、`strategy.py` ≤ 512 KiB、本机 Python 为 3.12（不一致只告警）、在 `python3 -S`（无 site-packages，等价于比赛容器）下能 `import sdk` 并拿到可调用的 `act()`。所有 `arena.py` 输出同时落到 `$WS/practice/logs/`。

跑完 `test` 后手动查结果（JOB_ID 由 `test` 输出给出）：

```bash
cd "$WS" && python3 -B arena.py results <JOB_ID>
cd "$WS" && python3 -B arena.py replay  <JOB_ID> --game 0    # 落到 practice/，420 s 约 300 MB
```

判读顺序：先看 `policy_errors`（非 0 说明走了异常回退，此时 `diagnostics` 带 traceback 与最近的 `print`）；再看胜负与控制度；最后才看哨兵分项。**连续回退的对局不能算模型在跑**。
