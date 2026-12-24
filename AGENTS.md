# RMUC-OfflineRL 协作约定

继续旧任务前，先读仓库根目录日期最新的 `HANDOVER_YYYY-MM-DD.md`，再按任务查阅 [README](README.md) 和 [历史交接](docs/HANDOVER.md)。

## 开始修改前

- 从根目录运行 `git status --short`，核对已有修改、删除和未跟踪文件。保留他人的工作，先确认当前路径再引用历史命令。
- 离线数据处理见 `rm_rl/data/`，协议定义见 `rm_rl/waypoint/protocol27.py`，单车实验见 `scripts/station_experiment/`，回放检查见 [SKILL.md](skills/replay-audit/SKILL.md)。
- 区分整场基线、单车导航实验和历史回放。比较结果前核对数据版本、样本范围、配置和指标口径。训练和评测分别使用新目录，保留原始数据与已有结果。

## 验证与交接

激活 README 中的环境，按改动选择命令。不同 Arena 运行时的测试分进程执行。

```bash
python scripts/sop_tools.py precheck --require-gpu   # 一键跑完 git diff --check、CUDA 探针、核心单测与回放校验
python scripts/sop_tools.py sha256 <files...>        # 一键生成权重/配置 SHA256 表
python scripts/sop_tools.py compare <label=path:sys> # 一键生成多系统配对 Markdown 对比表
python scripts/sop_tools.py plot-traj --runs ... --out <png> [--note label=中文解析] # 一键出符合 SOP 第 15 节标准的「左图+右侧中文解析与基本信息卡」轨迹对比图
python scripts/sop_tools.py pool-list                # 查看/登记联盟对手池 (pool-add / new-heldout)
```

需要分项执行时仍可运行单条命令：

```bash
git diff --check
python -m unittest discover -s tests -p 'test_protocol27.py'
python -m unittest discover -s tests/station_experiment
python skills/replay-audit/scripts/check.py viz/replays/aux_noair_demo.json
```

回放命令需要本地样例。记录实际执行的命令、解释器、结果和缺失依赖。测试导入失败时标明尚未执行的部分。

交接时按上海日期新建或更新当天文档，写明提交、工作区差异、证据路径、未验证项和下一步。长期约定留在本文件。

## 验证范围

分别标注离线回放、仿真和实机证据。涉及实机控制、发射机构或安全联锁时，单列适用场景、责任人和现场安全评审状态。缺少证据的项目记为“未验证”，离线结果只支持对应数据和环境下的结论。

## 多 Agent 分工与交接沟通

当 `Antigravity` 与 `gpt6.3astra` 协同开发时，确立 **「Antigravity 担任技术总负责人（Leader）+ 仿真/战术/奖励/验收侧，gpt6.3astra 担任核心算法与工程主开发」** 的协作模式，并由用户负责在双方之间传递接力：

- **技术总负责与仿真战术侧（`Antigravity` / Leader）**：负责整体技术路线规划、模块边界拆解、接口契约与验收标准制定；承担 `gpt6.3astra` 受政策限制无法执行的全部环节——整场交战战术与对抗剥削者（Exploiter）设计、奖励函数（Reward Shaping）调优、Arena 2027（含 `2773` 可过洞仿真分支）GPU 训练与配对压力评测、SOP 中文轨迹诊断与终验归档；并对 `gpt6.3astra` 交付的代码进行集成验收与实战闭环验证。
- **核心算法与工程主开发（`gpt6.3astra`）**：作为通用算法与架构开发主力，聚焦与具体交战/武器逻辑解耦的纯算法与软件工程模块——PyTorch 网络结构（MDN 混合密度头、GRU/Attention 关系编码器）、Recurrent PPO 数值稳定性与优化器（值函数归一化/裁剪、序列 minibatch、自适应熵/KL）、决策仲裁器（`rm_rl/decision_arch7/`）通用抽象与解耦、几何通道投影、协议编解码、代码重构、性能剖析与 Mock 单元测试。鼓励在留言板中主动评审 Leader 的技术方案并提出更优算法建议。
- **双向同步与交接沟通方式**：双方通过根目录当天 `HANDOVER_YYYY-MM-DD.md` 末尾的「多 Agent 协作留言板」进行高频技术交流。Leader 发起任务或方案同步时需明确：**项目最新态势、目标文件范围、输入输出张量/接口契约、交付内容与 Mock 单测验收标准**；`gpt6.3astra` 接手后在同一节按时间顺序追加**对当前架构的理解同步/算法评审意见、改动清单、实测命令与结果、对接注意事项**，不覆写已有留言。
