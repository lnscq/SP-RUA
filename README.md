# SP-RUA

SP-RUA 是一个面向人形机器人闭环移动操作的仿真框架。视觉语言模型将任务拆分为子目标，动作编译器结合交互经验库生成五点位姿参考，由 Sparse5 跟踪执行。执行过程中，模型根据新观测复查进度并调整后续动作。

系统使用宇树 G1 和两只灵心 LinkerHand O6，也支持 RP1 与 DH116S。仓库包含规划、动作编译、冻结策略推理、MuJoCo 仿真、任务评分、视频生成和跟踪器训练代码。

[训练与在线决策](CONTINUATION.md) · [消融与对比数据](examples/locoman_experiments/README.md) · [历史反馈版评测与运行说明](examples/rua_feedback/README.md) · [720 场结果图](examples/rua_feedback/matrix.png) · [经验库](experience/README.md) · [跟踪器训练](docs/training.md) · [子目标对照实验](SUBGOAL_AGENT.md)

## G1 + O6 的闭环移动操作

新版在线重规划通过 399/720 场，仅开局通过 392/720 场。[逐场记录与统计复核](examples/locoman_experiments/README.md)单独发布，本次数据更新未包含新版控制器源码。

下文介绍历史反馈版（388/720），评测入口为 [`scripts.continuation_rua`](scripts/continuation_rua.py)，控制器为 `feedback`。Qwen3-VL-8B-Instruct 负责开局、检查点复核与重规划。本轮没有调用 Astra，也没有复用上轮的模型回答。

1. **离线准备**。冻结 G1/O6 跟踪器，重定向 216 条官方训练示范。结合重复交互中的跟踪误差、手指反馈和失败案例，整理[共享经验和参数](docs/experience_method.md)。
2. **选择与编译**。8B 从指令和头部左目 RGB 提议接触关系、目标区域和子目标。程序用多帧视差与本体里程计估计局部几何，从共享技能或同指令示范中选取动作，编译成骨盆、双腕、双踝的位姿、躯干朝向和手指时序。
3. **执行与补救**。Sparse5 以 50 Hz 跟踪身体参考，两只 O6 独立控制。到达检查点时，8B 根据新图像和传感器摘要选择可执行的下一步。[执行器](continuation/supervisor.py)从当前站姿接续动作。策略不读取深度图、物体真值、场景编号或判分反馈。

在 LocoMan-Base 的 36 题 × 20 个原始起点上，每个起点执行一次。**本地 Pass@1 为 388/720（53.89%）**，比经验库基线多通过 7 场。长序列整题通过 20/120（16.67%），按上游有序子目标计算的场均得分为 18.89%，部分得分单列。使用本地改装的 G1 与 O6，保留了 5 个早期开发起点，未提交官方榜单。

[上游汇总](examples/rua_feedback/metrics.txt) · [36 题明细](examples/rua_feedback/tasks.csv) · [六类统计](examples/rua_feedback/categories.csv) · [长序列分步统计](examples/rua_feedback/long_horizon.csv) · [运行条件与核验](examples/rua_feedback/README.md)

复跑本轮需要 MuJoCo 3.2.0、模型、官方数据、冻结技能库与验证清单。下文的 MuJoCo 4.0 快速示例用于早期控制与回放。仓库不含完整评测环境和本地存档。

刚克隆仓库时，可直接在根目录运行 `python3 -I tests/test_feedback_summary.py`。这条命令只用 Python 标准库，核对两轮的逐题、分类和长序列统计。完整测试还需准备 O6 电机库、LocoMan 场景及上游评测模块。

## 经验库基线

上一轮的入口为 [`scripts.experience_rua`](scripts/experience_rua.py)。系统在 36 项指令的官方示范和训练环境中学习。Qwen3-VL-8B 根据机载图像和指令描述接触关系，程序按局部几何调用经验或检索同指令示范，Sparse5 与双 O6 执行。跟踪器和视觉语言模型在经验学习阶段都冻结。经验条目来自 Codex 对交互反馈及反例的归纳，程序负责参数比较与轨迹修正。

- [11 条经验](experience/lessons.json)、[共享参数](experience/options.json)、[示范索引](experience/demonstrations.csv)和[练习证据](experience/evidence.json)可直接查看。抓持和跟踪信号只用于练习。
- [RUA 测试](docs/experience_reproduction.md)对 36 题各 20 个原始场景逐一执行一次。调用 LocoMan 发布的实时控制循环、原任务判据和汇总函数。只报告 Pass@1。G1＋灵心 O6、本体站姿及控制器为本地适配，未提交官方榜单。
- [旧版 RUA](docs/rua.md)、[早期机载练习](docs/onboard.md)和[五项开发实验](docs/locoman.md)保留作历史记录，均不计入本次成绩。

基线 Pass@1 为 **381/720（52.92%）**，基础设施错误为 0。旧工程轮因双手日志错误中断，整轮未并入成绩。每个初态使用修正后的同一版本从头执行一次。历史开发实验用过其中五个起点，全部保留。

[上游原始输出](examples/rua_live/metrics.txt) · [逐题统计](examples/rua_live/tasks.csv) · [分类统计](examples/rua_live/categories.csv) · [评测说明](examples/rua_live/README.md)

## 早期开发版控制流程

1. Qwen3-VL-8B-Instruct 从图像和指令生成 DSL。可选的上层规划器只需提供接触建议。
2. 编译器生成骨盆、双腕、双踝的位姿和独立躯干朝向，另发两手的手指目标。
3. 冻结 Sparse5 在 50 Hz 下产生 G1 的 29 个身体关节目标。O6 每只手 6 个主动关节、5 个耦合关节。仿真默认使用 MuJoCo 4.0、500 Hz。
4. 记录状态、接触和动作，调用原 LocoMan 判据评分。回放可以从初始状态重新计算。

## 五项人工标定开发对照

同一组 scene_10，使用本地训练的 O6 后训练第 1000 步权重。每项一个场景，不能据此估计泛化成功率。逐题提示和动作库经过人工调试，标定时使用仿真环境信息。这些结果不计入 RUA 评测。

| 规划条件 | 完成任务数 |
| --- | --- |
| Qwen 直接生成数值 DSL，带任务提示 | 1/5，另有三份计划无法编译 |
| Qwen 选择并排列人工标定动作 | 2/5 |
| 上一行再加入人工接触提示 | 5/5，完成 7 个原子目标 |
| 带提示的同一计划换回原场景积分设置重新仿真 | 4/5，圆柱失败 |

任务为合上笔记本、踢球、推车、打开上层抽屉并将罐子扫入、抓起圆柱放盒。评分用原场景的物体和任务标准，机器人、初始站姿和控制器经过替换。原场景的积分设置为 MuJoCo 3.2.0、2000 Hz、Euler。主实验使用 implicitfast 和椭圆摩擦锥，机器人自碰撞关闭。所有结果来自仿真。

## 代码与输入

- `s2b/` 实现手部装配、轨迹编译、推理、闭环仿真和验收。
- [`s2b/experience/`](s2b/experience/) 提供[经验学习](docs/experience_method.md)、示范检索和[36 项能力分析](docs/experience_catalog.md)所涉及的技能程序。
- [`s2b/subgoal/`](s2b/subgoal/) 和 [`s2b/replan/`](s2b/replan/) 定义高层动作选择与复核协议。[`continuation/`](continuation/) 处理当前支撑姿态、抓持复核、接触纠偏与技能接续。
- `s2b/locoman/` 提供原场景接入、头部相机、动作库、接触建议接口、重放和评分。
- `prompts/locoman/` 保存实际提示，`plans/locoman/` 是场景标定动作，`examples/locoman/` 为五份 Qwen 输出。
- `training/` 在 [PartyMimic](https://github.com/Roboparty/PartyMimic) 上完成预训练、O6 惯量适配、后训练和导出。
- `scripts/` 提供资产下载、基准测试和视频渲染。

仓库发布代码、配置、输入示例和评测摘要。第三方数据、机器人资产、Qwen 和跟踪器权重、实验视频、训练缓存独立存放。G1 的两个本地 ONNX 分别为抱箱用的 `checkpoints/g1_sparse5.onnx` 和 O6 操作用的 `checkpoints/g1_o6_grip.onnx`，部署需同时提供同名 YAML。仓库中的 `continuation/effect.npz` 只用于效果预测器消融，当前 `feedback` 不加载它。

## 运行

建议 Linux x86-64 和 Python 3.12。控制与回放使用 CPU 上的 ONNX Runtime。可视化需要 OSMesa 或 EGL，视频需要 FFmpeg 及 Noto Sans CJK 字体。先在仓库根目录准备环境。

```bash
source local_env.sh
python3 -m pip install --target .local/pkgs -r requirements.txt
python3 scripts/prepare.py rp1
python3 -m s2b run --robot rp1 --out results/demo_rp1
```

### G1 与 O6

机器人和 [LocoMan](https://github.com/LocoManBench/LocoMan) 场景可用 `python3 scripts/prepare.py g1 locoman` 获取。脚本使用固定版本和 SHA-256 校验，按需下载。原实验的 G1 权重未上传。如已有完整本地输入，可用下列命令从本地复制并验证所有输入。将 `INPUT_ROOT` 设为包含 vendor、references、checkpoints 的目录。也可按[训练与导出](docs/training.md)得到新权重。

```bash
python3 scripts/prepare.py rp1 g1 locoman checkpoints --mirror "$INPUT_ROOT"
python3 -m scripts.experience_upstream
python3 -m s2b run --robot g1 --out results/demo_g1
python3 -m s2b.locoman.scene
python3 -m s2b.locoman.examples
python3 -m s2b.locoman.audit results/locoman/examples
python3 scripts/render_locoman.py --group examples --join results/five.mp4
python3 -m pytest -q tests
```

`examples` 仅复用五份模型输出，仍会从头计算关节控制和环境物体运动。需要新的图像规划时请看[视觉模型配置](docs/locoman.md#让模型生成新计划)。可用 `--hints` 读入人工接触提示，或用 `--contacts` 读取外部高层模型给出的建议。实验性 `--supervisor` 由同一个 8B 先写建议，尚未跑完五项。

## 来源

[PartyMimic](https://github.com/Roboparty/PartyMimic)、[mjlab](https://github.com/mujocolab/mjlab)、[Unitree](https://github.com/unitreerobotics/unitree_ros)、[Linker 手部资产](https://github.com/linker-bot/linker-sim-assets)、[Linker 电机](https://github.com/linker-bot/linker-sim-mujoco)、[LocoMan](https://github.com/LocoManBench/LocoMan)、[Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) 和训练数据各自遵循上游许可。手腕安装偏移为仿真假设，未经实机测量。
