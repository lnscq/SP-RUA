# SP-RUA

对 [SparseToBody](https://arxiv.org/abs/2612.09664) 的独立仿真实现。使用宇树 G1 和两只灵心 LinkerHand O6，也支持 RP1 与 DH116S。包含规划、动作编译、冻结策略推理、MuJoCo 仿真、任务评分、视频生成和跟踪器训练代码。

[经验库](experience/README.md) · [学习方法](docs/experience_method.md) · [36 项能力分析](docs/experience_catalog.md) · [上游同步评测](docs/experience_reproduction.md) · [跟踪器训练](docs/training.md) · [子目标重规划实验](SUBGOAL_AGENT.md)

## LocoMan-Base 与机载经验

当前入口为 `scripts.experience_rua`。系统在 36 项指令的官方示范和训练环境中学习。Qwen3-VL-8B 根据机载图像和指令描述接触关系，程序按局部几何调用经验或检索同指令示范，Sparse5 与双 O6 执行。跟踪器和视觉语言模型在经验学习阶段都冻结。经验条目来自 Codex 对交互反馈及反例的归纳，程序负责参数比较与轨迹修正。

- [11 条经验](experience/lessons.json)、[共享参数](experience/options.json)、[示范索引](experience/demonstrations.csv)和[练习证据](experience/evidence.json)可直接查看。抓持和跟踪信号只用于练习。
- [RUA 测试](docs/experience_reproduction.md)对 36 题各 20 个原始场景逐一执行一次。调用 LocoMan 发布的实时控制循环、原任务判据和汇总函数。只报告 Pass@1。G1＋灵心 O6、本体站姿及控制器为本地适配，未提交官方榜单。
- [旧版 RUA](docs/rua.md)、[早期机载练习](docs/onboard.md)和[五项开发实验](docs/locoman.md)保留作历史记录，均不计入本次成绩。

本轮本地 Pass@1 为 **381/720（52.92%）**，基础设施错误为 0。旧工程轮因双手日志错误中断，整轮未并入成绩。每个初态使用修正后的同一版本从头执行一次。历史开发实验用过其中五个起点，全部保留。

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
- `s2b/locoman/` 提供原场景接入、头部相机、动作库、接触建议接口、重放和评分。
- `prompts/locoman/` 保存实际提示，`plans/locoman/` 是场景标定动作，`examples/locoman/` 为五份 Qwen 输出。
- `training/` 在 [PartyMimic](https://github.com/Roboparty/PartyMimic) 上完成预训练、O6 惯量适配、后训练和导出。
- `scripts/` 提供资产下载、基准测试和视频渲染。

仓库只发布代码、输入示例和必要配置。第三方数据、机器人资产、模型权重、实验视频、训练缓存独立存放。G1 的两个本地 ONNX 分别为抱箱用的 `checkpoints/g1_sparse5.onnx` 和五任务用的 `checkpoints/g1_o6_grip.onnx`，部署需同时提供同名 YAML。作者的专用后训练权重未用于这些实验。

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
