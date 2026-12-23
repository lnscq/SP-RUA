# G1 + 灵心 O6 的 LocoMan-Base 闭环复测

[训练与在线控制](../../CONTINUATION.md) · [上游原始汇总](metrics.txt) · [逐题统计](tasks.csv) · [分类统计](categories.csv) · [长序列分步统计](long_horizon.csv) · [720 场结果图](matrix.png)

**Pass@1 为 388/720（53.89%）**。36 项任务各 20 个官方起点，每个起点独立执行一次，基础设施错误为 0。对照[上一轮经验库基线](../rua_live/README.md)，16 场从失败变为成功，9 场从成功变为失败，净增 7 场。单题“把柜顶蜡烛扔进垃圾桶”从 2/20 提升到 12/20，其余 35 题合计净减 3 场。

| 类别 | 经验库基线 | 闭环复测 | 闭环成功率 |
|---|---:|---:|---:|
| 上肢操作 | 102/120 | 111/120 | 92.50% |
| 下肢控制 | 115/120 | 114/120 | 95.00% |
| 长序列执行 | 20/120 | 20/120 | 16.67% |
| 双手协作 | 53/120 | 53/120 | 44.17% |
| 全身协调 | 58/120 | 61/120 | 50.83% |
| 姿态适应 | 33/120 | 29/120 | 24.17% |
| 全部 | 381/720 | 388/720 | 53.89% |

长序列有 20 场全部完成，均为拉开抽屉并放入罐子。另有 8 场完成了三步中的第一步“把蜡烛放进碗里”，其余 92 场没有完成第一步。上游 `ordered_prompt_subtasks_v1` 按顺序计分。每场先除以本题总步数，再对各场等权平均，得到 **(20 + 8/3) / 120 = 18.89%**。合并所有步骤的完成率为 48/280（17.14%），三步题在此口径中权重更高。两种部分得分均不计入 Pass@1。

在仓库根目录运行以下命令，只用 Python 标准库检查两轮 CSV、上游汇总和分步统计之间的一致性。该检查不重新判定物理轨迹。

```bash
python3 -I tests/test_feedback_summary.py
```

## 执行与核验

- [全量入口](../../scripts/continuation_rua.py)使用 `feedback`。从开局到复核和重规划均由 Qwen3-VL-8B-Instruct（Q4_K_M，Q8_0 视觉投影）实时推理。没有复用历史回答。策略只用指令、机载左目 RGB、相机标定、编码器与 IMU。支持冻结的同指令训练示范检索。训练集上的[示范迁移对照](../../scripts/continuation_transfer.py)和[配对报告](../../scripts/continuation_transfer_report.py)独立运行，不参与在线决策或本次计分。
- 调用[上游同步评测循环](https://github.com/LocoManBench/LocoMan/tree/6eb3f666992978ed4158fe49e01f87dd30ae298c/eval/sync_eval_mujoco)、任务判据和汇总函数。50 Hz 控制，2 kHz 物理仿真，0.4 秒预热。开局扫描计入时限，模型推理时仿真暂停。汇总中的 SONIC control step 对应本地 20 毫秒控制周期。
- [离线核验](../../scripts/continuation_rua_review.py)使用当场传感器和原模型回复复算指令，另用归档状态回放判分。7,681 次模型请求、1,287,278 个控制周期和 720 段视频已检查。两轮起点的初始状态、标定与开局观测逐场匹配。场景核验覆盖非机器人部分的动力学、碰撞体和初始位姿。
- 机器人、初始站姿与控制器经过本地适配。此前使用过同一基准，5 个早期开发起点仍在统计内。结果仅代表本地仿真复测，未提交官方榜单。多项控制改动同时生效，不能把净增场次单独归因于模型重规划。

## 已有研究副本的复跑步骤

公开源码不含完整实验输入。按[上游资产准备](../../docs/rua.md#准备环境)、[经验学习与基线](../../docs/experience_reproduction.md)和[跟踪器训练](../../docs/training.md)准备数据、模型与依赖。这里列出原研究副本的路径约定，所有命令从仓库根目录运行。

1. 使用 Python 3.12、MuJoCo **3.2.0**、G1/O6 资产、`checkpoints/g1_o6_grip.{onnx,yaml}`、官方场景和训练划分 `data/rua_v2/split.json`。仓库默认的 MuJoCo 4.0 用于早期回放。
2. `results/rua_live/pass1/` 需要有冻结的 `manifest.json`、`bank/`、`relative.json` 和 `schedule.json`。配对报告还依赖上轮的完整记录与 `replay_check.json`。本轮的 `val_feedback/manifest.json` 来自训练数据的验证批次。
3. 原机共用上级目录的 `local_env.sh`、`.local/native320` 和 `.local/agent`，仓库内的 `.local/serve-gpu` 为 llama.cpp 服务程序。先在独立终端运行 [`bash scripts/continuation_servers.sh`](../../scripts/continuation_servers.sh)，使用 8 张卡和本机端口 18930 至 18937。

```bash
source ../local_env.sh
source ./local_env.sh
export PYTHONPATH="$PWD/../.local/native320:$PYTHONPATH" LP_NUM_THREADS=1

# 仅在新的研究副本中生成尚不存在的验证批次
python3 -m scripts.run_continuation val0 --split validation --variant repair --workers 22
python3 -m scripts.run_continuation val_feedback --split validation --variant feedback --base val0 --workers 22

# 先校验冻结输入、模型服务与控制代码，再创建新的 rua720 目录
python3 -m scripts.continuation_rua check
python3 -m scripts.continuation_rua start --workers 32
```

已有 `results/subgoal/continuation/rua720/` 的完整封存记录时，跳过上述验证批次和启动命令。保留同一 Python 环境，使用下列命令检查汇总，生成回放并核对场景。这些步骤无需模型服务。录像需要 EGL、FFmpeg、ffprobe 和 Noto Sans CJK 字体。

```bash
python3 -m scripts.continuation_rua summary
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python3 -m scripts.continuation_rua_review --final --workers 16
python3 -m scripts.continuation_rua_world --workers 12
python3 -m scripts.continuation_rua_report

# 可选的图表、Excel 和长程任务视频
python3 -m pip install --target .local/pkgs XlsxWriter==3.3.6
python3 -m scripts.continuation_rua_grid
python3 -m scripts.continuation_rua_reel
```

## 版本和归档指纹

| 项目 | Git 提交或 SHA-256 |
|---|---|
| 控制器 | [`5362ca8`](https://github.com/lnscq/SP-RUA/commit/5362ca8e4af7da6545564dd99fb750c54172a837) |
| 全量评测入口 | [`e0234a2`](https://github.com/lnscq/SP-RUA/commit/e0234a2d56d7217258e95b774028653aac9d5c0b) |
| LocoMan | `6eb3f666992978ed4158fe49e01f87dd30ae298c` |
| 官方数据 | `377fa5782ca769faf53ee9c7a753e225395c9df7` |
| 初态排程 | `1eeee5b956afe72593538384b82663a8b503308b6b3f07513b696579e65fa70e` |
| 冻结清单 | `95de4e535c832edf2f6b4096f68ec1b4e2ccf38cc4dd15fc947a449f560f12d1` |
| 逐场封存清单 | `a0cf90423699b8afcb93b0cc01b66adbc3b2da864176cb958868342ca4ee23fe` |
| 上游汇总 JSON | `279db57b0fc1feb0ba3ca42ef258e53781848b20c416cfb7fc6e1ad0be694a70` |

![六类任务各场成败及长序列部分得分](matrix.png)
