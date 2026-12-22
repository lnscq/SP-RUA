# G1 + O6 的子目标重规划实验

Qwen3-VL-8B 可以在动作执行后根据新图像更换下一步。当前实现对目标位置变化有用，但本轮没有观察到执行中追加模型调用带来额外的整场成功。最明显的限制在于新指令能否被定位、编译和执行，以及模型是否正确识别了上一段动作的实际效果。

这是训练数据上的独立实验。沿用 [V2 的冻结经验库和跟踪器](docs/experience_reproduction.md)，未更新模型权重，未改写原有 36 × 20 场正式测试记录。以下结果均来自仿真，不代表榜单或真机成绩。

## 比较了什么

| 组别 | 开局 | 运动中 |
|---|---|---|
| V2 | 根据指令、头部左目 RGB、标定与本体估计选择技能 | 继续原有手眼修正、手指反馈或示范段执行 |
| 固定反馈 `geometry` | 同一套 V2 候选生成器，再按规则选择可执行的首段 | 两帧定位、重定抓点、指尖几何误差纠正、有限重试。没有执行中的 8B 请求 |
| 重规划 `agent` | 在 V2 候选生成后，让 8B 列出剩余子目标并选择起步方式 | 同样的传感器与补救动作，8B 复核效果并决定下一步。支持退回重扫、给出新指令并定位下一技能 |

固定反馈没有跨技能语义重定位，因此两种新策略的比较衡量的是整套上层决策的增量。三组均保留同指令训练示范的检索能力，8B 输入不含原始示范轨迹。此次没有针对场景、题号或物体名编写接触脚本。

### 实时调用结果

测试条件由 [清单脚本](scripts/subgoal_eval.py) 固定。共 10 项已知指令，各取 3 个训练集内部验证起点。另在其中同一项圆柱入盒的 3 个起点各施加 6 种方向的短时外力。每组 48 个条件，共 144 场。不同扰动复用了起点，不能当作 48 个独立任务。V2 和新策略分别在运行前冻结，结果没有参与本轮策略调参。

| 条件 | V2 | 固定反馈 | 8B 重规划 |
|---|---:|---:|---:|
| 6 项长序列 | 0/18 | 1/18 | 1/18 |
| 4 项无额外外力的取放 | 5/12 | 4/12 | 4/12 |
| 扫描后扰动 | 2/18 | 12/18 | 12/18 |
| 混合总计 | 7/48 | 17/48 | 17/48 |

- 以同条件逐对比较，重规划对 V2 多通过 11 场，少通过 1 场，另 36 场胜负相同。两种新策略逐场胜负完全相同，20 场连全套关节指令也完全相同。只看自然条件，三组都是 5/30。
- 长序列已完成的原子步骤依次为 3/42、8/42、7/42。上游逐场 `normalized_score` 的均值依次为 8.33%、19.44%、16.67%。分母随题目变化，不能用原子步骤的总和替代逐场均值。整场只认原始 `status == "success"`。
- 扰动组中，8B 有 12 场执行了大范围重定抓点并通过。另 6 场未能得到可用的重定抓点提案，额外等候 0.30 秒观察一次后仍抓空。正向、左向和正对角分别通过 3/3，右向 2/3，负对角 1/3，近身方向 0/3。无扰动的 `000922` 原策略通过，两个新策略都将抓点调整约 40 mm 后失败。检测到的偏移也可能来自视觉定位或里程计误差。
- 重规划组 419 次 8B 调用中，原开局语义和定位 191 次，初始拆解 48 次，运动中复核 160 次，重扫后的语义和定位 20 次。复核中有 69 次存在多个动作选项，其余 91 次只剩一种允许动作。单次复核实际等待中位数 3.05 秒，P95 为 4.20 秒。仿真在推理期间暂停，50 Hz 是仿真控制频率。当前程序不能直接作为异步真机控制器使用。

### 固定开局的补充对照

相同初始场景、标定、三个 RGB 帧、相机估计和开局扫描指令已逐一核对。即使温度为 0，独立推理时只有 30/48 组三方的开局原始回答逐字相同，47/48 组的初始 `plan/decision.json` 一致。为分离这个影响，[补充脚本](scripts/subgoal_shared.py) 统一使用实时 Agent 组开局时的回答，将 V2 和固定反馈两组再各执行完整的 48 个条件。新场景必须生成相同的模型请求和输入图像才能使用缓存。没有向这两组提供 Agent 的拆解、后续回答或动作结果。

这 96 个新对照单独统计。统一开局后，V2 通过 **7/48**，固定反馈 **18/48**，Agent 沿用原始 **17/48**。长序列分别为 0/18、2/18、1/18。样本有限，只差一场，不能由此推断固定反馈在一般任务中更强。

两场抽屉任务把差异说明得最清楚。

| 训练场景 | 在分歧前观察到什么 | 固定反馈 | 8B 重规划 |
|---|---|---|---|
| `004483` | 抽屉已在 11.32 秒拉开，13.88 秒指尖仍偏高 | 再次拉取，22.88 秒通过 | 复核开口后直接推罐，17.08 秒通过 |
| `004469`，固定开局 | 13.64 秒前两组动作和检查图像一致。抽屉尚未达到开启条件 | 改变接触点再拉，17.02 秒拉开，22.48 秒通过 | 文字描述称已打开，给出 `uncertain` 却选择推罐，最终 0/2 |

上表的判据时间来自事后记录，控制器无法查询。两组起始条件相同，后续执行可能不同。新策略对罐子的横向居中和推入路径修正也参与了动作，不能把相对 V2 的进步全部归因于模型。

## 一次执行如何展开

1. **建立候选。** 机器人用 185 个控制周期侧倾、回正。第 0、56、129 周期各保存一张 672 × 376 左目 RGB。相机位姿来自机体标定、IMU 与足部里程计。第 3.70 秒左右，V2 先根据指令和首帧提出接触类型与目标区域，再利用多视图、示范与经验生成物理动作候选。
2. **拆分和授权。** [Planner](s2b/subgoal/agent.py) 在可执行的动作集合内生成 `remaining` 列表，每项包括 `skill`、`target`、`effect`。例如开抽屉、取罐、罐在抽屉内。执行器允许用一次推入达成物体入内的语义要求。逻辑子目标、物理动作和上游计分步骤三者不要求一一对应。
3. **分段跟踪。** [Supervisor](s2b/subgoal/supervisor.py) 在可安全截断的阶段限制跟踪器的 9 步前瞻。Sparse5 跟踪骨盆、双腕、双踝和躯干朝向，产生 29 路身体目标，O6 另接收 12 路手指指令。新增动作没有重置机器人、物体、里程计或任务时钟。
4. **复核和补救。** 到接近、试抬、转运后、拉开后、示范交互边界等检查点，8B 看到上次与当前图像、原指令、剩余目标、时间和可用传感器证据。输出 `observation`、`verdict`、`remaining`、`action`。只有执行器提出的动作可以下发。位置改动由[几何模块](s2b/subgoal/motion.py)计算，模型不能直接写关节或三维点位。
5. **切换技能。** 对可拆开的取放和开合子程序，时间和姿态允许时可以选择 `rescan`。机器人撤腕、按接近路径退回、重新侧倾采图。[接续模块](s2b/subgoal/chain.py) 使用 8B 新给的一句 `directive` 做语义解析与定位，检查时间、几何、起始姿态、是否重复相同指令，再接入下一段。重扫不会自动完成目标。最多续接三段。
6. **终止。** `hold` 和 `finish` 只会使控制器守住姿态。成败、持续保持、跌倒和超时都由 [LocoMan 的原同步循环与判据](experience/upstream.json) 实时决定。控制器不读取物体位姿、场景编号、深度图、真值接触、外力方向或评分。设备与策略通过进程内接口隔离，未使用操作系统沙箱。

### 重扫为什么经常接不上

9 场长序列共重扫 10 次。5 次因取放几何或目标容器不满足条件而停止，3 次未得到目标框，1 次没能拟合可操作的滑动机构，仅 1 次接入了后续动作。例如 `004426` 在 22.76 秒完成蜡烛入碗，35.78 秒重新定位并尝试拉左上抽屉，57.80 秒要求将杯子放入抽屉，抓取物和接收区域都未返回定位框，最终只完成 1/3。

有时可见物体仍会漏检。手指阻力来自指令和编码器的差，也会受卡滞影响。10 场在选择 `finish` 时模型给出 `failed`，最终判据却通过。检查点与最终判定的时间和要求不同，这个分歧数不能直接当作视觉错误率。建议优先补足换视角定位、前置条件确认和被遮挡或横卧物体的抓取方式。当前没有完整的关抽屉等独立动作，通用示范段也只能在部分边界继续或暂停。

## 实验边界与留档

- 训练设备在带扰动的场次于 4.10 至 4.42 秒向所有非机器人自由物体施加短时加速度。名义水平位移为左右 8 cm、前后 7.5 cm 或双轴各 5 cm。实际运动受支持面与碰撞影响。该组是受控位置变化实验，不能等同于陌生任务或任意分布外场景。
- 开发阶段发现姿态拼接会改写缓存的扫描命令。已用独立副本修复并添加回归测试。修复前已开始的两组新策略整批排除，13 条完成记录及视频保存在 `results/subgoal/paired_pre_isolation`。修复后按原清单重新冻结，两组各完整执行 48 条。V2 没有调用重扫逻辑。进程或推理服务中断的未计分记录另存，未复用中断状态，也没有重试已计分场次来选择结果。
- 实时和固定开局合计 240 条完整记录。底层动作使用传感器记录与缓存的模型回答重算，逐周期核对身体与手指指令。独立的物理状态存档再送回上游检查器，核对判停时刻、步骤、状态和评分。模型回复未重新采样，也没有用存档中的物体状态控制机器人。
- 本地的 `results/subgoal/paired/REPORT.md` 逐场链接视频和动作时间线，`summary.json`、`trials.csv` 保存机器可读结果。`paired/rescans.jpg` 显示全部重扫的原图和定位框。`shared/REPORT.md` 单列固定开局对照，`films/` 保存三组并排视频。大型文件、示范数据和模型均不纳入 Git。
- 每场的 `plan/decision.json` 是初始候选。查看实际执行时应读 `plan/agent/timeline.json` 的 `executed` 和 `detail`。`tick` 按 50 Hz 表示观测时刻，开局 0 指首帧采集时间，实际拆解在扫描完成后。`changes.json` 用扣除开局扫描的控制周期。`review.mp4` 画面右侧为最近采到的左目图像，左侧全身视角只用于事后回放，末尾显示终局成绩。

## 查看一次真实的重规划

以下内容来自 `paired/long/004426_agent/plan/agent/05_1789/raw.txt`，只重新排版了 JSON。Qwen 选择 `open_access`，执行器将新指令送回意图解析和目标定位，最终连接 `draw` 技能。`remaining` 是模型自己写的待办列表，它在此处略去了抓杯动作，执行器会在重扫时保留先前尚未完成的目标。

```json
{
  "observation": "The candle is in the bowl, and the mug is on the dresser surface, upper right. The upper left drawer is closed.",
  "verdict": "uncertain",
  "remaining": [
    {"skill": "open", "target": "upper left drawer", "effect": "drawer is open"},
    {"skill": "place", "target": "mug", "effect": "mug is in drawer"},
    {"skill": "close", "target": "upper left drawer", "effect": "drawer is closed"}
  ],
  "action": "open_access",
  "directive": "Open the upper left drawer"
}
```

## 在已有工作副本复跑

需要之前的 [V2 数据和冻结资产](docs/experience_reproduction.md#环境与复跑)，包括 `data/rua_v2/split.json`、训练场景、`results/rua_live/pass1/{manifest.json,relative.json,bank/}`、G1 O6 权重和上游快照。下面使用本机的共享依赖目录，从 `sparese` 启动。源码独立部署时需换成当地的依赖与模型目录。默认 MuJoCo 4.0 的旧抱箱记录不能用于验证 3.2.0 上的位级重放。

```bash
source ./local_env.sh
cd SP-RUA
source ./local_env.sh
export PYTHONPATH="$PWD/../.local/native320:$PYTHONPATH" LP_NUM_THREADS=1
python3 -m pytest -q tests/test_subgoal*.py
```

仅检查已有记录时不需要运行模型。可以直接生成统计和重扫图，也可在新的目录进行完整复验。

```bash
python3 -m scripts.subgoal_eval paired --mode v2 geometry agent --freeze-only
python3 -m scripts.subgoal_report paired
python3 -m scripts.subgoal_rescans paired
python3 -m scripts.subgoal_shared summary
```

新实验需启动本机多模态服务。本次使用 llama.cpp b13565、Qwen3-VL-8B-Instruct Q4_K_M、Q8_0 视觉投影、512 个最大图像 token、温度 0 与种子 23。可按 [本地服务说明](docs/rua.md#练习冻结与运行) 配置。以下单卡示例在仓库根目录的独立终端运行，结束后关闭本次服务即可。

```bash
CUDA_VISIBLE_DEVICES=0 VLM_GPU_LAYERS=99 VLM_PORT=18700 VLM_THREADS=3 VLM_BATCH_THREADS=4 \
  LLAMA_SERVER="$PWD/.local/serve-gpu" VLM_MODEL_DIR="$PWD/../.local/agent" bash scripts/serve_local.sh
```

在已加载 3.2.0 的终端执行以下命令。示例使用独立结果名，不覆盖原文件。`subgoal_live` 只接受训练数据的开发或验证编号，`subgoal_eval` 只使用验证划分。也可按 `--shards 8 --shard I --port PORT` 分片，每个服务独占一个端口。

```bash
python3 -m scripts.subgoal_live demo_new --mode agent --ids 4524 --port 18700
python3 -m scripts.subgoal_eval study_new --mode v2 geometry agent --freeze-only
python3 -m scripts.subgoal_eval study_new --mode v2 geometry agent --port 18700
python3 -m scripts.subgoal_audit 'study_new/*/*' --workers 6
python3 -m scripts.subgoal_verify 'study_new/*/*' --workers 6
python3 -m scripts.subgoal_render 'study_new/*/*' 'demo_new/*' --workers 3
python3 -m scripts.subgoal_report study_new
python3 -m scripts.subgoal_rescans study_new
```

固定开局补充对照全程使用缓存，后续无需模型服务。并排比较器按相同仿真时钟对齐同条件的录像。提前结束的列保留最后一帧，并显示真实终止时间。

```bash
python3 -m scripts.subgoal_shared run --source study_new --dest fixed_new --workers 8
python3 -m scripts.subgoal_audit 'fixed_new/*/*' --workers 6
python3 -m scripts.subgoal_verify 'fixed_new/*/*' --workers 6
python3 -m scripts.subgoal_render 'fixed_new/*/*' --workers 3
python3 -m scripts.subgoal_shared summary --source study_new --dest fixed_new
python3 -m scripts.subgoal_compare fixed_new/long/004469_v2 fixed_new/long/004469_geometry \
  study_new/long/004469_agent --start 7.2 --end 25 --out films/comparison_new.mp4
```

在当前工作副本，`python3 -m pytest -q tests` 于默认 MuJoCo 4.0.0 环境通过 76 项。上游评测依赖的 3.2.0 环境通过 73 项，新加的 21 项全部通过。旧版的两个 `test_cold_replay` 和 `test_from_vlm_raw` 未达到已有抱箱存档的严格数值一致性要求。此次 3.2.0 记录独立验证了 533,835 个控制周期，全部与对应的归档指令相同。
