# 第一版 G1 和 O6 的 LocoMan-Base 评测

> 这是旧版运行记录。近期经验库和上游实时评测入口见[第二版复现与核验](experience_reproduction.md)。

[上游 RUA 规则](https://github.com/LocoManBench/LocoMan/blob/6eb3f666992978ed4158fe49e01f87dd30ae298c/README.zh-CN.md#rua-评测规则)将每个初始场景作为统计单位。本实验覆盖六类各六题，每题 `scene_00` 至 `scene_19`，共 720 场。每个初始场景只试一次，得到 Pass@1。没有采集 Pass@5 或 Pass@10。MuJoCo 用发布场景的 2 kHz 和积分选项，策略时钟 50 Hz，预热 20 个控制周期。正式时限使用 `load_task_timeouts` 返回值，已乘二。首次侧倾 185 个周期计入时限。VLM 推理、离线评分和渲染不占仿真时间。

本地用 G1、灵心 O6、独立 Sparse5、相应站姿和伺服器替换标准 SONIC 部署。机器人自碰撞设置、手部几何和动作空间与标准部署有差异。验收调用发布的任务判据与评测循环。这是本地改装机器人实验，未提交官方榜单。

## 训练和评测如何隔离

- 在[五项练习](onboard.md)中得到相对技能库。库里没有物体绝对位姿。该实验开发用过五个 `scene_10`，全量结果中保留这五个场景，另报其余 715 场、同五题其余 95 场和另外 31 题的 620 场。
- 官方示范允许用于学习。每题按轨迹长度分位选六条，共 216 条。读取人类示范的时间、机器人根运动、43 个关节和头部左目视频。丢弃物体状态列。去除起步平移和偏航，用独立运动学模型提取六处参考，把 Dex3-1 手形映射为 O6 驱动。
- 在示范各自的训练快照中执行 216 次初始重定向。216 条示范有 68 种训练场景 XML 哈希，均与 720 个评测 XML 哈希不同。这个检查不排除相似的物体布局。35 种不同指令各探索三组步速、伸手量、侧向、握力和高度扰动，合计 105 次。再以每段的当前最佳候选做一次腕部迭代学习，共 216 次。依据本体估计的手腕和踝部误差、骨盆误差、平衡、手指响应选择。这里的分数不判断任务成功。
- 试验记录显示，与同一条修正前目标对齐时，完整的 216 条修正尝试中有 201 条减小了腕部误差。选入冻结库的是 99 条修正、22 条参数扰动、95 条初始版本。每条轨迹取双腕位置误差的第 75 百分位，再跨轨迹取中位数，同目标比较为 9.22 cm → 6.36 cm。若各自与下发给跟踪器的不同参考比较，初始为 9.24 cm，最终为 8.75 cm。二者计量对象不同。反馈依据的是腿式里程计，没有真值对齐。
- 评测时用同一套 Qwen3-VL-8B-Instruct 模板和一张头部左目图拆解意图。几何和动作匹配时检索相对技能，其余指令、不可见目标或解析失败走示范分支。示范按完整指令精确匹配，再按首帧图像描述子和练习指标选择。两道开门题共用指令，未向检索器提供题号。三个中途观测点对第一视角图像做局部匹配，满足一致性条件时调整后续手腕目标，每次最多 2.5 cm。这个分支依赖见过的指令，无法证明开放词汇迁移。
- 控制端只使用指令、头部左目 RGB、相机标定、编码器和 IMU。机器人自身姿态由里程计估计。未读取根节点真值、仿真深度、物体真值、碰撞体或评分反馈来选动作。仿真端必须加载场景并记录 qpos、qvel，用于物理、评分与录像。模块边界和移除环境文件后的回放可审查数据依赖，未做操作系统级权限隔离。
- `s2b.rua.batch` 锁定 720 项排程、模型文件哈希、控制源码、任务判据、数据修订、两个技能库。完成的轨迹不可重试。未封存前不能评分。每场在没有评分反馈的情况下运行到时限。事后按原判停规则截取有效前缀，越过判停的存档状态不计分。
- `s2b.rua.reference` 校验并载入上游 `run_loop` 源码，回放器逐帧加载真实存档状态。为了使用上游调度器，在 SONIC 调用位置放置无动作效果的接口，回放不执行新推理或新积分。另用独立循环从头复算成败、判停、进度和步骤时刻。单项成功依原判据，要求保持的任务必须到时限仍成立。部分进度单列。
- `scripts.check_rua` 只复制左目图、标定、关节与陀螺仪、冻结计划输入和缓存的模型回复。复算相机、VLM 请求、图像定位、检索、视觉修正、Sparse5 和手指命令。它不重新采样 8B，不宣称不同运行时的模型回复逐字一致。

## 准备环境

从仓库根目录执行。需要 Linux、Python 3.12、OSMesa 或 EGL、FFmpeg 及 Noto Sans CJK。已有本地训练产物 `checkpoints/g1_o6_grip.{onnx,yaml}` 才能部署该策略。若没有，请参考[训练和导出](training.md)。重新训练的策略不会自动复现本次得分。

```bash
source ./local_env.sh
python -m pip install --target .local/pkgs -r requirements.txt
python -m pip install --target .local/native320 --no-deps mujoco==3.2.0
export PYTHONPATH="$PWD/.local/native320:$PYTHONPATH"
export LP_NUM_THREADS=1
python scripts/prepare.py g1 locoman
python -m scripts.prepare_rua
python -m s2b.rua.reference
python -m s2b.rua.demonstrations --root data/rua/human
python -m scripts.prepare_practice --root data/rua/human
python -m scripts.demo_views --root data/rua/demo_views
python -m s2b.rua.backend --out results/rua/preflight_final.json --workers 12
python -m pytest -q tests/test_onboard.py tests/test_rua.py
```

首次下载包括全量 XML、相机、场景资产和筛选出的训练示范。上游数据修订为 `377fa5782ca769faf53ee9c7a753e225395c9df7`。预检只测试仿真场景和判据构造，不尝试任务。所有自建实验目录都可放在工作区内。

## 练习、冻结与运行

```bash
python -m s2b.rua.rehearse --root results/rua/training --workers 18
python scripts/fetch_vlm.py
```

需要带多模态支持的 llama.cpp 服务。此次使用 b13565、Q4_K_M 的 8B 和 Q8_0 的视觉投影、温度 0、seed 23。单卡示例在单独终端执行，`LLAMA_SERVER` 指向已装好的 llama-server。服务绑定到本机。多卡可各开一个进程并选用不同端口。

```bash
CUDA_VISIBLE_DEVICES=0 VLM_GPU_LAYERS=99 VLM_PORT=18700 VLM_THREADS=3 VLM_BATCH_THREADS=4 bash scripts/serve_local.sh
```

另一个终端同样加载上述 3.2.0 环境。直接复用已发布的相对技能库，或把 `--relative` 改成自行练习生成的文件。四卡示例可把端口改为 `--ports 18700 18701 18702 18703` 并使用 32 个仿真进程。

```bash
python -m s2b.rua.batch both --model-dir .local/agent --workers 8 --ports 18700 --relative examples/onboard/frozen.json
python -m scripts.check_rehearsal
python -m scripts.check_rua --workers 16
python -m scripts.check_rua_world --workers 12
python -m s2b.rua.score --workers 16
python -m scripts.rua_matrix
```

`results/rua/pass1/status.json` 是控制进度。若进程被外部中断，用同样参数把 `both` 换成 `control`。已完成的轨迹只做校验，存在未完成目录时停止并保留证据。请先查明中断原因，切勿挑选动作或删除失败场景。控制完成出现 `sealed.json` 后可关闭本次推理服务。评分和核验完全独立于 VLM。

## 回放

```bash
GPU_COUNT=1 WORKERS_PER_GPU=2 bash scripts/rua_egl.sh all
python -m scripts.render_rua --verify --workers 12
python -m scripts.rua_overview
python -m scripts.review rua
python -m scripts.package_rua --zip releases/LocoMan-Base-G1-O6.zip
```

也可用 `python -m scripts.render_rua --workers 4` 做软件渲染。视频均取自实际执行的归档。练习为第一视角，正式视频为全身与左目双视角。全身相机只用于事后回放。正式视频含判停帧和约一秒的末帧停留。

输出位于 `results/rua/` 下。浏览 `index.html` 时请保留同目录的 `videos/` 和 `pass1/`。逐场明细在 `pass1/summary.csv`，每题汇总在 `pass1/tasks.csv`，中文报告在 `pass1/report.md`。控制复核见 `pass1/audit.json`，练习重建见 `training_audit.json`。`pass1/world_check.json` 保存非机器人动力学参数、关节、碰撞几何与初始变换的独立核对。总览视频固定选每题的第 00 场，右侧统计全部 20 场。原始示范、模型、图像、视频、每场环境状态和控制归档仅保存在本地。
