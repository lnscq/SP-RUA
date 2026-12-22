# 复用冻结经验与核查来源

## 示范的边界

[LocoMan 发布的 RUA 规则](https://github.com/LocoManBench/LocoMan/blob/6eb3f666992978ed4158fe49e01f87dd30ae298c/README.zh-CN.md#rua-评测规则)允许 Agent 读人类示范并复用技能。评测期间不得人工干预、逐任务调试成套提示，或从评测集、仿真器和评分器提取物体位置、碰撞箱等真值。此处使用同指令示范，应归类为有示范的已知指令评测。给机器人更换位置不能检验新指令泛化。

| 数据 | 来源与变换 | 如何使用 |
|---|---|---|
| 216 条官方示范 | [原始读取](../s2b/rua/demonstrations.py)只保留时间、根位姿和 43 个机器人关节，另取左目首帧 | [重定向](../s2b/rua/retarget.py)去掉起始平移和偏航，映射到 G1 与两只 O6。V1、V2 均保留原检索库 |
| 每条五轮修正 | [跟踪误差更新](../s2b/experience/learn.py)按原示范参考比较传感器估计，保留初始与五次修正中质量最高者 | [重放](../s2b/experience/imitate.py)取得执行时的机载图像，再打包为带视觉锚点的分段候选 |
| 额外起点 | [固定划分](../s2b/experience/resets.py)另外抽取每题 6 条训练记录，只使用初始机器人位姿和场景，开发与保留各 108 条 | 经验筛选只用训练、开发起点，保留起点仅做冻结后检验 |
| 接触经验 | [条件与处理](../experience/lessons.json)、[参数](../experience/options.json)、[训练统计](../experience/evidence.json) | [决策和执行入口](../s2b/experience/policy.py)按语义与可测几何分支，记录已选择的经验、拍照时刻和反馈修正 |
| 错误处理 | [判空撤回](../s2b/experience/recover.py)与[双掌高差补偿](../s2b/experience/enclose.py) | 直接读取手指与身体编码器并检查接触代理，评测中不重置、不更新库 |

## 评测入口

模型和参数在正式尝试之前冻结。评测调用 [上游同步循环](https://github.com/LocoManBench/LocoMan/blob/6eb3f666992978ed4158fe49e01f87dd30ae298c/eval/sync_eval_mujoco/loop.py) 实时判停，最后调用 [上游汇总](https://github.com/LocoManBench/LocoMan/blob/6eb3f666992978ed4158fe49e01f87dd30ae298c/eval/sync_eval_mujoco/metrics.py) 生成原始文件。每场只有一次尝试。进程出错保留原记录，禁止复用中断轨迹或挑成功场次。脚本拒绝在已有尝试的目录再次启动控制。默认路径为 `results/rua_live/pass1`。

| 环节 | 本轮配置 |
|---|---|
| [上游校验](../experience/upstream.json) | 固定上游提交 `6eb3f66`，校验 19 个数据、判据模块和 10 个同步执行相关模块 |
| [重置](../s2b/rua/backend.py) | 使用原始 36×20 个场景和数据集的机器人水平位置与偏航。使用适配 O6 的本体关节、根高度和站姿 |
| [本体接口](../scripts/experience_live.py) | 机载左目按需取图，跟踪器给出 29 路身体与 12 路手指参考。上游 Chunk 每次传一个 64 维有界向量。接口核对向量后用对应的原精度关节指令驱动机器人。该向量不经过 SONIC 解码，双手实际使用各自六路连续控制 |
| 预热和时间 | 上游 warmup 检查跌倒和双脚支撑。预热 0.4 秒，控制 50 Hz，物理 2 kHz。首次侧倾的 185 个控制周期占用任务时限。推理暂停仿真，上游检查推理期间积分状态不变 |
| 判停 | 由上游 run_loop 调用原任务判据，每步检查成功、失败、超时、保持要求及跌倒。保持、速度、跌倒高度和持续时间分别沿用 0 秒、0.05 米每秒、0.4 米与 0.5 秒的默认参数。无额外位置容差。每题所有子任务共用原基准值的两倍时限 |
| [正式汇总](../scripts/experience_rua.py) | 全部尝试结束后将每一场的原始结果交给 metrics.build_summary 和 metrics.save_summary。仅记录 Pass@1。成功场次的平均步数按上游输出，固定文本中的 SONIC control step 在本地表示一次 20 毫秒适配控制 |
| [事后核验](../scripts/experience_verify.py) | 以缓存的 8B 回复和机载记录复算指令。核对环境中非机器人动力学，再从存档状态回放原判停逻辑。此时没有新尝试，回放程序不改结果 |

机载观测与仿真使用同一进程内的接口隔离。设备保存完整物理状态供核验、渲染和判停。策略只接收指令、机载图像、相机内外参、关节与手指编码器和 IMU。未建立操作系统级沙箱。仿真用 MuJoCo 左目图像，机器人本体与原版控制器不同，结果只代表本地改装实验，未提交榜单。

## 环境与复跑

在 `SP-RUA` 根目录执行。[第一版环境说明](rua.md#准备环境)列出依赖和上游数据下载方式。需要 Python 3.12、MuJoCo 3.2.0、G1 和 O6 模型、跟踪器、原始场景与预检文件。本次使用 Qwen3-VL-8B-Instruct Q4_K_M、Q8_0 视觉投影和本地 llama.cpp。须在启动前将冻结技能包解压到独立的工作副本。本地技能包包含 `checkpoints/g1_o6_grip.onnx` 与同名 YAML。单独获取源码时需要另行准备这两个文件。

标准工作副本执行以下命令。若已在当前机器使用共享依赖，先于上级目录 `sparese` 加载其 `local_env.sh`，再进入仓库，命令中的 `.local/native320` 和 `.local/agent` 改为 `../.local/native320` 和 `../.local/agent`。

```bash
source ./local_env.sh
export PYTHONPATH="$PWD/.local/native320:$PYTHONPATH"
export LP_NUM_THREADS=1
python -m scripts.experience_upstream
python -m pytest -q tests/test_experience*.py tests/test_rua.py tests/test_onboard.py
```

若已有上游快照，可用 `python -m scripts.experience_upstream --local ../vendor/LocoMan/eval/sync_eval_mujoco`，文件校验规则相同。按 [VLM 启动说明](rua.md#练习冻结与运行)启动本机多模态服务后执行。单卡示例使用端口 18700，实际运行使用 18700 至 18707 的八个端口和 46 个仿真工作进程。

```bash
python -m scripts.experience_rua both --model-dir .local/agent --ports 18700 --workers 6
python -m scripts.experience_rua summary
python -m scripts.experience_rua_report
python -m scripts.experience_verify all --workers 16
```

冻结命令会检查模型和场景，记录源码、权重、示范及任务清单哈希。可将 `both` 拆成 `freeze` 和 `control` 两步。现有实验只运行 `summary` 即可逐条校验原汇总，重启控制会被拒绝。原相对动作库采用 `examples/onboard/frozen.json`。本次额外传入 `--reference-manifest results/rua_v2/pass1/manifest.json`，只核对已有清单的源码和资产哈希，重新执行无需任何旧结果。8B 量化推理受运行时和批处理影响，位级复核仅针对使用原始缓存回复的回放。

## 练习和位置干预

从零重建跟踪轨迹需要按 V1 流程保留 `results/rua/training/raw` 以及第一版示范库。以下命令在没有现成记录的新目录运行。训练数据准备会下载上游文件。已有本地拍摄和候选时可直接核对相应日志。

```bash
python -m s2b.experience.resets
python -m s2b.experience.scan train
python -m s2b.experience.scan dev
python -m s2b.experience.ground --ports 18700
python -m s2b.experience.semantics --ports 18700
python -m s2b.experience.probe
python -m s2b.experience.learn --rounds 5
python -m s2b.experience.imitate
python -m s2b.experience.shifts sample
python -m s2b.experience.shifts vision --ports 18700
python -m s2b.experience.measure
python -m s2b.experience.chain --export
```

除示范跟踪之外，动作搜索是分阶段研究过程。下表列出各候选来源，前面的命令不包含全部搜索。经验卡由 Codex 阅读训练反馈后撰写，无法通过一条命令重新生成同样的文字。直接复用冻结版时无需再执行候选搜索。

| 分支 | 训练来源 | 部署选择文件，均在 `results/rua_v2/training` |
|---|---|---|
| 平面单手 | `portable`、`guided`、`deposit`、`share hand`、`remedy` | `development/shared/hand/summary.json` 与 `retry/summary.json` |
| 低位 | `crouch`、`low_contact`、`low_view` | `development/shared/low_view/summary.json` |
| 双手 | `bilateral`、`convey`、`bearing`、`paired_view`、`brace` | `development/shared/brace/summary.json` |
| 机构和踢击 | `fixtures`、`manipulate`、`outcomes`、`refine`、`dev_hardware`、`priors` | `development/priors/summary.json` |
| 足部 | `footwork`、`share step`、`step_up` | `development/shared/step/summary.json`、`pedal/summary.json`。踏板暗区代理漏检，保留中性候选 |
| 长序列 | `chain` 在 34 个条件下比较三种阶段时序 | `sequence/summary.json` |

[库导出器](../s2b/experience/library.py)读取上述筛选结果和手写经验卡，不接触正式单场数据。[统计导出器](../scripts/experience_evidence.py)负责生成精简练习证据。只有含完整练习日志的研究副本才能重建这些统计。

[示范索引](../experience/demonstrations.csv)记录每条示范的训练编号、来源路径、所保留的迭代轮数和两套轨迹的哈希。`python -m scripts.experience_lineage` 在包含练习记录的研究副本中检查原始通道、示范对应、反馈轮数、冻结参考与实际选中轨迹的一致性。该文件供研究人员查阅，不参与选动作。

冻结后另有 108 个保留训练起点。每个起点用原始布置、只移自由物体、只改机器人站姿三种设置，两版共 648 次执行。相关轨迹与录像只供检查位置变化，评测汇总完全不读取这组数据。

## 回放与完整性检查

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python -m scripts.experience_media encode --workers 2 --cards 0
python -m scripts.experience_render --root results/rua_live --verify --workers 12
python -m scripts.experience_rua_report --final
```

本次安装 `av==17.1.0`，渲染时另设 `SP_RUA_VIDEO_ENCODER=pyav`。也可以使用命令行 FFmpeg 编码。核查时可用 `python -m scripts.experience_media decode --workers 12` 替代第二条命令。这一方式通过 PyAV 检查解码帧数、连续时间戳、分辨率、时长以及录像和源轨迹哈希。第一视角录像由归档状态重新渲染。正式视频同时展示全身与左目，按 12.5 帧每秒抽样至判停帧并定格约一秒。原始运行时左目图片保存在每场 `input` 中。

练习与位置变化的存档可单独回放，使用机载视角。独立的九场适配检查位于 `results/rua_live/training/pilot`。

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python -m scripts.experience_video --root results/rua_v2 --workers 4 --cards 0
python -m scripts.experience_video --root results/rua_v2 --verify --parts training --workers 8
python -m scripts.experience_video --root results/rua_v2 --verify --parts validation --workers 8
```

## 旧工程轮与本次测试的区别

最初提交 `ad3819b` 在写入双手共用位移日志时误查单手索引，94 场中断。`cc28f27` 只修正双手日志，未改变控制。事故记录在 `results/rua_v2/incident`。当时复用原计划及缓存回复恢复的轨迹没有完整原始物理前缀，因此该轮的全部结果均排除。本次用 `dffa1e3` 的独立同步入口从头运行全部 720 个初态，直接由发布方的实时循环判停，不拼接两轮。

早期五项开发实验接触过相关任务各自的 `scene_10`，第一版也跑过同一套基准。本次保留全部官方初态，不剔除历史重合场景。该结果不代表未见任务、未见对象或独立盲测表现。

## 报告和本地归档

执行完成且 720 个视频核验通过后，用下面的命令生成总览与离线材料。总览在每题固定选择第 00 场，同时列出 20 个场景的成败。四页 PDF 含本次实验的具体结论，只接受对应的原始汇总哈希，其他实验可直接使用通用 Markdown 和 CSV 报告。生成 PDF 时本次使用 PyMuPDF 2.2 和 fonttools 4.69.1。两种压缩包均在写出后逐文件核验。

```bash
python -m scripts.experience_overview
python -m scripts.experience_brief
python -m scripts.experience_bundle skills
python -m scripts.experience_bundle review
```

技能包仅供本地研究，包含冻结轨迹和视觉锚点、经验参数、相对参考、训练过程索引、跟踪器 ONNX 和 YAML。完整录像包包含 720 个正式视频及总览、原始结果和审核清单。原始评测状态、训练录像和 8B 文件留在本机，不打入源码包。
