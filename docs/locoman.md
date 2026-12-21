# LocoMan 五项复测

## 冻结模型与输入

同一 G1 和 O6 模型、同一组 scene_10、同一份后训练 1000 步权重。每题只有一个开发场景。相机、提示、接触参数和动作库都经过开发调试。表中的通过项数不能外推到未见场景。

| 任务 | LocoMan ID | 直接数值 DSL | 只给动作库 | 动作库加人工接触提示 | 原积分设置重跑带提示的计划 |
| --- | --- | --- | --- | --- | --- |
| 合上笔记本 | Upper-Body-Manipulation/task2 | 阶段名重复 | 失败 | 8.00 s | 通过 |
| 踢球入门 | Lower-Body-Control/task3 | 超时 | 通过 | 13.32 s | 通过 |
| 推车入库 | Whole-Body-Coordination/task6 | 通过 | 通过 | 11.02 s 达标，保持至 32 s | 通过 |
| 拉开上层抽屉并放入罐子 | Long-Horizon-Execution/task6 | 输出截断 | 失败 | 6.36 s 拉开，10.78 s 入屉 | 通过 |
| 抓起圆柱放盒 | Upper-Body-Manipulation/task4 | 输出截断 | 失败 | 10.70 s 举起，15.68 s 入盒，保持至 26 s | 失败 |
| 完成数 | | 1/5 | 2/5 | 5/5 | 4/5 |

直接数值 DSL 已有每项的动作建议和参数范围。三个无效计划未进入物理仿真。数值 DSL 的推车动作虽然达到评分条件，双掌最小间距仅约 2.2 cm。机器人自碰撞关闭，需另行验证这种动作是否可在实体上使用。

带接触提示的计划由 Qwen 选择和排序。计划依赖人工标定的目标位姿、手型及动作时长。提示在查看场景、标定动作和失败轨迹后按任务编写，原文在 [contact.json](../prompts/locoman/contact.json)。这不是只给自然语言指令的测试。抽屉任务的罐子由手指扫入，延长仿真 3 s 后确认触底。圆柱用右手实际抓起，峰值抬升 22.27 cm。推车按原评分器检查车体中心。进球按球心过线评分，延长仿真确认整个球过线。

## 离线复跑

从仓库根目录执行。所需的训练后模型可由本地实验目录导入或根据[训练文档](training.md)重新训练。复跑已保存的模型输出无需加载 Qwen。

```bash
source local_env.sh
python3 scripts/prepare.py g1 locoman
python3 -m s2b.locoman.scene
python3 -m s2b.locoman.examples
python3 -m s2b.locoman.audit results/locoman/examples
python3 -m s2b.locoman.continue_sim --folder results/locoman/examples
python3 scripts/render_locoman.py --group examples --follow --join results/locoman/examples.mp4
```

首步检查原场景中 36 个环境刚体、527 个碰撞体和 15 个环境关节。原物体的摩擦、质量、铰链和重力补偿沿用场景配置，非机器人电机控制信号始终为零。保留机器人初始平面坐标与朝向，换用自己的站姿。0.4 s 预热后开始计分，原评分器每 20 ms 检查一次。仿真器和低层控制器均不读取成功轨迹。视频使用记录的全场景状态。额外观察区间单独标注，不影响计分。

如果只想验证单个任务，可使用 `--tasks pick`。复跑时为 `examples` 传入新的 `--out` 以保留旧数据。每项保存 plan.json、command.npz、compile.json、rollout.npz 和 result.json。重编译和物理复算将比较全部状态、控制和接触记录，原实验最大绝对差为 0。

## 分开验证评分和物理积分

```bash
python3 -m pip install --target .local/native320 --no-deps mujoco==3.2.0
PYTHONPATH="$PWD/.local/native320:$PYTHONPATH" python3 -m s2b.locoman.audit results/locoman/examples --mode rescore
PYTHONPATH="$PWD/.local/native320:$PYTHONPATH" python3 -m s2b.locoman.audit results/locoman/examples --mode native --out results/locoman/native_replay
```

前者读取同一条轨迹用 3.2.0 重评分，原实验与 4.0 完全一致，7 个原子目标全部达成。后者用原 MJCF 的 0.5 ms、Euler 和棱锥摩擦锥从头积分，保留替换后的 G1 和 O6。圆柱任务里手指未充分闭合。主实验用 2 ms、implicitfast、椭圆摩擦锥。不能将同一轨迹的重评分当成原积分条件下的成功。

## 让模型生成新计划

先用 `python3 scripts/fetch_vlm.py` 获取 Qwen3-VL-8B-Instruct 的 Q4_K_M 模型和 Q8_0 视觉投影。安装 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的 llama-server，原实验版本为 b13565。默认路径为 `.local/agent/bin/llama-server`，也可通过 `LLAMA_SERVER` 指定。另开终端执行 `bash scripts/serve_local.sh`，只监听本机端口 18653。

```bash
python3 -m s2b.locoman.ground
python3 -m s2b.locoman.live
python3 -m s2b.locoman.library
python3 -m s2b.locoman.library --hints
```

这四条命令依次进行头部相机定位、直接数值规划、动作库编排、动作库加人工提示。已存在的模型回复会被缓存复用，需要重新采样时使用新的输出目录。上层建议可由外部系统写成以任务名为键的 JSON 文本，用 `--contacts path/to/advice.json` 导入。运行过程中无需外部系统提供每个时刻的关节指令。仓库没有绑定任何外部高层模型服务。实验性 `--supervisor` 用同一 8B 单独生成接触建议，尚无完整五题结果。
