# 用机载观测练习相对动作

这是五项开发实验，机器人为 G1 和两只灵心 O6。每次都用头部左目 RGB 重新感知。开发指令与场景来自 LocoMan 的五题 `scene_10`。后续的 [36 题评测](rua.md) 会把这五个场景单独标出。

## 留下什么经验

1. 预热 0.4 秒，统一侧倾 3.70 秒，用同一相机取三张图。独立的 G1 运动学模型从身体编码器、陀螺仪积分和支撑脚估计姿态及相机运动。初始水平位置为零，朝向以起步时为准。用前后图像做立体匹配，在机器人局部坐标中恢复可见表面。
2. Qwen3-VL-8B-Instruct 用一套共同的指令模板写动作、执行侧、接触部位和目标，再给出图像框。缺失框允许一次统一的补看。使用手写的合盖、推、拉、抓放、拨动、踢六种原语，将视觉特征转换为动作。明确要求拿起、持握时，禁止将抓放改成扫动。
3. 先执行初始参数，再用拉丁超立方抽样和交叉熵搜索调整幅度、下探、握紧、步幅等归一化残差。相同前置动作可以复用候选。动作效果由机载画面变化、几何、手指响应和本体跟踪等规则估计。视觉和关节代理可能误判，练习期间不读取官方得分。
4. 在附近两个练习站位验证候选。原站位、两边平均和最差表现共同决定选择，对可靠的初始动作保留一定优势。另给不稳定的技能有限探索预算。最终推车、拉抽屉后拨入、抓放采用练过的参数，合盖和踢球保留初始参数。
5. [冻结技能库](../examples/onboard/frozen.json) 只保存动作顺序、匹配用的大小和宽高比、范围在 −1 至 1 的残差。每次重新感知接触位置。编译器生成骨盆、左右腕、左右踝和躯干朝向的参考，冻结 Sparse5 输出 29 个身体关节目标。手指由单独的 O6 伺服器执行。在原场景 Euler 积分下，手部驱动用电机惯量、阻尼和编码器做一步速度预测，保留力矩限制。

这是一种有人工动作原语和显式评价规则的技能搜索。练习改变了动作参数和选择，未更新 8B 或跟踪器网络。仿真器负责重置、积分、机载渲染和完整状态归档。控制器读取与机器人对应的传感器数据，评分器在封存后读取环境真值。没有使用旧版手工标定的逐题动作库、接触提示或外部相机控制。

## 练习与迁移

共练习 359 次，包含 5 次初始动作、三轮各 72 次搜索、45 个候选各在两种轻微变化下复验、推车的 16 个候选各在三个站位执行。每个验收条件共享感知输入，用初始参数、第一轮技能库、最终冻结技能库各执行一次。

| 条件 | 初次 | 首轮 | 最终 |
| --- | ---: | ---: | ---: |
| 开发站位 | 3/5 | 4/5 | 5/5 |
| 改变机器人站位 | 11/20 | 13/20 | 15/20 |
| 单独移动操作对象 | 11/20 | 15/20 | 15/20 |
| 单独移动接收目标 | 7/16 | 11/16 | 10/16 |

- 机器人左右各 4 cm 并同向偏航 5°，前后各 8 cm。练习时的偏移仅为左右 1.5 cm 和 1.5°。
- 操作对象在水平面四个方向各移动 4 cm。单独移目标时，盒子和抽屉移动 4 cm，球门和车库移动 10 cm。合盖无单独接收目标。
- 移动圆柱后最终版本通过 1/4，移动抽屉目标后通过 1/4。增加练习在这些条件下没有一致收益。几厘米的位置变化、理想传感器和重复使用的物体无法证明跨物体或真机泛化。
- 75 场站位对照、108 场物体位移对照均独立复算。仅保留本体数据、机载图像和已记录的视觉模型输出，两个对照的 103,500 与 153,600 个控制周期均可逐位重建。三轮练习选择也可仅由传感器数据重建。另存的五条电机诊断不计入练习或验收。
- 物体位移实验最初在封存时引用了错误的完成检查函数，修复了封存入口，保留原协议和代码副本。控制、布局和判据未改。

## 从零练习

使用 [RUA 环境准备](rua.md#准备环境) 中的 3.2.0 环境、G1/O6 权重和本地 8B 服务。在新的输出目录运行，脚本不会覆盖已经封存的试验。若只需全量评测，可直接用仓库中的冻结相对技能库。

```bash
export VLM_PORT=18700
RUN=results/onboard
mkdir -p "$RUN"
cp examples/onboard/protocol.txt "$RUN/"
capture_views() {
    local pose="$1" out="$2"
    python -m s2b.locoman.observe --output "$out/input" --pose "$pose" &&
    python -m s2b.onboard.intent --input "$out/input" --out "$out/vision" &&
    python -m s2b.onboard.vision --input "$out/input" --plans "$out/vision"
}
capture_views home "$RUN/train"
python -m s2b.locoman.explore --root "$RUN/train" --round 0
for n in 1 2; do
    python -m s2b.locoman.explore --root "$RUN/train" --round "$n" --n 12
    python -m s2b.onboard.learn --root "$RUN/train" --round "$n"
done
python -m s2b.locoman.explore --root "$RUN/train" --round 3 --n 24 --tasks pick drawer
python -m s2b.onboard.learn --root "$RUN/train" --round 3
for p in near_l near_r; do capture_views "$p" "$RUN/$p"; done
python -m s2b.locoman.consolidate --root "$RUN" --round 3
python -m s2b.locoman.refine --root "$RUN" --budget 2 --n 16
python -m s2b.locoman.freeze --root "$RUN"
python -m scripts.check_onboard --root "$RUN" --mode practice
for p in left right back front; do capture_views "$p" "$RUN/$p"; done
python -m s2b.locoman.evaluate --root "$RUN" --seal
python -m s2b.locoman.grade --root "$RUN"
python -m scripts.check_onboard --root "$RUN" --mode commands
for stage in register capture infer control seal; do
    python -m s2b.locoman.relocate --root "$RUN" --stage "$stage"
done
python -m s2b.locoman.grade_objects --root "$RUN"
python -m scripts.check_onboard --root "$RUN/objects" --mode commands
for base in "$RUN" "$RUN/objects"; do
    python -m scripts.render_onboard --root "$base" --kind practice
    python -m scripts.render_onboard --root "$base" --kind formal
done
```

主目录的历史验片清单还包含另一次电机排查的 `results/rgb/first`。这些诊断片与控制和评分无关。若有该目录，可另用 `--kind diagnostic` 导出。每个实验的 `evaluation/matrix.csv` 是逐场验收明细，`proof/commands.json` 记录指令重放。运行 `python -m scripts.review onboard` 前，分别对主目录和 `objects` 运行 `python -m scripts.verify_videos --root 路径` 生成清单。
