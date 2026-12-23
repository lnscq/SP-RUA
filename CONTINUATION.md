# G1 + 灵心 O6 的训练、决策与执行

本文对应控制版本 [`5362ca8`](https://github.com/lnscq/SP-RUA/commit/5362ca8e4af7da6545564dd99fb750c54172a837)，实验参数为 `--variant feedback`。旧对照 `repair` 已经有 8B 子目标规划和补救。两边都用 Qwen3-VL-8B-Instruct 和同一个 Sparse5。本轮变化集中在如何把一次观测变成下一段**能够从当前身体状态执行的动作**。

本文中的开发组和留出组均取自训练数据。单独的 [LocoMan-Base 全量复测](examples/rua_feedback/README.md)使用 720 个评测起点，Pass@1 为 53.89%。下文以 `results/` 和 `checkpoints/` 开头的路径指向本地实验档案，GitHub 仓库不含这些文件。

## 一眼看懂数据流

```text
离线
人体动作、合成动作、扰动与负载 → 跟踪训练 → 冻结的 G1/O6 Sparse5
官方训练示范 → 重定向与五轮试跑修正 → 动作参考、图像锚点和检索索引
重复交互 → 评估机载反馈、筛参数、人工归纳反例 → 共享经验和技能代码

每场在线
指令 + 左目 RGB → 8B 提议操作关系和图像框
三帧视差 + 相机标定 + 本体里程计 → 程序估计局部几何并准备候选
指令 + 首帧 + 可用选项 → 8B 列子目标，选一个起始动作
技能 + 实测几何 + 冻结经验 → 编译骨盆、双腕、双踝、躯干朝向和手指时序
本体历史 + 滚动参考 → 50 Hz Sparse5 控制 G1，双手按各自指令控制
  ├─ 每个控制周期更新关节、惯性、手指读数，必要时局部纠偏
  └─ 到检查点再拍图 → 8B 复核与选择 → 从当前支撑姿态接续未来动作
原同步评测器独立决定继续、成功或失败
```

**最容易混淆的是两层指令。** 8B 写的高层 DSL 描述对象、接触关系、期望效果和下一动作。数值层包含每个控制周期的位姿、手型和保持标记，由技能程序或重定向器生成。低层跟踪器只接收数值参考与自身状态。它看不到图像、文字或任务目标。

## 离线阶段更新了什么

|阶段|数据与更新对象|这次推理怎么用|
|---|---|---|
|全身跟踪训练|40 段重定向 LAFAN1 和 480 段合成运动训练基础跟踪。继承第 2464 步的策略、动力学模型和价值网络，加入 O6 等效质量、惯量与简化接触，增加 400 段弯腰、80 段单足动作、0.3 至 2.4 kg 模拟负载和腕踝扰动。优化跟踪、稳定性、脚滑和平滑性。|部署 O6 后训练的第 1000 步导出权重 [g1_o6_grip.onnx](checkpoints/g1_o6_grip.onnx)。执行仿真使用完整 O6。当前没有按 LocoMan 题目再训练跟踪器。|
|示范重定向|36 题各 6 条官方训练示范。保留时间、根位姿、43 个机器人关节角与左目首帧，排除物体状态列。对齐起点和朝向，正向运动学生成五点参考并映射手型。216 条各迭代 5 轮，按里程计测得的跟踪残差修正参考。|冻结修正轨迹和阶段图像锚点。训练参考的加权掌心位置误差中位数从 7.78 cm 降到 2.80 cm。这个数衡量手是否跟得准，不能说明物体是否跟着走。|
|交互经验|历史库有 8502 条练习记录，含扫描、1080 次参考迭代、基线、重复初态和失败。程序比较跨起点的候选参数，考察手指受阻、掌距、腕部误差、目标外观等。Codex 根据开发记录归纳触发条件、动作、复核与退出规则，写成共享代码。|加载固定参数、开关和动作程序。11 条旧经验说明供人审阅。新增反馈逻辑保存在 `continuation/`。当场只改剩余目标、动作参考和短期状态，结束后不自动改模型或改库。|

训练实现见 [训练说明](docs/training.md) 和 [训练入口](training/finetune.sh)。经验来源见 [216 条示范清单](experience/demonstrations.csv)、[经验方法与负例](docs/experience_method.md)、[11 条经验](experience/lessons.json)、[动作参数](experience/options.json)。当前执行入口读取 [冻结库](results/rua_live/pass1/bank) 和 [相对运动参数](results/rua_live/pass1/relative.json)。早期让 8B 自己总结的五组实验都保留待定，未写入策略。

### 哪些学习模块没有进入这版

底层采用 PartyMimic 风格的基于模型的强化学习，动力学模型服务于运动跟踪训练。线上没有用它预测拿瓶、开盖、掉落等机器人与物体的联合状态。

另试过 [动作效果预测器](scripts/continuation_effect.py)。7 个小网络用 6 道任务、30 个起点的 1571 次练习预测握持信号、松手距离与倾角、视觉稳定性。按起点留出时，候选排序的代理分从常数基线 0.428 到 0.575，只给动作特征也达到 0.575。按任务留出时联合模型只有 0.369。这个分数不等于成功率。[预测记录](results/subgoal/continuation/effect/metrics.json) 中的模型只用于 `learned` 消融。当前 `feedback` 不加载这份权重，也没有开启实验性的卡片选路器。

## 在线一场怎么走

1. **先看和量。** 身体侧倾，185 个控制周期共 3.70 秒，计入任务时间。第 0、56、129 帧采集 672 × 376 左目 RGB。用已知相机标定、角速度积分、关节编码器和脚底正向运动学估计相机运动。三帧运动视差用于估计目标大小、平面、朝向与相对位置。手指读数单独采样。没有深度图、外部相机、物体真值位姿、仿真接触标签、场景编号或奖励输入。[传感器接口](scripts/experience_live.py) · [里程计](s2b/onboard/body.py)
2. **建立候选。** Qwen3-VL-8B-Instruct 使用 Q4_K_M 权重和 Q8_0 视觉投影。通常从首帧出发，先给出 `moves` 和框，原规划器尝试相对技能，必要时检索示范。然后再请求接触描述 `contact / target / support / receiver / finish / grip` 和目标框。程序结合英文指令规则、几何与技能覆盖重新选路。它能纠正模型关于单手或双手、放到表面或放入容器的提议。[接触提示](s2b/experience/semantics.py) · [选路与编译](s2b/experience/policy.py)
3. **列子目标。** 程序已经准备好默认动作及部分替代项。8B 看指令、首帧和可用动作，返回最多 10 个 `{skill, target, effect}` 和一个 `action`。前者记录还要做什么，后者决定这次请求选哪个动作。例如高层可以写“获得瓶子、放进桶内”，执行器还须决定手型、如何接近、是否需要先打开容器。子目标列表不能直接驱动关节。[子目标协议](s2b/subgoal/agent.py)
4. **把技能变成时序。** 以接触中心、表面法线和物体尺度建立局部坐标系，叠加经验参数与有限纠偏，生成接近、闭合、试提、转运、释放等阶段。示范分支则取重定向参考、接触分段与视觉锚点。身体参考为骨盆、双腕和双踝的完整位姿，加躯干朝向。第六槽的位置是占位值，所以叫 Sparse5。
5. **每 20 毫秒执行。** 从已规划的参考取相对当前周期 −1 至 +9 的 11 帧，打包成 11 × 6 × 7 = 462 个数。未来帧来自计划，未来传感器读数不可见。结合 10 帧本体历史、朝向和保持标记，CPU ONNX 跟踪器给 G1 输出 29 路关节目标。两只 O6 另走每手 6 路主动驱动。每个周期推进 40 个物理子步。8B 在 GPU 上低频运行。[参考窗口和策略输入](s2b/policy.py)
6. **执行过程中复核。** 接近、试提、开口、落位、技能结束或失败时再取图。一般把上一张和当前左目上下拼接，附剩余时间、上次动作、未完成目标、手指受阻与几何摘要、可行动作。8B 输出观察、判断、剩余目标和下一动作。局部开口检查只给当前帧并请求可见状态与动作。程序还可独立修正腕部和落脚，不需要每次问模型。[单图开口检查](s2b/replan/predicate.py) · [执行监督器](continuation/supervisor.py)
7. **从当前状态接下一段。** 用双踝中点与平均朝向重建支撑坐标系，把新动作映射到现在的站姿。已经输出的动作保持不变，处理足部支撑、手中负载、过渡速度与剩余时长，再拼接后续部分。局部补救入口最多触发 3 次，另检查当前段数、重复动作和平衡。没有可行候选时允许保持或撤回。[接续实现](continuation/bridge.py)
8. **独立验收。** `loaded` 表示闭指指令和编码器读数持续有差异，卡到边缘也会出现。`achieved` 和 `finish` 仅记录模型或控制器判断。任务是否完成由 LocoMan 同步评测器按原时钟、原判停条件决定。仿真完整状态仅在环境、评分和离线回放侧使用。控制接口与环境在同一进程，隔离靠输入字段及回放核对。推理期间同步仿真暂停，仿真秒数不能当作实机耗时。

### 示范在推理时还用吗

8B 无法浏览原始示范视频、轨迹或其他场次的答案。下游仍能读取冻结示范。检索器先按指令文本精确匹配，再按首帧外观距离和示范置信度排序。换种表述可能找不到同一示范。见 [检索函数](s2b/rua/retarget.py)。

以新版开发组为例，108 场的第一版候选中有 78 场用了示范检索，30 场用了相对技能。接触选路完成后的 `plan/decision.json` 分布为 67 场接触程序、20 场相对技能、16 场分段示范和 5 场直接示范。后两类合计 21 场，仅描述此时的默认程序。再之后，子目标规划、局部重扫和执行器还可能改选。

### 和原补救版相比，具体改了什么

|观察到的问题|这轮引入的处理|边界|
|---|---|---|
|走到新站位后，按初始站位编译的第二个动作够不到|在当前双足支撑系重扫、编译、拼接。抽屉可以补拉，扫入前再估边沿和物体位置。|足底打滑会让里程计漂移。未支持的动作仍无法执行。|
|手已经快闭合，实际腕位还偏着|根据腕部跟踪误差修正掌位，进层架时先越过边沿再下降。高瘦物体若顶部有可辨色块，先用两帧一致性反推抓点，入手前向外绕开。|顶部被遮挡、颜色不突出或物体已倒下时，这条线索可能失效。|
|一根手指被边沿卡住，误以为已抓住|手指状态与两帧原位目标相互印证时，可提供一次后退再抓。持物时不随意清空手型或重置站姿。|持续受阻是代理信号，无法单独证明抓牢。|
|双手搬运时手高不同，或推门时初估方向偏了|双腕共同降低搬运高度并尽量保持掌距。对可见面板用三帧重估推行方向。|没有引入接触力真值，夹稳与否仍需要单独复核。|
|手里有物体，容器只露出一部分或有盖|转身重看。利用接收面和近地突出物推测踏板，规划步态并结合踝位改末步。预留翻盖空间，持续检查开口外观、手指与握点投影，条件满足才给出松手选项。|依赖可见表面、亮度变化和已实现的机构类型。没有通用的开盖技能。|

最新改动主要落在 [顶部特征](continuation/landmark.py)、[接收区重观测](continuation/receiver.py)、[踩踏规划](continuation/pedal.py) 和 [投放复核](continuation/delivery.py)。其他改动见 [掌位](continuation/grip.py)、[持物复核](continuation/custody.py)、[双手](continuation/pair.py)、[面板](continuation/panels.py)、[抽屉边缘与纠偏](continuation/contact.py) 与 [抽屉内横置物体](continuation/pocket.py)。这些分支是根据开发失败写出来的条件规则。没有按起点编号查答案，但对指令、外观和特定机构的依赖仍可能导致过拟合。

## 顺着一场记录看分工

开发起点 `002238` 的指令是 “Pick up the bottle from the table, then put it in the trash bin.” 可先看 [六帧机载图与决策](results/subgoal/continuation/dev_feedback/agent_trace/002238.png) 或 [同起点同步视频](results/subgoal/continuation/dev_feedback/compare/002238.mp4)。

[第一轮原始输出](results/subgoal/continuation/dev_feedback/002238/plan/baseline/raw.txt) 提议双手搬运，[第二轮语义](results/subgoal/continuation/dev_feedback/002238/plan/semantic/raw.txt) 还写了 `wide` 和 `onto`。三帧估计瓶宽约 61 mm、高约 243 mm。程序结合指令中的入桶关系与可见盖面，选择了 [covered 程序](results/subgoal/continuation/dev_feedback/002238/plan/decision.json)，实际用右手。开局 8B 给出的[高层计划](results/subgoal/continuation/dev_feedback/002238/plan/agent/00_0000/raw.txt)只有两项。

```json
{
  "remaining": [
    {"skill":"acquire","target":"bottle on table","effect":"bottle is held by hand"},
    {"skill":"place","target":"bottle","effect":"bottle is inside trash bin"}
  ],
  "action":"begin"
}
```

|仿真时间|实际提供的选择或检查|发生了什么|
|---|---|---|
|0 至 3.70 秒|仅 `begin`|扫描完再用首帧请求子目标。日志的开局 tick 记录首帧的 0。8B 没有主动写出踩踏开盖。|
|9.06 至 9.36 秒|`grasp / look`，复看后只剩 `grasp`|8B 先选复看。两版在第 526 个控制周期前输出完全相同。10.52 秒起新版为手指预留外绕空间，11.80 秒按顶部特征修正抓点。|
|16.62 秒|仅 `transfer`|[8B 原话](results/subgoal/continuation/dev_feedback/002238/plan/agent/03_0831/raw.txt)写右手空了，同时给出 `achieved`。程序测到持续受阻，保留转运。旧版同一时间检测到空抓，选择撤回。|
|17.50 秒|`check_receiver / hold`|8B 选择持物转身复看。重扫时模型给出容器框，[踏板框返回 null](results/subgoal/continuation/dev_feedback/002238/plan/agent/rescan_0690/decision_0/receptacle/raw.txt)。|
|27.20 秒|`press_and_check / hold`|几何程序从三帧估到宽约 116 mm 的近地突出物，提出 5 步接近、右脚踩踏的方案。8B 选择执行。[此时收到的图和选项](results/subgoal/continuation/dev_feedback/002238/plan/agent/05_1360/context.json) 已包含步数、用脚和测量结果。|
|31.20 至 31.40 秒|先做局部检查，再提供 `release / hold`|第一次检查盖面尚未打开。随后两次出现开口外观变化，持物信号仍在、握点投影处于开口范围内，[8B 选择松手](results/subgoal/continuation/dev_feedback/002238/plan/agent/06_1570/raw.txt)。|
|31.98 秒|独立判定|[评测器判成](results/subgoal/continuation/dev_feedback/002238/result.json)，旧版 40 秒超时。|

全场有 12 次模型请求，其中 7 次是子目标决策，另有语义和定位。配对时前 7 个请求输入与旧版相同，复用旧回复，分叉后重新推理 5 次。两个“7”分别描述请求用途和复用来源。[请求清单](results/subgoal/continuation/dev_feedback/002238/requests.json) · [模型决策时间线](results/subgoal/continuation/dev_feedback/002238/plan/agent/timeline.json) · [程序调整记录](results/subgoal/continuation/dev_feedback/002238/changes.json)。后者的局部 tick 需加 185 才与全局时间线对齐。

### 两个能区分贡献的对照和一个失败样例

* [推门 001520](results/subgoal/continuation/dev_feedback/compare/001520.mp4) 两版 5 次请求与回答完全一致。唯一子目标决策只能选 `begin`。新版重估面板法线，12.16 秒判成，旧版 34 秒超时。
* [拉开抽屉后把罐子扫入 004459](results/subgoal/continuation/dev_feedback/compare/004459.mp4) 两版复用相同的 7 次回答，均选择补拉、扫入。新版沿途重测边沿并修正扫入位置。前 1002 个控制周期相同，新版 22.30 秒完成。
* [掀盖放皮搋子 004012](results/subgoal/continuation/dev_feedback/004012/review.mp4) 复看后模型仍报告盖子关闭。局部重规划没有得到可执行的开盖和取物动作，最后选择保持，70 秒超时，两个步骤都没过。[决策和被拒原因](results/subgoal/continuation/dev_feedback/004012/plan/agent/timeline.json) 可查。单靠增加 8B 调用无法补齐缺失的物理技能。

## 官方示范里明明有开盖，为什么有时仍会失败

[四路动作对齐录像](results/subgoal/continuation/demo_audit/demonstration_vs_o6.mp4) · [关键帧](results/subgoal/continuation/demo_audit/opened.jpg) · [官方示范 4004 的完整左目](results/subgoal/continuation/demo_audit/source/004004.mp4)

**有示范，也确实执行了。** “找不到可执行的开盖动作”只描述首次尝试失败后的局部重规划。六条训练示范均来自官方，分别为 3972、3993、4004、4006、4014 和 4020。开发和本轮留出各三场全部选中索引 182，对应示范 4004、第 3 轮修正参考。官方示范里左手先握住搋子，右手去托盖，左手再送入。流程需要双手分工和一段持续的支撑。

1. **训练选中的参考跟得准，但接触不可靠。** 该条在原训练起点跑了五轮，保留第 3 轮。加权掌心误差从 8.94 cm 降到 2.98 cm。[训练指标](results/rua_v2/training/tracking/004004/progress.json) 综合了掌位、手腕角、脚位、骨盆和平衡。[第 3 轮录像](results/rua_v2/videos/training/tracking/004004/03.mp4) 显示搋子仍在地上，盖子也没被稳定托起。原始示范手和 O6 的形状、关节映射及指尖接触几何有差异，平均掌心误差也不约束某个瞬间的指尖与盖沿间隙。
2. **动作保留了，检查点漏了。** [分段器](s2b/experience/sequence.py) 用四根长指弯曲指令的平滑均值大于 0.41、持续至少 18 个控制周期标记交互。4004 的右手均值峰值约 0.094，分段器只找到左手闭合。右腕仍跟着参考走。8B 的[开场子目标](results/subgoal/continuation/dev_feedback/004012/plan/agent/00_0000/raw.txt)也只列了拿搋子和放入，没有显式列开盖。
3. **有一次真的掀开了。** 在 [003986](results/subgoal/continuation/val_feedback/003986/result.json)，原判据在 15.02 秒记录第一步完成，约 15.58 秒可见开口，约 16 秒盖已落下。此间程序取图在 11.00 和 17.00 秒，[8B 两次子目标复核](results/subgoal/continuation/val_feedback/003986/plan/agent/timeline.json)分别在 11.00 和 26.96 秒。没有一次看到短暂开口。11.00 秒模型已经报告左手没有抓住搋子，但可选动作只有继续或保持。第二步没过，整场超时。另五场连第一步也未完成。
4. **补救时能描述目标，不能单独重放这次接触。** 在 [004012](results/subgoal/continuation/dev_feedback/004012/plan/agent/timeline.json)，26.96 秒 8B 误以为盖已掀起，27.94 秒又报告盖闭合。重扫后虽提出开盖，局部机构检测返回 `affordance not observed`，抓取区域也不完整，投放需要先确认开口。38.90 秒只剩 `hold`，70 秒超时。当前没有把整段示范中的托盖动作抽成可从任意站姿重新对准、持续支撑并验证开口的独立技能。

**录像如何对齐。** 以官方 1013 帧动作序列为参考，核对原起点的跟踪参考、动作库与两场实际下发的手指指令。去除扫描及准备时差，并在下排 O6 额外等待时暂停上排的动作进度。各格显示各自时钟。左上是原左目视频，其他视图按已保存的状态离线渲染。对下排实际取图的时刻优先使用当时存下的图。连续回放只用于事后说明，不能把整段视频当作 8B 的输入。官方左目视频在冻结评测结束后重新取回核查，六条的首帧与原训练记录逐像素相等，帧数与机器人动作记录一致。

## 冻结后的实际效果

旧版和新版均使用同一组冻结模型、经验库、同步时钟与上游判据。两套数据各覆盖 36 道任务，每题 3 个起点。开发阶段看过失败记录并据此修改程序。留出组的 108 个起点和开发组没有重叠，本轮只在版本固定后运行，历史阶段使用过这些训练起点。两组均不属于正式测试。本地 G1 和 O6 的硬件模型、控制器及图像采样也与原部署存在差异。

|类别|开发旧版|开发新版|本轮留出旧版|本轮留出新版|
|---|---:|---:|---:|---:|
|上肢操作|14/18|18/18|13/18|14/18|
|下肢控制|12/18|15/18|15/18|18/18|
|全身协调|9/18|15/18|9/18|13/18|
|双手协作|9/18|12/18|8/18|9/18|
|姿态适应|5/18|7/18|4/18|6/18|
|长序列执行|2/18|3/18|2/18|2/18|
|整场成功|51/108|70/108|51/108|62/108|
|成功率|47.22%|64.81%|47.22%|57.41%|
|原判据记录的步骤完成数|76/159|98/159|75/159|88/159|

开发组新增 19 场（+17.59 个百分点），留出组新增 11 场（+10.19 个百分点），两组均没有从成功变为失败的场次。留出组长序列没有提升。步骤数只做诊断，不能折算成整场成功。另在两种高瓶任务的六个开发起点，开场扫描后用短时外力给可移动物体施加横向扰动，名义目标为左右各 5 cm，实际位移随接触而异。[正方向](results/subgoal/continuation/tall_left_feedback/paired_report/README.md) 0/6 到 2/6，[负方向](results/subgoal/continuation/tall_right_feedback/paired_report/README.md) 0/6 到 4/6。这些结果只支持有限的位置迁移。

### 8B 实际有多少决定权

|新版批次|总请求|其中子目标决策|只有一个选项|多选|至少一次多选的场次|开局只有 begin|
|---|---:|---:|---:|---:|---:|---:|
|开发|1218|462|238|224|52/108|98/108|
|本轮留出|1150|411|220|191|51/108|100/108|

两组各自 108 对的开局路由和程序名称都一致。配对时只复用从开局起连续、输入图像、提示、结构约束与观测完全一致的请求，分叉后独立推理。新版开发组复用 762 次、现推 456 次，留出组复用 774 次、现推 376 次。多选项可能包含原地保持。即使是单选，8B 也可能修改目标列表。新增成功中分别有 4 场和 3 场全程复用旧回复，提升不能全部归因于 8B 重规划。

四批共 432 场，均保存完整视频、传感器记录、模型请求与动作。离线逐场核对控制命令可重建、评分回放一致，原始日志与视频校验通过。核验不等于重新做 432 次独立试验。

* [开发组配对报告和录像](results/subgoal/continuation/dev_feedback/paired_report/README.md) · [开发组每次模型决策](results/subgoal/continuation/dev_feedback/agent_trace/decisions.csv)
* [本轮留出配对报告和录像](results/subgoal/continuation/val_feedback/paired_report/README.md) · [留出组每次模型决策](results/subgoal/continuation/val_feedback/agent_trace/decisions.csv) · [留出组拿瓶入桶对照](results/subgoal/continuation/val_feedback/compare/002401.mp4)

## 新做的离线实验，能从轨迹补出检查点吗

[六条官方示范的候选片段](results/subgoal/continuation/demo_audit/aperture/official_windows.jpg) · [8B 独立看图的结果及反例](results/subgoal/continuation/demo_audit/aperture/checkpoints.jpg) · [每张图与原始回答](results/subgoal/continuation/demo_audit/aperture/answers.csv)

**这个实验在上述成绩冻结后进行。** 选择时刻的规则基于已经观察到的失败设计，留出录像也已看过，以下都只作诊断。没有新一轮实测成功率。

* [示范选取对照](results/subgoal/continuation/demo_audit/retrieval.csv) 显示六场全选中 4004。只按图像距离，004013 和 004016 分别更接近 4014 和 4020。加上参考跟踪置信度的惩罚后，两场均改选 4004。置信度没有测量盖子是否跟着手走。仅凭这张表无法推断换用另一条参考就会成功。
* [候选时刻提取器](scripts/continuation_gestures.py) 的输入限于示范中的机器人运动。按正向运动学计算掌心，用四个长指的弯曲量筛出张手片段。在 0.48 和 0.96 秒两个时间尺度上分别算相对起点地面和相对骨盆的上升量，取较小者，降低整个人起身导致的误报。要求起点水平伸手距离至少 23 cm、上升至少 10 cm。同手候选的起点相隔至少 1 秒，按升高量排序。参数来自工程设计。候选不读取任务名、物体坐标、评分或视频。
* [216 条轨迹的完整输出](results/subgoal/continuation/demo_audit/proposed/motions.json) 中 146 条有候选，涉及 26 题共 267 个片段。人工对照这一题的六条官方左目视频，五条首选包含托盖，第六条首选为撤手，第二候选才是托盖。这里只检验这六条，不能把其他候选或其他任务当作已确认的接触。
* 示例 4004 的首选从第 419 帧到第 467 帧，对应 8.38 到 9.34 秒。再看 0.40 秒后的图，能看到盖子落回。它后面还有一次托盖，第二候选为 12.74 到 13.70 秒。把第一次托盖映射到含扫描、准备和闭手停顿的 O6 时钟，得到 14.60、15.56 和 15.96 秒。按同样的原控制指令，从训练起点独立积分到最后一张图，核对每场 799 次本体与惯性读数。六场共 18 张直接采集的机载图和离线复核图逐像素相同。[重放核对记录](results/subgoal/continuation/demo_audit/aperture/sensor_replay/report.json)
* 用相同的 Qwen3-VL-8B、固定[单图提示和输出格式](results/subgoal/continuation/demo_audit/aperture/blind/frozen.json)逐张问“当前接收区域的内部是否可见”。不给时间、任务、示范编号、其他帧和评分。18 个窗口共 54 个采样位置，最后一帧重复一次，实际 53 次独立请求。官方 4004 和 O6 的 003986 都给出“盖住 → 可见开口 → 盖住”。004012 连续判盖住。003975 连续三次误判为可见开口，回放中盖子始终闭合。这个观察器能提供证据，不能单凭某帧的判断授权投放。时机和提示均与原在线流程不同，实验没有分离两者贡献。

## 本地复核与复现

控制入口为 [run_continuation.py](scripts/run_continuation.py)。开发对照的旧版运行器来自 `bcc05d2`，新版与两组留出运行器为 `5362ca8`。每个批次都保存了源文件指纹和本次控制入口快照。下列命令在仓库根目录执行，使用本机已有的 MuJoCo 3.2.0 环境、模型和冻结库。新生成的输出目录必须与历史批次分开。

```bash
source ../local_env.sh
source ./local_env.sh
export PYTHONPATH="$PWD/../.local/native320:$PYTHONPATH"
export LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# 不需要模型服务。扫描训练示范，输出复看候选
python3 -m scripts.continuation_gestures repeat_motion --workers 6
python3 -m pytest -q tests/test_continuation*.py tests/test_replan.py tests/test_subgoal*.py tests/test_locoman_duel.py
```

重做同起点实验时，在另一个终端运行 `bash scripts/continuation_servers.sh`。本机脚本占用 8 张卡的 18930 至 18937 端口。服务就绪后执行以下命令。物理执行结束后可以在服务终端用 Ctrl+C 退出。录像和复核使用本次保存的模型回答。

```bash
python3 -m scripts.run_continuation repeat_old --split dev --variant repair --workers 22
python3 -m scripts.run_continuation repeat_new --split dev --variant feedback --base repeat_old --workers 22
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python3 -m scripts.continuation_review repeat_old --exact --workers 16
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python3 -m scripts.continuation_review repeat_new --exact --workers 16
python3 -m scripts.continuation_report repeat_old repeat_new
python3 -m scripts.continuation_trace repeat_new
python3 -m scripts.continuation_compare repeat_old repeat_new 2238
```

逐场结果在 `results/subgoal/continuation/<批次>/<六位编号>/`。先看 `plan/decision.json`、`plan/agent/timeline.json`、`changes.json`，再看 `result.json`、`verify.json` 和 `review.mp4`。本地录像、模型和训练资产没有随代码提交到外部仓库。
