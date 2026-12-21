# 训练与部署

## 学习目标

Sparse5 在每个 20 ms 控制周期跟踪骨盆、两腕、两踝的完整位姿，以及躯干朝向。网络输入把 11 帧、6 个点、每点 7 个数排成 462 个浮点数。躯干位置是打包时带上的占位信息。G1 的 29 个身体关节由策略驱动。O6 手型由 DSL 指定，每只手的 6 个主动关节经过传动轴和力矩保护，另带 5 个耦合关节。

后训练继承基础策略、世界模型和价值网络。重心可在水平面内调整，奖励更重视手腕与脚踝的位姿、脚底稳定及静止段阻尼。基础数据包含 40 段重定向 LAFAN1 和 480 段合成 FK 轨迹。后训练再加入 400 段弯腰与 80 段单脚动作，模拟 0.3 至 2.4 kg 的负载。平滑扰动在载入动作库时生成，同一次训练复用。训练过程没有读取这五项 LocoMan 的成功轨迹。

训练时用静止姿态的 O6 等效惯量和简化接触体，正式仿真恢复完整双手、耦合关节和电机。腕部连接偏移为 41.5 mm，属于装配假设。关节限位、通讯延迟、手腕连接、碰撞和材料参数还需实机标定。请勿直接将仿真输出用于实体机器人。

## 两套 Python 环境

在仓库根目录启动。运行环境使用 Python 3.12 与 MuJoCo 4.0。训练环境按 PartyMimic 的 uv.lock 独立安装，需支持 CUDA 的 GPU。

```bash
source local_env.sh
python3 -m pip install --target .local/pkgs -r requirements.txt
python3 scripts/prepare.py g1 training
(
    cd vendor/partymimic
    UV_PROJECT_ENVIRONMENT="$SPARSE_ROOT/.local/train" uv sync --frozen --no-dev --no-install-project --python python3.12
)
python3 scripts/fetch_g1.py --lafan
python3 training/make_mix.py
python3 training/aggregate.py
python3 training/make_post.py
```

`aggregate.py` 在生成训练 XML 后对齐两套模型的总质量和质量矩阵。公开动作数据沿用源数据条款，详见 [LAFAN1 重定向数据](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) 与 PartyMimic 的 THIRD_PARTY_NOTICES.md。请在使用前核查适用许可。

## 在新目录训练

基础版抱箱权重来自第 2000 步。O6 后训练的起点为基础版第 2464 步的完整训练状态。为了在全新训练时精确保存这个迭代号，下列命令把基础训练的终点设在第 2464 步。使用不同硬件或重新训练可能得到不同轨迹。

```bash
TRAIN_DEVICE=0 bash training/train.sh base_new --iterations 2464 --ckpt_every 1000
bash training/export.sh training/runs/base_new/ckpt_002000.pt checkpoints/g1_sparse5.onnx
TRAIN_DEVICE=0 bash training/finetune.sh o6_new training/runs/base_new/last.pt --iterations 8000
bash training/export.sh training/runs/o6_new/ckpt_001000.pt training/eval/o6_new/1000.onnx
python3 training/evaluate.py training/eval/o6_new/1000.yaml --checks stand
python3 training/publish.py training/eval/o6_new/1000.yaml g1_o6_grip
```

部署前会对比 PyTorch 导出样例与 ONNX Runtime 的输出。权重部署需使用未被占用的名称。已有相同权重时请使用独立工作副本。仓库的 `references/assets.lock.json` 只校验原始实验权重，新训练的权重会有不同的 SHA-256。

- `--init` 从完整状态开始新的后训练，只继承学习到的参数。
- `TRAIN_DEVICE=0 bash training/finetune.sh o6_new training/runs/o6_new/last.pt --resume` 从完整状态续训，沿用迭代号与优化器。
- `python3 scripts/prepare.py reference` 可选下载作者的网页展示轨迹。随后 `python3 training/evaluate.py training/eval/o6_new/1000.yaml --checks stand,sparse` 可做公开六点输入对照。该输入仅用于评估。
- `python3 -m s2b.locoman.examples` 需要另行准备 LocoMan。五任务统一使用第 1000 步的部署模型，后续迭代不覆盖这一权重。
