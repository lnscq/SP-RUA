# G1＋灵心 O6 本地 RUA 单次尝试记录

本目录只给出本轮[上游汇总原文](metrics.txt)、[六类分组](categories.csv)和[36 题分组](tasks.csv)。所有分组对同一轮记录使用 LocoMan 发布的汇总函数，逐题统计只计整题成功。CSV 中的 success_rate 取值为 0 到 1。

- [RUA 规则](https://github.com/LocoManBench/LocoMan/blob/6eb3f666992978ed4158fe49e01f87dd30ae298c/README.zh-CN.md#rua-评测规则)允许读取人类示范。每题选用六条训练示范，程序保留同指令检索。此前有五个开发初态与正式清单重合，历史版本使用过同一套基准。
- 本次测试采用同一冻结版本，每个官方起点独立执行一次。原始场景共 36×20 个，基础设施错误为 0。旧工程试验有 94 场日志中断，该轮未计入。未采集 Pass@5 或 Pass@10。
- 本体接口使用本地 G1＋O6、相应站姿、Sparse5 和连续手指控制。原始文本的 SONIC control step 是上游固定的字段名，此处对应 20 毫秒的适配控制周期。未提交榜单。
- 训练与评测划分、数据来源和限制见[实验方法](../../docs/experience_method.md)。[复现步骤](../../docs/experience_reproduction.md)给出上游依赖、运行入口及审核过程。

| 核对项 | 提交或 SHA-256 |
|---|---|
| LocoMan 评测代码 | `6eb3f666992978ed4158fe49e01f87dd30ae298c` |
| 官方数据 | `377fa5782ca769faf53ee9c7a753e225395c9df7` |
| 本地同步入口 | `dffa1e3c4438ba119eb2e2b9cf0efd1217b8d372` |
| 初态排程 | `1eeee5b956afe72593538384b82663a8b503308b6b3f07513b696579e65fa70e` |
| 冻结清单 | `7d80a73841440dfc20779c699ab3a61daa28dd820b87231a1ce8e6b0171e145b` |
| 封存清单 | `2be182a872c1c285a75d843a6e761d4b5f26deb53a35355159403327b7c3d928` |
| 上游汇总 JSON | `5037b1df426ee201f51668951e6c20e1327a22c3276cd3a41497de5695be45a5` |

完整归档在本地 `results/rua_live/`，不包含在 Git 源码中。
