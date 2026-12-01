# WAMFailureRoutes

研究 LIBERO-Spatial 上的动作选择空间：当同一起点有多个后续动作时，物理事件是否能帮助选出更可能成功的动作？本项目能预测部分事件，但没有证实额外的决策收益。详见[项目收尾报告](SUMMARY.md)、[结果索引](results/README.md)和[按服务器目录浏览的实验归档](实验导航/00_总入口/README.md)。

| 入口 | 内容 |
|---|---|
| [`experiments/paired_action_hypotheses_v1/`](experiments/paired_action_hypotheses_v1/) | 四项假设的协议、评分、账本及测试。 |
| [`outputs/headroom_event_chain_20261123/`](outputs/headroom_event_chain_20261123/) | Stage 1/2 的归档执行和分析代码；无需为阅读结果启动续跑。 |
| [`controlled_restore.py`](controlled_restore.py)、[`controlled_runtime.py`](controlled_runtime.py) | 同起点恢复、环境与续跑。根目录保留早期像素、冻结读出和生成适配的研究代码。 |

## 本地测试

依赖见 [`pyproject.toml`](pyproject.toml)。以下为 CPU 测试，不需要实验原始数据或 Cosmos 权重：

```sh
uv run python -B -m unittest discover -s experiments/paired_action_hypotheses_v1/tests
```

公开归档沿用服务器的轮次名和相对目录，包含正式评分、结果图表、协议、审计报告及分析代码。原始轨迹与帧文件、模型权重、完整运行日志和缓存仍留在服务器。历史执行入口可能需要对应环境、冻结协议和数据位置；这里不承诺在没有原始数据时重建正式分数。
