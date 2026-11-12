# 实验 1.2：对齐实验 1.1 的 encoder 输入

运行 `bash scripts/run_fever_relation_usability_aligned.sh`。新运行目录默认为
`outputs/fever_relation_usability_aligned/`。它读取实验 1.1 的
`outputs/fever_relation_layers/activations/dev_shard*.npy`，不重新提取 Qwen 向量。

本次 encoder 仍是实验 1.1 的精确模板：

```text
Claim: [CLAIM]
Evidence: [EVIDENCE]
Relation:
```

读取位置仍为最后一个非 padding token 的各 block 输出。decoder 问题、
` SUPPORTS` / ` REFUTES` 候选标签、最后一个问题 token 的同层替换、
二选一概率评分、无注入基线和反标签 donor 映射均沿用原实验 1.2。

运行前，`prepare-aligned` 会逐条核对 6,666 个开发集样本的 ID、claim、
evidence、标签和原始行号，并核对 6 个缓存分片的索引、形状及来源 manifest。
`manifest.json` 记录两次来源运行的 manifest 哈希。评估结果仍写入
`evaluation/summary.json`、`layer_metrics.csv`、逐层逐分片预测文件；
`comparison.json` 和 `comparison_by_layer.csv` 对同一开发集样本进行配对比较。
`evaluation/comparison_curve.png` 绘制对齐前后的逐层 macro-F1。
第 19 层是实验 1.1 预先指出的层，因此另报告该层 macro-F1 改变量的
配对 bootstrap 区间。对齐运行中的最佳层仍是开发集探索性结果。

此对照只改变 encoder 输入及其向量，因而可判断模板差异是否解释了
实验 1.1 与直接注入实验 1.2 的落差。它无法单独证明关系信息的因果存储位置。

## 全量结果

6,666 条开发集样本和全部 28 层均已评估。两次运行的无注入 decoder 分数在
6,666/6,666 条样本上完全相同。第 19 层在原实验 1.2 的 macro-F1 为
**0.5031**，对齐后为 **0.8066**；同样本配对 bootstrap 的提升量 95% 区间为
**[0.2890, 0.3187]**。

对齐运行按开发集 macro-F1 数值最高的是第 **20** 层（从 0 编号）：
macro-F1 **0.8642**，准确率 **0.8648**，反标签 donor 跟随率 **0.8629**。
该层的 2,000 次标签置换、28 层选择校正后的 p 值约为 **0.0005**；
macro-F1 样本 bootstrap 95% 区间为 **[0.8561, 0.8726]**。

因此，先前实验 1.2 接近随机的结果主要受 encoder 提示词和最后 token
读取位置影响。对齐后的最后 token 向量可以让冻结 decoder 可靠输出关系标签，
但本次同时改变了 encoder 文本的格式与末尾 `Relation:` 锚点，不能把提升
单独归因于其中某一项；第 20 层的开发集最优值也仍需独立测试确认。
