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
第 19 层是实验 1.1 预先指出的层，因此另报告该层 macro-F1 改变量的
配对 bootstrap 区间。对齐运行中的最佳层仍是开发集探索性结果。

此对照只改变 encoder 输入及其向量，因而可判断模板差异是否解释了
实验 1.1 与直接注入实验 1.2 的落差。它无法单独证明关系信息的因果存储位置。
