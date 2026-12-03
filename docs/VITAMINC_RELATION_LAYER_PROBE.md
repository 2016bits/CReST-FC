# VitaminC 实验 1.1：关系标签的线性可读性

运行：`BATCH_SIZE=32 bash scripts/run_vitaminc_relation_probe.sh`。
默认冻结本地 Qwen2.5-7B-Instruct，使用 GPU 0、1、2；可通过 `GPU_IDS`、
`MODEL_PATH`、`RUN_DIR`、`BATCH_SIZE`、`PYTHON_BIN` 覆盖。激活分片完整时
可复用。若需要从已有权重继续优化，可设置 `REFINE=1`；这会重新载入约
139 GB 激活，耗时取决于磁盘速度。

输入来自 `data/VitaminC/converted_data/train_2.json` 和 `dev_2.json`，
使用数据集的 `gold_evidence` 和原生 `SUPPORTS`／`REFUTES` 标签。输入模板为：

```text
Claim: [CLAIM]
Evidence: [GOLD_EVIDENCE]
```

不加聊天模板、`Relation:` 锚点或特殊 token。读取最后一个非 padding token
在每个 transformer block 输出处的向量；层号 0–27，不含 embedding。
拟合阶段将已提取的激活缓存到内存，避免逐层随机读取大型磁盘数组。
每层分别在 train 激活上拟合标准化、类别平衡的 logistic probe（C=0.1），
只在 dev 激活上评估。按 dev macro-F1 选层。为避免同 claim 跨 split 泄漏，
从训练集中排除 42 条与 dev claim 相同的样本。因此实际 train 为 317,630 条
（SUPPORTS 185,687、REFUTES 131,943），dev 为 54,012 条
（SUPPORTS 31,484、REFUTES 22,528）。

运行目录 `outputs/vitaminc_relation_layers/` 中，`manifest.json` 记录输入和
模型哈希；`activations/` 保存逐分片的 28 层向量；`analysis/probes/` 保存每层
线性分类器；`analysis/layer_metrics.csv`、`summary.json` 和
`layer_macro_f1.png` 给出逐层评估。GPU 拟合每层最多 100 次
LBFGS 迭代；可选的 `REFINE=1` 会从这些权重继续优化最多 300 次，并在
`analysis/probes_refined/`、`refined_layer_metrics.csv`、`refined_summary.json`
和 `refined_layer_macro_f1.png` 中保存继续优化后的结果。再次运行脚本时，
已完成的分片和分析会被复用。

## 结果

28 层均已在全量训练集上训练，并在全量 dev 上评估。最佳为第 18 层，
dev macro-F1 为 **0.8559**，accuracy 为 **0.8593**。第 19、20 层的
macro-F1 分别为 0.8535 和 0.8476。第 18 层按 `REFUTES`、`SUPPORTS`
顺序排列的混淆矩阵是 `[[19041, 3487], [4110, 27374]]`。

全部 probe 均触及 100 次 LBFGS 迭代上限，故这些是当前 checkpoint 的
结果，不应解释为完全收敛后的最优值。一次全量继续优化尝试因激活重载过慢
在开始逐层拟合前中止；没有产生 refined 指标。该结果仍可直接回答本实验
的线性可读性问题，但后续优化可能使分数和最佳层略有变化。

该指标表示标签能否从指定位置线性读出。dev 同时用于选层，最高分为探索性
结果；它不能单独证明哪层因果计算或唯一存储了 claim–evidence 关系。
