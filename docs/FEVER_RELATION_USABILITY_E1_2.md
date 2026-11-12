# 实验 1.2：关系标签的可利用性

运行 `bash scripts/run_fever_relation_usability.sh`。默认读取
`data/FEVER/converted_data/dev.json` 全部 6,666 条样本，使用同一份冻结的
Qwen2.5-7B-Instruct 同时充当 encoder 和 decoder，并在 GPU 2–7 上分片运行。
可通过 `GPU_IDS`、`MODEL_PATH`、`RUN_DIR`、`ENCODE_BATCH`、`DECODE_BATCH`
调整运行；`PER_LABEL` 可用于小样本烟测，默认 `0` 表示全量。

## 操作定义

1. Encoder 直接接收 `claim: [CLAIM], evidence: [EVIDENCE]`，不加聊天模板或特殊 token。
2. 对每个 transformer block（0–27）读取最后一个非 padding 输入 token 的 block 输出向量。
3. Decoder 直接接收固定问题 `请问现有evidence是SUPPORTS claim还是REFUTES claim`。
   在第 *l* 个 block 的最后一个问题 token 上，以 encoder 第 *l* 个 block 的向量替换 decoder 的向量。
4. 比较完整候选续写 ` SUPPORTS`、` REFUTES` 的 token 对数概率之和，选择较高者作为 decoder 的二选一输出。
   这两个候选在当前 tokenizer 中都占两个 token。模型参数始终冻结。
5. 将输出与原样本 gold label 比较。无注入问题为基线；另用不同 claim、相反 gold label
   的独立样本向量注入，测量输出是否跟随 donor 的标签。

逐层结果包括本样本注入的 accuracy / macro-F1、反标签 donor 跟随率、
本样本与 donor 输出翻转率以及混淆矩阵。`evaluation/summary.json` 按本样本
macro-F1 排名。`manifest.json` 记录提示词、模型、数据哈希、标签顺序和读取/替换位置；
`activations/` 和 `evaluation/` 保存各分片向量与逐例预测。已完成分片可重用。
`evaluation/selection_uncertainty.json` 用标签置换检验校正 28 层中的最大值选择，
`evaluation/layer_usability.png` 展示逐层曲线。

这一实验测量在指定注入位置和固定 decoder 问题下，关系标签能否被 decoder
使用。高准确率和 donor 标签跟随率支持“可利用性”；它们不能单独证明标签只存于
某一层，也不能排除向量携带其他与标签相关的内容。开发集用于选层，最终泛化性能
仍需独立测试集评估。

## 全量运行结果

6,666 条 FEVER dev 样本均已评估。无注入时 decoder 固定选择 `SUPPORTS`，
由于 dev 两类各 3,333 条，准确率为 0.5000。按本样本注入的 macro-F1 排名，
数值最高的是第 26 层：macro-F1 0.5108、准确率 0.5167，反标签 donor 跟随率
0.5104。第 27 层准确率最高（0.5219），但因输出类别不平衡，macro-F1 只有
0.4969。

对“28 层中最高 macro-F1”做 2,000 次标签置换后，校正后的 p 值为 0.184。
第 26 层 macro-F1 的样本 bootstrap 95% 区间为 [0.4987, 0.5229]，donor
跟随率区间为 [0.4985, 0.5228]。因此，本次**最后 token 单向量替换**并未提供
足够证据来认定某一层的关系标签能被该 decoder 问题可靠利用。此前实验 1.1 的
第 19 层线性探针高分只表明标签可被外部线性分类器解码，不意味着此种直接注入
方式也有效。作为实现检查，把 decoder 自己的同层向量重新注入时，第 0、19、27
层的两标签分数与无注入前完全相同。
