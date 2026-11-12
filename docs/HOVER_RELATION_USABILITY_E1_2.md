# HoVer 实验 1.2：逐层关系标签可利用性

运行 `bash scripts/run_hover_relation_usability.sh`。模型为冻结的
Qwen2.5-7B-Instruct；默认使用 GPU 2–7 分片、全部有完整 oracle 证据的
HoVer dev 样本和 28 个 transformer block。`PER_LABEL` 可设为正整数做烟测。

本地没有 IDE 标签页所示的 `data/HOVER/data/converted_data/dev_full.json`。
准备脚本直接读取 `data/HOVER/data/raw/hover_dev_release_v1.1.json`，按
`supporting_facts` 从 `corpus/hotpotqa_corpus.db` 取出原始证据句。
页面标题先按数据库主键查询，余下标题只做一次顺序扫描。任何证据句索引
越界或内容为空的样本不进入主结果，并记录在 `data/evidence_audit.json`。

Encoder 模板与已成功的 FEVER 对齐实验相同：

```text
Claim: [CLAIM]
Evidence: [EVIDENCE]
Relation:
```

Decoder 只接收 `请问现有evidence是SUPPORTED claim还是NOT_SUPPORTED claim`；
第 *l* 层在最后一个问题 token 上接收 encoder 第 *l* 层最后一个 token 的向量。
冻结 decoder 比较完整候选续写 ` SUPPORTED` 和 ` NOT_SUPPORTED` 的 token
对数概率之和。两者在当前 tokenizer 中均为两个 token。无注入和反标签 donor
注入作为对照。HoVer 原生标签 `NOT_SUPPORTED` 保持原义，不映射为 FEVER 的
`REFUTES`，因此两数据集的数值不宜直接当作同一个任务比较。

`evaluation/layer_metrics.csv`、`evaluation/summary.json` 和
`evaluation/layer_usability.png` 给出全部层的准确率、macro-F1、donor 跟随率
及排名。另以连续的两个标签对数概率差计算 ROC AUC，展示在
`evaluation/layer_information_auc.png`；它能显示固定二选一阈值未读出的弱信息。
`evaluation/selection_uncertainty.json` 用标签置换检验校正 28 层选最大值；
`manifest.json` 记录模型、原始数据与语料库哈希。开发集结果用于探索性定位，
仍需独立测试集和固定 claim 的反事实 evidence 对照来确认因果解释。
