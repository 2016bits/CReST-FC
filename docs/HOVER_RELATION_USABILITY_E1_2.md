# HoVer 实验 1.2：逐层关系标签可利用性

模型为冻结的 Qwen2.5-7B-Instruct；默认使用 GPU 2–7 分片、全部有完整
oracle 证据的 HoVer dev 样本和 28 个 transformer block。先运行原始问句以
提取并缓存 encoder 向量，再运行在 HoVer train 小样本上选定的 decoder 问句：

```bash
bash scripts/run_hover_relation_usability.sh
RUN_DIR=outputs/hover_relation_usability_chat \
REUSE_FROM=outputs/hover_relation_usability \
DECODER_PROTOCOL=english_chat \
bash scripts/run_hover_relation_usability.sh
```

第二次运行直接复用第一步的 encoder 激活。`PER_LABEL` 可设为正整数做烟测。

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

首轮诊断 Decoder 只接收 `请问现有evidence是SUPPORTED claim还是NOT_SUPPORTED claim`，
它几乎总输出 `SUPPORTED`。随后用脚本 `scripts/pilot_hover_decoder_prompts.py`
在 HoVer **train** 中随机选每类 60 条，118 条证据完整样本参与四种问句比较。
训练集上表现最高的英文聊天问句为
`Does the evidence support the claim? Answer with only SUPPORTED or NOT_SUPPORTED.`，
它作为主报告的固定 decoder 问句，候选续写为 `SUPPORTED` 和 `NOT_SUPPORTED`。
两次运行均在
第 *l* 层在最后一个问题 token 上接收 encoder 第 *l* 层最后一个 token 的向量。
冻结 decoder 比较两个完整候选续写的 token 对数概率之和；两者在当前
tokenizer 中均为两个 token。无注入和反标签 donor
注入作为对照。HoVer 原生标签 `NOT_SUPPORTED` 保持原义，不映射为 FEVER 的
`REFUTES`，因此两数据集的数值不宜直接当作同一个任务比较。

`evaluation/layer_metrics.csv`、`evaluation/summary.json` 和
`evaluation/layer_usability.png` 给出全部层的准确率、macro-F1、donor 跟随率
及排名。另以连续的两个标签对数概率差计算 ROC AUC，展示在
`evaluation/layer_information_auc.png`；它能显示固定二选一阈值未读出的弱信息。
`evaluation/selection_uncertainty.json` 用标签置换检验校正 28 层选最大值；
`manifest.json` 记录模型、原始数据与语料库哈希。开发集结果用于探索性定位，
仍需独立测试集和固定 claim 的反事实 evidence 对照来确认因果解释。

## 全量结果

raw dev 共 4,000 条。语料库能找到全部所需页面，但 12 条的证据句索引
与本地语料不匹配；主分析使用其余 **3,988** 条（`SUPPORTED` 1,993，
`NOT_SUPPORTED` 1,995），排除明细见 `data/evidence_audit.json`。

原中文问句的无注入结果固定选择 `SUPPORTED`，准确率 0.4997；它的 28 层
最高 macro-F1 仅 0.4149。训练集选定的英文聊天问句在 dev 上，
按实际二选一输出的 **macro-F1 第 21 层最高，为 0.5460**，准确率 0.5690，
反标签 donor 跟随率 0.5712。按连续标签概率差的 **ROC AUC 第 22 层最高，
为 0.5967**。两种指标的 28 层选最大值置换检验 p 值均约为 0.0005。
第 21 层 macro-F1 的样本 bootstrap 95% 区间为 [0.5305, 0.5610]。
第 21 层与第 20、25 层的配对差异区间均跨 0，因此报告为 **20–25 层存在
高分区间，第 21 层只是主指标的数值最高层**。这些指标测量二元标签
可利用性及分数区分力，不是香农信息量或唯一因果存储位置。

| 层 | macro-F1 | 准确率 | 概率差 AUC | donor 跟随率 |
|---:|---:|---:|---:|---:|
| 0 | 0.333 | 0.500 | 0.514 | 0.500 |
| 1 | 0.333 | 0.500 | 0.502 | 0.500 |
| 2 | 0.333 | 0.500 | 0.490 | 0.500 |
| 3 | 0.333 | 0.500 | 0.509 | 0.500 |
| 4 | 0.333 | 0.500 | 0.506 | 0.500 |
| 5 | 0.333 | 0.500 | 0.509 | 0.500 |
| 6 | 0.333 | 0.500 | 0.508 | 0.500 |
| 7 | 0.333 | 0.500 | 0.520 | 0.500 |
| 8 | 0.333 | 0.500 | 0.517 | 0.500 |
| 9 | 0.333 | 0.500 | 0.522 | 0.500 |
| 10 | 0.333 | 0.500 | 0.505 | 0.500 |
| 11 | 0.333 | 0.500 | 0.511 | 0.500 |
| 12 | 0.333 | 0.500 | 0.512 | 0.500 |
| 13 | 0.333 | 0.500 | 0.515 | 0.500 |
| 14 | 0.333 | 0.500 | 0.506 | 0.500 |
| 15 | 0.333 | 0.500 | 0.506 | 0.500 |
| 16 | 0.333 | 0.500 | 0.503 | 0.500 |
| 17 | 0.333 | 0.500 | 0.508 | 0.500 |
| 18 | 0.366 | 0.506 | 0.558 | 0.503 |
| 19 | 0.430 | 0.527 | 0.582 | 0.526 |
| 20 | 0.540 | 0.552 | 0.597 | 0.554 |
| 21 | 0.546 | 0.569 | 0.593 | 0.571 |
| 22 | 0.519 | 0.561 | 0.597 | 0.560 |
| 23 | 0.484 | 0.547 | 0.595 | 0.545 |
| 24 | 0.486 | 0.548 | 0.584 | 0.546 |
| 25 | 0.537 | 0.558 | 0.582 | 0.553 |
| 26 | 0.461 | 0.530 | 0.578 | 0.526 |
| 27 | 0.420 | 0.517 | 0.567 | 0.516 |
