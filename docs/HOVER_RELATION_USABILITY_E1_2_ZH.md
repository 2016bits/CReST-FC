# HOVER 实验 1.2：中文验证问题下的关系标签可利用性

运行：`bash scripts/run_hover_relation_usability_zh.sh`。冻结 Qwen2.5-7B-Instruct，
在当前 HOVER converted dev 的 4,000 条样本上评估。6 张 GPU 分片提取和评估；
同一目录中的完整分片可复用。输入与输出哈希记录在
`outputs/hover_relation_usability_zh/manifest.json`。

Encoder 原样接收（不加聊天模板或特殊 token）：

```text
claim: [CLAIM], evidence: [EVIDENCE]
```

Decoder 的用户消息内容为：

```text
如果证据足以支持 claim 的全部必要事实，输出 SUPPORTED。
如果证据与 claim 存在矛盾，或者不足以支持 claim，输出 NOT_SUPPORTED。
```

Decoder 使用 Qwen 聊天模板。在 encoder 和 decoder 的对应 transformer block
输出处，分别读取输入最后一个非 padding token 的向量，并替换 decoder 最后一个
问题 token 的向量。层号为 0–27，不含 embedding 层。输出由完整候选续写
`SUPPORTED`、`NOT_SUPPORTED` 的 token 对数概率和取较大者，属于约束标签选择。
每层同时评估无注入问题，以及来自独立反标签样本的 donor 向量注入。

## 全量结果

无注入 decoder 对全部样本输出 `SUPPORTED`，准确率 0.5000、macro-F1 0.3333。
按输出 macro-F1 选出的最高层是 **第 27 层**：macro-F1 **0.5011**、准确率
**0.5065**、donor 标签跟随率 **0.5048**。该层 macro-F1 的 2,000 次 bootstrap
95% 区间为 **[0.4856, 0.5167]**；对 28 层最大值校正的标签置换 p 值为
**0.2149**。这不足以证明实际输出高于随机水平。

连续标签分数的最高 AUC 在 **第 23 层**，为 **0.5327**；28 层最大值置换
p 值 **0.0055**。该层实际输出的 macro-F1 仅 **0.3539**，donor 跟随率
**0.5038**，因此仅有很弱的分数区分力，未转化为可靠的标签输出。

| 层（从 0 计） | 输出 macro-F1 | 分数 AUC | donor 跟随率 |
| ---: | ---: | ---: | ---: |
| 0 | 0.3606 | 0.5085 | 0.4903 |
| 21 | 0.3390 | 0.5052 | 0.5008 |
| 23 | 0.3539 | **0.5327** | 0.5038 |
| 26 | 0.4536 | 0.5068 | 0.5112 |
| 27 | **0.5011** | 0.5121 | 0.5048 |

逐层完整结果位于 `evaluation/layer_metrics.csv`，分片逐样本预测位于
`evaluation/layerXX_shardY.jsonl`，区间与置换结果位于
`evaluation/selection_uncertainty.json`。排除 12 条证据句索引回退的 dev 样本后，
第 27 层 macro-F1 为 0.5006、第 23 层 AUC 为 0.5327，结论不变。

这项单 token、同层替换只检验该 decoder 问题和标签读出方式下的可利用性。
最高层不等于信息唯一存储的位置，也不能仅凭本实验确认某一层真正表示了
claim–evidence 事实关系。
