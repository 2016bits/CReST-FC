# FEVER 同 Claim Evidence Flip：冻结模型双向激活替换

本实验使用 `data/FEVER/converted_data/symmetric.json` 中 238 对同 Claim、
不同 Evidence、相反来源标签的样本。普通 FEVER dev 只有 2 个同时含
`SUPPORTS` 与 `REFUTES` 的 Claim，因此这里使用 FEVER 的 symmetric
测试配对。配对来自
`outputs/experiment_runs/counterfactual_e1_transfer/symmetric_fever/pairs.jsonl`，
每个 Claim 取一对 Evidence；来源标签未经过人工逐条审核。

冻结 Qwen2.5-7B-Instruct。每对样本使用完全相同的二分类事实核查聊天模板，
只有 Evidence 不同。模板包含 Claim、Evidence、`Relation anchor:` 和
`Return exactly one label: SUPPORTS or REFUTES.` 指令。对完整候选标签
token 序列求 teacher-forced 对数概率和，定义

```text
m(x) = log P(SUPPORTS | x) - log P(REFUTES | x)
```

逐层扫描 0–27 共 28 个 transformer block 的三个位置：Evidence 末尾、
Relation anchor 末尾、答案生成前的最后 token。对每一层、每个位置：

- `SUPPORTS → REFUTES`：用同 Claim 的 SUPPORTS 样本状态替换 REFUTES
  样本状态，记录 `m(patched R) - m(clean R)`；正值表示朝 SUPPORTS 移动。
- `REFUTES → SUPPORTS`：用同 Claim 的 REFUTES 样本状态替换 SUPPORTS
  样本状态，记录 `m(clean S) - m(patched S)`；正值表示朝 REFUTES 移动。

每次还计算三种对照：自身状态覆盖自身（identity）、不同 Claim 的同标签
donor、不同 Claim 的反方向标签 donor。Identity 检查 Hook 的数值误差；
同标签随机 donor 用于判断同 Claim 配对是否比任意同标签状态更有特异性。
报告按 pair bootstrap 给出区间，层位选择的特异性比较使用全部 28×3
个层位的同时区间。跨样本替换可能传递 Evidence 内容，故输出变化本身
不能证明模型存在独立、抽象的关系变量。

运行命令：

```bash
PAIR_SOURCE=outputs/experiment_runs/counterfactual_e1_transfer/symmetric_fever/pairs.jsonl \
ALLOW_UNREVIEWED=1 MAX_PAIRS=0 GPU_TOKENS=2,3,4,5,6,7 \
LAYERS='0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27' \
BOOTSTRAP=1000 \
bash scripts/run_e2_evidence_flip.sh e2_evidence_flip_fever_symmetric_all28_20261112

PYTHONPATH=src /data/yangjun/.conda/envs/llama/bin/python \
scripts/analyze_e2_evidence_flip_specificity.py \
--run outputs/experiment_runs/e2_evidence_flip_fever_symmetric_all28_20261112 \
--bootstrap 10000
```

结果目录为
`outputs/experiment_runs/e2_evidence_flip_fever_symmetric_all28_20261112/`。
逐次干预写入 `analysis/causal_effects.jsonl`，逐层位汇总写入
`analysis/layer_position_summary.csv`，同 Claim 对随机 donor 的比较写入
`analysis/specificity_by_layer_position.csv`。

## 结果

238 对全部完成，共 **159,936 条**干预记录（每对 672 条）。六个分片均完成；
每对的 Claim 相同、Evidence 不同、标签相反，238 对属于 238 个不同来源家族。
原模型在 **164/238 对（68.9%）** 上同时判对两个标签；
**229/238 对（96.2%）** 的原始分数满足 `m(S) > m(R)`。
所有 identity 覆盖的 margin 变化均为 **0**。

下表把两种方向转成“朝 donor 标签移动”的正向分数；“同 Claim−随机”
是同一配对上减去不同 Claim、同标签 donor 的效应。最后一列区间使用
10,000 次 pair bootstrap，并对本次 **28×3=84 个层位**同时校正。
翻转率以两个方向共 476 次目标预测为分母。

| 层、位置 | 同 Claim | 随机 donor | 差值 | 差值同时 95% 区间 | 朝 donor 移动 | 预测翻转 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L14 Evidence 末尾 | 3.667 | 2.533 | **1.134** | **[0.018, 2.250]** | 81.5% | 10.1% |
| L15 Evidence 末尾 | 7.471 | 6.173 | 1.297 | [-0.121, 2.716] | 85.1% | 19.7% |
| L16 Evidence 末尾 | 8.750 | 7.485 | 1.265 | [-0.338, 2.869] | 85.5% | 23.3% |
| L17 Evidence 末尾 | 8.736 | 7.484 | 1.252 | [-0.379, 2.882] | 79.0% | 23.9% |
| L19 Relation anchor | 0.012 | 0.000 | 0.012 | [-0.015, 0.039] | 52.7% | 0.4% |
| L27 答案前 | 25.947 | 25.908 | 0.040 | [-2.347, 2.426] | 96.2% | 68.9% |

按用户给定的**原始 margin 方向**，Evidence 末尾的双向结果如下。
区间为各方向的普通 pair bootstrap 95% 区间，未单独做层位选择校正；
负的 `REFUTES→SUPPORTS` 值表示支持样本被推向 REFUTES。

| 层 | `Δ(S→R)` | `Δ(R→S)` |
| ---: | ---: | ---: |
| 14 | +2.202 [1.712, 2.735] | -5.132 [-6.342, -3.972] |
| 15 | +3.312 [2.570, 4.140] | -11.629 [-13.247, -10.087] |
| 16 | +3.046 [2.332, 3.842] | -14.455 [-16.179, -12.765] |
| 17 | +2.255 [1.589, 2.996] | -15.216 [-16.956, -13.483] |

**结论：**在该模板和干预下，Evidence 末尾的 **L14–L17** 双向替换均使
margin 朝 donor 标签移动。L15–L17 的原始变化和预测翻转更多，
但随机同标签 donor 也产生较大变化；**只有 L14 Evidence 末尾**的
同 Claim 增量在 84 个层位的同时区间中略高于 0。该增量在
140/238 对（58.8%）上为正，说明效应存在配对间差异。
答案前位置虽有最大的原始变化，随机 donor 产生了几乎相同的变化；
L19 的 Relation anchor 效应接近 0。因而这些结果支持某些层位对输出
具有因果影响，但不能断言“关系信息只存于 L14”，也不能把传递的
Evidence 内容排除在解释之外。由于 **0 对经人工审核**、且在此测试集上
扫描选层，L14 的边界结果仍需在独立且审核过的配对上复核。

完整 84 个层位的特异性指标见
`analysis/specificity_by_layer_position.csv`，原始双向指标见
`analysis/layer_position_summary.csv`，逐次分数与补丁结果见
`analysis/causal_effects.jsonl`；曲线位于
`analysis/specificity_layer_profile.png`。

## 双向计数和候选标签分数

`scripts/summarize_e2_evidence_flip_counts.py` 汇总全部 28 层、3 个位置、
2 个方向及 2 种 donor 的逐次结果，得到
`analysis/directional_counts.csv`（336 行）。每行有 238 次干预，
包括分数按预期移动、真正翻成 donor 标签、任意预测翻转的计数，以及
两个候选标签各自的平均对数分数变化。层位之间重复使用同一批 238 对样本，
因此不能把跨层翻转数相加当作独立样本数。

此前通过同 Claim 对随机 donor 特异性比较的 **L14 Evidence 末尾**结果如下。
`S→R` 表示把 SUPPORTS 样本向量放进 REFUTES 样本；`R→S` 反之。
候选分数的变化均为 patched 减 clean，使用完整标签续写序列的
teacher-forced 对数概率和；`Δm=ΔS−ΔR`。

| 方向 | donor | margin 朝来源标签移动 | 翻成来源标签 | 任意预测翻转 | `ΔS` | `ΔR` | `Δm` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S→R | 同 Claim | 192/238 | 12/238 | 12/238 | +1.825 | −0.377 | +2.202 |
| S→R | 随机同标签 | 187/238 | 6/238 | 7/238 | +1.323 | −0.233 | +1.556 |
| R→S | 同 Claim | 196/238 | 33/238 | 36/238 | −2.403 | +2.728 | −5.132 |
| R→S | 随机同标签 | 177/238 | 24/238 | 26/238 | −1.485 | +2.023 | −3.509 |

两个方向合计，同 Claim 的 476 次干预中 388 次朝来源标签移动、
45 次真正翻成来源标签、48 次发生任意预测翻转；随机 donor 对应为
364、30、33 次。`翻成来源标签`要求干预前不是来源标签、干预后是；
因此它与任意预测翻转的计数可以不同。

在同 Claim 替换下，L15、L16、L17 Evidence 末尾的任意预测翻转数
分别为 94、111、114 次（各 476 次干预）；随机 donor 分别为
77、96、98 次。它们的原始效应较大，但先前的 84 层位同时区间
未确认同 Claim 相对随机 donor 有稳定增量。
