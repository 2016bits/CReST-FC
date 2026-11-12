# FEVER claim–evidence relation layer probes

Run `bash scripts/run_fever_relation_layers.sh` from the project root. It uses the
local Qwen2.5-7B-Instruct snapshot and GPUs 2–7 by default. Override `GPU_IDS`,
`MODEL_PATH`, `RUN_DIR`, `BATCH_SIZE`, or `PYTHON_BIN` as needed. A completed
extraction shard is reused after its files and run manifest are checked.

The exact input is:

```text
Claim: [CLAIM]
Evidence: [EVIDENCE]
Relation:
```

The model is frozen. No chat template or special tokens are added. Each probe
uses the hidden state of the final nonpadding input token (`Relation:`) after
one transformer block. Layers 0–27 refer to the 28 transformer blocks; the
embedding output is excluded. The prepared data are taken from
`data/FEVER/converted_data/train.json` and `dev.json`. A training claim that
also occurs in dev is removed. The full run has 109,809 training and 6,666
development examples.

For each layer, a balanced logistic regression probe is fitted on the train
activations. Dev macro-F1 selects the layer. The output directory contains:

- `manifest.json`: model, data hashes, template, label order, and extraction settings.
- `activations/`: per-shard activation arrays and row indexes.
- `analysis/probes/layerXX.npz`: a linear probe's training mean, scale,
  coefficient, intercept, and metadata.
- `analysis/layer_metrics.csv`: dev accuracy, balanced accuracy, macro-F1,
  and confusion matrix for every layer.
- `analysis/summary.json`: ranked layers and the best layer.
- `analysis/layer_macro_f1.png`: plot created with
  `python scripts/plot_fever_relation_layers.py` after fitting.
- `analysis/dev_predictions_layerXX.jsonl`: gold and predicted labels.

The previous TF-IDF classifier in `outputs/fever_linear_classifier` cannot be
applied to hidden states: it expects 100,000 TF-IDF features, while Qwen's
hidden states have 3,584 dimensions. These probes use the same linear
classification idea but have separate fitted weights for each layer.

This identifies where the label is linearly decodable from the chosen token.
It does not by itself establish that a layer causally computes the relation.
Dev is used to select the layer, so report its score as exploratory and use an
independent test set for a final generalization estimate.

## Completed full run

The full run in `outputs/fever_relation_layers/` used 109,809 training examples
and all 6,666 dev examples. The highest dev macro-F1 was **0.9421 at layer 19**
(0-based; 20th transformer block), with accuracy 0.9421. The next highest
layers were 20 (0.9409), 24 (0.9406), 23 (0.9406), and 18 (0.9400). The layer 19
confusion matrix, with gold rows and predicted columns ordered `refutes`,
`supports`, is `[[3120, 213], [173, 3160]]`.

The top layers form a plateau. A paired 1,000-resample bootstrap on dev gave
a layer 19 minus layer 20 macro-F1 difference of 0.0012, with 95% interval
[-0.0027, 0.0048]. The interval includes zero, so these data do not clearly
separate the two layers. See `analysis/best_layer_bootstrap.json` for the
comparisons and `analysis/layer_macro_f1.png` for the curve.
