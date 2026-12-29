# Upstream

- Repository: https://github.com/megagonlabs/sudowoodo
- Commit: 75fa5260586b2904fe45c4a8eacff50e980f5346
- License: BSD 3-Clause (`LICENSE`, copied unchanged)
- Paper: Wang, Li, Wang. Sudowoodo: Contrastive Self-supervised Learning for
  Multi-purpose Data Integration and Preparation. ICDE 2023.

Copied files: `train_bt.py` and `selfsl/{augment,bt_dataset,dataset,utils,bootstrap,barlow_twins_simclr,block}.py`.
Not copied: Ditto baseline (`selfsl/dm.py`, `selfsl/model.py`), blocking script,
column type detection, data cleaning commands.

# Rule for this port

The method stays as published. Changes fall into three groups, and none of
them changes the model, the losses, the augmentation, the clustering, the
pseudo-labeling rule, or the hyperparameters.

## 1. Runtime only (needed to run on current library versions)

| Upstream | Port | Effect on results |
|---|---|---|
| NVIDIA apex `amp` (O2) | `torch.autocast` + `torch.amp.GradScaler` | Mixed precision as before. apex no longer builds with current PyTorch. Small numerical differences possible. |
| `transformers.AdamW` | `torch.optim.AdamW` | Same algorithm (bias correction on, same defaults). The transformers class is removed in current versions. |
| `mlflow`, `tensorboardX` required | optional, no-op if missing | Logging only. |
| `model.cuda()` | `model.to(device)` | None on GPU. |
| `criterion(prediction, y)` | `criterion(prediction.float(), y)` | Loss in fp32 under autocast, as apex O2 did with its fp32 master weights. |
| `data/<task_type>/<task>/` | `--data_dir` | Paths only. |
| Test predictions pickled to `./test_results.pkl` each epoch | Probabilities of the best validation epoch go to `test_predictions.csv` and `result.json` | Same number as upstream reports (`best_f1` = test F1 at the best validation epoch), now with pair IDs. |
| Gold matches attached to the unlabeled set | Removed | Upstream used them only to log a clustering diagnostic. |

## 2. Adaptations to our protocol (each has a switch or is set by the runner)

| Topic | Upstream | Port | Why |
|---|---|---|---|
| Validation set | With `--size`, the first `size` rows of `train.txt` (gold labels) replace `valid.txt` | Full `valid.txt`, the same pairs our Ditto student uses for epoch and threshold selection. `--upstream_valid` restores upstream. | Same selection rule for all students. |
| Pseudo-label counts in `--zero` | Taken from the gold labels of the first `size` rows of `train.txt` | Same total (`size × (multiplier − 1)`), positive share from `--pseudo_pos_rate` or the positive rate of `valid.txt` | In our setting the candidate pairs carry no labels. With placeholder labels the upstream code labels every pair positive. |
| Pairs to pseudo-label | Benchmark training pairs (human pair selection) | Built by `scripts/training/prepare_sudowoodo.py`: our retrieval pool (main arm) or the benchmark pairs (as in the paper) | Same input as our workflows. |
| Pseudo-label diagnostics | Accuracy against the labels in `train.txt` | Only with `--train_labels_are_gold` | Placeholder labels make the numbers meaningless. |

## 3. Guards

- `bootstrap()`: pseudo-label counts are clipped to the number of scored pairs.
- `evaluate()`: `best_th` starts at 0.5 so the function returns a value even when no threshold beats F1 = 0.

The paper itself supports the `--zero` adaptation. Section III-C has the user
fix the positive ratio ρ of the pseudo labels, or estimate it from a few
sampled labels. Section VI-B says unsupervised Sudowoodo "requires prior
knowledge of the positive label ratio". `--pseudo_pos_rate` is that ρ. As in the
released code, the thresholds θ+/θ− are derived from counts.

## Settings of the paper runs (Table 2)

RoBERTa-base, batch size 64, learning rate 5e-5, maximum length 128, 3 pre-training epochs with the combined SSL objective, 50 epochs in total, span cutoff, clustering with 90 clusters, multiplier 8, size 500, seeds 42/52/62. `--zero` runs without labels, `--bootstrap` with 500 GPT-5.2 labels. `artifacts/USAGE.md` gives the commands.
