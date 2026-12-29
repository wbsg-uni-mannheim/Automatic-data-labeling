# Hyperparameters

One fixed configuration per student family, used on all benchmarks. The `note` column in `results/table5_student_models.csv` lists the exceptions.

| Student | Settings |
|---|---|
| Ditto | RoBERTa-base, batch size 64, maximum length 256, attribute values cut at 350 characters, learning rate 5e-5, weight decay 0.01, warm-up ratio 0.1, up to 50 epochs, early stopping with patience 10 on validation F1, span deletion as data augmentation (`alpha_aug` 0.8), 16-bit mixed precision |
| XGBoost | 300 trees, maximum depth 6, learning rate 0.1, row and column subsampling 0.8, class weight from the training set, features of the AL-ML committee |
| Qwen3 (0.6B, 1.7B, 8B) | LoRA with rank 16 and alpha 16 on all attention and MLP projections, no dropout, learning rate 2e-4, warm-up ratio 0.05, batch size 2 with 8 gradient-accumulation steps, maximum length 2,048, early stopping with patience 10 on validation loss (evaluated every 50 steps), up to 3 epochs for 8B and 10 for 0.6B and 1.7B |
| Sudowoodo | See `third_party/sudowoodo_modern/ORIGIN.md` |

| Training-set construction | Settings |
|---|---|
| Candidate pool | `text-embedding-3-small`, 18 nearest neighbors and 2 lower-ranked candidates per left record |
| Initial labeled set | 100 pairs with a target of 30 matches (20 on Semi-HETER) |
| Active learning | 100 to 500 pairs per round depending on the benchmark and run (1,000 on Dn7 Walmart-Amazon), 5,000 to 20,000 scored pool pairs per round, disagreement as the variance of the match probabilities |
| AL-Ditto start | Feature-based rounds (AL-ML) until at least 1,000 pairs are labeled, then rounds with the Ditto committee |
| AL-ML committee | The five best of eight models: logistic regression, random forest (300 trees), extra trees (300), histogram gradient boosting, XGBoost (100 trees, depth 6, learning rate 0.05), and three rule-based matchers |
| AL-Ditto committee | Five Ditto models on bootstrap samples, settings in `configs/ditto/default_train.yaml` |
| Core-set | Greedy k-center with Euclidean distance over the AL-ML features |

The Ditto settings are in the YAML files in [`ditto/`](ditto/), the source tables, attributes, and label targets in [`labeling/`](labeling/).
