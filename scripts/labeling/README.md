# Labeling Workflows

The entry points of the four pair-selection strategies. Each selects record pairs and labels them with the teacher model.

| Script | What it does |
|---|---|
| `similarity_search.py` | Labels the top nearest-neighbor pairs from similarity search. |
| `core_set.py` | Core-set selection (greedy k-center) over the candidate pool and the initial labeled set of an active-learning run. |
| `active_learning_ml.py` | Active learning with a feature-based matcher. |
| `active_learning_ditto.py` | Seed labeling, feature-based active learning, then a Ditto-based phase. |

```bash
python scripts/labeling/similarity_search.py --help
python scripts/labeling/core_set.py --help
python scripts/labeling/active_learning_ml.py --help
python scripts/labeling/active_learning_ditto.py --help
```

[`artifacts/USAGE.md`](../../artifacts/USAGE.md) walks through a full Abt-Buy example. Post-processing lives in [`../post_processing/`](../post_processing/).
