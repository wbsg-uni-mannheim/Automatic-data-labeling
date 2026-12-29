# Labeling Training Data for Entity Matching Using Large Language Models

This repository is the code and data release for the paper:

> **Labeling Training Data for Entity Matching Using Large Language Models**  
> Aaron Steiner and Christian Bizer, Data and Web Science Group, University of Mannheim.  
> Preprint: [arXiv:2606.28823](https://arxiv.org/abs/2606.28823).

It contains the benchmarks, the machine-labeled training sets, the prompts, the code to build training sets and to train and evaluate the students, and the per-run results behind every table and figure of the paper.

## Abstract

Large language models (LLMs) achieve strong performance on entity matching tasks without requiring task-specific training data, but applying them to large sets of candidate pairs is slow and costly. Matchers built on pretrained language models (PLMs), such as BERT, offer substantially faster inference, but require task-specific training data. This paper presents a systematic experimental study of knowledge-distillation workflows for entity matching in which an LLM teacher labels training pairs and a smaller student matcher is trained on the machine-labeled set. We vary the pair selection strategy, labeling budget, teacher model, post-processing method, and student model. We evaluate these workflows on eleven entity matching benchmarks across five application domains, including benchmarks that require matching unseen entities and non-English data. We compare students trained on machine-labeled data with matchers trained on the original benchmark training sets. Our experiments show that, on nine of the eleven benchmarks, PLM-based matchers trained on LLM-labeled data perform similarly to or better than those trained on the original benchmark training sets. The pair selection strategy matters most for small labeling budgets, while larger budgets narrow the differences between the strategies. An open-weight teacher leads to similar student F1, so distillation requires no closed-weight models. Compact PLM-based students reach F1 scores close to those of much larger LLM students on six of eight tasks and infer 38 to 258 times faster than direct LLM matching. Distillation does not resolve the known limitation of PLM-based matchers on unseen entities. Under GPT-5.2 pricing, LLM labeling costs per training set are on average $5.38 to $8.15.

## What the experiments cover

Eleven entity matching benchmarks from five domains (see [`benchmarks/`](benchmarks/)):

- Abt-Buy, Walmart-Amazon, DBLP-ACM, and DBLP-Scholar from the DeepMatcher suite.
- Dn7 Walmart-Amazon, a rebuilt Walmart-Amazon task with hard non-matches.
- WDC Products with 100% unseen test entities.
- billiger.de, German product offers from thirteen categories with 50% unseen test entities.
- Semi-HETER from Machamp, semi-structured book records from five sources.
- GeoER-SG, places in Singapore from OpenStreetMap and Foursquare.
- OpenSanctions Persons, person records from sanction lists in different languages and scripts.
- MusicBrainz 20K, song records from five sources.

The experiments vary:

- **Pair selection:** similarity search, core-set selection, feature-based active learning (AL-ML), and Ditto-based active learning (AL-Ditto). Each training set is constructed three times. Similarity search and active learning are also compared at several label budgets.
- **Teacher model:** GPT-5.2, Qwen 3.6 Plus, and Kimi K2.6.
- **Post-processing:** relabeling, relabel-drop, closure-based dropping, and their intersection and union.
- **Student model:** Ditto, XGBoost, and Qwen3 (0.6B, 1.7B, 8B).
- **Additional tests:** pair selection parameters, prompt wording, match definition in the prompt, confidence filtering, and the self-supervised matcher Sudowoodo as baseline.

The teacher, post-processing, and student comparisons cover the first eight benchmarks.

## Repository map

| Path | Contents |
|---|---|
| [`benchmarks/`](benchmarks/) | Record tables, splits, and precomputed embeddings of the eight product and literature benchmarks, and the sources of the other three. |
| [`artifacts/training_data/`](artifacts/training_data/) | The machine-labeled training sets, with a manifest. |
| [`artifacts/prompts/`](artifacts/prompts/) | The labeling prompts and the review prompt used for relabeling. |
| [`artifacts/USAGE.md`](artifacts/USAGE.md) | Environments and commands for every step. |
| [`results/`](results/) | Per-run results behind each table and figure. |
| [`error_anlysis/`](error_anlysis/) | Human audit: annotations, sampling manifest, and error rates. |
| [`scripts/benchmarks/`](scripts/benchmarks/) | Converters that build Dn7, billiger.de, Semi-HETER, and GeoER-SG from their original releases. |
| [`scripts/labeling/`](scripts/labeling/) | Candidate pool and the four pair-selection workflows. |
| [`scripts/post_processing/`](scripts/post_processing/) | Relabeling and closure-based filtering. |
| [`scripts/training/`](scripts/training/) | Student training and evaluation for Ditto, XGBoost, and Qwen3. |
| [`configs/`](configs/) | Labeling and training configurations, with all [hyperparameters](configs/HYPERPARAMETERS.md). |
| [`scripts/archive/`](scripts/archive/) | Helpers that the entry points call, and the scripts that cut the acquired sets to the reported sizes. |
| [`third_party/ditto_modern/`](third_party/ditto_modern/) | The Ditto implementation used for all Ditto students. |
| [`third_party/sudowoodo_modern/`](third_party/sudowoodo_modern/) | The Sudowoodo baseline. |

## Paper results and their files

| Paper item | Training data | Results |
|---|---|---|
| Table 1: benchmark sizes | [`benchmarks/`](benchmarks/) | |
| Table 2: training set construction | `artifacts/training_data/*/gpt-5.2/{similarity_search,core_set,active_learning_ml,active_learning_ditto,benchmark_pairs_relabeled,repeated_runs}/` | [`results/table2_training_set_construction.csv`](results/table2_training_set_construction.csv) |
| Figure 2: label budget | `artifacts/training_data/*/gpt-5.2/learning_curve/` | [`results/figure2_label_budget.csv`](results/figure2_label_budget.csv) |
| Section 4.2: selection parameters | | [`results/parameter_sensitivity.csv`](results/parameter_sensitivity.csv) |
| Table 3: teacher models | `artifacts/training_data/*/{gpt-5.2,qwen-3.6+,kimi-k2.6}/active_learning_ditto*/` | [`results/table3_teachers.csv`](results/table3_teachers.csv) |
| Section 4.3: prompt wording | | [`results/prompt_variants.csv`](results/prompt_variants.csv), prompts in [`artifacts/prompts/prompt_variants.md`](artifacts/prompts/prompt_variants.md) |
| Table 4: post-processing | `artifacts/training_data/*/gpt-5.2/active_learning_ditto_*/` | [`results/table4_post_processing.csv`](results/table4_post_processing.csv) |
| Section 4.4: confidence filtering | | [`results/confidence_filtering.csv`](results/confidence_filtering.csv), [`results/confidence_calibration.csv`](results/confidence_calibration.csv) |
| Table 5: student models | as Table 2, first run | [`results/table5_student_models.csv`](results/table5_student_models.csv) (Ditto rows in Table 2) |
| Table 6: direct teachers | | [`results/table6_direct_teachers.csv`](results/table6_direct_teachers.csv), per-pair predictions in [`results/table6_direct_teachers/`](results/table6_direct_teachers/) |
| Table 7: labeling cost | | [`results/table7_labeling_costs.csv`](results/table7_labeling_costs.csv) |
| Table 8: inference time | | [`results/table8_inference_time.csv`](results/table8_inference_time.csv) |
| Table 9: training-set composition | as Table 2 | [`results/table9_composition.csv`](results/table9_composition.csv), computed by `scripts/compute_composition.py` |
| Table 10: errors on hard pairs | | [`results/table10_hard_pair_error_rates.csv`](results/table10_hard_pair_error_rates.csv) |
| Table 11: human audit | | [`error_anlysis/`](error_anlysis/) |

Each per-seed results file lists the test F1 of the student runs behind the paper, their training files, and the reported mean and SD. [`results/README.md`](results/README.md) describes the columns.

## Reproduction

Set up the environment for Ditto, XGBoost, and the labeling workflows:

```bash
conda env create -f configs/ditto/environment.yml
conda activate ditto-modern
```

The Qwen3 students use a separate environment (`scripts/archive/qwen_internal/setup_env.sh`). [`artifacts/USAGE.md`](artifacts/USAGE.md) gives the commands to build a training set with each selection strategy, to post-process it, and to train and evaluate Ditto, XGBoost, and Qwen3 students on the released sets.

## License

- **Code, prompts and machine-labeled training sets** of this repository are released under the [Apache License 2.0](LICENSE). Copyright 2026 Aaron Steiner and Christian Bizer, University of Mannheim.
- **Benchmark datasets** are not ours. The files under [`benchmarks/`](benchmarks/) and the records inside the machine-labeled training sets are copies or converted versions of datasets from other publishers, included so that the runs can be repeated. They stay under the terms of their publishers. Please check the original source before reuse and cite the original papers.
- **Third-party code** under `third_party/` is derived from other projects and keeps their licence. The `ORIGIN.md` in each folder names the source. `ditto_modern` follows [Ditto](https://github.com/megagonlabs/ditto), which is released under the Apache License 2.0. `sudowoodo_modern` is a port of [Sudowoodo](https://github.com/megagonlabs/sudowoodo) and stays under its [BSD 3-Clause License](third_party/sudowoodo_modern/LICENSE).
- **GeoER-SG, OpenSanctions Persons, and MusicBrainz 20K:** this repository holds only pair ids and our labels, not the records. OpenSanctions data is licensed under CC BY-NC 4.0.

| Dataset | Publisher / source |
|---|---|
| Abt-Buy, Walmart-Amazon, DBLP-ACM, DBLP-Scholar | DeepMatcher / Magellan data repository (https://github.com/anhaidgroup/deepmatcher/blob/master/Datasets.md) |
| WDC Products | Web Data Commons (https://webdatacommons.org/largescaleproductcorpus/wdc-products/) |
| billiger.de Products | https://wbsg-uni-mannheim.github.io/billiger-de-products |
| Dn7 Walmart-Amazon | Walmart-Amazon re-blocked with DeepBlocker (Papadakis et al., ICDE 2024) |
| Semi-HETER | Machamp benchmark (Wang et al., CIKM 2021) |
| GeoER-SG (not included) | https://github.com/PasqualeTurin/Geo-ER |
| OpenSanctions Persons (not included) | https://huggingface.co/datasets/sanctions-er-anon/opensanctions_pairs, data from https://www.opensanctions.org |
| MusicBrainz 20K (not included) | Leipzig benchmark datasets (https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) |

## Citation

If you use the code, prompts, or machine-labeled training sets, please cite the paper:

```bibtex
@misc{steiner2026labeling,
  title         = {Labeling Training Data for Entity Matching Using Large Language Models},
  author        = {Steiner, Aaron and Bizer, Christian},
  year          = {2026},
  eprint        = {2606.28823},
  archiveprefix = {arXiv},
  primaryclass  = {cs.CL}
}
```

A `CITATION.cff` file is also included in the repository root.
