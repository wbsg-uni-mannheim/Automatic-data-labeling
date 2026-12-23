# Results

Results behind the tables and figures of the paper. F1 is in percentage points on the benchmark test sets. The files list the runs behind the values printed in the paper.

| File | Contents |
|---|---|
| `table2_training_set_construction.csv` | Ditto students trained on the benchmark training sets, on the benchmark pairs with GPT-5.2 labels, and on the GPT-5.2 sets of the four selection strategies (three construction runs each), and the Sudowoodo baseline |
| `figure2_label_budget.csv` | Ditto students per selection strategy and label budget, for all eleven benchmarks |
| `table3_teachers.csv` | Ditto students trained on the AL-Ditto sets of the three teachers |
| `table4_post_processing.csv` | Ditto students trained on the post-processed AL-Ditto sets |
| `table5_student_models.csv` | XGBoost and Qwen3 students, and Qwen3 zero-shot results (the Ditto rows are in the Table 2 file) |
| `table6_direct_teachers.csv` | Zero-shot teacher F1 of three runs, computed from the per-pair predictions in `table6_direct_teachers/` |
| `table7_labeling_costs.csv` | GPT-5.2 tokens and cost per training set, and AL-Ditto committee training hours |
| `table8_inference_time.csv` | Inference time per 1,000 pairs, per matcher and benchmark |
| `table9_composition.csv` | Training-set composition for all eleven benchmarks, per construction run |
| `table10_hard_pair_error_rates.csv` | Error rates on hard and easy test pairs for the teachers and five Ditto students |
| `parameter_sensitivity.csv` | Tests of the pair selection parameters at 1,000 and 2,000 labels on five benchmarks |
| `prompt_variants.csv` | Label F1 of the standard prompt and the three alternative prompts on 5,000 pairs per benchmark |
| `confidence_filtering.csv` | Ditto students trained with and without the pairs that have a teacher confidence below 0.9 |
| `confidence_calibration.csv` | Share of teacher labels that disagree with the benchmark, per confidence range |

The human audit of Table 11 is in [`../error_anlysis/`](../error_anlysis/).

## Columns

- `prompt` (Table 2): `standard`, or `use_case` for the GeoER-SG prompt that states the match definition.
- `construction_run`: 1 to 3, the repeated construction of the training set. Run 1 is the set used in Table 5 and Figure 2.
- `seed`: student training seed. The seeds differ between some cells.
- `f1`: test F1 of the run. The budget curves of GeoER-SG, OpenSanctions Persons, and MusicBrainz 20K are stored with two decimals.
- `n_train`, `positives`: number of training pairs and of matches among them.
- `training_file`: path of the training set in this repository.
- `reported_mean`, `reported_sd`: mean and sample SD. For the four selection strategies in Table 2, both are taken over the means of the three construction runs, otherwise over the student seeds.
- `note`: deviations of a run from the standard setup.

## Notes

- **Table 7:** every teacher call is charged at standard rates. `usage` says whether the token usage was recorded or partly estimated.
- **Table 8:** local times are the mean of three passes after warm-up on one A40 GPU with six CPU threads, without model loading. Neural tokenization, output processing, and the extraction of the XGBoost test features are included. Ditto uses batch size 64 in 32-bit precision, Qwen3 batch size 1 in 16-bit precision with greedy decoding. API times are complete passes over each test set with ten concurrent workers: one for GPT-5.2 (OpenAI API), two for Qwen 3.6 Plus and Kimi K2.6 (OpenRouter). Table 8 averages the runs of a benchmark and then the eight benchmarks.
- **Table 9:** `scripts/compute_composition.py` computes the rows of the eight product and literature benchmarks from the released files. `tau_p` and `tau_n` are the similarity thresholds for hard matches and hard non-matches.
- **Table 10:** `error_rate` is in percent. For matches it is the share of missed matches, for non-matches the share of false matches. `runs` is the number of student or teacher runs behind the mean. Rates for Qwen 3.6 Plus and Kimi K2.6 exist for the eight product and literature benchmarks.
- **`parameter_sensitivity.csv`:** one parameter changes at a time, and `default_setting` marks the setting of the paper. `initial_matches` is the number of matches in the initial labeled set. The tests use their own training sets, not those of Figure 2. AL-Ditto switches from the feature-based committee to the Ditto committee after 500 labels in these tests, and only after more than 1,000 labels in the Figure 2 sets of Abt-Buy, WDC Products, DBLP-Scholar, and GeoER-SG. The F1 at 1,000 labels therefore differs from Figure 2, most on GeoER-SG.
