# Human Audit of Teacher Labels

To measure teacher-label quality, we reviewed 1,028 test pairs across five benchmarks: all 778 pairs where at least one teacher disagrees with the gold label, plus 25 gold-positive and 25 gold-negative controls per benchmark on which every teacher agrees with gold. Five ambiguous judgments are excluded from error-rate calculation.

## Annotations

`labelers/` holds one CSV per audited batch, named by benchmark (for example `test_teacher_audit__batch_01_test_abt_buy__v1_annotations.csv`). Each row is one reviewed pair:

| Column | Meaning |
|---|---|
| `benchmark` | Benchmark the pair comes from. |
| `pair_id` | Identifier of the reviewed record pair. |
| `human_decision` | The reviewer's label for the pair: `match`, `non_match`, or `ambiguous`. |

## Error rates

`labeler_error_rates.csv` reports inverse-probability-weighted population error estimates, not the unweighted share of audited pairs. [`sampling_manifest.csv`](sampling_manifest.csv) supplies the pair identities, strata, weights, and evaluated labels. A disagreement pair has weight 1; each control receives its positive/negative stratum population divided by the 25 sampled controls. Each rate is the weighted number of errors divided by the total weight of unambiguous judgments.

| Column | Meaning |
|---|---|
| `benchmark` | Benchmark name. |
| `n_annotated`, `n_total` | Number of pairs reviewed out of the sampled total. |
| `partial` | Whether the batch was only partially reviewed. |
| `Benchmark` | Error rate of the benchmark's own gold labels. |
| `gpt-5.2`, `qwen`, `kimi` | Error rate of each teacher model. |

## Two gold-label errors

In both pairs, the published label is `match`, while the audit and all three teachers say `non_match`. Both are in `sampling_manifest.csv`.

| | Abt-Buy, `abt_410#buy_645` | DBLP-Scholar, `dblp_746#scholar_11508` |
|---|---|---|
| Left record | apple 500gb time capsule wireless hard drive mb276lla, 299.0 | minimization of tree pattern queries, s amer-yahia , s cho , l lakshmanan , d srivastava, sigmod conference, 2001 |
| Right record | apple time capsule network hard drive mb277ll/a, 1tb type a usb, 439.0 | minimization of tree patterns queries, s flesca , f furfaro , e masciari, proceedings of the 29th vldb conf |
| Conflict | Capacity (500 GB and 1 TB) and model number (MB276LL/A and MB277LL/A) | Authors and venue |
