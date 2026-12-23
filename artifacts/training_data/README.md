# Training Data

The machine-labeled training sets behind Tables 2 to 5, Table 9, and Figure 2 of the paper, laid out as:

```text
{benchmark}/{teacher}/{method}/{benchmark}_train.json.gz
{benchmark}/gpt-5.2/repeated_runs/{run2,run3}/{method}/{benchmark}_train.json.gz
{benchmark}/gpt-5.2/learning_curve/{method}/{benchmark}_N{budget}_train.json.gz
```

[`MANIFEST.csv`](MANIFEST.csv) lists every file with its row count, number of positives, SHA256 checksum, and the paper tables it belongs to.

For each of the four selection strategies, the training set was constructed three times. The first run is in the method directory, the other two are in `repeated_runs/`.

## GeoER-SG, OpenSanctions Persons, and MusicBrainz 20K

For these three benchmarks, the files are named `{benchmark}_pairs.jsonl.gz` and hold only `pair_id` and `label`, not the records. A `pair_id` is `<left id>#<right id>`. The records come from the original sources:

| Benchmark | Source | Record ids |
|---|---|---|
| GeoER-SG | https://github.com/PasqualeTurin/Geo-ER, folder `osm_fsq/sin` | Written by `scripts/benchmarks/prepare_geoer.py` |
| OpenSanctions Persons | https://huggingface.co/datasets/sanctions-er-anon/opensanctions_pairs | `l_` or `r_` plus the first 24 hex digits of the SHA256 hash of the OpenSanctions entity id |
| MusicBrainz 20K | `musicbrainz-20-A01.csv.dapo`, https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution | `l_` or `r_` plus the zero-based row number in the file |

For GeoER-SG, `use_case_prompt/` holds the sets labeled with the prompt that states the match definition ([`../prompts/geoer_sg_use_case_prompt.txt`](../prompts/geoer_sg_use_case_prompt.txt)).

## Coverage

Number of benchmarks per teacher and method. The eight product and literature benchmarks are Abt-Buy, Walmart-Amazon, Dn7 Walmart-Amazon, WDC Products, billiger.de, DBLP-ACM, DBLP-Scholar, and Semi-HETER.

| Teacher | Similarity search | Core-set | AL-ML | AL-Ditto | Post-processing variants | Benchmark pairs relabeled |
|---|---|---|---|---|---|---|
| **GPT-5.2** | 11 | 11 | 11 | 11 | 5 variants × 8 | 11 |
| **Qwen 3.6 Plus** | | | | 8 | | |
| **Kimi K2.6** | | | | 8 | | |

Qwen 3.6 Plus and Kimi K2.6 label only the AL-Ditto setting, for the teacher comparison (Table 3). The post-processing variants start from the GPT-5.2 AL-Ditto sets (Table 4).

For billiger.de, the `*_5897` directories hold the 5,897-pair sets, the size of the benchmark training set.

`learning_curve/` holds the label budgets of Figure 2 for the eight product and literature benchmarks. Where a curve point has the size of a Table 2 set, it uses that set from the method directory, as listed in [`../../results/figure2_label_budget.csv`](../../results/figure2_label_budget.csv).

## Methods

| Method directory | Description | Table |
|---|---|---|
| `similarity_search` | Similarity-search pair selection, labeled by the teacher | 2, 5, 9 |
| `core_set` | Core-set selection (greedy k-center over the similarity features) | 2, 9 |
| `active_learning_ml` | Active learning with a feature-based committee (AL-ML) | 2, 5, 9 |
| `active_learning_ditto` | Active learning with a bagged Ditto committee (AL-Ditto) | 2, 3, 4, 5, 9 |
| `benchmark_pairs_relabeled` | The benchmark training pairs with GPT-5.2 labels instead of the original labels | 2 |
| `active_learning_ditto_relabel` | Every pair relabeled with GPT-5-mini and the conservative review prompt | 4 |
| `active_learning_ditto_relabel_drop` | Pairs whose review decision differs from the teacher label are dropped | 4 |
| `active_learning_ditto_closure_drop` | Positive bridge edges and negatives that contradict the match closure are dropped | 4 |
| `active_learning_ditto_closure_and_relabel` | Pairs flagged by both closure and relabel-drop are dropped | 4 |
| `active_learning_ditto_closure_or_relabel` | Pairs flagged by either closure or relabel-drop are dropped | 4 |
| `*_5897` (billiger.de) | 5,897-pair sets | 3, 4, 5 |
| `learning_curve/{method}` | Smaller label budgets of similarity search, AL-ML, and AL-Ditto | Fig. 2 |

The prompts are in [`../prompts/`](../prompts/).
