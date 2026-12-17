# qcoverage

A mathematical framework for quantifying questionnaire coverage in social media,
applied to the Online Gambling Disorder Questionnaire (OGD-Q) on Reddit posts.

Every mathematical property stated in the manuscript is checked by an automated
test, and every table and figure is rebuilt from the raw files with one command.

## Quick start

```bash
pip install -e ".[dev]"        # or: docker build -t qcoverage .
# put the CSV files in data/raw/ (see "Input files")
make test                      # verification suite
make all                       # tests, then the full pipeline
```

Partial run while files are still arriving: `python -m qcoverage all --items 1 2 3`

## Input files (`data/raw/`)

| File | Content |
|---|---|
| `stage1_all_results_with_labels.csv` | all 3,274 posts with the Stage 1 Yes/No label |
| `stage1_personal_experience_only.csv` | posts that passed Stage 1 (with Date, Time) |
| `Q{item}{shots}_results.csv` | LLM labels: item 1-11, shots 0/3/6 (e.g. `Q16` = Q1 6-shot, `Q113` = Q11 3-shot) |
| `Q{item}_Human_Label_new.csv` | human labels for the 210-post evaluation set |

File names and expected counts are set in `config.yaml`.

## Pipeline

| Step | Command | Output (`outputs/tables/`) | Manuscript |
|---|---|---|---|
| 0 | `qcoverage audit` | `audit_report.md`, `audit_table3_reproduction.csv` | data contract, Sec. 2.7 |
| 1 | `qcoverage evaluate` | `table4_revised.csv`, `table4_mcnemar.csv`, `table4_config_ranking.csv` | revised Table 4 |
| 2 | `qcoverage coverage` | `task1_coverage_summary.csv`, `task1_item_coverage.csv`, `user_coverage_*.csv` | Sec. 2.5.1-2.5.2 |
| 3 | `qcoverage entropy` | `task2_entropy.csv` | Sec. 2.5.3 |
| 4 | `qcoverage bootstrap` | `task4_item_coverage_ci.csv`, `task4_summary_ci.csv`, `task4_config_differences.csv` | Sec. 2.5.6 |
| 5 | `qcoverage models` | `task3_curves_*.csv`, `task3_per_item_*.csv`, `task3_full_history_*.csv`, `task3_permutation_test.csv` | Sec. 2.5.4-2.5.5 |
| - | `qcoverage figures` | `outputs/figures/*.png|pdf` | figures |

`all` stops if the audit fails. `outputs/manifest.json` records package versions,
seed, settings and the SHA-256 hash of every input file.

## Verification (what the tests prove numerically)

| Claim | Test (`tests/`) | Method |
|---|---|---|
| P1 boundedness, P2 boundaries, P3 monotonicity, P4 concavity | `test_models.py::test_P1..P4` | property-based, 500 random histories each |
| Closed-form marginal gain used in the proofs | `test_marginal_gain_closed_form` | property-based |
| P5 independent model <= exact model | `test_P5_*` | property-based + counter-example |
| Closed form = exact expectation | `test_closed_form_equals_subset_enumeration` | enumeration of all subsets |
| P6 exact model = random-order average of chronological curve | `test_P6_average_over_orderings` | enumeration of all n! orderings |
| Agreement with simulation | `test_monte_carlo_agrees_with_closed_form` | 200,000 draws, within 4 SE |
| Equivalence with the hypergeometric distribution | `test_hypergeometric_identity_with_scipy` | all n <= 24 |
| C_G = mean C_j = mean R_i; entropy bounds and scale invariance | `test_metrics.py` | property-based |
| Weighted recall = accuracy (explains original Table 4) | `test_weighted_recall_equals_accuracy` | unit |
| Bad input is rejected | `test_data_contract.py`, `test_missing_file_fails_contract` | unit |
| Full pipeline runs; results reproducible with fixed seed | `test_pipeline.py` | end-to-end on synthetic data |

## Data and privacy

Raw Reddit text is never committed (`.gitignore`). Analyses use only post IDs,
pseudonymous user IDs, timestamps and 0/1 labels.

## Data provenance (final input set)

The first 220 posts of some runs were produced in separate `...Dec_results.csv` files.
The final inputs combine them as follows (originals kept in `data/superseded/`):

| File | Composition |
|---|---|
| `Q40_results.csv` | `Q40Dec` (posts 1-220) + original run (posts 221-1974) |
| `Q43_results.csv` | `Q43Dec` (posts 1-220) + original run (posts 221-1974) |
| `Q46_results.csv` | `Q46Dec` (posts 1-220) + original run (posts 221-1974) |
| `Q36_results.csv` | `Q36Dec` (posts 1-220) + original run (posts 221-1974) |
| `Q50/Q53/Q56_results.csv` | the `v2` runs |

Rule: the labels evaluated against the human annotation are the same labels used for coverage.
