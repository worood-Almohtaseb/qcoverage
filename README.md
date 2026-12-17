# qcoverage
[![CI](https://github.com/worood-Almohtaseb/qcoverage/actions/workflows/ci.yml/badge.svg)](https://github.com/worood-Almohtaseb/qcoverage/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[![CI](https://github.com/worood-Almohtaseb/qcoverage/actions/workflows/ci.yml/badge.svg)](https://github.com/worood-Almohtaseb/qcoverage/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A mathematical framework for quantifying questionnaire coverage in social media,
applied to the Online Gambling Disorder Questionnaire (OGD-Q) on Reddit posts
labelled by a large language model.

The framework measures how much of a questionnaire the posts cover, how evenly the
items are covered, how coverage grows as more posts per user are read, and how
certain these estimates are. Every mathematical property stated in the paper is
checked by an automated test, and every table and figure is rebuilt from the input
files with one command.

## Quick start

```bash
pip install -e ".[dev]"        # or: docker build -t qcoverage .
make test                      # verification suite (synthetic data, no Reddit data needed)
make all                       # tests, then the full pipeline on data/raw/
```

`make test` runs on any machine. `make all` needs the input files described below,
which are not distributed (see "Data and privacy").

## Input files (`data/raw/`)

| File | Content |
|---|---|
| `stage1_all_results_with_labels.csv` | all 3,274 posts with the Stage 1 label (personal experience: yes/no) |
| `stage1_personal_experience_only.csv` | the 1,972 posts that passed Stage 1, with date and time |
| `Q{item}{shots}_results.csv` | Stage 2 LLM labels: item 1-11, shots 0/3/6 (e.g. `Q16` = Q1 6-shot, `Q113` = Q11 3-shot) |
| `Q{item}_Human_Label_new.csv` | human labels for the 210-post evaluation set |

File names, expected counts and all settings (seed, bootstrap size, cohort size) are in `config.yaml`.

## Pipeline

| Step | Command | Output (`outputs/tables/`) | Paper |
|---|---|---|---|
| 0 | `qcoverage audit` | `audit_report.md` | data contract (Sec. 2.6, Table 2) |
| 1 | `qcoverage evaluate` | `table4_revised.csv`, `table4_mcnemar.csv`, `table4_config_ranking.csv` | agreement with human labels (Table 3) |
| 2 | `qcoverage coverage` | `task1_coverage_summary.csv`, `task1_item_coverage.csv`, `user_coverage_*.csv` | Sec. 2.5.1-2.5.2, Figure 2 |
| 3 | `qcoverage entropy` | `task2_entropy.csv` | Sec. 2.5.3, Table 4 |
| 4 | `qcoverage bootstrap` | `task4_item_coverage_ci.csv`, `task4_summary_ci.csv`, `task4_config_differences.csv` | Sec. 2.5.6, Figure 3, Table 4 |
| 5 | `qcoverage models` | `task3_curves_*.csv`, `task3_per_item_*.csv`, `task3_saturation_*.csv`, `task3_permutation_test.csv` | Sec. 2.5.4-2.5.5, Figure 5, Table 5 |
| - | `make figures` | `outputs/figures/*.pdf` and `*.png` | Figures 1-5 |

`make figures` runs `qcoverage figures` together with `scripts/framework_figure_pipeline.py`
(Figure 1) and `scripts/fig4_cumulative_gaps.py` (Figure 4).
`make all` stops if the audit fails. `outputs/manifest.json` records package versions,
the seed, all settings and the SHA-256 fingerprint of every input file.

## Verification

| Claim | Test (`tests/`) | Method |
|---|---|---|
| Propositions 1-4: boundedness, boundary values, monotonicity, concavity | `test_models.py::test_P1..P4` | property-based, 500 random histories each |
| Lemma 2: closed-form marginal gain | `test_marginal_gain_closed_form` | property-based |
| Proposition 5: independent model <= exact model | `test_P5_*` | property-based + counter-example |
| Exact model = average over all subsets of size k | `test_closed_form_equals_subset_enumeration` | enumeration |
| Proposition 6: exact model = average over all reading orders | `test_P6_average_over_orderings` | enumeration of all n! orders |
| Proposition 7: expected posts until first coverage = (n+1)/(r+1) | `test_P7_*` | enumeration + property-based |
| Agreement with sampling | `test_monte_carlo_agrees_with_closed_form` | 200,000 draws, within 4 standard errors |
| Equivalence with the hypergeometric distribution | `test_hypergeometric_identity_with_scipy` | all n <= 24 |
| C_G = mean C_j = mean R_i; entropy bounds and scale invariance | `test_metrics.py` | property-based |
| Weighted recall equals accuracy (why positive-class metrics are used) | `test_weighted_recall_equals_accuracy` | unit |
| Invalid input is rejected | `test_data_contract.py` | unit |
| Full pipeline runs; results reproducible with a fixed seed | `test_pipeline.py` | end-to-end on synthetic data |

In addition, `scripts/independent_check.py` recomputes all 183 reported numbers without
using any code from the package (simulation instead of closed forms).

```bash
make lint                      # Ruff and mypy
python scripts/independent_check.py data/raw outputs/tables
```

## Data and privacy

Reddit post text is never committed: the whole `data/` folder is excluded by `.gitignore`.
The analyses use only post identifiers, pseudonymous user identifiers, timestamps and 0/1 labels.
Coverage matrices with randomised identifiers are available from the authors on reasonable request.

## Data provenance

The Stage 2 labelling script is `scripts/run_llm.py` (Mistral-7B-Instruct-v0.2, greedy decoding).
For four configurations, the labels were produced in two runs; the final input files combine them:

| File | Composition |
|---|---|
| `Q36_results.csv`, `Q40_results.csv`, `Q43_results.csv`, `Q46_results.csv` | posts 1-220 from the second run, posts 221-1,974 from the first run |
| `Q50_results.csv`, `Q53_results.csv`, `Q56_results.csv` | the second run |

The labels compared with the human annotation are the same labels used for all coverage analyses.

## Citation

If you use this software, please cite the paper and the software release
(GitHub's "Cite this repository" button uses `CITATION.cff`).

## License

MIT, see [LICENSE](LICENSE).
