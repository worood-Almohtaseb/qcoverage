"""End-to-end test of the full pipeline on synthetic files with the real schema.

Runs without the private Reddit data, so continuous integration can execute it.
"""

import json

import numpy as np
import pandas as pd
import yaml

from qcoverage.cli import main

ITEMS, CONFIGS = [1, 2, 3], {"zero_shot": 0, "three_shot": 3, "six_shot": 6}


def make_data(tmp_path, n_users=20, seed=0):
    rng = np.random.default_rng(seed)
    raw = tmp_path / "data"
    raw.mkdir()
    rows = []
    for u in range(n_users):
        for i in range(int(rng.integers(3, 10))):
            rows.append({"Post_ID": f"p{u}_{i}", "User_ID": f"user{u:02d}",
                         "Date": f"{1 + i % 12}/{1 + u % 28}/2024", "Time": f"{i}:00:00",
                         "Post_Content": "text " * int(rng.integers(1, 30))})
    pers = pd.DataFrame(rows)
    pers["Personal_Experience_Label"] = "Yes"
    other = pers.head(10).assign(Post_ID=lambda d: d.Post_ID + "x", Personal_Experience_Label="No")
    pd.concat([pers, other]).to_csv(raw / "s1_all.csv", index=False)
    pers.to_csv(raw / "s1_pers.csv", index=False)
    for it in ITEMS:
        for shots in CONFIGS.values():
            lab = np.where(rng.random(len(pers)) < 0.2 + 0.05 * it, "related", "unrelated")
            pers.assign(Related_Question_Label=lab, Explanation="e").to_csv(
                raw / f"Q{it}{shots}_results.csv", index=False)
        h = pers.head(30).assign(True_Label=np.where(rng.random(30) < 0.3, "related", "unrelated"))
        h.to_csv(raw / f"Q{it}_Human_Label_new.csv", index=False)

    cfg = {
        "data_dir": "data", "output_dir": "out", "stage1_all": "s1_all.csv",
        "stage1_personal": "s1_pers.csv", "prediction_pattern": "Q{item}{shots}_results.csv",
        "human_pattern": "Q{item}_Human_Label_new.csv", "items": ITEMS, "configs": CONFIGS,
        "duplicate_policy": "keep_longest",
        "expected": {"n_posts_stage1_all": len(pers) + 10, "n_users_stage1_all": n_users,
                     "n_posts_personal_raw": len(pers), "n_users_personal": n_users,
                     "n_human_posts_per_item": 30},
        "seed": 1, "bootstrap_B": 200, "k_max": 3, "n_permutations": 100,
        "paper_table3": {c: [0, 0, 0] for c in CONFIGS},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_full_pipeline_runs_and_writes_outputs(tmp_path):
    cfg = make_data(tmp_path)
    # Table 3 reference is deliberately wrong, so `all` must stop at the audit
    assert main(["all", "--config", str(cfg)]) == 1
    for step in ["evaluate", "coverage", "entropy", "bootstrap", "models", "figures"]:
        assert main([step, "--config", str(cfg)]) == 0
    out = tmp_path / "out"
    for name in ["table4_revised", "task1_coverage_summary", "task2_entropy",
                 "task4_item_coverage_ci", "task3_curves_six_shot", "task3_permutation_test"]:
        assert (out / "tables" / f"{name}.csv").exists(), name
    for fig in ["fig1_items_per_post_user", "fig2_item_coverage_ci", "fig3_cumulative_models",
                "fig4_per_item_curves_six_shot"]:
        assert (out / "figures" / f"{fig}.pdf").exists(), fig
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["seed"] == 1 and len(manifest["input_sha256"]) == 2 + 9 + 3


def test_results_are_reproducible(tmp_path):
    cfg = make_data(tmp_path)
    main(["models", "--config", str(cfg)])
    first = pd.read_csv(tmp_path / "out" / "tables" / "task3_permutation_test.csv")
    main(["models", "--config", str(cfg)])
    second = pd.read_csv(tmp_path / "out" / "tables" / "task3_permutation_test.csv")
    pd.testing.assert_frame_equal(first, second)


def test_missing_file_fails_contract(tmp_path):
    cfg = make_data(tmp_path)
    (tmp_path / "data" / "Q26_results.csv").unlink()
    assert main(["coverage", "--config", str(cfg)]) == 2
