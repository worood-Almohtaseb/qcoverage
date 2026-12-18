"""Command-line entry point. One command per step; `all` runs the full pipeline.

    qcoverage audit      step 0: data contract + Table 3 reproduction
    qcoverage evaluate   step 1: revised Table 4, McNemar, choice of primary setup
    qcoverage coverage   step 2: Task 1 metrics
    qcoverage entropy    step 3: Task 2 entropy
    qcoverage bootstrap  step 4: Task 4 user-level bootstrap
    qcoverage models     step 5: Task 3 cumulative models + permutation test
    qcoverage figures    all figures
    qcoverage all        everything above, in order

Use --items 1 2 3 for a partial run while files are still arriving.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__, bootstrap, coverage, entropy, evaluation, figures, models
from .data import Config, ContractError, Dataset, load_config, load_dataset

# ---------- helpers ------------------------------------------------------------

def _out(cfg: Config, sub: str) -> Path:
    p = cfg.output_dir / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def _write(df: pd.DataFrame, cfg: Config, name: str) -> Path:
    path = _out(cfg, "tables") / f"{name}.csv"
    df.to_csv(path, index=False, float_format="%.6f")
    return path


def _users(ds: Dataset) -> pd.Series:
    return ds.meta["User_ID"]


# ---------- steps --------------------------------------------------------------

def step_audit(cfg: Config, ds: Dataset) -> bool:
    exp = cfg["expected"]
    checks: list[tuple[str, bool, str]] = []

    def check(name, ok, detail):
        checks.append((name, bool(ok), detail))

    s = ds.stage1_all
    check("Stage 1: total posts", len(s) == exp["n_posts_stage1_all"], f"{len(s)}")
    check("Stage 1: total users", s["User_ID"].nunique() == exp["n_users_stage1_all"],
          f"{s['User_ID'].nunique()}")
    n_yes = int(s["stage1"].sum())
    check("Stage 1: 'Yes' posts", n_yes == exp["n_posts_personal_raw"], f"{n_yes}")
    check("Stage 2: unique posts after de-duplication", True, f"{len(ds.meta)}")
    check("Stage 2: users", ds.meta["User_ID"].nunique() == exp["n_users_personal"],
          f"{ds.meta['User_ID'].nunique()}")

    for conf, A in ds.matrices.items():
        check(f"Matrix {conf}: binary, no missing", A.isin([0, 1]).all().all(),
              f"shape {A.shape}")

    if ds.human is not None:
        sizes = ds.human.notna().sum()
        check("Human labels: posts per item",
              (sizes == exp["n_human_posts_per_item"]).all(), sizes.to_dict().__repr__())
        sets = {c: frozenset(ds.human[c].dropna().index) for c in ds.human.columns}
        check("Human labels: same posts for every item", len(set(sets.values())) == 1,
              f"{len(set(sets.values()))} distinct post set(s)")
        ev_users = ds.meta.loc[ds.human.index, "User_ID"].nunique()
        check("Human labels: users in evaluation set", True, f"{ev_users}")

    # Table 3 reproduction: paper values are rounded percentages, allow +-1 point.
    # Uses the original answer parsing, so it checks the input files, not the parser.
    rows = []
    for conf, A in ds.matrices_original.items():
        paper = cfg["paper_table3"].get(conf)
        for item in A.columns:
            j = int(item[1:]) - 1
            ours = 100 * A[item].mean()
            ref = paper[j] if paper else np.nan
            rows.append({"config": conf, "item": item, "ours_pct": round(ours, 2),
                         "paper_pct": ref, "abs_diff": round(abs(ours - ref), 2),
                         "match": bool(abs(ours - ref) <= 1.0)})
    t3 = pd.DataFrame(rows)
    _write(t3, cfg, "audit_table3_reproduction")
    check("Table 3 reproduced (within rounding, +-1 point)", t3["match"].all(),
          f"{int(t3['match'].sum())}/{len(t3)} cells match")

    lines = ["# Step 0: data audit\n", f"Run: {datetime.now(timezone.utc).isoformat()}\n",
             "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {n} | {'PASS' if ok else 'FAIL'} | {d} |" for n, ok, d in checks]
    lines += ["", "## Notes", *[f"- {x}" for x in ds.log]]
    bad = t3[~t3["match"]]
    if len(bad):
        lines += ["", "## Table 3 cells that do not match", "```", bad.to_string(index=False), "```"]
    report = cfg.output_dir / "audit_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    passed = all(ok for _, ok, _ in checks)
    print(f"[audit] {'PASS' if passed else 'FAIL'}  -> {report}")
    for n, ok, d in checks:
        print(f"   {'ok ' if ok else 'XX '} {n}: {d}")
    return passed


def step_evaluate(cfg: Config, ds: Dataset) -> str:
    if ds.human is None:
        print("[evaluate] no human labels found; skipped")
        return "six_shot"
    res = evaluation.evaluate(ds.human, ds.matrices, _users(ds), cfg["bootstrap_B"], cfg["seed"],
                              cfg.raw.get("min_positives", 5))
    _write(res["table4"], cfg, "table4_revised")
    _write(res["mcnemar"], cfg, "table4_mcnemar")
    _write(res["ranking"].reset_index(), cfg, "table4_config_ranking")
    primary = evaluation.choose_primary(res["ranking"])
    print(f"[evaluate] primary configuration (highest mean related-class F1): {primary}")
    print(res["ranking"].round(3).to_string())
    return primary


def step_coverage(cfg: Config, ds: Dataset) -> None:
    rows, items = [], []
    for conf, A in ds.matrices.items():
        rows.append({"config": conf, **coverage.summary(A, _users(ds))})
        for it, c in zip(A.columns, coverage.item_coverage(A)):
            items.append({"config": conf, "item": it, "coverage": c})
        _write(coverage.user_coverage(A, _users(ds)).rename("C_u").rename_axis("user")
               .reset_index(), cfg, f"user_coverage_{conf}")
    _write(pd.DataFrame(rows), cfg, "task1_coverage_summary")
    _write(pd.DataFrame(items).pivot(index="item", columns="config", values="coverage")
           .reset_index(), cfg, "task1_item_coverage")
    print("[coverage] done")


def step_entropy(cfg: Config, ds: Dataset) -> None:
    rows = []
    for conf, A in ds.matrices.items():
        c = coverage.item_coverage(A)
        rows.append({"config": conf, "global_coverage": c.mean(), "min_coverage": c.min(),
                     "normalized_entropy": entropy.entropy_or_nan(c),
                     "effective_items": (len(c) ** entropy.entropy_or_nan(c)) if len(c) > 1 else float("nan"), "m": len(c)})
    df = pd.DataFrame(rows)
    _write(df, cfg, "task2_entropy")
    print("[entropy]\n" + df.round(4).to_string(index=False))


def step_bootstrap(cfg: Config, ds: Dataset) -> dict:
    res = bootstrap.run(ds.matrices, _users(ds), cfg["bootstrap_B"], cfg["seed"])
    _write(res["items"], cfg, "task4_item_coverage_ci")
    _write(res["summary"], cfg, "task4_summary_ci")
    _write(res["differences"], cfg, "task4_config_differences")
    print(f"[bootstrap] B={res['B']} over {res['n_users']} users")
    return res


def step_models(cfg: Config, ds: Dataset) -> dict:
    out = {}
    k = cfg["k_max"]
    perm_rows = []
    for conf, A in ds.matrices.items():
        r = models.cohort_curves(A, ds.meta, k)
        _write(r["curves"].assign(cohort_size=r["cohort_size"]), cfg, f"task3_curves_{conf}")
        _write(r["per_item"], cfg, f"task3_per_item_{conf}")
        full = models.full_history_curves(A, ds.meta)
        _write(full, cfg, f"task3_full_history_{conf}")
        _write(models.saturation_summary(full, k), cfg, f"task3_saturation_{conf}")
        _write(models.posts_needed(A, ds.meta), cfg, f"task3_posts_needed_{conf}")
        pt = models.permutation_test(A, ds.meta, k, cfg["n_permutations"], cfg["seed"])
        perm_rows.append({"config": conf, **pt})
        out[conf] = r
        print(f"[models] {conf}: cohort {r['cohort_size']} users, "
              f"F_comb({k})={r['curves']['F_comb'].iloc[-1]:.3f}, permutation p={pt['p_value']:.3f}")
    _write(pd.DataFrame(perm_rows), cfg, "task3_permutation_test")
    return out


def step_figures(cfg: Config, ds: Dataset, boot: dict | None, mods: dict | None,
                 primary: str | None = None) -> None:
    fdir = _out(cfg, "figures")
    figures.items_per_post_and_user(ds.matrices, _users(ds), fdir)
    boot = boot or step_bootstrap(cfg, ds)
    figures.item_coverage_ci(boot["items"], fdir)
    mods = mods or step_models(cfg, ds)
    figures.cumulative_models(mods, fdir)
    primary = primary if primary in mods else ("six_shot" if "six_shot" in mods else next(iter(mods)))
    figures.per_item_curves(mods[primary]["per_item"], fdir, primary)
    print(f"[figures] written to {fdir}")


def write_manifest(cfg: Config, ds: Dataset, items: list[int], primary: str | None) -> None:
    import matplotlib
    import scipy
    import sklearn
    manifest = {
        "qcoverage_version": __version__,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "packages": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
                     "matplotlib": matplotlib.__version__},
        "seed": cfg["seed"], "bootstrap_B": cfg["bootstrap_B"], "k_max": cfg["k_max"],
        "n_permutations": cfg["n_permutations"], "items": items,
        "primary_configuration": primary,
        "input_sha256": ds.hashes, "data_notes": ds.log,
    }
    path = cfg.output_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[manifest] {path}")


# ---------- main ----------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qcoverage", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["audit", "evaluate", "coverage", "entropy", "bootstrap",
                                     "models", "figures", "all"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--items", type=int, nargs="+", help="subset of items for a partial run")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    items = args.items or cfg.items
    try:
        ds = load_dataset(cfg, items)
    except ContractError as e:
        print(f"[data contract] FAILED: {e}", file=sys.stderr)
        return 2
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    primary = None
    if args.step in ("audit", "all"):
        ok = step_audit(cfg, ds)
        if args.step == "all" and not ok:
            print("Audit failed: fix the data before running the analyses.", file=sys.stderr)
            return 1
    if args.step in ("evaluate", "all"):
        primary = step_evaluate(cfg, ds)
    if args.step in ("coverage", "all"):
        step_coverage(cfg, ds)
    if args.step in ("entropy", "all"):
        step_entropy(cfg, ds)
    boot = step_bootstrap(cfg, ds) if args.step in ("bootstrap", "all") else None
    mods = step_models(cfg, ds) if args.step in ("models", "all") else None
    if args.step in ("figures", "all"):
        step_figures(cfg, ds, boot, mods, primary)
    write_manifest(cfg, ds, items, primary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
