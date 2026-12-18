# Usage: python scripts/independent_check.py data/raw outputs/tables
"""Independent re-computation of every reported number. Does NOT import qcoverage.

Different methods on purpose: F1 by hand from counts, F_comb by Monte Carlo
simulation (not the closed formula), bootstrap and permutations with other seeds.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(sys.argv[1])
OUT = Path(sys.argv[2])                     # qcoverage outputs/tables to compare against
ITEMS = range(1, 12)
SHOTS = {"zero_shot": 0, "three_shot": 3, "six_shot": 6}
rng = np.random.default_rng(987654)


def find(pattern):
    hits = [p for p in RAW.rglob(pattern) if "__MACOSX" not in p.parts]
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


def read(p):
    d = pd.read_excel(p) if p.suffix == ".xlsx" else pd.read_csv(p)
    return d.dropna(how="all")


# ---- posts, users, dates ----------------------------------------------------------
pers = pd.read_csv(find("stage1_personal_experience_only.csv"))
pers["len"] = pers.Post_Content.astype(str).str.len()
pers = pers.sort_values("len", ascending=False).drop_duplicates("Post_ID").sort_index()
pers["t"] = pd.to_datetime(pers.Date + " " + pers.Time, format="mixed")
posts = pers.Post_ID.tolist()
user = dict(zip(pers.Post_ID, pers.User_ID))
print(f"posts {len(posts)}, users {pers.User_ID.nunique()}")


# ---- labels -------------------------------------------------------------------------
def labels(item, shots):
    d = pd.read_csv(find(f"Q{item}{shots}_results.csv"))
    d["len"] = d.Post_Content.astype(str).str.len()
    d = d.sort_values("len", ascending=False).drop_duplicates("Post_ID").set_index("Post_ID")
    lab = d.Related_Question_Label.str.strip().str.lower()
    for pid in lab.index[lab == "unclear"]:
        m = re.search(r"answer\s*:?\s*(?:1\s*[.)]\s*)?(unrelated|related)\b",
                      str(d.at[pid, "Explanation"]), re.IGNORECASE)
        lab[pid] = m.group(1).lower() if m else "unrelated"
    assert set(lab) <= {"related", "unrelated"}
    return (lab == "related").astype(int).reindex(posts)


A = {c: pd.DataFrame({f"Q{i}": labels(i, s) for i in ITEMS}) for c, s in SHOTS.items()}
for mat in A.values():
    assert mat.notna().all().all()

report = []


def compare(name, mine, theirs, tol):
    ok = abs(mine - theirs) <= max(tol, 1e-6)   # tables are saved with 6 decimals
    report.append((name, round(float(mine), 4), round(float(theirs), 4), ok))


# ---- Task 1 / Task 2 ----------------------------------------------------------------
t1 = pd.read_csv(OUT / "task1_item_coverage.csv").set_index("item")
t2 = pd.read_csv(OUT / "task2_entropy.csv").set_index("config")
for c in SHOTS:
    cov = A[c].mean()
    for it in cov.index:
        compare(f"coverage {c} {it}", cov[it], t1.at[it, c], 1e-9)
    p = cov / cov.sum()
    H = -(p * np.log(p)).sum() / np.log(11)
    compare(f"entropy {c}", H, t2.at[c, "normalized_entropy"], 1e-9)
    compare(f"global coverage {c}", A[c].values.mean(), t2.at[c, "global_coverage"], 1e-9)
    usr = A[c].groupby(pd.Series(posts).map(user).values).max().mean(axis=1)
    s = pd.read_csv(OUT / "task1_coverage_summary.csv").set_index("config")
    compare(f"mean user coverage {c}", usr.mean(), s.at[c, "mean_user_coverage"], 1e-9)

# ---- revised Table 4: F1 by hand ------------------------------------------------------
t4 = pd.read_csv(OUT / "table4_revised.csv").set_index(["item", "config"])
for i in ITEMS:
    h = read(find(f"Q{i}_Human_Label*")).set_index("Post_ID")
    y = (h.True_Label.str.strip().str.lower() == "related").astype(int)
    for c in SHOTS:
        p = A[c].set_index(pd.Index(posts))[f"Q{i}"].loc[y.index]
        tp = int(((y == 1) & (p == 1)).sum())
        fp = int(((y == 0) & (p == 1)).sum())
        fn = int(((y == 1) & (p == 0)).sum())
        tn = int(((y == 0) & (p == 0)).sum())
        n = tp + fp + fn + tn
        compare(f"accuracy Q{i} {c}", (tp + tn) / n, t4.at[(f"Q{i}", c), "accuracy"], 1e-9)
        if y.sum() >= 5:
            f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            po, pe = (tp + tn) / n, ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
            compare(f"F1-related Q{i} {c}", f1, t4.at[(f"Q{i}", c), "f1_related"], 1e-9)
            compare(f"kappa Q{i} {c}", (po - pe) / (1 - pe), t4.at[(f"Q{i}", c), "kappa"], 1e-9)

# ---- Task 4: bootstrap with another seed (agreement within Monte Carlo error) ----------
ci = pd.read_csv(OUT / "task4_summary_ci.csv").set_index(["config", "statistic"])
users = pers.User_ID.unique()
for c in SHOTS:
    df = A[c].assign(u=pd.Series(posts).map(user).values)
    r = df.groupby("u").sum()
    n_u = df.groupby("u").size()
    cg = []
    for _ in range(2000):
        pick = rng.choice(users, len(users))
        cg.append(r.loc[pick].values.sum() / (11 * n_u.loc[pick].sum()))
    lo, hi = np.percentile(cg, [2.5, 97.5])
    compare(f"C_G CI low {c}", lo, ci.at[(c, "C_G"), "ci_low"], 0.004)
    compare(f"C_G CI high {c}", hi, ci.at[(c, "C_G"), "ci_high"], 0.004)

# ---- Task 3: F_comb by SIMULATION, F_ind, F_emp, permutation test ----------------------
for c in SHOTS:
    df = A[c].assign(u=pd.Series(posts).map(user).values,
                     t=pd.Series(posts).map(dict(zip(pers.Post_ID, pers.t))).values,
                     pid=posts)
    df = df.sort_values(["u", "t", "pid"])
    hist = [g[[f"Q{i}" for i in ITEMS]].to_numpy() for _, g in df.groupby("u") if len(g) >= 5]
    sim = np.zeros(6)
    ind = np.zeros(6)
    emp = np.zeros(6)
    for h in hist:
        n = len(h)
        for k in range(1, 6):
            draws = np.array([rng.permutation(n)[:k] for _ in range(400)])
            sim[k] += h[draws].max(axis=1).mean()
            ind[k] += (1 - (1 - h.mean(axis=0)) ** k).mean()
            emp[k] += h[:k].max(axis=0).mean()
    sim, ind, emp = sim / len(hist), ind / len(hist), emp / len(hist)
    cur = pd.read_csv(OUT / f"task3_curves_{c}.csv").set_index("k")
    for k in range(1, 6):
        compare(f"F_comb k={k} {c} (simulated)", sim[k], cur.at[k, "F_comb"], 0.004)
        compare(f"F_ind k={k} {c}", ind[k], cur.at[k, "F_ind"], 1e-9)
        compare(f"F_emp k={k} {c}", emp[k], cur.at[k, "F_emp"], 1e-9)
    compare(f"cohort size {c}", len(hist), cur["cohort_size"].iloc[0], 0)
    base = sim[1:]
    t_obs = emp[1:].mean() - base.mean()
    null = []
    for _ in range(500):
        tot = 0.0
        for h in hist:
            o = rng.permutation(len(h))
            tot += np.maximum.accumulate(h[o][:5], axis=0).mean(axis=1).mean()
        null.append(tot / len(hist) - base.mean())
    p = (1 + np.sum(np.abs(null) >= abs(t_obs))) / 501
    pt = pd.read_csv(OUT / "task3_permutation_test.csv").set_index("config")
    compare(f"permutation T {c}", t_obs, pt.at[c, "T_observed"], 0.003)
    report.append((f"permutation p {c}", round(p, 4), round(pt.at[c, "p_value"], 4),
                   (p < 0.05) == (pt.at[c, "p_value"] < 0.05)))

r = pd.DataFrame(report, columns=["quantity", "independent", "pipeline", "agree"])
print(r.groupby(r.quantity.str.split().str[0])["agree"].agg(["sum", "count"]))
print(f"\nTOTAL: {int(r.agree.sum())} of {len(r)} quantities agree")
if not r.agree.all():
    print(r[~r.agree].to_string(index=False))
r.to_csv("outputs/tables/independent_check_report.csv", index=False)
