"""Proxy-Shift Ensemble (PSE) evaluation.  python tools/eval_pse.py <dataset> [variant]
PSE score of a learner (within each target's pool): mean of within-target z-scores of
  probit(ID val acc), probit(style-probe acc), probit(LOSO-NCM acc), probit(FDA beta=.5 acc)   [PSE-4]
  (+ z(ccka))                                                                                    [PSE-4c]
  (+ z(ccka) + z(dom_inv))                                                                       [PSE-4cd]
No weights are fitted. Paired bootstrap (B=2000) vs baselines; H_P2: frozen variant beats ID accuracy (CI > 0).
"""
import os, sys
import numpy as np
from scipy.stats import spearmanr, norm
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from final_eval import line
ACC = ["id_val_acc", "probe_acc", "loso_ncm", "fda_b50"]
VARIANTS = {"pse4": ACC, "pse4c": ACC + ["ccka"], "pse4cd": ACC + ["ccka", "dom_inv"], "s2": ["ccka", "probe_acc"]}
ds = sys.argv[1]; only = sys.argv[2:] or list(VARIANTS)
need = sorted(set(sum((VARIANTS[v] for v in only), [])))
rows = [r for r in E.load(os.path.expanduser(os.environ.get("BASE", "~/ace/results/metrics")), ds) if all(k in r for k in need)]
T = sorted(set(r["target"] for r in rows))
print(ds, len(rows), "learners", {t: sum(r["target"] == t for r in rows) for t in T})
tf = lambda k, v: norm.ppf(np.clip(v, 1e-3, 1 - 1e-3)) if k in ACC else v
for t in T:
    R = [r for r in rows if r["target"] == t]
    Z = {k: tf(k, np.array([r[k] for r in R], float)) for k in need}
    Z = {k: (v - v.mean()) / (v.std() + 1e-9) for k, v in Z.items()}
    for v in only:
        s = np.mean([Z[k] for k in VARIANTS[v]], 0)
        for r, x in zip(R, s): r[v] = float(x)
base = [b for b in ["id_val_acc", "probe_acc", "loso_ncm", "stamp", "xstamp", "ccka", "dom_inv", "cka", "atc_ref", "doc_ref"]
        if all(b in r for r in rows)]
print("mean rho / per-target:")
for k in only + base:
    per = [spearmanr([r[k] for r in rows if r["target"] == t], [r["ood_acc"] for r in rows if r["target"] == t])[0] for t in T]
    print(f"  {k:12s} {np.mean(per):.3f}  " + " ".join(f"{p:.3f}" for p in per))
for v in only:
    print(f"== {v} ==")
    for b in base:
        line(rows, v, b, T, ds[:6])
