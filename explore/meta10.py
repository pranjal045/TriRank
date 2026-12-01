"""Phase 6 exploration: LOSO-RETRAIN score (DomainBed leave-one-domain-out validation, used as an OOD-RANK predictor).

For target T and learner recipe (arch, obj): retrain the same recipe on T's sources minus s, test on s (results under
dataset '<ds>_x<T>'). The score is the mean over held-out sources s of probit(acc on s). The target is never used.
Usage: python explore/meta10.py iwildcam [terra ...]   (a dataset is skipped if its LOSO runs are incomplete)
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import norm, rankdata
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from final_eval import line
from eval_p4 import csb2
R0 = os.path.expanduser("~/ace/results/train")
ALL = E.load(R0)


def pr(v): return norm.ppf(np.clip(np.asarray(v, float), 1e-3, 1 - 1e-3))
def z(v): v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-9)
def rho(a, b):
    c = np.corrcoef(rankdata(a), rankdata(b))[0, 1]; return 0.0 if not np.isfinite(c) else float(c)


pooled = []
for ds in sys.argv[1:]:
    rows = [r for r in ALL if r["dataset"] == ds]
    T = sorted(set(r["target"] for r in rows)); K = len(T)
    lo = {}
    for r in ALL:
        if r["dataset"].startswith(ds + "_x"):
            lo.setdefault((r["dataset"][len(ds) + 2:], r["arch"], r["obj"]), []).append(r)
    ok = [r for r in rows if len(lo.get((r["target"], r["arch"], r["obj"]), [])) == K - 1]
    print(f"\n######## {ds}: {len(rows)} learners, {len(ok)} with complete LOSO ({K-1} folds)", flush=True)
    if len(ok) < len(rows):
        print("incomplete -> skipped"); continue
    for r in rows:
        L = lo[(r["target"], r["arch"], r["obj"])]
        a = pr([x["ood_acc"] for x in L]); v = pr([x["id_val_acc"] for x in L])
        r["rt_loso"] = float(a.mean()); r["rt_min"] = float(a.min()); r["rt_gap"] = float((a - v).mean())
        r["rt_idv"] = float(v.mean())
    for t in T:
        R = [r for r in rows if r["target"] == t]
        if all("bat_hue" in r and "bat_lowcon" in r for r in R):
            for r, s in zip(R, csb2(R)): r["csb2"] = float(s)
        zl, zi = z([r["rt_loso"] for r in R]), z(pr([r["id_val_acc"] for r in R]))
        zg = z([r["rt_gap"] for r in R])
        for k, r in enumerate(R):
            r["rt_plus_id"] = float(zl[k] + zi[k]); r["id_plus_gap"] = float(zi[k] + zg[k])
            r["rt_plus_csb2"] = float(zl[k] + r.get("csb2", 0.0))
    keys = ["id_val_acc", "csb2", "rt_loso", "rt_min", "rt_gap", "rt_idv", "rt_plus_id", "id_plus_gap", "rt_plus_csb2"]
    print("per-target rho:")
    for t in T:
        R = [r for r in rows if r["target"] == t]
        print(f"  {t:12s} " + " ".join(f"{k}={rho([r.get(k, 0) for r in R], [r['ood_acc'] for r in R]):+.3f}" for k in keys))
    print("mean:       " + " ".join(f"{k}={np.mean([rho([r.get(k, 0) for r in rows if r['target'] == t], [r['ood_acc'] for r in rows if r['target'] == t]) for t in T]):+.3f}" for k in keys))
    for k in keys[1:]:
        line(rows, k, "id_val_acc", T, ds[:6])
    for k in ("rt_loso", "rt_plus_id"):
        line(rows, k, "csb2", T, ds[:6])
    pooled += [(ds, t, r) for r in rows for t in [r["target"]]]
