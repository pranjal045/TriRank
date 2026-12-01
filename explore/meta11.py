"""Phase 6 exploration: RELIABILITY-GATED LOSO (source-only, parameter-free).

The LOSO folds give a source-only estimate of how well ID accuracy ranks recipes under a REAL domain shift:
  rhat_T = mean over held-out sources s of Spearman( id_val_acc of fold run , acc on s ), over the 40 recipes.
Score  GL = rhat * z(probit ID) + (1 - rhat) * z(LOSO)   (rhat clipped to [0, 1]); variants listed below.
Usage: python explore/meta11.py terra iwildcam
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import norm, rankdata
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from final_eval import line
ALL = E.load(os.path.expanduser("~/ace/results/train"))


def pr(v): return norm.ppf(np.clip(np.asarray(v, float), 1e-3, 1 - 1e-3))
def z(v): v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-9)
def rho(a, b):
    c = np.corrcoef(rankdata(a), rankdata(b))[0, 1]; return 0.0 if not np.isfinite(c) else float(c)


for ds in sys.argv[1:]:
    rows = [r for r in ALL if r["dataset"] == ds]; T = sorted(set(r["target"] for r in rows))
    print(f"\n######## {ds}")
    print(f"{'target':8s} {'rhatID':>7s} {'rhatL1':>7s} | rho: {'ID':>6s} {'LOSO':>6s} {'RLID':>6s} {'GL':>6s} {'GL2':>6s} {'GATE':>6s}")
    for t in T:
        R = [r for r in rows if r["target"] == t]
        folds = {}
        for r in ALL:
            if r["dataset"] == f"{ds}_x{t}":
                folds.setdefault(r["target"], {})[(r["arch"], r["obj"])] = r
        keys = [(r["arch"], r["obj"]) for r in R]
        assert all(all(k in f for k in keys) for f in folds.values()) and len(folds) == len(T) - 1, (ds, t)
        # source-only reliability of ID under real shift
        rid = [rho([f[k]["id_val_acc"] for k in keys], [f[k]["ood_acc"] for k in keys]) for f in folds.values()]
        # source-only reliability of LOSO itself: other folds' held-out acc predicting this fold's held-out acc
        fl = list(folds.values())
        rl = [rho(np.mean([pr([g[k]["ood_acc"] for k in keys]) for j, g in enumerate(fl) if j != i], 0), [f[k]["ood_acc"] for k in keys])
              for i, f in enumerate(fl)]
        a, b = float(np.clip(np.mean(rid), 0, 1)), float(np.clip(np.mean(rl), 0, 1))
        L = np.mean([pr([f[k]["ood_acc"] for k in keys]) for f in fl], 0)
        zi, zl = z(pr([r["id_val_acc"] for r in R])), z(L)
        w2 = a / (a + b + 1e-9)
        for k, r in enumerate(R):
            r["rlid"] = float(zi[k] + zl[k]); r["gl"] = float(a * zi[k] + (1 - a) * zl[k])
            r["gl2"] = float(w2 * zi[k] + (1 - w2) * zl[k]); r["gate"] = float(zi[k] if a >= b else zl[k])
            r["rhat"] = a
        y = [r["ood_acc"] for r in R]
        cols = [rho([r["id_val_acc"] for r in R], y), rho(L, y)] + [rho([r[q] for r in R], y) for q in ("rlid", "gl", "gl2", "gate")]
        print(f"{t:8s} {a:7.3f} {b:7.3f} | rho: " + " ".join(f"{c:+6.3f}" for c in cols), flush=True)
    for q in ("rlid", "gl", "gl2", "gate"):
        line(rows, q, "id_val_acc", T, ds[:6])
