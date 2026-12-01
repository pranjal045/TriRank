"""Phase 3 FROZEN score (selected by the pre-registered rule in explore/meta6.py, frozen 2026-11-20).
  SBA-3 ("shift-battery agreement"): terms k in {fda_b05, bat, bat_lowcon}; within each target's learner pool:
    t_k = probit(acc) for fda_b05 and bat_lowcon (clip [1e-3, 1-1e-3]); t_k = bat (already a mean probit)
    w_k = max(0, mean Spearman correlation of term k with the other two terms across the pool's learners)
    score = sum_k w_k * zscore(t_k)
  No target data, no labels from the target, no fitted weights.
Usage: [BASE=dir] python tools/eval_p3.py <dataset>   (paired bootstrap B=2000 vs baselines)"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import spearmanr, norm, rankdata
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from final_eval import line
TERMS = ["fda_b05", "bat", "bat_lowcon"]; PROBIT = {"fda_b05", "bat_lowcon"}
PSE = ["id_val_acc", "probe_acc", "loso_ncm", "fda_b50"]
def z(v): return (v - v.mean()) / (v.std() + 1e-9)
def sba3(R):
    T = {k: np.array([r[k] for r in R], float) for k in TERMS}
    T = {k: norm.ppf(np.clip(v, 1e-3, 1 - 1e-3)) if k in PROBIT else v for k, v in T.items()}
    C = np.corrcoef(np.array([rankdata(T[k]) for k in TERMS])); np.fill_diagonal(C, np.nan)
    w = np.clip(np.nan_to_num(np.nanmean(C, 1)), 0, None)
    return np.sum([wi * z(T[k]) for wi, k in zip(w, TERMS)], 0), w
def pse4c(R):
    Z = [z(norm.ppf(np.clip(np.array([r[k] for r in R], float), 1e-3, 1 - 1e-3))) for k in PSE] + [z(np.array([r["ccka"] for r in R], float))]
    return np.mean(Z, 0)
if __name__ == "__main__":
    ds = sys.argv[1]
    rows = [r for r in E.load(os.path.expanduser(os.environ.get("BASE", "~/ace/results/metrics")), ds) if all(k in r for k in TERMS + PSE + ["ccka", "stamp"])]
    T = sorted(set(r["target"] for r in rows))
    print(ds, len(rows), "learners", {t: sum(r["target"] == t for r in rows) for t in T})
    for t in T:
        R = [r for r in rows if r["target"] == t]; s, w = sba3(R); p = pse4c(R)
        for r, a, b in zip(R, s, p): r["sba3"] = float(a); r["pse4c"] = float(b)
        print(f"  {t}: weights " + " ".join(f"{k}={x:.2f}" for k, x in zip(TERMS, w)))
    base = [b for b in ["id_val_acc", "pse4c", "stamp", "xstamp", "probe_acc", "loso_ncm", "bat", "fda_b05", "ccka", "atc_ref", "doc_ref"] if all(b in r for r in rows)]
    print("mean rho / per-target:")
    for k in ["sba3"] + base:
        per = [spearmanr([r[k] for r in rows if r["target"] == t], [r["ood_acc"] for r in rows if r["target"] == t])[0] for t in T]
        print(f"  {k:12s} {np.mean(per):.3f}  " + " ".join(f"{p:.3f}" for p in per))
    print("== sba3 ==")
    for b in base:
        line(rows, "sba3", b, T, ds[:6])
