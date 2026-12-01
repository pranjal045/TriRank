"""Phase 4 FROZEN score (selected by the pre-registered rule in explore/meta7.py on the 5 seen datasets, frozen 2026-11-21).
  CSB-2 ("colour/contrast shift battery"): within each target's learner pool,
    score = mean( zscore(probit(bat_hue)), zscore(probit(bat_lowcon)) )
  bat_hue    = accuracy on <=500 source-val images per source domain after a 120-degree YIQ hue rotation (analyze5.py)
  bat_lowcon = same images, contrast x0.4 around the image mean
  probit clipped to [1e-3, 1-1e-3]. No target data, no fitted weights.
Usage: [BASE=dir] python tools/eval_p4.py <dataset> [n_targets n_per_target]   (paired bootstrap B=2000 vs baselines)"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import spearmanr, norm
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from final_eval import line
from eval_p3 import sba3, pse4c, TERMS as SBA_TERMS, PSE
TERMS = ["bat_hue", "bat_lowcon"]
def z(v): return (v - v.mean()) / (v.std() + 1e-9)
def csb2(R):
    return np.mean([z(norm.ppf(np.clip(np.array([r[k] for r in R], float), 1e-3, 1 - 1e-3))) for k in TERMS], 0)
if __name__ == "__main__":
    ds = sys.argv[1]
    need = TERMS + SBA_TERMS + PSE + ["ccka", "stamp"]
    rows = [r for r in E.load(os.path.expanduser(os.environ.get("BASE", "~/ace/results/metrics")), ds) if all(k in r for k in need)]
    T = sorted(set(r["target"] for r in rows))
    cnt = {t: sum(r["target"] == t for r in rows) for t in T}
    print(ds, len(rows), "learners", cnt)
    if len(sys.argv) > 3:
        nt, npt = int(sys.argv[2]), int(sys.argv[3])
        if len(T) != nt or any(c != npt for c in cnt.values()):
            raise SystemExit(f"REFUSED: incomplete pool {cnt} (need {nt} x {npt})")
    for t in T:
        R = [r for r in rows if r["target"] == t]
        for r, a, b, c in zip(R, csb2(R), sba3(R)[0], pse4c(R)):
            r["csb2"] = float(a); r["sba3"] = float(b); r["pse4c"] = float(c)
    base = [b for b in ["id_val_acc", "sba3", "pse4c", "stamp", "xstamp", "bat", "bat_hue", "bat_lowcon", "probe_acc",
                        "loso_ncm", "fda_b05", "ccka", "atc_ref", "doc_ref"] if all(b in r for r in rows)]
    print("mean rho / per-target:")
    for k in ["csb2"] + base:
        per = [spearmanr([r[k] for r in rows if r["target"] == t], [r["ood_acc"] for r in rows if r["target"] == t])[0] for t in T]
        print(f"  {k:12s} {np.mean(per):.3f}  " + " ".join(f"{p:.3f}" for p in per))
    print("== csb2 ==")
    for b in base:
        line(rows, "csb2", b, T, ds[:6])
