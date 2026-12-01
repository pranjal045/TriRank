"""Explore multi-proxy combinations on PACS (dev). Fixed-weight probit averages + LOTO ridge."""
import os, sys, itertools
import numpy as np
from scipy.stats import spearmanr, norm
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eval_corr as E
ds = sys.argv[1] if len(sys.argv) > 1 else "pacs"
rows = [r for r in E.load(os.path.expanduser("~/ace/results/metrics"), ds) if "loso_lin" in r and "probe_acc" in r]
T = sorted(set(r["target"] for r in rows))
pr = lambda v: norm.ppf(np.clip(np.asarray(v, float), 1e-3, 1 - 1e-3))
ACC = ["id_val_acc", "probe_acc", "loso_ncm", "loso_lin", "fda_b50", "fda_b05", "fda_b15", "ind_lin", "xstamp", "stamp"]
OTH = ["cka", "dsi_acc", "ctaf_t0.9", "id_train_acc", "mmd"]
def col(R, k): return np.array([r.get(k, np.nan) for r in R], float)
def score(R, ks, z=True):
    # sum of within-target z-scored probits (accuracies) / raw (others)
    s = 0
    for k in ks:
        v = col(R, k); v = pr(v) if k in ACC and k not in ("xstamp", "stamp") else v
        s = s + ((v - np.nanmean(v)) / (np.nanstd(v) + 1e-9) if z else v)
    return s
def rho(ks, z=True):
    out = []
    for t in T:
        R = [r for r in rows if r["target"] == t]
        out.append(spearmanr(score(R, ks, z), col(R, "ood_acc"))[0])
    return np.mean(out), np.min(out), out
print(len(rows), "learners", {t: sum(r['target'] == t for r in rows) for t in T})
res = []
cands = ["id_val_acc", "probe_acc", "loso_ncm", "fda_b50", "fda_b05", "cka", "ind_lin", "dsi_acc", "ctaf_t0.9", "xstamp"]
for n in (1, 2, 3, 4):
    for ks in itertools.combinations(cands, n):
        m, mn, per = rho(list(ks)); res.append((m, mn, ks, per))
res.sort(key=lambda x: -x[0])
for m, mn, ks, per in res[:25]:
    print(f"{m:.3f} min {mn:.3f} {' + '.join(ks)}  " + " ".join(f"{p:.2f}" for p in per))
for ks in [("id_val_acc",), ("id_val_acc", "probe_acc"), ("id_val_acc", "probe_acc", "loso_ncm"), ("id_val_acc", "probe_acc", "fda_b50"),
           ("id_val_acc", "probe_acc", "loso_ncm", "fda_b50"), ("id_val_acc", "cka"), ("id_val_acc", "probe_acc", "cka")]:
    m, mn, per = rho(list(ks)); print(f"REF {m:.3f} min {mn:.3f} {' + '.join(ks)}  " + " ".join(f"{p:.2f}" for p in per))
