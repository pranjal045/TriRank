"""Phase 3 exploration on the 4 SEEN datasets (PACS, OfficeHome, mini-DomainNet, TerraIncognita).
1) inventory: per-target Spearman rho of every analyze4 score available on all 4 datasets
2) candidate label-free ensembles: z-mean of sets, spectral meta-learner (leading eigenvector of the within-pool
   rank-correlation matrix), agreement weighting, and gated variants.  Nothing here touches VLCS."""
import os, sys, itertools
import numpy as np
from scipy.stats import spearmanr, norm, rankdata
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eval_corr as E
R0 = os.path.expanduser("~/ace/results")
SETS = {"pacs": "metrics", "officehome": "metrics", "domainnet": "train", "terra": "train"}
ACCK = {"id_val_acc", "probe_acc", "loso_ncm", "loso_lin", "loso_min", "fda_b50", "fda_b05", "fda_b15", "ind_lin", "worst_val_acc", "id_train_acc"}
data = {}
for ds, b in SETS.items():
    rows = [r for r in E.load(os.path.join(R0, b), ds) if "ccka" in r and "stamp" in r]
    data[ds] = rows
common = sorted(set.intersection(*[set(k for k, v in data[d][0].items() if isinstance(v, (int, float))) for d in data]))
common = [k for k in common if k not in ("ood_acc", "seed", "epochs", "time") and all(all(k in r for r in data[d]) for d in data)]
print({d: len(v) for d, v in data.items()}); print("common numeric keys:", common)
def tf(k, v):
    v = np.asarray(v, float)
    return norm.ppf(np.clip(v, 1e-3, 1 - 1e-3)) if k in ACCK else v
def pools(ds):
    T = sorted(set(r["target"] for r in data[ds]))
    return [(t, [r for r in data[ds] if r["target"] == t]) for t in T]
def z(v): return (v - v.mean()) / (v.std() + 1e-9)
def col(R, k): return np.array([r[k] for r in R], float)
def evals(fn):
    out = {}
    for ds in data:
        out[ds] = [spearmanr(fn(R), col(R, "ood_acc"))[0] for t, R in pools(ds)]
    return out
def summ(name, out):
    m = {d: np.mean(v) for d, v in out.items()}; allv = sum(out.values(), [])
    print(f"{name:42s} " + " ".join(f"{d[:5]} {m[d]:.3f}" for d in data) + f" | mean {np.mean(list(m.values())):.3f} worst-tgt {min(allv):.3f}  "
          + " ".join(f"{x:.2f}" for x in allv), flush=True)
    return np.mean(list(m.values()))
print("\n== single scores ==")
skip = {"ood_acc", "dom_acc", "dom_inv"}
singles = {}
for k in common:
    if k in skip or k.startswith("id_") and k not in ("id_val_acc", "id_train_acc"):
        pass
    singles[k] = summ(k, evals(lambda R, k=k: col(R, k)))
def zmean(ks): return lambda R: np.mean([z(tf(k, col(R, k))) for k in ks], 0)
def spectral(ks, anchor="id_val_acc"):
    def f(R):
        M = np.array([rankdata(col(R, k)) for k in ks]); C = np.corrcoef(M)
        w, V = np.linalg.eigh(C); v = V[:, -1]
        v = v * np.sign(v[ks.index(anchor)] if anchor in ks else v.sum())
        v = np.clip(v, 0, None)
        return np.sum([vi * z(tf(k, col(R, k))) for vi, k in zip(v, ks)], 0)
    return f
def agree(ks, p=1):
    def f(R):
        M = np.array([rankdata(col(R, k)) for k in ks]); C = np.corrcoef(M); np.fill_diagonal(C, np.nan)
        w = np.clip(np.nanmean(C, 1), 0, None) ** p
        return np.sum([wi * z(tf(k, col(R, k))) for wi, k in zip(w, ks)], 0)
    return f
def rankmean(ks): return lambda R: np.mean([rankdata(col(R, k)) for k in ks], 0)
ACC = ["id_val_acc", "probe_acc", "loso_ncm", "fda_b50"]
cand = {"PSE-4c": ACC + ["ccka"], "PSE-4": ACC, "PSE-4+stamp": ACC + ["stamp"], "PSE-4c+stamp": ACC + ["ccka", "stamp"],
        "PSE-4c+stamp+xstamp": ACC + ["ccka", "stamp", "xstamp"], "id+stamp": ["id_val_acc", "stamp"],
        "id+stamp+xstamp": ["id_val_acc", "stamp", "xstamp"], "id+stamp+fda": ["id_val_acc", "stamp", "fda_b50"],
        "id+stamp+probe": ["id_val_acc", "stamp", "probe_acc"], "id+stamp+fda+probe": ["id_val_acc", "stamp", "fda_b50", "probe_acc"]}
cand = {n: [k for k in ks if k in common] for n, ks in cand.items()}
print("\n== ensembles ==")
for n, ks in cand.items():
    summ("zmean " + n, evals(zmean(ks)))
    summ("rankmean " + n, evals(rankmean(ks)))
    summ("spectral " + n, evals(spectral(ks)))
    summ("agree " + n, evals(agree(ks)))
    summ("agree^2 " + n, evals(agree(ks, 2)))
print("\n== exhaustive z-mean / agree over small pool ==")
pool = [k for k in ["id_val_acc", "stamp", "xstamp", "probe_acc", "loso_ncm", "fda_b50", "fda_b05", "ccka", "loso_lin", "stamp_t1", "xfeat", "ind_lin"] if k in common]
res = []
for n in range(2, 6):
    for ks in itertools.combinations(pool, n):
        for nm, f in (("z", zmean(list(ks))), ("ag", agree(list(ks)))):
            o = evals(f); m = {d: np.mean(v) for d, v in o.items()}
            res.append((np.mean(list(m.values())), min(m.values()), nm, ks, m))
res.sort(key=lambda x: -x[0])
for a, b, nm, ks, m in res[:40]:
    print(f"{a:.3f} worstds {b:.3f} {nm:2s} {' + '.join(ks):70s} " + " ".join(f"{d[:5]} {m[d]:.3f}" for d in data))
