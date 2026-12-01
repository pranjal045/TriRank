"""Phase 3 design search on the 4 SEEN datasets, now including the analyze5 shift battery (metrics5).
Selection rule (fixed 2026-11-20 before any battery number was seen):
  maximise the mean over datasets of mean per-target rho, subject to (a) mean rho >= ID - 0.01 on every dataset;
  among candidates within 0.005 of the best, take the one with the fewest terms. Label-free combiners only."""
import os, sys, itertools, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import spearmanr, norm, rankdata
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eval_corr as E
R0 = os.path.expanduser("~/ace/results")
SETS = {"pacs": "metrics", "officehome": "metrics", "domainnet": "train", "terra": "train"}
PERTS = ["hue", "desat", "lowcon", "dark", "blur", "noise", "shuffle", "zoom"]
data = {ds: [r for r in E.load(os.path.join(R0, b), ds) if "ccka" in r and "bat" in r] for ds, b in SETS.items()}
print({d: len(v) for d, v in data.items()}, flush=True)
NOTPROB = {"stamp", "xstamp", "stamp_t1", "ccka", "bat", "dom_inv", "xfeat"}
def tf(k, v):
    v = np.asarray(v, float)
    return v if k in NOTPROB else norm.ppf(np.clip(v, 1e-3, 1 - 1e-3))
def pools(ds):
    T = sorted(set(r["target"] for r in data[ds])); return [(t, [r for r in data[ds] if r["target"] == t]) for t in T]
P = {ds: pools(ds) for ds in data}
def z(v): return (v - v.mean()) / (v.std() + 1e-9)
def col(R, k): return np.array([r[k] for r in R], float)
OOD = {ds: [rankdata(col(R, "ood_acc")) for t, R in P[ds]] for ds in data}
def srho(a, rb):
    ra = rankdata(a); c = np.corrcoef(ra, rb)[0, 1]
    return 0.0 if not np.isfinite(c) else float(c)   # constant score = no information
def evals(fn): return {ds: [srho(fn(R), rb) for (t, R), rb in zip(P[ds], OOD[ds])] for ds in data}
def summ(name, out):
    m = {d: np.mean(v) for d, v in out.items()}; allv = sum(out.values(), [])
    print(f"{name:46s} " + " ".join(f"{d[:5]} {m[d]:.3f}" for d in data) + f" | mean {np.mean(list(m.values())):.3f} worst-tgt {min(allv):.3f}  "
          + " ".join(f"{x:.2f}" for x in allv), flush=True)
    return m
def zmean(ks): return lambda R: np.mean([z(tf(k, col(R, k))) for k in ks], 0)
def agree(ks):
    def f(R):
        M = np.array([rankdata(col(R, k)) for k in ks]); C = np.corrcoef(M); np.fill_diagonal(C, np.nan)
        w = np.clip(np.nanmean(C, 1), 0, None); return np.sum([wi * z(tf(k, col(R, k))) for wi, k in zip(w, ks)], 0)
    return f
print("\n== single scores ==")
ID = summ("id_val_acc", evals(lambda R: col(R, "id_val_acc")))
for k in ["bat", "bat_min", "bat_rel", "bat_clean"] + [f"bat_{p}" for p in PERTS]:
    summ(k, evals(lambda R, k=k: col(R, k)))
print("\n== reference ensembles ==")
for n, ks in {"PSE-4c": ["id_val_acc", "probe_acc", "loso_ncm", "fda_b50", "ccka"], "id+bat": ["id_val_acc", "bat"],
              "id+stamp+bat": ["id_val_acc", "stamp", "bat"], "PSE-4c+bat": ["id_val_acc", "probe_acc", "loso_ncm", "fda_b50", "ccka", "bat"],
              "id+bat_min": ["id_val_acc", "bat_min"], "id+stamp+fda+bat": ["id_val_acc", "stamp", "fda_b50", "bat"]}.items():
    summ("zmean " + n, evals(zmean(ks))); summ("agree " + n, evals(agree(ks)))
print("\n== exhaustive search (selection rule above) ==", flush=True)
pool = ["id_val_acc", "stamp", "xstamp", "probe_acc", "loso_ncm", "fda_b50", "fda_b05", "ccka", "bat", "bat_min"] + [f"bat_{p}" for p in PERTS]
res = []
for n in range(1, 6):
    print('size', n, len(res), flush=True)
    for ks in itertools.combinations(pool, n):
        for nm, f in (("z", zmean(list(ks))), ("ag", agree(list(ks)))):
            if n == 1 and nm == "ag":
                continue
            o = evals(f); m = {d: np.mean(v) for d, v in o.items()}
            ok = all(m[d] >= ID[d] - 0.01 for d in data)
            res.append((np.mean(list(m.values())), ok, n, nm, ks, m, min(sum(o.values(), []))))
res.sort(key=lambda x: -x[0])
for a, ok, n, nm, ks, m, w in res[:50]:
    print(f"{a:.3f} {'OK ' if ok else 'bad'} {nm:2s} {' + '.join(ks):75s} " + " ".join(f"{d[:5]} {m[d]:.3f}" for d in data) + f" worst-tgt {w:.2f}")
okr = [r for r in res if r[1]]
best = okr[0][0]; near = [r for r in okr if r[0] >= best - 0.005]; near.sort(key=lambda r: (r[2], -r[0]))
print("\nSELECTED by rule:", near[0][3], " + ".join(near[0][4]), f"mean {near[0][0]:.3f}", {d: round(v, 3) for d, v in near[0][5].items()})
print("runners-up within .005:"); [print("  ", r[3], " + ".join(r[4]), f"{r[0]:.3f}") for r in near[1:10]]
