"""Phase 6 exploration: cross-benchmark META-LEARNED source-only OOD ranker, validated leave-one-dataset-out (LODO).

Inspiration: Jiang et al. 2019 (regress generalisation from margin features across a model zoo); accuracy-on-the-line /
effective robustness (Miller et al. 2021, Taori et al. 2020, Fang et al. 2022: the deviation from the ID-OOD line depends on
architecture and pretraining). Here the regressor is learned on the 7 seen benchmarks and applied to an unseen one.

Every feature is source-only, standardised WITHIN each target pool (probit for accuracies, then z). The target is
z(probit ood_acc) within the pool. Datasets get equal weight. Hyper-parameters are chosen by INNER LODO on the training
datasets only, so the outer held-out dataset is never used for any choice.
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import norm, rankdata
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from final_eval import line
R0 = os.path.expanduser("~/ace/results")
SETS = {"pacs": "metrics", "officehome": "metrics", "domainnet": "train", "terra": "train", "camelyon": "train", "fmow": "train", "iwildcam": "train"}
PERTS = ["hue", "desat", "lowcon", "dark", "blur", "noise", "shuffle", "zoom"]
ACC = ["id_val_acc", "id_train_acc", "worst_val", "loso_lin", "loso_ncm", "ind_lin", "loso_min", "stamp", "stamp_t1", "xstamp",
       "fda_b05", "fda_b15", "fda_b50", "probe_acc", "bat_clean", "bat_min"] + [f"bat_{p}" for p in PERTS]
RAW = ["gap", "val_std", "loso_rel", "T", "xfeat", "ccka", "dom_inv", "bat", "bat_rel"]
data = {}
for ds, b in SETS.items():
    rows = [r for r in E.load(os.path.join(R0, b), ds) if "bat" in r and "stamp" in r]
    for r in rows:
        if isinstance(r.get("val_acc"), dict):
            v = list(r["val_acc"].values()); r["worst_val"] = min(v); r["val_std"] = float(np.std(v))
        if "id_train_acc" in r:
            r["gap"] = r["id_train_acc"] - r["id_val_acc"]
    data[ds] = rows
FEATS = [k for k in ACC + RAW if all(k in r for rows in data.values() for r in rows)]
ARCHS = sorted(set(r["arch"] for rows in data.values() for r in rows)); OBJS = sorted(set(r["obj"] for rows in data.values() for r in rows))
print({d: len(v) for d, v in data.items()}); print("features:", FEATS); print("archs:", ARCHS, "objs:", OBJS, flush=True)


def z(v): v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-9)
def pr(v): return norm.ppf(np.clip(np.asarray(v, float), 1e-3, 1 - 1e-3))


def pool_mats(R, meta):
    cols = [z(pr([r[k] for r in R])) if k in ACC else z([r[k] for r in R]) for k in FEATS]
    if meta:
        cols += [np.array([r["arch"] == a for r in R], float) - np.mean([r["arch"] == a for r in R]) for a in ARCHS]
        cols += [np.array([r["obj"] == o for r in R], float) - np.mean([r["obj"] == o for r in R]) for o in OBJS]
    return np.stack(cols, 1), z(pr([r["ood_acc"] for r in R]))


POOLS = {ds: [(t, [r for r in rows if r["target"] == t]) for t in sorted(set(r["target"] for r in rows))] for ds, rows in data.items()}
MATS = {meta: {ds: [pool_mats(R, meta) for t, R in POOLS[ds]] for ds in data} for meta in (False, True)}


def fit_ridge(dsets, meta, alpha):
    Xs, ys, ws = [], [], []
    for ds in dsets:
        n = sum(len(y) for _, y in MATS[meta][ds])
        for X, y in MATS[meta][ds]:
            Xs.append(X); ys.append(y); ws.append(np.full(len(y), 1.0 / n))
    X = np.concatenate(Xs); y = np.concatenate(ys); w = np.concatenate(ws); w = w / w.mean()
    A = X.T @ (X * w[:, None]) + alpha * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ (w * y))


def rho(a, b):
    c = np.corrcoef(rankdata(a), rankdata(b))[0, 1]; return 0.0 if not np.isfinite(c) else float(c)


def ds_score(beta, ds, meta): return float(np.mean([rho(X @ beta, y) for X, y in MATS[meta][ds]]))


ALPHAS = [1, 10, 100, 1000, 10000]
def nested(outer, meta):
    inner = [d for d in data if d != outer]
    best = max(ALPHAS, key=lambda a: np.mean([ds_score(fit_ridge([d for d in inner if d != v], meta, a), v, meta) for v in inner]))
    return best, fit_ridge(inner, meta, best)


try:
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
except Exception:
    HGB = None
print("sklearn HGB:", HGB is not None, flush=True)

summary = {}
for meta in (False, True):
    tag = "ridge+meta" if meta else "ridge"
    print(f"\n===== {tag}: LODO =====", flush=True)
    for outer in data:
        a, beta = nested(outer, meta)
        rows = [r for t, R in POOLS[outer] for r in R]
        for (t, R), (X, y) in zip(POOLS[outer], MATS[meta][outer]):
            for r, s in zip(R, X @ beta): r["meta_s"] = float(s)
        T = [t for t, _ in POOLS[outer]]
        idm = float(np.mean([rho([r["id_val_acc"] for r in R], [r["ood_acc"] for r in R]) for t, R in POOLS[outer]]))
        mm = ds_score(beta, outer, meta)
        print(f"{outer:10s} alpha={a:<6} meta {mm:.3f}  ID {idm:.3f}", flush=True)
        o, lo = line(rows, "meta_s", "id_val_acc", T, outer[:6])
        summary.setdefault(tag, []).append((outer, mm - idm, lo > 0))
    beta = fit_ridge(list(data), meta, 100)
    names = FEATS + ([f"arch:{a}" for a in ARCHS] + [f"obj:{o}" for o in OBJS] if meta else [])
    print("weights (all 7, alpha=100):", " ".join(f"{n}={b:+.2f}" for n, b in sorted(zip(names, beta), key=lambda x: -abs(x[1]))[:20]))

if HGB is not None:
    for meta in (False, True):
        tag = "hgb+meta" if meta else "hgb"
        print(f"\n===== {tag}: LODO (fixed depth 3, 200 iters, lr .05) =====", flush=True)
        for outer in data:
            inner = [d for d in data if d != outer]
            X = np.concatenate([X for d in inner for X, _ in MATS[meta][d]]); y = np.concatenate([y for d in inner for _, y in MATS[meta][d]])
            w = np.concatenate([np.full(len(yy), 1.0 / sum(len(q) for _, q in MATS[meta][d])) for d in inner for _, yy in MATS[meta][d]])
            m = HGB(max_depth=3, max_iter=200, learning_rate=0.05, random_state=0).fit(X, y, sample_weight=w / w.mean())
            rows = [r for t, R in POOLS[outer] for r in R]
            for (t, R), (Xo, yo) in zip(POOLS[outer], MATS[meta][outer]):
                for r, s in zip(R, m.predict(Xo)): r["meta_s"] = float(s)
            T = [t for t, _ in POOLS[outer]]
            o, lo = line(rows, "meta_s", "id_val_acc", T, outer[:6])
            summary.setdefault(tag, []).append((outer, o, lo > 0))

print("\n===== SUMMARY (LODO gain over ID; * = CI excludes 0) =====")
for tag, v in summary.items():
    print(f"{tag:11s} mean {np.mean([g for _, g, _ in v]):+.3f}  sig {sum(s for *_, s in v)}/{len(v)}  " + " ".join(f"{d[:5]} {g:+.3f}{'*' if s else ''}" for d, g, s in v))
