"""Reviewer pass analyses (post hoc, exploratory; the frozen primary result is unchanged).
For each dataset with complete LOSO runs (seed 0, reg none, the 10 standard archs):
  A1 ablations / compute controls: LOSO alone, RLID, GL2, rt_idv (mean ID-val acc of the K-1 LOSO retrains = same extra
     compute, no held-out-domain signal), worst-source val acc, seed-free.
  A2 practical: top-1 regret (best OOD acc in pool - OOD acc of the score's top pick), top-5 hit, Kendall tau.
  A3 statistics: learner-within-target bootstrap (as registered), RECIPE-CLUSTER bootstrap (resample the 40 recipes jointly
     across targets), one-sided p-values, per-target signs.
  A4 within-architecture rho and partial rho given ID.
  A5 ground-truth noise: binomial SE of target accuracy and the implied Spearman reliability ceiling.
Usage: python explore/review1.py ds1 ds2 ...
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import norm, rankdata, kendalltau
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from eval_p6 import gl2
from eval_p4 import csb2
ARCHS = ["resnet18", "resnet50", "vit_base", "vit_clip", "deit_small", "mobilenetv2", "vit_small", "resnet34", "efficientnet_b0", "convnext_tiny"]
ALL = [r for r in E.load(os.path.expanduser("~/ace/results/train")) if r.get("seed", 0) == 0 and r.get("reg") == "none" and r["arch"] in ARCHS]
DATA = os.path.expanduser("~/ace/data")


def pr(v): return norm.ppf(np.clip(np.asarray(v, float), 1e-3, 1 - 1e-3))
def z(v): v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-9)
def rho(a, b):
    c = np.corrcoef(rankdata(a), rankdata(b))[0, 1]; return 0.0 if not np.isfinite(c) else float(c)
def prho(a, b, c):
    a, b, c = rankdata(a), rankdata(b), rankdata(c)
    rab, rac, rbc = np.corrcoef(a, b)[0, 1], np.corrcoef(a, c)[0, 1], np.corrcoef(b, c)[0, 1]
    return float((rab - rac * rbc) / np.sqrt(max((1 - rac ** 2) * (1 - rbc ** 2), 1e-12)))


def n_target(ds, t):
    try:
        m = json.load(open(os.path.join(DATA, f"{ds}_npz", "meta.json")))
        if f"n_{t}" in m: return m[f"n_{t}"]
    except Exception: pass
    for f in (f"{t}_meta.npz", f"{t}.npz"):
        p = os.path.join(DATA, f"{ds}_npz", f)
        if os.path.exists(p): return len(np.load(p)["y"])
    return None


SC = ["id_val_acc", "worst_val", "rt_idv", "loso", "rlid", "gl2", "csb2"]
B = 2000
summary = []
for ds in sys.argv[1:]:
    rows = [r for r in ALL if r["dataset"] == ds]; T = sorted(set(r["target"] for r in rows))
    lo = {}
    for r in ALL:
        if r["dataset"].startswith(ds + "_x"):
            lo.setdefault(r["dataset"][len(ds) + 2:], {}).setdefault(r["target"], {})[(r["arch"], r["obj"])] = r
    ok = all(len(lo.get(t, {})) == len(T) - 1 and all((r["arch"], r["obj"]) in f for f in lo[t].values()) for t in T for r in rows if r["target"] == t)
    print(f"\n################ {ds}: {len(rows)} learners, targets {T}, LOSO complete: {ok}", flush=True)
    if not ok: continue
    P = {}
    for t in T:
        R = sorted([r for r in rows if r["target"] == t], key=lambda r: (r["arch"], r["obj"]))
        folds = list(lo[t].values()); keys = [(r["arch"], r["obj"]) for r in R]
        g, rl, _ = gl2(R, folds)
        acc = np.mean([pr([f[k]["ood_acc"] for k in keys]) for f in folds], 0)
        idv = np.mean([pr([f[k]["id_val_acc"] for k in keys]) for f in folds], 0)
        has_b = all("bat_hue" in r and "bat_lowcon" in r for r in R)
        cb = csb2(R) if has_b else np.zeros(len(R))
        for i, r in enumerate(R):
            r["gl2"], r["rlid"], r["loso"], r["rt_idv"], r["csb2"] = float(g[i]), float(rl[i]), float(acc[i]), float(idv[i]), float(cb[i])
            r["worst_val"] = min(r["val_acc"].values()) if isinstance(r.get("val_acc"), dict) else r["id_val_acc"]
        P[t] = R
    keys = [(r["arch"], r["obj"]) for r in P[T[0]]]
    assert all([(r["arch"], r["obj"]) for r in P[t]] == keys for t in T)
    Y = {t: np.array([r["ood_acc"] for r in P[t]]) for t in T}
    S = {s: {t: np.array([r[s] for r in P[t]]) for t in T} for s in SC}

    print("A1/A4 mean over targets:  score: rho | tau | within-arch rho | partial rho|ID | top1-regret(pp) | top5-hit")
    for s in SC:
        rr = np.mean([rho(S[s][t], Y[t]) for t in T]); tt = np.mean([kendalltau(S[s][t], Y[t])[0] for t in T])
        wa = np.mean([np.mean([rho(S[s][t][[i for i, k in enumerate(keys) if k[0] == a]], Y[t][[i for i, k in enumerate(keys) if k[0] == a]]) for a in ARCHS]) for t in T])
        pp = np.mean([prho(S[s][t], Y[t], S["id_val_acc"][t]) for t in T]) if s != "id_val_acc" else float("nan")
        rg = np.mean([100 * (Y[t].max() - Y[t][np.argmax(S[s][t])]) for t in T])
        h5 = np.mean([float(np.argmax(Y[t]) in np.argsort(-S[s][t])[:5]) for t in T])
        print(f"  {s:11s} {rr:+.3f} | {tt:+.3f} | {wa:+.3f} | {pp:+.3f} | {rg:5.2f} | {h5:.2f}")
    print("per-target rho (" + ", ".join(T) + "):")
    for s in SC:
        print(f"  {s:11s} " + " ".join(f"{rho(S[s][t], Y[t]):+.3f}" for t in T))

    rng = np.random.RandomState(0); n = len(keys)
    def delta(a, b, idx_t):  # idx_t: dict t -> indices
        return np.mean([rho(S[a][t][idx_t[t]], Y[t][idx_t[t]]) - rho(S[b][t][idx_t[t]], Y[t][idx_t[t]]) for t in T])
    print("A3 Δρ vs ID: point | learner-in-target bootstrap CI, p1 | recipe-cluster bootstrap CI, p1 | targets>0")
    for a in ["gl2", "rlid", "loso", "rt_idv", "worst_val", "csb2"]:
        o = delta(a, "id_val_acc", {t: np.arange(n) for t in T})
        b1 = np.array([delta(a, "id_val_acc", {t: rng.randint(0, n, n) for t in T}) for _ in range(B)])
        b2 = []
        for _ in range(B):
            ix = rng.randint(0, n, n); b2.append(delta(a, "id_val_acc", {t: ix for t in T}))
        b2 = np.array(b2)
        pos = sum(rho(S[a][t], Y[t]) > rho(S["id_val_acc"][t], Y[t]) for t in T)
        print(f"  {a:10s} {o:+.3f} | ({np.percentile(b1, 2.5):+.3f},{np.percentile(b1, 97.5):+.3f}) p={np.mean(b1 <= 0):.4f} | "
              f"({np.percentile(b2, 2.5):+.3f},{np.percentile(b2, 97.5):+.3f}) p={np.mean(b2 <= 0):.4f} | {pos}/{len(T)}", flush=True)
        if a == "gl2": summary.append((ds, o, np.percentile(b2, 2.5), np.mean(b2 <= 0)))
    print("A5 ground-truth noise (binomial SE of target acc; split-half-free reliability = var(true)/var(observed)):")
    for t in T:
        nt = n_target(ds, t)
        if not nt: continue
        se2 = np.mean(Y[t] * (1 - Y[t]) / nt); v = np.var(Y[t])
        print(f"  {t:12s} n={nt} mean acc {Y[t].mean():.3f} sd {np.sqrt(v):.3f}  noise sd {np.sqrt(se2):.4f}  reliability {max(0, 1 - se2 / v):.3f}")
print("\nSUMMARY GL2 vs ID (recipe-cluster bootstrap):")
for ds, o, lo95, p in summary:
    print(f"  {ds:12s} {o:+.3f}  CI-low {lo95:+.3f}  p1 {p:.4f}")
