"""Reviewer pass 3 (M5): seed robustness on the fresh iwildcam2 set.
  S1 ground-truth noise ceiling: per target, Spearman(ood_acc seed 0, ood_acc seed 1) over the 40 recipes.
  S2 GL2 stability: Spearman(GL2 seed 0, GL2 seed 1) per target (each computed from its own pool + own LOSO folds).
  S3 replication: Δρ(GL2 − ID) on seed 1 (seed-1 scores vs seed-1 target accuracy), learner + recipe-cluster bootstrap.
  S4 cross-seed: seed-0 scores vs seed-1 target accuracy (does GL2 predict a NEW training run, not just its own noise?).
Usage: python explore/review5_seed.py [ds=iwildcam2]"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from eval_p6 import gl2
ARCHS = ["resnet18", "resnet50", "vit_base", "vit_clip", "deit_small", "mobilenetv2", "vit_small", "resnet34", "efficientnet_b0", "convnext_tiny"]
DS = sys.argv[1] if len(sys.argv) > 1 else "iwildcam2"
ALL = [r for r in E.load(os.path.expanduser("~/ace/results/train")) if r.get("reg") == "none" and r["arch"] in ARCHS]
B = 2000; rng = np.random.default_rng(0)


def rho(a, b):
    c = np.corrcoef(rankdata(a), rankdata(b))[0, 1]; return 0.0 if not np.isfinite(c) else float(c)


def pool(seed):
    rows = [r for r in ALL if r["dataset"] == DS and r.get("seed", 0) == seed]
    lo = {}
    for r in ALL:
        if r["dataset"].startswith(DS + "_x") and r.get("seed", 0) == seed:
            lo.setdefault(r["dataset"][len(DS) + 2:], {}).setdefault(r["target"], {})[(r["arch"], r["obj"])] = r
    return rows, lo


P = {}
for s in (0, 1):
    rows, lo = pool(s); T = sorted(set(r["target"] for r in rows))
    for t in T:
        R = {(r["arch"], r["obj"]): r for r in rows if r["target"] == t}
        folds = list(lo.get(t, {}).values())
        if len(R) != 40 or len(folds) != len(T) - 1 or any(len(f) != 40 for f in folds):
            print(f"seed {s} target {t}: incomplete (pool {len(R)}, folds {[len(f) for f in folds]}) -> abort"); sys.exit(1)
        P.setdefault(t, {})[s] = (R, folds)
T = sorted(P); keys = sorted(P[T[0]][0][0])
D = {}
for t in T:
    d = {}
    for s in (0, 1):
        R, folds = P[t][s]; Rl = [R[k] for k in keys]
        d[f"y{s}"] = np.array([r["ood_acc"] for r in Rl]); d[f"id{s}"] = np.array([r["id_val_acc"] for r in Rl])
        d[f"g{s}"], _, (_, _, d[f"w{s}"]) = gl2(Rl, [{k: f[k] for k in keys} for f in folds])
    D[t] = d

print(f"######## {DS} seed robustness, targets {T}, 40 recipes each")
print("S1 noise ceiling  rho(y0, y1): " + "  ".join(f"{t} {rho(D[t]['y0'], D[t]['y1']):+.3f}" for t in T) + f"   mean {np.mean([rho(D[t]['y0'], D[t]['y1']) for t in T]):+.3f}")
print("S2 GL2 stability  rho(g0, g1): " + "  ".join(f"{t} {rho(D[t]['g0'], D[t]['g1']):+.3f}" for t in T) + f"   mean {np.mean([rho(D[t]['g0'], D[t]['g1']) for t in T]):+.3f}")
print("   ID stability   rho(id0,id1): " + "  ".join(f"{t} {rho(D[t]['id0'], D[t]['id1']):+.3f}" for t in T))
print("   w seed0/seed1: " + "  ".join(f"{t} {D[t]['w0']:.2f}/{D[t]['w1']:.2f}" for t in T))


def test(name, a, b, y):
    o = np.mean([rho(D[t][a], D[t][y]) - rho(D[t][b], D[t][y]) for t in T]); n = len(keys); out = {False: [], True: []}
    for cl in (False, True):
        for _ in range(B):
            ix = rng.integers(0, n, n)
            out[cl].append(np.mean([(lambda j: rho(D[t][a][j], D[t][y][j]) - rho(D[t][b][j], D[t][y][j]))(ix if cl else rng.integers(0, n, n)) for t in T]))
    l1, h1 = np.percentile(out[False], [2.5, 97.5]); l2, h2 = np.percentile(out[True], [2.5, 97.5])
    per = " ".join(f"{rho(D[t][a], D[t][y]) - rho(D[t][b], D[t][y]):+.3f}" for t in T)
    print(f"{name:44s} ρ {np.mean([rho(D[t][a], D[t][y]) for t in T]):.3f} vs {np.mean([rho(D[t][b], D[t][y]) for t in T]):.3f}  Δ {o:+.3f}  CI ({l1:+.3f},{h1:+.3f})  cluster ({l2:+.3f},{h2:+.3f})  per target {per}", flush=True)


test("S3 seed 1: GL2_1 − ID_1 vs y1", "g1", "id1", "y1")
test("S0 seed 0 (reproduces registered): GL2_0 − ID_0", "g0", "id0", "y0")
test("S4 cross-seed: GL2_0 − ID_0 vs y1", "g0", "id0", "y1")
for t in T: D[t]["ga"] = (D[t]["g0"] + D[t]["g1"]) / 2; D[t]["ia"] = (D[t]["id0"] + D[t]["id1"]) / 2; D[t]["ya"] = (D[t]["y0"] + D[t]["y1"]) / 2
test("S5 2-seed mean: GL2 − ID vs mean y", "ga", "ia", "ya")
