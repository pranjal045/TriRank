"""Phase 8 FROZEN confirmatory evaluation: TriRank (registered in PREREGISTRATION.md, Phase 8; sha256 recorded there).

Setting: labelled source domains + UNLABELLED target images. Ground truth = ood_acc (full target) in results/train.
For each target t of dataset ds (pool = 10 archs x {erm, irm, coral, dann}, reg none, seed 0 = 40 recipes):
  id       mean source-validation accuracy
  gl2      frozen source-only GL2 (eval_p6.py) from leave-one-source-out retraining
  doc      id - (mean max-softmax on source val - mean max-softmax on target)          [Guillory et al. 2021]
  atc      fraction of target above the neg-entropy threshold that matches id on source val [Garg et al. 2022]
  ac       mean max-softmax on target                                                  [Hendrycks & Gimpel 2017]
  agr      agreement with the leave-one-out majority vote of the whole pool on target  [GDE-style, Jiang et al. 2022]
  TriRank  zr(gl2) + zr(doc) + zr(agr_top), zr = standardised rank within the pool, where
           agr_top = agreement with the leave-one-out majority vote of the top 25% of the pool (10 learners) ranked by
           zr(gl2) + zr(doc).
All target-side quantities use the fixed target sample in results/preds (<= 2000 val-split images, seed 0).
Registered tests (per dataset): Δρ(TriRank − X) for X in {id, doc, gl2, atc, agr, ac}; mean over targets of per-target
Spearman ρ; learner-in-target bootstrap and recipe-cluster bootstrap (B = 2000, rng seed 0). Verdict from the cluster CI.
Usage: python tools/eval_p8.py ds1 [ds2 ...]
"""
import os, sys, glob, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from eval_p6 import gl2
ROOT = os.path.expanduser("~/ace")
ARCHS = ["resnet18", "resnet50", "vit_base", "vit_clip", "deit_small", "mobilenetv2", "vit_small", "resnet34", "efficientnet_b0", "convnext_tiny"]
OBJS = ["erm", "irm", "coral", "dann"]
ALL = [r for r in E.load(os.path.join(ROOT, "results", "train")) if r.get("seed", 0) == 0 and r.get("reg") == "none" and r["arch"] in ARCHS]
SCORES = ["id", "gl2", "doc", "atc", "ac", "agr", "trirank"]
B = 2000


def rho(a, b):
    c = np.corrcoef(rankdata(a), rankdata(b))[0, 1]; return 0.0 if not np.isfinite(c) else float(c)


def zr(x):
    r = rankdata(x); return (r - r.mean()) / (r.std() + 1e-12)


class Preds:
    def __init__(self, ds):
        self.z = {f.split("__")[-1][:-4]: np.load(f) for f in glob.glob(os.path.join(ROOT, "results", "preds", f"{ds}__*.npz"))}
    def get(self, r, key, d):
        return self.z[r["arch"]][f"{key}_{r['id']}__{d}"]
    def y(self, d):
        return next(iter(self.z.values()))[f"y_{d}"]


def vote_agree(preds, members_of):
    C = int(preds.max()) + 1; n, m = preds.shape; out = np.zeros(n)
    for i in range(n):
        v = np.zeros((m, C))
        for j in members_of(i):
            v[np.arange(m), preds[j]] += 1
        out[i] = (preds[i] == v.argmax(1)).mean()
    return out


def scores(R, S, t, folds, P):
    F = {k: [] for k in ["id", "doc", "atc", "ac"]}
    for r in R:
        ida = float(np.mean([(P.get(r, "P", s) == P.y(s)).mean() for s in S]))
        cid = np.concatenate([P.get(r, "C", s).astype(np.float32) for s in S]); ct = P.get(r, "C", t).astype(np.float32)
        nid = -np.concatenate([P.get(r, "E", s).astype(np.float32) for s in S]); nt = -P.get(r, "E", t).astype(np.float32)
        F["id"].append(ida); F["doc"].append(ida - (cid.mean() - ct.mean())); F["ac"].append(ct.mean())
        F["atc"].append((nt > np.quantile(nid, 1 - ida)).mean())
    F = {k: np.array(v) for k, v in F.items()}
    F["gl2"] = gl2(R, folds)[0]
    preds = np.stack([P.get(r, "P", t) for r in R]).astype(np.int64); n = len(R)
    F["agr"] = vote_agree(preds, lambda i: [j for j in range(n) if j != i])
    top = np.argsort(-(zr(F["gl2"]) + zr(F["doc"])))[:max(3, int(round(0.25 * n)))]
    F["agr_top"] = vote_agree(preds, lambda i: [j for j in top if j != i])
    F["trirank"] = zr(F["gl2"]) + zr(F["doc"]) + zr(F["agr_top"])
    return F


def evaluate(ds):
    P = Preds(ds)
    rows = [r for r in ALL if r["dataset"] == ds]; T = sorted(set(r["target"] for r in rows)); keys = [(a, o) for a in sorted(ARCHS) for o in sorted(OBJS)]
    res = {}
    for t in T:
        Rd = {(r["arch"], r["obj"]): r for r in rows if r["target"] == t}; S = next(iter(Rd.values()))["sources"]
        fold = {}
        for r in ALL:
            if r["dataset"] == f"{ds}_x{t}":
                fold.setdefault(r["target"], {})[(r["arch"], r["obj"])] = r
        if set(Rd) != set(keys) or set(fold) != set(S) or any(set(f) != set(keys) for f in fold.values()) or set(P.z) != set(ARCHS):
            print(f"{ds} {t}: INCOMPLETE (pool {len(Rd)}, folds {[len(f) for f in fold.values()]}, pred archs {len(P.z)}) -> abort"); sys.exit(1)
        R = [Rd[k] for k in keys]
        res[t] = (scores(R, S, t, [fold[s] for s in S], P), np.array([r["ood_acc"] for r in R]))
    print(f"\n######## {ds}: targets {T}, 40 recipes each")
    for k in SCORES:
        print(f"  ρ {k:8s} mean {np.mean([rho(res[t][0][k], res[t][1]) for t in T]):.3f}  per target " + " ".join(f"{rho(res[t][0][k], res[t][1]):+.3f}" for t in T))
    rng = np.random.default_rng(0); n = 40
    for x in ["id", "doc", "gl2", "atc", "agr", "ac"]:
        d = lambda t, j: rho(res[t][0]["trirank"][j], res[t][1][j]) - rho(res[t][0][x][j], res[t][1][j])
        o = np.mean([d(t, np.arange(n)) for t in T]); bs = {False: [], True: []}
        for cl in (False, True):
            for _ in range(B):
                ix = rng.integers(0, n, n)
                bs[cl].append(np.mean([d(t, ix if cl else rng.integers(0, n, n)) for t in T]))
        l1, h1 = np.percentile(bs[False], [2.5, 97.5]); l2, h2 = np.percentile(bs[True], [2.5, 97.5])
        wins = sum(d(t, np.arange(n)) > 0 for t in T)
        v = "SUPPORTED (TriRank better)" if l2 > 0 else ("REVERSED (TriRank worse)" if h2 < 0 else "not significant")
        print(f"  TriRank − {x:4s} {o:+.3f}  CI ({l1:+.3f},{h1:+.3f})  cluster CI ({l2:+.3f},{h2:+.3f})  wins {wins}/{len(T)}  {v}", flush=True)
    return res


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        evaluate(ds)
