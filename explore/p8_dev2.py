"""Phase 8 DESIGN study ROUND 2 (exploratory; round 1 = p8_dev.py sha faa7e6e1), on the 8 already-seen datasets): target-aware accuracy ranking calibrated on
held-out-source episodes.

Setting: labelled source domains + UNLABELLED target images. Ground truth = ood_acc in results/train (full target).

Per base learner m (trained on sources S, target t) we compute label-free estimators on the unlabelled target sample:
  id    ID validation accuracy (mean over S)                      [source-only reference]
  ac    average max-softmax confidence on t                        (Hendrycks & Gimpel 2017)
  doc   id - (conf_ID - conf_t)                                    (Guillory et al. 2021)
  atc   fraction of t above the neg-entropy threshold fitted on ID (Garg et al. 2022)
  agr   agreement with the leave-one-out majority vote of the same pool on t   (GDE-style; Jiang et al. 2022)
  gl2   frozen source-only GL2 (Phase 6)
Calibration episodes (source labels only): for every fold model f of view <ds>_x<t> (trained on S\\{s}), the same
estimators computed on its held-out source s, paired with f's TRUE accuracy on s.
Proposed candidates:
  hosc_lin  ridge regression probit(acc) ~ probit(features) fitted on the episodes of target t, applied to base pool on t
  hosc_sel  the single estimator with the highest mean episode Spearman, chosen per target from episodes only
Usage: python explore/p8_dev.py ds1 ds2 ...
"""
import os, sys, json, glob, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import rankdata, norm
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from eval_p6 import gl2
ROOT = os.path.expanduser("~/ace")
ARCHS = ["resnet18", "resnet50", "vit_base", "vit_clip", "deit_small", "mobilenetv2", "vit_small", "resnet34", "efficientnet_b0", "convnext_tiny"]
ALL = [r for r in E.load(os.path.join(ROOT, "results", "train")) if r.get("seed", 0) == 0 and r.get("reg") == "none" and r["arch"] in ARCHS]
FEATS = ["id", "ac", "doc", "atc", "agr"]
KEYS = ["id", "gl2", "doc", "atc", "agr", "hosc_sel", "hosc_lin", "ra_gl2_doc", "ra_gl2_doc_atc", "ra_gl2_doc_agr", "relw", "relw_gl2", "agr_top", "ra_gl2_doc_agrtop"]
B = 2000; rng = np.random.default_rng(0)


def rho(a, b):
    c = np.corrcoef(rankdata(a), rankdata(b))[0, 1]; return 0.0 if not np.isfinite(c) else float(c)


def pz(p):
    return norm.ppf(np.clip(p, 1e-3, 1 - 1e-3))


class Preds:
    def __init__(self, ds):
        self.z = {}
        for f in glob.glob(os.path.join(ROOT, "results", "preds", f"{ds}__*.npz")):
            self.z[f.split("__")[-1][:-4]] = np.load(f)
    def get(self, r, key, d):
        return self.z[r["arch"]][f"{key}_{r['id']}__{d}"]
    def y(self, d):
        return next(iter(self.z.values()))[f"y_{d}"]


def feats(pool, sources, d, P):
    """Label-free estimators for every learner in `pool` on domain d (labels of `sources` val samples allowed)."""
    preds = np.stack([P.get(r, "P", d) for r in pool]).astype(np.int64)
    C = int(max(preds.max(), max(P.y(s).max() for s in sources))) + 1
    votes = np.zeros((preds.shape[1], C)); [np.add.at(votes, (np.arange(preds.shape[1]), p), 1) for p in preds]
    out = {k: [] for k in FEATS}
    for i, r in enumerate(pool):
        idc = [(P.get(r, "P", s) == P.y(s)).mean() for s in sources]; ida = float(np.mean(idc))
        cid = np.concatenate([P.get(r, "C", s).astype(np.float32) for s in sources]); ct = P.get(r, "C", d).astype(np.float32)
        nid = -np.concatenate([P.get(r, "E", s).astype(np.float32) for s in sources]); nt = -P.get(r, "E", d).astype(np.float32)
        thr = np.quantile(nid, 1 - ida)
        v = votes.copy(); v[np.arange(len(preds[i])), preds[i]] -= 1  # leave-one-out vote
        out["id"].append(ida); out["ac"].append(ct.mean()); out["doc"].append(ida - (cid.mean() - ct.mean()))
        out["atc"].append((nt > thr).mean()); out["agr"].append((preds[i] == v.argmax(1)).mean())
    return {k: np.array(v) for k, v in out.items()}


def zr(x):
    r = rankdata(x); return (r - r.mean()) / (r.std() + 1e-12)


def agr_top(pool, d, P, score, q=0.25):
    """Agreement with the leave-one-out majority vote of the top-q fraction of the pool ranked by a label-free score."""
    preds = np.stack([P.get(r, "P", d) for r in pool]).astype(np.int64); n = len(pool)
    top = np.argsort(-score)[:max(3, int(round(q * n)))]; C = int(preds.max()) + 1; out = []
    for i in range(n):
        mem = [j for j in top if j != i]; v = np.zeros((preds.shape[1], C))
        for j in mem:
            v[np.arange(preds.shape[1]), preds[j]] += 1
        out.append((preds[i] == v.argmax(1)).mean())
    return np.array(out)


def run(ds):
    P = Preds(ds)
    if not P.z:
        print(ds, "no preds"); return None
    rows = [r for r in ALL if r["dataset"] == ds and r["arch"] in P.z]; T = sorted(set(r["target"] for r in rows))
    res = {}
    for t in T:
        R = sorted([r for r in rows if r["target"] == t], key=lambda r: (r["arch"], r["obj"])); S = R[0]["sources"]
        keys = [(r["arch"], r["obj"]) for r in R]
        fold = {}
        for r in ALL:
            if r["dataset"] == f"{ds}_x{t}" and r["arch"] in P.z:
                fold.setdefault(r["target"], {})[(r["arch"], r["obj"])] = r
        if len(fold) != len(S) or any(set(f) != set(keys) for f in fold.values()):
            print(f"{ds} {t}: incomplete folds -> skipped"); continue
        F = feats(R, S, t, P); y = np.array([r["ood_acc"] for r in R])
        F["gl2"] = gl2(R, [fold[s] for s in S])[0]
        # episodes
        Xe, ye, ge = [], [], []
        for s in S:
            fr = [fold[s][k] for k in keys]; Fs = feats(fr, [u for u in S if u != s], s, P)
            Xe.append(np.stack([Fs[k] for k in FEATS], 1)); ye.append(np.array([(P.get(r, "P", s) == P.y(s)).mean() for r in fr])); ge.append(s)
        ep_rho = {k: np.mean([rho(Xe[j][:, i], ye[j]) for j in range(len(S))]) for i, k in enumerate(FEATS)}
        best = max(FEATS, key=lambda k: ep_rho[k]); F["hosc_sel"] = F[best]
        Xa = pz(np.concatenate(Xe)); ya = pz(np.concatenate(ye))
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-6; Xs = (Xa - mu) / sd
        w = np.linalg.solve(Xs.T @ Xs + 1.0 * len(Xs) * 0.01 * np.eye(Xs.shape[1]), Xs.T @ (ya - ya.mean()))
        Xt = (pz(np.stack([F[k] for k in FEATS], 1)) - mu) / sd; F["hosc_lin"] = Xt @ w
        # ---- round-2 candidates (combinations; all label-free on the target)
        F["ra_gl2_doc"] = zr(F["gl2"]) + zr(F["doc"])
        F["ra_gl2_doc_atc"] = zr(F["gl2"]) + zr(F["doc"]) + zr(F["atc"])
        F["ra_gl2_doc_agr"] = zr(F["gl2"]) + zr(F["doc"]) + zr(F["agr"])
        wr = {k: max(ep_rho[k], 0) ** 4 for k in FEATS}; sw = sum(wr.values()) + 1e-12
        F["relw"] = sum(wr[k] / sw * zr(F[k]) for k in FEATS)
        F["relw_gl2"] = 0.5 * zr(F["gl2"]) + 0.5 * zr(F["relw"])
        F["agr_top"] = agr_top(R, t, P, F["ra_gl2_doc"])
        F["ra_gl2_doc_agrtop"] = zr(F["gl2"]) + zr(F["doc"]) + zr(F["agr_top"])
        res[t] = (F, y)
        print(f"{ds:10s} {t:12s} " + " ".join(f"{k}={rho(F[k], y):+.3f}" for k in ["id", "gl2", "ac", "doc", "atc", "agr", "hosc_sel", "hosc_lin"])
              + f" | sel={best} ep_rho " + " ".join(f"{k}:{ep_rho[k]:.2f}" for k in FEATS) + " | w " + " ".join(f"{k}:{v:+.2f}" for k, v in zip(FEATS, w)), flush=True)
    return res


def compare(res, a, b, n=40):
    T = sorted(res); o = np.mean([rho(res[t][0][a], res[t][1]) - rho(res[t][0][b], res[t][1]) for t in T]); bs = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        bs.append(np.mean([rho(res[t][0][a][ix], res[t][1][ix]) - rho(res[t][0][b][ix], res[t][1][ix]) for t in T]))
    l, h = np.percentile(bs, [2.5, 97.5]); return o, l, h


ALLRES = {}
for ds in sys.argv[1:]:
    r = run(ds)
    if not r: continue
    ALLRES[ds] = r
    print(f"== {ds} mean ρ " + " ".join(f"{k}={np.mean([rho(r[t][0][k], r[t][1]) for t in r]):.3f}" for k in KEYS))
print("\n== POOLED over datasets (unweighted mean of dataset means)")
for k in KEYS:
    print(f"  {k:9s} " + " ".join(f"{ds[:6]} {np.mean([rho(r[t][0][k], r[t][1]) for t in r]):.3f}" for ds, r in ALLRES.items())
          + f"   mean {np.mean([np.mean([rho(r[t][0][k], r[t][1]) for t in r]) for r in ALLRES.values()]):.3f}")


def dl(d, se):
    d, se = np.array(d), np.maximum(np.array(se), 1e-4); w = 1 / se ** 2; m = (w * d).sum() / w.sum()
    Q = (w * (d - m) ** 2).sum(); tau2 = max(0, (Q - (len(d) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    w2 = 1 / (se ** 2 + tau2); m2 = (w2 * d).sum() / w2.sum(); s2 = np.sqrt(1 / w2.sum()); return m2, m2 - 1.96 * s2, m2 + 1.96 * s2


print("\n== Δρ per dataset (cluster-bootstrap CI) and DerSimonian-Laird random-effects pooled Δ over the 8 datasets")
for a in ["hosc_sel", "hosc_lin", "ra_gl2_doc", "ra_gl2_doc_atc", "ra_gl2_doc_agr", "relw", "relw_gl2", "agr_top", "ra_gl2_doc_agrtop"]:
    for b in ["id", "gl2", "doc"]:
        D, S, line = [], [], []
        for ds, r in ALLRES.items():
            o, l, h = compare(r, a, b); D.append(o); S.append((h - l) / 3.92); line.append(f"{ds[:6]} {o:+.3f}{'*' if l > 0 else ('!' if h < 0 else ' ')}")
        m, lo, hi = dl(D, S)
        print(f"  {a:18s} - {b:4s} pooled {m:+.3f} ({lo:+.3f},{hi:+.3f}) {'SIG+' if lo > 0 else ('SIG-' if hi < 0 else 'ns  ')} worst {min(D):+.3f} | " + " ".join(line), flush=True)
