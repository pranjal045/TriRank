"""Reviewer round 9 (POST HOC; registered verdicts remain those of tools/eval_p8.py). Re-uses review8.py, which first checks
that it reproduces the frozen TriRank exactly.

Sections (python explore/review9.py <section> [datasets...]):
  uda   validation methods from unsupervised domain adaptation used as rankers, on the stored predictions:
          entropy   mean negative prediction entropy on the target sample (Morerio et al. 2018 use it for validation)
          snd       soft neighbourhood density (Saito et al. 2021): L2-normalised target softmax vectors, similarity / 0.05,
                    diagonal masked, mean entropy of the row softmax (higher = better)
          iwcv      importance-weighted source-validation accuracy (Sugiyama et al. 2007)
          dev       deep embedded validation (You et al. 2019): IWCV with the control variate
        IWCV and DEV need a density ratio between source-validation and target samples. The stored predictions contain no
        features, so the domain classifier (logistic regression) uses each model's own prediction statistics
        (max-softmax, entropy, top-2 logit margin). This is a prediction-space approximation of DEV, stated as such.
        Also: every baseline of review8 'modern' again, and JOINT tests over the 6 fresh targets for all baselines.
  ft    full fine-tuning pool (explore/fullft.py; results/train_ft, results/preds_ft): ID, DoC, ATC, AC, agreement,
        entropy, TriRank-0 and, when all LOSO folds exist, TriRank; recipe-cluster bootstrap against ID and DoC.
"""
import os, sys, glob, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "explore"))
import review8 as R8
from review8 import load, prims, combine, boot, mr, agree, top_of, zr, rho, tag, Preds, sinkhorn_cot, aline_d, KEYS, DEV, FRESH, ARCHS
ROOT = R8.ROOT


def snd(S, tau=0.05):
    S = S.astype(np.float64); f = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-12)
    M = f @ f.T / tau; np.fill_diagonal(M, -1.0 / tau)
    M = M - M.max(1, keepdims=True); P = np.exp(M); P /= P.sum(1, keepdims=True)
    return float(-(P * np.log(P + 1e-12)).sum(1).mean())


def logreg(X, y, l2=1e-3, it=50):
    X = np.c_[X, np.ones(len(X))]; w = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (p - y) / len(y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X / len(y) + l2 * np.eye(len(w)); w -= np.linalg.solve(H, g)
    return w


def iwcv_dev(P, r, S, t):
    feat = lambda d: np.c_[P.get(r, "C", d).astype(np.float64), P.get(r, "E", d).astype(np.float64), P.get(r, "M", d).astype(np.float64)]
    Xs = np.concatenate([feat(s) for s in S]); Xt = feat(t)
    L = np.concatenate([(P.get(r, "P", s) != P.y(s)).astype(np.float64) for s in S])
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-9
    X = (np.r_[Xs, Xt] - mu) / sd; y = np.r_[np.zeros(len(Xs)), np.ones(len(Xt))]
    w_ = logreg(X, y); ps = 1 / (1 + np.exp(-np.c_[(Xs - mu) / sd, np.ones(len(Xs))] @ w_))
    ps = np.clip(ps, 1e-3, 1 - 1e-3); W = (len(Xs) / len(Xt)) * ps / (1 - ps)
    wl = W * L; iw = wl.mean()
    eta = -np.cov(wl, W)[0, 1] / (W.var(ddof=1) + 1e-12)
    dev = iw + eta * W.mean() - eta
    return -iw, -dev   # higher = better


def extra(P, PF, d, F, p):
    t, S, n, C = d["t"], d["S"], len(d["R"]), p["C"]
    pi = np.bincount(np.concatenate([P.y(s) for s in S]), minlength=C).astype(float); pi /= pi.sum()
    o = {k: [] for k in ["snd", "iwcv", "dev", "nuc", "cot", "energy"]}
    for r in d["R"]:
        Sm = PF.get(r, "S", t).astype(np.float64); Sm = Sm / Sm.sum(1, keepdims=True)
        Cp = Sm.shape[1]; pp = np.zeros(Cp); pp[:min(Cp, C)] = pi[:min(Cp, C)]; pp /= pp.sum()
        o["snd"].append(snd(Sm)); a, b = iwcv_dev(P, r, S, t); o["iwcv"].append(a); o["dev"].append(b)
        o["nuc"].append(np.linalg.norm(Sm, "nuc") / np.sqrt(len(Sm) * min(len(Sm), Cp)))
        o["cot"].append(1 - sinkhorn_cot(Sm, pp)); o["energy"].append(PF.get(r, "L", t).astype(np.float64).mean())
    for k, v in o.items():
        F[k] = np.array(v)
    F["entropy"] = F["negent"]
    predsI = np.stack([np.concatenate([P.get(r, "P", s) for s in S]) for r in d["R"]]).astype(np.int64)
    F["aline_d"] = aline_d(p["preds"], predsI, p["id"])
    F["ra_all"] = sum(zr(F[k]) for k in ["doc", "atc", "ac", "agr", "nuc", "cot", "energy", "aline_d"])
    F["trirank_cot"] = zr(F["gl2"]) + zr(F["cot"]) + zr(agree(p["preds"], top_of(zr(F["gl2"]) + zr(F["cot"]), n), C))
    F["trirank0"] = zr(F["id"]) + zr(F["doc"]) + zr(agree(p["preds"], top_of(zr(F["id"]) + zr(F["doc"]), n), C))
    return F


def sec_uda(dsets):
    print("\n== R9a: UDA validation methods as rankers + joint fresh tests for every baseline (POST HOC, seed 0)")
    ks = ["id", "doc", "entropy", "snd", "iwcv", "dev", "nuc", "cot", "aline_d", "trirank0", "trirank", "trirank_cot"]
    ALLR = {}
    for ds in dsets:
        P, data = load(ds); PF = Preds(ds, "preds_full")
        if len(PF.z) != len(ARCHS):
            print(f"  {ds}: preds_full incomplete -> skipped"); continue
        R8.check(P, data, ds)
        res = {}
        for t, d in data.items():
            p = prims(P, d); F, y = combine(d, p); res[t] = (extra(P, PF, d, F, p), y)
        ALLR[ds] = res
        print(f"  {ds:11s}{tag(ds):6s}" + " ".join(f"{k}={mr(res, k):.3f}" for k in ks), flush=True)
    dv = [d for d in ALLR if d in DEV]
    if dv:
        print("  dev mean " + " ".join(f"{k}={np.mean([mr(ALLR[d], k) for d in dv]):.3f}" for k in ks))
    base = ["id", "doc", "gl2", "atc", "ac", "agr", "entropy", "snd", "iwcv", "dev", "nuc", "cot", "energy", "aline_d", "ra_all"]
    for ds in [d for d in ALLR if d in FRESH]:
        for b in ["entropy", "snd", "iwcv", "dev"]:
            o, l, h, p = boot(ALLR[ds], "trirank", b)
            print(f"    {ds:10s} TriRank − {b:8s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}", flush=True)
    fr = {(ds, t): v for ds in ALLR if ds in FRESH for t, v in ALLR[ds].items()}
    if len(fr) == 6:
        print(f"\n  JOINT over the 6 fresh targets (one recipe draw shared by all targets), B = 10000:")
        for b in base:
            o, l, h, p = boot(fr, "trirank", b, B=10000)
            print(f"    TriRank − {b:8s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}{'  (p at floor 1/B)' if p <= 1e-4 + 1e-12 else ''}", flush=True)
        for b in ["id", "doc", "cot"]:
            o, l, h, p = boot(fr, "trirank0", b, B=10000)
            print(f"    TriRank-0 − {b:6s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}", flush=True)
        o, l, h, p = boot(fr, "trirank_cot", "trirank", B=10000)
        print(f"    TriRank(COT in place of DoC) − TriRank {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}", flush=True)


# ------------------------------------------------------------------ full fine-tuning
class PredsFT:
    def __init__(self):
        self.c = {}; self.yy = {}
    def _z(self, lid):
        if lid not in self.c:
            self.c[lid] = dict(np.load(os.path.join(ROOT, "results", "preds_ft", lid + ".npz")))
        return self.c[lid]
    def get(self, r, key, d):
        z = self._z(r["id"]); self.yy.setdefault(d, z[f"y_{d}"]); return z[f"{key}_{r['id']}__{d}"]
    def y(self, d):
        return self.yy[d]


def sec_ft(dsets):
    print("\n== R9b: full fine-tuning pools (backbone trainable; POST HOC)")
    rows = [json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "results", "train_ft", "*.json"))]
    for ds in dsets:
        P = PredsFT(); res, res_ad = {}, {}
        pool = [r for r in rows if r["dataset"] == ds]
        for t in sorted(set(r["target"] for r in pool)):
            Rd = {(r["arch"], r["obj"]): r for r in pool if r["target"] == t}
            if set(Rd) != set(KEYS):
                print(f"  {ds} {t}: pool incomplete ({len(Rd)}/40) -> skipped"); continue
            R = [Rd[k] for k in KEYS]; S = R[0]["sources"]
            fold = {}
            for r in rows:
                if r["dataset"] == f"{ds}_x{t}":
                    fold.setdefault(r["target"], {})[(r["arch"], r["obj"])] = r
            full = set(fold) == set(S) and all(set(f) == set(KEYS) for f in fold.values())
            for r in R:
                P.get(r, "P", t)
                for s in S:
                    P.get(r, "P", s)
            d = dict(t=t, R=R, S=S, folds=[fold[s] for s in S] if full else None, y=np.array([r["ood_acc"] for r in R]))
            p = prims(P, d); n = len(R); C = p["C"]
            if full:
                F, y = combine(d, p)
            else:
                F = {k: p[k] for k in ["id", "doc", "atc", "ac", "negent"]}; y = d["y"]
                F["agr"] = agree(p["preds"], range(n), C)
            F["entropy"] = F["negent"]
            F["trirank0"] = zr(F["id"]) + zr(F["doc"]) + zr(agree(p["preds"], top_of(zr(F["id"]) + zr(F["doc"]), n), C))
            res[t] = (F, y)
        if not res:
            continue
        has_tri = all("trirank" in res[t][0] for t in res)
        ks = ["id", "doc", "atc", "ac", "agr", "entropy", "trirank0"] + (["gl2", "trirank"] if has_tri else [])
        print(f"  {ds} full fine-tuning, targets {sorted(res)} (LOSO folds {'complete' if has_tri else 'not used'})")
        print("    mean ρ  " + " ".join(f"{k}={mr(res, k):.3f}" for k in ks))
        print("    per target trirank0 " + " ".join(f"{rho(res[t][0]['trirank0'], res[t][1]):+.3f}" for t in sorted(res)) +
              " | id " + " ".join(f"{rho(res[t][0]['id'], res[t][1]):+.3f}" for t in sorted(res)))
        for a in (["trirank0"] + (["trirank"] if has_tri else [])):
            for b in ["id", "doc", "atc", "agr", "entropy"] + (["gl2"] if a == "trirank" else []):
                o, l, h, pv = boot(res, a, b)
                print(f"    {a:8s} − {b:8s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {pv:.4f}  wins {sum(rho(res[t][0][a], res[t][1]) > rho(res[t][0][b], res[t][1]) for t in res)}/{len(res)}", flush=True)
        # reference: the adapter pool on the same targets, and how much the regimes differ
        Pa, data = load(ds)
        acc_ad = {t: data[t]["y"] for t in res if t in data}
        print("    target accuracy, mean over recipes: full FT " + " ".join(f"{res[t][1].mean():.3f}" for t in sorted(res)) +
              " | adapters " + " ".join(f"{acc_ad[t].mean():.3f}" for t in sorted(acc_ad)))
        print("    ρ(target acc full FT, target acc adapters) per target " + " ".join(f"{rho(res[t][1], acc_ad[t]):+.3f}" for t in sorted(acc_ad)))


if __name__ == "__main__":
    sec = sys.argv[1]; dsets = sys.argv[2:] or DEV + FRESH
    print(f"review9 section {sec} on {dsets}", flush=True)
    {"uda": sec_uda, "ft": sec_ft}[sec](dsets)
