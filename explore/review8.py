"""Reviewer round for Phase 8 (TriRank). POST HOC analyses (the registered verdicts are those of tools/eval_p8.py, frozen).
Every section first re-derives TriRank and checks it equals the frozen eval_p8.scores() output (max |diff| printed).

Sections (python explore/review8.py <section> [datasets...]):
  exact   R2  exact recipe-cluster bootstrap p-values (B = 10000), Holm over the 4 primary tests, joint pooled test over all
              fresh targets (recipes resampled jointly, respecting cross-target dependence), DL random effects over targets
  ablate  R3/R4  component ablations, top-fraction / weighting / z-score sensitivity, a no-retraining variant
              (TriRank-0 = ID + DoC + elite agreement), training-cost table
  select  R5  model-selection metrics: top-1 regret (pp), top-3 hit rate, Kendall tau
  modern  R6  modern label-free baselines from full target softmax (results/preds_full): Nuclear Norm (Deng et al. 2023),
              COT (Lu et al. 2023), average energy, average negative entropy, ALine-D (Baek et al. 2022), rank-average of
              all label-free target estimators; TriRank with COT in place of DoC
  nsize   R7  number of unlabelled target images: 50 .. 1000 (20 random subsamples each)
  pool    R8  pool size (random sub-pools of 10/20/30 recipes, 100 draws) and leave-one-architecture-family-out
  labels  R9  break-even against accuracy measured on m LABELLED target images (m = 10 .. 500, 50 draws)
  lodo    R10 leave-one-dataset-out rerun of the round-2 selection rule on the 8 design datasets
  seed    R1  seed-1 replication (results/preds_s1), cross-seed prediction, mean-of-seeds ground truth, noise ceiling
"""
import os, sys, glob, warnings, itertools
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import rankdata, norm, kendalltau
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from eval_p6 import gl2
import eval_p8 as F8
ROOT = os.path.expanduser("~/ace")
ARCHS, OBJS = F8.ARCHS, F8.OBJS
KEYS = [(a, o) for a in sorted(ARCHS) for o in sorted(OBJS)]
ALLS = [r for r in E.load(os.path.join(ROOT, "results", "train")) if r.get("reg") == "none" and r["arch"] in ARCHS]
DEV = ["pacs", "officehome", "terra", "iwildcam", "camelyon", "iwildcam2", "fmow", "domainnet"]
FRESH = ["iwildcam3", "domainnet2"]
FAM = {"resnet": ["resnet18", "resnet34", "resnet50"], "vit/deit": ["vit_base", "vit_small", "deit_small"], "clip": ["vit_clip"],
       "mobile": ["mobilenetv2", "efficientnet_b0"], "convnext": ["convnext_tiny"]}
rho, zr = F8.rho, F8.zr


def z(v): v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-12)
def pr(v): return norm.ppf(np.clip(np.asarray(v, float), 1e-3, 1 - 1e-3))


class Preds:
    def __init__(self, ds, pdir="preds"):
        self.z = {f.split("__")[-1][:-4]: np.load(f) for f in glob.glob(os.path.join(ROOT, "results", pdir, f"{ds}__*.npz"))}
        self.c = {}
    def get(self, r, key, d):
        k = (r["arch"], f"{key}_{r['id']}__{d}")
        if k not in self.c:
            self.c[k] = self.z[k[0]][k[1]]
        return self.c[k]
    def y(self, d):
        k = ("_y", d)
        if k not in self.c:
            self.c[k] = next(iter(self.z.values()))[f"y_{d}"]
        return self.c[k]


def load(ds, seed=0, pdir="preds"):
    P = Preds(ds, pdir); rows = [r for r in ALLS if r["dataset"] == ds and r.get("seed", 0) == seed]
    out = {}
    for t in sorted(set(r["target"] for r in rows)):
        Rd = {(r["arch"], r["obj"]): r for r in rows if r["target"] == t}
        fold = {}
        for r in ALLS:
            if r["dataset"] == f"{ds}_x{t}" and r.get("seed", 0) == seed:
                fold.setdefault(r["target"], {})[(r["arch"], r["obj"])] = r
        S = next(iter(Rd.values()))["sources"]
        if set(Rd) != set(KEYS) or set(fold) != set(S) or any(set(f) != set(KEYS) for f in fold.values()):
            print(f"  {ds} {t} seed {seed}: incomplete -> skipped", flush=True); continue
        R = [Rd[k] for k in KEYS]
        out[t] = dict(t=t, R=R, S=S, folds=[fold[s] for s in S], y=np.array([r["ood_acc"] for r in R]))
    return P, out


def agree(preds, members, C):
    """Agreement of every model with the leave-one-out majority vote of `members` (identical to eval_p8.vote_agree)."""
    m = preds.shape[1]; ar = np.arange(m); V = np.zeros((m, C), np.int32); ms = set(int(j) for j in members)
    for j in ms:
        V[ar, preds[j]] += 1
    out = np.zeros(len(preds))
    for i in range(len(preds)):
        if i in ms:
            V[ar, preds[i]] -= 1; out[i] = (preds[i] == V.argmax(1)).mean(); V[ar, preds[i]] += 1
        else:
            out[i] = (preds[i] == V.argmax(1)).mean()
    return out


def prims(P, d, idx=None):
    """Per-learner primitives on the target sample (optionally a subset idx of it)."""
    R, S, t = d["R"], d["S"], d["t"]; sel = (lambda a: a) if idx is None else (lambda a: a[idx])
    o = {k: [] for k in ["id", "doc", "atc", "ac", "negent"]}
    for r in R:
        ida = float(np.mean([(P.get(r, "P", s) == P.y(s)).mean() for s in S]))
        cid = np.concatenate([P.get(r, "C", s).astype(np.float32) for s in S]); ct = sel(P.get(r, "C", t).astype(np.float32))
        nid = -np.concatenate([P.get(r, "E", s).astype(np.float32) for s in S]); nt = sel(-P.get(r, "E", t).astype(np.float32))
        o["id"].append(ida); o["doc"].append(ida - (cid.mean() - ct.mean())); o["ac"].append(ct.mean())
        o["atc"].append((nt > np.quantile(nid, 1 - ida)).mean()); o["negent"].append(nt.mean())
    o = {k: np.array(v) for k, v in o.items()}
    o["preds"] = np.stack([sel(P.get(r, "P", t)) for r in R]).astype(np.int64)
    o["C"] = int(max(o["preds"].max(), max(P.y(s).max() for s in S))) + 1
    return o


def top_of(score, n, q=0.25):
    return np.argsort(-score)[:max(3, int(round(q * n)))]


def combine(d, p, sub=None, variants=False):
    sub = np.arange(len(d["R"])) if sub is None else np.asarray(sub); n = len(sub)
    R = [d["R"][i] for i in sub]; g = gl2(R, d["folds"])[0]
    F = {k: p[k][sub] for k in ["id", "doc", "atc", "ac", "negent"]}; F["gl2"] = g
    preds = p["preds"][sub]; C = p["C"]
    F["agr"] = agree(preds, range(n), C)
    F["agr_top"] = agree(preds, top_of(zr(g) + zr(F["doc"]), n), C)
    F["trirank"] = zr(g) + zr(F["doc"]) + zr(F["agr_top"])
    if variants:
        F["gl2+doc"] = zr(g) + zr(F["doc"])
        F["gl2+agrtop"] = zr(g) + zr(F["agr_top"])
        F["doc+agrtop(doc)"] = zr(F["doc"]) + zr(agree(preds, top_of(zr(F["doc"]), n), C))
        F["trirank0(id,doc)"] = zr(F["id"]) + zr(F["doc"]) + zr(agree(preds, top_of(zr(F["id"]) + zr(F["doc"]), n), C))
        F["gl2+doc+agr(all)"] = zr(g) + zr(F["doc"]) + zr(F["agr"])
        for q in (0.10, 0.50):
            F[f"q={q:.2f}"] = zr(g) + zr(F["doc"]) + zr(agree(preds, top_of(zr(g) + zr(F["doc"]), n, q), C))
        F["gl2+atc+agrtop(atc)"] = zr(g) + zr(F["atc"]) + zr(agree(preds, top_of(zr(g) + zr(F["atc"]), n), C))
        F["zscore"] = z(g) + z(F["doc"]) + z(F["agr_top"])
        F["2*gl2"] = 2 * zr(g) + zr(F["doc"]) + zr(F["agr_top"])
        F["2*doc"] = zr(g) + 2 * zr(F["doc"]) + zr(F["agr_top"])
        F["2*agrtop"] = zr(g) + zr(F["doc"]) + 2 * zr(F["agr_top"])
    return F, d["y"][sub]


def check(P, data, ds):
    mx = 0.0
    for t, d in data.items():
        ref = F8.scores(d["R"], d["S"], t, d["folds"], P)["trirank"]; mine = combine(d, prims(P, d))[0]["trirank"]
        mx = max(mx, float(np.abs(ref - mine).max()))
    print(f"  [check] {ds}: max |TriRank(review) - TriRank(frozen eval_p8)| = {mx:.2e} {'OK' if mx < 1e-9 else 'MISMATCH'}", flush=True)


def boot(res, a, b, B=2000, seed=0, n=40):
    """res: {target: (F, y)}; recipe-cluster bootstrap (same recipe draw for every target) of mean Δρ(a − b)."""
    rng = np.random.default_rng(seed); T = sorted(res)
    d = lambda t, ix: rho(res[t][0][a][ix], res[t][1][ix]) - rho(res[t][0][b][ix], res[t][1][ix])
    o = np.mean([d(t, np.arange(n)) for t in T])
    bs = np.array([np.mean([d(t, ix) for t in T]) for ix in (rng.integers(0, n, n) for _ in range(B))])
    l, h = np.percentile(bs, [2.5, 97.5]); p = max(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())), 1.0 / B)
    return o, l, h, p


def dl(d, se):
    d, se = np.array(d), np.maximum(np.array(se), 1e-4); w = 1 / se ** 2; m = (w * d).sum() / w.sum()
    Q = (w * (d - m) ** 2).sum(); tau2 = max(0, (Q - (len(d) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    w2 = 1 / (se ** 2 + tau2); m2 = (w2 * d).sum() / w2.sum(); s2 = np.sqrt(1 / w2.sum()); return m2, m2 - 1.96 * s2, m2 + 1.96 * s2, tau2


def mr(res, k):
    return np.mean([rho(res[t][0][k], res[t][1]) for t in res])


def build(dsets, variants=False, seed=0, pdir="preds", do_check=True):
    ALLR = {}
    for ds in dsets:
        P, data = load(ds, seed, pdir)
        if not data:
            continue
        if do_check and seed == 0 and pdir == "preds":
            check(P, data, ds)
        ALLR[ds] = {t: combine(d, prims(P, d), variants=variants) for t, d in data.items()}
    return ALLR


def tag(ds): return "FRESH" if ds in FRESH else "dev"


# ------------------------------------------------------------------ sections
def sec_exact(dsets):
    ALLR = build(dsets); B = 10000
    print("\n== R2: exact recipe-cluster bootstrap p-values (B = 10000, two-sided)")
    prim = []
    for ds in [d for d in dsets if d in FRESH]:
        for b in ["id", "doc", "gl2", "atc", "agr", "ac"]:
            o, l, h, p = boot(ALLR[ds], "trirank", b, B)
            print(f"  {ds:10s} TriRank − {b:4s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}", flush=True)
            if b in ("id", "doc"):
                prim.append((p, f"{ds} H8.{1 if b == 'id' else 2}"))
    if prim:
        print("  Holm over the 4 primary tests:")
        m = len(prim)
        for i, (p, name) in enumerate(sorted(prim)):
            print(f"    {name:18s} p = {p:.4f}  Holm threshold {0.05 / (m - i):.4f}  adj p = {min(1, max(pp * (m - j) for j, (pp, _) in enumerate(sorted(prim)[:i + 1]))):.4f}")
    fr = {(ds, t): v for ds in dsets if ds in FRESH for t, v in ALLR[ds].items()}
    if fr:
        print(f"\n  Joint test over all {len(fr)} fresh targets (one recipe draw shared by all targets of both datasets):")
        for b in ["id", "doc", "gl2", "atc", "agr", "ac"]:
            o, l, h, p = boot(fr, "trirank", b, B)
            # DL random effects over targets (per-target bootstrap SE; ignores shared recipes, reported for completeness)
            D, SE = [], []
            for k in sorted(fr):
                one = {k: fr[k]}; oo, ll, hh, _ = boot(one, "trirank", b, 2000); D.append(oo); SE.append((hh - ll) / 3.92)
            m2, lo2, hi2, tau2 = dl(D, SE)
            print(f"    TriRank − {b:4s} mean {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f} | DL over targets {m2:+.3f} ({lo2:+.3f},{hi2:+.3f}) tau² {tau2:.4f} | targets > 0: {sum(x > 0 for x in D)}/{len(D)}", flush=True)
    print("\n== Overview: mean per-target ρ on every dataset (dev = used to design TriRank; FRESH = registered tests)")
    ks = ["id", "gl2", "doc", "atc", "ac", "agr", "trirank"]
    print("  " + f"{'dataset':11s}{'':6s}" + "".join(f"{k:>9s}" for k in ks))
    for ds in dsets:
        print(f"  {ds:11s}{tag(ds):6s}" + "".join(f"{mr(ALLR[ds], k):9.3f}" for k in ks))
    D, SE = [], []
    for ds in dsets:
        o, l, h, _ = boot(ALLR[ds], "trirank", "id", 2000); D.append(o); SE.append((h - l) / 3.92)
    m2, lo2, hi2, _ = dl(D, SE)
    print(f"  DL pooled TriRank − ID over these {len(dsets)} datasets: {m2:+.3f} ({lo2:+.3f},{hi2:+.3f}); worst dataset {min(D):+.3f}")


def sec_ablate(dsets):
    ALLR = build(dsets, variants=True)
    V = ["trirank", "gl2+doc", "gl2+agrtop", "doc+agrtop(doc)", "trirank0(id,doc)", "gl2+doc+agr(all)", "q=0.10", "q=0.50",
         "gl2+atc+agrtop(atc)", "zscore", "2*gl2", "2*doc", "2*agrtop"]
    print("\n== R3/R4: ablations (POST HOC). mean ρ per dataset; Δ vs ID / vs TriRank with recipe-cluster 95% CI on FRESH sets")
    for v in V:
        line = f"  {v:20s}" + " ".join(f"{ds[:6]} {mr(ALLR[ds], v):.3f}" for ds in dsets)
        line += f" | dev mean {np.mean([mr(ALLR[ds], v) for ds in dsets if ds in DEV]):.3f}" if any(ds in DEV for ds in dsets) else ""
        print(line, flush=True)
        for ds in [d for d in dsets if d in FRESH]:
            o1, l1, h1, _ = boot(ALLR[ds], v, "id"); o2, l2, h2, _ = boot(ALLR[ds], v, "trirank") if v != "trirank" else (0, 0, 0, 1)
            print(f"      {ds:10s} vs ID {o1:+.3f} ({l1:+.3f},{h1:+.3f})   vs TriRank {o2:+.3f} ({l2:+.3f},{h2:+.3f})", flush=True)
    print("\n== R4: training cost (sum of recorded train_time, seed 0): base pool vs LOSO folds")
    for ds in dsets:
        b = sum(r.get("train_time", 0) for r in ALLS if r["dataset"] == ds and r.get("seed", 0) == 0)
        f = sum(r.get("train_time", 0) for r in ALLS if r["dataset"].startswith(ds + "_x") and r.get("seed", 0) == 0)
        nb = sum(1 for r in ALLS if r["dataset"] == ds and r.get("seed", 0) == 0); nf = sum(1 for r in ALLS if r["dataset"].startswith(ds + "_x") and r.get("seed", 0) == 0)
        print(f"  {ds:11s} base {nb:4d} runs {b / 3600:6.2f} GPU-h | LOSO {nf:4d} runs {f / 3600:6.2f} GPU-h | ratio {f / max(b, 1):.2f}x")


def sec_select(dsets):
    ALLR = build(dsets); ks = ["id", "gl2", "doc", "atc", "ac", "agr", "trirank"]
    print("\n== R5: model selection. per dataset mean over targets: top-1 regret (pp, lower better) | top-3 hit (best model in"
          " the score's top 3) | Kendall tau")
    for ds in dsets:
        res = ALLR[ds]; print(f"  {ds} ({tag(ds)})")
        for k in ks:
            reg = np.mean([100 * (y.max() - y[np.argmax(F[k])]) for F, y in res.values()])
            hit = np.mean([float(np.argmax(y) in np.argsort(-F[k])[:3]) for F, y in res.values()])
            tau = np.mean([kendalltau(F[k], y)[0] for F, y in res.values()])
            print(f"    {k:8s} regret {reg:6.2f}  top3 {hit:.2f}  tau {tau:+.3f}")
    for k in ks:
        regs = [np.mean([100 * (y.max() - y[np.argmax(F[k])]) for F, y in ALLR[ds].values()]) for ds in dsets]
        print(f"  mean regret over datasets {k:8s} {np.mean(regs):.2f} pp (FRESH only: "
              f"{np.mean([r for r, ds in zip(regs, dsets) if ds in FRESH]) if any(ds in FRESH for ds in dsets) else float('nan'):.2f})")


def sinkhorn_cot(S, pi, eps=0.01, it=500):
    M = 1.0 - S.astype(np.float64); n = len(S); a = np.full(n, 1.0 / n); K = np.exp(-M / eps); u = np.ones(n)
    for _ in range(it):
        v = pi / (K.T @ u + 1e-300); u = a / (K @ v + 1e-300)
    return float(((u[:, None] * K * v[None, :]) * M).sum())


def aline_d(predsT, predsI, idacc):
    n = len(predsT); I, J = np.triu_indices(n, 1)
    At = pr([(predsT[i] == predsT[j]).mean() for i, j in zip(I, J)]); Ai = pr([(predsI[i] == predsI[j]).mean() for i, j in zip(I, J)])
    a, b = np.polyfit(Ai, At, 1); u = pr(idacc)
    A = np.zeros((len(I), n)); A[np.arange(len(I)), I] = 0.5; A[np.arange(len(I)), J] = 0.5
    rhs = At + a * (0.5 * (u[I] + u[J]) - Ai)
    return np.linalg.lstsq(A, rhs, rcond=None)[0]


def sec_modern(dsets):
    print("\n== R6: modern label-free baselines (POST HOC; full softmax from results/preds_full, base learners, seed 0)")
    ks = ["id", "doc", "atc", "agr", "nuc", "cot", "energy", "negent", "aline_d", "ra_all", "trirank", "trirank_cot"]
    ALLR = {}
    for ds in dsets:
        P, data = load(ds); PF = Preds(ds, "preds_full")
        if len(PF.z) != len(ARCHS):
            print(f"  {ds}: preds_full incomplete ({len(PF.z)}) -> skipped"); continue
        res = {}
        for t, d in data.items():
            p = prims(P, d); F, y = combine(d, p); n = len(d["R"]); C = p["C"]
            pi = np.bincount(np.concatenate([P.y(s) for s in d["S"]]), minlength=C).astype(float); pi /= pi.sum()
            nuc, cot, en = [], [], []
            for r in d["R"]:
                S = PF.get(r, "S", t).astype(np.float64); S = S / S.sum(1, keepdims=True)
                Cp = S.shape[1]; pp = np.zeros(Cp); pp[:min(Cp, C)] = pi[:min(Cp, C)]; pp /= pp.sum()
                nuc.append(np.linalg.norm(S, "nuc") / np.sqrt(len(S) * min(len(S), Cp)))
                cot.append(1 - sinkhorn_cot(S, pp)); en.append(PF.get(r, "L", t).astype(np.float64).mean())
            F["nuc"], F["cot"], F["energy"] = np.array(nuc), np.array(cot), np.array(en)
            predsI = np.stack([np.concatenate([P.get(r, "P", s) for s in d["S"]]) for r in d["R"]]).astype(np.int64)
            F["aline_d"] = aline_d(p["preds"], predsI, p["id"])
            F["ra_all"] = sum(zr(F[k]) for k in ["doc", "atc", "ac", "agr", "nuc", "cot", "energy", "aline_d"])
            F["trirank_cot"] = zr(F["gl2"]) + zr(F["cot"]) + zr(agree(p["preds"], top_of(zr(F["gl2"]) + zr(F["cot"]), n), C))
            res[t] = (F, y)
        ALLR[ds] = res
        print(f"  {ds:11s}{tag(ds):6s}" + " ".join(f"{k}={mr(res, k):.3f}" for k in ks), flush=True)
    for ds in [d for d in ALLR if d in FRESH]:
        for b in ["nuc", "cot", "energy", "aline_d", "ra_all"]:
            o, l, h, p = boot(ALLR[ds], "trirank", b)
            print(f"    {ds:10s} TriRank − {b:8s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}", flush=True)
    dv = [d for d in ALLR if d in DEV]
    if dv:
        print("  dev mean " + " ".join(f"{k}={np.mean([mr(ALLR[d], k) for d in dv]):.3f}" for k in ks))


def sec_nsize(dsets, reps=20):
    print("\n== R7: number of unlabelled target images (GL2 unaffected; DoC/agreement/TriRank recomputed on random subsamples)")
    for ds in dsets:
        P, data = load(ds); rng = np.random.default_rng(0); out = {}
        for m in [50, 100, 250, 500, 1000, None]:
            vals = {k: [] for k in ["doc", "agr_top", "trirank", "id"]}
            for _ in range(1 if m is None else reps):
                for t, d in data.items():
                    nt = len(P.y(t)); idx = None if (m is None or m >= nt) else np.sort(rng.choice(nt, m, replace=False))
                    F, y = combine(d, prims(P, d, idx))
                    for k in vals:
                        vals[k].append(rho(F[k], y))
            out[m] = {k: np.mean(v) for k, v in vals.items()}
        print(f"  {ds:11s}{tag(ds):6s} " + " | ".join(f"n={'all' if m is None else m}: TriRank {v['trirank']:.3f} DoC {v['doc']:.3f}" for m, v in out.items())
              + f" | ID {out[None]['id']:.3f}", flush=True)


def sec_pool(dsets, draws=100):
    print("\n== R8: pool size and composition. Δρ(TriRank − ID) and Δρ(TriRank − DoC), everything recomputed inside the sub-pool")
    for ds in dsets:
        P, data = load(ds); rng = np.random.default_rng(0); pp = {t: prims(P, d) for t, d in data.items()}
        line = f"  {ds:11s}{tag(ds):6s}"
        for k in [10, 20, 30]:
            di, dd = [], []
            for _ in range(draws):
                sub = np.sort(rng.choice(40, k, replace=False))
                for t, d in data.items():
                    F, y = combine(d, pp[t], sub)
                    di.append(rho(F["trirank"], y) - rho(F["id"], y)); dd.append(rho(F["trirank"], y) - rho(F["doc"], y))
            line += f" | k={k}: vs ID {np.mean(di):+.3f} (>0 {np.mean(np.array(di) > 0):.0%}) vs DoC {np.mean(dd):+.3f}"
        print(line, flush=True)
        fl = "      leave-family-out:"
        for fam, al in FAM.items():
            sub = [i for i, (a, o) in enumerate(KEYS) if a not in al]; di = []
            for t, d in data.items():
                F, y = combine(d, pp[t], sub); di.append(rho(F["trirank"], y) - rho(F["id"], y))
            fl += f" -{fam} {np.mean(di):+.3f}"
        print(fl, flush=True)


def sec_labels(dsets, reps=50):
    print("\n== R9: TriRank (unlabelled) vs accuracy on m LABELLED target images (random draws from the same target sample)")
    for ds in dsets:
        P, data = load(ds); rng = np.random.default_rng(0); tri = []; lab = {m: [] for m in [10, 20, 50, 100, 200, 500]}
        for t, d in data.items():
            p = prims(P, d); F, y = combine(d, p); tri.append(rho(F["trirank"], y)); yt = P.y(t)
            for m in lab:
                for _ in range(reps):
                    ix = rng.choice(len(yt), min(m, len(yt)), replace=False)
                    lab[m].append(rho((p["preds"][:, ix] == yt[ix]).mean(1), y))
        be = next((m for m in lab if np.mean(lab[m]) >= np.mean(tri)), None)
        print(f"  {ds:11s}{tag(ds):6s} TriRank {np.mean(tri):.3f} | labelled: " + " ".join(f"m={m} {np.mean(v):.3f}" for m, v in lab.items())
              + f" | break-even m ≈ {be if be else '>500'}", flush=True)


def sec_lodo():
    print("\n== R10: leave-one-dataset-out rerun of the round-2 selection rule (largest DL-pooled Δ vs ID, subject to no"
          " dataset significantly worse than ID, GL2 or DoC), on the 8 design datasets")
    src = open(os.path.join(HERE, "explore", "p8_dev2.py")).read().split("\nALLRES = {}")[0]
    ns = {"__file__": os.path.join(HERE, "explore", "p8_dev2.py")}; exec(compile(src, "p8_dev2_defs", "exec"), ns)
    import io, contextlib
    ALLRES = {}
    for ds in DEV:
        with contextlib.redirect_stdout(io.StringIO()):
            ALLRES[ds] = ns["run"](ds)
    cands = ["hosc_sel", "hosc_lin", "ra_gl2_doc", "ra_gl2_doc_atc", "ra_gl2_doc_agr", "relw", "relw_gl2", "agr_top", "ra_gl2_doc_agrtop"]
    C = {}
    for ds in DEV:
        for a in cands:
            for b in ["id", "gl2", "doc"]:
                o, l, h, _ = boot(ALLRES[ds], a, b); C[(ds, a, b)] = (o, l, h)
    def choose(dsl):
        best, bv = None, -9
        for a in cands:
            if any(C[(ds, a, b)][2] < 0 for ds in dsl for b in ["id", "gl2", "doc"]):
                continue
            m = dl([C[(ds, a, "id")][0] for ds in dsl], [(C[(ds, a, "id")][2] - C[(ds, a, "id")][1]) / 3.92 for ds in dsl])[0]
            if m > bv:
                best, bv = a, m
        return best, bv
    print(f"  all 8: selected {choose(DEV)}")
    for ho in DEV:
        sel, v = choose([d for d in DEV if d != ho])
        o = C[(ho, sel, "id")] if sel else (np.nan,) * 3; ot = C[(ho, "ra_gl2_doc_agrtop", "id")]
        print(f"  hold out {ho:11s}: selected {sel} (pooled Δ {v:+.3f}); held-out Δ vs ID {o[0]:+.3f} ({o[1]:+.3f},{o[2]:+.3f})"
              f" | TriRank held-out Δ {ot[0]:+.3f}", flush=True)


def sec_seed(dsets):
    print("\n== R1: seed replication (seed-1 pool, seed-1 LOSO folds, seed-1 predictions in results/preds_s1)")
    for ds in dsets:
        P1, d1 = load(ds, 1, "preds_s1"); P0, d0 = load(ds, 0, "preds")
        if not d1 or len(P1.z) != len(ARCHS):
            print(f"  {ds}: seed 1 incomplete -> skipped"); continue
        r1 = {t: combine(d, prims(P1, d)) for t, d in d1.items()}; r0 = {t: combine(d, prims(P0, d)) for t, d in d0.items() if t in r1}
        print(f"  {ds} ({tag(ds)}), targets {sorted(r1)}")
        print("    seed 1 mean ρ: " + " ".join(f"{k}={mr(r1, k):.3f}" for k in ["id", "gl2", "doc", "atc", "ac", "agr", "trirank"]))
        for b in ["id", "doc", "gl2", "atc", "agr", "ac"]:
            o, l, h, p = boot(r1, "trirank", b)
            print(f"    seed-1 replication TriRank − {b:4s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}  targets>0 "
                  f"{sum(rho(r1[t][0]['trirank'], r1[t][1]) > rho(r1[t][0][b], r1[t][1]) for t in r1)}/{len(r1)}", flush=True)
        ceil = [rho(r0[t][1], r1[t][1]) for t in r1]
        print(f"    noise ceiling ρ(acc seed 0, acc seed 1) per target " + " ".join(f"{c:.3f}" for c in ceil) + f" mean {np.mean(ceil):.3f}")
        xs = {t: (r0[t][0], r1[t][1]) for t in r1}; mg = {t: ({k: (r0[t][0][k] + r1[t][0][k]) / 2 for k in ["id", "doc", "gl2", "trirank"]}, (r0[t][1] + r1[t][1]) / 2) for t in r1}
        for name, rr in [("cross-seed (seed-0 scores → seed-1 acc)", xs), ("mean of 2 seeds (scores and acc)", mg)]:
            line = f"    {name}: " + " ".join(f"{k}={mr(rr, k):.3f}" for k in ["id", "gl2", "doc", "trirank"])
            for b in ["id", "doc"]:
                o, l, h, p = boot(rr, "trirank", b); line += f" | − {b} {o:+.3f} ({l:+.3f},{h:+.3f})"
            print(line, flush=True)
        st = [rho(r0[t][0]["trirank"], r1[t][0]["trirank"]) for t in r1]; si = [rho(r0[t][0]["id"], r1[t][0]["id"]) for t in r1]
        print(f"    score stability across seeds: TriRank {np.mean(st):.3f}, ID {np.mean(si):.3f}")


if __name__ == "__main__":
    sec = sys.argv[1]; dsets = sys.argv[2:] or DEV + FRESH
    print(f"review8 section {sec} on {dsets}", flush=True)
    {"exact": sec_exact, "ablate": sec_ablate, "select": sec_select, "modern": sec_modern, "nsize": sec_nsize, "pool": sec_pool,
     "labels": sec_labels, "seed": sec_seed}.get(sec, lambda d: sec_lodo())(dsets)
