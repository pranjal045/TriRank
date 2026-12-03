"""Reviewer round 12 (POST HOC; the registered verdicts remain those of tools/eval_p8.py and tools/eval_p11.py, frozen).
Every section reuses review8/review9, whose check() first verifies that the frozen TriRank is reproduced exactly.

  ident    re-streamed VLCS/NICO++ data are identical to the data of the registered run: argmax of the new full-softmax dump
           (results/preds_full) equals the stored registered predictions (results/preds) for every learner and domain
  overview mean rho per dataset for the two new families (ID, LB, DoC, ATC, AC, agreement, TriRank, TriRank-0);
           DerSimonian-Laird random effects of TriRank - ID and TriRank-0 - ID over the 4 fresh datasets (with a 95%
           prediction interval) and over all 12 datasets
  select   top-1 regret (pp), top-3 hit rate and Kendall tau on all 4 fresh datasets
  ablate   elite vs plain agreement and single-term removals on VLCS/NICO++ (per dataset and jointly over 8 targets)
  uda      every prediction-space baseline of Table 3 on VLCS/NICO++ (entropy, SND, IWCV, DEV, Nuclear Norm, COT, energy,
           ALine-D, rank average); per dataset, jointly over the 8 new targets and over all 14 fresh targets
  feat     feature-space baselines (explore/featbase.py) on VLCS/NICO++; jointly over 8 and over 14 fresh targets
python explore/review12.py all
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import kendalltau, t as tdist
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "explore"))
import review8 as R8
import review9 as R9
from review8 import load, prims, combine, boot, mr, agree, top_of, zr, Preds, DEV, ARCHS
ROOT = R8.ROOT
OLD, NEW = ["iwildcam3", "domainnet2"], ["vlcs", "nico"]
FRESH4 = OLD + NEW


def t0(d, p, F):
    n, C = len(d["R"]), p["C"]
    F["trirank0"] = zr(F["id"]) + zr(F["doc"]) + zr(agree(p["preds"], top_of(zr(F["id"]) + zr(F["doc"]), n), C))
    F["no_elite"] = zr(F["gl2"]) + zr(F["doc"]) + zr(F["agr"])
    F["no_lb"] = zr(F["doc"]) + zr(F["agr_top"]); F["no_doc"] = zr(F["gl2"]) + zr(F["agr_top"]); F["no_agr"] = zr(F["gl2"]) + zr(F["doc"])
    return F


CACHE = {}
def res_of(ds):
    if ds not in CACHE:
        P, data = load(ds); R8.check(P, data, ds); out = {}
        for t, d in data.items():
            p = prims(P, d); F, y = combine(d, p); out[t] = (t0(d, p, F), y)
        CACHE[ds] = out
    return CACHE[ds]


def dl_pi(D, SE):
    m, lo, hi, tau2 = R8.dl(D, SE); k = len(D)
    w2 = 1 / (np.maximum(np.array(SE), 1e-4) ** 2 + tau2); se_m = np.sqrt(1 / w2.sum())
    q = tdist.ppf(0.975, k - 2) if k > 2 else np.nan; h = q * np.sqrt(tau2 + se_m ** 2)
    return m, lo, hi, m - h, m + h, tau2


def sec_ident():
    print("== R12a: identity of the re-streamed data (argmax of new full softmax vs registered predictions)")
    # The full dump stores S_ (full softmax) only on each learner's own target, but P_ (argmax) and idx_ (sampled image
    # indices) on every domain, for every base learner. Compare those with the registered archive key by key.
    for ds in NEW:
        P = Preds(ds); PF = Preds(ds, "preds_full"); tot = same = nk = nidx = idx_ok = sarg = sarg_ok = 0
        if len(PF.z) != len(ARCHS):
            print(f"  {ds}: preds_full incomplete ({len(PF.z)})"); continue
        for arch, zf in PF.z.items():
            zo = P.z[arch]
            for k in zf.files:
                if k.startswith("idx_"):
                    nidx += 1; idx_ok += int(np.array_equal(zf[k], zo[k]))
                elif k.startswith("P_"):
                    a, b = zf[k], zo[k]; nk += 1; tot += len(b); same += int((a == b).sum())
                elif k.startswith("S_"):
                    a = zf[k].astype(np.float32).argmax(1); b = zf["P_" + k[2:]]; sarg += len(b); sarg_ok += int((a == b).sum())
        print(f"  {ds}: sampled indices identical in {idx_ok}/{nidx} domain archives; {same}/{tot} predictions identical "
              f"({100 * same / tot:.3f}%) over {nk} learner-domain pairs; argmax(full softmax) = stored argmax for "
              f"{sarg_ok}/{sarg} ({100 * sarg_ok / max(sarg, 1):.3f}%; float16 ties may differ)", flush=True)


def sec_overview():
    print("\n== R12b: per-dataset mean rho on the new families; random effects")
    ks = ["id", "gl2", "doc", "atc", "ac", "agr", "trirank", "trirank0"]
    for ds in NEW:
        print(f"  {ds:6s} " + " ".join(f"{k}={mr(res_of(ds), k):.3f}" for k in ks), flush=True)
        for b in ["id", "doc", "gl2"]:
            o, l, h, p = boot(res_of(ds), "trirank0", b)
            print(f"    TriRank-0 − {b:4s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}")
    for name, dsets in [("4 fresh datasets", FRESH4), ("all 12 datasets", DEV + FRESH4)]:
        for a in ["trirank", "trirank0"]:
            D, SE = [], []
            for ds in dsets:
                o, l, h, _ = boot(res_of(ds), a, "id", 2000); D.append(o); SE.append((h - l) / 3.92)
            m, lo, hi, plo, phi, tau2 = dl_pi(D, SE)
            print(f"  DL {a:8s} − ID over {name}: {m:+.3f} (CI {lo:+.3f},{hi:+.3f}; 95% PI {plo:+.3f},{phi:+.3f}) tau² {tau2:.4f}; "
                  f"per dataset " + " ".join(f"{x:+.3f}" for x in D), flush=True)
    for ds in DEV:
        print(f"  {ds:11s} trirank0 = {mr(res_of(ds), 'trirank0'):.3f}")


def sec_select():
    print("\n== R12c: model selection on the 4 fresh datasets: top-1 regret (pp) | top-3 hit | Kendall tau")
    ks = ["id", "gl2", "doc", "trirank0", "trirank"]
    for ds in FRESH4:
        res = res_of(ds); print(f"  {ds}")
        for k in ks:
            reg = np.mean([100 * (y.max() - y[np.argmax(F[k])]) for F, y in res.values()])
            hit = np.mean([float(np.argmax(y) in np.argsort(-F[k])[:3]) for F, y in res.values()])
            tau = np.mean([kendalltau(F[k], y)[0] for F, y in res.values()])
            print(f"    {k:8s} regret {reg:6.2f}  top3 {hit:.2f}  tau {tau:+.3f}", flush=True)
    for k in ks:
        regs = [np.mean([100 * (y.max() - y[np.argmax(F[k])]) for F, y in res_of(ds).values()]) for ds in FRESH4]
        print(f"  mean regret over 4 fresh datasets {k:8s} {np.mean(regs):.2f} pp; over 12 datasets "
              f"{np.mean(regs + [np.mean([100 * (y.max() - y[np.argmax(F[k])]) for F, y in res_of(ds).values()]) for ds in DEV]):.2f} pp")


def sec_ablate():
    print("\n== R12d: ablations on the new families (variant − TriRank)")
    J = {(ds, t): v for ds in NEW for t, v in res_of(ds).items()}
    for v in ["no_elite", "no_lb", "no_doc", "no_agr", "trirank0"]:
        line = f"  {v:9s}"
        for ds in NEW:
            o, l, h, p = boot(res_of(ds), v, "trirank"); line += f" | {ds} {o:+.3f} ({l:+.3f},{h:+.3f}) p={p:.4f}"
        o, l, h, p = boot(J, v, "trirank", B=10000); print(line + f" | joint 8 {o:+.3f} ({l:+.3f},{h:+.3f}) p={p:.4f}", flush=True)


def sec_uda():
    print("\n== R12e: prediction-space baselines on the new families")
    ks = ["entropy", "snd", "iwcv", "dev", "nuc", "cot", "energy", "aline_d", "ra_all"]; J8 = {}; J14 = {}
    for ds in FRESH4:
        P, data = load(ds); PF = Preds(ds, "preds_full")
        if len(PF.z) != len(ARCHS):
            print(f"  {ds}: preds_full incomplete -> skipped"); continue
        res = {}
        for t, d in data.items():
            p = prims(P, d); F, y = combine(d, p); res[t] = (R9.extra(P, PF, d, F, p), y)
        if ds in NEW:
            print(f"  {ds:6s} " + " ".join(f"{k}={mr(res, k):.3f}" for k in ks + ["trirank"]), flush=True)
            for b in ks:
                o, l, h, p = boot(res, "trirank", b); print(f"    TriRank − {b:8s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}", flush=True)
            J8.update({(ds, t): v for t, v in res.items()})
        J14.update({(ds, t): v for t, v in res.items()})
    for name, J in [("8 new targets", J8), ("14 fresh targets", J14)]:
        print(f"  JOINT {name} ({len(J)}), B = 10000:")
        for b in ks:
            o, l, h, p = boot(J, "trirank", b, B=10000); print(f"    TriRank − {b:8s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}", flush=True)


def sec_feat():
    print("\n== R12f: feature-space baselines on the new families")
    ks = ["iwcv_f", "dev_f", "disp", "projnorm"]; J8 = {}; J14 = {}
    for ds in FRESH4:
        f = os.path.join(ROOT, "results", "featbase", ds + ".json")
        if not os.path.exists(f):
            print(f"  {ds}: no featbase json"); continue
        fb = json.load(open(f)); res = {}
        for t, (F, y) in res_of(ds).items():
            P, data = load(ds); d = data[t]; F = dict(F)
            for k in ks:
                F[k] = np.array([fb[r["id"]][k] for r in d["R"]])
            res[t] = (F, y)
        if ds in NEW:
            print(f"  {ds:6s} " + " ".join(f"{k}={mr(res, k):.3f}" for k in ks + ["trirank"]), flush=True)
            for b in ks:
                o, l, h, p = boot(res, "trirank", b); print(f"    TriRank − {b:8s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}", flush=True)
            J8.update({(ds, t): v for t, v in res.items()})
        J14.update({(ds, t): v for t, v in res.items()})
    for name, J in [("8 new targets", J8), ("14 fresh targets", J14)]:
        print(f"  JOINT {name} ({len(J)}), B = 10000:")
        for b in ks:
            o, l, h, p = boot(J, "trirank", b, B=10000); print(f"    TriRank − {b:8s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}", flush=True)


if __name__ == "__main__":
    S = {"ident": sec_ident, "overview": sec_overview, "select": sec_select, "ablate": sec_ablate, "uda": sec_uda, "feat": sec_feat}
    for s in (S if sys.argv[1] == "all" else sys.argv[1:]):
        S[s]()
