"""Reviewer round 10 (POST HOC; registered verdicts remain those of tools/eval_p8.py). Answers three reviewer questions on the
stored seed-0 predictions; review8.check() first verifies that the frozen TriRank is reproduced exactly.

  Q1  Is the gain just "more evidence"? Rank average of the eight label-free estimators PLUS the source-side term LB
      (ra_all + zr(LB)), against TriRank.
  Q3  Sensitivity to the reliability weight w of LB: fixed w in {0 (pure LOSO), .25, .5, .75, 1 (pure ID)} against the
      estimated w; each variant re-derives the elite from its own LB.
  Q4  Elite size in small pools: random sub-pools of 10 and 20 recipes, elite fraction q in {.10, .25, .50} (always at
      least 3 models), gain over ID.

python explore/review10.py [datasets...]
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "explore"))
import review8 as R8
from review8 import load, prims, combine, boot, mr, agree, top_of, zr, rho, tag, Preds, z, pr, DEV, FRESH, ARCHS
from review9 import extra

WS = [0.0, 0.25, 0.5, 0.75, 1.0]


def lb_parts(d):
    keys = [(r["arch"], r["obj"]) for r in d["R"]]
    acc = [pr([f[k]["ood_acc"] for k in keys]) for f in d["folds"]]
    return z(pr([r["id_val_acc"] for r in d["R"]])), z(np.mean(acc, 0))


def main(dsets):
    print("== R10: rank average incl. LB (Q1), reliability weight w (Q3), elite size in small pools (Q4)  [POST HOC, seed 0]")
    ALLR = {}
    for ds in dsets:
        P, data = load(ds); PF = Preds(ds, "preds_full")
        if len(PF.z) != len(ARCHS):
            print(f"  {ds}: preds_full incomplete -> skipped"); continue
        R8.check(P, data, ds)
        res, wl = {}, []
        for t, d in data.items():
            p = prims(P, d); F, y = combine(d, p); F = extra(P, PF, d, F, p)
            n, C = len(d["R"]), p["C"]
            F["ra_all_lb"] = F["ra_all"] + zr(F["gl2"])
            zi, zl = lb_parts(d)
            for w in WS:
                g = w * zi + (1 - w) * zl
                F[f"w={w:.2f}"] = zr(g) + zr(F["doc"]) + zr(agree(p["preds"], top_of(zr(g) + zr(F["doc"]), n), C))
            # estimated w, for the record
            from eval_p6 import gl2
            wl.append(gl2(d["R"], d["folds"])[2][2])
            res[t] = (F, y)
        ALLR[ds] = res
        print(f"  {ds:11s}{tag(ds):6s} trirank={mr(res, 'trirank'):.3f} ra_all={mr(res, 'ra_all'):.3f} ra_all+LB={mr(res, 'ra_all_lb'):.3f} | "
              + " ".join(f"{k}={mr(res, k):.3f}" for k in [f"w={w:.2f}" for w in WS]) + f" | estimated w {np.round(wl, 2).tolist()}", flush=True)
    dv = [d for d in ALLR if d in DEV]
    ks = ["trirank", "ra_all", "ra_all_lb"] + [f"w={w:.2f}" for w in WS]
    if dv:
        print("  dev mean " + " ".join(f"{k}={np.mean([mr(ALLR[d], k) for d in dv]):.3f}" for k in ks))
    fr = {(ds, t): v for ds in ALLR if ds in FRESH for t, v in ALLR[ds].items()}
    if len(fr) == 6:
        print("\n  JOINT over the 6 fresh targets, B = 10000:")
        for b in ["ra_all", "ra_all_lb"] + [f"w={w:.2f}" for w in WS]:
            o, l, h, pv = boot(fr, "trirank", b, B=10000)
            print(f"    TriRank − {b:10s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {pv:.4f}", flush=True)
        for ds in FRESH:
            for b in ["ra_all_lb"]:
                o, l, h, pv = boot(ALLR[ds], "trirank", b)
                print(f"    {ds:10s} TriRank − {b:10s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {pv:.4f}", flush=True)

    print("\n  Q4: elite fraction in random sub-pools (100 draws), mean Δρ vs ID and share of draws with Δ > 0")
    for ds in [d for d in dsets if d in FRESH]:
        P, data = load(ds); pp = {t: prims(P, d) for t, d in data.items()}
        for k in [10, 20]:
            rng = np.random.default_rng(0); subs = [np.sort(rng.choice(40, k, replace=False)) for _ in range(100)]
            line = f"    {ds:10s} k={k}:"
            for q in [0.10, 0.25, 0.50]:
                di = []
                for sub in subs:
                    for t, d in data.items():
                        F, y = combine(d, pp[t], sub); nn = len(sub); C = pp[t]["C"]; prd = pp[t]["preds"][sub]
                        s = zr(F["gl2"]) + zr(F["doc"]) + zr(agree(prd, top_of(zr(F["gl2"]) + zr(F["doc"]), nn, q), C))
                        di.append(rho(s, y) - rho(F["id"], y))
                line += f"  q={q:.2f} (elite {max(3, int(round(q * k)))}) {np.mean(di):+.3f} ({np.mean(np.array(di) > 0):.0%})"
            print(line, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or DEV + FRESH)
