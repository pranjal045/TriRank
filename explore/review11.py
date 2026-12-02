"""Reviewer round 11 (POST HOC). review8.check() first verifies that the frozen TriRank is reproduced exactly.

  seed2  Seed noise: ground truth = mean target accuracy of the two seeds (less noisy), scores from the registered seed-0
         models (as a practitioner would have them). Joint over the 6 fresh targets, B = 10000, and per dataset; also with
         scores averaged over the two seeds.
  feat   Feature-space baselines from explore/featbase.py (IWCV and DEV with feature density ratios, feature dispersion,
         ProjNorm) as rankers on the fresh pools; TriRank − each, per dataset and jointly (B = 10000).
python explore/review11.py seed2|feat
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "explore"))
import review8 as R8
from review8 import load, prims, combine, boot, mr, rho, FRESH, ARCHS
ROOT = R8.ROOT


def sec_seed2():
    print("== R11a: two-seed ground truth (POST HOC)")
    J0, JM = {}, {}
    for ds in FRESH + ["iwildcam2"]:
        P0, d0 = load(ds, 0, "preds"); P1, d1 = load(ds, 1, "preds_s1")
        if not d1:
            print(f"  {ds}: seed 1 missing"); continue
        R8.check(P0, d0, ds)
        r0 = {t: combine(d, prims(P0, d)) for t, d in d0.items() if t in d1}
        r1 = {t: combine(d, prims(P1, d)) for t, d in d1.items()}
        g = {t: (r0[t][0], (r0[t][1] + r1[t][1]) / 2) for t in r1}                                   # seed-0 scores
        m = {t: ({k: (r0[t][0][k] + r1[t][0][k]) / 2 for k in ["id", "doc", "gl2", "trirank"]}, (r0[t][1] + r1[t][1]) / 2) for t in r1}
        line = f"  {ds:10s} seed-0 scores vs 2-seed acc: " + " ".join(f"{k}={mr(g, k):.3f}" for k in ["id", "gl2", "doc", "trirank"])
        for b in ["id", "doc", "gl2"]:
            o, l, h, p = boot(g, "trirank", b); line += f" | − {b} {o:+.3f} ({l:+.3f},{h:+.3f}) p={p:.4f}"
        print(line, flush=True)
        if ds in FRESH:
            J0.update({(ds, t): v for t, v in g.items()}); JM.update({(ds, t): v for t, v in m.items()})
    for name, J in [("seed-0 scores", J0), ("2-seed scores", JM)]:
        print(f"  JOINT 6 fresh targets, 2-seed ground truth, {name}, B = 10000:")
        for b in ["id", "doc", "gl2"]:
            o, l, h, p = boot(J, "trirank", b, B=10000)
            print(f"    TriRank − {b:4s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}", flush=True)


def sec_feat():
    print("== R11b: feature-space baselines (POST HOC)")
    ks = ["iwcv_f", "dev_f", "disp", "projnorm"]; J = {}
    for ds in FRESH:
        fb = json.load(open(os.path.join(ROOT, "results", "featbase", ds + ".json")))
        P, data = load(ds); R8.check(P, data, ds); res = {}
        for t, d in data.items():
            F, y = combine(d, prims(P, d))
            for k in ks:
                F[k] = np.array([fb[r["id"]][k] for r in d["R"]])
            res[t] = (F, y)
        print(f"  {ds:10s} " + " ".join(f"{k}={mr(res, k):.3f}" for k in ["id", "doc"] + ks + ["trirank"]), flush=True)
        for b in ks:
            o, l, h, p = boot(res, "trirank", b)
            print(f"    TriRank − {b:8s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}", flush=True)
        J.update({(ds, t): v for t, v in res.items()})
    print("  JOINT 6 fresh targets, B = 10000:")
    for b in ks:
        o, l, h, p = boot(J, "trirank", b, B=10000)
        print(f"    TriRank − {b:8s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}", flush=True)


if __name__ == "__main__":
    {"seed2": sec_seed2, "feat": sec_feat}[sys.argv[1]]()
