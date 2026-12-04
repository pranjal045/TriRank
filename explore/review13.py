"""Reviewer round 13 (POST HOC; the registered verdicts remain those of tools/eval_p8.py and tools/eval_p11.py, frozen).
Is the gain only between architectures? Scores are computed on the full 40-model pool exactly as registered (review8/review12,
whose check() verifies the frozen TriRank first) and evaluated
  within backbone   Spearman rho among the 4 objectives of each backbone, averaged over the 10 backbones (objective selection)
  within objective  Spearman rho among the 10 backbones of each objective, averaged over the 4 objectives (backbone selection)
Bootstrap: backbones are resampled as clusters (10 with replacement), the same draw for every target of every dataset.
python explore/review13.py
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "explore"))
import review12 as R12
from review8 import KEYS, rho, DEV

ARCH = sorted({a for a, _ in KEYS}); OBJ = sorted({o for _, o in KEYS})
IDX = {k: i for i, k in enumerate(KEYS)}
SC = ["id", "gl2", "doc", "trirank0", "trirank"]


def within(F, y, k, archs, mode):
    out = []
    if mode == "backbone":
        for a in archs:
            ix = [IDX[(a, o)] for o in OBJ]; out.append(rho(F[k][ix], y[ix]))
    else:
        for o in OBJ:
            ix = [IDX[(a, o)] for a in archs]; out.append(rho(F[k][ix], y[ix]))
    return float(np.mean(out))


def stat(res, k, archs, mode):
    return np.mean([within(F, y, k, archs, mode) for F, y in res.values()])


def boot(res, a, b, mode, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    o = stat(res, a, ARCH, mode) - stat(res, b, ARCH, mode)
    bs = []
    for _ in range(B):
        archs = [ARCH[i] for i in rng.integers(0, len(ARCH), len(ARCH))]
        bs.append(stat(res, a, archs, mode) - stat(res, b, archs, mode))
    bs = np.array(bs); l, h = np.percentile(bs, [2.5, 97.5]); p = max(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())), 1.0 / B)
    return o, l, h, p


if __name__ == "__main__":
    groups = [("fresh (14 targets)", R12.FRESH4), ("dev (8 datasets)", DEV)]
    for mode in ["backbone", "objective"]:
        print(f"\n== R13: within-{mode} ranking (scores from the full pool of 40)", flush=True)
        for ds in R12.FRESH4 + DEV:
            res = R12.res_of(ds)
            print(f"  {ds:11s} " + " ".join(f"{k}={stat(res, k, ARCH, mode):+.3f}" for k in SC), flush=True)
        for name, dsets in groups:
            J = {(ds, t): v for ds in dsets for t, v in R12.res_of(ds).items()}
            print(f"  JOINT {name}: " + " ".join(f"{k}={stat(J, k, ARCH, mode):+.3f}" for k in SC), flush=True)
            for a, b in [("trirank", "id"), ("trirank0", "id"), ("trirank", "doc"), ("trirank", "gl2")]:
                o, l, h, p = boot(J, a, b, mode, B=2000)
                print(f"    {a:8s} − {b:4s} {o:+.3f} ({l:+.3f},{h:+.3f}) p = {p:.4f}", flush=True)
