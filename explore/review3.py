"""Reviewer pass 2 analyses (post hoc, exploratory). For each dataset with complete seed-0 LOSO runs:
  B1 baselines vs ID incl. CHEAP feature-level LOSO probes (loso_lin / loso_ncm: no retraining), STAMP, xSTAMP, FDA, probes,
     battery, CSB-2, PSE-4c, SBA-3.
  B2 cost curve: GL2 computed from a subset of m folds (all subsets of size m, averaged), m = 1..K-1.
  B3 pool robustness: GL2 vs ID on sub-pools (CNN-only, ViT-only, each objective removed, each architecture removed).
  B4 does the source-only weight track the benefit? Across targets: corr(1-w, rho(LOSO)-rho(ID)).
Usage: python explore/review3.py ds1 ds2 ..."""
import os, sys, itertools, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import rankdata, spearmanr
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from eval_p6 import gl2, pr, z
from eval_p4 import csb2
from eval_p3 import sba3, pse4c
ARCHS = ["resnet18", "resnet50", "vit_base", "vit_clip", "deit_small", "mobilenetv2", "vit_small", "resnet34", "efficientnet_b0", "convnext_tiny"]
CNN = {"resnet18", "resnet34", "resnet50", "mobilenetv2", "efficientnet_b0", "convnext_tiny"}
ALL = [r for r in E.load(os.path.expanduser("~/ace/results/train")) if r.get("seed", 0) == 0 and r.get("reg") == "none" and r["arch"] in ARCHS]


def rho(a, b):
    c = np.corrcoef(rankdata(a), rankdata(b))[0, 1]; return 0.0 if not np.isfinite(c) else float(c)


BASE = ["loso_lin", "loso_ncm", "stamp", "xstamp", "fda_b05", "probe_acc", "bat", "csb2", "pse4c", "sba3", "gl2"]
W = []
for ds in sys.argv[1:]:
    rows = [r for r in ALL if r["dataset"] == ds]; T = sorted(set(r["target"] for r in rows))
    lo = {}
    for r in ALL:
        if r["dataset"].startswith(ds + "_x"):
            lo.setdefault(r["dataset"][len(ds) + 2:], {}).setdefault(r["target"], {})[(r["arch"], r["obj"])] = r
    if not all(len(lo.get(t, {})) == len(T) - 1 for t in T):
        print(f"\n######## {ds}: LOSO incomplete, skipped"); continue
    print(f"\n######## {ds}  targets {T}", flush=True)
    P = {t: sorted([r for r in rows if r["target"] == t], key=lambda r: (r["arch"], r["obj"])) for t in T}
    for t, R in P.items():
        g, _, (a, b, w) = gl2(R, list(lo[t].values()))
        for r, s in zip(R, g): r["gl2"] = float(s)
        for name, fn, need in (("csb2", csb2, ["bat_hue", "bat_lowcon"]), ("sba3", lambda R: sba3(R)[0], ["fda_b05", "bat", "bat_lowcon"]),
                               ("pse4c", pse4c, ["probe_acc", "loso_ncm", "fda_b50", "ccka"])):
            if all(all(k in r for k in need) for r in R):
                for r, s in zip(R, fn(R)): r[name] = float(s)
        keys = [(r["arch"], r["obj"]) for r in R]
        L = np.mean([pr([f[k]["ood_acc"] for k in keys]) for f in lo[t].values()], 0)
        y = [r["ood_acc"] for r in R]
        W.append((ds, t, w, rho(L, y) - rho([r["id_val_acc"] for r in R], y), rho([r["gl2"] for r in R], y) - rho([r["id_val_acc"] for r in R], y)))

    def mean_rho(s, sub=lambda r: True):
        v = []
        for t in T:
            R = [r for r in P[t] if sub(r)]
            if len(R) < 5 or not all(s in r for r in R): return float("nan")
            v.append(rho([r[s] for r in R], [r["ood_acc"] for r in R]))
        return float(np.mean(v))
    idm = mean_rho("id_val_acc")
    print(f"B1 mean rho (Δ vs ID {idm:.3f}): " + "  ".join(f"{s} {mean_rho(s) - idm:+.3f}" for s in BASE))

    print("B2 cost curve (GL2 from m of K-1 folds; mean over fold subsets):")
    for m in range(1, len(T)):
        ds_ = []
        for t in T:
            R = P[t]; folds = list(lo[t].values()); y = [r["ood_acc"] for r in R]; idr = rho([r["id_val_acc"] for r in R], y)
            vals = []
            for sub in itertools.combinations(range(len(folds)), m):
                F = [folds[i] for i in sub]
                if m == 1:  # r_L undefined with one fold: equal weights
                    keys = [(r["arch"], r["obj"]) for r in R]
                    s = 0.5 * z(pr([r["id_val_acc"] for r in R])) + 0.5 * z(pr([F[0][k]["ood_acc"] for k in keys]))
                else:
                    s = gl2(R, F)[0]
                vals.append(rho(s, y) - idr)
            ds_.append(np.mean(vals))
        print(f"   m={m} ({m}x extra training): Δρ vs ID {np.mean(ds_):+.3f}   per target " + " ".join(f"{d:+.3f}" for d in ds_))

    print("B3 sub-pool robustness  (GL2 − ID):")
    subs = [("CNN only", lambda r: r["arch"] in CNN), ("ViT only", lambda r: r["arch"] not in CNN)]
    subs += [(f"without {o}", (lambda o: lambda r: r["obj"] != o)(o)) for o in ["erm", "irm", "coral", "dann"]]
    for name, f in subs:
        print(f"   {name:16s} {mean_rho('gl2', f) - mean_rho('id_val_acc', f):+.3f}")
    la = [mean_rho("gl2", (lambda a: lambda r: r["arch"] != a)(a)) - mean_rho("id_val_acc", (lambda a: lambda r: r["arch"] != a)(a)) for a in ARCHS]
    print(f"   leave-one-arch-out: min {min(la):+.3f}  mean {np.mean(la):+.3f}  max {max(la):+.3f}  (removed arch at min: {ARCHS[int(np.argmin(la))]})")

print("\nB4 per target: w (weight on ID), rho(LOSO)-rho(ID), rho(GL2)-rho(ID)")
for d, t, w, g1, g2 in W:
    print(f"   {d:10s} {t:12s} w {w:.3f}  LOSO−ID {g1:+.3f}  GL2−ID {g2:+.3f}")
if len(W) > 3:
    print(f"corr over {len(W)} targets: Spearman(1-w, LOSO−ID) = {spearmanr([1 - x[2] for x in W], [x[3] for x in W])[0]:+.3f}")
