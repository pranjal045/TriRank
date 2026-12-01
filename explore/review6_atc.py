"""Reviewer P2-6: source-only GL2 vs TARGET-AWARE estimators ATC and DoC (they use unlabeled target images; reference only).
Per dataset with complete seed-0 LOSO and atc_ref/doc_ref in results/metrics: ρ of each score vs target accuracy, and
Δρ(GL2 − X) with learner-in-target and recipe-cluster bootstrap (B = 2000).
Usage: python explore/review6_atc.py ds1 ds2 ..."""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from eval_p6 import gl2
ARCHS = ["resnet18", "resnet50", "vit_base", "vit_clip", "deit_small", "mobilenetv2", "vit_small", "resnet34", "efficientnet_b0", "convnext_tiny"]
ALL = [r for r in E.load(os.path.expanduser("~/ace/results/train")) if r.get("seed", 0) == 0 and r.get("reg") == "none" and r["arch"] in ARCHS]
MD = os.path.expanduser("~/ace/results/metrics")
B = 2000; rng = np.random.default_rng(0)


def rho(a, b):
    c = np.corrcoef(rankdata(a), rankdata(b))[0, 1]; return 0.0 if not np.isfinite(c) else float(c)


for ds in sys.argv[1:]:
    rows = [r for r in ALL if r["dataset"] == ds]; T = sorted(set(r["target"] for r in rows))
    lo = {}
    for r in ALL:
        if r["dataset"].startswith(ds + "_x"):
            lo.setdefault(r["dataset"][len(ds) + 2:], {}).setdefault(r["target"], {})[(r["arch"], r["obj"])] = r
    P = {}
    for t in T:
        R = sorted([r for r in rows if r["target"] == t], key=lambda r: (r["arch"], r["obj"]))
        m = []
        for r in R:
            f = os.path.join(MD, f"{ds}__{t.replace(' ', '_')}__{r['arch']}__{r['obj']}__none__s0.json")
            m.append(json.load(open(f)) if os.path.exists(f) else {})
        if not all("atc_ref" in x and "doc_ref" in x for x in m) or len(lo.get(t, {})) != len(T) - 1:
            print(f"{ds} {t}: missing ATC/DoC or LOSO -> dataset skipped"); P = None; break
        P[t] = {"y": np.array([r["ood_acc"] for r in R]), "gl2": gl2(R, list(lo[t].values()))[0],
                "id": np.array([r["id_val_acc"] for r in R]), "atc": np.array([x["atc_ref"] for x in m]), "doc": np.array([x["doc_ref"] for x in m])}
    if not P: continue
    n = len(P[T[0]]["y"])
    print(f"\n######## {ds}  (ATC/DoC use unlabeled TARGET data; GL2 and ID do not)")
    for k in ("id", "atc", "doc", "gl2"):
        print(f"  ρ {k:4s} mean {np.mean([rho(P[t][k], P[t]['y']) for t in T]):.3f}   per target " + " ".join(f"{rho(P[t][k], P[t]['y']):+.3f}" for t in T))
    for x in ("atc", "doc"):
        o = np.mean([rho(P[t]["gl2"], P[t]["y"]) - rho(P[t][x], P[t]["y"]) for t in T]); bs = {False: [], True: []}
        for cl in (False, True):
            for _ in range(B):
                ix = rng.integers(0, n, n)
                bs[cl].append(np.mean([(lambda j: rho(P[t]["gl2"][j], P[t]["y"][j]) - rho(P[t][x][j], P[t]["y"][j]))(ix if cl else rng.integers(0, n, n)) for t in T]))
        l1, h1 = np.percentile(bs[False], [2.5, 97.5]); l2, h2 = np.percentile(bs[True], [2.5, 97.5])
        v = "GL2 better" if l2 > 0 else ("GL2 WORSE" if h2 < 0 else "n.s.")
        print(f"  GL2 − {x}  {o:+.3f}  CI ({l1:+.3f},{h1:+.3f})  cluster CI ({l2:+.3f},{h2:+.3f})  {v}", flush=True)
