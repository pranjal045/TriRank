"""EXPLORATORY (post hoc, written AFTER the Phase 7 verdict). Parameter-free source-only gate: use GL2 when the LOSO folds are
at least as reliable as ID (w <= 0.5, i.e. r_L >= r_ID), else use ID. No fitted parameter, so no leave-one-dataset-out tuning is needed.
Original docstring follows.
Phase 7 analysis: frozen GL2 across all datasets with complete seed-0 LOSO runs.
  C1 per dataset: Δρ(GL2 − X) for X in ID and the strongest proxies, learner-in-target bootstrap (B = 2000), recipe-cluster CI.
  C2 random-effects meta-analysis (DerSimonian–Laird) of Δρ(GL2 − ID) over datasets, separately for the datasets NOT used to
     select GL2 (registered Phase 7 claim) and for all datasets.
Usage: python explore/review4.py ds1 ds2 ...   (dev = iwildcam, terra; fresh = iwildcam2; others = external)"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import rankdata, norm
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from eval_p6 import gl2, pr, z
from eval_p4 import csb2
from eval_p3 import sba3
ARCHS = ["resnet18", "resnet50", "vit_base", "vit_clip", "deit_small", "mobilenetv2", "vit_small", "resnet34", "efficientnet_b0", "convnext_tiny"]
ALL = [r for r in E.load(os.path.expanduser("~/ace/results/train")) if r.get("seed", 0) == 0 and r.get("reg") == "none" and r["arch"] in ARCHS]
ROLE = {"iwildcam": "dev", "terra": "dev", "iwildcam2": "fresh"}
B = 2000; rng = np.random.default_rng(0)


def rho(a, b):
    c = np.corrcoef(rankdata(a), rankdata(b))[0, 1]; return 0.0 if not np.isfinite(c) else float(c)


def boot(P, a, b, cluster):
    T = list(P); n = len(P[T[0]]["y"]); out = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        out.append(np.mean([(lambda j: rho(P[t][a][j], P[t]["y"][j]) - rho(P[t][b][j], P[t]["y"][j]))(ix if cluster else rng.integers(0, n, n)) for t in T]))
    return np.array(out)


META = []
for ds in sys.argv[1:]:
    rows = [r for r in ALL if r["dataset"] == ds]; T = sorted(set(r["target"] for r in rows))
    lo = {}
    for r in ALL:
        if r["dataset"].startswith(ds + "_x"):
            lo.setdefault(r["dataset"][len(ds) + 2:], {}).setdefault(r["target"], {})[(r["arch"], r["obj"])] = r
    complete = all(len(lo.get(t, {})) == len(T) - 1 and all((r["arch"], r["obj"]) in f for f in lo[t].values() for r in rows if r["target"] == t) for t in T)
    if not complete:
        print(f"\n######## {ds}: LOSO incomplete -> skipped"); continue
    P = {}
    for t in T:
        R = sorted([r for r in rows if r["target"] == t], key=lambda r: (r["arch"], r["obj"]))
        g, rl, (a, b, w) = gl2(R, list(lo[t].values()))
        d = {"y": np.array([r["ood_acc"] for r in R]), "gl2": g, "id": np.array([r["id_val_acc"] for r in R]), "w": w}
        d["gate"] = g if w <= 0.5 else z(pr(d["id"]))
        for k in ("probe_acc", "bat", "fda_b05", "stamp"):
            if all(k in r for r in R): d[k] = np.array([r[k] for r in R])
        if all("bat_hue" in r and "bat_lowcon" in r for r in R): d["csb2"] = csb2(R)
        if all(k in r for r in R for k in ("fda_b05", "bat", "bat_lowcon")): d["sba3"] = sba3(R)[0]
        P[t] = d
    role = ROLE.get(ds, "external")
    print(f"\n######## {ds} ({role})  n/target {len(P[T[0]]['y'])}")
    print("  per target: " + "  ".join(f"{t}: w {P[t]['w']:.2f} -> {'GL2' if P[t]['w'] <= 0.5 else 'ID '}" for t in T))
    for a, x in (("gate", "id"), ("gate", "gl2"), ("gl2", "id")):
        o = np.mean([rho(P[t][a], P[t]["y"]) - rho(P[t][x], P[t]["y"]) for t in T])
        b2 = boot(P, a, x, True)
        v = "better" if np.percentile(b2, 2.5) > 0 else ("WORSE" if np.percentile(b2, 97.5) < 0 else "n.s.")
        print(f"  {a} − {x:4s} {o:+.3f}  cluster CI ({np.percentile(b2, 2.5):+.3f},{np.percentile(b2, 97.5):+.3f})  {v}", flush=True)
        if (a, x) == ("gate", "id"): META.append((ds, role, o, float(np.std(b2))))


def dl(items):
    y = np.array([i[2] for i in items]); v = np.array([i[3] for i in items]) ** 2; w = 1 / v
    mf = np.sum(w * y) / np.sum(w); Q = np.sum(w * (y - mf) ** 2); k = len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if k > 1 else 0.0
    ws = 1 / (v + tau2); m = np.sum(ws * y) / np.sum(ws); se = np.sqrt(1 / np.sum(ws))
    return m, m - 1.96 * se, m + 1.96 * se, 1 - norm.cdf(m / se), tau2


print("\n== EXPLORATORY random-effects meta-analysis of Δρ(GATE − ID) (SE from recipe-cluster bootstrap) ==")
for name, sel in (("external (not used to select GL2)", lambda r: r == "external"), ("external + fresh", lambda r: r != "dev"), ("all", lambda r: True)):
    it = [m for m in META if sel(m[1])]
    if it:
        m, l, h, p, t2 = dl(it)
        print(f"  {name:36s} k={len(it)}  pooled {m:+.3f}  95% CI ({l:+.3f},{h:+.3f})  one-sided p {p:.4f}  tau² {t2:.4f}   [{', '.join(f'{d} {o:+.3f}' for d, _, o, _ in it)}]")
