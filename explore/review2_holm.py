"""Reviewer pass: one-sided bootstrap p-values and Holm correction over ALL fresh pre-registered primary tests.
Recomputes each frozen score with its frozen function and checks the point estimate against the registered result."""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from eval_p3 import sba3, pse4c
from eval_p4 import csb2
from eval_p6 import gl2
R0 = os.path.expanduser("~/ace/results")
B = 4000


def rho(a, b):
    c = np.corrcoef(rankdata(a), rankdata(b))[0, 1]; return 0.0 if not np.isfinite(c) else float(c)


def score_pools(ds, base, fn, need):
    rows = [r for r in E.load(os.path.join(R0, base), ds) if all(k in r for k in need)]
    T = sorted(set(r["target"] for r in rows)); P = {}
    for t in T:
        R = [r for r in rows if r["target"] == t]
        P[t] = (np.asarray(fn(R), float), np.array([r["id_val_acc"] for r in R]), np.array([r["ood_acc"] for r in R]))
    return P


def gl2_pools(ds):
    ALL = E.load(os.path.join(R0, "train"))
    rows = [r for r in ALL if r["dataset"] == ds and r.get("seed", 0) == 0]
    lo = {}
    for r in ALL:
        if r["dataset"].startswith(ds + "_x") and r.get("seed", 0) == 0:
            lo.setdefault(r["dataset"][len(ds) + 2:], {}).setdefault(r["target"], {})[(r["arch"], r["obj"])] = r
    P = {}
    for t in sorted(set(r["target"] for r in rows)):
        R = [r for r in rows if r["target"] == t]
        P[t] = (gl2(R, list(lo[t].values()))[0], np.array([r["id_val_acc"] for r in R]), np.array([r["ood_acc"] for r in R]))
    return P


TESTS = [("OfficeHome", "PSE-4c", lambda: score_pools("officehome", "metrics", pse4c, ["probe_acc", "loso_ncm", "fda_b50", "ccka"]), .029),
         ("mini-DomainNet", "PSE-4c", lambda: score_pools("domainnet", "train", pse4c, ["probe_acc", "loso_ncm", "fda_b50", "ccka"]), -.005),
         ("TerraIncognita", "PSE-4c", lambda: score_pools("terra", "train", pse4c, ["probe_acc", "loso_ncm", "fda_b50", "ccka"]), -.029),
         ("Camelyon17", "SBA-3", lambda: score_pools("camelyon", "train", lambda R: sba3(R)[0], ["fda_b05", "bat", "bat_lowcon"]), .018),
         ("FMoW", "CSB-2", lambda: score_pools("fmow", "train", csb2, ["bat_hue", "bat_lowcon"]), -.006),
         ("iWildCam", "CSB-2", lambda: score_pools("iwildcam", "train", csb2, ["bat_hue", "bat_lowcon"]), .011),
         ("iWildCam-fresh", "GL2", lambda: gl2_pools("iwildcam2"), .126)]
rng = np.random.default_rng(0); res = []
for name, sc, f, reg in TESTS:
    try:
        P = f()
    except Exception as e:
        print(name, "FAILED", repr(e)); continue
    obs = np.mean([rho(s, y) - rho(i, y) for s, i, y in P.values()])
    bs = np.array([np.mean([(lambda ix: rho(s[ix], y[ix]) - rho(i[ix], y[ix]))(rng.integers(0, len(y), len(y))) for s, i, y in P.values()]) for _ in range(B)])
    p = (np.sum(bs <= 0) + 1) / (B + 1)
    res.append((name, sc, obs, reg, p, {t: len(v[2]) for t, v in P.items()}))
    print(f"{name:15s} {sc:7s} Δρ {obs:+.3f} (registered {reg:+.3f})  one-sided p {p:.4f}  n {res[-1][5]}", flush=True)
m = len(res); order = sorted(range(m), key=lambda k: res[k][4]); adj = [0] * m; run = 0
for rank, k in enumerate(order):
    run = max(run, min(1, (m - rank) * res[k][4])); adj[k] = run
print("\nHolm-adjusted (family = all fresh primary tests):")
for k, (name, sc, obs, reg, p, _) in enumerate(res):
    print(f"  {name:15s} {sc:7s} Δρ {obs:+.3f}  p {p:.4f}  p_Holm {adj[k]:.4f}  {'SIGNIFICANT' if adj[k] < .05 else 'n.s.'}")
