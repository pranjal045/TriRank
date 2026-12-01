"""PSE (proxy-shift ensemble) vs baselines on a dataset: paired bootstrap + LOTO ridge weights."""
import os, sys
import numpy as np
from scipy.stats import spearmanr, norm
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eval_corr as E
ds = sys.argv[1] if len(sys.argv) > 1 else "pacs"
PSE = ["id_val_acc", "probe_acc", "loso_ncm", "fda_b50"]
rows = [r for r in E.load(os.path.expanduser("~/ace/results/metrics"), ds) if all(k in r for k in PSE)]
T = sorted(set(r["target"] for r in rows))
pr = lambda v: norm.ppf(np.clip(np.asarray(v, float), 1e-3, 1 - 1e-3))
zs = lambda v: (v - v.mean()) / (v.std() + 1e-9)
for t in T:
    R = [r for r in rows if r["target"] == t]
    Z = np.stack([zs(pr([r[k] for r in R])) for k in PSE], 1)
    for r, z in zip(R, Z):
        r["_z"] = z; r["pse"] = float(z.mean())
# LOTO ridge on within-target z features -> within-target z(probit ood)
for t in T:
    tr = [r for r in rows if r["target"] != t]
    X = np.stack([r["_z"] for r in tr]); y = np.concatenate([zs(pr([r["ood_acc"] for r in rows if r["target"] == u])) for u in T if u != t])
    w = np.linalg.solve(X.T @ X + 10 * np.eye(len(PSE)), X.T @ y)
    print("LOTO w (held out", t, "):", np.round(w / np.abs(w).sum(), 2))
    for r in rows:
        if r["target"] == t: r["pse_loto"] = float(r["_z"] @ w)
import importlib.util
spec = importlib.util.spec_from_file_location("fe", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "final_eval.py"))
fe = importlib.util.module_from_spec(spec); spec.loader.exec_module(fe)
for a in ["pse", "pse_loto"] + PSE:
    print(a, "rho per target", [round(spearmanr([r[a] for r in rows if r["target"] == t], [r["ood_acc"] for r in rows if r["target"] == t])[0], 3) for t in T])
for b in ["id_val_acc", "probe_acc", "stamp", "loso_ncm"] + (["cka"] if all("cka" in r for r in rows) else []):
    fe.line(rows, "pse", b, T, ds)
