"""Final pre-registered OfficeHome tests (run from ace2/ code dir: python tools/final_eval.py).

H1: mean rho(dsi_acc) > mean rho(id_val_acc) and > mean rho(cka) over {Product, Real World}.
H3: mean rho(ctap) > id_val_acc, probe_acc, cka over all four OfficeHome targets.
Paired bootstrap (learners resampled within each target, same indices for both scores) of the
difference in mean-over-targets Spearman rho; 2000 resamples, 95% percentile CI.
Exploratory (not pre-registered as primary): probe_acc vs id_val_acc on all four targets.
"""
import os, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eval_corr as E

B = 2000


def paired(rows, a, b, targets, seed=0):
    rng = np.random.default_rng(seed)
    data = {}
    for t in targets:
        R = [r for r in rows if r["target"] == t]
        data[t] = (np.array([r[a] for r in R], float), np.array([r[b] for r in R], float),
                   np.array([r["ood_acc"] for r in R]))
    obs = np.mean([spearmanr(x, y)[0] - spearmanr(z, y)[0] for x, z, y in data.values()])
    ds = []
    for _ in range(B):
        d = []
        for x, z, y in data.values():
            i = rng.integers(0, len(y), len(y))
            d.append(spearmanr(x[i], y[i])[0] - spearmanr(z[i], y[i])[0])
        ds.append(np.mean(d))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return obs, lo, hi


def line(rows, a, b, targets, tag):
    o, lo, hi = paired(rows, a, b, targets)
    v = "SUPPORTED" if lo > 0 else ("REVERSED" if hi < 0 else "not significant")
    print(f"{tag:6s} rho({a}) - rho({b}) = {o:+.3f}  95% CI ({lo:+.3f}, {hi:+.3f})  -> {v}")
    return o, lo


if __name__ == "__main__":
    rows = [r for r in E.load(os.path.expanduser("~/ace/results/metrics"), "officehome") if "ctap" in r]
    T = sorted(set(r["target"] for r in rows))
    print(f"{len(rows)} learners; per target:", {t: sum(r['target'] == t for r in rows) for t in T})
    assert os.environ.get("DRY") or len(T) == 4 and all(sum(r["target"] == t for r in rows) == 80 for t in T), "incomplete data"
    tbl, _ = E.evaluate(rows)
    print(E.to_markdown(tbl, T, "OfficeHome, all 4 targets (320 learners)"))
    H = [t for t in T if t in ("Product", "Real World")]
    print("\n== H1 (Product + Real World) ==")
    r1 = [line(rows, "dsi_acc", b, H, "H1") for b in ("id_val_acc", "cka")]
    print("H1 overall:", "SUPPORTED" if all(lo > 0 for _, lo in r1) else "NOT SUPPORTED (needs both CIs > 0)")
    print("\n== H3 (all four targets) ==")
    r3 = [line(rows, "ctap", b, T, "H3") for b in ("id_val_acc", "probe_acc", "cka")]
    print("H3 overall:", "SUPPORTED" if all(lo > 0 for _, lo in r3) else "NOT SUPPORTED")
    print("\n== Exploratory ==")
    for a, b in [("probe_acc", "id_val_acc"), ("probe_acc", "cka"), ("dsi_acc", "id_val_acc"),
                 ("probe_acc", "atc_ref"), ("probe_acc", "doc_ref"), ("ctaf_t0.9", "id_val_acc")]:
        line(rows, a, b, T, "expl")
