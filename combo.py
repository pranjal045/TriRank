"""Meta-predictor: combine source-only scores into one OOD-ranking score.

Within each target domain every feature (and OOD acc) is converted to within-target ranks scaled to
[-0.5, 0.5] (rank-gaussianisation is unnecessary; Spearman only sees ranks). A ridge regression on these
ranks is fit on training targets and scored by Spearman rho on a held-out target.

  python combo.py loto <dataset>                 # leave-one-target-out CV on one dataset (development)
  python combo.py transfer <fit_ds> <test_ds>    # fit on all targets of fit_ds, evaluate on test_ds (frozen)
"""
import sys, json
import numpy as np
from scipy.stats import spearmanr, rankdata
import eval_corr as E

SETS = {
    "ID only": ["id_val_acc"],
    "ID+CKA (non-circuit)": ["id_val_acc", "cka"],
    "All non-circuit": ["id_val_acc", "id_train_acc", "cka", "svcca", "rsa", "mmd", "grad_norm", "fisher",
                        "worst_val_acc"],
    "ID+circuit invariance (I, DSI)": ["id_val_acc", "inv_t0.9", "dsi"],
    "ID+circuit (I, DSI, CTA, size)": ["id_val_acc", "inv_t0.9", "dsi", "cta_u", "csize_t0.9"],
    "ID+CKA+circuit (I, DSI)": ["id_val_acc", "cka", "inv_t0.9", "dsi"],
    "All non-circuit + circuit": ["id_val_acc", "id_train_acc", "cka", "svcca", "rsa", "mmd", "grad_norm",
                                  "fisher", "worst_val_acc", "inv_t0.9", "dsi", "cta_u", "csize_t0.9"],
}
SETS3 = {
    "ID+probe_acc (non-circuit)": ["id_val_acc", "probe_acc"],
    "ID+CTA-P (circuit)": ["id_val_acc", "ctap"],
    "ID+CKA+CTA-P": ["id_val_acc", "cka", "ctap"],
    "All non-circuit + probe_acc": SETS["All non-circuit"] + ["probe_acc"],
    "All non-circuit + CTA-P": SETS["All non-circuit"] + ["ctap"],
}
LAM = 1.0


def mats(rows, feats, t):
    R = [r for r in rows if r["target"] == t]
    n = len(R)
    X = np.stack([rankdata([r[f] for r in R]) / n - 0.5 for f in feats], 1)
    y = rankdata([r["ood_acc"] for r in R]) / n - 0.5
    raw = np.array([r["ood_acc"] for r in R])
    return X, y, raw


def fit(rows, feats, targets):
    Xs, ys = zip(*[mats(rows, feats, t)[:2] for t in targets])
    X, y = np.vstack(Xs), np.concatenate(ys)
    return np.linalg.solve(X.T @ X + LAM * np.eye(X.shape[1]), X.T @ y)


def score(rows, feats, w, t):
    X, _, raw = mats(rows, feats, t)
    return spearmanr(X @ w, raw)[0]


def rows_for(ds):
    rows = [r for r in E.load("../results/metrics", ds) if "ctaf_t0.9" in r]
    if "ctap" in sys.argv:
        rows = [r for r in rows if "ctap" in r]
        SETS.update(SETS3)
    if ds == "pacs":
        assert all(r["dataset"] == "pacs" for r in rows)
    return rows


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "loto":
        rows = rows_for(sys.argv[2]); T = sorted(set(r["target"] for r in rows))
        print(f"{sys.argv[2]}: {len(rows)} learners, LOTO over {T}")
        for name, feats in SETS.items():
            per = {t: score(rows, feats, fit(rows, feats, [u for u in T if u != t]), t) for t in T}
            w = fit(rows, feats, T)
            print(f"{name:34s} mean={np.mean(list(per.values())):.3f} min={min(per.values()):.3f} "
                  + " ".join(f"{t[:5]}={v:.3f}" for t, v in per.items())
                  + "  w=" + ",".join(f"{f}:{x:+.2f}" for f, x in zip(feats, w)))
    elif mode == "transfer":
        fr, te = rows_for(sys.argv[2]), rows_for(sys.argv[3])
        Tf = sorted(set(r["target"] for r in fr)); Tt = sorted(set(r["target"] for r in te))
        out = {}
        for name, feats in SETS.items():
            w = fit(fr, feats, Tf)
            per = {t: score(te, feats, w, t) for t in Tt}
            out[name] = per
            print(f"{name:34s} mean={np.mean(list(per.values())):.3f} min={min(per.values()):.3f} "
                  + " ".join(f"{t[:6]}={v:.3f}" for t, v in per.items()))
