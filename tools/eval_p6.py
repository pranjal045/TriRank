"""Phase 6 evaluation (FROZEN 2026-11-23). Score GL2 = reliability-weighted LOSO-retrain, source-only and parameter-free.

LOSO-retrain (after DomainBed's leave-one-domain-out validation, Gulrajani & Lopez-Paz 2021, used here to predict the OOD
RANK instead of selecting hyper-parameters): for target T and recipe (arch, obj), the identical recipe is retrained on T's
sources minus s and tested on s, for every source s ('fold'). Target data is never used. Runs live under dataset '<ds>_x<T>'.
  LOSO(recipe)  = mean_s probit(acc on held-out s)
  rID  = clip01( mean_s Spearman_recipes( fold id_val_acc , acc on s ) )        -- how well ID ranks under a real shift
  rL   = clip01( mean_s Spearman_recipes( mean_{s'!=s} probit acc on s' , acc on s ) ) -- how well LOSO ranks
  w    = rID / (rID + rL)
  GL2  = w * z(probit id_val_acc) + (1 - w) * z(LOSO)        (z within the target pool)
Primary:   all targets, rho(gl2) - rho(id_val_acc), paired bootstrap (final_eval.line).
Secondary: rho(gl2) - rho(csb2); rho(rlid) - rho(id_val_acc) with rlid = z(ID) + z(LOSO); hard targets (rho(ID) < .80).
Usage: BASE=dir python tools/eval_p6.py <dataset> <n_targets> <n_per_target>"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import norm, rankdata, spearmanr
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from final_eval import line
from eval_p4 import csb2


def pr(v): return norm.ppf(np.clip(np.asarray(v, float), 1e-3, 1 - 1e-3))
def z(v): v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-9)
def rho(a, b):
    c = np.corrcoef(rankdata(a), rankdata(b))[0, 1]; return 0.0 if not np.isfinite(c) else float(c)


def gl2(R, folds):
    """R: learners of one target pool. folds: list of dicts (arch, obj) -> LOSO run, one dict per held-out source."""
    keys = [(r["arch"], r["obj"]) for r in R]
    acc = [pr([f[k]["ood_acc"] for k in keys]) for f in folds]
    rid = float(np.clip(np.mean([rho([f[k]["id_val_acc"] for k in keys], acc[i]) for i, f in enumerate(folds)]), 0, 1))
    rl = float(np.clip(np.mean([rho(np.mean([a for j, a in enumerate(acc) if j != i], 0), acc[i]) for i in range(len(folds))]), 0, 1))
    w = rid / (rid + rl + 1e-9)
    zi, zl = z(pr([r["id_val_acc"] for r in R])), z(np.mean(acc, 0))
    return w * zi + (1 - w) * zl, zi + zl, (rid, rl, w)


if __name__ == "__main__":
    ds, nt, nper = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    ALL = E.load(os.path.expanduser(os.environ.get("BASE", "~/ace/results/train")))
    rows = [r for r in ALL if r["dataset"] == ds]
    T = sorted(set(r["target"] for r in rows))
    lo = {}
    for r in ALL:
        if r["dataset"].startswith(ds + "_x"):
            lo.setdefault(r["dataset"][len(ds) + 2:], {}).setdefault(r["target"], {})[(r["arch"], r["obj"])] = r
    full = len(T) == nt and all(sum(r["target"] == t for r in rows) == nper for t in T) and \
        all(len(lo.get(t, {})) == nt - 1 for t in T) and \
        all(all((r["arch"], r["obj"]) in f for f in lo[r["target"]].values()) for r in rows) and \
        all("bat_hue" in r and "bat_lowcon" in r for r in rows)
    if not full:
        raise SystemExit(f"REFUSED: incomplete pool/LOSO/battery for {ds}")
    idr = {}
    for t in T:
        R = [r for r in rows if r["target"] == t]
        g, rl, (a, b, w) = gl2(R, list(lo[t].values()))
        for r, s1, s2, s3 in zip(R, g, rl, csb2(R)): r["gl2"], r["rlid"], r["csb2"] = float(s1), float(s2), float(s3)
        y = [r["ood_acc"] for r in R]; idr[t] = spearmanr([r["id_val_acc"] for r in R], y)[0]
        print(f"{t:12s} rID {a:.3f} rL {b:.3f} w {w:.3f} | rho gl2 {spearmanr([r['gl2'] for r in R], y)[0]:+.3f}  ID {idr[t]:+.3f}  "
              f"rlid {spearmanr([r['rlid'] for r in R], y)[0]:+.3f}  csb2 {spearmanr([r['csb2'] for r in R], y)[0]:+.3f}")
    print("\n== PRIMARY ==")
    line(rows, "gl2", "id_val_acc", T, "prim")
    print("\n== secondary ==")
    line(rows, "gl2", "csb2", T, "csb2")
    line(rows, "rlid", "id_val_acc", T, "rlid")
    H = [t for t in T if idr[t] < 0.80]
    print("hard targets:", H)
    if H:
        line(rows, "gl2", "id_val_acc", H, "hard")
