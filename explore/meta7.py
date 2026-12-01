"""Phase 4 selection on the 5 SEEN datasets (PACS, OfficeHome, mini-DomainNet, TerraIncognita, Camelyon17).
Rule (fixed 2026-11-21 before this script was run; see PREREGISTRATION.md "PHASE 4"):
  Candidate family, restricted to the shift battery after Phase 3 overfit through fda_b05:
    singles  : bat, bat_min, bat_rel, bat_<p> for the 8 perturbations
    pairs    : zmean and agree combinations of two terms from {id_val_acc, bat, bat_min, bat_rel, bat_<p>}
  Criterion: maximise the WORST dataset gain  min_d [ meanrho_d(cand) - meanrho_d(id_val_acc) ].
  Ties within 0.005 of the best: fewest terms, then the higher mean gain.
Also prints a seen-data paired bootstrap (B=2000) of the selected score vs ID on each dataset (for information only)."""
import os, sys, itertools, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import norm, rankdata
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import eval_corr as E
from final_eval import line
R0 = os.path.expanduser("~/ace/results")
SETS = {"pacs": "metrics", "officehome": "metrics", "domainnet": "train", "terra": "train", "camelyon": "train"}
PERTS = ["hue", "desat", "lowcon", "dark", "blur", "noise", "shuffle", "zoom"]
data = {ds: [r for r in E.load(os.path.join(R0, b), ds) if "bat" in r] for ds, b in SETS.items()}
print({d: len(v) for d, v in data.items()}, flush=True)
NOTPROB = {"bat", "bat_rel"}
def tf(k, v):
    v = np.asarray(v, float); return v if k in NOTPROB else norm.ppf(np.clip(v, 1e-3, 1 - 1e-3))
P = {ds: [(t, [r for r in data[ds] if r["target"] == t]) for t in sorted(set(r["target"] for r in data[ds]))] for ds in data}
def z(v): return (v - v.mean()) / (v.std() + 1e-9)
def col(R, k): return np.array([r[k] for r in R], float)
OOD = {ds: [rankdata(col(R, "ood_acc")) for t, R in P[ds]] for ds in data}
def srho(a, rb):
    c = np.corrcoef(rankdata(a), rb)[0, 1]; return 0.0 if not np.isfinite(c) else float(c)
def evals(fn): return {ds: float(np.mean([srho(fn(R), rb) for (t, R), rb in zip(P[ds], OOD[ds])])) for ds in data}
def zmean(ks): return lambda R: np.mean([z(tf(k, col(R, k))) for k in ks], 0)
def agree(ks):
    def f(R):
        M = np.array([rankdata(col(R, k)) for k in ks]); C = np.corrcoef(M); np.fill_diagonal(C, np.nan)
        w = np.clip(np.nan_to_num(np.nanmean(C, 1)), 0, None); return np.sum([wi * z(tf(k, col(R, k))) for wi, k in zip(w, ks)], 0)
    return f
ID = evals(lambda R: col(R, "id_val_acc"))
print("ID   " + " ".join(f"{d[:5]} {v:.3f}" for d, v in ID.items()) + f" | mean {np.mean(list(ID.values())):.3f}")
bterms = ["bat", "bat_min", "bat_rel"] + [f"bat_{p}" for p in PERTS]
cands = [("single", (k,), (lambda R, k=k: col(R, k))) for k in bterms]
for a, b in itertools.combinations(["id_val_acc"] + bterms, 2):
    cands += [("zmean", (a, b), zmean([a, b])), ("agree", (a, b), agree([a, b]))]
res = []
for nm, ks, f in cands:
    m = evals(f); g = {d: m[d] - ID[d] for d in data}
    res.append((min(g.values()), float(np.mean(list(g.values()))), len(ks), nm, ks, m))
res.sort(key=lambda r: -r[0])
print(f"\n{len(res)} candidates; top 40 by worst-dataset gain over ID:")
for w, mg, n, nm, ks, m in res[:40]:
    print(f"worst {w:+.3f} meangain {mg:+.3f} {nm:6s} {' + '.join(ks):28s} " + " ".join(f"{d[:5]} {m[d]:.3f}" for d in data))
best = res[0][0]; near = sorted([r for r in res if r[0] >= best - 0.005], key=lambda r: (r[2], -r[1]))
S = near[0]
print(f"\nSELECTED by rule: {S[3]} {' + '.join(S[4])}  worst gain {S[0]:+.3f}, mean gain {S[1]:+.3f}", {d: round(v, 3) for d, v in S[5].items()})
print("others within .005:"); [print("  ", r[3], " + ".join(r[4]), f"worst {r[0]:+.3f} mean {r[1]:+.3f}") for r in near[1:10]]
f = [c for c in cands if c[0] == S[3] and c[1] == S[4]][0][2]
print("\nseen-data bootstrap vs ID (information only):")
for ds in data:
    rows = [r for t, R in P[ds] for r in R]
    for t, R in P[ds]:
        for r, s in zip(R, f(R)): r["sel"] = float(s)
    line(rows, "sel", "id_val_acc", [t for t, _ in P[ds]], ds[:6])
