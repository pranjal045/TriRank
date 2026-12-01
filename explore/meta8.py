"""Phase 5 selection on the 6 SEEN datasets (PACS, OfficeHome, mini-DomainNet, TerraIncognita, Camelyon17, FMoW).
Rule (fixed 2026-11-22 before this script was run; see PREREGISTRATION.md "PHASE 5"):
  HARD targets = seen targets where rho(ID val acc) < 0.80 (the regime the low-ID-rho test set is chosen for).
  Same candidate family as Phase 4 (below). Criterion: maximise the MEAN over hard targets of rho(cand) - rho(ID),
  subject to mean rho >= ID - 0.02 on every seen dataset. Ties within .005: fewest terms, then higher overall mean gain.
(Phase 4 text kept for reference:
  Candidate family, restricted to the shift battery after Phase 3 overfit through fda_b05:
    singles  : bat, bat_min, bat_rel, bat_<p> for the 8 perturbations
    pairs    : zmean and agree combinations of two terms from {id_val_acc, bat, bat_min, bat_rel, bat_<p>}
  Criterion: maximise the WORST dataset gain  min_d [ meanrho_d(cand) - meanrho_d(id_val_acc) ].
  Ties within 0.005 of the best: fewest terms, then the higher mean gain.)
Also prints a seen-data paired bootstrap (B=2000) of the selected score vs ID on each dataset (for information only)."""
import os, sys, itertools, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import norm, rankdata
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import eval_corr as E
from final_eval import line
R0 = os.path.expanduser("~/ace/results")
SETS = {"pacs": "metrics", "officehome": "metrics", "domainnet": "train", "terra": "train", "camelyon": "train", "fmow": "train"}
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
def pert(fn): return {(ds, t): srho(fn(R), rb) for ds in data for (t, R), rb in zip(P[ds], OOD[ds])}
def evals(fn, pt=None):
    pt = pt or pert(fn); return {ds: float(np.mean([v for (d, t), v in pt.items() if d == ds])) for ds in data}
def zmean(ks): return lambda R: np.mean([z(tf(k, col(R, k))) for k in ks], 0)
def agree(ks):
    def f(R):
        M = np.array([rankdata(col(R, k)) for k in ks]); C = np.corrcoef(M); np.fill_diagonal(C, np.nan)
        w = np.clip(np.nan_to_num(np.nanmean(C, 1)), 0, None); return np.sum([wi * z(tf(k, col(R, k))) for wi, k in zip(w, ks)], 0)
    return f
IDT = pert(lambda R: col(R, "id_val_acc")); ID = evals(None, IDT)
HARD = [k for k, v in IDT.items() if v < 0.80]
print("hard targets (ID rho < .80):", {f"{d}:{t}": round(IDT[(d, t)], 3) for d, t in HARD})
print("ID   " + " ".join(f"{d[:5]} {v:.3f}" for d, v in ID.items()) + f" | mean {np.mean(list(ID.values())):.3f}")
bterms = ["bat", "bat_min", "bat_rel"] + [f"bat_{p}" for p in PERTS]
cands = [("single", (k,), (lambda R, k=k: col(R, k))) for k in bterms]
for a, b in itertools.combinations(["id_val_acc"] + bterms, 2):
    cands += [("zmean", (a, b), zmean([a, b])), ("agree", (a, b), agree([a, b]))]
res = []
for nm, ks, f in cands:
    pt = pert(f); m = evals(None, pt)
    ok = all(m[d] >= ID[d] - 0.02 for d in data)
    hg = float(np.mean([pt[h] - IDT[h] for h in HARD])); mg = float(np.mean([m[d] - ID[d] for d in data]))
    res.append((hg, ok, mg, len(ks), nm, ks, m, {h: pt[h] for h in HARD}))
res.sort(key=lambda r: -r[0])
print(f"\n{len(res)} candidates; top 40 by mean hard-target gain over ID:")
for hg, ok, mg, n, nm, ks, m, ph in res[:40]:
    print(f"hard {hg:+.3f} {'OK ' if ok else 'bad'} meangain {mg:+.3f} {nm:6s} {' + '.join(ks):28s} " + " ".join(f"{d[:5]} {m[d]:.3f}" for d in data))
okr = [r for r in res if r[1]]; best = okr[0][0]
near = sorted([r for r in okr if r[0] >= best - 0.005], key=lambda r: (r[3], -r[2])); S = near[0]
print(f"\nSELECTED by rule: {S[4]} {' + '.join(S[5])}  hard gain {S[0]:+.3f}, mean gain {S[2]:+.3f}", {d: round(v, 3) for d, v in S[6].items()})
print("  per hard target:", {f"{d}:{t}": f"{v:.3f} (ID {IDT[(d, t)]:.3f})" for (d, t), v in S[7].items()})
print("others within .005:"); [print("  ", r[4], " + ".join(r[5]), f"hard {r[0]:+.3f} mean {r[2]:+.3f}") for r in near[1:10]]
f = [c for c in cands if c[0] == S[4] and c[1] == S[5]][0][2]
print("\nseen-data bootstrap vs ID (information only):")
for ds in data:
    rows = [r for t, R in P[ds] for r in R]
    for t, R in P[ds]:
        for r, s in zip(R, f(R)): r["sel"] = float(s)
    line(rows, "sel", "id_val_acc", [t for t, _ in P[ds]], ds[:6])
