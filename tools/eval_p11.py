"""Phase 11 FROZEN confirmatory evaluation (registered in prereg/phase11.md; sha256 recorded there and time-stamped publicly
with OpenTimestamps before the Phase 11 datasets were built).

Fresh datasets from two domain families unrelated to every earlier dataset: vlcs and nico (4 targets each, 8 targets).
Scores are computed by the Phase 8 frozen script tools/eval_p8.py (unchanged, sha256 66f67c7f...), whose per-dataset
output is printed first. TriRank-0 = zr(id) + zr(doc) + zr(agreement with the leave-one-out majority vote of the top 25%
by zr(id) + zr(doc)).

PRIMARY tests (joint over the 8 new targets; recipe-cluster bootstrap, one recipe draw shared by all targets, B = 10000,
rng seed 0; two-sided p = 2 min(P(Δ<=0), P(Δ>=0)), floor 1/B; Holm over the three):
  P1  TriRank   − ID       P2  TriRank − DoC       P3  TriRank-0 − ID
SECONDARY: per-dataset Δ (from eval_p8 output); TriRank − LB, ATC, AC, agreement jointly; all 14 fresh targets
(Phase 8 iwildcam3 + domainnet2 and Phase 11) jointly for TriRank − ID / DoC.
Usage: python tools/eval_p11.py
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(HERE, "tools")); sys.path.insert(0, HERE)
import eval_p8 as F8

NEW = ["vlcs", "nico"]; OLD = ["iwildcam3", "domainnet2"]; B = 10000; N = 40


def add_trirank0(res):
    for t, (F, y) in res.items():
        # same vote rule as eval_p8 (vote_agree), elite chosen by zr(id) + zr(doc) instead of zr(gl2) + zr(doc)
        P, n = F["_preds"], len(y)
        top = np.argsort(-(F8.zr(F["id"]) + F8.zr(F["doc"])))[:max(3, int(round(0.25 * n)))]
        F["trirank0"] = F8.zr(F["id"]) + F8.zr(F["doc"]) + F8.zr(F8.vote_agree(P, lambda i: [j for j in top if j != i]))


def run(ds):
    res = F8.evaluate(ds)                              # prints the Phase 8 per-dataset tests, unchanged
    P = F8.Preds(ds)
    keys = [(a, o) for a in sorted(F8.ARCHS) for o in sorted(F8.OBJS)]
    rows = [r for r in F8.ALL if r["dataset"] == ds]
    for t in res:
        Rd = {(r["arch"], r["obj"]): r for r in rows if r["target"] == t}
        res[t][0]["_preds"] = np.stack([P.get(Rd[k], "P", t) for k in keys]).astype(np.int64)
    add_trirank0(res)
    return {(ds, t): v for t, v in res.items()}


def joint(res, a, b):
    rng = np.random.default_rng(0); T = sorted(res)
    d = lambda t, ix: F8.rho(res[t][0][a][ix], res[t][1][ix]) - F8.rho(res[t][0][b][ix], res[t][1][ix])
    o = np.mean([d(t, np.arange(N)) for t in T])
    bs = np.array([np.mean([d(t, ix) for t in T]) for ix in (rng.integers(0, N, N) for _ in range(B))])
    l, h = np.percentile(bs, [2.5, 97.5]); p = max(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())), 1.0 / B)
    wins = sum(d(t, np.arange(N)) > 0 for t in T)
    return o, l, h, p, wins, len(T)


def main():
    R = {}
    for ds in NEW:
        R.update(run(ds))
    print("\n######## Phase 11 joint tests over the new targets", sorted(R))
    for k in ["id", "gl2", "doc", "atc", "ac", "agr", "trirank0", "trirank"]:
        print(f"  mean ρ {k:9s} {np.mean([F8.rho(R[t][0][k], R[t][1]) for t in R]):.3f}")
    prim = [("P1", "trirank", "id"), ("P2", "trirank", "doc"), ("P3", "trirank0", "id")]
    out = [(nm, a, b) + joint(R, a, b) for nm, a, b in prim]
    order = sorted(range(3), key=lambda i: out[i][6]); adj = [0.0] * 3; run_max = 0.0
    for r, i in enumerate(order):
        run_max = max(run_max, min(1.0, (3 - r) * out[i][6])); adj[i] = run_max
    for i, (nm, a, b, o, l, h, p, w, nt) in enumerate(out):
        v = "SUPPORTED" if adj[i] < 0.05 and o > 0 else ("REVERSED" if adj[i] < 0.05 else "not significant")
        print(f"  {nm} {a} − {b:4s} {o:+.3f} CI ({l:+.3f},{h:+.3f}) p = {p:.4f} Holm p = {adj[i]:.4f} wins {w}/{nt}  {v}", flush=True)
    print("  secondary:")
    for b in ["gl2", "atc", "ac", "agr"]:
        o, l, h, p, w, nt = joint(R, "trirank", b)
        print(f"    trirank − {b:4s} {o:+.3f} CI ({l:+.3f},{h:+.3f}) p = {p:.4f} wins {w}/{nt}", flush=True)
    A = dict(R)
    for ds in OLD:
        A.update(run(ds))
    print(f"\n######## secondary: all {len(A)} fresh targets (Phase 8 + Phase 11)")
    for b in ["id", "doc"]:
        o, l, h, p, w, nt = joint(A, "trirank", b)
        print(f"    trirank − {b:4s} {o:+.3f} CI ({l:+.3f},{h:+.3f}) p = {p:.4f} wins {w}/{nt}", flush=True)


if __name__ == "__main__":
    main()
