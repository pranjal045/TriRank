"""Correlate every predictor with true OOD accuracy.

python eval_corr.py <metrics_dir> [dataset] [--out results.md]
Reports per target-domain Spearman rho (the paper's protocol: across the learner pool for a
fixed target), mean over targets, Kendall tau, within-architecture rho (harder: architecture
is the dominant factor), and partial rho controlling for ID validation accuracy.
"""
import glob, json, sys, os
import numpy as np
from scipy.stats import spearmanr, kendalltau, rankdata

METRICS = [
    ("id_val_acc", "ID val accuracy", "source"),
    ("id_train_acc", "Train accuracy", "source"),
    ("cka", "CKA (cross-domain)", "source"),
    ("svcca", "SVCCA", "source"),
    ("rsa", "RSA", "source"),
    ("mmd", "MMD alignment", "source"),
    ("grad_norm", "-Gradient norm", "source"),
    ("fisher", "-Fisher trace", "source"),
    ("ace_cas_jac", "ACE-CAS (Jaccard kernel)", "source"),
    ("ace_cas_wt", "ACE-CAS (weighted kernel)", "source"),
    ("ace_cas_rw", "ACE-CAS (random-walk kernel)", "source"),
    ("ace_1mcash_wt", "ACE 1-CAS-H (weighted)", "source"),
    ("soft_cas", "Soft-CAS (dense AtP circuits)", "source"),
    ("cta_self_u", "Circuit self-sufficiency", "source"),
    ("cta_ratio_u", "CTA ratio (pure transfer)", "source"),
    ("cta_u", "CTA (class-union circuits)", "source"),
    ("cta_g", "CTA (global circuits)", "source"),
    ("cta_min_u", "CTA-min (worst pair)", "source"),
    ("worst_val_acc", "Worst-domain val acc", "source"),
    ("dsi", "Domain-swap invariance", "source"),
    ("dsi_acc", "ID acc x DSI", "source"),
    ("csize_t0.9", "-Circuit size @90% faithful", "source"),
    ("inv_t0.9", "Circuit transfer factor I (tau=.9)", "source"),
    ("ctaf_t0.8", "CTA-F (tau=.8)", "source"),
    ("ctaf_t0.9", "CTA-F (tau=.9)", "source"),
    ("ctaf_t0.95", "CTA-F (tau=.95)", "source"),
    ("ctaf_worst_t0.9", "CTA-F worst-domain (tau=.9)", "source"),
    ("probe_acc", "Style-probe accuracy (control)", "source"),
    ("ctap", "CTA-P: circuit acc on style probes", "source"),
    ("ctap_rel", "CTA-P relative", "source"),
    ("loso_lin", "LOSO linear transfer", "source"),
    ("loso_ncm", "LOSO NCM transfer", "source"),
    ("loso_rel", "LOSO relative", "source"),
    ("loso_min", "LOSO worst source", "source"),
    ("ind_lin", "In-domain linear refit", "source"),
    ("stamp", "STAMP (2609.32672)", "source"),
    ("stamp_t1", "STAMP T=1", "source"),
    ("xstamp", "Cross-domain STAMP", "source"),
    ("xfeat", "Cross-domain STAMP (features)", "source"),
    ("fda_b05", "FDA cross-source b=.05", "source"),
    ("fda_b15", "FDA cross-source b=.15", "source"),
    ("fda_b50", "FDA cross-source b=.50", "source"),
    ("ccka", "Class-matched cross-domain CKA", "source"),
    ("dom_inv", "Domain invariance (1 - domain-probe acc)", "source"),
    ("atc_ref", "ATC (uses unlabeled target)", "target"),
    ("doc_ref", "DoC (uses unlabeled target)", "target"),
]


def load(d, dataset=None):
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))]
    if dataset:
        rows = [r for r in rows if r["dataset"] == dataset]
    d2 = os.path.join(os.path.dirname(d.rstrip("/")), "metrics2")
    for r in rows:
        f2 = os.path.join(d2, r["id"] + ".json")
        if os.path.exists(f2):
            m2 = json.load(open(f2))
            r.update({k: v for k, v in m2.items() if isinstance(v, (int, float))})
            if "csize_t0.9" in m2:
                r["csize_t0.9"] = -m2["csize_t0.9"]
        f4 = os.path.join(os.path.dirname(d.rstrip("/")), "metrics4", r["id"] + ".json")
        if os.path.exists(f4):
            r.update({k: v for k, v in json.load(open(f4)).items() if isinstance(v, (int, float)) and k != "time"})
        f5 = os.path.join(os.path.dirname(d.rstrip("/")), "metrics5", r["id"] + ".json")
        if os.path.exists(f5):
            r.update({k: v for k, v in json.load(open(f5)).items() if isinstance(v, (int, float)) and k != "time"})
        f3 = os.path.join(os.path.dirname(d.rstrip("/")), "metrics3", r["id"] + ".json")
        if os.path.exists(f3):
            r.update({k: v for k, v in json.load(open(f3)).items() if isinstance(v, (int, float)) and k != "time"})
    if os.environ.get("ONLY4"):
        rows = [r for r in rows if "loso_lin" in r]
    if os.environ.get("ONLY3"):
        rows = [r for r in rows if "ctap" in r]
    if os.environ.get("ONLY2"):
        rows = [r for r in rows if "ctaf_t0.9" in r]
    return rows


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def resid(a, b):
        A = np.vstack([b, np.ones_like(b)]).T
        return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
    ex, ey = resid(rx, rz), resid(ry, rz)
    return float(np.corrcoef(ex, ey)[0, 1])


def boot_ci(x, y, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        r = spearmanr(x[i], y[i])[0]
        if not np.isnan(r):
            vals.append(r)
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def evaluate(rows, keys=None):
    keys = keys or [m for m in METRICS if all(m[0] in r for r in rows)]
    targets = sorted(set(r["target"] for r in rows))
    archs = sorted(set(r["arch"] for r in rows))
    table = {}
    for k, name, kind in keys:
        if not all(k in r for r in rows):
            continue
        per_t, tau_t, part_t, within, cis = {}, {}, {}, [], {}
        for t in targets:
            R = [r for r in rows if r["target"] == t]
            x = np.array([r[k] for r in R], float); y = np.array([r["ood_acc"] for r in R])
            z = np.array([r["id_val_acc"] for r in R])
            per_t[t] = spearmanr(x, y)[0]
            tau_t[t] = kendalltau(x, y)[0]
            part_t[t] = partial_spearman(x, y, z) if k != "id_val_acc" else np.nan
            cis[t] = boot_ci(x, y)
            for a in archs:
                Ra = [r for r in R if r["arch"] == a]
                if len(Ra) >= 4:
                    xa = np.array([r[k] for r in Ra], float); ya = np.array([r["ood_acc"] for r in Ra])
                    if np.std(xa) > 0:
                        within.append(spearmanr(xa, ya)[0])
        table[k] = dict(name=name, kind=kind, per_t=per_t, mean=np.nanmean(list(per_t.values())),
                        tau=np.nanmean(list(tau_t.values())), partial=np.nanmean(list(part_t.values())),
                        within=np.nanmean(within) if within else np.nan, ci=cis, n=len(rows))
    return table, targets


def to_markdown(table, targets, title=""):
    lines = [f"### {title}", "",
             "| Metric | data | " + " | ".join(t for t in targets) +
             " | **Mean ρ** | Mean τ | within-arch ρ | partial ρ (given ID acc) |",
             "|---|---|" + "---|" * len(targets) + "---|---|---|---|"]
    for k, v in table.items():
        lines.append(f"| {v['name']} | {v['kind']} | " + " | ".join(f"{v['per_t'][t]:.3f}" for t in targets)
                     + f" | **{v['mean']:.3f}** | {v['tau']:.3f} | {v['within']:.3f} | {v['partial']:.3f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    d = sys.argv[1]
    ds = sys.argv[2] if len(sys.argv) > 2 else None
    rows = load(d, ds)
    print(f"{len(rows)} learners")
    table, targets = evaluate(rows)
    print(to_markdown(table, targets, f"{ds} (n={len(rows)})"))
