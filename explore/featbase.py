"""Reviewer round 11 (POST HOC): feature-space label-free baselines for the fresh pools, from the saved checkpoints.

For every base learner (seed 0, reg none) of a dataset, on the same fixed sample as tools/dump_preds.py (default_rng(0),
<= 2000 validation images per domain):
  iwcv_f, dev_f  importance-weighted source-validation error without / with the control variate (Sugiyama et al. 2007;
                 You et al. 2019), density ratio from a logistic-regression domain classifier on the learner's own
                 penultimate FEATURES (standardised, PCA to 32 dims). Reported as negatives (higher = better).
  disp           feature dispersion score (Xie et al. 2023): log of the pseudo-label-weighted between-class scatter of the
                 target features, sum_k n_k ||mu_k - mu||^2 / (K' - 1). Higher = better.
  projnorm       ProjNorm (Yu et al. 2022): pseudo-label the target sample with the learner, fine-tune the SAME initial
                 trainable parameters (torch.manual_seed(seed) before AdapterNet, as in train.py) on the pseudo-labelled
                 target for 300 Adam steps (lr 5e-5, batch 64, training augmentation), and take the L2 distance to the
                 learner's own trained parameters. Reported as a negative (higher = better).
Output: results/featbase/<dataset>.json  {lid: {...}}
python explore/featbase.py --dataset iwildcam3
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
from models import AdapterNet
from common import load_dataset, to_input, augment

ROOT = os.path.expanduser("~/ace")
ARCHS = ["resnet18", "resnet50", "vit_base", "vit_clip", "deit_small", "mobilenetv2", "vit_small", "resnet34", "efficientnet_b0", "convnext_tiny"]


def logreg(X, y, l2=1e-3, it=50):
    X = np.c_[X, np.ones(len(X))]; w = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30))); g = X.T @ (p - y) / len(y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X / len(y) + l2 * np.eye(len(w)); w -= np.linalg.solve(H, g)
    return w


def iwcv_dev(Fs, Ft, L, k=32):
    Z = np.r_[Fs, Ft].astype(np.float64); mu, sd = Z.mean(0), Z.std(0) + 1e-6; Z = (Z - mu) / sd
    U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False); Z = Z @ Vt[:k].T; Z /= Z.std(0) + 1e-9
    y = np.r_[np.zeros(len(Fs)), np.ones(len(Ft))]; w = logreg(Z, y)
    ps = 1 / (1 + np.exp(-np.clip(np.c_[Z[:len(Fs)], np.ones(len(Fs))] @ w, -30, 30)))
    ps = np.clip(ps, 1e-3, 1 - 1e-3); W = (len(Fs) / len(Ft)) * ps / (1 - ps)
    wl = W * L; iw = wl.mean(); eta = -np.cov(wl, W)[0, 1] / (W.var(ddof=1) + 1e-12)
    return -float(iw), -float(iw + eta * W.mean() - eta)


def dispersion(Ft, yhat):
    Ft = Ft.astype(np.float64); mu = Ft.mean(0); s = 0.0; ks = np.unique(yhat)
    for k in ks:
        m = yhat == k; s += m.sum() * np.sum((Ft[m].mean(0) - mu) ** 2)
    return float(np.log(s / max(len(ks) - 1, 1) + 1e-12))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=300); a = ap.parse_args()
    ds, dev = a.dataset, "cuda"; torch.backends.cuda.matmul.allow_tf32 = True
    out_path = os.path.join(ROOT, "results", "featbase", ds + ".json"); os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}
    meta, doms = load_dataset(ds); C = len(meta["classes"]); D = meta["domains"]
    rng = np.random.default_rng(0); idx = {}
    for d in D:
        va = doms[d]["va"].numpy(); idx[d] = np.sort(rng.choice(va, size=min(a.n, len(va)), replace=False))
    Y = {d: doms[d]["y"][torch.from_numpy(idx[d])].numpy() for d in D}
    recs = [json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "results", "train", f"{ds}__*.json"))]
    recs = [r for r in recs if r.get("reg") == "none" and r.get("seed", 0) == 0 and r["arch"] in ARCHS]
    print(f"{ds}: {len(recs)} base learners, {len(done)} done", flush=True)
    for arch in ARCHS:
        R = [r for r in recs if r["arch"] == arch and r["id"] not in done]
        if not R:
            continue
        t0 = time.time(); base = AdapterNet(arch, C).to(dev).eval()
        for p_ in base.parameters():
            p_.requires_grad_(False)
        sds = {r["id"]: torch.load(os.path.join(ROOT, "ckpt", r["id"] + ".pt"), map_location=dev, weights_only=True) for r in R}
        feats = {r["id"]: {} for r in R}; logits = {r["id"]: {} for r in R}
        for d in D:
            acc = {lid: ([], []) for lid in sds}
            for i in range(0, len(idx[d]), 128):
                xb = to_input(doms[d]["X"][torch.from_numpy(idx[d][i:i + 128])], dev)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    z = base.prefix(xb)
                    for lid, sd in sds.items():
                        base.load_trainable(sd); lo, fe = base.suffix(z, 0)
                        acc[lid][0].append(lo.float().cpu()); acc[lid][1].append(fe.float().cpu())
            for lid in sds:
                logits[lid][d] = torch.cat(acc[lid][0]).numpy(); feats[lid][d] = torch.cat(acc[lid][1]).numpy()
        for r in R:
            lid, t, S = r["id"], r["target"], r["sources"]
            Fs = np.concatenate([feats[lid][s] for s in S]); Ft = feats[lid][t]
            L = np.concatenate([(logits[lid][s].argmax(1) != Y[s]).astype(np.float64) for s in S])
            iw, dv = iwcv_dev(Fs, Ft, L); yhat = logits[lid][t].argmax(1); disp = dispersion(Ft, yhat)
            # ProjNorm
            torch.manual_seed(r.get("seed", 0)); np.random.seed(r.get("seed", 0))
            m0 = AdapterNet(arch, C).to(dev)
            opt = torch.optim.Adam(m0.trainable_parameters(), lr=5e-5); m0.train()
            g = torch.Generator().manual_seed(0); Xt = doms[t]["X"][torch.from_numpy(idx[t])]; yt = torch.from_numpy(yhat).long()
            for step in range(a.steps):
                ii = torch.randint(0, len(Xt), (64,), generator=g)
                x = augment(Xt[ii], dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lo, _ = m0(x)
                loss = F.cross_entropy(lo.float(), yt[ii].to(dev)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            ref = sds[lid]; tun = m0.trainable_state(); sq = 0.0
            for part in ("adapters", "head"):
                for k, v in tun[part].items():
                    sq += float(((v.float() - ref[part][k].float()) ** 2).sum())
            done[lid] = {"target": t, "iwcv_f": iw, "dev_f": dv, "disp": disp, "projnorm": -float(np.sqrt(sq))}
            del m0, opt; torch.cuda.empty_cache()
        with open(out_path + ".tmp", "w") as f:
            json.dump(done, f); f.flush(); os.fsync(f.fileno())
        os.replace(out_path + ".tmp", out_path)
        print(f"{ds} {arch}: {len(R)} learners in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
