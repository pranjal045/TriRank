"""Fifth pass (Phase 3): generic shift-battery accuracies on SOURCE validation images only (no target data).
Writes results/metrics5/<id>.json.

Perturbations (none overlap the analyze3 style probes gray/edge/poster/chroma or the FDA probes):
  hue      chroma rotated by 120 degrees in YIQ space (colour/stain shift)
  desat    saturation x0.3
  lowcon   contrast x0.4 around the image mean
  dark     gamma 2.2 then x0.6 (night / under-exposure)
  blur     Gaussian blur sigma=3 px (focus / resolution shift)
  noise    additive Gaussian noise sigma=0.08 (sensor noise)
  shuffle  4x4 patch shuffle (destroys global shape, keeps local texture)
  zoom     centre 60% crop resized back (scale / framing shift)
Scores: bat_<p> = mean over source domains of accuracy; bat = mean probit accuracy over the 8 perturbations;
bat_min = worst perturbation; bat_rel = mean(acc_p / clean acc).  At most NVAL val images per source domain
(fixed first-NVAL of a seed-0 permutation).
"""
import argparse, glob, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import norm
from common import load_dataset
from analyze4 import run, load_model, DEV, ROOT

NVAL = 500
PERTS = ["hue", "desat", "lowcon", "dark", "blur", "noise", "shuffle", "zoom"]


def _gauss(sigma):
    k = int(4 * sigma) | 1
    t = torch.arange(k, device=DEV).float() - k // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2)); return g / g.sum()


@torch.no_grad()
def perturb(xu8, kind, seed=0, bs=128):
    out = []; gen = torch.Generator(device=DEV).manual_seed(seed)
    for i in range(0, len(xu8), bs):
        x = xu8[i:i + bs].to(DEV).permute(0, 3, 1, 2).float() / 255
        if kind == "hue":
            M = torch.tensor([[.299, .587, .114], [.596, -.274, -.322], [.211, -.523, .312]], device=DEV)
            yiq = torch.einsum("ij,bjhw->bihw", M, x); c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
            i_, q_ = yiq[:, 1] * c - yiq[:, 2] * s, yiq[:, 1] * s + yiq[:, 2] * c
            y = torch.einsum("ij,bjhw->bihw", torch.linalg.inv(M), torch.stack([yiq[:, 0], i_, q_], 1))
        elif kind == "desat":
            g = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]); y = g + 0.3 * (x - g)
        elif kind == "lowcon":
            m = x.mean((1, 2, 3), keepdim=True); y = m + 0.4 * (x - m)
        elif kind == "dark":
            y = 0.6 * x ** 2.2
        elif kind == "blur":
            g = _gauss(3.0); k = len(g); C = x.shape[1]
            y = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).repeat(C, 1, 1, 1), groups=C)
            y = F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).repeat(C, 1, 1, 1), groups=C)
        elif kind == "noise":
            y = x + 0.08 * torch.randn(x.shape, device=DEV, generator=gen)
        elif kind == "shuffle":
            B, C, H, W = x.shape; n = 4; ph, pw = H // n, W // n
            p = x[:, :, :ph * n, :pw * n].reshape(B, C, n, ph, n, pw).permute(0, 2, 4, 1, 3, 5).reshape(B, n * n, C, ph, pw)
            perm = torch.randperm(n * n, device=DEV, generator=gen); p = p[:, perm]
            y = p.reshape(B, n, n, C, ph, pw).permute(0, 3, 1, 4, 2, 5).reshape(B, C, ph * n, pw * n)
            y = F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)
        elif kind == "zoom":
            B, C, H, W = x.shape; h, w = int(H * .6), int(W * .6); t, l = (H - h) // 2, (W - w) // 2
            y = F.interpolate(x[:, :, t:t + h, l:l + w], size=(H, W), mode="bilinear", align_corners=False, antialias=True)
        out.append((y.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu())
    return torch.cat(out)


def battery_one(res, meta, doms):
    model = load_model(res, meta); S = res["sources"]
    out = {"id": res["id"]}; acc = {p: [] for p in PERTS}; clean = []
    for d in S:
        vi = doms[d]["va"]; vi = vi[torch.randperm(len(vi), generator=torch.Generator().manual_seed(0))[:NVAL]]
        X = doms[d]["X"][vi]; y = doms[d]["y"][vi]
        lo, _ = run(model, X); a0 = (lo.argmax(1).cpu() == y).float().mean().item(); clean.append(a0)
        for p in PERTS:
            lo, _ = run(model, perturb(X, p))
            a = (lo.argmax(1).cpu() == y).float().mean().item(); out[f"bat_{p}_{d}"] = a; acc[p].append(a)
    c0 = float(np.mean(clean)); out["bat_clean"] = c0
    for p in PERTS:
        out[f"bat_{p}"] = float(np.mean(acc[p]))
    A = np.array([out[f"bat_{p}"] for p in PERTS])
    out["bat"] = float(np.mean(norm.ppf(np.clip(A, 1e-3, 1 - 1e-3))))
    out["bat_min"] = float(A.min()); out["bat_rel"] = float(np.mean(A / max(c0, 1e-6)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=30, help="parent mode: children of this many learners (memory grows per model load)")
    ap.add_argument("--child", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    od = os.path.join(ROOT, "results", "metrics5"); os.makedirs(od, exist_ok=True)
    files = sorted(glob.glob(os.path.join(ROOT, "results", "train", f"{args.dataset}__*.json")))
    todo = [f for f in files if not os.path.exists(os.path.join(od, os.path.basename(f)))]
    print(args.dataset, len(files), "learners,", len(todo), "to do", flush=True)
    if not todo:
        return
    if not args.child and args.chunk > 0 and not args.limit:
        import subprocess, sys
        left = lambda: sum(not os.path.exists(os.path.join(od, os.path.basename(f))) for f in files)
        stall = 0
        while left() and stall < 3:
            before = left()
            subprocess.run([sys.executable, os.path.abspath(__file__), "--dataset", args.dataset, "--child", "--limit", str(args.chunk)])
            stall = stall + 1 if left() >= before else 0
        print(f"parent done: {left()} learners without output", flush=True)
        return
    meta, doms = load_dataset(args.dataset)
    for n, f in enumerate(todo):
        if args.limit and n >= args.limit:
            break
        res = json.load(open(f)); t0 = time.time()
        try:
            o = battery_one(res, meta, doms); o["time"] = time.time() - t0
            json.dump(o, open(os.path.join(od, res["id"] + ".json"), "w"), indent=1)
            print(f"{res['id']}: bat={o['bat']:.3f} min={o['bat_min']:.3f} rel={o['bat_rel']:.3f} ood={res['ood_acc']:.3f} t={o['time']:.0f}s", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAILED", f, e, flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
