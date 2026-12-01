"""Third pass: synthetic style-shift probes on SOURCE validation images (no target data).

For each source domain d the clean tau=.9-faithful circuit (size taken from analyze2's curves) is kept and all
other residual channels are mean-ablated with clean-domain means. We then ask whether that clean mechanism still
classifies texture/colour-removed versions of the same images:
  probe_acc  = mean_{d,p} acc(full model, p(X_d))                    (non-circuit control)
  ctap       = mean_{d,p} acc(circuit_d only, p(X_d))                (CTA-P, primary)
  ctap_rel   = mean_{d,p} ctap_{d,p} / acc_d(clean)
Probes (fixed): gray, edge (inverted Sobel magnitude), poster (blur + 4-level posterize), chroma (chroma inversion).
"""
import argparse, glob, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from models import AdapterNet
from common import load_dataset
from analyze import (val_set, site_cache, site_means, attributions, class_circuits, circuit_masks, masked_acc,
                     ROOT, DEV)
from analyze2 import clean_acc, GRID

PROBES = ["gray", "edge", "poster", "chroma"]


@torch.no_grad()
def probe(xu8, kind, bs=256):
    """uint8 (N,H,W,3) -> uint8 (N,H,W,3) on CPU."""
    out = []
    for i in range(0, len(xu8), bs):
        x = xu8[i:i + bs].to(DEV).permute(0, 3, 1, 2).float() / 255
        g = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        if kind == "gray":
            y = g.expand_as(x)
        elif kind == "edge":
            gb = F.avg_pool2d(F.pad(g, (1, 1, 1, 1), mode="replicate"), 3, 1)
            kx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=DEV).view(1, 1, 3, 3)
            gp = F.pad(gb, (1, 1, 1, 1), mode="replicate")
            m = torch.sqrt(F.conv2d(gp, kx) ** 2 + F.conv2d(gp, kx.transpose(2, 3)) ** 2)
            m = m / m.flatten(1).quantile(0.99, dim=1).clamp(min=1e-6).view(-1, 1, 1, 1)
            y = (1 - m.clamp(0, 1)).expand_as(x)
        elif kind == "poster":
            xb = F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), 5, 1)
            y = torch.floor(xb * 4).clamp(max=3) / 3
        elif kind == "chroma":
            y = (2 * g - x).clamp(0, 1)
        out.append((y * 255).round().byte().permute(0, 2, 3, 1).cpu())
    return torch.cat(out)


def analyze_one(res, meta, doms, m2):
    C = len(meta["classes"])
    model = AdapterNet(res["arch"], C, dropout=0.3 if res["reg"] == "dropout" else 0.0).to(DEV)
    model.load_trainable(torch.load(os.path.join(ROOT, "ckpt", res["id"] + ".pt"), map_location=DEV))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    out = {"id": res["id"]}
    pa, cp, cr = [], [], []
    for d in res["sources"]:
        X, y = val_set(doms, d)
        cache = site_cache(model, X)
        mu = site_means(model, cache)
        A = class_circuits(attributions(model, cache, y, mu), y, C)
        acc = clean_acc(model, cache, y)
        curve = m2["curves"][d]
        ok = [k for k, a in enumerate(curve) if a >= 0.9 * acc]
        M = circuit_masks(A, GRID[ok[0] if ok else len(GRID) - 1])
        del cache
        for p in PROBES:
            cp_ = site_cache(model, probe(X, p))
            a_full = clean_acc(model, cp_, y)
            a_circ = masked_acc(model, cp_, y, M, mu)
            out[f"probe_{p}_{d}"] = a_full; out[f"ctap_{p}_{d}"] = a_circ
            pa.append(a_full); cp.append(a_circ); cr.append(a_circ / max(acc, 1e-6))
            del cp_
    out["probe_acc"] = float(np.mean(pa)); out["ctap"] = float(np.mean(cp)); out["ctap_rel"] = float(np.mean(cr))
    for p in PROBES:
        out[f"ctap_{p}"] = float(np.mean([out[f"ctap_{p}_{d}"] for d in res["sources"]]))
        out[f"probe_{p}"] = float(np.mean([out[f"probe_{p}_{d}"] for d in res["sources"]]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pacs")
    ap.add_argument("--filter", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    od = os.path.join(ROOT, "results", "metrics3"); os.makedirs(od, exist_ok=True)
    meta, doms = load_dataset(args.dataset)
    files = sorted(glob.glob(os.path.join(ROOT, "results", "train", f"{args.dataset}__*.json")))
    for f in [f for f in files if args.filter in f][args.shard::args.nshards]:
        res = json.load(open(f))
        op = os.path.join(od, res["id"] + ".json")
        m2p = os.path.join(ROOT, "results", "metrics2", res["id"] + ".json")
        if os.path.exists(op) or not os.path.exists(m2p):
            continue
        t0 = time.time()
        try:
            o = analyze_one(res, meta, doms, json.load(open(m2p)))
            o["time"] = time.time() - t0
            json.dump(o, open(op, "w"), indent=1)
            print(f"{res['id']}: ood={res['ood_acc']:.3f} probe={o['probe_acc']:.3f} ctap={o['ctap']:.3f} "
                  f"t={o['time']:.0f}s", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAILED", f, e, flush=True)


if __name__ == "__main__":
    main()
