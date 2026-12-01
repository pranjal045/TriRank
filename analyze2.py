"""Second analysis pass: faithfulness-calibrated circuit transfer (CTA-F) and domain-swap
invariance. Reuses the dense AtP circuits machinery from analyze.py.

CTA-F (proposed)
  For each source domain i, grow the circuit (top-rho residual channels per site ranked by
  |class-circuit attribution|, union over classes) until it is tau-faithful on its own domain:
      acc_i(circuit_i) >= tau * acc_i(full model).
  Calibrating size by faithfulness (not by a fixed fraction) removes the confound that
  architectures with distributed codes need larger circuits.
  Transfer factor   T_{i->j} = acc_j(circuit_i) / acc_j(full)      (i != j, both sources)
  Invariance        I = mean_{i!=j} T_{i->j}      ("does domain i's mechanism suffice on j?")
  Predicted OOD     CTA-F = ID-val-acc * I

DSI: accuracy on j when site activations are domain-shifted a -> a - mu_j + mu_i (all sites),
     relative to clean accuracy; measures reliance on domain-identity directions.
"""
import argparse, glob, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from models import AdapterNet
from common import load_dataset
from analyze import (val_set, site_cache, adapter_parts, site_means, attributions, class_circuits,
                     circuit_masks, masked_acc, ROOT, DEV)

GRID = [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8]
TAUS = [0.8, 0.9, 0.95]


@torch.no_grad()
def shifted_acc(model, cache_j, y_j, mu_j, mu_i, bs=256):
    hooks = {s: (lambda d: (lambda z: z + d))(mu_i[s] - mu_j[s]) for s in range(3)}
    correct = 0
    for k in range(0, len(y_j), bs):
        _, p0 = adapter_parts(model, 0, cache_j[0][k:k + bs])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, _ = model.suffix_post(p0, 0, hooks=hooks)
        correct += (lo.argmax(1).cpu() == y_j[k:k + bs]).sum().item()
    return correct / len(y_j)


@torch.no_grad()
def clean_acc(model, cache_j, y_j, bs=256):
    correct = 0
    for k in range(0, len(y_j), bs):
        _, p0 = adapter_parts(model, 0, cache_j[0][k:k + bs])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, _ = model.suffix_post(p0, 0)
        correct += (lo.argmax(1).cpu() == y_j[k:k + bs]).sum().item()
    return correct / len(y_j)


def analyze_one(res, meta, doms):
    C = len(meta["classes"])
    model = AdapterNet(res["arch"], C, dropout=0.3 if res["reg"] == "dropout" else 0.0).to(DEV)
    model.load_trainable(torch.load(os.path.join(ROOT, "ckpt", res["id"] + ".pt"), map_location=DEV))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    S = res["sources"]
    cache, ys, mus, A, acc = {}, {}, {}, {}, {}
    for d in S:
        X, y = val_set(doms, d)
        ys[d] = y
        cache[d] = site_cache(model, X)
        mus[d] = site_means(model, cache[d])
        A[d] = class_circuits(attributions(model, cache[d], y, mus[d]), y, C)
        acc[d] = clean_acc(model, cache[d], y)
    out = {"id": res["id"], "worst_val_acc": min(res["val_acc"].values())}
    # self-faithfulness curves
    curves = {i: [masked_acc(model, cache[i], ys[i], circuit_masks(A[i], r), mus[i]) for r in GRID] for i in S}
    out["curves"] = curves
    out["clean"] = acc
    for tau in TAUS:
        T, sizes = [], []
        for i in S:
            ok = [k for k, a in enumerate(curves[i]) if a >= tau * acc[i]]
            k = ok[0] if ok else len(GRID) - 1
            sizes.append(GRID[k])
            M = circuit_masks(A[i], GRID[k])
            for j in S:
                if j != i:
                    T.append(masked_acc(model, cache[j], ys[j], M, mus[j]) / max(acc[j], 1e-6))
        I = float(np.mean(T))
        out[f"inv_t{tau}"] = I
        out[f"inv_min_t{tau}"] = float(np.min(T))
        out[f"ctaf_t{tau}"] = res["id_val_acc"] * I
        out[f"ctaf_worst_t{tau}"] = out["worst_val_acc"] * I
        out[f"csize_t{tau}"] = float(np.mean(sizes))
    # domain-swap invariance
    D = []
    for i in S:
        for j in S:
            if i != j:
                D.append(shifted_acc(model, cache[j], ys[j], mus[j], mus[i]) / max(acc[j], 1e-6))
    out["dsi"] = float(np.mean(D))
    out["dsi_acc"] = res["id_val_acc"] * out["dsi"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pacs")
    ap.add_argument("--filter", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    od = os.path.join(ROOT, "results", "metrics2"); os.makedirs(od, exist_ok=True)
    meta, doms = load_dataset(args.dataset)
    files = sorted(glob.glob(os.path.join(ROOT, "results", "train", f"{args.dataset}__*.json")))
    for f in [f for f in files if args.filter in f][args.shard::args.nshards]:
        res = json.load(open(f))
        op = os.path.join(od, res["id"] + ".json")
        if os.path.exists(op):
            continue
        t0 = time.time()
        try:
            o = analyze_one(res, meta, doms)
            o["time"] = time.time() - t0
            json.dump(o, open(op, "w"), indent=1)
            print(f"{res['id']}: ood={res['ood_acc']:.3f} inv={o['inv_t0.9']:.3f} ctaf={o['ctaf_t0.9']:.3f} "
                  f"dsi={o['dsi']:.3f} size={o['csize_t0.9']:.2f} t={o['time']:.0f}s", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAILED", f, e, flush=True)


if __name__ == "__main__":
    main()
