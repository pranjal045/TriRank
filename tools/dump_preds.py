"""Phase 8 data step: per-sample predictions of every saved learner (base pool AND leave-one-source-out fold models)
on a fixed, never-trained-on sample of EVERY domain of a dataset.

For each domain d we draw (seed 0) up to N indices from d's validation split `va`. No learner was trained on `va` of any
domain (fold views are symlinks to the base data, same splits), so for every learner each sampled point is either
held-out-in-domain (sources) or out-of-domain (held-out source / target). Labels are stored so the analysis can compute
accuracies on held-out SOURCE domains; target labels are only used as ground truth in the analysis, never as inputs.

Efficiency: per (dataset, arch) the frozen backbone prefix is computed ONCE per image batch and shared by all learners
of that architecture (base 4 objectives x K targets + fold models), which only differ in adapters + head.

Output: ~/ace/results/preds/<dataset>__<arch>.npz with
  idx_<d>, y_<d>                         sampled indices and labels of domain d
  P_<lid>__<d>  uint16 predicted label   C_<lid>__<d> float16 max-softmax  E_<lid>__<d> float16 entropy
  M_<lid>__<d>  float16 logit margin (top1 - top2)
  Q_<lid>__<d>  float16 mean softmax vector over the sample (C,)
Usage: python tools/dump_preds.py --dataset pacs [--archs ...] [--n 2000]
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
from models import AdapterNet
from common import load_dataset, to_input

ROOT = os.path.expanduser("~/ace")
ARCHS = ["resnet18", "resnet50", "vit_base", "vit_clip", "deit_small", "mobilenetv2", "vit_small", "resnet34", "efficientnet_b0", "convnext_tiny"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--archs", nargs="+", default=ARCHS)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=128)
    # review additions (defaults reproduce the original behaviour exactly):
    ap.add_argument("--seed", type=int, default=-1, help="only learners of this seed (-1 = all, original behaviour)")
    ap.add_argument("--outdir", default="preds", help="subdirectory of results/")
    ap.add_argument("--full", action="store_true", help="also store S_<lid>__<target>: full softmax (float16) of BASE learners on their own target")
    ap.add_argument("--base-only", action="store_true", help="skip LOSO fold learners")
    a = ap.parse_args()
    ds = a.dataset; dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    meta, doms = load_dataset(ds); C = len(meta["classes"]); D = meta["domains"]
    rng = np.random.default_rng(0)
    idx = {}
    for d in D:
        va = doms[d]["va"].numpy()
        idx[d] = np.sort(rng.choice(va, size=min(a.n, len(va)), replace=False))
    os.makedirs(os.path.join(ROOT, "results", a.outdir), exist_ok=True)
    recs = []
    for f in glob.glob(os.path.join(ROOT, "results", "train", "*.json")):
        r = json.load(open(f))
        if r.get("reg") != "none" or (r["dataset"] != ds and not r["dataset"].startswith(ds + "_x")):
            continue
        if a.seed >= 0 and r.get("seed", 0) != a.seed:
            continue
        if a.base_only and r["dataset"] != ds:
            continue
        recs.append(r)
    print(f"{ds}: {len(recs)} learners, domains {D}, n per domain {[len(idx[d]) for d in D]}", flush=True)
    for arch in a.archs:
        out_path = os.path.join(ROOT, "results", a.outdir, f"{ds}__{arch}.npz")
        if os.path.exists(out_path):
            print("exists", out_path); continue
        R = [r for r in recs if r["arch"] == arch]
        if not R:
            continue
        t0 = time.time()
        base = AdapterNet(arch, C).to(dev).eval()
        # IMPORTANT: autocast caches bf16 casts of leaf tensors that require grad for the whole autocast block, so swapping
        # adapter weights in place inside the block would silently reuse the first learner's weights. Freeze everything.
        for p_ in base.parameters():
            p_.requires_grad_(False)
        models = []; base_tgt = {r["id"]: r["target"] for r in R if r["dataset"] == ds}
        for r in R:
            sd =torch.load(os.path.join(ROOT, "ckpt", r["id"] + ".pt"), map_location=dev, weights_only=True)
            models.append((r["id"], sd))
        out = {}
        for d in D:
            out[f"idx_{d}"] = idx[d]; out[f"y_{d}"] = doms[d]["y"][torch.from_numpy(idx[d])].numpy().astype(np.int32)
            acc = {lid: [] for lid, _ in models}
            X = doms[d]["X"]
            for i in range(0, len(idx[d]), a.bs):
                xb = to_input(X[torch.from_numpy(idx[d][i:i + a.bs])], dev)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    z = base.prefix(xb)
                    for lid, sd in models:
                        base.load_trainable(sd)
                        lo, _ = base.suffix(z, 0)
                        acc[lid].append(lo.float())
            for lid, _ in models:
                lo = torch.cat(acc[lid]); p = lo.softmax(1)
                top = lo.topk(2, 1).values
                out[f"P_{lid}__{d}"] = lo.argmax(1).cpu().numpy().astype(np.uint16)
                out[f"C_{lid}__{d}"] = p.max(1).values.cpu().numpy().astype(np.float16)
                out[f"E_{lid}__{d}"] = (-(p * p.clamp_min(1e-12).log()).sum(1)).cpu().numpy().astype(np.float16)
                out[f"M_{lid}__{d}"] = (top[:, 0] - top[:, 1]).cpu().numpy().astype(np.float16)
                out[f"Q_{lid}__{d}"] = p.mean(0).cpu().numpy().astype(np.float16)
                if a.full and base_tgt.get(lid) == d:
                    out[f"S_{lid}__{d}"] = p.cpu().numpy().astype(np.float16)
                    out[f"L_{lid}__{d}"] = torch.logsumexp(lo, 1).cpu().numpy().astype(np.float16)  # energy = -L
        np.savez_compressed(out_path + ".tmp.npz", **out); os.replace(out_path + ".tmp.npz", out_path)
        # sanity: sampled source-val accuracy must match the stored val_acc (sample is a subset of the same va split)
        dv = np.array([float((out[f"P_{r['id']}__{d}"] == out[f"y_{d}"]).mean()) - r["val_acc"][d] for r in R for d in r["val_acc"]])
        do = np.array([float((out[f"P_{r['id']}__{r['target']}"] == out[f"y_{r['target']}"]).mean()) - r["ood_acc"] for r in R])
        flag = "OK" if abs(dv.mean()) < 0.01 and np.abs(dv).max() < 0.12 else "SANITY_FAIL"
        print(f"{ds} {arch}: {len(R)} learners in {time.time() - t0:.0f}s  val diff mean {dv.mean():+.4f} max|.| {np.abs(dv).max():.3f}"
              f"  ood diff mean {do.mean():+.4f} sd {do.std():.3f}  {flag}", flush=True)


if __name__ == "__main__":
    main()
