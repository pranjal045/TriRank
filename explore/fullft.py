"""Reviewer round 9 (POST HOC): does TriRank hold when the whole backbone is fine-tuned instead of adapters only?

Same recipes as the confirmatory pools (10 archs x ERM/IRM/CORAL/DANN, reg none, seed 0, 12 epochs, Adam lr 5e-5, batch 32
per source, identical augmentation and objectives as train.py), but every backbone parameter is trainable and BatchNorm
statistics are updated. No checkpoints are written (disk); instead each learner writes, right after training:
  results/train_ft/<lid>.json          same fields as train.py (val_acc, id_val_acc, ood_acc, ...)
  results/preds_ft/<lid>.npz           (base-pool learners only) P/C/E/M/Q on the fixed seed-0 sample of EVERY domain, exactly
                                       as tools/dump_preds.py draws it, plus S (full softmax) and L (logsumexp) on the target
LOSO fold learners (dataset <ds>_x<T>) only need the json (GL2 uses id_val_acc and ood_acc).

python explore/fullft.py --dataset iwildcam3 --targets C102 C117 C221 C309 [--archs ...]
python explore/fullft.py --dataset iwildcam3_xC102 --targets <its sources>      (LOSO folds)
"""
import argparse, json, os, sys, time, itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
from models import AdapterNet
from common import load_dataset, augment, predict, to_input
from train import GRL, irm_penalty, coral_pen, learner_id

ROOT = os.path.expanduser("~/ace")
ARCHS = ["resnet18", "resnet50", "vit_base", "vit_clip", "deit_small", "mobilenetv2", "vit_small", "resnet34", "efficientnet_b0", "convnext_tiny"]


class FullNet(AdapterNet):
    """AdapterNet with the backbone unfrozen: the prefix runs with gradients and BN layers train normally."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        for p in self.parameters():
            p.requires_grad = True

    def prefix(self, x):
        z = x
        for i in range(self.first_trainable + 1):
            z = self._stage(i, z)
        return z

    def train(self, mode=True):
        return nn.Module.train(self, mode)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


def write_json(obj, path):
    """Atomic write that cannot leave an empty file behind when the disk is full (the buffered json.dump of the first
    version failed silently at garbage collection and os.replace then installed a 0-byte file)."""
    s = json.dumps(obj, indent=1)
    with open(path + ".tmp", "w") as f:
        f.write(s); f.flush(); os.fsync(f.fileno())
    if os.path.getsize(path + ".tmp") != len(s.encode()):
        raise OSError("short write: " + path)
    os.replace(path + ".tmp", path)


def fixed_sample(meta, doms, n=2000):
    rng = np.random.default_rng(0); idx = {}
    for d in meta["domains"]:
        va = doms[d]["va"].numpy()
        idx[d] = np.sort(rng.choice(va, size=min(n, len(va)), replace=False))
    return idx


def train_one(meta, doms, idx, dataset, target, arch, obj, seed, args, device, base_pool):
    lid = learner_id(dataset, target, arch, obj, "none", seed)
    res_path = os.path.join(ROOT, "results", "train_ft", lid + ".json")
    if os.path.exists(res_path):
        return
    torch.manual_seed(seed); np.random.seed(seed)
    sources = [d for d in meta["domains"] if d != target]
    C = len(meta["classes"])
    model = FullNet(arch, C).to(device)
    model = model.to(memory_format=torch.channels_last) if model.channel_dim == 1 else model
    opt = torch.optim.Adam(model.trainable_parameters(), lr=args.lr)
    disc = None
    if obj == "dann":
        disc = nn.Sequential(nn.Linear(model.feat_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                             nn.Linear(256, len(sources))).to(device)
        dopt = torch.optim.Adam(disc.parameters(), lr=1e-4)
    bs = args.batch_size
    steps_per_epoch = min(len(doms[d]["tr"]) for d in sources) // bs
    total = steps_per_epoch * args.epochs
    g = torch.Generator().manual_seed(seed)
    perms = {d: doms[d]["tr"][torch.randperm(len(doms[d]["tr"]), generator=g)] for d in sources}
    ptr = {d: 0 for d in sources}
    t0 = time.time(); model.train()
    for step in range(total):
        xs, ys = [], []
        for d in sources:
            if ptr[d] + bs > len(perms[d]):
                perms[d] = doms[d]["tr"][torch.randperm(len(doms[d]["tr"]), generator=g)]; ptr[d] = 0
            ii = perms[d][ptr[d]:ptr[d] + bs]; ptr[d] += bs
            xs.append(doms[d]["X"][ii]); ys.append(doms[d]["y"][ii])
        x = augment(torch.cat(xs), device)
        if model.channel_dim == 1:
            x = x.contiguous(memory_format=torch.channels_last)
        y = torch.cat(ys).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, feats = model(x)
        logits = logits.float(); feats = feats.float()
        K = len(sources); lg = logits.view(K, bs, -1); yy = y.view(K, bs); ff = feats.view(K, bs, -1)
        if obj == "erm":
            loss = F.cross_entropy(logits, y)
        elif obj == "irm":
            loss = sum(F.cross_entropy(lg[k], yy[k]) for k in range(K)) / K + args.irm_lambda * sum(irm_penalty(lg[k], yy[k]) for k in range(K)) / K
        elif obj == "coral":
            pen = 0.0; n = 0
            for i in range(K):
                for j in range(i + 1, K):
                    pen = pen + coral_pen(ff[i], ff[j]); n += 1
            loss = F.cross_entropy(logits, y) + args.coral_lambda * pen / n
        else:
            dl = torch.arange(K, device=device).repeat_interleave(bs)
            grl = 2.0 / (1.0 + np.exp(-10 * step / total)) - 1.0
            loss = F.cross_entropy(logits, y) + args.dann_lambda * F.cross_entropy(disc(GRL.apply(feats, grl)), dl)
            dopt.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if disc is not None:
            dopt.step()
    train_time = time.time() - t0
    model.eval()
    out = {"id": lid, "dataset": dataset, "target": target, "arch": arch, "obj": obj, "reg": "none", "seed": seed,
           "sources": sources, "train_time": train_time, "steps": total, "regime": "full_finetune"}
    val_acc = {}
    with torch.no_grad():
        for d in sources:
            va = doms[d]["va"]
            val_acc[d] = (predict(model, doms[d]["X"][va], device).argmax(1).cpu() == doms[d]["y"][va]).float().mean().item()
        out["ood_acc"] = (predict(model, doms[target]["X"], device).argmax(1).cpu() == doms[target]["y"]).float().mean().item()
    out["val_acc"] = val_acc; out["id_val_acc"] = float(np.mean(list(val_acc.values())))
    if base_pool:
        P = {}
        with torch.no_grad():
            for d in meta["domains"]:
                lo = predict(model, doms[d]["X"][torch.from_numpy(idx[d])], device); p = lo.softmax(1); top = lo.topk(2, 1).values
                P[f"P_{lid}__{d}"] = lo.argmax(1).cpu().numpy().astype(np.uint16)
                P[f"C_{lid}__{d}"] = p.max(1).values.cpu().numpy().astype(np.float16)
                P[f"E_{lid}__{d}"] = (-(p * p.clamp_min(1e-12).log()).sum(1)).cpu().numpy().astype(np.float16)
                P[f"M_{lid}__{d}"] = (top[:, 0] - top[:, 1]).cpu().numpy().astype(np.float16)
                P[f"Q_{lid}__{d}"] = p.mean(0).cpu().numpy().astype(np.float16)
                P[f"y_{d}"] = doms[d]["y"][torch.from_numpy(idx[d])].numpy().astype(np.int32)
                if d == target:
                    P[f"S_{lid}__{d}"] = p.cpu().numpy().astype(np.float16)
                    P[f"L_{lid}__{d}"] = torch.logsumexp(lo, 1).cpu().numpy().astype(np.float16)
        pp = os.path.join(ROOT, "results", "preds_ft", lid + ".npz")
        np.savez_compressed(pp + ".tmp.npz", **P); os.replace(pp + ".tmp.npz", pp)
    write_json(out, res_path)
    print(f"{lid}: ood={out['ood_acc']:.4f} idval={out['id_val_acc']:.4f} t={train_time:.0f}s", flush=True)
    del model, opt; torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--targets", nargs="+")
    ap.add_argument("--archs", nargs="+", default=ARCHS)
    ap.add_argument("--objs", nargs="+", default=["erm", "irm", "coral", "dann"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--irm_lambda", type=float, default=1.0)
    ap.add_argument("--coral_lambda", type=float, default=1.0)
    ap.add_argument("--dann_lambda", type=float, default=1.0)
    args = ap.parse_args()
    for sub in ("train_ft", "preds_ft"):
        os.makedirs(os.path.join(ROOT, "results", sub), exist_ok=True)
    device = "cuda"; torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True
    meta, doms = load_dataset(args.dataset)
    base_pool = "_x" not in args.dataset
    idx = fixed_sample(meta, doms) if base_pool else None
    norm = {d.replace(" ", "_"): d for d in meta["domains"]}
    targets = [norm[t.replace(" ", "_")] for t in args.targets] if args.targets else meta["domains"]
    for t, a, o in itertools.product(targets, args.archs, args.objs):
        try:
            train_one(meta, doms, idx, args.dataset, t, a, o, args.seed, args, device, base_pool)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("FAILED", t, a, o, e, flush=True)


if __name__ == "__main__":
    main()
