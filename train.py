"""Train the learner pool (frozen backbone + adapters) for leave-one-domain-out DG.

python train.py --dataset pacs --targets photo --archs resnet50 vit_small --objs erm irm coral dann --regs none dropout wd
Skips learners whose result json already exists. Saves only trainable params.
"""
import argparse, json, os, time, itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from models import AdapterNet
from common import load_dataset, augment, predict

ROOT = os.path.expanduser("~/ace")


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l):
        ctx.l = l
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.l * g, None


def irm_penalty(logits, y):
    scale = torch.ones(1, device=logits.device, requires_grad=True)
    loss = F.cross_entropy(logits * scale, y)
    g = torch.autograd.grad(loss, scale, create_graph=True)[0]
    return (g ** 2).sum()


def coral_pen(f1, f2):
    f1 = f1 - f1.mean(0, keepdim=True)
    f2 = f2 - f2.mean(0, keepdim=True)
    c1 = f1.T @ f1 / (len(f1) - 1)
    c2 = f2.T @ f2 / (len(f2) - 1)
    # DomainBed-style normalisation (mean over entries) keeps lambda=1 sane across dims
    return (c1 - c2).pow(2).mean()


def learner_id(dataset, target, arch, obj, reg, seed):
    return f"{dataset}__{target.replace(' ', '_')}__{arch}__{obj}__{reg}__s{seed}"  # no spaces in paths


def train_one(meta, doms, dataset, target, arch, obj, reg, seed, args, device):
    lid = learner_id(dataset, target, arch, obj, reg, seed)
    res_path = os.path.join(ROOT, "results", "train", lid + ".json")
    if os.path.exists(res_path):
        return
    torch.manual_seed(seed); np.random.seed(seed)
    sources = [d for d in meta["domains"] if d != target]
    C = len(meta["classes"])
    model = AdapterNet(arch, C, dropout=0.3 if reg == "dropout" else 0.0).to(device)
    model = model.to(memory_format=torch.channels_last) if model.channel_dim == 1 else model
    wd = 1e-4 if reg == "wd" else 0.0
    opt = torch.optim.Adam(model.trainable_parameters(), lr=args.lr, weight_decay=wd)  # coupled L2 as in the paper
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
    t0 = time.time()
    model.train()
    for step in range(total):
        xs, ys = [], []
        for d in sources:
            if ptr[d] + bs > len(perms[d]):
                perms[d] = doms[d]["tr"][torch.randperm(len(doms[d]["tr"]), generator=g)]
                ptr[d] = 0
            idx = perms[d][ptr[d]:ptr[d] + bs]; ptr[d] += bs
            xs.append(doms[d]["X"][idx]); ys.append(doms[d]["y"][idx])
        x = augment(torch.cat(xs), device)
        if model.channel_dim == 1:
            x = x.contiguous(memory_format=torch.channels_last)
        y = torch.cat(ys).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, feats = model(x)
        logits = logits.float(); feats = feats.float()
        K = len(sources)
        lg = logits.view(K, bs, -1); yy = y.view(K, bs); ff = feats.view(K, bs, -1)
        if obj == "erm":
            loss = F.cross_entropy(logits, y)
        elif obj == "irm":
            nll = sum(F.cross_entropy(lg[k], yy[k]) for k in range(K)) / K
            pen = sum(irm_penalty(lg[k], yy[k]) for k in range(K)) / K
            lam = args.irm_lambda if step >= args.irm_anneal else 1.0
            loss = nll + lam * pen
            if step == args.irm_anneal:  # DomainBed resets Adam when penalty jumps
                opt = torch.optim.Adam(model.trainable_parameters(), lr=args.lr, weight_decay=wd)  # coupled L2 as in the paper
        elif obj == "coral":
            pen = 0.0; n = 0
            for i in range(K):
                for j in range(i + 1, K):
                    pen = pen + coral_pen(ff[i], ff[j]); n += 1
            loss = F.cross_entropy(logits, y) + args.coral_lambda * pen / n
        elif obj == "dann":
            dl = torch.arange(K, device=device).repeat_interleave(bs)
            p = step / total
            grl = 2.0 / (1.0 + np.exp(-10 * p)) - 1.0  # Ganin schedule
            dlog = disc(GRL.apply(feats, grl))
            loss = F.cross_entropy(logits, y) + args.dann_lambda * F.cross_entropy(dlog, dl)
            dopt.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if disc is not None:
            dopt.step()
    train_time = time.time() - t0
    # ---- evaluation ----
    out = {"id": lid, "dataset": dataset, "target": target, "arch": arch, "obj": obj, "reg": reg,
           "seed": seed, "sources": sources, "train_time": train_time, "steps": total}
    val_acc, tr_acc = {}, {}
    for d in sources:
        va = doms[d]["va"]
        pr = predict(model, doms[d]["X"][va], device).argmax(1).cpu()
        val_acc[d] = (pr == doms[d]["y"][va]).float().mean().item()
        tr = doms[d]["tr"][:1000]
        pr = predict(model, doms[d]["X"][tr], device).argmax(1).cpu()
        tr_acc[d] = (pr == doms[d]["y"][tr]).float().mean().item()
    pr = predict(model, doms[target]["X"], device).argmax(1).cpu()
    out["ood_acc"] = (pr == doms[target]["y"]).float().mean().item()
    out["val_acc"] = val_acc; out["id_val_acc"] = float(np.mean(list(val_acc.values())))
    out["train_acc"] = tr_acc; out["id_train_acc"] = float(np.mean(list(tr_acc.values())))
    torch.save(model.trainable_state(), os.path.join(ROOT, "ckpt", lid + ".pt"))
    json.dump(out, open(res_path, "w"), indent=1)
    print(f"{lid}: ood={out['ood_acc']:.4f} idval={out['id_val_acc']:.4f} t={train_time:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pacs")
    ap.add_argument("--targets", nargs="+")
    ap.add_argument("--archs", nargs="+", default=["resnet18", "resnet50", "mobilenetv2", "vit_small"])
    ap.add_argument("--objs", nargs="+", default=["erm", "irm", "coral", "dann"])
    ap.add_argument("--regs", nargs="+", default=["none", "dropout", "wd"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--irm_lambda", type=float, default=1.0)
    ap.add_argument("--irm_anneal", type=int, default=0)
    ap.add_argument("--coral_lambda", type=float, default=1.0)
    ap.add_argument("--dann_lambda", type=float, default=1.0)
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "results", "train"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "ckpt"), exist_ok=True)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    meta, doms = load_dataset(args.dataset)
    norm = {d.replace(" ", "_"): d for d in meta["domains"]}  # accept "Real_World" for "Real World"
    targets = [norm[t.replace(" ", "_")] for t in args.targets] if args.targets else meta["domains"]
    for t, a, o, r, s in itertools.product(targets, args.archs, args.objs, args.regs, args.seeds):
        try:
            train_one(meta, doms, args.dataset, t, a, o, r, s, args, device)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("FAILED", t, a, o, r, s, e, flush=True)


if __name__ == "__main__":
    main()
