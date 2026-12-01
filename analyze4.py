"""Fourth pass: source-only transfer / invariance scores (no target data). Writes results/metrics4/<id>.json.

Scores (all from the M source domains of a learner, never the target):
  loso_lin   leave-one-source-out linear transfer: refit a linear head on the learner's penultimate features of
             M-1 source domains (train split), test on the held-out source's val split; mean over held-out sources.
  loso_ncm   same with a nearest-class-mean (cosine) head (no fitting hyper-parameters).
  ind_lin    in-domain linear ceiling (head fit on the held-out source's own train split), for loso_rel.
  loso_rel   loso_lin / ind_lin.
  stamp      STAMP (arXiv 2609.32672): 1 - SV/AV on temperature-scaled softmax, same-class vs random pairs
             drawn from pooled source val images.  [baseline]
  xstamp     cross-domain STAMP: semantic pairs = same class, DIFFERENT source domains.
  xfeat      xstamp computed on L2-normalised penultimate features instead of probabilities.
  fda_b{05,15,50}  accuracy on source val images whose low-frequency Fourier amplitude (square of half-width
             beta*H) is replaced by that of a random image from another source domain (FDA, Yang & Soatto 2020).
"""
import argparse, glob, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from models import AdapterNet
from common import load_dataset, to_input

ROOT = os.path.expanduser("~/ace")
DEV = "cuda"
NTR = 1200          # max train images per source domain used for head refits
NPAIR = 2000
BETAS = [0.05, 0.15, 0.5]
WD = 1e-3


@torch.no_grad()
def run(model, X, bs=128):
    lo, fe = [], []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, f = model(to_input(X[i:i + bs], DEV))
        lo.append(l.float()); fe.append(f.float())
    return torch.cat(lo), torch.cat(fe)


@torch.no_grad()
def fda(xu8, partner_u8, beta):
    """Swap the centred low-frequency amplitude block of xu8 with partner's; uint8 in/out (N,H,W,3)."""
    out = []
    for i in range(0, len(xu8), 64):
        x = xu8[i:i + 64].to(DEV).permute(0, 3, 1, 2).float()
        p = partner_u8[i:i + 64].to(DEV).permute(0, 3, 1, 2).float()
        Fx = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1)); Fp = torch.fft.fftshift(torch.fft.fft2(p), dim=(-2, -1))
        H, W = x.shape[-2:]; b = max(1, int(beta * min(H, W)))
        ch, cw = H // 2, W // 2
        amp, pha = Fx.abs(), Fx.angle()
        amp[..., ch - b:ch + b, cw - b:cw + b] = Fp.abs()[..., ch - b:ch + b, cw - b:cw + b]
        y = torch.fft.ifft2(torch.fft.ifftshift(torch.polar(amp, pha), dim=(-2, -1))).real
        out.append(y.clamp(0, 255).round().byte().permute(0, 2, 3, 1).cpu())
    return torch.cat(out)


def fit_linear(Xtr, ytr, C, iters=100):
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Z = (Xtr - mu) / sd
    W = torch.zeros(Z.shape[1], C, requires_grad=True)
    b = torch.zeros(C, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Z @ W + b, ytr) + WD * (W ** 2).sum()
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    W, b = W.detach(), b.detach()
    return lambda X: ((X - mu) / sd) @ W + b


def ncm(Xtr, ytr, C):
    Z = F.normalize(Xtr, dim=1)
    M = torch.stack([Z[ytr == c].mean(0) if (ytr == c).any() else torch.zeros(Z.shape[1])
                     for c in range(C)])
    M = F.normalize(M, dim=1)
    return lambda X: F.normalize(X, dim=1) @ M.T


def fit_T(logits, y):
    best, bt = 1e9, 1.0
    for T in np.exp(np.linspace(np.log(0.05), np.log(20), 120)):
        l = F.cross_entropy(logits / T, y).item()
        if l < best:
            best, bt = l, T
    return bt


def stamp_pairs(y, d, rng, cross):
    """Indices (a,b) for semantic pairs (same class; different domain if cross) and random pairs (diff class)."""
    y, d = y.cpu().numpy(), d.cpu().numpy()
    n = len(y); sa, sb, ra, rb = [], [], [], []
    while len(sa) < NPAIR:
        i, j = rng.integers(0, n, 2)
        if i != j and y[i] == y[j] and (not cross or d[i] != d[j]):
            sa.append(i); sb.append(j)
    while len(ra) < NPAIR:
        i, j = rng.integers(0, n, 2)
        if y[i] != y[j]:
            ra.append(i); rb.append(j)
    return [torch.tensor(v) for v in (sa, sb, ra, rb)]


def stamp_score(P, pairs):
    sa, sb, ra, rb = pairs
    sv = ((P[sa] - P[sb]) ** 2).sum(1).mean(); av = ((P[ra] - P[rb]) ** 2).sum(1).mean()
    return float(1 - sv / (av + 1e-8))


def lin_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float((X.T @ Y).pow(2).sum() / ((X.T @ X).pow(2).sum().sqrt() * (Y.T @ Y).pow(2).sum().sqrt() + 1e-12))


def invariance_scores(va, S, C, seed=0):
    """ccka: class-matched cross-domain linear CKA (rows = random same-class image pairs from two source domains,
    so it does not depend on dataset file order like the index-matched 'cka' baseline); mean over source pairs.
    dom_inv: 1 - normalised accuracy of a linear domain classifier on penultimate features (held-out half),
    an H-divergence proxy (Ben-David et al. 2010); 1 = domains indistinguishable."""
    g = torch.Generator().manual_seed(seed)
    out, ck = {}, []
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            (_, fa, ya), (_, fb, yb) = va[S[i]], va[S[j]]
            A, B = [], []
            for c in range(C):
                ia, ib = (ya == c).nonzero().flatten(), (yb == c).nonzero().flatten()
                n = min(len(ia), len(ib))
                if n:
                    A.append(fa[ia[torch.randperm(len(ia), generator=g)[:n]]])
                    B.append(fb[ib[torch.randperm(len(ib), generator=g)[:n]]])
            A, B = torch.cat(A).double(), torch.cat(B).double()
            if len(A) > 1000:
                k = torch.randperm(len(A), generator=g)[:1000]; A, B = A[k], B[k]
            ck.append(lin_cka(A, B))
    out["ccka"] = float(np.mean(ck))
    FE = torch.cat([va[d][1] for d in S]); D = torch.cat([torch.full((len(va[d][2]),), k) for k, d in enumerate(S)])
    p = torch.randperm(len(D), generator=g); h = len(p) // 2
    acc = (fit_linear(FE[p[:h]], D[p[:h]], len(S))(FE[p[h:]]).argmax(1) == D[p[h:]]).float().mean().item()
    out["dom_acc"] = acc
    out["dom_inv"] = 1 - max(0.0, acc - 1 / len(S)) / (1 - 1 / len(S))
    return out


def val_feats(model, doms, S):
    va = {}
    for d in S:
        vi = doms[d]["va"]
        lo, fe = run(model, doms[d]["X"][vi])
        va[d] = (lo.cpu(), fe.cpu(), doms[d]["y"][vi])
    return va


def load_model(res, meta):
    model = AdapterNet(res["arch"], len(meta["classes"]), dropout=0.3 if res["reg"] == "dropout" else 0.0).to(DEV)
    model.load_trainable(torch.load(os.path.join(ROOT, "ckpt", res["id"] + ".pt"), map_location=DEV))
    return model.eval()


def addon_one(res, meta, doms):
    """Only the invariance scores (for learners analysed before they were added)."""
    S = res["sources"]
    return invariance_scores(val_feats(load_model(res, meta), doms, S), S, len(meta["classes"]))


def analyze_one(res, meta, doms, probes=False):
    C = len(meta["classes"])
    model = AdapterNet(res["arch"], C, dropout=0.3 if res["reg"] == "dropout" else 0.0).to(DEV)
    model.load_trainable(torch.load(os.path.join(ROOT, "ckpt", res["id"] + ".pt"), map_location=DEV))
    model.eval()
    S = res["sources"]
    g = torch.Generator().manual_seed(0)
    tm = {}; t0 = time.time()
    tr, va = {}, {}
    for d in S:
        idx = doms[d]["tr"][torch.randperm(len(doms[d]["tr"]), generator=g)[:NTR]]
        tr[d] = (run(model, doms[d]["X"][idx])[1].cpu(), doms[d]["y"][idx])
        vi = doms[d]["va"]
        lo, fe = run(model, doms[d]["X"][vi])
        va[d] = (lo.cpu(), fe.cpu(), doms[d]["y"][vi])
    tm["feat"] = time.time() - t0; t0 = time.time()
    out = {"id": res["id"]}
    ll, ln, li = [], [], []
    for d in S:
        others = [e for e in S if e != d]
        Xo = torch.cat([tr[e][0] for e in others]); yo = torch.cat([tr[e][1] for e in others])
        _, fe, y = va[d]
        a_lin = (fit_linear(Xo, yo, C)(fe).argmax(1) == y).float().mean().item()
        a_ncm = (ncm(Xo, yo, C)(fe).argmax(1) == y).float().mean().item()
        a_ind = (fit_linear(tr[d][0], tr[d][1], C)(fe).argmax(1) == y).float().mean().item()
        out[f"loso_lin_{d}"], out[f"loso_ncm_{d}"], out[f"ind_lin_{d}"] = a_lin, a_ncm, a_ind
        ll.append(a_lin); ln.append(a_ncm); li.append(a_ind)
    out["loso_lin"] = float(np.mean(ll)); out["loso_ncm"] = float(np.mean(ln)); out["ind_lin"] = float(np.mean(li))
    out["loso_rel"] = float(np.mean([a / max(b, 1e-6) for a, b in zip(ll, li)]))
    out["loso_min"] = float(np.min(ll))
    tm["fit"] = time.time() - t0; t0 = time.time()
    # STAMP family on pooled source val
    LO = torch.cat([va[d][0] for d in S]); FE = torch.cat([va[d][1] for d in S]); Y = torch.cat([va[d][2] for d in S])
    D = torch.cat([torch.full((len(va[d][2]),), k) for k, d in enumerate(S)])
    T = fit_T(LO, Y); P = F.softmax(LO / T, 1); out["T"] = T
    rng = np.random.default_rng(0)
    pr = stamp_pairs(Y, D, rng, cross=False); px = stamp_pairs(Y, D, rng, cross=True)
    out["stamp"] = stamp_score(P, pr); out["xstamp"] = stamp_score(P, px)
    out["xfeat"] = stamp_score(F.normalize(FE, dim=1), px)
    out["stamp_t1"] = stamp_score(F.softmax(LO, 1), pr)
    out.update(invariance_scores(va, S, C))
    tm["stamp"] = time.time() - t0; t0 = time.time()
    # cross-source FDA probes
    for beta in BETAS:
        accs = []
        for k, d in enumerate(S):
            vi = doms[d]["va"]; X = doms[d]["X"][vi]
            pool = torch.cat([doms[e]["X"][doms[e]["va"]] for e in S if e != d])
            pidx = torch.randint(0, len(pool), (len(X),), generator=g)
            lo, _ = run(model, fda(X, pool[pidx], beta))
            a = (lo.argmax(1).cpu() == va[d][2]).float().mean().item()
            out[f"fda_b{int(beta * 100):02d}_{d}"] = a; accs.append(a)
        out[f"fda_b{int(beta * 100):02d}"] = float(np.mean(accs))
    tm["fda"] = time.time() - t0
    if probes:  # style-probe accuracy (analyze3's non-circuit control) for datasets without metrics3
        from analyze3 import probe, PROBES
        pa = []
        for p_ in PROBES:
            for d in S:
                lo, _ = run(model, probe(doms[d]["X"][doms[d]["va"]], p_))
                pa.append((lo.argmax(1).cpu() == va[d][2]).float().mean().item())
        out["probe_acc"] = float(np.mean(pa))
    out.update({f"t_{k}": v for k, v in tm.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pacs")
    ap.add_argument("--filter", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--probes", action="store_true")
    ap.add_argument("--chunk", type=int, default=24, help="parent mode: run children of this many learners each")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--addon", action="store_true", help="add invariance scores to existing outputs lacking them")
    args = ap.parse_args()
    od = os.path.join(ROOT, "results", "metrics4"); os.makedirs(od, exist_ok=True)
    files = sorted(glob.glob(os.path.join(ROOT, "results", "train", f"{args.dataset}__*.json")))
    files = [f for f in files if args.filter in f][args.shard::args.nshards]
    if not args.child and args.chunk > 0 and not args.limit:
        # Resilience: a killed child only loses its current learner; the parent restarts from the remaining ones.
        import subprocess, sys
        def need(f):
            op = os.path.join(od, os.path.basename(f))
            return not os.path.exists(op) or (args.addon and "ccka" not in json.load(open(op)))
        todo = lambda: sum(need(f) for f in files)
        stall = 0
        while todo() and stall < 3:
            before = todo()
            subprocess.run([sys.executable, os.path.abspath(__file__)] + sys.argv[1:] +
                           ["--child", "--limit", str(args.chunk)])
            stall = stall + 1 if todo() >= before else 0
        print(f"parent done: {todo()} learners without output", flush=True)
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    meta, doms = load_dataset(args.dataset)
    n = 0
    for f in files:
        res = json.load(open(f))
        op = os.path.join(od, res["id"] + ".json")
        if os.path.exists(op):
            o = json.load(open(op))
            if args.addon and "ccka" not in o:
                try:
                    o.update(addon_one(res, meta, doms)); json.dump(o, open(op, "w"), indent=1)
                    print(f"{res['id']}: addon ccka={o['ccka']:.3f} dom_inv={o['dom_inv']:.3f}", flush=True)
                except Exception as e:
                    import traceback; traceback.print_exc(); print("FAILED addon", f, e, flush=True)
                n += 1
                if args.limit and n >= args.limit:
                    break
            continue
        t0 = time.time()
        try:
            o = analyze_one(res, meta, doms, args.probes)
            o["time"] = time.time() - t0
            json.dump(o, open(op, "w"), indent=1)
            print(f"{res['id']}: " + " ".join(f"{k}={v:.0f}" for k, v in o.items() if k.startswith("t_")) + f" ood={res['ood_acc']:.3f} id={res['id_val_acc']:.3f} loso={o['loso_lin']:.3f} "
                  f"ncm={o['loso_ncm']:.3f} xstamp={o['xstamp']:.3f} fda15={o['fda_b15']:.3f} t={o['time']:.0f}s",
                  flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAILED", f, e, flush=True)
        n += 1
        if args.limit and n >= args.limit:
            break


if __name__ == "__main__":
    main()
