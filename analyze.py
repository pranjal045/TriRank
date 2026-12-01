"""Compute every OOD-predictor score for each trained learner, using ONLY held-out
source-domain (ID validation) data, except the clearly-marked target-unlabeled references.

Scores
------
Baselines (source only): id_val_acc, CKA, SVCCA, RSA, MMD, grad-norm, Fisher.
References (need unlabeled target): ATC, DoC.
ACE-CAS (faithful re-implementation of arXiv 2609.31996): zero-ablation node importance of
    adapter neurons, top-K per site, causal inter-site edges, graph kernels, CAS/CAS-H.
Proposed (dense attribution circuits):
    soft-CAS: CAS with cosine kernel on dense attribution-patching circuits.
    CTA: Circuit Transfer Accuracy -- accuracy on domain j when the network may only use the
         circuit discovered on domain i (all other residual channels mean-ablated).

python analyze.py --dataset pacs [--filter substr]
"""
import argparse, glob, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from models import AdapterNet
from common import load_dataset, to_input, predict

ROOT = os.path.expanduser("~/ace")
DEV = "cuda"
RHOS = [0.01, 0.02, 0.05, 0.1, 0.2]


# ----------------------------------------------------------------------------------
# data helpers
# ----------------------------------------------------------------------------------
def val_set(doms, d, per_class=None, seed=0):
    va = doms[d]["va"]
    y = doms[d]["y"][va]
    if per_class is None:
        return doms[d]["X"][va], y
    g = torch.Generator().manual_seed(seed)
    keep = []
    for c in y.unique():
        idx = (y == c).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=g)[:per_class]]
        keep.append(idx)
    keep = torch.cat(keep).sort().values
    return doms[d]["X"][va][keep], y[keep]


@torch.no_grad()
def site_cache(model, X, bs=128):
    """inputs to every adapter site, adapter hidden, and post-adapter residual (fp32, on GPU)."""
    ins = {s: [] for s in range(3)}
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            c = model.site_input_cache(to_input(X[i:i + bs], DEV))
        for s in range(3):
            ins[s].append(c[s].float())
    return {s: torch.cat(v) for s, v in ins.items()}


def adapter_parts(model, s, z_in):
    """return hidden (B,...,H) channel-last and post-adapter residual in native layout."""
    ad = model.adapters[str(model.adapter_after[s])]
    x = z_in.permute(0, 2, 3, 1) if model.channel_dim == 1 else z_in
    h = F.relu(ad.down(x))
    post = x + ad.up(h)
    if model.channel_dim == 1:
        post = post.permute(0, 3, 1, 2)
    return h, post


# ----------------------------------------------------------------------------------
# baselines
# ----------------------------------------------------------------------------------
def lin_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    hsic = (X.T @ Y).pow(2).sum()
    return (hsic / ((X.T @ X).pow(2).sum().sqrt() * (Y.T @ Y).pow(2).sum().sqrt() + 1e-12)).item()


def svcca(X, Y, thr=0.99):
    def red(M):
        M = M - M.mean(0)
        U, S, _ = torch.linalg.svd(M, full_matrices=False)
        k = int((torch.cumsum(S, 0) / S.sum() < thr).sum().item()) + 1
        return U[:, :k] * S[:k]
    a, b = red(X), red(Y)
    k = min(a.shape[1], b.shape[1], X.shape[0] // 2)
    qa, _ = torch.linalg.qr(a[:, :k]); qb, _ = torch.linalg.qr(b[:, :k])
    return torch.linalg.svdvals(qa.T @ qb).mean().item()


def rsa(X, Y):
    def rdm(M):
        M = M - M.mean(1, keepdim=True)
        M = M / (M.norm(dim=1, keepdim=True) + 1e-8)
        D = 1 - M @ M.T
        iu = torch.triu_indices(len(M), len(M), 1)
        return D[iu[0], iu[1]].cpu().numpy()
    return float(spearmanr(rdm(X), rdm(Y))[0])


def mmd(X, Y):
    Z = torch.cat([X, Y])
    D = torch.cdist(Z, Z).pow(2)
    gamma = 1.0 / (D.median() + 1e-8)
    K = torch.exp(-gamma * D)
    n = len(X)
    return -(K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()).item()


# ----------------------------------------------------------------------------------
# ACE (faithful re-implementation)
# ----------------------------------------------------------------------------------
@torch.no_grad()
def _batched_suffix(model, z, s, amp=True, max_elems=2 ** 27):
    """suffix_post over rows of z in sub-batches bounded by activation size (avoids OOM on ViT-B)."""
    per = max(1, z[0].numel())
    bs = max(1, max_elems // per // 8)
    outs = []
    for i in range(0, len(z), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            lo, _ = model.suffix_post(z[i:i + bs], s)
        outs.append(lo.float())
    return torch.cat(outs)


def ace_circuits(model, cache, y, C, K=30, eps=1e-4, chunk=16):
    """Returns per-class graphs: dict(nodes={(s,u):Delta}, edges={((s,u),(s2,u2)):w}).
    Node importance Delta_k(u) = E_{x in class k}[ logit_k(x) - logit_k(x | do(u=0)) ]
    computed for ALL classes in one pass (each class uses its own samples)."""
    n = len(y)
    onehot = F.one_hot(y, C).float().to(DEV)  # (n,C)
    cnt = onehot.sum(0).clamp(min=1)
    hid, post = {}, {}
    for s in range(3):
        hid[s], post[s] = adapter_parts(model, s, cache[s])
    clean_logits = _batched_suffix(model, post[2], 2, amp=False)
    clean = (clean_logits * onehot).sum(0) / cnt  # (C,) mean class-k logit on class-k samples
    delta = {}  # s -> (H, C)
    for s in range(3):
        ad = model.adapters[str(model.adapter_after[s])]
        W = ad.up.weight  # (Cout, H)
        H = W.shape[1]
        h = hid[s]  # (n, [H,W,] H)
        out = torch.zeros(H, C, device=DEV)
        # sample batch so that (chunk x nb) ablated copies stay within a fixed activation budget
        per = post[s][0].numel()
        nb = max(1, min(n, (2 ** 26) // (per * chunk)))
        for j0 in range(0, H, chunk):
            js = list(range(j0, min(H, j0 + chunk)))
            m = len(js)
            abl = torch.zeros(m, C, device=DEV)
            for b0 in range(0, n, nb):
                sl = slice(b0, b0 + nb)
                # ablated residual: post - h_j * W[:, j]
                if model.channel_dim == 1:
                    hj = h[sl][..., js].permute(3, 0, 1, 2)  # (m,nb,Hs,Ws)
                    corr = hj.unsqueeze(2) * W[:, js].T.view(m, 1, -1, 1, 1)  # (m,nb,C,Hs,Ws)
                else:
                    hj = h[sl][..., js].permute(2, 0, 1)  # (m,nb,T)
                    corr = hj.unsqueeze(-1) * W[:, js].T.view(m, 1, 1, -1)
                z = (post[s][sl].unsqueeze(0) - corr).flatten(0, 1)
                del corr
                k = z.shape[0] // m
                lo = _batched_suffix(model, z, s).view(m, k, C)
                del z
                abl += (lo * onehot[sl].unsqueeze(0)).sum(1)
            out[j0:j0 + m] = clean.unsqueeze(0) - abl / cnt
        delta[s] = out
    graphs = []
    for k in range(C):
        idx_k = (y == k).nonzero().flatten().to(DEV)
        nodes, top = {}, {}
        for s in range(3):
            imp = delta[s][:, k]
            t = imp.abs().topk(min(K, len(imp))).indices
            top[s] = t.tolist()
            for u in top[s]:
                nodes[(s, u)] = imp[u].item()
        edges = {}
        if len(idx_k) > 0:
            for s in range(2):
                ad2 = model.adapters[str(model.adapter_after[s + 1])]
                # clean hidden at s+1 (mean over class-k samples & positions)
                h2 = hid[s + 1][idx_k]
                base = h2.reshape(len(idx_k), -1, h2.shape[-1]).mean((0, 1))[top[s + 1]]
                W = model.adapters[str(model.adapter_after[s])].up.weight
                for u1 in top[s]:
                    if model.channel_dim == 1:
                        corr = hid[s][idx_k][..., u1].unsqueeze(1) * W[:, u1].view(1, -1, 1, 1)
                    else:
                        corr = hid[s][idx_k][..., u1].unsqueeze(-1) * W[:, u1].view(1, 1, -1)
                    z = post[s][idx_k] - corr
                    # propagate to input of site s+1
                    for i in range(model.adapter_after[s] + 1, model.adapter_after[s + 1] + 1):
                        z = model._stage(i, z)
                    x = z.permute(0, 2, 3, 1) if model.channel_dim == 1 else z
                    hp = F.relu(ad2.down(x))
                    pm = hp.reshape(len(idx_k), -1, hp.shape[-1]).mean((0, 1))[top[s + 1]]
                    w = (base - pm)
                    for u2, wv in zip(top[s + 1], w.tolist()):
                        if abs(wv) > eps:
                            edges[((s, u1), (s + 1, u2))] = wv
        graphs.append({"nodes": nodes, "edges": edges})
    return graphs, {s: delta[s].cpu() for s in delta}


def _norm_graph(g):
    nv = max([abs(v) for v in g["nodes"].values()] + [1e-12])
    ev = max([abs(v) for v in g["edges"].values()] + [1e-12])
    return {k: v / nv for k, v in g["nodes"].items()}, {k: v / ev for k, v in g["edges"].items()}


def k_jaccard(g1, g2):
    a, b = set(g1["nodes"]), set(g2["nodes"])
    return len(a & b) / max(len(a | b), 1)


def k_weighted(g1, g2):
    """0.5 * cosine(node importances) + 0.5 * cosine(edge weights) over shared identities."""
    n1, e1 = _norm_graph(g1); n2, e2 = _norm_graph(g2)
    def cos(d1, d2):
        keys = set(d1) | set(d2)
        if not keys:
            return 0.0
        v1 = np.array([d1.get(k, 0.0) for k in keys]); v2 = np.array([d2.get(k, 0.0) for k in keys])
        return float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12))
    return 0.5 * cos(n1, n2) + 0.5 * cos(e1, e2)


def _rw_raw(g1, g2, lam=0.1, P=5):
    n1, e1 = _norm_graph(g1); n2, e2 = _norm_graph(g2)
    common = sorted(set(n1) & set(n2))
    if not common:
        return 0.0
    ix = {v: i for i, v in enumerate(common)}
    q = np.array([n1[v] * n2[v] for v in common])
    A = np.zeros((len(common), len(common)))
    for (u, v), w in e1.items():
        if (u, v) in e2 and u in ix and v in ix:
            A[ix[u], ix[v]] = w * e2[(u, v)]
    A = np.abs(A); v = np.abs(q)
    tot, cur = float(v @ v), v
    for p in range(1, P + 1):
        cur = A @ cur
        tot += (lam ** p) * float(v @ cur)
    return float(tot)


def k_rw(g1, g2):
    d = np.sqrt(_rw_raw(g1, g1) * _rw_raw(g2, g2))
    return _rw_raw(g1, g2) / d if d > 0 else 0.0


def cas(S):
    c = S.shape[0]
    return float(np.trace(S) / c - (S.sum() - np.trace(S)) / (c * (c - 1)))


def cas_h(S, alpha=10.0):
    L = alpha * S
    L = L - L.max(1, keepdims=True)
    P = np.exp(L); P /= P.sum(1, keepdims=True)
    H = -(P * np.log(P + 1e-12)).sum(1)
    return float(H.mean() / np.log(S.shape[0]))


# ----------------------------------------------------------------------------------
# Proposed: dense attribution-patching circuits + circuit transfer
# ----------------------------------------------------------------------------------
def site_means(model, cache):
    """per-domain mean of post-adapter residual per channel & position (mean-ablation baseline)."""
    with torch.no_grad():
        return {s: adapter_parts(model, s, cache[s])[1].mean(0, keepdim=True) for s in range(3)}


def attributions(model, cache, y, mu, bs=None):
    """AtP (Nanda 2023; Syed et al. 2023): per-sample, per-channel linear estimate of the effect
    of mean-ablating a residual channel on the logit margin  m = z_y - logsumexp_{k!=y} z_k.
    Returns per-site tensors (n, C_s)."""
    # per-sample quantities (eval mode, per-sample margins) -> batch size does not change results;
    # ACE_ATTR_BS lets memory-constrained runs use smaller batches (default 128 as in all earlier runs)
    bs = bs or int(os.environ.get("ACE_ATTR_BS", 128))
    out = {s: [] for s in range(3)}
    n = len(y)
    for i in range(0, n, bs):
        sl = slice(i, i + bs)
        yy = y[sl].to(DEV)
        # recompute post activations with grad tracking through downstream sites
        z_in0 = cache[0][sl]
        _, p0 = adapter_parts(model, 0, z_in0)
        p0 = p0.detach().requires_grad_(True)
        acts = {}

        def mk(s):
            def f(z):
                if s == 0:
                    return z
                z.retain_grad(); acts[s] = z
                return z
            return f
        lo, _ = model.suffix_post(p0, 0, hooks={1: mk(1), 2: mk(2)})
        lo = lo.float()
        other = lo.clone(); other[torch.arange(len(yy)), yy] = -1e9
        margin = lo[torch.arange(len(yy)), yy] - torch.logsumexp(other, 1)
        margin.sum().backward()
        for s, z in [(0, p0), (1, acts[1]), (2, acts[2])]:
            a = ((z - mu[s]) * z.grad)
            a = a.sum((2, 3)) if model.channel_dim == 1 else a.sum(1)
            out[s].append(a.detach())
        model.zero_grad(set_to_none=True)
    return {s: torch.cat(v) for s, v in out.items()}


def class_circuits(attr, y, C):
    """A[c] per site: mean attribution over class-c samples -> (C, C_s)."""
    oh = F.one_hot(y, C).float().to(DEV)
    cnt = oh.sum(0).clamp(min=1).unsqueeze(1)
    return {s: (oh.T @ attr[s]) / cnt for s in attr}


def soft_S(A1, A2):
    """S_ij = mean over sites of cosine(A1[i], A2[j])."""
    S = 0
    for s in A1:
        a = F.normalize(A1[s], dim=1); b = F.normalize(A2[s], dim=1)
        S = S + a @ b.T
    return (S / len(A1)).cpu().numpy()


@torch.no_grad()
def masked_acc(model, cache_j, y_j, masks, mu_j, bs=256):
    """accuracy on domain j when non-circuit channels are mean-ablated at all 3 sites."""
    correct = 0
    hooks = {}
    for s in range(3):
        m = masks[s].float()
        shape = (1, -1, 1, 1) if model.channel_dim == 1 else (1, 1, -1)
        m = m.view(shape)
        hooks[s] = (lambda mm, mu: (lambda z: z * mm + mu * (1 - mm)))(m, mu_j[s])
    for i in range(0, len(y_j), bs):
        z_in = cache_j[0][i:i + bs]
        _, p0 = adapter_parts(model, 0, z_in)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, _ = model.suffix_post(p0, 0, hooks=hooks)
        correct += (lo.argmax(1).cpu() == y_j[i:i + bs]).sum().item()
    return correct / len(y_j)


def circuit_masks(A, rho, mode="union"):
    """top-rho fraction of channels per site by |class circuit attribution|, union over classes."""
    masks = {}
    for s, M in A.items():  # (C, C_s)
        k = max(1, int(round(rho * M.shape[1])))
        top = M.abs().topk(k, dim=1).indices
        m = torch.zeros(M.shape[1], dtype=torch.bool, device=M.device)
        m[top.flatten()] = True
        masks[s] = m
    return masks


def global_masks(A, rho):
    """class-agnostic: top-rho by mean |attribution| over classes."""
    masks = {}
    for s, M in A.items():
        k = max(1, int(round(rho * M.shape[1])))
        m = torch.zeros(M.shape[1], dtype=torch.bool, device=M.device)
        m[M.abs().mean(0).topk(k).indices] = True
        masks[s] = m
    return masks


# ----------------------------------------------------------------------------------
def analyze_one(res, meta, doms, args):
    t0 = time.time()
    C = len(meta["classes"])
    model = AdapterNet(res["arch"], C, dropout=0.3 if res["reg"] == "dropout" else 0.0).to(DEV)
    model.load_trainable(torch.load(os.path.join(ROOT, "ckpt", res["id"] + ".pt"), map_location=DEV))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    sources = res["sources"]
    out = {k: res[k] for k in ["id", "dataset", "target", "arch", "obj", "reg", "seed", "ood_acc",
                               "id_val_acc", "id_train_acc"]}
    # ---------------- caches on full source val sets
    cache, ys, feats, mus = {}, {}, {}, {}
    for d in sources:
        X, y = val_set(doms, d)
        ys[d] = y
        cache[d] = site_cache(model, X)
        with torch.no_grad():
            _, post2 = adapter_parts(model, 2, cache[d][2])
            _, f = model.suffix_post(post2, 2)
        feats[d] = f.float()
        mus[d] = site_means(model, cache[d])
    # ---------------- representation baselines (pairwise, sample-matched)
    pairs = [(sources[i], sources[j]) for i in range(3) for j in range(i + 1, 3)]
    for name, fn in [("cka", lin_cka), ("svcca", svcca), ("rsa", rsa), ("mmd", mmd)]:
        vals = []
        for a, b in pairs:
            n = min(len(feats[a]), len(feats[b]), 600)
            vals.append(fn(feats[a][:n].double(), feats[b][:n].double()) if name != "rsa"
                        else fn(feats[a][:n], feats[b][:n]))
        out[name] = float(np.mean(vals))
    # ---------------- gradient norm & Fisher (trainable params, pooled source val)
    params = model.trainable_parameters()
    for p in params:
        p.requires_grad_(True)
    gn, fi, nb, ns = 0.0, 0.0, 0, 0
    for d in sources:
        for i in range(0, len(ys[d]), 64):
            z_in = cache[d][0][i:i + 64]
            yy = ys[d][i:i + 64].to(DEV)
            _, p0 = adapter_parts(model, 0, z_in)
            lo, _ = model.suffix_post(p0, 0)
            loss = F.cross_entropy(lo.float(), yy)
            model.zero_grad(set_to_none=True)
            loss.backward()
            sq = sum((p.grad ** 2).sum().item() for p in params if p.grad is not None)
            gn += sq ** 0.5; fi += sq * len(yy); nb += 1; ns += len(yy)
    out["grad_norm"] = -gn / nb
    out["fisher"] = -fi / ns
    model.zero_grad(set_to_none=True)
    for p in params:
        p.requires_grad_(False)
    # ---------------- unlabeled-target references: ATC & DoC
    probs_src = torch.cat([F.softmax(predict(model, val_set(doms, d)[0], DEV), 1) for d in sources])
    y_src = torch.cat([ys[d] for d in sources])
    probs_tgt = F.softmax(predict(model, doms[res["target"]]["X"], DEV), 1)
    neg_ent = lambda p: (p * torch.log(p + 1e-12)).sum(1)
    s_src = neg_ent(probs_src).cpu(); acc_src = (probs_src.argmax(1).cpu() == y_src).float().mean().item()
    thr = torch.quantile(s_src, 1 - acc_src)
    out["atc_ref"] = (neg_ent(probs_tgt).cpu() > thr).float().mean().item()
    out["doc_ref"] = acc_src - (probs_src.max(1).values.mean() - probs_tgt.max(1).values.mean()).item()
    del probs_tgt
    # ---------------- ACE circuits + CAS
    t1 = time.time()
    ace_g = {}
    if not args.skip_ace:
        for d in sources:
            Xs, yd = val_set(doms, d, per_class=args.ace_per_class)
            cs = site_cache(model, Xs)
            ace_g[d], _ = ace_circuits(model, cs, yd.to(DEV), C, K=args.K, eps=1e-4)
        for kname, kfn in [("jac", k_jaccard), ("wt", k_weighted), ("rw", k_rw)]:
            cv, chv, diag = [], [], []
            for a, b in pairs:
                S = np.array([[kfn(ace_g[a][i], ace_g[b][j]) for j in range(C)] for i in range(C)])
                cv.append(cas(S)); chv.append(cas_h(S)); diag.append(np.trace(S) / C)
            out[f"ace_cas_{kname}"] = float(np.mean(cv))
            out[f"ace_1mcash_{kname}"] = 1 - float(np.mean(chv))
            out[f"ace_diag_{kname}"] = float(np.mean(diag))
        out["ace_n_edges"] = float(np.mean([len(g["edges"]) for d in sources for g in ace_g[d]]))
    t2 = time.time()
    # ---------------- Proposed: dense AtP circuits
    A = {}
    for d in sources:
        attr = attributions(model, cache[d], ys[d], mus[d])
        A[d] = class_circuits(attr, ys[d], C)
    cv, chv, diag = [], [], []
    for a, b in pairs:
        S = soft_S(A[a], A[b])
        cv.append(cas(S)); chv.append(cas_h(S)); diag.append(np.trace(S) / C)
    out["soft_cas"] = float(np.mean(cv)); out["soft_1mcash"] = 1 - float(np.mean(chv))
    out["soft_diag"] = float(np.mean(diag))
    # circuit transfer accuracy matrix  T[rho][i][j]
    T = {}
    for mode, mfn in [("u", circuit_masks), ("g", global_masks)]:
        for rho in RHOS:
            M = {d: mfn(A[d], rho) for d in sources}
            T[f"{mode}{rho}"] = {i: {j: masked_acc(model, cache[j], ys[j], M[i], mus[j]) for j in sources}
                                for i in sources}
    out["transfer"] = T
    for mode in ["u", "g"]:
        cross, self_, ratio = [], [], []
        for rho in RHOS:
            t = T[f"{mode}{rho}"]
            for i in sources:
                for j in sources:
                    if i != j:
                        cross.append(t[i][j]); ratio.append(t[i][j] / max(t[j][j], 1e-6))
                    else:
                        self_.append(t[i][j])
        out[f"cta_{mode}"] = float(np.mean(cross))
        out[f"cta_self_{mode}"] = float(np.mean(self_))
        out[f"cta_ratio_{mode}"] = float(np.mean(ratio))
    # worst-pair (min over ordered pairs, averaged over rho)
    for mode in ["u", "g"]:
        mins = []
        for rho in RHOS:
            t = T[f"{mode}{rho}"]
            mins.append(min(t[i][j] for i in sources for j in sources if i != j))
        out[f"cta_min_{mode}"] = float(np.mean(mins))
    out["time_base"] = t1 - t0; out["time_ace"] = t2 - t1; out["time_prop"] = time.time() - t2
    # save raw circuits for later analysis
    np.savez_compressed(os.path.join(ROOT, "results", "circ", res["id"] + ".npz"),
                        **{f"A_{d}_{s}": A[d][s].cpu().numpy() for d in sources for s in range(3)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pacs")
    ap.add_argument("--filter", default="")
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--ace_per_class", type=int, default=32)
    ap.add_argument("--skip_ace", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(os.path.join(ROOT, "results", "metrics"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results", "circ"), exist_ok=True)
    meta, doms = load_dataset(args.dataset)
    files = sorted(glob.glob(os.path.join(ROOT, "results", "train", f"{args.dataset}__*.json")))
    files = [f for f in files if args.filter in f][args.shard::args.nshards]
    for f in files:
        res = json.load(open(f))
        op = os.path.join(ROOT, "results", "metrics", res["id"] + ".json")
        if os.path.exists(op):
            continue
        try:
            o = analyze_one(res, meta, doms, args)
            json.dump(o, open(op, "w"), indent=1)
            print(f"{res['id']}: ood={o['ood_acc']:.3f} idval={o['id_val_acc']:.3f} "
                  f"aceCAS={o.get('ace_cas_wt', float('nan')):.3f} softCAS={o['soft_cas']:.3f} "
                  f"CTA={o['cta_u']:.3f} t=({o['time_base']:.0f},{o['time_ace']:.0f},{o['time_prop']:.0f})",
                  flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("FAILED", f, e, flush=True)


if __name__ == "__main__":
    main()
