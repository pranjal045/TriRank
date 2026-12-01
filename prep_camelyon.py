"""Camelyon17-WILDS -> memory-mappable arrays for the ACE pipeline.

Source: HF parquet mirror wltjr1007/Camelyon17-WILDS (all splits pooled). Domains = the 5 hospitals (H0..H4),
binary tumour label. To match the size of the other test pools, each hospital is subsampled to at most
N_PER_CLASS patches per class with RandomState(0) (fixed before any model is trained). 96px patches are resized
to 256x256; same fixed 80/20 ID split as the other datasets.

Usage: python prep_camelyon.py <raw_dir> <out_dir>
"""
import io, os, sys, glob, json
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

RES = 256
N_PER_CLASS = 3000
DOMAINS = ["H0", "H1", "H2", "H3", "H4"]
CATS = ["normal", "tumor"]


def pick(names, cands):
    for c in cands:
        if c in names:
            return c
    raise SystemExit(f"none of {cands} in columns {names}")


def main(raw, out):
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(raw, "**", "*.parquet"), recursive=True))
    sch = pq.read_schema(files[0]); names = sch.names
    print(len(files), "files; schema:", sch, flush=True)
    imc = pick(names, ["image", "img", "pixel_values"]); lc = pick(names, ["label", "y", "tumor"])
    cc = pick(names, ["center", "hospital", "domain", "centre"])
    meta_cols = [lc, cc]
    M = []  # (file index, row, label, center)
    for fi, f in enumerate(files):
        t = pq.read_table(f, columns=meta_cols).to_pydict()
        M += [(fi, r, int(l), int(c)) for r, (l, c) in enumerate(zip(t[lc], t[cc]))]
    M = np.array(M); print("rows", len(M), "centers", np.unique(M[:, 3], return_counts=True), "labels", np.unique(M[:, 2], return_counts=True), flush=True)
    rng = np.random.RandomState(0); sel = []
    for h in range(5):
        for y in range(2):
            idx = np.where((M[:, 3] == h) & (M[:, 2] == y))[0]
            sel += sorted(rng.choice(idx, min(N_PER_CLASS, len(idx)), replace=False).tolist())
    sel = M[sorted(sel)]
    X = [[] for _ in DOMAINS]; Y = [[] for _ in DOMAINS]
    for fi in np.unique(sel[:, 0]):
        rows = sel[sel[:, 0] == fi]
        col = pq.read_table(files[fi], columns=[imc]).column(imc).to_pylist()
        for _, r, y, h in rows:
            b = col[r]; b = b["bytes"] if isinstance(b, dict) else b
            X[h].append(np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((RES, RES), Image.BICUBIC), dtype=np.uint8)); Y[h].append(y)
        print("file", fi, "done", flush=True)
    meta = {"domains": DOMAINS, "classes": CATS}
    rng = np.random.RandomState(0)
    for k, d in enumerate(DOMAINS):
        x = np.stack(X[k]); y = np.array(Y[k], dtype=np.int64)
        perm = rng.permutation(len(y)); nval = int(round(0.2 * len(y)))
        np.save(os.path.join(out, f"{d}_X.npy"), x)
        np.savez(os.path.join(out, f"{d}_meta.npz"), y=y, tr=np.sort(perm[nval:]), va=np.sort(perm[:nval]))
        meta[f"n_{d}"] = int(len(y))
        print(d, x.shape, "per class:", np.bincount(y, minlength=2).tolist(), flush=True)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
