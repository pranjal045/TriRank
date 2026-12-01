"""Decode a HF parquet DG dataset into per-domain uint8 arrays (N,256,256,3) + labels
and a fixed 80/20 in-distribution train/val split.

Usage: python prep_data.py pacs|officehome <raw_dir> <out_dir>
"""
import io, os, sys, glob, json
import numpy as np
import pandas as pd
from PIL import Image

RES = 256


def decode(b):
    im = Image.open(io.BytesIO(b)).convert("RGB").resize((RES, RES), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def main(name, raw, out):
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(raw, "data", "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    print(df.columns.tolist(), len(df))
    img_col = "image"
    lab_col = "label"
    dom_col = "domain"
    # label / domain may be ints with ClassLabel names in the README; keep raw values
    domains = sorted(df[dom_col].unique().tolist())
    classes = sorted(df[lab_col].unique().tolist())
    cmap = {c: i for i, c in enumerate(classes)}
    meta = {"domains": [str(d) for d in domains], "classes": [str(c) for c in classes]}
    rng = np.random.RandomState(0)
    for d in domains:
        sub = df[df[dom_col] == d]
        X = np.stack([decode(r[img_col]["bytes"]) for _, r in sub.iterrows()])
        y = np.array([cmap[v] for v in sub[lab_col]], dtype=np.int64)
        perm = rng.permutation(len(y))
        nval = int(round(0.2 * len(y)))
        val_idx, tr_idx = np.sort(perm[:nval]), np.sort(perm[nval:])
        np.savez(os.path.join(out, f"{d}.npz"), X=X, y=y, tr=tr_idx, va=val_idx)
        meta[f"n_{d}"] = int(len(y))
        print(d, X.shape, np.bincount(y))
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
