"""mini-DomainNet (clipart, painting, real, sketch; 126 classes) from HF HongyiPeng/DomainNet_FL_by_domain.
All HF splits of a domain are pooled, then the same fixed 80/20 in-distribution train/val split as prep_data.py.

Usage: python prep_domainnet.py <raw_dir> <out_dir>
"""
import io, os, sys, glob, json
import numpy as np
import pandas as pd
from PIL import Image

RES = 256
DOMAINS = ["clipart", "painting", "real", "sketch"]


def decode(b):
    im = Image.open(io.BytesIO(b)).convert("RGB").resize((RES, RES), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def main(raw, out):
    os.makedirs(out, exist_ok=True)
    meta = {"domains": DOMAINS, "classes": [str(i) for i in range(126)]}
    rng = np.random.RandomState(0)
    for d in DOMAINS:
        df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(raw, d, "*.parquet")))],
                       ignore_index=True)
        X = np.stack([decode(r["image"]["bytes"]) for _, r in df.iterrows()])
        y = df["label"].to_numpy().astype(np.int64)
        assert y.min() >= 0 and y.max() < 126
        perm = rng.permutation(len(y))
        nval = int(round(0.2 * len(y)))
        np.savez(os.path.join(out, f"{d}.npz"), X=X, y=y, tr=np.sort(perm[nval:]), va=np.sort(perm[:nval]))
        meta[f"n_{d}"] = int(len(y))
        print(d, X.shape, "classes present:", len(np.unique(y)), "min/max per class:",
              np.bincount(y, minlength=126).min(), np.bincount(y, minlength=126).max(), flush=True)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
