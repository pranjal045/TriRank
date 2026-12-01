"""VLCS (DomainBed construction) -> memory-mappable arrays for the ACE pipeline.

Domains Caltech101 / LabelMe / SUN09 / VOC2007; classes bird, car, chair, dog, person. Every image under
<raw>/**/<domain>/**/<class>/** is used. Resized to 256x256; same fixed 80/20 ID split as the other datasets
(RandomState(0), DOMAINS order).

Usage: python prep_vlcs.py <raw_dir> <out_dir>
"""
import os, sys, json
import numpy as np
from PIL import Image

RES = 256
DOMAINS = ["Caltech101", "LabelMe", "SUN09", "VOC2007"]
CATS = ["bird", "car", "chair", "dog", "person"]
EXT = (".jpg", ".jpeg", ".png", ".bmp")


def main(raw, out):
    os.makedirs(out, exist_ok=True)
    files = [[] for _ in DOMAINS]
    for root, _, fs in os.walk(raw):
        parts = root.split(os.sep)
        d = [p for p in parts if p in DOMAINS]; c = [p for p in parts if p.lower() in CATS]
        if not d or not c:
            continue
        for f in sorted(fs):
            if f.lower().endswith(EXT):
                files[DOMAINS.index(d[-1])].append((os.path.join(root, f), CATS.index(c[-1].lower())))
    meta = {"domains": DOMAINS, "classes": CATS}
    rng = np.random.RandomState(0)
    for k, d in enumerate(DOMAINS):
        L = sorted(files[k]); X, Y = [], []
        for p, c in L:
            try:
                X.append(np.asarray(Image.open(p).convert("RGB").resize((RES, RES), Image.BICUBIC), dtype=np.uint8)); Y.append(c)
            except Exception as e:
                print("skip", p, e, flush=True)
        x = np.stack(X); y = np.array(Y, dtype=np.int64)
        perm = rng.permutation(len(y)); nval = int(round(0.2 * len(y)))
        np.save(os.path.join(out, f"{d}_X.npy"), x)
        np.savez(os.path.join(out, f"{d}_meta.npz"), y=y, tr=np.sort(perm[nval:]), va=np.sort(perm[:nval]))
        meta[f"n_{d}"] = int(len(y))
        print(d, x.shape, "per class:", np.bincount(y, minlength=len(CATS)).tolist(), flush=True)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
