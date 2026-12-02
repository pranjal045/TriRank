"""FRESH NICO++ set (Phase 11 confirmatory test, unrelated domain family #2). Read with HTTP range requests from the
Hugging Face mirror of the 6-domain, 20-class NICO++ DG subset (2018LZY/NICOplusplus, NICOpp.zip, 1.4 GB; never written
to disk).

Rule (fixed in prereg/phase11.md before any image is decoded or any model trained; uses member names / counts only):
  - Candidate domains: autumn, dim, grass, outdoor, rock, water; classes: the 20 classes of the subset. Domain and class are
    read from the member path (any path segment equal to a domain / class name, case-insensitive).
  - Domains used: the FOUR candidate domains with the largest min-over-classes image count (ties: name ascending), listed
    in name order. All four are registered targets.
  - Each domain is subsampled uniformly to <= 4000 images (RandomState(0), domain order).
  - Images resized to 256x256, fixed 80/20 ID split (RandomState(0)) as for every other dataset.

Usage: python prep_nico.py <out_dir>
"""
import collections, io, json, os, sys, time, zipfile
import numpy as np
from PIL import Image
from huggingface_hub import HfFileSystem

RES = 256; CAP = 4000; NDOM = 4
URL = "datasets/2018LZY/NICOplusplus/NICOpp.zip"
CAND = ["autumn", "dim", "grass", "outdoor", "rock", "water"]
CLASSES = sorted(["kangaroo", "dolphin", "sailboat", "pumpkin", "gun", "sheep", "tent", "mailbox", "cactus", "car",
                  "spider", "tortoise", "fox", "lion", "elephant", "racket", "umbrella", "crab", "giraffe", "chair"])
EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse(name):
    if not name.lower().endswith(EXT) or "/._" in name or "__MACOSX" in name:
        return None
    parts = [p.lower() for p in name.split("/")[:-1]]
    d = [p for p in parts if p in CAND]; c = [p for p in parts if p in CLASSES]
    return (d[-1], c[-1]) if d and c else None


def main(out):
    os.makedirs(out, exist_ok=True); t0 = time.time()
    fs = HfFileSystem()
    with fs.open(URL, "rb", block_size=8 * 2 ** 20) as f, zipfile.ZipFile(f) as zf:
        files = collections.defaultdict(list)
        for zi in zf.infolist():
            if not zi.is_dir():
                dc = parse(zi.filename)
                if dc:
                    files[dc].append(zi.filename)
        print(f"names read: {sum(len(v) for v in files.values())} images ({time.time()-t0:.0f}s)", flush=True)
        for d in CAND:
            print(d, "min per class", min(len(files[(d, c)]) for c in CLASSES), "total", sum(len(files[(d, c)]) for c in CLASSES), flush=True)
        DOMAINS = sorted(sorted(CAND, key=lambda d: (-min(len(files[(d, c)]) for c in CLASSES), d))[:NDOM])
        print("domains used", DOMAINS, flush=True)
        if any(min(len(files[(d, c)]) for c in CLASSES) == 0 for d in DOMAINS):
            raise SystemExit("a selected domain lacks a class: archive layout not as expected")
        rng = np.random.RandomState(0); want = []
        for k, d in enumerate(DOMAINS):
            pool = sorted((fn, CLASSES.index(c)) for c in CLASSES for fn in files[(d, c)])
            sel = rng.choice(len(pool), min(CAP, len(pool)), replace=False)
            want += [(pool[i][0], k, pool[i][1]) for i in sorted(sel)]
            print(d, "available", len(pool), "sampled", len(sel), flush=True)
        X = {k: [] for k in range(NDOM)}; Y = {k: [] for k in range(NDOM)}
        for j, (fn, k, y) in enumerate(sorted(want, key=lambda w: zf.getinfo(w[0]).header_offset)):
            for att in range(5):
                try:
                    im = Image.open(io.BytesIO(zf.read(fn))).convert("RGB").resize((RES, RES), Image.BICUBIC); break
                except Exception as e:
                    print("retry", fn, e, flush=True); time.sleep(10); im = None
            if im is None:
                print("skip", fn, flush=True); continue
            X[k].append(np.asarray(im, dtype=np.uint8)); Y[k].append(y)
            if j % 2000 == 0:
                print(f"decoded {j}/{len(want)} ({time.time()-t0:.0f}s)", flush=True)
    meta = {"domains": DOMAINS, "classes": CLASSES}; rs = np.random.RandomState(0)
    for k, d in enumerate(DOMAINS):
        x = np.stack(X[k]); y = np.array(Y[k], dtype=np.int64)
        perm = rs.permutation(len(y)); nval = int(round(0.2 * len(y)))
        np.save(os.path.join(out, f"{d}_X.npy"), x)
        np.savez(os.path.join(out, f"{d}_meta.npz"), y=y, tr=np.sort(perm[nval:]), va=np.sort(perm[:nval]))
        meta[f"n_{d}"] = int(len(y))
        print(d, x.shape, "per class min/max", np.bincount(y, minlength=len(CLASSES)).min(), np.bincount(y, minlength=len(CLASSES)).max(), flush=True)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
