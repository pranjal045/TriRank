"""FRESH DomainNet set (Phase 8 confirmatory test #2): the two DomainNet domains never used in this project
(infograph, quickdraw) as targets. STREAMED from the WILDS mirror (HF pangwei/wilds-domainnet, domainnet_v1.0.tar.gz,
18 GB; never written to disk).

Rule (fixed 30 Nov 2026 before any image was decoded or any model trained; uses file names / counts only):
  - Domains: clipart, infograph, painting, quickdraw (domain and class are read from the member path .../<domain>/<class>/<file>).
  - Classes: the 40 classes with the largest min-over-the-4-domains image count (ties: class name ascending).
  - Each domain is subsampled uniformly to <= 6000 images of those classes (RandomState(0), domain order).
  - Images resized to 256x256, fixed 80/20 ID split (RandomState(0)) as for every other dataset.
Registered confirmatory targets: infograph and quickdraw only (clipart/painting were domains of the seen DomainNet set).

Pass 1 streams member NAMES only (no decoding). Pass 2 decodes only the selected images.
Usage: python prep_domainnet2.py <out_dir>
"""
import collections, io, json, os, sys, time, tarfile
import numpy as np
from PIL import Image
from huggingface_hub import HfFileSystem

RES = 256; CAP = 6000; NCLS = 40
URL = "datasets/pangwei/wilds-domainnet/domainnet_v1.0.tar.gz"
BLOCK = 64 * 2 ** 20
DOMAINS = ["clipart", "infograph", "painting", "quickdraw"]
EXT = (".jpg", ".jpeg", ".png")


def stream(tag):
    fs = HfFileSystem()
    for att in range(1, 6):
        try:
            with fs.open(URL, "rb", block_size=BLOCK) as f, tarfile.open(fileobj=f, mode="r|gz") as tf:
                for m in tf:
                    yield m, tf
            return
        except (OSError, EOFError, tarfile.ReadError) as e:
            print(f"{tag}: stream error on attempt {att}: {e!r}; restarting", flush=True); time.sleep(30)
    raise SystemExit("stream failed 5 times")


def parse(name):
    parts = name.split("/")
    for i, p in enumerate(parts[:-2]):
        if p in DOMAINS and name.lower().endswith(EXT):
            return p, parts[i + 1]
    return None


def main(out):
    os.makedirs(out, exist_ok=True); t0 = time.time()
    files = collections.defaultdict(list); n = 0
    for m, _ in stream("pass1"):
        n += 1
        if m.isfile():
            dc = parse(m.name)
            if dc:
                files[dc].append(m.name)
        if n % 100000 == 0:
            print(f"pass1 members {n} ({time.time()-t0:.0f}s)", flush=True)
    classes = sorted({c for (_, c) in files})
    print(f"pass1 done: {n} members, {sum(len(v) for v in files.values())} images in the 4 domains, {len(classes)} classes", flush=True)
    K = sorted(classes, key=lambda c: (-min(len(files[(d, c)]) for d in DOMAINS), c))[:NCLS]; K = sorted(K)
    print("classes", K, "min count per class", [min(len(files[(d, c)]) for d in DOMAINS) for c in K], flush=True)
    rng = np.random.RandomState(0); want = {}
    for k, d in enumerate(DOMAINS):
        pool = sorted((f, K.index(c)) for c in K for f in files[(d, c)])
        sel = rng.choice(len(pool), min(CAP, len(pool)), replace=False)
        for i in sel:
            want[pool[i][0]] = (k, pool[i][1])
        print(d, "available", len(pool), "sampled", len(sel), flush=True)
    X = {k: [] for k in range(len(DOMAINS))}; Y = {k: [] for k in range(len(DOMAINS))}; got = 0
    for m, tf in stream("pass2"):
        if m.name in want:
            k, y = want[m.name]
            try:
                im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB").resize((RES, RES), Image.BICUBIC)
                X[k].append(np.asarray(im, dtype=np.uint8)); Y[k].append(y); got += 1
            except Exception as e:
                print("skip", m.name, e, flush=True)
            if got == len(want):
                break
    print(f"pass2 decoded {got}/{len(want)} ({time.time()-t0:.0f}s)", flush=True)
    meta = {"domains": DOMAINS, "classes": K}; rs = np.random.RandomState(0)
    for k, d in enumerate(DOMAINS):
        x = np.stack(X[k]); y = np.array(Y[k], dtype=np.int64)
        perm = rs.permutation(len(y)); nval = int(round(0.2 * len(y)))
        np.save(os.path.join(out, f"{d}_X.npy"), x)
        np.savez(os.path.join(out, f"{d}_meta.npz"), y=y, tr=np.sort(perm[nval:]), va=np.sort(perm[:nval]))
        meta[f"n_{d}"] = int(len(y))
        print(d, x.shape, "per class min/max", np.bincount(y, minlength=NCLS).min(), np.bincount(y, minlength=NCLS).max(), flush=True)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
