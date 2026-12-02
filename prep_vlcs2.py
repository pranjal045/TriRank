"""FRESH VLCS set (Phase 11 confirmatory test, unrelated domain family #1). STREAMED from the Hugging Face mirror of the
DomainBed construction (PTeterwak/DomainBed_OOP, all/VLCS.tar.gz, 3.8 GB; never written to disk).

Rule (fixed in prereg/phase11.md before any image is decoded or any model trained; uses member names / counts only):
  - Domains: Caltech101, LabelMe, SUN09, VOC2007 (read from the member path .../<domain>/.../<class>/<file>).
  - Classes: bird, car, chair, dog, person (the five VLCS classes; folder names matched case-insensitively).
  - Each domain is subsampled uniformly to <= 6000 images (RandomState(0), domain order); VLCS domains are smaller, so in
    practice every image is used.
  - Images resized to 256x256, fixed 80/20 ID split (RandomState(0)) as for every other dataset.
Registered confirmatory targets: all four domains.

Pass 1 streams member NAMES only (no decoding). Pass 2 decodes only the selected images.
Usage: python prep_vlcs2.py <out_dir>
"""
import collections, io, json, os, sys, time, tarfile
import numpy as np
from PIL import Image
from huggingface_hub import HfFileSystem

RES = 256; CAP = 6000
URL = "datasets/PTeterwak/DomainBed_OOP/all/VLCS.tar.gz"
BLOCK = 64 * 2 ** 20
DOMAINS = ["Caltech101", "LabelMe", "SUN09", "VOC2007"]
CLASSES = ["bird", "car", "chair", "dog", "person"]
EXT = (".jpg", ".jpeg", ".png", ".bmp")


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
    if not name.lower().endswith(EXT) or "/._" in name or "__MACOSX" in name:
        return None
    parts = name.split("/")
    d = [p for p in parts[:-1] if p in DOMAINS]
    c = [p.lower() for p in parts[:-1] if p.lower() in CLASSES]
    return (d[-1], c[-1]) if d and c else None


def main(out):
    os.makedirs(out, exist_ok=True); t0 = time.time()
    files = collections.defaultdict(list); n = 0
    for m, _ in stream("pass1"):
        n += 1
        if m.isfile():
            dc = parse(m.name)
            if dc:
                files[dc].append(m.name)
    print(f"pass1 done: {n} members ({time.time()-t0:.0f}s)", flush=True)
    for d in DOMAINS:
        print(d, {c: len(files[(d, c)]) for c in CLASSES}, flush=True)
    if any(sum(len(files[(d, c)]) for c in CLASSES) == 0 for d in DOMAINS):
        raise SystemExit("a domain has no images: archive layout not as expected")
    rng = np.random.RandomState(0); want = {}
    for k, d in enumerate(DOMAINS):
        pool = sorted((f, CLASSES.index(c)) for c in CLASSES for f in files[(d, c)])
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
    meta = {"domains": DOMAINS, "classes": CLASSES}; rs = np.random.RandomState(0)
    for k, d in enumerate(DOMAINS):
        x = np.stack(X[k]); y = np.array(Y[k], dtype=np.int64)
        perm = rs.permutation(len(y)); nval = int(round(0.2 * len(y)))
        np.save(os.path.join(out, f"{d}_X.npy"), x)
        np.savez(os.path.join(out, f"{d}_meta.npz"), y=y, tr=np.sort(perm[nval:]), va=np.sort(perm[:nval]))
        meta[f"n_{d}"] = int(len(y))
        print(d, x.shape, "per class", np.bincount(y, minlength=len(CLASSES)).tolist(), flush=True)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
