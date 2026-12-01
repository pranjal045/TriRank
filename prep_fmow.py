"""FMoW-WILDS -> arrays for the ACE pipeline, STREAMED (the 54 GB archive is never written to disk).

Source: HF mirror pangwei/wilds-fmow, fmow_v1.1.tar.gz (WILDS v1.1). The archive is read over HTTP through
HfFileSystem straight into tarfile's streaming mode ('r|gz').
Pass 1 reads rgb_metadata.csv and country_code_mapping.csv. It stops early if they come before the images.
Pass 2 decodes only the sampled PNGs.

Domains follow WILDS: region from country_code via country_code_mapping.csv.
Used domains: Africa, Americas, Asia, Europe. Oceania (smallest) and 'Other' are excluded.
Rows with split == 'seq' are dropped, as in WILDS.
The image for metadata row i is images/rgb_img_{i}.png (WILDS convention).
Classes: sorted unique 'category' over the non-seq rows (62 in WILDS v1.1).
Each region is subsampled uniformly to at most N_PER_DOM images with RandomState(0), in DOMAINS order.
Images are resized to 256x256, with the same fixed 80/20 ID split as the other datasets.
All of this is fixed before any model is trained.

Usage: python prep_fmow.py <out_dir>
"""
import csv, io, json, os, sys, tarfile, time
import numpy as np
from PIL import Image
from huggingface_hub import HfFileSystem

RES = 256
N_PER_DOM = 6000
DOMAINS = ["Africa", "Americas", "Asia", "Europe"]
URL = "datasets/pangwei/wilds-fmow/fmow_v1.1.tar.gz"
BLOCK = 64 * 2 ** 20


def stream(attempt_log):
    """Yield (member, tarfile) for every member, streamed. Restarts from the beginning on a network error."""
    fs = HfFileSystem()
    for att in range(1, 6):
        try:
            with fs.open(URL, "rb", block_size=BLOCK) as f, tarfile.open(fileobj=f, mode="r|gz") as tf:
                for m in tf:
                    yield m, tf
            return
        except (OSError, EOFError, tarfile.ReadError) as e:
            print(f"{attempt_log}: stream error on attempt {att}: {e!r}; restarting", flush=True); time.sleep(30)
    raise SystemExit("stream failed 5 times")


def main(out):
    os.makedirs(out, exist_ok=True)
    t0 = time.time(); csvs = {}; n = 0
    for m, tf in stream("pass1"):
        n += 1
        b = os.path.basename(m.name)
        if b in ("rgb_metadata.csv", "country_code_mapping.csv"):
            csvs[b] = tf.extractfile(m).read().decode()
            print("found", m.name, "at member", n, flush=True)
            if len(csvs) == 2:
                break
        if n % 50000 == 0:
            print(f"pass1 members {n} ({time.time()-t0:.0f}s)", flush=True)
    assert len(csvs) == 2, f"metadata missing: {list(csvs)}"
    reg = {r["alpha-3"]: r["region"] for r in csv.DictReader(io.StringIO(csvs["country_code_mapping.csv"]))}
    rows = list(csv.DictReader(io.StringIO(csvs["rgb_metadata.csv"])))
    keep = [(i, r) for i, r in enumerate(rows) if r["split"] != "seq"]
    cats = sorted(set(r["category"] for _, r in keep))
    print(len(rows), "metadata rows,", len(keep), "non-seq,", len(cats), "classes", flush=True)
    rng = np.random.RandomState(0); want = {}
    for k, d in enumerate(DOMAINS):
        idx = [i for i, r in keep if reg.get(r["country_code"], "Other") == d]
        sel = sorted(rng.choice(idx, min(N_PER_DOM, len(idx)), replace=False).tolist())
        print(d, "available", len(idx), "sampled", len(sel), flush=True)
        for i in sel:
            want[f"rgb_img_{i}.png"] = (k, cats.index(rows[i]["category"]))
    X = [[] for _ in DOMAINS]; Y = [[] for _ in DOMAINS]; got = 0; n = 0
    for m, tf in stream("pass2"):
        n += 1
        b = os.path.basename(m.name)
        if b in want:
            d, c = want.pop(b)
            X[d].append(np.asarray(Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB").resize((RES, RES), Image.BICUBIC), dtype=np.uint8))
            Y[d].append(c); got += 1
            if got % 2000 == 0:
                print(f"decoded {got} (member {n}, {time.time()-t0:.0f}s)", flush=True)
            if not want:
                break
    assert not want, f"{len(want)} sampled images not found in archive"
    meta = {"domains": DOMAINS, "classes": cats}
    rng = np.random.RandomState(0)
    for k, d in enumerate(DOMAINS):
        x = np.stack(X[k]); y = np.array(Y[k], dtype=np.int64)
        perm = rng.permutation(len(y)); nval = int(round(0.2 * len(y)))
        np.save(os.path.join(out, f"{d}_X.npy"), x)
        np.savez(os.path.join(out, f"{d}_meta.npz"), y=y, tr=np.sort(perm[nval:]), va=np.sort(perm[:nval]))
        meta[f"n_{d}"] = int(len(y))
        print(d, x.shape, "classes present:", int((np.bincount(y, minlength=len(cats)) > 0).sum()), flush=True)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
