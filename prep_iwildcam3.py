"""FRESH iWildCam camera set #3 (Phase 8 confirmatory test): identical rule to prep_iwildcam2.py, but ALL 8 previously used
(Phase 5 dev + Phase 6 fresh) cameras are EXCLUDED before the candidate list is formed; the list widens top-12 -> top-24 -> top-40 if no subset satisfies the rule. Domains are disjoint cameras.

iWildCam-WILDS v2.0 -> arrays for the ACE pipeline, STREAMED (the 12 GB archive is never written to disk).

Source: HF mirror pangwei/wilds-iwildcam, iwildcam_v2.0.tar.gz. Read over HTTP (HfFileSystem) into tarfile 'r|gz'.
Pass 1 reads metadata.csv and categories.csv. Pass 2 decodes only the sampled images.

Domain and class selection uses IMAGE COUNTS ONLY (no model, no accuracy). It was fixed before the metadata was seen:
  - All rows (every WILDS split). A domain is one camera location (as in TerraIncognita).
  - Candidates: the 12 locations with the most images.
  - For each 4-subset of candidates: K = classes with >= 60 images at EVERY one of the 4 locations.
  - Keep subsets with |K| >= 8. If there are none, use >= 6, then >= 5.
  - Choose the subset that maximises min over its 4 locations of min(6000, #images in K classes).
    Ties go to the larger |K|, then the lexicographically smaller location ids.
  - Each location is subsampled uniformly to <= 6000 images with labels in K (RandomState(0), in domain order).
    Classes = K sorted by label id. Images are resized to 256x256, with the fixed 80/20 ID split.

Usage: python prep_iwildcam2.py <out_dir>
"""
import csv, io, itertools, json, os, sys, time, collections
import numpy as np
from PIL import Image
import tarfile
from huggingface_hub import HfFileSystem

RES = 256
CAP = 6000
MINC = 60
URL = "datasets/pangwei/wilds-iwildcam/iwildcam_v2.0.tar.gz"
BLOCK = 64 * 2 ** 20
EXCLUDE = {"120", "2", "26", "54", "230", "255", "296", "307"}  # Phase 5 dev + Phase 6 fresh cameras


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


def pick(names, cands):
    for c in cands:
        if c in names:
            return c
    raise SystemExit(f"none of {cands} in {names}")


def main(out):
    os.makedirs(out, exist_ok=True); t0 = time.time(); csvs = {}; n = 0
    for m, tf in stream("pass1"):
        n += 1; b = os.path.basename(m.name)
        if b in ("metadata.csv", "categories.csv"):
            csvs[b] = tf.extractfile(m).read().decode(); print("found", m.name, "at member", n, flush=True)
            if len(csvs) == 2:
                break
        if n % 50000 == 0:
            print(f"pass1 members {n} ({time.time()-t0:.0f}s)", flush=True)
    assert "metadata.csv" in csvs, f"metadata missing: {list(csvs)}"
    rows = list(csv.DictReader(io.StringIO(csvs["metadata.csv"])))
    names = list(rows[0].keys()); print("metadata columns:", names, flush=True)
    LC = pick(names, ["location_remapped", "location"]); YC = pick(names, ["y", "category_id"]); FC = pick(names, ["filename", "file_name"])
    catname = {}
    if "categories.csv" in csvs:
        cr = list(csv.DictReader(io.StringIO(csvs["categories.csv"])))
        if cr and "y" in cr[0] and "name" in cr[0]:
            catname = {int(r["y"]): r["name"] for r in cr}
    cnt = collections.Counter((r[LC], int(r[YC])) for r in rows)
    tot = collections.Counter(r[LC] for r in rows if r[LC] not in EXCLUDE)
    # Phase 8 widening (fixed 30 Nov 2026 BEFORE any image of these cameras was decoded or any model trained; image counts only):
    # with all 8 used cameras excluded no 4-subset of the top-12 satisfies the rule, so the candidate list widens 12 -> 24 -> 40.
    ys = sorted(set(int(r[YC]) for r in rows)); best = None
    for ncand in (12, 24, 40):
        cand = [l for l, _ in sorted(tot.items(), key=lambda kv: (-kv[1], kv[0]))[:ncand]]
        print(len(rows), "rows,", len(tot), f"locations; top-{ncand}:", [(l, tot[l]) for l in cand], flush=True)
        for need in (8, 6, 5):
            for S in itertools.combinations(sorted(cand), 4):
                K = [y for y in ys if all(cnt[(l, y)] >= MINC for l in S)]
                if len(K) < need:
                    continue
                mn = min(min(CAP, sum(cnt[(l, y)] for y in K)) for l in S)
                key = (mn, len(K), [-int(l) if l.isdigit() else 0 for l in S])
                if best is None or key > best[0]:
                    best = (key, S, K)
            if best:
                break
        if best:
            print(f"rule satisfied with top-{ncand} candidates", flush=True); break
    assert best, "no 4-location subset satisfies the class rule"
    (mn, nk, _), S, K = best
    DOMAINS = [f"C{l}" for l in S]
    print("selected locations", S, "classes", K, [catname.get(y, str(y)) for y in K], "min images", mn, flush=True)
    rng = np.random.RandomState(0); want = {}
    for k, l in enumerate(S):
        idx = [i for i, r in enumerate(rows) if r[LC] == l and int(r[YC]) in K]
        sel = sorted(rng.choice(idx, min(CAP, len(idx)), replace=False).tolist())
        print(DOMAINS[k], "available", len(idx), "sampled", len(sel), flush=True)
        for i in sel:
            want[os.path.basename(rows[i][FC])] = (k, K.index(int(rows[i][YC])))
    X = [[] for _ in S]; Y = [[] for _ in S]; got = 0; n = 0
    for m, tf in stream("pass2"):
        n += 1; b = os.path.basename(m.name)
        if b in want:
            d, c = want.pop(b)
            X[d].append(np.asarray(Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB").resize((RES, RES), Image.BICUBIC), dtype=np.uint8))
            Y[d].append(c); got += 1
            if got % 2000 == 0:
                print(f"decoded {got} (member {n}, {time.time()-t0:.0f}s)", flush=True)
            if not want:
                break
    assert not want, f"{len(want)} sampled images not found"
    meta = {"domains": DOMAINS, "classes": [catname.get(y, str(y)) for y in K], "labels": K}
    rng = np.random.RandomState(0)
    for k, d in enumerate(DOMAINS):
        x = np.stack(X[k]); y = np.array(Y[k], dtype=np.int64)
        perm = rng.permutation(len(y)); nval = int(round(0.2 * len(y)))
        np.save(os.path.join(out, f"{d}_X.npy"), x)
        np.savez(os.path.join(out, f"{d}_meta.npz"), y=y, tr=np.sort(perm[nval:]), va=np.sort(perm[:nval]))
        meta[f"n_{d}"] = int(len(y))
        print(d, x.shape, "per class:", np.bincount(y, minlength=len(K)).tolist(), flush=True)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
