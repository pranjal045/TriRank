"""TerraIncognita (DomainBed construction) -> memory-mappable arrays for the ACE pipeline.

DomainBed (Gulrajani & Lopez-Paz 2021): Caltech Camera Traps ECCV'18 images, locations 38/43/46/100 as domains,
10 categories. Images are streamed from the tar.gz (never fully extracted), resized to 256x256, and given the same
fixed 80/20 in-distribution train/val split as the other datasets (RandomState(0) per domain, in DOMAINS order).

Usage: python prep_terra.py <raw_dir> <out_dir>
  raw_dir must contain caltech_camera_traps.json.zip and eccv_18_all_images_sm.tar.gz (GCS LILA mirror).
"""
import io, json, os, sys, tarfile, zipfile, collections
import numpy as np
from PIL import Image

RES = 256
LOCS = ["100", "38", "43", "46"]
DOMAINS = ["L" + l for l in LOCS]
CATS = ["bird", "bobcat", "cat", "coyote", "dog", "empty", "opossum", "rabbit", "raccoon", "squirrel"]


def main(raw, out):
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(os.path.join(raw, "caltech_camera_traps.json.zip")) as z:
        name = [n for n in z.namelist() if n.endswith(".json")][0]
        data = json.load(z.open(name))
    catname = {c["id"]: c["name"] for c in data["categories"]}
    label = {}  # image id -> category (first included annotation; images with conflicting included labels dropped)
    bad = set()
    for a in data["annotations"]:
        c = catname[a["category_id"]]
        if c not in CATS:
            continue
        i = a["image_id"]
        if i in label and label[i] != c:
            bad.add(i)
        label.setdefault(i, c)
    want = {}  # basename -> (domain index, class index)
    for im in data["images"]:
        loc = str(im.get("location"))
        if loc in LOCS and im["id"] in label and im["id"] not in bad:
            want[os.path.basename(im["file_name"])] = (LOCS.index(loc), CATS.index(label[im["id"]]))
    print("annotated images wanted:", len(want), "conflicting dropped:", len(bad),
          "per domain:", collections.Counter(d for d, _ in want.values()), flush=True)
    X = [[] for _ in LOCS]; Y = [[] for _ in LOCS]
    seen = 0
    with tarfile.open(os.path.join(raw, "eccv_18_all_images_sm.tar.gz"), "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            b = os.path.basename(m.name)
            if b not in want:
                continue
            try:
                im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB").resize((RES, RES), Image.BICUBIC)
            except Exception as e:
                print("skip", b, e, flush=True); continue
            d, c = want[b]
            X[d].append(np.asarray(im, dtype=np.uint8)); Y[d].append(c)
            seen += 1
            if seen % 2000 == 0:
                print("decoded", seen, flush=True)
    print("decoded total", seen, "of", len(want), flush=True)
    meta = {"domains": DOMAINS, "classes": CATS}
    rng = np.random.RandomState(0)
    for k, d in enumerate(DOMAINS):
        x = np.stack(X[k]); y = np.array(Y[k], dtype=np.int64)
        perm = rng.permutation(len(y)); nval = int(round(0.2 * len(y)))
        np.save(os.path.join(out, f"{d}_X.npy"), x)
        np.savez(os.path.join(out, f"{d}_meta.npz"), y=y, tr=np.sort(perm[nval:]), va=np.sort(perm[:nval]))
        meta[f"n_{d}"] = int(len(y))
        print(d, x.shape, "per class:", np.bincount(y, minlength=len(CATS)).tolist(), flush=True)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
