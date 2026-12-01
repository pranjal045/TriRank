"""Sanity: sample accuracies from results/preds vs stored json accuracies (val_acc per source, ood_acc on target)."""
import os, sys, json, glob
import numpy as np
ROOT = os.path.expanduser("~/ace")
ds = sys.argv[1]
for f in sorted(glob.glob(f"{ROOT}/results/preds/{ds}__*.npz")):
    z = np.load(f); arch = f.split("__")[-1][:-4]; dv, do = [], []
    for k in z.files:
        if not k.startswith("P_"): continue
        lid, d = k[2:].rsplit("__", 1)
        r = json.load(open(f"{ROOT}/results/train/{lid}.json")); a = float((z[k] == z[f"y_{d}"]).mean())
        if d in r["val_acc"]: dv.append(a - r["val_acc"][d])
        elif d == r["target"]: do.append(a - r["ood_acc"])
    print(f"{arch:16s} val diff mean {np.mean(dv):+.4f} max|.| {np.max(np.abs(dv)):.4f} (n={len(dv)})   ood diff mean {np.mean(do):+.4f} sd {np.std(do):.4f} (n={len(do)})", flush=True)
