"""Phase 5 evaluation (frozen 2026-11-22). The score is CSB-2, unchanged from tools/eval_p4.py (selected again by explore/meta8.py).
Primary:   all targets, rho(csb2) - rho(id_val_acc)                 [printed by eval_p4's main, run first]
Secondary: the same, restricted to targets with rho(ID) < 0.80, plus the full baseline list from eval_p4.
Usage: BASE=dir python tools/eval_p5.py <dataset> <n_targets> <n_per_target>"""
import os, sys, subprocess, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import eval_corr as E
from final_eval import line
from eval_p4 import csb2, TERMS
if __name__ == "__main__":
    ds = sys.argv[1]
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "eval_p4.py")] + sys.argv[1:4])
    if r.returncode != 0:
        raise SystemExit("eval_p4 refused/failed")
    rows = [x for x in E.load(os.path.expanduser(os.environ.get("BASE", "~/ace/results/metrics")), ds) if all(k in x for k in TERMS)]
    T = sorted(set(x["target"] for x in rows))
    idr = {}
    for t in T:
        R = [x for x in rows if x["target"] == t]
        for x, s in zip(R, csb2(R)): x["csb2"] = float(s)
        idr[t] = spearmanr([x["id_val_acc"] for x in R], [x["ood_acc"] for x in R])[0]
    H = [t for t in T if idr[t] < 0.80]
    print("\n== secondary: targets with rho(ID) < .80 ==", {t: round(idr[t], 3) for t in T})
    if H:
        line(rows, "csb2", "id_val_acc", H, "hard")
    else:
        print("no target has rho(ID) < .80 (reported as registered)")
