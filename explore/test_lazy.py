import os, sys, time, resource
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
import common
for ds in ["camelyon", "terra"]:
    meta, L = common.load_dataset(ds)
    os.environ["ACE_MMAP"] = "1"; _, M = common.load_dataset(ds); del os.environ["ACE_MMAP"]
    for d in meta["domains"]:
        a, b = L[d]["X"], M[d]["X"]; n = len(b); assert len(a) == n
        idx = torch.randint(0, n, (300,))
        assert torch.equal(a[idx], b[idx]); assert torch.equal(a[5:261], b[5:261]); assert torch.equal(a[n - 3:n + 10], b[n - 3:n + 10])
        assert torch.equal(a[7], b[7]); assert torch.equal(a[L[d]["va"]][:50], b[M[d]["va"]][:50])
        t = time.time(); [a[torch.randint(0, n, (128,))] for _ in range(20)]; tl = time.time() - t
        t = time.time(); [b[torch.randint(0, n, (128,))] for _ in range(20)]; tm = time.time() - t
        print(ds, d, n, "equal OK", f"pread {tl:.2f}s mmap {tm:.2f}s per 20x128", flush=True)
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
print("ALL OK")
