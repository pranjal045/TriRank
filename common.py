import json, os
import numpy as np
import torch
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
DATA = os.path.expanduser("~/ace/data")


class LazyRows:
    """Row-indexable view of a (N,H,W,3) uint8 .npy file read with os.pread (no mmap).
    Pages live in the shared page cache instead of the process RSS, so the kernel OOM killer of the shared
    pbs.service cgroup does not see a multi-GB process. X[idx] / X[a:b] return uint8 torch tensors (same bytes as mmap)."""
    def __init__(self, path):
        with open(path, "rb") as f:
            ver = np.lib.format.read_magic(f)
            shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0)(f)
            self.off = f.tell()
        assert not fortran and dtype == np.uint8, (path, dtype)
        self.shape = shape; self.row = int(np.prod(shape[1:])); self.fd = os.open(path, os.O_RDONLY)
    def __len__(self):
        return self.shape[0]
    def _rows(self, idx):
        out = np.empty((len(idx),) + tuple(self.shape[1:]), np.uint8); flat = out.reshape(len(idx), -1)
        for j, i in enumerate(idx):
            flat[j] = np.frombuffer(os.pread(self.fd, self.row, self.off + int(i) * self.row), np.uint8)
        return torch.from_numpy(out)
    def __getitem__(self, k):
        if isinstance(k, slice):
            a, b, st = k.indices(self.shape[0])
            if st == 1:
                n = max(0, b - a); buf = os.pread(self.fd, n * self.row, self.off + a * self.row)
                return torch.from_numpy(np.frombuffer(buf, np.uint8).reshape((n,) + tuple(self.shape[1:])).copy())
            return self._rows(range(a, b, st))
        if isinstance(k, (int, np.integer)):
            return self._rows([k])[0]
        if torch.is_tensor(k):
            k = k.cpu().numpy()
        return self._rows(np.asarray(k).reshape(-1))


def load_dataset(name):
    root = os.path.join(DATA, name + "_npz")
    meta = json.load(open(os.path.join(root, "meta.json")))
    doms = {}
    for d in meta["domains"]:
        xp = os.path.join(root, f"{d}_X.npy")
        if os.path.exists(xp):  # large datasets: memory-mapped images (shared, reclaimable page cache)
            z = np.load(os.path.join(root, f"{d}_meta.npz"))
            if os.environ.get("ACE_MMAP"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # read-only memmap -> torch warns about non-writable
                    X = torch.from_numpy(np.load(xp, mmap_mode="r"))
            else:
                X = LazyRows(xp)
        else:
            z = np.load(os.path.join(root, f"{d}.npz"))
            X = torch.from_numpy(z["X"])
        doms[d] = {"X": X, "y": torch.from_numpy(z["y"]),
                   "tr": torch.from_numpy(z["tr"]), "va": torch.from_numpy(z["va"])}
    return meta, doms


def to_input(xu8, device, size=224):
    """uint8 (B,H,W,3) -> normalized float (B,3,224,224), deterministic resize (eval)."""
    x = xu8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    return (x - MEAN.to(device)) / STD.to(device)


def augment(xu8, device, size=224):
    """GPU DomainBed-style aug: RandomResizedCrop(scale .7-1), hflip, color jitter .3, gray p=.1."""
    x = xu8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    B = x.shape[0]
    scale = torch.empty(B, device=device).uniform_(0.7, 1.0)
    logr = torch.empty(B, device=device).uniform_(np.log(3 / 4), np.log(4 / 3))
    ratio = torch.exp(logr)
    w = torch.sqrt(scale * ratio).clamp(max=1.0)
    h = torch.sqrt(scale / ratio).clamp(max=1.0)
    cx = (torch.rand(B, device=device) * 2 - 1) * (1 - w)
    cy = (torch.rand(B, device=device) * 2 - 1) * (1 - h)
    flip = (torch.rand(B, device=device) < 0.5).float() * 2 - 1
    theta = torch.zeros(B, 2, 3, device=device)
    theta[:, 0, 0] = w * flip
    theta[:, 0, 2] = cx
    theta[:, 1, 1] = h
    theta[:, 1, 2] = cy
    grid = F.affine_grid(theta, (B, 3, size, size), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    # color jitter (brightness, contrast, saturation), random order omitted
    b = torch.empty(B, 1, 1, 1, device=device).uniform_(0.7, 1.3)
    x = x * b
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    c = torch.empty(B, 1, 1, 1, device=device).uniform_(0.7, 1.3)
    x = (x - gray.mean((2, 3), keepdim=True)) * c + gray.mean((2, 3), keepdim=True)
    s = torch.empty(B, 1, 1, 1, device=device).uniform_(0.7, 1.3)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = (x - gray) * s + gray
    g = (torch.rand(B, 1, 1, 1, device=device) < 0.1).float()
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = g * gray.expand_as(x) + (1 - g) * x
    x = x.clamp(0, 1)
    return (x - MEAN.to(device)) / STD.to(device)


@torch.no_grad()
def predict(model, X, device, bs=256, hooks=None):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, _ = model(to_input(X[i:i + bs], device), hooks=hooks)
        out.append(lo.float())
    return torch.cat(out)
