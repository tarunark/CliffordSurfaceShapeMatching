"""Organ shape dataset for the CGA Clifford-neuron classifier.

Loads segmented organ surfaces from the CT-ORG dataset
(``.../OrganSegmentations/process/labels-{patient}.npy``), normalizes each
organ to a canonical scale, subsamples to a fixed number of points via
farthest-point sampling, and lifts every point to a G3C conformal
multivector ``up(p)`` (length-32 vector of blade coefficients).
"""

from __future__ import annotations

import glob
import os
import re
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


# CT-ORG segment labels.
ORGAN_NAMES = {
    1: "liver",
    2: "bladder",
    3: "lungs",
    4: "kidneys",
    5: "bone",
    6: "brain",
}


def farthest_point_sample(points: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Classical farthest-point sampling. Returns an array of indices of length n."""
    N = points.shape[0]
    if N <= n:
        # pad by repeating random indices
        idx = np.arange(N)
        extra = rng.integers(0, N, size=n - N)
        return np.concatenate([idx, extra])
    sel = np.empty(n, dtype=np.int64)
    sel[0] = rng.integers(0, N)
    dist = np.full(N, np.inf)
    for i in range(1, n):
        last = points[sel[i - 1]]
        d = np.sum((points - last) ** 2, axis=1)
        dist = np.minimum(dist, d)
        sel[i] = int(np.argmax(dist))
    return sel


def normalize_shape(verts: np.ndarray) -> np.ndarray:
    """Center at centroid, scale by RMS radius."""
    c = verts.mean(axis=0)
    v = verts - c
    r = np.sqrt((v ** 2).sum(axis=1).mean())
    if r < 1e-9:
        return v
    return v / r


_E123 = None  # (3, 32) basis e1/e2/e3 coefficient vectors
_EO = None    # (32,) eo
_EINF = None  # (32,) einf


def _init_g3c_basis():
    """Cache the coefficient vectors for e1, e2, e3, eo, einf from clifford.g3c."""
    global _E123, _EO, _EINF
    if _E123 is not None:
        return
    from clifford.g3c import blades, eo, einf
    _E123 = np.stack([
        np.asarray(blades['e1'].value, dtype=np.float64),
        np.asarray(blades['e2'].value, dtype=np.float64),
        np.asarray(blades['e3'].value, dtype=np.float64),
    ], axis=0)  # (3, 32)
    _EO = np.asarray(eo.value, dtype=np.float64)
    _EINF = np.asarray(einf.value, dtype=np.float64)


def up_batch(points: np.ndarray) -> np.ndarray:
    """Lift (N, 3) Euclidean points to (N, 32) G3C conformal multivectors.

    Inlines the conformal lift  up(x) = eo + x + (1/2) ||x||^2 e_inf  using
    precomputed basis coefficient vectors. Vectorized over N, pure numpy.
    """
    _init_g3c_basis()
    pts = np.asarray(points, dtype=np.float64)
    assert pts.ndim == 2 and pts.shape[1] == 3
    # x part: (N, 3) @ (3, 32) -> (N, 32)
    out = pts @ _E123
    out += _EO[None, :]
    sq = np.sum(pts * pts, axis=1, keepdims=True)  # (N, 1)
    out += 0.5 * sq * _EINF[None, :]
    return out.astype(np.float32)


class OrganShapeDataset(Dataset):
    """Yields (X, label) where X is a (n_points, 32) float32 tensor.

    Call `precompute()` after construction to materialise all samples into
    a pair of tensors (optionally on GPU). This avoids per-batch disk I/O,
    FPS, and `up_batch` work during training — the entire epoch becomes
    pure GPU tensor indexing.
    """

    def __init__(self,
                 base_path: str,
                 patients: List[int] | None = None,
                 organs: Tuple[int, ...] = (1, 2, 3, 4, 5),
                 n_points: int = 256,
                 seed: int = 0):
        self.root = os.path.join(
            base_path,
            "Data", "HeavyData", "Ct_Segmentation",
            "PKG - CT-ORG", "CT-ORG", "OrganSegmentations", "process",
        )
        self.n_points = n_points
        self.organs = tuple(organs)
        self.label_map = {o: i for i, o in enumerate(self.organs)}
        self.rng = np.random.default_rng(seed)

        if patients is None:
            patients = self._discover_patients()
        self.index: List[Tuple[int, int]] = []  # (patient, organ)
        for p in patients:
            path = os.path.join(self.root, f"labels-{p}.npy")
            if not os.path.exists(path):
                continue
            try:
                d = np.load(path, allow_pickle=True).item()
            except Exception:
                continue
            for o in self.organs:
                obj = d.get(o)
                if obj is None:
                    continue
                v = obj.get("verts")
                if v is None or len(v) < 16:
                    continue
                self.index.append((p, o))

        # Populated by precompute(); None means lazy per-item loading.
        self._X: torch.Tensor | None = None
        self._y: torch.Tensor | None = None

    def _discover_patients(self) -> List[int]:
        files = glob.glob(os.path.join(self.root, "labels-*.npy"))
        pats = []
        for f in files:
            m = re.search(r"labels-(\d+)\.npy$", f)
            if m:
                pats.append(int(m.group(1)))
        return sorted(pats)

    def __len__(self) -> int:
        return len(self.index)

    def _load(self, patient: int, organ: int) -> np.ndarray:
        path = os.path.join(self.root, f"labels-{patient}.npy")
        d = np.load(path, allow_pickle=True).item()
        return d[organ]["verts"]

    def _process_one(self, i: int):
        """Load, normalise, subsample, and lift one sample (CPU/numpy)."""
        patient, organ = self.index[i]
        verts = self._load(patient, organ)
        verts = normalize_shape(np.asarray(verts, dtype=np.float32))
        idx = farthest_point_sample(verts, self.n_points, self.rng)
        pts = verts[idx]
        X = up_batch(pts)  # (n_points, 32)
        y = self.label_map[organ]
        return X, y

    def precompute(self, device: str | torch.device = "cpu",
                   cache_path: str | None = None, verbose: bool = True):
        """Materialise all samples into tensors. Call once before training.

        After this, ``__getitem__`` is a single tensor index — no disk I/O,
        no FPS, no ``up_batch``.

        If ``cache_path`` is given (e.g. ``'precomputed_organs.pt'``), the
        result is saved to disk on the first run and loaded from disk on
        subsequent runs — skipping the entire FPS + up_batch pipeline.
        """
        if cache_path is not None and os.path.exists(cache_path):
            if verbose:
                print(f"  loading cached tensors from {cache_path}")
            cached = torch.load(cache_path, weights_only=True)
            self._X = cached["X"].to(device)
            self._y = cached["y"].to(device)
            if verbose:
                print(f"  loaded: X {tuple(self._X.shape)} on {self._X.device}")
            return

        Xs, ys = [], []
        n = len(self)
        for i in range(n):
            X, y = self._process_one(i)
            Xs.append(X)
            ys.append(y)
            if verbose and (i + 1) % 50 == 0:
                print(f"  precompute: {i+1}/{n}")
        self._X = torch.as_tensor(np.stack(Xs), dtype=torch.float32, device=device)
        self._y = torch.as_tensor(np.array(ys), dtype=torch.long, device=device)

        if cache_path is not None:
            # Save to disk as CPU tensors so the file is device-agnostic.
            torch.save({"X": self._X.cpu(), "y": self._y.cpu()}, cache_path)
            if verbose:
                print(f"  saved cache to {cache_path}")

        if verbose:
            print(f"  precompute done: X {tuple(self._X.shape)} on {self._X.device}")

    def __getitem__(self, i: int):
        if self._X is not None:
            return self._X[i], self._y[i]
        X, y = self._process_one(i)
        return torch.from_numpy(X), torch.tensor(y, dtype=torch.long)
