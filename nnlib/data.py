import os

import numpy as np
from PIL import Image


def _track_key(path, label):
    name = os.path.basename(path)
    return f"{label:02d}_{name.split('_')[0]}"


def load_gtsrb(root, split, size=32):
    cache = os.path.join(root, f"gtsrb_{split}_{size}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["X"], d["y"], d["tracks"]

    from torchvision.datasets import GTSRB

    ds = GTSRB(root=root, split=split, download=True)
    samples = ds._samples
    X = np.empty((len(samples), size, size, 3), dtype=np.uint8)
    y = np.empty(len(samples), dtype=np.int64)
    tracks = []
    for i, (path, label) in enumerate(samples):
        with Image.open(path) as img:
            X[i] = np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR))
        y[i] = label
        tracks.append(_track_key(path, label) if split == "train" else f"test_{i}")
    tracks = np.array(tracks)
    np.savez(cache, X=X, y=y, tracks=tracks)
    return X, y, tracks


def track_split(y, tracks, val_frac, rng):
    val_mask = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        class_tracks = np.unique(tracks[y == c])
        rng.shuffle(class_tracks)
        n_val = max(1, int(round(val_frac * len(class_tracks))))
        val_mask |= np.isin(tracks, class_tracks[:n_val])
    return np.where(~val_mask)[0], np.where(val_mask)[0]


def random_split(n, val_frac, rng):
    perm = rng.permutation(n)
    n_val = int(round(val_frac * n))
    return perm[n_val:], perm[:n_val]


def to_float(X):
    return X.astype(np.float32) / 255.0


def per_image_standardize(X, eps=1e-6):
    X = X.astype(np.float32)
    axes = tuple(range(1, X.ndim))
    mean = X.mean(axis=axes, keepdims=True)
    std = X.std(axis=axes, keepdims=True)
    return (X - mean) / (std + eps)


class Standardizer:
    def fit(self, X):
        self.mean = X.mean(axis=0, keepdims=True)
        self.std = X.std(axis=0, keepdims=True) + 1e-6
        return self

    def transform(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)
