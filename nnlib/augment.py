import numpy as np

from .data import per_image_standardize


def random_shift(X, rng, max_shift=2):
    N, C, H, W = X.shape
    Xp = np.pad(X, ((0, 0), (0, 0), (max_shift, max_shift), (max_shift, max_shift)), mode="edge")
    oy = rng.integers(0, 2 * max_shift + 1, N)
    ox = rng.integers(0, 2 * max_shift + 1, N)
    rows = oy[:, None] + np.arange(H)
    cols = ox[:, None] + np.arange(W)
    out = Xp[np.arange(N)[:, None, None], :, rows[:, :, None], cols[:, None, :]]
    return out.transpose(0, 3, 1, 2)


def random_gamma(X, rng, low=0.7, high=1.4):
    gamma = rng.uniform(low, high, (X.shape[0], 1, 1, 1)).astype(X.dtype)
    return np.clip(X, 1e-6, 1.0) ** gamma


def random_channel_gain(X, rng, strength=0.1):
    gain = rng.uniform(1 - strength, 1 + strength, (X.shape[0], X.shape[1], 1, 1)).astype(X.dtype)
    return np.clip(X * gain, 0.0, 1.0)


def augment_batch(X, rng):
    X = random_shift(X, rng)
    X = random_gamma(X, rng)
    X = random_channel_gain(X, rng)
    return per_image_standardize(X)
