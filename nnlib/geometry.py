from math import comb

import numpy as np

from .layers import FullyConnected, ReLU


def make_grid(x_range, y_range, n=400):
    xs = np.linspace(*x_range, n)
    ys = np.linspace(*y_range, n)
    xx, yy = np.meshgrid(xs, ys)
    return np.column_stack([xx.ravel(), yy.ravel()]), xx, yy


def activation_patterns(model, X):
    patterns = []
    h = X
    for layer in model.layers:
        if isinstance(layer, ReLU):
            patterns.append(h > 0)
        h = layer.forward(h, train=False)
    return np.concatenate(patterns, axis=1)


def region_ids(patterns):
    packed = np.packbits(patterns, axis=1)
    keys = np.ascontiguousarray(packed).view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, ids, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return ids.ravel(), counts


def count_regions(model, X):
    ids, counts = region_ids(activation_patterns(model, X))
    return len(counts)


def affine_map(model, pattern):
    n_in = next(l for l in model.layers if isinstance(l, FullyConnected)).W.value.shape[0]
    A = np.eye(n_in)
    c = np.zeros(n_in)
    offset = 0
    for layer in model.layers:
        if isinstance(layer, FullyConnected):
            A = A @ layer.W.value
            c = c @ layer.W.value + layer.b.value
        elif isinstance(layer, ReLU):
            mask = pattern[offset:offset + A.shape[1]]
            offset += A.shape[1]
            A = A * mask
            c = c * mask
    return A, c


def max_regions_one_layer(width, dim=2):
    return sum(comb(width, i) for i in range(dim + 1))
