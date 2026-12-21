import numpy as np

from .core import Param


class Layer:
    def params(self):
        return {}

    def forward(self, X, train=True):
        raise NotImplementedError

    def backward(self, d_out):
        raise NotImplementedError


class FullyConnected(Layer):
    def __init__(self, n_in, n_out, rng, dtype=np.float32):
        std = np.sqrt(2.0 / n_in)
        self.W = Param((rng.standard_normal((n_in, n_out)) * std).astype(dtype), decay=True)
        self.b = Param(np.zeros(n_out, dtype=dtype))
        self.X = None

    def forward(self, X, train=True):
        self.X = X
        return X @ self.W.value + self.b.value

    def backward(self, d_out):
        self.W.grad += self.X.T @ d_out
        self.b.grad += d_out.sum(axis=0)
        return d_out @ self.W.value.T

    def params(self):
        return {"W": self.W, "b": self.b}


class ReLU(Layer):
    def forward(self, X, train=True):
        self.mask = X > 0
        return X * self.mask

    def backward(self, d_out):
        return d_out * self.mask


class Dropout(Layer):
    def __init__(self, p, rng):
        self.p = p
        self.rng = rng
        self.mask = None
        self.freeze = False
        self.active = False

    def forward(self, X, train=True):
        self.active = train and self.p > 0
        if not self.active:
            return X
        if self.mask is None or not self.freeze or self.mask.shape != X.shape:
            keep = 1.0 - self.p
            self.mask = (self.rng.random(X.shape) < keep).astype(X.dtype) / keep
        return X * self.mask

    def backward(self, d_out):
        if not self.active:
            return d_out
        return d_out * self.mask


class BatchNorm1d(Layer):
    def __init__(self, n, momentum=0.1, eps=1e-5, dtype=np.float32):
        self.gamma = Param(np.ones(n, dtype=dtype))
        self.beta = Param(np.zeros(n, dtype=dtype))
        self.running_mean = np.zeros(n, dtype=dtype)
        self.running_var = np.ones(n, dtype=dtype)
        self.momentum = momentum
        self.eps = eps

    def forward(self, X, train=True):
        self.train_mode = train
        if train:
            N = X.shape[0]
            mu = X.mean(axis=0)
            var = X.var(axis=0)
            m = self.momentum
            self.running_mean = (1 - m) * self.running_mean + m * mu
            self.running_var = (1 - m) * self.running_var + m * var * N / (N - 1)
        else:
            mu, var = self.running_mean, self.running_var
        self.inv_std = 1.0 / np.sqrt(var + self.eps)
        self.x_hat = (X - mu) * self.inv_std
        return self.gamma.value * self.x_hat + self.beta.value

    def backward(self, d_out):
        self.gamma.grad += (d_out * self.x_hat).sum(axis=0)
        self.beta.grad += d_out.sum(axis=0)
        d_xhat = d_out * self.gamma.value
        if not self.train_mode:
            return d_xhat * self.inv_std
        N = d_out.shape[0]
        return (self.inv_std / N) * (
            N * d_xhat - d_xhat.sum(axis=0) - self.x_hat * (d_xhat * self.x_hat).sum(axis=0)
        )

    def params(self):
        return {"gamma": self.gamma, "beta": self.beta}


class Flatten(Layer):
    def forward(self, X, train=True):
        self.shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, d_out):
        return d_out.reshape(self.shape)
