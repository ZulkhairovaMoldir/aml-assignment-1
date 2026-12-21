import numpy as np

from .core import Param
from .layers import Layer


def output_size(size, kernel, stride, padding):
    return (size + 2 * padding - kernel) // stride + 1


def im2col(X, kh, kw, stride, padding):
    N, C, H, W = X.shape
    OH = output_size(H, kh, stride, padding)
    OW = output_size(W, kw, stride, padding)
    Xp = np.pad(X.transpose(0, 2, 3, 1), ((0, 0), (padding, padding), (padding, padding), (0, 0)))
    cols = np.empty((N, OH, OW, kh, kw, C), dtype=X.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, :, i, j, :] = Xp[:, i:i + stride * OH:stride, j:j + stride * OW:stride, :]
    return cols.reshape(N * OH * OW, kh * kw * C), OH, OW


def col2im(d_cols, X_shape, kh, kw, stride, padding, OH, OW):
    N, C, H, W = X_shape
    d_cols = d_cols.reshape(N, OH, OW, kh, kw, C)
    dXp = np.zeros((N, H + 2 * padding, W + 2 * padding, C), dtype=d_cols.dtype)
    for i in range(kh):
        for j in range(kw):
            dXp[:, i:i + stride * OH:stride, j:j + stride * OW:stride, :] += d_cols[:, :, :, i, j, :]
    return np.ascontiguousarray(dXp[:, padding:padding + H, padding:padding + W, :].transpose(0, 3, 1, 2))


class Conv2d(Layer):
    def __init__(self, in_channels, out_channels, kernel_size, rng, stride=1, padding=0, dtype=np.float32):
        self.kh = self.kw = kernel_size
        self.stride = stride
        self.padding = padding
        fan_in = in_channels * kernel_size * kernel_size
        W = rng.standard_normal((out_channels, in_channels, kernel_size, kernel_size)) * np.sqrt(2.0 / fan_in)
        self.W = Param(W.astype(dtype), decay=True)
        self.b = Param(np.zeros(out_channels, dtype=dtype))

    def _w_matrix(self):
        F = self.W.value.shape[0]
        return self.W.value.transpose(0, 2, 3, 1).reshape(F, -1)

    def forward(self, X, train=True):
        self.X_shape = X.shape
        self.cols, self.OH, self.OW = im2col(X, self.kh, self.kw, self.stride, self.padding)
        F = self.W.value.shape[0]
        out = self.cols @ self._w_matrix().T + self.b.value
        return np.ascontiguousarray(out.reshape(X.shape[0], self.OH, self.OW, F).transpose(0, 3, 1, 2))

    def backward(self, d_out):
        F, C, kh, kw = self.W.value.shape
        d_flat = np.ascontiguousarray(d_out.transpose(0, 2, 3, 1)).reshape(-1, F)
        self.W.grad += (d_flat.T @ self.cols).reshape(F, kh, kw, C).transpose(0, 3, 1, 2)
        self.b.grad += d_flat.sum(axis=0)
        d_cols = d_flat @ self._w_matrix()
        return col2im(d_cols, self.X_shape, kh, kw, self.stride, self.padding, self.OH, self.OW)

    def params(self):
        return {"W": self.W, "b": self.b}


class MaxPool2d(Layer):
    def __init__(self, kernel_size, stride=None):
        self.k = kernel_size
        self.stride = stride or kernel_size

    def forward(self, X, train=True):
        N, C, H, W = X.shape
        k, s = self.k, self.stride
        OH = output_size(H, k, s, 0)
        OW = output_size(W, k, s, 0)
        windows = np.empty((k * k, N, C, OH, OW), dtype=X.dtype)
        for i in range(k):
            for j in range(k):
                windows[i * k + j] = X[:, :, i:i + s * OH:s, j:j + s * OW:s]
        self.argmax = windows.argmax(axis=0)
        self.X_shape, self.OH, self.OW = X.shape, OH, OW
        return np.take_along_axis(windows, self.argmax[None], axis=0)[0]

    def backward(self, d_out):
        k, s = self.k, self.stride
        dX = np.zeros(self.X_shape, dtype=d_out.dtype)
        for i in range(k):
            for j in range(k):
                mask = self.argmax == i * k + j
                dX[:, :, i:i + s * self.OH:s, j:j + s * self.OW:s] += d_out * mask
        return dX


class BatchNorm2d(Layer):
    def __init__(self, channels, momentum=0.1, eps=1e-5, dtype=np.float32):
        self.gamma = Param(np.ones(channels, dtype=dtype))
        self.beta = Param(np.zeros(channels, dtype=dtype))
        self.running_mean = np.zeros(channels, dtype=dtype)
        self.running_var = np.ones(channels, dtype=dtype)
        self.momentum = momentum
        self.eps = eps

    def forward(self, X, train=True):
        self.train_mode = train
        axes = (0, 2, 3)
        if train:
            M = X.shape[0] * X.shape[2] * X.shape[3]
            mu = X.mean(axis=axes)
            var = X.var(axis=axes)
            m = self.momentum
            self.running_mean = (1 - m) * self.running_mean + m * mu
            self.running_var = (1 - m) * self.running_var + m * var * M / (M - 1)
        else:
            mu, var = self.running_mean, self.running_var
        self.inv_std = (1.0 / np.sqrt(var + self.eps))[None, :, None, None]
        self.x_hat = (X - mu[None, :, None, None]) * self.inv_std
        return self.gamma.value[None, :, None, None] * self.x_hat + self.beta.value[None, :, None, None]

    def backward(self, d_out):
        axes = (0, 2, 3)
        self.gamma.grad += (d_out * self.x_hat).sum(axis=axes)
        self.beta.grad += d_out.sum(axis=axes)
        g = d_out * self.gamma.value[None, :, None, None]
        if not self.train_mode:
            return g * self.inv_std
        M = d_out.shape[0] * d_out.shape[2] * d_out.shape[3]
        return (self.inv_std / M) * (
            M * g - g.sum(axis=axes, keepdims=True) - self.x_hat * (g * self.x_hat).sum(axis=axes, keepdims=True)
        )

    def params(self):
        return {"gamma": self.gamma, "beta": self.beta}
