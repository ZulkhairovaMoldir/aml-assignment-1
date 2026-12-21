import numpy as np


def log_softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def softmax(logits):
    return np.exp(log_softmax(logits))


def softmax_with_cross_entropy(logits, y):
    N = logits.shape[0]
    log_probs = log_softmax(logits)
    loss = -log_probs[np.arange(N), y].mean()
    d_logits = np.exp(log_probs)
    d_logits[np.arange(N), y] -= 1
    d_logits /= N
    return loss, d_logits


def l2_regularization(W, reg):
    return reg * np.sum(W * W), 2 * reg * W
