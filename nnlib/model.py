import numpy as np

from .losses import l2_regularization, softmax_with_cross_entropy


class Sequential:
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, X, train=True):
        for layer in self.layers:
            X = layer.forward(X, train)
        return X

    def backward(self, d_out):
        for layer in reversed(self.layers):
            d_out = layer.backward(d_out)
        return d_out

    def params(self):
        result = {}
        for i, layer in enumerate(self.layers):
            for name, p in layer.params().items():
                result[f"{i}.{type(layer).__name__}.{name}"] = p
        return result

    def zero_grad(self):
        for p in self.params().values():
            p.zero_grad()

    def regularization(self, reg):
        loss = 0.0
        for p in self.params().values():
            if p.decay and reg > 0:
                l, g = l2_regularization(p.value, reg)
                loss += l
                p.grad += g
        return loss

    def loss(self, X, y, reg=0.0, train=True):
        logits = self.forward(X, train)
        loss, _ = softmax_with_cross_entropy(logits, y)
        if reg > 0:
            loss += sum(reg * np.sum(p.value * p.value) for p in self.params().values() if p.decay)
        return loss

    def loss_and_grad(self, X, y, reg=0.0):
        self.zero_grad()
        logits = self.forward(X, train=True)
        loss, d_logits = softmax_with_cross_entropy(logits, y)
        self.backward(d_logits)
        loss += self.regularization(reg)
        return loss, logits

    def predict_logits(self, X, batch_size=1024):
        out = [self.forward(X[i:i + batch_size], train=False) for i in range(0, len(X), batch_size)]
        return np.concatenate(out)

    def predict(self, X, batch_size=1024):
        return self.predict_logits(X, batch_size).argmax(axis=1)
