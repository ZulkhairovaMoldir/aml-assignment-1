import numpy as np


class Param:
    def __init__(self, value, decay=False):
        self.value = value
        self.grad = np.zeros_like(value)
        self.decay = decay

    def zero_grad(self):
        self.grad[...] = 0
