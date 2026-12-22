import numpy as np
import torch
import torch.nn as nn

from .layers import BatchNorm1d, Dropout, FullyConnected


class FixedMaskDropout(nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.register_buffer("mask", mask)

    def forward(self, x):
        return x * self.mask if self.training else x


def torch_copy_of(numpy_model, dropout_mask):
    modules = []
    for layer in numpy_model.layers:
        if isinstance(layer, FullyConnected):
            n_in, n_out = layer.W.value.shape
            fc = nn.Linear(n_in, n_out).double()
            with torch.no_grad():
                fc.weight.copy_(torch.from_numpy(layer.W.value.T.copy()))
                fc.bias.copy_(torch.from_numpy(layer.b.value.copy()))
            modules.append(fc)
        elif isinstance(layer, BatchNorm1d):
            bn = nn.BatchNorm1d(len(layer.gamma.value), eps=layer.eps, momentum=layer.momentum).double()
            with torch.no_grad():
                bn.weight.copy_(torch.from_numpy(layer.gamma.value.copy()))
                bn.bias.copy_(torch.from_numpy(layer.beta.value.copy()))
                bn.running_mean.copy_(torch.from_numpy(np.asarray(layer.running_mean, dtype=np.float64)))
                bn.running_var.copy_(torch.from_numpy(np.asarray(layer.running_var, dtype=np.float64)))
            modules.append(bn)
        elif isinstance(layer, Dropout):
            modules.append(FixedMaskDropout(torch.from_numpy(dropout_mask.copy())))
        else:
            modules.append(nn.ReLU())
    return nn.Sequential(*modules)


def numpy_grad_to_torch_layout(numpy_model):
    grads = []
    for layer in numpy_model.layers:
        if isinstance(layer, FullyConnected):
            grads += [layer.W.grad.T, layer.b.grad]
        elif isinstance(layer, BatchNorm1d):
            grads += [layer.gamma.grad, layer.beta.grad]
    return grads
