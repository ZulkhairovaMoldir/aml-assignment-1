import math
import time

import numpy as np
import torch
import torch.nn.functional as F


def standardize(x):
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True)
    return (x - mean) / (std + 1e-6)


def augment(x, gen, max_rot=12.0, scale=(0.9, 1.1), max_shift=0.1, gamma=(0.7, 1.4)):
    n = x.shape[0]
    dev = x.device
    angle = (torch.rand(n, generator=gen, device="cpu") * 2 - 1) * max_rot * math.pi / 180
    s = torch.empty(n).uniform_(scale[0], scale[1], generator=gen)
    t = (torch.rand(n, 2, generator=gen) * 2 - 1) * max_shift
    cos, sin = torch.cos(angle) / s, torch.sin(angle) / s
    theta = torch.stack([torch.stack([cos, -sin, t[:, 0]], 1), torch.stack([sin, cos, t[:, 1]], 1)], 1)
    grid = F.affine_grid(theta.to(dev, x.dtype), x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    g = torch.empty(n, 1, 1, 1).uniform_(gamma[0], gamma[1], generator=gen).to(dev, x.dtype)
    x = x.clamp(1e-6, 1) ** g
    gain = torch.empty(n, 3, 1, 1).uniform_(0.9, 1.1, generator=gen).to(dev, x.dtype)
    return (x * gain).clamp(0, 1)


@torch.no_grad()
def predict_logits(model, x, batch_size=1024):
    model.eval()
    dev = next(model.parameters()).device
    out = [model(standardize(x[i:i + batch_size].to(dev))).float().cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(out)


def fit(model, x_train, y_train, x_val, y_val, epochs, seed, lr=3e-3, batch_size=128, weight_decay=5e-4,
        label_smoothing=0.1, class_weights=None, sampler_weights=None, use_augment=True, verbose=True):
    dev = next(model.parameters()).device
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    steps = math.ceil(len(x_train) / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps)
    weight = None if class_weights is None else class_weights.to(dev)
    history = {"train_loss": [], "val_acc": [], "epoch_time": []}
    for epoch in range(epochs):
        model.train()
        start = time.time()
        if sampler_weights is None:
            order = torch.randperm(len(x_train), generator=gen)
        else:
            order = torch.multinomial(sampler_weights, len(x_train), replacement=True, generator=gen)
        total = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            xb = x_train[idx].to(dev)
            if use_augment:
                xb = augment(xb, gen)
            xb = standardize(xb)
            yb = y_train[idx].to(dev)
            loss = F.cross_entropy(model(xb), yb, weight=weight, label_smoothing=label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        elapsed = time.time() - start
        history["train_loss"].append(total / len(order))
        history["epoch_time"].append(elapsed)
        if x_val is not None:
            acc = (predict_logits(model, x_val).argmax(1) == y_val).float().mean().item()
            history["val_acc"].append(acc)
        if verbose:
            val = f"  val acc {history['val_acc'][-1]:.4f}" if x_val is not None else ""
            print(f"epoch {epoch + 1:3d}  loss {total / len(order):.4f}{val}  ({elapsed:.1f}s)", flush=True)
    return history


def to_tensor_images(X_uint8):
    return torch.from_numpy(np.ascontiguousarray(X_uint8.transpose(0, 3, 1, 2))).float() / 255.0
