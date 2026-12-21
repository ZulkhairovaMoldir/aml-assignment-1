import time

import numpy as np

from .losses import softmax_with_cross_entropy


def evaluate(model, X, y, batch_size=1024):
    logits = model.predict_logits(X, batch_size)
    loss, _ = softmax_with_cross_entropy(logits, y)
    return float(loss), float((logits.argmax(axis=1) == y).mean())


def train(model, optimizer, X_train, y_train, X_val, y_val, epochs, batch_size, rng,
          reg=0.0, schedule=None, augment=None, verbose=True):
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": [], "epoch_time": []}
    n = len(X_train)
    for epoch in range(epochs):
        if schedule is not None:
            schedule.set_epoch(epoch)
        start = time.time()
        perm = rng.permutation(n)
        total_loss, total_correct = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            X_batch = X_train[idx]
            if augment is not None:
                X_batch = augment(X_batch, rng)
            loss, logits = model.loss_and_grad(X_batch, y_train[idx], reg)
            optimizer.step()
            total_loss += loss * len(idx)
            total_correct += int((logits.argmax(axis=1) == y_train[idx]).sum())
        elapsed = time.time() - start
        val_loss, val_acc = evaluate(model, X_val, y_val)
        history["train_loss"].append(total_loss / n)
        history["train_acc"].append(total_correct / n)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(optimizer.lr)
        history["epoch_time"].append(elapsed)
        if verbose:
            print(f"epoch {epoch + 1:3d}  lr {optimizer.lr:.5f}  train loss {total_loss / n:.4f}  "
                  f"train acc {total_correct / n:.4f}  val loss {val_loss:.4f}  val acc {val_acc:.4f}  "
                  f"({elapsed:.1f}s)")
    return history
