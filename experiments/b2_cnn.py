import argparse
import time

import numpy as np

from nnlib import (Adam, BatchNorm1d, BatchNorm2d, Conv2d, CosineLR, Dropout, Flatten, FullyConnected,
                   MaxPool2d, ReLU, Sequential)
from nnlib.augment import augment_batch
from nnlib.data import load_gtsrb, per_image_standardize, track_split
from nnlib.explog import log_run
from nnlib.train import evaluate, train

S = 2910

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=12)
parser.add_argument("--lr", type=float, default=2e-3)
parser.add_argument("--batch", type=int, default=128)
parser.add_argument("--reg", type=float, default=1e-4)
parser.add_argument("--augment", type=int, default=1)
parser.add_argument("--bench", type=int, default=0)
parser.add_argument("--arch", default="small")
args = parser.parse_args()


def make_cnn(rng):
    if args.arch == "double32":
        first = [Conv2d(3, 32, 3, rng, padding=1), BatchNorm2d(32), ReLU(),
                 Conv2d(32, 32, 3, rng, padding=1), BatchNorm2d(32), ReLU(), MaxPool2d(2)]
    else:
        first = [Conv2d(3, 32, 3, rng, padding=1), BatchNorm2d(32), ReLU(), MaxPool2d(2)]
    return Sequential(
        *first,
        Conv2d(32, 64, 3, rng, padding=1), BatchNorm2d(64), ReLU(), MaxPool2d(2),
        Conv2d(64, 128, 3, rng, padding=1), BatchNorm2d(128), ReLU(), MaxPool2d(2),
        Flatten(), FullyConnected(128 * 4 * 4, 128, rng), BatchNorm1d(128), ReLU(), Dropout(0.5, rng),
        FullyConnected(128, 43, rng),
    )


X, y, tracks = load_gtsrb("data", "train")
tr, va = track_split(y, tracks, 0.2, np.random.default_rng(S))
X01 = (X.astype(np.float32) / 255).transpose(0, 3, 1, 2)
X_val = per_image_standardize(X01[va])
rng = np.random.default_rng(S)
model = make_cnn(rng)
opt = Adam(list(model.params().values()), lr=args.lr)

if args.bench:
    t = time.time()
    n = args.bench
    for i in range(0, n, args.batch):
        model.loss_and_grad(augment_batch(X01[tr[i:i + args.batch]], rng), y[tr[i:i + args.batch]], args.reg)
        opt.step()
    per_img = (time.time() - t) / n
    print(f"{per_img * 1000:.2f} ms/image -> epoch of {len(tr)} images: {per_img * len(tr):.0f} s")
    log_run("experiments.csv", "B2", "benchmark", vars(args), 0.0, per_img * len(tr),
            notes=f"estimated epoch time from {n} images")
    raise SystemExit

aug = augment_batch if args.augment else (lambda Xb, r: per_image_standardize(Xb))
start = time.time()
hist = train(model, opt, X01[tr], y[tr], X_val, y[va], args.epochs, args.batch, rng,
             reg=args.reg, schedule=CosineLR(opt, args.epochs), augment=aug)
elapsed = time.time() - start
log_run("experiments.csv", "B2", "search", vars(args), hist["val_acc"][-1], elapsed,
        notes=f"best val {max(hist['val_acc']):.4f}; max epoch {max(hist['epoch_time']):.0f}s")
print("final val", hist["val_acc"][-1], "time", round(elapsed))
