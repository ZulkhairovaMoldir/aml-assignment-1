import argparse
import time

import numpy as np

from nnlib import Adam, BatchNorm1d, CosineLR, Dropout, FullyConnected, ReLU, SGDMomentum, Sequential
from nnlib.data import Standardizer, load_gtsrb, per_image_standardize, track_split
from nnlib.explog import log_run
from nnlib.train import train

S = 2910
H = 100

parser = argparse.ArgumentParser()
parser.add_argument("--prep", default="per_image")
parser.add_argument("--opt", default="adam")
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--batch", type=int, default=128)
parser.add_argument("--dropout", type=float, default=0.3)
parser.add_argument("--reg", type=float, default=1e-4)
args = parser.parse_args()

X, y, tracks = load_gtsrb("data", "train")
tr, va = track_split(y, tracks, 0.2, np.random.default_rng(S))
if args.prep == "per_image":
    F = per_image_standardize(X).reshape(len(X), -1)
    scaler = Standardizer().fit(F[tr])
else:
    F = (X.astype(np.float32) / 255).reshape(len(X), -1)
    scaler = Standardizer().fit(F[tr])
F = scaler.transform(F)

rng = np.random.default_rng(S)
model = Sequential(
    FullyConnected(3072, H, rng), BatchNorm1d(H), ReLU(), Dropout(args.dropout, rng),
    FullyConnected(H, H, rng), BatchNorm1d(H), ReLU(), FullyConnected(H, 43, rng),
)
params = list(model.params().values())
opt = Adam(params, lr=args.lr) if args.opt == "adam" else SGDMomentum(params, lr=args.lr, momentum=0.9)
start = time.time()
hist = train(model, opt, F[tr], y[tr], F[va], y[va], args.epochs, args.batch, rng,
             reg=args.reg, schedule=CosineLR(opt, args.epochs))
elapsed = time.time() - start
log_run("experiments.csv", "B1", "search", vars(args), hist["val_acc"][-1], elapsed,
        notes=f"best val {max(hist['val_acc']):.4f}")
print("final val", hist["val_acc"][-1], "best", max(hist["val_acc"]), "time", round(elapsed))
