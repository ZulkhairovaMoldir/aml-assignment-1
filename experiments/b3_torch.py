import argparse
import os
import time

import numpy as np
import torch

from nnlib.data import load_gtsrb, track_split
from nnlib.explog import log_run
from tnet import SignNet, fit, predict_logits, to_tensor_images

S = 2910

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="run")
parser.add_argument("--change", default="")
parser.add_argument("--width", type=int, default=32)
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--lr", type=float, default=0.05)
parser.add_argument("--batch", type=int, default=128)
parser.add_argument("--wd", type=float, default=5e-4)
parser.add_argument("--ls", type=float, default=0.1)
parser.add_argument("--dropout", type=float, default=0.3)
parser.add_argument("--augment", type=int, default=1)
parser.add_argument("--imbalance", default="none")
parser.add_argument("--full", type=int, default=0)
parser.add_argument("--seed", type=int, default=S)
parser.add_argument("--bench", type=int, default=0)
args = parser.parse_args()

torch.manual_seed(args.seed)
torch.set_num_threads(os.cpu_count())
dev = "cuda" if torch.cuda.is_available() else "cpu"

X, y, tracks = load_gtsrb("data", "train")
tr, va = track_split(y, tracks, 0.2, np.random.default_rng(S))
if args.full:
    tr = np.arange(len(y))
x_all = to_tensor_images(X)
y_all = torch.from_numpy(y)

counts = np.bincount(y[tr], minlength=43)
class_weights = sampler = None
if args.imbalance == "weighted_loss":
    class_weights = torch.tensor(len(tr) / (43 * counts), dtype=torch.float32)
elif args.imbalance == "oversample":
    sampler = torch.tensor(1.0 / counts[y[tr]], dtype=torch.float64)

model = SignNet(args.width, dropout=args.dropout).to(dev)
if args.bench:
    sub = tr[:args.bench]
    start = time.time()
    fit(model, x_all[sub], y_all[sub], None, None, 1, args.seed, lr=args.lr, batch_size=args.batch, verbose=False)
    per_img = (time.time() - start) / len(sub)
    print(f"{dev}: {per_img * 1000:.2f} ms/image -> epoch {per_img * len(tr):.0f} s")
    raise SystemExit

start = time.time()
hist = fit(model, x_all[tr], y_all[tr], None if args.full else x_all[va], None if args.full else y_all[va],
           args.epochs, args.seed, lr=args.lr, batch_size=args.batch, weight_decay=args.wd, label_smoothing=args.ls,
           class_weights=class_weights, sampler_weights=sampler, use_augment=bool(args.augment))
elapsed = time.time() - start
val_acc = hist["val_acc"][-1] if hist["val_acc"] else float("nan")
os.makedirs("results", exist_ok=True)
torch.save(model.state_dict(), f"results/{args.name}.pt")
log_run("experiments.csv", "B3", args.name, vars(args), val_acc, elapsed, notes=args.change)
print("final val", val_acc, "time", round(elapsed))
