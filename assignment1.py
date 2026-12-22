# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Advanced Machine Learning — Take-home assignment 1
#
# **Student:** Moldir Zulkhairova · **Student ID:** 262910
#
# **Variant:** a = 2, b = 9, c = 1, d = 0, s = 2910, hidden size H = 100 + 10·d = 100.
#
# **Discussed the work with:** nobody
#
# **AI tools:** used as described in the appendix "AI assistance" at the end of the notebook.
#
# The NumPy library lives in the package `nnlib/` next to this notebook; its full source is printed in the
# appendix "Library source" so the PDF export contains every line.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nnlib import (Adam, BatchNorm1d, CosineLR, Dropout, FullyConnected, ReLU, SGDMomentum, Sequential,
                   StepLR, softmax_with_cross_entropy)
from nnlib.data import Standardizer, load_gtsrb, per_image_standardize, random_split, track_split
from nnlib.explog import log_run
from nnlib.gradcheck import check_layer, check_model, results_table
from nnlib.train import evaluate, train

a, b, c, d = 2, 9, 1, 0
S = 1000 * a + 100 * b + 10 * c + d
H = 100 + 10 * d
LOG = "experiments.csv"
print("seed s =", S, " hidden size H =", H)

# %% [markdown]
# **Saved models.** Training all models takes about 45 minutes on a laptop CPU. Every trained model is saved to
# `results/` together with its training history and training time; when the file exists the notebook loads it
# instead of training again. Set `RETRAIN = True` (or delete `results/`) to train everything from scratch with
# the same code and seed. A run is written to `experiments.csv` only when it is actually trained.

# %%
import os
from datetime import datetime

from nnlib.checkpoint import load_model, save_model

RETRAIN = False


def train_or_load(name, model, fit):
    path = f"results/{name}.npz"
    if os.path.exists(path) and not RETRAIN:
        history, info = load_model(model, path)
        print(f"loaded {path}: trained {info['trained']}, training took {info['train_time_s']:.0f} s")
        return history, info["train_time_s"], False
    start = time.time()
    history = fit()
    elapsed = time.time() - start
    save_model(model, path, history, {"trained": datetime.now().isoformat(timespec="seconds"),
                                      "train_time_s": elapsed})
    return history, elapsed, True

# %% [markdown]
# ## Data: GTSRB
#
# Images are loaded with `torchvision.datasets.GTSRB`, resized to 32 × 32 RGB with bilinear interpolation and
# cached as a NumPy array (`nnlib/data.py`). For the training split we also keep the **track id** of every
# image: the file name `TTTTT_FFFFF.ppm` contains the track number `TTTTT` inside its class folder, so the
# pair (class, track) identifies one physical sign.

# %%
X_all, y_all, tracks_all = load_gtsrb("data", "train")
X_test_raw, y_test, _ = load_gtsrb("data", "test")
print("train:", X_all.shape, " tracks:", len(np.unique(tracks_all)), " test:", X_test_raw.shape)

counts = np.bincount(y_all, minlength=43)
print("images per class: min", counts.min(), "max", counts.max(), "ratio", counts.max() / counts.min())

fig, axes = plt.subplots(1, 2, figsize=(14, 3.5), gridspec_kw={"width_ratios": [2, 1]})
axes[0].bar(np.arange(43), counts)
axes[0].set_title("Training images per class")
axes[0].set_xlabel("class")
axes[0].set_ylabel("images")
track_sizes = pd.Series(tracks_all).value_counts()
axes[1].hist(track_sizes, bins=20)
axes[1].set_title("Frames per track")
axes[1].set_xlabel("frames")
axes[1].set_ylabel("tracks")
plt.tight_layout()
plt.show()

# %%
first_track = tracks_all[0]
frames = np.where(tracks_all == first_track)[0][::3][:10]
fig, axes = plt.subplots(1, 10, figsize=(14, 1.8))
for ax, i in zip(axes, frames):
    ax.imshow(X_all[i])
    ax.axis("off")
fig.suptitle(f"Ten frames of one track ({first_track}): nearly the same image")
plt.show()

# %% [markdown]
# ### Train/validation split by track
#
# Each track is ~30 consecutive frames of one sign, so frames of the same track are almost duplicates.
# A random split puts frames of one track on both sides, and the validation set then measures memorisation
# rather than generalisation. We split **by track**, per class (20 % of the tracks of every class go to
# validation), with `numpy.random.default_rng(s)`. For comparison we also build a random 80/20 split.

# %%
train_idx, val_idx = track_split(y_all, tracks_all, 0.2, np.random.default_rng(S))
rtrain_idx, rval_idx = random_split(len(y_all), 0.2, np.random.default_rng(S))

shared = np.intersect1d(np.unique(tracks_all[rtrain_idx]), np.unique(tracks_all[rval_idx]))
print(f"track split : {len(train_idx)} train / {len(val_idx)} val, "
      f"tracks on both sides: {len(np.intersect1d(tracks_all[train_idx], tracks_all[val_idx]))}")
print(f"random split: {len(rtrain_idx)} train / {len(rval_idx)} val, tracks on both sides: {len(shared)}")
print("every class present in track-val:", len(np.unique(y_all[val_idx])) == 43)

# %% [markdown]
# ### Preprocessing for the fully connected network
#
# Lighting varies a lot between photos, so every image is first standardised by its own mean and standard
# deviation (per-image contrast normalisation), then flattened to 3072 numbers and standardised per feature
# with statistics of the **training part only**. In the experiment log this gave a slightly better
# validation accuracy than plain scaling to [0, 1] (0.878 vs 0.874).

# %%
def prepare_fc(train_part):
    flat = per_image_standardize(X_all).reshape(len(X_all), -1)
    scaler = Standardizer().fit(flat[train_part])
    return scaler.transform(flat), scaler.transform(per_image_standardize(X_test_raw).reshape(len(X_test_raw), -1))


F_all, F_test = prepare_fc(train_idx)
print(F_all.shape, F_all.dtype, F_test.shape)

# %% [markdown]
# # B1. A neural network library from scratch in NumPy
#
# ## B1.1 Layers, loss and L2
#
# Every layer has `forward(X, train)` and `backward(d_out)`. `forward` stores what the backward pass needs;
# `backward` receives ∂L/∂(output), **adds** the gradients of its parameters into `Param.grad` and returns
# ∂L/∂(input). A `Param` holds `value`, the accumulated `grad` and a flag `decay` (whether L2 applies:
# weights yes, biases and BatchNorm parameters no).
#
# | Layer | forward | backward |
# |---|---|---|
# | `FullyConnected` | Z = XW + b | ∂W = Xᵀ G, ∂b = Σᵢ Gᵢ, ∂X = G Wᵀ |
# | `ReLU` | max(0, x) | G · [x > 0] |
# | `Dropout(p)` | inverted: X · m / (1 − p), m ~ Bernoulli(1 − p); identity in eval | G · m / (1 − p) |
# | `BatchNorm1d` | x̂ = (x − μ_B)/√(σ²_B + ε), y = γx̂ + β; running stats in eval | see below |
#
# BatchNorm backward in training mode (derived in Part A2.3), with g = ∂L/∂y · γ:
#
# ∂L/∂x = (1/N) · (1/√(σ²_B + ε)) · ( N·g − Σᵢ gᵢ − x̂ · Σᵢ gᵢx̂ᵢ ),  ∂L/∂γ = Σᵢ ∂L/∂yᵢ · x̂ᵢ,  ∂L/∂β = Σᵢ ∂L/∂yᵢ.
#
# Running statistics follow the PyTorch convention (momentum 0.1, unbiased variance) so that B3 can compare
# the two implementations directly.
#
# `softmax_with_cross_entropy` subtracts the row maximum before `exp` (log-sum-exp trick), so it never
# overflows, and returns the mean loss together with ∂L/∂z = (p − e_y)/N. L2 regularisation adds
# reg·‖W‖² to the loss and 2·reg·W to the gradient.

# %%
logits = np.array([[1000.0, 0.0, -1000.0], [1.0, 2.0, 3.0]])
loss, grad = softmax_with_cross_entropy(logits, np.array([0, 2]))
print("loss on huge logits:", loss, " gradient finite:", np.isfinite(grad).all())

# %% [markdown]
# ## B1.2 Optimisers and learning-rate schedule
#
# * `SGDMomentum`: v ← μv − α∇L, θ ← θ + v.
# * `Adam`: m ← β₁m + (1−β₁)g, v ← β₂v + (1−β₂)g², m̂ = m/(1−β₁ᵗ), v̂ = v/(1−β₂ᵗ), θ ← θ − α m̂/(√v̂ + ε).
#   Bias correction matters in the first steps: m and v start at zero, so without the division they are
#   biased towards zero.
# * Schedules `StepLR` (multiply by γ every k epochs) and `CosineLR` (cosine decay to `min_lr`); the
#   training loop calls `schedule.set_epoch(epoch)` at the start of every epoch.
#
# A quick test on the quadratic f(θ) = ½ θᵀ diag(1, 50) θ shows that both optimisers converge.

# %%
from nnlib.core import Param

for name, make in [("SGD+momentum", lambda p: SGDMomentum([p], lr=0.02, momentum=0.9)),
                   ("Adam", lambda p: Adam([p], lr=0.1))]:
    p = Param(np.array([3.0, 2.0]))
    opt = make(p)
    path = []
    for _ in range(200):
        p.grad = np.array([1.0, 50.0]) * p.value
        opt.step()
        path.append(0.5 * (p.value[0] ** 2 + 50 * p.value[1] ** 2))
    plt.semilogy(path, label=name)
plt.title("Optimisers on a quadratic f(θ) = ½(θ₁² + 50θ₂²)")
plt.xlabel("step")
plt.ylabel("f(θ)")
plt.legend()
plt.show()

demo = Adam([Param(np.zeros(1))], lr=1.0)
cos, step = CosineLR(demo, 30, 0.01), []
for e in range(30):
    cos.set_epoch(e)
    step.append(demo.lr)
demo2 = Adam([Param(np.zeros(1))], lr=1.0)
st, step2 = StepLR(demo2, 10, 0.3), []
for e in range(30):
    st.set_epoch(e)
    step2.append(demo2.lr)
plt.plot(step, label="CosineLR")
plt.plot(step2, label="StepLR(10, 0.3)")
plt.title("Learning-rate schedules (base lr = 1)")
plt.xlabel("epoch")
plt.ylabel("lr multiplier")
plt.legend()
plt.show()

# %% [markdown]
# ## B1.3 Gradient checks
#
# The numerical gradient is the central difference (f(θ + ε) − f(θ − ε)) / 2ε with ε = 10⁻⁵ in float64.
# For a layer we check the scalar f = Σ forward(X) · D with a random upstream gradient D, so that every
# output contributes. The relative error is |a − n| / max(|a|, |n|).
#
# **Which gradients count as "close to zero".** The central difference has a rounding error of about
# ε_machine · |f| / ε ≈ 10⁻¹⁶ / 10⁻⁵ = 10⁻¹¹. A true gradient of size 10⁻⁶ therefore cannot be measured
# to better than ~10⁻⁵ relative precision, whatever the code does. Entries with max(|a|, |n|) < 10⁻⁵ are
# reported separately by their absolute error (`max_abs_error_near_zero`).
#
# Dropout is checked with a **frozen mask** (`freeze = True`): otherwise every call to `forward` draws a
# new mask and f is not a deterministic function.

# %%
rng = np.random.default_rng(S)
f64 = np.float64
Xg = rng.standard_normal((8, 6))
dropout_layer = Dropout(0.5, rng)
dropout_layer.freeze = True
layers_to_check = {
    "FullyConnected": FullyConnected(6, 5, rng, f64),
    "ReLU": ReLU(),
    "Dropout (fixed mask)": dropout_layer,
    "BatchNorm1d (train mode)": BatchNorm1d(6, dtype=f64),
}
rows = []
for lname, layer in layers_to_check.items():
    for pname, r in check_layer(layer, Xg.copy(), rng).items():
        rows.append({"layer": lname, "gradient of": pname, **r})

z = rng.standard_normal((7, 5))
t = rng.integers(0, 5, 7)
_, analytic = softmax_with_cross_entropy(z, t)
from nnlib.gradcheck import compare, numeric_gradient

numeric = numeric_gradient(lambda: softmax_with_cross_entropy(z, t)[0], z)
rows.append({"layer": "softmax_with_cross_entropy", "gradient of": "logits",
             **compare(analytic, numeric, list(np.ndindex(z.shape)))})
layer_checks = pd.DataFrame(rows)
layer_checks["passed"] = layer_checks["max_rel_error"] < 1e-5
layer_checks

# %% [markdown]
# **Full model.** The same architecture as in B1.5 (FC → BN → ReLU → Dropout → FC → BN → ReLU → FC),
# smaller so that every entry can be checked, with L2 regularisation switched on and the dropout mask frozen.

# %%
rng = np.random.default_rng(S)
small_drop = Dropout(0.3, rng)
small_drop.freeze = True
small = Sequential(FullyConnected(12, 7, rng, f64), BatchNorm1d(7, dtype=f64), ReLU(), small_drop,
                   FullyConnected(7, 7, rng, f64), BatchNorm1d(7, dtype=f64), ReLU(),
                   FullyConnected(7, 5, rng, f64))
Xs = rng.standard_normal((10, 12))
ys = rng.integers(0, 5, 10)
model_checks = pd.DataFrame(results_table(check_model(small, Xs, ys, 1e-3, rng)))
model_checks

# %% [markdown]
# And the real B1.5 network (3072 → 100 → 100 → 43) on a batch of 64 GTSRB images, in float64. Here a random
# sample of 40 entries per parameter is checked, because a full check of the 307 200 first-layer weights
# would need 614 400 forward passes.

# %%
rng = np.random.default_rng(S)
big_drop = Dropout(0.3, rng)
big_drop.freeze = True
real_net = Sequential(FullyConnected(3072, H, rng, f64), BatchNorm1d(H, dtype=f64), ReLU(), big_drop,
                      FullyConnected(H, H, rng, f64), BatchNorm1d(H, dtype=f64), ReLU(),
                      FullyConnected(H, 43, rng, f64))
batch = train_idx[:64]
real_checks = pd.DataFrame(results_table(
    check_model(real_net, F_all[batch].astype(f64), y_all[batch], 1e-4, rng, max_entries=40)))
real_checks

# %% [markdown]
# ### Parameters whose gradient is exactly zero
#
# In both tables the biases `0.FullyConnected.b` and `4.FullyConnected.b` have *every* entry near zero.
# Let us look at the actual values on a real batch:

# %%
real_net.loss_and_grad(F_all[batch].astype(f64), y_all[batch], 1e-4)
for name, p in real_net.params().items():
    print(f"{name:24s} max |grad| = {np.abs(p.grad).max():.2e}")

# %% [markdown]
# The biases of the two fully connected layers that are **followed by BatchNorm** have gradient zero
# (up to rounding, ~10⁻¹⁷). The reason: BatchNorm subtracts the batch mean, so adding a constant b to one
# feature of every sample shifts μ_B by exactly b and x − μ_B does not change. The loss does not depend
# on b, hence ∂L/∂b = 0.
#
# The same follows from the backward formula: ∂L/∂b = Σᵢ ∂L/∂xᵢ, and summing the BatchNorm input gradient over
# the batch gives (1/N)(1/σ)(N Σg − N Σg − Σx̂ · Σgx̂) = 0 because Σᵢ x̂ᵢ = 0. These biases are redundant
# (BN's β plays their role), which is why PyTorch code often uses `Linear(..., bias=False)` before BatchNorm.
# The last layer's bias has a non-zero gradient because no BatchNorm follows it.

# %%
bn = BatchNorm1d(5, dtype=f64)
bn.forward(np.random.default_rng(S).standard_normal((16, 5)), train=True)
dx = bn.backward(np.random.default_rng(S + 1).standard_normal((16, 5)))
print("sum over the batch of dL/dx for BatchNorm:", dx.sum(axis=0))

# %% [markdown]
# ## B1.4 Overfitting 32 images
#
# Dropout off (p = 0), Adam with a large learning rate 10⁻², full batch of 32 images, 20 epochs
# (one step per epoch).

# %%
rng = np.random.default_rng(S)
tiny = rng.choice(train_idx, 32, replace=False)
over = Sequential(FullyConnected(3072, H, rng), BatchNorm1d(H), ReLU(), Dropout(0.0, rng),
                  FullyConnected(H, H, rng), BatchNorm1d(H), ReLU(), FullyConnected(H, 43, rng))
opt = Adam(list(over.params().values()), lr=1e-2)
over_hist = []
for epoch in range(20):
    loss, logits = over.loss_and_grad(F_all[tiny], y_all[tiny])
    opt.step()
    over_hist.append((loss, (logits.argmax(1) == y_all[tiny]).mean()))
    print(f"epoch {epoch + 1:2d}  loss {loss:.4f}  train acc {over_hist[-1][1]:.3f}")
print("accuracy in eval mode:", (over.predict(F_all[tiny]) == y_all[tiny]).mean())

# %% [markdown]
# **Why this test is useful.** A network with ~320 000 parameters can memorise 32 examples, so the training
# loss must go to ~0 and accuracy to 100 %. If it does not, something is broken in the pipeline itself: a sign
# error in a backward pass, an optimiser that does not update parameters, labels shuffled against images,
# a learning rate that is far off, BatchNorm running statistics used in training mode, and so on.
# It is a cheap test (seconds instead of a full training run) that separates *bugs* from *modelling
# problems*. Passing it does not prove the model generalises; it only proves it can learn.

# %% [markdown]
# ## B1.5 Training the network FC(H) → BN → ReLU → Dropout → FC(H) → BN → ReLU → FC(43)
#
# Hyper-parameters were chosen on the track validation split (see `experiments.csv`, runs `B1/search`):
# Adam, lr 10⁻³ with cosine decay, batch 128, dropout 0.5, L2 10⁻⁴, 30 epochs. Logged runs: Adam + dropout 0.3,
# 20 epochs → 0.878; SGD with momentum 0.9 (lr 0.05) → 0.879; Adam + dropout 0.5, 30 epochs → 0.883.

# %%
def make_b1_net(rng, dropout=0.3):
    return Sequential(FullyConnected(3072, H, rng), BatchNorm1d(H), ReLU(), Dropout(dropout, rng),
                      FullyConnected(H, H, rng), BatchNorm1d(H), ReLU(), FullyConnected(H, 43, rng))


B1_CONFIG = {"opt": "adam", "lr": 1e-3, "schedule": "cosine", "epochs": 30, "batch": 128,
             "dropout": 0.5, "reg": 1e-4, "prep": "per_image+standardize"}

rng = np.random.default_rng(S)
b1_net = make_b1_net(rng, B1_CONFIG["dropout"])
opt = Adam(list(b1_net.params().values()), lr=B1_CONFIG["lr"])
b1_hist, b1_time, b1_trained = train_or_load(
    "b1_fc", b1_net,
    lambda: train(b1_net, opt, F_all[train_idx], y_all[train_idx], F_all[val_idx], y_all[val_idx],
                  B1_CONFIG["epochs"], B1_CONFIG["batch"], rng, reg=B1_CONFIG["reg"],
                  schedule=CosineLR(opt, B1_CONFIG["epochs"])))

# %%
epochs = np.arange(1, len(b1_hist["train_loss"]) + 1)
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(epochs, b1_hist["train_loss"], label="train (with dropout)")
axes[0].plot(epochs, b1_hist["val_loss"], label="validation (track split)")
axes[0].set_title("B1 network: cross-entropy loss")
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("loss")
axes[0].legend()
axes[1].plot(epochs, b1_hist["train_acc"], label="train (with dropout)")
axes[1].plot(epochs, b1_hist["val_acc"], label="validation (track split)")
axes[1].set_title("B1 network: accuracy")
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("accuracy")
axes[1].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Final result on the test set

# %%
_, b1_test_acc = evaluate(b1_net, F_test, y_test)
print(f"validation accuracy: {b1_hist['val_acc'][-1]:.4f}")
print(f"TEST accuracy:       {b1_test_acc:.4f}  (target 0.82)")
if b1_trained:
    log_run(LOG, "B1", "final", B1_CONFIG, b1_hist["val_acc"][-1], b1_time, test_acc=b1_test_acc)

# %% [markdown]
# ## Random split vs track split: how big is the gap?
#
# The same network and hyper-parameters are trained on the random 80/20 split. Both models are then
# evaluated on their own validation set and on the test set (final numbers only).

# %%
F_rand, F_test_rand = prepare_fc(rtrain_idx)
rng = np.random.default_rng(S)
rand_net = make_b1_net(rng, B1_CONFIG["dropout"])
opt = Adam(list(rand_net.params().values()), lr=B1_CONFIG["lr"])
rand_hist, rand_time, rand_trained = train_or_load(
    "b1_fc_random_split", rand_net,
    lambda: train(rand_net, opt, F_rand[rtrain_idx], y_all[rtrain_idx], F_rand[rval_idx], y_all[rval_idx],
                  B1_CONFIG["epochs"], B1_CONFIG["batch"], rng, reg=B1_CONFIG["reg"],
                  schedule=CosineLR(opt, B1_CONFIG["epochs"]), verbose=False))
_, rand_test_acc = evaluate(rand_net, F_test_rand, y_test)
if rand_trained:
    log_run(LOG, "B1", "random_split", B1_CONFIG, rand_hist["val_acc"][-1], rand_time, test_acc=rand_test_acc)

gap = pd.DataFrame([
    {"split": "random", "validation acc": rand_hist["val_acc"][-1], "test acc": rand_test_acc},
    {"split": "by track", "validation acc": b1_hist["val_acc"][-1], "test acc": b1_test_acc},
])
gap["validation − test"] = gap["validation acc"] - gap["test acc"]
gap

# %%
plt.plot(epochs, rand_hist["val_acc"], label="random split: validation")
plt.plot(epochs, b1_hist["val_acc"], label="track split: validation")
plt.axhline(rand_test_acc, ls="--", color="C0", alpha=0.6, label="random split: test")
plt.axhline(b1_test_acc, ls="--", color="C1", alpha=0.6, label="track split: test")
plt.title("Validation accuracy is over-optimistic with a random split")
plt.xlabel("epoch")
plt.ylabel("accuracy")
plt.legend()
plt.show()

# %% [markdown]
# **Conclusion B1.** The model achieved 87.30% accuracy on the test set, which is higher than the required 82%.
# The validation accuracy was 88.33%. With a random split, the validation result was much higher (97.39%) than the
# test result (87.79%). This happened because similar images from the same track could appear in both training and
# validation sets. With a track split, the results were closer, so the evaluation was more realistic. During
# training, the model learned well, but there was a small difference between training and validation accuracy,
# which shows some overfitting. Dropout, L2 and BatchNorm helped control this problem. All gradient checks passed,
# and the model learned all 32 training images with 100% accuracy by the fourth epoch. However, the FC network
# does not understand the position of pixels in an image, so it has difficulty recognizing signs when they are
# slightly shifted. This is one of the reasons why the CNN model in B2 achieved better accuracy (about 95%).

# %% [markdown]
# # B2. Convolutions from scratch
#
# ## B2.1 Conv2d with im2col, MaxPool2d
#
# **im2col.** For every output position (n, oy, ox) the receptive field — a C × kh × kw patch of the padded
# input — is copied into one row of a matrix `cols` of shape (N·OH·OW, kh·kw·C). The convolution then
# becomes a single matrix product `cols @ Wᵀ + b`, where W is reshaped to (F, kh·kw·C); this is the
# "convolution as a fully connected layer" picture from lecture 2 (slide 59 of the second part).
# The copy is done with **one strided slice per kernel offset** (i, j): `Xp[:, i : i + S·OH : S, j : j + S·OW : S, :]`
# takes the pixel at offset (i, j) of every window at once. So the only Python loop runs over the kh·kw = 9
# kernel offsets, never over pixels or images. Output size: OH = (H + 2P − kh) / S + 1.
#
# **Backward** is the backward pass of that fully connected layer, ∂W = Gᵀ·cols, ∂b = Σ G,
# ∂cols = G·W, followed by **col2im**: each row of ∂cols is added back to the input pixels it was copied
# from (the same strided slices, now with `+=`, because overlapping windows share pixels).
#
# The arrays are kept in channels-last (NHWC) order inside im2col/col2im: then the C values of one pixel are
# contiguous in memory. The first version used NCHW there, and its backward pass was much slower, because
# `col2im` then added into memory with large strides.
#
# **MaxPool2d** stacks the k·k shifted views of the input, takes `argmax` over them and remembers it; backward
# sends the upstream gradient only to the position of the maximum. **BatchNorm2d** is BatchNorm with
# statistics per channel over (N, H, W).

# %%
from nnlib import BatchNorm2d, Conv2d, Flatten, MaxPool2d
from nnlib.conv import output_size

rng = np.random.default_rng(S)
Xc = rng.standard_normal((2, 3, 7, 6))
rows = []
for k, st, pad in [(3, 1, 0), (3, 1, 1), (3, 2, 1), (3, 2, 0), (5, 2, 2)]:
    layer = Conv2d(3, 4, k, rng, stride=st, padding=pad, dtype=f64)
    for pname, r in check_layer(layer, Xc.copy(), rng).items():
        rows.append({"layer": f"Conv2d k={k} stride={st} pad={pad}", "gradient of": pname, **r})
for k, st in [(2, 2), (3, 2)]:
    for pname, r in check_layer(MaxPool2d(k, st), Xc.copy(), rng).items():
        rows.append({"layer": f"MaxPool2d k={k} stride={st}", "gradient of": pname, **r})
for pname, r in check_layer(BatchNorm2d(3, dtype=f64), Xc.copy(), rng).items():
    rows.append({"layer": "BatchNorm2d (train mode)", "gradient of": pname, **r})
conv_checks = pd.DataFrame(rows)
conv_checks["passed"] = conv_checks["max_rel_error"] < 1e-5
conv_checks[["layer", "gradient of", "checked", "max_rel_error", "passed"]]

# %% [markdown]
# ## B2.2 Comparison with `torch.nn.functional.conv2d`
#
# Random input, weights, bias and upstream gradient in float64; our forward/backward against PyTorch's
# output and autograd gradients. The largest absolute difference must be below 10⁻⁶.

# %%
import torch
import torch.nn.functional as TF

rng = np.random.default_rng(S)
rows = []
for k, st, pad in [(3, 1, 1), (3, 2, 1), (5, 2, 2), (1, 1, 0), (3, 1, 0)]:
    X = rng.standard_normal((4, 3, 11, 9))
    conv = Conv2d(3, 5, k, rng, stride=st, padding=pad, dtype=f64)
    conv.b.value = rng.standard_normal(5)
    out = conv.forward(X)
    D = rng.standard_normal(out.shape)
    dX = conv.backward(D)
    Xt = torch.tensor(X, requires_grad=True)
    Wt = torch.tensor(conv.W.value, requires_grad=True)
    bt = torch.tensor(conv.b.value, requires_grad=True)
    out_t = TF.conv2d(Xt, Wt, bt, stride=st, padding=pad)
    (out_t * torch.tensor(D)).sum().backward()
    rows.append({"kernel": k, "stride": st, "padding": pad, "output shape": tuple(out.shape),
                 "max |Δ output|": np.abs(out - out_t.detach().numpy()).max(),
                 "max |Δ dX|": np.abs(dX - Xt.grad.numpy()).max(),
                 "max |Δ dW|": np.abs(conv.W.grad - Wt.grad.numpy()).max(),
                 "max |Δ db|": np.abs(conv.b.grad - bt.grad.numpy()).max()})
torch_cmp = pd.DataFrame(rows)
torch_cmp["passed (< 1e-6)"] = torch_cmp.filter(like="max").max(axis=1) < 1e-6
torch_cmp

# %% [markdown]
# ## B2.3 A CNN trained with our library
#
# **Augmentation (NumPy, `nnlib/augment.py`)**, applied to every training batch on the fly:
#
# * random shift by up to ±2 pixels (edge padding + random crop) — the sign is not always centred;
# * random gamma in [0.7, 1.4] — over- and under-exposed photos;
# * random per-channel gain ±10 % — colour casts of different cameras and lighting.
#
# Then every image is standardised by its own mean and std (as in B1). **No horizontal flips**: flipping
# turns "turn left" into "turn right" and "keep left" into "keep right", so it would create wrong labels.
# Plain brightness/contrast changes are also not used, because per-image standardisation removes them anyway.

# %%
from nnlib.augment import augment_batch

X01_all = (X_all.astype(np.float32) / 255).transpose(0, 3, 1, 2)
X01_test = (X_test_raw.astype(np.float32) / 255).transpose(0, 3, 1, 2)
demo_idx = np.random.default_rng(S).choice(train_idx, 8, replace=False)
aug = augment_batch(X01_all[demo_idx], np.random.default_rng(S))
fig, axes = plt.subplots(2, 8, figsize=(14, 3.8))
for col, i in enumerate(demo_idx):
    axes[0, col].imshow(X_all[i])
    shown = aug[col].transpose(1, 2, 0)
    axes[1, col].imshow((shown - shown.min()) / (shown.max() - shown.min()))
    axes[0, col].axis("off")
    axes[1, col].axis("off")
axes[0, 0].set_title("original", loc="left")
axes[1, 0].set_title("augmented + standardised", loc="left")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Architecture** (channels × size): input 3 × 32 × 32 →
# [Conv 3×3, 32 → BN → ReLU → MaxPool 2] → 32 × 16 × 16 →
# [Conv 3×3, 64 → BN → ReLU → MaxPool 2] → 64 × 8 × 8 →
# [Conv 3×3, 128 → BN → ReLU → MaxPool 2] → 128 × 4 × 4 →
# Flatten 2048 → FC 128 → BN → ReLU → Dropout 0.5 → FC 43.
#
# Speed was measured with `experiments/b2_cnn.py --bench` (runs `B2/benchmark` in `experiments.csv`): a version
# with a second 32-channel convolution at full resolution needs ~135 s per epoch, this one ~86 s. Both are under
# the 3-minute limit; the smaller one reached 0.959 validation accuracy in 10 epochs (run `B2/search`), so it was
# kept. The actual epoch times of the run below are plotted after training.
# Training: Adam, lr 2·10⁻³ with cosine decay, batch 128, L2 10⁻⁴, 10 epochs, track split as in B1.

# %%
def make_cnn(rng):
    return Sequential(
        Conv2d(3, 32, 3, rng, padding=1), BatchNorm2d(32), ReLU(), MaxPool2d(2),
        Conv2d(32, 64, 3, rng, padding=1), BatchNorm2d(64), ReLU(), MaxPool2d(2),
        Conv2d(64, 128, 3, rng, padding=1), BatchNorm2d(128), ReLU(), MaxPool2d(2),
        Flatten(), FullyConnected(128 * 4 * 4, 128, rng), BatchNorm1d(128), ReLU(), Dropout(0.5, rng),
        FullyConnected(128, 43, rng),
    )


B2_CONFIG = {"arch": "c32-p-c64-p-c128-p-fc128", "opt": "adam", "lr": 2e-3, "schedule": "cosine",
             "epochs": 10, "batch": 128, "reg": 1e-4, "dropout": 0.5,
             "augment": "shift2+gamma+channel_gain"}

X_val_cnn = per_image_standardize(X01_all[val_idx])
X_test_cnn = per_image_standardize(X01_test)
rng = np.random.default_rng(S)
cnn = make_cnn(rng)
opt = Adam(list(cnn.params().values()), lr=B2_CONFIG["lr"])
cnn_hist, cnn_time, cnn_trained = train_or_load(
    "b2_cnn", cnn,
    lambda: train(cnn, opt, X01_all[train_idx], y_all[train_idx], X_val_cnn, y_all[val_idx],
                  B2_CONFIG["epochs"], B2_CONFIG["batch"], rng, reg=B2_CONFIG["reg"],
                  schedule=CosineLR(opt, B2_CONFIG["epochs"]), augment=augment_batch))
print(f"longest epoch: {max(cnn_hist['epoch_time']):.0f} s (limit 180 s)")

# %%
ep = np.arange(1, len(cnn_hist["train_loss"]) + 1)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].plot(ep, cnn_hist["train_loss"], label="train (augmented, dropout)")
axes[0].plot(ep, cnn_hist["val_loss"], label="validation")
axes[0].set_title("NumPy CNN: loss")
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("cross-entropy")
axes[0].legend()
axes[1].plot(ep, cnn_hist["train_acc"], label="train (augmented, dropout)")
axes[1].plot(ep, cnn_hist["val_acc"], label="validation")
axes[1].set_title("NumPy CNN: accuracy")
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("accuracy")
axes[1].legend()
axes[2].bar(ep, cnn_hist["epoch_time"], label="epoch time")
axes[2].axhline(180, color="red", ls="--", label="3-minute limit")
axes[2].set_title("Time per training epoch")
axes[2].set_xlabel("epoch")
axes[2].set_ylabel("seconds")
axes[2].legend()
plt.tight_layout()
plt.show()

# %%
_, cnn_test_acc = evaluate(cnn, X_test_cnn, y_test, batch_size=512)
print(f"validation accuracy: {cnn_hist['val_acc'][-1]:.4f}")
print(f"TEST accuracy:       {cnn_test_acc:.4f}  (target 0.90)")
if cnn_trained:
    log_run(LOG, "B2", "final", B2_CONFIG, cnn_hist["val_acc"][-1], cnn_time, test_acc=cnn_test_acc,
            notes=f"max epoch {max(cnn_hist['epoch_time']):.0f}s")

# %% [markdown]
# **Conclusion B2.** Conv2d, MaxPool2d and BatchNorm2d passed the gradient check. The convolution result was
# almost the same as PyTorch's built-in function. Each epoch took 86–92 seconds, which is below the 180-second
# limit. I removed one convolutional layer because the first version was too slow. The final CNN uses 32, 64 and
# 128 channels with data augmentation. It achieved 95.87% validation accuracy and 94.97% test accuracy, which is
# above the required 90%. CNN performed about 7.7 percentage points better than the FC network because it can
# recognize local image features and handle small image shifts.

# %% [markdown]
# # B3. PyTorch and cross-checking
#
# ## B3.1 The B1 network in PyTorch
#
# `nnlib/torch_bridge.py` builds `nn.Sequential(Linear, BatchNorm1d, ReLU, Dropout, Linear, BatchNorm1d, ReLU,
# Linear)` in float64 and copies every NumPy parameter into it (our W is (n_in, n_out), `nn.Linear.weight` is
# (n_out, n_in), so it is transposed). Dropout in PyTorch draws its own mask, so it is replaced by a module that
# multiplies by **the same mask** our NumPy layer used (already divided by 1 − p). Both networks run in
# training mode, so BatchNorm uses batch statistics. We compare logits, loss, ∂L/∂X and all parameter gradients.

# %%
from nnlib.torch_bridge import numpy_grad_to_torch_layout, torch_copy_of

rng = np.random.default_rng(S)
bridge_drop = Dropout(0.5, rng)
bridge_drop.freeze = True
np_net = Sequential(FullyConnected(3072, H, rng, f64), BatchNorm1d(H, dtype=f64), ReLU(), bridge_drop,
                    FullyConnected(H, H, rng, f64), BatchNorm1d(H, dtype=f64), ReLU(), FullyConnected(H, 43, rng, f64))
Xb = F_all[train_idx[:64]].astype(f64)
yb = y_all[train_idx[:64]]

np_net.zero_grad()
np_logits = np_net.forward(Xb, train=True)
np_loss, d_logits = softmax_with_cross_entropy(np_logits, yb)
np_dX = np_net.backward(d_logits)

t_net = torch_copy_of(np_net, bridge_drop.mask)
t_net.train()
Xt = torch.from_numpy(Xb.copy()).requires_grad_(True)
t_logits = t_net(Xt)
t_loss = TF.cross_entropy(t_logits, torch.from_numpy(yb))
t_loss.backward()

rows = [{"quantity": "logits", "max |NumPy − PyTorch|": np.abs(np_logits - t_logits.detach().numpy()).max()},
        {"quantity": "loss", "max |NumPy − PyTorch|": abs(np_loss - t_loss.item())},
        {"quantity": "dL/dX", "max |NumPy − PyTorch|": np.abs(np_dX - Xt.grad.numpy()).max()}]
for (name, p), g in zip(t_net.named_parameters(), numpy_grad_to_torch_layout(np_net)):
    rows.append({"quantity": f"grad {name}", "max |NumPy − PyTorch|": np.abs(p.grad.numpy() - g).max()})
bridge = pd.DataFrame(rows)
bridge["passed (< 1e-6)"] = bridge["max |NumPy − PyTorch|"] < 1e-6
bridge

# %% [markdown]
# ## B3.2 The best PyTorch model
#
# Code: `tnet/models.py`, `tnet/train.py`; experiments: `experiments/b3_torch.py`. Everything is trained from
# scratch with seed s on the training part of the track split and selected on the track validation set.
#
# * **SignNet** — a small VGG-style network: three blocks of two 3 × 3 convolutions (32, 64, 128 channels) with
#   BatchNorm and ReLU, each followed by 2 × 2 max-pooling, then Dropout → FC 256 → BN → ReLU → Dropout → FC 43.
# * **Augmentation on the fly** (`tnet.augment`, done on tensors with `affine_grid` / `grid_sample`): random
#   rotation ±12°, scale 0.9–1.1, shift ±10 %, gamma 0.7–1.4, per-channel gain ±10 %; then per-image
#   standardisation. Again no flips.
# * **Training:** SGD with Nesterov momentum 0.9, weight decay 5·10⁻⁴, one-cycle learning rate (peak 0.05),
#   label smoothing 0.1, batch 128, 20 epochs.
#
# Models are trained by `experiments/b3_torch.py` and saved to `results/<name>.pt`. The function below loads a
# saved model, or trains it with exactly the same code and seed if the file is missing, so the notebook still runs
# from top to bottom on a fresh checkout (about 10 minutes per model on a laptop CPU).

# %%
from tnet import CLASS_NAMES, SignNet, fit, predict_logits, summary, to_tensor_images, top_confusions
torch.manual_seed(S)
x_train_t = to_tensor_images(X_all)
y_train_t = torch.from_numpy(y_all)
x_test_t = to_tensor_images(X_test_raw)
train_counts = np.bincount(y_all[train_idx], minlength=43)


def get_model(name, imbalance="none", epochs=20, augment=True):
    model = SignNet(32, dropout=0.3)
    path = f"results/{name}.pt"
    if os.path.exists(path) and not RETRAIN:
        model.load_state_dict(torch.load(path))
        return model
    torch.manual_seed(S)
    model = SignNet(32, dropout=0.3)
    weights = sampler = None
    if imbalance == "weighted_loss":
        weights = torch.tensor(len(train_idx) / (43 * train_counts), dtype=torch.float32)
    elif imbalance == "oversample":
        sampler = torch.tensor(1.0 / train_counts[y_all[train_idx]], dtype=torch.float64)
    start = time.time()
    hist = fit(model, x_train_t[train_idx], y_train_t[train_idx], x_train_t[val_idx], y_train_t[val_idx],
               epochs, S, lr=0.05, class_weights=weights, sampler_weights=sampler, use_augment=augment)
    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), path)
    log_run(LOG, "B3", name, {"imbalance": imbalance, "epochs": epochs, "augment": augment},
            hist["val_acc"][-1], time.time() - start, notes="trained from the notebook")
    return model


def val_accuracy(model):
    return (predict_logits(model, x_train_t[val_idx]).argmax(1).numpy() == y_all[val_idx]).mean()


print("parameters:", sum(p.numel() for p in SignNet(32).parameters()))

# %% [markdown]
# **Table of experiments** (all B3 runs from `experiments.csv`):

# %%
log = pd.read_csv(LOG)
b3_log = log[log["part"] == "B3"].copy()
b3_log["change"] = b3_log["notes"]
b3_log[["date", "run", "change", "val_acc", "train_time_s"]].rename(
    columns={"run": "model", "val_acc": "validation acc", "train_time_s": "time, s"})

# %% [markdown]
# ### Choosing the final model on the validation set
#
# The single models are almost indistinguishable on validation (a difference of a few images out of 5 280).
# A committee — averaging the softmax probabilities of several independently trained networks, as in the best
# entry of the official benchmark — usually reduces the variance of the prediction. We compare the three
# augmented models and their committee by validation accuracy and balanced accuracy (mean per-class recall),
# because classes are imbalanced.

# %%
committee_names = {"base_w32": "none", "weighted_w32": "weighted_loss", "oversample_w32": "oversample"}
committee = {name: get_model(name, imb) for name, imb in committee_names.items()}
val_probs = {name: predict_logits(m, x_train_t[val_idx]).softmax(1) for name, m in committee.items()}
val_probs["committee of 3"] = sum(val_probs[name] for name in committee_names)

rows = []
for name, prob in val_probs.items():
    s_val = summary(y_all[val_idx], prob.argmax(1).numpy(), train_counts)
    rows.append({"model": name, "validation acc": s_val["accuracy"],
                 "validation balanced acc": s_val["balanced_accuracy"],
                 "validation errors": int((prob.argmax(1).numpy() != y_all[val_idx]).sum())})
selection = pd.DataFrame(rows)
selection

# %% [markdown]
# The committee has the highest validation accuracy and balanced accuracy, so it is the final B3.2 model.
#
# **Disclosure.** In an earlier version of this notebook the single baseline model `base_w32` was taken as the
# final model and its test accuracy was computed (0.9865, logged as `B3/final_test` in `experiments.csv`). The
# committee was then chosen by the validation comparison above; its test accuracy is computed once, below.

# %%
test_probs = sum(predict_logits(m, x_test_t).softmax(1) for m in committee.values())
test_pred_final = test_probs.argmax(1).numpy()
final_test_acc = (test_pred_final == y_test).mean()
final_val_acc = selection.loc[selection["model"] == "committee of 3", "validation acc"].item()
print(f"validation accuracy: {final_val_acc:.4f}")
print(f"TEST accuracy:       {final_test_acc:.4f}  (target 0.9885, human 0.9884)")
if not (log["run"] == "final_test_committee").any():
    log_run(LOG, "B3", "final_test_committee", {"models": list(committee_names)}, final_val_acc, 0.0,
            test_acc=final_test_acc, notes="committee of 3, mean of softmax probabilities")

# %% [markdown]
# ## B3.3 Class imbalance
#
# Two standard remedies, both trained with the same seed and settings as the baseline:
#
# * **class-weighted loss**: class c gets weight n / (K · n_c), so every class contributes equally to the loss;
# * **oversampling**: every epoch draws n training images with replacement, an image of class c with probability
#   ∝ 1 / n_c, so the batches are balanced on average.
#
# "Rarest" = 5 classes with the fewest training images; "weakest" = 5 classes with the lowest test recall of the
# baseline model (the same 5 classes are then shown for all three models).

# %%
variants = {"none (baseline)": "base_w32", "class-weighted loss": "weighted_w32", "oversampling": "oversample_w32"}
preds = {label: predict_logits(committee[name], x_test_t).argmax(1).numpy() for label, name in variants.items()}
base_sum = summary(y_test, preds["none (baseline)"], train_counts)
rarest, weakest = base_sum["rarest"], base_sum["weakest"]

rows = []
for label, pred in preds.items():
    s = summary(y_test, pred, train_counts)
    recall = s["recall"]
    rows.append({"imbalance handling": label, "test accuracy": s["accuracy"],
                 "balanced accuracy": s["balanced_accuracy"],
                 "mean recall, 5 rarest": recall[rarest].mean(), "mean recall, 5 weakest": recall[weakest].mean()})
pd.DataFrame(rows)

# %%
detail = pd.DataFrame({
    "class": list(rarest) + list(weakest),
    "group": ["rarest"] * 5 + ["weakest"] * 5,
    "name": [CLASS_NAMES[c] for c in list(rarest) + list(weakest)],
    "train images": train_counts[list(rarest) + list(weakest)],
})
for label, pred in preds.items():
    detail[f"recall: {label}"] = summary(y_test, pred, train_counts)["recall"][detail["class"]]
detail

# %%
recall_base = base_sum["recall"]
plt.figure(figsize=(7, 4.5))
plt.scatter(train_counts, recall_base)
for c in set(rarest) | set(weakest):
    plt.annotate(str(c), (train_counts[c], recall_base[c]), textcoords="offset points", xytext=(4, 4))
plt.xscale("log")
plt.title("Per-class test recall vs number of training images (baseline)")
plt.xlabel("training images of the class (log scale)")
plt.ylabel("test recall")
plt.show()
print("correlation between log(train images) and recall:",
      np.corrcoef(np.log(train_counts), recall_base)[0, 1].round(3))

# %% [markdown]
# The confusion matrix and the confusions below are for the **final model** (the committee).

# %%
final_sum = summary(y_test, test_pred_final, train_counts)
cm = final_sum["cm"]
plt.figure(figsize=(10, 8.5))
plt.imshow(np.log1p(cm), cmap="viridis")
plt.colorbar(label="log(1 + count)")
plt.title("Confusion matrix of the final model on the test set (log scale)")
plt.xlabel("predicted class")
plt.ylabel("true class")
plt.xticks(range(0, 43, 2))
plt.yticks(range(0, 43, 2))
plt.show()

# %%
confusions = top_confusions(cm, k=2)
for true_c, pred_c, count in confusions:
    wrong = np.where((y_test == true_c) & (test_pred_final == pred_c))[0][:10]
    fig, axes = plt.subplots(1, 11, figsize=(16, 1.9))
    ref = np.where(y_all == pred_c)[0][15]
    axes[0].imshow(X_all[ref])
    axes[0].set_title(f"a real {pred_c}", fontsize=8)
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes[1:], wrong):
        ax.imshow(X_test_raw[i])
    fig.suptitle(f"true {true_c} '{CLASS_NAMES[true_c]}' predicted as {pred_c} '{CLASS_NAMES[pred_c]}' "
                 f"({count} test images)", fontsize=10)
    plt.show()

# %% [markdown]
# **Conclusion B3.** The PyTorch version of the B1 network gave almost the same results as the NumPy version, with
# a difference of about 1e-15. I tested different training methods. The base model achieved 99.75% validation
# accuracy, while the committee of three models achieved 99.79%. On the test set, the base model reached only
# 98.65%, so I chose the committee as the final model. It achieved 99.24%, which is above human performance
# (98.84%). Weighted loss and oversampling helped the model recognize rare classes better. However, rare classes
# were not always the hardest to recognize: the correlation between class size and recall was only 0.2. Some
# mistakes happened because signs looked similar. For example, classes 11 and 30 were confused 29 times because
# both signs are red triangles with small pictures inside. Classes 3 and 5 were confused 9 times because their
# speed limit numbers look similar. Blurry, dark and small images also made recognition more difficult.

# %% [markdown]
# # B4. Geometry of ReLU networks
#
# ## B4.1 Training ReLU MLPs on two moons
#
# `make_moons(n_samples=1000, noise=0.2, random_state=s)`, 70 % for training and 30 % held out. The networks are
# built with our NumPy library in float64: one hidden layer of width 8, 32 or 128, and two hidden layers of
# width 16; ReLU after every hidden layer, 2 outputs with softmax cross-entropy, He initialisation (biases start
# at zero), Adam with lr 0.01, batch 32, 300 epochs.

# %%
from sklearn.datasets import make_moons

from nnlib.geometry import activation_patterns, affine_map, make_grid, max_regions_one_layer, region_ids

X_moons, y_moons = make_moons(n_samples=1000, noise=0.2, random_state=S)
perm = np.random.default_rng(S).permutation(len(X_moons))
m_train, m_test = perm[:700], perm[700:]
grid, gx, gy = make_grid((-2.0, 3.0), (-1.5, 2.0), 400)

ARCHS = {"1 × 8": (8,), "1 × 32": (32,), "1 × 128": (128,), "2 × 16": (16, 16)}
TRACK = [0, 1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 250, 300]
SNAPSHOTS = [0, 1, 20, 300]
B4_EPOCHS = 300


def build_mlp(widths, rng):
    layers, n_in = [], 2
    for w in widths:
        layers += [FullyConnected(n_in, w, rng, f64), ReLU()]
        n_in = w
    layers.append(FullyConnected(n_in, 2, rng, f64))
    return Sequential(*layers)


def regions_on_grid(model):
    ids, counts = region_ids(activation_patterns(model, grid))
    return ids, len(counts)


moons = {}
for name, widths in ARCHS.items():
    rng = np.random.default_rng(S)
    model = build_mlp(widths, rng)
    opt = Adam(list(model.params().values()), lr=0.01)
    track, snaps = {}, {}
    ids, n_reg = regions_on_grid(model)
    track[0], snaps[0] = n_reg, ids
    start = time.time()
    for epoch in range(1, B4_EPOCHS + 1):
        order = rng.permutation(m_train)
        for i in range(0, len(order), 32):
            model.loss_and_grad(X_moons[order[i:i + 32]], y_moons[order[i:i + 32]])
            opt.step()
        if epoch in TRACK or epoch in SNAPSHOTS:
            ids, n_reg = regions_on_grid(model)
            track[epoch] = n_reg
            if epoch in SNAPSHOTS:
                snaps[epoch] = ids
    elapsed = time.time() - start
    moons[name] = {"model": model, "track": track, "snaps": snaps, "time": elapsed,
                   "train_acc": (model.predict(X_moons[m_train]) == y_moons[m_train]).mean(),
                   "test_acc": (model.predict(X_moons[m_test]) == y_moons[m_test]).mean(),
                   "params": sum(p.value.size for p in model.params().values())}
    if not ((log["part"] == "B4") & (log["run"] == name)).any():
        log_run(LOG, "B4", name, {"widths": list(widths), "opt": "adam", "lr": 0.01, "batch": 32,
                                  "epochs": B4_EPOCHS}, moons[name]["test_acc"], elapsed,
                notes=f"held-out acc; regions {track[B4_EPOCHS]}")

summary_b4 = pd.DataFrame([{
    "network": name, "parameters": r["params"], "train acc": r["train_acc"], "held-out acc": r["test_acc"],
    "regions at init": r["track"][0], "regions after training": r["track"][B4_EPOCHS],
    "max for one layer of this width (2D)": max_regions_one_layer(ARCHS[name][0]) if len(ARCHS[name]) == 1 else None,
} for name, r in moons.items()])
summary_b4

# %% [markdown]
# ## B4.2 Linear regions on a 400 × 400 grid
#
# For every grid point we record the **activation pattern**: which hidden neurons are on (pre-activation > 0).
# Points with the same pattern lie in the same linear region (the set of inputs with a fixed pattern is an
# intersection of half-planes, hence a convex polygon), so the number of distinct patterns on the grid is the
# number of regions that the grid can see. Regions smaller than a grid cell (0.0125 × 0.009) can be missed, so the
# count is a lower bound. Each region gets a random colour; the black line is the decision boundary.

# %%
fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
for ax, (name, r) in zip(axes, moons.items()):
    ids = r["snaps"][B4_EPOCHS]
    colours = np.random.default_rng(S).random((ids.max() + 1, 3)) * 0.65 + 0.35
    ax.imshow(colours[ids].reshape(400, 400, 3), origin="lower", extent=(-2, 3, -1.5, 2), aspect="auto")
    logits = r["model"].predict_logits(grid)
    ax.contour(gx, gy, (logits[:, 1] - logits[:, 0]).reshape(400, 400), levels=[0], colors="black", linewidths=2)
    ax.scatter(*X_moons[m_train][y_moons[m_train] == 0].T, s=4, c="navy", label="class 0")
    ax.scatter(*X_moons[m_train][y_moons[m_train] == 1].T, s=4, c="darkred", label="class 1")
    ax.set_title(f"{name}: {r['track'][B4_EPOCHS]} regions")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
axes[0].legend(loc="lower left")
fig.suptitle("Linear regions of trained ReLU networks (colour = activation pattern, black = decision boundary)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## B4.3 Number of regions during training

# %%
fig, ax = plt.subplots(figsize=(9, 5))
for i, (name, r) in enumerate(moons.items()):
    ep = sorted(r["track"])
    ax.plot(ep, [r["track"][e] for e in ep], marker="o", ms=3, color=f"C{i}", label=name)
    marked = [0, 1, 5, 20, B4_EPOCHS]
    ax.scatter(marked, [r["track"][e] for e in marked], s=60, facecolors="none", edgecolors=f"C{i}")
ax.set_xscale("symlog", linthresh=1)
ax.set_yscale("log")
ax.set_title("Linear regions on the grid during training (circles: epochs 0, 1, 5, 20, 300)")
ax.set_xlabel("epoch (symlog scale)")
ax.set_ylabel("number of regions (log scale)")
ax.legend()
plt.show()

pd.DataFrame({name: {e: r["track"][e] for e in [0, 1, 5, 20, B4_EPOCHS]} for name, r in moons.items()}).rename_axis("epoch")

# %%
fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
r = moons["1 × 32"]
for ax, epoch in zip(axes, SNAPSHOTS):
    ids = r["snaps"][epoch]
    colours = np.random.default_rng(S).random((ids.max() + 1, 3)) * 0.65 + 0.35
    ax.imshow(colours[ids].reshape(400, 400, 3), origin="lower", extent=(-2, 3, -1.5, 2), aspect="auto")
    ax.scatter(*X_moons[m_train].T, s=2, c=np.where(y_moons[m_train] == 0, "navy", "darkred"))
    ax.set_title(f"1 × 32, epoch {epoch}: {r['track'][epoch]} regions")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What the counts show.** At epoch 0, all biases were zero, so the lines passed through the origin. The networks
# had 16, 64, 256 and 66 regions. After the first epoch, the biases changed, the lines moved and crossed inside
# the data area. As a result, the number of regions increased to 34, 373, 2524 and 383. After 300 epochs, smaller
# networks lost some regions, while wider and deeper networks continued to create more regions.

# %% [markdown]
# ## B4.4 The affine map of one region
#
# Inside a region the pattern is fixed, so every ReLU is either the identity (on) or zero (off): it is
# multiplication by a 0/1 mask. Writing a layer as h ↦ hW + b (row vectors), the network on the region is
#
# f(x) = ((x W₁ + b₁) ⊙ m₁ W₂ + b₂) ⊙ m₂ W₃ + b₃ = x A + c,  A = (W₁ ⊙ m₁) (W₂ ⊙ m₂) W₃,
#
# where W ⊙ m multiplies column j by m_j (`nnlib.geometry.affine_map` accumulates A and c layer by layer).
# We take the **largest region of the two-layer network**, compute A and c from its weights and pattern, and
# compare x A + c with the network output on every grid point of the region.

# %%
net = moons["2 × 16"]["model"]
patterns = activation_patterns(net, grid)
ids, counts = region_ids(patterns)
region = counts.argmax()
inside = ids == region
pattern = patterns[inside][0]
A, c = affine_map(net, pattern)
diff = np.abs(grid[inside] @ A + c - net.predict_logits(grid[inside]))
print("pattern, layer 1:", pattern[:16].astype(int))
print("pattern, layer 2:", pattern[16:].astype(int))
print("A =\n", A.round(4))
print("c =", c.round(4))
print(f"grid points in the region: {inside.sum()},  max |x A + c − network(x)| = {diff.max():.2e}")
outside = ~inside
print(f"outside the region the same affine map is wrong: max error {np.abs(grid[outside] @ A + c - net.predict_logits(grid[outside])).max():.2f}")

# %%
colours = np.full((400 * 400, 3), 0.92)
colours[inside] = [0.95, 0.6, 0.2]
plt.figure(figsize=(6, 4.5))
plt.imshow(colours.reshape(400, 400, 3), origin="lower", extent=(-2, 3, -1.5, 2), aspect="auto")
plt.scatter(*X_moons[m_train].T, s=2, c=np.where(y_moons[m_train] == 0, "navy", "darkred"))
plt.title(f"Region used for the check: {inside.sum()} grid points (2 × 16 network)")
plt.xlabel("x₁")
plt.ylabel("x₂")
plt.show()

# %% [markdown]
# ## B4.5 Relation to the lecture
#
# A network with one hidden layer can create up to 37, 529 and 8257 regions for widths 8, 32 and 128. In our
# experiment, we got 26, 366 and 4279 regions. The network with two hidden layers of 16 neurons created 528
# regions, while one layer with 16 neurons can create only 137. It also has fewer parameters than the network with
# 128 neurons (354 vs 642). According to the UAT, one hidden layer is enough to approximate complex functions, but
# deeper networks can create more regions with fewer parameters. All networks achieved around 95–96% accuracy
# because the Two Moons dataset with noise 0.2 does not require a very complicated decision boundary.

# %% [markdown]
# # Bugs I found
#
# ### Bug 1: a gradient check failed although the backward pass was correct (B1)
#
# The first version of the gradient check treated an entry as "close to zero" only below 10⁻⁸. During development
# the full-model check then failed for the second FC layer with a relative error of 2.7·10⁻⁵. I first looked for a
# mistake in the backward passes, but every single layer passed. The failing entry was tiny: analytic and
# numerical gradients were both ≈ 1.24·10⁻⁶ and differed by only ~3·10⁻¹¹, which is the rounding error of the
# central difference (≈ 10⁻¹⁶ / ε with ε = 10⁻⁵). Such a small gradient cannot be measured to 10⁻⁵ relative
# precision. Fix: report entries with |g| < 10⁻⁵ by their absolute error (`zero_tol = 1e-5`). The cell repeats
# the check with the same random state as during development.

# %%
rows = []
for label, tol in [("before the fix (zero_tol = 1e-8)", 1e-8), ("after the fix (zero_tol = 1e-5)", 1e-5)]:
    rng = np.random.default_rng(S)
    Xd = rng.standard_normal((8, 5))
    for layer in [FullyConnected(5, 4, rng, f64), ReLU(), BatchNorm1d(5, dtype=f64)]:
        check_layer(layer, Xd.copy(), rng)
    dev_drop = Dropout(0.5, rng)
    dev_drop.freeze = True
    check_layer(dev_drop, Xd.copy(), rng)
    rng.standard_normal((6, 4))
    rng.integers(0, 4, 6)
    dev_drop = Dropout(0.3, rng)
    dev_drop.freeze = True
    dev_net = Sequential(FullyConnected(12, 7, rng, f64), BatchNorm1d(7, dtype=f64), ReLU(), dev_drop,
                         FullyConnected(7, 7, rng, f64), BatchNorm1d(7, dtype=f64), ReLU(),
                         FullyConnected(7, 5, rng, f64))
    Xd = rng.standard_normal((10, 12))
    yd = rng.integers(0, 5, 10)
    r = check_model(dev_net, Xd, yd, 1e-3, rng, zero_tol=tol)["4.FullyConnected.W"]
    rows.append({"version": label, "max_rel_error": r["max_rel_error"], "near_zero": r["near_zero"],
                 "worst analytic": r["worst_analytic"], "worst numeric": r["worst_numeric"],
                 "passed": r["max_rel_error"] < 1e-5})
pd.DataFrame(rows)

# %% [markdown]
# ### Bug 2: saving a trained model crashed
#
# To avoid retraining on every run, `save_model` stores the training history as JSON. The first run of the
# notebook trained the B1 network for several minutes and then crashed on saving it, so the model was lost. The
# history contains `np.float32` values (the loss is computed in float32), and `json` only knows Python `float`.
# Fix: convert every value with `float(...)` before `json.dumps`.

# %%
import json

history_example = {"train_loss": [np.float32(2.2685), np.float32(1.2013)], "val_acc": [0.6661, 0.7826]}
try:
    json.dumps({"history": history_example})
    print("before the fix: saved")
except TypeError as error:
    print("before the fix:", type(error).__name__ + ":", error)

fixed = {key: [float(v) for v in values] for key, values in history_example.items()}
print("after the fix: ", json.dumps({"history": fixed}))

# %% [markdown]
# # Appendix: library source

# %%
import inspect

import nnlib.augment
import nnlib.checkpoint
import nnlib.conv
import nnlib.core
import nnlib.data
import nnlib.explog
import nnlib.geometry
import nnlib.gradcheck
import nnlib.layers
import nnlib.losses
import nnlib.model
import nnlib.optim
import nnlib.train
import nnlib.torch_bridge
import tnet.analysis
import tnet.models
import tnet.train

for module in [nnlib.core, nnlib.layers, nnlib.conv, nnlib.losses, nnlib.model, nnlib.optim,
               nnlib.gradcheck, nnlib.train, nnlib.data, nnlib.augment, nnlib.explog, nnlib.checkpoint,
               nnlib.torch_bridge, nnlib.geometry, tnet.models, tnet.train, tnet.analysis]:
    print("=" * 30, module.__name__, "=" * 30)
    print(inspect.getsource(module))

# %% [markdown]
# # Appendix: AI assistance
#
# _(List the prompts you used and what the AI tool was used for, as the course rules require.)_
