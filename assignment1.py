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
# **Discussed the work with:** _(list names here, or "nobody")_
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
start = time.time()
b1_hist = train(b1_net, opt, F_all[train_idx], y_all[train_idx], F_all[val_idx], y_all[val_idx],
                B1_CONFIG["epochs"], B1_CONFIG["batch"], rng, reg=B1_CONFIG["reg"],
                schedule=CosineLR(opt, B1_CONFIG["epochs"]))
b1_time = time.time() - start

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
start = time.time()
rand_hist = train(rand_net, opt, F_rand[rtrain_idx], y_all[rtrain_idx], F_rand[rval_idx], y_all[rval_idx],
                  B1_CONFIG["epochs"], B1_CONFIG["batch"], rng, reg=B1_CONFIG["reg"],
                  schedule=CosineLR(opt, B1_CONFIG["epochs"]), verbose=False)
rand_time = time.time() - start
_, rand_test_acc = evaluate(rand_net, F_test_rand, y_test)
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
# **Conclusion B1.** _(write in your own words after looking at the numbers above: test accuracy vs the 82 %
# target, how far the random-split validation is from the test accuracy and why, what the curves show
# about over-fitting.)_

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
start = time.time()
cnn_hist = train(cnn, opt, X01_all[train_idx], y_all[train_idx], X_val_cnn, y_all[val_idx],
                 B2_CONFIG["epochs"], B2_CONFIG["batch"], rng, reg=B2_CONFIG["reg"],
                 schedule=CosineLR(opt, B2_CONFIG["epochs"]), augment=augment_batch)
cnn_time = time.time() - start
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
log_run(LOG, "B2", "final", B2_CONFIG, cnn_hist["val_acc"][-1], cnn_time, test_acc=cnn_test_acc,
        notes=f"max epoch {max(cnn_hist['epoch_time']):.0f}s")

# %% [markdown]
# **Conclusion B2.** _(write in your own words: gradient checks and the PyTorch comparison, epoch time vs the
# 3-minute limit, test accuracy vs the 90 % target and vs the fully connected network of B1, and why
# convolutions help on images.)_

# %% [markdown]
# # Appendix: library source

# %%
import inspect

import nnlib.augment
import nnlib.conv
import nnlib.core
import nnlib.data
import nnlib.explog
import nnlib.gradcheck
import nnlib.layers
import nnlib.losses
import nnlib.model
import nnlib.optim
import nnlib.train

for module in [nnlib.core, nnlib.layers, nnlib.conv, nnlib.losses, nnlib.model, nnlib.optim,
               nnlib.gradcheck, nnlib.train, nnlib.data, nnlib.augment, nnlib.explog]:
    print("=" * 30, module.__name__, "=" * 30)
    print(inspect.getsource(module))

# %% [markdown]
# # Appendix: AI assistance
#
# _(List the prompts you used and what the AI tool was used for, as the course rules require.)_
