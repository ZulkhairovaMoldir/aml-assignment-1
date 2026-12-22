import numpy as np


def numeric_gradient(f, x, eps=1e-5, indices=None):
    grad = np.zeros_like(x)
    if indices is None:
        indices = list(np.ndindex(x.shape))
    for idx in indices:
        old = x[idx]
        x[idx] = old + eps
        f_plus = f()
        x[idx] = old - eps
        f_minus = f()
        x[idx] = old
        grad[idx] = (f_plus - f_minus) / (2 * eps)
    return grad


def sample_indices(shape, max_entries, rng):
    all_idx = list(np.ndindex(shape))
    if max_entries is None or len(all_idx) <= max_entries:
        return all_idx
    chosen = rng.choice(len(all_idx), size=max_entries, replace=False)
    return [all_idx[i] for i in chosen]


def compare(analytic, numeric, indices, zero_tol=1e-5):
    a = np.array([analytic[i] for i in indices])
    n = np.array([numeric[i] for i in indices])
    scale = np.maximum(np.abs(a), np.abs(n))
    nonzero = scale > zero_tol
    rel = np.abs(a - n)[nonzero] / scale[nonzero]
    worst = int(rel.argmax()) if rel.size else None
    return {
        "checked": len(indices),
        "near_zero": int((~nonzero).sum()),
        "max_rel_error": float(rel.max()) if rel.size else 0.0,
        "worst_analytic": float(a[nonzero][worst]) if worst is not None else 0.0,
        "worst_numeric": float(n[nonzero][worst]) if worst is not None else 0.0,
        "max_abs_error_near_zero": float(np.abs(a - n)[~nonzero].max()) if (~nonzero).any() else 0.0,
    }


def check_layer(layer, X, rng, eps=1e-5, max_entries=None, zero_tol=1e-5):
    out = layer.forward(X, train=True)
    d_out = rng.standard_normal(out.shape)

    def f():
        return np.sum(layer.forward(X, train=True) * d_out)

    for p in layer.params().values():
        p.zero_grad()
    layer.forward(X, train=True)
    d_X = layer.backward(d_out)

    results = {}
    idx = sample_indices(X.shape, max_entries, rng)
    results["input"] = compare(d_X, numeric_gradient(f, X, eps, idx), idx, zero_tol)
    for name, p in layer.params().items():
        analytic = p.grad.copy()
        idx = sample_indices(p.value.shape, max_entries, rng)
        results[name] = compare(analytic, numeric_gradient(f, p.value, eps, idx), idx, zero_tol)
    return results


def check_model(model, X, y, reg, rng, eps=1e-5, max_entries=None, zero_tol=1e-5):
    model.loss_and_grad(X, y, reg)
    analytic = {name: p.grad.copy() for name, p in model.params().items()}

    def f():
        return model.loss(X, y, reg, train=True)

    results = {}
    for name, p in model.params().items():
        idx = sample_indices(p.value.shape, max_entries, rng)
        results[name] = compare(analytic[name], numeric_gradient(f, p.value, eps, idx), idx, zero_tol)
    return results


def results_table(results):
    rows = []
    for name, r in results.items():
        rows.append({"param": name, **r, "passed": r["max_rel_error"] < 1e-5})
    return rows
