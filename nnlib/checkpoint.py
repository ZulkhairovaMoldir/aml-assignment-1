import json
import os

import numpy as np


def _running_stats(model):
    stats = {}
    for i, layer in enumerate(model.layers):
        if hasattr(layer, "running_mean"):
            stats[f"{i}.running_mean"] = layer.running_mean
            stats[f"{i}.running_var"] = layer.running_var
    return stats


def save_model(model, path, history, info=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = {name: p.value for name, p in model.params().items()}
    arrays.update(_running_stats(model))
    history = {key: [float(v) for v in values] for key, values in history.items()}
    arrays["__meta__"] = np.array(json.dumps({"history": history, "info": info or {}}))
    np.savez(path, **arrays)


def load_model(model, path):
    data = np.load(path)
    for name, p in model.params().items():
        p.value[...] = data[name]
    for i, layer in enumerate(model.layers):
        if hasattr(layer, "running_mean"):
            layer.running_mean = data[f"{i}.running_mean"].copy()
            layer.running_var = data[f"{i}.running_var"].copy()
    meta = json.loads(str(data["__meta__"]))
    return meta["history"], meta["info"]
