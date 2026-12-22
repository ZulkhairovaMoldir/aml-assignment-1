import numpy as np

CLASS_NAMES = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60", "Speed limit 70",
    "Speed limit 80", "End of speed limit 80", "Speed limit 100", "Speed limit 120", "No passing",
    "No passing >3.5t", "Right-of-way at intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "Vehicles >3.5t prohibited", "No entry", "General caution", "Dangerous curve left",
    "Dangerous curve right", "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing",
    "Beware of ice/snow", "Wild animals crossing", "End of all limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing", "End of no passing >3.5t",
]


def confusion_matrix(y_true, y_pred, n_classes=43):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_recall(cm):
    return np.diag(cm) / cm.sum(axis=1)


def summary(y_true, y_pred, train_counts, k=5):
    cm = confusion_matrix(y_true, y_pred)
    recall = per_class_recall(cm)
    rarest = np.argsort(train_counts, kind="stable")[:k]
    weakest = np.argsort(recall, kind="stable")[:k]
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": float(recall.mean()),
        "rarest": rarest,
        "rarest_recall": recall[rarest],
        "weakest": weakest,
        "weakest_recall": recall[weakest],
        "recall": recall,
        "cm": cm,
    }


def top_confusions(cm, k=2):
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(off, axis=None)[::-1][:k]
    return [(int(i // cm.shape[1]), int(i % cm.shape[1]), int(off.flat[i])) for i in flat]
