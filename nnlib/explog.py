import csv
import json
import os
from datetime import datetime

COLUMNS = ["date", "part", "run", "hyperparams", "val_acc", "test_acc", "train_time_s", "notes"]


def log_run(path, part, run, hyperparams, val_acc, train_time_s, test_acc=None, notes=""):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "date": datetime.now().isoformat(timespec="seconds"),
            "part": part,
            "run": run,
            "hyperparams": json.dumps(hyperparams, sort_keys=True),
            "val_acc": f"{val_acc:.4f}",
            "test_acc": "" if test_acc is None else f"{test_acc:.4f}",
            "train_time_s": f"{train_time_s:.1f}",
            "notes": notes,
        })
