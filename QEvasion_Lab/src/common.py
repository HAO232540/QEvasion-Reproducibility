"""Shared paths, label schema, metrics and deterministic-seed helpers."""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
PROJECT = SRC.parent
REPO_ROOT = PROJECT.parent
WORKSPACE = REPO_ROOT
# Local cache and import-path setup for a standard CPU environment.
os.environ.setdefault("MPLCONFIGDIR", str(WORKSPACE / ".mplconfig"))
for candidate in [REPO_ROOT / "nlp_deps", SRC]:
    if candidate.exists():
        sys.path.insert(0, str(candidate))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

SEED = 42
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]  # exact raw spellings
DISPLAY = {"Clear Reply": "Clear Reply", "Ambivalent": "Ambivalent Reply", "Clear Non-Reply": "Clear Non-Reply"}
LABEL2ID = {x: i for i, x in enumerate(LABELS)}
OUT = PROJECT / "outputs"
FIG = PROJECT / "figures"
CFG_DIR = PROJECT / "configs"
DATA = REPO_ROOT / "data"
QNLI = PROJECT / "data" / "qnli"
MODEL_DIR = REPO_ROOT / "models" / "all-MiniLM-L6-v2"

def set_seed(seed: int = SEED):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass

def save_json(name: str, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    def conv(x):
        try:
            import numpy as np
            if isinstance(x, np.generic):
                return x.item()
            if isinstance(x, np.ndarray):
                return x.tolist()
        except ImportError:
            pass
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x))
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=conv), encoding="utf-8")

def read_json(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))

def log(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "run.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")

def metric_dict(y_true, y_pred, proba=None, labels=None):
    """Return honest Macro-P/R/F1 including zeros for absent predictions."""
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
    labels = labels if labels is not None else LABELS
    # Internally y may be integer encoded; report with the original raw names.
    if len(y_true) and not isinstance(y_true[0], str):
        y_true = [LABELS[int(i)] for i in y_true]
        y_pred = [LABELS[int(i)] for i in y_pred]
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()), "macro_f1": float(f.mean()),
        "weighted_f1": float((f * s / s.sum()).sum()),
        "per_class": {lab: {"support": int(n), "precision": float(pi), "recall": float(ri), "f1": float(fi)}
                      for lab, pi, ri, fi, n in zip(labels, p, r, f, s)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
