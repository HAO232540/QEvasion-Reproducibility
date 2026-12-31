"""Data-efficiency extension: how many QNLI labels does TF-IDF + LR need?

The full-data configuration is identical to QEvasion_Lab/src/run_transfer.py.
For each labelled fraction we draw a class-stratified subset of the official
QNLI training split, refit the vectorizer and classifier from scratch, and
evaluate once on the fixed validation split.  Three independent sampling seeds
quantify how much the result depends on which examples happened to be labelled.
"""
from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "QEvasion_Lab"
QNLI = LAB / "data" / "qnli"
OUT = ROOT / "results" / "data_efficiency"
OUT.mkdir(parents=True, exist_ok=True)
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

FRACTIONS = [0.01, 0.03, 0.10, 0.30, 1.00]
SEEDS = [42, 137, 2026]
LABELS = ["not_contains_answer", "contains_answer"]
CONFIG = {
    "vectorizer": {
        "lowercase": True,
        "min_df": 2,
        "max_features": 60000,
        "sublinear_tf": True,
        "ngram_range": (1, 2),
    },
    "classifier": {
        "C": 1.0,
        "class_weight": "balanced",
        "max_iter": 2000,
        "solver": "lbfgs",
    },
    "seed_list": SEEDS,
    "fractions": FRACTIONS,
    "validation_n": 5463,
    "sampling": "StratifiedShuffleSplit on official QNLI train labels",
    "evaluation": "official QNLI validation; never fitted or used for sampling",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)


def paired_text(df: pd.DataFrame) -> list[str]:
    return (df.question.astype(str).str.strip() + "\n[SENTENCE]\n" + df.sentence.astype(str).str.strip()).tolist()


def metrics(y: np.ndarray, pred: np.ndarray, prob: np.ndarray) -> dict:
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "roc_auc_contains_answer": float(roc_auc_score(y, prob)),
        "pred_positive": int(np.sum(pred == 1)),
        "pred_negative": int(np.sum(pred == 0)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "per_class": {
            lab: {"support": int(si), "precision": float(pi), "recall": float(ri), "f1": float(fi)}
            for lab, pi, ri, fi, si in zip(LABELS, p, r, f, s)
        },
    }


def main() -> None:
    (OUT / "config.json").write_text(json.dumps(CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")
    train = pd.read_parquet(QNLI / "train.parquet")
    val = pd.read_parquet(QNLI / "validation.parquet")
    y = train.label.to_numpy(dtype=int)
    yv = val.label.to_numpy(dtype=int)
    Xv_text = paired_text(val)
    n_total = len(train)
    assert n_total == 104743 and len(yv) == 5463
    records, summaries, predictions = [], [], []
    for frac in FRACTIONS:
        n_want = n_total if frac == 1.0 else int(round(n_total * frac))
        run_metrics = []
        for seed in SEEDS:
            set_seed(seed)
            if frac == 1.0:
                idx = np.arange(n_total)
            else:
                sss = StratifiedShuffleSplit(n_splits=1, train_size=n_want, random_state=seed)
                idx = next(sss.split(np.zeros(n_total), y))[0]
                idx.sort()
            ytr = y[idx]
            # Confirm the subset kept the intended class proportions.
            assert len(idx) == n_want
            Xtr_text = paired_text(train.iloc[idx])
            t0 = time.perf_counter()
            vec = TfidfVectorizer(**CONFIG["vectorizer"])
            A = vec.fit_transform(Xtr_text)
            B = vec.transform(Xv_text)
            t1 = time.perf_counter()
            clf = LogisticRegression(**CONFIG["classifier"], random_state=seed)
            clf.fit(A, ytr)
            pred = clf.predict(B)
            prob = clf.predict_proba(B)[:, 1]
            t2 = time.perf_counter()
            m = metrics(yv, pred, prob)
            m.update({
                "fraction": frac,
                "seed": seed,
                "train_n": int(len(idx)),
                "train_not_contains_answer": int((ytr == 0).sum()),
                "train_contains_answer": int((ytr == 1).sum()),
                "train_percent_of_total": float(100 * len(idx) / n_total),
                "vocabulary_": int(len(vec.vocabulary_)),
                "feature_dimension": int(A.shape[1]),
                "nnz_train": int(A.nnz),
                "lr_n_iter": int(clf.n_iter_[0]),
                "vectorize_seconds": float(t1 - t0),
                "fit_and_eval_seconds": float(t2 - t1),
                "total_seconds": float(t2 - t0),
            })
            records.append(m)
            run_metrics.append(m)
            if seed == 42:
                predictions.append(pd.DataFrame({
                    "id": val.idx.to_numpy(),
                    "fraction": frac,
                    "train_n": len(idx),
                    "gold_label": yv,
                    "gold": [LABELS[i] for i in yv],
                    "prediction_label": pred,
                    "prediction": [LABELS[i] for i in pred],
                    "prob_contains_answer": prob,
                    "correct": (pred == yv).astype(int),
                    "question": val.question.to_numpy(),
                    "sentence": val.sentence.to_numpy(),
                }))
            print(f"[frac={frac:g} n={len(idx)} seed={seed}] acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
                  f"AUC={m['roc_auc_contains_answer']:.4f} dim={m['feature_dimension']} iters={m['lr_n_iter']} "
                  f"seconds={m['total_seconds']:.1f}", flush=True)
        keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "roc_auc_contains_answer", "total_seconds", "feature_dimension"]
        summary = {"fraction": frac, "train_n": n_want, "seeds": SEEDS}
        for k in keys:
            vals = np.array([r[k] for r in run_metrics], dtype=float)
            summary[k + "_mean"] = float(vals.mean())
            summary[k + "_std"] = float(vals.std(ddof=1))
            summary[k + "_min"] = float(vals.min())
            summary[k + "_max"] = float(vals.max())
        summaries.append(summary)
    pd.DataFrame(records).to_csv(OUT / "runs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    out = {
        "description": "QNLI labelled-data efficiency extension for TF-IDF + Logistic Regression",
        "config": CONFIG,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
                        "pandas": pd.__version__, "sklearn": __import__("sklearn").__version__, "cpu_logical": os.cpu_count()},
        "total_train_n": n_total,
        "validation_n": len(val),
        "train_positive_rate": float(y.mean()),
        "validation_positive_rate": float(yv.mean()),
        "summary": summaries,
        "runs": records,
    }
    (OUT / "data_efficiency.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.concat(predictions, ignore_index=True).to_csv(OUT / "predictions_seed42.csv", index=False, encoding="utf-8-sig")
    print("Saved:", OUT, flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    main()
