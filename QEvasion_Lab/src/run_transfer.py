"""Unified field adapter transfer experiment on GLUE/QNLI."""
from common import *

import time
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score

BINARY_LABELS = ["not_contains_answer", "contains_answer"]

def binary_metrics(y, pred, prob=None):
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    out = {"accuracy": float(accuracy_score(y, pred)), "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
           "macro_f1": float(f.mean()), "weighted_f1": float((f*s/s.sum()).sum()),
           "per_class": {name: {"support": int(si), "precision": float(pi), "recall": float(ri), "f1": float(fi)}
                         for name, pi, ri, fi, si in zip(BINARY_LABELS, p, r, f, s)},
           "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
           "pred_positive": int(np.sum(pred == 1)), "pred_negative": int(np.sum(pred == 0))}
    if prob is not None: out["roc_auc_contains_answer"] = float(roc_auc_score(y, prob))
    return out

def save_qnli_pred(y, pred, prob, name, extra=None):
    df = pd.DataFrame({"id": [f"qnli_validation_{i:04d}" for i in range(len(y))], "source": "nyu-mll/glue:qnli:validation",
                       "gold_label": y, "gold": [BINARY_LABELS[i] for i in y], "prediction_label": pred, "prediction": [BINARY_LABELS[i] for i in pred],
                       "prob_not_contains_answer": 1 - prob, "prob_contains_answer": prob, "correct": (pred == y).astype(int)})
    if extra:
        for k, v in extra.items(): df[k] = v
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")

def tfidf_xy(train, test):
    def make(df): return (df.question.astype(str).str.strip() + "\n[SENTENCE]\n" + df.sentence.astype(str).str.strip()).tolist()
    return make(train), make(test)

def main():
    cfg = yaml.safe_load((CFG_DIR / "experiment.yaml").read_text(encoding="utf-8")); set_seed(cfg["seed"])
    train = pd.read_parquet(QNLI / "train.parquet"); val = pd.read_parquet(QNLI / "validation.parquet")
    y = train.label.to_numpy(dtype=int); yv = val.label.to_numpy(dtype=int)
    assert set(np.unique(y)) == {0, 1} and len(val) == 5463
    log(f"Transfer start QNLI: train={train.shape}, validation(test-only-once)={val.shape}, positive(entailment) train={y.mean():.3f}, val={yv.mean():.3f}")
    audit = {"dataset": "nyu-mll/glue subset qnli", "revision": cfg["transfer"]["revision"], "train_rows": len(train), "validation_rows": len(val),
             "columns": train.columns.tolist(), "train_label_counts": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
             "val_label_counts": {str(k): int(v) for k, v in zip(*np.unique(yv, return_counts=True))},
             "train_missing": train.isna().sum().to_dict(), "val_missing": val.isna().sum().to_dict(),
             "mapping": {"1": "entailment -> contains_answer", "0": "not_entailment -> not_contains_answer"},
             "questions_chars_mean": float(train.question.str.len().mean()), "sentences_chars_mean": float(train.sentence.str.len().mean())}
    save_json("qnli_audit.json", audit)

    # Majority baseline on target train.
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y), 1)), y); pred = dummy.predict(np.zeros((len(yv), 1))); prob = dummy.predict_proba(np.zeros((len(yv), 1)))[:, 1]
    m = binary_metrics(yv, pred, prob); m.update({"model": "qnli_majority", "train_seconds": 0.0}); save_json("metrics_qnli_majority.json", m); save_qnli_pred(yv, pred, prob, "predictions_qnli_majority.csv")
    log(f"QNLI majority: acc={m['accuracy']:.4f}, macroF1={m['macro_f1']:.4f}")

    # Target TF-IDF baseline and adapted training (same word n-gram grammar, new task head).
    X, Xv = tfidf_xy(train, val); t0 = time.time()
    vec = TfidfVectorizer(lowercase=True, min_df=2, max_features=cfg["transfer"]["tfidf_max_features"], sublinear_tf=True, ngram_range=(1, 2))
    A = vec.fit_transform(X); B = vec.transform(Xv)
    clf = LogisticRegression(C=cfg["transfer"]["tfidf_C"], class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=cfg["seed"]).fit(A, y)
    pred = clf.predict(B); prob = clf.predict_proba(B)[:, 1]; sec = time.time() - t0
    m = binary_metrics(yv, pred, prob); m.update({"model": "qnli_tfidf_lr_adapter", "feature_dimension": int(A.shape[1]), "ngram": "1-2", "min_df": 2,
                "max_features": cfg["transfer"]["tfidf_max_features"], "sublinear_tf": True, "C": cfg["transfer"]["tfidf_C"], "class_weight": "balanced",
                "lr_n_iter": int(clf.n_iter_[0]), "train_seconds": sec, "role": "迁移数据监督基线与目标域重新训练（适配后训练）"}); save_json("metrics_qnli_tfidf.json", m)
    save_qnli_pred(yv, pred, prob, "predictions_qnli_tfidf.csv"); joblib.dump({"vectorizer": vec, "classifier": clf}, OUT / "model_qnli_tfidf_lr.joblib")
    log(f"QNLI TF-IDF+LR: acc={m['accuracy']:.4f}, macroF1={m['macro_f1']:.4f}, macroP={m['macro_precision']:.4f}, macroR={m['macro_recall']:.4f}, AUC={m['roc_auc_contains_answer']:.4f}; seconds={sec:.1f}; dim={A.shape[1]}; lr_iter={m['lr_n_iter']}")

    # Direct zero-shot transfer of original QEvasion TF-IDF (positive iff Clear Reply is argmax).
    old = joblib.load(OUT / "model_tfidf_lr.joblib"); dvec, dclf = old["vectorizer"], old["classifier"]
    d3 = dclf.predict_proba(dvec.transform(Xv)); dpred = (d3.argmax(1) == LABEL2ID["Clear Reply"]).astype(int)
    m = binary_metrics(yv, dpred, d3[:, LABEL2ID["Clear Reply"]]); m.update({"model": "direct_tfidf_from_qevasion", "mapping": "Clear Reply -> contains_answer; Ambivalent/Clear Non-Reply -> not_contains_answer", "train_seconds": 0.0})
    save_json("metrics_qnli_direct_tfidf.json", m); save_qnli_pred(yv, dpred, d3[:, LABEL2ID["Clear Reply"]], "predictions_qnli_direct_tfidf.csv",
                 {"source_prediction": [LABELS[i] for i in d3.argmax(1)], **{f"source_prob_{lab}": d3[:, i] for i, lab in enumerate(LABELS)}})
    log(f"QNLI direct transfer original TF-IDF: acc={m['accuracy']:.4f}, macroF1={m['macro_f1']:.4f}; pred positive={m['pred_positive']}, negative={m['pred_negative']}")

    # Direct zero-shot transfer of frozen MiniLM representation + original LR.
    import torch
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", os.cpu_count() or 4)))
    from sentence_transformers import SentenceTransformer
    t0 = time.time(); sm = SentenceTransformer(str(MODEL_DIR), local_files_only=True, model_kwargs={"use_kernels": False}, device="cpu"); sm.max_seq_length = cfg["pretrained"]["max_length"]
    qa = sm.encode(val.question.astype(str).str.strip().tolist(), batch_size=128, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, device="cpu").astype(np.float32)
    bb = sm.encode(val.sentence.astype(str).str.strip().tolist(), batch_size=128, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, device="cpu").astype(np.float32)
    Zv = np.hstack([qa, bb, np.abs(qa - bb), qa * bb]); sec = time.time() - t0
    fclf = joblib.load(OUT / "lr_minilm_frozen.joblib"); d3 = fclf.predict_proba(Zv); dpred = (d3.argmax(1) == LABEL2ID["Clear Reply"]).astype(int)
    m = binary_metrics(yv, dpred, d3[:, LABEL2ID["Clear Reply"]]); m.update({"model": "direct_minilm_frozen_lr_from_qevasion", "mapping": "Clear Reply -> contains_answer", "encode_seconds": sec, "feature_dimension": 1536})
    save_json("metrics_qnli_direct_pretrained_features.json", m); save_qnli_pred(yv, dpred, d3[:, LABEL2ID["Clear Reply"]], "predictions_qnli_direct_pretrained_features.csv",
                 {"source_prediction": [LABELS[i] for i in d3.argmax(1)], **{f"source_prob_{lab}": d3[:, i] for i, lab in enumerate(LABELS)}})
    log(f"QNLI direct transfer original frozen-feature LR: acc={m['accuracy']:.4f}, macroF1={m['macro_f1']:.4f}; pred positive={m['pred_positive']}, pred source classes={pd.Series([LABELS[i] for i in d3.argmax(1)]).value_counts().to_dict()}; seconds={sec:.1f}")
    save_json("qnli_direct_feature_source_prediction_counts.json", {LABELS[i]: int((d3.argmax(1) == i).sum()) for i in range(len(LABELS))})

if __name__ == "__main__":
    main()
