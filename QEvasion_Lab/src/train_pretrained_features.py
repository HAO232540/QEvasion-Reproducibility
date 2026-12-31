"""Frozen MiniLM sentence representations + Logistic Regression (baseline B)."""
from common import *

import itertools
import time
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

def make_features(m, a, b, batch_size=64):
    # Independent normalized sentence embeddings: E(q), E(a), |E(q)-E(a)|, E(q)⊙E(a).
    qa = m.encode(a, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, device="cpu").astype(np.float32)
    ab = m.encode(b, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, device="cpu").astype(np.float32)
    d = qa - ab
    return np.hstack([qa, ab, np.abs(d), qa * ab]), qa, ab

def main():
    cfg = yaml.safe_load((CFG_DIR / "experiment.yaml").read_text(encoding="utf-8"))
    set_seed(cfg["seed"])
    import torch
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", os.cpu_count() or 4)))
    from sentence_transformers import SentenceTransformer
    tr = pd.read_parquet(DATA / "train.parquet"); te = pd.read_parquet(DATA / "test.parquet")
    y = tr.clarity_label.map(LABEL2ID).to_numpy(); yt = te.clarity_label.map(LABEL2ID).to_numpy()
    t0 = time.time()
    m = SentenceTransformer(str(MODEL_DIR), local_files_only=True, model_kwargs={"use_kernels": False}, device="cpu")
    m.max_seq_length = cfg["pretrained"]["max_length"]
    log(f"MiniLM loaded; max_seq_length={m.max_seq_length}; embedding_dim={m.get_sentence_embedding_dimension()}; load_seconds={time.time()-t0:.1f}")
    t0 = time.time()
    Xtr, qtr, atr = make_features(m, tr.question.astype(str).str.strip().tolist(), tr.interview_answer.astype(str).str.strip().tolist(), cfg["pretrained"]["batch_size"])
    Xte, qte, ate = make_features(m, te.question.astype(str).str.strip().tolist(), te.interview_answer.astype(str).str.strip().tolist(), cfg["pretrained"]["batch_size"])
    enc_sec = time.time() - t0
    log(f"Encoded train/test independently: Xtrain={Xtr.shape}, Xtest={Xte.shape}, feature_dim={Xtr.shape[1]}, encode_seconds={enc_sec:.1f}")
    np.save(OUT / "features_train_minilm.npy", Xtr); np.save(OUT / "features_test_minilm.npy", Xte)
    cos_tr = (qtr * atr).sum(axis=1); cos_te = (qte * ate).sum(axis=1)
    pd.DataFrame({"split": ["train"] * len(tr) + ["test"] * len(te), "gold": [LABELS[i] for i in y] + [LABELS[i] for i in yt], "cosine": np.r_[cos_tr, cos_te]}).to_csv(OUT / "cosine_by_class.csv", index=False, encoding="utf-8-sig")

    groups = tr.url.astype(str).to_numpy()
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg["seed"]).split(Xtr, y, groups))
    rows = []; best = None; t0 = time.time()
    for C, cw in itertools.product(cfg["pretrained"]["feature_C_grid"], [None, "balanced"]):
        oof = np.zeros(len(y), dtype=int); oofp = np.zeros((len(y), len(LABELS)))
        for fi, (ftr, fva) in enumerate(folds):
            clf = LogisticRegression(C=C, class_weight=cw, max_iter=3000, solver="lbfgs", random_state=cfg["seed"])
            clf.fit(Xtr[ftr], y[ftr]); oofp[fva] = clf.predict_proba(Xtr[fva]); oof[fva] = oofp[fva].argmax(1)
        met = metric_dict(y, oof)
        rec = {"C": C, "class_weight": cw or "none", "cv_macro_f1": met["macro_f1"], "cv_accuracy": met["accuracy"],
               "cv_macro_precision": met["macro_precision"], "cv_macro_recall": met["macro_recall"]}
        rows.append(rec); rank = (rec["cv_macro_f1"], -C)
        if best is None or rank > best[0]: best = (rank, rec, oof, oofp, met)
    grid = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False); grid.to_csv(OUT / "pretrained_feature_grid.csv", index=False, encoding="utf-8-sig")
    _, bc, oof, oofp, omet = best
    log(f"Fixed-feature group CV best={bc}; search_seconds={time.time()-t0:.1f}")
    log(f"Fixed-feature best OOF: acc={omet['accuracy']:.4f}, macroP={omet['macro_precision']:.4f}, macroR={omet['macro_recall']:.4f}, macroF1={omet['macro_f1']:.4f}")
    pd.DataFrame({"id": tr.index, "gold": [LABELS[i] for i in y], "prediction": [LABELS[i] for i in oof], **{f"prob_{lab}": oofp[:, i] for i, lab in enumerate(LABELS)}}).to_csv(OUT / "oof_pretrained_features.csv", index=False, encoding="utf-8-sig")
    cw = None if bc["class_weight"] == "none" else bc["class_weight"]; t0 = time.time()
    clf = LogisticRegression(C=bc["C"], class_weight=cw, max_iter=3000, solver="lbfgs", random_state=cfg["seed"]).fit(Xtr, y)
    pred = clf.predict(Xte); proba = clf.predict_proba(Xte); met = metric_dict(yt, pred, proba)
    met.update({"model": "minilm_frozen_features_lr", "config": bc, "feature_dimension": int(Xtr.shape[1]),
                "components": "normalized E(q), E(a), |E(q)-E(a)|, E(q)*E(a); 4x384=1536",
                "max_seq_length": cfg["pretrained"]["max_length"], "encode_seconds": enc_sec, "lr_fit_seconds": time.time()-t0,
                "cv_oof": omet, "lr_n_iter": int(clf.n_iter_[0]), "train_seconds": enc_sec + (time.time()-t0),
                "checkpoint_revision": cfg["pretrained"]["revision"], "mean_cosine_train": {lab: float(cos_tr[y == i].mean()) for i, lab in enumerate(LABELS)},
                "mean_cosine_test": {lab: float(cos_te[yt == i].mean()) for i, lab in enumerate(LABELS)}})
    save_json("metrics_pretrained_features.json", met)
    pd.DataFrame({"id": [f"qevasion_test_{i:04d}" for i in range(len(te))], "source": "ailsntua/QEvasion", "gold": te.clarity_label.tolist(),
                  "prediction": [LABELS[i] for i in pred], **{f"prob_{lab}": proba[:, i] for i, lab in enumerate(LABELS)},
                  "correct": (pred == yt).astype(int), "evasion_label": te.evasion_label.tolist(), "url": te.url.tolist()}).to_csv(OUT / "predictions_pretrained_features.csv", index=False, encoding="utf-8-sig")
    joblib.dump(clf, OUT / "lr_minilm_frozen.joblib")
    log(f"Fixed-feature final test: acc={met['accuracy']:.4f}, macroP={met['macro_precision']:.4f}, macroR={met['macro_recall']:.4f}, macroF1={met['macro_f1']:.4f}; lr_iter={met['lr_n_iter']}; lr_seconds={met['lr_fit_seconds']:.2f}")
    log("Fixed-feature per-class F1: " + ", ".join(f"{k}={v['f1']:.4f}" for k, v in met["per_class"].items()))
    env = read_json("environment.json"); env.update({"torch": __import__("torch").__version__, "transformers": __import__("transformers").__version__, "sentence_transformers": __import__("sentence_transformers").__version__}); save_json("environment.json", env)

if __name__ == "__main__":
    main()
