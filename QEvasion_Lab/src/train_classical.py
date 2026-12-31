"""Majority and TF-IDF + Logistic Regression baselines with group-aware CV."""
from common import *

import itertools
import platform
import time
import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion

def input_text(df):
    return (df.question.astype(str).str.strip() + "\n[ANSWER]\n" + df.interview_answer.astype(str).str.strip()).tolist()

def proba_cols(proba):
    return {f"prob_{lab}": proba[:, i] for i, lab in enumerate(LABELS)}

def save_predictions(df, pred, proba, name):
    out = pd.DataFrame({"id": [f"qevasion_test_{i:04d}" for i in range(len(df))],
                        "source": "ailsntua/QEvasion", "gold": df.clarity_label.tolist(), "prediction": [LABELS[i] for i in pred]})
    for k, v in proba_cols(proba).items(): out[k] = v
    out["correct"] = (out.gold == out.prediction).astype(int)
    out["evasion_label"] = df.evasion_label.tolist()
    out["url"] = df.url.tolist()
    out.to_csv(OUT / name, index=False, encoding="utf-8-sig")

def main():
    cfg = yaml.safe_load((CFG_DIR / "experiment.yaml").read_text(encoding="utf-8"))
    set_seed(cfg["seed"])
    tr = pd.read_parquet(DATA / "train.parquet"); te = pd.read_parquet(DATA / "test.parquet")
    y = tr.clarity_label.map(LABEL2ID).to_numpy(); yt = te.clarity_label.map(LABEL2ID).to_numpy()
    groups = tr.url.astype(str).to_numpy()
    Xtr_text, Xte_text = input_text(tr), input_text(te)
    OUT.mkdir(exist_ok=True)

    # Majority baseline
    t0 = time.time(); dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y), 1)), y)
    pred = dummy.predict(np.zeros((len(yt), 1))); proba = dummy.predict_proba(np.zeros((len(yt), 1)))
    mm = metric_dict(yt, pred, proba); mm.update({"model": "majority", "train_seconds": time.time() - t0,
        "majority_class": LABELS[int(dummy.classes_[dummy.predict(np.zeros((1,1)))[0] == dummy.classes_].argmax())] if False else LABELS[int(np.argmax(dummy.class_prior_))]})
    save_json("metrics_majority.json", mm); save_predictions(te, pred, proba, "predictions_majority.csv")
    log(f"Majority: acc={mm['accuracy']:.4f}, macroP={mm['macro_precision']:.4f}, macroR={mm['macro_recall']:.4f}, macroF1={mm['macro_f1']:.4f}, n_iteration={len(pred)}")

    # Shared fold definition by URL (same source interview is not split between folds).
    sgkf = StratifiedGroupKFold(n_splits=cfg["classical"]["cv_folds"], shuffle=True, random_state=cfg["seed"])
    folds = list(sgkf.split(np.zeros(len(y)), y, groups))
    fold_sizes = [{"fold": i, "n_train": len(ftr), "n_valid": len(fva), "classes_valid": pd.Series(y[fva]).value_counts().sort_index().tolist(), "unique_groups_valid": len(set(groups[fva]))} for i, (ftr, fva) in enumerate(folds)]
    save_json("cv_folds.json", {"strategy": "StratifiedGroupKFold by interview URL", "n_splits": 5, "seed": 42, "folds": fold_sizes})
    log("CV folds by interview URL: " + str([(f["n_train"], f["n_valid"], f["unique_groups_valid"]) for f in fold_sizes]))

    # Cache TF-IDF matrices per fold and per ngram to avoid repeated vectorization.
    mats = {}
    for ng in cfg["classical"]["ngram_grid"]:
        key = f"{ng[0]}-{ng[1]}"
        for fi, (ftr, fva) in enumerate(folds):
            vec = TfidfVectorizer(lowercase=cfg["text"]["tfidf_lowercase"], min_df=cfg["classical"]["min_df"],
                                  max_features=cfg["classical"]["max_features"], sublinear_tf=cfg["classical"]["sublinear_tf"],
                                  ngram_range=tuple(ng))
            mats[(key, fi)] = (vec.fit_transform([Xtr_text[i] for i in ftr]), vec.transform([Xtr_text[i] for i in fva]))
            if fi == 0: log(f"TF-IDF ngram={key} fold0 feature dimension={len(vec.vocabulary_)}")
    rows = []
    best = None
    t0 = time.time()
    for ng, cw, C in itertools.product(cfg["classical"]["ngram_grid"], cfg["classical"]["class_weight_grid"], cfg["classical"]["C_grid"]):
        key = f"{ng[0]}-{ng[1]}"
        oof = np.zeros(len(y), dtype=int)
        for fi, (ftr, fva) in enumerate(folds):
            A, B = mats[(key, fi)]
            clf = LogisticRegression(C=C, class_weight=cw, max_iter=cfg["classical"]["max_iter"], solver="lbfgs", random_state=cfg["seed"])
            clf.fit(A, y[ftr]); oof[fva] = clf.predict(B)
        met = metric_dict(y, oof)
        rec = {"ngram": key, "class_weight": cw or "none", "C": C, "cv_macro_f1": met["macro_f1"], "cv_accuracy": met["accuracy"],
               "cv_macro_precision": met["macro_precision"], "cv_macro_recall": met["macro_recall"]}
        rows.append(rec)
        # Highest OOF Macro-F1 wins; ties prefer smaller C then unigram for parsimony.
        rank = (rec["cv_macro_f1"], -C, key == "1-1")
        if best is None or rank > best[0]: best = (rank, rec, oof, met)
    grid = pd.DataFrame(rows).sort_values(["cv_macro_f1", "C"], ascending=[False, True])
    grid.to_csv(OUT / "classical_grid.csv", index=False, encoding="utf-8-sig")
    _, bc, oof, omet = best
    log(f"Best group-CV config: {bc}; search_seconds={time.time()-t0:.1f}")
    log(f"TF-IDF best OOF: acc={omet['accuracy']:.4f}, macroP={omet['macro_precision']:.4f}, macroR={omet['macro_recall']:.4f}, macroF1={omet['macro_f1']:.4f}, n_iteration={len(oof)}")
    # Persist OOF predictions for later error analysis.
    pd.DataFrame({"id": tr.index, "gold": [LABELS[i] for i in y], "prediction": [LABELS[i] for i in oof], **proba_cols(np.eye(len(LABELS))[oof])}).to_csv(OUT / "oof_tfidf.csv", index=False, encoding="utf-8-sig")

    # Final vectorizer + classifier refit on all official train, test once.
    ng = tuple(int(v) for v in bc["ngram"].split("-")); cw = None if bc["class_weight"] == "none" else bc["class_weight"]
    vec = TfidfVectorizer(lowercase=cfg["text"]["tfidf_lowercase"], min_df=cfg["classical"]["min_df"],
                          max_features=cfg["classical"]["max_features"], sublinear_tf=cfg["classical"]["sublinear_tf"], ngram_range=ng)
    t0 = time.time(); A = vec.fit_transform(Xtr_text); B = vec.transform(Xte_text)
    clf = LogisticRegression(C=bc["C"], class_weight=cw, max_iter=cfg["classical"]["max_iter"], solver="lbfgs", random_state=cfg["seed"])
    clf.fit(A, y); pred = clf.predict(B); proba = clf.predict_proba(B)
    met = metric_dict(yt, pred, proba)
    met.update({"model": "tfidf_lr", "config": bc, "feature_dimension": int(A.shape[1]), "train_seconds": time.time() - t0,
                "train_seconds_including_grid": time.time() - t0 if False else None, "lr_n_iter": int(clf.n_iter_[0]),
                "solver": "lbfgs", "max_iter": cfg["classical"]["max_iter"], "cv_oof": omet,
                "train_macro_f1_resubstitution": metric_dict(y, clf.predict(A))["macro_f1"],
                "data": {"n_train": len(tr), "n_test": len(te), "max_chars_train_truncated": 0, "separator": "[ANSWER]"}})
    save_json("metrics_tfidf.json", met); save_predictions(te, pred, proba, "predictions_tfidf.csv")
    joblib.dump({"vectorizer": vec, "classifier": clf}, OUT / "model_tfidf_lr.joblib")
    # Interpretable coefficients: tokens most associated with each class.
    names = np.asarray(vec.get_feature_names_out()); tops = {}
    for i, lab in enumerate(LABELS):
        idx = np.argsort(clf.coef_[i])[::-1][:30]
        tops[lab] = [{"token": str(names[j]), "coefficient": float(clf.coef_[i, j])} for j in idx]
    save_json("tfidf_top_features.json", tops)
    log(f"TF-IDF final test: acc={met['accuracy']:.4f}, macroP={met['macro_precision']:.4f}, macroR={met['macro_recall']:.4f}, macroF1={met['macro_f1']:.4f}; lr_iter={met['lr_n_iter']}; seconds={met['train_seconds']:.2f}")
    log("TF-IDF per-class F1: " + ", ".join(f"{k}={v['f1']:.4f}" for k, v in met["per_class"].items()))
    save_json("environment.json", {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__,
                                   "sklearn": sklearn.__version__, "cpu_logical": os.cpu_count()})
    log(f"Environment: Python {platform.python_version()}, scikit-learn {sklearn.__version__}, numpy {np.__version__}, pandas {pd.__version__}, logical CPUs {os.cpu_count()}")

if __name__ == "__main__":
    main()
