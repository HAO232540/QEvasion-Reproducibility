"""Post-hoc class-prior calibration on OOF probabilities, then one final test evaluation."""
from common import *
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score


def main():
    test = pd.read_csv(OUT / "predictions_pretrained_features.csv")
    oof = pd.read_csv(OUT / "oof_pretrained_features.csv")
    cols = [f"prob_{lab}" for lab in LABELS]
    P = oof[cols].to_numpy(float)
    y = oof.gold.map(LABEL2ID).to_numpy()
    best = None
    # Coarse grid fixed in advance; no test labels are used in this search.
    for m_clear in np.arange(0.60, 1.201, 0.05):
        for m_nonreply in np.arange(0.40, 1.201, 0.05):
            multipliers = np.array([m_clear, 1.0, m_nonreply])
            pred = (P * multipliers).argmax(1)
            f1 = f1_score(y, pred, average="macro")
            if best is None or f1 > best[0] + 1e-12:
                best = (float(f1), float(m_clear), float(m_nonreply), float(accuracy_score(y, pred)))
    _, m_clear, m_nonreply, _ = best
    multipliers = np.array([m_clear, 1.0, m_nonreply])
    pred_oof = (P * multipliers).argmax(1)
    base_oof = P.argmax(1)
    Pt = test[cols].to_numpy(float)
    yt = test.gold.map(LABEL2ID).to_numpy()
    pt = (Pt * multipliers).argmax(1)
    base_t = Pt.argmax(1)
    met = metric_dict(yt, pt)
    met.update({
        "model": "minilm_frozen_lr_calibrated", "checkpoint": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "feature_dimension": 1536, "max_length": 128,
        "base_model_config": {"C": 0.1, "class_weight": "balanced", "solver": "lbfgs"},
        "multipliers": {"Clear Reply": m_clear, "Ambivalent": 1.0, "Clear Non-Reply": m_nonreply},
        "selection": "固定粗网格（步长0.05）在训练集5折OOF概率上最大化Macro-F1；仅选择一次后在官方测试集评估一次，不使用测试标签调参。",
        "oof_before": {"accuracy": float(accuracy_score(y, base_oof)), "macro_f1": float(f1_score(y, base_oof, average="macro"))},
        "oof_after": {"accuracy": float(accuracy_score(y, pred_oof)), "macro_f1": float(f1_score(y, pred_oof, average="macro"))},
        "test_before": {"accuracy": float(accuracy_score(yt, base_t)), "macro_f1": float(f1_score(yt, base_t, average="macro"))},
    })
    save_json("metrics_pretrained_improved.json", met)
    out = test.copy()
    out["prediction_argmax"] = [LABELS[i] for i in base_t]
    out["prediction"] = [LABELS[i] for i in pt]
    out["correct"] = (pt == yt).astype(int)
    for i, lab in enumerate(LABELS):
        out[f"calibrated_prob_{lab}"] = (Pt * multipliers)[:, i] / (Pt * multipliers).sum(1)
    out.to_csv(OUT / "predictions_pretrained_improved.csv", index=False, encoding="utf-8-sig")
    log(f"Calibration (OOF-selected): multipliers={multipliers.tolist()}; OOF acc={met['oof_before']['accuracy']:.4f}->{met['oof_after']['accuracy']:.4f}, macroF1={met['oof_before']['macro_f1']:.4f}->{met['oof_after']['macro_f1']:.4f}")
    log(f"Improved calibrated model final test: acc={met['accuracy']:.4f}, macroP={met['macro_precision']:.4f}, macroR={met['macro_recall']:.4f}, macroF1={met['macro_f1']:.4f}")
    log("Improved per-class F1: " + ", ".join(f"{k}={v['f1']:.4f}" for k, v in met["per_class"].items()))
    log("Improved confusion: " + str(met["confusion_matrix"]))


if __name__ == "__main__":
    main()
