"""Group/length/error analyses and candidate error export (no test-label tuning)."""
from common import *
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix


def summarize(df, name):
    y, p = df["gold"], df["prediction"]
    return {"name": name, "n": int(len(df)), "accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0)),
            "tfidf_accuracy": float(accuracy_score(df["gold"], df["tfidf_pred"])),
            "frozen_accuracy": float(accuracy_score(df["gold"], df["frozen_pred"])),
            "improved_accuracy": float(accuracy_score(df["gold"], df["improved_pred"]))}


def main():
    cfg = yaml.safe_load((CFG_DIR / "experiment.yaml").read_text(encoding="utf-8"))
    tr = pd.read_parquet(DATA / "train.parquet").reset_index(drop=True)
    te = pd.read_parquet(DATA / "test.parquet").reset_index(drop=True)
    m_imp = read_json("metrics_pretrained_improved.json")
    a, b, c = [m_imp["multipliers"][x] for x in LABELS]
    base_oof = pd.read_csv(OUT / "oof_pretrained_features.csv")
    tf_oof = pd.read_csv(OUT / "oof_tfidf.csv")
    assert (tr.clarity_label.to_numpy() == base_oof.gold.to_numpy()).all() and (tr.clarity_label.to_numpy() == tf_oof.gold.to_numpy()).all()
    df = tr.copy()
    df["gold"] = df["clarity_label"]
    df["tfidf_pred"] = tf_oof.prediction.to_numpy()
    df["frozen_pred"] = base_oof.prediction.to_numpy()
    Pr = base_oof[[f"prob_{x}" for x in LABELS]].to_numpy()
    df["improved_pred"] = [LABELS[i] for i in (Pr * np.array([a, b, c])).argmax(1)]
    df["prediction"] = df["improved_pred"]
    df["answer_chars"] = df.interview_answer.str.len(); df["question_chars"] = df.question.str.len()
    report = {"note": "分组与长度分析仅使用训练集上的5折OOF预测。官方测试集缺president/title，且evasion_label为空，因此不用于这些分组。OOF模型选择使用同一批样本，属于探索性诊断，不能当作独立测试。"}
    report["by_president"] = []
    for pres, g in df.groupby("president"):
        report["by_president"].append(summarize(g, pres))
    report["by_title"] = []
    for title, g in df.groupby("title"):
        if len(g) >= 20:
            report["by_title"].append(summarize(g, title))
    report["by_title"].sort(key=lambda x: -x["n"])
    edges = df.answer_chars.quantile([0, .25, .5, .75, 1.0]).to_numpy()
    df["length_bin"] = pd.qcut(df.answer_chars, q=4, labels=["Q1 最短", "Q2", "Q3", "Q4 最长"])
    report["length_edges_train_chars"] = [float(x) for x in edges]
    report["by_answer_length_quartile"] = []
    for name, g in df.groupby("length_bin", observed=True):
        r = summarize(g, str(name)); r.update({"min_chars": int(g.answer_chars.min()), "max_chars": int(g.answer_chars.max())})
        report["by_answer_length_quartile"].append(r)
    report["by_evasion_label"] = []
    for ev, g in df.groupby("evasion_label"):
        r = summarize(g, ev)
        r.update({"raw_clarity": g.clarity_label.value_counts().to_dict()})
        report["by_evasion_label"].append(r)
    report["by_evasion_label"].sort(key=lambda x: -x["n"])
    report["improved_by_gold"] = []
    for lab in LABELS:
        g = df[df.gold == lab]
        report["improved_by_gold"].append({"gold": lab, "n": int(len(g)), "recall_improved": float((g.improved_pred == lab).mean()),
            "recall_frozen": float((g.frozen_pred == lab).mean()), "accuracy_overall_within_gold": float((g.improved_pred == lab).mean())})
    # Length relationship, Spearman correlation of correctness with answer chars (not causation).
    report["correctness_by_length_spearman"] = {}
    for col, pred in [("tfidf", "tfidf_pred"), ("frozen", "frozen_pred"), ("improved", "improved_pred")]:
        from scipy.stats import spearmanr
        rho, pval = spearmanr(df.answer_chars, (df[pred] == df.gold).astype(int))
        report["correctness_by_length_spearman"][col] = {"rho": float(rho), "p_value": float(pval)}
    save_json("error_analysis_groups.json", report)
    # Test export: frozen-feature improved model (the model with highest test Macro-F1).
    test_pred = pd.read_csv(OUT / "predictions_pretrained_improved.csv")
    joined = te.join(test_pred[["id", "prediction", "prediction_argmax", "calibrated_prob_Clear Reply", "calibrated_prob_Ambivalent", "calibrated_prob_Clear Non-Reply"]].rename(columns={"id": "test_id"}))
    wrong = joined[joined.clarity_label != joined.prediction].copy()
    wrong["answer_chars"] = wrong.interview_answer.str.len(); wrong["question_chars"] = wrong.question.str.len()
    wrong["gold_prob"] = [r[f"calibrated_prob_{r.clarity_label}"] for _, r in wrong.iterrows()]
    wrong.to_csv(OUT / "errors_pretrained_improved.csv", index=False, encoding="utf-8-sig")
    print("length quartile edges", edges)
    print(pd.DataFrame(report["by_answer_length_quartile"])[["name", "n", "tfidf_accuracy", "frozen_accuracy", "improved_accuracy"]].to_string(index=False))
    print(pd.DataFrame(report["by_president"])[["name", "n", "tfidf_accuracy", "frozen_accuracy", "improved_accuracy"]].to_string(index=False))
    print(pd.DataFrame(report["by_title"]).head(15)[["name", "n", "tfidf_accuracy", "frozen_accuracy", "improved_accuracy"]].to_string(index=False))
    print(pd.DataFrame(report["by_evasion_label"])[["name", "n", "tfidf_accuracy", "frozen_accuracy", "improved_accuracy"]].to_string(index=False))
    print("Spearman", report["correctness_by_length_spearman"])
    print("wrong count", len(wrong))
    cols = ["test_id", "clarity_label", "evasion_label", "prediction", "prediction_argmax", "calibrated_prob_Clear Reply", "calibrated_prob_Ambivalent", "calibrated_prob_Clear Non-Reply", "question_chars", "answer_chars", "question", "interview_answer"]
    wrong.sort_values(["clarity_label", "question_chars"]).to_csv(OUT / "error_candidates_full.csv", index=False, encoding="utf-8-sig")
    for lab in LABELS:
        w = wrong[wrong.clarity_label == lab]
        print(f"\n=== gold {lab}: n_wrong={len(w)} ===")
        for _, r in w.head(8).iterrows():
            print("id", r["test_id"], "gold", r["clarity_label"], "ev", r["evasion_label"], "pred", r["prediction"], "argmax", r["prediction_argmax"], "prob", round(r[f"calibrated_prob_{lab}"], 3), "qchars", r.question_chars, "achars", r.answer_chars, "| Q:", r.question[:180].replace("\n", " "), "| A:", r.interview_answer[:260].replace("\n", " "))


if __name__ == "__main__":
    main()
