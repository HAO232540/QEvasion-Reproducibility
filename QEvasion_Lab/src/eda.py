"""Audit the pinned QEvasion release and draw the two EDA figures."""
from common import *

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "figure.dpi": 150})

def main():
    FIG.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
    tr = pd.read_parquet(DATA / "train.parquet")
    te = pd.read_parquet(DATA / "test.parquet")
    log(f"EDA start: train={tr.shape}, test={te.shape}")
    audit = {}
    for name, df in [("train", tr), ("test", te)]:
        cols = {}
        for c in df.columns:
            s = df[c]
            stringish = s.dtype.kind in "OUS" or str(s.dtype) in ("str", "string") or str(s.dtype).startswith("string")
            empty = int((s.fillna("").astype(str).str.strip() == "").sum()) if stringish else 0
            cols[c] = {"dtype": str(df[c].dtype), "missing": int(s.isna().sum()), "empty_string": empty}
        q = df.question.astype(str).str.strip()
        a = df.interview_answer.astype(str).str.strip()
        essential_missing = int(((q == "") | (a == "") | df.clarity_label.isna() | df.evasion_label.isna()).sum())
        audit[name] = {"rows": len(df), "columns": len(df.columns), "columns_detail": cols,
                       "essential_fields_missing_samples": essential_missing,
                       "exact_duplicate_rows": int(df.duplicated().sum()),
                       "duplicate_question": int(df.question.duplicated().sum()),
                       "duplicate_qa_pair": int(df.duplicated(["question", "interview_answer"]).sum()),
                       "clarity_counts": df.clarity_label.value_counts().reindex(LABELS).fillna(0).astype(int).to_dict(),
                       "evasion_counts": df.evasion_label.value_counts().to_dict(),
                       "question_chars": {"mean": float(df.question.str.len().mean()), "std": float(df.question.str.len().std()),
                                          "median": float(df.question.str.len().median()), "min": int(df.question.str.len().min()), "max": int(df.question.str.len().max())},
                       "answer_chars": {"mean": float(df.interview_answer.str.len().mean()), "std": float(df.interview_answer.str.len().std()),
                                        "median": float(df.interview_answer.str.len().median()), "min": int(df.interview_answer.str.len().min()), "max": int(df.interview_answer.str.len().max())},
                       "question_words": {"mean": float(df.question.str.split().str.len().mean())},
                       "answer_words": {"mean": float(df.interview_answer.str.split().str.len().mean())}}
    audit["overlap"] = {
        "train_test_question_exact": int(len(set(tr.question.astype(str).str.strip()) & set(te.question.astype(str).str.strip()))),
        "train_test_qa_pair_exact": int(len(set(zip(tr.question, tr.interview_answer)) & set(zip(te.question, te.interview_answer)))),
        "train_test_url_exact": int(len(set(tr.url.dropna()) & set(te.url.dropna()))),
        "train_urls_missing": int(tr.url.isna().sum()), "test_urls_missing": int(te.url.isna().sum()),
        "train_titles_missing": int(tr.title.isna().sum()), "test_titles_missing": int(te.title.isna().sum()),
        "train_presidents_missing": int(tr.president.isna().sum()), "test_presidents_missing": int(te.president.isna().sum()),
    }
    audit["notes"] = [
        "Missing-sample in Table 1 counts essential modeling fields (question, answer, clarity_label, evasion_label), not optional metadata.",
        "Official test has metadata columns title/date/president/gpt*/annotator* stripped; these are not modeling inputs.",
        "Lengths use Python len() on raw trimmed-untouched strings, in Unicode characters, before any truncation.",
    ]
    save_json("eda_audit.json", audit)
    strings = []
    for name, df in [("train", tr), ("test", te)]:
        for c in df.columns:
            d = audit[name]["columns_detail"][c]
            if d["missing"] or d["empty_string"]:
                strings.append(f"{name}.{c}: missing={d['missing']}, empty={d['empty_string']}")
    strings += [f"overlap: {audit['overlap']}"]
    (OUT / "eda_missingness.txt").write_text("\n".join(strings), encoding="utf-8")
    log("Audit saved. Key results: " + " | ".join(strings[:4]))

    # Class-wise descriptive table
    desc = []
    for split, df in [("train", tr), ("test", te)]:
        for lab in LABELS:
            part = df[df.clarity_label == lab]
            desc.append({"split": split, "clarity_label": lab, "n": len(part),
                         "question_chars_mean": part.question.str.len().mean(),
                         "answer_chars_mean": part.interview_answer.str.len().mean(),
                         "answer_chars_median": part.interview_answer.str.len().median(),
                         "answer_words_mean": part.interview_answer.str.split().str.len().mean()})
    pd.DataFrame(desc).to_csv(OUT / "length_by_label.csv", index=False, encoding="utf-8-sig")
    tr_len = tr.assign(q_len=tr.question.str.len(), a_len=tr.interview_answer.str.len())
    tr_len[["q_len", "a_len", "clarity_label", "evasion_label", "president", "title"]].to_csv(OUT / "train_lengths.csv", index=False, encoding="utf-8-sig")

    # Group descriptive stats on train metadata. Test metadata cannot support group analysis.
    group_rows = []
    for prefix, keys in [("president", ["president"]), ("title", ["title"])]:
        for key, g in tr.groupby(keys[0]):
            rec = {"group_type": prefix, "group": key, "n": len(g)}
            for lab in LABELS:
                rec[lab] = int((g.clarity_label == lab).sum())
            group_rows.append(rec)
    groups = pd.DataFrame(group_rows)
    groups.to_csv(OUT / "group_stats_train.csv", index=False, encoding="utf-8-sig")
    title_counts = tr.title.value_counts()
    audit["group_summary"] = {"presidents": tr.president.value_counts().to_dict(), "n_titles": int(tr.title.nunique()),
                              "title_max": int(title_counts.max()), "title_median": float(title_counts.median()),
                              "title_top10": title_counts.head(10).to_dict(),
                              "titles_lt5": int((title_counts < 5).sum())}
    save_json("eda_audit.json", audit)

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})
    colors = {"Clear Reply": "#2a9d8f", "Ambivalent": "#e9a23b", "Clear Non-Reply": "#d1495b"}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]})
    ct = pd.DataFrame({"train": tr.clarity_label.value_counts().reindex(LABELS), "test": te.clarity_label.value_counts().reindex(LABELS)})
    ax = axes[0]
    x = np.arange(len(LABELS)); w = .36
    b1 = ax.bar(x - w/2, ct.train, w, label="训练集 n=3,448", color="#2f5d8a")
    b2 = ax.bar(x + w/2, ct.test, w, label="官方测试集 n=308", color="#8ecae6")
    for bars, total in [(b1, len(tr)), (b2, len(te))]:
        for b in bars:
            v = b.get_height(); ax.text(b.get_x()+b.get_width()/2, v+30, f"{int(v)}\n({v/total*100:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, ["Clear Reply\n明确回答", "Ambivalent\n模糊/回避", "Clear Non-Reply\n明确不回答"], fontsize=9.5)
    ax.set_ylabel("样本数"); ax.set_ylim(0, 2450); ax.set_title("(a) 高层标签分布：训练集与测试集", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax = axes[1]
    ev_order = tr.evasion_label.value_counts().index
    emap = tr.groupby("evasion_label").clarity_label.first().to_dict()
    vals = tr.evasion_label.value_counts().reindex(ev_order)
    ax.barh(range(len(ev_order)), vals.values, color=[colors[emap[k]] for k in ev_order])
    ax.set_yticks(range(len(ev_order)), [f"{k}  ({emap[k]})" for k in ev_order], fontsize=8.7)
    ax.invert_yaxis()
    for i, v in enumerate(vals.values): ax.text(v+12, i, str(int(v)), va="center", fontsize=8.5)
    ax.set_xlim(0, 1180); ax.set_xlabel("训练集样本数"); ax.set_title("(b) 九类细粒度策略分布（颜色=专属高层类别）", fontsize=12.5, fontweight="bold")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=colors[k], label=k) for k in LABELS], loc="lower right", fontsize=8, frameon=True)
    fig.suptitle("QEvasion 标签体系：明显类别不均衡与细粒度语义层级", fontsize=15, fontweight="bold", y=1.015)
    fig.tight_layout(); fig.savefig(FIG / "fig1_label_distribution.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    for ax, col, title in [(axes[0], "q_len", "(a) 问题长度（字符，对数横轴）"), (axes[1], "a_len", "(b) 回答长度（字符，对数横轴）")]:
        sns.histplot(data=tr_len, x=col, hue="clarity_label", hue_order=LABELS, palette=colors, stat="density",
                     common_norm=False, element="step", fill=True, alpha=.18, linewidth=2.0, bins=32, log_scale=True, ax=ax, legend=(col == "q_len"))
        for lab in LABELS:
            med = tr_len.loc[tr_len.clarity_label == lab, col].median()
            ax.axvline(med, color=colors[lab], ls="--", lw=1.0, alpha=.7)
        ax.set_title(title, fontsize=12.5, fontweight="bold")
        ax.set_xlabel("字符数（log 刻度）"); ax.set_ylabel("组内密度")
        if col == "a_len":
            ax.set_xlim(10, 13000)
            ax.text(.02, .97, "虚线：组内中位数\n" + "\n".join(f"{lab}: {tr_len.loc[tr_len.clarity_label==lab,col].median():.0f}" for lab in LABELS), transform=ax.transAxes, va="top", fontsize=8.5, bbox=dict(facecolor="white", alpha=.85, edgecolor="#cccccc"))
    fig.suptitle("长度分布按回答清晰度分组：回答长度右偏，类别间分布存在重叠", fontsize=14.5, fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(FIG / "fig2_length_by_class.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    log(f"EDA done. Figures: fig1_label_distribution.png, fig2_length_by_class.png; group summary {audit['group_summary']}")

if __name__ == "__main__":
    main()
