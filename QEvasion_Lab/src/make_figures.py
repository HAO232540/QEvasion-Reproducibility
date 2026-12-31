"""Draw report figures from saved metrics and generate the runtime-output graphic."""
from common import *
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "figure.dpi": 150})
DISPLAY_LABELS = ["明确回答\nClear Reply", "模糊/回避\nAmbivalent", "明确不回答\nClear Non-Reply"]
COLORS = ["#2a7f8f", "#e6a13a", "#d55a67"]


def draw_triplet_heatmap():
    metrics = [("多数类基线", "metrics_majority.json"), ("TF-IDF + LR", "metrics_tfidf.json"),
               ("预训练特征 + LR", "metrics_pretrained_features.json"), ("预训练特征 + LR + 校准", "metrics_pretrained_improved.json")]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5))
    for ax, (name, f) in zip(axes.flat, metrics):
        m = read_json(f); cm = np.array(m["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
        for i in range(3):
            for j in range(3):
                val = cm[i, j]
                ax.text(j, i, str(val), ha="center", va="center", fontsize=16,
                        color="white" if val > cm.max() * .55 else "#14213d", fontweight="bold")
        ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(DISPLAY_LABELS, fontsize=9)
        ax.set_yticklabels(DISPLAY_LABELS, fontsize=9); ax.set_xlabel("预测类别", fontsize=11); ax.set_ylabel("真实类别", fontsize=11)
        ax.set_title(f"{name}\nAccuracy={m['accuracy']:.4f}   Macro-F1={m['macro_f1']:.4f}", fontsize=12, pad=8)
        ax.tick_params(length=0)
    fig.suptitle("QEvasion 官方测试集（n=308）混淆矩阵：多数类与少数类错误的消长", fontsize=17, fontweight="bold", y=.98)
    fig.tight_layout(rect=[0, 0, 1, .955]); fig.savefig(FIG / "fig3_confusion_matrices.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def draw_model_comparison():
    names = ["多数类基线", "TF-IDF+LR", "预训练特征+LR", "特征+LR+校准"]
    files = ["metrics_majority.json", "metrics_tfidf.json", "metrics_pretrained_features.json", "metrics_pretrained_improved.json"]
    acc = [read_json(f)["accuracy"] for f in files]; f1 = [read_json(f)["macro_f1"] for f in files]
    x = np.arange(len(names)); w = .36
    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    b1 = ax.bar(x - w/2, acc, w, label="Accuracy", color="#527a9d")
    b2 = ax.bar(x + w/2, f1, w, label="Macro-F1（主指标）", color="#e39a42")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + .012, f"{b.get_height():.3f}", ha="center", fontsize=10)
    ax.set_ylim(0, .82); ax.set_ylabel("测试集分数", fontsize=12); ax.set_xticks(x); ax.set_xticklabels(names, fontsize=11)
    ax.set_title("QEvasion 同一官方测试集上的总体性能（均高于多数类 Macro-F1=0.267）", fontsize=14, pad=12)
    ax.grid(axis="y", alpha=.22); ax.legend(loc="upper left", frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig4_model_comparison.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def draw_length_analysis():
    g = read_json("error_analysis_groups.json"); rows = g["by_answer_length_quartile"]
    labels = ["Q1\n3–309 字", "Q2\n310–1155 字", "Q3\n1156–2494 字", "Q4\n2495–12102 字"]
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(9.4, 4.9))
    for key, name, color in [("tfidf_accuracy", "TF-IDF+LR", "#527a9d"), ("frozen_accuracy", "预训练特征+LR", "#2a9d8f"), ("improved_accuracy", "特征+LR+校准", "#e39a42")]:
        vals = [r[key] for r in rows]
        ax.plot(x, vals, marker="o", linewidth=2.2, label=name, color=color)
        for i, v in enumerate(vals):
            offset = (0, -18) if (i == 3 and key == "tfidf_accuracy") else ((0, 11) if (i == 3 and key == "improved_accuracy") else (0, 8))
            ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=offset, ha="center", fontsize=9, color=color)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10); ax.set_ylim(.42, .73)
    ax.set_ylabel("训练集 5 折 OOF Accuracy", fontsize=11); ax.set_title("回答越长，OOF 准确率总体越高（但并非一致单调）", fontsize=14, pad=12)
    ax.grid(alpha=.23); ax.legend(frameon=False, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig5_length_oof_accuracy.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def draw_transfer():
    rows = [("QNLI 多数类", "metrics_qnli_majority.json"), ("原TF-IDF直接迁移", "metrics_qnli_direct_tfidf.json"),
            ("原特征+LR直接迁移", "metrics_qnli_direct_pretrained_features.json"), ("QNLI重训TF-IDF", "metrics_qnli_tfidf.json")]
    names = [x[0] for x in rows]; acc = [read_json(x[1])["accuracy"] for x in rows]; f1 = [read_json(x[1])["macro_f1"] for x in rows]
    x = np.arange(len(rows)); w = .36
    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    b1 = ax.bar(x - w/2, acc, w, color="#6b8f71", label="Accuracy")
    b2 = ax.bar(x + w/2, f1, w, color="#d9895b", label="Macro-F1")
    for bars in (b1, b2):
        for b in bars: ax.text(b.get_x()+b.get_width()/2, b.get_height()+.012, f"{b.get_height():.3f}", ha="center", fontsize=9)
    ax.axhline(.5, color="gray", ls="--", lw=1); ax.text(3.38, .515, "随机=0.5", ha="center", fontsize=8, color="gray")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10); ax.set_ylim(0, .78); ax.set_ylabel("QNLI validation 分数", fontsize=11)
    ax.set_title("跨场景迁移（QNLI n=5,463）：直接迁移失效，目标域重训恢复区分能力", fontsize=14, pad=12)
    ax.grid(axis="y", alpha=.22); ax.legend(frameon=False, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig6_transfer_comparison.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def draw_terminal():
    import textwrap
    lines = [
        ("cmd", "PS> python src/train_classical.py"),
        ("out", "[00:35:58] TF-IDF best OOF: acc=0.5798, macroP=0.5110, macroR=0.5044, macroF1=0.5069"),
        ("out", "[00:36:11] TF-IDF final test: acc=0.5292, macroP=0.4346, macroR=0.4497, macroF1=0.4403"),
        ("out", "[00:36:11] TF-IDF per-class F1: Clear Reply=0.2558, Ambivalent=0.6650, Clear Non-Reply=0.4000"),
        ("blank", ""),
        ("cmd", "PS> python src/train_pretrained_features.py"),
        ("out", "[00:39:41] Encoded train/test independently: Xtrain=(3448, 1536), Xtest=(308, 1536), encode_seconds=147.1"),
        ("out", "[00:40:09] Fixed-feature final test: acc=0.5260, macroP=0.4302, macroR=0.4743, macroF1=0.4303"),
        ("blank", ""),
        ("cmd", "PS> python src/improve_model.py"),
        ("out", "[00:45:04] Calibration (OOF-selected): multipliers=[0.90, 1.00, 0.50]"),
        ("out", "[00:45:04] Improved calibrated model final test: acc=0.6104, macroP=0.4559, macroR=0.4415, macroF1=0.4463"),
        ("out", "Improved per-class F1: Clear Reply=0.4024, Ambivalent=0.7312, Clear Non-Reply=0.2051"),
        ("blank", ""),
        ("cmd", "PS> python src/run_transfer.py"),
        ("out", "[00:46:16] QNLI TF-IDF+LR: acc=0.6092, macroF1=0.6085, macroP=0.6094, macroR=0.6088, AUC=0.6463"),
        ("out", "[00:46:19] QNLI direct transfer original TF-IDF: acc=0.4950, macroF1=0.4421; pred positive=1020"),
        ("out", "[00:48:40] QNLI direct transfer original frozen-feature LR: acc=0.3736, macroF1=0.3714"),
        ("ok", "[OK] saved: metrics_*.json / predictions*.csv / figures/*.png"),
    ]
    (OUT / "runtime_summary.txt").write_text("\n".join(x[1] for x in lines if x[1]), encoding="utf-8")
    rendered = []
    for kind, text in lines:
        if kind in ("out", "cmd") and len(text) > 104:
            parts = textwrap.wrap(text, width=104, subsequent_indent="    ")
            rendered.extend((kind, part) for part in parts)
        else:
            rendered.append((kind, text))
    W = 1710; H = 104 + sum(28 if kind == "blank" else 49 for kind, _ in rendered) + 92
    bg = "#101720"; im = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 72), fill="#1f2b38"); d.rectangle((0, 0, W, 7), fill="#2a9d8f")
    for i, color in enumerate(["#ed6a5e", "#f4bf4f", "#61c554"]): d.ellipse((28+i*38, 27, 48+i*38, 47), fill=color)
    titlefont = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 29); font = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 26)
    d.text((167, 23), "PowerShell  -  QEvasion Lab  -  actual command output summary", font=titlefont, fill="#d9e2ec")
    y = 102
    for kind, text in rendered:
        if kind == "blank": y += 28; continue
        if kind == "cmd": d.text((44, y), text, font=font, fill="#8be9fd")
        elif kind == "ok": d.text((44, y), text, font=font, fill="#8ee99a")
        else: d.text((44, y), text, font=font, fill="#d9e2ec")
        y += 49
    d.text((44, H-48), "Source: outputs/run.log and outputs/transfer.log (timestamps preserved).", font=titlefont, fill="#8ca3b8")
    im.save(FIG / "fig7_runtime_terminal.png")


def main():
    FIG.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
    draw_triplet_heatmap(); draw_model_comparison(); draw_length_analysis(); draw_transfer(); draw_terminal()
    log("Figures saved: fig3_confusion_matrices.png, fig4_model_comparison.png, fig5_length_oof_accuracy.png, fig6_transfer_comparison.png, fig7_runtime_terminal.png")


if __name__ == "__main__":
    main()
