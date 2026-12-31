"""Unified field adapter: map related QA/response-clarity datasets to one internal schema.

Internal example fields: id, text_a, text_b, label, group, original_label.
Labels are dataset-local strings; the shared evaluation code only needs y_true/y_pred.
"""
from __future__ import annotations
import pandas as pd


def adapt_qevasion(df: pd.DataFrame, split: str) -> pd.DataFrame:
    return pd.DataFrame({
        "id": [f"qevasion_{split}_{i:04d}" for i in range(len(df))],
        "text_a": df["question"].astype(str).str.strip(),
        "text_b": df["interview_answer"].astype(str).str.strip(),
        "label": df["clarity_label"].astype(str),
        "group": df["url"].fillna("missing_url"),
        "original_label": df["evasion_label"].fillna("") if "evasion_label" in df else "",
    })


def adapt_qnli(df: pd.DataFrame, split: str) -> pd.DataFrame:
    # GLUE QNLI: 1 = entailment ("sentence contains the answer"), 0 = not entailment.
    return pd.DataFrame({
        "id": [f"qnli_{split}_{i:04d}" for i in range(len(df))],
        "text_a": df["question"].astype(str).str.strip(),
        "text_b": df["sentence"].astype(str).str.strip(),
        "label": df["label"].map({1: "contains_answer", 0: "not_contains_answer"}),
        "group": "missing_interview_id",  # QNLI release has no interview grouping field
        "original_label": df["label"].astype(int),
    })
