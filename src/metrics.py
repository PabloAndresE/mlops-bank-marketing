"""Metrics and evaluation artifacts.

Primary metric: average precision (PR-AUC). Justification is in the README; the short
version is that the target is ~11% positive and the business decision is a ranking one
(who do we call with a fixed number of agent-hours), so a threshold-free precision-recall
summary is the right scalar and accuracy is actively misleading.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on CI / headless runs
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: float = 0.10) -> float:
    """Share of all positives captured in the top-k fraction by score.

    This is the metric the campaign manager actually lives with: if we can only call 10%
    of the list, how many of the eventual subscribers are in that 10%?
    """
    n = max(1, int(round(k * len(y_score))))
    top = np.argsort(y_score)[::-1][:n]
    total_pos = y_true.sum()
    return float(y_true[top].sum() / total_pos) if total_pos else float("nan")


def compute(y_true, y_score, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)
    prevalence = float(y_true.mean())
    ap = float(average_precision_score(y_true, y_score))

    return {
        "average_precision": ap,
        # PR-AUC is bounded below by the prevalence, which differs by an order of
        # magnitude between our temporal splits. The ratio is what is comparable across
        # regimes; the raw AP alone would make the hardest split look like the easiest.
        "ap_lift_over_prevalence": ap / prevalence if prevalence else float("nan"),
        "prevalence": prevalence,
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "recall_at_10pct": recall_at_k(y_true, y_score, 0.10),
        "recall_at_20pct": recall_at_k(y_true, y_score, 0.20),
        # Calibration matters when the score feeds a budget decision, and it is where
        # class_weight="balanced" models are expected to look bad.
        "brier": float(brier_score_loss(y_true, y_score)),
    }


def evaluation_artifacts(y_true, y_score, outdir: Path, prefix: str = "val") -> list[Path]:
    """Write PR curve, ROC curve, confusion matrix and text report. Returns paths."""
    outdir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= 0.5).astype(int)
    paths: list[Path] = []

    prec, rec, _ = precision_recall_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec, prec, lw=2)
    ax.axhline(y_true.mean(), ls="--", c="grey", label=f"prevalence={y_true.mean():.3f}")
    ax.set(xlabel="Recall", ylabel="Precision",
           title=f"PR curve ({prefix}) AP={average_precision_score(y_true, y_score):.4f}")
    ax.legend()
    fig.tight_layout()
    p = outdir / f"{prefix}_pr_curve.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, lw=2)
    ax.plot([0, 1], [0, 1], ls="--", c="grey")
    ax.set(xlabel="FPR", ylabel="TPR",
           title=f"ROC ({prefix}) AUC={roc_auc_score(y_true, y_score):.4f}")
    fig.tight_layout()
    p = outdir / f"{prefix}_roc_curve.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["no", "yes"],
           yticklabels=["no", "yes"], xlabel="Predicted", ylabel="True",
           title=f"Confusion @0.5 ({prefix})")
    fig.tight_layout()
    p = outdir / f"{prefix}_confusion_matrix.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    p = outdir / f"{prefix}_classification_report.txt"
    p.write_text(
        classification_report(y_true, y_pred, target_names=["no", "yes"], zero_division=0),
        encoding="utf-8",
    )
    paths.append(p)
    return paths
