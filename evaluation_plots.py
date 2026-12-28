"""Create a binary confusion matrix and ROC curve from saved test predictions."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    if not all((args.input_dir / name).exists() for name in
               ("y_true.npy", "y_pred.npy", "y_pred_prob.npy")):
        parser.error("Missing prediction files. Run multidomain.py first.")
    y_true = np.load(args.input_dir / "y_true.npy")
    y_pred = np.load(args.input_dir / "y_pred.npy")
    y_prob = np.load(args.input_dir / "y_pred_prob.npy")
    if y_prob.shape != (len(y_true), 2) or len(y_pred) != len(y_true):
        raise ValueError("Expected one pair of binary sentiment probabilities per test review.")
    if not np.isin(y_true, [0, 1]).all() or not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Expected binary labels 0 and 1.")
    if np.unique(y_true).size != 2:
        raise ValueError("ROC analysis requires both negative and positive test examples.")
    labels = ["Negative", "Positive"]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(confusion_matrix(y_true, y_pred, labels=[0, 1]),
                annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual", title="Yelp test confusion matrix")
    fig.tight_layout()
    fig.savefig(args.input_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(fpr, tpr, label=f"Positive class AUC = {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Yelp test ROC curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(args.input_dir / "roc_curve.png", dpi=150)
    plt.close(fig)
    print(f"Plots saved in {args.input_dir}")


if __name__ == "__main__":
    main()
