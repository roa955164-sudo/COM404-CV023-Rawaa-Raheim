import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.results.read_text(encoding="utf-8"))

    hog_r = data["hog_svm"]
    cnn_r = data["cnn"]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, title, cm in zip(
        axes,
        [hog_r["model"], cnn_r["model"]],
        [np.array(hog_r["confusion_matrix"]), np.array(cnn_r["confusion_matrix"])],
    ):
        ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["cat", "dog"])
        ax.set_yticklabels(["cat", "dog"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    plt.tight_layout()
    plt.savefig(args.out_dir / "confusion_matrices.png", dpi=200)
    plt.close()

    labels = ["Test Acc", "Macro F1"]
    hog_vals = [hog_r["test_acc"], hog_r["test_macro_f1"]]
    cnn_vals = [cnn_r["test_acc"], cnn_r["test_macro_f1"]]

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - w / 2, hog_vals, width=w, label="HOG + LinearSVC")
    ax.bar(x + w / 2, cnn_vals, width=w, label="Fine-Tuned ResNet18")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_title("CV-023 Model Comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig(args.out_dir / "metrics_comparison.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
