import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.neighbors import KNeighborsClassifier

from src.preprocessing import fit_scaler, transform_features
from src.knn import predict_batch


def run_five_fold_cv(X_train_raw, y_train, k_values=None, random_state=42):
    if k_values is None:
        k_values = list(range(1, 26))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    folds = list(skf.split(X_train_raw, y_train))

    cv_accuracies = []

    for i in range(len(k_values)):
        k = k_values[i]
        fold_accuracies = []
        for j in range(len(folds)):
            train_idx, val_idx = folds[j]
            X_f_train = X_train_raw[train_idx]
            y_f_train = y_train[train_idx]
            X_f_val = X_train_raw[val_idx]
            y_f_val = y_train[val_idx]

            mean, std = fit_scaler(X_f_train)
            X_f_train_scaled = transform_features(X_f_train, mean, std)
            X_f_val_scaled = transform_features(X_f_val, mean, std)

            preds = predict_batch(X_f_train_scaled, y_f_train, X_f_val_scaled, k)
            fold_accuracies.append(accuracy_score(y_f_val, preds))

        cv_accuracies.append(float(np.mean(fold_accuracies)))

    best_score = max(cv_accuracies)
    best_k = k_values[0]
    for i in range(len(k_values)):
        if cv_accuracies[i] == best_score and k_values[i] % 2 == 1:
            best_k = k_values[i]
            break
    else:
        for i in range(len(k_values)):
            if cv_accuracies[i] == best_score:
                best_k = k_values[i]
                break

    return {
        "k_values": k_values,
        "cv_accuracies": cv_accuracies,
        "best_k": best_k,
        "best_cv_accuracy": best_score,
    }


def evaluate_model(y_true, y_pred, target_names=None):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro")),
        "recall": float(recall_score(y_true, y_pred, average="macro")),
        "f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report_text": classification_report(
            y_true, y_pred, target_names=target_names
        ),
        "classification_report_dict": classification_report(
            y_true, y_pred, target_names=target_names, output_dict=True
        ),
    }


def verify_against_sklearn(X_train_scaled, y_train, X_test_scaled, k):
    custom_preds = predict_batch(X_train_scaled, y_train, X_test_scaled, k)
    sk_model = KNeighborsClassifier(
        n_neighbors=k,
        metric="euclidean",
        weights="uniform",
    )
    sk_model.fit(X_train_scaled, y_train)
    sklearn_preds = sk_model.predict(X_test_scaled)

    is_exact_match = bool(np.array_equal(custom_preds, sklearn_preds))

    return {
        "custom_preds": custom_preds,
        "sklearn_preds": sklearn_preds,
        "is_exact_match": is_exact_match,
    }


def plot_cv_accuracy(k_values, cv_accuracies, best_k):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    percentages = [score * 100.0 for score in cv_accuracies]
    ax.plot(k_values, percentages, marker="o", linewidth=2, color="#2563eb", label="5-Fold CV Accuracy")

    best_idx = k_values.index(best_k)
    best_pct = percentages[best_idx]
    ax.scatter([best_k], [best_pct], color="#dc2626", s=110, zorder=5, label=f"Optimal K = {best_k} ({best_pct:.2f}%)")
    ax.axvline(best_k, color="#dc2626", linestyle="--", alpha=0.5)

    ax.set_title("5-Fold Cross-Validation Accuracy Across K Values", fontsize=12, fontweight="bold")
    ax.set_xlabel("Number of Neighbors (K)", fontsize=10)
    ax.set_ylabel("Accuracy (%)", fontsize=10)
    ax.set_xticks(k_values[::2])
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm, target_names):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    short_names = [name.replace("Iris ", "") for name in target_names]
    tick_marks = np.arange(len(short_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(short_names, fontsize=10)
    ax.set_yticklabels(short_names, fontsize=10)

    threshold = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text_color = "white" if cm[i, j] > threshold else "#111827"
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=text_color,
                fontsize=12,
                fontweight="bold",
            )

    ax.set_title("Confusion Matrix (Test Set)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Species", fontsize=10)
    ax.set_ylabel("Actual Species", fontsize=10)
    fig.tight_layout()
    return fig


def plot_neighbor_scatter(
    X_train_raw,
    y_train,
    query_raw,
    nearest_indices,
    feature_names,
    target_names,
    x_idx=2,
    y_idx=3,
):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = ["#16a34a", "#2563eb", "#9333ea"]

    for cls in range(len(target_names)):
        mask = y_train == cls
        ax.scatter(
            X_train_raw[mask, x_idx],
            X_train_raw[mask, y_idx],
            c=colors[cls],
            label=target_names[cls],
            alpha=0.72,
            s=55,
            edgecolors="white",
            linewidth=0.6,
        )

    for i in range(len(nearest_indices)):
        idx = nearest_indices[i]
        ax.plot(
            [query_raw[x_idx], X_train_raw[idx, x_idx]],
            [query_raw[y_idx], X_train_raw[idx, y_idx]],
            color="#374151",
            linestyle="--",
            linewidth=1.0,
            alpha=0.7,
        )

    ax.scatter(
        X_train_raw[nearest_indices, x_idx],
        X_train_raw[nearest_indices, y_idx],
        facecolors="none",
        edgecolors="#111827",
        s=150,
        linewidth=1.8,
        label=f"{len(nearest_indices)} Nearest Neighbors",
        zorder=4,
    )

    ax.scatter(
        [query_raw[x_idx]],
        [query_raw[y_idx]],
        c="#dc2626",
        marker="*",
        s=260,
        edgecolors="#111827",
        linewidth=0.9,
        label="Your Input Flower",
        zorder=5,
    )

    ax.set_title(
        f"Query Sample and Nearest Neighbors ({feature_names[x_idx]} vs {feature_names[y_idx]})",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel(feature_names[x_idx], fontsize=10)
    ax.set_ylabel(feature_names[y_idx], fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_feature_distributions(df, feature_names, target_names):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.5))
    colors = ["#16a34a", "#2563eb", "#9333ea"]
    flat_axes = axes.flatten()

    for i in range(len(feature_names)):
        ax = flat_axes[i]
        col = feature_names[i]
        for j in range(len(target_names)):
            species = target_names[j]
            subset = df[df["Species"] == species][col]
            ax.hist(subset, bins=12, alpha=0.55, color=colors[j], label=species)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("Measurement (cm)", fontsize=9)
        ax.set_ylabel("Count", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.4)
        if i == 0:
            ax.legend(fontsize=8)

    fig.suptitle("Iris Feature Distributions by Species", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig
