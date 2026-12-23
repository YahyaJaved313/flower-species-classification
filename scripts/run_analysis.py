import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.preprocessing import load_dataset, split_dataset, fit_scaler, transform_features
from src.knn import predict_single_with_details
from src.evaluation import (
    run_five_fold_cv,
    evaluate_model,
    verify_against_sklearn,
    plot_cv_accuracy,
    plot_confusion_matrix,
    plot_neighbor_scatter,
    plot_feature_distributions,
    plot_correlation_heatmap,
)


def main():
    output_dir = os.path.join("outputs", "plots")
    os.makedirs(output_dir, exist_ok=True)

    X, y, feature_names, target_names, df = load_dataset()
    X_train_raw, X_test_raw, y_train, y_test = split_dataset(X, y)

    cv_results = run_five_fold_cv(X_train_raw, y_train, list(range(1, 26)))
    best_k = cv_results["best_k"]

    mean, std = fit_scaler(X_train_raw)
    X_train_scaled = transform_features(X_train_raw, mean, std)
    X_test_scaled = transform_features(X_test_raw, mean, std)

    verification = verify_against_sklearn(X_train_scaled, y_train, X_test_scaled, best_k)
    metrics = evaluate_model(y_test, verification["custom_preds"], target_names=target_names)

    print("Flower Species Classification - Evaluation Summary")
    print("=" * 56)
    print(f"Dataset Samples      : {len(X)} (Train: {len(X_train_raw)}, Test: {len(X_test_raw)})")
    print(f"Optimal K (5-Fold CV): {best_k}")
    print(f"5-Fold CV Accuracy   : {cv_results['best_cv_accuracy'] * 100:.2f}%")
    print(f"Test Accuracy        : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision            : {metrics['precision'] * 100:.2f}%")
    print(f"Recall               : {metrics['recall'] * 100:.2f}%")
    print(f"F1-Score             : {metrics['f1'] * 100:.2f}%")
    print(f"Matches Scikit-Learn : {verification['is_exact_match']}")
    print("=" * 56)
    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])
    print("\nClassification Report:")
    print(metrics["classification_report_text"])

    fig_cv = plot_cv_accuracy(cv_results["k_values"], cv_results["cv_accuracies"], best_k)
    fig_cv.savefig(os.path.join(output_dir, "cv_accuracy_vs_k.png"), dpi=200)
    plt.close(fig_cv)

    fig_cm = plot_confusion_matrix(metrics["confusion_matrix"], target_names)
    fig_cm.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=200)
    plt.close(fig_cm)

    fig_dist = plot_feature_distributions(df, feature_names, target_names)
    fig_dist.savefig(os.path.join(output_dir, "feature_distributions.png"), dpi=200)
    plt.close(fig_dist)

    fig_corr = plot_correlation_heatmap(df)
    fig_corr.savefig(os.path.join(output_dir, "correlation_heatmap.png"), dpi=200)
    plt.close(fig_corr)

    sample_raw = X_test_raw[0]
    sample_scaled = transform_features(sample_raw, mean, std)
    sample_details = predict_single_with_details(X_train_scaled, y_train, sample_scaled, best_k)
    fig_scatter = plot_neighbor_scatter(
        X_train_raw,
        y_train,
        sample_raw,
        sample_details["nearest_indices"],
        feature_names,
        target_names,
        x_idx=2,
        y_idx=3,
    )
    fig_scatter.savefig(os.path.join(output_dir, "sample_neighbors_scatter.png"), dpi=200)
    plt.close(fig_scatter)

    print(f"Saved 5 plots to {output_dir}/")


if __name__ == "__main__":
    main()
