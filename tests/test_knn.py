import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from src.preprocessing import load_dataset, split_dataset, fit_scaler, transform_features
from src.knn import compute_euclidean_distances
from src.evaluation import run_five_fold_cv, evaluate_model, verify_against_sklearn


def test_normalization_stats():
    X, y, _, _, _ = load_dataset()
    X_train, X_test, _, _ = split_dataset(X, y)
    mean, std = fit_scaler(X_train)
    X_train_scaled = transform_features(X_train, mean, std)
    X_test_scaled = transform_features(X_test, mean, std)

    assert np.allclose(np.mean(X_train_scaled, axis=0), 0.0, atol=1e-7)
    assert np.allclose(np.std(X_train_scaled, axis=0), 1.0, atol=1e-7)
    assert not np.allclose(np.mean(X_test_scaled, axis=0), 0.0, atol=1e-7)


def test_euclidean_distance_calculation():
    X_train = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])
    query = np.array([0.0, 0.0])
    distances = compute_euclidean_distances(X_train, query)
    expected = np.array([0.0, 5.0, 10.0])
    assert np.allclose(distances, expected)


def test_accuracy_above_ninety_percent():
    X, y, _, target_names, _ = load_dataset()
    X_train_raw, X_test_raw, y_train, y_test = split_dataset(X, y)
    cv_results = run_five_fold_cv(X_train_raw, y_train, list(range(1, 26)))
    best_k = cv_results["best_k"]

    mean, std = fit_scaler(X_train_raw)
    X_train_scaled = transform_features(X_train_raw, mean, std)
    X_test_scaled = transform_features(X_test_raw, mean, std)

    verification = verify_against_sklearn(X_train_scaled, y_train, X_test_scaled, best_k)
    metrics = evaluate_model(y_test, verification["custom_preds"], target_names=target_names)
    assert metrics["accuracy"] >= 0.90
    assert metrics["precision"] >= 0.90
    assert metrics["recall"] >= 0.90
    assert metrics["f1"] >= 0.90
    assert metrics["confusion_matrix"].shape == (3, 3)
    assert "Iris Setosa" in metrics["classification_report_text"]


def test_exact_parity_with_sklearn():
    X, y, _, _, _ = load_dataset()
    X_train_raw, X_test_raw, y_train, y_test = split_dataset(X, y)
    mean, std = fit_scaler(X_train_raw)
    X_train_scaled = transform_features(X_train_raw, mean, std)
    X_test_scaled = transform_features(X_test_raw, mean, std)

    test_k_values = [1, 3, 5, 7, 9, 11, 15]
    for i in range(len(test_k_values)):
        k = test_k_values[i]
        verification = verify_against_sklearn(X_train_scaled, y_train, X_test_scaled, k)
        assert verification["is_exact_match"] is True


if __name__ == "__main__":
    test_normalization_stats()
    test_euclidean_distance_calculation()
    test_accuracy_above_ninety_percent()
    test_exact_parity_with_sklearn()
    print("All 4 tests passed successfully.")
