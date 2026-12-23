import numpy as np


def compute_euclidean_distances(X_train, query_point):
    diff = X_train - query_point
    squared_diff = diff ** 2
    distances = np.sqrt(np.sum(squared_diff, axis=1))
    return distances


def get_k_nearest_neighbors(X_train, y_train, query_point, k):
    distances = compute_euclidean_distances(X_train, query_point)
    sorted_indices = np.argsort(distances, kind="mergesort")
    nearest_indices = sorted_indices[:k]
    nearest_distances = distances[nearest_indices]
    nearest_labels = y_train[nearest_indices]
    return nearest_indices, nearest_distances, nearest_labels


def predict_single_with_details(X_train, y_train, query_point, k, num_classes=3):
    nearest_indices, nearest_distances, nearest_labels = get_k_nearest_neighbors(
        X_train, y_train, query_point, k
    )
    vote_counts = np.zeros(num_classes, dtype=int)
    for i in range(len(nearest_labels)):
        label = int(nearest_labels[i])
        vote_counts[label] += 1

    predicted_class = int(np.argmax(vote_counts))
    return {
        "predicted_class": predicted_class,
        "vote_counts": vote_counts,
        "nearest_indices": nearest_indices,
        "nearest_distances": nearest_distances,
        "nearest_labels": nearest_labels,
    }


def predict_single(X_train, y_train, query_point, k, num_classes=3):
    result = predict_single_with_details(
        X_train, y_train, query_point, k, num_classes=num_classes
    )
    return result["predicted_class"]


def predict_batch(X_train, y_train, X_query, k, num_classes=3):
    num_samples = len(X_query)
    predictions = np.zeros(num_samples, dtype=int)
    for i in range(num_samples):
        predictions[i] = predict_single(
            X_train, y_train, X_query[i], k, num_classes=num_classes
        )
    return predictions
