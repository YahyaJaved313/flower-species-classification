import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def load_dataset():
    iris = load_iris()
    X = np.array(iris.data, dtype=float)
    y = np.array(iris.target, dtype=int)
    feature_names = [
        "Sepal Length (cm)",
        "Sepal Width (cm)",
        "Petal Length (cm)",
        "Petal Width (cm)",
    ]
    target_names = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]

    df = pd.DataFrame(X, columns=feature_names)
    species_list = []
    for i in range(len(y)):
        species_list.append(target_names[y[i]])
    df["Species"] = species_list

    return X, y, feature_names, target_names, df


def split_dataset(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def fit_scaler(X_train):
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    for i in range(len(std)):
        if std[i] == 0.0:
            std[i] = 1.0
    return mean, std


def transform_features(X, mean, std):
    return (X - mean) / std
