import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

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

st.set_page_config(
    page_title="Flower Species Classification",
    page_icon="🌸",
    layout="wide",
)


@st.cache_data
def load_pipeline_artifacts():
    X, y, feature_names, target_names, df = load_dataset()
    X_train_raw, X_test_raw, y_train, y_test = split_dataset(X, y)
    cv_results = run_five_fold_cv(X_train_raw, y_train, list(range(1, 26)))
    best_k = cv_results["best_k"]

    mean, std = fit_scaler(X_train_raw)
    X_train_scaled = transform_features(X_train_raw, mean, std)
    X_test_scaled = transform_features(X_test_raw, mean, std)

    verification = verify_against_sklearn(X_train_scaled, y_train, X_test_scaled, best_k)
    metrics = evaluate_model(y_test, verification["custom_preds"], target_names=target_names)

    return {
        "X": X,
        "y": y,
        "feature_names": feature_names,
        "target_names": target_names,
        "df": df,
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "y_train": y_train,
        "y_test": y_test,
        "mean": mean,
        "std": std,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "cv_results": cv_results,
        "best_k": best_k,
        "verification": verification,
        "metrics": metrics,
    }


def init_input_state():
    defaults = {
        "sepal_length": 5.8,
        "sepal_width": 3.0,
        "petal_length": 4.3,
        "petal_width": 1.3,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(sl, sw, pl, pw):
    st.session_state["sepal_length"] = sl
    st.session_state["sepal_width"] = sw
    st.session_state["petal_length"] = pl
    st.session_state["petal_width"] = pw


data = load_pipeline_artifacts()
init_input_state()

st.title("Flower Species Classification")
st.caption("Custom Procedural K-Nearest Neighbors (KNN) Classifier")

tab_predict, tab_eval, tab_data, tab_about = st.tabs(
    [
        "Predict Species",
        "Model Evaluation",
        "Dataset Explorer",
        "About Project",
    ]
)

with tab_predict:
    left_col, right_col = st.columns([1, 1.5], gap="large")

    with left_col:
        st.subheader("Flower Measurements")
        st.write("Quick sample presets:")
        p1, p2, p3 = st.columns(3)
        p1.button("Setosa", use_container_width=True, on_click=apply_preset, args=(5.1, 3.5, 1.4, 0.2))
        p2.button("Versicolor", use_container_width=True, on_click=apply_preset, args=(5.9, 2.8, 4.5, 1.3))
        p3.button("Virginica", use_container_width=True, on_click=apply_preset, args=(6.7, 3.1, 5.6, 2.2))

        sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, step=0.1, key="sepal_length")
        sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, step=0.1, key="sepal_width")
        petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, step=0.1, key="petal_length")
        petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, step=0.1, key="petal_width")

        k_selected = st.slider(
            "Number of Neighbors (K)",
            min_value=1,
            max_value=25,
            value=int(data["best_k"]),
            step=2,
            help=f"Defaults to optimal K = {data['best_k']} selected via 5-fold cross-validation.",
        )

        axis_choice = st.radio(
            "Scatter Plot Features",
            ["Petal Length vs Petal Width", "Sepal Length vs Sepal Width"],
            horizontal=True,
        )

    query_raw = np.array([sepal_length, sepal_width, petal_length, petal_width], dtype=float)
    query_scaled = transform_features(query_raw, data["mean"], data["std"])
    result = predict_single_with_details(
        data["X_train_scaled"],
        data["y_train"],
        query_scaled,
        k_selected,
    )

    predicted_idx = result["predicted_class"]
    predicted_name = data["target_names"][predicted_idx]
    vote_counts = result["vote_counts"]

    with right_col:
        st.subheader("Prediction Output")
        st.metric("Predicted Species", predicted_name)

        vote_df = pd.DataFrame(
            {
                "Species": data["target_names"],
                "Neighbor Votes": [int(vote_counts[i]) for i in range(len(data["target_names"]))],
            }
        )
        st.dataframe(vote_df, hide_index=True, use_container_width=True)

        x_idx, y_idx = (2, 3) if axis_choice == "Petal Length vs Petal Width" else (0, 1)
        fig_scatter = plot_neighbor_scatter(
            data["X_train_raw"],
            data["y_train"],
            query_raw,
            result["nearest_indices"],
            data["feature_names"],
            data["target_names"],
            x_idx=x_idx,
            y_idx=y_idx,
        )
        st.pyplot(fig_scatter)
        plt.close(fig_scatter)

    st.subheader(f"{k_selected} Nearest Training Neighbors")
    neighbor_rows = []
    for i in range(len(result["nearest_indices"])):
        idx = int(result["nearest_indices"][i])
        row = data["X_train_raw"][idx]
        neighbor_rows.append(
            {
                "Rank": i + 1,
                "Species": data["target_names"][int(result["nearest_labels"][i])],
                "Sepal Length (cm)": row[0],
                "Sepal Width (cm)": row[1],
                "Petal Length (cm)": row[2],
                "Petal Width (cm)": row[3],
            }
        )
    st.dataframe(pd.DataFrame(neighbor_rows), hide_index=True, use_container_width=True)

with tab_eval:
    st.subheader("Classification Evaluation Metrics (Test Set)")
    metrics = data["metrics"]
    verification = data["verification"]
    cv_results = data["cv_results"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Optimal K", str(data["best_k"]))
    c2.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    c3.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
    c4.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
    c5.metric("F1-Score", f"{metrics['f1'] * 100:.2f}%")

    if verification["is_exact_match"] and metrics["accuracy"] >= 0.90:
        st.success(
            f"Custom KNN achieved {metrics['accuracy'] * 100:.2f}% test accuracy (>= 90% target) "
            "and produced identical predictions to scikit-learn KNeighborsClassifier on the test set."
        )
    else:
        st.warning("Model verification did not meet target thresholds.")

    chart_col1, chart_col2 = st.columns([1.25, 1])
    with chart_col1:
        fig_cv = plot_cv_accuracy(cv_results["k_values"], cv_results["cv_accuracies"], data["best_k"])
        st.pyplot(fig_cv)
        plt.close(fig_cv)

    with chart_col2:
        fig_cm = plot_confusion_matrix(metrics["confusion_matrix"], data["target_names"])
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    st.subheader("Classification Report")
    report_dict = metrics["classification_report_dict"]
    report_rows = []
    for species in data["target_names"]:
        entry = report_dict[species]
        report_rows.append(
            {
                "Class": species,
                "Precision": round(float(entry["precision"]), 4),
                "Recall": round(float(entry["recall"]), 4),
                "F1-Score": round(float(entry["f1-score"]), 4),
                "Support": int(entry["support"]),
            }
        )
    for avg_key, avg_label in [("macro avg", "Macro Avg"), ("weighted avg", "Weighted Avg")]:
        entry = report_dict[avg_key]
        report_rows.append(
            {
                "Class": avg_label,
                "Precision": round(float(entry["precision"]), 4),
                "Recall": round(float(entry["recall"]), 4),
                "F1-Score": round(float(entry["f1-score"]), 4),
                "Support": int(entry["support"]),
            }
        )
    st.dataframe(pd.DataFrame(report_rows), hide_index=True, use_container_width=True)

    st.subheader("Test Set Predictions (Custom KNN vs Scikit-Learn)")
    comp_rows = []
    for i in range(len(data["y_test"])):
        actual = data["target_names"][int(data["y_test"][i])]
        custom_p = data["target_names"][int(verification["custom_preds"][i])]
        sk_p = data["target_names"][int(verification["sklearn_preds"][i])]
        comp_rows.append(
            {
                "Test Sample #": i + 1,
                "Actual Species": actual,
                "Custom KNN": custom_p,
                "Scikit-Learn KNN": sk_p,
                "Match": "Yes" if custom_p == sk_p else "No",
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), hide_index=True, use_container_width=True)

with tab_data:
    st.subheader("Iris Dataset Overview")
    df = data["df"]

    d1, d2, d3 = st.columns(3)
    d1.metric("Total Samples", str(len(df)))
    d2.metric("Input Features", "4 Numerical Dimensions")
    d3.metric("Target Classes", "3 Balanced Species (50 each)")

    eda_col1, eda_col2 = st.columns([1.35, 1])
    with eda_col1:
        fig_dist = plot_feature_distributions(df, data["feature_names"], data["target_names"])
        st.pyplot(fig_dist)
        plt.close(fig_dist)

    with eda_col2:
        fig_corr = plot_correlation_heatmap(df)
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    st.subheader("Summary Statistics")
    st.dataframe(df.describe().round(3), use_container_width=True)

    st.subheader("Raw Dataset Preview")
    st.dataframe(df, hide_index=True, use_container_width=True)

with tab_about:
    st.subheader("Project Overview")
    st.markdown(
        """
**Flower Species Classification** is a supervised machine learning application that predicts Iris flower species (*Iris Setosa*, *Iris Versicolor*, and *Iris Virginica*) from four numerical measurements: sepal length, sepal width, petal length, and petal width.

### Pipeline Steps
1. **Data Normalization:** Z-score standardization fitted strictly on the 80% training split to prevent feature scale bias and data leakage.
2. **Custom Procedural KNN:** Euclidean distance calculation, distance sorting, and majority-vote classification implemented from scratch in Python and NumPy.
3. **K Selection:** 5-fold stratified cross-validation across K = 1 to 25 using Accuracy to choose the optimal neighbor count.
4. **Evaluation & Verification:** Evaluated on the unseen 20% test split using **Accuracy**, **Precision**, **Recall**, **F1-Score**, **Confusion Matrix**, and **Classification Report**, and verified against `scikit-learn`'s `KNeighborsClassifier`.
"""
    )
