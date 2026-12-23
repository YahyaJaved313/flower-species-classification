# Flower Species Classification

Supervised machine learning application that predicts Iris flower species (Setosa, Versicolor, Virginica) from four numerical measurements: sepal length, sepal width, petal length, and petal width.

## Project Structure

```text
flower_species_classification/
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── knn.py
│   └── evaluation.py
├── scripts/
│   └── run_analysis.py
├── tests/
│   └── test_knn.py
└── outputs/
    └── plots/
```

## Technical Highlights

- **Procedural KNN from Scratch:** Euclidean distance, sorting, and majority voting implemented in `src/knn.py` using NumPy without calling a library classifier.
- **Leak-Free Standardization:** Training-split mean and standard deviation are computed in `src/preprocessing.py` and applied to validation and test data.
- **5-Fold Cross-Validation:** Evaluates K = 1 through 25 using Accuracy to choose the optimal neighbor count.
- **Visualizations & Heatmap:** Generates feature distributions, a Seaborn feature correlation heatmap, the 5-fold CV accuracy curve, confusion matrix, and neighbor scatter plot.
- **Classification Evaluation Metrics:** Computes **Accuracy**, **Precision**, **Recall**, **F1-Score**, **Confusion Matrix**, and **Classification Report** on the unseen test split, and verifies exact prediction agreement with `sklearn.neighbors.KNeighborsClassifier`.

## Local Setup & Commands

1. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Run automated tests:
   ```bash
   python tests/test_knn.py
   ```
3. Generate report plots and console evaluation metrics:
   ```bash
   python scripts/run_analysis.py
   ```
4. Launch the Streamlit web app:
   ```bash
   python -m streamlit run app.py
   ```

## Deploy to Streamlit Community Cloud

1. Push this folder to a GitHub repository (keep `app.py` and `requirements.txt` in the root directory).
2. Open https://share.streamlit.io and sign in with GitHub.
3. Click **New app**, select your repository and branch, set the main file path to `app.py`, and click **Deploy**.
