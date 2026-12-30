<div align="center">

# 🧪 Machine Learning with scikit-learn Datasets

**A structured, hands-on learning log: one dataset at a time, one justified decision at a time.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/status-in%20progress-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

</div>

---

## 📌 About

This repository documents my journey learning machine learning with **Python** and **scikit-learn**.
Each built-in scikit-learn dataset is explored in its own notebook using the **same 4-step workflow**, so the *reasoning* behind every decision is as visible as the code.

Rather than simply fitting a model, each notebook answers:
- **Which columns actually matter**, and how do I know?
- **Which cleaning method fits this data best**, and why did the alternatives lose?
- **What do the features tell me** once the data is clean?
- **Which model wins, and why**, backed by cross-validation, not luck?

---

## 📑 Table of Contents
- #-the-4-step-workflow
- #-results-at-a-glance
- #-key-lessons-learned
- #-repository-structure
- #-getting-started
- #-shared-toolkit
- #-principles-followed
- #-roadmap
- #-author

---

## 🔄 The 4-Step Workflow

| Step | Goal | Typical techniques |
|:---:|---|---|
| **1 · Raw Data Review** | Understand every column, its quality, and its relevance to the target | Data profiling, mutual information, ANOVA F / correlation, redundancy checks |
| **2 · Cleaning** | List possible cleaning methods, test them, and justify the best fit | Imputation, outlier analysis, scaling, transforms, feature selection, PCA |
| **3 · Visualization** | Read the cleaned features and form expectations about the models | Distributions by class, correlation heatmaps, pair plots, PCA / t-SNE |
| **4 · Modeling** | Compare candidates fairly, tune the best, evaluate once on unseen data | Pipelines, stratified CV, GridSearchCV, confusion matrices, permutation importance |

> Every notebook ends with a **🧠 Concepts** table explaining each new idea with a **technical definition** *and* a **plain-language version**.

---

## 📊 Results at a Glance

| # | Dataset | Task | Best Model | Score | Status |
|:-:|---|---|---|---|:-:|
| 01 | notebooks/01_iris_classification.ipynb | Multi-class classification | SVM (RBF) | CV acc **0.975** · test **0.967** | ✅ |
| 02 | notebooks/02_wine_classification.ipynb | Multi-class classification | SVM (RBF) | CV acc **0.993** · test **0.944** | ✅ |
| 03 | notebooks/03_breast_cancer_classification.ipynb | Binary classification | SVM (RBF) + tuned threshold | CV ROC-AUC **0.996** · test recall **0.976** | ✅ |
| 04 | notebooks/04_diabetes_regression.ipynb | Regression | Lasso | CV R² **0.481** · test R² **0.462** | ✅ |
| 05 | notebooks/05_digits_classification.ipynb | Image classification (10 classes) | SVM (RBF) + PCA(30) | CV acc **0.991** · test **0.994** | ✅ |
| 06 | notebooks/06_linnerud_multioutput_regression.ipynb | Multi-output regression | Ridge (Waist) · Mean baseline (Weight, Pulse) | Waist LOO R² **0.404** | ✅ |
| 07 | notebooks/07_california_housing_regression.ipynb | Regression (20k rows) | HistGB(tuned) | CV R² **0.842** | ✅ |
| 08 | notebooks/08_olivetti_faces.ipynb | Classification | LogReg + PCA(50) | CV acc **0.9567** | ✅ |

<sub>CV = 5-fold cross-validation on the training set · LOO = Leave-One-Out · Test = held-out 20% split evaluated once.</sub>

---

## 💡 Key Lessons Learned

| Dataset | Lesson |
|---|---|
| **Iris** | Dropping rows with missing values can *look* best while silently discarding a third of the data; KNN imputation was the best honest option. |
| **Wine** | Scaling is not optional for distance-based models: KNN went from **0.68 → 0.97** accuracy with `StandardScaler`. |
| **Breast Cancer** | Outliers can be the signal: **72%** of outlier-heavy rows were malignant. Threshold tuning matters more than the algorithm when errors have different costs. |
| **Diabetes** | When the signal is weak and linear, flexible models just fit noise; regularized linear models win. |
| **Digits** | Constant pixels carry zero information; PCA can *improve* accuracy by removing pixel-level noise. |
| **Linnerud** | With 20 rows, one outlier can dominate. Sometimes "predict the average" is the honest best answer. |

---

## 🗂️ Repository Structure

```
ml-sklearn-datasets/
├── README.md
├── PROGRESS.md                  # Personal learning log & checklist
├── requirements.txt
├── .gitignore
├── src/
│   └── ml_utils.py              # Shared helpers for all notebooks
└── notebooks/
    ├── 00_TEMPLATE.ipynb        # Starting point for each new dataset
    ├── 01_iris_classification.ipynb
    ├── 02_wine_classification.ipynb
    ├── 03_breast_cancer_classification.ipynb
    ├── 04_diabetes_regression.ipynb
    ├── 05_digits_classification.ipynb
    ├── 06_linnerud_multioutput_regression.ipynb
    ├── 07_california_housing_regression.ipynb
    └── 08_olivetti_faces.ipynb
    
```

---

## 🚀 Getting Started

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/ml-sklearn-datasets.git
cd ml-sklearn-datasets
```

**2. Create a virtual environment and install dependencies**
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

**3. Launch Jupyter**
```bash
jupyter lab
```
Open any notebook from the `notebooks/` folder and run all cells.

> **Note:** Start Jupyter from the repository root; notebooks import helpers via `sys.path.append("../src")`.
> Real-world datasets (e.g. California Housing) are downloaded automatically on first run and cached locally.

---

## 🧰 Shared Toolkit

All notebooks use a small helper module, src/ml_utils.py:

| Function | Step | Purpose |
|---|:-:|---|
| `raw_overview()` | 1 | Shape, missing values, duplicates, and per-column profile |
| `feature_relevance()` | 1 | Ranks features by mutual information + ANOVA F / Pearson r |
| `redundant_pairs()` | 1 | Finds highly correlated feature pairs |
| `outlier_report()` | 2 | IQR-based outlier counts per column |
| `plot_feature_distributions()` | 3 | Feature distributions, optionally split by class |
| `plot_corr_heatmap()` / `plot_pca_2d()` | 3 | Correlation and separability visuals |
| `compare_models()` | 4 | Same-fold CV leaderboard with an overfitting gap column |
| `plot_cv_results()` | 4 | Visual model comparison with error bars |

---

## 📏 Principles Followed

1. **No data leakage:** every preprocessing step lives inside a scikit-learn `Pipeline`.
2. **Always beat a baseline:** a `DummyClassifier` / `DummyRegressor` is included in every comparison.
3. **Select by cross-validation:** the test set is used **once**, only for final evaluation.
4. **Prefer simplicity on ties:** a simpler, explainable model wins when scores are within noise.
5. **Justify every decision:** each cleaning and modeling choice is backed by a small experiment.

---

## 🧭 Roadmap

- [x] Toy datasets: Iris, Wine, Breast Cancer, Diabetes, Digits, Linnerud
- [ ] California Housing: capped targets, feature engineering, gradient boosting
- [ ] Olivetti Faces: eigenfaces, very small classes
- [ ] 20 Newsgroups: text classification with TF-IDF
- [ ] LFW People: face recognition with class imbalance
- [ ] Covertype: large-scale classification (~581k rows)
- [ ] KDD Cup '99: intrusion detection, categorical encoding, imbalance
- [ ] RCV1: multi-label classification on sparse data
- [ ] Species Distributions: geographic / density modeling

---

## 🛠️ Tech Stack

`Python` · `scikit-learn` · `pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `SciPy` · `Jupyter`

---

## 👤 Author

**Bhushan Kumar** .
Software Engineer · Learning AI / ML

If you find this repository helpful, feel free to ⭐ star it!

---

## 📄 License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.

Copyright (c) 2026 Bhushan Kumar
