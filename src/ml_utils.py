"""
ml_utils.py
-----------
Reusable helpers for the 4-step workflow used in every notebook:

    1. Look at the raw data      -> raw_overview, feature_relevance, redundant_pairs, outlier_report
    2. Cleaning                  -> (decisions live in each notebook; helpers above give the evidence)
    3. Visualization             -> plot_target, plot_feature_distributions, plot_corr_heatmap, plot_pca_2d
    4. Modeling                  -> compare_models, plot_cv_results
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.feature_selection import (f_classif, mutual_info_classif,
                                       mutual_info_regression)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
sns.set_theme(style="whitegrid", context="notebook")


# ----------------------------------------------------------------------------
# STEP 1 - Look at the raw dataset
# ----------------------------------------------------------------------------
def raw_overview(X: pd.DataFrame, y: pd.Series | pd.DataFrame | None = None) -> pd.DataFrame:
    """Print shape / missing / duplicates and return a per-column profile table."""
    full = X if y is None else pd.concat([X, y], axis=1)
    print(f"Rows: {X.shape[0]:,} | Features: {X.shape[1]}")
    print(f"Missing cells: {int(X.isna().sum().sum())}")
    print(f"Duplicate rows (features + target): {int(full.duplicated().sum())}")
    print(f"Duplicate rows (features only):     {int(X.duplicated().sum())}")

    num = X.select_dtypes("number")
    profile = pd.DataFrame({
        "dtype": X.dtypes.astype(str),
        "missing": X.isna().sum(),
        "n_unique": X.nunique(),
        "min": num.min(),
        "max": num.max(),
        "mean": num.mean(),
        "std": num.std(),
        "skew": num.skew(),
    })
    return profile.round(3)


def feature_relevance(X: pd.DataFrame, y: pd.Series, task: str = "classification") -> pd.DataFrame:
    """
    Rank features by how much they tell us about the target.

    * Mutual information (MI): catches ANY relationship (linear or not). 0 = useless.
    * Classification -> ANOVA F-score (how well the class means separate).
    * Regression     -> Pearson r with the target (linear relationship, sign = direction).
    """
    if task == "classification":
        mi = mutual_info_classif(X, y, random_state=RANDOM_STATE)
        f, _ = f_classif(X, y)
        out = pd.DataFrame({"mutual_info": mi, "anova_F": f}, index=X.columns)
    else:
        mi = mutual_info_regression(X, y, random_state=RANDOM_STATE)
        out = pd.DataFrame({"mutual_info": mi, "pearson_r": X.corrwith(y)}, index=X.columns)
    out["mi_share_%"] = 100 * out["mutual_info"] / out["mutual_info"].sum()
    return out.sort_values("mutual_info", ascending=False).round(3)


def redundant_pairs(X: pd.DataFrame, threshold: float = 0.9) -> pd.DataFrame:
    """Feature pairs whose |correlation| >= threshold (they carry almost the same information)."""
    corr = X.corr().abs()
    cols = corr.columns
    rows = [(a, b, corr.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1:]
            if corr.loc[a, b] >= threshold]
    return (pd.DataFrame(rows, columns=["feature_a", "feature_b", "abs_corr"])
            .sort_values("abs_corr", ascending=False).reset_index(drop=True).round(3))


def outlier_report(X: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """Count values outside [Q1 - k*IQR, Q3 + k*IQR] for each column (Tukey's rule)."""
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    mask = (X < q1 - k * iqr) | (X > q3 + k * iqr)
    rep = pd.DataFrame({"n_outliers": mask.sum(), "pct_outliers": 100 * mask.mean()})
    return rep.sort_values("n_outliers", ascending=False).round(2)


# ----------------------------------------------------------------------------
# STEP 3 - Visualization
# ----------------------------------------------------------------------------
def plot_target(y: pd.Series, title: str = "Target distribution", task: str = "classification"):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    if task == "classification":
        counts = y.value_counts().sort_index()
        sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax, color="steelblue")
        for i, v in enumerate(counts.values):
            ax.text(i, v, str(v), ha="center", va="bottom")
        ax.set_xlabel("class"); ax.set_ylabel("count")
    else:
        sns.histplot(y, kde=True, ax=ax, color="steelblue")
    ax.set_title(title)
    plt.tight_layout(); plt.show()


def plot_feature_distributions(df: pd.DataFrame, features: list[str], hue: str | None = None,
                               ncols: int = 4, kind: str = "kde"):
    """Grid of per-feature distributions, optionally split by class (hue)."""
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, features):
        if kind == "kde" and hue is not None:
            sns.kdeplot(data=df, x=col, hue=hue, fill=True, common_norm=False,
                        palette="Set2", ax=ax, warn_singular=False)
        elif kind == "box":
            sns.boxplot(data=df, x=hue, y=col, hue=hue, palette="Set2", legend=False, ax=ax)
        elif hue is not None:
            sns.histplot(data=df, x=col, hue=hue, kde=True, ax=ax)
        else:
            sns.histplot(data=df, x=col, kde=True, color="steelblue", ax=ax)
        ax.set_title(col, fontsize=10); ax.set_xlabel("")
    for ax in axes[len(features):]:
        ax.set_visible(False)
    plt.tight_layout(); plt.show()


def plot_corr_heatmap(df: pd.DataFrame, title: str = "Correlation matrix", annot: bool = True,
                      figsize=(9, 7)):
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    plt.figure(figsize=figsize)
    sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
                annot=annot, fmt=".2f", annot_kws={"size": 8}, square=True, cbar_kws={"shrink": .7})
    plt.title(title); plt.tight_layout(); plt.show()


def plot_pca_2d(X: pd.DataFrame, y: pd.Series, title: str = "PCA projection (scaled data)",
                labels: dict | None = None):
    """Scale -> PCA(2) -> scatter coloured by class. Shows how separable classes are."""
    Xs = StandardScaler().fit_transform(X)
    Z = PCA(n_components=2, random_state=RANDOM_STATE).fit(Xs)
    coords = Z.transform(Xs)
    plot_df = pd.DataFrame(coords, columns=["PC1", "PC2"])
    plot_df["class"] = y.map(labels) if labels else y.astype(str).values
    plt.figure(figsize=(6.5, 5))
    sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="class", palette="Set2", s=40, alpha=.85)
    ev = Z.explained_variance_ratio_
    plt.title(f"{title}\nPC1={ev[0]:.0%}, PC2={ev[1]:.0%} of variance")
    plt.tight_layout(); plt.show()
    return ev


# ----------------------------------------------------------------------------
# STEP 4 - Modeling
# ----------------------------------------------------------------------------
def compare_models(models: dict, X, y, task: str = "classification", scoring: dict | None = None,
                   primary: str | None = None, cv: int = 5) -> pd.DataFrame:
    """
    Cross-validate every model with the SAME folds and return a tidy leaderboard.

    train_* vs test_* columns let you spot overfitting: a big gap = the model memorises.
    """
    if scoring is None:
        scoring = ({"accuracy": "accuracy", "f1_macro": "f1_macro"} if task == "classification"
                   else {"r2": "r2", "rmse": "neg_root_mean_squared_error"})
    primary = primary or list(scoring)[0]
    splitter = (StratifiedKFold(cv, shuffle=True, random_state=RANDOM_STATE) if task == "classification"
                else KFold(cv, shuffle=True, random_state=RANDOM_STATE))
    rows = []
    for name, model in models.items():
        t0 = time.perf_counter()
        res = cross_validate(model, X, y, cv=splitter, scoring=scoring, return_train_score=True, n_jobs=-1)
        row = {"model": name}
        for m in scoring:
            sign = -1 if str(scoring[m]).startswith("neg_") else 1
            row[f"cv_{m}"] = sign * res[f"test_{m}"].mean()
            row[f"cv_{m}_std"] = res[f"test_{m}"].std()
        row["train_" + primary] = (-1 if str(scoring[primary]).startswith("neg_") else 1) * res[f"train_{primary}"].mean()
        row["overfit_gap"] = abs(row["train_" + primary] - row[f"cv_{primary}"])
        row["time_s"] = time.perf_counter() - t0
        rows.append(row)
    ascending = primary in ("rmse", "mae")  # lower is better for errors
    return (pd.DataFrame(rows).sort_values(f"cv_{primary}", ascending=ascending)
            .reset_index(drop=True).round(4))


def plot_cv_results(results: pd.DataFrame, metric: str):
    plt.figure(figsize=(7, 0.45 * len(results) + 1.5))
    order = results.sort_values(f"cv_{metric}", ascending=False)
    plt.barh(order["model"], order[f"cv_{metric}"], xerr=order[f"cv_{metric}_std"],
             color="steelblue", alpha=.85, capsize=3)
    plt.gca().invert_yaxis()
    lo = max(0, order[f"cv_{metric}"].min() - 3 * order[f"cv_{metric}_std"].max() - 0.02)
    if metric not in ("rmse", "mae"):
        plt.xlim(lo, min(1.0, order[f"cv_{metric}"].max() + 0.05) if order[f"cv_{metric}"].max() <= 1 else None)
    plt.xlabel(f"cross-validated {metric} (mean ± std)")
    plt.title("Model comparison")
    plt.tight_layout(); plt.show()
