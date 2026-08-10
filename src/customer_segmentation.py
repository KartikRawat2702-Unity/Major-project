from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLEANED_DATA_PATH = ROOT / "data" / "processed" / "online_retail_cleaned.csv"
SEGMENT_FILE_PATH = ROOT / "data" / "processed" / "rfm_customer_segments.csv"
SEGMENT_SUMMARY_PATH = ROOT / "data" / "processed" / "rfm_segment_summary.csv"
PLOT_DIR = ROOT / "reports" / "segmentation"


def load_eligible_customer_data(path: str | Path | None = None) -> pd.DataFrame:
    data_path = Path(path) if path is not None else CLEANED_DATA_PATH
    if not data_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    if "InvoiceDate" in df.columns:
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    eligible = df.loc[
        df["valid_sales_revenue_record"]
        & df["Quantity"].gt(0)
        & df["UnitPrice"].gt(0)
        & df["CustomerID"].notna()
    ].copy()

    eligible = eligible.dropna(subset=["InvoiceDate"])
    return eligible


def build_rfm_features(df: pd.DataFrame) -> pd.DataFrame:
    reference_date = df["InvoiceDate"].max()
    rfm = (
        df.groupby("CustomerID", as_index=False)
        .agg(
            LastTransactionDate=("InvoiceDate", "max"),
            Frequency=("InvoiceDate", "size"),
            Monetary=("Revenue", "sum"),
        )
    )
    rfm["Recency"] = (reference_date - rfm["LastTransactionDate"]).dt.days
    rfm = rfm.rename(columns={"Monetary": "monetary"})
    return rfm


def inspect_rfm_distributions(rfm: pd.DataFrame) -> dict[str, Any]:
    summary = rfm[["Recency", "Frequency", "monetary"]].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]).T
    return {
        "summary": summary,
        "skewness": rfm[["Recency", "Frequency", "monetary"]].skew().to_dict(),
    }


def prepare_model_inputs(rfm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = rfm[["Recency", "Frequency", "monetary"]].copy()
    features["Frequency"] = features["Frequency"].astype(float)
    features["monetary"] = features["monetary"].astype(float)

    log_features = features.copy()
    log_features["Recency"] = log_features["Recency"].clip(lower=1).apply(lambda x: float(x))
    log_features["Frequency"] = log_features["Frequency"].clip(lower=1).apply(lambda x: float(x))
    log_features["monetary"] = log_features["monetary"].clip(lower=1).apply(lambda x: float(x))
    log_features = log_features.apply(lambda col: np.log1p(col))

    scaler = StandardScaler()
    scaled = pd.DataFrame(scaler.fit_transform(log_features), columns=log_features.columns, index=log_features.index)
    return log_features, scaled


def evaluate_k_candidates(scaled: pd.DataFrame, k_values: list[int] | None = None) -> dict[str, Any]:
    if k_values is None:
        k_values = list(range(2, 9))

    inertias = []
    silhouettes = []
    cluster_assignments = {}

    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=30)
        labels = model.fit_predict(scaled)
        inertias.append((k, model.inertia_))
        silhouettes.append((k, silhouette_score(scaled, labels)))
        cluster_assignments[k] = labels

    return {
        "k_values": k_values,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "cluster_assignments": cluster_assignments,
    }


def select_k(evaluation: dict[str, Any]) -> int:
    inertias = pd.DataFrame(evaluation["inertias"], columns=["k", "inertia"])
    silhouettes = pd.DataFrame(evaluation["silhouettes"], columns=["k", "silhouette_score"])

    best_candidate = silhouettes.sort_values(["silhouette_score", "k"], ascending=[False, True]).iloc[0]
    return int(best_candidate["k"])


def fit_final_model(scaled: pd.DataFrame, k: int) -> tuple[KMeans, pd.Series]:
    model = KMeans(n_clusters=k, random_state=42, n_init=30)
    labels = model.fit_predict(scaled)
    return model, pd.Series(labels, name="Cluster", index=scaled.index)


def summarize_clusters(rfm: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    cluster_df = rfm.copy()
    cluster_df["Cluster"] = labels.astype(int)
    if "monetary" in cluster_df.columns:
        cluster_df["Monetary"] = cluster_df["monetary"]
    summary = (
        cluster_df.groupby("Cluster")
        .agg(
            customers=("CustomerID", "count"),
            avg_recency=("Recency", "mean"),
            median_recency=("Recency", "median"),
            avg_frequency=("Frequency", "mean"),
            median_frequency=("Frequency", "median"),
            avg_monetary=("Monetary", "mean"),
            median_monetary=("Monetary", "median"),
        )
        .reset_index()
    )
    total_customers = summary["customers"].sum()
    total_revenue = cluster_df["Monetary"].sum()
    summary["pct_customers"] = summary["customers"] / total_customers * 100
    summary["pct_customer_revenue"] = cluster_df.groupby("Cluster")["Monetary"].sum().reindex(summary["Cluster"].tolist()).values / total_revenue * 100
    return summary


def create_visualizations(rfm: pd.DataFrame, scaled: pd.DataFrame, evaluation: dict[str, Any], summary: pd.DataFrame, labels: pd.Series, output_dir: str | Path | None = None) -> list[Path]:
    output_dir = Path(output_dir) if output_dir is not None else PLOT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    sns.histplot(rfm["Recency"], bins=30, ax=axes[0])
    axes[0].set_title("Recency Distribution")
    axes[0].set_xlabel("Recency (days)")

    sns.histplot(rfm["Frequency"], bins=30, ax=axes[1])
    axes[1].set_title("Frequency Distribution")
    axes[1].set_xlabel("Frequency")

    sns.histplot(rfm["monetary"], bins=30, ax=axes[2])
    axes[2].set_title("Monetary Distribution")
    axes[2].set_xlabel("Monetary")

    sns.boxplot(data=rfm[["Recency", "Frequency", "monetary"]], orient="h", ax=axes[3])
    axes[3].set_title("RFM Feature Spread")
    fig.tight_layout()
    dist_path = output_dir / "rfm_distributions.png"
    fig.savefig(dist_path, dpi=200)
    plt.close(fig)

    inertias = pd.DataFrame(evaluation["inertias"], columns=["k", "inertia"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(inertias["k"], inertias["inertia"], marker="o")
    ax.set_title("Elbow Curve")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Inertia")
    ax.set_xticks(inertias["k"])
    elbow_path = output_dir / "elbow_curve.png"
    fig.savefig(elbow_path, dpi=200)
    plt.close(fig)

    silhouettes = pd.DataFrame(evaluation["silhouettes"], columns=["k", "silhouette_score"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(silhouettes["k"], silhouettes["silhouette_score"], marker="o")
    ax.set_title("Silhouette Scores")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(silhouettes["k"])
    silhouette_path = output_dir / "silhouette_scores.png"
    fig.savefig(silhouette_path, dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(summary["Cluster"].astype(str), summary["customers"])
    ax.set_title("Cluster Sizes")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Customers")
    cluster_size_path = output_dir / "cluster_sizes.png"
    fig.savefig(cluster_size_path, dpi=200)
    plt.close(fig)

    pca = PCA(n_components=2, random_state=42)
    pca_components = pca.fit_transform(scaled)
    pca_df = pd.DataFrame(pca_components, columns=["PC1", "PC2"], index=scaled.index)
    pca_df["Cluster"] = labels.astype(int).to_numpy()

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="Cluster", palette="deep", ax=ax, s=60)
    ax.set_title("Customer Clusters in PCA Space")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    cluster_scatter_path = output_dir / "cluster_pca_scatter.png"
    fig.savefig(cluster_scatter_path, dpi=200)
    plt.close(fig)

    return [dist_path, elbow_path, silhouette_path, cluster_size_path, cluster_scatter_path]


def run_segmentation(output_dir: str | Path | None = None) -> dict[str, Any]:
    eligible_df = load_eligible_customer_data()
    rfm = build_rfm_features(eligible_df)
    rfm_summary = inspect_rfm_distributions(rfm)
    log_features, scaled = prepare_model_inputs(rfm)
    evaluation = evaluate_k_candidates(scaled)

    selected_k = select_k(evaluation)
    model, labels = fit_final_model(scaled, selected_k)
    rfm_segmentation = rfm.copy()
    rfm_segmentation["Cluster"] = labels.astype(int)
    summary = summarize_clusters(rfm_segmentation, labels)

    segment_file_path = SEGMENT_FILE_PATH
    rfm_segmentation[["CustomerID", "Recency", "Frequency", "monetary", "Cluster"]].to_csv(segment_file_path, index=False)
    summary.to_csv(SEGMENT_SUMMARY_PATH, index=False)

    plot_paths = create_visualizations(rfm, scaled, evaluation, summary, labels, output_dir=output_dir)

    return {
        "eligible_customer_count": int(rfm["CustomerID"].nunique()),
        "rfm": rfm,
        "rfm_summary": rfm_summary,
        "log_features": log_features,
        "scaled": scaled,
        "evaluation": evaluation,
        "selected_k": selected_k,
        "model": model,
        "labels": labels,
        "segments": rfm_segmentation,
        "summary": summary,
        "plot_paths": plot_paths,
    }


if __name__ == "__main__":
    result = run_segmentation(output_dir=PLOT_DIR)
    print(f"Eligible customers: {result['eligible_customer_count']}")
    print(result['rfm_summary']['summary'].to_string())
    print("\nK values tested:", result['evaluation']['k_values'])
    print("\nInertia results:")
    print(pd.DataFrame(result['evaluation']['inertias'], columns=['k', 'inertia']).to_string(index=False))
    print("\nSilhouette results:")
    print(pd.DataFrame(result['evaluation']['silhouettes'], columns=['k', 'silhouette_score']).to_string(index=False))
    print("\nSelected k:", result['selected_k'])
    print("\nCluster summary")
    print(result['summary'].to_string(index=False))
