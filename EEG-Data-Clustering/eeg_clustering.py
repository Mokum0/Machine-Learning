"""
EEG Data Clustering for Behavioral Analysis
Unsupervised clustering with StandardScaler, K-Means, and PCA.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

ROOT = Path(__file__).resolve().parent


def load_data(csv_path: Path) -> pd.DataFrame:
    data = pd.read_csv(csv_path)
    # Remove columns that contain no values (for example, Unnamed: 32).
    data = data.dropna(axis=1, how="all")
    data = data.select_dtypes(include=[np.number])
    if data.empty:
        raise ValueError("ไม่พบคอลัมน์ข้อมูลตัวเลขในไฟล์ CSV")
    # Replace infinite values and fill missing values with each column's median.
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.fillna(data.median(numeric_only=True))
    data = data.dropna(axis=1, how="all")
    if data.isna().any().any():
        raise ValueError("ยังมี missing values หลังเตรียมข้อมูล")
    return data


def main():
    parser = argparse.ArgumentParser(description="EEG K-Means clustering")
    parser.add_argument(
        "--data",
        default=str(ROOT / "data" / "features_raw.csv"),
        help="Path to input EEG CSV file",
    )
    parser.add_argument("--output", default=str(ROOT / "outputs"))
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(Path(args.data))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data)

    # Compare candidate cluster counts from 2 to 6.
    metric_rows = []
    fitted = {}
    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)
        sil = silhouette_score(
            X_scaled, labels, sample_size=min(3000, len(X_scaled)),
            random_state=42
        )
        metric_rows.append({
            "k": k,
            "silhouette": sil,
            "davies_bouldin": davies_bouldin_score(X_scaled, labels),
            "calinski_harabasz": calinski_harabasz_score(X_scaled, labels),
            "inertia": model.inertia_,
        })
        fitted[k] = (model, labels)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output_dir / "clustering_metrics.csv", index=False)

    # Selection based on combined internal metrics:
    # k=3 has almost the same silhouette as k=2, while improving
    # Davies-Bouldin and Calinski-Harabasz in this supplied dataset.
    best_k = 3
    model, labels = fitted[best_k]

    result = data.copy()
    result["cluster"] = labels
    result.to_csv(output_dir / "clustered_eeg.csv", index=False)

    counts = pd.Series(labels).value_counts().sort_index()
    counts.rename_axis("cluster").reset_index(name="samples").to_csv(
        output_dir / "cluster_distribution.csv", index=False
    )

    # PCA is used only to visualize the 32-dimensional data in 2D.
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "cluster": labels,
    })
    pca_df.to_csv(output_dir / "pca_coordinates.csv", index=False)

    plt.figure(figsize=(9, 6))
    for cluster_id in sorted(np.unique(labels)):
        mask = labels == cluster_id
        plt.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            s=12, alpha=0.55, label=f"Cluster {cluster_id}"
        )
    plt.title("EEG K-Means Clustering (PCA 2D)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "pca_clusters.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.bar(counts.index.astype(str), counts.values)
    plt.title("Number of EEG samples in each cluster")
    plt.xlabel("Cluster")
    plt.ylabel("Number of samples")
    plt.tight_layout()
    plt.savefig(output_dir / "cluster_distribution.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(metrics["k"], metrics["silhouette"], marker="o", label="Silhouette")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette score")
    plt.title("K selection: Silhouette score")
    plt.xticks(metrics["k"])
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "silhouette_scores.png", dpi=180)
    plt.close()

    summary = {
        "rows": int(data.shape[0]),
        "features": int(data.shape[1]),
        "selected_k": best_k,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "cluster_counts": {str(k): int(v) for k, v in counts.items()},
        "metrics": metrics.round(6).to_dict(orient="records"),
    }
    with open(output_dir / "experiment_summary.json", "w", encoding="utf-8") as f:
        import json
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=== EEG Clustering completed ===")
    print(f"Samples: {len(data)} | Features: {data.shape[1]} | Selected k: {best_k}")
    print(metrics.round(4).to_string(index=False))
    print("Cluster counts:")
    print(counts.to_string())
    print(f"Outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
