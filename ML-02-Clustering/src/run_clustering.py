"""
EEG clustering with K-Means.
Run from project root:
    python src/run_clustering.py --input data/features_raw.csv --output results
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/features_raw.csv")
    parser.add_argument("--output", default="results")
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=6)
    args = parser.parse_args()
    outdir = Path(args.output)
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    df = df.dropna(axis=1, how="all")  # remove fully empty columns
    X = df.select_dtypes(include=[np.number]).copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    if X.shape[1] < 2:
        raise ValueError("At least two numeric EEG channels are required.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    metric_rows = []
    for k in range(args.k_min, args.k_max + 1):
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_scaled)
        metric_rows.append({
            "k": k,
            "inertia": float(KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled).inertia_),
            "silhouette": float(silhouette_score(X_scaled, labels)),
            "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
        })
    metrics = pd.DataFrame(metric_rows)
    best_k = int(metrics.loc[metrics["silhouette"].idxmax(), "k"])
    model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)

    clustered = df.copy()
    clustered["cluster"] = labels
    clustered.to_csv(outdir / "clustered_eeg.csv", index=False)
    metrics.to_csv(outdir / "cluster_metrics.csv", index=False)
    channel_means = clustered.groupby("cluster")[list(X.columns)].mean().T
    channel_means.to_csv(outdir / "cluster_channel_means.csv")

    # PCA is used only to visualize high-dimensional data in 2-D.
    pca = PCA(n_components=2, random_state=42)
    points = pca.fit_transform(X_scaled)
    plt.figure(figsize=(8, 6))
    for c in sorted(np.unique(labels)):
        mask = labels == c
        plt.scatter(points[mask, 0], points[mask, 1], s=12, alpha=.55, label=f"Cluster {c}")
    plt.xlabel("PCA 1"); plt.ylabel("PCA 2"); plt.title("EEG samples in PCA space")
    plt.legend(); plt.tight_layout(); plt.savefig(figdir / "pca_clusters.png", dpi=160); plt.close()

    for col, title, ylabel, filename in [
        ("inertia", "Elbow method", "Inertia", "elbow_method.png"),
        ("silhouette", "Silhouette score by k", "Silhouette score", "silhouette_score.png"),
    ]:
        plt.figure(figsize=(8, 5))
        plt.plot(metrics["k"], metrics[col], marker="o")
        plt.xlabel("Number of clusters (k)"); plt.ylabel(ylabel); plt.title(title)
        plt.xticks(metrics["k"]); plt.grid(alpha=.25); plt.tight_layout()
        plt.savefig(figdir / filename, dpi=160); plt.close()

    counts = pd.Series(labels).value_counts().sort_index()
    plt.figure(figsize=(8, 5)); plt.bar(counts.index.astype(str), counts.values)
    plt.xlabel("Cluster"); plt.ylabel("Samples"); plt.title("Samples per cluster")
    plt.tight_layout(); plt.savefig(figdir / "cluster_distribution.png", dpi=160); plt.close()

    plt.figure(figsize=(12, 7))
    im = plt.imshow(channel_means.values, aspect="auto", cmap="coolwarm")
    plt.colorbar(im, label="Mean channel value")
    plt.yticks(range(len(channel_means.index)), channel_means.index)
    plt.xticks(range(len(channel_means.columns)), channel_means.columns, rotation=90)
    plt.xlabel("Cluster"); plt.ylabel("EEG channel"); plt.title("Mean EEG channel values by cluster")
    plt.tight_layout(); plt.savefig(figdir / "channel_heatmap.png", dpi=160); plt.close()

    print(f"Samples: {len(df)} | Channels: {X.shape[1]} | Selected k: {best_k}")
    print(metrics.to_string(index=False))
    print("Cluster sizes:", counts.to_dict())
    print("Note: clusters are signal-pattern groups, not emotion/stress labels.")

if __name__ == "__main__":
    main()
