"""
Phase 3: Unsupervised Learning - Clustering and Anomaly Detection
This script performs K-Means clustering, determines optimal clusters using Elbow Method,
and visualizes clusters using PCA.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 80)
print("PHASE 3: UNSUPERVISED LEARNING - CLUSTERING AND ANOMALY DETECTION")
print("=" * 80)

# ============================================================================
# 1. LOAD DATA
# ============================================================================

print("\n1. LOADING DATA")
print("-" * 80)

df_processed = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/dataset_processed.csv')

# Select numeric features for clustering
numeric_features = ['Poids', 'Volume', 'Conductivite', 'Opacite', 'Rigidite', 'Prix_Revente']
X = df_processed[numeric_features].values

print(f"Dataset shape: {X.shape}")
print(f"Features: {numeric_features}")

# ============================================================================
# 2. ELBOW METHOD - DETERMINE OPTIMAL CLUSTERS
# ============================================================================

print("\n2. ELBOW METHOD - DETERMINING OPTIMAL CLUSTERS")
print("-" * 80)

inertias = []
silhouette_scores = []
davies_bouldin_scores = []
K_range = range(2, 11)

for k in K_range:
    print(f"Testing k={k}...")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X)
    
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X, kmeans.labels_))
    davies_bouldin_scores.append(davies_bouldin_score(X, kmeans.labels_))
    
    print(f"  Inertia: {kmeans.inertia_:.2f}")
    print(f"  Silhouette Score: {silhouette_scores[-1]:.4f}")
    print(f"  Davies-Bouldin Index: {davies_bouldin_scores[-1]:.4f}")

# Plot elbow curve
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Clustering Evaluation Metrics', fontsize=14, fontweight='bold')

# Inertia
axes[0].plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
axes[0].set_xlabel('Number of Clusters (k)')
axes[0].set_ylabel('Inertia')
axes[0].set_title('Elbow Method')
axes[0].grid(True, alpha=0.3)

# Silhouette Score (higher is better)
axes[1].plot(K_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
axes[1].set_xlabel('Number of Clusters (k)')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_title('Silhouette Score (Higher is Better)')
axes[1].grid(True, alpha=0.3)

# Davies-Bouldin Index (lower is better)
axes[2].plot(K_range, davies_bouldin_scores, 'ro-', linewidth=2, markersize=8)
axes[2].set_xlabel('Number of Clusters (k)')
axes[2].set_ylabel('Davies-Bouldin Index')
axes[2].set_title('Davies-Bouldin Index (Lower is Better)')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/09_elbow_method.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: 09_elbow_method.png")
plt.close()

# Determine optimal k (using silhouette score)
optimal_k = K_range[np.argmax(silhouette_scores)]
print(f"\nOptimal number of clusters (Silhouette): k={optimal_k}")

# ============================================================================
# 3. FINAL CLUSTERING WITH OPTIMAL K
# ============================================================================

print("\n3. FINAL CLUSTERING WITH OPTIMAL K")
print("-" * 80)

kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
clusters = kmeans_final.fit_predict(X)

print(f"Cluster distribution:")
unique, counts = np.unique(clusters, return_counts=True)
for cluster_id, count in zip(unique, counts):
    print(f"  Cluster {cluster_id}: {count} samples ({count/len(clusters)*100:.1f}%)")

# ============================================================================
# 4. PCA FOR 2D VISUALIZATION
# ============================================================================

print("\n4. PCA FOR 2D VISUALIZATION")
print("-" * 80)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total variance explained: {sum(pca.explained_variance_ratio_)*100:.2f}%")

# ============================================================================
# 5. CLUSTER VISUALIZATION
# ============================================================================

print("\n5. CLUSTER VISUALIZATION")
print("-" * 80)

# Plot 1: Clusters in 2D PCA space
fig, ax = plt.subplots(figsize=(12, 8))

scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis', 
                     s=50, alpha=0.6, edgecolors='black', linewidth=0.5)

# Plot cluster centers
centers_pca = pca.transform(kmeans_final.cluster_centers_)
ax.scatter(centers_pca[:, 0], centers_pca[:, 1], c='red', marker='X', 
          s=300, edgecolors='black', linewidth=2, label='Centroids')

ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
ax.set_title(f'K-Means Clustering (k={optimal_k}) - PCA Visualization', 
            fontsize=14, fontweight='bold')

cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Cluster')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/10_clusters_pca.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 10_clusters_pca.png")
plt.close()

# ============================================================================
# 6. CLUSTER CHARACTERISTICS
# ============================================================================

print("\n6. CLUSTER CHARACTERISTICS")
print("-" * 80)

# Add cluster labels to dataframe
df_processed['Cluster'] = clusters

# Analyze cluster characteristics
for cluster_id in range(optimal_k):
    print(f"\nCluster {cluster_id}:")
    cluster_data = df_processed[df_processed['Cluster'] == cluster_id]
    
    print(f"  Size: {len(cluster_data)} samples")
    print(f"  Mean values:")
    for feature in numeric_features:
        print(f"    {feature}: {cluster_data[feature].mean():.4f}")
    
    print(f"  Category distribution:")
    category_dist = cluster_data['Categorie'].value_counts()
    for cat, count in category_dist.items():
        print(f"    {cat}: {count} ({count/len(cluster_data)*100:.1f}%)")

# ============================================================================
# 7. ANOMALY DETECTION
# ============================================================================

print("\n7. ANOMALY DETECTION")
print("-" * 80)

# Calculate distance to nearest cluster center
distances = np.min(kmeans_final.transform(X), axis=1)

# Define anomalies as samples in top 5% of distances
threshold = np.percentile(distances, 95)
anomalies = distances > threshold

print(f"Distance threshold (95th percentile): {threshold:.4f}")
print(f"Number of anomalies detected: {np.sum(anomalies)} ({np.sum(anomalies)/len(X)*100:.1f}%)")

# Visualize anomalies
fig, ax = plt.subplots(figsize=(12, 8))

# Normal points
normal_mask = ~anomalies
ax.scatter(X_pca[normal_mask, 0], X_pca[normal_mask, 1], 
          c=clusters[normal_mask], cmap='viridis', s=50, alpha=0.6, 
          edgecolors='black', linewidth=0.5, label='Normal')

# Anomalies
ax.scatter(X_pca[anomalies, 0], X_pca[anomalies, 1], 
          c='red', marker='X', s=200, edgecolors='black', linewidth=1.5, 
          label='Anomalies', alpha=0.8)

# Cluster centers
ax.scatter(centers_pca[:, 0], centers_pca[:, 1], c='yellow', marker='*', 
          s=500, edgecolors='black', linewidth=2, label='Centroids')

ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
ax.set_title(f'Anomaly Detection - Distance-based (k={optimal_k})', 
            fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/11_anomalies_detection.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 11_anomalies_detection.png")
plt.close()

# ============================================================================
# 8. CLUSTER COMPARISON WITH CATEGORIES
# ============================================================================

print("\n8. CLUSTER VS CATEGORY ANALYSIS")
print("-" * 80)

# Create crosstab
cluster_category = pd.crosstab(df_processed['Cluster'], df_processed['Categorie'])

fig, ax = plt.subplots(figsize=(10, 6))
cluster_category.plot(kind='bar', ax=ax, edgecolor='black')
ax.set_title('Waste Categories Distribution by Cluster', fontsize=14, fontweight='bold')
ax.set_xlabel('Cluster')
ax.set_ylabel('Count')
ax.legend(title='Category', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/12_cluster_category_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 12_cluster_category_distribution.png")
plt.close()

# ============================================================================
# 9. SAVE CLUSTERING RESULTS
# ============================================================================

print("\n9. SAVING CLUSTERING RESULTS")
print("-" * 80)

# Save models
with open('/home/ubuntu/eco-smart-classifier/models/kmeans_model.pkl', 'wb') as f:
    pickle.dump(kmeans_final, f)
print("✓ Saved: kmeans_model.pkl")

with open('/home/ubuntu/eco-smart-classifier/models/pca_model.pkl', 'wb') as f:
    pickle.dump(pca, f)
print("✓ Saved: pca_model.pkl")

# Save processed data with clusters
df_processed.to_csv('/home/ubuntu/eco-smart-classifier/data/dataset_with_clusters.csv', index=False)
print("✓ Saved: dataset_with_clusters.csv")

# Save clustering results
clustering_results = {
    'optimal_k': optimal_k,
    'silhouette_scores': silhouette_scores,
    'davies_bouldin_scores': davies_bouldin_scores,
    'inertias': inertias,
    'anomaly_threshold': threshold,
    'anomaly_count': np.sum(anomalies),
    'pca_variance_explained': pca.explained_variance_ratio_
}

with open('/home/ubuntu/eco-smart-classifier/models/clustering_results.pkl', 'wb') as f:
    pickle.dump(clustering_results, f)
print("✓ Saved: clustering_results.pkl")

print("\n" + "=" * 80)
print("PHASE 3 COMPLETE: Unsupervised learning and clustering analysis finished!")
print("=" * 80)
print(f"\nOptimal number of clusters: {optimal_k}")
print(f"Silhouette Score: {silhouette_scores[optimal_k-2]:.4f}")
print(f"Anomalies detected: {np.sum(anomalies)} ({np.sum(anomalies)/len(X)*100:.1f}%)")
print(f"PCA variance explained: {sum(pca.explained_variance_ratio_)*100:.2f}%")
