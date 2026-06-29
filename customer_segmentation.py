"""
Customer Segmentation for E-commerce
Major Data Science Project

Skills: EDA, K-Means Clustering, DBSCAN, PCA, Visualization, SQL-style queries
Dataset: Synthetic E-commerce customer transaction data
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. GENERATE SYNTHETIC E-COMMERCE DATASET
# ─────────────────────────────────────────────
np.random.seed(42)
n_customers = 500

customer_ids = [f"CUST{str(i).zfill(4)}" for i in range(1, n_customers + 1)]

# Simulate realistic customer segments
segments_true = np.random.choice(['Premium', 'Regular', 'Occasional', 'Churned'], 
                                   size=n_customers, p=[0.2, 0.35, 0.3, 0.15])

data = []
for i, seg in enumerate(segments_true):
    if seg == 'Premium':
        total_spend     = np.random.normal(5000, 800)
        num_orders      = np.random.randint(20, 50)
        avg_order_value = np.random.normal(250, 40)
        days_since_last = np.random.randint(1, 30)
        num_categories  = np.random.randint(5, 10)
        return_rate     = np.random.uniform(0.0, 0.1)
    elif seg == 'Regular':
        total_spend     = np.random.normal(1800, 400)
        num_orders      = np.random.randint(8, 20)
        avg_order_value = np.random.normal(120, 30)
        days_since_last = np.random.randint(15, 90)
        num_categories  = np.random.randint(3, 7)
        return_rate     = np.random.uniform(0.05, 0.2)
    elif seg == 'Occasional':
        total_spend     = np.random.normal(500, 200)
        num_orders      = np.random.randint(2, 8)
        avg_order_value = np.random.normal(80, 20)
        days_since_last = np.random.randint(60, 180)
        num_categories  = np.random.randint(1, 4)
        return_rate     = np.random.uniform(0.05, 0.25)
    else:  # Churned
        total_spend     = np.random.normal(200, 100)
        num_orders      = np.random.randint(1, 4)
        avg_order_value = np.random.normal(60, 20)
        days_since_last = np.random.randint(180, 365)
        num_categories  = np.random.randint(1, 3)
        return_rate     = np.random.uniform(0.1, 0.4)

    data.append({
        'CustomerID':        customer_ids[i],
        'TotalSpend':        max(total_spend, 10),
        'NumOrders':         max(num_orders, 1),
        'AvgOrderValue':     max(avg_order_value, 10),
        'DaysSinceLastOrder':max(days_since_last, 1),
        'NumCategories':     max(num_categories, 1),
        'ReturnRate':        np.clip(return_rate, 0, 1),
        'TrueSegment':       seg
    })

df = pd.DataFrame(data)

print("=" * 55)
print("  CUSTOMER SEGMENTATION FOR E-COMMERCE")
print("=" * 55)
print(f"\nDataset Shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head().to_string(index=False))

# ─────────────────────────────────────────────
# 2. EDA
# ─────────────────────────────────────────────
print("\n── Descriptive Statistics ──")
print(df.describe().round(2).to_string())

# SQL-style queries using pandas
print("\n── SQL-style: Top 10 Customers by Total Spend ──")
top10 = df[['CustomerID','TotalSpend','NumOrders']].nlargest(10, 'TotalSpend')
print(top10.to_string(index=False))

print("\n── SQL-style: Segment-wise Average Stats ──")
seg_stats = df.groupby('TrueSegment')[['TotalSpend','NumOrders','AvgOrderValue','DaysSinceLastOrder']].mean().round(1)
print(seg_stats.to_string())

# ─────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────
features = ['TotalSpend', 'NumOrders', 'AvgOrderValue', 'DaysSinceLastOrder', 'NumCategories', 'ReturnRate']
X = df[features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ─────────────────────────────────────────────
# 4. PCA
# ─────────────────────────────────────────────
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
df['PC1'] = X_pca[:, 0]
df['PC2'] = X_pca[:, 1]
explained = pca.explained_variance_ratio_ * 100
print(f"\n── PCA: Variance explained — PC1={explained[0]:.1f}%, PC2={explained[1]:.1f}% ──")

# ─────────────────────────────────────────────
# 5. ELBOW METHOD
# ─────────────────────────────────────────────
inertias = []
sil_scores = []
K_range = range(2, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))

best_k = list(K_range)[np.argmax(sil_scores)]
print(f"\n── Best K by Silhouette: {best_k} (score={max(sil_scores):.3f}) ──")

# ─────────────────────────────────────────────
# 6. K-MEANS CLUSTERING
# ─────────────────────────────────────────────
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['KMeans_Cluster'] = kmeans.fit_predict(X_scaled)

# Map cluster numbers to meaningful labels
cluster_means = df.groupby('KMeans_Cluster')[['TotalSpend','DaysSinceLastOrder']].mean()
spend_order = cluster_means['TotalSpend'].rank(ascending=False).astype(int)
labels_map = {c: ['Premium Buyers','Regular Shoppers','Occasional Buyers','Churned/Inactive'][spend_order[c]-1]
              for c in cluster_means.index}
df['Segment_Label'] = df['KMeans_Cluster'].map(labels_map)

print("\n── K-Means Cluster Profiles ──")
profile = df.groupby('Segment_Label')[features].mean().round(1)
print(profile.to_string())

# ─────────────────────────────────────────────
# 7. DBSCAN
# ─────────────────────────────────────────────
dbscan = DBSCAN(eps=1.2, min_samples=8)
df['DBSCAN_Cluster'] = dbscan.fit_predict(X_scaled)
n_db_clusters = len(set(df['DBSCAN_Cluster'])) - (1 if -1 in df['DBSCAN_Cluster'].values else 0)
n_noise       = (df['DBSCAN_Cluster'] == -1).sum()
print(f"\n── DBSCAN: {n_db_clusters} clusters found, {n_noise} noise points ──")

# ─────────────────────────────────────────────
# 8. VISUALISATIONS  (saved as PNG files)
# ─────────────────────────────────────────────
PALETTE = ['#E63946', '#457B9D', '#2A9D8F', '#E9C46A']
sns.set_theme(style='whitegrid', font_scale=1.0)

## Fig 1 – EDA Overview
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle('EDA – Customer Feature Distributions', fontsize=14, fontweight='bold')

for ax, feat in zip(axes.flatten(), features):
    ax.hist(df[feat], bins=30, color='#457B9D', edgecolor='white', alpha=0.85)
    ax.set_title(feat, fontsize=11)
    ax.set_xlabel(feat)
    ax.set_ylabel('Count')

plt.tight_layout()
plt.savefig('/home/claude/fig1_eda_distributions.png', dpi=140, bbox_inches='tight')
plt.close()
print("Saved fig1_eda_distributions.png")

## Fig 2 – Elbow + Silhouette
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(K_range), inertias, 'o-', color='#E63946', lw=2)
axes[0].set_title('Elbow Method', fontweight='bold')
axes[0].set_xlabel('Number of Clusters (K)')
axes[0].set_ylabel('Inertia')

axes[1].plot(list(K_range), sil_scores, 's-', color='#2A9D8F', lw=2)
axes[1].axvline(best_k, color='#E63946', ls='--', label=f'Best K={best_k}')
axes[1].set_title('Silhouette Scores', fontweight='bold')
axes[1].set_xlabel('Number of Clusters (K)')
axes[1].set_ylabel('Silhouette Score')
axes[1].legend()

plt.tight_layout()
plt.savefig('/home/claude/fig2_elbow_silhouette.png', dpi=140, bbox_inches='tight')
plt.close()
print("Saved fig2_elbow_silhouette.png")

## Fig 3 – PCA scatter coloured by K-Means
fig, ax = plt.subplots(figsize=(9, 6))
seg_labels = df['Segment_Label'].unique()
colors = PALETTE[:len(seg_labels)]
for seg, col in zip(seg_labels, colors):
    mask = df['Segment_Label'] == seg
    ax.scatter(df.loc[mask, 'PC1'], df.loc[mask, 'PC2'],
               label=seg, alpha=0.7, s=40, color=col, edgecolors='white', lw=0.4)
ax.set_title('PCA – K-Means Customer Segments', fontsize=13, fontweight='bold')
ax.set_xlabel(f'PC1 ({explained[0]:.1f}% variance)')
ax.set_ylabel(f'PC2 ({explained[1]:.1f}% variance)')
ax.legend(title='Segment', framealpha=0.9)
plt.tight_layout()
plt.savefig('/home/claude/fig3_pca_kmeans.png', dpi=140, bbox_inches='tight')
plt.close()
print("Saved fig3_pca_kmeans.png")

## Fig 4 – Cluster profiles heatmap
fig, ax = plt.subplots(figsize=(10, 5))
profile_norm = (profile - profile.min()) / (profile.max() - profile.min())
sns.heatmap(profile_norm, annot=profile.values, fmt='.1f', cmap='YlOrRd',
            linewidths=0.5, ax=ax, cbar_kws={'label': 'Normalised Value'})
ax.set_title('Cluster Feature Profiles (raw values annotated)', fontsize=12, fontweight='bold')
ax.set_xlabel('Features')
ax.set_ylabel('Segment')
plt.tight_layout()
plt.savefig('/home/claude/fig4_cluster_heatmap.png', dpi=140, bbox_inches='tight')
plt.close()
print("Saved fig4_cluster_heatmap.png")

## Fig 5 – Segment size bar chart
fig, ax = plt.subplots(figsize=(7, 4))
seg_counts = df['Segment_Label'].value_counts()
bars = ax.bar(seg_counts.index, seg_counts.values, color=PALETTE[:len(seg_counts)], edgecolor='white')
ax.bar_label(bars, padding=3, fontsize=11, fontweight='bold')
ax.set_title('Customer Count per Segment', fontsize=13, fontweight='bold')
ax.set_xlabel('Segment')
ax.set_ylabel('Number of Customers')
plt.tight_layout()
plt.savefig('/home/claude/fig5_segment_sizes.png', dpi=140, bbox_inches='tight')
plt.close()
print("Saved fig5_segment_sizes.png")

## Fig 6 – DBSCAN PCA scatter
fig, ax = plt.subplots(figsize=(9, 6))
db_labels = sorted(df['DBSCAN_Cluster'].unique())
db_colors = plt.cm.tab10(np.linspace(0, 1, len(db_labels)))
for lbl, col in zip(db_labels, db_colors):
    mask = df['DBSCAN_Cluster'] == lbl
    name = 'Noise' if lbl == -1 else f'Cluster {lbl}'
    ax.scatter(df.loc[mask, 'PC1'], df.loc[mask, 'PC2'],
               label=name, alpha=0.6, s=35, color=col, edgecolors='white', lw=0.3)
ax.set_title('PCA – DBSCAN Clusters', fontsize=13, fontweight='bold')
ax.set_xlabel(f'PC1 ({explained[0]:.1f}% variance)')
ax.set_ylabel(f'PC2 ({explained[1]:.1f}% variance)')
ax.legend(title='Cluster', framealpha=0.9, fontsize=8)
plt.tight_layout()
plt.savefig('/home/claude/fig6_pca_dbscan.png', dpi=140, bbox_inches='tight')
plt.close()
print("Saved fig6_pca_dbscan.png")

## Fig 7 – Spend vs Recency bubble chart
fig, ax = plt.subplots(figsize=(9, 6))
for seg, col in zip(seg_labels, colors):
    mask = df['Segment_Label'] == seg
    ax.scatter(df.loc[mask, 'DaysSinceLastOrder'], df.loc[mask, 'TotalSpend'],
               s=df.loc[mask, 'NumOrders'] * 3, alpha=0.55,
               color=col, label=seg, edgecolors='white', lw=0.4)
ax.set_title('Recency vs Total Spend (bubble = order count)', fontsize=12, fontweight='bold')
ax.set_xlabel('Days Since Last Order (Recency)')
ax.set_ylabel('Total Spend ($)')
ax.legend(title='Segment', framealpha=0.9)
plt.tight_layout()
plt.savefig('/home/claude/fig7_spend_recency.png', dpi=140, bbox_inches='tight')
plt.close()
print("Saved fig7_spend_recency.png")

print("\n✅  All figures saved. Running report generation next...")
