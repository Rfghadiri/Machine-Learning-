# =====================================
# Urban Land Use Optimization
# FULL STABLE PIPELINE – RSMG READY (K ≥ 4)
# =====================================

import pandas as pd
import numpy as np

from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.impute import KNNImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

from statsmodels.stats.outliers_influence import variance_inflation_factor

import matplotlib.pyplot as plt
import seaborn as sns

# =====================================
# 1. LOAD DATA
# =====================================

df = pd.read_csv(
    r"C:\Users\Aref\Desktop\All_indices_CSV_comma delimited_Gosr.csv"
)

df.columns = df.columns.str.strip()

ID = df["FID"] if "FID" in df.columns else np.arange(len(df))

X = df.drop(columns=["FID"], errors="ignore")

print("Data Shape:", X.shape)

# =====================================
# 2. MISSING VALUE HANDLING (NO DROPPING)
# =====================================

missing_percent = X.isnull().mean() * 100
print("\nMissing Values (%):")
print(missing_percent)

imputer = KNNImputer(n_neighbors=5)
X_imputed = pd.DataFrame(
    imputer.fit_transform(X),
    columns=X.columns
)

# =====================================
# 3. CORRELATION MATRIX
# =====================================

plt.figure(figsize=(12,10))
sns.heatmap(
    X_imputed.corr(),
    cmap="coolwarm",
    center=0
)
plt.title("Correlation Matrix (Imputed Data)")
plt.show()

# =====================================
# 4. VIF (STABLE VERSION - NO DELETION)
# =====================================

X_vif = StandardScaler().fit_transform(X_imputed)

vif_df = pd.DataFrame()
vif_df["Variable"] = X_imputed.columns
vif_df["VIF"] = [
    variance_inflation_factor(X_vif, i)
    for i in range(X_vif.shape[1])
]

print("\nVIF Table:")
print(vif_df.sort_values("VIF", ascending=False))

vif_df.to_csv("VIF_Table.csv", index=False, encoding="utf-8-sig")

# =====================================
# 5. ROBUST SCALING (FOR CLUSTERING)
# =====================================

scaler = RobustScaler()
X_scaled = scaler.fit_transform(X_imputed)

# =====================================
# 6. PCA (90% VARIANCE)
# =====================================

pca = PCA(n_components=0.90)
X_pca = pca.fit_transform(X_scaled)

print("\nPCA Components:", X_pca.shape[1])

# =====================================
# 7. ELBOW METHOD (K ≥ 4)
# =====================================

K_range = range(4, 11)   # حداقل ۴ خوشه برای RSMG
inertia = []

for k in K_range:
    model = KMeans(n_clusters=k, random_state=42, n_init=20)
    model.fit(X_pca)
    inertia.append(model.inertia_)

plt.figure(figsize=(8,5))
plt.plot(K_range, inertia, marker="o")
plt.title("Elbow Method (K ≥ 4 for RSMG)")
plt.xlabel("K")
plt.ylabel("Inertia")
plt.xticks(K_range)
plt.grid()
plt.show()

# =====================================
# 8. VALIDATION METRICS (K ≥ 4)
# =====================================

sil_scores = []
db_scores = []
ch_scores = []

for k in K_range:
    model = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = model.fit_predict(X_pca)

    sil_scores.append(silhouette_score(X_pca, labels))
    db_scores.append(davies_bouldin_score(X_pca, labels))
    ch_scores.append(calinski_harabasz_score(X_pca, labels))

best_k = list(K_range)[np.argmax(sil_scores)]
print("\nBest K (Silhouette):", best_k)

validation = pd.DataFrame({
    "K": list(K_range),
    "Silhouette": sil_scores,
    "Davies_Bouldin": db_scores,
    "Calinski_Harabasz": ch_scores
})

validation.to_csv("Cluster_Validation.csv", index=False, encoding="utf-8-sig")

# =====================================
# 9. FINAL K-MEANS MODEL
# =====================================

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=20)
clusters = kmeans.fit_predict(X_pca)

# =====================================
# 10. PCA VISUALIZATION (2D)
# =====================================

pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_scaled)

plt.figure(figsize=(10,7))
plt.scatter(X_2d[:,0], X_2d[:,1], c=clusters, s=10, cmap="viridis")
plt.title(f"K-Means Clusters (K={best_k}) – RSMG Zones")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.colorbar()
plt.show()

# =====================================
# 11. OUTPUT GIS FILE
# =====================================

output = df.copy()
output["Cluster"] = clusters

output.to_csv("Clustered_Blocks.csv", index=False, encoding="utf-8-sig")

# =====================================
# 12. CLUSTER PROFILE (RAW + STANDARDIZED)
# =====================================

profile_raw = output.groupby("Cluster")[X_imputed.columns].mean()
profile_scaled = pd.DataFrame(X_scaled, columns=X_imputed.columns)
profile_scaled["Cluster"] = clusters
profile_scaled = profile_scaled.groupby("Cluster").mean()

profile_raw.to_csv("Cluster_Profile_Raw.csv")
profile_scaled.to_csv("Cluster_Profile_Scaled.csv")

print("\nCluster Profiles Generated")

# =====================================
# 13. CLUSTER SIZE
# =====================================

cluster_size = pd.Series(clusters).value_counts()
print("\nCluster Size:")
print(cluster_size)

cluster_size.to_csv("Cluster_Size.csv", encoding="utf-8-sig")

# =====================================
# 14. COMPLETION
# =====================================

print("\nPIPELINE COMPLETED SUCCESSFULLY (K ≥ 4)")


# =====================================
# 14. COMPREHENSIVE CLUSTER STATISTICS (Mean, Median, Mode, Std, Min, Max, Q1, Q3)
# =====================================

# =====================================
# 14. COMPREHENSIVE CLUSTER STATISTICS (Mean, Median, Mode, Std, Min, Max, Q1, Q3)
# =====================================

# الحاق برچسب خوشه به داده‌های پرشده
X_cluster = X_imputed.copy()
X_cluster["Cluster"] = clusters

# تعریف توابع آماری برای هر ستون
stat_funcs = {
    'Mean': 'mean',
    'Median': 'median',
    'Std': 'std',
    'Min': 'min',
    'Max': 'max',
    'Q1': lambda x: x.quantile(0.25),
    'Q3': lambda x: x.quantile(0.75),
    'Mode': lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan
}

# ساخت دیکشنری برای agg: هر ستون -> لیست توابع
agg_dict = {col: list(stat_funcs.values()) for col in X_imputed.columns}

# گروه‌بندی و محاسبه
grouped = X_cluster.groupby("Cluster").agg(agg_dict)

# تخت کردن ستون‌های چندسطحی (مثلاً Feature_Mean)
grouped.columns = ['_'.join(col).strip() for col in grouped.columns.values]

# محاسبه تعداد اعضای هر خوشه (Count)
counts = X_cluster.groupby("Cluster").size().rename("Count")

# الحاق Count به عنوان اولین ستون
cluster_stats = pd.concat([counts, grouped], axis=1)

# ذخیره در CSV
cluster_stats.to_csv("Cluster_Comprehensive_Stats.csv", encoding="utf-8-sig")

print("\nComprehensive cluster statistics (mean, mode, std, etc.) saved to 'Cluster_Comprehensive_Stats.csv'.")