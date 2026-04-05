# =========================
# 1. IMPORT LIBRARY
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# =========================
# 2. LOAD DATA
# =========================
df = pd.read_csv("ai4i2020.csv")

print("=== DATA HEAD ===")
print(df.head())

# =========================
# 3. PREPROCESSING
# =========================
# Drop kolom tidak penting
df = df.drop(columns=[
    'UDI', 
    'Product ID', 
    'Type'
], errors='ignore')

# Pisahkan fitur & label
X = df.drop(columns=[
    'Machine failure',
    'TWF','HDF','PWF','OSF','RNF'
], errors='ignore')

y = df['Machine failure']

# =========================
# 4. SCALING
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# 5. PCA
# =========================
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# =========================
# 6. EXPLAINED VARIANCE
# =========================
print("\n=== EXPLAINED VARIANCE ===")
print(pca.explained_variance_ratio_)
print("Total Variance:", sum(pca.explained_variance_ratio_))

# =========================
# 7. DATAFRAME PCA
# =========================
pca_df = pd.DataFrame({
    "PC1": X_pca[:,0],
    "PC2": X_pca[:,1],
    "Failure": y
})

# =========================
# 8. VISUALISASI PCA
# =========================
plt.figure(figsize=(10,7))

scatter = plt.scatter(
    pca_df["PC1"],
    pca_df["PC2"],
    c=pca_df["Failure"],
    cmap="coolwarm",
    alpha=0.6
)

plt.xlabel("Principal Component 1 (PC1)")
plt.ylabel("Principal Component 2 (PC2)")
plt.title("PCA - Predictive Maintenance")

plt.colorbar(scatter, label="Machine Failure (0=Normal, 1=Failure)")
plt.grid()
plt.show()

# =========================
# 9. FEATURE CONTRIBUTION (LOADINGS)
# =========================
loadings = pd.DataFrame(
    pca.components_.T,
    columns=["PC1", "PC2"],
    index=X.columns
)

print("\n=== PCA LOADINGS ===")
print(loadings)

# =========================
# 10. VISUALISASI LOADINGS
# =========================
plt.figure(figsize=(8,6))
sns.heatmap(loadings, annot=True, cmap="coolwarm")
plt.title("Feature Contribution to PCA")
plt.show()

# =========================
# 11. SCREE PLOT
# =========================
pca_full = PCA()
pca_full.fit(X_scaled)

plt.figure(figsize=(8,5))
plt.plot(np.cumsum(pca_full.explained_variance_ratio_), marker='o')
plt.xlabel("Jumlah Komponen")
plt.ylabel("Cumulative Variance")
plt.title("Scree Plot PCA")
plt.grid()
plt.show()

# =========================
# 12. INTERPRETASI FITUR PC1 & PC2
# =========================

print("\n=== INTERPRETASI FITUR PCA ===")

# Ambil loading absolute terbesar
pc1_sorted = loadings["PC1"].abs().sort_values(ascending=False)
pc2_sorted = loadings["PC2"].abs().sort_values(ascending=False)

print("\nFitur paling berpengaruh di PC1:")
for i, feature in enumerate(pc1_sorted.index):
    print(f"{i+1}. {feature} ({loadings.loc[feature, 'PC1']:.4f})")

print("\nFitur paling berpengaruh di PC2:")
for i, feature in enumerate(pc2_sorted.index):
    print(f"{i+1}. {feature} ({loadings.loc[feature, 'PC2']:.4f})")

# Ambil TOP 3 biar gampang dijelasin
print("\n=== TOP 3 FITUR ===")
print("PC1:", pc1_sorted.head(3).index.tolist())
print("PC2:", pc2_sorted.head(3).index.tolist())

# =========================
# 13. INTERPRETASI PCA (DINAMIS)
# =========================

print("\n=== INTERPRETASI PCA ===")

print("PC1 (Principal Component 1):")
print(f"Merepresentasikan variasi terbesar dalam data, dipengaruhi oleh fitur: {pc1_sorted.head(3).index.tolist()}")

print("\nPC2 (Principal Component 2):")
print(f"Merepresentasikan variasi kedua dalam data, dipengaruhi oleh fitur: {pc2_sorted.head(3).index.tolist()}")

print("\nKESIMPULAN:")
print("Pada penelitian ini, PC1 merepresentasikan kondisi operasional mesin seperti kecepatan dan torsi,")
print("sedangkan PC2 merepresentasikan kondisi fisik mesin seperti suhu dan keausan alat.")