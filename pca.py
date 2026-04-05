from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler, PCA

spark = SparkSession.builder.appName("PCA-FULL").getOrCreate()

print("PCA START")

# =========================
# LOAD DATA
# =========================
df = spark.read.parquet("hdfs:///output/preprocessed")

label_col = "Machine failure"
failure_cols = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']

feature_cols = [c for c in df.columns if c not in failure_cols + [label_col]]

print(f"Feature columns: {len(feature_cols)}")

# =========================
# VECTOR ASSEMBLER
# =========================
assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features_raw"
)

df = assembler.transform(df)

# =========================
# SCALING
# =========================
scaler = StandardScaler(
    inputCol="features_raw",
    outputCol="features",
    withMean=True,
    withStd=True
)

scaler_model = scaler.fit(df)
df = scaler_model.transform(df)

# =========================
# PCA
# =========================
pca = PCA(k=2, inputCol="features", outputCol="pca_features")
model = pca.fit(df)
df = model.transform(df)

print("PCA transformation done")

# =========================
# SAVE PCA RESULT
# =========================
df.select("pca_features", label_col) \
  .write \
  .mode("overwrite") \
  .parquet("hdfs:///output/pca_result")

print("PCA result saved -> /output/pca_result")

# =========================
# LOADINGS (RAW)
# =========================
components = model.pc.toArray()

rows = []
for i, feature in enumerate(feature_cols):
    rows.append((feature, float(components[i][0]), float(components[i][1])))

loadings_df = spark.createDataFrame(rows, ["feature", "PC1", "PC2"])

loadings_df.write \
    .mode("overwrite") \
    .parquet("hdfs:///output/loadings")

print("Loadings saved -> /output/loadings")

# =========================
# VARIANCE EXPLAINED
# =========================
variance = model.explainedVariance.toArray()

variance_rows = [(int(i + 1), float(v)) for i, v in enumerate(variance)]

variance_df = spark.createDataFrame(variance_rows, ["PC", "variance"])

variance_df.write \
    .mode("overwrite") \
    .parquet("hdfs:///output/variance")

print("Variance saved -> /output/variance")

print("\n=== EXPLAINED VARIANCE ===")
for i, v in enumerate(variance):
    print(f"PC{i+1}: {v:.6f}")

print("TOTAL VARIANCE:", sum(variance))

# =========================
# PCA LOADINGS ANALYSIS
# =========================
print("\n==============================")
print("PCA LOADINGS ANALYSIS")
print("==============================")

loadings = loadings_df.toPandas().set_index("feature")

# magnitude kontribusi total
loadings["magnitude"] = (loadings["PC1"]**2 + loadings["PC2"]**2) ** 0.5

# sorting
pc1_sorted = loadings["PC1"].abs().sort_values(ascending=False)
pc2_sorted = loadings["PC2"].abs().sort_values(ascending=False)
global_sorted = loadings.sort_values("magnitude", ascending=False)

# =========================
# FULL MATRIX
# =========================
print("\nFULL LOADINGS MATRIX")
print(loadings)

# =========================
# PC1 RANKING
# =========================
print("\nTOP FEATURES PC1")
for i, f in enumerate(pc1_sorted.index):
    print(f"{i+1}. {f} ({loadings.loc[f, 'PC1']:.4f})")

# =========================
# PC2 RANKING
# =========================
print("\nTOP FEATURES PC2")
for i, f in enumerate(pc2_sorted.index):
    print(f"{i+1}. {f} ({loadings.loc[f, 'PC2']:.4f})")

# =========================
# GLOBAL RANKING
# =========================
print("\nTOP GLOBAL FEATURES")
for i, row in enumerate(global_sorted.head(5).itertuples()):
    print(f"{i+1}. {row.Index} | magnitude={row.magnitude:.4f} | PC1={row.PC1:.4f} | PC2={row.PC2:.4f}")

# =========================
# TOP 3 FEATURES
# =========================
pc1_top = pc1_sorted.head(3).index.tolist()
pc2_top = pc2_sorted.head(3).index.tolist()

print("\nTOP 3 FEATURES")
print("PC1:", pc1_top)
print("PC2:", pc2_top)

# =========================
# INTERPRETATION
# =========================
print("\nINTERPRETASI PCA")

print("\nPC1 (pola utama mesin):")
for f in pc1_top:
    print("-", f)

print("\nPC2 (variasi / anomali):")
for f in pc2_top:
    print("-", f)

# =========================
# CONCLUSION
# =========================
print("\nKESIMPULAN")
print("PC1 menangkap pola utama operasional mesin")
print("PC2 menangkap variasi tambahan atau anomali")
print("PCA berhasil mereduksi dimensi data")
print("Hasil siap digunakan untuk clustering atau anomaly detection")

spark.stop()
print("PCA FINISHED SUCCESSFULLY")