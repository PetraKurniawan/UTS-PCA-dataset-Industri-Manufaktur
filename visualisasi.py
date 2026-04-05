import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pyspark.sql import SparkSession

# =========================
# INIT SPARK
# =========================
spark = SparkSession.builder.appName("PCA-VISUALIZATION").getOrCreate()

print("Loading PCA result dari HDFS...")

# =========================
# LOAD PCA RESULT
# =========================
df = spark.read.parquet("hdfs:///output/pca_result")

pdf = df.toPandas()

# ambil PC1 & PC2 dari vector
pdf["PC1"] = pdf["pca_features"].apply(lambda x: float(x[0]))
pdf["PC2"] = pdf["pca_features"].apply(lambda x: float(x[1]))

print("Convert ke Pandas sukses")

# =========================
# OUTPUT FOLDER
# =========================
output_dir = "/home/christianpetra/pca_manufaktur/pca_output"
os.makedirs(output_dir, exist_ok=True)

print(f"Output: {output_dir}")

# =========================
# SCATTER PCA (BASIC)
# =========================
plt.figure()

normal = pdf[pdf["Machine failure"] == 0]
failure = pdf[pdf["Machine failure"] == 1]

plt.scatter(normal["PC1"], normal["PC2"], label="Normal", alpha=0.5)
plt.scatter(failure["PC1"], failure["PC2"], label="Failure", alpha=0.7)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA Scatter Plot")
plt.legend()

plt.savefig(os.path.join(output_dir, "scatter.png"))
plt.close()

print("Scatter saved")

# =========================
# SCATTER + GARIS
# =========================
plt.figure()

plt.scatter(normal["PC1"], normal["PC2"], label="Normal", alpha=0.5)
plt.scatter(failure["PC1"], failure["PC2"], label="Failure", alpha=0.7)

# garis sumbu
plt.axhline(0)
plt.axvline(0)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA Scatter Plot with Axis")
plt.legend()

plt.savefig(os.path.join(output_dir, "scatter_with_line.png"))
plt.close()

print("Scatter with line saved")

# =========================
# LOAD LOADINGS
# =========================
print("Generate loadings...")

loadings_spark = spark.read.parquet("hdfs:///output/loadings")
loadings = loadings_spark.toPandas().set_index("feature")

# =========================
# LOADINGS PLOT (ARROW)
# =========================
plt.figure()

for feature in loadings.index:
    x = loadings.loc[feature, "PC1"]
    y = loadings.loc[feature, "PC2"]

    plt.arrow(0, 0, x, y, head_width=0.02, alpha=0.7)
    plt.text(x, y, feature, fontsize=9)

plt.axhline(0)
plt.axvline(0)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA Loadings Plot")

plt.savefig(os.path.join(output_dir, "loadings.png"))
plt.close()

print("Loadings plot saved")

# =========================
# HEATMAP LOADINGS
# =========================
plt.figure()

sns.heatmap(
    loadings,
    annot=True,
    cmap="coolwarm",
    center=0
)

plt.title("Feature Contribution to PCA")

plt.savefig(os.path.join(output_dir, "heatmap.png"))
plt.close()

print("Heatmap saved")

# =========================
# DONE
# =========================
spark.stop()

print("Visualisasi selesai")