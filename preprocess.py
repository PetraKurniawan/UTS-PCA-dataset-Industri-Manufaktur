from pyspark.sql import SparkSession
from pyspark.sql.functions import col

spark = SparkSession.builder.appName("Preprocess").getOrCreate()

print("🔥 Preprocessing start")

df = spark.read.csv("hdfs:///data_manufaktur/ai4i2020.csv", header=True, inferSchema=True)

# drop kolom tidak penting
drop_cols = ['UDI', 'Product ID', 'Type']
df = df.drop(*[c for c in drop_cols if c in df.columns])

# label
df = df.withColumn("Machine failure", col("Machine failure").cast("double"))

# save hasil preprocess
output_path = "hdfs:///output/preprocessed"

df.write.mode("overwrite").parquet(output_path)

print(" Preprocessing selesai ->", output_path)

spark.stop()