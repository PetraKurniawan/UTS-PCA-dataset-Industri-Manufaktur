from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("show-pca").getOrCreate()

df = spark.read.parquet("hdfs:///output/pca_result")

df.select("pca_features", "Machine failure").show(20, False)

spark.stop()