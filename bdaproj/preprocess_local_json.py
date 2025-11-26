from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, from_unixtime, when, lag, expr,
    stddev_samp, avg, date_format
)
from pyspark.sql.window import Window
import pyspark.sql.functions as F

spark = SparkSession.builder.appName("LocalJSONPreprocessing").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

# Relative paths
input_path = "./finance/raw/sample_stock_data.json"
output_path = "./finance/clean/"

# Read JSON file
df = spark.read.json(input_path)

# Basic cleaning
df = df.withColumn("price", col("price").cast("double"))
df = df.filter(col("price").isNotNull() & (col("price") > 0))
df = df.dropDuplicates(["symbol", "timestamp"])

# Handle timestamp (seconds vs milliseconds)
df = df.withColumn(
    "event_ts",
    when(col("timestamp") > 1e12, (col("timestamp") / 1000).cast("timestamp"))
    .otherwise(from_unixtime(col("timestamp")).cast("timestamp"))
)

# Compute log returns per symbol
w = Window.partitionBy("symbol").orderBy("event_ts")
df = df.withColumn("prev_price", lag("price").over(w))
df = df.withColumn("log_return", expr("ln(price / prev_price)"))

# Rolling volatility and drift
rolling = w.rowsBetween(-29, 0)
df = df.withColumn("rolling_vol", stddev_samp("log_return").over(rolling))
df = df.withColumn("rolling_drift", avg("log_return").over(rolling))

# Annualize volatility (assuming 1-min frequency)
minutes_per_year = 252 * 390
df = df.withColumn("rolling_vol_ann", col("rolling_vol") * F.sqrt(F.lit(minutes_per_year)))

# Add date for partitioning
df = df.withColumn("date", date_format(col("event_ts"), "yyyy-MM-dd"))

# Select columns
out = df.select("symbol", "event_ts", "price", "log_return", "rolling_vol_ann", "rolling_drift", "date")

# Write to clean folder (Parquet format)
out.write.mode("overwrite").partitionBy("symbol", "date").parquet(output_path)

print("✅ Preprocessing complete! Output written to:", output_path)
spark.stop()

