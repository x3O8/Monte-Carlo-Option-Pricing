package com.yourorg.option;

import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.expressions.WindowSpec;
import org.apache.spark.sql.expressions.Window;
import static org.apache.spark.sql.functions.*;

/**
 * PreprocessSpark: reads JSON and writes cleaned parquet partitioned by symbol.
 */
public class PreprocessSpark {
    public static void main(String[] args) {
        String inputPath = args.length > 0 ? args[0] : "reliance_converted.json";
        String outPath = args.length > 1 ? args[1] : "./finance/clean";

        SparkSession spark = SparkSession.builder()
            .appName("PreprocessSpark")
            .master("local[*]")
            .getOrCreate();

        Dataset<Row> raw = spark.read()
            .option("multiline", true)
            .json(inputPath);

        System.out.println("Raw schema:");
        raw.printSchema();
        raw.show(5, false);

        Dataset<Row> withDate = raw
            .withColumn("timestamp", col("timestamp").cast("long"))
            .withColumn("price", col("price").cast("double"))
            .withColumn("date", from_unixtime(col("timestamp"), "yyyy-MM-dd"));

        WindowSpec w = Window.partitionBy(col("symbol")).orderBy(col("timestamp"));
        Dataset<Row> withReturns = withDate
            .withColumn("price_lag", lag(col("price"), 1).over(w))
            .withColumn("log_return", when(col("price_lag").isNull(), null)
                .otherwise(log(col("price").divide(col("price_lag")))))
            .withColumn("rolling_stddev",
                expr("stddev_samp(log_return) OVER (PARTITION BY symbol ORDER BY timestamp ROWS BETWEEN 20 PRECEDING AND CURRENT ROW)"))
            .withColumn("sigma_est", when(col("rolling_stddev").isNull(), lit(null))
                .otherwise(col("rolling_stddev").multiply(sqrt(lit(252.0)))));

        Dataset<Row> filled = withReturns.withColumn("sigma_est",
                when(col("sigma_est").isNull(), lit(0.30)).otherwise(col("sigma_est")));

        Dataset<Row> cleaned = filled.select(
            col("symbol"),
            col("timestamp"),
            col("date"),
            col("price"),
            col("price_lag"),
            col("log_return"),
            col("sigma_est")
        );

        System.out.println("Writing cleaned parquet to: " + outPath);
        cleaned.repartition(col("symbol"))
               .write()
               .mode("overwrite")
               .partitionBy("symbol")
               .parquet(outPath);

        System.out.println("Preprocessing complete. Parquet written to " + outPath);
        spark.stop();
    }
}

