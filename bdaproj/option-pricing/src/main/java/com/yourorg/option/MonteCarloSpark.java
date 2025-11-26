package com.yourorg.option;

import org.apache.spark.api.java.JavaRDD;
import org.apache.spark.api.java.JavaSparkContext;
import org.apache.spark.sql.*;
import org.apache.spark.sql.functions;
import org.apache.spark.ml.regression.RandomForestRegressionModel;

import java.io.IOException;
import java.util.*;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * MonteCarloSpark (driver)
 *
 * - Reads cleaned parquet
 * - Builds simple rolling features
 * - Option pricing: baseline single-thread (MonteCarloEngine) and Spark-parallel Monte Carlo
 * - Produces HTML with:
 *    - Stock price plot (actual vs simple predictor)
 *    - Option pricing plot (MC vs Black-Scholes) with MC SE band
 *    - Speedup plot (per-row baseline / parallel)
 *    - Validation metrics (MAE, RMSE) for option pricing and for stock prediction
 */
public class MonteCarloSpark {

    private static final int DEFAULT_N_SAMPLES = 200_000;
    private static final double RISK_FREE_RATE = 0.01;
    private static final int T_DAYS = 30;

    public static void main(String[] args) throws IOException {
        if (args.length < 2) {
            System.err.println("Usage: MonteCarloSpark <clean-parquet-path> <SYMBOL> [n_samples] [num_partitions]");
            System.exit(1);
        }
        String parquetPath = args[0];
        String symbol = args[1];
        int N_SAMPLES = args.length >= 3 ? Integer.parseInt(args[2]) : DEFAULT_N_SAMPLES;
        Integer userPartitions = args.length >= 4 ? Integer.parseInt(args[3]) : null;

        SparkSession spark = SparkSession.builder()
                .appName("MonteCarloSpark")
                .getOrCreate();

        JavaSparkContext jsc = new JavaSparkContext(spark.sparkContext());

        System.out.println("Reading parquet: " + parquetPath);
        Dataset<Row> df;
        try {
            df = spark.read().option("mergeSchema", "true").parquet(parquetPath);
        } catch (Exception ex) {
            System.err.println("Failed to read parquet: " + ex.getMessage());
            throw ex;
        }

        // basic column sanity
        List<String> cols = Arrays.asList(df.columns());
        if (!cols.contains("symbol") || !cols.contains("timestamp") || !cols.contains("price")) {
            System.err.println("Expected columns: symbol, timestamp, price. Found: " + Arrays.toString(df.columns()));
            spark.stop();
            System.exit(2);
            return;
        }

        Dataset<Row> symdf = df.filter(functions.col("symbol").equalTo(symbol))
                .orderBy("timestamp");

        long rowsCount = symdf.count();
        if (rowsCount == 0) {
            System.err.println("No rows for symbol " + symbol);
            spark.stop();
            System.exit(3);
        }
        System.out.println("Rows for symbol " + symbol + ": " + rowsCount);

        // compute log-return and rolling stats (window 20)
        Dataset<Row> features = symdf
                .withColumn("log_return",
                        functions.expr("log(price / lag(price,1) over (order by timestamp))"))
                .withColumn("rolling_stddev",
                        functions.expr("stddev_samp(log_return) over (order by timestamp rows between 20 preceding and current row)"))
                .withColumn("rolling_mean",
                        functions.expr("avg(log_return) over (order by timestamp rows between 20 preceding and current row)"))
                .withColumn("rolling_var",
                        functions.expr("variance(log_return) over (order by timestamp rows between 20 preceding and current row)"))
                .withColumn("realized_vol", functions.col("rolling_stddev"));

        // safe drop of nulls for ML training (if any)
        Dataset<Row> mlTrain = features.na().drop(new String[]{"log_return", "rolling_stddev", "rolling_mean", "rolling_var", "realized_vol"});

        RandomForestRegressionModel volModel = null;
        if (mlTrain.count() >= 50) {
            try {
                System.out.println("Training volatility RandomForest (VolatilityMLlib)...");
                volModel = VolatilityMLlib.trainVolModel(mlTrain);
            } catch (Throwable ex) {
                System.err.println("Failed to train vol model: " + ex.getMessage());
                volModel = null;
            }
        } else {
            System.out.println("Skipping ML volatility training (rows < 50)");
        }

        // collect rows to driver for sequential per-row pricing (this is by design)
        List<Row> rows = features.select("timestamp", "price", "log_return", "rolling_stddev", "rolling_mean", "rolling_var")
                .collectAsList();

        List<Long> times = new ArrayList<>(rows.size());
        List<Double> prices = new ArrayList<>(rows.size());
        List<Double> logR = new ArrayList<>(rows.size());
        List<Double> rollStd = new ArrayList<>(rows.size());
        List<Double> rollMean = new ArrayList<>(rows.size());
        List<Double> rollVar = new ArrayList<>(rows.size());

        for (Row r : rows) {
            Object t = r.get(0);
            long ts = (t instanceof Long) ? (Long) t : ((Number) t).longValue();
            times.add(ts);

            Object p = r.get(1);
            double pval = (p instanceof Double) ? (Double) p : ((Number) p).doubleValue();
            prices.add(pval);

            logR.add(r.isNullAt(2) ? Double.NaN : ((Number) r.get(2)).doubleValue());
            rollStd.add(r.isNullAt(3) ? Double.NaN : ((Number) r.get(3)).doubleValue());
            rollMean.add(r.isNullAt(4) ? Double.NaN : ((Number) r.get(4)).doubleValue());
            rollVar.add(r.isNullAt(5) ? Double.NaN : ((Number) r.get(5)).doubleValue());
        }

        int defaultParallelism = Math.max(1, jsc.defaultParallelism());
        int numPartitions = userPartitions != null ? userPartitions : defaultParallelism;
        System.out.printf("N_samples=%d partitions=%d%n", N_SAMPLES, numPartitions);

        // outputs
        List<Double> stockPred = new ArrayList<>(prices.size());          // simple one-step predictor
        List<Double> mcPrices = new ArrayList<>(prices.size());
        List<Double> mcSEs = new ArrayList<>(prices.size());
        List<Double> bsPrices = new ArrayList<>(prices.size());
        List<Double> baselineSecondsPerRow = new ArrayList<>(prices.size());
        List<Double> parallelSecondsPerRow = new ArrayList<>(prices.size());
        List<Double> perRowSpeedup = new ArrayList<>(prices.size());

        long baseSeed = 42L;
        double totalBaselineSec = 0.0;
        double totalParallelSec = 0.0;

        for (int i = 0; i < prices.size(); i++) {
            double S0 = prices.get(i);
            double K = S0;
            double T = T_DAYS / 365.0;

            // simple stock predictor: next-step via exp(rolling_mean)
            double predictedStock = Double.NaN;
            if (!Double.isNaN(rollMean.get(i))) {
                predictedStock = S0 * Math.exp(rollMean.get(i)); // one-step forecast
            }
            stockPred.add(predictedStock);

            // choose sigma (ML model predicted daily vol -> annualize), fallback to history
            double sigmaAnnual;
            if (volModel != null && !Double.isNaN(rollStd.get(i))) {
                try {
                    double dailyPred = VolatilityMLlib.predictVol(volModel, logR.get(i), rollStd.get(i), rollMean.get(i), rollVar.get(i));
                    sigmaAnnual = Math.abs(dailyPred) * Math.sqrt(252.0);
                    if (!Double.isFinite(sigmaAnnual) || sigmaAnnual <= 0) sigmaAnnual = fallbackVolatility(i, logR);
                } catch (Throwable ex) {
                    sigmaAnnual = fallbackVolatility(i, logR);
                }
            } else {
                sigmaAnnual = fallbackVolatility(i, logR);
            }

            // baseline single-thread Monte Carlo
            long t0 = System.nanoTime();
            double[] baseline = MonteCarloEngine.runMonteCarlo(S0, K, RISK_FREE_RATE, sigmaAnnual, T, N_SAMPLES, new Random(baseSeed));
            double baselineSec = (System.nanoTime() - t0) / 1e9;
            baselineSecondsPerRow.add(baselineSec);
            totalBaselineSec += baselineSec;

            // parallel Monte Carlo (RDD partitions)
            long t1 = System.nanoTime();
            double[] parallel = monteCarloParallel(jsc, S0, K, RISK_FREE_RATE, sigmaAnnual, T, N_SAMPLES, numPartitions, baseSeed + i);
            double parallelSec = (System.nanoTime() - t1) / 1e9;
            parallelSecondsPerRow.add(parallelSec);
            totalParallelSec += parallelSec;

            double mcPrice = parallel[0];
            double mcSe = parallel[1];

            double bs = BlackScholes.blackScholesPrice(S0, K, RISK_FREE_RATE, sigmaAnnual, T, true);

            mcPrices.add(mcPrice);
            mcSEs.add(mcSe);
            bsPrices.add(bs);

            double speed = parallelSec > 0 ? (baselineSec / parallelSec) : Double.NaN;
            perRowSpeedup.add(speed);
            if (i % 200 == 0) {
                System.out.printf("i=%d S0=%.2f sigma=%.4f baseline=%.6f (%.3fs) parallel=%.6f (%.3fs) BS=%.6f%n",
                        i, S0, sigmaAnnual, baseline[0], baselineSec, parallel[0], parallelSec, bs);
            }
        }

        double globalSpeedup = totalParallelSec > 0.0 ? (totalBaselineSec / totalParallelSec) : Double.NaN;

        // compute validation metrics
        double optionMAE = meanAbsError(mcPrices, bsPrices);
        double optionRMSE = rmse(mcPrices, bsPrices);
        double stockMAE = meanAbsErrorForPrediction(prices, stockPred);
        double stockRMSE = rmseForPrediction(prices, stockPred);

        Map<String, Object> summary = new LinkedHashMap<>();
        summary.put("symbol", symbol);
        summary.put("rows", prices.size());
        summary.put("N_samples", N_SAMPLES);
        summary.put("partitions", numPartitions);
        summary.put("baseline_seconds_total", totalBaselineSec);
        summary.put("parallel_seconds_total", totalParallelSec);
        summary.put("global_speedup", globalSpeedup);
        summary.put("option_MAE", optionMAE);
        summary.put("option_RMSE", optionRMSE);
        summary.put("stock_pred_MAE", stockMAE);
        summary.put("stock_pred_RMSE", stockRMSE);

        // write results HTML with multiple charts
        String outHtml = "./results/" + symbol + "_results.html";
        ResultsWriter.writeStandaloneHtml(
                outHtml,
                symbol,
                times,
                prices,
                stockPred,
                mcPrices,
                mcSEs,
                bsPrices,
                baselineSecondsPerRow,
                parallelSecondsPerRow,
                perRowSpeedup,
                summary
        );

        System.out.println("Wrote results HTML -> " + outHtml);

        jsc.close();
        spark.stop();
    }

    private static double[] monteCarloParallel(JavaSparkContext jsc,
                                               final double S0,
                                               final double K,
                                               final double r,
                                               final double sigma,
                                               final double T,
                                               final int N,
                                               final int partitions,
                                               final long seedBase) {
        if (T <= 0) {
            double intrinsic = Math.max(S0 - K, 0.0);
            return new double[]{intrinsic, 0.0};
        }
        if (sigma <= 0) {
            double forward = S0 * Math.exp(r * T);
            double payoff = Math.max(forward - K, 0.0);
            double price = Math.exp(-r * T) * payoff;
            return new double[]{price, 0.0};
        }

        final int parts = Math.max(1, partitions);
        final int baseSamplesPerPart = N / parts;
        final int remainder = N % parts;

        List<Integer> partIndices = IntStream.range(0, parts).boxed().collect(Collectors.toList());
        JavaRDD<Integer> partsRdd = jsc.parallelize(partIndices, parts);

        JavaRDD<double[]> partials = partsRdd.map(partIdx -> {
            int myN = baseSamplesPerPart + (partIdx < remainder ? 1 : 0);
            Random rng = new Random(seedBase + partIdx * 13L);
            double drift = (r - 0.5 * sigma * sigma) * T;
            double volSqrtT = sigma * Math.sqrt(T);
            double sum = 0.0;
            double sumSq = 0.0;
            for (int m = 0; m < myN; m++) {
                double z = rng.nextGaussian();
                double ST = S0 * Math.exp(drift + volSqrtT * z);
                double payoff = Math.max(ST - K, 0.0);
                sum += payoff;
                sumSq += payoff * payoff;
            }
            return new double[]{sum, sumSq, (double) myN};
        });

        double[] agg = partials.reduce((a, b) -> new double[]{a[0] + b[0], a[1] + b[1], a[2] + b[2]});
        double totalN = agg[2];
        double meanPayoff = agg[0] / totalN;
        double varPayoff = (agg[1] / totalN) - (meanPayoff * meanPayoff);
        if (!Double.isFinite(varPayoff) || varPayoff < 0) varPayoff = 0.0;
        double discounted = Math.exp(-r * T) * meanPayoff;
        double se = Math.exp(-r * T) * Math.sqrt(varPayoff / totalN);
        return new double[]{discounted, se};
    }

    private static double fallbackVolatility(int idx, List<Double> logReturns) {
        int lookback = 252;
        int end = idx - 1;
        if (end <= 0) return 0.25;
        int start = Math.max(0, end - lookback + 1);
        List<Double> window = new ArrayList<>();
        for (int j = start; j <= end; j++) {
            double lr = logReturns.get(j);
            if (Double.isFinite(lr)) window.add(lr);
        }
        if (window.size() < 2) return 0.25;
        double mean = window.stream().mapToDouble(Double::doubleValue).average().orElse(0.0);
        double variance = 0.0;
        for (double v : window) {
            double d = v - mean;
            variance += d * d;
        }
        variance /= (window.size() - 1);
        double dailyVol = Math.sqrt(Math.max(variance, 0.0));
        return dailyVol * Math.sqrt(252.0);
    }

    // simple validation helpers:
    private static double meanAbsError(List<Double> a, List<Double> b) {
        if (a == null || b == null || a.size() != b.size() || a.size() == 0) return Double.NaN;
        double sum = 0;
        int n = a.size();
        for (int i = 0; i < n; i++) {
            double av = a.get(i) == null ? Double.NaN : a.get(i);
            double bv = b.get(i) == null ? Double.NaN : b.get(i);
            if (!Double.isFinite(av) || !Double.isFinite(bv)) continue;
            sum += Math.abs(av - bv);
        }
        return sum / n;
    }

    private static double rmse(List<Double> a, List<Double> b) {
        if (a == null || b == null || a.size() != b.size() || a.size() == 0) return Double.NaN;
        double sum = 0;
        int n = a.size();
        for (int i = 0; i < n; i++) {
            double av = a.get(i) == null ? Double.NaN : a.get(i);
            double bv = b.get(i) == null ? Double.NaN : b.get(i);
            if (!Double.isFinite(av) || !Double.isFinite(bv)) continue;
            double d = av - bv;
            sum += d * d;
        }
        return Math.sqrt(sum / n);
    }

    private static double meanAbsErrorForPrediction(List<Double> actual, List<Double> pred) {
        if (actual == null || pred == null || actual.size() != pred.size() || actual.size() == 0) return Double.NaN;
        double sum = 0;
        int n = actual.size();
        int count = 0;
        for (int i = 0; i < n; i++) {
            Double a = actual.get(i);
            Double p = pred.get(i);
            if (a == null || p == null || Double.isNaN(p)) continue;
            sum += Math.abs(a - p);
            count++;
        }
        return count == 0 ? Double.NaN : (sum / count);
    }

    private static double rmseForPrediction(List<Double> actual, List<Double> pred) {
        if (actual == null || pred == null || actual.size() != pred.size() || actual.size() == 0) return Double.NaN;
        double sum = 0;
        int n = actual.size();
        int count = 0;
        for (int i = 0; i < n; i++) {
            Double a = actual.get(i);
            Double p = pred.get(i);
            if (a == null || p == null || Double.isNaN(p)) continue;
            double d = a - p;
            sum += d * d;
            count++;
        }
        return count == 0 ? Double.NaN : Math.sqrt(sum / count);
    }
}
