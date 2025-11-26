package com.yourorg.option;

import org.apache.spark.ml.Pipeline;
import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.PipelineStage;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.ml.regression.RandomForestRegressor;
import org.apache.spark.ml.regression.RandomForestRegressionModel;
import org.apache.spark.ml.linalg.DenseVector;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;

public class VolatilityMLlib {

    /**
     * Train the RandomForestRegressor to predict daily volatility.
     * 
     * Required columns in trainDF:
     *   - log_return
     *   - rolling_stddev       (used as label)
     *   - rolling_mean
     *   - rolling_var
     *
     * Output: trained RandomForestRegressionModel
     */
    public static RandomForestRegressionModel trainVolModel(Dataset<Row> trainDF) {

        // 1. Assemble ML features into a single vector called "features"
        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(new String[]{
                        "log_return",
                        "rolling_stddev",
                        "rolling_mean",
                        "rolling_var"
                })
                .setOutputCol("features");

        // 2. Configure RandomForestRegressor
        RandomForestRegressor rf = new RandomForestRegressor()
                .setLabelCol("rolling_stddev")     // realized volatility as label
                .setFeaturesCol("features")
                .setNumTrees(50)
                .setMaxDepth(6)
                .setSeed(42);

        // 3. Build MLlib pipeline: VectorAssembler → RandomForest
        Pipeline pipeline = new Pipeline()
                .setStages(new PipelineStage[]{assembler, rf});

        // 4. Train the model
        PipelineModel pipelineModel = pipeline.fit(trainDF);

        // Extract the RF model (2nd stage of pipeline)
        RandomForestRegressionModel model =
                (RandomForestRegressionModel) pipelineModel.stages()[1];

        return model;
    }


    /**
     * Predict next-day daily volatility using the RandomForest model.
     *
     * @param rfModel the trained RandomForestRegressionModel
     * @param logR      today's log return
     * @param rollStd   rolling stddev
     * @param rollMean  rolling mean
     * @param rollVar   rolling variance
     * 
     * @return predicted daily volatility (sigma_daily_hat)
     */
    public static double predictVol(RandomForestRegressionModel rfModel,
                                    double logR,
                                    double rollStd,
                                    double rollMean,
                                    double rollVar) {

        DenseVector v = new DenseVector(new double[]{
                logR,
                rollStd,
                rollMean,
                rollVar
        });

        return rfModel.predict(v);
    }
}