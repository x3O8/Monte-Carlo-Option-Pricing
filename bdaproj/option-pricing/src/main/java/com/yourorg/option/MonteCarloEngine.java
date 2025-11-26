package com.yourorg.option;

import java.util.Random;

/**
 * MonteCarloEngine: simple, single-thread Monte Carlo for European call.
 * Returns {price, standardError}
 */
public class MonteCarloEngine {

    public static double[] runMonteCarlo(double S0, double K, double r, double sigma, double T, int N, Random rng) {
        if (N <= 0) throw new IllegalArgumentException("N must be > 0");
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

        double drift = (r - 0.5 * sigma * sigma) * T;
        double volSqrtT = sigma * Math.sqrt(T);
        double sum = 0.0;
        double sumSq = 0.0;
        for (int i = 0; i < N; i++) {
            double z = rng.nextGaussian();
            double ST = S0 * Math.exp(drift + volSqrtT * z);
            double payoff = Math.max(ST - K, 0.0);
            sum += payoff;
            sumSq += payoff * payoff;
        }
        double meanPayoff = sum / N;
        double varPayoff = (sumSq / N) - (meanPayoff * meanPayoff);
        if (!Double.isFinite(varPayoff) || varPayoff < 0) varPayoff = 0.0;
        double discounted = Math.exp(-r * T) * meanPayoff;
        double se = Math.exp(-r * T) * Math.sqrt(varPayoff / N);
        return new double[]{discounted, se};
    }
}

