package com.yourorg.option;

/**
 * Black-Scholes formula for European options.
 */
public class BlackScholes {

    private static double normCdf(double x) {
        return 0.5 * (1.0 + erf(x / Math.sqrt(2.0)));
    }

    // Abramowitz & Stegun style erf approximation
    private static double erf(double z) {
        double t = 1.0 / (1.0 + 0.5 * Math.abs(z));
        double ans = 1 - t * Math.exp(-z*z - 1.26551223 +
                t*(1.00002368 +
                        t*(0.37409196 +
                                t*(0.09678418 +
                                        t*(-0.18628806 +
                                                t*(0.27886807 +
                                                        t*(-1.13520398 +
                                                                t*(1.48851587 +
                                                                        t*(-0.82215223 +
                                                                                t*0.17087277)))))))));
        return z >= 0 ? ans : -ans;
    }

    public static double blackScholesPrice(Double S0, Double K, double r, Double sigma, double t, boolean isCall) {
        if (S0 == null || K == null || sigma == null) return Double.NaN;
        if (S0 <= 0 || K <= 0 || sigma <= 0 || t < 0) return Double.NaN;
        if (t == 0) {
            return Math.max((isCall ? (S0 - K) : (K - S0)), 0.0);
        }
        double sqrtT = Math.sqrt(t);
        double d1 = (Math.log(S0 / K) + (r + 0.5 * sigma * sigma) * t) / (sigma * sqrtT);
        double d2 = d1 - sigma * sqrtT;
        if (isCall) {
            return S0 * normCdf(d1) - K * Math.exp(-r * t) * normCdf(d2);
        } else {
            double call = S0 * normCdf(d1) - K * Math.exp(-r * t) * normCdf(d2);
            return call + K * Math.exp(-r*t) - S0;
        }
    }
}
