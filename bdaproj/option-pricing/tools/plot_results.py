#!/usr/bin/env python3
"""
plot_results.py

Usage:
  python3 tools/plot_results.py ./finance/results/RELIANCE_predictions_csv

It expects that folder to contain the Spark CSV (part-000*.csv) OR accepts a single CSV path.
"""

import sys
import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def read_csv_path(path_or_dir):
    if os.path.isdir(path_or_dir):
        # find part-*.csv inside
        files = glob.glob(os.path.join(path_or_dir, "part-*.csv"))
        if not files:
            # fallback to any csv
            files = glob.glob(os.path.join(path_or_dir, "*.csv"))
        if not files:
            raise RuntimeError("No CSV found in " + path_or_dir)
        csv_file = files[0]
    else:
        csv_file = path_or_dir
    print("Reading:", csv_file)
    return pd.read_csv(csv_file)

def metrics(y_true, y_pred):
    e = y_pred - y_true
    mae = np.mean(np.abs(e))
    rmse = np.sqrt(np.mean(e**2))
    mape = np.mean(np.abs(e / np.where(np.abs(y_true) < 1e-9, 1.0, y_true))) * 100.0
    within1pct = np.mean(np.abs(e / np.where(np.abs(y_true) < 1e-9, 1.0, y_true)) <= 0.01) * 100.0
    within5pct = np.mean(np.abs(e / np.where(np.abs(y_true) < 1e-9, 1.0, y_true)) <= 0.05) * 100.0
    return dict(mae=mae, rmse=rmse, mape=mape, within1pct=within1pct, within5pct=within5pct)

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 tools/plot_results.py <csv-or-folder>")
        sys.exit(1)
    path = sys.argv[1]
    df = read_csv_path(path)

    # The Spark CSV contains header names: dateStr,S0,ST,realizedDiscounted,bsPrice,mcPrice,errBS,errMC
    # normalize column names
    cols = [c.strip() for c in df.columns]
    df.columns = cols
    # ensure numeric
    for c in ['S0','ST','realizedDiscounted','bsPrice','mcPrice']:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    df = df.sort_values(by='dateStr')
    df['date'] = pd.to_datetime(df['dateStr'])

    # Plot actual vs MC vs BS
    plt.figure(figsize=(12,6))
    plt.plot(df['date'], df['realizedDiscounted'], label='Realized discounted payoff', marker='o')
    plt.plot(df['date'], df['mcPrice'], label='Monte Carlo price', marker='x')
    plt.plot(df['date'], df['bsPrice'], label='Black-Scholes price', marker='.')
    plt.xlabel('date')
    plt.ylabel('price')
    plt.title('Predicted vs realized discounted payoff')
    plt.legend()
    plt.grid(True)
    outpng = os.path.join(os.path.dirname(path), 'predictions_plot.png')
    plt.tight_layout()
    plt.savefig(outpng, dpi=150)
    print("Plot saved to:", outpng)

    # Metrics
    y = df['realizedDiscounted'].values
    mc = df['mcPrice'].values
    bs = df['bsPrice'].values

    m_mc = metrics(y, mc)
    m_bs = metrics(y, bs)

    print("\n--- Summary metrics ---")
    print("MC:  MAE={mae:.6f}, RMSE={rmse:.6f}, MAPE={mape:.3f}%, within1%={within1pct:.2f}%, within5%={within5pct:.2f}%".format(**m_mc))
    print("BS:  MAE={mae:.6f}, RMSE={rmse:.6f}, MAPE={mape:.3f}%, within1%={within1pct:.2f}%, within5%={within5pct:.2f}%".format(**m_bs))

    # Save a small CSV with date,S0,ST,actual,mc,bs,err_mc,err_bs
    outcsv = os.path.join(os.path.dirname(path), 'predictions_summary.csv')
    df[['dateStr','S0','ST','realizedDiscounted','mcPrice','bsPrice']].to_csv(outcsv, index=False)
    print("Summary CSV saved to:", outcsv)

if __name__ == "__main__":
    main()

