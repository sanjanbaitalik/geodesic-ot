import os
import numpy as np
import pandas as pd

RESULTS_CSV = "./results_multi/ot_adaptation_multi_results.csv"

def spearmanr(x, y):
    # simple Spearman via rank + Pearson
    xr = pd.Series(x).rank(method="average").to_numpy()
    yr = pd.Series(y).rank(method="average").to_numpy()
    if len(xr) < 2:
        return np.nan
    return float(np.corrcoef(xr, yr)[0, 1])

def main():
    if not os.path.exists(RESULTS_CSV):
        raise FileNotFoundError(RESULTS_CSV)
    df = pd.read_csv(RESULTS_CSV)

    # Filter out rows where T_alpha_initA is NaN
    df_valid = df.dropna(subset=["T_alpha_initA", "T_alpha_scratch"])

    print("Total rows:", len(df))
    print("Rows with valid T_alpha:", len(df_valid))

    for metric in ["W2", "mean_dist", "cov_dist", "mmd_rbf"]:
        xs = df_valid[metric].to_numpy()
        ys_T = df_valid["T_alpha_initA"].to_numpy()
        ys_Z = df_valid["zero_shot_acc"].to_numpy()
        ys_speedup = df_valid["speedup_scratch_over_initA"].to_numpy()

        pearson_T = np.corrcoef(xs, ys_T)[0, 1]
        pearson_Z = np.corrcoef(xs, ys_Z)[0, 1]
        pearson_S = np.corrcoef(xs, ys_speedup)[0, 1]

        spear_T = spearmanr(xs, ys_T)
        spear_Z = spearmanr(xs, ys_Z)
        spear_S = spearmanr(xs, ys_speedup)

        print(f"\n==== Metric: {metric} ====")
        print(f"Pearson(W, T_alpha_initA)   = {pearson_T:.3f}")
        print(f"Spearman(W, T_alpha_initA)  = {spear_T:.3f}")
        print(f"Pearson(W, zero_shot_acc)   = {pearson_Z:.3f}")
        print(f"Spearman(W, zero_shot_acc)  = {spear_Z:.3f}")
        print(f"Pearson(W, speedup)         = {pearson_S:.3f}")
        print(f"Spearman(W, speedup)        = {spear_S:.3f}")

    # You can also break this down by probe_type or regime if you want
    print("\nBy probe_type:")
    for pt in df_valid["probe_type"].unique():
        sub = df_valid[df_valid["probe_type"] == pt]
        xs = sub["W2"].to_numpy()
        ys_T = sub["T_alpha_initA"].to_numpy()
        print(f"  {pt}: Spearman(W2, T_alpha_initA) = {spearmanr(xs, ys_T):.3f}")


if __name__ == "__main__":
    main()
