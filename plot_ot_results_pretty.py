import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = "./results_multi"
CSV_PATH = os.path.join(RESULTS_DIR, "ot_adaptation_multi_results.csv")


def load_results(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found at {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows from {csv_path}")
    return df


def setup_matplotlib():
    plt.rcParams.update({
        "figure.dpi": 120,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 10,
    })


def plot_w2_vs_talpha(df: pd.DataFrame, out_dir: str):
    """
    W2 vs T_alpha_initA with log y-scale.
    Color = regime, marker = probe_type.
    """
    df = df.dropna(subset=["W2", "T_alpha_initA"])
    if df.empty:
        print("No valid rows for W2 vs T_alpha plot.")
        return

    regimes_order = ["tiny", "fewshot", "medium", "full"]
    probe_markers = {
        "linear": "o",
        "mlp": "s",
    }

    regime_colors = {
        "tiny": "#1b9e77",
        "fewshot": "#d95f02",
        "medium": "#7570b3",
        "full": "#e7298a",
    }

    fig, ax = plt.subplots(figsize=(7, 5))

    for regime in regimes_order:
        for probe_type, marker in probe_markers.items():
            sub = df[(df["regime"] == regime) & (df["probe_type"] == probe_type)]
            if sub.empty:
                continue
            xs = sub["W2"].to_numpy()
            ys = sub["T_alpha_initA"].to_numpy()

            label = f"{regime}, {probe_type}"
            color = regime_colors.get(regime, None)

            ax.scatter(xs, ys, label=label, marker=marker, alpha=0.7, edgecolor="none")

    ax.set_xlabel("Sliced W2 (feature space)")
    ax.set_ylabel("T_alpha_initA (steps to 95% target acc)")
    ax.set_title("W2 vs Adaptation Speed (init from A)")
    ax.set_yscale("log")

    # Slightly nicer legend (no duplicate labels)
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), fontsize=8, ncol=2, loc="upper left")

    fig.tight_layout()
    out_path = os.path.join(out_dir, "W2_vs_Talpha_initA_log_by_regime_probe.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_w2_vs_zero_shot(df: pd.DataFrame, out_dir: str):
    """
    W2 vs zero-shot accuracy.
    Color = regime, marker = probe_type.
    """
    df = df.dropna(subset=["W2", "zero_shot_acc"])
    if df.empty:
        print("No valid rows for W2 vs zero-shot plot.")
        return

    regimes_order = ["tiny", "fewshot", "medium", "full"]
    probe_markers = {
        "linear": "o",
        "mlp": "s",
    }

    regime_colors = {
        "tiny": "#1b9e77",
        "fewshot": "#d95f02",
        "medium": "#7570b3",
        "full": "#e7298a",
    }

    fig, ax = plt.subplots(figsize=(7, 5))

    for regime in regimes_order:
        for probe_type, marker in probe_markers.items():
            sub = df[(df["regime"] == regime) & (df["probe_type"] == probe_type)]
            if sub.empty:
                continue
            xs = sub["W2"].to_numpy()
            ys = sub["zero_shot_acc"].to_numpy()

            label = f"{regime}, {probe_type}"
            color = regime_colors.get(regime, None)

            ax.scatter(xs, ys, label=label, marker=marker, alpha=0.7, edgecolor="none")

    ax.set_xlabel("Sliced W2 (feature space)")
    ax.set_ylabel("Zero-shot accuracy on B-test")
    ax.set_title("W2 vs Zero-shot Accuracy")

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), fontsize=8, ncol=2, loc="upper right")

    fig.tight_layout()
    out_path = os.path.join(out_dir, "W2_vs_zero_shot_by_regime_probe.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_w2_geometry_heatmap(df: pd.DataFrame, out_dir: str):
    """
    3x3 heatmap of mean W2 between each domain pair (source, target).
    This ignores regime/probetype and just averages per (src, tgt).
    """
    required_cols = {"source_domain", "target_domain", "W2"}
    if not required_cols.issubset(set(df.columns)):
        print("Missing columns for heatmap; skipping.")
        return

    # average W2 per (src, tgt)
    grouped = df.groupby(["source_domain", "target_domain"])["W2"].mean().reset_index()

    # include same-domain pairs with W2=0 for a full square matrix
    domains = sorted(set(grouped["source_domain"]) | set(grouped["target_domain"]))
    for d in domains:
        grouped = pd.concat(
            [grouped, pd.DataFrame({"source_domain": [d], "target_domain": [d], "W2": [0.0]})],
            ignore_index=True,
        )

    pivot = grouped.pivot_table(
        index="source_domain",
        columns="target_domain",
        values="W2",
        aggfunc="mean",
    )

    # sort rows/cols in a consistent order, if you like:
    # order = ["cifar10", "stl10", "svhn"]
    # pivot = pivot.loc[order, order]

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(pivot.values, cmap="viridis")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticklabels(pivot.index)

    # Annotate cells with values
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color="white" if val > pivot.values.max() * 0.6 else "black",
                fontsize=8,
            )

    ax.set_title("Mean Sliced W2 Between Domains")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Sliced W2")

    fig.tight_layout()
    out_path = os.path.join(out_dir, "W2_geometry_heatmap.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    setup_matplotlib()
    df = load_results(CSV_PATH)

    if not os.path.isdir(RESULTS_DIR):
        os.makedirs(RESULTS_DIR, exist_ok=True)

    plot_w2_vs_talpha(df, RESULTS_DIR)
    plot_w2_vs_zero_shot(df, RESULTS_DIR)
    plot_w2_geometry_heatmap(df, RESULTS_DIR)


if __name__ == "__main__":
    main()
