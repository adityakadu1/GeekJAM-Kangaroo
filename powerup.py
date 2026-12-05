import math
import pandas as pd
import matplotlib.pyplot as plt


def graphical_analysis(df: pd.DataFrame, save_path: str = "graphical_report.png"):
    """
    Takes a pandas DataFrame `df`, automatically classifies columns,
    handles missing/dirty values safely, and generates a multi-panel
    graphical analysis report (saved to `save_path` and returned as a Figure).
    """
    missing_tokens = {"", "na", "n/a", "null", "nan", "none", "-"}
    bool_tokens = {"true", "false", "yes", "no"}

    numeric_cols = {}
    categorical_cols = {}
    missing_pcts = {}
    total_rows = len(df)

    for col in df.columns:
        vals = df[col].astype(str).str.strip()
        is_miss = vals.str.lower().isin(missing_tokens)
        non_miss = vals[~is_miss]
        missing_pcts[col] = (is_miss.sum() / total_rows * 100) if total_rows else 0.0

        if len(non_miss) == 0:
            continue

        # 1. Boolean columns
        if non_miss.str.lower().isin(bool_tokens).all():
            categorical_cols[col] = non_miss.str.capitalize()
            continue

        # 2. Numeric columns (>= 90% valid floats)
        nums = pd.to_numeric(non_miss, errors="coerce")
        if nums.notna().mean() >= 0.90:
            clean_nums = nums.dropna()
            if len(clean_nums) > 0:
                numeric_cols[col] = clean_nums
                missing_pcts[col] = ((total_rows - len(clean_nums)) / total_rows * 100) if total_rows else 0.0
        # 3. Categorical columns (skip high-cardinality IDs like emp_id)
        elif not (len(non_miss) > 20 and non_miss.nunique() / len(non_miss) > 0.90):
            categorical_cols[col] = non_miss

    # Build subplot list dynamically
    tasks = []
    if any(p > 0 for p in missing_pcts.values()):
        tasks.append(("missing", "Missing Data (%) by Column"))
    for col in numeric_cols:
        tasks.append(("numeric", col))
    for col in categorical_cols:
        tasks.append(("categorical", col))
    if len(numeric_cols) >= 2:
        tasks.append(("corr", "Numeric Correlation Matrix"))

    if not tasks:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No plottable columns found", ha="center", va="center")
        ax.axis("off")
        return fig

    n_plots = len(tasks)
    ncols = 2
    nrows = math.ceil(n_plots / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4.2 * nrows))
    axes = axes.flatten() if n_plots > 1 else [axes]

    for idx, (kind, name) in enumerate(tasks):
        ax = axes[idx]

        if kind == "missing":
            s = pd.Series(missing_pcts)
            s = s[s > 0].sort_values(ascending=True)
            ax.barh(s.index, s.values, color="#e07a5f")
            ax.set_xlim(0, 105)
            ax.set_xlabel("Missing %")
            ax.set_title("Missing / Dirty Values (%)")
            for i, v in enumerate(s.values):
                ax.text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=9)

        elif kind == "numeric":
            series = numeric_cols[name]
            ax.hist(series, bins=min(15, max(5, series.nunique())), color="#3d5a80", edgecolor="white", alpha=0.9)
            ax.axvline(series.mean(), color="#ee6c4d", linestyle="--", linewidth=1.5, label=f"Mean: {series.mean():.1f}")
            ax.axvline(series.median(), color="#2a9d8f", linestyle="-", linewidth=1.5, label=f"Median: {series.median():.1f}")
            ax.set_title(f"Distribution: {name}")
            ax.set_xlabel(name)
            ax.set_ylabel("Count")
            ax.legend(fontsize=8)

        elif kind == "categorical":
            counts = categorical_cols[name].value_counts().head(8)[::-1]
            ax.barh(counts.index, counts.values, color="#2a9d8f")
            ax.set_title(f"Top Categories: {name}")
            ax.set_xlabel("Count")
            for i, v in enumerate(counts.values):
                ax.text(v + 0.3, i, str(v), va="center", fontsize=9)

        elif kind == "corr":
            num_df = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") for c in numeric_cols})
            corr = num_df.corr()
            im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
            ax.set_xticks(range(len(corr.columns)))
            ax.set_yticks(range(len(corr.columns)))
            ax.set_xticklabels(corr.columns, rotation=30, ha="right", fontsize=8)
            ax.set_yticklabels(corr.columns, fontsize=8)
            ax.set_title("Pearson Correlation Heatmap")
            for r_i in range(len(corr)):
                for c_i in range(len(corr)):
                    ax.text(c_i, r_i, f"{corr.values[r_i, c_i]:.2f}", ha="center", va="center", fontsize=8, color="black")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Hide unused subplot panels
    for j in range(n_plots, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"Automated Graphical Data Profile ({len(df)} rows × {len(df.columns)} cols)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
