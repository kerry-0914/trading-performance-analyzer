import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
from .risk import calculate_equity_curve, calculate_rolling_performance

def plot_overall_comparison(comparison):

    metrics = [
        "Win Rate",
        "Profit Factor",
        "Expectancy",
        "Payoff Ratio"
    ]

    names = comparison.columns[:2]

    fig, axes = plt.subplots(
        2, 2, figsize=(10, 8)
    )

    for ax, metric in zip(axes.flatten(), metrics):

        values = comparison.loc[metric,names]

        if metric == "Win Rate":
            values = values * 100
        bars = ax.bar(names, values, color=["#4C78A8", "#59A14F"])
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_title(metric)
        ax.set_ylabel(metric)

    fig.tight_layout()

    return fig

def plot_group_comparison(
    comparison,
    metric="Win Rate"
):

    names = comparison.columns.get_level_values(0).unique()[:2]

    labels = comparison.index
    x = np.arange(len(labels))
    width = 0.3

    values_a = comparison[(names[0], metric)]
    values_b = comparison[(names[1], metric)]

    if metric == "Win Rate":
        values_a = values_a * 100
        values_b = values_b * 100

    fig, ax = plt.subplots(figsize=(10, 5))

    bars_a = ax.bar(
        x-width/2, values_a, width=width, label=names[0],color="#4C78A8"
    )

    bars_b = ax.bar(
        x+width/2, values_b, width=width, label=names[1],color="#59A14F"
    )
    ax.bar_label(bars_a, fmt="%.2f", padding=3)
    ax.bar_label(bars_b, fmt="%.2f", padding=3)

    ax.set_title(
    f"{metric} by {comparison.index.name}"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_xlabel(comparison.index.name)
    ax.set_ylabel(metric)

    fig.tight_layout()

    return fig

def plot_group_heatmap(
    comparison,
    metric="Win Rate"
):
    names = comparison.columns.get_level_values(0).unique()[:2]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Shared color scale
    color_options = {}

    if metric == "Win Rate":
        color_options = {
            "vmin": 0,
            "vmax": 100,
            "center": 50
        }

    else:
        values = comparison.loc[:, [(name, metric) for name in names]]
        values = values.to_numpy()
        finite_values = values[np.isfinite(values)]

        if finite_values.size > 0:
            color_options = {
                "vmin": finite_values.min(),
                "vmax": finite_values.max()
            }

        if metric == "Expectancy":
            color_options["center"] = 0

        elif metric in ["Profit Factor", "Payoff Ratio"]:
            color_options["center"] = 1

    # Plot each dataset
    for ax, name in zip(axes, names):

        matrix = comparison[(name, metric)].unstack()
        counts = comparison[(name, "Total Trades")].unstack()

        matrix = matrix.replace([np.inf, -np.inf], np.nan)

        if metric == "Win Rate":
            matrix = matrix * 100

        # Create annotations for each dataset
        annotations = np.full(matrix.shape, "", dtype=object)

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):

                value = matrix.iloc[i, j]
                count = counts.iloc[i, j]

                if pd.notna(value) and pd.notna(count):
                    annotations[i, j] = f"{value:.2f}\nn={count:.0f}"

        # Draw heatmap
        sns.heatmap(
            matrix,
            annot=annotations,
            fmt="",
            cmap="RdYlGn",
            **color_options,
            ax=ax
        )

        ax.set_title(f"{name} - {metric}")

    fig.tight_layout()

    return fig

def plot_equity_comparison(
    df_a,
    df_b,
    name_a="Dataset A",
    name_b="Dataset B"
):

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 8),
        sharex=True
    )

    equity_a = calculate_equity_curve(df_a)
    equity_b = calculate_equity_curve(df_b)

    colors = ["#4C78A8", "#59A14F"]

    for equity, name, color in zip(
        [equity_a, equity_b],
        [name_a, name_b],
        colors
    ):

        returns = np.concatenate([
            [0],
            equity["Cumulative Return"].to_numpy()
        ])

        drawdown = np.concatenate([
            [0],
            equity["Drawdown"].to_numpy()
        ])

        max_drawdown = -drawdown.min()

        # Cumulative return
        axes[0].plot(
            returns,
            label=name,
            color=color
        )

        # Drawdown
        axes[1].plot(
            drawdown,
            label=f"{name} (MDD: {max_drawdown:.2f})",
            color=color
        )

    axes[0].set_title("Cumulative Return Comparison")
    axes[0].set_ylabel("Cumulative Return")

    axes[1].set_title("Drawdown Comparison")
    axes[1].set_xlabel("Trade Number")
    axes[1].set_ylabel("Drawdown")

    for ax in axes:
        ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
        ax.legend()
        ax.grid(alpha=0.2)

    fig.tight_layout()

    return fig

def plot_rolling_comparison(
    df_a,
    df_b,
    name_a="Dataset A",
    name_b="Dataset B",
    window=20
):

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 8),
        sharex=True
    )

    colors = ["#4C78A8", "#59A14F"]

    for df, name, color in zip(
        [df_a, df_b],
        [name_a, name_b],
        colors
    ):

        rolling = calculate_rolling_performance(
            df, window=window
        )

        x = np.arange(1, len(rolling) + 1)

        # Rolling Win Rate
        axes[0].plot(
            x,
            rolling["Rolling Win Rate"] * 100,
            label=name,
            color=color
        )

        # Rolling Expectancy
        axes[1].plot(
            x,
            rolling["Rolling Expectancy"],
            label=name,
            color=color
        )

    axes[0].set_title(f"Rolling Win Rate ({window} Trades)")
    axes[0].set_ylabel("Win Rate (%)")
    axes[0].set_ylim(0, 100)

    axes[0].axhline(
        50, color="gray", linestyle="--", alpha=0.5
    )

    axes[1].set_title(f"Rolling Expectancy ({window} Trades)")
    axes[1].set_ylabel("Expectancy")
    axes[1].set_xlabel("Trade Number")

    axes[1].axhline(
        0, color="gray", linestyle="--", alpha=0.5
    )

    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)

    fig.tight_layout()

    return fig
