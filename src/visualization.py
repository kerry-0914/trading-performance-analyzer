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

def plot_confidence_interval(summary, metric="Win Rate",title="Confidence Intervals"):

    summary = summary.copy()

    value = summary[metric] 
    lower = summary[f"{metric} CI Lower"] 
    upper = summary[f"{metric} CI Upper"] 
    if metric == "Win Rate":
        value = value*100
        lower = lower *100
        upper = upper*100
    errors = np.array([
        value - lower,
        upper - value
    ]).clip(min=0)

    y = np.arange(len(summary))

    labels = [
        f"{name} (n={count:.0f})"
        for name, count in zip(
            summary.index,
            summary["Total Trades"]
        )
    ]

    fig, ax = plt.subplots(
        figsize=(10, max(4, len(summary) * 0.5))
    )

    ax.errorbar(
        value,
        y,
        xerr=errors,
        fmt="o",
        color="#4C78A8",
        capsize=4,
        markersize=6
    )

    reference = 50 if metric == "Win Rate" else 0
    ax.axvline(
        reference,
        color="gray",
        linestyle="--",
        alpha=0.6
    )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    if metric == "Win Rate":
        ax.set_xlim(0, 100)
        ax.set_xlabel("Win Rate (%)")
    else:
        ax.set_xlabel(metric)


    ax.set_title(title)

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    return fig

def plot_confidence_interval_comparison(
    summary_a,
    summary_b,
    name_a="Backtest",
    name_b="Live",
    metric="Win Rate",
    title="Win Rate CI Comparison"
):

    labels = summary_a.index.union(summary_b.index)

    summary_a = summary_a.reindex(labels)
    summary_b = summary_b.reindex(labels)

    y = np.arange(len(labels))
    offset = 0.15

    fig, ax = plt.subplots(
        figsize=(12, max(4, len(labels) * 0.6))
    )

    colors = ["#4C78A8", "#59A14F"]

    for summary, name, color, shift in zip(
        [summary_a, summary_b],
        [name_a, name_b],
        colors,
        [-offset, offset]
    ):
        value = summary[metric] 
        lower = summary[f"{metric} CI Lower"] 
        upper = summary[f"{metric} CI Upper"] 
        if metric == "Win Rate":
            value = value*100
            lower = lower *100
            upper = upper*100
        errors = np.array([
            value - lower,
            upper - value
        ]).clip(min=0)

        ax.errorbar(
            value,
            y + shift,
            xerr=errors,
            fmt="o",
            color=color,
            capsize=4,
            markersize=5,
            label=name
        )
    reference = 50 if metric == "Win Rate" else 0
    ax.axvline(
        reference,
        color="gray",
        linestyle="--",
        alpha=0.6
    )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    if metric == "Win Rate":
        ax.set_xlim(0, 100)
        ax.set_xlabel("Win Rate (%)")
    else:
        ax.set_xlabel(metric)
    ax.set_title(title)

    ax.legend()
    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    return fig

def plot_block_sensitivity(
    summary,
    metric="Expectancy"
):
    summary = summary[summary["Metric"] == metric]
    names = summary["Dataset"].unique()
    fig,axes = plt.subplots(
        2,2,
        figsize=(12,8),
        sharex=True
    )
    for ax, name in zip(axes.flatten(), names):
        group = summary[summary["Dataset"] == name].sort_values("Block Size")
        values = group["Value"]
        lower = group["CI Lower"]
        upper = group["CI Upper"]
        if metric == "Win Rate":
            values = values*100
            lower = lower*100
            upper = upper*100
        y = np.arange(len(group))
        ax.hlines(
            y=y,
            xmin=lower,
            xmax=upper,
            color="#4C78A8"
        )
        ax.scatter(
            values,
            y,
            color="#4C78A8"
        )
        reference = 50 if metric == "Win Rate" else 0
        ax.axvline(
            reference,
            color="gray",
            linestyle="--",
            alpha=0.6
        )
        ax.set_yticks(y)
        ax.set_yticklabels(group["Block Size"])
        ax.set_ylabel("Block Size")
        ax.invert_yaxis()

        if metric == "Win Rate":
            ax.set_xlim(0, 100)
            ax.set_xlabel("Win Rate (%)")
        else:
            ax.set_xlabel(metric)
        ax.set_title(name.replace("_", " ").title())

        ax.grid(axis="x", alpha=0.2)

    fig.suptitle(f"{metric} - Block Size Sensitivity")
    fig.tight_layout()

    return fig

def plot_ci_width_sensitivity(summary):

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 8),
        sharex=True
    )

    for ax, metric in zip(axes, ["Win Rate", "Expectancy"]):

        metric_summary = summary[summary["Metric"] == metric]

        for name in metric_summary["Dataset"].unique():

            group = metric_summary[
                metric_summary["Dataset"] == name
            ].sort_values("Block Size")

            x = group["Block Size"]
            values = group["CI Width"]

            if metric == "Win Rate":
                values = values * 100

            ax.plot(
                x,
                values,
                marker="o",
                label=name.replace("_", " ").title()
            )

        ax.set_xticks([1, 3, 5, 10])
        ax.set_title(f"{metric} CI Width")

        ylabel = (
            "CI Width (Percentage Points)"
            if metric == "Win Rate"
            else "CI Width"
        )

        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.2)

    axes[1].set_xlabel("Block Size")

    fig.suptitle("Block Size Sensitivity Analysis")
    fig.tight_layout()

    return fig

def plot_difference_ci(summary):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 8),
        sharex="row"
    )

    for i, metric in enumerate(["Win Rate", "Expectancy"]):

        for j, name in enumerate(["BTC", "XAU"]):

            ax = axes[i, j]

            group = summary[
                (summary["Dataset"] == name)
                & (summary["Metric"] == metric)
            ]

            values = group["Difference"]
            lower = group["Difference CI Lower"]
            upper = group["Difference CI Upper"]

            if metric == "Win Rate":
                values = values * 100
                lower = lower * 100
                upper = upper * 100

            y = np.arange(len(group))

            colors = [
                "#4C78A8" if method.startswith("Block")
                else "#59A14F"
                for method in group["Method"]
            ]

            ax.hlines(
                y=y,
                xmin=lower,
                xmax=upper,
                colors=colors,
                linewidth=2
            )

            ax.scatter(
                values,
                y,
                color=colors,
                zorder=3
            )

            ax.axvline(
                0,
                color="gray",
                linestyle="--",
                alpha=0.7
            )

            ax.set_yticks(y)
            ax.set_yticklabels(group["Method"])
            ax.invert_yaxis()

            ax.set_title(f"{name} - {metric} Difference")

            if metric == "Win Rate":
                ax.set_xlabel("Live - Backtest (percentage points)")
            else:
                ax.set_xlabel("Live - Backtest (R/trade)")

            ax.grid(axis="x", alpha=0.2)

    fig.suptitle(
        "Backtest-to-Live Performance Difference - 95% CI",
        fontsize=14
    )

    fig.tight_layout()

    return fig

def plot_gap_waterfall(
    summary,
    dataset,
    metric,
    value_a,
    value_b
):

    effects = [
        "Composition Effect",
        "Performance Effect",
        "Interaction Effect",
        "Entry Effect",
        "Exit Effect"
    ]

    labels = [
        "Backtest",
        "Composition",
        "Performance",
        "Interaction",
        "Entry",
        "Exit",
        "Live"
    ]

    groups = [
        "Setup",
        "Trendline",
        "Entry Type",
        "DIRECTION"
    ]

    factor = 100 if metric == "Win Rate" else 1

    start = value_a * factor
    end = value_b * factor

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 10),
        sharey=True
    )

    for ax, group in zip(axes.flatten(), groups):

        row = summary[
            (summary["Dataset"] == dataset)
            & (summary["Metric"] == metric)
            & (summary["Group"] == group)
        ].iloc[0]

        changes = row[effects].to_numpy(dtype=float) * factor

        # Verify reconciliation
        if not np.isclose(start + changes.sum(), end):
            raise ValueError(f"Reconciliation failed: {group}")

        # Backtest bar
        ax.bar(
            0, start,
            color="#4C78A8"
        )

        current = start

        # Effect bars
        for i, change in enumerate(changes, start=1):

            next_value = current + change

            bottom = min(current, next_value)

            color = (
                "#59A14F" if change > 0
                else "#D65F5F" if change < 0
                else "gray"
            )

            ax.bar(
                i,
                abs(change),
                bottom=bottom,
                color=color
            )

            # Connector
            ax.plot(
                [i - 0.6, i - 0.4],
                [current, current],
                color="gray",
                linestyle="--"
            )

            ax.annotate(
                f"{change:+.3f}",
                (i, max(current, next_value)),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=9
            )

            current = next_value

        # Live bar
        ax.bar(
            len(labels) - 1,
            end,
            color="#4C78A8"
        )

        ax.plot(
            [5.4, 5.6],
            [current, current],
            color="gray",
            linestyle="--"
        )

        for x, value in [
            (0, start),
            (len(labels) - 1, end)
        ]:

            ax.annotate(
                f"{value:.3f}",
                (x, max(0, value)),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center"
            )

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right")

        ax.set_title(group)
        ax.axhline(0, color="gray", linewidth=0.8)

        ax.set_ylabel(
            "Win Rate (%)" if metric == "Win Rate"
            else "Expectancy (R/trade)"
        )

        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.margins(y=0.15)

    fig.suptitle(
        f"{dataset} - {metric} Gap Decomposition",
        fontsize=16
    )

    fig.tight_layout()

    return fig

def plot_gap_contribution(
    summary,
    metric="Expectancy",
    title="Performance Gap Contribution"
):

    summary = summary.sort_values("Total Effect")

    values = summary["Total Effect"]

    if metric == "Win Rate":
        values = values * 100

    colors = np.where(
        values > 0,
        "#59A14F",
        np.where(values < 0, "#D65F5F", "gray")
    )

    fig, ax = plt.subplots(
        figsize=(10, max(4, len(summary) * 0.5))
    )

    bars = ax.barh(
        summary.index,
        values,
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%+.3f",
        padding=4
    )

    ax.axvline(
        0,
        color="gray",
        linestyle="--"
    )

    ax.invert_yaxis()
    ax.set_title(title)

    ax.set_xlabel(
        "Win Rate Difference (percentage points)"
        if metric == "Win Rate"
        else "Expectancy Difference (R/trade)"
    )

    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.margins(x=0.2)

    fig.tight_layout()

    return fig