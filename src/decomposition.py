import numpy as np
from .group_analysis import calculate_group_weights

def decompose_performance_gap(
    df_a,
    df_b,
    column,
    metric="Expectancy"
):

    summary_a = calculate_group_weights(
        df_a, column, metric
    )

    summary_b = calculate_group_weights(
        df_b, column, metric
    )

    # Select required columns
    columns = ["Effective_Trades", "Weight", metric]

    summary_a = summary_a[columns]
    summary_b = summary_b[columns]

    # Rename columns
    summary_a.columns = [
        "Effective Trades A",
        "Weight A",
        "Metric A"
    ]

    summary_b.columns = [
        "Effective Trades B",
        "Weight B",
        "Metric B"
    ]

    # Combine all categories
    summary = summary_a.join(
        summary_b,
        how="outer"
    )

    # Missing categories have zero trade weight
    fill_columns = [
        "Effective Trades A",
        "Effective Trades B",
        "Weight A",
        "Weight B"
    ]

    summary[fill_columns] = summary[fill_columns].fillna(0)

    # Identify category status
    common = (
        (summary["Weight A"] > 0)
        & (summary["Weight B"] > 0)
    )

    new = (
        (summary["Weight A"] == 0)
        & (summary["Weight B"] > 0)
    )

    removed = (
        (summary["Weight A"] > 0)
        & (summary["Weight B"] == 0)
    )

    summary["Status"] = np.select(
        [common, new, removed],
        ["Common", "New", "Removed"],
        default="Unknown"
    )

    # Calculate differences
    summary["Weight Difference"] = (
        summary["Weight B"] - summary["Weight A"]
    )

    summary["Metric Difference"] = (
        summary["Metric B"] - summary["Metric A"]
    )

    # Initialize effects
    effects = [
        "Composition Effect",
        "Performance Effect",
        "Interaction Effect",
        "Entry Effect",
        "Exit Effect"
    ]

    summary[effects] = 0.0

    # Common categories
    summary.loc[common, "Composition Effect"] = (
        summary.loc[common, "Weight Difference"]
        * summary.loc[common, "Metric A"]
    )

    summary.loc[common, "Performance Effect"] = (
        summary.loc[common, "Weight A"]
        * summary.loc[common, "Metric Difference"]
    )

    summary.loc[common, "Interaction Effect"] = (
        summary.loc[common, "Weight Difference"]
        * summary.loc[common, "Metric Difference"]
    )

    # New categories
    summary.loc[new, "Entry Effect"] = (
        summary.loc[new, "Weight B"]
        * summary.loc[new, "Metric B"]
    )

    # Removed categories
    summary.loc[removed, "Exit Effect"] = (
        -summary.loc[removed, "Weight A"]
        * summary.loc[removed, "Metric A"]
    )

    # Total contribution
    summary["Total Effect"] = summary[effects].sum(axis=1)

    return summary