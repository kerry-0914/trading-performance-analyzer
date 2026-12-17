import pandas as pd
from .metrics import calculate_metrics
from .group_analysis import analyze_by_group

def compare_datasets(
    df_a,
    df_b,
    name_a="Dataset A",
    name_b="Dataset B",
    columns=None
):
    """
    Compare overall or grouped trading performance
    between two datasets.
    """

    if columns is None:
        summary_a = pd.Series(calculate_metrics(df_a))
        summary_b = pd.Series(calculate_metrics(df_b))  

    else:
        summary_a = analyze_by_group(df_a, columns)
        summary_b = analyze_by_group(df_b, columns)
    difference = summary_b - summary_a
    comparison = pd.concat([summary_a, summary_b,difference], axis=1, keys=[name_a, name_b,"Difference"])

    return comparison
