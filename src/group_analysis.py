import pandas as pd
from .metrics import calculate_metrics

def clean_labels(labels):
    if not isinstance(labels, list):
        return labels
    cleaned = []
    for label in labels:
        label = label.strip()
        if label:
            cleaned.append(label)
    cleaned = sorted(set(cleaned))
    return cleaned

def analyze_by_group(df, columns,metric_func=calculate_metrics):
    df = df.copy()

    if isinstance(columns, str):
        columns = [columns]
    for column in columns:
        if column in ["Setup", "Trendline"]:
            df[column] = df[column].str.split(",")
            df[column] = df[column].apply(clean_labels)
            df = df.explode(column)
    
    results = {}

    group_keys = columns[0] if len(columns) == 1 else columns
    for name, group in df.groupby(group_keys):
        results[name] = metric_func(group)
    summary = pd.DataFrame(results).T
    summary.index.names = columns


    return summary

def calculate_group_weights(
    df,
    column,
    metric="Expectancy"
):

    if metric not in ["Win Rate", "Expectancy"]:
        raise ValueError("Invalid metric.")

    if df.empty:
        raise ValueError("Empty dataset.")

    df = df.copy()

    n = len(df)

    # Calculate metric values
    if metric == "Win Rate":
        df["Value"] = (df["RR Achieved"] > 0).astype(float)

    else:
        df["Value"] = df["RR Achieved"]

    # Handle multiple labels
    if column in ["Setup", "Trendline"]:

        df[column] = df[column].str.split(",")
        df[column] = df[column].apply(clean_labels)

        df[column] = df[column].apply(
            lambda labels: labels if labels else ["Unclassified"]
        )

        df["Trade Weight"] = 1 / df[column].str.len()

        df = df.explode(column)

    else:

        df[column] = df[column].fillna("Unclassified")
        df["Trade Weight"] = 1.0

    # Calculate weighted values
    df["Weighted Value"] = (
        df["Value"] * df["Trade Weight"]
    )

    # Group statistics
    summary = df.groupby(column).agg(
        Trades=("Value", "size"),
        Effective_Trades=("Trade Weight", "sum"),
        Weighted_Value=("Weighted Value", "sum")
    )

    # Calculate group weight
    summary["Weight"] = summary["Effective_Trades"] / n

    # Calculate weighted metric
    summary[metric] = (
        summary["Weighted_Value"]
        / summary["Effective_Trades"]
    )

    return summary