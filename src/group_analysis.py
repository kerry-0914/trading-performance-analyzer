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

def analyze_by_group(df, columns):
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
        results[name] = calculate_metrics(group)
    summary = pd.DataFrame(results).T
    summary.index.names = columns


    return summary