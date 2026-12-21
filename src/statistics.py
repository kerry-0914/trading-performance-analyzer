import numpy as np
import pandas as pd
from scipy.stats import norm ,ttest_ind

from .metrics import calculate_metrics
from .group_analysis import analyze_by_group
def wilson_interval(wins, total_trades, confidence=0.95):

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level")

    if total_trades < 0 or not 0 <= wins <= total_trades:
        raise ValueError("Invalid trade counts")

    if total_trades == 0:
        return np.nan, np.nan

    n = total_trades
    p = wins / n

    z = norm.ppf((1 + confidence) / 2)

    denominator = 1 + z**2 / n

    center = (
        p + z**2 / (2 * n)
    ) / denominator

    margin = (
        z * np.sqrt(
            p * (1 - p) / n + z**2 / (4 * n**2)
        )
    ) / denominator

    lower = max(0, center - margin)
    upper = min(1, center + margin)

    return lower, upper

def calculate_win_rate_ci(df, confidence=0.95):

    metrics = calculate_metrics(df)

    lower, upper = wilson_interval(
        metrics["Wins"],
        metrics["Total Trades"],
        confidence=confidence
    )

    return {
        "Total Trades": metrics["Total Trades"],
        "Wins": metrics["Wins"],
        "Win Rate": metrics["Win Rate"],
        "Win Rate CI Lower": lower,
        "Win Rate CI Upper": upper,
        "Win Rate CI Width": upper - lower
    }

def analyze_group_ci(df, columns, confidence=0.95):

    summary = analyze_by_group(df, columns)

    lower_bounds = []
    upper_bounds = []

    for _, row in summary.iterrows():

        lower, upper = wilson_interval(
            row["Wins"],
            row["Total Trades"],
            confidence=confidence
        )

        lower_bounds.append(lower)
        upper_bounds.append(upper)

    summary["Win Rate CI Lower"] = lower_bounds
    summary["Win Rate CI Upper"] = upper_bounds

    summary["Win Rate CI Width"] = (
        summary["Win Rate CI Upper"]
        - summary["Win Rate CI Lower"]
    )

    return summary

def bootstrap_expectancy_ci(
    df,
    confidence=0.95,
    n_bootstrap=10000,
    random_state=42
):
    if not 0<confidence<1:
        raise ValueError("Invalid confidence level.")
    if not isinstance(n_bootstrap, int) or n_bootstrap<=0:
        raise ValueError("n_bootstrap must be a positive integer.")

    returns = df["RR Achieved"].to_numpy()
    n = len(returns)
    if n<2:
        return np.nan, np.nan
    rng = np.random.default_rng(random_state)
    bootstrap_means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(returns, size=n, replace =True)
        bootstrap_means[i] = np.mean(sample)
    alpha = 1 - confidence
    lower, upper = np.quantile(bootstrap_means,[alpha/2,1-alpha/2])

    return lower,upper

def calculate_bootstrap_expectancy_ci(df, confidence=0.95,n_bootstrap=10000,random_state=42):

    metrics = calculate_metrics(df)
    lower, upper = bootstrap_expectancy_ci(
        df,
        confidence=confidence,
        n_bootstrap=n_bootstrap,
        random_state=random_state
    )

    return {
        "Total Trades": metrics["Total Trades"],
        "Expectancy": metrics["Expectancy"],
        "Expectancy CI Lower": lower,
        "Expectancy CI Upper": upper,
        "Expectancy CI Width": upper - lower
    }

def block_bootstrap_ci(
        df,
        metric="Win Rate",
        block_size=5,
        confidence=0.95,
        n_bootstrap=10000,
        random_state=42
):
    if metric not in ["Win Rate", "Expectancy"]:
        raise ValueError("Invalid metric.")
    if not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer.")
    if not 0<confidence<1:
        raise ValueError("Invalid confidence level.")
    if not isinstance(n_bootstrap, int) or n_bootstrap<=0:
        raise ValueError("n_bootstrap must be a positive integer.")

    df = df.sort_values("DATE", kind="stable")
    returns = df["RR Achieved"].to_numpy()
    n = len(returns)
    if n<2:
        return np.nan, np.nan
    if block_size>=n:
        raise ValueError("Invalid Block Size")

    blocks =  []
    for i in range(n-block_size+1):
        blocks.append(returns[i:i+block_size])
    blocks=np.array(blocks)

    rng = np.random.default_rng(random_state)
    n_blocks=int(np.ceil(n/block_size))
    bootstrap_means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(blocks, size=n_blocks, replace =True)
        sample = sample.flatten()[:n]
        if metric=="Win Rate":
            bootstrap_means[i] = np.mean(sample>0)
        else:
            bootstrap_means[i] = np.mean(sample)
    alpha = 1 - confidence
    lower, upper = np.quantile(bootstrap_means,[alpha/2,1-alpha/2])

    return lower,upper

def two_proportion_z_test(
    wins_a,
    total_a,
    wins_b,
    total_b
):
    if total_a <=0 or total_b <=0:
        raise ValueError("Invalid Total Trades")
    if wins_a < 0 or wins_a > total_a:
        raise ValueError("Invalid Win Trades")
    if wins_b < 0 or wins_b > total_b:
        raise ValueError("Invalid Win Trades")
    p_a = wins_a/total_a
    p_b = wins_b/total_b
    p_pool = (wins_a+wins_b)/(total_a+total_b)
    difference = p_b - p_a
    se = np.sqrt(p_pool*(1-p_pool)*(1/total_a + 1/total_b))
    if se ==0:
        z_stat = np.nan
    else:
        z_stat = difference/se
    p_value = 2*norm.sf(abs(z_stat))
    return {
        "Win Rate A": p_a,
        "Win Rate B": p_b,
        "Difference": difference,
        "Z-statistic": z_stat,
        "P-value": p_value
    }

def win_rate_difference_ci(
    wins_a,
    total_a,
    wins_b,
    total_b,
    confidence=0.95
):
    if total_a <=0 or total_b <=0:
        raise ValueError("Invalid Total Trades")
    if wins_a < 0 or wins_a > total_a:
        raise ValueError("Invalid Win Trades")
    if wins_b < 0 or wins_b > total_b:
        raise ValueError("Invalid Win Trades")
    p_a = wins_a/total_a
    p_b = wins_b/total_b
    difference = p_b - p_a
    lower_a,upper_a = wilson_interval(wins_a, total_a, confidence)
    lower_b,upper_b = wilson_interval(wins_b, total_b, confidence)

    lower = difference - np.sqrt((p_b-lower_b)**2+(upper_a-p_a)**2)
    upper = difference + np.sqrt((p_a-lower_a)**2+(upper_b-p_b)**2)

    return lower,upper

def compare_win_rates(df_a, df_b, confidence=0.95):
    metrics_a = calculate_metrics(df_a)
    metrics_b = calculate_metrics(df_b)
    result = two_proportion_z_test(metrics_a["Wins"],metrics_a["Total Trades"],metrics_b["Wins"],metrics_b["Total Trades"])
    lower,upper = win_rate_difference_ci(metrics_a["Wins"],metrics_a["Total Trades"],metrics_b["Wins"],metrics_b["Total Trades"],confidence=confidence)
    p_value = result["P-value"]
    significant = (
        p_value < (1 - confidence)
        if pd.notna(p_value)
        else np.nan
        )
    result.update({
        "Total Trades A": metrics_a["Total Trades"],
        "Total Trades B": metrics_b["Total Trades"],
        "Difference CI Lower":lower,
        "Difference CI Upper":upper,
        "Significant":significant
        })
    return result

def compare_expectancy(df_a, df_b, confidence=0.95):

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level.")

    returns_a = df_a["RR Achieved"].to_numpy()
    returns_b = df_b["RR Achieved"].to_numpy()

    if len(returns_a) < 2 or len(returns_b) < 2:
        raise ValueError("Insufficient trades.")

    if not np.isfinite(returns_a).all() or not np.isfinite(returns_b).all():
        raise ValueError("Invalid returns.")

    expectancy_a = returns_a.mean()
    expectancy_b = returns_b.mean()

    difference = expectancy_b - expectancy_a

    result = ttest_ind(
        returns_b,
        returns_a,
        equal_var=False
    )

    ci = result.confidence_interval(
        confidence_level=confidence
    )

    return {
        "Total Trades A": len(returns_a),
        "Total Trades B": len(returns_b),
        "Expectancy A": expectancy_a,
        "Expectancy B": expectancy_b,
        "Difference": difference,
        "T-statistic": result.statistic,
        "Degrees of Freedom": result.df,
        "P-value": result.pvalue,
        "Difference CI Lower": ci.low,
        "Difference CI Upper": ci.high,
        "Significant": (
            result.pvalue < (1 - confidence)
            if np.isfinite(result.pvalue)
            else np.nan
        )
    }

def block_bootstrap_difference_ci(
    df_a,
    df_b,
    metric="Expectancy",
    block_size=5,
    confidence=0.95,
    n_bootstrap=10000,
    random_state=42
):

    if metric not in ["Win Rate", "Expectancy"]:
        raise ValueError("Invalid metric.")

    if not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer.")

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level.")

    if not isinstance(n_bootstrap, int) or n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be a positive integer.")

    # Sort trades chronologically
    df_a = df_a.sort_values("DATE", kind="stable")
    df_b = df_b.sort_values("DATE", kind="stable")

    returns_a = df_a["RR Achieved"].to_numpy()
    returns_b = df_b["RR Achieved"].to_numpy()

    n_a = len(returns_a)
    n_b = len(returns_b)

    if n_a < 2 or n_b < 2:
        return np.nan, np.nan

    if block_size >= min(n_a, n_b):
        raise ValueError("Invalid block size.")

    if not np.isfinite(returns_a).all() or not np.isfinite(returns_b).all():
        raise ValueError("Invalid returns.")

    # Construct overlapping blocks
    blocks_a = np.array([
        returns_a[i:i + block_size]
        for i in range(n_a - block_size + 1)
    ])

    blocks_b = np.array([
        returns_b[i:i + block_size]
        for i in range(n_b - block_size + 1)
    ])

    n_blocks_a = int(np.ceil(n_a / block_size))
    n_blocks_b = int(np.ceil(n_b / block_size))

    rng = np.random.default_rng(random_state)

    bootstrap_differences = np.empty(n_bootstrap)

    # Bootstrap sampling
    for i in range(n_bootstrap):

        sample_a = rng.choice(
            blocks_a,
            size=n_blocks_a,
            replace=True
        ).flatten()[:n_a]

        sample_b = rng.choice(
            blocks_b,
            size=n_blocks_b,
            replace=True
        ).flatten()[:n_b]

        if metric == "Win Rate":
            value_a = np.mean(sample_a > 0)
            value_b = np.mean(sample_b > 0)

        else:
            value_a = sample_a.mean()
            value_b = sample_b.mean()

        bootstrap_differences[i] = value_b - value_a

    # Confidence interval
    alpha = 1 - confidence

    lower, upper = np.quantile(
        bootstrap_differences,
        [alpha / 2, 1 - alpha / 2]
    )

    return lower, upper

def compare_block_bootstrap(
    df_a,
    df_b,
    metric="Expectancy",
    block_size=5,
    confidence=0.95,
    n_bootstrap=10000,
    random_state=42
):

    lower, upper = block_bootstrap_difference_ci(
        df_a,
        df_b,
        metric=metric,
        block_size=block_size,
        confidence=confidence,
        n_bootstrap=n_bootstrap,
        random_state=random_state
    )

    metrics_a = calculate_metrics(df_a)
    metrics_b = calculate_metrics(df_b)

    value_a = metrics_a[metric]
    value_b = metrics_b[metric]

    return {
        "Total Trades A": metrics_a["Total Trades"],
        "Total Trades B": metrics_b["Total Trades"],
        "Metric": metric,
        "Block Size": block_size,
        "Value A": value_a,
        "Value B": value_b,
        "Difference": value_b - value_a,
        "Difference CI Lower": lower,
        "Difference CI Upper": upper,
        "CI Width": upper - lower,
        "CI Excludes Zero": (
            lower > 0 or upper < 0
            if np.isfinite([lower, upper]).all()
            else np.nan
        )
    }

