import numpy as np
from scipy.stats import norm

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

    