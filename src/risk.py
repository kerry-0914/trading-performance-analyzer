import pandas as pd

def calculate_equity_curve(df):
    df = df.copy()
    df["DATE"] = pd.to_datetime(df["DATE"])
    df = df.sort_values("DATE", kind = "stable").reset_index(drop=True)
    df["Cumulative Return"] = df["RR Achieved"].cumsum()
    df["Running Peak"] = (df["Cumulative Return"].cummax().clip(lower=0))
    df["Drawdown"] = (df["Cumulative Return"] - df["Running Peak"])
    return df

def calculate_risk_metrics(df):
    equity = calculate_equity_curve(df)
    max_drawdown = (
        -equity["Drawdown"].min() 
        if not equity.empty else 0.0
        )
    total_return = equity["RR Achieved"].sum()
    recovery_factor = (
        total_return / max_drawdown
        if max_drawdown>0 else float("nan")
    )
    return {
        "Maximum Drawdown": max_drawdown,
        "Recovery Factor": recovery_factor,
        **calculate_streaks(df)
    }

def calculate_streaks(df):
    df = df.sort_values("DATE", kind = "stable")
    
    current_wins = 0
    current_losses = 0
    max_wins = 0
    max_losses = 0

    for r in df["RR Achieved"]:
        if r > 0:
            current_wins += 1
            current_losses = 0
        elif r < 0:
            current_losses += 1
            current_wins = 0
        else:
            current_wins = 0
            current_losses = 0

        max_wins = max(max_wins, current_wins)
        max_losses = max(max_losses, current_losses)

    return {
        "Max Winning Streak": max_wins,
        "Max Losing Streak": max_losses
    }

def calculate_rolling_performance(df, window=20):

    df = df.copy()

    df = df.sort_values(
        "DATE", kind="stable"
    ).reset_index(drop=True)

    r = df["RR Achieved"]

    df["Rolling Win Rate"] = (
        (r > 0).rolling(window=window).mean()
    )

    df["Rolling Expectancy"] = (
        r.rolling(window=window).mean()
    )

    return df