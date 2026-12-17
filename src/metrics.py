import numpy as np
#metrics calculation function
def calculate_metrics(df):
    r = df["RR Achieved"]

    # Trade statistics
    total_trades = len(r)
    wins = (r > 0).sum()
    losses = (r < 0).sum()
    breakeven = (r == 0).sum()
    win_rate = wins / total_trades if total_trades > 0 else np.nan

    # Profitability
    average_win = r[r > 0].mean() if wins > 0 else np.nan
    average_loss = r[r < 0].mean() if losses > 0 else np.nan
    gross_profit = r[r > 0].sum()
    gross_loss = r[r < 0].sum()

    payoff_ratio = average_win / abs(average_loss) if average_loss != 0 else np.nan
    profit_factor = gross_profit / abs(gross_loss) if gross_loss != 0 else np.nan
    expectancy = r.mean() if total_trades > 0 else np.nan
    total_r = r.sum()

    return {
        "Total Trades": total_trades,
        "Wins": wins,
        "Losses": losses,
        "Breakeven Trades": breakeven,
        "Win Rate": win_rate,
        "Average Win": average_win,
        "Average Loss": average_loss,
        "Gross Profit": gross_profit,
        "Gross Loss": gross_loss,
        "Payoff Ratio": payoff_ratio,
        "Profit Factor": profit_factor,
        "Expectancy": expectancy,
        "Total R": total_r
    }
