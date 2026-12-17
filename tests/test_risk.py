import pandas as pd
import numpy as np
import pytest

from src.risk import calculate_equity_curve,calculate_risk_metrics, calculate_streaks, calculate_rolling_performance


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "DATE": pd.date_range("2026-01-01", periods=6),
        "RR Achieved": [1, 1, -1, -1, 1, 1]
    })

def test_equity_curve(sample_df):

    result = calculate_equity_curve(sample_df)

    assert result["Cumulative Return"].tolist() == [
        1, 2, 1, 0, 1, 2
    ]

    assert result["Running Peak"].tolist() == [
        1, 2, 2, 2, 2, 2
    ]

    assert result["Drawdown"].tolist() == [
        0, 0, -1, -2, -1, 0
    ]

def test_risk_metrics(sample_df):

    result = calculate_risk_metrics(sample_df)

    assert result["Maximum Drawdown"] == 2
    assert result["Recovery Factor"] == pytest.approx(1.0)

def test_streaks(sample_df):

    result = calculate_streaks(sample_df)

    assert result["Max Winning Streak"] == 2
    assert result["Max Losing Streak"] == 2

def test_initial_loss():

    df = pd.DataFrame({
        "DATE": pd.date_range("2026-01-01", periods=3),
        "RR Achieved": [-1, -1, 1]
    })

    result = calculate_risk_metrics(df)

    assert result["Maximum Drawdown"] == 2
    assert result["Recovery Factor"] == pytest.approx(-0.5)

def test_all_wins():

    df = pd.DataFrame({
        "DATE": pd.date_range("2026-01-01", periods=3),
        "RR Achieved": [1, 1, 1]
    })

    result = calculate_risk_metrics(df)

    assert result["Maximum Drawdown"] == 0
    assert np.isnan(result["Recovery Factor"])

def test_all_losses():

    df = pd.DataFrame({
        "DATE": pd.date_range("2026-01-01", periods=3),
        "RR Achieved": [-1, -1, -1]
    })

    result = calculate_risk_metrics(df)

    assert result["Maximum Drawdown"] == 3
    assert result["Recovery Factor"] == pytest.approx(-1.0)

def test_empty_dataset():

    df = pd.DataFrame({
        "DATE": [],
        "RR Achieved": []
    })

    result = calculate_risk_metrics(df)

    assert result["Maximum Drawdown"] == 0
    assert np.isnan(result["Recovery Factor"])

def test_streaks():

    df = pd.DataFrame({
        "DATE": pd.date_range("2026-01-01", periods=9),
        "RR Achieved": [1, 1, -1, -1, -1, 1, 1, 1, 0]
    })

    result = calculate_streaks(df)

    assert result["Max Winning Streak"] == 3
    assert result["Max Losing Streak"] == 3

def test_breakeven_streak():

    df = pd.DataFrame({
        "DATE": pd.date_range("2026-01-01", periods=6),
        "RR Achieved": [1, 0, 1, -1, 0, -1]
    })

    result = calculate_streaks(df)

    assert result["Max Winning Streak"] == 1
    assert result["Max Losing Streak"] == 1

def test_rolling_performance():

    df = pd.DataFrame({
        "DATE": pd.date_range("2026-01-01", periods=5),
        "RR Achieved": [1, -1, 1, 1, -1]
    })

    result = calculate_rolling_performance(df, window=3)

    expected_win_rate = [2/3, 2/3, 2/3]
    expected_expectancy = [1/3, 1/3, 1/3]

    assert result["Rolling Win Rate"].iloc[:2].isna().all()
    assert result["Rolling Expectancy"].iloc[:2].isna().all()

    assert result["Rolling Win Rate"].iloc[2:].tolist() == (
        pytest.approx(expected_win_rate)
    )

    assert result["Rolling Expectancy"].iloc[2:].tolist() == (
        pytest.approx(expected_expectancy)
    )

def test_input_not_modified(sample_df):

    original = sample_df.copy(deep=True)

    calculate_equity_curve(sample_df)

    pd.testing.assert_frame_equal(sample_df, original)