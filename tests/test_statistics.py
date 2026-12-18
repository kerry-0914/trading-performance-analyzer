import numpy as np
import pandas as pd
import pytest

from src.statistics import(
    wilson_interval,
    calculate_win_rate_ci,
    analyze_group_ci,
    bootstrap_expectancy_ci,
    calculate_bootstrap_expectancy_ci,
    block_bootstrap_ci
)

def test_wilson_interval():
    lower, upper = wilson_interval(6,10)
    assert lower == pytest.approx(0.312674, abs=1e-6)
    assert upper == pytest.approx(0.831820, abs=1e-6)

def test_wilson_all_wins():

    lower, upper = wilson_interval(10, 10)

    assert 0 < lower < 1
    assert upper == pytest.approx(1)

def test_wilson_all_losses():

    lower, upper = wilson_interval(0, 10)

    assert lower == pytest.approx(0)
    assert 0 < upper < 1

def test_wilson_empty():

    lower, upper = wilson_interval(0, 0)

    assert np.isnan(lower)
    assert np.isnan(upper)

@pytest.mark.parametrize(
    "wins, total_trades",
    [
        (-1, 10),
        (11, 10),
        (0, -1)
    ]
)
def test_wilson_invalid_counts(wins, total_trades):

    with pytest.raises(ValueError):
        wilson_interval(wins, total_trades)

def test_bootstrap_constant_returns():

    df = pd.DataFrame({
        "RR Achieved": [1, 1, 1, 1, 1]
    })

    lower, upper = bootstrap_expectancy_ci(df)

    assert lower == pytest.approx(1.0)
    assert upper == pytest.approx(1.0)

def test_bootstrap_reproducibility():

    df = pd.DataFrame({
        "RR Achieved": [1, -1, 1, 1, -1]
    })

    result_a = bootstrap_expectancy_ci(df, random_state=42)
    result_b = bootstrap_expectancy_ci(df, random_state=42)

    assert result_a == result_b

def test_bootstrap_insufficient_samples():

    df = pd.DataFrame({
        "RR Achieved": [1]
    })

    lower, upper = bootstrap_expectancy_ci(df)

    assert np.isnan(lower)
    assert np.isnan(upper)

@pytest.mark.parametrize(
    "metric, expected",
    [
        ("Expectancy", 0.0),
        ("Win Rate", 0.5)
    ]
)
def test_block_bootstrap_sampling(metric, expected):

    df = pd.DataFrame({
        "DATE": pd.date_range("2026-01-01", periods=6),
        "RR Achieved": [1, -1, 1, -1, 1, -1]
    })

    lower, upper = block_bootstrap_ci(
        df,
        metric=metric,
        block_size=2,
        n_bootstrap=100
    )

    assert lower == pytest.approx(expected)
    assert upper == pytest.approx(expected)

def test_invalid_block_size():

    df = pd.DataFrame({
        "DATE": pd.date_range("2026-01-01", periods=5),
        "RR Achieved": [1, -1, 1, -1, 1]
    })

    with pytest.raises(ValueError):
        block_bootstrap_ci(df, block_size=6)