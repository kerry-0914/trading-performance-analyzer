import numpy as np
import pandas as pd
import pytest

from src.statistics import(
    wilson_interval,
    calculate_win_rate_ci,
    analyze_group_ci,
    bootstrap_expectancy_ci,
    calculate_bootstrap_expectancy_ci,
    block_bootstrap_ci,
    two_proportion_z_test,
    win_rate_difference_ci,
    compare_expectancy,
    block_bootstrap_difference_ci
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

def test_two_proportion_z_test():
    result = two_proportion_z_test(80, 100, 50, 100)
    reverse = two_proportion_z_test(50, 100, 80, 100)

    assert result["Win Rate A"] == pytest.approx(0.8)
    assert result["Win Rate B"] == pytest.approx(0.5)
    assert result["Difference"] == pytest.approx(-0.3)

    assert result["P-value"] < 0.05

    assert result["P-value"] == pytest.approx(
        reverse["P-value"]
    )
def test_win_rate_difference_ci():

    lower, upper = win_rate_difference_ci(
        60, 100,
        60, 100
    )

    assert lower < 0 < upper
    assert lower == pytest.approx(-upper)
def test_compare_expectancy():

    df_a = pd.DataFrame({
        "RR Achieved": [1, 1, -1, -1]
    })

    df_b = pd.DataFrame({
        "RR Achieved": [1, 1, 1, -1]
    })

    result = compare_expectancy(df_a, df_b)

    assert result["Expectancy A"] == pytest.approx(0)
    assert result["Expectancy B"] == pytest.approx(0.5)
    assert result["Difference"] == pytest.approx(0.5)

    assert result["T-statistic"] == pytest.approx(
        0.654654, rel=1e-5
    )

    assert (
        result["Difference CI Lower"]
        < 0.5
        < result["Difference CI Upper"]
    )

    assert result["P-value"] > 0.05

@pytest.mark.parametrize(
    "metric, expected",
    [
        ("Win Rate", 1.0),
        ("Expectancy", 2.0)
    ]
)
def test_block_bootstrap_difference_ci(metric, expected):

    df_a = pd.DataFrame({
        "DATE": pd.date_range("2025-01-01", periods=10),
        "RR Achieved": [-1] * 10
    })

    df_b = pd.DataFrame({
        "DATE": pd.date_range("2025-01-01", periods=10),
        "RR Achieved": [1] * 10
    })

    lower, upper = block_bootstrap_difference_ci(
        df_a,
        df_b,
        metric=metric,
        block_size=3,
        n_bootstrap=100
    )

    assert lower == pytest.approx(expected)
    assert upper == pytest.approx(expected)
def test_block_bootstrap_reproducibility():

    df_a = pd.DataFrame({
        "DATE": pd.date_range("2025-01-01", periods=6),
        "RR Achieved": [1, 1, -1, -1, 1, -1]
    })

    df_b = pd.DataFrame({
        "DATE": pd.date_range("2025-01-01", periods=6),
        "RR Achieved": [1, -1, 1, 1, -1, 1]
    })

    kwargs = {
        "block_size": 2,
        "n_bootstrap": 500,
        "random_state": 42
    }

    result_a = block_bootstrap_difference_ci(
        df_a, df_b, **kwargs
    )

    result_b = block_bootstrap_difference_ci(
        df_a, df_b, **kwargs
    )

    assert result_a == pytest.approx(result_b)