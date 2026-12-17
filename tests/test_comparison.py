import pandas as pd
import numpy as np
import pytest
from src.comparison import compare_datasets


@pytest.fixture
def trades_a():
    return pd.DataFrame({
        "Setup":["EQ", "EQ", "HNS", "HNS"],
        "Trendline":["TL1", "TL1", "TL2", "TL2"],
        "RR Achieved":[1, -1, 1, 1]
    })


@pytest.fixture
def trades_b():
    return pd.DataFrame({
        "Setup": ["EQ", "EQ", "HNS", "BO"],
        "Trendline": ["TL1", "TL1", "TL2", "TL3"],
        "RR Achieved": [-1, -1, 1, 1]
    })

def test_overall_comparison(trades_a, trades_b):
    result = compare_datasets(
        trades_a,
        trades_b,
        "Backtest",
        "Live"
    )

    assert result.columns.tolist() == [
        "Backtest", "Live", "Difference"
    ]

    assert result.loc["Win Rate", "Backtest"] == pytest.approx(0.75)
    assert result.loc["Win Rate", "Live"] == pytest.approx(0.5)
    assert result.loc["Win Rate", "Difference"] == pytest.approx(-0.25)

    assert result.loc["Total Trades", "Backtest"] == pytest.approx(4)
    assert result.loc["Total Trades", "Live"] == pytest.approx(4)
    assert result.loc["Total Trades", "Difference"] == pytest.approx(0)

    assert result.loc["Profit Factor", "Backtest"] == pytest.approx(3.0)
    assert result.loc["Profit Factor", "Live"] == pytest.approx(1.0)
    assert result.loc["Profit Factor", "Difference"] == pytest.approx(-2.0)    

    assert result.loc["Expectancy", "Backtest"] == pytest.approx(0.5)
    assert result.loc["Expectancy", "Live"] == pytest.approx(0.0)
    assert result.loc["Expectancy", "Difference"] == pytest.approx(-0.5)

    assert result.loc["Total R", "Backtest"] == pytest.approx(2.0)
    assert result.loc["Total R", "Live"] == pytest.approx(0.0)
    assert result.loc["Total R", "Difference"] == pytest.approx(-2.0)   

def test_group_comparison(trades_a, trades_b):
    result = compare_datasets(
        trades_a,
        trades_b,
        "Backtest",
        "Live",
        columns="Setup"
    )

    assert len(result) == 3

    assert result.loc["EQ", ("Backtest", "Win Rate")] == pytest.approx(0.5)
    assert result.loc["EQ", ("Live", "Win Rate")] == pytest.approx(0)
    assert result.loc["EQ", ("Difference", "Win Rate")] == pytest.approx(-0.5)

    assert result.loc["HNS", ("Backtest", "Win Rate")] == pytest.approx(1.0)
    assert result.loc["HNS", ("Live", "Win Rate")] == pytest.approx(1.0)
    assert result.loc["HNS", ("Difference", "Win Rate")] == pytest.approx(0.0)

    assert "BO" in result.index

    assert pd.isna(result.loc["BO", ("Backtest", "Win Rate")])
    assert result.loc["BO", ("Live", "Win Rate")] == pytest.approx(1.0)
    assert pd.isna(result.loc["BO", ("Difference", "Win Rate")])

def test_multi_group_comparison(trades_a, trades_b):
    result = compare_datasets(
        trades_a,
        trades_b,
        "Backtest",
        "Live",
        columns=["Setup", "Trendline"]
    )

    assert result.index.names == ["Setup", "Trendline"]

    assert len(result) == 3

    assert result.loc[("EQ", "TL1"), ("Backtest", "Win Rate")] == pytest.approx(0.5)
    assert result.loc[("EQ", "TL1"), ("Live", "Win Rate")] == pytest.approx(0)
    assert result.loc[("EQ", "TL1"), ("Difference", "Win Rate")] == pytest.approx(-0.5)

    assert result.loc[("HNS", "TL2"), ("Backtest", "Expectancy")] == pytest.approx(1.0)
    assert result.loc[("HNS", "TL2"), ("Live", "Expectancy")] == pytest.approx(1.0)
    assert result.loc[("HNS", "TL2"), ("Difference", "Expectancy")] == pytest.approx(0.0)

    assert pd.isna(result.loc[("BO", "TL3"), ("Backtest", "Win Rate")])
    assert pd.isna(result.loc[("BO", "TL3"), ("Difference", "Win Rate")])

