import pandas as  pd
import numpy as np
import pytest
from src.metrics import calculate_metrics

def test_basic_metrics():
    df = pd.DataFrame({
        "RR Achieved": [1, -1, 1, -0.5, 1]
    })
    result = calculate_metrics(df)
    assert result["Total Trades"] == 5
    assert result["Wins"] == 3
    assert result["Losses"] == 2
    assert result["Win Rate"] == pytest.approx(0.6)
    assert result["Expectancy"] == pytest.approx(0.3)
def test_all_wins():
    df = pd.DataFrame({
        "RR Achieved": [1, 1, 1]
    })
    result = calculate_metrics(df)
    assert result["Total Trades"] == 3
    assert result["Wins"] == 3
    assert result["Losses"] == 0
    assert np.isnan(result["Average Loss"])
    assert result["Win Rate"] == pytest.approx(1.0)
def test_all_losses():
    df = pd.DataFrame({
        "RR Achieved": [-1, -0.5, -1]
    })
    result = calculate_metrics(df)
    assert result["Total Trades"] == 3
    assert result["Wins"] == 0
    assert result["Losses"] == 3
    assert np.isnan(result["Average Win"])
    assert result["Win Rate"] == pytest.approx(0.0)
def test_empty_dataframe():
    df = pd.DataFrame({
        "RR Achieved": []
    })
    result = calculate_metrics(df)
    assert result["Total Trades"] == 0
    assert np.isnan(result["Win Rate"])
    assert np.isnan(result["Expectancy"])