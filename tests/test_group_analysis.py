import pandas as pd
import pytest
from src.group_analysis import analyze_by_group,clean_labels

@pytest.fixture
def sample_trades():
    return pd.DataFrame({
        "Setup": [
            "HNS", "EQ", "HNS, EQ", "HNS", "EQ, HNS"
        ],
        "Trendline": [
            "TL1", "TL2", "TL1", "TL1, TL2", "TL2"
        ],
        "Entry Type": [
            "DC", "DC", "Trendline Entry",
            "Trendline Entry", "Trendline Entry"
        ],
        "RR Achieved": [1, -1, 1, -0.5, 1]
    })

@pytest.fixture
def multi_group_trades():
    return pd.DataFrame({
        "Setup": ["HNS, EQ", "HNS", "EQ"],
        "Trendline": ["TL1, TL2", "TL1", "TL2"],
        "Entry Type": ["DC", "DC", "Trendline Entry"],
        "RR Achieved": [1, -1, 1]
    })

def test_setup_analysis(sample_trades):
    result = analyze_by_group(sample_trades, "Setup")

    assert len(result) == 2

    assert result.loc["HNS", "Total Trades"] == 4
    assert result.loc["HNS", "Wins"] == 3
    assert result.loc["HNS", "Win Rate"] == pytest.approx(0.75)
    assert result.loc["HNS", "Expectancy"] == pytest.approx(0.625)

    assert result.loc["EQ", "Total Trades"] == 3
    assert result.loc["EQ", "Wins"] == 2
    assert result.loc["EQ", "Win Rate"] == pytest.approx(2 / 3)
    assert result.loc["EQ", "Expectancy"] == pytest.approx(1 / 3)

def test_trendline_analysis(sample_trades):
    result = analyze_by_group(sample_trades, "Trendline")

    assert len(result) == 2

    assert result.loc["TL1", "Total Trades"] == 3
    assert result.loc["TL1", "Wins"] == 2
    assert result.loc["TL1", "Win Rate"] == pytest.approx(2 / 3)
    assert result.loc["TL1", "Expectancy"] == pytest.approx(0.5)

    assert result.loc["TL2", "Total Trades"] == 3
    assert result.loc["TL2", "Wins"] == 1
    assert result.loc["TL2", "Win Rate"] == pytest.approx(1 / 3)
    assert result.loc["TL2", "Expectancy"] == pytest.approx(-1 / 6)

def test_entrytype_analysis(sample_trades):
    result = analyze_by_group(sample_trades, "Entry Type")

    assert len(result) == 2

    assert result.loc["Trendline Entry", "Total Trades"] == 3
    assert result.loc["Trendline Entry", "Wins"] == 2
    assert result.loc["Trendline Entry", "Win Rate"] == pytest.approx(2 / 3)
    assert result.loc["Trendline Entry", "Expectancy"] == pytest.approx(0.5)

    assert result.loc["DC", "Total Trades"] == 2
    assert result.loc["DC", "Wins"] == 1
    assert result.loc["DC", "Win Rate"] == pytest.approx(0.5)
    assert result.loc["DC", "Expectancy"] == pytest.approx(0)
def test_clean_labels():
    labels = ["  HNS  ", "EQ", "HNS", "", "  EQ  ", "  "]
    cleaned = clean_labels(labels)
    assert cleaned == ["EQ", "HNS"]

def test_clean_labels_missing():
    result = clean_labels(None)
    assert result is None

def test_original_data_unchanged(sample_trades):
    original = sample_trades.copy()

    analyze_by_group(sample_trades, "Setup")

    pd.testing.assert_frame_equal(sample_trades, original)

def test_multi_group_analysis(multi_group_trades):
    result = analyze_by_group(
        multi_group_trades,
        ["Setup", "Trendline"]
    )

    assert len(result) == 4

    # Check MultiIndex
    assert result.index.names == ["Setup", "Trendline"]

    # HNS + TL1
    assert result.loc[("HNS", "TL1"), "Total Trades"] == 2
    assert result.loc[("HNS", "TL1"), "Wins"] == 1
    assert result.loc[("HNS", "TL1"), "Win Rate"] == pytest.approx(0.5)
    assert result.loc[("HNS", "TL1"), "Expectancy"] == pytest.approx(0)
    # HNS + TL2
    assert result.loc[("HNS", "TL2"), "Total Trades"] == 1
    assert result.loc[("HNS", "TL2"), "Wins"] == 1
    assert result.loc[("HNS", "TL2"), "Win Rate"] == pytest.approx(1)
    assert result.loc[("HNS", "TL2"), "Expectancy"] == pytest.approx(1)
    # EQ + TL1
    assert result.loc[("EQ", "TL1"), "Total Trades"] == 1
    assert result.loc[("EQ", "TL1"), "Wins"] == 1
    assert result.loc[("EQ", "TL1"), "Win Rate"] == pytest.approx(1)
    assert result.loc[("EQ", "TL1"), "Expectancy"] == pytest.approx(1)
    # EQ + TL2
    assert result.loc[("EQ", "TL2"), "Total Trades"] == 2
    assert result.loc[("EQ", "TL2"), "Wins"] == 2
    assert result.loc[("EQ", "TL2"), "Win Rate"] == pytest.approx(1)
    assert result.loc[("EQ", "TL2"), "Expectancy"] == pytest.approx(1)