import pandas as pd
import pytest

from src.group_analysis import calculate_group_weights
from src.decomposition import decompose_performance_gap

def test_fractional_weighting():

    df = pd.DataFrame({
        "Setup": ["EQ", "HNS", "EQ, HNS"],
        "RR Achieved": [1, -1, 1]
    })

    summary = calculate_group_weights(
        df,
        column="Setup",
        metric="Expectancy"
    )

    assert summary.loc["EQ", "Effective_Trades"] == pytest.approx(1.5)

    assert summary.loc["HNS", "Effective_Trades"] == pytest.approx(1.5)

    assert summary["Effective_Trades"].sum() == pytest.approx(len(df))

    assert summary["Weight"].sum() == pytest.approx(1)

    assert (
        summary["Weight"] * summary["Expectancy"]
    ).sum() == pytest.approx(df["RR Achieved"].mean())

def test_decomposition_effects():

    df_a = pd.DataFrame({
        "Setup": ["EQ", "EQ", "BO", "BO"],
        "RR Achieved": [1, 1, -1, -1]
    })

    df_b = pd.DataFrame({
        "Setup": ["EQ", "QM", "QM", "QM"],
        "RR Achieved": [-1, 1, 1, 1]
    })

    summary = decompose_performance_gap(
        df_a,
        df_b,
        column="Setup",
        metric="Expectancy"
    )

    assert summary.loc["EQ", "Composition Effect"] == pytest.approx(-0.25)

    assert summary.loc["EQ", "Performance Effect"] == pytest.approx(-1.0)

    assert summary.loc["EQ", "Interaction Effect"] == pytest.approx(0.5)

    assert summary.loc["QM", "Entry Effect"] == pytest.approx(0.75)

    assert summary.loc["BO", "Exit Effect"] == pytest.approx(0.5)

@pytest.mark.parametrize(
"metric",
["Win Rate", "Expectancy"]
)
def test_decomposition_reconciliation(metric):

    df_a = pd.DataFrame({
        "Setup": ["EQ", "EQ, HNS", "BO", "HNS"],
        "RR Achieved": [1, 1, -1, -1]
    })

    df_b = pd.DataFrame({
        "Setup": ["EQ", "QM", "HNS, EQ", "HNS"],
        "RR Achieved": [-1, 1, 1, 1]
    })

    summary = decompose_performance_gap(
        df_a,
        df_b,
        column="Setup",
        metric=metric
    )

    if metric == "Win Rate":

        actual_difference = (
            (df_b["RR Achieved"] > 0).mean()
            - (df_a["RR Achieved"] > 0).mean()
        )

    else:

        actual_difference = (
            df_b["RR Achieved"].mean()
            - df_a["RR Achieved"].mean()
        )

    assert summary["Total Effect"].sum() == pytest.approx(
        actual_difference
    )