# Trading Performance Analyzer

A Python research framework for evaluating discretionary trading strategies, quantifying statistical uncertainty, and investigating backtest-to-live performance differences.

This project analyzes **556 backtested and live trade records across Bitcoin (BTC) and Gold (XAU)** using performance metrics, risk analysis, statistical inference, moving block bootstrap, and additive performance attribution.

## 1. Research Motivation

The project originated from a practical trading problem: observed live trading performance, particularly in BTC, was weaker than historical backtesting results.

Rather than relying solely on win rate or profitability, this research investigates:

- How do backtested and live trading outcomes differ across BTC and XAU?
- Which setups, trendlines, and entry types are associated with different performance outcomes?
- How stable is trading performance over time, and how uncertain are the estimated trading edges?
- Are observed performance differences statistically distinguishable from zero?
- How sensitive are these conclusions to different bootstrap block sizes?
- How much of the observed performance gap can be attributed to changes in trade composition and category-level performance?

## 2. Dataset

The data consists of manually recorded backtested and live trades from a discretionary strategy based on support and resistance levels, trendlines, directional bias, and entry conditions.

Historical backtesting was conducted manually using TradingView Bar Replay, applying the same underlying trading rules used in live execution.

| Instrument | Backtest | Live | Total |
|---|---:|---:|---:|
| BTC | 228 | 148 | 376 |
| XAU | 109 | 71 | 180 |
| **Total** | **337** | **219** | **556** |

The main variables include trade date, trading direction, setup, trendline, entry type, and recorded trade outcome (`RR Achieved`), expressed in R units.

All reported performance represents **gross trade outcomes before transaction costs**. Trading fees, slippage, and funding costs are not included. R-based cumulative performance is not equivalent to a verified net account equity curve.

The original trade-level datasets are private. Aggregated research results, visualizations, analytical modules, and synthetic-data unit tests are available in this repository.

## 3. Key Findings

### 3.1. BTC showed a substantial observed backtest-to-live performance decline

| Dataset | Trades | Win Rate | Gross Expectancy (R/trade) |
|---|---:|---:|---:|
| BTC Backtest | 228 | 60.53% | 0.2168 |
| BTC Live | 148 | 52.70% | 0.0608 |
| XAU Backtest | 109 | 55.96% | 0.1193 |
| XAU Live | 71 | 56.34% | 0.1268 |

BTC's observed win rate declined by approximately 7.82 percentage points, while its expectancy decreased by 0.1560R per trade (approximately 72% relative to the backtest).

XAU exhibited similar aggregate backtested and live performance. This descriptive similarity does not establish statistical equivalence or stability of individual trading configurations.

![BTC backtest versus live performance](figures/overall/btc_backtest_vs_btc_live_overall.png)

### 3.2. Evidence of positive expectancy was limited

Individual 95% expectancy confidence intervals were estimated through percentile bootstrap resampling.

| Dataset | Expectancy | 95% CI Lower | 95% CI Upper |
|---|---:|---:|---:|
| BTC Backtest | 0.2168 | 0.0907 | 0.3416 |
| BTC Live | 0.0608 | -0.1041 | 0.2284 |
| XAU Backtest | 0.1193 | -0.0642 | 0.3028 |
| XAU Live | 0.1268 | -0.0986 | 0.3521 |

Although all four datasets exhibited positive observed gross expectancy, only BTC Backtest produced an individual interval entirely above zero.

The live datasets therefore do not provide sufficient statistical evidence of positive underlying gross expectancy at the selected confidence level under the bootstrap assumptions. Whether either strategy is profitable after transaction costs remains unverified.

![Overall expectancy confidence intervals](figures/statistics/overall_expectancy_ci.png)

### 3.3. Direct backtest-to-live differences were statistically inconclusive

| Instrument | Live − Backtest Win Rate | Live − Backtest Expectancy |
|---|---:|---:|
| BTC | -7.82 percentage points | -0.1560 R/trade |
| XAU | +0.37 percentage points | +0.0075 R/trade |

The direct difference confidence intervals obtained using the Newcombe-Wilson method, Welch's t procedure, and moving block bootstrap all included zero at the 95% confidence level, for both instruments and both performance metrics.

BTC's observed deterioration is therefore economically relevant as a research problem, but the analysis does not establish a statistically significant backtest-to-live difference under the methods applied. This does not establish that the two underlying performances are equal.

![Backtest-to-live difference confidence intervals](figures/statistics/performance_difference_ci.png)

### 3.4. Main confidence interval conclusions were robust to tested block sizes

Moving block bootstrap was implemented using block sizes of 1, 3, 5, and 10 trades.

BTC Backtest retained a positive lower expectancy confidence bound across the tested block sizes, whereas the other three datasets retained intervals containing zero. Direct backtest-to-live difference intervals also continued to include zero.

The XAU expectancy intervals were generally more sensitive to the block length than the BTC intervals, particularly in live trading.

This is a sensitivity check under the tested resampling assumptions, not proof that the results are robust to all forms of temporal dependence or changing market regimes.

[View block-size sensitivity analysis](figures/statistics/overall_blocksize_expectancy_ci.png) · [View confidence interval width sensitivity](figures/statistics/overall_blocksize_sensitivity_analysis.png)

### 3.5. Category-level performance changes were the largest negative component of BTC's observed gap

Under a backtest-reference decomposition, the performance effect was the largest negative component across setup, trendline, entry type, and direction.

| Classification | Composition | Performance | Interaction | Entry | Exit |
|---|---:|---:|---:|---:|---:|
| Setup | +0.019 | -0.209 | +0.047 | 0.000 | -0.013 |
| Trendline | +0.008 | -0.191 | +0.027 | 0.000 | 0.000 |
| Entry Type | +0.016 | -0.129 | -0.042 | 0.000 | 0.000 |
| Direction | -0.002 | -0.182 | +0.028 | 0.000 | 0.000 |

All effects are in R per trade; values are rounded for presentation. Each classification independently reconciles with the same aggregate BTC expectancy gap. Effects across classifications must not be added together.

The findings suggest that changes in trade composition alone are insufficient to account for the observed BTC deterioration under this attribution convention. EQ (-0.113R) and Classic CC (-0.048R) were the largest negative setup-level contributors, identifying categories for further investigation.

![BTC expectancy gap decomposition](figures/decomposition/btc_expectancy_gap_decomposition.png)

![BTC setup expectancy contribution](figures/decomposition/btc_Setup_expectancy_contribution.png)

### 3.6. Similar aggregate XAU performance concealed offsetting category-level changes

Despite XAU's small aggregate expectancy increase of approximately 0.0075R per trade, its trendline-based decomposition contained a negative composition effect (-0.103R), a negative performance effect (-0.024R), and a positive interaction effect (+0.135R).

![XAU expectancy gap decomposition](figures/decomposition/xau_expectancy_gap_decomposition.png)

Additional cross-market observations include:

- Trendline Type 1 contributed negatively to the observed gap in both instruments.
- Trendline Type 3 contributed positively in both instruments.
- Type 2 and the EQ setup displayed opposite contribution directions across BTC and XAU.

These descriptive contributions are not standalone measures of category profitability, independent signal effects, or evidence of causal relationships. They provide hypotheses for further research and out-of-sample validation.

[View all performance attribution figures](figures/decomposition/)

## 4. Research Methodology

### 4.1. Data Processing and Performance Analysis

The analysis pipeline merges historical trading records, standardizes category labels, checks for missing values and duplicate records, and preserves multi-label classifications.

Core metrics include:

- Trade counts, win rate, and breakeven counts
- Average win and average loss
- Payoff ratio and profit factor
- Expectancy and cumulative R

Group analysis supports individual categories and combinations of setups and trendlines. In descriptive multi-label analysis, a trade with multiple labels is included in every applicable category.

[View group comparisons](figures/group/) · [View setup–trendline heatmaps](figures/heatmap/)

### 4.2. Risk and Temporal Performance

Risk analysis evaluates trade-sequence cumulative R, drawdowns, maximum winning and losing streaks, rolling win rate, and rolling expectancy.

![BTC cumulative R and drawdown analysis](figures/risk/btc_backtest_vs_btc_live_equity.png)

[View rolling performance](figures/risk/btc_backtest_vs_btc_live_rolling.png) · [View all risk figures](figures/risk/)

### 4.3. Statistical Inference and Robustness

| Method | Purpose |
|---|---|
| Wilson score interval | Estimate confidence intervals for win rate |
| Percentile bootstrap | Estimate confidence intervals for mean expectancy |
| Two-proportion Z-test | Test differences in win rates |
| Newcombe-Wilson interval | Estimate confidence intervals for win rate differences |
| Welch's t-test and interval | Compare mean expectancy without assuming equal variances |
| Moving block bootstrap | Preserve short-range trade dependence within sampled blocks |
| Moving block bootstrap difference interval | Estimate performance gaps under alternative within-sample dependence assumptions |

Bootstrap analyses use repeated resampling (10,000 draws in the reported analyses), with fixed random seeds for reproducibility. Block-size sensitivity is evaluated at 1, 3, 5, and 10 trades; block size 1 corresponds to ordinary trade-level resampling.

Moving block bootstrap samples overlapping consecutive-trade blocks with replacement, concatenates the sampled blocks, and truncates to the original sample size. For performance differences, the two datasets are resampled separately.

### 4.4. Additive Performance Gap Decomposition

Aggregate expectancy can be expressed as a weighted sum of category-level expectancy:

$$
E = \sum_i w_i e_i
$$

Here, $w_i$ denotes the category's share of total trade weight and $e_i$ denotes its weighted mean trade outcome.

For a category observed in both backtest (A) and live (B), its contribution difference is:

$$
\Delta C_i = w_{B,i}e_{B,i} - w_{A,i}e_{A,i}.
$$

Let $\Delta w_i = w_{B,i}-w_{A,i}$ and $\Delta e_i=e_{B,i}-e_{A,i}$. With backtest as the reference, the difference is decomposed as follows:

| Effect | Formula | Applicable Categories |
|---|---|---|
| Composition | $\Delta w_i e_{A,i}$ | Observed in both |
| Performance | $w_{A,i}\Delta e_i$ | Observed in both |
| Interaction | $\Delta w_i\Delta e_i$ | Observed in both |
| Entry | $w_{B,i}e_{B,i}$ | Observed only in live |
| Exit | $-w_{A,i}e_{A,i}$ | Observed only in backtest |

Entry and exit refer to category presence in the samples, not necessarily deliberate strategy changes. Missing category performance is not imputed as zero.

For multi-label categories, attribution uses fractional weighting: a trade with $k$ labels assigns a weight of $1/k$ to each label. This preserves total trade weight and prevents double counting. Unlike the descriptive group analysis, fractional category-level expectancy is calculated using these weights.

The five effects add to the overall live-minus-backtest difference. The same framework supports win rate by replacing trade outcomes with binary win indicators.

## 5. Repository Structure

```text
trading-performance-analyzer/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_performance_analysis.ipynb
│   ├── 03_risk_analysis.ipynb
│   ├── 04_statistical_analysis.ipynb
│   └── 05_performance_gap_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── metrics.py
│   ├── group_analysis.py
│   ├── comparison.py
│   ├── risk.py
│   ├── statistics.py
│   ├── decomposition.py
│   └── visualization.py
├── tests/
│   ├── test_metrics.py
│   ├── test_group_analysis.py
│   ├── test_comparison.py
│   ├── test_risk.py
│   ├── test_statistics.py
│   └── test_decomposition.py
├── figures/
│   ├── overall/
│   ├── group/
│   ├── heatmap/
│   ├── risk/
│   ├── statistics/
│   └── decomposition/
├── requirements.txt
├── .gitignore
└── README.md
```

The project separates exploratory notebooks from reusable analytical modules, with unit tests for core calculations and reconciliation.

## 6. Installation and Usage

```bash
git clone https://github.com/kerry-0914/trading-performance-analyzer.git
cd trading-performance-analyzer

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
```

Open the notebooks in a Jupyter-compatible environment, such as VS Code or Jupyter Notebook, and select the project's virtual environment.

The notebooks are organized in research order, from data exploration to attribution. Full reproduction of the reported empirical results requires the private source data and is not currently possible from the public repository alone.

The published figures can be inspected without the datasets. Reusable analytical modules and synthetic-data unit tests can be run independently of the private trade records.

## 7. Testing

Run the unit test suite from the project root:

```bash
python -m pytest -v
```

The tests cover performance calculations, group analysis, dataset comparison, risk metrics, statistical inference, bootstrap reproducibility, fractional weighting, category presence and absence, and decomposition reconciliation.

Unit tests verify selected computational properties and expected outputs. They do not establish the validity of statistical assumptions or trading profitability.

## 8. Research Limitations

- **Sample size and statistical power:** Category-level sample sizes can be small. Failure to detect a difference does not establish that no meaningful difference exists.
- **Transaction costs:** Fees, slippage, and funding costs are excluded, so reported gross expectancy is not net profitability.
- **Backtesting bias:** Manual Bar Replay preserves a sequential review process but cannot eliminate subjective selection, hindsight, or strategy-development bias.
- **Market regimes:** Backtested and live samples may reflect different market conditions. Differences cannot automatically be attributed to execution quality or strategy deterioration.
- **Dependence and non-stationarity:** Conventional tests assume independent observations and appropriate sampling distributions. Block bootstrap preserves local within-sample dependence but cannot eliminate non-stationarity or account for arbitrary cross-sample dependence.
- **Exploratory comparisons:** Multiple subgroup comparisons can increase false discovery risk. The category-level findings are exploratory and have not been independently validated.
- **Attribution convention:** The decomposition depends on the backtest reference and equal fractional label weighting. It is an accounting identity, not causal inference. Effective trade weights are not independent statistical sample sizes.
- **Reproducibility:** Private source records limit external reproduction of empirical findings. The public analytical code and unit tests can be evaluated independently.

## 9. Future Research

- Extend analysis to net performance after transaction costs and execution slippage.
- Explore market-regime segmentation and time-dependent changes in strategy performance.
- Quantify minimum detectable effects and statistical power for prospective data collection.
- Apply multiple-comparison controls and validate selected categories on independent out-of-sample data.
- Provide a synthetic trade-log example and a reproducible reporting workflow.

## Technical Stack

Python · pandas · NumPy · SciPy · Matplotlib · Seaborn · Jupyter · pytest · Git
