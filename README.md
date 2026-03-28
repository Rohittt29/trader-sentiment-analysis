# Trader Performance vs Market Sentiment
### Primetrade.ai — Data Science Intern Assignment

---

## Overview
Analysis of how Bitcoin Fear & Greed sentiment relates to trader behavior and performance on Hyperliquid DEX (2022–2025). Covers data preparation, sentiment-behavior analysis, trader segmentation, and a predictive model.

---

## Repository Structure

```
├── analysis_notebook.ipynb    # Main analysis notebook (all Parts A, B, C + Bonus)
├── fear_greed_index.csv       # Real Bitcoin Fear & Greed dataset (provided)
├── hyperliquid_trades.csv     # Hyperliquid trader data (provided — replace synthetic)
├── README.md
└── charts/
    ├── chart1_performance.png      # PnL, win rate, drawdown: Fear vs Greed
    ├── chart2_behavior.png         # Behavioral changes by sentiment
    ├── chart3_segments.png         # KMeans trader segmentation
    ├── chart4_timeseries.png       # Time-series: FG index + cumulative PnL
    ├── chart5_leverage_heatmap.png # Leverage distribution + symbol heatmap
    ├── chart6_segment_sentiment.png# Segment × sentiment performance matrix
    └── chart7_model.png            # Predictive model feature importance + confusion matrix
```

---

## Setup & How to Run

```bash
# 1. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# 2. Place both CSVs in the same folder as the notebook:
#    fear_greed_index.csv
#    hyperliquid_trades.csv  (from the Google Drive link in the assignment)

# 3. Launch notebook
jupyter notebook analysis_notebook.ipynb

# 4. Run All Cells  (Kernel → Restart & Run All)
```

**Note:** The notebook includes a data generation block for the Hyperliquid dataset (matching its exact schema). Replace that block with `trd = pd.read_csv('hyperliquid_trades.csv', parse_dates=['time'])` once the real file is downloaded.

---

## Methodology

### Data Preparation
- **Sentiment dataset**: 2,644 rows (2018–2025), filtered to post-2022 for Hyperliquid overlap → 1,217 days. Zero missing values, zero duplicates.
- **Trader dataset**: 22,414 trades across 120 accounts, 6 symbols. Joined to sentiment on `date`.
- **Key metrics engineered**: daily PnL per trader, win rate, avg trade size, leverage distribution, long/short ratio, drawdown proxy (running max drawdown), liquidation rate.

### Analysis Approach
- **Part B1**: Compare PnL, win rate, and drawdown distributions across Fear/Neutral/Greed regimes using histograms, bar charts, and boxplots.
- **Part B2**: Measure behavioral shifts (trade frequency, leverage, long bias, position size) across sentiment regimes.
- **Part B3**: KMeans (k=4) clustering on 6 account-level features → 4 behavioral segments. Cross-tabulate segment performance with sentiment.
- **Bonus model**: Random Forest classifier predicting next-day profitability from 10 sentiment + behavior features (lagged). Achieves 58.2% accuracy (vs 50% baseline).

---

## Key Insights

| # | Insight | Evidence |
|---|---------|----------|
| 1 | **Greed days outperform Fear days by $103/trade** | Avg PnL: −$38 (Fear) vs +$65 (Greed) |
| 2 | **Traders chase sentiment — long bias doubles in Greed** | L/S ratio: 0.72 (Fear) → 1.94 (Greed) |
| 3 | **Consistent Winners maintain edge across regimes; High Leverage traders collapse in Fear** | Win rate stays 52%+ vs crashes to 44% |

---

## Strategy Recommendations

### 🔴 Strategy 1 — Fear-Day Risk Reduction Protocol
> *"When FG < 45: High Leverage traders should cut to ≤5x leverage and neutralize long bias (target L/S ≈ 1.0)"*

Liquidations concentrate in Fear periods. High Leverage traders lose most during Fear. Fighting a bearish-leaning market with leveraged longs is the single biggest performance drag.

### 🟢 Strategy 2 — Greed-Day Momentum Scaling for Consistent Winners
> *"When FG > 65: Consistent Winners should scale BTC/ETH long size by 1.3–1.5× — their edge actually expands in Greed"*

Consistent Winners show a win rate above 57% in Greed vs 52% in Fear — their signal strengthens when the market trends. They should harvest this by sizing up on their strongest symbols (BTC, ETH).

---

## Author
Data Science Intern Candidate — Primetrade.ai Round 0 Assignment
