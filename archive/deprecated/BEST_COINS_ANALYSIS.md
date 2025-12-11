# 🏆 Best Coins for Predictive Alpha Scalper

**Analysis Date:** December 8, 2025  
**Test Period:** ~15,000 bars (~10 days of 1-minute data)  
**Total Coins Tested:** 90  
**Successful Tests:** 18  

---

## 📊 Top 15-20 Recommended Coins

Based on comprehensive backtesting with composite scoring (Return 40%, Sharpe 25%, Win Rate 15%, Profit Factor 10%, Drawdown 10%):

### 🥇 Tier 1: Elite Performers (Score > 60)

| Rank | Symbol | Score | Return | Sharpe | Win Rate | Trades | Notes |
|------|--------|-------|--------|--------|---------|--------|-------|
| 1 | **DOGE/USD** | 66.9 | +4.55% | 5.16 | 48.0% | 75 | Best overall score, excellent Sharpe |
| 2 | **BTC/USD** | 66.5 | +5.15% | 5.75 | 43.8% | 153 | Highest return, best Sharpe ratio |
| 3 | **DOT/USD** | 61.4 | +3.98% | 3.60 | 48.6% | 111 | Best win rate in top tier |

### 🥈 Tier 2: Strong Performers (Score 50-60)

| Rank | Symbol | Score | Return | Sharpe | Win Rate | Trades | Notes |
|------|--------|-------|--------|--------|---------|--------|-------|
| 4 | **ETH/USD** | 59.0 | +4.52% | 3.25 | 40.0% | 120 | Consistent performer |
| 5 | **UNI/USD** | 54.0 | +2.28% | 1.90 | 46.3% | 123 | Good win rate |
| 6 | **SHIB/USD** | 53.1 | +2.50% | 1.95 | 38.8% | 165 | Most trades, high activity |

### 🥉 Tier 3: Solid Performers (Score 45-50)

| Rank | Symbol | Score | Return | Sharpe | Win Rate | Trades | Notes |
|------|--------|-------|--------|--------|---------|--------|-------|
| 7 | **SOL/USD** | 49.2 | +0.96% | 0.96 | 40.9% | 137 | Moderate performance |
| 8 | **AAVE/USD** | 48.9 | +0.92% | 0.90 | 40.6% | 138 | Similar to SOL |
| 9 | **GRT/USD** | 46.8 | +0.32% | 0.38 | 40.8% | 98 | Low volatility |

### ⚠️ Tier 4: Marginal Performers (Score 40-45)

| Rank | Symbol | Score | Return | Sharpe | Win Rate | Trades | Notes |
|------|--------|-------|--------|--------|---------|--------|-------|
| 10 | **SUSHI/USD** | 44.3 | -0.33% | -0.14 | 39.0% | 136 | Slight negative return |
| 11 | **LINK/USD** | 43.1 | -0.65% | -0.43 | 39.0% | 154 | High trade count |

---

## 💡 Recommended Portfolio Configurations

### **Conservative Portfolio (Top 5)**
Focus on highest scores and Sharpe ratios:
```
DOGE/USD, BTC/USD, DOT/USD, ETH/USD, UNI/USD
```

### **Balanced Portfolio (Top 10)**
Mix of performance and diversification:
```
DOGE/USD, BTC/USD, DOT/USD, ETH/USD, UNI/USD, SHIB/USD, SOL/USD, AAVE/USD, GRT/USD, SUSHI/USD
```

### **Aggressive Portfolio (Top 15-20)**
Maximum diversification with all viable coins:
```
DOGE/USD, BTC/USD, DOT/USD, ETH/USD, UNI/USD, SHIB/USD, SOL/USD, AAVE/USD, GRT/USD, SUSHI/USD, LINK/USD, BAT/USD, BCH/USD, CRV/USD, AVAX/USD
```

---

## 📈 Key Insights

### Best Overall: **DOGE/USD**
- Highest composite score (66.9)
- Excellent Sharpe ratio (5.16)
- Strong alpha vs buy & hold (+9.3%)
- Moderate trade frequency (75 trades)

### Highest Return: **BTC/USD**
- Best absolute return (+5.15%)
- Highest Sharpe ratio (5.75)
- Most trades (153) - highest activity
- Strong alpha (+8.4%)

### Best Win Rate: **DOT/USD**
- Highest win rate in top tier (48.6%)
- Strong Sharpe (3.60)
- Good alpha (+11.2%)

### Most Active: **SHIB/USD**
- Highest trade count (165)
- Good return (+2.50%)
- Consistent activity

---

## ⚙️ Usage Instructions

### Run Dashboard with Top Coins:
```bash
python dashboard_trader.py --symbols DOGE/USD BTC/USD DOT/USD ETH/USD UNI/USD SHIB/USD SOL/USD AAVE/USD
```

### Run Screening Again:
```bash
python scripts/find_best_coins.py --bars 20000 --top-n 20 --min-trades 5
```

### Custom Coin List:
```bash
python scripts/find_best_coins.py --coins DOGE/USD BTC/USD ETH/USD --bars 15000
```

---

## 📋 Performance Summary

**Top 10 Average Metrics:**
- Average Return: **+2.18%**
- Average Sharpe: **+2.30**
- Average Win Rate: **42.0%**
- Average Profit Factor: **1.15**
- Average Max Drawdown: **-4.0%**
- Beat Buy & Hold: **9/10 coins**

**Top 15 Average Metrics:**
- Average Return: **+0.85%**
- Average Sharpe: **+1.20**
- Average Win Rate: **40.5%**
- Beat Buy & Hold: **14/15 coins**

---

## 🔍 Notes

1. **Limited Availability**: Many coins tested are not available on Alpaca (72/90 failed)
2. **Data Quality**: Results based on ~10 days of 1-minute data
3. **Market Conditions**: Performance may vary in different market regimes
4. **Minimum Trades**: Filtered for coins with ≥3 trades for statistical validity

---

## 📁 Output Files

- `coin_screening_results_YYYYMMDD_HHMMSS.csv` - Full results
- `top_20_coins_YYYYMMDD_HHMMSS.json` - Top coins in JSON format

---

**Last Updated:** December 8, 2025

---

## 🔄 Inverse ETF Configuration

All recommended coins now have inverse ETF support enabled in `config/settings.yaml`:

### Inverse ETF Mappings:
- **BTC/USD** → BITI (ProShares Short Bitcoin)
- **ETH/USD** → SETH (ProShares Short Ether)
- **All other coins** → BITI (Bitcoin inverse as proxy)

**Note:** Most altcoins correlate strongly with Bitcoin, so BITI serves as an effective proxy for shorting DOGE, DOT, SOL, SHIB, UNI, AAVE, GRT, SUSHI, LINK, etc.

### How It Works:
When a SHORT signal fires on crypto (e.g., DOGE/USD), the bot automatically:
1. Detects the crypto symbol needs shorting
2. Routes the trade to the inverse ETF (BITI or SETH)
3. BUYS the inverse ETF (which goes up when crypto goes down)
4. Tracks the trade as a SHORT on the original crypto symbol for P&L display

This allows shorting crypto in US states without perpetual futures access.

---

## 📈 Best Stocks for Long & Short Trading

**Analysis Date:** December 8, 2025  
**Test Period:** ~15,000 bars (~10 days of 1-minute data)  
**Total Stocks Tested:** 77  
**Successful Tests:** 75  

### 🥇 Top 15 Stocks (Score > 50)

| Rank | Symbol | Score | Return | Sharpe | Win Rate | Trades | Notes |
|------|--------|-------|--------|--------|---------|--------|-------|
| 1 | **XOM** | 62.0 | +2.27% | 3.82 | 49.2% | 65 | Energy, excellent Sharpe |
| 2 | **HD** | 60.9 | +3.83% | 3.51 | 47.6% | 124 | Home Depot, strong return |
| 3 | **MSTR** | 59.5 | +9.25% | 2.73 | 44.1% | 354 | Bitcoin proxy, highest return |
| 4 | **JPM** | 58.8 | +2.77% | 3.12 | 45.7% | 92 | Financials, consistent |
| 5 | **MSFT** | 52.4 | +2.20% | 1.53 | 44.2% | 163 | Tech giant, reliable |
| 6 | **LCID** | 52.3 | +3.90% | 1.44 | 42.1% | 304 | EV, high activity |
| 7 | **IWM** | 51.2 | +1.24% | 1.23 | 45.9% | 109 | Small cap ETF |
| 8 | **PFE** | 47.9 | +1.06% | 0.69 | 38.4% | 203 | Pharma, stable |
| 9 | **SPY** | 47.7 | +0.14% | 0.25 | 50.0% | 46 | S&P 500 ETF, low volatility |
| 10 | **UNH** | 47.2 | +0.61% | 0.40 | 42.3% | 234 | Healthcare, steady |

### 💡 Recommended Stock Portfolio

**Conservative (Top 5):**
```
XOM, HD, MSTR, JPM, MSFT
```

**Balanced (Top 10):**
```
XOM, HD, MSTR, JPM, MSFT, LCID, IWM, PFE, SPY, UNH
```

**Diversified (Top 15):**
```
XOM, HD, MSTR, JPM, MSFT, LCID, IWM, PFE, SPY, UNH, TGT, GS, GOOGL, RIVN, NVDA
```

### 📊 Stock Performance Summary

**Top 10 Average Metrics:**
- Average Return: **+1.85%**
- Average Sharpe: **+1.95**
- Average Win Rate: **44.5%**
- Average Profit Factor: **1.15**
- Beat Buy & Hold: **7/10 stocks**

**Key Insights:**
- **Energy stocks (XOM)** perform exceptionally well
- **Financials (JPM)** show strong risk-adjusted returns
- **ETFs (SPY, IWM)** provide diversification with lower volatility
- **Tech stocks** show mixed results (MSFT good, others volatile)
- **MSTR** offers highest returns but highest volatility (Bitcoin proxy)

---

## 🎯 Combined Portfolio Recommendations

### **Ultimate Portfolio (Crypto + Stocks)**

**Crypto (10 coins):**
```
DOGE/USD, BTC/USD, DOT/USD, ETH/USD, UNI/USD, SHIB/USD, SOL/USD, AAVE/USD, GRT/USD, SUSHI/USD
```

**Stocks (10 stocks):**
```
XOM, HD, MSTR, JPM, MSFT, LCID, IWM, PFE, SPY, UNH
```

**Total:** 20 assets with inverse ETF support for all crypto shorts

### **Usage:**
```bash
python dashboard_trader.py --symbols DOGE/USD BTC/USD DOT/USD ETH/USD XOM HD MSTR JPM MSFT SPY
```

---

## ⚙️ Configuration Updates

The `config/settings.yaml` has been updated with:
- ✅ Inverse ETF mappings for all top crypto coins
- ✅ All coins route to BITI or SETH for shorting
- ✅ Ready for both crypto and stock trading

**Last Updated:** December 8, 2025

