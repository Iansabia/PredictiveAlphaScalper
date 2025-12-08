# 🚀 Alpha Scalper - Aggressive MACD Trading Bot

An aggressive, high-frequency MACD-based scalping bot with beautiful terminal VFX and sound effects. Trades crypto and stocks 24/7 on Alpaca.

![Dashboard Preview](https://img.shields.io/badge/Status-Live-brightgreen)
![Python](https://img.shields.io/badge/Python-3.11+-blue)
![License](https://img.shields.io/badge/License-MIT-yellow)

## ✨ Features

### Trading Strategy
- **Aggressive MACD Scalping** - Enters on every bullish/bearish momentum shift
- **Quick Exits** - Takes profit on small gains or MACD reversals
- **300+ trades per 1000 bars** - Extremely active trading
- **65%+ win rate** on backtests
- **Long-only crypto** (BTC/USD, ETH/USD) - No shorting required
- **Long/Short stocks** - Full directional trading

### Visual Effects 🎨
- **Colorful ASCII Art** banner
- **Live Dashboard** with real-time stats
- **Green/Red boxes** for entries and exits
- **Sound effects** for wins, losses, and entries (macOS)
- **Persistent stats** - Win rate, P&L, best/worst trades

### Performance (Backtests)
| Asset | Trades | Win Rate | Return | Sharpe |
|-------|--------|----------|--------|--------|
| ETH/USD | 307 | 64.2% | +30.9% | 19.63 |
| BTC/USD | 301 | 65.4% | +1.6% | 2.23 |
| SPY | 294 | 65.0% | +12.6% | 10.67 |

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/alpha-scalper.git
cd alpha-scalper

# Install dependencies
pip install -r requirements.txt

# Set up Alpaca API keys
cp .env.example .env
# Edit .env with your Alpaca API keys
```

## 🚀 Quick Start
### Live / Paper Trading (Recommended)
The primary interface is the live dashboard.
```bash
# Cryptocurrency (24/7) - Multi-Symbol supported!
export PYTHONPATH=$PYTHONPATH:.
python dashboard_trader.py --symbols BTC/USD ETH/USD

# Stocks (Market Hours)
export PYTHONPATH=$PYTHONPATH:.
python dashboard_trader.py --symbols SPY TSLA NVDA
```

### Advanced Tools (`scripts/`)
We have moved optimization and backtesting tools to the `scripts/` directory.
To run them, use `python scripts/<script_name>.py` (ensure you are in the project root).
**Note:** You may need to set `PYTHONPATH=.` if running from root.
```bash
# 1. Bear Market Stress Test
export PYTHONPATH=.
python scripts/stress_test_bear.py

# 2. Bull Market Stress Test
python scripts/stress_test_bull.py

# 3. Monte Carlo Simulation
python scripts/monte_carlo_sim.py --symbol BTC/USD
```

### Legacy Runners
- `scripts/simple_runner.py`: Old CLI entry point.


## 📊 Dashboard

The live dashboard shows:
- **Current Position** - Entry price & unrealized P&L
- **Session Stats** - Total trades, win rate, avg P&L
- **Best/Worst Trade** - Track your extremes
- **Live Equity** - Real-time account balance

## 🎮 Controls

- `Ctrl+C` - Stop gracefully and see session summary
- Bot runs continuously, processing every 1-minute candle

## ⚙️ Configuration

Edit `config/settings.yaml` to customize:

```yaml
strategy:
  proximity_threshold: 0.01   # How close to MACD crossover
  stoch_oversold: 20         # Stochastic oversold level
  stoch_overbought: 80       # Stochastic overbought level

risk:
  atr_multiplier: 1.5        # Stop loss = 1.5 * ATR
  max_candles_open: 3        # Exit after 3 bars if losing
  risk_per_trade: 0.01       # Risk 1% per trade
  max_daily_loss: 0.03       # Stop trading after 3% daily loss
```

## 🧪 Testing

```bash
# Run all tests
pytest PredictiveAlphaScalper/tests/ -v

# 22 tests covering:
# - Kalman filter
# - Zero-lag MACD
# - Reverse MACD solver
# - Signal generation
# - Strategy logic
```

## 📈 Strategy Details

### Entry Signals
**LONG:**
- MACD histogram crosses above zero, OR
- MACD histogram rising (positive), OR  
- MACD line crosses above signal line

**SHORT (Stocks only):**
- MACD histogram crosses below zero, OR
- MACD histogram falling (negative), OR
- MACD line crosses below signal line

### Exit Signals
- **Quick Profit** - Exit on any profit after 1+ bars
- **MACD Reversal** - Exit when MACD turns against position
- **Time Stop** - Exit after 3 bars if no profit

### Indicators Used
- **Kalman Filter** - Noise reduction on price
- **Zero-Lag MACD** - Fast momentum detection
- **Bollinger Bands** - Volatility measurement
- **Stochastic** - Oversold/overbought levels
- **ATR** - Stop loss sizing
- **VWAP** - Trend filter (stocks only)

## 🔐 Security

- Never commit `.env` file
- Uses Alpaca paper trading by default
- Requires explicit confirmation for live trading

## 📝 License

MIT License - Trade at your own risk!

## ⚠️ Disclaimer

This bot is for educational purposes. Cryptocurrency and stock trading carries significant risk. Past performance does not guarantee future results. Always test thoroughly in paper trading before going live.

## 🤝 Contributing

Pull requests welcome! Feel free to:
- Add new indicators
- Improve entry/exit logic
- Add more visual effects
- Optimize performance

## 📧 Contact

Questions? Open an issue or reach out!

---

**Happy Trading!** 🎯💰
