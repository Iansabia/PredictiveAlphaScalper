# PredictiveAlpha Scalper

**Next-Generation Neural Quantitative Trading System**

A production-ready algorithmic trading platform combining cutting-edge deep learning research with proven quantitative strategies. Features a multi-model neural ensemble (VAR-NN, Transformers, RL) for predictive alpha generation.

---

## Neural Alpha Engine

The core innovation of this system is the **Neural Alpha Engine** - a multi-model ensemble combining 5 research-backed components:

| Component | Architecture | Research Basis |
|-----------|--------------|----------------|
| **Neural OFI Predictor** | VAR-NN Hybrid | [arxiv.org/abs/2411.08382](https://arxiv.org/abs/2411.08382) |
| **LOB Transformer** | LiT Architecture | Frontiers AI 2025 |
| **ADDM Drift Detector** | Adaptive DDM | QuantInsti Algorithm |
| **PPO Position Sizer** | Reinforcement Learning | OpenAI PPO |
| **FinBERT Sentiment** | Transformer NLP | ProsusAI/finbert |

### How It Works

```
Market Data (Quotes/Trades)
        │
        ▼
┌───────────────────────────────────────────────────────┐
│              NEURAL ALPHA ENGINE                       │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐   │
│  │ OFI VAR-NN  │  │    LOB      │  │  FinBERT    │   │
│  │  Predictor  │  │ Transformer │  │  Sentiment  │   │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘   │
│         │                │                │          │
│         └────────────────┼────────────────┘          │
│                          ▼                           │
│              ┌───────────────────┐                   │
│              │  Signal Ensemble  │◄── ADDM Drift    │
│              │   (Weighted Avg)  │    Detection     │
│              └─────────┬─────────┘                   │
│                        │                             │
│                        ▼                             │
│              ┌───────────────────┐                   │
│              │  PPO Position     │                   │
│              │     Sizer         │                   │
│              └─────────┬─────────┘                   │
└────────────────────────┼─────────────────────────────┘
                         │
                         ▼
                   Trading Signal
              (Direction + Position Size)
```

---

## Trading Strategies

### 9 Live Trading Models

| Model | Type | Market | Hours | Exchange |
|-------|------|--------|-------|----------|
| `live_quant_hft.py` | HFT Scalping | Stocks | Market Hours | Alpaca |
| `live_crypto_hft.py` | HFT Scalping | Crypto | 24/7 | Alpaca |
| `live_options_scalper.py` | Options Scalping | Stocks | Market Hours | Alpaca |
| `live_crypto_options.py` | IV Surface Arb | Crypto Options | 24/7 | Deribit |
| `live_options_hft.py` | Options HFT Scalping | Crypto Options | 24/7 | Deribit |
| `run_alpha_engine.py` | Vol Selling (Straddles) | Crypto Options | 24/7 | Deribit |
| `live_funding_arb.py` | Funding Rate Arb | Crypto Perps | 24/7 | Deribit |
| `live_crypto_swing.py` | Swing Trading | Crypto | 24/7 | Alpaca |
| `live_stock_swing.py` | Swing Trading | Stocks | Market Hours | Alpaca |

### Strategy Features

All strategies include:
- **Neural Alpha Engine** - Deep learning signal generation
- **ML Adaptive Engine** - Real-time gradient boosting adaptation
- **Adaptive Monitor** - Rule-based parameter tuning
- **Rich Dashboard** - Terminal UI with live metrics
- **Graceful Shutdown** - Clean position handling on exit

### Deribit Options Traders

Three specialized Deribit options trading strategies:

#### 1. Alpha Profit Engine (`run_alpha_engine.py`)
Vol selling strategy targeting 0.5%+ daily returns via short straddles:
- **Short Straddles** - Sell ATM call + put to collect theta
- **Delta Hedging** - Auto-hedge with perpetuals when delta > 0.3
- **Real-time Streaming** - WebSocket P&L updates
- **Greeks Dashboard** - Live delta, theta, gamma, vega display
- **15-minute Scans** - Checks for new opportunities periodically

```bash
python scripts/run_alpha_engine.py           # Paper trading
python scripts/run_alpha_engine.py --live    # Live trading on testnet
```

#### 2. HFT Options Scalping (`live_options_hft.py`)
Fast options scalping with multiple strategies:
- **IV Mean Reversion** - Fade IV spikes > 2 std from mean
- **Gamma Scalping** - Trade gamma with delta hedging
- **Momentum Calls/Puts** - Trend-following options plays
- **0DTE Scalping** - Same-day expiry premium capture
- **Real-time Streaming** - Live P&L and Greeks updates
- **1-minute Scans** - Rapid opportunity detection

```bash
python scripts/models/live_options_hft.py           # Paper trading
python scripts/models/live_options_hft.py --live    # Live trading
```

#### 3. Crypto Options IV Arb (`live_crypto_options.py`)
IV surface arbitrage strategy:
- **GARCH Volatility Forecasting** - Predicts future realized volatility
- **IV Surface Analysis** - Detects mispriced options vs model IV
- **DVOL Tracking** - Monitors crypto VIX for regime detection
- **Delta Hedging** - Market-neutral exposure via perpetuals
- **Greek Limits** - Position sizing by delta, gamma, vega exposure

### Funding Rate Arbitrage

The `live_funding_arb.py` model captures crypto funding rates:
- **Basis Monitoring** - Tracks spot/perp price differential
- **Cross-Exchange Arb** - Finds best funding rates across venues
- **Risk Controls** - Position limits and liquidation buffers
- **Auto-Rebalancing** - Maintains delta-neutral hedge

---

## Quick Start

### 1. Installation

```bash
# Clone repository
git clone https://github.com/yourusername/PredictiveAlphaScalper.git
cd PredictiveAlphaScalper

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Create a `.env` file:

```bash
# Alpaca (Stocks, Stock Options, Crypto HFT)
ALPACA_API_KEY=your_api_key
ALPACA_SECRET_KEY=your_secret_key
ALPACA_PAPER=true  # Set to false for live trading

# Deribit (Crypto Options - Optional)
DERIBIT_API_KEY=your_deribit_key
DERIBIT_API_SECRET=your_deribit_secret
DERIBIT_TESTNET=true  # Set to false for live trading
```

### 3. Train Neural Models (Optional)

Models come pre-trained, but you can retrain:

```bash
python scripts/training/train_neural_models.py
```

### 4. Run a Strategy

```bash
# Activate environment
source venv/bin/activate

# Alpaca Strategies
python scripts/models/live_crypto_hft.py       # 24/7 Crypto HFT
python scripts/models/live_quant_hft.py        # Stock HFT
python scripts/models/live_options_scalper.py  # Options Scalping
python scripts/models/live_crypto_swing.py     # Crypto Swing
python scripts/models/live_stock_swing.py      # Stock Swing

# Deribit Options Strategies (Real-time Streaming)
python scripts/run_alpha_engine.py             # Vol Selling (Short Straddles)
python scripts/models/live_options_hft.py      # Options HFT Scalping
python scripts/models/live_crypto_options.py   # IV Surface Arb
python scripts/models/live_funding_arb.py      # Funding Rate Arb

# Add --live flag for live trading (default is paper)
python scripts/run_alpha_engine.py --live
python scripts/models/live_options_hft.py --live
```

---

## Project Structure

```
PredictiveAlphaScalper/
├── src/
│   ├── alpha_trader/           # Core trading engine
│   │   ├── neural_alpha_engine.py   # Neural ensemble (VAR-NN, Transformer, PPO)
│   │   ├── neural_models.py         # PyTorch model definitions
│   │   ├── ml_adaptive_engine.py    # Real-time ML adaptation
│   │   ├── adaptive_monitor.py      # Rule-based parameter tuning
│   │   ├── garch_model.py           # GARCH volatility forecasting
│   │   ├── dvol_tracker.py          # Crypto VIX (DVOL) monitoring
│   │   ├── vol_surface.py           # IV surface analysis
│   │   ├── news_client.py           # Alpaca News API client
│   │   ├── dashboard.py             # Rich terminal dashboard
│   │   ├── risk_controls.py         # Position/risk management
│   │   ├── execution.py             # Order execution
│   │   ├── stream.py                # WebSocket data streaming
│   │   └── ui.py                    # Terminal UI components
│   │
│   ├── trading/                # Exchange integrations
│   │   └── deribit_client.py        # Deribit API client (options)
│
├── scripts/
│   ├── run_alpha_engine.py         # Vol selling (short straddles)
│   ├── models/                 # Live trading scripts
│   │   ├── live_quant_hft.py
│   │   ├── live_crypto_hft.py
│   │   ├── live_options_scalper.py
│   │   ├── live_options_hft.py     # Deribit HFT options scalping
│   │   ├── live_crypto_options.py  # Deribit options IV arb
│   │   ├── live_funding_arb.py     # Funding rate arbitrage
│   │   ├── live_crypto_swing.py
│   │   └── live_stock_swing.py
│   ├── optimization/           # Parameter optimization
│   └── training/               # Model training scripts
│
├── optimized_params/           # Strategy parameters (JSON)
├── trained_models/             # Saved neural model weights
├── ml_models/                  # ML adaptive engine models
├── configs/                    # Configuration files
├── tests/                      # Test suite
├── docs/                       # Documentation
└── archive/                    # Legacy/experimental code
```

---

## Neural Model Details

### 1. Neural OFI Predictor (VAR-NN)

Predicts Order Flow Imbalance 50-100ms ahead using a Vector Autoregression Neural Network hybrid.

```python
# Architecture
Input: [OFI history, spread, volatility, momentum]
Hidden: LSTM(64) + Linear(32)
Output: Next OFI prediction
```

### 2. LOB Transformer (LiT)

Limit Order Book pattern recognition using attention mechanisms.

```python
# Architecture
Input: [bid_prices, ask_prices, bid_sizes, ask_sizes] x 10 levels
Encoder: 2-layer Transformer (d=64, heads=4)
Output: Direction probability
```

### 3. PPO Position Sizer

Reinforcement learning agent for dynamic position sizing.

```python
# Environment
State: [price_change, volatility, win_rate, pnl, position]
Action: Position size multiplier (0.25x to 2.0x)
Reward: Risk-adjusted returns
```

### 4. FinBERT Sentiment

Real-time news sentiment analysis using ProsusAI/finbert.

```python
# Pipeline
News Headlines (Alpaca API) → FinBERT → Sentiment Score [-1, +1]
```

### 5. ADDM Drift Detector

Detects market regime changes in real-time.

```python
# Algorithm
Monitor prediction accuracy → Detect distribution drift
Trigger: Warning (potential drift) or Drift (regime change)
```

---

## Adaptive Systems

### ML Adaptive Engine

Real-time gradient boosting that learns from recent trades:

- Updates after every trade
- Features: volatility, spread, momentum, time-of-day
- Targets: trade success, optimal position size
- Auto-adjusts signal thresholds based on recent performance

### Adaptive Monitor

Rule-based parameter adjustment:

- Tightens stops during high volatility
- Reduces position size after losses
- Loosens parameters during winning streaks
- Monitors regime changes via ADDM

---

## Optimization

### Parameter Optimization

```bash
# Optimize any strategy
python scripts/optimization/optimize_crypto_hft.py
python scripts/optimization/optimize_stock_hft.py
python scripts/optimization/optimize_options_scalper.py
python scripts/optimization/optimize_crypto_swing.py
python scripts/optimization/optimize_stock_swing.py
```

Optimized parameters are saved to `optimized_params/` and auto-loaded by live models.

---

## Risk Management

| Control | Description |
|---------|-------------|
| Position Sizing | Dynamic via PPO agent |
| Stop Losses | Hard stops on all positions |
| Trailing Stops | Lock in profits automatically |
| Max Hold Time | Exit stale positions |
| Max Positions | Limit concurrent exposure |
| Cooldown | Prevent overtrading after losses |
| Circuit Breaker | Halt trading on drawdown limits |

---

## Requirements

- Python 3.10+
- PyTorch 2.0+
- Alpaca Trading Account (paper or live)
- GPU optional (CPU works fine)

### Key Dependencies

```
torch>=2.0.0
transformers>=4.30.0
stable-baselines3>=2.0.0
lightgbm>=4.0.0
alpaca-py>=0.13.0
rich>=13.0.0
loguru>=0.7.0
```

---

## Dashboard

The system includes a Rich terminal dashboard showing:

```
╭────────────────── ALPHA SCALPER ──────────────────╮
│  Strategy: crypto_hft     │  Status: RUNNING      │
├───────────────────────────┼───────────────────────┤
│  P&L: +$127.45            │  Win Rate: 62.5%      │
│  Trades: 16               │  Positions: 2         │
├───────────────────────────┴───────────────────────┤
│  Neural Signal: 0.73 (BULLISH)                    │
│  OFI Prediction: +0.0023                          │
│  Sentiment: 0.45 (Positive)                       │
│  Drift Status: Stable                             │
╰───────────────────────────────────────────────────╯
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Training Models

```bash
# Train all neural models
python scripts/training/train_neural_models.py

# Models saved to trained_models/
```

---

## Disclaimer

This software is for educational and research purposes. Trading involves substantial risk of loss. Past performance does not guarantee future results. Always use paper trading first and never trade with money you cannot afford to lose.

---

## License

MIT License

---

## Acknowledgments

Research papers and projects that inspired this system:
- [Order Flow Imbalance Prediction](https://arxiv.org/abs/2411.08382)
- [Limit Order Book Transformers](https://www.frontiersin.org/journals/artificial-intelligence)
- [Proximal Policy Optimization](https://openai.com/research/openai-baselines-ppo)
- [FinBERT](https://huggingface.co/ProsusAI/finbert)
- [ADDM Algorithm](https://quantinsti.com)
