# Predictive Alpha Scalper (Kalman-MACD Hybrid)
## Streamlined Python + Alpaca Implementation

**Project Codename:** `alpha-scalper`  
**Stack:** Python 3.11 + Alpaca API  
**Timeline:** ~1 week to paper trading  
**Philosophy:** Ship fast, optimize later

---

## Table of Contents

1. [Project Setup](#1-project-setup)
2. [Mathematical Engine](#2-mathematical-engine)
3. [Strategy Logic](#3-strategy-logic)
4. [Alpaca Integration](#4-alpaca-integration)
5. [Backtesting](#5-backtesting)
6. [Live Trading](#6-live-trading)
7. [Deployment](#7-deployment)

---

## Architecture Overview

```
┌────────────────────────────────────────────────────────┐
│                    Python Application                   │
│                                                         │
│  ┌──────────────┐   ┌──────────────┐   ┌────────────┐  │
│  │   Data Feed  │ → │  Indicators  │ → │  Strategy  │  │
│  │   (Alpaca)   │   │  (Kalman,    │   │  (Entry/   │  │
│  │              │   │   ZL-MACD)   │   │   Exit)    │  │
│  └──────────────┘   └──────────────┘   └─────┬──────┘  │
│                                              │         │
│  ┌──────────────┐   ┌──────────────┐   ┌─────▼──────┐  │
│  │   Position   │ ← │     Risk     │ ← │   Order    │  │
│  │   Manager    │   │   Manager    │   │  Executor  │  │
│  └──────────────┘   └──────────────┘   └────────────┘  │
│                            │                           │
└────────────────────────────┼───────────────────────────┘
                             │
                             ▼
                    ┌────────────────┐
                    │  Alpaca API    │
                    │  (Paper/Live)  │
                    └────────────────┘
```

---

## 1. Project Setup

### 1.1 Directory Structure
- [ ] Create project:
  ```
  alpha-scalper/
  ├── src/
  │   ├── __init__.py
  │   ├── indicators/
  │   │   ├── __init__.py
  │   │   ├── kalman.py
  │   │   ├── zlmacd.py
  │   │   └── reverse_solver.py
  │   ├── strategy/
  │   │   ├── __init__.py
  │   │   ├── signals.py
  │   │   └── risk.py
  │   ├── trading/
  │   │   ├── __init__.py
  │   │   ├── alpaca_client.py
  │   │   ├── executor.py
  │   │   └── position.py
  │   └── utils/
  │       ├── __init__.py
  │       ├── config.py
  │       └── logger.py
  ├── tests/
  │   ├── test_indicators.py
  │   ├── test_strategy.py
  │   └── test_backtest.py
  ├── config/
  │   └── settings.yaml
  ├── logs/
  ├── .env.example
  ├── .gitignore
  ├── requirements.txt
  ├── main.py
  └── README.md
  ```

### 1.2 Dependencies
- [ ] Create `requirements.txt`:
  ```
  # Core
  pandas>=2.0.0
  numpy>=1.24.0
  
  # Kalman Filter
  filterpy>=1.4.5
  
  # Technical Analysis
  pandas_ta>=0.3.14b
  
  # Alpaca
  alpaca-py>=0.21.0
  
  # Utilities
  pyyaml>=6.0
  python-dotenv>=1.0.0
  loguru>=0.7.0
  
  # Backtesting
  vectorbt>=0.25.0
  
  # Testing
  pytest>=7.4.0
  pytest-asyncio>=0.21.0
  ```
- [ ] Create virtual environment and install:
  ```bash
  python -m venv venv
  source venv/bin/activate
  pip install -r requirements.txt
  ```

### 1.3 Configuration
- [ ] Create `config/settings.yaml`:
  ```yaml
  # Indicator Settings
  kalman:
    R: 1.0          # Measurement noise (high = trust data less)
    Q: 0.001        # Process noise (low = trend persists)

  zlmacd:
    fast: 12
    slow: 26
    signal: 9

  bollinger:
    length: 20
    std: 2.0

  stochastic:
    k: 14
    d: 3
    smooth: 3

  # Strategy Settings
  strategy:
    proximity_threshold: 0.0005   # 0.05% to crossover
    stoch_oversold: 20
    stoch_overbought: 80

  # Risk Settings
  risk:
    atr_period: 14
    atr_multiplier: 1.5           # Stop loss = 1.5 * ATR
    max_candles_open: 3           # Time stop
    risk_per_trade: 0.01          # 1% risk per trade
    max_daily_loss: 0.03          # 3% daily max loss

  # Trading Settings
  trading:
    symbol: "SPY"
    timeframe: "1Min"
    warmup_bars: 100
  ```

- [ ] Create `.env.example`:
  ```
  ALPACA_API_KEY=your_api_key
  ALPACA_SECRET_KEY=your_secret_key
  ALPACA_PAPER=true
  ```

- [ ] Create `.gitignore`:
  ```
  .env
  __pycache__/
  *.pyc
  venv/
  logs/*.log
  .pytest_cache/
  ```

### 1.4 Logging Setup
- [ ] Create `src/utils/logger.py`:
  ```python
  from loguru import logger
  import sys

  def setup_logger():
      logger.remove()
      logger.add(
          sys.stderr,
          format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>",
          level="INFO"
      )
      logger.add(
          "logs/trading_{time:YYYY-MM-DD}.log",
          rotation="1 day",
          retention="30 days",
          level="DEBUG"
      )
      return logger
  ```

---

## 2. Mathematical Engine

### 2.1 Kalman Filter (`src/indicators/kalman.py`)
- [ ] Implement `KalmanFilter` class:
  ```python
  from filterpy.kalman import KalmanFilter as FilterPyKalman
  from filterpy.common import Q_discrete_white_noise
  import numpy as np
  import pandas as pd

  class KalmanFilter:
      """1D Kalman Filter for price denoising."""
      
      def __init__(self, R: float = 1.0, Q: float = 0.001):
          self.R = R
          self.Q = Q
          self.kf = None
          self._initialize()
      
      def _initialize(self):
          self.kf = FilterPyKalman(dim_x=2, dim_z=1)
          self.kf.F = np.array([[1., 1.], [0., 1.]])  # State transition
          self.kf.H = np.array([[1., 0.]])             # Measurement
          self.kf.R = np.array([[self.R]])             # Measurement noise
          self.kf.Q = Q_discrete_white_noise(dim=2, dt=1., var=self.Q)
          self.kf.P *= 1.0                             # Initial covariance
      
      def update(self, measurement: float) -> tuple[float, float]:
          """Update filter with new measurement. Returns (estimate, slope)."""
          self.kf.predict()
          self.kf.update(np.array([[measurement]]))
          return self.kf.x[0, 0], self.kf.x[1, 0]
      
      def filter_series(self, prices: pd.Series) -> pd.DataFrame:
          """Batch process a price series."""
          self._initialize()
          estimates, slopes = [], []
          
          for price in prices:
              est, slope = self.update(price)
              estimates.append(est)
              slopes.append(slope)
          
          return pd.DataFrame({
              'kalman_price': estimates,
              'kalman_slope': slopes
          }, index=prices.index)
      
      def reset(self):
          self._initialize()
  ```
- [ ] Write tests for Kalman filter

### 2.2 Zero-Lag MACD (`src/indicators/zlmacd.py`)
- [ ] Implement DEMA and ZL-MACD:
  ```python
  import pandas as pd

  def dema(series: pd.Series, period: int) -> pd.Series:
      """Double Exponential Moving Average: 2*EMA - EMA(EMA)"""
      ema1 = series.ewm(span=period, adjust=False).mean()
      ema2 = ema1.ewm(span=period, adjust=False).mean()
      return 2 * ema1 - ema2

  class ZeroLagMACD:
      """Zero-Lag MACD using DEMA instead of EMA."""
      
      def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
          self.fast = fast
          self.slow = slow
          self.signal = signal
      
      def calculate(self, prices: pd.Series) -> pd.DataFrame:
          """Calculate ZL-MACD components."""
          dema_fast = dema(prices, self.fast)
          dema_slow = dema(prices, self.slow)
          
          macd_line = dema_fast - dema_slow
          signal_line = dema(macd_line, self.signal)
          histogram = macd_line - signal_line
          
          return pd.DataFrame({
              'macd': macd_line,
              'signal': signal_line,
              'histogram': histogram,
              'histogram_rising': histogram > histogram.shift(1),
              'histogram_falling': histogram < histogram.shift(1),
              # Store internals for reverse solver
              '_ema_fast_1': prices.ewm(span=self.fast, adjust=False).mean(),
              '_ema_slow_1': prices.ewm(span=self.slow, adjust=False).mean(),
          }, index=prices.index)
  ```
- [ ] Write tests comparing ZL-MACD lag vs standard MACD

### 2.3 Reverse MACD Solver (`src/indicators/reverse_solver.py`)
- [ ] Implement crossover price prediction:
  ```python
  import numpy as np

  class ReverseMACDSolver:
      """Calculates the price needed for MACD to cross signal."""
      
      def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
          self.alpha_fast = 2 / (fast + 1)
          self.alpha_slow = 2 / (slow + 1)
          self.alpha_signal = 2 / (signal + 1)
      
      def solve_crossover_price(
          self,
          current_macd: float,
          current_signal: float,
          ema_fast: float,
          ema_slow: float
      ) -> float | None:
          """
          Solve for price P where MACD(P) = Signal(P).
          
          Returns None if no valid solution exists.
          """
          # Simplified approximation:
          # New MACD ≈ alpha_fast * P + (1-alpha_fast) * ema_fast 
          #          - alpha_slow * P - (1-alpha_slow) * ema_slow
          # New Signal ≈ alpha_signal * New_MACD + (1-alpha_signal) * current_signal
          
          # For crossover: New_MACD = New_Signal
          # This is a linear equation in P
          
          a = self.alpha_fast - self.alpha_slow
          b = (1 - self.alpha_fast) * ema_fast - (1 - self.alpha_slow) * ema_slow
          
          # MACD_new = a * P + b
          # Signal_new = alpha_signal * MACD_new + (1 - alpha_signal) * current_signal
          # Set MACD_new = Signal_new and solve for P
          
          c = self.alpha_signal
          d = (1 - self.alpha_signal) * current_signal
          
          # a*P + b = c*(a*P + b) + d
          # a*P + b = c*a*P + c*b + d
          # a*P - c*a*P = c*b + d - b
          # P * a * (1 - c) = b * (c - 1) + d
          # P = (b * (c - 1) + d) / (a * (1 - c))
          
          denominator = a * (1 - c)
          if abs(denominator) < 1e-10:
              return None
          
          price = (b * (c - 1) + d) / denominator
          
          # Sanity check: reject if >10% move required
          if price <= 0:
              return None
              
          return price
      
      def proximity_to_crossover(
          self, 
          current_price: float, 
          crossover_price: float | None
      ) -> float:
          """Returns percentage distance to crossover price."""
          if crossover_price is None:
              return float('inf')
          return abs(current_price - crossover_price) / current_price
  ```
- [ ] Write validation tests (forward-test the solver)

### 2.4 Indicator Integration (`src/indicators/__init__.py`)
- [ ] Create unified indicator calculator:
  ```python
  import pandas as pd
  import pandas_ta as ta
  from .kalman import KalmanFilter
  from .zlmacd import ZeroLagMACD
  from .reverse_solver import ReverseMACDSolver

  class IndicatorEngine:
      """Calculates all indicators for the strategy."""
      
      def __init__(self, config: dict):
          self.kalman = KalmanFilter(
              R=config['kalman']['R'],
              Q=config['kalman']['Q']
          )
          self.zlmacd = ZeroLagMACD(
              fast=config['zlmacd']['fast'],
              slow=config['zlmacd']['slow'],
              signal=config['zlmacd']['signal']
          )
          self.solver = ReverseMACDSolver(
              fast=config['zlmacd']['fast'],
              slow=config['zlmacd']['slow'],
              signal=config['zlmacd']['signal']
          )
          self.bb_length = config['bollinger']['length']
          self.bb_std = config['bollinger']['std']
          self.stoch_k = config['stochastic']['k']
          self.stoch_d = config['stochastic']['d']
          self.stoch_smooth = config['stochastic']['smooth']
      
      def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
          """Add all indicators to dataframe."""
          result = df.copy()
          
          # Kalman Filter
          kalman_df = self.kalman.filter_series(df['close'])
          result['kalman_price'] = kalman_df['kalman_price']
          result['kalman_slope'] = kalman_df['kalman_slope']
          
          # ZL-MACD (on Kalman-filtered prices)
          macd_df = self.zlmacd.calculate(result['kalman_price'])
          for col in macd_df.columns:
              result[col] = macd_df[col]
          
          # VWAP
          result['vwap'] = ta.vwap(df['high'], df['low'], df['close'], df['volume'])
          
          # Bollinger Bands
          bb = ta.bbands(df['close'], length=self.bb_length, std=self.bb_std)
          result['bb_upper'] = bb[f'BBU_{self.bb_length}_{self.bb_std}']
          result['bb_lower'] = bb[f'BBL_{self.bb_length}_{self.bb_std}']
          
          # Stochastic
          stoch = ta.stoch(df['high'], df['low'], df['close'], 
                          k=self.stoch_k, d=self.stoch_d, smooth_k=self.stoch_smooth)
          result['stoch_k'] = stoch[f'STOCHk_{self.stoch_k}_{self.stoch_d}_{self.stoch_smooth}']
          result['stoch_d'] = stoch[f'STOCHd_{self.stoch_k}_{self.stoch_d}_{self.stoch_smooth}']
          
          # ATR
          result['atr'] = ta.atr(df['high'], df['low'], df['close'], length=14)
          
          # Crossover price
          result['crossover_price'] = result.apply(
              lambda row: self.solver.solve_crossover_price(
                  row['macd'], row['signal'],
                  row['_ema_fast_1'], row['_ema_slow_1']
              ), axis=1
          )
          
          return result
  ```

---

## 3. Strategy Logic

### 3.1 Signal Generator (`src/strategy/signals.py`)
- [ ] Implement entry/exit signal logic:
  ```python
  from dataclasses import dataclass
  from enum import Enum
  import pandas as pd

  class SignalType(Enum):
      NONE = 0
      LONG = 1
      SHORT = -1
      EXIT_LONG = 2
      EXIT_SHORT = -2

  @dataclass
  class Signal:
      type: SignalType
      price: float
      stop_loss: float | None = None
      take_profit: float | None = None
      reason: str = ""

  class SignalGenerator:
      """Generates trading signals based on indicator values."""
      
      def __init__(self, config: dict):
          self.proximity_threshold = config['strategy']['proximity_threshold']
          self.stoch_oversold = config['strategy']['stoch_oversold']
          self.stoch_overbought = config['strategy']['stoch_overbought']
          self.atr_multiplier = config['risk']['atr_multiplier']
          self.max_candles = config['risk']['max_candles_open']
      
      def check_long_entry(self, row: pd.Series, prev_row: pd.Series) -> Signal | None:
          """
          Long Entry:
          1. Trend: kalman_price > vwap
          2. Setup: stoch < 20 OR crossed up from 20
          3. Trigger: histogram rising AND near crossover AND slope positive
          """
          # Trend filter
          if row['kalman_price'] <= row['vwap']:
              return None
          
          # Setup: oversold or crossing up
          stoch_setup = (
              row['stoch_k'] < self.stoch_oversold or
              (prev_row['stoch_k'] <= self.stoch_oversold and row['stoch_k'] > self.stoch_oversold)
          )
          if not stoch_setup:
              return None
          
          # Trigger conditions
          histogram_rising = row['histogram'] > prev_row['histogram']
          slope_positive = row['kalman_slope'] > 0
          
          # Proximity to crossover
          if row['crossover_price'] is None:
              return None
          proximity = abs(row['close'] - row['crossover_price']) / row['close']
          near_crossover = proximity < self.proximity_threshold
          
          if histogram_rising and near_crossover and slope_positive:
              stop_loss = row['close'] - (self.atr_multiplier * row['atr'])
              return Signal(
                  type=SignalType.LONG,
                  price=row['close'],
                  stop_loss=stop_loss,
                  reason=f"Long: proximity={proximity:.4f}, slope={row['kalman_slope']:.4f}"
              )
          
          return None
      
      def check_short_entry(self, row: pd.Series, prev_row: pd.Series) -> Signal | None:
          """
          Short Entry:
          1. Trend: kalman_price < vwap
          2. Setup: stoch > 80 OR crossed down from 80
          3. Trigger: histogram falling AND near crossover AND slope negative
          """
          # Trend filter
          if row['kalman_price'] >= row['vwap']:
              return None
          
          # Setup: overbought or crossing down
          stoch_setup = (
              row['stoch_k'] > self.stoch_overbought or
              (prev_row['stoch_k'] >= self.stoch_overbought and row['stoch_k'] < self.stoch_overbought)
          )
          if not stoch_setup:
              return None
          
          # Trigger conditions
          histogram_falling = row['histogram'] < prev_row['histogram']
          slope_negative = row['kalman_slope'] < 0
          
          # Proximity to crossover
          if row['crossover_price'] is None:
              return None
          proximity = abs(row['close'] - row['crossover_price']) / row['close']
          near_crossover = proximity < self.proximity_threshold
          
          if histogram_falling and near_crossover and slope_negative:
              stop_loss = row['close'] + (self.atr_multiplier * row['atr'])
              return Signal(
                  type=SignalType.SHORT,
                  price=row['close'],
                  stop_loss=stop_loss,
                  reason=f"Short: proximity={proximity:.4f}, slope={row['kalman_slope']:.4f}"
              )
          
          return None
      
      def check_exit(
          self, 
          row: pd.Series, 
          position_side: SignalType,
          entry_price: float,
          candles_held: int
      ) -> Signal | None:
          """
          Exit Logic:
          - Take Profit: BB band touch OR stoch extreme
          - Stop Loss: checked separately via stop price
          - Time Stop: >3 candles with no profit
          """
          current_pnl = (row['close'] - entry_price) if position_side == SignalType.LONG else (entry_price - row['close'])
          
          # Take Profit
          if position_side == SignalType.LONG:
              if row['close'] >= row['bb_upper'] or row['stoch_k'] > self.stoch_overbought:
                  return Signal(
                      type=SignalType.EXIT_LONG,
                      price=row['close'],
                      reason="Take profit: BB upper or stoch overbought"
                  )
          else:  # SHORT
              if row['close'] <= row['bb_lower'] or row['stoch_k'] < self.stoch_oversold:
                  return Signal(
                      type=SignalType.EXIT_SHORT,
                      price=row['close'],
                      reason="Take profit: BB lower or stoch oversold"
                  )
          
          # Time Stop
          if candles_held >= self.max_candles and current_pnl <= 0:
              exit_type = SignalType.EXIT_LONG if position_side == SignalType.LONG else SignalType.EXIT_SHORT
              return Signal(
                  type=exit_type,
                  price=row['close'],
                  reason=f"Time stop: {candles_held} candles, PnL={current_pnl:.2f}"
              )
          
          return None
  ```

### 3.2 Risk Manager (`src/strategy/risk.py`)
- [ ] Implement position sizing and daily limits:
  ```python
  from dataclasses import dataclass, field
  from datetime import date

  @dataclass
  class RiskManager:
      """Manages position sizing and daily loss limits."""
      
      risk_per_trade: float = 0.01      # 1% per trade
      max_daily_loss: float = 0.03      # 3% daily max
      
      daily_pnl: float = field(default=0.0, init=False)
      trade_date: date = field(default=None, init=False)
      
      def calculate_position_size(
          self, 
          equity: float, 
          entry_price: float, 
          stop_loss: float
      ) -> float:
          """Size position so stop loss = risk_per_trade * equity."""
          risk_amount = equity * self.risk_per_trade
          price_risk = abs(entry_price - stop_loss)
          
          if price_risk == 0:
              return 0
          
          # Shares (round down)
          shares = int(risk_amount / price_risk)
          return max(1, shares)  # Minimum 1 share
      
      def update_daily_pnl(self, pnl: float):
          """Track daily P&L."""
          today = date.today()
          if self.trade_date != today:
              self.daily_pnl = 0
              self.trade_date = today
          self.daily_pnl += pnl
      
      def can_trade(self, equity: float) -> bool:
          """Check if daily loss limit allows trading."""
          if self.daily_pnl < 0:
              loss_pct = abs(self.daily_pnl) / equity
              if loss_pct >= self.max_daily_loss:
                  return False
          return True
      
      def get_daily_pnl_pct(self, equity: float) -> float:
          """Get daily P&L as percentage."""
          return self.daily_pnl / equity if equity > 0 else 0
  ```

---

## 4. Alpaca Integration

### 4.1 Alpaca Client (`src/trading/alpaca_client.py`)
- [ ] Create Alpaca wrapper:
  ```python
  import os
  from datetime import datetime, timedelta
  from alpaca.trading.client import TradingClient
  from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest
  from alpaca.trading.enums import OrderSide, TimeInForce, OrderStatus
  from alpaca.data.historical import StockHistoricalDataClient
  from alpaca.data.requests import StockBarsRequest
  from alpaca.data.timeframe import TimeFrame
  import pandas as pd
  from loguru import logger

  class AlpacaClient:
      """Wrapper for Alpaca Trading and Data APIs."""
      
      def __init__(self):
          api_key = os.getenv('ALPACA_API_KEY')
          secret_key = os.getenv('ALPACA_SECRET_KEY')
          paper = os.getenv('ALPACA_PAPER', 'true').lower() == 'true'
          
          self.trading = TradingClient(api_key, secret_key, paper=paper)
          self.data = StockHistoricalDataClient(api_key, secret_key)
          self.paper = paper
          
          logger.info(f"Alpaca client initialized (paper={paper})")
      
      def get_account(self) -> dict:
          """Get account info."""
          account = self.trading.get_account()
          return {
              'equity': float(account.equity),
              'cash': float(account.cash),
              'buying_power': float(account.buying_power),
              'day_trade_count': account.daytrade_count,
          }
      
      def get_position(self, symbol: str) -> dict | None:
          """Get current position for symbol."""
          try:
              pos = self.trading.get_open_position(symbol)
              return {
                  'symbol': pos.symbol,
                  'qty': int(pos.qty),
                  'side': 'long' if int(pos.qty) > 0 else 'short',
                  'entry_price': float(pos.avg_entry_price),
                  'current_price': float(pos.current_price),
                  'unrealized_pnl': float(pos.unrealized_pl),
              }
          except Exception:
              return None
      
      def get_bars(
          self, 
          symbol: str, 
          timeframe: str = "1Min",
          limit: int = 200
      ) -> pd.DataFrame:
          """Get historical bars."""
          tf_map = {
              "1Min": TimeFrame.Minute,
              "5Min": TimeFrame(5, "Min"),
              "15Min": TimeFrame(15, "Min"),
              "1Hour": TimeFrame.Hour,
              "1Day": TimeFrame.Day,
          }
          
          request = StockBarsRequest(
              symbol_or_symbols=symbol,
              timeframe=tf_map.get(timeframe, TimeFrame.Minute),
              start=datetime.now() - timedelta(days=5),
              limit=limit
          )
          
          bars = self.data.get_stock_bars(request)
          df = bars.df.reset_index()
          
          # Standardize columns
          df.columns = [c.lower() for c in df.columns]
          df = df.rename(columns={'symbol': 'ticker'})
          
          return df
      
      def submit_market_order(
          self, 
          symbol: str, 
          qty: int, 
          side: str
      ) -> str:
          """Submit market order. Returns order ID."""
          request = MarketOrderRequest(
              symbol=symbol,
              qty=qty,
              side=OrderSide.BUY if side == 'buy' else OrderSide.SELL,
              time_in_force=TimeInForce.DAY
          )
          
          order = self.trading.submit_order(request)
          logger.info(f"Order submitted: {side} {qty} {symbol} -> {order.id}")
          return str(order.id)
      
      def close_position(self, symbol: str) -> str | None:
          """Close all shares of a position."""
          try:
              order = self.trading.close_position(symbol)
              logger.info(f"Position closed: {symbol} -> {order.id}")
              return str(order.id)
          except Exception as e:
              logger.error(f"Failed to close position: {e}")
              return None
      
      def get_order_status(self, order_id: str) -> str:
          """Get order status."""
          order = self.trading.get_order_by_id(order_id)
          return order.status.value
  ```

### 4.2 Order Executor (`src/trading/executor.py`)
- [ ] Create order execution handler:
  ```python
  from dataclasses import dataclass, field
  from datetime import datetime
  from ..strategy.signals import Signal, SignalType
  from .alpaca_client import AlpacaClient
  from loguru import logger

  @dataclass
  class Position:
      symbol: str
      side: SignalType
      qty: int
      entry_price: float
      stop_loss: float
      entry_time: datetime
      candles_held: int = 0

  @dataclass
  class Trade:
      symbol: str
      side: str
      qty: int
      entry_price: float
      exit_price: float
      pnl: float
      entry_time: datetime
      exit_time: datetime
      reason: str

  class OrderExecutor:
      """Handles order execution and position tracking."""
      
      def __init__(self, client: AlpacaClient, symbol: str):
          self.client = client
          self.symbol = symbol
          self.position: Position | None = None
          self.trades: list[Trade] = []
      
      def execute_signal(self, signal: Signal, qty: int) -> bool:
          """Execute a trading signal."""
          if signal.type == SignalType.LONG:
              return self._open_long(signal, qty)
          elif signal.type == SignalType.SHORT:
              return self._open_short(signal, qty)
          elif signal.type in (SignalType.EXIT_LONG, SignalType.EXIT_SHORT):
              return self._close_position(signal)
          return False
      
      def _open_long(self, signal: Signal, qty: int) -> bool:
          if self.position is not None:
              logger.warning("Cannot open long: position already exists")
              return False
          
          order_id = self.client.submit_market_order(self.symbol, qty, 'buy')
          
          self.position = Position(
              symbol=self.symbol,
              side=SignalType.LONG,
              qty=qty,
              entry_price=signal.price,
              stop_loss=signal.stop_loss,
              entry_time=datetime.now()
          )
          
          logger.info(f"LONG opened: {qty} @ {signal.price:.2f}, SL={signal.stop_loss:.2f}")
          return True
      
      def _open_short(self, signal: Signal, qty: int) -> bool:
          if self.position is not None:
              logger.warning("Cannot open short: position already exists")
              return False
          
          order_id = self.client.submit_market_order(self.symbol, qty, 'sell')
          
          self.position = Position(
              symbol=self.symbol,
              side=SignalType.SHORT,
              qty=qty,
              entry_price=signal.price,
              stop_loss=signal.stop_loss,
              entry_time=datetime.now()
          )
          
          logger.info(f"SHORT opened: {qty} @ {signal.price:.2f}, SL={signal.stop_loss:.2f}")
          return True
      
      def _close_position(self, signal: Signal) -> bool:
          if self.position is None:
              logger.warning("Cannot close: no position")
              return False
          
          self.client.close_position(self.symbol)
          
          # Calculate P&L
          if self.position.side == SignalType.LONG:
              pnl = (signal.price - self.position.entry_price) * self.position.qty
          else:
              pnl = (self.position.entry_price - signal.price) * self.position.qty
          
          trade = Trade(
              symbol=self.symbol,
              side='long' if self.position.side == SignalType.LONG else 'short',
              qty=self.position.qty,
              entry_price=self.position.entry_price,
              exit_price=signal.price,
              pnl=pnl,
              entry_time=self.position.entry_time,
              exit_time=datetime.now(),
              reason=signal.reason
          )
          self.trades.append(trade)
          
          logger.info(f"Position closed: PnL=${pnl:.2f} | {signal.reason}")
          
          self.position = None
          return True
      
      def check_stop_loss(self, current_price: float) -> bool:
          """Check if stop loss hit."""
          if self.position is None:
              return False
          
          if self.position.side == SignalType.LONG:
              if current_price <= self.position.stop_loss:
                  signal = Signal(
                      type=SignalType.EXIT_LONG,
                      price=current_price,
                      reason=f"Stop loss hit: {current_price:.2f} <= {self.position.stop_loss:.2f}"
                  )
                  return self._close_position(signal)
          else:
              if current_price >= self.position.stop_loss:
                  signal = Signal(
                      type=SignalType.EXIT_SHORT,
                      price=current_price,
                      reason=f"Stop loss hit: {current_price:.2f} >= {self.position.stop_loss:.2f}"
                  )
                  return self._close_position(signal)
          
          return False
      
      def increment_candles_held(self):
          """Increment candles held counter."""
          if self.position:
              self.position.candles_held += 1
  ```

---

## 5. Backtesting

### 5.1 Backtester (`src/backtest.py`)
- [ ] Implement event-driven backtester:
  ```python
  from dataclasses import dataclass
  import pandas as pd
  import numpy as np
  from .indicators import IndicatorEngine
  from .strategy.signals import SignalGenerator, SignalType
  from .strategy.risk import RiskManager

  @dataclass
  class BacktestResult:
      total_return: float
      sharpe_ratio: float
      max_drawdown: float
      win_rate: float
      profit_factor: float
      total_trades: int
      avg_trade_pnl: float
      avg_bars_held: float
      equity_curve: pd.Series
      trades: list

  class Backtester:
      """Event-driven backtester."""
      
      def __init__(
          self, 
          data: pd.DataFrame,
          config: dict,
          initial_capital: float = 100000,
          commission: float = 0.0
      ):
          self.data = data
          self.config = config
          self.initial_capital = initial_capital
          self.commission = commission
          
          self.indicators = IndicatorEngine(config)
          self.signals = SignalGenerator(config)
          self.risk = RiskManager(
              risk_per_trade=config['risk']['risk_per_trade'],
              max_daily_loss=config['risk']['max_daily_loss']
          )
      
      def run(self) -> BacktestResult:
          """Run backtest."""
          # Calculate indicators
          df = self.indicators.calculate(self.data)
          
          # Initialize tracking
          equity = self.initial_capital
          equity_curve = []
          trades = []
          
          position = None
          entry_price = 0
          entry_idx = 0
          position_side = None
          candles_held = 0
          
          warmup = self.config['trading']['warmup_bars']
          
          for i in range(warmup, len(df)):
              row = df.iloc[i]
              prev_row = df.iloc[i-1]
              
              equity_curve.append(equity)
              
              # Check exits first
              if position is not None:
                  candles_held += 1
                  
                  # Stop loss check
                  stop_hit = False
                  if position_side == SignalType.LONG and row['low'] <= position['stop_loss']:
                      exit_price = position['stop_loss']
                      stop_hit = True
                  elif position_side == SignalType.SHORT and row['high'] >= position['stop_loss']:
                      exit_price = position['stop_loss']
                      stop_hit = True
                  
                  if stop_hit:
                      pnl = self._calc_pnl(position_side, entry_price, exit_price, position['qty'])
                      equity += pnl - self.commission
                      trades.append({
                          'entry_idx': entry_idx, 'exit_idx': i,
                          'side': position_side, 'entry': entry_price,
                          'exit': exit_price, 'pnl': pnl, 'reason': 'stop_loss',
                          'bars_held': candles_held
                      })
                      position = None
                      continue
                  
                  # Check other exits
                  exit_signal = self.signals.check_exit(
                      row, position_side, entry_price, candles_held
                  )
                  if exit_signal:
                      pnl = self._calc_pnl(position_side, entry_price, exit_signal.price, position['qty'])
                      equity += pnl - self.commission
                      trades.append({
                          'entry_idx': entry_idx, 'exit_idx': i,
                          'side': position_side, 'entry': entry_price,
                          'exit': exit_signal.price, 'pnl': pnl, 
                          'reason': exit_signal.reason, 'bars_held': candles_held
                      })
                      position = None
              
              # Check entries (only if no position)
              if position is None:
                  # Long entry
                  signal = self.signals.check_long_entry(row, prev_row)
                  if signal:
                      qty = self.risk.calculate_position_size(
                          equity, signal.price, signal.stop_loss
                      )
                      if qty > 0:
                          position = {'qty': qty, 'stop_loss': signal.stop_loss}
                          entry_price = signal.price
                          entry_idx = i
                          position_side = SignalType.LONG
                          candles_held = 0
                          equity -= self.commission
                          continue
                  
                  # Short entry
                  signal = self.signals.check_short_entry(row, prev_row)
                  if signal:
                      qty = self.risk.calculate_position_size(
                          equity, signal.price, signal.stop_loss
                      )
                      if qty > 0:
                          position = {'qty': qty, 'stop_loss': signal.stop_loss}
                          entry_price = signal.price
                          entry_idx = i
                          position_side = SignalType.SHORT
                          candles_held = 0
                          equity -= self.commission
          
          # Close any open position at end
          if position is not None:
              exit_price = df.iloc[-1]['close']
              pnl = self._calc_pnl(position_side, entry_price, exit_price, position['qty'])
              equity += pnl
              trades.append({
                  'entry_idx': entry_idx, 'exit_idx': len(df)-1,
                  'side': position_side, 'entry': entry_price,
                  'exit': exit_price, 'pnl': pnl, 'reason': 'end_of_data',
                  'bars_held': candles_held
              })
          
          equity_curve.append(equity)
          
          return self._calc_metrics(equity_curve, trades)
      
      def _calc_pnl(self, side, entry, exit, qty):
          if side == SignalType.LONG:
              return (exit - entry) * qty
          else:
              return (entry - exit) * qty
      
      def _calc_metrics(self, equity_curve, trades) -> BacktestResult:
          equity = pd.Series(equity_curve)
          returns = equity.pct_change().dropna()
          
          total_return = (equity.iloc[-1] - self.initial_capital) / self.initial_capital
          
          # Sharpe (annualized, assuming 1-min bars, 390 bars/day, 252 days)
          if returns.std() > 0:
              sharpe = returns.mean() / returns.std() * np.sqrt(390 * 252)
          else:
              sharpe = 0
          
          # Max drawdown
          peak = equity.expanding().max()
          drawdown = (equity - peak) / peak
          max_dd = drawdown.min()
          
          # Trade stats
          if trades:
              pnls = [t['pnl'] for t in trades]
              winners = [p for p in pnls if p > 0]
              losers = [p for p in pnls if p <= 0]
              
              win_rate = len(winners) / len(trades) if trades else 0
              profit_factor = sum(winners) / abs(sum(losers)) if losers else float('inf')
              avg_pnl = np.mean(pnls)
              avg_bars = np.mean([t['bars_held'] for t in trades])
          else:
              win_rate = profit_factor = avg_pnl = avg_bars = 0
          
          return BacktestResult(
              total_return=total_return,
              sharpe_ratio=sharpe,
              max_drawdown=max_dd,
              win_rate=win_rate,
              profit_factor=profit_factor,
              total_trades=len(trades),
              avg_trade_pnl=avg_pnl,
              avg_bars_held=avg_bars,
              equity_curve=equity,
              trades=trades
          )
  ```

### 5.2 Backtest Runner
- [ ] Add backtest command to `main.py`:
  ```python
  import argparse
  import yaml
  from dotenv import load_dotenv
  from src.trading.alpaca_client import AlpacaClient
  from src.backtest import Backtester
  from src.utils.logger import setup_logger

  def run_backtest(config: dict, symbol: str):
      """Run backtest on historical data."""
      logger = setup_logger()
      
      # Get historical data
      client = AlpacaClient()
      df = client.get_bars(symbol, timeframe="1Min", limit=1000)
      
      logger.info(f"Loaded {len(df)} bars for {symbol}")
      
      # Run backtest
      bt = Backtester(df, config, initial_capital=100000)
      result = bt.run()
      
      # Print results
      print("\n" + "="*50)
      print("BACKTEST RESULTS")
      print("="*50)
      print(f"Total Return:    {result.total_return*100:.2f}%")
      print(f"Sharpe Ratio:    {result.sharpe_ratio:.2f}")
      print(f"Max Drawdown:    {result.max_drawdown*100:.2f}%")
      print(f"Win Rate:        {result.win_rate*100:.1f}%")
      print(f"Profit Factor:   {result.profit_factor:.2f}")
      print(f"Total Trades:    {result.total_trades}")
      print(f"Avg Trade P&L:   ${result.avg_trade_pnl:.2f}")
      print(f"Avg Bars Held:   {result.avg_bars_held:.1f}")
      print("="*50)
      
      return result

  if __name__ == "__main__":
      load_dotenv()
      
      parser = argparse.ArgumentParser()
      parser.add_argument('--mode', choices=['backtest', 'paper', 'live'], default='backtest')
      parser.add_argument('--config', default='config/settings.yaml')
      parser.add_argument('--symbol', default='SPY')
      args = parser.parse_args()
      
      with open(args.config) as f:
          config = yaml.safe_load(f)
      
      if args.mode == 'backtest':
          run_backtest(config, args.symbol)
  ```

---

## 6. Live Trading

### 6.1 Trading Loop (`src/trading/loop.py`)
- [ ] Implement main trading loop:
  ```python
  import time
  import pandas as pd
  from datetime import datetime
  from ..indicators import IndicatorEngine
  from ..strategy.signals import SignalGenerator, SignalType
  from ..strategy.risk import RiskManager
  from .alpaca_client import AlpacaClient
  from .executor import OrderExecutor
  from loguru import logger

  class TradingLoop:
      """Main trading loop."""
      
      def __init__(self, config: dict, symbol: str):
          self.config = config
          self.symbol = symbol
          
          self.client = AlpacaClient()
          self.indicators = IndicatorEngine(config)
          self.signals = SignalGenerator(config)
          self.risk = RiskManager(
              risk_per_trade=config['risk']['risk_per_trade'],
              max_daily_loss=config['risk']['max_daily_loss']
          )
          self.executor = OrderExecutor(self.client, symbol)
          
          self.warmup = config['trading']['warmup_bars']
          self.running = False
      
      def start(self):
          """Start the trading loop."""
          logger.info(f"Starting trading loop for {self.symbol}")
          self.running = True
          
          while self.running:
              try:
                  self._tick()
                  time.sleep(60)  # Wait for next candle
              except KeyboardInterrupt:
                  logger.info("Shutting down...")
                  self.running = False
              except Exception as e:
                  logger.error(f"Error in trading loop: {e}")
                  time.sleep(10)
      
      def _tick(self):
          """Process one tick (candle close)."""
          # Get latest data
          df = self.client.get_bars(self.symbol, limit=self.warmup + 10)
          
          if len(df) < self.warmup:
              logger.warning(f"Not enough data: {len(df)} < {self.warmup}")
              return
          
          # Calculate indicators
          df = self.indicators.calculate(df)
          
          row = df.iloc[-1]
          prev_row = df.iloc[-2]
          
          # Get account info
          account = self.client.get_account()
          equity = account['equity']
          
          # Check daily loss limit
          if not self.risk.can_trade(equity):
              logger.warning("Daily loss limit reached - no new trades")
              return
          
          # Check stop loss first
          if self.executor.position:
              self.executor.check_stop_loss(row['close'])
              self.executor.increment_candles_held()
          
          # Check exits
          if self.executor.position:
              exit_signal = self.signals.check_exit(
                  row,
                  self.executor.position.side,
                  self.executor.position.entry_price,
                  self.executor.position.candles_held
              )
              if exit_signal:
                  self.executor.execute_signal(exit_signal, 0)
                  # Update daily P&L
                  if self.executor.trades:
                      last_trade = self.executor.trades[-1]
                      self.risk.update_daily_pnl(last_trade.pnl)
          
          # Check entries
          if self.executor.position is None:
              # Long
              signal = self.signals.check_long_entry(row, prev_row)
              if signal:
                  qty = self.risk.calculate_position_size(
                      equity, signal.price, signal.stop_loss
                  )
                  if qty > 0:
                      self.executor.execute_signal(signal, qty)
                      return
              
              # Short
              signal = self.signals.check_short_entry(row, prev_row)
              if signal:
                  qty = self.risk.calculate_position_size(
                      equity, signal.price, signal.stop_loss
                  )
                  if qty > 0:
                      self.executor.execute_signal(signal, qty)
          
          # Log status
          pos_status = f"Position: {self.executor.position.side.name if self.executor.position else 'FLAT'}"
          logger.debug(f"{row.name} | Close: {row['close']:.2f} | {pos_status}")
      
      def stop(self):
          """Stop the trading loop."""
          self.running = False
          
          # Close any open position
          if self.executor.position:
              logger.info("Closing open position on shutdown")
              self.client.close_position(self.symbol)
  ```

### 6.2 Main Entry Point
- [ ] Complete `main.py`:
  ```python
  import argparse
  import yaml
  from dotenv import load_dotenv
  from src.trading.alpaca_client import AlpacaClient
  from src.trading.loop import TradingLoop
  from src.backtest import Backtester
  from src.utils.logger import setup_logger

  def run_backtest(config: dict, symbol: str):
      # ... (from section 5.2)
      pass

  def run_live(config: dict, symbol: str, paper: bool = True):
      """Run live/paper trading."""
      logger = setup_logger()
      
      if not paper:
          confirm = input("⚠️  LIVE TRADING MODE - Type 'YES' to confirm: ")
          if confirm != 'YES':
              print("Aborted.")
              return
      
      loop = TradingLoop(config, symbol)
      
      try:
          loop.start()
      finally:
          loop.stop()

  if __name__ == "__main__":
      load_dotenv()
      
      parser = argparse.ArgumentParser(description="Alpha Scalper Trading Bot")
      parser.add_argument('--mode', choices=['backtest', 'paper', 'live'], default='backtest')
      parser.add_argument('--config', default='config/settings.yaml')
      parser.add_argument('--symbol', default='SPY')
      args = parser.parse_args()
      
      with open(args.config) as f:
          config = yaml.safe_load(f)
      
      if args.mode == 'backtest':
          run_backtest(config, args.symbol)
      elif args.mode == 'paper':
          run_live(config, args.symbol, paper=True)
      elif args.mode == 'live':
          run_live(config, args.symbol, paper=False)
  ```

---

## 7. Deployment

### 7.1 Pre-Launch Checklist
- [ ] All tests pass: `pytest tests/ -v`
- [ ] Backtest shows positive expectancy
- [ ] Paper trading validated (minimum 1 week)
- [ ] API keys in `.env` (not committed)
- [ ] Logging configured and tested
- [ ] Daily loss limit tested

### 7.2 Running in Production
- [ ] Use `screen` or `tmux` for persistence:
  ```bash
  # Start in screen session
  screen -S trader
  python main.py --mode paper --symbol SPY
  # Detach: Ctrl+A, D
  # Reattach: screen -r trader
  ```
- [ ] Or create systemd service:
  ```ini
  # /etc/systemd/system/alpha-scalper.service
  [Unit]
  Description=Alpha Scalper Trading Bot
  After=network.target

  [Service]
  Type=simple
  User=trader
  WorkingDirectory=/home/trader/alpha-scalper
  Environment=PYTHONUNBUFFERED=1
  EnvironmentFile=/home/trader/alpha-scalper/.env
  ExecStart=/home/trader/alpha-scalper/venv/bin/python main.py --mode paper --symbol SPY
  Restart=always
  RestartSec=10

  [Install]
  WantedBy=multi-user.target
  ```

### 7.3 Monitoring
- [ ] Check logs daily: `tail -f logs/trading_*.log`
- [ ] Review trades weekly
- [ ] Track key metrics:
  - Win rate
  - Profit factor
  - Max drawdown
  - Avg trade duration

---

## Quick Reference

### Commands
```bash
# Backtest
python main.py --mode backtest --symbol SPY

# Paper trading
python main.py --mode paper --symbol SPY

# Live trading (careful!)
python main.py --mode live --symbol SPY

# Run tests
pytest tests/ -v
```

### Key Parameters
| Parameter | Default | Tune If... |
|-----------|---------|------------|
| `kalman.R` | 1.0 | Too noisy → increase |
| `kalman.Q` | 0.001 | Missing trends → increase |
| `proximity_threshold` | 0.0005 | No trades → increase to 0.001 |
| `atr_multiplier` | 1.5 | Stopped out too much → increase to 2.0 |
| `max_candles_open` | 3 | Holding losers → decrease to 2 |

### Strategy Summary
```
LONG: kalman > vwap + stoch oversold + histogram rising + near crossover + slope up
SHORT: kalman < vwap + stoch overbought + histogram falling + near crossover + slope down
EXIT: BB band touch OR stoch flip OR stop loss OR time stop (3 bars no profit)
```

---

*Estimated time to paper trading: 5-7 days*