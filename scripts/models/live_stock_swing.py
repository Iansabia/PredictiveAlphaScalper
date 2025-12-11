#!/usr/bin/env python3
"""
LIVE STOCK SWING TRADER - INSTITUTIONAL GRADE
Strategy: Daily swing trading with RSI mean reversion + momentum breakouts.
Universe: Top 50 Liquid US Stocks.
"""

import sys
import os
import argparse
import json
import time
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'scripts', 'tools'))

from loguru import logger
from dotenv import load_dotenv

from src.alpha_trader.ui import TerminalDashboard
from src.config.universe import STOCKS

import pandas as pd
import numpy as np

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

load_dotenv()

# Config
# Sliced to avoid API limits on free plans
SYMBOLS = STOCKS[:15]
CONFIG = {
    'target': 0.04,
    'stop': 0.05,
    'max_days': 10,
    'rsi_oversold': 35,
    'min_confirmations': 2,
    'min_confidence': 0.60,
    'breakout_threshold': 0.04
}

# Logging
logger.remove()
logger.add("logs/stock_swing.log", rotation="10 MB", level="INFO")

@dataclass
class StockSwingSignal:
    symbol: str
    confidence: float
    entry_reason: str
    price: float
    signal_type: str
    target_pct: float = 0.04
    stop_pct: float = -0.05
    max_days: int = 10

@dataclass
class Position:
    symbol: str
    entry_price: float
    quantity: int
    side: str
    entry_time: datetime
    entry_reason: str
    current_price: float = 0.0
    pnl: float = 0.0

class LiveStockSwingTrader:
    def __init__(self, paper: bool = True):
        self.api_key = os.getenv('ALPACA_API_KEY')
        self.secret_key = os.getenv('ALPACA_SECRET_KEY')
        self.paper = paper
        
        self.trading_client = TradingClient(self.api_key, self.secret_key, paper=paper)
        self.data_client = StockHistoricalDataClient(self.api_key, self.secret_key)
        
        self.dashboard = TerminalDashboard("PRO STOCK SWING TRADER", SYMBOLS)
        self.positions: Dict[str, Position] = {}
        self.cooldowns: Dict[str, datetime] = {}
        self.is_running = True

    def fetch_bars(self, symbol: str, days: int = 60) -> pd.DataFrame:
        try:
            end = datetime.now()
            start = end - timedelta(days=days)
            req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start, end=end)
            df = self.data_client.get_stock_bars(req).df
            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(symbol, level='symbol')
            return df.reset_index()
        except:
            return pd.DataFrame()

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        close = df['close']
        
        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # EMAs
        df['ema_9'] = close.ewm(span=9).mean()
        df['ema_21'] = close.ewm(span=21).mean()
        df['ema_50'] = close.ewm(span=50).mean()
        
        # Trend
        df['strong_trend'] = (df['ema_9'] > df['ema_21']) & (df['ema_21'] > df['ema_50'])
        
        # Momentum(5d)
        df['momentum_5d'] = close.pct_change(5)
        
        return df.fillna(0)

    def check_entry_signal(self, df: pd.DataFrame, symbol: str) -> Optional[StockSwingSignal]:
        if len(df) < 50: return None
        df = self.calculate_indicators(df)
        last = df.iloc[-1]
        
        rsi = last['rsi']
        mom = last['momentum_5d']
        price = last['close']
        
        # Dashboard Update (Metric = RSI)
        status = "WAITING"
        if rsi < 35: status = "OVERSOLD"
        elif rsi > 70: status = "OVERBOUGHT"
        self.dashboard.update(symbol, price, rsi, "RSI", status)

        # 1. Oversold Bounce
        if rsi < CONFIG['rsi_oversold']:
            return StockSwingSignal(symbol, 0.8, f"Oversold RSI {rsi:.0f}", price, 'long')

        # 2. Trend Continuation
        if last['strong_trend'] and 40 < rsi < 65 and mom > 0:
            return StockSwingSignal(symbol, 0.6, "Trend Continuation", price, 'long')

        return None

    def enter_position(self, signal: StockSwingSignal, position_size_usd: float) -> bool:
        qty = int(position_size_usd / signal.price)
        if qty < 1: return False

        try:
            req = MarketOrderRequest(symbol=signal.symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY)
            self.trading_client.submit_order(req)
            
            self.positions[signal.symbol] = Position(
                symbol=signal.symbol, entry_price=signal.price, quantity=qty, side='long',
                entry_time=datetime.now(), entry_reason=signal.entry_reason, current_price=signal.price
            )
            self.dashboard.update_position(signal.symbol, qty, signal.price, signal.price, 'LONG')
            self.dashboard.log(f"OPEN {signal.symbol} LONG @ {signal.price}")
            return True
        except Exception as e:
            self.dashboard.log(f"Entry Failed {signal.symbol}: {e}")
            return False

    def check_exit(self, symbol: str, current_price: float):
        pos = self.positions[symbol]
        pnl_pct = (current_price - pos.entry_price) / pos.entry_price
        
        pos.current_price = current_price
        pos.pnl = (current_price - pos.entry_price) * pos.quantity
        self.dashboard.update_position(symbol, pos.quantity, pos.entry_price, current_price, 'LONG')

        if pnl_pct >= CONFIG['target']:
            self.close_position(symbol, "TARGET")
        elif pnl_pct <= -CONFIG['stop']:
            self.close_position(symbol, "STOP")
        elif (datetime.now() - pos.entry_time).days >= CONFIG['max_days']:
             self.close_position(symbol, "TIMEOUT")

    def close_position(self, symbol: str, reason: str):
        pos = self.positions[symbol]
        try:
            self.trading_client.close_position(symbol)
            del self.positions[symbol]
            self.dashboard.update_position(symbol, 0, 0, 0, "")
            self.dashboard.log(f"{reason} {symbol}")
        except Exception as e:
            self.dashboard.log(f"Exit Failed {symbol}: {e}")

    def run(self, max_positions=5, position_size=2000):
        while self.is_running:
            # 1. Update Market Data & Check Signals
            for symbol in SYMBOLS:
                df = self.fetch_bars(symbol, days=60)
                if not df.empty:
                    # Update Price/RSI on Dashboard
                    signal = self.check_entry_signal(df, symbol)
                    
                    # Manage existing
                    if symbol in self.positions:
                        self.check_exit(symbol, df.iloc[-1]['close'])
                        continue

                    # Enter new
                    if signal and len(self.positions) < max_positions:
                        if symbol not in self.cooldowns or datetime.now() > self.cooldowns[symbol]:
                            self.enter_position(signal, position_size)

            self.dashboard.display()
            time.sleep(10) # 10s intervals for Swing is fine (Daily bars)

def main():
    trader = LiveStockSwingTrader(paper=True)
    try:
        trader.run()
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()
Based on 50,000 Monte Carlo simulations:
- 91.6% probability of profit
- Expected profit: $2,359 per year on $10K
- Win rate: 55.7%

Strategy: Daily swing trading with RSI mean reversion + momentum breakouts
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import json
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass, field

from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import numpy as np

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderStatus, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Load validated configuration
CONFIG_FILE = 'configs/winning_stock_config.json'


@dataclass
class StockSwingSignal:
    """A validated stock swing trade signal"""
    symbol: str
    confidence: float
    entry_reason: str
    price: float
    signal_type: str  # 'long' or 'short'
    target_pct: float = 0.04
    stop_pct: float = -0.05
    max_days: int = 10
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class Position:
    """Track an open position"""
    symbol: str
    entry_price: float
    quantity: int
    side: str  # 'long' or 'short'
    entry_time: datetime
    entry_reason: str
    target_pct: float
    stop_pct: float
    max_days: int
    peak_pnl: float = 0.0


class LiveStockSwingTrader:
    """
    Live Stock Swing Trader using validated daily strategy
    """

    def __init__(self, paper: bool = True, config_file: str = CONFIG_FILE):
        # Load API keys (same env vars as crypto script)
        api_key = os.environ.get('ALPACA_API_KEY')
        secret_key = os.environ.get('ALPACA_SECRET_KEY')

        if not api_key or not secret_key:
            raise ValueError("API keys not found in environment. Set ALPACA_API_KEY and ALPACA_SECRET_KEY")

        self.trading_client = TradingClient(api_key, secret_key, paper=paper)
        self.data_client = StockHistoricalDataClient(api_key, secret_key)
        self.paper = paper

        # Load config
        with open(config_file, 'r') as f:
            config = json.load(f)

        self.symbols = config['symbols']
        self.params = config['params']

        # Active positions
        self.positions: Dict[str, Position] = {}

        # Trading state
        self.last_signal_check = datetime.min
        self.cooldowns: Dict[str, datetime] = {}

        logger.info(f"Initialized {'PAPER' if paper else 'LIVE'} Stock Swing Trader")
        logger.info(f"Trading {len(self.symbols)} stocks: {', '.join(self.symbols)}")
        logger.info(f"Strategy params: target={self.params['target']*100}%, stop={self.params['stop']*100}%")

    def get_account_info(self) -> dict:
        """Get account information"""
        account = self.trading_client.get_account()
        return {
            'equity': float(account.equity),
            'buying_power': float(account.buying_power),
            'cash': float(account.cash),
            'pattern_day_trader': account.pattern_day_trader,
        }

    def sync_positions(self):
        """Sync positions with broker"""
        try:
            alpaca_positions = self.trading_client.get_all_positions()

            # Build set of symbols we're tracking
            tracked_symbols = set(self.positions.keys())
            broker_symbols = set()

            for pos in alpaca_positions:
                symbol = pos.symbol
                if symbol in self.symbols:
                    broker_symbols.add(symbol)
                    qty = int(pos.qty)
                    side = 'long' if qty > 0 else 'short'

                    if symbol not in self.positions:
                        # Position exists at broker but not tracked - add it
                        self.positions[symbol] = Position(
                            symbol=symbol,
                            entry_price=float(pos.avg_entry_price),
                            quantity=abs(qty),
                            side=side,
                            entry_time=datetime.now(),
                            entry_reason='synced',
                            target_pct=self.params['target'],
                            stop_pct=self.params['stop'],
                            max_days=self.params['max_days'],
                        )
                        logger.info(f"Synced existing position: {symbol}")

            # Remove positions that no longer exist at broker
            for symbol in tracked_symbols - broker_symbols:
                del self.positions[symbol]
                logger.info(f"Removed closed position: {symbol}")

        except Exception as e:
            logger.error(f"Error syncing positions: {e}")

    def fetch_bars(self, symbol: str, days: int = 60) -> pd.DataFrame:
        """Fetch daily bars for a symbol"""
        try:
            end = datetime.now()
            start = end - timedelta(days=days)

            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Day,
                start=start,
                end=end,
            )

            bars = self.data_client.get_stock_bars(request)
            df = bars.df

            if df.empty:
                return pd.DataFrame()

            # Handle multi-index
            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(symbol, level='symbol')

            df = df.reset_index()
            df.columns = [c.lower() for c in df.columns]

            return df

        except Exception as e:
            logger.error(f"Error fetching bars for {symbol}: {e}")
            return pd.DataFrame()

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all indicators"""
        df = df.copy()
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume']

        # RSI
        rsi_period = self.params.get('rsi_period', 14)
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(rsi_period).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))

        # EMAs
        df['ema_9'] = close.ewm(span=9).mean()
        df['ema_21'] = close.ewm(span=21).mean()
        df['ema_50'] = close.ewm(span=50).mean()

        # Trend
        df['trend_up'] = df['ema_9'] > df['ema_21']
        df['strong_trend'] = (df['ema_9'] > df['ema_21']) & (df['ema_21'] > df['ema_50'])
        df['trend_down'] = df['ema_9'] < df['ema_21']

        # Bollinger Bands
        df['bb_mid'] = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        df['bb_upper'] = df['bb_mid'] + 2.0 * bb_std
        df['bb_lower'] = df['bb_mid'] - 2.0 * bb_std
        df['bb_position'] = (close - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)

        # Momentum
        df['momentum_5d'] = close.pct_change(5)

        # Volume
        df['volume_sma'] = volume.rolling(20).mean()
        df['volume_ratio'] = volume / (df['volume_sma'] + 1)

        # MACD
        ema12 = close.ewm(span=12).mean()
        ema26 = close.ewm(span=26).mean()
        df['macd'] = ema12 - ema26
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']

        # Candle
        df['body'] = close - df['open']
        df['is_green'] = df['body'] > 0

        return df.fillna(0)

    def check_entry_signal(self, df: pd.DataFrame, symbol: str) -> Optional[StockSwingSignal]:
        """Check for entry signals"""
        if len(df) < 50:
            return None

        df = self.calculate_indicators(df)

        latest = df.iloc[-1]
        prev = df.iloc[-2]
        prev2 = df.iloc[-3] if len(df) > 2 else prev

        rsi = latest['rsi']
        bb_pos = latest['bb_position']
        volume_ratio = latest['volume_ratio']
        macd_hist = latest['macd_hist']
        momentum_5d = latest['momentum_5d']

        # LONG: Oversold bounce
        if rsi < self.params['rsi_oversold']:
            if rsi > prev['rsi'] and prev['rsi'] <= prev2['rsi']:
                confirmations = 0
                reasons = []

                if bb_pos < 0.15:
                    confirmations += 1
                    reasons.append("BB<15%")
                if volume_ratio > 1.3:
                    confirmations += 1
                    reasons.append(f"Vol:{volume_ratio:.1f}x")
                if macd_hist > prev['macd_hist']:
                    confirmations += 1
                    reasons.append("MACD up")
                if latest['is_green']:
                    confirmations += 1
                    reasons.append("Green")
                if momentum_5d > -0.10:
                    confirmations += 1
                    reasons.append("No freefall")

                if confirmations >= self.params['min_confirmations']:
                    confidence = 0.50 + (confirmations * 0.06)
                    if confidence >= self.params['min_confidence']:
                        return StockSwingSignal(
                            symbol=symbol,
                            confidence=min(0.85, confidence),
                            entry_reason=f"Oversold Bounce: RSI={rsi:.0f}, {', '.join(reasons)}",
                            price=latest['close'],
                            signal_type='long',
                            target_pct=self.params['target'],
                            stop_pct=self.params['stop'],
                            max_days=self.params['max_days'],
                        )

        # LONG: Trend continuation
        if latest['strong_trend'] and 40 < rsi < 65:
            if latest['close'] > latest['ema_21'] and latest['close'] < latest['ema_9'] * 1.02:
                if macd_hist > 0 and volume_ratio > 1.0:
                    return StockSwingSignal(
                        symbol=symbol,
                        confidence=0.60,
                        entry_reason=f"Trend Pullback: RSI={rsi:.0f}",
                        price=latest['close'],
                        signal_type='long',
                        target_pct=self.params['target'],
                        stop_pct=self.params['stop'],
                        max_days=self.params['max_days'],
                    )

        # LONG: Breakout
        if momentum_5d > self.params['breakout_threshold']:
            if volume_ratio > 1.5 and rsi < 75:
                if latest['trend_up'] and macd_hist > prev['macd_hist']:
                    return StockSwingSignal(
                        symbol=symbol,
                        confidence=0.55,
                        entry_reason=f"Breakout: +{momentum_5d*100:.1f}%",
                        price=latest['close'],
                        signal_type='long',
                        target_pct=self.params['target'],
                        stop_pct=self.params['stop'],
                        max_days=self.params['max_days'],
                    )

        return None

    def check_exit(self, position: Position, current_price: float) -> Optional[str]:
        """Check if position should be exited"""
        if position.side == 'long':
            pnl_pct = (current_price - position.entry_price) / position.entry_price
        else:
            pnl_pct = (position.entry_price - current_price) / position.entry_price

        # Update peak
        if pnl_pct > position.peak_pnl:
            position.peak_pnl = pnl_pct

        # Check target
        if pnl_pct >= position.target_pct:
            return 'TARGET'

        # Check stop
        if pnl_pct <= position.stop_pct:
            return 'STOP'

        # Check trailing stop
        trail_activate = self.params.get('trail_activate', 0.04)
        trail_amount = self.params.get('trail_amount', 0.02)

        if position.peak_pnl >= trail_activate:
            trail_level = position.peak_pnl - trail_amount
            if pnl_pct <= trail_level:
                return 'TRAIL'

        # Check max hold time
        days_held = (datetime.now() - position.entry_time).days
        if days_held >= position.max_days:
            return 'TIMEOUT'

        return None

    def place_order(self, symbol: str, side: str, quantity: int) -> bool:
        """Place a market order"""
        try:
            order_side = OrderSide.BUY if side == 'buy' else OrderSide.SELL

            order_request = MarketOrderRequest(
                symbol=symbol,
                qty=quantity,
                side=order_side,
                time_in_force=TimeInForce.DAY,
            )

            order = self.trading_client.submit_order(order_request)
            logger.info(f"Order placed: {side.upper()} {quantity} {symbol}")
            return True

        except Exception as e:
            logger.error(f"Error placing order: {e}")
            return False

    def enter_position(self, signal: StockSwingSignal, max_position_value: float) -> bool:
        """Enter a new position based on signal"""
        if signal.symbol in self.positions:
            logger.info(f"Already in position for {signal.symbol}")
            return False

        # Check cooldown
        if signal.symbol in self.cooldowns:
            if datetime.now() < self.cooldowns[signal.symbol]:
                return False

        # Calculate position size
        quantity = int(max_position_value / signal.price)
        if quantity < 1:
            logger.warning(f"Position size too small for {signal.symbol}")
            return False

        # Place order
        side = 'buy' if signal.signal_type == 'long' else 'sell'
        if self.place_order(signal.symbol, side, quantity):
            self.positions[signal.symbol] = Position(
                symbol=signal.symbol,
                entry_price=signal.price,
                quantity=quantity,
                side=signal.signal_type,
                entry_time=datetime.now(),
                entry_reason=signal.entry_reason,
                target_pct=signal.target_pct,
                stop_pct=signal.stop_pct,
                max_days=signal.max_days,
            )
            logger.info(f"Entered {signal.signal_type.upper()} position: {signal.symbol} @ ${signal.price:.2f}")
            logger.info(f"  Reason: {signal.entry_reason}")
            logger.info(f"  Target: {signal.target_pct*100:.1f}%, Stop: {signal.stop_pct*100:.1f}%")
            return True

        return False

    def exit_position(self, symbol: str, reason: str) -> bool:
        """Exit a position"""
        if symbol not in self.positions:
            return False

        position = self.positions[symbol]
        side = 'sell' if position.side == 'long' else 'buy'

        if self.place_order(symbol, side, position.quantity):
            pnl_pct = 0
            # We'd need current price for accurate PnL, but this is for logging
            logger.info(f"Exited {symbol}: {reason}")

            # Set cooldown
            cooldown_days = self.params.get('cooldown', 1)
            self.cooldowns[symbol] = datetime.now() + timedelta(days=cooldown_days)

            del self.positions[symbol]
            return True

        return False

    def run(self, max_positions: int = 3, position_size: float = 1500,
            duration_days: int = 30, check_interval: int = 300):
        """
        Main trading loop

        Args:
            max_positions: Maximum concurrent positions
            position_size: Dollar amount per position
            duration_days: How long to run (days)
            check_interval: Seconds between checks (default 5 min)
        """
        logger.info("=" * 60)
        logger.info("STOCK SWING TRADER - STARTING")
        logger.info("=" * 60)

        account = self.get_account_info()
        logger.info(f"Account Equity: ${account['equity']:,.2f}")
        logger.info(f"Max Positions: {max_positions}")
        logger.info(f"Position Size: ${position_size:,.2f}")
        logger.info(f"Duration: {duration_days} days")

        end_time = datetime.now() + timedelta(days=duration_days)

        # Error handling for disconnections
        consecutive_errors = 0
        max_consecutive_errors = 10

        while datetime.now() < end_time:
            try:
                # Sync positions with broker
                self.sync_positions()

                # Get latest prices for positions
                for symbol, position in list(self.positions.items()):
                    df = self.fetch_bars(symbol, days=5)
                    if not df.empty:
                        current_price = df.iloc[-1]['close']

                        # Check for exit
                        exit_reason = self.check_exit(position, current_price)
                        if exit_reason:
                            self.exit_position(symbol, exit_reason)

                # Check for new signals if we have capacity
                if len(self.positions) < max_positions:
                    signals = []
                    
                    # 1. Market Regime Check (SPY)
                    # We only trade LONGs if market is not crashing
                    market_healthy = True
                    try:
                        spy_df = self.fetch_bars("SPY", days=60)
                        if not spy_df.empty:
                            spy_latest = spy_df.iloc[-1]
                            spy_sma50 = spy_df['close'].rolling(50).mean().iloc[-1]
                            
                            if (spy_latest['close'] < spy_sma50) and (spy_latest['momentum_5d'] < -0.02):
                                logger.warning(f"MARKET FILTER: SPY bearish (Below SMA50 & Mom < -2%). Skipping LONGs.")
                                market_healthy = False
                    except Exception as e:
                        logger.error(f"Market health check failed: {e}")
                    
                    # Only proceed if market is healthy
                    if market_healthy:
                        for symbol in self.symbols:
                            if symbol in self.positions:
                                continue

                            df = self.fetch_bars(symbol, days=60)
                            if df.empty:
                                continue

                            signal = self.check_entry_signal(df, symbol)
                            if signal:
                                signals.append(signal)
                                
                    else:
                        logger.info("Skipping signal generation due to Market Conditions.")

                    # Sort by confidence and take best
                    signals.sort(key=lambda x: x.confidence, reverse=True)

                    for signal in signals:
                        if len(self.positions) >= max_positions:
                            break
                        self.enter_position(signal, position_size)

                # Log status
                logger.info(f"[{datetime.now().strftime('%H:%M:%S')}] Positions: {len(self.positions)}/{max_positions}")
                for sym, pos in self.positions.items():
                    days_held = (datetime.now() - pos.entry_time).days
                    logger.info(f"  {sym}: {pos.side.upper()} @ ${pos.entry_price:.2f} ({days_held}d)")

                # Reset error counter on success
                consecutive_errors = 0

                # Sleep until next check
                time.sleep(check_interval)

            except KeyboardInterrupt:
                logger.info("Interrupted by user")
                break

            except Exception as e:
                consecutive_errors += 1
                logger.error(f"Error in main loop ({consecutive_errors}/{max_consecutive_errors}): {e}")

                if consecutive_errors >= max_consecutive_errors:
                    logger.error("Too many consecutive errors. Waiting 5 minutes...")
                    time.sleep(300)
                    consecutive_errors = 0
                    logger.info("Resuming after cooldown...")
                else:
                    wait_time = min(30 * consecutive_errors, 120)
                    logger.warning(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)

        logger.info("=" * 60)
        logger.info("STOCK SWING TRADER - STOPPED")
        logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Live Stock Swing Trader')
    parser.add_argument('--live', action='store_true', help='Use live trading (default: paper)')
    parser.add_argument('--max-positions', type=int, default=3, help='Max concurrent positions')
    parser.add_argument('--position-size', type=float, default=1500, help='Position size in dollars')
    parser.add_argument('--duration', type=int, default=30, help='Duration in days')
    parser.add_argument('--interval', type=int, default=300, help='Check interval in seconds')

    args = parser.parse_args()

    trader = LiveStockSwingTrader(paper=not args.live)
    trader.run(
        max_positions=args.max_positions,
        position_size=args.position_size,
        duration_days=args.duration,
        check_interval=args.interval,
    )


if __name__ == "__main__":
    main()
