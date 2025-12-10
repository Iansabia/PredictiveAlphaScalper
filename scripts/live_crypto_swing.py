#!/usr/bin/env python3
"""
Live Crypto Swing Trader - 24/7 automated crypto trading

This script:
1. Monitors profitable crypto symbols 24/7
2. Uses 1-hour bars for signal generation
3. Places crypto orders via Alpaca API
4. Manages positions (trailing stops, targets, timeouts)
5. Works when stock market is closed!

Usage:
    python scripts/live_crypto_swing.py [--paper] [--dry-run] [--max-positions N]
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import argparse
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any
import json

from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import numpy as np
from loguru import logger

# Alpaca imports
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame

# Our OPTIMIZED strategy (94.9% probability of profit!)
from src.strategy.crypto_swing_optimized import OptimizedCryptoSwingTrader


# VALIDATED PROFITABLE CRYPTOS - 94.9% probability of profit!
# Based on 90-day backtest + 50,000 Monte Carlo simulations
PROFITABLE_CRYPTOS = [
    'SUSHI/USD',  # 78% win rate, $800 profit - TOP PERFORMER
    'GRT/USD',    # 55% win rate, $702 profit
    'BCH/USD',    # 57% win rate, $226 profit
    'BAT/USD',    # 50% win rate, $152 profit
    'XTZ/USD',    # 56% win rate, $78 profit
    'LINK/USD',   # 61% win rate (marginal)
    'CRV/USD',    # 46% win rate (marginal)
]

# WINNING PARAMETERS (validated with Monte Carlo)
STRATEGY_PARAMS = {
    'target_pct': 0.03,          # 3% target
    'stop_pct': -0.018,          # 1.8% stop (1.67:1 R:R)
    'rsi_oversold': 28,          # Entry when RSI < 28
    'min_confirmations': 3,      # Need 3+ confirmations
    'min_confidence': 0.75,      # 75% confidence minimum
    'breakout_threshold': 0.015, # 1.5% for breakout
    'position_size_pct': 0.25,   # 25% per trade
    'trailing_activation': 0.015,# Trailing at 1.5%
    'trailing_pct': 0.008,       # Trail 0.8%
    'max_hold_hours': 48,        # 48h max hold
    'cooldown_hours': 3,         # 3h cooldown
}


# Configure logging
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>",
    level="INFO"
)
logger.add(
    "logs/crypto_swing_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="7 days",
    level="DEBUG"
)


@dataclass
class CryptoPosition:
    """Tracks an open crypto position"""
    symbol: str                     # e.g., 'BTC/USD'
    qty: float                      # Amount of crypto
    entry_price: float              # Entry price
    entry_time: datetime

    target_price: float             # Price to exit for profit
    stop_price: float               # Price to exit for loss
    max_hold_time: datetime         # Time-based exit

    # Trailing stop tracking
    peak_price: float = 0.0
    trailing_active: bool = False

    def __post_init__(self):
        self.peak_price = self.entry_price


class LiveCryptoSwingTrader:
    """
    Live trading engine for crypto swing strategy.
    Works 24/7 - crypto never sleeps!
    """

    def __init__(
        self,
        paper: bool = True,
        dry_run: bool = False,
        max_positions: int = 3,
        position_size_usd: float = 500,
        symbols: List[str] = None
    ):
        self.paper = paper
        self.dry_run = dry_run
        self.max_positions = max_positions
        self.position_size_usd = position_size_usd
        self.symbols = symbols or PROFITABLE_CRYPTOS

        # Initialize clients
        api_key = os.getenv('ALPACA_API_KEY')
        secret_key = os.getenv('ALPACA_SECRET_KEY')

        self.trading = TradingClient(api_key, secret_key, paper=paper)
        self.crypto_data = CryptoHistoricalDataClient()  # No auth needed for crypto data

        # Strategy - OPTIMIZED with validated params
        self.trader = OptimizedCryptoSwingTrader(params=STRATEGY_PARAMS)

        # Position tracking
        self.positions: Dict[str, CryptoPosition] = {}
        self.completed_trades: List[Dict] = []

        # Risk management
        self.total_pnl = 0.0
        self.total_trades = 0
        self.max_loss = -1000  # Stop trading if down $1000

        # Cooldown tracking
        self.cooldowns: Dict[str, datetime] = {}
        self.cooldown_hours = 2  # Wait 2 hours after closing a position

        logger.info(f"LiveCryptoSwingTrader initialized")
        logger.info(f"  Paper: {paper}, Dry-run: {dry_run}")
        logger.info(f"  Max positions: {max_positions}, Position size: ${position_size_usd}")
        logger.info(f"  Symbols: {len(self.symbols)} ({', '.join(self.symbols[:5])}...)")

    def get_account_info(self) -> Dict:
        """Get current account info"""
        account = self.trading.get_account()
        return {
            'equity': float(account.equity),
            'cash': float(account.cash),
            'buying_power': float(account.buying_power),
            'crypto_buying_power': float(account.non_marginable_buying_power),
        }

    def get_crypto_bars(self, symbol: str, hours: int = 100) -> pd.DataFrame:
        """Fetch recent 1-hour bars for a crypto symbol"""
        try:
            request = CryptoBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Hour,
                start=datetime.now() - timedelta(hours=hours),
                end=datetime.now()
            )
            bars = self.crypto_data.get_crypto_bars(request)

            if symbol not in bars.data or len(bars.data[symbol]) == 0:
                return pd.DataFrame()

            df = pd.DataFrame([{
                'timestamp': b.timestamp,
                'open': b.open,
                'high': b.high,
                'low': b.low,
                'close': b.close,
                'volume': b.volume
            } for b in bars.data[symbol]])

            df.set_index('timestamp', inplace=True)
            return df

        except Exception as e:
            logger.error(f"Error fetching bars for {symbol}: {e}")
            return pd.DataFrame()

    def get_current_price(self, symbol: str) -> Optional[float]:
        """Get current price for a crypto symbol"""
        try:
            request = CryptoBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Minute,
                start=datetime.now() - timedelta(minutes=5),
                end=datetime.now()
            )
            bars = self.crypto_data.get_crypto_bars(request)

            if symbol in bars.data and len(bars.data[symbol]) > 0:
                return float(bars.data[symbol][-1].close)

            return None

        except Exception as e:
            logger.error(f"Error getting price for {symbol}: {e}")
            return None

    def check_for_signals(self) -> List[Dict]:
        """Check all symbols for trading signals"""
        signals = []

        for symbol in self.symbols:
            # Skip if already have position
            if symbol in self.positions:
                continue

            # Skip if in cooldown
            if symbol in self.cooldowns:
                if datetime.now() < self.cooldowns[symbol]:
                    continue
                else:
                    del self.cooldowns[symbol]

            # Get price data (1-hour bars)
            df = self.get_crypto_bars(symbol)
            if df.empty or len(df) < 50:
                continue

            # Generate signals
            strategy_signals = self.trader.analyze(df, symbol)

            for sig in strategy_signals:
                if sig.confidence >= 0.60:
                    signals.append({
                        'symbol': symbol,
                        'confidence': sig.confidence,
                        'reason': sig.entry_reason,
                        'price': sig.price,
                        'target_pct': sig.target_pct,
                        'stop_pct': sig.stop_pct,
                        'max_hold_hours': sig.max_hold_hours,
                    })

        # Sort by confidence
        signals.sort(key=lambda x: x['confidence'], reverse=True)
        return signals

    def open_position(self, signal: Dict) -> bool:
        """Open a new crypto position based on signal"""
        symbol = signal['symbol']
        price = signal['price']

        # Calculate position size
        qty = self.position_size_usd / price

        # Calculate exit prices
        target_pct = signal['target_pct']
        stop_pct = signal['stop_pct']
        target_price = price * (1 + target_pct)
        stop_price = price * (1 + stop_pct)
        max_hold = datetime.now() + timedelta(hours=signal['max_hold_hours'])

        logger.info(f"")
        logger.info(f"{'='*60}")
        logger.info(f"OPENING POSITION: {symbol}")
        logger.info(f"{'='*60}")
        logger.info(f"  Price: ${price:.4f}")
        logger.info(f"  Quantity: {qty:.6f} (~${self.position_size_usd:.2f})")
        logger.info(f"  Target: ${target_price:.4f} (+{target_pct*100:.1f}%)")
        logger.info(f"  Stop: ${stop_price:.4f} ({stop_pct*100:.1f}%)")
        logger.info(f"  Max hold: {signal['max_hold_hours']}h")
        logger.info(f"  Reason: {signal['reason']}")
        logger.info(f"  Confidence: {signal['confidence']:.0%}")

        if self.dry_run:
            logger.info(f"  [DRY RUN - No order placed]")
        else:
            try:
                # Place order - use notional for crypto (dollar amount)
                request = MarketOrderRequest(
                    symbol=symbol.replace('/', ''),  # BTC/USD -> BTCUSD
                    notional=self.position_size_usd,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.GTC  # Good til cancelled for crypto
                )
                order = self.trading.submit_order(request)
                logger.info(f"  Order placed: {order.id}")

                # Update qty with actual filled qty
                time.sleep(2)  # Wait for fill
                filled_order = self.trading.get_order_by_id(order.id)
                if filled_order.filled_qty:
                    qty = float(filled_order.filled_qty)
                    if filled_order.filled_avg_price:
                        price = float(filled_order.filled_avg_price)
                        # Recalculate targets based on actual fill
                        target_price = price * (1 + target_pct)
                        stop_price = price * (1 + stop_pct)

            except Exception as e:
                logger.error(f"  Failed to place order: {e}")
                return False

        # Create position record
        position = CryptoPosition(
            symbol=symbol,
            qty=qty,
            entry_price=price,
            entry_time=datetime.now(),
            target_price=target_price,
            stop_price=stop_price,
            max_hold_time=max_hold,
        )

        self.positions[symbol] = position
        self.total_trades += 1

        return True

    def check_exits(self):
        """Check all open positions for exit conditions"""
        positions_to_close = []

        for symbol, position in self.positions.items():
            # Get current price
            current_price = self.get_current_price(symbol)
            if not current_price:
                continue

            # Track peak for trailing stop
            if current_price > position.peak_price:
                position.peak_price = current_price

            exit_reason = None
            pnl_pct = (current_price - position.entry_price) / position.entry_price

            # Check target hit
            if current_price >= position.target_price:
                exit_reason = "TARGET"

            # Check stop hit
            elif current_price <= position.stop_price:
                exit_reason = "STOP"

            # Check time-based exit
            elif datetime.now() >= position.max_hold_time:
                exit_reason = "TIMEOUT"

            # Check trailing stop
            elif not position.trailing_active:
                # Activate trailing if up 1.5%
                if pnl_pct >= self.trader.params['trailing_activation']:
                    position.trailing_active = True
                    logger.info(f"[{symbol}] Trailing stop activated at ${current_price:.4f} (+{pnl_pct*100:.1f}%)")
            else:
                # Trail behind peak
                trail_pct = self.trader.params['trailing_pct']
                trail_price = position.peak_price * (1 - trail_pct)
                if current_price <= trail_price:
                    exit_reason = "TRAIL"

            if exit_reason:
                positions_to_close.append((symbol, position, current_price, exit_reason))

        # Close positions
        for symbol, position, exit_price, reason in positions_to_close:
            self.close_position(symbol, position, exit_price, reason)

    def close_position(
        self,
        symbol: str,
        position: CryptoPosition,
        exit_price: float,
        reason: str
    ):
        """Close a crypto position"""
        pnl = (exit_price - position.entry_price) * position.qty
        pnl_pct = (exit_price - position.entry_price) / position.entry_price * 100

        hold_time = (datetime.now() - position.entry_time).total_seconds() / 3600  # hours

        logger.info(f"")
        logger.info(f"{'='*60}")
        logger.info(f"CLOSING POSITION: {symbol} - {reason}")
        logger.info(f"{'='*60}")
        logger.info(f"  Entry: ${position.entry_price:.4f} -> Exit: ${exit_price:.4f}")
        logger.info(f"  P/L: ${pnl:+.2f} ({pnl_pct:+.1f}%)")
        logger.info(f"  Hold time: {hold_time:.1f}h")

        if not self.dry_run:
            try:
                # Place sell order
                request = MarketOrderRequest(
                    symbol=symbol.replace('/', ''),  # BTC/USD -> BTCUSD
                    qty=position.qty,
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.GTC
                )
                order = self.trading.submit_order(request)
                logger.info(f"  Exit order placed: {order.id}")

            except Exception as e:
                logger.error(f"  Failed to close position: {e}")
                return
        else:
            logger.info(f"  [DRY RUN - No order placed]")

        # Record trade
        self.completed_trades.append({
            'symbol': symbol,
            'entry_price': position.entry_price,
            'exit_price': exit_price,
            'qty': position.qty,
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'hold_hours': hold_time,
            'exit_reason': reason,
            'entry_time': position.entry_time.isoformat(),
            'exit_time': datetime.now().isoformat()
        })

        # Update total P/L
        self.total_pnl += pnl

        # Remove from positions
        del self.positions[symbol]

        # Set cooldown
        self.cooldowns[symbol] = datetime.now() + timedelta(hours=self.cooldown_hours)

    def print_status(self):
        """Print current status"""
        logger.info("")
        logger.info(f"--- Status @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---")
        logger.info(f"Positions: {len(self.positions)}/{self.max_positions}")
        logger.info(f"Total trades: {self.total_trades}, P/L: ${self.total_pnl:+.2f}")

        for symbol, pos in self.positions.items():
            current = self.get_current_price(symbol) or pos.entry_price
            pnl_pct = (current - pos.entry_price) / pos.entry_price * 100
            hold_hrs = (datetime.now() - pos.entry_time).total_seconds() / 3600

            trail_status = "TRAILING" if pos.trailing_active else ""
            logger.info(f"  {symbol}: ${pos.entry_price:.4f} -> ${current:.4f} ({pnl_pct:+.1f}%) [{hold_hrs:.1f}h] {trail_status}")

    def run(self, duration_hours: float = 24):
        """Main trading loop - runs 24/7"""
        logger.info("")
        logger.info("="*60)
        logger.info("LIVE CRYPTO SWING TRADER STARTED")
        logger.info("="*60)
        logger.info("24/7 Mode - Crypto never sleeps!")

        # Check account
        try:
            account = self.get_account_info()
            logger.info(f"Account: ${account['equity']:.2f} equity")
        except Exception as e:
            logger.warning(f"Could not get account info: {e}")

        if not self.dry_run:
            logger.info("")
            logger.warning("*** LIVE TRADING MODE ***")
            logger.warning("Real orders will be placed!")
            logger.info("")
            time.sleep(3)

        end_time = datetime.now() + timedelta(hours=duration_hours)
        last_status = datetime.now()
        last_signal_check = datetime.now() - timedelta(hours=1)  # Check immediately

        consecutive_errors = 0
        max_consecutive_errors = 10

        while datetime.now() < end_time:
            try:
                # Check risk limits
                if self.total_pnl <= self.max_loss:
                    logger.error(f"Loss limit hit: ${self.total_pnl:.2f}")
                    break

                # Check for exit conditions (every minute)
                self.check_exits()

                # Check for new signals every 30 minutes (balance between responsiveness and noise)
                if (datetime.now() - last_signal_check).total_seconds() >= 1800:
                    last_signal_check = datetime.now()

                    if len(self.positions) < self.max_positions:
                        logger.info("Scanning for new opportunities...")
                        signals = self.check_for_signals()

                        for signal in signals:
                            if len(self.positions) >= self.max_positions:
                                break

                            self.open_position(signal)
                            time.sleep(2)

                # Print status every 15 minutes
                if (datetime.now() - last_status).total_seconds() >= 900:
                    self.print_status()
                    last_status = datetime.now()

                # Reset error counter on success
                consecutive_errors = 0

                # Sleep for 1 minute between exit checks
                time.sleep(60)

            except KeyboardInterrupt:
                logger.info("Interrupted by user")
                break
            except Exception as e:
                consecutive_errors += 1
                logger.error(f"Error in main loop ({consecutive_errors}/{max_consecutive_errors}): {e}")

                if consecutive_errors >= max_consecutive_errors:
                    logger.error("Too many consecutive errors. Waiting 5 minutes before retry...")
                    time.sleep(300)  # 5 minute cooldown
                    consecutive_errors = 0
                    logger.info("Resuming after cooldown...")
                else:
                    # Exponential backoff: 30s, 60s, 90s, 120s...
                    wait_time = min(30 * consecutive_errors, 120)
                    logger.warning(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)

        # End summary
        self.print_summary()

    def print_summary(self):
        """Print session summary"""
        logger.info("")
        logger.info("="*60)
        logger.info("SESSION SUMMARY")
        logger.info("="*60)

        if not self.completed_trades:
            logger.info("No completed trades")
            return

        wins = [t for t in self.completed_trades if t['pnl'] > 0]
        losses = [t for t in self.completed_trades if t['pnl'] <= 0]

        logger.info(f"Total trades: {len(self.completed_trades)}")
        logger.info(f"Win rate: {len(wins)/len(self.completed_trades)*100:.1f}%")
        logger.info(f"Total P/L: ${self.total_pnl:+.2f}")

        if wins:
            logger.info(f"Avg win: ${np.mean([t['pnl'] for t in wins]):.2f}")
        if losses:
            logger.info(f"Avg loss: ${np.mean([t['pnl'] for t in losses]):.2f}")

        # By symbol
        by_symbol = {}
        for t in self.completed_trades:
            sym = t['symbol']
            if sym not in by_symbol:
                by_symbol[sym] = {'trades': 0, 'wins': 0, 'pnl': 0}
            by_symbol[sym]['trades'] += 1
            if t['pnl'] > 0:
                by_symbol[sym]['wins'] += 1
            by_symbol[sym]['pnl'] += t['pnl']

        logger.info("\nBy Symbol:")
        for sym, stats in sorted(by_symbol.items(), key=lambda x: x[1]['pnl'], reverse=True):
            win_rate = stats['wins'] / stats['trades'] * 100 if stats['trades'] > 0 else 0
            logger.info(f"  {sym}: {stats['trades']} trades, {win_rate:.0f}% win, ${stats['pnl']:+.2f}")

        # Save trades
        filename = f"crypto_trades_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filename, 'w') as f:
            json.dump({
                'summary': {
                    'total_trades': len(self.completed_trades),
                    'wins': len(wins),
                    'losses': len(losses),
                    'total_pnl': self.total_pnl
                },
                'trades': self.completed_trades
            }, f, indent=2)
        logger.info(f"\nTrades saved to {filename}")


def main():
    parser = argparse.ArgumentParser(description='Live Crypto Swing Trader')
    parser.add_argument('--paper', action='store_true', default=True,
                        help='Use paper trading (default: True)')
    parser.add_argument('--live', action='store_true',
                        help='Use live trading (overrides --paper)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Dry run - no actual orders placed')
    parser.add_argument('--max-positions', type=int, default=3,
                        help='Maximum concurrent positions (default: 3)')
    parser.add_argument('--position-size', type=float, default=500,
                        help='Position size in USD (default: 500)')
    parser.add_argument('--duration', type=float, default=24,
                        help='Trading duration in hours (default: 24)')

    args = parser.parse_args()

    # Create logs directory
    os.makedirs('logs', exist_ok=True)

    paper = not args.live

    trader = LiveCryptoSwingTrader(
        paper=paper,
        dry_run=args.dry_run,
        max_positions=args.max_positions,
        position_size_usd=args.position_size
    )

    trader.run(duration_hours=args.duration)


if __name__ == "__main__":
    main()
