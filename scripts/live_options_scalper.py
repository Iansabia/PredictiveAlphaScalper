#!/usr/bin/env python3
"""
Live Options Scalper - Trade options on Alpaca based on the validated strategy.

This script:
1. Monitors all 18 profitable symbols in real-time
2. Generates signals using the OptionsScalper strategy
3. Places options orders via Alpaca Options API
4. Manages positions (trailing stops, targets, timeouts)
5. Includes logging and risk controls

Usage:
    python scripts/live_options_scalper.py [--paper] [--dry-run] [--max-positions N]
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import argparse
from datetime import datetime, timedelta, date
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any
from enum import Enum
import json

from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import numpy as np
from loguru import logger

# Alpaca imports
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderStatus, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, OptionLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame as TF, TimeFrameUnit

# Our strategy
from src.strategy.options_scalper import OptionsScalper, OptionType
from profitable_symbols import PROFITABLE_SYMBOLS


# Configure logging
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>",
    level="INFO"
)
logger.add(
    "logs/options_scalper_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="7 days",
    level="DEBUG"
)


@dataclass
class LivePosition:
    """Tracks an open options position"""
    symbol: str                     # Underlying symbol
    option_symbol: str              # Option contract symbol (e.g., TSLA251212C00445000)
    option_type: str                # 'call' or 'put'
    contracts: int                  # Number of contracts
    entry_price: float              # Entry price per contract
    entry_time: datetime

    target_price: float             # Price to exit for profit
    stop_price: float               # Price to exit for loss
    max_hold_time: datetime         # Time-based exit

    # Trailing stop tracking
    peak_price: float = 0.0
    trailing_active: bool = False

    # Order tracking
    entry_order_id: Optional[str] = None
    exit_order_id: Optional[str] = None

    def __post_init__(self):
        self.peak_price = self.entry_price


class LiveOptionsScalper:
    """
    Live trading engine for options scalping strategy.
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
        self.symbols = symbols or PROFITABLE_SYMBOLS

        # Initialize clients
        api_key = os.getenv('ALPACA_API_KEY')
        secret_key = os.getenv('ALPACA_SECRET_KEY')

        self.trading = TradingClient(api_key, secret_key, paper=paper)
        self.stock_data = StockHistoricalDataClient(api_key, secret_key)
        self.option_data = OptionHistoricalDataClient(api_key, secret_key)

        # Strategy
        self.scalper = OptionsScalper()

        # Position tracking
        self.positions: Dict[str, LivePosition] = {}
        self.completed_trades: List[Dict] = []

        # Risk management
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.max_daily_loss = -1000  # Stop trading if down $1000
        self.max_daily_trades = 50    # Max trades per day

        # Cooldown tracking (prevent re-entry too soon)
        self.cooldowns: Dict[str, datetime] = {}
        self.cooldown_minutes = 5

        logger.info(f"LiveOptionsScalper initialized")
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
            'day_trade_count': account.daytrade_count,
        }

    def is_market_open(self) -> bool:
        """Check if market is open"""
        clock = self.trading.get_clock()
        return clock.is_open

    def get_stock_bars(self, symbol: str, bars: int = 50) -> pd.DataFrame:
        """Fetch recent 5-minute bars for a symbol"""
        try:
            tf = TF(5, TimeFrameUnit.Minute)
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=tf,
                start=datetime.now() - timedelta(hours=6),
                end=datetime.now()
            )
            bars_data = self.stock_data.get_stock_bars(request)

            if symbol not in bars_data.data:
                return pd.DataFrame()

            df = pd.DataFrame([{
                'timestamp': b.timestamp,
                'open': b.open,
                'high': b.high,
                'low': b.low,
                'close': b.close,
                'volume': b.volume
            } for b in bars_data.data[symbol]])

            df.set_index('timestamp', inplace=True)
            return df.tail(bars)

        except Exception as e:
            logger.error(f"Error fetching bars for {symbol}: {e}")
            return pd.DataFrame()

    def find_atm_option(
        self,
        symbol: str,
        option_type: str,
        underlying_price: float,
        max_dte: int = 3
    ) -> Optional[Dict]:
        """
        Find the best ATM option contract for scalping.

        Returns dict with:
            - symbol: option contract symbol
            - strike: strike price
            - expiration: expiration date
            - quote: latest quote (bid/ask)
        """
        try:
            from alpaca.trading.requests import GetOptionContractsRequest
            from alpaca.trading.enums import ContractType, AssetStatus

            # Calculate expiration range
            today = date.today()
            max_exp = today + timedelta(days=max_dte)

            # Find contracts
            request = GetOptionContractsRequest(
                underlying_symbols=[symbol],
                expiration_date_gte=today,
                expiration_date_lte=max_exp,
                strike_price_gte=str(underlying_price * 0.95),
                strike_price_lte=str(underlying_price * 1.05),
                type=ContractType.CALL if option_type == 'call' else ContractType.PUT,
                status=AssetStatus.ACTIVE,
            )

            contracts = self.trading.get_option_contracts(request)

            if not contracts or not contracts.option_contracts:
                logger.warning(f"No {option_type} contracts found for {symbol}")
                return None

            # Find closest to ATM with good liquidity
            best_contract = None
            best_score = float('inf')

            for contract in contracts.option_contracts:
                strike = float(contract.strike_price)
                strike_distance = abs(strike - underlying_price) / underlying_price

                # Score: prefer ATM (low distance) and nearer expiry
                days_to_exp = (contract.expiration_date - today).days
                score = strike_distance * 100 + days_to_exp * 0.1

                # Prefer contracts with open interest
                try:
                    oi = int(contract.open_interest) if contract.open_interest else 0
                    if oi > 100:
                        score -= 1
                except (ValueError, TypeError):
                    pass

                if score < best_score:
                    best_score = score
                    best_contract = contract

            if not best_contract:
                return None

            # Get latest quote
            try:
                quote_request = OptionLatestQuoteRequest(
                    symbol_or_symbols=[best_contract.symbol]
                )
                quotes = self.option_data.get_option_latest_quote(quote_request)
                quote = quotes.get(best_contract.symbol)

                if quote:
                    bid = float(quote.bid_price) if quote.bid_price else 0
                    ask = float(quote.ask_price) if quote.ask_price else 0
                    mid = (bid + ask) / 2 if bid and ask else 0
                else:
                    # Fallback to close price
                    mid = float(best_contract.close_price) if best_contract.close_price else 0
                    bid = mid * 0.98
                    ask = mid * 1.02

            except Exception as e:
                logger.warning(f"Could not get quote for {best_contract.symbol}: {e}")
                mid = float(best_contract.close_price) if best_contract.close_price else 0
                bid = mid * 0.98
                ask = mid * 1.02

            # Fallback if mid is 0 (market closed)
            if mid <= 0 and best_contract.close_price:
                mid = float(best_contract.close_price)
                bid = mid * 0.98
                ask = mid * 1.02

            return {
                'symbol': best_contract.symbol,
                'strike': float(best_contract.strike_price),
                'expiration': best_contract.expiration_date,
                'type': option_type,
                'bid': bid,
                'ask': ask,
                'mid': mid,
                'days_to_exp': (best_contract.expiration_date - today).days
            }

        except Exception as e:
            logger.error(f"Error finding option for {symbol}: {e}")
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

            # Get price data
            df = self.get_stock_bars(symbol)
            if df.empty or len(df) < 30:
                continue

            # Generate signals
            strategy_signals = self.scalper.analyze(df, symbol)

            for sig in strategy_signals:
                if sig.confidence >= 0.65:
                    signals.append({
                        'symbol': symbol,
                        'type': sig.option_type.value,
                        'confidence': sig.confidence,
                        'reason': sig.entry_reason,
                        'underlying_price': sig.underlying_price,
                        'target_pct': sig.target_pct,
                        'stop_pct': sig.stop_pct,
                        'max_hold_minutes': sig.max_hold_minutes,
                    })

        # Sort by confidence
        signals.sort(key=lambda x: x['confidence'], reverse=True)
        return signals

    def open_position(self, signal: Dict) -> bool:
        """Open a new options position based on signal"""
        symbol = signal['symbol']
        option_type = signal['type']
        underlying_price = signal['underlying_price']

        # Find ATM option
        option = self.find_atm_option(symbol, option_type, underlying_price)
        if not option:
            logger.warning(f"Could not find suitable option for {symbol}")
            return False

        # Calculate position size
        option_price = option['ask']  # Buy at ask
        if option_price <= 0:
            logger.warning(f"Invalid option price for {option['symbol']}: {option_price}")
            return False

        # Each contract is 100 shares
        contract_cost = option_price * 100
        contracts = max(1, int(self.position_size_usd / contract_cost))

        # Calculate exit prices
        target_pct = signal['target_pct']
        stop_pct = signal['stop_pct']
        target_price = option_price * (1 + target_pct)
        stop_price = option_price * (1 + stop_pct)
        max_hold = datetime.now() + timedelta(minutes=signal['max_hold_minutes'])

        logger.info(f"")
        logger.info(f"{'='*60}")
        logger.info(f"OPENING POSITION: {symbol} {option_type.upper()}")
        logger.info(f"{'='*60}")
        logger.info(f"  Option: {option['symbol']}")
        logger.info(f"  Strike: ${option['strike']:.2f}, Expires: {option['expiration']}")
        logger.info(f"  Price: ${option_price:.2f} (bid: ${option['bid']:.2f}, ask: ${option['ask']:.2f})")
        logger.info(f"  Contracts: {contracts} (${contract_cost * contracts:.2f})")
        logger.info(f"  Target: ${target_price:.2f} (+{target_pct*100:.0f}%)")
        logger.info(f"  Stop: ${stop_price:.2f} ({stop_pct*100:.0f}%)")
        logger.info(f"  Reason: {signal['reason']}")
        logger.info(f"  Confidence: {signal['confidence']:.0%}")

        if self.dry_run:
            logger.info(f"  [DRY RUN - No order placed]")
            order_id = f"dry-run-{datetime.now().timestamp()}"
        else:
            try:
                # Place order
                request = MarketOrderRequest(
                    symbol=option['symbol'],
                    qty=contracts,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.DAY
                )
                order = self.trading.submit_order(request)
                order_id = str(order.id)
                logger.info(f"  Order placed: {order_id}")

            except Exception as e:
                logger.error(f"  Failed to place order: {e}")
                return False

        # Create position record
        position = LivePosition(
            symbol=symbol,
            option_symbol=option['symbol'],
            option_type=option_type,
            contracts=contracts,
            entry_price=option_price,
            entry_time=datetime.now(),
            target_price=target_price,
            stop_price=stop_price,
            max_hold_time=max_hold,
            entry_order_id=order_id
        )

        self.positions[symbol] = position
        self.daily_trades += 1

        return True

    def check_exits(self):
        """Check all open positions for exit conditions"""
        positions_to_close = []

        for symbol, position in self.positions.items():
            # Get current option quote
            try:
                quote_request = OptionLatestQuoteRequest(
                    symbol_or_symbols=[position.option_symbol]
                )
                quotes = self.option_data.get_option_latest_quote(quote_request)
                quote = quotes.get(position.option_symbol)

                if quote:
                    current_price = float(quote.bid_price) if quote.bid_price else 0
                else:
                    continue

            except Exception as e:
                logger.error(f"Error getting quote for {position.option_symbol}: {e}")
                continue

            if current_price <= 0:
                continue

            # Track peak for trailing stop
            if current_price > position.peak_price:
                position.peak_price = current_price

            exit_reason = None

            # Check target hit
            if current_price >= position.target_price:
                exit_reason = "TARGET"

            # Check stop hit
            elif current_price <= position.stop_price:
                exit_reason = "STOP"

            # Check time-based exit
            elif datetime.now() >= position.max_hold_time:
                exit_reason = "TIMEOUT"

            # Check trailing stop (if activated)
            elif not position.trailing_active:
                # Activate trailing if up 5%
                if current_price >= position.entry_price * 1.05:
                    position.trailing_active = True
                    logger.info(f"[{symbol}] Trailing stop activated at ${current_price:.2f}")
            else:
                # Trail 3% behind peak
                trail_price = position.peak_price * 0.97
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
        position: LivePosition,
        exit_price: float,
        reason: str
    ):
        """Close an options position"""
        pnl_per_contract = (exit_price - position.entry_price) * 100
        total_pnl = pnl_per_contract * position.contracts
        pnl_pct = (exit_price - position.entry_price) / position.entry_price * 100

        hold_time = (datetime.now() - position.entry_time).total_seconds() / 60

        logger.info(f"")
        logger.info(f"{'='*60}")
        logger.info(f"CLOSING POSITION: {symbol} - {reason}")
        logger.info(f"{'='*60}")
        logger.info(f"  Option: {position.option_symbol}")
        logger.info(f"  Entry: ${position.entry_price:.2f} -> Exit: ${exit_price:.2f}")
        logger.info(f"  P/L: ${total_pnl:+.2f} ({pnl_pct:+.1f}%)")
        logger.info(f"  Hold time: {hold_time:.1f} min")

        if not self.dry_run:
            try:
                # Place sell order
                request = MarketOrderRequest(
                    symbol=position.option_symbol,
                    qty=position.contracts,
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.DAY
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
            'option_symbol': position.option_symbol,
            'option_type': position.option_type,
            'entry_price': position.entry_price,
            'exit_price': exit_price,
            'contracts': position.contracts,
            'pnl': total_pnl,
            'pnl_pct': pnl_pct,
            'hold_minutes': hold_time,
            'exit_reason': reason,
            'entry_time': position.entry_time.isoformat(),
            'exit_time': datetime.now().isoformat()
        })

        # Update daily P/L
        self.daily_pnl += total_pnl

        # Remove from positions
        del self.positions[symbol]

        # Set cooldown
        self.cooldowns[symbol] = datetime.now() + timedelta(minutes=self.cooldown_minutes)

    def print_status(self):
        """Print current status"""
        logger.info("")
        logger.info(f"--- Status @ {datetime.now().strftime('%H:%M:%S')} ---")
        logger.info(f"Positions: {len(self.positions)}/{self.max_positions}")
        logger.info(f"Daily trades: {self.daily_trades}, P/L: ${self.daily_pnl:+.2f}")

        for symbol, pos in self.positions.items():
            try:
                quote_request = OptionLatestQuoteRequest(
                    symbol_or_symbols=[pos.option_symbol]
                )
                quotes = self.option_data.get_option_latest_quote(quote_request)
                quote = quotes.get(pos.option_symbol)
                current = float(quote.bid_price) if quote and quote.bid_price else pos.entry_price
            except:
                current = pos.entry_price

            pnl_pct = (current - pos.entry_price) / pos.entry_price * 100
            hold_min = (datetime.now() - pos.entry_time).total_seconds() / 60

            logger.info(f"  {symbol}: ${pos.entry_price:.2f} -> ${current:.2f} ({pnl_pct:+.1f}%) [{hold_min:.0f}m]")

    def run(self, duration_hours: float = 6.5):
        """Main trading loop"""
        logger.info("")
        logger.info("="*60)
        logger.info("LIVE OPTIONS SCALPER STARTED")
        logger.info("="*60)

        # Check account
        account = self.get_account_info()
        logger.info(f"Account: ${account['equity']:.2f} equity, ${account['buying_power']:.2f} buying power")

        if not self.dry_run:
            logger.info("")
            logger.warning("*** LIVE TRADING MODE ***")
            logger.warning("Real orders will be placed!")
            logger.info("")
            time.sleep(3)

        end_time = datetime.now() + timedelta(hours=duration_hours)
        last_status = datetime.now()

        while datetime.now() < end_time:
            try:
                # Check if market is open
                if not self.is_market_open():
                    logger.info("Market closed. Waiting...")
                    time.sleep(60)
                    continue

                # Check risk limits
                if self.daily_pnl <= self.max_daily_loss:
                    logger.error(f"Daily loss limit hit: ${self.daily_pnl:.2f}")
                    break

                if self.daily_trades >= self.max_daily_trades:
                    logger.warning(f"Daily trade limit hit: {self.daily_trades}")
                    break

                # Check for exit conditions
                self.check_exits()

                # Look for new trades if we have capacity
                if len(self.positions) < self.max_positions:
                    signals = self.check_for_signals()

                    for signal in signals:
                        if len(self.positions) >= self.max_positions:
                            break

                        self.open_position(signal)
                        time.sleep(1)  # Prevent rapid-fire orders

                # Print status every minute
                if (datetime.now() - last_status).total_seconds() >= 60:
                    self.print_status()
                    last_status = datetime.now()

                # Wait before next iteration
                time.sleep(15)  # Check every 15 seconds

            except KeyboardInterrupt:
                logger.info("Interrupted by user")
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                time.sleep(30)

        # End of day summary
        self.print_summary()

    def print_summary(self):
        """Print end-of-day summary"""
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
        logger.info(f"Total P/L: ${self.daily_pnl:+.2f}")

        if wins:
            logger.info(f"Avg win: ${np.mean([t['pnl'] for t in wins]):.2f}")
        if losses:
            logger.info(f"Avg loss: ${np.mean([t['pnl'] for t in losses]):.2f}")

        # Save trades to file
        filename = f"trades_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filename, 'w') as f:
            json.dump({
                'summary': {
                    'total_trades': len(self.completed_trades),
                    'wins': len(wins),
                    'losses': len(losses),
                    'total_pnl': self.daily_pnl
                },
                'trades': self.completed_trades
            }, f, indent=2)
        logger.info(f"Trades saved to {filename}")


def main():
    parser = argparse.ArgumentParser(description='Live Options Scalper')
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
    parser.add_argument('--duration', type=float, default=6.5,
                        help='Trading duration in hours (default: 6.5)')

    args = parser.parse_args()

    # Create logs directory
    os.makedirs('logs', exist_ok=True)

    paper = not args.live

    scalper = LiveOptionsScalper(
        paper=paper,
        dry_run=args.dry_run,
        max_positions=args.max_positions,
        position_size_usd=args.position_size
    )

    scalper.run(duration_hours=args.duration)


if __name__ == "__main__":
    main()
