#!/usr/bin/env python3
"""
Comprehensive Backtester for Adaptive Alpha Engine

Tests the engine across multiple assets and market conditions
to validate its effectiveness.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import json
from dotenv import load_dotenv
load_dotenv()

from src.strategy.adaptive_alpha_engine import (
    AdaptiveAlphaEngine,
    OpportunityScore,
    SignalDirection,
    AlphaType,
    MarketRegime
)


@dataclass
class Trade:
    """Record of a single trade"""
    symbol: str
    direction: str
    alpha_type: str
    entry_time: datetime
    entry_price: float
    stop_loss: float
    take_profit: float
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    pnl: float = 0.0
    pnl_pct: float = 0.0
    bars_held: int = 0
    max_favorable: float = 0.0
    max_adverse: float = 0.0


@dataclass
class BacktestResult:
    """Results of a backtest"""
    symbol: str
    start_date: datetime
    end_date: datetime
    initial_capital: float
    final_capital: float
    total_return: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    max_drawdown: float
    sharpe_ratio: float
    trades: List[Trade] = field(default_factory=list)
    equity_curve: List[float] = field(default_factory=list)
    by_alpha_type: Dict[str, Dict] = field(default_factory=dict)
    by_regime: Dict[str, Dict] = field(default_factory=dict)


class AlphaEngineBacktester:
    """
    Backtester that simulates trading using the Adaptive Alpha Engine
    """

    def __init__(
        self,
        initial_capital: float = 100000,
        position_size_pct: float = 0.10,
        commission_pct: float = 0.001,
        slippage_pct: float = 0.0005
    ):
        self.initial_capital = initial_capital
        self.position_size_pct = position_size_pct
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct

        self.engine = AdaptiveAlphaEngine(can_short_crypto=False)

    def backtest(
        self,
        df: pd.DataFrame,
        symbol: str,
        can_short: bool = True
    ) -> BacktestResult:
        """Run backtest on historical data"""
        if len(df) < 250:
            raise ValueError("Need at least 250 bars for backtest")

        capital = self.initial_capital
        equity_curve = [capital]
        trades: List[Trade] = []
        position: Optional[Trade] = None

        # Walk forward through data
        warmup = 200  # Bars needed for indicators

        for i in range(warmup, len(df)):
            # Get data up to current bar
            current_data = df.iloc[:i+1].copy()
            current_bar = df.iloc[i]
            current_time = current_bar.name if isinstance(current_bar.name, datetime) else datetime.now()

            # Check if we have an open position
            if position:
                # Check for exit
                exit_reason, exit_price = self._check_exit(
                    position, current_bar, i - position.bars_held
                )

                if exit_reason:
                    # Close position
                    position.exit_time = current_time
                    position.exit_price = exit_price
                    position.exit_reason = exit_reason
                    position.bars_held = i - warmup - len([t for t in trades if t.exit_time is not None])

                    # Calculate PnL
                    if position.direction == 'LONG':
                        position.pnl = (exit_price - position.entry_price) * \
                                       (capital * self.position_size_pct / position.entry_price)
                    else:
                        position.pnl = (position.entry_price - exit_price) * \
                                       (capital * self.position_size_pct / position.entry_price)

                    # Deduct commission
                    position.pnl -= capital * self.position_size_pct * self.commission_pct * 2

                    position.pnl_pct = position.pnl / (capital * self.position_size_pct)
                    capital += position.pnl

                    trades.append(position)
                    position = None

                else:
                    # Update max favorable/adverse excursion
                    if position.direction == 'LONG':
                        favorable = (current_bar['high'] - position.entry_price) / position.entry_price
                        adverse = (position.entry_price - current_bar['low']) / position.entry_price
                    else:
                        favorable = (position.entry_price - current_bar['low']) / position.entry_price
                        adverse = (current_bar['high'] - position.entry_price) / position.entry_price

                    position.max_favorable = max(position.max_favorable, favorable)
                    position.max_adverse = max(position.max_adverse, adverse)

            else:
                # Look for new entry
                opportunities = self.engine.analyze_asset(current_data, symbol, can_short)

                if opportunities:
                    best_opp = opportunities[0]

                    # Apply slippage to entry
                    slippage = best_opp.entry_price * self.slippage_pct
                    if best_opp.direction == SignalDirection.LONG:
                        entry_price = best_opp.entry_price + slippage
                    else:
                        entry_price = best_opp.entry_price - slippage

                    position = Trade(
                        symbol=symbol,
                        direction='LONG' if best_opp.direction == SignalDirection.LONG else 'SHORT',
                        alpha_type=best_opp.alpha_type.name,
                        entry_time=current_time,
                        entry_price=entry_price,
                        stop_loss=best_opp.stop_loss,
                        take_profit=best_opp.take_profit
                    )

            equity_curve.append(capital)

        # Close any remaining position at end
        if position:
            final_bar = df.iloc[-1]
            position.exit_time = final_bar.name if isinstance(final_bar.name, datetime) else datetime.now()
            position.exit_price = final_bar['close']
            position.exit_reason = 'END_OF_DATA'

            if position.direction == 'LONG':
                position.pnl = (position.exit_price - position.entry_price) * \
                               (capital * self.position_size_pct / position.entry_price)
            else:
                position.pnl = (position.entry_price - position.exit_price) * \
                               (capital * self.position_size_pct / position.entry_price)

            position.pnl -= capital * self.position_size_pct * self.commission_pct * 2
            position.pnl_pct = position.pnl / (capital * self.position_size_pct)
            capital += position.pnl
            trades.append(position)
            equity_curve.append(capital)

        # Calculate results
        return self._calculate_results(
            symbol, df, trades, equity_curve, self.initial_capital, capital
        )

    def _check_exit(
        self, position: Trade, bar: pd.Series, bars_held: int
    ) -> Tuple[Optional[str], Optional[float]]:
        """Check if position should be exited"""
        if position.direction == 'LONG':
            # Stop loss
            if bar['low'] <= position.stop_loss:
                return 'STOP_LOSS', position.stop_loss

            # Take profit
            if bar['high'] >= position.take_profit:
                return 'TAKE_PROFIT', position.take_profit

        else:  # SHORT
            # Stop loss
            if bar['high'] >= position.stop_loss:
                return 'STOP_LOSS', position.stop_loss

            # Take profit
            if bar['low'] <= position.take_profit:
                return 'TAKE_PROFIT', position.take_profit

        # Time-based exit (max 168 hours / 7 days)
        if bars_held > 168:
            return 'TIMEOUT', bar['close']

        return None, None

    def _calculate_results(
        self,
        symbol: str,
        df: pd.DataFrame,
        trades: List[Trade],
        equity_curve: List[float],
        initial_capital: float,
        final_capital: float
    ) -> BacktestResult:
        """Calculate backtest statistics"""
        winning_trades = [t for t in trades if t.pnl > 0]
        losing_trades = [t for t in trades if t.pnl <= 0]

        total_wins = sum(t.pnl for t in winning_trades) if winning_trades else 0
        total_losses = abs(sum(t.pnl for t in losing_trades)) if losing_trades else 0

        # Calculate max drawdown
        peak = equity_curve[0]
        max_dd = 0
        for value in equity_curve:
            if value > peak:
                peak = value
            dd = (peak - value) / peak
            max_dd = max(max_dd, dd)

        # Calculate Sharpe ratio
        returns = np.diff(equity_curve) / np.array(equity_curve[:-1])
        if len(returns) > 0 and np.std(returns) > 0:
            # Annualize (assuming hourly bars)
            sharpe = (np.mean(returns) * 8760 - 0.05) / (np.std(returns) * np.sqrt(8760))
        else:
            sharpe = 0

        # Results by alpha type
        by_alpha_type = {}
        for alpha_type in set(t.alpha_type for t in trades):
            type_trades = [t for t in trades if t.alpha_type == alpha_type]
            type_wins = [t for t in type_trades if t.pnl > 0]
            by_alpha_type[alpha_type] = {
                'trades': len(type_trades),
                'win_rate': len(type_wins) / len(type_trades) if type_trades else 0,
                'avg_pnl': np.mean([t.pnl_pct for t in type_trades]) if type_trades else 0
            }

        return BacktestResult(
            symbol=symbol,
            start_date=df.index[0] if isinstance(df.index[0], datetime) else datetime.now(),
            end_date=df.index[-1] if isinstance(df.index[-1], datetime) else datetime.now(),
            initial_capital=initial_capital,
            final_capital=final_capital,
            total_return=(final_capital - initial_capital) / initial_capital,
            total_trades=len(trades),
            winning_trades=len(winning_trades),
            losing_trades=len(losing_trades),
            win_rate=len(winning_trades) / len(trades) if trades else 0,
            avg_win=np.mean([t.pnl_pct for t in winning_trades]) if winning_trades else 0,
            avg_loss=np.mean([t.pnl_pct for t in losing_trades]) if losing_trades else 0,
            profit_factor=total_wins / total_losses if total_losses > 0 else float('inf'),
            max_drawdown=max_dd,
            sharpe_ratio=sharpe,
            trades=trades,
            equity_curve=equity_curve,
            by_alpha_type=by_alpha_type
        )


def fetch_historical_data(symbol: str, days: int = 90, is_crypto: bool = True) -> pd.DataFrame:
    """Fetch historical data from Alpaca"""
    if is_crypto:
        from alpaca.data.historical import CryptoHistoricalDataClient
        from alpaca.data.requests import CryptoBarsRequest
        from alpaca.data.timeframe import TimeFrame

        client = CryptoHistoricalDataClient()
        request = CryptoBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Hour,
            start=datetime.now() - timedelta(days=days),
            end=datetime.now()
        )
        bars = client.get_crypto_bars(request)

        if symbol not in bars.data:
            return pd.DataFrame()

        df = pd.DataFrame([{
            'timestamp': bar.timestamp,
            'open': bar.open,
            'high': bar.high,
            'low': bar.low,
            'close': bar.close,
            'volume': bar.volume
        } for bar in bars.data[symbol]])
        df.set_index('timestamp', inplace=True)
        return df

    else:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        api_key = os.getenv('ALPACA_API_KEY')
        secret_key = os.getenv('ALPACA_SECRET_KEY')
        client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)

        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Hour,
            start=datetime.now() - timedelta(days=days),
            end=datetime.now()
        )
        bars = client.get_stock_bars(request)

        if symbol not in bars.data:
            return pd.DataFrame()

        df = pd.DataFrame([{
            'timestamp': bar.timestamp,
            'open': bar.open,
            'high': bar.high,
            'low': bar.low,
            'close': bar.close,
            'volume': bar.volume
        } for bar in bars.data[symbol]])
        df.set_index('timestamp', inplace=True)
        return df


def run_backtest():
    """Run comprehensive backtest"""
    print("=" * 80)
    print("ADAPTIVE ALPHA ENGINE - COMPREHENSIVE BACKTEST")
    print("=" * 80)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    backtester = AlphaEngineBacktester(
        initial_capital=100000,
        position_size_pct=0.10,
        commission_pct=0.001,
        slippage_pct=0.0005
    )

    # Test assets
    test_assets = [
        ('BTC/USD', True, False),   # Crypto, can't short
        ('ETH/USD', True, False),
        ('SOL/USD', True, False),
        ('SPY', False, True),        # Equity, can short
        ('QQQ', False, True),
        ('NVDA', False, True),
    ]

    all_results = []

    for symbol, is_crypto, can_short in test_assets:
        print(f"\nBacktesting {symbol}...")

        try:
            df = fetch_historical_data(symbol, days=90, is_crypto=is_crypto)

            if len(df) < 250:
                print(f"  Insufficient data: {len(df)} bars")
                continue

            print(f"  Data: {len(df)} bars from {df.index[0]} to {df.index[-1]}")

            result = backtester.backtest(df, symbol, can_short=can_short)
            all_results.append(result)

            print(f"  Trades: {result.total_trades}")
            print(f"  Win Rate: {result.win_rate*100:.1f}%")
            print(f"  Return: {result.total_return*100:+.2f}%")
            print(f"  Sharpe: {result.sharpe_ratio:.2f}")
            print(f"  Max DD: {result.max_drawdown*100:.2f}%")

        except Exception as e:
            print(f"  Error: {e}")

    # Summary
    if all_results:
        print("\n" + "=" * 80)
        print("BACKTEST SUMMARY")
        print("=" * 80)

        print(f"\n{'Symbol':<12} {'Trades':>8} {'Win%':>8} {'Return':>10} {'Sharpe':>8} {'MaxDD':>8} {'PF':>8}")
        print("-" * 70)

        for r in all_results:
            print(f"{r.symbol:<12} {r.total_trades:>8} {r.win_rate*100:>7.1f}% "
                  f"{r.total_return*100:>+9.2f}% {r.sharpe_ratio:>8.2f} "
                  f"{r.max_drawdown*100:>7.2f}% {r.profit_factor:>8.2f}")

        # Aggregate stats
        total_trades = sum(r.total_trades for r in all_results)
        total_wins = sum(r.winning_trades for r in all_results)
        avg_return = np.mean([r.total_return for r in all_results])
        avg_sharpe = np.mean([r.sharpe_ratio for r in all_results])
        avg_dd = np.mean([r.max_drawdown for r in all_results])

        print("-" * 70)
        print(f"{'AGGREGATE':<12} {total_trades:>8} {total_wins/total_trades*100:>7.1f}% "
              f"{avg_return*100:>+9.2f}% {avg_sharpe:>8.2f} {avg_dd*100:>7.2f}%")

        # Performance by alpha type
        print("\n" + "=" * 80)
        print("PERFORMANCE BY ALPHA TYPE")
        print("=" * 80)

        type_stats = {}
        for r in all_results:
            for alpha_type, stats in r.by_alpha_type.items():
                if alpha_type not in type_stats:
                    type_stats[alpha_type] = {'trades': 0, 'wins': 0, 'total_pnl': 0}
                type_stats[alpha_type]['trades'] += stats['trades']
                type_stats[alpha_type]['wins'] += int(stats['trades'] * stats['win_rate'])
                type_stats[alpha_type]['total_pnl'] += stats['avg_pnl'] * stats['trades']

        print(f"\n{'Alpha Type':<20} {'Trades':>8} {'Win Rate':>10} {'Avg PnL':>10}")
        print("-" * 50)
        for alpha_type, stats in sorted(type_stats.items(), key=lambda x: x[1]['trades'], reverse=True):
            win_rate = stats['wins'] / stats['trades'] if stats['trades'] > 0 else 0
            avg_pnl = stats['total_pnl'] / stats['trades'] if stats['trades'] > 0 else 0
            print(f"{alpha_type:<20} {stats['trades']:>8} {win_rate*100:>9.1f}% {avg_pnl*100:>+9.2f}%")

        # Save results
        results_path = 'logs/backtest_results.json'
        os.makedirs('logs', exist_ok=True)

        save_data = {
            'timestamp': datetime.now().isoformat(),
            'results': []
        }
        for r in all_results:
            save_data['results'].append({
                'symbol': r.symbol,
                'total_trades': r.total_trades,
                'win_rate': r.win_rate,
                'total_return': r.total_return,
                'sharpe_ratio': r.sharpe_ratio,
                'max_drawdown': r.max_drawdown,
                'profit_factor': r.profit_factor,
                'by_alpha_type': r.by_alpha_type
            })

        with open(results_path, 'w') as f:
            json.dump(save_data, f, indent=2)

        print(f"\nResults saved to: {results_path}")

    return all_results


if __name__ == "__main__":
    results = run_backtest()
