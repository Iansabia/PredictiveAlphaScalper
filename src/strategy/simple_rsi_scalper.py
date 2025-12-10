#!/usr/bin/env python3
"""
Simple RSI Scalper - High frequency, small profits

Key insight: The best trades are when RSI is extreme (oversold/overbought)
AND price touches/breaches Bollinger Bands. This creates a high-probability
bounce opportunity with a small target.

No stops - just time-based exits. The strategy relies on high win rate
from good entry timing.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Optional, Any


@dataclass
class ScalpOpportunity:
    """A scalping opportunity"""
    symbol: str
    direction: int  # 1 = long, -1 = short
    entry_price: float
    target: float
    confidence: float
    signal_type: str
    reasons: List[str] = field(default_factory=list)


class SimpleRSIScalper:
    """
    Simple RSI Scalper - trades RSI extremes with Bollinger confirmation.

    Entry conditions:
    - RSI < 25 (oversold) OR RSI > 75 (overbought)
    - Price at or beyond Bollinger Band
    - Volume above average

    Exit:
    - Small target (0.3% for crypto, 0.15% for stocks)
    - Time-based exit after max_hold bars
    """

    def __init__(self, can_short: bool = False, is_crypto: bool = False):
        self.can_short = can_short
        self.is_crypto = is_crypto

        self.params = {
            # RSI extremes - VERY strict
            'rsi_oversold': 20,           # More extreme (was 25)
            'rsi_overbought': 80,         # More extreme (was 75)
            'rsi_period': 7,  # Shorter period for faster signals

            # Bollinger Bands
            'bb_period': 20,
            'bb_std': 2.5,                # Wider bands (was 2.0)

            # Targets - MUCH larger for better risk/reward
            'target_pct_crypto': 0.008,   # 0.8% target for crypto
            'target_pct_stock': 0.006,    # 0.6% target for stocks

            # Timing
            'cooldown_bars': 1,           # Trade frequently
            'max_hold_bars': 25,          # Give more time for target (was 15)

            # Filters
            'min_volume_ratio': 0.7,      # Lower volume requirement

            # Breakeven stop - move stop to entry after 50% of target reached
            'breakeven_pct': 0.5,         # Activate at 50% of target distance
        }

    def analyze(self, df: pd.DataFrame, symbol: str) -> List[ScalpOpportunity]:
        """Analyze for RSI scalping opportunities"""
        if len(df) < 30:
            return []

        df = self._calculate_indicators(df)
        latest = df.iloc[-1]
        prev = df.iloc[-2]

        opportunities = []

        # Long opportunity - oversold
        if self._check_long_conditions(latest, prev):
            opp = self._create_long_opportunity(latest, symbol)
            if opp:
                opportunities.append(opp)

        # Short opportunity - overbought
        if self.can_short and self._check_short_conditions(latest, prev):
            opp = self._create_short_opportunity(latest, symbol)
            if opp:
                opportunities.append(opp)

        return opportunities[:1]  # Only one opportunity at a time

    def _calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate indicators"""
        df = df.copy()
        close = df['close']
        volume = df['volume']

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(self.params['rsi_period']).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(self.params['rsi_period']).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))

        # Bollinger Bands
        df['bb_mid'] = close.rolling(self.params['bb_period']).mean()
        bb_std = close.rolling(self.params['bb_period']).std()
        df['bb_upper'] = df['bb_mid'] + self.params['bb_std'] * bb_std
        df['bb_lower'] = df['bb_mid'] - self.params['bb_std'] * bb_std

        # Volume
        df['volume_sma'] = volume.rolling(20).mean()
        df['volume_ratio'] = volume / (df['volume_sma'] + 1)

        return df.fillna(0)

    def _check_long_conditions(self, latest: pd.Series, prev: pd.Series) -> bool:
        """Check if conditions met for long entry"""
        # RSI oversold
        if latest['rsi'] > self.params['rsi_oversold']:
            return False

        # Price at or below lower BB
        if latest['close'] > latest['bb_lower']:
            return False

        # Volume check
        if latest['volume_ratio'] < self.params['min_volume_ratio']:
            return False

        # RSI starting to turn up (optional confirmation)
        # if latest['rsi'] < prev['rsi']:
        #     return False

        return True

    def _check_short_conditions(self, latest: pd.Series, prev: pd.Series) -> bool:
        """Check if conditions met for short entry"""
        # RSI overbought
        if latest['rsi'] < self.params['rsi_overbought']:
            return False

        # Price at or above upper BB
        if latest['close'] < latest['bb_upper']:
            return False

        # Volume check
        if latest['volume_ratio'] < self.params['min_volume_ratio']:
            return False

        return True

    def _create_long_opportunity(self, latest: pd.Series, symbol: str) -> Optional[ScalpOpportunity]:
        """Create a long opportunity"""
        entry = latest['close']
        target_pct = self.params['target_pct_crypto'] if self.is_crypto else self.params['target_pct_stock']
        target = entry * (1 + target_pct)

        confidence = 0.6
        if latest['rsi'] < 20:
            confidence += 0.1
        if latest['close'] < latest['bb_lower'] * 0.99:  # Well below BB
            confidence += 0.1

        return ScalpOpportunity(
            symbol=symbol,
            direction=1,
            entry_price=entry,
            target=target,
            confidence=min(0.9, confidence),
            signal_type='RSI_OVERSOLD',
            reasons=[f"RSI={latest['rsi']:.1f}", f"Below BB"]
        )

    def _create_short_opportunity(self, latest: pd.Series, symbol: str) -> Optional[ScalpOpportunity]:
        """Create a short opportunity"""
        entry = latest['close']
        target_pct = self.params['target_pct_crypto'] if self.is_crypto else self.params['target_pct_stock']
        target = entry * (1 - target_pct)

        confidence = 0.6
        if latest['rsi'] > 80:
            confidence += 0.1
        if latest['close'] > latest['bb_upper'] * 1.01:
            confidence += 0.1

        return ScalpOpportunity(
            symbol=symbol,
            direction=-1,
            entry_price=entry,
            target=target,
            confidence=min(0.9, confidence),
            signal_type='RSI_OVERBOUGHT',
            reasons=[f"RSI={latest['rsi']:.1f}", f"Above BB"]
        )


class SimpleRSIBacktester:
    """Backtest the simple RSI scalper"""

    def __init__(
        self,
        initial_capital: float = 10000,
        position_size_pct: float = 0.05,  # 5% per trade
        commission_pct: float = 0.0005,
        slippage_pct: float = 0.0002
    ):
        self.initial_capital = initial_capital
        self.position_size_pct = position_size_pct
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct

    def backtest(
        self,
        df: pd.DataFrame,
        symbol: str,
        can_short: bool = False,
        is_crypto: bool = False
    ) -> Dict[str, Any]:
        """Run backtest"""
        scalper = SimpleRSIScalper(can_short=can_short, is_crypto=is_crypto)

        capital = self.initial_capital
        equity_curve = [capital]
        trades = []
        position = None
        bars_since_trade = 0
        cooldown = scalper.params['cooldown_bars']
        max_hold = scalper.params['max_hold_bars']

        warmup = 30

        for i in range(warmup, len(df)):
            current_data = df.iloc[:i+1].copy()
            bar = df.iloc[i]

            bars_since_trade += 1

            if position:
                exit_price = None
                exit_reason = None

                # Calculate current P/L for max loss check
                if position['direction'] == 1:
                    current_pnl_pct = (bar['close'] - position['entry']) / position['entry']
                else:
                    current_pnl_pct = (position['entry'] - bar['close']) / position['entry']

                max_loss_pct = -0.006  # -0.6% max loss (same as target)

                if position['direction'] == 1:
                    if bar['high'] >= position['target']:
                        exit_price = position['target']
                        exit_reason = 'TARGET'
                    elif current_pnl_pct < max_loss_pct:
                        exit_price = bar['close']
                        exit_reason = 'MAX_LOSS'
                    elif bars_since_trade >= max_hold:
                        exit_price = bar['close']
                        exit_reason = 'TIMEOUT'
                else:
                    if bar['low'] <= position['target']:
                        exit_price = position['target']
                        exit_reason = 'TARGET'
                    elif current_pnl_pct < max_loss_pct:
                        exit_price = bar['close']
                        exit_reason = 'MAX_LOSS'
                    elif bars_since_trade >= max_hold:
                        exit_price = bar['close']
                        exit_reason = 'TIMEOUT'

                if exit_price:
                    if position['direction'] == 1:
                        pnl = (exit_price - position['entry']) * position['size']
                    else:
                        pnl = (position['entry'] - exit_price) * position['size']

                    pnl -= position['size'] * position['entry'] * self.commission_pct * 2
                    capital += pnl

                    trades.append({
                        'entry_time': position['entry_time'],
                        'exit_time': bar.name,
                        'direction': 'LONG' if position['direction'] == 1 else 'SHORT',
                        'signal_type': position['signal_type'],
                        'entry': position['entry'],
                        'exit': exit_price,
                        'pnl': pnl,
                        'pnl_pct': pnl / (position['size'] * position['entry']),
                        'exit_reason': exit_reason,
                        'bars_held': bars_since_trade
                    })

                    position = None
                    bars_since_trade = 0

            else:
                if bars_since_trade >= cooldown:
                    opportunities = scalper.analyze(current_data, symbol)

                    if opportunities:
                        best = opportunities[0]

                        if best.direction == 1:
                            entry_price = best.entry_price * (1 + self.slippage_pct)
                        else:
                            entry_price = best.entry_price * (1 - self.slippage_pct)

                        position_value = capital * self.position_size_pct
                        position_size = position_value / entry_price

                        position = {
                            'direction': best.direction,
                            'entry': entry_price,
                            'target': best.target,
                            'size': position_size,
                            'entry_time': bar.name,
                            'signal_type': best.signal_type
                        }

                        bars_since_trade = 0

            equity_curve.append(capital)

        # Close open position
        if position:
            bar = df.iloc[-1]
            if position['direction'] == 1:
                pnl = (bar['close'] - position['entry']) * position['size']
            else:
                pnl = (position['entry'] - bar['close']) * position['size']

            capital += pnl
            trades.append({
                'entry_time': position['entry_time'],
                'exit_time': bar.name,
                'direction': 'LONG' if position['direction'] == 1 else 'SHORT',
                'signal_type': position['signal_type'],
                'entry': position['entry'],
                'exit': bar['close'],
                'pnl': pnl,
                'pnl_pct': pnl / (position['size'] * position['entry']),
                'exit_reason': 'END',
                'bars_held': bars_since_trade
            })
            equity_curve.append(capital)

        return self._calculate_stats(trades, equity_curve, symbol)

    def _calculate_stats(self, trades: List[Dict], equity_curve: List[float], symbol: str) -> Dict[str, Any]:
        """Calculate statistics"""
        if not trades:
            return {
                'symbol': symbol, 'total_trades': 0, 'win_rate': 0,
                'total_return': 0, 'sharpe': 0, 'max_dd': 0
            }

        wins = [t for t in trades if t['pnl'] > 0]
        losses = [t for t in trades if t['pnl'] <= 0]

        total_win = sum(t['pnl'] for t in wins) if wins else 0
        total_loss = abs(sum(t['pnl'] for t in losses)) if losses else 0

        peak = equity_curve[0]
        max_dd = 0
        for val in equity_curve:
            if val > peak:
                peak = val
            dd = (peak - val) / peak
            max_dd = max(max_dd, dd)

        returns = np.diff(equity_curve) / np.array(equity_curve[:-1])
        if len(returns) > 0 and np.std(returns) > 0:
            sharpe = (np.mean(returns) * 525600 - 0.05) / (np.std(returns) * np.sqrt(525600))
        else:
            sharpe = 0

        by_exit = {}
        for t in trades:
            reason = t['exit_reason']
            if reason not in by_exit:
                by_exit[reason] = {'count': 0, 'wins': 0}
            by_exit[reason]['count'] += 1
            if t['pnl'] > 0:
                by_exit[reason]['wins'] += 1

        return {
            'symbol': symbol,
            'total_trades': len(trades),
            'winning_trades': len(wins),
            'losing_trades': len(losses),
            'win_rate': len(wins) / len(trades),
            'avg_win_pct': np.mean([t['pnl_pct'] for t in wins]) if wins else 0,
            'avg_loss_pct': np.mean([t['pnl_pct'] for t in losses]) if losses else 0,
            'profit_factor': total_win / total_loss if total_loss > 0 else float('inf'),
            'total_return': (equity_curve[-1] - equity_curve[0]) / equity_curve[0],
            'sharpe': sharpe,
            'max_dd': max_dd,
            'avg_bars_held': np.mean([t['bars_held'] for t in trades]),
            'by_exit_reason': by_exit,
            'equity_curve': equity_curve,
            'trades': trades
        }
