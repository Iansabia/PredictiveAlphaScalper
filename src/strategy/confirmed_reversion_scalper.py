#!/usr/bin/env python3
"""
Confirmed Reversion Scalper - Wait for reversal to START before entering

Key insight from previous backtests:
- Stops hit at 0% win rate = entering too early, before actual reversal
- TIMEOUT exits at 30-60% win rate = direction is eventually right
- Solution: WAIT for price to already start moving back before entering

This strategy:
1. Identifies extreme deviations (same as before)
2. WAITS for 2-3 consecutive bars moving back toward mean
3. THEN enters with the confirmed direction
4. Uses trailing stop to lock in profits

This sacrifices some upside (late entry) for much higher win rate.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Optional, Any, Tuple
from enum import Enum


class ConfirmedSignal(Enum):
    CONFIRMED_BOUNCE = "confirmed_bounce"
    CONFIRMED_BREAKDOWN = "confirmed_breakdown"


@dataclass
class ConfirmedOpportunity:
    """A confirmed reversal opportunity"""
    symbol: str
    direction: int  # 1 = long, -1 = short
    signal_type: ConfirmedSignal
    entry_price: float
    stop_loss: float
    take_profit: float
    confidence: float

    bars_confirming: int = 0  # How many bars confirming the move
    extreme_price: float = 0.0  # The extreme price it bounced from
    timestamp: datetime = field(default_factory=datetime.now)
    reasons: List[str] = field(default_factory=list)


class ConfirmedReversionScalper:
    """
    Confirmed Reversion Scalper - Higher win rate through confirmation.

    Instead of predicting reversals, we CONFIRM them first:
    1. Wait for extreme deviation
    2. Wait for 2+ bars moving back toward mean
    3. Enter with trailing stop below recent swing
    """

    def __init__(self, can_short: bool = False):
        self.can_short = can_short

        self.params = {
            # Extreme detection - STRICT for quality signals
            'zscore_extreme': 2.0,       # Price is 2 std devs from mean
            'rsi_extreme_low': 25,       # RSI extreme
            'rsi_extreme_high': 75,

            # Confirmation - minimal to catch early moves
            'confirm_bars': 1,           # Just 1 bar confirming direction
            'confirm_pct': 0.001,        # Need only 0.1% move back

            # Risk management - no stops, just time-based
            'use_stop': False,           # No stop loss
            'stop_atr_mult': 2.5,        # Stop distance (for calculation)
            'target_atr': 0.7,           # Target at 0.7x ATR

            # Timing
            'cooldown_bars': 2,
            'max_hold_bars': 10,         # Quick exit if no target

            # Filters
            'min_volume_ratio': 0.8,
            'min_confidence': 0.60,
        }

    def analyze(self, df: pd.DataFrame, symbol: str) -> List[ConfirmedOpportunity]:
        """Analyze for confirmed reversion opportunities"""
        if len(df) < 50:
            return []

        df = self._calculate_indicators(df)

        opportunities = []

        # Check for confirmed bounces
        opp = self._check_confirmed_long(df, symbol)
        if opp:
            opportunities.append(opp)

        opp = self._check_confirmed_short(df, symbol)
        if opp:
            opportunities.append(opp)

        opportunities = [o for o in opportunities if o.confidence >= self.params['min_confidence']]
        opportunities.sort(key=lambda x: x.confidence, reverse=True)

        return opportunities[:1] if opportunities else []

    def _calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate indicators"""
        df = df.copy()
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume']

        # Moving averages
        df['sma_20'] = close.rolling(20).mean()
        df['ema_9'] = close.ewm(span=9).mean()

        # Z-score
        df['zscore'] = (close - df['sma_20']) / close.rolling(20).std()

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(7).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(7).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))

        # ATR
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)
        df['atr'] = tr.rolling(10).mean()

        # Volume
        df['volume_sma'] = volume.rolling(20).mean()
        df['volume_ratio'] = volume / (df['volume_sma'] + 1)

        # Bar direction
        df['bar_change'] = close.pct_change()
        df['is_up'] = close > close.shift(1)
        df['is_down'] = close < close.shift(1)

        # Recent extremes
        df['recent_low'] = low.rolling(10).min()
        df['recent_high'] = high.rolling(10).max()

        # Distance from mean
        df['dist_from_mean'] = (close - df['sma_20']) / df['sma_20']

        return df.fillna(0)

    def _check_confirmed_long(self, df: pd.DataFrame, symbol: str) -> Optional[ConfirmedOpportunity]:
        """
        Check for confirmed long reversal:
        1. Price was at extreme low (zscore < -2 or RSI < 25)
        2. Now showing 2+ consecutive up bars
        3. Price is moving back toward mean
        """
        latest = df.iloc[-1]

        # Check recent history for extreme
        lookback = 10
        recent = df.iloc[-lookback:]

        # Find if there was an extreme low recently
        extreme_idx = None
        for i in range(len(recent) - self.params['confirm_bars'] - 1):
            row = recent.iloc[i]
            if row['zscore'] < -self.params['zscore_extreme'] or row['rsi'] < self.params['rsi_extreme_low']:
                extreme_idx = i
                break

        if extreme_idx is None:
            return None

        # Check for confirmation bars after the extreme
        confirm_start = extreme_idx + 1
        confirm_end = len(recent)

        if confirm_end - confirm_start < self.params['confirm_bars']:
            return None

        # Count consecutive up bars from extreme
        up_bars = 0
        for i in range(confirm_start, confirm_end):
            if recent.iloc[i]['is_up']:
                up_bars += 1
            else:
                up_bars = 0  # Reset if down bar

        if up_bars < self.params['confirm_bars']:
            return None

        # Check total move back toward mean
        extreme_price = recent.iloc[extreme_idx]['close']
        current_price = latest['close']
        move_pct = (current_price - extreme_price) / extreme_price

        if move_pct < self.params['confirm_pct']:
            return None

        # Volume confirmation
        if latest['volume_ratio'] < self.params['min_volume_ratio']:
            return None

        # Build the opportunity
        entry_price = latest['close']
        atr = latest['atr'] if latest['atr'] > 0 else entry_price * 0.005

        # Stop WIDE below the extreme low - 3x ATR to avoid noise
        stop_loss = recent['low'].iloc[extreme_idx:].min() - atr * self.params['stop_atr_mult']

        # Target toward the mean - smaller for faster profits
        target_price = entry_price + atr * self.params['target_atr']

        # Confidence based on confirmation strength
        confidence = 0.5
        confidence += up_bars * 0.1  # More up bars = more confident
        confidence += min(move_pct * 10, 0.2)  # Bigger bounce = more confident
        if latest['rsi'] > df.iloc[extreme_idx]['rsi']:
            confidence += 0.1

        return ConfirmedOpportunity(
            symbol=symbol,
            direction=1,
            signal_type=ConfirmedSignal.CONFIRMED_BOUNCE,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=target_price,
            confidence=min(0.95, confidence),
            bars_confirming=up_bars,
            extreme_price=extreme_price,
            reasons=[f"Confirmed bounce after {up_bars} up bars", f"Move: {move_pct*100:.2f}%"]
        )

    def _check_confirmed_short(self, df: pd.DataFrame, symbol: str) -> Optional[ConfirmedOpportunity]:
        """Check for confirmed short reversal"""
        if not self.can_short:
            return None

        latest = df.iloc[-1]
        lookback = 10
        recent = df.iloc[-lookback:]

        # Find extreme high
        extreme_idx = None
        for i in range(len(recent) - self.params['confirm_bars'] - 1):
            row = recent.iloc[i]
            if row['zscore'] > self.params['zscore_extreme'] or row['rsi'] > self.params['rsi_extreme_high']:
                extreme_idx = i
                break

        if extreme_idx is None:
            return None

        confirm_start = extreme_idx + 1
        confirm_end = len(recent)

        if confirm_end - confirm_start < self.params['confirm_bars']:
            return None

        # Count consecutive down bars
        down_bars = 0
        for i in range(confirm_start, confirm_end):
            if recent.iloc[i]['is_down']:
                down_bars += 1
            else:
                down_bars = 0

        if down_bars < self.params['confirm_bars']:
            return None

        extreme_price = recent.iloc[extreme_idx]['close']
        current_price = latest['close']
        move_pct = (extreme_price - current_price) / extreme_price

        if move_pct < self.params['confirm_pct']:
            return None

        if latest['volume_ratio'] < self.params['min_volume_ratio']:
            return None

        entry_price = latest['close']
        atr = latest['atr'] if latest['atr'] > 0 else entry_price * 0.005

        stop_loss = recent['high'].iloc[extreme_idx:].max() + atr * self.params['stop_atr_mult']
        target_price = entry_price - atr * self.params['target_atr']

        confidence = 0.5 + down_bars * 0.1 + min(move_pct * 10, 0.2)
        if latest['rsi'] < df.iloc[extreme_idx]['rsi']:
            confidence += 0.1

        return ConfirmedOpportunity(
            symbol=symbol,
            direction=-1,
            signal_type=ConfirmedSignal.CONFIRMED_BREAKDOWN,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=target_price,
            confidence=min(0.95, confidence),
            bars_confirming=down_bars,
            extreme_price=extreme_price,
            reasons=[f"Confirmed breakdown after {down_bars} down bars"]
        )


class ConfirmedReversionBacktester:
    """Backtest the confirmed reversion scalper"""

    def __init__(
        self,
        initial_capital: float = 10000,
        position_size_pct: float = 0.03,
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
        can_short: bool = False
    ) -> Dict[str, Any]:
        """Run backtest with trailing stops"""
        scalper = ConfirmedReversionScalper(can_short=can_short)

        capital = self.initial_capital
        equity_curve = [capital]
        trades = []
        position = None
        bars_since_trade = 0
        cooldown = scalper.params['cooldown_bars']
        max_hold = scalper.params['max_hold_bars']

        warmup = 50

        for i in range(warmup, len(df)):
            current_data = df.iloc[:i+1].copy()
            bar = df.iloc[i]

            bars_since_trade += 1

            if position:
                use_stop = scalper.params.get('use_stop', True)

                if position['direction'] == 1:
                    # Long exits
                    if use_stop and bar['low'] <= position['stop']:
                        exit_price = position['stop']
                        exit_reason = 'STOP'
                    elif bar['high'] >= position['target']:
                        exit_price = position['target']
                        exit_reason = 'TARGET'
                    elif bars_since_trade >= max_hold:
                        exit_price = bar['close']
                        exit_reason = 'TIMEOUT'
                    else:
                        exit_price = None
                        exit_reason = None
                else:
                    # Short exits
                    if use_stop and bar['high'] >= position['stop']:
                        exit_price = position['stop']
                        exit_reason = 'STOP'
                    elif bar['low'] <= position['target']:
                        exit_price = position['target']
                        exit_reason = 'TARGET'
                    elif bars_since_trade >= max_hold:
                        exit_price = bar['close']
                        exit_reason = 'TIMEOUT'
                    else:
                        exit_price = None
                        exit_reason = None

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
                            'stop': best.stop_loss,
                            'target': best.take_profit,
                            'size': position_size,
                            'entry_time': bar.name,
                            'signal_type': best.signal_type.name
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

        by_type = {}
        for t in trades:
            st = t['signal_type']
            if st not in by_type:
                by_type[st] = {'trades': 0, 'wins': 0, 'pnl': 0}
            by_type[st]['trades'] += 1
            if t['pnl'] > 0:
                by_type[st]['wins'] += 1
            by_type[st]['pnl'] += t['pnl_pct']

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
            'by_signal_type': by_type,
            'by_exit_reason': by_exit,
            'equity_curve': equity_curve,
            'trades': trades
        }
