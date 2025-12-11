#!/usr/bin/env python3
"""
Crypto Scalper - 24/7 cryptocurrency momentum scalping

Key Differences from Options Scalper:
1. NO LEVERAGE - We're trading spot crypto, not options
2. SMALLER TARGETS - Without options leverage, we target smaller moves
3. 24/7 TRADING - Crypto markets never close
4. DIFFERENT VOLATILITY - Crypto is more volatile than stocks

Strategy:
- Use momentum signals similar to options scalper
- Target 0.5-1% moves (crypto is volatile enough)
- Tighter stops since we don't have defined risk like options
- Can go long only (Alpaca doesn't support crypto shorting)
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any
from enum import Enum


@dataclass
class CryptoScalpSignal:
    """A crypto scalping signal"""
    symbol: str
    direction: str                 # "long" only (no shorting on Alpaca)
    confidence: float              # 0-1 signal strength

    target_pct: float             # Target gain (e.g., 0.008 = 0.8%)
    stop_pct: float               # Stop loss (e.g., -0.005 = -0.5%)
    max_hold_minutes: int         # Maximum hold time

    entry_reason: str
    price: float
    timestamp: datetime = field(default_factory=datetime.now)


class CryptoScalper:
    """
    Crypto Scalper Strategy

    Uses MEAN REVERSION signals - buy dips, sell rips.
    Long-only since Alpaca doesn't support crypto shorting.
    """

    def __init__(self, aggressive: bool = False):
        """
        Initialize crypto scalper.

        Args:
            aggressive: If True, use more aggressive parameters for more trades
        """
        if aggressive:
            self.params = {
                # Aggressive mean reversion
                'rsi_period': 7,
                'rsi_oversold': 35,           # Buy when RSI dips below
                'rsi_overbought': 65,
                'momentum_period': 3,

                'bb_period': 20,
                'bb_std': 2.0,
                'bb_entry_threshold': 0.15,   # Buy when below 15% of BB range

                'target_pct': 0.004,          # 0.4% target
                'stop_pct': -0.005,           # 0.5% stop
                'max_hold_minutes': 60,

                'use_trailing': True,
                'trailing_activation': 0.003,
                'trailing_pct': 0.0015,

                'min_volume_ratio': 0.5,
                'strategy': 'mean_reversion',
            }
        else:
            self.params = {
                # Conservative mean reversion
                'rsi_period': 7,
                'rsi_oversold': 30,           # Buy when RSI dips below
                'rsi_overbought': 70,
                'momentum_period': 3,

                'bb_period': 20,
                'bb_std': 2.0,
                'bb_entry_threshold': 0.10,   # Buy when below 10% of BB range

                'target_pct': 0.006,          # 0.6% target
                'stop_pct': -0.004,           # 0.4% stop
                'max_hold_minutes': 90,

                'use_trailing': True,
                'trailing_activation': 0.004,
                'trailing_pct': 0.002,

                'min_volume_ratio': 0.6,
                'strategy': 'mean_reversion',
            }

    def analyze(self, df: pd.DataFrame, symbol: str) -> List[CryptoScalpSignal]:
        """
        Analyze crypto for scalping opportunities.

        Returns signals for long entries only (no shorting).
        """
        if len(df) < 30:
            return []

        df = self._calculate_indicators(df)
        latest = df.iloc[-1]

        signals = []

        # Check for bullish signal (long only)
        bullish = self._check_bullish_signal(df, latest)
        if bullish:
            signals.append(CryptoScalpSignal(
                symbol=symbol,
                direction="long",
                confidence=bullish['confidence'],
                target_pct=self.params['target_pct'],
                stop_pct=self.params['stop_pct'],
                max_hold_minutes=self.params['max_hold_minutes'],
                entry_reason=bullish['reason'],
                price=latest['close']
            ))

        return signals

    def _calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators"""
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

        # Price position in BB range (0 = lower band, 1 = upper band)
        df['range_position'] = (close - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)

        # Momentum
        df['momentum'] = close.pct_change(self.params['momentum_period'])

        # Trend
        df['ema_5'] = close.ewm(span=5).mean()
        df['ema_10'] = close.ewm(span=10).mean()
        df['ema_20'] = close.ewm(span=20).mean()
        df['trend_up'] = df['ema_5'] > df['ema_10']
        df['strong_trend'] = df['ema_10'] > df['ema_20']

        # Volume
        df['volume_sma'] = volume.rolling(20).mean()
        df['volume_ratio'] = volume / (df['volume_sma'] + 1)

        # MACD for additional confirmation
        ema12 = close.ewm(span=12).mean()
        ema26 = close.ewm(span=26).mean()
        df['macd'] = ema12 - ema26
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']

        return df.fillna(0)

    def _check_bullish_signal(self, df: pd.DataFrame, latest: pd.Series) -> Optional[Dict]:
        """
        Check for bullish entry signal using MEAN REVERSION.

        Buy when price dips to oversold levels, expect bounce back.
        """
        volume_ok = latest['volume_ratio'] >= self.params['min_volume_ratio']
        rsi = latest['rsi']
        bb_position = latest['range_position']  # 0 = lower band, 1 = upper band

        # REQUIRE: Volume not dead
        if not volume_ok:
            return None

        # MEAN REVERSION ENTRY CONDITIONS:
        # 1. RSI oversold OR
        # 2. Price near lower Bollinger Band

        rsi_oversold = rsi < self.params['rsi_oversold']
        bb_oversold = bb_position < self.params['bb_entry_threshold']

        if not (rsi_oversold or bb_oversold):
            return None

        # REQUIRE: RSI turning up (not still falling hard)
        if len(df) > 2:
            rsi_prev = df.iloc[-2]['rsi']
            rsi_prev2 = df.iloc[-3]['rsi']
            # RSI should be stabilizing or turning up
            if rsi < rsi_prev < rsi_prev2:
                return None  # Still falling, wait

        # Score the setup
        confidence = 0.55

        # Bonus: Very oversold RSI
        if rsi < 25:
            confidence += 0.15
        elif rsi < 30:
            confidence += 0.10

        # Bonus: Price at/below lower BB
        if bb_position < 0.05:
            confidence += 0.15
        elif bb_position < 0.10:
            confidence += 0.10

        # Bonus: High volume on dip (capitulation)
        if latest['volume_ratio'] > 1.5:
            confidence += 0.10

        # Bonus: MACD histogram turning up
        if len(df) > 1 and latest['macd_hist'] > df.iloc[-2]['macd_hist']:
            confidence += 0.05

        return {
            'confidence': min(0.95, confidence),
            'reason': f"Mean Reversion: RSI={rsi:.0f}, BB={bb_position*100:.0f}%"
        }


class CryptoScalpBacktester:
    """
    Backtest crypto scalping strategy.
    """

    def __init__(
        self,
        initial_capital: float = 10000,
        position_size_pct: float = 0.10,  # 10% per trade
        commission_pct: float = 0.001,     # 0.1% per trade (crypto typical)
    ):
        self.initial_capital = initial_capital
        self.position_size_pct = position_size_pct
        self.commission_pct = commission_pct

    def backtest(self, df: pd.DataFrame, symbol: str, aggressive: bool = False) -> Dict[str, Any]:
        """Run backtest"""
        scalper = CryptoScalper(aggressive=aggressive)

        capital = self.initial_capital
        equity_curve = [capital]
        trades = []
        position = None
        bars_since_trade = 0

        warmup = 30
        max_hold_bars = scalper.params['max_hold_minutes'] // 5  # Assuming 5-min bars

        for i in range(warmup, len(df)):
            current_data = df.iloc[:i+1].copy()
            bar = df.iloc[i]

            bars_since_trade += 1

            if position:
                # Calculate P/L
                pnl_pct = (bar['close'] - position['entry_price']) / position['entry_price']

                # Track peak for trailing
                if 'peak_pnl' not in position:
                    position['peak_pnl'] = pnl_pct
                else:
                    position['peak_pnl'] = max(position['peak_pnl'], pnl_pct)

                exit_price = None
                exit_reason = None

                # Check exits
                if pnl_pct >= scalper.params['target_pct']:
                    exit_price = bar['close']
                    exit_reason = 'TARGET'
                elif scalper.params.get('use_trailing') and position['peak_pnl'] >= scalper.params.get('trailing_activation', 0.01):
                    trail_level = position['peak_pnl'] - scalper.params.get('trailing_pct', 0.005)
                    if pnl_pct <= trail_level:
                        exit_price = bar['close']
                        exit_reason = 'TRAIL'
                elif pnl_pct <= scalper.params['stop_pct']:
                    exit_price = bar['close']
                    exit_reason = 'STOP'
                elif bars_since_trade >= max_hold_bars:
                    exit_price = bar['close']
                    exit_reason = 'TIMEOUT'

                if exit_price:
                    # Calculate P/L with commission
                    gross_pnl = position['qty'] * (exit_price - position['entry_price'])
                    commission = position['qty'] * exit_price * self.commission_pct
                    net_pnl = gross_pnl - commission

                    capital += net_pnl

                    trades.append({
                        'entry_time': position['entry_time'],
                        'exit_time': bar.name,
                        'entry_price': position['entry_price'],
                        'exit_price': exit_price,
                        'qty': position['qty'],
                        'pnl_pct': pnl_pct,
                        'pnl': net_pnl,
                        'exit_reason': exit_reason,
                        'bars_held': bars_since_trade
                    })

                    position = None
                    bars_since_trade = 0

            else:
                # Look for entry
                if bars_since_trade >= 2:  # Cooldown
                    signals = scalper.analyze(current_data, symbol)

                    if signals:
                        signal = signals[0]

                        # Calculate position size
                        position_value = capital * self.position_size_pct
                        qty = position_value / signal.price

                        # Commission on entry
                        commission = qty * signal.price * self.commission_pct

                        position = {
                            'entry_price': signal.price,
                            'qty': qty,
                            'entry_time': bar.name,
                            'reason': signal.entry_reason
                        }

                        capital -= commission  # Entry commission
                        bars_since_trade = 0

            equity_curve.append(capital)

        # Close open position
        if position:
            bar = df.iloc[-1]
            pnl_pct = (bar['close'] - position['entry_price']) / position['entry_price']
            gross_pnl = position['qty'] * (bar['close'] - position['entry_price'])
            commission = position['qty'] * bar['close'] * self.commission_pct
            net_pnl = gross_pnl - commission

            capital += net_pnl
            trades.append({
                'entry_time': position['entry_time'],
                'exit_time': bar.name,
                'entry_price': position['entry_price'],
                'exit_price': bar['close'],
                'qty': position['qty'],
                'pnl_pct': pnl_pct,
                'pnl': net_pnl,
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
                'total_return': 0, 'total_pnl': 0, 'sharpe': 0, 'max_dd': 0,
                'avg_win': 0, 'avg_loss': 0, 'profit_factor': 0, 'trades': []
            }

        wins = [t for t in trades if t['pnl'] > 0]
        losses = [t for t in trades if t['pnl'] <= 0]

        total_win = sum(t['pnl'] for t in wins) if wins else 0
        total_loss = abs(sum(t['pnl'] for t in losses)) if losses else 0.001

        # Max drawdown
        peak = equity_curve[0]
        max_dd = 0
        for val in equity_curve:
            if val > peak:
                peak = val
            dd = (peak - val) / peak
            max_dd = max(max_dd, dd)

        # By exit reason
        by_exit = {}
        for t in trades:
            reason = t['exit_reason']
            if reason not in by_exit:
                by_exit[reason] = {'count': 0, 'wins': 0, 'total_pnl': 0}
            by_exit[reason]['count'] += 1
            if t['pnl'] > 0:
                by_exit[reason]['wins'] += 1
            by_exit[reason]['total_pnl'] += t['pnl']

        return {
            'symbol': symbol,
            'total_trades': len(trades),
            'winning_trades': len(wins),
            'losing_trades': len(losses),
            'win_rate': len(wins) / len(trades) if trades else 0,
            'avg_win': np.mean([t['pnl'] for t in wins]) if wins else 0,
            'avg_loss': np.mean([t['pnl'] for t in losses]) if losses else 0,
            'avg_win_pct': np.mean([t['pnl_pct'] for t in wins]) if wins else 0,
            'avg_loss_pct': np.mean([t['pnl_pct'] for t in losses]) if losses else 0,
            'profit_factor': total_win / total_loss,
            'total_return': (equity_curve[-1] - equity_curve[0]) / equity_curve[0],
            'total_pnl': equity_curve[-1] - equity_curve[0],
            'max_dd': max_dd,
            'avg_bars_held': np.mean([t['bars_held'] for t in trades]),
            'by_exit_reason': by_exit,
            'equity_curve': equity_curve,
            'trades': trades
        }
