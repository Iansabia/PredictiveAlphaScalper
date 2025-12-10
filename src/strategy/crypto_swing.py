#!/usr/bin/env python3
"""
Crypto Swing Trader - Higher timeframe, bigger moves, real profits.

Strategy:
- 1-hour bars (less noise, clearer trends)
- Target 2-4% moves (worth the commission)
- Hold 4-48 hours (let winners run)
- Mean reversion + momentum confirmation
- Long only (Alpaca limitation)

The key insight: Don't fight the fees. Make them irrelevant with bigger targets.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any


@dataclass
class CryptoSwingSignal:
    """A crypto swing trade signal"""
    symbol: str
    direction: str                 # "long" only
    confidence: float

    target_pct: float             # Target gain (2-4%)
    stop_pct: float               # Stop loss (1-2%)
    max_hold_hours: int           # Maximum hold time

    entry_reason: str
    price: float
    timestamp: datetime = field(default_factory=datetime.now)


class CryptoSwingTrader:
    """
    Crypto Swing Trading Strategy - 1H timeframe

    Two entry types:
    1. MOMENTUM BREAKOUT - Strong move with volume, ride the trend
    2. MEAN REVERSION - Deep oversold bounce plays
    """

    def __init__(self):
        self.params = {
            # RSI
            'rsi_period': 14,
            'rsi_oversold': 30,
            'rsi_overbought': 70,

            # Moving averages
            'ema_fast': 12,
            'ema_slow': 26,

            # Bollinger Bands
            'bb_period': 20,
            'bb_std': 2.0,

            # Entry thresholds
            'momentum_threshold': 0.015,    # 1.5% hourly move for breakout
            'oversold_bb_threshold': 0.05,  # Below 5% of BB range

            # Risk management - BIGGER TARGETS
            'target_pct': 0.025,            # 2.5% target
            'stop_pct': -0.015,             # 1.5% stop (1.67:1 R:R)
            'max_hold_hours': 48,           # 2 days max

            # Trailing stop
            'use_trailing': True,
            'trailing_activation': 0.015,   # Activate at 1.5%
            'trailing_pct': 0.008,          # Trail 0.8%

            # Volume
            'min_volume_ratio': 0.8,
        }

    def analyze(self, df: pd.DataFrame, symbol: str) -> List[CryptoSwingSignal]:
        """Analyze for swing trade opportunities"""
        if len(df) < 50:
            return []

        df = self._calculate_indicators(df)
        latest = df.iloc[-1]

        signals = []

        # Check momentum breakout
        breakout = self._check_momentum_breakout(df, latest)
        if breakout:
            signals.append(CryptoSwingSignal(
                symbol=symbol,
                direction="long",
                confidence=breakout['confidence'],
                target_pct=self.params['target_pct'],
                stop_pct=self.params['stop_pct'],
                max_hold_hours=self.params['max_hold_hours'],
                entry_reason=breakout['reason'],
                price=latest['close']
            ))

        # Check mean reversion
        reversion = self._check_mean_reversion(df, latest)
        if reversion:
            signals.append(CryptoSwingSignal(
                symbol=symbol,
                direction="long",
                confidence=reversion['confidence'],
                target_pct=self.params['target_pct'],
                stop_pct=self.params['stop_pct'],
                max_hold_hours=self.params['max_hold_hours'],
                entry_reason=reversion['reason'],
                price=latest['close']
            ))

        # Return best signal
        signals.sort(key=lambda x: x.confidence, reverse=True)
        return signals[:1]

    def _calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all indicators"""
        df = df.copy()
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume']

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(self.params['rsi_period']).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(self.params['rsi_period']).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))

        # EMAs
        df['ema_fast'] = close.ewm(span=self.params['ema_fast']).mean()
        df['ema_slow'] = close.ewm(span=self.params['ema_slow']).mean()
        df['ema_50'] = close.ewm(span=50).mean()

        # Trend
        df['trend_up'] = df['ema_fast'] > df['ema_slow']
        df['above_ema50'] = close > df['ema_50']

        # Bollinger Bands
        df['bb_mid'] = close.rolling(self.params['bb_period']).mean()
        bb_std = close.rolling(self.params['bb_period']).std()
        df['bb_upper'] = df['bb_mid'] + self.params['bb_std'] * bb_std
        df['bb_lower'] = df['bb_mid'] - self.params['bb_std'] * bb_std
        df['bb_position'] = (close - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)

        # Momentum (1-hour change)
        df['momentum_1h'] = close.pct_change(1)
        df['momentum_4h'] = close.pct_change(4)

        # Volume
        df['volume_sma'] = volume.rolling(20).mean()
        df['volume_ratio'] = volume / (df['volume_sma'] + 1)

        # MACD
        ema12 = close.ewm(span=12).mean()
        ema26 = close.ewm(span=26).mean()
        df['macd'] = ema12 - ema26
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']

        # ATR for volatility
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)
        df['atr'] = tr.rolling(14).mean()
        df['atr_pct'] = df['atr'] / close

        # Recent swing high/low
        df['swing_high'] = high.rolling(10).max()
        df['swing_low'] = low.rolling(10).min()

        return df.fillna(0)

    def _check_momentum_breakout(self, df: pd.DataFrame, latest: pd.Series) -> Optional[Dict]:
        """
        Momentum breakout entry.

        Look for strong moves with volume that indicate trend continuation.
        """
        momentum = latest['momentum_1h']
        volume_ratio = latest['volume_ratio']

        # REQUIRE: Strong positive momentum
        if momentum < self.params['momentum_threshold']:
            return None

        # REQUIRE: Volume confirmation
        if volume_ratio < self.params['min_volume_ratio']:
            return None

        # REQUIRE: Trend confirmation (EMA fast > slow)
        if not latest['trend_up']:
            return None

        # REQUIRE: Not overbought yet
        if latest['rsi'] > 75:
            return None

        # REQUIRE: MACD positive or turning positive
        if latest['macd_hist'] < 0:
            if len(df) > 1 and df.iloc[-2]['macd_hist'] >= latest['macd_hist']:
                return None  # MACD falling, skip

        # REQUIRE: Momentum accelerating (this hour > last hour)
        if len(df) > 1:
            prev_momentum = df.iloc[-2]['momentum_1h']
            if momentum < prev_momentum * 0.8:
                return None

        # Score
        confidence = 0.60

        # Bonus: Very strong momentum
        if momentum > self.params['momentum_threshold'] * 2:
            confidence += 0.15
        elif momentum > self.params['momentum_threshold'] * 1.5:
            confidence += 0.10

        # Bonus: High volume breakout
        if volume_ratio > 2.0:
            confidence += 0.10
        elif volume_ratio > 1.5:
            confidence += 0.05

        # Bonus: Above EMA50 (longer term trend)
        if latest['above_ema50']:
            confidence += 0.05

        # Bonus: RSI in sweet spot (45-65)
        if 45 < latest['rsi'] < 65:
            confidence += 0.05

        # Bonus: Breaking recent high
        if latest['close'] > df.iloc[-2]['swing_high']:
            confidence += 0.05

        return {
            'confidence': min(0.95, confidence),
            'reason': f"Breakout: +{momentum*100:.1f}% 1H, Vol {volume_ratio:.1f}x"
        }

    def _check_mean_reversion(self, df: pd.DataFrame, latest: pd.Series) -> Optional[Dict]:
        """
        Mean reversion entry.

        Buy deep oversold conditions with signs of reversal.
        """
        rsi = latest['rsi']
        bb_position = latest['bb_position']
        volume_ratio = latest['volume_ratio']

        # REQUIRE: Oversold condition (RSI < 30 OR BB position < 5%)
        rsi_oversold = rsi < self.params['rsi_oversold']
        bb_oversold = bb_position < self.params['oversold_bb_threshold']

        if not (rsi_oversold or bb_oversold):
            return None

        # REQUIRE: Signs of reversal (RSI turning up)
        if len(df) > 2:
            rsi_prev = df.iloc[-2]['rsi']
            rsi_prev2 = df.iloc[-3]['rsi']
            # Must be stabilizing or turning
            if rsi < rsi_prev < rsi_prev2 - 2:
                return None  # Still falling hard

        # REQUIRE: Not in freefall (momentum not too negative)
        if latest['momentum_4h'] < -0.08:  # Down more than 8% in 4 hours = falling knife
            return None

        # Score
        confidence = 0.55

        # Bonus: Very oversold
        if rsi < 25:
            confidence += 0.15
        elif rsi < 30:
            confidence += 0.10

        # Bonus: At/below lower BB
        if bb_position < 0:
            confidence += 0.15
        elif bb_position < 0.05:
            confidence += 0.10

        # Bonus: High volume on dip (capitulation)
        if volume_ratio > 2.0:
            confidence += 0.10
        elif volume_ratio > 1.5:
            confidence += 0.05

        # Bonus: MACD histogram turning up
        if len(df) > 1 and latest['macd_hist'] > df.iloc[-2]['macd_hist']:
            confidence += 0.05

        # Bonus: Near swing low support
        if latest['close'] <= latest['swing_low'] * 1.01:
            confidence += 0.05

        return {
            'confidence': min(0.95, confidence),
            'reason': f"Reversion: RSI {rsi:.0f}, BB {bb_position*100:.0f}%"
        }


class CryptoSwingBacktester:
    """Backtest crypto swing strategy on 1H bars"""

    def __init__(
        self,
        initial_capital: float = 10000,
        position_size_pct: float = 0.20,  # 20% per trade (fewer trades, bigger size)
        commission_pct: float = 0.001,
    ):
        self.initial_capital = initial_capital
        self.position_size_pct = position_size_pct
        self.commission_pct = commission_pct

    def backtest(self, df: pd.DataFrame, symbol: str) -> Dict[str, Any]:
        """Run backtest"""
        trader = CryptoSwingTrader()

        capital = self.initial_capital
        equity_curve = [capital]
        trades = []
        position = None
        bars_since_trade = 0

        warmup = 50
        max_hold_bars = trader.params['max_hold_hours']  # 1 bar = 1 hour

        for i in range(warmup, len(df)):
            current_data = df.iloc[:i+1].copy()
            bar = df.iloc[i]

            bars_since_trade += 1

            if position:
                # Calculate P/L
                pnl_pct = (bar['close'] - position['entry_price']) / position['entry_price']

                # Track peak
                if 'peak_pnl' not in position:
                    position['peak_pnl'] = pnl_pct
                else:
                    position['peak_pnl'] = max(position['peak_pnl'], pnl_pct)

                exit_price = None
                exit_reason = None

                # Check exits
                if pnl_pct >= trader.params['target_pct']:
                    exit_price = bar['close']
                    exit_reason = 'TARGET'
                elif trader.params['use_trailing'] and position['peak_pnl'] >= trader.params['trailing_activation']:
                    trail_level = position['peak_pnl'] - trader.params['trailing_pct']
                    if pnl_pct <= trail_level:
                        exit_price = bar['close']
                        exit_reason = 'TRAIL'
                elif pnl_pct <= trader.params['stop_pct']:
                    exit_price = bar['close']
                    exit_reason = 'STOP'
                elif bars_since_trade >= max_hold_bars:
                    exit_price = bar['close']
                    exit_reason = 'TIMEOUT'

                if exit_price:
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
                        'bars_held': bars_since_trade,
                        'reason': position['reason']
                    })

                    position = None
                    bars_since_trade = 0

            else:
                # Look for entry (cooldown of 2 bars)
                if bars_since_trade >= 2:
                    signals = trader.analyze(current_data, symbol)

                    if signals and signals[0].confidence >= 0.60:
                        signal = signals[0]

                        position_value = capital * self.position_size_pct
                        qty = position_value / signal.price
                        commission = qty * signal.price * self.commission_pct

                        position = {
                            'entry_price': signal.price,
                            'qty': qty,
                            'entry_time': bar.name,
                            'reason': signal.entry_reason
                        }

                        capital -= commission
                        bars_since_trade = 0

            equity_curve.append(capital)

        # Close any open position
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
                'bars_held': bars_since_trade,
                'reason': position['reason']
            })
            equity_curve.append(capital)

        return self._calculate_stats(trades, equity_curve, symbol)

    def _calculate_stats(self, trades: List[Dict], equity_curve: List[float], symbol: str) -> Dict[str, Any]:
        """Calculate statistics"""
        if not trades:
            return {
                'symbol': symbol, 'total_trades': 0, 'win_rate': 0,
                'total_return': 0, 'total_pnl': 0, 'sharpe': 0, 'max_dd': 0,
                'profit_factor': 0, 'trades': []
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
