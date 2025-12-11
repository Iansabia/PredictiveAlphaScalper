#!/usr/bin/env python3
"""
Options Scalper - High frequency options trading

Why Options for Scalping:
1. LEVERAGE: A 0.5% stock move = 10-20% option move (depending on delta)
2. DEFINED RISK: Max loss is the premium paid
3. BOTH DIRECTIONS: Buy calls for bullish, puts for bearish

Strategy:
- Use 0-3 DTE options for maximum gamma (fastest price movement)
- Buy ATM or slightly OTM options for best leverage
- Target 15-20% option gains (equivalent to ~1% stock move)
- Exit on 30% loss to preserve capital
- Hold max 30 minutes (theta decay accelerates near expiry)

Key Insight:
With options, we can have 1:1 or better risk/reward while only needing
the stock to move 1% in our direction. This fixes the fundamental
problem with stock scalping (small gains, large losses).
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any, Tuple
from enum import Enum


class OptionType(Enum):
    CALL = "call"
    PUT = "put"


@dataclass
class OptionScalpSignal:
    """An options scalping signal"""
    symbol: str                    # Underlying symbol
    option_type: OptionType        # Call or Put
    direction: str                 # "bullish" or "bearish"
    strike: float                  # Recommended strike
    expiration_days: int           # Days to expiration

    confidence: float              # 0-1 signal strength
    target_pct: float             # Target gain on option (e.g., 0.15 = 15%)
    stop_pct: float               # Stop loss on option (e.g., -0.30 = -30%)
    max_hold_minutes: int         # Maximum hold time

    entry_reason: str
    underlying_price: float
    timestamp: datetime = field(default_factory=datetime.now)


class OptionsScalper:
    """
    Options Scalper Strategy

    Uses momentum and RSI signals on the underlying to trade short-dated options.
    The leverage from options means small stock moves = large option gains.
    """

    def __init__(self):
        self.params = {
            # Signal thresholds - STRONG MOMENTUM ONLY
            'rsi_period': 7,
            'rsi_oversold': 30,        # Only trade clear oversold
            'rsi_overbought': 70,      # Only trade clear overbought

            # Momentum - STRICT but achievable
            'momentum_period': 3,       # 3 bars = 15 min (shorter for fresher signal)
            'momentum_threshold': 0.007, # Need 0.7% move in 3 bars = STRONG

            # Bollinger Bands
            'bb_period': 20,
            'bb_std': 2.0,             # Standard bands

            # Option selection
            'preferred_dte': 3,         # 0-3 DTE for max gamma
            'delta_range': (0.40, 0.60), # ATM range

            # Risk management - BALANCED
            'target_pct': 0.10,         # 10% target gain
            'stop_pct': -0.15,          # 15% max loss (limit damage)
            'max_hold_minutes': 20,     # 20 min max - give time to develop
            'use_trailing': True,       # Lock in profits
            'trailing_activation': 0.05, # Activate at 5% gain
            'trailing_pct': 0.03,       # Trail 3% behind peak

            # Volume filter
            'min_volume_ratio': 0.8,
        }

    def analyze(self, df: pd.DataFrame, symbol: str) -> List[OptionScalpSignal]:
        """
        Analyze underlying for options scalping opportunities.

        Returns signals indicating whether to buy calls (bullish) or puts (bearish).
        """
        if len(df) < 30:
            return []

        df = self._calculate_indicators(df)
        latest = df.iloc[-1]

        signals = []

        # Check for bullish signal (buy calls)
        bullish = self._check_bullish_signal(df, latest)
        if bullish:
            signals.append(self._create_signal(
                symbol=symbol,
                option_type=OptionType.CALL,
                direction="bullish",
                confidence=bullish['confidence'],
                reason=bullish['reason'],
                underlying_price=latest['close']
            ))

        # Check for bearish signal (buy puts)
        bearish = self._check_bearish_signal(df, latest)
        if bearish:
            signals.append(self._create_signal(
                symbol=symbol,
                option_type=OptionType.PUT,
                direction="bearish",
                confidence=bearish['confidence'],
                reason=bearish['reason'],
                underlying_price=latest['close']
            ))

        # Return highest confidence signal
        signals.sort(key=lambda x: x.confidence, reverse=True)
        return signals[:1]

    def _calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators on underlying"""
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

        # Momentum (% change over last N bars)
        df['momentum'] = close.pct_change(self.params['momentum_period'])

        # Short-term trend
        df['ema_5'] = close.ewm(span=5).mean()
        df['ema_10'] = close.ewm(span=10).mean()
        df['trend_up'] = df['ema_5'] > df['ema_10']

        # Volume
        df['volume_sma'] = volume.rolling(20).mean()
        df['volume_ratio'] = volume / (df['volume_sma'] + 1)

        # Price position in range
        df['range_position'] = (close - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)

        return df.fillna(0)

    def _check_bullish_signal(self, df: pd.DataFrame, latest: pd.Series) -> Optional[Dict]:
        """
        Check for bullish entry signal (buy calls).

        ONLY trade VERY strong momentum with multiple confirmations.
        """
        momentum = latest['momentum']
        volume_ok = latest['volume_ratio'] >= self.params['min_volume_ratio']

        # REQUIRE: Very strong momentum (1%+ move in 3 bars)
        if momentum < self.params['momentum_threshold']:
            return None

        # REQUIRE: Adequate volume
        if not volume_ok:
            return None

        # REQUIRE: Trend confirmation (EMA5 > EMA10)
        if not latest['trend_up']:
            return None

        # REQUIRE: RSI not overbought (room to run)
        if latest['rsi'] > 65:  # Stricter - more room needed
            return None

        # REQUIRE: Momentum is ACCELERATING (not fading)
        if len(df) > 1:
            prev_momentum = df.iloc[-2]['momentum']
            if momentum < prev_momentum:  # Momentum fading = bad entry
                return None

        # Score the setup
        confidence = 0.65

        # Bonus: Extra strong momentum (1.5%+)
        if momentum > self.params['momentum_threshold'] * 1.5:
            confidence += 0.15

        # Bonus: High volume spike
        if latest['volume_ratio'] > 2.0:
            confidence += 0.1

        # Bonus: Price broke above BB mid recently
        if latest['close'] > latest['bb_mid']:
            confidence += 0.05

        return {
            'confidence': min(0.95, confidence),
            'reason': f"Accelerating momentum: +{momentum*100:.2f}%"
        }

    def _check_bearish_signal(self, df: pd.DataFrame, latest: pd.Series) -> Optional[Dict]:
        """
        Check for bearish entry signal (buy puts).

        ONLY trade VERY strong momentum with multiple confirmations.
        """
        momentum = latest['momentum']
        volume_ok = latest['volume_ratio'] >= self.params['min_volume_ratio']

        # REQUIRE: Very strong negative momentum (-1%+ move in 3 bars)
        if momentum > -self.params['momentum_threshold']:
            return None

        # REQUIRE: Adequate volume
        if not volume_ok:
            return None

        # REQUIRE: Trend confirmation (EMA5 < EMA10)
        if latest['trend_up']:
            return None

        # REQUIRE: RSI not oversold (room to fall)
        if latest['rsi'] < 35:  # Stricter - more room needed
            return None

        # REQUIRE: Momentum is ACCELERATING (not fading)
        if len(df) > 1:
            prev_momentum = df.iloc[-2]['momentum']
            if momentum > prev_momentum:  # Negative momentum fading = bad entry
                return None

        # Score the setup
        confidence = 0.65

        # Bonus: Extra strong momentum (-1.5%+)
        if momentum < -self.params['momentum_threshold'] * 1.5:
            confidence += 0.15

        # Bonus: High volume spike
        if latest['volume_ratio'] > 2.0:
            confidence += 0.1

        # Bonus: Price broke below BB mid recently
        if latest['close'] < latest['bb_mid']:
            confidence += 0.05

        return {
            'confidence': min(0.95, confidence),
            'reason': f"Accelerating momentum: {momentum*100:.2f}%"
        }

    def _create_signal(
        self,
        symbol: str,
        option_type: OptionType,
        direction: str,
        confidence: float,
        reason: str,
        underlying_price: float
    ) -> OptionScalpSignal:
        """Create an options scalping signal"""

        # Recommend ATM strike (round to nearest 2.5 for most stocks)
        strike = round(underlying_price / 2.5) * 2.5

        return OptionScalpSignal(
            symbol=symbol,
            option_type=option_type,
            direction=direction,
            strike=strike,
            expiration_days=self.params['preferred_dte'],
            confidence=confidence,
            target_pct=self.params['target_pct'],
            stop_pct=self.params['stop_pct'],
            max_hold_minutes=self.params['max_hold_minutes'],
            entry_reason=reason,
            underlying_price=underlying_price
        )


class OptionsScalpBacktester:
    """
    Backtest options scalping strategy.

    Note: This is a simplified simulation that estimates option P/L based on
    underlying price movement and delta. Real options have more complex behavior
    (gamma, theta, IV changes) but this gives a reasonable approximation.
    """

    def __init__(
        self,
        initial_capital: float = 10000,
        position_size_pct: float = 0.05,  # 5% per trade
        commission: float = 0.65,          # Per contract commission
        estimated_delta: float = 0.50      # ATM delta estimate
    ):
        self.initial_capital = initial_capital
        self.position_size_pct = position_size_pct
        self.commission = commission
        self.estimated_delta = estimated_delta

    def backtest(self, df: pd.DataFrame, symbol: str) -> Dict[str, Any]:
        """
        Run backtest simulating options trades.

        Assumes:
        - ATM options with ~0.50 delta
        - Option price roughly = 2-3% of underlying for 0-3 DTE
        - Linear delta approximation (ignores gamma, good enough for short holds)
        """
        scalper = OptionsScalper()

        capital = self.initial_capital
        equity_curve = [capital]
        trades = []
        position = None
        bars_since_trade = 0

        warmup = 30
        max_hold_bars = 6  # ~30 min on 5-min bars

        for i in range(warmup, len(df)):
            current_data = df.iloc[:i+1].copy()
            bar = df.iloc[i]

            bars_since_trade += 1

            if position:
                # Calculate option P/L based on underlying movement
                if position['option_type'] == OptionType.CALL:
                    underlying_pnl_pct = (bar['close'] - position['underlying_entry']) / position['underlying_entry']
                else:  # PUT
                    underlying_pnl_pct = (position['underlying_entry'] - bar['close']) / position['underlying_entry']

                # Rough option P/L: delta * underlying_move / option_price
                # For ATM option worth ~2.5% of underlying with 0.50 delta:
                # 1% underlying move = 0.5% / 2.5% = 20% option move
                option_price_pct = 0.025  # Assume option is 2.5% of underlying
                option_pnl_pct = (self.estimated_delta * underlying_pnl_pct) / option_price_pct

                # Apply theta decay (~0.3% per bar for 0-3 DTE options)
                theta_decay = 0.003 * bars_since_trade
                option_pnl_pct -= theta_decay

                # Track peak P/L for trailing
                if 'peak_pnl' not in position:
                    position['peak_pnl'] = option_pnl_pct
                else:
                    position['peak_pnl'] = max(position['peak_pnl'], option_pnl_pct)

                exit_price = None
                exit_reason = None

                # Check exits
                if option_pnl_pct >= scalper.params['target_pct']:
                    exit_price = position['option_entry'] * (1 + scalper.params['target_pct'])
                    exit_reason = 'TARGET'
                # Trailing stop - only if we've been in profit
                elif scalper.params.get('use_trailing') and position['peak_pnl'] >= scalper.params.get('trailing_activation', 0.10):
                    trail_level = position['peak_pnl'] - scalper.params.get('trailing_pct', 0.05)
                    if option_pnl_pct <= trail_level:
                        exit_price = position['option_entry'] * (1 + option_pnl_pct)
                        exit_reason = 'TRAIL'
                elif option_pnl_pct <= scalper.params['stop_pct']:
                    exit_price = position['option_entry'] * (1 + scalper.params['stop_pct'])
                    exit_reason = 'STOP'
                elif bars_since_trade >= max_hold_bars:
                    exit_price = position['option_entry'] * (1 + option_pnl_pct)
                    exit_reason = 'TIMEOUT'

                if exit_price:
                    # Calculate actual P/L
                    contracts = position['contracts']
                    entry_cost = position['option_entry'] * 100 * contracts + self.commission * contracts
                    exit_value = exit_price * 100 * contracts - self.commission * contracts
                    pnl = exit_value - entry_cost

                    capital += pnl

                    trades.append({
                        'entry_time': position['entry_time'],
                        'exit_time': bar.name,
                        'option_type': position['option_type'].value,
                        'underlying_entry': position['underlying_entry'],
                        'underlying_exit': bar['close'],
                        'underlying_pnl_pct': underlying_pnl_pct,
                        'option_entry': position['option_entry'],
                        'option_exit': exit_price,
                        'option_pnl_pct': option_pnl_pct,
                        'pnl': pnl,
                        'exit_reason': exit_reason,
                        'bars_held': bars_since_trade
                    })

                    position = None
                    bars_since_trade = 0

            else:
                if bars_since_trade >= 2:  # Cooldown
                    signals = scalper.analyze(current_data, symbol)

                    if signals:
                        signal = signals[0]

                        # Estimate option price as 2.5% of underlying
                        option_price = signal.underlying_price * 0.025

                        # Calculate position size
                        position_value = capital * self.position_size_pct
                        contracts = max(1, int(position_value / (option_price * 100)))

                        position = {
                            'option_type': signal.option_type,
                            'underlying_entry': signal.underlying_price,
                            'option_entry': option_price,
                            'contracts': contracts,
                            'entry_time': bar.name,
                            'reason': signal.entry_reason
                        }

                        bars_since_trade = 0

            equity_curve.append(capital)

        # Close open position
        if position:
            bar = df.iloc[-1]
            if position['option_type'] == OptionType.CALL:
                underlying_pnl_pct = (bar['close'] - position['underlying_entry']) / position['underlying_entry']
            else:
                underlying_pnl_pct = (position['underlying_entry'] - bar['close']) / position['underlying_entry']

            option_price_pct = 0.025
            option_pnl_pct = (self.estimated_delta * underlying_pnl_pct) / option_price_pct
            option_pnl_pct -= 0.003 * bars_since_trade

            exit_price = position['option_entry'] * (1 + option_pnl_pct)
            contracts = position['contracts']
            entry_cost = position['option_entry'] * 100 * contracts + self.commission * contracts
            exit_value = exit_price * 100 * contracts - self.commission * contracts
            pnl = exit_value - entry_cost

            capital += pnl
            trades.append({
                'entry_time': position['entry_time'],
                'exit_time': bar.name,
                'option_type': position['option_type'].value,
                'underlying_entry': position['underlying_entry'],
                'underlying_exit': bar['close'],
                'underlying_pnl_pct': underlying_pnl_pct,
                'option_entry': position['option_entry'],
                'option_exit': exit_price,
                'option_pnl_pct': option_pnl_pct,
                'pnl': pnl,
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
                'avg_win': 0, 'avg_loss': 0, 'avg_win_pct': 0, 'avg_loss_pct': 0,
                'profit_factor': 0, 'by_exit_reason': {}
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
            'win_rate': len(wins) / len(trades),
            'avg_win': np.mean([t['pnl'] for t in wins]) if wins else 0,
            'avg_loss': np.mean([t['pnl'] for t in losses]) if losses else 0,
            'avg_win_pct': np.mean([t['option_pnl_pct'] for t in wins]) if wins else 0,
            'avg_loss_pct': np.mean([t['option_pnl_pct'] for t in losses]) if losses else 0,
            'profit_factor': total_win / total_loss if total_loss > 0 else float('inf'),
            'total_return': (equity_curve[-1] - equity_curve[0]) / equity_curve[0],
            'total_pnl': equity_curve[-1] - equity_curve[0],
            'max_dd': max_dd,
            'avg_bars_held': np.mean([t['bars_held'] for t in trades]),
            'by_exit_reason': by_exit,
            'equity_curve': equity_curve,
            'trades': trades
        }
