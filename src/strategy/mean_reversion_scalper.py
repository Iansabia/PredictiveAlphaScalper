#!/usr/bin/env python3
"""
Mean Reversion Scalper - High Win Rate Microtrading

This strategy focuses on MEAN REVERSION rather than momentum because:
1. Mean reversion has statistical edge at micro timeframes
2. Markets oscillate around VWAP/EMA - predictable bounce points
3. Overbought/oversold extremes tend to revert quickly
4. Higher win rate (60%+) with smaller gains per trade

Key principles:
- Enter on deviation from mean (2+ standard deviations)
- Exit when price returns toward mean
- Very tight targets (just need price to move back toward mean)
- Stop loss just beyond the extreme
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Optional, Any, Tuple
from enum import Enum


class ScalpSignal(Enum):
    VWAP_REVERSION = "vwap_reversion"
    BOLLINGER_BOUNCE = "bollinger_bounce"
    RSI_EXTREME = "rsi_extreme"
    ZSCORE_EXTREME = "zscore_extreme"


@dataclass
class ScalpOpportunity:
    """A scalping opportunity"""
    symbol: str
    direction: int  # 1 = long, -1 = short
    signal_type: ScalpSignal
    entry_price: float
    stop_loss: float
    take_profit: float
    confidence: float

    deviation_score: float = 0.0  # How far from mean
    timestamp: datetime = field(default_factory=datetime.now)
    reasons: List[str] = field(default_factory=list)

    @property
    def risk_pct(self) -> float:
        return abs(self.entry_price - self.stop_loss) / self.entry_price

    @property
    def reward_pct(self) -> float:
        return abs(self.take_profit - self.entry_price) / self.entry_price


class MeanReversionScalper:
    """
    High-frequency mean reversion scalper.

    The edge: Markets revert to the mean more often than they trend at micro timeframes.
    When price deviates significantly from VWAP or moving averages, there's a statistical
    tendency to return. This strategy exploits that.
    """

    def __init__(self, can_short: bool = False):
        self.can_short = can_short

        # Parameters tuned for mean reversion - WIDER STOPS
        self.params = {
            # Deviation thresholds - WAIT FOR MORE EXTREME
            'zscore_entry': 2.5,        # Enter at 2.5 std devs (more extreme)
            'zscore_exit': 0.3,         # Exit when back to 0.3 std devs (closer to mean)
            'rsi_oversold': 15,         # RSI more extreme oversold
            'rsi_overbought': 85,       # RSI more extreme overbought
            'bb_lower_entry': 0.02,     # Bottom 2% of Bollinger (more extreme)
            'bb_upper_entry': 0.98,     # Top 2% of Bollinger

            # Risk management - WIDER STOPS to avoid noise
            'risk_reward_min': 0.8,     # Accept 0.8:1 R:R for higher win rate
            'max_risk_pct': 0.01,       # 1% max risk per trade
            'atr_stop_mult': 2.5,       # Stop at 2.5x ATR from entry (WIDER)

            # Timing
            'cooldown_bars': 3,         # More bars between trades
            'max_hold_bars': 30,        # Hold longer for mean reversion

            # Filters
            'min_volume_ratio': 1.0,    # Need volume confirmation
            'min_confidence': 0.70,     # Higher confidence threshold
        }

    def analyze(self, df: pd.DataFrame, symbol: str) -> List[ScalpOpportunity]:
        """Analyze for mean reversion opportunities"""
        if len(df) < 50:
            return []

        # Calculate indicators
        df = self._calculate_indicators(df)

        opportunities = []

        latest = df.iloc[-1]
        prev = df.iloc[-2]

        # Check each mean reversion signal type
        for check_fn in [
            self._check_zscore_extreme,
            self._check_bollinger_bounce,
            self._check_rsi_extreme,
            self._check_vwap_reversion,
        ]:
            opp = check_fn(df, latest, prev, symbol)
            if opp and opp.confidence >= self.params['min_confidence']:
                opportunities.append(opp)

        # Sort by confidence and return best
        opportunities.sort(key=lambda x: x.confidence, reverse=True)
        return opportunities[:1] if opportunities else []

    def _calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate mean reversion indicators"""
        df = df.copy()
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume']

        # === VWAP (Volume Weighted Average Price) ===
        typical_price = (high + low + close) / 3
        df['vwap'] = (typical_price * volume).cumsum() / volume.cumsum()
        df['vwap_deviation'] = (close - df['vwap']) / df['vwap']

        # === Moving Averages ===
        df['sma_10'] = close.rolling(10).mean()
        df['sma_20'] = close.rolling(20).mean()
        df['ema_9'] = close.ewm(span=9).mean()

        # === Z-Score (deviation from mean) ===
        df['zscore_10'] = (close - df['sma_10']) / close.rolling(10).std()
        df['zscore_20'] = (close - df['sma_20']) / close.rolling(20).std()

        # === Bollinger Bands ===
        df['bb_mid'] = df['sma_20']
        df['bb_std'] = close.rolling(20).std()
        df['bb_upper'] = df['bb_mid'] + 2 * df['bb_std']
        df['bb_lower'] = df['bb_mid'] - 2 * df['bb_std']
        df['bb_position'] = (close - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])

        # === RSI ===
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(7).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(7).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))

        # === Stochastic ===
        lowest_10 = low.rolling(10).min()
        highest_10 = high.rolling(10).max()
        df['stoch_k'] = 100 * (close - lowest_10) / (highest_10 - lowest_10 + 1e-10)
        df['stoch_d'] = df['stoch_k'].rolling(3).mean()

        # === ATR for stop sizing ===
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)
        df['atr'] = tr.rolling(10).mean()
        df['atr_pct'] = df['atr'] / close

        # === Volume Analysis ===
        df['volume_sma'] = volume.rolling(20).mean()
        df['volume_ratio'] = volume / (df['volume_sma'] + 1)

        # === Price Action ===
        df['range'] = high - low
        df['body'] = close - df['open']
        df['is_bullish'] = close > df['open']

        # === Mean Reversion Score (composite) ===
        # Higher score = more extended from mean = better reversion opportunity
        df['reversion_score'] = (
            df['zscore_20'].abs() * 0.3 +
            (df['bb_position'].apply(lambda x: abs(x - 0.5) * 2)) * 0.3 +
            ((df['rsi'] - 50).abs() / 50) * 0.2 +
            df['vwap_deviation'].abs() * 100 * 0.2
        )

        return df.fillna(0)

    def _check_zscore_extreme(
        self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series, symbol: str
    ) -> Optional[ScalpOpportunity]:
        """Check for z-score extreme reversion"""
        entry_price = latest['close']
        atr = latest['atr'] if latest['atr'] > 0 else entry_price * 0.003

        zscore = latest['zscore_20']

        # === LONG: Extremely oversold (negative z-score) ===
        if zscore < -self.params['zscore_entry']:
            # Check for reversal confirmation
            conditions = [
                zscore > prev['zscore_20'],  # Z-score turning up
                latest['rsi'] > prev['rsi'],  # RSI turning up
                latest['stoch_k'] > prev['stoch_k'],  # Stoch turning up
                latest['close'] > latest['bb_lower'],  # Not breaking lower band
                latest['volume_ratio'] >= self.params['min_volume_ratio'],
            ]

            if sum(conditions) >= 3:
                confidence = 0.5 + (abs(zscore) - 2) * 0.1 + sum(conditions) * 0.05

                # Target: return toward mean (z-score = exit threshold)
                target_price = latest['sma_20'] + self.params['zscore_exit'] * latest['bb_std']

                # Stop: below recent low or 1.2x ATR
                stop_loss = min(latest['low'] * 0.999, entry_price - atr * self.params['atr_stop_mult'])

                # Ensure R:R is acceptable
                risk = entry_price - stop_loss
                reward = target_price - entry_price
                if reward / risk >= self.params['risk_reward_min']:
                    return ScalpOpportunity(
                        symbol=symbol,
                        direction=1,
                        signal_type=ScalpSignal.ZSCORE_EXTREME,
                        entry_price=entry_price,
                        stop_loss=stop_loss,
                        take_profit=target_price,
                        confidence=min(0.95, confidence),
                        deviation_score=abs(zscore),
                        reasons=[f"Z-score: {zscore:.2f}", "Mean reversion long"]
                    )

        # === SHORT: Extremely overbought (positive z-score) ===
        if self.can_short and zscore > self.params['zscore_entry']:
            conditions = [
                zscore < prev['zscore_20'],  # Z-score turning down
                latest['rsi'] < prev['rsi'],  # RSI turning down
                latest['stoch_k'] < prev['stoch_k'],
                latest['close'] < latest['bb_upper'],
                latest['volume_ratio'] >= self.params['min_volume_ratio'],
            ]

            if sum(conditions) >= 3:
                confidence = 0.5 + (abs(zscore) - 2) * 0.1 + sum(conditions) * 0.05

                target_price = latest['sma_20'] - self.params['zscore_exit'] * latest['bb_std']
                stop_loss = max(latest['high'] * 1.001, entry_price + atr * self.params['atr_stop_mult'])

                risk = stop_loss - entry_price
                reward = entry_price - target_price
                if reward / risk >= self.params['risk_reward_min']:
                    return ScalpOpportunity(
                        symbol=symbol,
                        direction=-1,
                        signal_type=ScalpSignal.ZSCORE_EXTREME,
                        entry_price=entry_price,
                        stop_loss=stop_loss,
                        take_profit=target_price,
                        confidence=min(0.95, confidence),
                        deviation_score=abs(zscore),
                        reasons=[f"Z-score: {zscore:.2f}", "Mean reversion short"]
                    )

        return None

    def _check_bollinger_bounce(
        self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series, symbol: str
    ) -> Optional[ScalpOpportunity]:
        """Check for Bollinger Band bounce"""
        entry_price = latest['close']
        atr = latest['atr'] if latest['atr'] > 0 else entry_price * 0.003

        bb_pos = latest['bb_position']

        # === LONG: At lower Bollinger band ===
        if bb_pos < self.params['bb_lower_entry']:
            conditions = [
                latest['close'] > latest['bb_lower'],  # Bouncing off, not breaking
                latest['is_bullish'],  # Bullish candle
                latest['rsi'] < 35,  # Oversold RSI
                latest['rsi'] > prev['rsi'],  # RSI turning
                latest['stoch_k'] < 25,  # Stoch oversold
            ]

            if sum(conditions) >= 3:
                confidence = 0.5 + (0.05 - bb_pos) * 2 + sum(conditions) * 0.05

                # Target: middle of Bollinger Bands
                target_price = latest['bb_mid']
                stop_loss = latest['bb_lower'] - atr * 0.5

                risk = entry_price - stop_loss
                reward = target_price - entry_price
                if reward / risk >= self.params['risk_reward_min']:
                    return ScalpOpportunity(
                        symbol=symbol,
                        direction=1,
                        signal_type=ScalpSignal.BOLLINGER_BOUNCE,
                        entry_price=entry_price,
                        stop_loss=stop_loss,
                        take_profit=target_price,
                        confidence=min(0.95, confidence),
                        deviation_score=1 - bb_pos,
                        reasons=[f"BB Position: {bb_pos:.2%}", "Lower band bounce"]
                    )

        # === SHORT: At upper Bollinger band ===
        if self.can_short and bb_pos > self.params['bb_upper_entry']:
            conditions = [
                latest['close'] < latest['bb_upper'],
                not latest['is_bullish'],
                latest['rsi'] > 65,
                latest['rsi'] < prev['rsi'],
                latest['stoch_k'] > 75,
            ]

            if sum(conditions) >= 3:
                confidence = 0.5 + (bb_pos - 0.95) * 2 + sum(conditions) * 0.05

                target_price = latest['bb_mid']
                stop_loss = latest['bb_upper'] + atr * 0.5

                risk = stop_loss - entry_price
                reward = entry_price - target_price
                if reward / risk >= self.params['risk_reward_min']:
                    return ScalpOpportunity(
                        symbol=symbol,
                        direction=-1,
                        signal_type=ScalpSignal.BOLLINGER_BOUNCE,
                        entry_price=entry_price,
                        stop_loss=stop_loss,
                        take_profit=target_price,
                        confidence=min(0.95, confidence),
                        deviation_score=bb_pos,
                        reasons=[f"BB Position: {bb_pos:.2%}", "Upper band bounce"]
                    )

        return None

    def _check_rsi_extreme(
        self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series, symbol: str
    ) -> Optional[ScalpOpportunity]:
        """Check for RSI extreme reversion"""
        entry_price = latest['close']
        atr = latest['atr'] if latest['atr'] > 0 else entry_price * 0.003

        rsi = latest['rsi']

        # === LONG: RSI extremely oversold ===
        if rsi < self.params['rsi_oversold']:
            conditions = [
                rsi > prev['rsi'],  # RSI turning up
                latest['stoch_k'] > prev['stoch_k'],  # Stoch confirming
                latest['is_bullish'],  # Bullish candle
                latest['close'] > df['low'].iloc[-3:].min(),  # Not making new lows
            ]

            if sum(conditions) >= 3:
                confidence = 0.55 + (self.params['rsi_oversold'] - rsi) * 0.02 + sum(conditions) * 0.05

                # Target RSI 40-45 region
                target_move = atr * 1.5
                target_price = entry_price + target_move
                stop_loss = entry_price - atr * self.params['atr_stop_mult']

                return ScalpOpportunity(
                    symbol=symbol,
                    direction=1,
                    signal_type=ScalpSignal.RSI_EXTREME,
                    entry_price=entry_price,
                    stop_loss=stop_loss,
                    take_profit=target_price,
                    confidence=min(0.95, confidence),
                    deviation_score=(50 - rsi) / 50,
                    reasons=[f"RSI: {rsi:.1f}", "Oversold bounce"]
                )

        # === SHORT: RSI extremely overbought ===
        if self.can_short and rsi > self.params['rsi_overbought']:
            conditions = [
                rsi < prev['rsi'],
                latest['stoch_k'] < prev['stoch_k'],
                not latest['is_bullish'],
                latest['close'] < df['high'].iloc[-3:].max(),
            ]

            if sum(conditions) >= 3:
                confidence = 0.55 + (rsi - self.params['rsi_overbought']) * 0.02 + sum(conditions) * 0.05

                target_move = atr * 1.5
                target_price = entry_price - target_move
                stop_loss = entry_price + atr * self.params['atr_stop_mult']

                return ScalpOpportunity(
                    symbol=symbol,
                    direction=-1,
                    signal_type=ScalpSignal.RSI_EXTREME,
                    entry_price=entry_price,
                    stop_loss=stop_loss,
                    take_profit=target_price,
                    confidence=min(0.95, confidence),
                    deviation_score=(rsi - 50) / 50,
                    reasons=[f"RSI: {rsi:.1f}", "Overbought pullback"]
                )

        return None

    def _check_vwap_reversion(
        self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series, symbol: str
    ) -> Optional[ScalpOpportunity]:
        """Check for VWAP reversion"""
        entry_price = latest['close']
        atr = latest['atr'] if latest['atr'] > 0 else entry_price * 0.003
        vwap = latest['vwap']
        deviation = latest['vwap_deviation']

        # === LONG: Price significantly below VWAP ===
        if deviation < -0.005:  # 0.5% below VWAP
            conditions = [
                latest['close'] > prev['close'],  # Bouncing
                latest['rsi'] > prev['rsi'],
                latest['volume_ratio'] > 1.0,  # Volume on the bounce
                latest['close'] > df['low'].iloc[-5:].min() * 1.001,  # Not at new lows
            ]

            if sum(conditions) >= 3:
                confidence = 0.5 + abs(deviation) * 10 + sum(conditions) * 0.05

                # Target: VWAP
                target_price = vwap
                stop_loss = entry_price - atr * self.params['atr_stop_mult']

                risk = entry_price - stop_loss
                reward = target_price - entry_price
                if reward / risk >= self.params['risk_reward_min']:
                    return ScalpOpportunity(
                        symbol=symbol,
                        direction=1,
                        signal_type=ScalpSignal.VWAP_REVERSION,
                        entry_price=entry_price,
                        stop_loss=stop_loss,
                        take_profit=target_price,
                        confidence=min(0.95, confidence),
                        deviation_score=abs(deviation) * 100,
                        reasons=[f"VWAP Dev: {deviation*100:.2f}%", "VWAP reversion long"]
                    )

        # === SHORT: Price significantly above VWAP ===
        if self.can_short and deviation > 0.005:
            conditions = [
                latest['close'] < prev['close'],
                latest['rsi'] < prev['rsi'],
                latest['volume_ratio'] > 1.0,
                latest['close'] < df['high'].iloc[-5:].max() * 0.999,
            ]

            if sum(conditions) >= 3:
                confidence = 0.5 + abs(deviation) * 10 + sum(conditions) * 0.05

                target_price = vwap
                stop_loss = entry_price + atr * self.params['atr_stop_mult']

                risk = stop_loss - entry_price
                reward = entry_price - target_price
                if reward / risk >= self.params['risk_reward_min']:
                    return ScalpOpportunity(
                        symbol=symbol,
                        direction=-1,
                        signal_type=ScalpSignal.VWAP_REVERSION,
                        entry_price=entry_price,
                        stop_loss=stop_loss,
                        take_profit=target_price,
                        confidence=min(0.95, confidence),
                        deviation_score=abs(deviation) * 100,
                        reasons=[f"VWAP Dev: {deviation*100:.2f}%", "VWAP reversion short"]
                    )

        return None


class MeanReversionBacktester:
    """Backtest the mean reversion scalper"""

    def __init__(
        self,
        initial_capital: float = 10000,
        position_size_pct: float = 0.03,  # 3% per trade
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
        """Run backtest"""
        scalper = MeanReversionScalper(can_short=can_short)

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

            # Check existing position
            if position:
                exit_price, exit_reason = self._check_exit(position, bar, bars_since_trade, max_hold)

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
                # Look for new entry
                if bars_since_trade >= cooldown:
                    opportunities = scalper.analyze(current_data, symbol)

                    if opportunities:
                        best = opportunities[0]

                        # Apply slippage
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

    def _check_exit(
        self, position: Dict, bar: pd.Series, bars_held: int, max_hold: int
    ) -> Tuple[Optional[float], Optional[str]]:
        """Check exit conditions"""
        if position['direction'] == 1:
            if bar['low'] <= position['stop']:
                return position['stop'], 'STOP'
            if bar['high'] >= position['target']:
                return position['target'], 'TARGET'
        else:
            if bar['high'] >= position['stop']:
                return position['stop'], 'STOP'
            if bar['low'] <= position['target']:
                return position['target'], 'TARGET'

        if bars_held >= max_hold:
            return bar['close'], 'TIMEOUT'

        return None, None

    def _calculate_stats(
        self, trades: List[Dict], equity_curve: List[float], symbol: str
    ) -> Dict[str, Any]:
        """Calculate statistics"""
        if not trades:
            return {
                'symbol': symbol,
                'total_trades': 0,
                'win_rate': 0,
                'total_return': 0,
                'sharpe': 0,
                'max_dd': 0
            }

        wins = [t for t in trades if t['pnl'] > 0]
        losses = [t for t in trades if t['pnl'] <= 0]

        total_win = sum(t['pnl'] for t in wins) if wins else 0
        total_loss = abs(sum(t['pnl'] for t in losses)) if losses else 0

        # Max drawdown
        peak = equity_curve[0]
        max_dd = 0
        for val in equity_curve:
            if val > peak:
                peak = val
            dd = (peak - val) / peak
            max_dd = max(max_dd, dd)

        # Sharpe
        returns = np.diff(equity_curve) / np.array(equity_curve[:-1])
        if len(returns) > 0 and np.std(returns) > 0:
            sharpe = (np.mean(returns) * 525600 - 0.05) / (np.std(returns) * np.sqrt(525600))
        else:
            sharpe = 0

        # By signal type
        by_type = {}
        for t in trades:
            st = t['signal_type']
            if st not in by_type:
                by_type[st] = {'trades': 0, 'wins': 0, 'pnl': 0}
            by_type[st]['trades'] += 1
            if t['pnl'] > 0:
                by_type[st]['wins'] += 1
            by_type[st]['pnl'] += t['pnl_pct']

        # By exit reason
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
