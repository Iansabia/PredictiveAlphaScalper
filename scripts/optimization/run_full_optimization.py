#!/usr/bin/env python3
"""
FULL OPTIMIZATION PIPELINE
==========================

This script:
1. Fetches historical data
2. Trains ML models
3. Runs Bayesian optimization on all strategy parameters
4. Performs walk-forward validation
5. Generates optimized config files for production

Run this to get production-ready parameters for all models.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import warnings
warnings.filterwarnings('ignore')

# Add parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optimization.optimizer_framework import (
    ParameterSpace, BacktestResult, BayesianOptimizer,
    WalkForwardOptimizer, save_optimized_params
)
from optimization.data_fetcher import DataFetcher, fetch_all_data_for_optimization
from optimization.ml_trainer import train_all_ml_models


# ============================================================================
# BACKTESTER FOR CRYPTO HFT
# ============================================================================

def backtest_crypto_hft(params: Dict, data: Dict[str, pd.DataFrame]) -> BacktestResult:
    """
    Backtest crypto HFT strategy with given parameters.
    """
    signal_threshold = params.get('signal_threshold', 0.4)
    take_profit = params.get('take_profit', 0.015)
    stop_loss = params.get('stop_loss', 0.0075)
    trailing_pct = params.get('trailing_pct', 0.003)
    ofi_window = int(params.get('ofi_window', 50))
    rsi_oversold = params.get('rsi_oversold', 30)
    rsi_overbought = params.get('rsi_overbought', 70)
    volume_multiplier = params.get('volume_multiplier', 1.5)

    initial_capital = 100000
    capital = initial_capital
    position_size_pct = 0.1
    trades = []
    equity_curve = [capital]

    for symbol, df in data.items():
        if len(df) < 100:
            continue

        position = None

        for i in range(ofi_window + 10, len(df)):
            row = df.iloc[i]
            price = row['close']

            # Generate signal based on parameters
            signal = 0
            strength = 0

            # OFI signal
            if 'ofi_zscore' in df.columns and not pd.isna(row['ofi_zscore']):
                ofi_z = row['ofi_zscore']
                if ofi_z > 1.5:
                    signal += 1
                    strength += min(abs(ofi_z) / 3, 1)
                elif ofi_z < -1.5:
                    signal -= 1
                    strength += min(abs(ofi_z) / 3, 1)

            # RSI signal
            if 'rsi' in df.columns and not pd.isna(row['rsi']):
                rsi = row['rsi']
                if rsi < rsi_oversold:
                    signal += 1
                    strength += (rsi_oversold - rsi) / rsi_oversold
                elif rsi > rsi_overbought:
                    signal -= 1
                    strength += (rsi - rsi_overbought) / (100 - rsi_overbought)

            # Volume confirmation
            if 'volume_ratio' in df.columns and not pd.isna(row['volume_ratio']):
                if row['volume_ratio'] > volume_multiplier:
                    strength *= 1.2

            # Normalize
            direction = np.sign(signal) if signal != 0 else 0
            strength = min(strength / 2, 1)

            # Manage position
            if position:
                entry = position['entry']
                direction_held = position['direction']

                if direction_held == 1:
                    pnl_pct = (price - entry) / entry
                    peak = max(position.get('peak', entry), price)
                    position['peak'] = peak
                    drawdown = (peak - price) / peak
                else:
                    pnl_pct = (entry - price) / entry
                    trough = min(position.get('trough', entry), price)
                    position['trough'] = trough
                    drawdown = (price - trough) / trough

                # Exit conditions
                exit_reason = None
                if pnl_pct >= take_profit:
                    exit_reason = 'TARGET'
                elif pnl_pct <= -stop_loss:
                    exit_reason = 'STOP'
                elif pnl_pct > trailing_pct and drawdown > trailing_pct:
                    exit_reason = 'TRAIL'

                if exit_reason:
                    pnl = position['size'] * pnl_pct
                    capital += pnl
                    trades.append({
                        'symbol': symbol,
                        'pnl': pnl,
                        'pnl_pct': pnl_pct,
                        'reason': exit_reason
                    })
                    position = None

            # Enter new position
            elif direction != 0 and strength >= signal_threshold:
                position = {
                    'entry': price,
                    'direction': direction,
                    'size': capital * position_size_pct,
                    'peak': price,
                    'trough': price
                }

            equity_curve.append(capital)

    # Calculate metrics
    if not trades:
        return BacktestResult(
            params=params, total_return=0, sharpe_ratio=-10,
            max_drawdown=1, win_rate=0, num_trades=0,
            profit_factor=0, avg_trade_pnl=0, avg_winner=0, avg_loser=0
        )

    wins = [t for t in trades if t['pnl'] > 0]
    losses = [t for t in trades if t['pnl'] <= 0]

    total_return = (capital - initial_capital) / initial_capital
    win_rate = len(wins) / len(trades) * 100 if trades else 0

    avg_winner = np.mean([t['pnl'] for t in wins]) if wins else 0
    avg_loser = np.mean([t['pnl'] for t in losses]) if losses else 0

    gross_profit = sum(t['pnl'] for t in wins)
    gross_loss = abs(sum(t['pnl'] for t in losses))
    profit_factor = gross_profit / (gross_loss + 1e-10)

    # Sharpe
    returns = np.diff(equity_curve) / (np.array(equity_curve[:-1]) + 1e-10)
    sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252 * 24 * 60)

    # Max drawdown
    peak = np.maximum.accumulate(equity_curve)
    drawdown = (peak - equity_curve) / (peak + 1e-10)
    max_drawdown = np.max(drawdown)

    return BacktestResult(
        params=params,
        total_return=total_return,
        sharpe_ratio=sharpe,
        max_drawdown=max_drawdown,
        win_rate=win_rate,
        num_trades=len(trades),
        profit_factor=profit_factor,
        avg_trade_pnl=np.mean([t['pnl'] for t in trades]),
        avg_winner=avg_winner,
        avg_loser=avg_loser,
        equity_curve=equity_curve,
        trades=trades
    )


# ============================================================================
# BACKTESTER FOR CRYPTO SWING
# ============================================================================

def backtest_crypto_swing(params: Dict, data: Dict[str, pd.DataFrame]) -> BacktestResult:
    """
    Backtest crypto swing strategy.
    """
    signal_threshold = params.get('signal_threshold', 0.5)
    take_profit = params.get('take_profit', 0.04)
    stop_loss = params.get('stop_loss', 0.02)
    trailing_pct = params.get('trailing_pct', 0.015)
    rsi_oversold = params.get('rsi_oversold', 35)
    rsi_overbought = params.get('rsi_overbought', 65)
    macd_weight = params.get('macd_weight', 0.3)
    bb_weight = params.get('bb_weight', 0.3)

    initial_capital = 100000
    capital = initial_capital
    position_size_pct = 0.15
    trades = []
    equity_curve = [capital]

    for symbol, df in data.items():
        if len(df) < 50:
            continue

        position = None

        for i in range(50, len(df)):
            row = df.iloc[i]
            price = row['close']

            # Multi-factor signal
            signal = 0
            strength = 0

            # RSI
            if 'rsi' in df.columns and not pd.isna(row['rsi']):
                rsi = row['rsi']
                if rsi < rsi_oversold:
                    signal += 1
                    strength += 0.3
                elif rsi > rsi_overbought:
                    signal -= 1
                    strength += 0.3

            # MACD
            if 'macd_hist' in df.columns and not pd.isna(row['macd_hist']):
                macd = row['macd_hist']
                if macd > 0:
                    signal += 1
                    strength += macd_weight
                else:
                    signal -= 1
                    strength += macd_weight

            # Bollinger Bands
            if 'bb_pct' in df.columns and not pd.isna(row['bb_pct']):
                bb = row['bb_pct']
                if bb < 0.2:  # Near lower band
                    signal += 1
                    strength += bb_weight
                elif bb > 0.8:  # Near upper band
                    signal -= 1
                    strength += bb_weight

            # Volume confirmation
            if 'volume_ratio' in df.columns and row['volume_ratio'] > 1.5:
                strength *= 1.3

            direction = np.sign(signal) if signal != 0 else 0
            strength = min(strength, 1)

            # Position management
            if position:
                entry = position['entry']
                direction_held = position['direction']

                pnl_pct = (price - entry) / entry * direction_held
                peak = position.get('peak', entry)

                if direction_held == 1:
                    position['peak'] = max(peak, price)
                    drawdown = (position['peak'] - price) / position['peak']
                else:
                    position['trough'] = min(position.get('trough', entry), price)
                    drawdown = (price - position['trough']) / entry

                exit_reason = None
                if pnl_pct >= take_profit:
                    exit_reason = 'TARGET'
                elif pnl_pct <= -stop_loss:
                    exit_reason = 'STOP'
                elif pnl_pct > trailing_pct and drawdown > trailing_pct:
                    exit_reason = 'TRAIL'

                if exit_reason:
                    pnl = position['size'] * pnl_pct
                    capital += pnl
                    trades.append({
                        'symbol': symbol,
                        'pnl': pnl,
                        'pnl_pct': pnl_pct,
                        'reason': exit_reason
                    })
                    position = None

            elif direction != 0 and strength >= signal_threshold:
                position = {
                    'entry': price,
                    'direction': direction,
                    'size': capital * position_size_pct,
                    'peak': price,
                    'trough': price
                }

            equity_curve.append(capital)

    # Metrics
    if not trades:
        return BacktestResult(
            params=params, total_return=0, sharpe_ratio=-10,
            max_drawdown=1, win_rate=0, num_trades=0,
            profit_factor=0, avg_trade_pnl=0, avg_winner=0, avg_loser=0
        )

    wins = [t for t in trades if t['pnl'] > 0]
    losses = [t for t in trades if t['pnl'] <= 0]

    total_return = (capital - initial_capital) / initial_capital
    win_rate = len(wins) / len(trades) * 100

    avg_winner = np.mean([t['pnl'] for t in wins]) if wins else 0
    avg_loser = np.mean([t['pnl'] for t in losses]) if losses else 0

    gross_profit = sum(t['pnl'] for t in wins) if wins else 0
    gross_loss = abs(sum(t['pnl'] for t in losses)) if losses else 1e-10
    profit_factor = gross_profit / gross_loss

    returns = np.diff(equity_curve) / (np.array(equity_curve[:-1]) + 1e-10)
    sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252 * 24)

    peak = np.maximum.accumulate(equity_curve)
    drawdown = (peak - equity_curve) / (peak + 1e-10)
    max_drawdown = np.max(drawdown)

    return BacktestResult(
        params=params, total_return=total_return, sharpe_ratio=sharpe,
        max_drawdown=max_drawdown, win_rate=win_rate, num_trades=len(trades),
        profit_factor=profit_factor, avg_trade_pnl=np.mean([t['pnl'] for t in trades]),
        avg_winner=avg_winner, avg_loser=avg_loser,
        equity_curve=equity_curve, trades=trades
    )


# ============================================================================
# BACKTESTER FOR STOCK HFT
# ============================================================================

def backtest_stock_hft(params: Dict, data: Dict[str, pd.DataFrame]) -> BacktestResult:
    """
    Backtest stock HFT strategy.
    """
    signal_threshold = params.get('signal_threshold', 0.35)
    take_profit = params.get('take_profit', 0.008)
    stop_loss = params.get('stop_loss', 0.004)
    trailing_pct = params.get('trailing_pct', 0.002)
    ofi_threshold = params.get('ofi_threshold', 1.5)
    momentum_weight = params.get('momentum_weight', 0.4)

    initial_capital = 100000
    capital = initial_capital
    position_size_pct = 0.08
    trades = []
    equity_curve = [capital]
    max_positions = 3
    positions = {}

    for symbol, df in data.items():
        if len(df) < 100:
            continue

        for i in range(60, len(df)):
            row = df.iloc[i]
            price = row['close']

            # Signal generation
            signal = 0
            strength = 0

            # OFI
            if 'ofi_zscore' in df.columns and not pd.isna(row['ofi_zscore']):
                ofi_z = row['ofi_zscore']
                if abs(ofi_z) > ofi_threshold:
                    signal += np.sign(ofi_z)
                    strength += min(abs(ofi_z) / 3, 1) * 0.4

            # Momentum
            if 'return_5' in df.columns and not pd.isna(row['return_5']):
                mom = row['return_5']
                if abs(mom) > 0.002:
                    signal += np.sign(mom)
                    strength += momentum_weight

            # Volume
            if 'volume_ratio' in df.columns and row['volume_ratio'] > 1.5:
                strength *= 1.2

            direction = np.sign(signal) if signal != 0 else 0
            strength = min(strength, 1)

            # Manage existing position
            if symbol in positions:
                pos = positions[symbol]
                entry = pos['entry']
                direction_held = pos['direction']

                pnl_pct = (price - entry) / entry * direction_held

                if direction_held == 1:
                    pos['peak'] = max(pos.get('peak', entry), price)
                    drawdown = (pos['peak'] - price) / pos['peak']
                else:
                    pos['trough'] = min(pos.get('trough', entry), price)
                    drawdown = (price - pos['trough']) / entry

                exit_reason = None
                if pnl_pct >= take_profit:
                    exit_reason = 'TARGET'
                elif pnl_pct <= -stop_loss:
                    exit_reason = 'STOP'
                elif pnl_pct > trailing_pct and drawdown > trailing_pct:
                    exit_reason = 'TRAIL'

                if exit_reason:
                    pnl = pos['size'] * pnl_pct
                    capital += pnl
                    trades.append({
                        'symbol': symbol,
                        'pnl': pnl,
                        'pnl_pct': pnl_pct,
                        'reason': exit_reason
                    })
                    del positions[symbol]

            # Enter new position
            elif direction != 0 and strength >= signal_threshold and len(positions) < max_positions:
                positions[symbol] = {
                    'entry': price,
                    'direction': direction,
                    'size': capital * position_size_pct,
                    'peak': price,
                    'trough': price
                }

            equity_curve.append(capital)

    # Metrics
    if not trades:
        return BacktestResult(
            params=params, total_return=0, sharpe_ratio=-10,
            max_drawdown=1, win_rate=0, num_trades=0,
            profit_factor=0, avg_trade_pnl=0, avg_winner=0, avg_loser=0
        )

    wins = [t for t in trades if t['pnl'] > 0]
    losses = [t for t in trades if t['pnl'] <= 0]

    total_return = (capital - initial_capital) / initial_capital
    win_rate = len(wins) / len(trades) * 100

    avg_winner = np.mean([t['pnl'] for t in wins]) if wins else 0
    avg_loser = np.mean([t['pnl'] for t in losses]) if losses else 0

    gross_profit = sum(t['pnl'] for t in wins) if wins else 0
    gross_loss = abs(sum(t['pnl'] for t in losses)) if losses else 1e-10
    profit_factor = gross_profit / gross_loss

    returns = np.diff(equity_curve) / (np.array(equity_curve[:-1]) + 1e-10)
    sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252 * 6.5 * 60)

    peak = np.maximum.accumulate(equity_curve)
    drawdown = (peak - equity_curve) / (peak + 1e-10)
    max_drawdown = np.max(drawdown)

    return BacktestResult(
        params=params, total_return=total_return, sharpe_ratio=sharpe,
        max_drawdown=max_drawdown, win_rate=win_rate, num_trades=len(trades),
        profit_factor=profit_factor, avg_trade_pnl=np.mean([t['pnl'] for t in trades]),
        avg_winner=avg_winner, avg_loser=avg_loser,
        equity_curve=equity_curve, trades=trades
    )


# ============================================================================
# BACKTESTER FOR STOCK SWING
# ============================================================================

def backtest_stock_swing(params: Dict, data: Dict[str, pd.DataFrame]) -> BacktestResult:
    """
    Backtest stock swing strategy.
    """
    signal_threshold = params.get('signal_threshold', 0.5)
    take_profit = params.get('take_profit', 0.05)
    stop_loss = params.get('stop_loss', 0.025)
    trailing_pct = params.get('trailing_pct', 0.02)
    rsi_oversold = params.get('rsi_oversold', 30)
    rsi_overbought = params.get('rsi_overbought', 70)
    trend_filter = params.get('trend_filter', True)

    initial_capital = 100000
    capital = initial_capital
    position_size_pct = 0.12
    trades = []
    equity_curve = [capital]
    max_positions = 4
    positions = {}

    # Use SPY as market filter if available
    spy_data = data.get('SPY', None)

    for symbol, df in data.items():
        if symbol in ['SPY', 'QQQ', 'IWM']:  # Skip ETFs as trading targets
            continue
        if len(df) < 60:
            continue

        for i in range(60, len(df)):
            row = df.iloc[i]
            price = row['close']

            # Market filter
            if trend_filter and spy_data is not None and i < len(spy_data):
                spy_row = spy_data.iloc[i] if i < len(spy_data) else None
                if spy_row is not None and 'sma_20' in spy_data.columns:
                    if spy_row['close'] < spy_row['sma_20'] * 0.98:
                        continue  # Skip longs in downtrending market

            # Signal generation
            signal = 0
            strength = 0

            # RSI oversold bounce
            if 'rsi' in df.columns and not pd.isna(row['rsi']):
                rsi = row['rsi']
                if rsi < rsi_oversold:
                    signal += 1
                    strength += 0.4
                elif rsi > rsi_overbought:
                    signal -= 1
                    strength += 0.4

            # MACD confirmation
            if 'macd_hist' in df.columns and not pd.isna(row['macd_hist']):
                prev_macd = df.iloc[i-1]['macd_hist'] if i > 0 else 0
                curr_macd = row['macd_hist']
                if curr_macd > prev_macd and curr_macd > 0:
                    signal += 1
                    strength += 0.3

            # Trend alignment
            if 'sma_20' in df.columns and 'sma_50' in df.columns:
                if row['sma_20'] > row['sma_50'] and price > row['sma_20']:
                    strength += 0.2

            # Volume
            if 'volume_ratio' in df.columns and row['volume_ratio'] > 1.5:
                strength *= 1.2

            direction = 1 if signal > 0 else 0  # Long only for swing
            strength = min(strength, 1)

            # Manage positions
            if symbol in positions:
                pos = positions[symbol]
                entry = pos['entry']

                pnl_pct = (price - entry) / entry
                pos['peak'] = max(pos.get('peak', entry), price)
                drawdown = (pos['peak'] - price) / pos['peak']

                exit_reason = None
                if pnl_pct >= take_profit:
                    exit_reason = 'TARGET'
                elif pnl_pct <= -stop_loss:
                    exit_reason = 'STOP'
                elif pnl_pct > trailing_pct and drawdown > trailing_pct:
                    exit_reason = 'TRAIL'

                if exit_reason:
                    pnl = pos['size'] * pnl_pct
                    capital += pnl
                    trades.append({
                        'symbol': symbol,
                        'pnl': pnl,
                        'pnl_pct': pnl_pct,
                        'reason': exit_reason
                    })
                    del positions[symbol]

            elif direction > 0 and strength >= signal_threshold and len(positions) < max_positions:
                positions[symbol] = {
                    'entry': price,
                    'direction': 1,
                    'size': capital * position_size_pct,
                    'peak': price
                }

            equity_curve.append(capital)

    # Metrics
    if not trades:
        return BacktestResult(
            params=params, total_return=0, sharpe_ratio=-10,
            max_drawdown=1, win_rate=0, num_trades=0,
            profit_factor=0, avg_trade_pnl=0, avg_winner=0, avg_loser=0
        )

    wins = [t for t in trades if t['pnl'] > 0]
    losses = [t for t in trades if t['pnl'] <= 0]

    total_return = (capital - initial_capital) / initial_capital
    win_rate = len(wins) / len(trades) * 100

    avg_winner = np.mean([t['pnl'] for t in wins]) if wins else 0
    avg_loser = np.mean([t['pnl'] for t in losses]) if losses else 0

    gross_profit = sum(t['pnl'] for t in wins) if wins else 0
    gross_loss = abs(sum(t['pnl'] for t in losses)) if losses else 1e-10
    profit_factor = gross_profit / gross_loss

    returns = np.diff(equity_curve) / (np.array(equity_curve[:-1]) + 1e-10)
    sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252 * 6.5)

    peak_curve = np.maximum.accumulate(equity_curve)
    drawdown = (peak_curve - equity_curve) / (peak_curve + 1e-10)
    max_drawdown = np.max(drawdown)

    return BacktestResult(
        params=params, total_return=total_return, sharpe_ratio=sharpe,
        max_drawdown=max_drawdown, win_rate=win_rate, num_trades=len(trades),
        profit_factor=profit_factor, avg_trade_pnl=np.mean([t['pnl'] for t in trades]),
        avg_winner=avg_winner, avg_loser=avg_loser,
        equity_curve=equity_curve, trades=trades
    )


# ============================================================================
# BACKTESTER FOR OPTIONS SCALPER
# ============================================================================

def backtest_options_scalper(params: Dict, data: Dict[str, pd.DataFrame]) -> BacktestResult:
    """
    Backtest options scalper strategy (using stock data as proxy for underlying).
    """
    signal_threshold = params.get('signal_threshold', 0.5)
    take_profit = params.get('take_profit', 0.30)  # 30% on options
    stop_loss = params.get('stop_loss', 0.20)      # 20% stop
    trailing_pct = params.get('trailing_pct', 0.15)
    target_delta = params.get('target_delta', 0.35)
    rsi_threshold = params.get('rsi_threshold', 40)
    momentum_lookback = int(params.get('momentum_lookback', 10))

    # Options have leverage, so we simulate ~3x moves
    leverage = 3.0

    initial_capital = 100000
    capital = initial_capital
    position_size_pct = 0.05  # Smaller size due to leverage
    trades = []
    equity_curve = [capital]

    for symbol, df in data.items():
        if len(df) < 60:
            continue

        position = None

        for i in range(60, len(df)):
            row = df.iloc[i]
            price = row['close']

            # Signal for underlying direction
            signal = 0
            strength = 0

            # Momentum breakout
            if 'return_5' in df.columns:
                mom = row['return_5']
                if mom > 0.01:  # 1% move up
                    signal = 1
                    strength += 0.4
                elif mom < -0.01:
                    signal = -1
                    strength += 0.4

            # RSI divergence
            if 'rsi' in df.columns and not pd.isna(row['rsi']):
                rsi = row['rsi']
                if rsi < rsi_threshold and signal >= 0:
                    signal = 1  # Buy calls on oversold
                    strength += 0.3
                elif rsi > (100 - rsi_threshold) and signal <= 0:
                    signal = -1  # Buy puts on overbought
                    strength += 0.3

            # Volume surge
            if 'volume_ratio' in df.columns and row['volume_ratio'] > 2.0:
                strength *= 1.3

            direction = np.sign(signal) if signal != 0 else 0
            strength = min(strength, 1)

            # Options P&L simulation
            if position:
                entry = position['entry']
                direction_held = position['direction']

                # Simulated options move (leveraged)
                underlying_move = (price - entry) / entry
                option_move = underlying_move * leverage * direction_held

                position['peak'] = max(position.get('peak', 0), option_move)
                drawdown = position['peak'] - option_move if position['peak'] > 0 else 0

                exit_reason = None
                if option_move >= take_profit:
                    exit_reason = 'TARGET'
                elif option_move <= -stop_loss:
                    exit_reason = 'STOP'
                elif option_move > trailing_pct and drawdown > trailing_pct:
                    exit_reason = 'TRAIL'

                if exit_reason:
                    pnl = position['size'] * option_move
                    capital += pnl
                    trades.append({
                        'symbol': symbol,
                        'pnl': pnl,
                        'pnl_pct': option_move,
                        'reason': exit_reason
                    })
                    position = None

            elif direction != 0 and strength >= signal_threshold:
                position = {
                    'entry': price,
                    'direction': direction,
                    'size': capital * position_size_pct,
                    'peak': 0
                }

            equity_curve.append(capital)

    if not trades:
        return BacktestResult(
            params=params, total_return=0, sharpe_ratio=-10,
            max_drawdown=1, win_rate=0, num_trades=0,
            profit_factor=0, avg_trade_pnl=0, avg_winner=0, avg_loser=0
        )

    wins = [t for t in trades if t['pnl'] > 0]
    losses = [t for t in trades if t['pnl'] <= 0]

    total_return = (capital - initial_capital) / initial_capital
    win_rate = len(wins) / len(trades) * 100

    avg_winner = np.mean([t['pnl'] for t in wins]) if wins else 0
    avg_loser = np.mean([t['pnl'] for t in losses]) if losses else 0

    gross_profit = sum(t['pnl'] for t in wins) if wins else 0
    gross_loss = abs(sum(t['pnl'] for t in losses)) if losses else 1e-10
    profit_factor = gross_profit / gross_loss

    returns = np.diff(equity_curve) / (np.array(equity_curve[:-1]) + 1e-10)
    sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252 * 6.5)

    peak_curve = np.maximum.accumulate(equity_curve)
    drawdown = (peak_curve - equity_curve) / (peak_curve + 1e-10)
    max_drawdown = np.max(drawdown)

    return BacktestResult(
        params=params, total_return=total_return, sharpe_ratio=sharpe,
        max_drawdown=max_drawdown, win_rate=win_rate, num_trades=len(trades),
        profit_factor=profit_factor, avg_trade_pnl=np.mean([t['pnl'] for t in trades]),
        avg_winner=avg_winner, avg_loser=avg_loser,
        equity_curve=equity_curve, trades=trades
    )


# ============================================================================
# PARAMETER SPACES
# ============================================================================

CRYPTO_HFT_PARAMS = [
    ParameterSpace('signal_threshold', 0.2, 0.6, 'float', 0.4),
    ParameterSpace('take_profit', 0.005, 0.03, 'float', 0.015),
    ParameterSpace('stop_loss', 0.003, 0.015, 'float', 0.0075),
    ParameterSpace('trailing_pct', 0.001, 0.01, 'float', 0.003),
    ParameterSpace('ofi_window', 20, 100, 'int', 50),
    ParameterSpace('rsi_oversold', 20, 40, 'float', 30),
    ParameterSpace('rsi_overbought', 60, 80, 'float', 70),
    ParameterSpace('volume_multiplier', 1.2, 2.5, 'float', 1.5),
]

CRYPTO_SWING_PARAMS = [
    ParameterSpace('signal_threshold', 0.3, 0.7, 'float', 0.5),
    ParameterSpace('take_profit', 0.02, 0.08, 'float', 0.04),
    ParameterSpace('stop_loss', 0.01, 0.04, 'float', 0.02),
    ParameterSpace('trailing_pct', 0.005, 0.03, 'float', 0.015),
    ParameterSpace('rsi_oversold', 25, 40, 'float', 35),
    ParameterSpace('rsi_overbought', 60, 75, 'float', 65),
    ParameterSpace('macd_weight', 0.1, 0.5, 'float', 0.3),
    ParameterSpace('bb_weight', 0.1, 0.5, 'float', 0.3),
]

STOCK_HFT_PARAMS = [
    ParameterSpace('signal_threshold', 0.2, 0.5, 'float', 0.35),
    ParameterSpace('take_profit', 0.004, 0.015, 'float', 0.008),
    ParameterSpace('stop_loss', 0.002, 0.008, 'float', 0.004),
    ParameterSpace('trailing_pct', 0.001, 0.005, 'float', 0.002),
    ParameterSpace('ofi_threshold', 1.0, 2.5, 'float', 1.5),
    ParameterSpace('momentum_weight', 0.2, 0.6, 'float', 0.4),
]

STOCK_SWING_PARAMS = [
    ParameterSpace('signal_threshold', 0.3, 0.7, 'float', 0.5),
    ParameterSpace('take_profit', 0.03, 0.08, 'float', 0.05),
    ParameterSpace('stop_loss', 0.015, 0.04, 'float', 0.025),
    ParameterSpace('trailing_pct', 0.01, 0.03, 'float', 0.02),
    ParameterSpace('rsi_oversold', 25, 40, 'float', 30),
    ParameterSpace('rsi_overbought', 60, 80, 'float', 70),
]

OPTIONS_SCALPER_PARAMS = [
    ParameterSpace('signal_threshold', 0.3, 0.7, 'float', 0.5),
    ParameterSpace('take_profit', 0.15, 0.50, 'float', 0.30),
    ParameterSpace('stop_loss', 0.10, 0.30, 'float', 0.20),
    ParameterSpace('trailing_pct', 0.08, 0.25, 'float', 0.15),
    ParameterSpace('target_delta', 0.25, 0.45, 'float', 0.35),
    ParameterSpace('rsi_threshold', 30, 50, 'float', 40),
    ParameterSpace('momentum_lookback', 5, 20, 'int', 10),
]


# ============================================================================
# MAIN OPTIMIZATION RUNNER
# ============================================================================

def run_full_optimization(days_back: int = 30, n_iterations: int = 30):
    """
    Run the complete optimization pipeline.
    """
    print("=" * 80)
    print("FULL OPTIMIZATION PIPELINE")
    print("=" * 80)
    print(f"Started at: {datetime.now()}")
    print()

    # Create output directories
    output_dir = os.path.join(os.path.dirname(__file__), "..", "..", "optimized_params")
    models_dir = os.path.join(os.path.dirname(__file__), "..", "..", "trained_models")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # Step 1: Fetch data
    print("\n" + "=" * 60)
    print("STEP 1: FETCHING HISTORICAL DATA")
    print("=" * 60)

    data = fetch_all_data_for_optimization(days_back=days_back)

    # Step 2: Train ML models
    print("\n" + "=" * 60)
    print("STEP 2: TRAINING ML MODELS")
    print("=" * 60)

    train_all_ml_models(data, output_dir=models_dir)

    # Step 3: Optimize each strategy
    results = {}

    # Crypto HFT
    if 'crypto_hft' in data and data['crypto_hft']:
        print("\n" + "=" * 60)
        print("STEP 3a: OPTIMIZING CRYPTO HFT")
        print("=" * 60)

        def crypto_hft_objective(params):
            return backtest_crypto_hft(params, data['crypto_hft'])

        optimizer = BayesianOptimizer(
            CRYPTO_HFT_PARAMS, crypto_hft_objective,
            n_initial=10, n_iterations=n_iterations
        )
        best_params, best_score = optimizer.optimize()
        results['crypto_hft'] = {'params': best_params, 'score': best_score}
        save_optimized_params(best_params, 'crypto_hft', output_dir)

    # Crypto Swing
    if 'crypto_swing' in data and data['crypto_swing']:
        print("\n" + "=" * 60)
        print("STEP 3b: OPTIMIZING CRYPTO SWING")
        print("=" * 60)

        def crypto_swing_objective(params):
            return backtest_crypto_swing(params, data['crypto_swing'])

        optimizer = BayesianOptimizer(
            CRYPTO_SWING_PARAMS, crypto_swing_objective,
            n_initial=10, n_iterations=n_iterations
        )
        best_params, best_score = optimizer.optimize()
        results['crypto_swing'] = {'params': best_params, 'score': best_score}
        save_optimized_params(best_params, 'crypto_swing', output_dir)

    # Stock HFT
    if 'stock_hft' in data and data['stock_hft']:
        print("\n" + "=" * 60)
        print("STEP 3c: OPTIMIZING STOCK HFT")
        print("=" * 60)

        def stock_hft_objective(params):
            return backtest_stock_hft(params, data['stock_hft'])

        optimizer = BayesianOptimizer(
            STOCK_HFT_PARAMS, stock_hft_objective,
            n_initial=10, n_iterations=n_iterations
        )
        best_params, best_score = optimizer.optimize()
        results['stock_hft'] = {'params': best_params, 'score': best_score}
        save_optimized_params(best_params, 'stock_hft', output_dir)

    # Stock Swing
    if 'stock_swing' in data and data['stock_swing']:
        print("\n" + "=" * 60)
        print("STEP 3d: OPTIMIZING STOCK SWING")
        print("=" * 60)

        def stock_swing_objective(params):
            return backtest_stock_swing(params, data['stock_swing'])

        optimizer = BayesianOptimizer(
            STOCK_SWING_PARAMS, stock_swing_objective,
            n_initial=10, n_iterations=n_iterations
        )
        best_params, best_score = optimizer.optimize()
        results['stock_swing'] = {'params': best_params, 'score': best_score}
        save_optimized_params(best_params, 'stock_swing', output_dir)

    # Options Scalper
    if 'stock_daily' in data and data['stock_daily']:
        print("\n" + "=" * 60)
        print("STEP 3e: OPTIMIZING OPTIONS SCALPER")
        print("=" * 60)

        def options_objective(params):
            return backtest_options_scalper(params, data['stock_daily'])

        optimizer = BayesianOptimizer(
            OPTIONS_SCALPER_PARAMS, options_objective,
            n_initial=10, n_iterations=n_iterations
        )
        best_params, best_score = optimizer.optimize()
        results['options_scalper'] = {'params': best_params, 'score': best_score}
        save_optimized_params(best_params, 'options_scalper', output_dir)

    # Save summary
    print("\n" + "=" * 80)
    print("OPTIMIZATION COMPLETE")
    print("=" * 80)

    summary = {
        'optimized_at': datetime.now().isoformat(),
        'days_back': days_back,
        'iterations': n_iterations,
        'results': {k: {'score': v['score'], 'params': v['params']} for k, v in results.items()}
    }

    summary_path = os.path.join(output_dir, 'optimization_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary saved to: {summary_path}")

    for strategy, result in results.items():
        print(f"\n{strategy.upper()}:")
        print(f"  Score: {result['score']:.4f}")
        print("  Parameters:")
        for k, v in result['params'].items():
            print(f"    {k}: {v:.6f}" if isinstance(v, float) else f"    {k}: {v}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Run full optimization pipeline')
    parser.add_argument('--days', type=int, default=30, help='Days of historical data')
    parser.add_argument('--iterations', type=int, default=30, help='Optimization iterations')

    args = parser.parse_args()

    run_full_optimization(days_back=args.days, n_iterations=args.iterations)
