from dataclasses import dataclass
import pandas as pd
import numpy as np
from src.indicators import IndicatorEngine
from src.strategy.signals import SignalGenerator, SignalType
from src.strategy.risk import RiskManager

@dataclass
class BacktestResult:
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    total_trades: int
    avg_trade_pnl: float
    avg_bars_held: float
    equity_curve: pd.Series
    trades: list

class Backtester:
    """Event-driven backtester."""
    
    def __init__(
        self, 
        data: pd.DataFrame,
        config: dict,
        initial_capital: float = 100000,
        commission: float = 0.0
    ):
        self.data = data
        self.config = config
        self.initial_capital = initial_capital
        self.commission = commission
        
        self.indicators = IndicatorEngine(config)
        self.signals = SignalGenerator(config)
        self.risk = RiskManager(
            risk_per_trade=config['risk']['risk_per_trade'],
            max_daily_loss=config['risk']['max_daily_loss']
        )
    
    def run(self) -> BacktestResult:
        """Run backtest."""
        # Calculate indicators
        df = self.indicators.calculate(self.data)
        
        # Initialize tracking
        equity = self.initial_capital
        equity_curve = []
        trades = []
        
        position = None
        entry_price = 0
        entry_idx = 0
        position_side = None
        candles_held = 0
        
        warmup = self.config['trading']['warmup_bars']
        
        for i in range(warmup, len(df)):
            row = df.iloc[i]
            prev_row = df.iloc[i-1]
            
            equity_curve.append(equity)
            
            # Check exits first
            if position is not None:
                candles_held += 1
                
                # Stop loss check
                stop_hit = False
                if position_side == SignalType.LONG and row['low'] <= position['stop_loss']:
                    exit_price = position['stop_loss']
                    stop_hit = True
                elif position_side == SignalType.SHORT and row['high'] >= position['stop_loss']:
                    exit_price = position['stop_loss']
                    stop_hit = True
                
                if stop_hit:
                    pnl = self._calc_pnl(position_side, entry_price, exit_price, position['qty'])
                    equity += pnl - self.commission
                    trades.append({
                        'entry_idx': entry_idx, 'exit_idx': i,
                        'side': position_side, 'entry': entry_price,
                        'exit': exit_price, 'pnl': pnl, 'reason': 'stop_loss',
                        'bars_held': candles_held
                    })
                    position = None
                    continue
                
                # Check other exits
                exit_signal = self.signals.check_exit(
                    row, position_side, entry_price, candles_held
                )
                if exit_signal:
                    pnl = self._calc_pnl(position_side, entry_price, exit_signal.price, position['qty'])
                    equity += pnl - self.commission
                    trades.append({
                        'entry_idx': entry_idx, 'exit_idx': i,
                        'side': position_side, 'entry': entry_price,
                        'exit': exit_signal.price, 'pnl': pnl, 
                        'reason': exit_signal.reason, 'bars_held': candles_held
                    })
                    position = None
            
            # Check entries (only if no position)
            if position is None:
                # Long entry
                signal = self.signals.check_long_entry(row, prev_row)
                if signal:
                    qty = self.risk.calculate_position_size(
                        equity, signal.price, signal.stop_loss
                    )
                    if qty > 0:
                        position = {'qty': qty, 'stop_loss': signal.stop_loss}
                        entry_price = signal.price
                        entry_idx = i
                        position_side = SignalType.LONG
                        candles_held = 0
                        equity -= self.commission
                        continue
                
                # Short entry
                signal = self.signals.check_short_entry(row, prev_row)
                if signal:
                    qty = self.risk.calculate_position_size(
                        equity, signal.price, signal.stop_loss
                    )
                    if qty > 0:
                        position = {'qty': qty, 'stop_loss': signal.stop_loss}
                        entry_price = signal.price
                        entry_idx = i
                        position_side = SignalType.SHORT
                        candles_held = 0
                        equity -= self.commission
        
        # Close any open position at end
        if position is not None:
            exit_price = df.iloc[-1]['close']
            pnl = self._calc_pnl(position_side, entry_price, exit_price, position['qty'])
            equity += pnl
            trades.append({
                'entry_idx': entry_idx, 'exit_idx': len(df)-1,
                'side': position_side, 'entry': entry_price,
                'exit': exit_price, 'pnl': pnl, 'reason': 'end_of_data',
                'bars_held': candles_held
            })
        
        equity_curve.append(equity)
        
        return self._calc_metrics(equity_curve, trades)
    
    def _calc_pnl(self, side, entry, exit, qty):
        if side == SignalType.LONG:
            return (exit - entry) * qty
        else:
            return (entry - exit) * qty
    
    def _calc_metrics(self, equity_curve, trades) -> BacktestResult:
        equity = pd.Series(equity_curve)
        returns = equity.pct_change().dropna()
        
        total_return = (equity.iloc[-1] - self.initial_capital) / self.initial_capital
        
        # Sharpe (annualized, assuming 1-min bars, 390 bars/day, 252 days)
        if returns.std() > 0:
            sharpe = returns.mean() / returns.std() * np.sqrt(390 * 252)
        else:
            sharpe = 0
        
        # Max drawdown
        peak = equity.expanding().max()
        drawdown = (equity - peak) / peak
        max_dd = drawdown.min()
        
        # Trade stats
        if trades:
            pnls = [t['pnl'] for t in trades]
            winners = [p for p in pnls if p > 0]
            losers = [p for p in pnls if p <= 0]
            
            win_rate = len(winners) / len(trades) if trades else 0
            profit_factor = sum(winners) / abs(sum(losers)) if sum(losers) != 0 else float('inf')
            avg_pnl = np.mean(pnls)
            avg_bars = np.mean([t['bars_held'] for t in trades])
        else:
            win_rate = profit_factor = avg_pnl = avg_bars = 0
        
        return BacktestResult(
            total_return=total_return,
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            win_rate=win_rate,
            profit_factor=profit_factor,
            total_trades=len(trades),
            avg_trade_pnl=avg_pnl,
            avg_bars_held=avg_bars,
            equity_curve=equity,
            trades=trades
        )