"""
Performance Report Generator
============================

Generates comprehensive performance reports for options backtests.

Features:
- Summary statistics (Sharpe, drawdown, win rate, etc.)
- P&L attribution (delta, gamma, theta, vega)
- Trade analysis (by time, by IV regime, by DTE)
- Visualization (equity curve, drawdown, P&L distribution)
- Export to HTML/PDF

Usage:
    from src.backtest.performance_report import PerformanceReporter

    reporter = PerformanceReporter(result)
    reporter.print_summary()
    reporter.export_html('backtest_report.html')
"""

import numpy as np
import pandas as pd
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path
from loguru import logger

from .options_backtester import OptionsBacktestResult
from .position_tracker import ClosedTrade


@dataclass
class TradeAnalysis:
    """Analysis of trades by various dimensions."""

    # By time
    trades_by_day_of_week: Dict[str, dict] = field(default_factory=dict)
    trades_by_hour: Dict[int, dict] = field(default_factory=dict)

    # By IV regime
    trades_high_iv: dict = field(default_factory=dict)
    trades_low_iv: dict = field(default_factory=dict)

    # By DTE
    trades_by_dte_bucket: Dict[str, dict] = field(default_factory=dict)

    # By option type
    trades_by_type: Dict[str, dict] = field(default_factory=dict)

    # Sequential analysis
    trades_after_winner: dict = field(default_factory=dict)
    trades_after_loser: dict = field(default_factory=dict)


class PerformanceReporter:
    """
    Generates performance reports for backtest results.

    Provides both console output and export capabilities.
    """

    def __init__(self, result: OptionsBacktestResult):
        """
        Initialize reporter with backtest result.

        Args:
            result: OptionsBacktestResult from backtester
        """
        self.result = result
        self._trade_analysis: Optional[TradeAnalysis] = None

    def print_summary(self):
        """Print summary statistics to console."""
        r = self.result

        print("\n" + "=" * 60)
        print("OPTIONS BACKTEST REPORT")
        print("=" * 60)

        # Metadata
        print(f"\nStrategy: {r.strategy_name}")
        print(f"Underlying: {r.underlying}")
        print(f"Period: {r.start_date} to {r.end_date}")
        print(f"Backtest Duration: {r.backtest_duration_seconds:.1f}s")

        # Performance Summary
        print("\n--- PERFORMANCE SUMMARY ---")
        print(f"Initial Capital:     ${r.initial_capital:,.0f}")
        print(f"Final Capital:       ${r.final_capital:,.0f}")
        print(f"Total Return:        {r.total_return:+.2%}")
        print(f"Annualized Return:   {r.annualized_return:+.2%}")
        print(f"Sharpe Ratio:        {r.sharpe_ratio:.2f}")
        print(f"Sortino Ratio:       {r.sortino_ratio:.2f}")
        print(f"Max Drawdown:        {r.max_drawdown:.2%}")
        print(f"Max DD Duration:     {r.max_drawdown_duration_days:.1f} days")

        # Trade Statistics
        print("\n--- TRADE STATISTICS ---")
        print(f"Total Trades:        {r.total_trades}")
        print(f"Winning Trades:      {r.winning_trades}")
        print(f"Losing Trades:       {r.losing_trades}")
        print(f"Win Rate:            {r.win_rate:.1%}")
        print(f"Profit Factor:       {r.profit_factor:.2f}")
        print(f"Avg Trade P&L:       ${r.avg_trade_pnl:+,.2f}")
        print(f"Avg Winner:          ${r.avg_winner:+,.2f}")
        print(f"Avg Loser:           ${r.avg_loser:+,.2f}")
        print(f"Avg Hold Time:       {r.avg_hold_time_hours:.1f}h")
        print(f"Max Consecutive W:   {r.max_consecutive_wins}")
        print(f"Max Consecutive L:   {r.max_consecutive_losses}")

        # Options-Specific Metrics
        print("\n--- OPTIONS METRICS ---")
        print(f"Avg Entry IV:        {r.avg_iv_entry:.1%}")
        print(f"Avg Exit IV:         {r.avg_iv_exit:.1%}")
        print(f"IV Edge Captured:    {r.iv_edge_captured:+.1%}")
        print(f"Theta P&L:           ${r.theta_captured:+,.2f}")
        print(f"Delta P&L:           ${r.delta_pnl:+,.2f}")
        print(f"Gamma P&L:           ${r.gamma_pnl:+,.2f}")
        print(f"Vega P&L:            ${r.vega_pnl:+,.2f}")

        # Greeks Risk
        print("\n--- GREEKS RISK ---")
        print(f"Avg Portfolio Delta: {r.avg_portfolio_delta:+.2f}")
        print(f"Max Portfolio Delta: {r.max_portfolio_delta:+.2f}")
        print(f"Avg Portfolio Vega:  {r.avg_portfolio_vega:+.2f}")
        print(f"Max Portfolio Vega:  {r.max_portfolio_vega:+.2f}")

        # Fees
        print("\n--- FEES ---")
        print(f"Total Fees:          ${r.total_fees:,.2f}")
        if r.total_return != 0:
            print(f"Fees % of P&L:       {r.fees_pct_of_pnl:.1%}")

        print("\n" + "=" * 60 + "\n")

    def analyze_trades(self) -> TradeAnalysis:
        """Analyze trades by various dimensions."""
        if self._trade_analysis:
            return self._trade_analysis

        analysis = TradeAnalysis()
        trades = self.result.trades

        if not trades:
            return analysis

        # By day of week
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        for day in days:
            day_trades = [t for t in trades if days[t.entry_time.weekday()] == day]
            analysis.trades_by_day_of_week[day] = self._calc_trade_stats(day_trades)

        # By hour
        for hour in range(24):
            hour_trades = [t for t in trades if t.entry_time.hour == hour]
            if hour_trades:
                analysis.trades_by_hour[hour] = self._calc_trade_stats(hour_trades)

        # By IV regime (using entry IV)
        median_iv = np.median([t.entry_iv for t in trades if t.entry_iv > 0])
        high_iv_trades = [t for t in trades if t.entry_iv >= median_iv]
        low_iv_trades = [t for t in trades if t.entry_iv < median_iv]
        analysis.trades_high_iv = self._calc_trade_stats(high_iv_trades)
        analysis.trades_low_iv = self._calc_trade_stats(low_iv_trades)

        # By DTE bucket
        dte_buckets = [(0, 3), (3, 7), (7, 14), (14, 30), (30, 90)]
        for low, high in dte_buckets:
            bucket_name = f"{low}-{high}d"
            bucket_trades = [t for t in trades if low <= t.entry_dte < high]
            if bucket_trades:
                analysis.trades_by_dte_bucket[bucket_name] = self._calc_trade_stats(bucket_trades)

        # Sequential analysis
        for i, trade in enumerate(trades[1:], 1):
            prev_trade = trades[i - 1]
            if prev_trade.net_pnl > 0:
                if 'count' not in analysis.trades_after_winner:
                    analysis.trades_after_winner = {'count': 0, 'pnl': 0, 'wins': 0}
                analysis.trades_after_winner['count'] += 1
                analysis.trades_after_winner['pnl'] += trade.net_pnl
                if trade.net_pnl > 0:
                    analysis.trades_after_winner['wins'] += 1
            else:
                if 'count' not in analysis.trades_after_loser:
                    analysis.trades_after_loser = {'count': 0, 'pnl': 0, 'wins': 0}
                analysis.trades_after_loser['count'] += 1
                analysis.trades_after_loser['pnl'] += trade.net_pnl
                if trade.net_pnl > 0:
                    analysis.trades_after_loser['wins'] += 1

        self._trade_analysis = analysis
        return analysis

    def _calc_trade_stats(self, trades: List[ClosedTrade]) -> dict:
        """Calculate statistics for a list of trades."""
        if not trades:
            return {'count': 0}

        pnls = [t.net_pnl for t in trades]
        wins = sum(1 for p in pnls if p > 0)

        return {
            'count': len(trades),
            'total_pnl': sum(pnls),
            'avg_pnl': np.mean(pnls),
            'win_rate': wins / len(trades) if trades else 0,
            'avg_hold_hours': np.mean([t.hold_time_seconds / 3600 for t in trades])
        }

    def print_trade_analysis(self):
        """Print trade analysis to console."""
        analysis = self.analyze_trades()

        print("\n--- TRADE ANALYSIS ---\n")

        # By Day of Week
        print("By Day of Week:")
        print(f"{'Day':<6} {'Count':>6} {'Win%':>8} {'Avg P&L':>12}")
        print("-" * 35)
        for day, stats in analysis.trades_by_day_of_week.items():
            if stats.get('count', 0) > 0:
                print(f"{day:<6} {stats['count']:>6} {stats['win_rate']:>7.1%} ${stats['avg_pnl']:>10,.2f}")

        # By IV Regime
        print("\nBy IV Regime:")
        high = analysis.trades_high_iv
        low = analysis.trades_low_iv
        print(f"High IV: {high.get('count', 0)} trades, {high.get('win_rate', 0):.1%} win rate, ${high.get('avg_pnl', 0):+,.2f} avg")
        print(f"Low IV:  {low.get('count', 0)} trades, {low.get('win_rate', 0):.1%} win rate, ${low.get('avg_pnl', 0):+,.2f} avg")

        # By DTE
        print("\nBy Days to Expiry:")
        print(f"{'DTE':<10} {'Count':>6} {'Win%':>8} {'Avg P&L':>12}")
        print("-" * 40)
        for bucket, stats in analysis.trades_by_dte_bucket.items():
            if stats.get('count', 0) > 0:
                print(f"{bucket:<10} {stats['count']:>6} {stats['win_rate']:>7.1%} ${stats['avg_pnl']:>10,.2f}")

        # Sequential
        print("\nSequential Analysis:")
        after_win = analysis.trades_after_winner
        after_loss = analysis.trades_after_loser
        if after_win.get('count', 0) > 0:
            print(f"After Winner: {after_win['count']} trades, "
                  f"{after_win['wins']/after_win['count']:.1%} win rate")
        if after_loss.get('count', 0) > 0:
            print(f"After Loser:  {after_loss['count']} trades, "
                  f"{after_loss['wins']/after_loss['count']:.1%} win rate")

    def get_monthly_returns(self) -> pd.Series:
        """Get monthly returns series."""
        if len(self.result.equity_curve) == 0:
            return pd.Series()

        monthly = self.result.equity_curve.resample('ME').last()
        return monthly.pct_change().dropna()

    def print_monthly_returns(self):
        """Print monthly returns table."""
        monthly = self.get_monthly_returns()
        if len(monthly) == 0:
            print("No monthly returns data")
            return

        print("\n--- MONTHLY RETURNS ---\n")

        # Create table by year and month
        monthly_df = monthly.to_frame('return')
        monthly_df['year'] = monthly_df.index.year
        monthly_df['month'] = monthly_df.index.month

        years = sorted(monthly_df['year'].unique())
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

        # Header
        print(f"{'Year':<6}", end='')
        for m in months:
            print(f"{m:>7}", end='')
        print(f"{'YTD':>8}")
        print("-" * 95)

        for year in years:
            year_data = monthly_df[monthly_df['year'] == year]
            ytd = (1 + year_data['return']).prod() - 1

            print(f"{year:<6}", end='')
            for m in range(1, 13):
                month_data = year_data[year_data['month'] == m]
                if len(month_data) > 0:
                    ret = month_data['return'].values[0]
                    color = '' if ret >= 0 else ''
                    print(f"{ret:>6.1%} ", end='')
                else:
                    print(f"{'---':>7}", end='')
            print(f"{ytd:>7.1%}")

    def export_csv(self, filepath: str):
        """Export results to CSV files."""
        base_path = Path(filepath).stem
        dir_path = Path(filepath).parent

        # Summary stats
        summary = {
            'metric': [],
            'value': []
        }
        for attr in ['total_return', 'annualized_return', 'sharpe_ratio',
                     'sortino_ratio', 'max_drawdown', 'win_rate', 'profit_factor',
                     'avg_trade_pnl', 'total_trades', 'theta_captured']:
            summary['metric'].append(attr)
            summary['value'].append(getattr(self.result, attr, 0))

        pd.DataFrame(summary).to_csv(dir_path / f"{base_path}_summary.csv", index=False)

        # Equity curve
        if len(self.result.equity_curve) > 0:
            self.result.equity_curve.to_csv(dir_path / f"{base_path}_equity.csv")

        # Trades
        if self.result.trades:
            trades_data = []
            for t in self.result.trades:
                trades_data.append({
                    'symbol': t.symbol,
                    'entry_time': t.entry_time,
                    'exit_time': t.exit_time,
                    'entry_price': t.entry_price,
                    'exit_price': t.exit_price,
                    'quantity': t.quantity,
                    'gross_pnl': t.gross_pnl,
                    'fees': t.fees,
                    'net_pnl': t.net_pnl,
                    'entry_iv': t.entry_iv,
                    'exit_iv': t.exit_iv,
                    'delta_pnl': t.delta_pnl,
                    'gamma_pnl': t.gamma_pnl,
                    'theta_pnl': t.theta_pnl,
                    'vega_pnl': t.vega_pnl,
                    'hold_time_hours': t.hold_time_seconds / 3600
                })
            pd.DataFrame(trades_data).to_csv(dir_path / f"{base_path}_trades.csv", index=False)

        # Daily P&L attribution
        if len(self.result.pnl_attribution) > 0:
            self.result.pnl_attribution.to_csv(dir_path / f"{base_path}_pnl_attribution.csv", index=False)

        logger.info(f"Exported results to {dir_path}/{base_path}_*.csv")

    def export_html(self, filepath: str):
        """Export comprehensive HTML report."""
        r = self.result
        analysis = self.analyze_trades()
        monthly = self.get_monthly_returns()

        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Options Backtest Report - {r.strategy_name}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 20px;
        }}
        .card {{
            background: white;
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .card h2 {{
            margin-top: 0;
            color: #333;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
        }}
        .metric-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
        }}
        .metric {{
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
            text-align: center;
        }}
        .metric-value {{
            font-size: 24px;
            font-weight: bold;
            color: #333;
        }}
        .metric-label {{
            font-size: 12px;
            color: #666;
            margin-top: 5px;
        }}
        .positive {{ color: #28a745; }}
        .negative {{ color: #dc3545; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}
        th, td {{
            padding: 10px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }}
        th {{
            background: #f8f9fa;
            font-weight: 600;
        }}
        tr:hover {{
            background: #f8f9fa;
        }}
        .footer {{
            text-align: center;
            color: #666;
            margin-top: 40px;
            padding: 20px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>{r.strategy_name}</h1>
        <p>{r.underlying} | {r.start_date} to {r.end_date}</p>
    </div>

    <div class="card">
        <h2>Performance Summary</h2>
        <div class="metric-grid">
            <div class="metric">
                <div class="metric-value {'positive' if r.total_return >= 0 else 'negative'}">{r.total_return:+.2%}</div>
                <div class="metric-label">Total Return</div>
            </div>
            <div class="metric">
                <div class="metric-value">{r.sharpe_ratio:.2f}</div>
                <div class="metric-label">Sharpe Ratio</div>
            </div>
            <div class="metric">
                <div class="metric-value negative">{r.max_drawdown:.2%}</div>
                <div class="metric-label">Max Drawdown</div>
            </div>
            <div class="metric">
                <div class="metric-value">{r.win_rate:.1%}</div>
                <div class="metric-label">Win Rate</div>
            </div>
            <div class="metric">
                <div class="metric-value">{r.profit_factor:.2f}</div>
                <div class="metric-label">Profit Factor</div>
            </div>
            <div class="metric">
                <div class="metric-value">{r.total_trades}</div>
                <div class="metric-label">Total Trades</div>
            </div>
        </div>
    </div>

    <div class="card">
        <h2>Capital Growth</h2>
        <div class="metric-grid">
            <div class="metric">
                <div class="metric-value">${r.initial_capital:,.0f}</div>
                <div class="metric-label">Initial Capital</div>
            </div>
            <div class="metric">
                <div class="metric-value {'positive' if r.final_capital >= r.initial_capital else 'negative'}">${r.final_capital:,.0f}</div>
                <div class="metric-label">Final Capital</div>
            </div>
            <div class="metric">
                <div class="metric-value">{r.annualized_return:+.2%}</div>
                <div class="metric-label">Annualized Return</div>
            </div>
            <div class="metric">
                <div class="metric-value">{r.sortino_ratio:.2f}</div>
                <div class="metric-label">Sortino Ratio</div>
            </div>
        </div>
    </div>

    <div class="card">
        <h2>Trade Statistics</h2>
        <div class="metric-grid">
            <div class="metric">
                <div class="metric-value">{r.winning_trades}</div>
                <div class="metric-label">Winning Trades</div>
            </div>
            <div class="metric">
                <div class="metric-value">{r.losing_trades}</div>
                <div class="metric-label">Losing Trades</div>
            </div>
            <div class="metric">
                <div class="metric-value positive">${r.avg_winner:,.2f}</div>
                <div class="metric-label">Avg Winner</div>
            </div>
            <div class="metric">
                <div class="metric-value negative">${r.avg_loser:,.2f}</div>
                <div class="metric-label">Avg Loser</div>
            </div>
            <div class="metric">
                <div class="metric-value">{r.avg_hold_time_hours:.1f}h</div>
                <div class="metric-label">Avg Hold Time</div>
            </div>
            <div class="metric">
                <div class="metric-value">${r.avg_trade_pnl:+,.2f}</div>
                <div class="metric-label">Avg Trade P&L</div>
            </div>
        </div>
    </div>

    <div class="card">
        <h2>Options-Specific Metrics</h2>
        <div class="metric-grid">
            <div class="metric">
                <div class="metric-value">{r.avg_iv_entry:.1%}</div>
                <div class="metric-label">Avg Entry IV</div>
            </div>
            <div class="metric">
                <div class="metric-value">{r.avg_iv_exit:.1%}</div>
                <div class="metric-label">Avg Exit IV</div>
            </div>
            <div class="metric">
                <div class="metric-value {'positive' if r.iv_edge_captured >= 0 else 'negative'}">{r.iv_edge_captured:+.1%}</div>
                <div class="metric-label">IV Edge Captured</div>
            </div>
            <div class="metric">
                <div class="metric-value {'positive' if r.theta_captured >= 0 else 'negative'}">${r.theta_captured:+,.0f}</div>
                <div class="metric-label">Theta P&L</div>
            </div>
        </div>
        <table>
            <tr>
                <th>Greek</th>
                <th>P&L Contribution</th>
            </tr>
            <tr>
                <td>Delta</td>
                <td class="{'positive' if r.delta_pnl >= 0 else 'negative'}">${r.delta_pnl:+,.2f}</td>
            </tr>
            <tr>
                <td>Gamma</td>
                <td class="{'positive' if r.gamma_pnl >= 0 else 'negative'}">${r.gamma_pnl:+,.2f}</td>
            </tr>
            <tr>
                <td>Theta</td>
                <td class="{'positive' if r.theta_pnl >= 0 else 'negative'}">${r.theta_pnl:+,.2f}</td>
            </tr>
            <tr>
                <td>Vega</td>
                <td class="{'positive' if r.vega_pnl >= 0 else 'negative'}">${r.vega_pnl:+,.2f}</td>
            </tr>
        </table>
    </div>

    <div class="card">
        <h2>Greeks Risk Summary</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Average</th>
                <th>Maximum</th>
            </tr>
            <tr>
                <td>Portfolio Delta</td>
                <td>{r.avg_portfolio_delta:+.2f}</td>
                <td>{r.max_portfolio_delta:+.2f}</td>
            </tr>
            <tr>
                <td>Portfolio Vega</td>
                <td>{r.avg_portfolio_vega:+.2f}</td>
                <td>{r.max_portfolio_vega:+.2f}</td>
            </tr>
        </table>
    </div>

    <div class="card">
        <h2>Analysis by IV Regime</h2>
        <table>
            <tr>
                <th>Regime</th>
                <th>Trades</th>
                <th>Win Rate</th>
                <th>Avg P&L</th>
            </tr>
            <tr>
                <td>High IV</td>
                <td>{analysis.trades_high_iv.get('count', 0)}</td>
                <td>{analysis.trades_high_iv.get('win_rate', 0):.1%}</td>
                <td>${analysis.trades_high_iv.get('avg_pnl', 0):+,.2f}</td>
            </tr>
            <tr>
                <td>Low IV</td>
                <td>{analysis.trades_low_iv.get('count', 0)}</td>
                <td>{analysis.trades_low_iv.get('win_rate', 0):.1%}</td>
                <td>${analysis.trades_low_iv.get('avg_pnl', 0):+,.2f}</td>
            </tr>
        </table>
    </div>

    <div class="card">
        <h2>Fees</h2>
        <div class="metric-grid">
            <div class="metric">
                <div class="metric-value">${r.total_fees:,.2f}</div>
                <div class="metric-label">Total Fees Paid</div>
            </div>
            <div class="metric">
                <div class="metric-value">{r.fees_pct_of_pnl:.1%}</div>
                <div class="metric-label">Fees as % of P&L</div>
            </div>
        </div>
    </div>

    <div class="footer">
        <p>Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        <p>PredictiveAlphaScalper Options Backtest System</p>
    </div>
</body>
</html>
"""
        with open(filepath, 'w') as f:
            f.write(html)

        logger.info(f"Exported HTML report to {filepath}")

    def to_dict(self) -> dict:
        """Convert result to dictionary for JSON export."""
        r = self.result
        return {
            'metadata': {
                'strategy': r.strategy_name,
                'underlying': r.underlying,
                'start_date': str(r.start_date),
                'end_date': str(r.end_date),
                'backtest_duration_seconds': r.backtest_duration_seconds
            },
            'performance': {
                'total_return': r.total_return,
                'annualized_return': r.annualized_return,
                'sharpe_ratio': r.sharpe_ratio,
                'sortino_ratio': r.sortino_ratio,
                'max_drawdown': r.max_drawdown,
                'max_drawdown_duration_days': r.max_drawdown_duration_days
            },
            'trades': {
                'total': r.total_trades,
                'winners': r.winning_trades,
                'losers': r.losing_trades,
                'win_rate': r.win_rate,
                'profit_factor': r.profit_factor,
                'avg_pnl': r.avg_trade_pnl,
                'avg_winner': r.avg_winner,
                'avg_loser': r.avg_loser,
                'avg_hold_hours': r.avg_hold_time_hours
            },
            'options': {
                'avg_iv_entry': r.avg_iv_entry,
                'avg_iv_exit': r.avg_iv_exit,
                'iv_edge': r.iv_edge_captured,
                'theta_pnl': r.theta_captured,
                'delta_pnl': r.delta_pnl,
                'gamma_pnl': r.gamma_pnl,
                'vega_pnl': r.vega_pnl
            },
            'capital': {
                'initial': r.initial_capital,
                'final': r.final_capital
            },
            'fees': {
                'total': r.total_fees,
                'pct_of_pnl': r.fees_pct_of_pnl
            }
        }


def print_comparison(results: List[OptionsBacktestResult]):
    """Print comparison table for multiple backtest results."""
    if not results:
        return

    print("\n" + "=" * 80)
    print("STRATEGY COMPARISON")
    print("=" * 80 + "\n")

    # Headers
    print(f"{'Metric':<25}", end='')
    for r in results:
        print(f"{r.strategy_name[:15]:>15}", end='')
    print()
    print("-" * (25 + 15 * len(results)))

    # Metrics
    metrics = [
        ('Total Return', lambda r: f"{r.total_return:+.2%}"),
        ('Sharpe Ratio', lambda r: f"{r.sharpe_ratio:.2f}"),
        ('Max Drawdown', lambda r: f"{r.max_drawdown:.2%}"),
        ('Win Rate', lambda r: f"{r.win_rate:.1%}"),
        ('Profit Factor', lambda r: f"{r.profit_factor:.2f}"),
        ('Total Trades', lambda r: f"{r.total_trades}"),
        ('Avg P&L', lambda r: f"${r.avg_trade_pnl:+,.0f}"),
        ('Theta Captured', lambda r: f"${r.theta_captured:+,.0f}"),
        ('Total Fees', lambda r: f"${r.total_fees:,.0f}"),
    ]

    for label, fn in metrics:
        print(f"{label:<25}", end='')
        for r in results:
            print(f"{fn(r):>15}", end='')
        print()
