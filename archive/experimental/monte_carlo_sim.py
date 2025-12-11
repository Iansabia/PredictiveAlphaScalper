"""
Monte Carlo Simulation for Alpha Scalper Strategy
Runs multiple simulations with randomized entry timing to assess strategy robustness.
"""

import argparse
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from dotenv import load_dotenv

# Add project root to path for imports
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.trading.alpaca_client import AlpacaClient
from src.backtest import Backtester
from src.utils.logger import setup_logger

class MonteCarloSimulator:
    """Monte Carlo simulator for backtesting with randomized variations."""

    def __init__(self, df: pd.DataFrame, config: dict, num_simulations: int = 100,
                 initial_capital: float = 100000, commission: float = 0.0):
        self.df = df
        self.config = config
        self.num_simulations = num_simulations
        self.initial_capital = initial_capital
        self.commission = commission
        self.logger = setup_logger()

        # Calculate buy-and-hold benchmark
        self.buy_hold_return = (df['close'].iloc[-1] / df['close'].iloc[0] - 1)
        self.buy_hold_equity = self._calc_buy_hold_equity(df)

    def _calc_buy_hold_equity(self, df: pd.DataFrame) -> np.ndarray:
        """Calculate buy-and-hold equity curve."""
        returns = df['close'].pct_change().fillna(0)
        # Start from warmup period to match strategy equity curve length
        warmup = self.config['trading']['warmup_bars']
        returns = returns.iloc[warmup:]
        equity = self.initial_capital * (1 + returns).cumprod()
        return equity.values

    def run(self):
        """Run Monte Carlo simulations."""
        results = []

        print(f"\n{'='*60}")
        print(f"Running {self.num_simulations} Monte Carlo Simulations")
        print(f"{'='*60}\n")

        for i in range(self.num_simulations):
            # Add random noise to prices (±0.01% to simulate slippage/timing variations)
            df_sim = self.df.copy()
            noise = np.random.normal(1.0, 0.0001, len(df_sim))
            df_sim['close'] = df_sim['close'] * noise
            df_sim['high'] = df_sim['high'] * noise
            df_sim['low'] = df_sim['low'] * noise
            df_sim['open'] = df_sim['open'] * noise

            # Run backtest
            bt = Backtester(df_sim, self.config, initial_capital=self.initial_capital,
                          commission=self.commission)
            result = bt.run()

            results.append({
                'simulation': i + 1,
                'total_return': result.total_return,
                'sharpe_ratio': result.sharpe_ratio,
                'max_drawdown': result.max_drawdown,
                'win_rate': result.win_rate,
                'profit_factor': result.profit_factor,
                'total_trades': result.total_trades,
                'avg_trade_pnl': result.avg_trade_pnl,
                'final_equity': result.equity_curve.iloc[-1],
                'equity_curve': result.equity_curve
            })

            if (i + 1) % 10 == 0:
                print(f"Completed {i + 1}/{self.num_simulations} simulations...")

        return pd.DataFrame(results)

    def analyze_results(self, results_df: pd.DataFrame):
        """Analyze and print Monte Carlo results."""
        print(f"\n{'='*60}")
        print("MONTE CARLO SIMULATION RESULTS")
        print(f"{'='*60}")
        print(f"Number of Simulations: {len(results_df)}")
        print(f"\n--- Total Return ---")
        print(f"Mean:       {results_df['total_return'].mean()*100:.2f}%")
        print(f"Median:     {results_df['total_return'].median()*100:.2f}%")
        print(f"Std Dev:    {results_df['total_return'].std()*100:.2f}%")
        print(f"Best:       {results_df['total_return'].max()*100:.2f}%")
        print(f"Worst:      {results_df['total_return'].min()*100:.2f}%")
        print(f"95th %ile:  {results_df['total_return'].quantile(0.95)*100:.2f}%")
        print(f"5th %ile:   {results_df['total_return'].quantile(0.05)*100:.2f}%")

        print(f"\n--- Sharpe Ratio ---")
        print(f"Mean:       {results_df['sharpe_ratio'].mean():.2f}")
        print(f"Median:     {results_df['sharpe_ratio'].median():.2f}")

        print(f"\n--- Max Drawdown ---")
        print(f"Mean:       {results_df['max_drawdown'].mean()*100:.2f}%")
        print(f"Worst:      {results_df['max_drawdown'].min()*100:.2f}%")

        print(f"\n--- Win Rate ---")
        print(f"Mean:       {results_df['win_rate'].mean()*100:.1f}%")
        print(f"Median:     {results_df['win_rate'].median()*100:.1f}%")

        print(f"\n--- Profit Factor ---")
        print(f"Mean:       {results_df['profit_factor'].mean():.2f}")
        print(f"Median:     {results_df['profit_factor'].median():.2f}")

        print(f"\n--- Total Trades ---")
        print(f"Mean:       {results_df['total_trades'].mean():.0f}")
        print(f"Range:      {results_df['total_trades'].min():.0f} - {results_df['total_trades'].max():.0f}")

        print(f"\n--- Probability of Profit ---")
        profitable = (results_df['total_return'] > 0).sum()
        prob_profit = profitable / len(results_df) * 100
        print(f"{prob_profit:.1f}% ({profitable}/{len(results_df)} simulations)")

        print(f"\n--- Buy & Hold Benchmark ---")
        print(f"Buy & Hold Return: {self.buy_hold_return*100:.2f}%")
        beat_bh = (results_df['total_return'] > self.buy_hold_return).sum()
        prob_beat = beat_bh / len(results_df) * 100
        print(f"Prob. of Beating B&H: {prob_beat:.1f}% ({beat_bh}/{len(results_df)} simulations)")
        print(f"Avg Alpha vs B&H: {(results_df['total_return'].mean() - self.buy_hold_return)*100:.2f}%")

        print(f"{'='*60}\n")

    def plot_results(self, results_df: pd.DataFrame, symbol: str):
        """Generate visualization plots."""
        fig = plt.figure(figsize=(16, 12))

        # 1. Distribution of Returns
        ax1 = plt.subplot(3, 3, 1)
        returns_pct = results_df['total_return'] * 100
        ax1.hist(returns_pct, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
        ax1.axvline(returns_pct.mean(), color='red', linestyle='--', linewidth=2, label=f'Strategy Mean: {returns_pct.mean():.2f}%')
        ax1.axvline(self.buy_hold_return * 100, color='blue', linestyle='-', linewidth=2, label=f'Buy & Hold: {self.buy_hold_return*100:.2f}%')
        ax1.set_xlabel('Total Return (%)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Strategy Returns vs Buy & Hold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Equity Curves
        ax2 = plt.subplot(3, 3, 2)
        for idx, row in results_df.iterrows():
            equity_curve = row['equity_curve']
            if idx < 50:  # Plot first 50 to avoid clutter
                ax2.plot(equity_curve.values, alpha=0.3, linewidth=0.5, color='gray')
        # Highlight mean
        mean_equity = np.mean([row['equity_curve'].values for _, row in results_df.iterrows()], axis=0)
        ax2.plot(mean_equity, color='red', linewidth=2, label='Strategy Mean')
        # Buy and hold benchmark
        ax2.plot(self.buy_hold_equity, color='blue', linewidth=2, linestyle='--', label='Buy & Hold')
        ax2.axhline(self.initial_capital, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax2.set_xlabel('Time (bars)')
        ax2.set_ylabel('Equity ($)')
        ax2.set_title('Equity Curves vs Buy & Hold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. Sharpe Ratio Distribution
        ax3 = plt.subplot(3, 3, 3)
        ax3.hist(results_df['sharpe_ratio'], bins=30, edgecolor='black', alpha=0.7, color='coral')
        ax3.axvline(results_df['sharpe_ratio'].mean(), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {results_df["sharpe_ratio"].mean():.2f}')
        ax3.set_xlabel('Sharpe Ratio')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Distribution of Sharpe Ratios')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. Max Drawdown Distribution
        ax4 = plt.subplot(3, 3, 4)
        dd_pct = results_df['max_drawdown'] * 100
        ax4.hist(dd_pct, bins=30, edgecolor='black', alpha=0.7, color='indianred')
        ax4.axvline(dd_pct.mean(), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {dd_pct.mean():.2f}%')
        ax4.set_xlabel('Max Drawdown (%)')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Distribution of Max Drawdown')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # 5. Win Rate Distribution
        ax5 = plt.subplot(3, 3, 5)
        wr_pct = results_df['win_rate'] * 100
        ax5.hist(wr_pct, bins=30, edgecolor='black', alpha=0.7, color='mediumseagreen')
        ax5.axvline(wr_pct.mean(), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {wr_pct.mean():.1f}%')
        ax5.set_xlabel('Win Rate (%)')
        ax5.set_ylabel('Frequency')
        ax5.set_title('Distribution of Win Rates')
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # 6. Profit Factor Distribution
        ax6 = plt.subplot(3, 3, 6)
        # Cap profit factor at 5 for visualization
        pf_capped = results_df['profit_factor'].clip(upper=5)
        ax6.hist(pf_capped, bins=30, edgecolor='black', alpha=0.7, color='goldenrod')
        ax6.axvline(results_df['profit_factor'].mean(), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {results_df["profit_factor"].mean():.2f}')
        ax6.axvline(1.0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        ax6.set_xlabel('Profit Factor (capped at 5)')
        ax6.set_ylabel('Frequency')
        ax6.set_title('Distribution of Profit Factors')
        ax6.legend()
        ax6.grid(True, alpha=0.3)

        # 7. Total Trades Distribution
        ax7 = plt.subplot(3, 3, 7)
        ax7.hist(results_df['total_trades'], bins=30, edgecolor='black', alpha=0.7, color='mediumpurple')
        ax7.axvline(results_df['total_trades'].mean(), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {results_df["total_trades"].mean():.0f}')
        ax7.set_xlabel('Total Trades')
        ax7.set_ylabel('Frequency')
        ax7.set_title('Distribution of Trade Count')
        ax7.legend()
        ax7.grid(True, alpha=0.3)

        # 8. Return vs Sharpe scatter
        ax8 = plt.subplot(3, 3, 8)
        scatter = ax8.scatter(results_df['sharpe_ratio'], returns_pct,
                             alpha=0.6, c=results_df['total_trades'],
                             cmap='viridis', s=50)
        ax8.set_xlabel('Sharpe Ratio')
        ax8.set_ylabel('Total Return (%)')
        ax8.set_title('Return vs Sharpe (colored by # trades)')
        plt.colorbar(scatter, ax=ax8, label='Total Trades')
        ax8.grid(True, alpha=0.3)

        # 9. Percentile Analysis
        ax9 = plt.subplot(3, 3, 9)
        percentiles = np.arange(0, 101, 5)
        return_percentiles = [np.percentile(returns_pct, p) for p in percentiles]
        ax9.plot(percentiles, return_percentiles, marker='o', linewidth=2, color='steelblue')
        ax9.axhline(0, color='black', linestyle='--', linewidth=1)
        ax9.fill_between(percentiles, return_percentiles, 0,
                        where=np.array(return_percentiles) >= 0, alpha=0.3, color='green')
        ax9.fill_between(percentiles, return_percentiles, 0,
                        where=np.array(return_percentiles) < 0, alpha=0.3, color='red')
        ax9.set_xlabel('Percentile')
        ax9.set_ylabel('Total Return (%)')
        ax9.set_title('Return Percentiles')
        ax9.grid(True, alpha=0.3)

        plt.suptitle(f'Monte Carlo Simulation Results - {symbol}\n{self.num_simulations} Simulations',
                    fontsize=16, fontweight='bold')
        plt.tight_layout()

        # Save plot
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'monte_carlo_{symbol.replace("/", "_")}_{timestamp}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {filename}")

        plt.show()

        return filename


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="Monte Carlo Simulation for Alpha Scalper")
    parser.add_argument('--config', default='config/settings.yaml', help='Path to config file')
    parser.add_argument('--symbol', default='ETH/USD', help='Trading symbol')
    parser.add_argument('--simulations', type=int, default=100, help='Number of simulations')
    parser.add_argument('--capital', type=float, default=100000, help='Initial capital')
    parser.add_argument('--bars', type=int, default=1000, help='Number of bars to fetch')
    parser.add_argument('--commission', type=float, default=0.0, help='Commission per trade in dollars')
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Get historical data
    logger = setup_logger()
    client = AlpacaClient()
    logger.info(f"Fetching {args.bars} bars for {args.symbol}...")
    df = client.get_bars(args.symbol, timeframe="1Min", limit=args.bars)
    logger.info(f"Loaded {len(df)} bars")

    # Run Monte Carlo simulation
    mc_sim = MonteCarloSimulator(
        df=df,
        config=config,
        num_simulations=args.simulations,
        initial_capital=args.capital,
        commission=args.commission
    )

    results = mc_sim.run()
    mc_sim.analyze_results(results)
    mc_sim.plot_results(results, args.symbol)

    # Save results to CSV
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_filename = f'monte_carlo_results_{args.symbol.replace("/", "_")}_{timestamp}.csv'
    results_summary = results.drop('equity_curve', axis=1)  # Drop equity curves for CSV
    results_summary.to_csv(csv_filename, index=False)
    print(f"Results saved to: {csv_filename}")


if __name__ == "__main__":
    main()
