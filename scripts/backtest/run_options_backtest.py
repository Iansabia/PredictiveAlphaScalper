#!/usr/bin/env python3
"""
Run Options Backtest
====================

Runs a backtest on historical Deribit options data.

Usage:
    # Run with default strategy
    python scripts/backtest/run_options_backtest.py --start 2024-01-01 --end 2024-03-31

    # Run specific strategy
    python scripts/backtest/run_options_backtest.py --strategy vol_sell --days 30

    # Compare multiple strategies
    python scripts/backtest/run_options_backtest.py --strategy all --days 30

    # Export results
    python scripts/backtest/run_options_backtest.py --export html --output report.html

Examples:
    # Quick backtest with conservative vol selling
    python scripts/backtest/run_options_backtest.py -s conservative_vol_sell -d 30

    # Full backtest with reporting
    python scripts/backtest/run_options_backtest.py -s vol_sell --start 2024-01-01 --end 2024-06-30 --export html --output results/backtest_q1q2_2024.html
"""

import os
import sys
import argparse
from datetime import date, timedelta
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger

from src.backtest import (
    OptionsDataStore,
    OptionsBacktester,
    OptionsBacktestResult,
    ExecutionConfig,
    PerformanceReporter,
    # Strategies
    VolatilitySellingAdapter,
    GammaScalpingAdapter,
    IVMeanReversionAdapter,
    TermStructureAdapter,
    AdapterConfig,
    create_conservative_vol_seller,
    create_aggressive_vol_seller,
    create_gamma_scalper,
)
from src.backtest.performance_report import print_comparison


STRATEGIES = {
    'vol_sell': lambda: VolatilitySellingAdapter(),
    'conservative_vol_sell': create_conservative_vol_seller,
    'aggressive_vol_sell': create_aggressive_vol_seller,
    'gamma_scalp': create_gamma_scalper,
    'iv_mean_reversion': lambda: IVMeanReversionAdapter(),
    'term_structure': lambda: TermStructureAdapter(),
}


def run_backtest(
    strategy_name: str,
    start_date: date,
    end_date: date,
    underlying: str = 'BTC',
    initial_capital: float = 100000,
    data_dir: str = 'data_cache/tardis',
    execution_mode: str = 'realistic'
) -> OptionsBacktestResult:
    """Run a single backtest."""

    logger.info(f"\nRunning backtest: {strategy_name}")
    logger.info(f"Period: {start_date} to {end_date}")
    logger.info(f"Underlying: {underlying}")
    logger.info(f"Capital: ${initial_capital:,.0f}")

    # Create strategy
    if strategy_name not in STRATEGIES:
        logger.error(f"Unknown strategy: {strategy_name}")
        logger.info(f"Available: {list(STRATEGIES.keys())}")
        raise ValueError(f"Unknown strategy: {strategy_name}")

    strategy = STRATEGIES[strategy_name]()

    # Create data store
    data_store = OptionsDataStore(data_dir)

    # Check data availability
    available = data_store.get_available_dates(underlying)
    if not available:
        logger.error(f"No data available for {underlying} in {data_dir}")
        raise ValueError(f"No data for {underlying}")

    available_in_range = [d for d in available if start_date <= d <= end_date]
    if not available_in_range:
        logger.error(f"No data in range {start_date} to {end_date}")
        logger.info(f"Available data: {min(available)} to {max(available)}")
        raise ValueError("No data in date range")

    logger.info(f"Data available: {len(available_in_range)} days")

    # Create execution config
    if execution_mode == 'optimistic':
        exec_config = ExecutionConfig(
            slippage_model='fixed',
            fixed_slippage_pct=0.05,
            taker_fee_pct=0.0003
        )
    elif execution_mode == 'conservative':
        exec_config = ExecutionConfig(
            slippage_model='volume_based',
            fixed_slippage_pct=0.20,
            taker_fee_pct=0.001
        )
    else:  # realistic
        exec_config = ExecutionConfig(
            slippage_model='volatility_scaled',
            fixed_slippage_pct=0.10,
            taker_fee_pct=0.0005
        )

    # Create backtester
    backtester = OptionsBacktester(
        strategy=strategy,
        data_store=data_store,
        start_date=start_date,
        end_date=end_date,
        underlying=underlying,
        initial_capital=initial_capital,
        execution_config=exec_config,
        interval_seconds=60,  # 1-minute snapshots
        progress_bar=True
    )

    # Run backtest
    result = backtester.run()

    return result


def main():
    parser = argparse.ArgumentParser(
        description='Run options backtest on historical data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Strategies:
  vol_sell              Standard volatility selling
  conservative_vol_sell Conservative vol selling (lower risk)
  aggressive_vol_sell   Aggressive vol selling (higher risk)
  gamma_scalp           Gamma scalping (long options)
  iv_mean_reversion     IV mean reversion
  term_structure        Term structure arbitrage
  all                   Run all strategies and compare
        """
    )

    parser.add_argument(
        '-s', '--strategy',
        type=str,
        default='vol_sell',
        help='Strategy to backtest (default: vol_sell)'
    )
    parser.add_argument(
        '--start',
        type=str,
        help='Start date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--end',
        type=str,
        help='End date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '-d', '--days',
        type=int,
        default=30,
        help='Days to backtest (from most recent data)'
    )
    parser.add_argument(
        '-u', '--underlying',
        type=str,
        default='BTC',
        help='Underlying to backtest (default: BTC)'
    )
    parser.add_argument(
        '-c', '--capital',
        type=float,
        default=100000,
        help='Initial capital (default: 100000)'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data_cache/tardis',
        help='Data directory (default: data_cache/tardis)'
    )
    parser.add_argument(
        '--execution',
        type=str,
        choices=['optimistic', 'realistic', 'conservative'],
        default='realistic',
        help='Execution cost model (default: realistic)'
    )
    parser.add_argument(
        '--export',
        type=str,
        choices=['html', 'csv'],
        help='Export format'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        help='Output file path'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Verbose output'
    )

    args = parser.parse_args()

    # Set up logging
    if args.verbose:
        logger.add(sys.stdout, level="DEBUG")
    else:
        logger.add(sys.stdout, level="INFO")

    # Determine date range
    if args.start and args.end:
        start_date = date.fromisoformat(args.start)
        end_date = date.fromisoformat(args.end)
    else:
        # Use most recent available data
        data_store = OptionsDataStore(args.data_dir)
        available = data_store.get_available_dates(args.underlying)
        if not available:
            logger.error(f"No data available. Run download_tardis_data.py first.")
            sys.exit(1)

        end_date = max(available)
        start_date = end_date - timedelta(days=args.days - 1)

        # Clip to available range
        start_date = max(start_date, min(available))

    # Run backtest(s)
    results = []

    if args.strategy == 'all':
        # Run all strategies
        for name in STRATEGIES.keys():
            try:
                result = run_backtest(
                    strategy_name=name,
                    start_date=start_date,
                    end_date=end_date,
                    underlying=args.underlying,
                    initial_capital=args.capital,
                    data_dir=args.data_dir,
                    execution_mode=args.execution
                )
                results.append(result)

                # Print quick summary
                reporter = PerformanceReporter(result)
                reporter.print_summary()

            except Exception as e:
                logger.error(f"Failed to run {name}: {e}")

        # Print comparison
        if len(results) > 1:
            print_comparison(results)

    else:
        # Run single strategy
        try:
            result = run_backtest(
                strategy_name=args.strategy,
                start_date=start_date,
                end_date=end_date,
                underlying=args.underlying,
                initial_capital=args.capital,
                data_dir=args.data_dir,
                execution_mode=args.execution
            )
            results.append(result)

            # Print full report
            reporter = PerformanceReporter(result)
            reporter.print_summary()
            reporter.print_trade_analysis()
            reporter.print_monthly_returns()

        except Exception as e:
            logger.error(f"Backtest failed: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    # Export if requested
    if args.export and results:
        result = results[-1]  # Use last result
        reporter = PerformanceReporter(result)

        output_path = args.output or f"backtest_{args.strategy}_{start_date}_{end_date}"

        if args.export == 'html':
            output_path = output_path if output_path.endswith('.html') else f"{output_path}.html"
            reporter.export_html(output_path)
            logger.info(f"Exported HTML report to {output_path}")

        elif args.export == 'csv':
            reporter.export_csv(output_path)
            logger.info(f"Exported CSV files to {output_path}_*.csv")

    logger.info("\nBacktest complete!")


if __name__ == '__main__':
    main()
