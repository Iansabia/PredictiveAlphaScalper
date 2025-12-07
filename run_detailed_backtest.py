"""
Run detailed backtest with trade-by-trade analysis.
"""
import yaml
from dotenv import load_dotenv
from src.trading.alpaca_client import AlpacaClient
from src.backtest import Backtester
from src.utils.logger import setup_logger

if __name__ == "__main__":
    load_dotenv()
    logger = setup_logger()

    # Load config
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)

    # Get historical data
    client = AlpacaClient()
    symbol = 'SPY'
    df = client.get_bars(symbol, timeframe="1Min", limit=1000)

    logger.info(f"Loaded {len(df)} bars for {symbol}")
    logger.info(f"Date range: {df.index[0]} to {df.index[-1]}")
    logger.info(f"Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")

    # Run backtest
    logger.info("Running backtest...")
    bt = Backtester(df, config, initial_capital=100000, commission=1.0)
    result = bt.run()

    # Print detailed results
    print("\n" + "="*70)
    print("DETAILED BACKTEST RESULTS - SPY 1-Minute Bars")
    print("="*70)
    print(f"Data Period:     {df.index[0].strftime('%Y-%m-%d %H:%M')} to {df.index[-1].strftime('%Y-%m-%d %H:%M')}")
    print(f"Total Bars:      {len(df)}")
    print(f"Initial Capital: $100,000.00")
    print(f"Commission:      $1.00 per trade")
    print("-"*70)
    print(f"Total Return:    {result.total_return*100:>8.2f}%")
    print(f"Sharpe Ratio:    {result.sharpe_ratio:>8.2f}")
    print(f"Max Drawdown:    {result.max_drawdown*100:>8.2f}%")
    print(f"Win Rate:        {result.win_rate*100:>8.1f}%")
    print(f"Profit Factor:   {result.profit_factor:>8.2f}" if result.profit_factor != float('inf') else f"Profit Factor:   N/A")
    print(f"Total Trades:    {result.total_trades:>8}")
    print(f"Avg Trade P&L:   ${result.avg_trade_pnl:>7.2f}")
    print(f"Avg Bars Held:   {result.avg_bars_held:>8.1f}")
    print(f"Final Equity:    ${result.equity_curve.iloc[-1]:>7.2f}")
    print("="*70)

    # Show all trades with details
    if result.trades:
        print(f"\n📊 TRADE-BY-TRADE BREAKDOWN ({len(result.trades)} trades):\n")
        for i, trade in enumerate(result.trades):
            pnl_symbol = "✅" if trade['pnl'] > 0 else "❌"
            side_emoji = "🟢" if trade['side'].name == 'LONG' else "🔴"

            # Get timestamps
            entry_time = df.index[trade['entry_idx']].strftime('%Y-%m-%d %H:%M')
            exit_time = df.index[trade['exit_idx']].strftime('%Y-%m-%d %H:%M')

            print(f"{i+1}. {pnl_symbol} {side_emoji} {trade['side'].name}")
            print(f"   Entry: {entry_time} @ ${trade['entry']:.2f}")
            print(f"   Exit:  {exit_time} @ ${trade['exit']:.2f}")
            print(f"   P&L:   ${trade['pnl']:+.2f} ({trade['bars_held']} bars held)")
            print(f"   Reason: {trade['reason']}")
            print()

        # Statistics
        pnls = [t['pnl'] for t in result.trades]
        winners = [p for p in pnls if p > 0]
        losers = [p for p in pnls if p <= 0]

        print("📈 TRADE STATISTICS:")
        if winners:
            print(f"   Winners: {len(winners)} trades (Avg: ${sum(winners)/len(winners):.2f})")
            print(f"   Best Win: ${max(pnls):.2f}")
        else:
            print(f"   Winners: 0 trades")

        if losers:
            print(f"   Losers:  {len(losers)} trades (Avg: ${sum(losers)/len(losers):.2f})")
            print(f"   Worst Loss: ${min(pnls):.2f}")
        else:
            print(f"   Losers: 0 trades")

        print(f"   Total P&L: ${sum(pnls):.2f}")
    else:
        print("\n⚠️  No trades generated during backtest period")
        print("    Strategy conditions were not met in this data sample")

    print("\n" + "="*70)
