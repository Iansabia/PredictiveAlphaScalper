"""
Alpha Scalper with Visual Effects - Main Entry Point
"""
import argparse
import yaml
from dotenv import load_dotenv
from src.trading.alpaca_client import AlpacaClient
from src.backtest import Backtester
from src.trading.vfx_loop import VFXTradingLoop
from src.utils.logger import setup_logger

def run_backtest(config: dict, symbol: str):
    """Run backtest on historical data."""
    logger = setup_logger()

    # Get historical data
    client = AlpacaClient()
    df = client.get_bars(symbol, timeframe="1Min", limit=1000)

    logger.info(f"Loaded {len(df)} bars for {symbol}")

    # Run backtest
    bt = Backtester(df, config, initial_capital=100000)
    result = bt.run()

    # Print results
    print("\n" + "="*50)
    print("BACKTEST RESULTS")
    print("="*50)
    print(f"Total Return:    {result.total_return*100:.2f}%")
    print(f"Sharpe Ratio:    {result.sharpe_ratio:.2f}")
    print(f"Max Drawdown:    {result.max_drawdown*100:.2f}%")
    print(f"Win Rate:        {result.win_rate*100:.1f}%")
    print(f"Profit Factor:   {result.profit_factor:.2f}")
    print(f"Total Trades:    {result.total_trades}")
    print(f"Avg Trade P&L:   ${result.avg_trade_pnl:.2f}")
    print(f"Avg Bars Held:   {result.avg_bars_held:.1f}")
    print("="*50)

    return result

def run_live_vfx(config: dict, symbol: str, paper: bool = True):
    """Run live/paper trading with visual effects."""
    logger = setup_logger()

    if not paper:
        confirm = input("⚠️  LIVE TRADING MODE - Type 'YES' to confirm: ")
        if confirm != 'YES':
            print("Aborted.")
            return

    loop = VFXTradingLoop(config, symbol)

    try:
        loop.start()
    except KeyboardInterrupt:
        pass
    finally:
        loop.stop()

if __name__ == "__main__":
    load_dotenv()

    parser = argparse.ArgumentParser(description="Alpha Scalper Trading Bot with VFX")
    parser.add_argument('--mode', choices=['backtest', 'paper', 'live'], default='paper')
    parser.add_argument('--config', default='config/settings.yaml')
    parser.add_argument('--symbol', default='BTC/USD')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.mode == 'backtest':
        run_backtest(config, args.symbol)
    elif args.mode == 'paper':
        run_live_vfx(config, args.symbol, paper=True)
    elif args.mode == 'live':
        run_live_vfx(config, args.symbol, paper=False)
