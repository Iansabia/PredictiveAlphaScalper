import yaml
import pandas as pd
from dotenv import load_dotenv
from src.trading.alpaca_client import AlpacaClient
from src.backtest import Backtester
from src.utils.logger import setup_logger

def compare_performance():
    load_dotenv()
    logger = setup_logger()

    # Load config
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)

    client = AlpacaClient()
    
    # Diverse basket of assets
    assets = [
        # High Vol Crypto (Target)
        'DOGE/USD', 'LTC/USD', 'SOL/USD', 
        # Major Crypto (Benchmark)
        'BTC/USD', 'ETH/USD', 
        # Stocks (Control Group)
        'SPY', 'TSLA', 'NVDA'
    ]
    
    results_data = []

    print(f"\n{'='*90}")
    print(f"{'ASSET':<10} | {'STRATEGY':<10} | {'BUY & HOLD':<10} | {'ALPHA':<10} | {'TRADES':<6} | {'SHARPE':<6} | {'VERDICT'}")
    print(f"{'-'*90}")

    for symbol in assets:
        try:
            # Fetch data (1500 bars -> ~25 hours of 1m data)
            df = client.get_bars(symbol, timeframe="1Min", limit=1500)
            
            if len(df) < 100:
                print(f"{symbol:<10} | {'INSUFFICIENT DATA':<50}")
                continue

            # Run Backtest
            bt = Backtester(df, config, initial_capital=10000)
            res = bt.run()
            
            # Calculate Buy & Hold
            start_price = df['close'].iloc[0]
            end_price = df['close'].iloc[-1]
            bh_return = (end_price - start_price) / start_price
            
            # Alpha
            alpha = res.total_return - bh_return
            
            # Verdict
            if res.total_return > bh_return and res.total_return > 0:
                verdict = "✅ BEATS B&H"
            elif res.total_return > 0:
                verdict = "⚠️ PROFITABLE (LAGS B&H)"
            else:
                verdict = "❌ LOSS"
            
            # Print row
            print(f"{symbol:<10} | {res.total_return*100:>9.2f}% | {bh_return*100:>9.2f}% | {alpha*100:>9.2f}% | {res.total_trades:>6} | {res.sharpe_ratio:>6.2f} | {verdict}")
            
            results_data.append({
                'Symbol': symbol,
                'Strategy': res.total_return,
                'BuyHold': bh_return,
                'Alpha': alpha,
                'Trades': res.total_trades,
                'Sharpe': res.sharpe_ratio
            })

        except Exception as e:
            print(f"{symbol:<10} | ERROR: {str(e)[:40]}")

    print(f"{'='*90}\n")

if __name__ == "__main__":
    compare_performance()
