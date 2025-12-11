#!/usr/bin/env python3
"""
Find 100+ liquid, volatile stocks suitable for options scalping.
Criteria:
- High average daily volume (liquidity)
- High volatility (price movement)
- Liquid options market
- Price > $20 (better option premiums)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv
load_dotenv()

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame as TF, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest
from alpaca.trading.enums import AssetClass, AssetStatus

# Curated list of liquid stocks with active options markets
# Focusing on: Tech, Semiconductors, EV, Retail, Finance, Healthcare, Energy
CANDIDATE_SYMBOLS = [
    # Mega-cap Tech
    'AAPL', 'MSFT', 'GOOGL', 'GOOG', 'AMZN', 'META', 'NVDA', 'TSLA',

    # Semiconductors (high volatility)
    'AMD', 'INTC', 'MU', 'QCOM', 'AVGO', 'TXN', 'AMAT', 'LRCX', 'KLAC', 'MRVL',
    'ON', 'NXPI', 'MCHP', 'ADI', 'SWKS', 'MPWR', 'ENTG', 'ASML',

    # Software/Cloud
    'CRM', 'ADBE', 'NOW', 'SNOW', 'PLTR', 'NET', 'DDOG', 'ZS', 'CRWD', 'PANW',
    'OKTA', 'MDB', 'SPLK', 'WDAY', 'TEAM', 'DOCU', 'ZM', 'SHOP', 'SQ', 'PYPL',

    # EV/Auto
    'RIVN', 'LCID', 'NIO', 'XPEV', 'LI', 'F', 'GM', 'RIVN',

    # Retail/Consumer
    'WMT', 'TGT', 'COST', 'HD', 'LOW', 'NKE', 'LULU', 'SBUX', 'MCD', 'CMG',
    'DPZ', 'YUM', 'QSR', 'DASH', 'UBER', 'LYFT', 'ABNB',

    # Finance
    'JPM', 'BAC', 'WFC', 'C', 'GS', 'MS', 'SCHW', 'BLK', 'AXP', 'V', 'MA',
    'COF', 'DFS', 'SYF', 'COIN', 'HOOD', 'SOFI',

    # Healthcare/Biotech
    'UNH', 'JNJ', 'PFE', 'ABBV', 'MRK', 'LLY', 'BMY', 'AMGN', 'GILD', 'BIIB',
    'MRNA', 'BNTX', 'REGN', 'VRTX', 'ISRG', 'DXCM', 'ALGN',

    # Energy
    'XOM', 'CVX', 'COP', 'SLB', 'EOG', 'PXD', 'OXY', 'DVN', 'HAL', 'MPC',
    'VLO', 'PSX',

    # Industrial/Defense
    'BA', 'CAT', 'DE', 'HON', 'UPS', 'FDX', 'LMT', 'RTX', 'NOC', 'GD',

    # Media/Entertainment
    'DIS', 'NFLX', 'CMCSA', 'WBD', 'PARA', 'ROKU', 'SPOT',

    # Telecom
    'T', 'VZ', 'TMUS',

    # ETFs (very liquid)
    'SPY', 'QQQ', 'IWM', 'DIA', 'XLF', 'XLE', 'XLK', 'ARKK', 'SOXL', 'TQQQ',

    # Meme/High volatility
    'GME', 'AMC', 'BBBY', 'SPCE', 'CLOV', 'WISH', 'SOFI',

    # Chinese ADRs (volatile)
    'BABA', 'JD', 'PDD', 'BIDU', 'BILI',

    # Additional volatile tech
    'RBLX', 'U', 'PATH', 'CFLT', 'GTLB', 'ESTC', 'FIVN', 'TTD', 'PINS', 'SNAP'
]

# Remove duplicates
CANDIDATE_SYMBOLS = list(set(CANDIDATE_SYMBOLS))


def get_tradeable_assets():
    """Get list of tradeable US equities from Alpaca"""
    client = TradingClient(
        api_key=os.getenv('ALPACA_API_KEY'),
        secret_key=os.getenv('ALPACA_SECRET_KEY'),
        paper=True
    )

    request = GetAssetsRequest(
        asset_class=AssetClass.US_EQUITY,
        status=AssetStatus.ACTIVE
    )

    assets = client.get_all_assets(request)
    tradeable = [a.symbol for a in assets if a.tradable and a.fractionable]
    return set(tradeable)


def analyze_stock(symbol: str, client: StockHistoricalDataClient) -> dict:
    """Analyze a stock for suitability"""
    try:
        # Get 14 days of 5-min data
        tf = TF(5, TimeFrameUnit.Minute)
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=datetime.now() - timedelta(days=14),
            end=datetime.now()
        )
        bars = client.get_stock_bars(request)

        if symbol not in bars.data or len(bars.data[symbol]) < 100:
            return None

        df = pd.DataFrame([{
            'timestamp': b.timestamp,
            'open': b.open,
            'high': b.high,
            'low': b.low,
            'close': b.close,
            'volume': b.volume
        } for b in bars.data[symbol]])
        df.set_index('timestamp', inplace=True)

        # Calculate metrics
        price = df['close'].iloc[-1]
        avg_volume = df['volume'].mean()

        # Volatility: average true range as % of price
        df['tr'] = np.maximum(
            df['high'] - df['low'],
            np.maximum(
                abs(df['high'] - df['close'].shift(1)),
                abs(df['low'] - df['close'].shift(1))
            )
        )
        atr = df['tr'].mean()
        volatility_pct = (atr / price) * 100

        # Count momentum moves (0.7%+ in 3 bars)
        df['momentum'] = df['close'].pct_change(3)
        strong_moves = (abs(df['momentum']) >= 0.007).sum()
        moves_per_day = strong_moves / 14

        # Average daily dollar volume
        dollar_volume = avg_volume * price

        return {
            'symbol': symbol,
            'price': price,
            'avg_volume': avg_volume,
            'dollar_volume': dollar_volume,
            'volatility_pct': volatility_pct,
            'strong_moves_per_day': moves_per_day,
            'total_bars': len(df)
        }

    except Exception as e:
        print(f"  Error analyzing {symbol}: {e}")
        return None


def main():
    print("=" * 80)
    print("FINDING OPTIONS SCALPING CANDIDATES")
    print("=" * 80)
    print(f"Time: {datetime.now()}")
    print(f"Analyzing {len(CANDIDATE_SYMBOLS)} candidate symbols...")
    print()

    client = StockHistoricalDataClient(
        api_key=os.getenv('ALPACA_API_KEY'),
        secret_key=os.getenv('ALPACA_SECRET_KEY')
    )

    results = []

    for i, symbol in enumerate(CANDIDATE_SYMBOLS):
        print(f"[{i+1}/{len(CANDIDATE_SYMBOLS)}] Analyzing {symbol}...", end=" ")
        result = analyze_stock(symbol, client)
        if result:
            print(f"Price: ${result['price']:.2f}, Vol%: {result['volatility_pct']:.2f}%, Moves/day: {result['strong_moves_per_day']:.1f}")
            results.append(result)
        else:
            print("SKIPPED")

    # Convert to DataFrame and filter
    df = pd.DataFrame(results)

    print(f"\n{'=' * 80}")
    print("FILTERING CANDIDATES")
    print("=" * 80)

    # Filter criteria - RELAXED to get more candidates
    print(f"\nTotal analyzed: {len(df)}")

    # Price filter - lower to $10 for more options
    df = df[df['price'] >= 10]
    print(f"After price >= $10: {len(df)}")

    # Volume filter (at least $3M daily dollar volume)
    df = df[df['dollar_volume'] >= 3_000_000]
    print(f"After dollar volume >= $3M: {len(df)}")

    # Volatility filter - LOWERED (at least 0.15% ATR)
    df = df[df['volatility_pct'] >= 0.15]
    print(f"After volatility >= 0.15%: {len(df)}")

    # Momentum opportunities (at least 2 strong moves per day)
    df = df[df['strong_moves_per_day'] >= 2]
    print(f"After strong moves >= 2/day: {len(df)}")

    # Sort by potential (volatility * moves)
    df['score'] = df['volatility_pct'] * df['strong_moves_per_day']
    df = df.sort_values('score', ascending=False)

    print(f"\n{'=' * 80}")
    print(f"TOP CANDIDATES ({len(df)} total)")
    print("=" * 80)

    print(f"\n{'Symbol':<8} {'Price':>10} {'Vol%':>8} {'Moves/Day':>10} {'$Vol(M)':>10} {'Score':>8}")
    print("-" * 60)

    for _, row in df.head(50).iterrows():
        print(f"{row['symbol']:<8} ${row['price']:>8.2f} {row['volatility_pct']:>7.2f}% {row['strong_moves_per_day']:>9.1f} {row['dollar_volume']/1e6:>9.1f}M {row['score']:>7.1f}")

    # Save to file
    symbols = df['symbol'].tolist()

    output_file = os.path.join(os.path.dirname(__file__), '..', 'scalp_candidates.txt')
    with open(output_file, 'w') as f:
        f.write('\n'.join(symbols))

    print(f"\n\nSaved {len(symbols)} symbols to scalp_candidates.txt")

    # Also save as Python list
    output_py = os.path.join(os.path.dirname(__file__), '..', 'scalp_candidates.py')
    with open(output_py, 'w') as f:
        f.write("# Auto-generated list of scalping candidates\n")
        f.write(f"# Generated: {datetime.now()}\n")
        f.write(f"# Total symbols: {len(symbols)}\n\n")
        f.write("SCALP_SYMBOLS = [\n")
        for i, sym in enumerate(symbols):
            if i < len(symbols) - 1:
                f.write(f"    '{sym}',\n")
            else:
                f.write(f"    '{sym}'\n")
        f.write("]\n")

    print(f"Saved Python list to scalp_candidates.py")

    return symbols


if __name__ == "__main__":
    main()
