#!/usr/bin/env python3
"""
Real-Time Alpha Scanner

Scans all available assets for trading opportunities using the Universal Alpha Engine.
This is the entry point for finding the BEST trades across the entire market.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import json
import time

from src.strategy.universal_alpha_engine import (
    UniversalAlphaEngine,
    AssetProfile,
    AlphaSignal,
    SignalDirection,
    AlphaType
)


class AlpacaDataFetcher:
    """Fetches data from Alpaca for all asset types"""

    def __init__(self):
        from dotenv import load_dotenv
        load_dotenv()

        import os
        api_key = os.getenv('ALPACA_API_KEY')
        secret_key = os.getenv('ALPACA_SECRET_KEY')

        from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest
        from alpaca.data.timeframe import TimeFrame

        self.stock_client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)
        self.crypto_client = CryptoHistoricalDataClient()  # No auth needed for crypto
        self.TimeFrame = TimeFrame
        self.StockBarsRequest = StockBarsRequest
        self.CryptoBarsRequest = CryptoBarsRequest

    def get_crypto_bars(self, symbol: str, timeframe: str = '1Hour', days: int = 30) -> pd.DataFrame:
        """Fetch crypto bars from Alpaca"""
        try:
            tf_map = {
                '1Min': self.TimeFrame.Minute,
                '5Min': self.TimeFrame.Minute,  # Will use default
                '15Min': self.TimeFrame.Minute,
                '1Hour': self.TimeFrame.Hour,
                '1Day': self.TimeFrame.Day
            }

            request = self.CryptoBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=tf_map.get(timeframe, self.TimeFrame.Hour),
                start=datetime.now() - timedelta(days=days),
                end=datetime.now()
            )

            bars = self.crypto_client.get_crypto_bars(request)

            if symbol not in bars.data or len(bars.data[symbol]) == 0:
                return pd.DataFrame()

            df = pd.DataFrame([{
                'timestamp': bar.timestamp,
                'open': bar.open,
                'high': bar.high,
                'low': bar.low,
                'close': bar.close,
                'volume': bar.volume
            } for bar in bars.data[symbol]])

            df.set_index('timestamp', inplace=True)
            return df

        except Exception as e:
            print(f"Error fetching {symbol}: {e}")
            return pd.DataFrame()

    def get_stock_bars(self, symbol: str, timeframe: str = '1Hour', days: int = 30) -> pd.DataFrame:
        """Fetch stock bars from Alpaca"""
        try:
            tf_map = {
                '1Min': self.TimeFrame.Minute,
                '5Min': self.TimeFrame.Minute,
                '15Min': self.TimeFrame.Minute,
                '1Hour': self.TimeFrame.Hour,
                '1Day': self.TimeFrame.Day
            }

            request = self.StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=tf_map.get(timeframe, self.TimeFrame.Hour),
                start=datetime.now() - timedelta(days=days),
                end=datetime.now()
            )

            bars = self.stock_client.get_stock_bars(request)

            if symbol not in bars.data or len(bars.data[symbol]) == 0:
                return pd.DataFrame()

            df = pd.DataFrame([{
                'timestamp': bar.timestamp,
                'open': bar.open,
                'high': bar.high,
                'low': bar.low,
                'close': bar.close,
                'volume': bar.volume
            } for bar in bars.data[symbol]])

            df.set_index('timestamp', inplace=True)
            return df

        except Exception as e:
            print(f"Error fetching {symbol}: {e}")
            return pd.DataFrame()


class AlphaScanner:
    """
    Scans the market for alpha opportunities.
    Uses the Universal Alpha Engine to find the best trades.
    """

    def __init__(self):
        self.engine = UniversalAlphaEngine()
        self.data_fetcher = AlpacaDataFetcher()
        self.market_data: Dict[str, pd.DataFrame] = {}

        # Define universe of tradeable assets
        self.crypto_universe = [
            'BTC/USD', 'ETH/USD', 'DOGE/USD', 'SHIB/USD',
            'LTC/USD', 'BCH/USD', 'AVAX/USD', 'DOT/USD',
            'LINK/USD', 'UNI/USD', 'AAVE/USD', 'SOL/USD'
        ]

        self.equity_universe = [
            'SPY', 'QQQ', 'IWM',  # ETFs
            'AAPL', 'MSFT', 'NVDA', 'TSLA', 'AMD', 'AMZN', 'GOOGL', 'META',  # Mega caps
            'COIN', 'MSTR', 'RIOT', 'MARA',  # Crypto-related
            'XLF', 'XLE', 'XLK', 'XLV',  # Sectors
        ]

        self._setup_profiles()

    def _setup_profiles(self):
        """Setup asset profiles with characteristics"""
        # Crypto profiles
        for symbol in self.crypto_universe:
            # Determine crypto characteristics
            is_major = symbol in ['BTC/USD', 'ETH/USD']
            is_meme = symbol in ['DOGE/USD', 'SHIB/USD']

            profile = AssetProfile(
                symbol=symbol,
                asset_class='crypto',
                avg_spread_pct=0.0005 if is_major else 0.001,
                avg_daily_volume=1000000000 if is_major else 100000000,
                volatility_percentile=60 if is_major else 80,
                correlation_to_btc=1.0 if symbol == 'BTC/USD' else (0.95 if symbol == 'ETH/USD' else 0.7),
                correlation_to_spy=0.4 if is_major else 0.2,
                mean_reversion_score=0.5 if is_major else 0.7,  # Meme coins mean-revert more
                momentum_score=0.7 if is_major else 0.8,  # All crypto trends well
                optimal_timeframe='1Hour',
                can_short=False,  # ALPACA RESTRICTION
                trading_hours='24/7'
            )
            self.engine.register_asset(profile)

        # Equity profiles
        for symbol in self.equity_universe:
            is_etf = symbol in ['SPY', 'QQQ', 'IWM', 'XLF', 'XLE', 'XLK', 'XLV']
            is_volatile = symbol in ['TSLA', 'NVDA', 'AMD', 'COIN', 'MSTR', 'RIOT', 'MARA']

            profile = AssetProfile(
                symbol=symbol,
                asset_class='equity',
                avg_spread_pct=0.0002 if is_etf else 0.0005,
                avg_daily_volume=100000000 if is_etf else 20000000,
                volatility_percentile=30 if is_etf else (70 if is_volatile else 50),
                correlation_to_btc=0.6 if symbol in ['COIN', 'MSTR', 'RIOT', 'MARA'] else 0.2,
                correlation_to_spy=0.95 if is_etf else 0.7,
                mean_reversion_score=0.6 if is_etf else 0.4,
                momentum_score=0.5 if is_etf else 0.7,
                optimal_timeframe='15Min' if is_etf else '1Hour',
                can_short=True,  # Can short stocks on Alpaca
                trading_hours='market_hours'
            )
            self.engine.register_asset(profile)

    def fetch_all_data(self, timeframe: str = '1Hour', days: int = 30):
        """Fetch data for all assets in universe"""
        print("Fetching market data...")
        print()

        # Fetch crypto
        print("Crypto assets:")
        for symbol in self.crypto_universe:
            print(f"  Fetching {symbol}...", end=" ")
            df = self.data_fetcher.get_crypto_bars(symbol, timeframe, days)
            if not df.empty:
                self.market_data[symbol] = df
                print(f"{len(df)} bars")
            else:
                print("FAILED")

        # Fetch equities (only during market hours or for daily data)
        print("\nEquity assets:")
        for symbol in self.equity_universe:
            print(f"  Fetching {symbol}...", end=" ")
            df = self.data_fetcher.get_stock_bars(symbol, timeframe, days)
            if not df.empty:
                self.market_data[symbol] = df
                print(f"{len(df)} bars")
            else:
                print("FAILED")

        print(f"\nTotal assets loaded: {len(self.market_data)}")

    def scan(self, top_n: int = 10) -> List[AlphaSignal]:
        """Scan for alpha opportunities and return top N signals"""
        if not self.market_data:
            print("No market data loaded. Call fetch_all_data() first.")
            return []

        print("\nScanning for alpha opportunities...")
        signals = self.engine.get_best_opportunity(self.market_data, max_signals=top_n)

        return signals

    def display_opportunities(self, signals: List[AlphaSignal]):
        """Display trading opportunities in a formatted way"""
        if not signals:
            print("\nNo trading opportunities found at this time.")
            return

        print("\n" + "=" * 90)
        print("TOP TRADING OPPORTUNITIES")
        print("=" * 90)

        for i, signal in enumerate(signals, 1):
            direction_str = "🟢 LONG" if signal.direction == SignalDirection.LONG else "🔴 SHORT"
            alpha_type_str = signal.alpha_type.name

            print(f"\n#{i} {signal.symbol} - {direction_str} ({alpha_type_str})")
            print(f"    Score: {signal.score:.3f} | Strength: {signal.strength:.2f} | Confidence: {signal.confidence:.2f}")
            print(f"    Entry: ${signal.entry_price:.4f}")
            print(f"    Stop Loss: ${signal.stop_loss:.4f} ({((signal.stop_loss/signal.entry_price - 1) * 100):+.2f}%)")
            print(f"    Take Profit: ${signal.take_profit:.4f} ({((signal.take_profit/signal.entry_price - 1) * 100):+.2f}%)")
            print(f"    Risk/Reward: {signal.risk_reward:.2f}")
            print(f"    Expected Return: {signal.expected_return * 100:.2f}%")
            print(f"    Expected Hold: {signal.expected_holding_hours:.0f} hours")

            if signal.metadata:
                meta_str = ", ".join([f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                      for k, v in signal.metadata.items()])
                print(f"    Metadata: {meta_str}")

    def generate_report(self, signals: List[AlphaSignal]) -> Dict:
        """Generate a detailed report of scanning results"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'assets_scanned': len(self.market_data),
            'signals_found': len(signals),
            'signals': []
        }

        for signal in signals:
            report['signals'].append({
                'symbol': signal.symbol,
                'direction': signal.direction.name,
                'alpha_type': signal.alpha_type.name,
                'score': signal.score,
                'strength': signal.strength,
                'confidence': signal.confidence,
                'entry_price': signal.entry_price,
                'stop_loss': signal.stop_loss,
                'take_profit': signal.take_profit,
                'risk_reward': signal.risk_reward,
                'expected_return': signal.expected_return,
                'expected_holding_hours': signal.expected_holding_hours,
                'metadata': signal.metadata
            })

        # Statistics
        if signals:
            long_signals = [s for s in signals if s.direction == SignalDirection.LONG]
            short_signals = [s for s in signals if s.direction == SignalDirection.SHORT]

            by_type = {}
            for s in signals:
                t = s.alpha_type.name
                by_type[t] = by_type.get(t, 0) + 1

            report['statistics'] = {
                'long_signals': len(long_signals),
                'short_signals': len(short_signals),
                'avg_score': np.mean([s.score for s in signals]),
                'avg_confidence': np.mean([s.confidence for s in signals]),
                'avg_risk_reward': np.mean([s.risk_reward for s in signals]),
                'by_alpha_type': by_type
            }

        return report


def run_live_scan():
    """Run a live market scan"""
    print("=" * 90)
    print("UNIVERSAL ALPHA SCANNER - LIVE MARKET SCAN")
    print("=" * 90)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    scanner = AlphaScanner()

    # Fetch all market data
    scanner.fetch_all_data(timeframe='1Hour', days=30)

    # Scan for opportunities
    signals = scanner.scan(top_n=15)

    # Display results
    scanner.display_opportunities(signals)

    # Generate report
    report = scanner.generate_report(signals)

    print("\n" + "=" * 90)
    print("SCAN SUMMARY")
    print("=" * 90)
    print(f"Assets Scanned: {report['assets_scanned']}")
    print(f"Signals Found: {report['signals_found']}")

    if 'statistics' in report:
        stats = report['statistics']
        print(f"Long Signals: {stats['long_signals']}")
        print(f"Short Signals: {stats['short_signals']}")
        print(f"Average Score: {stats['avg_score']:.3f}")
        print(f"Average Confidence: {stats['avg_confidence']:.2f}")
        print(f"Average Risk/Reward: {stats['avg_risk_reward']:.2f}")
        print(f"By Alpha Type: {stats['by_alpha_type']}")

    # Save report
    report_path = 'logs/alpha_scan_report.json'
    os.makedirs('logs', exist_ok=True)
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nReport saved to: {report_path}")

    return signals, report


def run_continuous_scan(interval_minutes: int = 15):
    """Run continuous scanning"""
    print("Starting continuous alpha scanning...")
    print(f"Scan interval: {interval_minutes} minutes")
    print("Press Ctrl+C to stop")
    print()

    scanner = AlphaScanner()

    while True:
        try:
            print("\n" + "=" * 90)
            print(f"SCAN TIME: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("=" * 90)

            scanner.fetch_all_data(timeframe='1Hour', days=14)
            signals = scanner.scan(top_n=5)
            scanner.display_opportunities(signals)

            print(f"\nNext scan in {interval_minutes} minutes...")
            time.sleep(interval_minutes * 60)

        except KeyboardInterrupt:
            print("\nStopping scanner...")
            break
        except Exception as e:
            print(f"Error during scan: {e}")
            print("Retrying in 60 seconds...")
            time.sleep(60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Universal Alpha Scanner')
    parser.add_argument('--continuous', '-c', action='store_true',
                        help='Run continuous scanning')
    parser.add_argument('--interval', '-i', type=int, default=15,
                        help='Scan interval in minutes (default: 15)')

    args = parser.parse_args()

    if args.continuous:
        run_continuous_scan(args.interval)
    else:
        signals, report = run_live_scan()
