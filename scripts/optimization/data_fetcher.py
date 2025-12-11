#!/usr/bin/env python3
"""
HISTORICAL DATA FETCHER
=======================

Fetches historical data from multiple sources for backtesting:
- Alpaca (stocks, crypto, options)
- Yahoo Finance (fallback for stocks)

Handles data cleaning, normalization, and caching.
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import json
import pickle
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Alpaca
from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.requests import (
    StockBarsRequest, CryptoBarsRequest,
    StockQuotesRequest
)
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient


class DataFetcher:
    """
    Unified data fetcher for all asset types.
    """

    def __init__(self, api_key: str = None, api_secret: str = None,
                 cache_dir: str = "data_cache"):
        self.api_key = api_key or os.environ.get('ALPACA_API_KEY')
        self.api_secret = api_secret or os.environ.get('ALPACA_SECRET_KEY')
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

        # Initialize clients
        self.stock_client = StockHistoricalDataClient(self.api_key, self.api_secret)
        self.crypto_client = CryptoHistoricalDataClient(self.api_key, self.api_secret)

    def _get_cache_path(self, symbol: str, timeframe: str, start: str, end: str) -> str:
        """Generate cache file path"""
        cache_key = f"{symbol}_{timeframe}_{start}_{end}".replace("/", "_").replace(":", "")
        return os.path.join(self.cache_dir, f"{cache_key}.pkl")

    def _load_from_cache(self, cache_path: str) -> Optional[pd.DataFrame]:
        """Load data from cache if exists and fresh"""
        if os.path.exists(cache_path):
            # Check if cache is less than 1 hour old
            mtime = os.path.getmtime(cache_path)
            if (datetime.now().timestamp() - mtime) < 3600:
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)
        return None

    def _save_to_cache(self, data: pd.DataFrame, cache_path: str):
        """Save data to cache"""
        with open(cache_path, 'wb') as f:
            pickle.dump(data, f)

    def fetch_stock_bars(self, symbols: List[str],
                         timeframe: str = "1Min",
                         days_back: int = 30,
                         start: datetime = None,
                         end: datetime = None) -> Dict[str, pd.DataFrame]:
        """
        Fetch stock bar data from Alpaca.

        Args:
            symbols: List of stock symbols
            timeframe: "1Min", "5Min", "15Min", "1Hour", "1Day"
            days_back: Number of days to fetch
            start/end: Optional explicit date range

        Returns:
            Dict mapping symbol to DataFrame with OHLCV data
        """
        if end is None:
            end = datetime.now()
        if start is None:
            start = end - timedelta(days=days_back)

        # Parse timeframe
        tf_map = {
            "1Min": TimeFrame(1, TimeFrameUnit.Minute),
            "5Min": TimeFrame(5, TimeFrameUnit.Minute),
            "15Min": TimeFrame(15, TimeFrameUnit.Minute),
            "30Min": TimeFrame(30, TimeFrameUnit.Minute),
            "1Hour": TimeFrame(1, TimeFrameUnit.Hour),
            "4Hour": TimeFrame(4, TimeFrameUnit.Hour),
            "1Day": TimeFrame(1, TimeFrameUnit.Day),
        }
        tf = tf_map.get(timeframe, TimeFrame(1, TimeFrameUnit.Minute))

        results = {}

        for symbol in symbols:
            cache_path = self._get_cache_path(symbol, timeframe, start.strftime("%Y%m%d"), end.strftime("%Y%m%d"))

            # Try cache first
            cached = self._load_from_cache(cache_path)
            if cached is not None:
                results[symbol] = cached
                print(f"  {symbol}: Loaded from cache ({len(cached)} bars)")
                continue

            try:
                request = StockBarsRequest(
                    symbol_or_symbols=symbol,
                    timeframe=tf,
                    start=start,
                    end=end
                )

                bars = self.stock_client.get_stock_bars(request)
                df = bars.df

                if len(df) > 0:
                    # Reset index and clean up
                    if isinstance(df.index, pd.MultiIndex):
                        df = df.reset_index(level=0, drop=True)

                    df = df.reset_index()
                    df.columns = [c.lower() for c in df.columns]

                    # Ensure we have required columns
                    if 'timestamp' in df.columns:
                        df['datetime'] = pd.to_datetime(df['timestamp'])
                        df = df.set_index('datetime')

                    results[symbol] = df
                    self._save_to_cache(df, cache_path)
                    print(f"  {symbol}: Fetched {len(df)} bars")
                else:
                    print(f"  {symbol}: No data returned")

            except Exception as e:
                print(f"  {symbol}: Error - {e}")

        return results

    def fetch_crypto_bars(self, symbols: List[str],
                          timeframe: str = "1Min",
                          days_back: int = 30,
                          start: datetime = None,
                          end: datetime = None) -> Dict[str, pd.DataFrame]:
        """
        Fetch crypto bar data from Alpaca.

        Args:
            symbols: List of crypto symbols (e.g., "BTC/USD", "ETH/USD")
            timeframe: "1Min", "5Min", "15Min", "1Hour", "1Day"
            days_back: Number of days to fetch

        Returns:
            Dict mapping symbol to DataFrame
        """
        if end is None:
            end = datetime.now()
        if start is None:
            start = end - timedelta(days=days_back)

        tf_map = {
            "1Min": TimeFrame(1, TimeFrameUnit.Minute),
            "5Min": TimeFrame(5, TimeFrameUnit.Minute),
            "15Min": TimeFrame(15, TimeFrameUnit.Minute),
            "30Min": TimeFrame(30, TimeFrameUnit.Minute),
            "1Hour": TimeFrame(1, TimeFrameUnit.Hour),
            "4Hour": TimeFrame(4, TimeFrameUnit.Hour),
            "1Day": TimeFrame(1, TimeFrameUnit.Day),
        }
        tf = tf_map.get(timeframe, TimeFrame(1, TimeFrameUnit.Minute))

        results = {}

        for symbol in symbols:
            cache_path = self._get_cache_path(symbol, timeframe, start.strftime("%Y%m%d"), end.strftime("%Y%m%d"))

            cached = self._load_from_cache(cache_path)
            if cached is not None:
                results[symbol] = cached
                print(f"  {symbol}: Loaded from cache ({len(cached)} bars)")
                continue

            try:
                request = CryptoBarsRequest(
                    symbol_or_symbols=symbol,
                    timeframe=tf,
                    start=start,
                    end=end
                )

                bars = self.crypto_client.get_crypto_bars(request)
                df = bars.df

                if len(df) > 0:
                    if isinstance(df.index, pd.MultiIndex):
                        df = df.reset_index(level=0, drop=True)

                    df = df.reset_index()
                    df.columns = [c.lower() for c in df.columns]

                    if 'timestamp' in df.columns:
                        df['datetime'] = pd.to_datetime(df['timestamp'])
                        df = df.set_index('datetime')

                    results[symbol] = df
                    self._save_to_cache(df, cache_path)
                    print(f"  {symbol}: Fetched {len(df)} bars")
                else:
                    print(f"  {symbol}: No data returned")

            except Exception as e:
                print(f"  {symbol}: Error - {e}")

        return results

    def fetch_stock_quotes(self, symbols: List[str],
                           days_back: int = 5,
                           start: datetime = None,
                           end: datetime = None) -> Dict[str, pd.DataFrame]:
        """
        Fetch tick-level quote data for HFT backtesting.
        Note: This is a lot of data, use carefully.
        """
        if end is None:
            end = datetime.now()
        if start is None:
            start = end - timedelta(days=days_back)

        results = {}

        for symbol in symbols:
            cache_path = self._get_cache_path(f"{symbol}_quotes", "tick", start.strftime("%Y%m%d"), end.strftime("%Y%m%d"))

            cached = self._load_from_cache(cache_path)
            if cached is not None:
                results[symbol] = cached
                print(f"  {symbol}: Loaded quotes from cache ({len(cached)} ticks)")
                continue

            try:
                request = StockQuotesRequest(
                    symbol_or_symbols=symbol,
                    start=start,
                    end=end
                )

                quotes = self.stock_client.get_stock_quotes(request)
                df = quotes.df

                if len(df) > 0:
                    if isinstance(df.index, pd.MultiIndex):
                        df = df.reset_index(level=0, drop=True)

                    df = df.reset_index()
                    df.columns = [c.lower() for c in df.columns]

                    results[symbol] = df
                    self._save_to_cache(df, cache_path)
                    print(f"  {symbol}: Fetched {len(df)} quotes")

            except Exception as e:
                print(f"  {symbol}: Error - {e}")

        return results

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical indicators to price data for backtesting.
        """
        df = df.copy()

        # Ensure we have required columns
        if 'close' not in df.columns:
            return df

        close = df['close']
        high = df['high'] if 'high' in df.columns else close
        low = df['low'] if 'low' in df.columns else close
        volume = df['volume'] if 'volume' in df.columns else pd.Series(1, index=df.index)

        # Moving averages
        df['sma_5'] = close.rolling(5).mean()
        df['sma_10'] = close.rolling(10).mean()
        df['sma_20'] = close.rolling(20).mean()
        df['sma_50'] = close.rolling(50).mean()

        df['ema_5'] = close.ewm(span=5).mean()
        df['ema_10'] = close.ewm(span=10).mean()
        df['ema_20'] = close.ewm(span=20).mean()

        # RSI
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))

        # MACD
        ema12 = close.ewm(span=12).mean()
        ema26 = close.ewm(span=26).mean()
        df['macd'] = ema12 - ema26
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']

        # Bollinger Bands
        df['bb_mid'] = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        df['bb_upper'] = df['bb_mid'] + 2 * bb_std
        df['bb_lower'] = df['bb_mid'] - 2 * bb_std
        df['bb_pct'] = (close - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)

        # ATR
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df['atr'] = tr.rolling(14).mean()
        df['atr_pct'] = df['atr'] / close * 100

        # Volume indicators
        df['volume_sma'] = volume.rolling(20).mean()
        df['volume_ratio'] = volume / (df['volume_sma'] + 1e-10)

        # Price momentum
        df['return_1'] = close.pct_change(1)
        df['return_5'] = close.pct_change(5)
        df['return_10'] = close.pct_change(10)
        df['return_20'] = close.pct_change(20)

        # Volatility
        df['volatility_5'] = df['return_1'].rolling(5).std() * np.sqrt(252)
        df['volatility_20'] = df['return_1'].rolling(20).std() * np.sqrt(252)

        # Order Flow Imbalance proxy (using volume and price)
        df['buying_pressure'] = ((close - low) / (high - low + 1e-10)) * volume
        df['selling_pressure'] = ((high - close) / (high - low + 1e-10)) * volume
        df['ofi'] = (df['buying_pressure'] - df['selling_pressure']).rolling(10).sum()
        df['ofi_zscore'] = (df['ofi'] - df['ofi'].rolling(50).mean()) / (df['ofi'].rolling(50).std() + 1e-10)

        return df


def fetch_all_data_for_optimization(days_back: int = 60) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Fetch all data needed for optimizing all models.

    Returns:
        {
            'crypto_hft': {'BTC/USD': df, 'ETH/USD': df, ...},
            'crypto_swing': {'BTC/USD': df, ...},
            'stock_hft': {'AAPL': df, 'NVDA': df, ...},
            'stock_swing': {'AAPL': df, ...},
        }
    """
    print("=" * 60)
    print("FETCHING DATA FOR OPTIMIZATION")
    print("=" * 60)

    fetcher = DataFetcher()

    # Crypto symbols
    crypto_symbols = ['BTC/USD', 'ETH/USD', 'SOL/USD', 'AVAX/USD']

    # Stock symbols (high liquidity for HFT)
    hft_stocks = ['AAPL', 'NVDA', 'AMD', 'TSLA', 'MSFT', 'GOOGL', 'META', 'AMZN']
    swing_stocks = ['AAPL', 'NVDA', 'AMD', 'TSLA', 'MSFT', 'GOOGL', 'META', 'AMZN',
                    'SPY', 'QQQ', 'IWM']

    data = {}

    # Crypto HFT (1-minute data)
    print("\nFetching Crypto HFT data (1Min)...")
    crypto_1m = fetcher.fetch_crypto_bars(crypto_symbols, "1Min", days_back=min(days_back, 7))
    for symbol, df in crypto_1m.items():
        crypto_1m[symbol] = fetcher.add_technical_indicators(df)
    data['crypto_hft'] = crypto_1m

    # Crypto Swing (1-hour data)
    print("\nFetching Crypto Swing data (1Hour)...")
    crypto_1h = fetcher.fetch_crypto_bars(crypto_symbols, "1Hour", days_back=days_back)
    for symbol, df in crypto_1h.items():
        crypto_1h[symbol] = fetcher.add_technical_indicators(df)
    data['crypto_swing'] = crypto_1h

    # Stock HFT (1-minute data)
    print("\nFetching Stock HFT data (1Min)...")
    stock_1m = fetcher.fetch_stock_bars(hft_stocks, "1Min", days_back=min(days_back, 5))
    for symbol, df in stock_1m.items():
        stock_1m[symbol] = fetcher.add_technical_indicators(df)
    data['stock_hft'] = stock_1m

    # Stock Swing (1-hour data)
    print("\nFetching Stock Swing data (1Hour)...")
    stock_1h = fetcher.fetch_stock_bars(swing_stocks, "1Hour", days_back=days_back)
    for symbol, df in stock_1h.items():
        stock_1h[symbol] = fetcher.add_technical_indicators(df)
    data['stock_swing'] = stock_1h

    # Stock daily (for options)
    print("\nFetching Stock Daily data (for options)...")
    stock_1d = fetcher.fetch_stock_bars(swing_stocks, "1Day", days_back=days_back * 2)
    for symbol, df in stock_1d.items():
        stock_1d[symbol] = fetcher.add_technical_indicators(df)
    data['stock_daily'] = stock_1d

    print("\n" + "=" * 60)
    print("DATA FETCH COMPLETE")
    print("=" * 60)

    for key, datasets in data.items():
        print(f"\n{key}:")
        for symbol, df in datasets.items():
            print(f"  {symbol}: {len(df)} bars")

    return data


if __name__ == "__main__":
    data = fetch_all_data_for_optimization(days_back=30)
