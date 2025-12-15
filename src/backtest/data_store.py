"""
Options Data Store
==================

Efficient storage and retrieval of historical options data using Parquet.

Features:
- Partitioned storage by date and underlying
- Fast columnar reads for specific fields
- Iterator interface for event-driven backtesting
- Point-in-time chain snapshots
"""

import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Iterator, Tuple, Generator
from dataclasses import dataclass
from loguru import logger

from .options_parser import OptionsChainParser, ParsedOptionTick


@dataclass
class ChainSnapshot:
    """Point-in-time snapshot of the options chain."""
    timestamp: datetime
    underlying: str
    underlying_price: float
    options: Dict[str, ParsedOptionTick]

    def get_calls(self) -> Dict[str, ParsedOptionTick]:
        """Get all call options."""
        return {s: t for s, t in self.options.items() if t.option_type == 'call'}

    def get_puts(self) -> Dict[str, ParsedOptionTick]:
        """Get all put options."""
        return {s: t for s, t in self.options.items() if t.option_type == 'put'}

    def get_by_expiry(self, expiry: datetime) -> Dict[str, ParsedOptionTick]:
        """Get options for a specific expiry."""
        return {s: t for s, t in self.options.items() if t.expiry == expiry}

    def get_atm_strike(self) -> float:
        """Get the ATM strike (closest to underlying price)."""
        strikes = set(t.strike for t in self.options.values())
        if not strikes:
            return 0
        return min(strikes, key=lambda x: abs(x - self.underlying_price))

    def get_atm_straddle(self, expiry: Optional[datetime] = None) -> Optional[Tuple[ParsedOptionTick, ParsedOptionTick]]:
        """Get ATM call and put for straddle."""
        atm_strike = self.get_atm_strike()
        if atm_strike == 0:
            return None

        atm_call = None
        atm_put = None

        for tick in self.options.values():
            if tick.strike != atm_strike:
                continue
            if expiry is not None and tick.expiry != expiry:
                continue

            if tick.option_type == 'call' and (atm_call is None or tick.expiry < atm_call.expiry):
                atm_call = tick
            elif tick.option_type == 'put' and (atm_put is None or tick.expiry < atm_put.expiry):
                atm_put = tick

        if atm_call and atm_put:
            return (atm_call, atm_put)
        return None


class OptionsDataStore:
    """
    High-performance storage and retrieval of options data.

    Storage format:
    - Parquet files partitioned by date and underlying
    - Index: (timestamp, symbol) for fast lookups
    - Compression: snappy for balance of speed/size

    Usage:
        store = OptionsDataStore()
        store.store_daily_data(date(2024, 1, 1), df, 'BTC')

        # Load range
        df = store.load_date_range(date(2024, 1, 1), date(2024, 1, 31), 'BTC')

        # Iterate for backtesting
        for snapshot in store.iterate_snapshots(start, end, 'BTC', interval_seconds=60):
            process_snapshot(snapshot)
    """

    def __init__(self, cache_dir: str = None):
        """
        Initialize the data store.

        Args:
            cache_dir: Directory for data storage (default: data_cache/tardis)
        """
        if cache_dir is None:
            project_root = Path(__file__).parent.parent.parent
            cache_dir = project_root / "data_cache" / "tardis"

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.parser = OptionsChainParser()

        # In-memory cache for frequently accessed data
        self._df_cache: Dict[str, pd.DataFrame] = {}
        self._max_cache_size = 10  # Max days to cache

        logger.info(f"OptionsDataStore initialized. Path: {self.cache_dir}")

    def _get_file_path(self, d: date, underlying: str) -> Path:
        """Get file path for a specific date/underlying."""
        underlying_dir = self.cache_dir / underlying.upper()
        underlying_dir.mkdir(parents=True, exist_ok=True)
        return underlying_dir / f"{d.isoformat()}.parquet"

    def has_data(self, d: date, underlying: str) -> bool:
        """Check if data exists for a date."""
        return self._get_file_path(d, underlying).exists()

    def get_available_dates(self, underlying: str) -> List[date]:
        """Get list of dates with available data."""
        underlying_dir = self.cache_dir / underlying.upper()
        if not underlying_dir.exists():
            return []

        dates = []
        for f in underlying_dir.glob("*.parquet"):
            try:
                d = date.fromisoformat(f.stem)
                dates.append(d)
            except ValueError:
                continue

        return sorted(dates)

    def store_daily_data(self, d: date, df: pd.DataFrame, underlying: str):
        """
        Store a day's data to Parquet.

        Args:
            d: Date
            df: DataFrame with options data
            underlying: BTC or ETH
        """
        file_path = self._get_file_path(d, underlying)

        # Ensure timestamp column
        if 'timestamp' not in df.columns:
            if 'exchange_timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['exchange_timestamp'], unit='us')

        # Sort by timestamp for efficient iteration
        df = df.sort_values('timestamp').reset_index(drop=True)

        # Save with snappy compression
        df.to_parquet(file_path, compression='snappy', index=False)

        # Invalidate cache
        cache_key = f"{underlying}_{d.isoformat()}"
        if cache_key in self._df_cache:
            del self._df_cache[cache_key]

        logger.debug(f"Stored {len(df)} rows for {underlying} {d}")

    def load_date(self, d: date, underlying: str) -> pd.DataFrame:
        """Load data for a single date."""
        cache_key = f"{underlying}_{d.isoformat()}"

        # Check cache
        if cache_key in self._df_cache:
            return self._df_cache[cache_key]

        file_path = self._get_file_path(d, underlying)
        if not file_path.exists():
            return pd.DataFrame()

        df = pd.read_parquet(file_path)

        # Ensure timestamp is datetime
        if 'timestamp' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Cache management
        if len(self._df_cache) >= self._max_cache_size:
            # Remove oldest entry
            oldest = next(iter(self._df_cache))
            del self._df_cache[oldest]

        self._df_cache[cache_key] = df
        return df

    def load_date_range(
        self,
        start: date,
        end: date,
        underlying: str,
        columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Load data for a date range.

        Args:
            start: Start date
            end: End date
            underlying: BTC or ETH
            columns: Optional list of columns to load (for memory efficiency)

        Returns:
            Combined DataFrame
        """
        dfs = []
        current = start

        while current <= end:
            file_path = self._get_file_path(current, underlying)
            if file_path.exists():
                if columns:
                    df = pd.read_parquet(file_path, columns=columns)
                else:
                    df = pd.read_parquet(file_path)
                dfs.append(df)
            current += timedelta(days=1)

        if not dfs:
            return pd.DataFrame()

        df = pd.concat(dfs, ignore_index=True)

        # Ensure timestamp is datetime
        if 'timestamp' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'])

        return df.sort_values('timestamp').reset_index(drop=True)

    def get_underlying_prices(
        self,
        start: date,
        end: date,
        underlying: str
    ) -> pd.Series:
        """
        Get underlying index prices for a date range.

        Returns:
            Series with timestamp index and underlying prices
        """
        df = self.load_date_range(start, end, underlying, columns=['timestamp', 'index_price', 'underlying_price'])

        # Use index_price or underlying_price
        price_col = 'index_price' if 'index_price' in df.columns else 'underlying_price'
        if price_col not in df.columns:
            return pd.Series(dtype=float)

        # Get unique timestamps with their prices
        prices = df.groupby('timestamp')[price_col].first()
        return prices

    def iterate_timestamps(
        self,
        start: date,
        end: date,
        underlying: str,
        interval_seconds: int = 60
    ) -> Generator[datetime, None, None]:
        """
        Generate timestamps at regular intervals within the data range.

        Args:
            start: Start date
            end: End date
            underlying: BTC or ETH
            interval_seconds: Seconds between timestamps

        Yields:
            Timestamps at regular intervals
        """
        # Load all timestamps
        df = self.load_date_range(start, end, underlying, columns=['timestamp'])
        if df.empty:
            return

        timestamps = df['timestamp'].unique()
        timestamps = pd.to_datetime(timestamps)
        timestamps = sorted(timestamps)

        if not timestamps:
            return

        # Generate at intervals
        current = timestamps[0]
        end_time = timestamps[-1]
        interval = timedelta(seconds=interval_seconds)

        while current <= end_time:
            yield current
            current += interval

    def get_chain_at_timestamp(
        self,
        timestamp: datetime,
        underlying: str,
        lookback_seconds: int = 60
    ) -> Dict[str, ParsedOptionTick]:
        """
        Get options chain snapshot at a specific timestamp.

        Args:
            timestamp: Point in time
            underlying: BTC or ETH
            lookback_seconds: How far back to look for latest quotes

        Returns:
            Dict mapping symbol to ParsedOptionTick
        """
        d = timestamp.date()
        df = self.load_date(d, underlying)

        if df.empty:
            return {}

        # Filter to lookback window
        window_start = timestamp - timedelta(seconds=lookback_seconds)
        mask = (df['timestamp'] >= window_start) & (df['timestamp'] <= timestamp)
        window_df = df[mask]

        if window_df.empty:
            return {}

        # Parse into ticks
        ticks = self.parser.parse_dataframe(window_df)

        # Build snapshot (keep most recent per symbol)
        return self.parser.build_chain_snapshot(ticks, timestamp)

    def iterate_snapshots(
        self,
        start: date,
        end: date,
        underlying: str,
        interval_seconds: int = 60,
        min_options: int = 10
    ) -> Generator[ChainSnapshot, None, None]:
        """
        Iterate through chain snapshots for backtesting.

        Args:
            start: Start date
            end: End date
            underlying: BTC or ETH
            interval_seconds: Seconds between snapshots
            min_options: Minimum options required per snapshot

        Yields:
            ChainSnapshot objects at regular intervals
        """
        logger.info(f"Iterating {underlying} from {start} to {end} at {interval_seconds}s intervals")

        # Load data day by day to manage memory
        current_date = start

        while current_date <= end:
            df = self.load_date(current_date, underlying)

            if df.empty:
                current_date += timedelta(days=1)
                continue

            # Get unique timestamps
            timestamps = pd.to_datetime(df['timestamp'].unique())
            timestamps = sorted(timestamps)

            if not timestamps:
                current_date += timedelta(days=1)
                continue

            # Iterate at intervals
            current_time = timestamps[0]
            day_end = timestamps[-1]
            interval = timedelta(seconds=interval_seconds)

            while current_time <= day_end:
                chain = self.get_chain_at_timestamp(current_time, underlying)

                if len(chain) >= min_options:
                    # Get underlying price
                    underlying_price = 0.0
                    for tick in chain.values():
                        if tick.underlying_price > 0:
                            underlying_price = tick.underlying_price
                            break

                    snapshot = ChainSnapshot(
                        timestamp=current_time,
                        underlying=underlying,
                        underlying_price=underlying_price,
                        options=chain
                    )

                    yield snapshot

                current_time += interval

            current_date += timedelta(days=1)

    def get_iv_timeseries(
        self,
        symbol: str,
        start: date,
        end: date,
        underlying: str
    ) -> pd.DataFrame:
        """
        Get IV time series for a specific option.

        Returns:
            DataFrame with timestamp, mark_iv, bid, ask columns
        """
        df = self.load_date_range(start, end, underlying)

        if df.empty:
            return pd.DataFrame()

        # Filter for symbol
        mask = df['symbol'] == symbol
        option_df = df[mask][['timestamp', 'mark_iv', 'best_bid_price', 'best_ask_price', 'mark_price']]

        return option_df.sort_values('timestamp').reset_index(drop=True)

    def get_statistics(self, underlying: str) -> Dict:
        """Get statistics about stored data."""
        dates = self.get_available_dates(underlying)

        if not dates:
            return {'underlying': underlying, 'days': 0}

        total_rows = 0
        for d in dates:
            df = self.load_date(d, underlying)
            total_rows += len(df)

        return {
            'underlying': underlying,
            'days': len(dates),
            'first_date': dates[0].isoformat(),
            'last_date': dates[-1].isoformat(),
            'total_rows': total_rows,
            'avg_rows_per_day': total_rows // len(dates) if dates else 0
        }
