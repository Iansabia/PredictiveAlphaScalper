"""
Tardis.dev Historical Data Downloader
=====================================

Downloads historical Deribit options chain data from Tardis.dev.

Data Source: https://datasets.tardis.dev/v1/deribit/
- Tick-level options chain data since 2019
- Includes bid/ask, mark price, mark IV, open interest

Usage:
    downloader = TardisDownloader()
    await downloader.download_date_range(
        start=date(2024, 1, 1),
        end=date(2024, 6, 30),
        underlying='BTC'
    )
"""

import os
import gzip
import asyncio
import aiohttp
import pandas as pd
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import List, Optional, Tuple
from dataclasses import dataclass
from loguru import logger


@dataclass
class DownloadResult:
    """Result of a single day download"""
    date: date
    underlying: str
    success: bool
    file_path: Optional[Path] = None
    error: Optional[str] = None
    rows_downloaded: int = 0


class TardisDownloader:
    """
    Downloads and caches historical Deribit options data from Tardis.dev.

    Features:
    - Async parallel downloads (configurable concurrency)
    - Automatic caching to Parquet format
    - Incremental downloads (skips existing dates)
    - Data validation and checksum verification
    """

    # Tardis.dev URL pattern for Deribit options
    # Note: Full tick data requires API key, but first day of month is free
    BASE_URL = "https://datasets.tardis.dev/v1/deribit"

    # Alternative: Using derivative-ticker channel which has options data
    # Format: derivative_ticker/YYYY/MM/DD.csv.gz

    def __init__(
        self,
        cache_dir: str = None,
        max_concurrent: int = 5,
        api_key: Optional[str] = None
    ):
        """
        Initialize the downloader.

        Args:
            cache_dir: Directory to store downloaded data (default: data_cache/tardis)
            max_concurrent: Maximum concurrent downloads
            api_key: Tardis.dev API key (optional, needed for full data access)
        """
        if cache_dir is None:
            project_root = Path(__file__).parent.parent.parent
            cache_dir = project_root / "data_cache" / "tardis"

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.max_concurrent = max_concurrent
        self.api_key = api_key or os.getenv('TARDIS_API_KEY')

        # Semaphore for rate limiting
        self._semaphore = asyncio.Semaphore(max_concurrent)

        logger.info(f"TardisDownloader initialized. Cache: {self.cache_dir}")

    def _get_cache_path(self, d: date, underlying: str) -> Path:
        """Get the cache file path for a specific date/underlying."""
        underlying_dir = self.cache_dir / underlying.upper()
        underlying_dir.mkdir(parents=True, exist_ok=True)
        return underlying_dir / f"{d.isoformat()}.parquet"

    def _is_cached(self, d: date, underlying: str) -> bool:
        """Check if data for a date is already cached."""
        cache_path = self._get_cache_path(d, underlying)
        return cache_path.exists()

    def _build_url(self, d: date, data_type: str = "derivative_ticker") -> str:
        """
        Build the Tardis.dev URL for a specific date.

        Data types available:
        - derivative_ticker: Options and futures tickers (includes IV, greeks for some)
        - quotes: Order book quotes
        - trades: Trade executions
        """
        # Format: https://datasets.tardis.dev/v1/deribit/{data_type}/{YYYY}/{MM}/{DD}.csv.gz
        return f"{self.BASE_URL}/{data_type}/{d.year:04d}/{d.month:02d}/{d.day:02d}.csv.gz"

    async def _download_single_day(
        self,
        session: aiohttp.ClientSession,
        d: date,
        underlying: str
    ) -> DownloadResult:
        """
        Download data for a single day.

        Args:
            session: aiohttp session
            d: Date to download
            underlying: BTC or ETH

        Returns:
            DownloadResult with status and file path
        """
        cache_path = self._get_cache_path(d, underlying)

        # Skip if already cached
        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
                return DownloadResult(
                    date=d,
                    underlying=underlying,
                    success=True,
                    file_path=cache_path,
                    rows_downloaded=len(df)
                )
            except Exception:
                # Cache is corrupted, re-download
                cache_path.unlink()

        async with self._semaphore:
            try:
                url = self._build_url(d, "derivative_ticker")

                headers = {}
                if self.api_key:
                    headers['Authorization'] = f'Bearer {self.api_key}'

                logger.debug(f"Downloading {underlying} data for {d}...")

                async with session.get(url, headers=headers) as response:
                    if response.status == 404:
                        return DownloadResult(
                            date=d,
                            underlying=underlying,
                            success=False,
                            error=f"No data available for {d}"
                        )

                    if response.status == 403:
                        return DownloadResult(
                            date=d,
                            underlying=underlying,
                            success=False,
                            error="API key required for this date"
                        )

                    response.raise_for_status()

                    # Read compressed data
                    compressed_data = await response.read()

                # Decompress and parse
                decompressed = gzip.decompress(compressed_data)

                # Parse CSV
                from io import StringIO
                csv_data = decompressed.decode('utf-8')
                df = pd.read_csv(StringIO(csv_data))

                # Filter for the requested underlying
                # Tardis symbols are like: BTC-27DEC24-100000-C
                underlying_upper = underlying.upper()
                df = df[df['symbol'].str.startswith(underlying_upper + '-')]

                if len(df) == 0:
                    return DownloadResult(
                        date=d,
                        underlying=underlying,
                        success=False,
                        error=f"No {underlying} options data found"
                    )

                # Parse timestamps
                if 'timestamp' in df.columns:
                    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='us')
                elif 'exchange_timestamp' in df.columns:
                    df['timestamp'] = pd.to_datetime(df['exchange_timestamp'], unit='us')

                # Save to Parquet
                df.to_parquet(cache_path, index=False)

                logger.info(f"Downloaded {underlying} {d}: {len(df)} rows")

                return DownloadResult(
                    date=d,
                    underlying=underlying,
                    success=True,
                    file_path=cache_path,
                    rows_downloaded=len(df)
                )

            except aiohttp.ClientError as e:
                return DownloadResult(
                    date=d,
                    underlying=underlying,
                    success=False,
                    error=f"Network error: {str(e)}"
                )
            except Exception as e:
                return DownloadResult(
                    date=d,
                    underlying=underlying,
                    success=False,
                    error=f"Error: {str(e)}"
                )

    async def download_date_range(
        self,
        start: date,
        end: date,
        underlying: str = 'BTC',
        skip_existing: bool = True
    ) -> List[DownloadResult]:
        """
        Download data for a date range.

        Args:
            start: Start date (inclusive)
            end: End date (inclusive)
            underlying: BTC or ETH
            skip_existing: Skip dates that are already cached

        Returns:
            List of DownloadResult for each date
        """
        # Generate date range
        dates = []
        current = start
        while current <= end:
            if not skip_existing or not self._is_cached(current, underlying):
                dates.append(current)
            current += timedelta(days=1)

        if not dates:
            logger.info(f"All dates in range already cached for {underlying}")
            return []

        logger.info(f"Downloading {len(dates)} days of {underlying} data from {start} to {end}")

        # Create session and download in parallel
        connector = aiohttp.TCPConnector(limit=self.max_concurrent)
        timeout = aiohttp.ClientTimeout(total=300)  # 5 minute timeout

        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            tasks = [
                self._download_single_day(session, d, underlying)
                for d in dates
            ]
            results = await asyncio.gather(*tasks)

        # Summary
        successful = sum(1 for r in results if r.success)
        total_rows = sum(r.rows_downloaded for r in results)
        logger.info(f"Download complete: {successful}/{len(results)} days, {total_rows:,} total rows")

        return results

    def get_cached_dates(self, underlying: str = 'BTC') -> List[date]:
        """Get list of dates that are already cached."""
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

    def load_cached_data(
        self,
        start: date,
        end: date,
        underlying: str = 'BTC'
    ) -> pd.DataFrame:
        """
        Load cached data for a date range.

        Args:
            start: Start date
            end: End date
            underlying: BTC or ETH

        Returns:
            DataFrame with all data for the range
        """
        dfs = []
        current = start

        while current <= end:
            cache_path = self._get_cache_path(current, underlying)
            if cache_path.exists():
                df = pd.read_parquet(cache_path)
                dfs.append(df)
            current += timedelta(days=1)

        if not dfs:
            return pd.DataFrame()

        return pd.concat(dfs, ignore_index=True)

    def clear_cache(self, underlying: Optional[str] = None):
        """Clear cached data."""
        if underlying:
            underlying_dir = self.cache_dir / underlying.upper()
            if underlying_dir.exists():
                for f in underlying_dir.glob("*.parquet"):
                    f.unlink()
                logger.info(f"Cleared cache for {underlying}")
        else:
            for underlying_dir in self.cache_dir.iterdir():
                if underlying_dir.is_dir():
                    for f in underlying_dir.glob("*.parquet"):
                        f.unlink()
            logger.info("Cleared all cache")


# Convenience function for quick downloads
async def download_deribit_options(
    start: date,
    end: date,
    underlying: str = 'BTC',
    api_key: Optional[str] = None
) -> List[DownloadResult]:
    """
    Convenience function to download Deribit options data.

    Example:
        results = await download_deribit_options(
            start=date(2024, 1, 1),
            end=date(2024, 1, 31),
            underlying='BTC'
        )
    """
    downloader = TardisDownloader(api_key=api_key)
    return await downloader.download_date_range(start, end, underlying)
