"""
Deribit Historical Data Downloader
==================================

Downloads historical options data directly from Deribit's free public API.

No API key required! Uses:
- history.deribit.com for historical trades
- www.deribit.com for current chain snapshots

Features:
- Download historical trades by date range
- Get current options chain with Greeks
- Build historical chain snapshots
- Save to Parquet for fast retrieval

Usage:
    downloader = DeribitDownloader()

    # Download historical trades
    await downloader.download_trades(
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 31),
        underlying='BTC'
    )

    # Get current chain snapshot
    chain = await downloader.get_current_chain('BTC')
"""

import asyncio
import aiohttp
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta, timezone
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from dataclasses import dataclass
import json
import time
from loguru import logger


@dataclass
class DeribitDownloaderConfig:
    """Configuration for Deribit downloader."""
    cache_dir: str = "data_cache/deribit"
    history_base_url: str = "https://history.deribit.com/api/v2"
    live_base_url: str = "https://www.deribit.com/api/v2"
    max_concurrent: int = 5
    rate_limit_delay: float = 0.15  # Seconds between requests (Deribit allows ~10/sec)
    batch_size: int = 10000  # Max trades per request


class DeribitDownloader:
    """
    Downloads historical options data from Deribit's free public API.

    Uses two endpoints:
    1. history.deribit.com - Historical trades (all time)
    2. www.deribit.com - Current chain snapshots with Greeks
    """

    def __init__(self, config: DeribitDownloaderConfig = None):
        self.config = config or DeribitDownloaderConfig()
        self.cache_dir = Path(self.config.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._session: Optional[aiohttp.ClientSession] = None
        self._last_request_time = 0

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def _rate_limit(self):
        """Apply rate limiting."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.config.rate_limit_delay:
            await asyncio.sleep(self.config.rate_limit_delay - elapsed)
        self._last_request_time = time.time()

    async def _request(self, base_url: str, endpoint: str, params: dict) -> dict:
        """Make API request with rate limiting."""
        await self._rate_limit()

        session = await self._get_session()
        url = f"{base_url}/{endpoint}"

        try:
            async with session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    if data.get('result'):
                        return data['result']
                    return data
                else:
                    logger.warning(f"Request failed: {response.status} - {url}")
                    return {}
        except Exception as e:
            logger.error(f"Request error: {e}")
            return {}

    async def close(self):
        """Close the session."""
        if self._session and not self._session.closed:
            await self._session.close()

    # ==================== HISTORICAL TRADES ====================

    async def download_trades(
        self,
        start_date: date,
        end_date: date,
        underlying: str = 'BTC',
        kind: str = 'option'
    ) -> Dict[str, Any]:
        """
        Download historical trades from Deribit.

        Args:
            start_date: Start date
            end_date: End date
            underlying: BTC or ETH
            kind: 'option', 'future', or 'any'

        Returns:
            Dict with download statistics
        """
        logger.info(f"Downloading {underlying} {kind} trades: {start_date} to {end_date}")

        # Create directory for this underlying
        underlying_dir = self.cache_dir / underlying / "trades"
        underlying_dir.mkdir(parents=True, exist_ok=True)

        total_trades = 0
        current_date = start_date

        while current_date <= end_date:
            # Check if already downloaded
            date_file = underlying_dir / f"{current_date}.parquet"
            if date_file.exists():
                logger.debug(f"Skipping {current_date} (cached)")
                current_date += timedelta(days=1)
                continue

            # Download day's trades
            trades = await self._download_day_trades(
                current_date, underlying, kind
            )

            if trades:
                df = pd.DataFrame(trades)
                df.to_parquet(date_file)
                total_trades += len(trades)
                logger.info(f"Downloaded {current_date}: {len(trades)} trades")
            else:
                logger.debug(f"No trades for {current_date}")

            current_date += timedelta(days=1)

        return {
            'start_date': start_date,
            'end_date': end_date,
            'total_trades': total_trades,
            'underlying': underlying
        }

    async def _download_day_trades(
        self,
        target_date: date,
        underlying: str,
        kind: str
    ) -> List[dict]:
        """Download all trades for a single day."""

        # Convert to timestamps (UTC)
        start_ts = int(datetime.combine(
            target_date, datetime.min.time()
        ).replace(tzinfo=timezone.utc).timestamp() * 1000)

        end_ts = int(datetime.combine(
            target_date, datetime.max.time()
        ).replace(tzinfo=timezone.utc).timestamp() * 1000)

        all_trades = []
        has_more = True

        while has_more:
            params = {
                'currency': underlying,
                'kind': kind,
                'start_timestamp': start_ts,
                'end_timestamp': end_ts,
                'count': self.config.batch_size,
                'sorting': 'asc'
            }

            result = await self._request(
                self.config.history_base_url,
                'public/get_last_trades_by_currency_and_time',
                params
            )

            if not result or 'trades' not in result:
                break

            trades = result['trades']
            if not trades:
                break

            all_trades.extend(trades)

            # Check if there are more trades
            has_more = result.get('has_more', False)
            if has_more and trades:
                # Update start timestamp for next batch
                start_ts = trades[-1]['timestamp'] + 1

        return all_trades

    # ==================== CURRENT CHAIN ====================

    async def get_current_chain(
        self,
        underlying: str = 'BTC',
        include_greeks: bool = True
    ) -> pd.DataFrame:
        """
        Get current options chain with all Greeks.

        Args:
            underlying: BTC or ETH
            include_greeks: Include Greeks in response

        Returns:
            DataFrame with full options chain
        """
        # Get all option instruments
        instruments = await self._get_instruments(underlying, 'option')
        if not instruments:
            return pd.DataFrame()

        logger.info(f"Found {len(instruments)} {underlying} options")

        # Get ticker data for each instrument SEQUENTIALLY to avoid rate limits
        chain_data = []

        for i, inst in enumerate(instruments):
            ticker = await self._get_ticker(inst['instrument_name'])
            if ticker:
                row = self._parse_option_ticker(inst, ticker)
                if row:
                    chain_data.append(row)

            if (i + 1) % 50 == 0:
                logger.debug(f"Processed {i+1}/{len(instruments)}")

        df = pd.DataFrame(chain_data)
        return df

    async def _get_instruments(
        self,
        underlying: str,
        kind: str = 'option'
    ) -> List[dict]:
        """Get all active instruments."""
        params = {
            'currency': underlying,
            'kind': kind,
            'expired': 'false'
        }

        result = await self._request(
            self.config.live_base_url,
            'public/get_instruments',
            params
        )

        return result if isinstance(result, list) else []

    async def _get_ticker(self, instrument_name: str) -> dict:
        """Get ticker for an instrument."""
        params = {'instrument_name': instrument_name}

        return await self._request(
            self.config.live_base_url,
            'public/ticker',
            params
        )

    def _parse_option_ticker(self, instrument: dict, ticker: dict) -> Optional[dict]:
        """Parse option instrument and ticker into row."""
        try:
            # Parse instrument name (e.g., BTC-27DEC24-100000-C)
            name = instrument['instrument_name']
            parts = name.split('-')

            if len(parts) < 4:
                return None

            underlying = parts[0]
            expiry_str = parts[1]
            strike = float(parts[2])
            option_type = 'call' if parts[3] == 'C' else 'put'

            # Parse expiry
            try:
                expiry = datetime.strptime(expiry_str, '%d%b%y')
            except ValueError:
                return None

            # Get Greeks from ticker
            greeks = ticker.get('greeks', {})

            return {
                'timestamp': datetime.now(timezone.utc),
                'symbol': name,
                'underlying': underlying,
                'strike': strike,
                'expiry': expiry,
                'option_type': option_type,
                'bid': ticker.get('best_bid_price', 0) or 0,
                'ask': ticker.get('best_ask_price', 0) or 0,
                'bid_size': ticker.get('best_bid_amount', 0) or 0,
                'ask_size': ticker.get('best_ask_amount', 0) or 0,
                'last_price': ticker.get('last_price', 0) or 0,
                'mark_price': ticker.get('mark_price', 0) or 0,
                'index_price': ticker.get('index_price', 0) or 0,
                'underlying_price': ticker.get('underlying_price', 0) or 0,
                'mark_iv': ticker.get('mark_iv', 0) or 0,
                'bid_iv': ticker.get('bid_iv', 0) or 0,
                'ask_iv': ticker.get('ask_iv', 0) or 0,
                'open_interest': ticker.get('open_interest', 0) or 0,
                'volume_24h': ticker.get('stats', {}).get('volume', 0) or 0,
                # Greeks
                'delta': greeks.get('delta', 0) or 0,
                'gamma': greeks.get('gamma', 0) or 0,
                'theta': greeks.get('theta', 0) or 0,
                'vega': greeks.get('vega', 0) or 0,
                'rho': greeks.get('rho', 0) or 0,
            }
        except Exception as e:
            logger.debug(f"Parse error for {instrument.get('instrument_name')}: {e}")
            return None

    # ==================== CHAIN SNAPSHOTS ====================

    async def collect_chain_snapshots(
        self,
        underlying: str = 'BTC',
        duration_hours: float = 24,
        interval_minutes: int = 5,
        output_file: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Collect chain snapshots over time for backtesting.

        This runs continuously, collecting snapshots at regular intervals.
        Use this to build your own historical data.

        Args:
            underlying: BTC or ETH
            duration_hours: How long to collect
            interval_minutes: Minutes between snapshots
            output_file: Optional parquet file to save to

        Returns:
            DataFrame with all collected snapshots
        """
        logger.info(f"Collecting {underlying} chain snapshots for {duration_hours}h")

        end_time = datetime.now() + timedelta(hours=duration_hours)
        all_snapshots = []
        snapshot_count = 0

        while datetime.now() < end_time:
            try:
                # Get current chain
                chain = await self.get_current_chain(underlying)

                if len(chain) > 0:
                    chain['snapshot_id'] = snapshot_count
                    all_snapshots.append(chain)
                    snapshot_count += 1
                    logger.info(f"Snapshot {snapshot_count}: {len(chain)} options")

                    # Save periodically
                    if output_file and snapshot_count % 10 == 0:
                        df = pd.concat(all_snapshots, ignore_index=True)
                        df.to_parquet(output_file)
                        logger.info(f"Saved {len(df)} rows to {output_file}")

            except Exception as e:
                logger.error(f"Snapshot error: {e}")

            # Wait for next interval
            await asyncio.sleep(interval_minutes * 60)

        # Final save
        if all_snapshots:
            df = pd.concat(all_snapshots, ignore_index=True)
            if output_file:
                df.to_parquet(output_file)
            return df

        return pd.DataFrame()

    # ==================== LOAD CACHED DATA ====================

    def load_trades(
        self,
        start_date: date,
        end_date: date,
        underlying: str = 'BTC'
    ) -> pd.DataFrame:
        """Load cached trade data."""
        trades_dir = self.cache_dir / underlying / "trades"

        if not trades_dir.exists():
            logger.warning(f"No cached trades for {underlying}")
            return pd.DataFrame()

        dfs = []
        current = start_date

        while current <= end_date:
            file_path = trades_dir / f"{current}.parquet"
            if file_path.exists():
                dfs.append(pd.read_parquet(file_path))
            current += timedelta(days=1)

        if dfs:
            return pd.concat(dfs, ignore_index=True)
        return pd.DataFrame()

    def get_available_dates(self, underlying: str = 'BTC') -> List[date]:
        """Get list of dates with cached data."""
        trades_dir = self.cache_dir / underlying / "trades"

        if not trades_dir.exists():
            return []

        dates = []
        for f in trades_dir.glob("*.parquet"):
            try:
                d = date.fromisoformat(f.stem)
                dates.append(d)
            except ValueError:
                pass

        return sorted(dates)


# ==================== CLI SCRIPT ====================

async def main():
    """CLI for downloading Deribit data."""
    import argparse

    parser = argparse.ArgumentParser(description='Download Deribit historical data')
    parser.add_argument('--action', choices=['trades', 'chain', 'collect'],
                       default='chain', help='Action to perform')
    parser.add_argument('--underlying', default='BTC', help='Underlying (BTC/ETH)')
    parser.add_argument('--start', type=str, help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, help='End date (YYYY-MM-DD)')
    parser.add_argument('--days', type=int, default=7, help='Days to download')
    parser.add_argument('--output', type=str, help='Output file')
    parser.add_argument('--hours', type=float, default=24, help='Hours to collect')
    parser.add_argument('--interval', type=int, default=5, help='Minutes between snapshots')

    args = parser.parse_args()

    downloader = DeribitDownloader()

    try:
        if args.action == 'trades':
            # Download historical trades
            if args.start and args.end:
                start_date = date.fromisoformat(args.start)
                end_date = date.fromisoformat(args.end)
            else:
                end_date = date.today() - timedelta(days=1)
                start_date = end_date - timedelta(days=args.days - 1)

            result = await downloader.download_trades(
                start_date, end_date, args.underlying
            )
            print(f"Downloaded {result['total_trades']} trades")

        elif args.action == 'chain':
            # Get current chain snapshot
            chain = await downloader.get_current_chain(args.underlying)
            print(f"Retrieved {len(chain)} options")

            if args.output:
                chain.to_parquet(args.output)
                print(f"Saved to {args.output}")
            else:
                print(chain.head(20))

        elif args.action == 'collect':
            # Collect snapshots over time
            output = args.output or f"data_cache/deribit/{args.underlying}_snapshots.parquet"

            df = await downloader.collect_chain_snapshots(
                underlying=args.underlying,
                duration_hours=args.hours,
                interval_minutes=args.interval,
                output_file=output
            )
            print(f"Collected {len(df)} total rows")

    finally:
        await downloader.close()


if __name__ == '__main__':
    asyncio.run(main())
