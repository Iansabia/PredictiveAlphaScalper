#!/usr/bin/env python3
"""
Download Historical Options Data from Tardis.dev
=================================================

Downloads Deribit options chain data from Tardis.dev for backtesting.

Usage:
    # Download recent data
    python scripts/backtest/download_tardis_data.py --days 30

    # Download specific date range
    python scripts/backtest/download_tardis_data.py --start 2024-01-01 --end 2024-06-30

    # Download both BTC and ETH
    python scripts/backtest/download_tardis_data.py --underlying BTC ETH --days 7

Requirements:
    - TARDIS_API_KEY environment variable (get from tardis.dev)
"""

import os
import sys
import asyncio
import argparse
from datetime import date, timedelta
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger
from src.backtest import TardisDownloader


async def main():
    parser = argparse.ArgumentParser(
        description='Download Deribit options data from Tardis.dev'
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
        '--days',
        type=int,
        default=7,
        help='Number of days to download from today (default: 7)'
    )
    parser.add_argument(
        '--underlying',
        nargs='+',
        default=['BTC'],
        help='Underlying(s) to download (default: BTC)'
    )
    parser.add_argument(
        '--api-key',
        type=str,
        help='Tardis API key (or set TARDIS_API_KEY env var)'
    )
    parser.add_argument(
        '--cache-dir',
        type=str,
        default='data_cache/tardis',
        help='Cache directory (default: data_cache/tardis)'
    )
    parser.add_argument(
        '--max-concurrent',
        type=int,
        default=3,
        help='Max concurrent downloads (default: 3)'
    )

    args = parser.parse_args()

    # Get API key
    api_key = args.api_key or os.environ.get('TARDIS_API_KEY')
    if not api_key:
        logger.error("No API key provided. Set TARDIS_API_KEY env var or use --api-key")
        sys.exit(1)

    # Determine date range
    if args.start and args.end:
        start_date = date.fromisoformat(args.start)
        end_date = date.fromisoformat(args.end)
    else:
        end_date = date.today() - timedelta(days=1)  # Yesterday
        start_date = end_date - timedelta(days=args.days - 1)

    logger.info(f"Download range: {start_date} to {end_date}")
    logger.info(f"Underlyings: {args.underlying}")

    # Create downloader
    downloader = TardisDownloader(
        api_key=api_key,
        cache_dir=args.cache_dir,
        max_concurrent_downloads=args.max_concurrent
    )

    # Download each underlying
    for underlying in args.underlying:
        logger.info(f"\n{'='*50}")
        logger.info(f"Downloading {underlying} options data...")
        logger.info(f"{'='*50}")

        try:
            result = await downloader.download_date_range(
                start_date=start_date,
                end_date=end_date,
                underlying=underlying
            )

            logger.info(f"\nDownload complete for {underlying}:")
            logger.info(f"  Successful: {result['successful']} days")
            logger.info(f"  Cached:     {result['cached']} days")
            logger.info(f"  Failed:     {result['failed']} days")
            logger.info(f"  Total size: {result['total_size_mb']:.1f} MB")

        except Exception as e:
            logger.error(f"Download failed for {underlying}: {e}")

    # Show cache summary
    logger.info(f"\n{'='*50}")
    logger.info("Cache Summary")
    logger.info(f"{'='*50}")

    for underlying in args.underlying:
        available = downloader.get_available_dates(underlying)
        if available:
            logger.info(f"{underlying}: {len(available)} days cached")
            logger.info(f"  Range: {min(available)} to {max(available)}")


if __name__ == '__main__':
    asyncio.run(main())
