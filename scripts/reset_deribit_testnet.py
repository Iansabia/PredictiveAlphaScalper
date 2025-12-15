#!/usr/bin/env python3
"""
Reset Deribit Testnet Account
=============================

Closes all positions, cancels all orders, and gets account to a clean state.
Note: Can't actually withdraw on testnet, but this cleans everything up.

Usage:
    python scripts/reset_deribit_testnet.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.trading.deribit_client import DeribitClient
from dotenv import load_dotenv

load_dotenv()


async def reset_account():
    print("=" * 60)
    print("  DERIBIT TESTNET ACCOUNT RESET")
    print("=" * 60)

    client = DeribitClient()

    if not await client.connect():
        print("Failed to connect to Deribit")
        return

    if not client.authenticated:
        print("Not authenticated - check API keys")
        await client.close()
        return

    network = "TESTNET" if client.testnet else "MAINNET"
    print(f"\n  Connected to: {network}")

    if not client.testnet:
        print("\n  ERROR: This script only works on TESTNET!")
        print("  Set DERIBIT_TESTNET=true in .env")
        await client.close()
        return

    # Get account summaries
    for currency in ['BTC', 'ETH']:
        print(f"\n  {currency} Account:")
        account = await client._call('private/get_account_summary', {
            'currency': currency,
            'extended': True
        })
        result = account.get('result', {})
        equity = result.get('equity', 0)
        balance = result.get('balance', 0)
        print(f"    Equity: {equity:.4f} {currency}")
        print(f"    Balance: {balance:.4f} {currency}")

    # Cancel all open orders
    print("\n  Cancelling all open orders...")
    for currency in ['BTC', 'ETH']:
        cancel = await client._call('private/cancel_all_by_currency', {
            'currency': currency
        })
        count = cancel.get('result', 0)
        print(f"    {currency}: Cancelled {count} orders")

    # Close all positions
    print("\n  Closing all positions...")
    for currency in ['BTC', 'ETH']:
        positions = await client._call('private/get_positions', {
            'currency': currency
        })

        for pos in positions.get('result', []):
            instrument = pos.get('instrument_name')
            size = pos.get('size', 0)
            direction = pos.get('direction')

            if size == 0:
                continue

            print(f"    Closing {instrument}: {size} {direction}")

            # Close by doing opposite trade
            if direction == 'buy':
                close = await client._call('private/sell', {
                    'instrument_name': instrument,
                    'amount': abs(size),
                    'type': 'market',
                    'reduce_only': True
                })
            else:
                close = await client._call('private/buy', {
                    'instrument_name': instrument,
                    'amount': abs(size),
                    'type': 'market',
                    'reduce_only': True
                })

            if 'error' in close:
                print(f"      Error: {close['error']}")
            else:
                print(f"      Closed successfully")

    # Final account state
    print("\n  Final Account State:")
    for currency in ['BTC', 'ETH']:
        account = await client._call('private/get_account_summary', {
            'currency': currency
        })
        result = account.get('result', {})
        equity = result.get('equity', 0)
        usd_value = equity * (100000 if currency == 'BTC' else 4000)  # Rough USD
        print(f"    {currency}: {equity:.4f} (~${usd_value:,.0f})")

    print("\n" + "=" * 60)
    print("  ACCOUNT RESET COMPLETE")
    print("=" * 60)
    print("\n  To get a fresh 1 BTC balance:")
    print("  1. Go to https://test.deribit.com")
    print("  2. Create a NEW account with different email")
    print("  3. New accounts get ~10 BTC testnet funds")
    print("  4. Or look for 'Reset Account' in settings")
    print()

    await client.close()


if __name__ == "__main__":
    asyncio.run(reset_account())
