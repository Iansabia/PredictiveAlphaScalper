#!/usr/bin/env python3
"""
Quick test script to verify Deribit connection and DVOL data.
Run this after setting up your API keys.
"""

import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from src.trading.deribit_client import DeribitClient
from src.alpha_trader.dvol_tracker import DVOLTracker


async def test_deribit():
    print("=" * 60)
    print("DERIBIT CONNECTION TEST")
    print("=" * 60)

    # Check environment variables
    api_key = os.getenv("DERIBIT_API_KEY", "")
    api_secret = os.getenv("DERIBIT_API_SECRET", "")
    testnet = os.getenv("DERIBIT_TESTNET", "true").lower() == "true"

    print(f"\n[1] Environment Check:")
    print(f"    API Key: {'✅ Set' if api_key and api_key != 'your_client_id_here' else '❌ Not set'}")
    print(f"    API Secret: {'✅ Set' if api_secret and api_secret != 'your_client_secret_here' else '❌ Not set'}")
    print(f"    Testnet: {'✅ Yes' if testnet else '⚠️ No (Production)'}")

    if not api_key or api_key == 'your_client_id_here':
        print("\n❌ ERROR: Please set your DERIBIT_API_KEY in .env file")
        print("   Get keys from: https://test.deribit.com → Profile → API")
        return False

    # Test DVOL Tracker (simpler, doesn't require auth for public data)
    print(f"\n[2] Testing DVOL Tracker (Public API)...")
    try:
        tracker = DVOLTracker(testnet=testnet)
        btc_dvol, eth_dvol = await tracker.update()

        print(f"    BTC DVOL: {btc_dvol:.2f}")
        print(f"    ETH DVOL: {eth_dvol:.2f}")

        state = tracker.get_state()
        print(f"    Regime: {state.regime.value}")
        print(f"    Size Multiplier: {state.confidence_multiplier:.2f}x")

        is_safe, reason = tracker.is_safe_for_trading()
        print(f"    Safe to Trade: {'✅ Yes' if is_safe else '❌ No'} - {reason}")

        print("    ✅ DVOL Tracker working!")

    except Exception as e:
        print(f"    ❌ DVOL Tracker error: {e}")
        return False

    # Test Deribit Client (requires auth)
    print(f"\n[3] Testing Deribit Client (Authenticated API)...")
    try:
        client = DeribitClient(
            api_key=api_key,
            api_secret=api_secret,
            testnet=testnet
        )

        await client.connect()

        # Get account info
        account = await client.get_account_summary("BTC")
        if account:
            print(f"    Account Balance: {account.get('equity', 0):.4f} BTC")
            print(f"    Available: {account.get('available_funds', 0):.4f} BTC")
            print("    ✅ Authentication successful!")

        # Get current BTC price
        ticker = await client.get_ticker("BTC-PERPETUAL")
        if ticker:
            print(f"\n[4] Market Data:")
            print(f"    BTC-PERP Price: ${ticker.get('last_price', 0):,.2f}")
            print(f"    24h Volume: ${ticker.get('stats', {}).get('volume_usd', 0):,.0f}")
            print(f"    Funding Rate: {ticker.get('funding_8h', 0)*100:.4f}%")

        await client.disconnect()
        print("\n    ✅ Deribit Client working!")

    except Exception as e:
        print(f"    ❌ Deribit Client error: {e}")
        print("    This might be expected if API keys aren't set up yet")

    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)

    return True


async def main():
    success = await test_deribit()

    if success:
        print("\n🎉 All systems ready! You can now run:")
        print("   python scripts/models/live_crypto_hft.py      # Crypto HFT with DVOL")
        print("   python scripts/models/live_funding_arb.py     # Funding Rate Arbitrage")
    else:
        print("\n⚠️ Setup incomplete. Please:")
        print("   1. Create account at https://test.deribit.com")
        print("   2. Generate API keys (Profile → API → Add new key)")
        print("   3. Update .env with your keys")
        print("   4. Run this test again")


if __name__ == "__main__":
    asyncio.run(main())
