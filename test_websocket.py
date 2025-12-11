#!/usr/bin/env python3
"""Test WebSocket connection specifically"""
import os
import asyncio
from dotenv import load_dotenv
from alpaca.data.live.stock import StockDataStream
from alpaca.data.enums import DataFeed

load_dotenv(override=True)  # Force use .env file keys

async def test_websocket():
    api_key = os.getenv('ALPACA_API_KEY')
    secret_key = os.getenv('ALPACA_SECRET_KEY')

    print("Testing WebSocket Connection...")
    print(f"API Key: {api_key[:10]}..." if api_key else "Missing")
    print(f"Secret Key: {'*' * 20}" if secret_key else "Missing")
    print()

    if not api_key or not secret_key:
        print("ERROR: Missing credentials")
        return

    # Test with explicit IEX feed (free tier)
    print("1. Initializing StockDataStream with IEX feed...")
    try:
        stream = StockDataStream(
            api_key=api_key,
            secret_key=secret_key,
            feed=DataFeed.IEX  # Explicitly use free tier feed
        )
        print("   ✓ Stream initialized")
    except Exception as e:
        print(f"   ✗ Failed to initialize: {e}")
        return

    # Test subscription
    print("\n2. Testing subscription...")
    async def handler(data):
        print(f"   ✓ Received data: {data}")

    try:
        stream.subscribe_quotes(handler, "SPY")
        print("   ✓ Subscribed to SPY quotes")
    except Exception as e:
        print(f"   ✗ Subscription failed: {e}")
        return

    # Test connection
    print("\n3. Testing WebSocket connection (will timeout after 10s)...")
    print("   This is where the auth error typically occurs...")
    try:
        # Run for 10 seconds to see if auth works
        await asyncio.wait_for(stream._run_forever(), timeout=10.0)
    except asyncio.TimeoutError:
        print("   ✓ Connection successful (timed out as expected)")
    except ValueError as e:
        if "auth failed" in str(e):
            print(f"   ✗ AUTH FAILED: {e}")
            print()
            print("   Possible causes:")
            print("   1. API keys are for LIVE account but using paper trading")
            print("   2. API keys are for PAPER account but using live trading")
            print("   3. API keys are invalid or expired")
            print("   4. API keys don't have data permissions")
            print()
            print("   Solution:")
            print("   - Go to https://app.alpaca.markets/paper/dashboard/overview")
            print("   - Click 'API Keys' in left sidebar")
            print("   - Generate NEW paper trading keys")
            print("   - Update your .env file with new keys")
        else:
            print(f"   ✗ Connection failed: {e}")
    except Exception as e:
        print(f"   ✗ Unexpected error: {e}")

if __name__ == "__main__":
    asyncio.run(test_websocket())
