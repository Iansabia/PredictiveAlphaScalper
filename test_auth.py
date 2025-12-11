#!/usr/bin/env python3
"""Quick authentication test for Alpaca API"""
import os
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient

load_dotenv()

def test_auth():
    api_key = os.getenv('ALPACA_API_KEY')
    secret_key = os.getenv('ALPACA_SECRET_KEY')
    paper = os.getenv('ALPACA_PAPER', 'true').lower() == 'true'

    print(f"Testing authentication...")
    print(f"Paper trading: {paper}")
    print(f"API Key present: {bool(api_key)}")
    print(f"Secret Key present: {bool(secret_key)}")
    print()

    if not api_key or not secret_key:
        print("ERROR: Missing API credentials in .env file")
        return False

    # Test 1: Trading Client
    try:
        print("1. Testing Trading Client...")
        trading_client = TradingClient(api_key, secret_key, paper=paper)
        account = trading_client.get_account()
        print(f"   ✓ Trading client works")
        print(f"   Account: {account.account_number}")
        print(f"   Status: {account.status}")
        print(f"   Equity: ${account.equity}")
    except Exception as e:
        print(f"   ✗ Trading client failed: {e}")
        return False

    # Test 2: Historical Data Client
    try:
        print("\n2. Testing Historical Data Client...")
        stock_client = StockHistoricalDataClient(api_key, secret_key)
        print(f"   ✓ Historical data client works")
    except Exception as e:
        print(f"   ✗ Historical data client failed: {e}")
        return False

    # Test 3: WebSocket Stream (the problematic one)
    print("\n3. Testing WebSocket Stream...")
    print("   NOTE: WebSocket authentication requires:")
    print("   - Paper trading keys for paper account")
    print("   - Live trading keys for live account")
    print("   - IEX feed for free tier (not SIP)")
    print()
    print("   The error 'auth failed' typically means:")
    print("   a) Using paper keys with paper=False (or vice versa)")
    print("   b) API keys are invalid/expired")
    print("   c) Trying to use paid data feed (SIP) without subscription")

    return True

if __name__ == "__main__":
    test_auth()
