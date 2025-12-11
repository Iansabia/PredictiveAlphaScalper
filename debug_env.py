#!/usr/bin/env python3
"""Debug environment variable loading"""
import os
from dotenv import load_dotenv
from pathlib import Path

# Check .env file location
env_path = Path('.env')
print(f"Current working directory: {os.getcwd()}")
print(f".env file exists: {env_path.exists()}")
print(f".env file path: {env_path.absolute()}")
print()

# Load .env
load_dotenv()

# Check what was loaded
api_key = os.getenv('ALPACA_API_KEY')
secret_key = os.getenv('ALPACA_SECRET_KEY')
paper = os.getenv('ALPACA_PAPER')

print("Environment Variables After Loading:")
print(f"ALPACA_API_KEY: {api_key[:20] if api_key else 'NOT SET'}..." if api_key else "ALPACA_API_KEY: NOT SET")
print(f"ALPACA_SECRET_KEY: {secret_key[:20] if secret_key else 'NOT SET'}..." if secret_key else "ALPACA_SECRET_KEY: NOT SET")
print(f"ALPACA_PAPER: {paper}")
print()

# Check key format
if api_key:
    print(f"API Key length: {len(api_key)}")
    print(f"API Key starts with: {api_key[:2]}")
    print(f"Expected format: PK... (for paper) or AK... (for live)")
    print()

    # Paper keys start with PK, live keys start with AK
    if api_key.startswith('PK'):
        print("✓ API Key is for PAPER trading")
        if paper != 'true':
            print("⚠️  WARNING: Paper key but ALPACA_PAPER != 'true'")
    elif api_key.startswith('AK'):
        print("✓ API Key is for LIVE trading")
        if paper == 'true':
            print("⚠️  WARNING: Live key but ALPACA_PAPER = 'true'")
    else:
        print("⚠️  WARNING: API Key format unexpected")

if secret_key:
    print(f"\nSecret Key length: {len(secret_key)}")

# Now test with Alpaca
print("\n" + "="*60)
print("Testing Alpaca Connection...")
print("="*60)

try:
    from alpaca.trading.client import TradingClient

    paper_mode = paper == 'true' if paper else True
    print(f"Connecting with paper={paper_mode}")

    client = TradingClient(api_key, secret_key, paper=paper_mode)
    account = client.get_account()

    print(f"\n✓ SUCCESS!")
    print(f"Account Number: {account.account_number}")
    print(f"Account Status: {account.status}")
    print(f"Equity: ${account.equity}")

except Exception as e:
    print(f"\n✗ FAILED: {e}")
    print("\nPossible issues:")
    print("1. API keys are invalid/expired")
    print("2. Key type (paper/live) doesn't match ALPACA_PAPER setting")
    print("3. Keys don't have proper permissions")
    print("\nTo fix:")
    print("- Go to https://app.alpaca.markets/paper/dashboard/overview")
    print("- Generate new Paper Trading API keys")
    print("- Make sure to enable 'Data API' permissions")
    print("- Update your .env file")
