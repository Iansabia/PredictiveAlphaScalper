#!/usr/bin/env python3
"""Verify API keys directly with Alpaca"""
import os
import requests
from dotenv import load_dotenv

# Force override shell environment with .env file
load_dotenv(override=True)

api_key = os.getenv('ALPACA_API_KEY')
secret_key = os.getenv('ALPACA_SECRET_KEY')

# Test different Alpaca endpoints
print("Testing Alpaca API Keys...")
print(f"API Key: {api_key[:20]}..." if api_key else "Missing")
print()

# Paper trading base URL
base_url = "https://paper-api.alpaca.markets"

headers = {
    "APCA-API-KEY-ID": api_key,
    "APCA-API-SECRET-KEY": secret_key,
}

print("1. Testing Account Endpoint (Trading API)...")
try:
    response = requests.get(f"{base_url}/v2/account", headers=headers)
    print(f"   Status Code: {response.status_code}")

    if response.status_code == 200:
        print(f"   ✓ Trading API works!")
        data = response.json()
        print(f"   Account: {data.get('account_number', 'N/A')}")
        print(f"   Status: {data.get('status', 'N/A')}")
    elif response.status_code == 401:
        print(f"   ✗ Unauthorized - Keys are INVALID")
        print(f"   Response: {response.text}")
    elif response.status_code == 403:
        print(f"   ✗ Forbidden - Keys lack permissions")
        print(f"   Response: {response.text}")
    else:
        print(f"   ✗ Error: {response.text}")
except Exception as e:
    print(f"   ✗ Exception: {e}")

print("\n2. Testing Clock Endpoint (Market Data API)...")
data_url = "https://data.alpaca.markets"
try:
    response = requests.get(f"{data_url}/v2/clock", headers=headers)
    print(f"   Status Code: {response.status_code}")

    if response.status_code == 200:
        print(f"   ✓ Data API works!")
    elif response.status_code == 401:
        print(f"   ✗ Unauthorized - Keys are INVALID or lack Data API permissions")
        print(f"   Response: {response.text}")
    else:
        print(f"   Response: {response.text}")
except Exception as e:
    print(f"   ✗ Exception: {e}")

print("\n" + "="*70)
print("DIAGNOSIS:")
print("="*70)

if response.status_code == 401:
    print("Your API keys are being REJECTED by Alpaca.")
    print()
    print("This means one of the following:")
    print("  1. The keys were deleted from your Alpaca dashboard")
    print("  2. The keys are expired or invalid")
    print("  3. You copied the wrong keys to your .env file")
    print("  4. Your Alpaca account has been suspended/restricted")
    print()
    print("ACTION REQUIRED:")
    print("  1. Log into https://app.alpaca.markets/paper/dashboard/overview")
    print("  2. Click 'API Keys' in the left sidebar")
    print("  3. Check if your keys exist and are active")
    print("  4. If not, generate NEW keys with these settings:")
    print("     - Account: Paper Trading")
    print("     - Permissions: ✓ Account ✓ Trading ✓ Data")
    print("  5. Copy the NEW keys to your .env file")
    print()
    print("NOTE: Even if you 'have the correct keys', Alpaca says they're wrong.")
    print("      The server's response is the source of truth here.")
