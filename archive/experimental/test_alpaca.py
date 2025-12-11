
import os
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient
from alpaca.common.exceptions import APIError

def test_connection():
    load_dotenv(override=True)
    
    api_key = os.getenv('ALPACA_API_KEY')
    secret_key = os.getenv('ALPACA_SECRET_KEY')
    paper = os.getenv('ALPACA_PAPER', 'true').lower() == 'true'
    
    print("-" * 30)
    print("CONFIGURATION CHECK")
    print("-" * 30)
    
    if not api_key:
        print("❌ ALPACA_API_KEY not found in environment!")
        return
    else:
        masked = api_key[:4] + "*" * (len(api_key) - 8) + api_key[-4:] if len(api_key) > 8 else "****"
        print(f"✅ ALPACA_API_KEY found: {masked}")
        
    if not secret_key:
        print("❌ ALPACA_SECRET_KEY not found in environment!")
        return
    else:
        print("✅ ALPACA_SECRET_KEY found (hidden)")
        
    print(f"ℹ️  Trading Mode: {'PAPER' if paper else 'LIVE'}")
    
    # Check endpoint URL based on key format
    if api_key.startswith("PK"):
        print("ℹ️  Key format looks like PAPER (starts with PK)")
        if not paper:
            print("⚠️  WARNING: Key looks like PAPER but mode is LIVE!")
    elif api_key.startswith("AK"):
        print("ℹ️  Key format looks like LIVE (starts with AK)")
        if paper:
            print("⚠️  WARNING: Key looks like LIVE but mode is PAPER!")
            
    print("-" * 30)
    print("CONNECTING...")
    print("-" * 30)
    
    try:
        client = TradingClient(api_key, secret_key, paper=paper)
        account = client.get_account()
        
        print("✅ CONNECTION SUCCESSFUL!")
        print(f"Status: {account.status}")
        print(f"Equity: ${account.equity}")
        print(f"Buying Power: ${account.buying_power}")
        
    except APIError as e:
        print(f"❌ CONNECTION FAILED: {e}")
        print("\nPossible solutions:")
        print("1. Check if your API keys are correct")
        print("2. Ensure ALPACA_PAPER matches your key type (Paper vs Live)")
        print("3. Regenerate keys in Alpaca dashboard")
    except Exception as e:
        print(f"❌ ERROR: {e}")

if __name__ == "__main__":
    test_connection()
