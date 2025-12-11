import sys
import os
import time
from dotenv import load_dotenv

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.trading.alpaca_client import AlpacaClient

def test_execution():
    load_dotenv()
    print("🚀 Starting Execution Verification...")
    
    try:
        client = AlpacaClient()
        account = client.get_account()
        print(f"✅ Auth Success. Buying Power: ${account['buying_power']}")
    except Exception as e:
        print(f"❌ Auth Failed: {e}")
        return

    # TEST CRYPTO EXECUTION (24/7 Market)
    symbol = "BTC/USD"
    qty = 0.001 # Small amount
    
    print(f"\n--- Testing Crypto ({symbol}) ---")
    try:
        # 1. Buy
        print(f"1. Buying {qty} {symbol}...")
        order_id = client.submit_market_order(symbol, qty, 'buy')
        print(f"   Order ID: {order_id}")
        
        # Wait for fill
        for i in range(10):
            status = client.get_order_status(order_id)
            print(f"   Order Status: {status}")
            if status == 'filled':
                break
            time.sleep(1)
            
        if status != 'filled':
            print("❌ Order did not fill in 10s.")
            return

        # 2. Verifying Position
        print("2. Verifying Position...")
        # Debug: List all positions to see real symbol name
        all_pos = client.get_all_positions()
        print(f"   Open Positions: {[p['symbol'] for p in all_pos]}")
        
        pos = client.get_position(symbol)
        if pos:
            print(f"✅ Position Confirmed: {pos['qty']} shares @ ${pos['entry_price']}")
        else:
            print(f"❌ Position Mismatch or Not Found")
            # Try without slash
            alt_sym = symbol.replace("/", "")
            print(f"   Trying {alt_sym}...")
            pos = client.get_position(alt_sym)
            if pos:
                 print(f"✅ Found as {alt_sym}!")

        # 3. Sell (Close)
        print("3. Closing Position...")
        close_id = client.submit_market_order(symbol, qty, 'sell')
        print(f"   Close Order ID: {close_id}")
        
        # Wait for fill
        for i in range(10):
            status = client.get_order_status(close_id)
            print(f"   Close Status: {status}")
            if status == 'filled':
                break
            time.sleep(1)
            
        if status == 'filled':
            print("✅ Position Closed Successfully.")
        else:
            print("❌ Close Order timed out.")

    except Exception as e:
        print(f"❌ Execution Error: {e}")

    print("\n✅ Verification Complete.")

if __name__ == "__main__":
    test_execution()
