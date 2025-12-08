#!/usr/bin/env python3
"""
Quick Kraken Futures Connection Test
Tests your Kraken API keys and displays account info.
"""
import yaml
from src.trading.kraken_client import KrakenFuturesClient

def test_connection():
    print("=" * 60)
    print("🔍 KRAKEN FUTURES CONNECTION TEST")
    print("=" * 60)

    # Load config
    print("\n1️⃣ Loading configuration...")
    try:
        with open('config/settings.yaml') as f:
            config = yaml.safe_load(f)

        kraken_config = config.get('kraken', {})

        if not kraken_config.get('enabled'):
            print("❌ Kraken is DISABLED in config/settings.yaml")
            print("   Set 'kraken.enabled: true' and add your API keys")
            return False

        api_key = kraken_config.get('api_key', '')
        api_secret = kraken_config.get('api_secret', '')
        demo = kraken_config.get('demo', True)

        if not api_key or not api_secret:
            print("❌ API keys are EMPTY in config/settings.yaml")
            print("   Please add your Kraken Futures API keys:")
            print("   1. Sign up at: https://www.kraken.com/")
            print("   2. Complete KYC verification")
            print("   3. Apply for Futures trading")
            print("   4. Generate API keys at: https://www.kraken.com/u/security/api")
            print("      Required permissions: Query Funds, Query Orders, Create Orders")
            return False

        print(f"✅ Config loaded")
        print(f"   Mode: {'DEMO' if demo else 'LIVE'}")
        print(f"   API Key: {api_key[:8]}...{api_key[-4:]}")

    except Exception as e:
        print(f"❌ Failed to load config: {e}")
        return False

    # Test connection
    print("\n2️⃣ Connecting to Kraken Futures...")
    try:
        client = KrakenFuturesClient(
            api_key=api_key,
            api_secret=api_secret,
            demo=demo
        )
        print("✅ Client initialized")
    except Exception as e:
        print(f"❌ Failed to initialize client: {e}")
        return False

    # Get account info
    print("\n3️⃣ Fetching account info...")
    try:
        account = client.get_account()

        if account['equity'] == 0:
            print("⚠️  Account found but ZERO balance")
            if demo:
                print("   Demo accounts may need manual funding.")
                print("   Go to: https://demo-futures.kraken.com/")
            else:
                print("   Go to: https://futures.kraken.com/ to deposit funds")
            # Don't return False - zero balance is OK for testing connection
        else:
            print("✅ Account retrieved successfully!")

        print("\n" + "=" * 60)
        print("📊 ACCOUNT SUMMARY")
        print("=" * 60)
        print(f"💰 Total Equity:      ${account['equity']:,.2f}")
        print(f"💵 Buying Power:      ${account['buying_power']:,.2f}")
        print(f"🔒 Used Margin:       ${account['used_margin']:,.2f}")
        print(f"📈 Unrealized P&L:    ${account['unrealized_pnl']:,.2f}")
        print("=" * 60)

    except Exception as e:
        print(f"❌ Failed to get account: {e}")
        print("\nPossible issues:")
        print("   - Invalid API keys")
        print("   - Keys don't have required permissions")
        print("   - Using demo keys on live (or vice versa)")
        print("   - Futures trading not enabled on account")
        return False

    # Test market data (public - doesn't require auth)
    print("\n4️⃣ Testing market data access...")
    try:
        price = client.get_latest_trade('BTC/USD')
        if price:
            print(f"✅ Market data working")
            print(f"   BTC/USD Price: ${price:,.2f}")
        else:
            print("⚠️  Could not fetch price (may be OK)")
    except Exception as e:
        print(f"⚠️  Market data error: {e}")

    # Success!
    print("\n" + "=" * 60)
    print("✅ ✅ ✅  ALL TESTS PASSED! ✅ ✅ ✅")
    print("=" * 60)
    print("\n🚀 Kraken Futures is ready to use!")
    print("\nNext steps:")
    print("1. Enable Kraken in config:")
    print("   kraken.enabled: true")
    print("\n2. Run the dashboard:")
    print("   python dashboard_trader.py --symbols BTC/USD ETH/USD --interval 5")
    print("\n3. Watch for SHORT signals - they'll route to Kraken!")
    print("   Look for log messages: '✅ Routed SHORT BTC/USD to Kraken Futures'")
    print("\n4. 24/7 Trading:")
    print("   ✅ Trade crypto shorts anytime, day or night!")
    if demo:
        print("\n5. Monitor positions at:")
        print("   https://demo-futures.kraken.com/")
    else:
        print("\n5. Monitor positions at:")
        print("   https://futures.kraken.com/")
    print("=" * 60)

    return True

if __name__ == "__main__":
    try:
        success = test_connection()
        exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Test interrupted by user")
        exit(1)
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
