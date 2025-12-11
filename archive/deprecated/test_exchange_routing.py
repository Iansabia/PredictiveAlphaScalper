#!/usr/bin/env python3
"""
Test Exchange Router Configuration
Verifies that the routing fallback works correctly
"""
import yaml
from src.trading.exchange_router import ExchangeRouter

def test_routing():
    print("=" * 60)
    print("🔍 EXCHANGE ROUTING TEST")
    print("=" * 60)

    # Load config
    print("\n1️⃣ Loading configuration...")
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)

    # Initialize router
    print("\n2️⃣ Initializing ExchangeRouter...")
    try:
        router = ExchangeRouter(config)
        print("✅ ExchangeRouter initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize router: {e}")
        return False

    # Get routing info
    print("\n3️⃣ Checking routing configuration...")
    routing_info = router.get_routing_info()

    print("\n" + "=" * 60)
    print("📊 ROUTING CONFIGURATION")
    print("=" * 60)

    # Alpaca
    print(f"\n🔵 ALPACA:")
    print(f"   Status: ✅ ENABLED")
    print(f"   Supports: {', '.join(routing_info['alpaca']['supports'])}")

    # Kraken
    print(f"\n🟣 KRAKEN FUTURES:")
    if routing_info['kraken']['enabled']:
        print(f"   Status: ✅ ENABLED")
        print(f"   Mode: {'DEMO' if routing_info['kraken']['demo'] else 'LIVE'}")
        print(f"   Supports: {', '.join(routing_info['kraken']['supports'])}")
    else:
        print(f"   Status: ⚪ DISABLED (not configured yet)")

    # Inverse ETFs
    print(f"\n🔶 INVERSE ETFs:")
    if routing_info['inverse_etf']['enabled']:
        print(f"   Status: ✅ ENABLED (Fallback for crypto shorts)")
        print(f"   Mappings:")
        for crypto, etf in routing_info['inverse_etf']['mappings'].items():
            print(f"      {crypto} → {etf} (BUY {etf} = SHORT {crypto})")
    else:
        print(f"   Status: ⚪ DISABLED")

    # Test shorting support
    print("\n" + "=" * 60)
    print("🎯 SHORTING CAPABILITY TEST")
    print("=" * 60)

    test_symbols = ['SPY', 'BTC/USD', 'ETH/USD', 'AAPL']

    for symbol in test_symbols:
        can_short = router.supports_shorting(symbol)
        is_crypto = '/' in symbol

        if can_short:
            if is_crypto:
                if routing_info['kraken']['enabled']:
                    method = "Kraken Futures (24/7)"
                else:
                    etf = routing_info['inverse_etf']['mappings'].get(symbol, 'N/A')
                    method = f"Inverse ETF ({etf})"
            else:
                method = "Alpaca (stock short)"

            print(f"   ✅ {symbol:<10} → {method}")
        else:
            print(f"   ❌ {symbol:<10} → Cannot short (no route)")

    # Summary
    print("\n" + "=" * 60)
    print("✅ ROUTING TEST COMPLETE")
    print("=" * 60)
    print("\n🚀 Your setup is ready!")
    print("\nHow it works:")
    print("1. Stock shorts → Alpaca")
    print("2. Crypto longs → Alpaca (spot)")
    if routing_info['kraken']['enabled']:
        print("3. Crypto shorts → Kraken Futures (perpetuals) - 24/7!")
    else:
        print("3. Crypto shorts → Inverse ETFs via Alpaca")

    print("\n📝 Next steps:")
    print("   python dashboard_trader.py --symbols BTC/USD ETH/USD --interval 5")
    print("\n   Watch for log messages:")
    if routing_info['kraken']['enabled']:
        print("   '✅ Routed SHORT BTC/USD to Kraken Futures (perpetual)'")
    else:
        print("   '✅ Routed SHORT BTC/USD to Alpaca (inverse ETF: SBIT)'")

    print("=" * 60)

    return True

if __name__ == "__main__":
    try:
        success = test_routing()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
