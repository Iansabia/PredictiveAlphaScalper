#!/usr/bin/env python3
"""
Volatility Surface & DVOL Signal Scanner.

Run: python scripts/check_vol_signals.py

Scans for:
1. DVOL regime and trading safety
2. Vol surface arbitrage opportunities (butterfly, calendar, skew)
3. ATM IV vs GARCH spread signals
"""

import asyncio
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.alpha_trader.vol_surface import VolatilitySurfaceAnalyzer, VolSignal
from src.alpha_trader.dvol_tracker import DVOLTracker, DVOLRegime


async def main():
    print("=" * 60)
    print("  VOLATILITY SIGNAL SCANNER")
    print("=" * 60)
    print()

    # ===== DVOL REGIME CHECK =====
    print("=" * 40)
    print("  DVOL REGIME ANALYSIS")
    print("=" * 40)

    dvol_tracker = DVOLTracker(testnet=True)
    await dvol_tracker.initialize()

    state = dvol_tracker.get_state()

    print(f"\n  BTC DVOL:    {state.btc_dvol:.1f}%")
    print(f"  ETH DVOL:    {state.eth_dvol:.1f}%")
    print(f"  Regime:      {state.regime.value.upper()}")
    print(f"  1h Change:   {state.change_1h:+.2f}%")
    print(f"  24h Change:  {state.change_24h:+.2f}%")
    print(f"  Spiking:     {'YES - DANGER!' if state.is_spiking else 'No'}")
    print(f"  Size Factor: {state.confidence_multiplier:.2f}x")

    safe, reason = dvol_tracker.is_safe_for_trading()
    print(f"\n  TRADING SAFE: {'YES' if safe else 'NO'}")
    print(f"  Reason: {reason}")

    # Regime-specific advice
    if state.regime == DVOLRegime.EXTREME:
        print("\n  ACTION: BLOCK all new positions. Close winners.")
    elif state.regime == DVOLRegime.HIGH:
        print("\n  ACTION: Reduce position sizes by 75%")
    elif state.regime == DVOLRegime.ELEVATED:
        print("\n  ACTION: Reduce position sizes by 50%")
    elif state.regime == DVOLRegime.LOW:
        print("\n  ACTION: Watch for vol spike. Consider buying protection.")
    else:
        print("\n  ACTION: Normal trading conditions")

    await dvol_tracker.close()

    # ===== VOL SURFACE ANALYSIS =====
    print("\n")
    print("=" * 40)
    print("  VOLATILITY SURFACE ANALYSIS (BTC)")
    print("=" * 40)

    analyzer = VolatilitySurfaceAnalyzer("BTC", testnet=True)

    if await analyzer.initialize():
        # Get surface state
        surface_state = await analyzer.get_surface_state()

        print(f"\n  Spot Price:   ${surface_state.spot_price:,.0f}")
        print(f"  ATM IV:       {surface_state.atm_iv:.1f}%")
        print(f"  25d Skew:     {surface_state.skew_25d:+.1f}%")
        print(f"  10d Skew:     {surface_state.skew_10d:+.1f}%")
        print(f"  Term Slope:   {surface_state.term_slope:+.1f}%")
        print(f"  25d Butterfly:{surface_state.butterfly_25d:+.1f}%")
        print(f"  GARCH IV:     {surface_state.garch_iv:.1f}%")
        print(f"  IV Spread:    {surface_state.iv_spread:+.1f}%")

        # Detect arbitrage opportunities
        print("\n  --- Arbitrage Scan ---")
        opportunities = analyzer.detect_arbitrage()

        if opportunities:
            print(f"\n  Found {len(opportunities)} opportunity(ies):")
            for opp in opportunities:
                print(f"\n  Type: {opp.opportunity_type.upper()}")
                print(f"  {opp.description}")
                print(f"  Expected Profit: {opp.expected_profit:.2f}%")
                print(f"  Max Loss: {opp.max_loss:.2f}%")
                print(f"  Confidence: {opp.confidence:.0%}")
        else:
            print("\n  No arbitrage opportunities detected")

        # Get trading signal
        print("\n  --- Vol Trade Signal ---")
        signal = analyzer.get_trade_signal()

        print(f"\n  Trade Type: {signal.trade_type.value}")
        print(f"  Signal:     {signal.signal.value.upper()}")
        print(f"  Confidence: {signal.confidence:.0%}")
        print(f"  Reason:     {signal.entry_reason}")

        if signal.signal != VolSignal.NEUTRAL:
            print(f"\n  Expected Edge: {signal.expected_edge:.2f}%")
            print(f"  Max Loss:      {signal.max_loss:.2f}%")
            print(f"  Target Exp:    {signal.target_expiration.strftime('%Y-%m-%d')}")

            print("\n  RECOMMENDED ACTION:")
            if signal.signal == VolSignal.SELL_VOL:
                print("  - SELL ATM straddle/strangle")
                print("  - IV is RICH vs GARCH forecast")
                print("  - Collect premium, delta-hedge")
            elif signal.signal == VolSignal.BUY_VOL:
                print("  - BUY ATM straddle/strangle")
                print("  - IV is CHEAP vs GARCH forecast")
                print("  - Expect vol expansion")

        await analyzer.close()

    else:
        print("  Failed to initialize vol surface analyzer")

    # ===== SUMMARY =====
    print("\n")
    print("=" * 60)
    print("  SUMMARY")
    print("=" * 60)

    print(f"\n  DVOL Regime: {state.regime.value.upper()}")
    print(f"  Position Sizing: {state.confidence_multiplier:.0%} of normal")

    if not safe:
        print("\n  WARNING: Trading conditions not optimal!")
        print(f"  Reason: {reason}")

    if opportunities:
        print(f"\n  {len(opportunities)} vol surface opportunity(ies) detected")
        for opp in opportunities:
            print(f"  - {opp.opportunity_type}: {opp.expected_profit:.1f}% expected")

    print()


if __name__ == "__main__":
    asyncio.run(main())
