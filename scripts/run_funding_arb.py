#!/usr/bin/env python3
"""
Funding Arbitrage Runner - Paper or Live Trading.

Run: python scripts/run_funding_arb.py [--live]

Default is paper trading. Add --live flag for real trades.
"""

import asyncio
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load .env file
from dotenv import load_dotenv
load_dotenv()

from src.strategy.funding_arbitrage import FundingArbitrageEngine, ArbAction, ArbDirection


async def main():
    # Check for --live flag
    live_mode = "--live" in sys.argv
    paper_mode = not live_mode

    print("=" * 70)
    print(f"  FUNDING ARBITRAGE - {'LIVE' if live_mode else 'PAPER'} TRADING")
    print("=" * 70)

    if live_mode:
        print("\n  WARNING: LIVE TRADING MODE - REAL MONEY AT RISK!")
        confirm = input("  Type 'YES' to confirm: ")
        if confirm != "YES":
            print("  Cancelled.")
            return

    # Initialize engine
    engine = FundingArbitrageEngine(paper_trading=paper_mode)

    if not await engine.initialize():
        print("\n  Failed to initialize. Check your API keys.")
        print("  Required: ALPACA_API_KEY, ALPACA_SECRET_KEY, DERIBIT_API_KEY, DERIBIT_API_SECRET")
        return

    print(f"\n  Engine initialized ({'PAPER' if paper_mode else 'LIVE'} MODE)")
    print(f"  Multi-exchange: {'YES' if engine.funding_fetcher else 'NO'}")

    # Scan all symbols
    symbols = ["BTC", "ETH", "SOL"]
    opportunities = []

    for symbol in symbols:
        print(f"\n  {'=' * 40}")
        print(f"  {symbol} SCAN")
        print(f"  {'=' * 40}")

        signal = await engine.check_opportunity(symbol)

        print(f"\n  Action:     {signal.action.value.upper()}")
        print(f"  Direction:  {signal.direction.value}")
        print(f"  Confidence: {signal.confidence:.0%}")
        print(f"  APY:        {signal.expected_apy:.1f}%")
        print(f"  Exchange:   {signal.best_exchange or 'N/A'}")
        print(f"  Reason:     {signal.entry_reason}")

        if signal.cross_exchange_info:
            info = signal.cross_exchange_info
            print(f"\n  Cross-Exchange Arb:")
            print(f"    Long perp:  {info['long_exchange']}")
            print(f"    Short perp: {info['short_exchange']}")
            print(f"    Spread:     {info['spread']*100:.4f}%")

        if signal.action == ArbAction.OPEN:
            opportunities.append((symbol, signal))

    # Summary
    print(f"\n{'=' * 70}")
    print("  OPPORTUNITIES FOUND")
    print(f"{'=' * 70}")

    if not opportunities:
        print("\n  No actionable opportunities right now.")
    else:
        print(f"\n  {len(opportunities)} opportunity(ies):\n")

        for symbol, signal in opportunities:
            dir_str = {
                ArbDirection.LONG_SPOT: "Long Spot + Short Perp",
                ArbDirection.SHORT_SPOT: "Short Spot + Long Perp",
                ArbDirection.CROSS_EXCHANGE: "Cross-Exchange Arb"
            }.get(signal.direction, signal.direction.value)

            print(f"  {symbol:5} | {dir_str:25} | {signal.expected_apy:5.1f}% APY | Conf: {signal.confidence:.0%}")

        # Ask to execute
        print(f"\n  {'=' * 40}")
        execute = input("  Execute these trades? (y/n): ").lower()

        if execute == 'y':
            print("\n  Executing trades...\n")

            for symbol, signal in opportunities:
                if signal.confidence >= 0.3:
                    print(f"  [{symbol}] ", end="")
                    success = await engine.execute_arb(signal)
                    print(f"{'SUCCESS' if success else 'FAILED'}")

            # Show final state
            state = engine.get_state()
            print(f"\n  --- Portfolio State ---")
            print(f"  Active Positions: {len(state.positions)}")
            print(f"  Capital Deployed: ${state.total_capital_deployed:,.0f}")

            for pos in state.positions:
                print(f"    {pos.symbol}: {pos.spot_qty:.6f} units")
        else:
            print("\n  Cancelled - no trades executed.")

    await engine.close()
    print("\n  Done.")


if __name__ == "__main__":
    asyncio.run(main())
