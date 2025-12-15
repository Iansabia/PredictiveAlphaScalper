#!/usr/bin/env python3
"""
Multi-Exchange Funding Arbitrage Scanner.

Run: python scripts/check_funding.py

Compares funding rates across Binance, Bybit, OKX, and Deribit.
Shows both positive (long spot) and negative (short spot) opportunities.
"""

import asyncio
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.trading.funding_rates import MultiExchangeFundingFetcher, Exchange


async def main():
    print("=" * 70)
    print("  MULTI-EXCHANGE FUNDING RATE SCANNER")
    print("  Binance | Bybit | OKX | Deribit")
    print("=" * 70)
    print()

    fetcher = MultiExchangeFundingFetcher()

    try:
        symbols = ["BTC", "ETH", "SOL"]
        all_opportunities = []

        for symbol in symbols:
            print(f"{'=' * 50}")
            print(f"  {symbol} FUNDING RATES (8h)")
            print(f"{'=' * 50}")

            comparison = await fetcher.get_all_rates(symbol)

            if not comparison.rates:
                print(f"  No data available for {symbol}")
                continue

            # Display rates from all exchanges
            print(f"\n  {'Exchange':<12} | {'Rate (8h)':<12} | {'APY':<10} | {'OI (USD)':<15}")
            print(f"  {'-'*12}-+-{'-'*12}-+-{'-'*10}-+-{'-'*15}")

            for exchange in [Exchange.BINANCE, Exchange.BYBIT, Exchange.OKX, Exchange.DERIBIT]:
                rate = comparison.rates.get(exchange)
                if rate:
                    oi_str = f"${rate.open_interest/1e6:.0f}M" if rate.open_interest > 0 else "N/A"
                    print(f"  {exchange.value:<12} | {rate.rate_pct:+.4f}%      | {rate.apy_pct:+.1f}%     | {oi_str}")
                else:
                    print(f"  {exchange.value:<12} | N/A          | N/A       | N/A")

            print(f"\n  Spread: {comparison.spread * 100:.4f}%")

            # Best opportunities
            if comparison.best_long_rate and comparison.best_long_rate.rate_8h > 0.0001:
                print(f"\n  LONG SPOT OPPORTUNITY (positive funding):")
                print(f"    Exchange: {comparison.best_long_rate.exchange.value}")
                print(f"    APY: {comparison.best_long_rate.apy_pct:.1f}%")
                print(f"    Strategy: Buy spot, Short perp on {comparison.best_long_rate.exchange.value}")
                all_opportunities.append((symbol, "long_spot", comparison.best_long_rate))

            if comparison.best_short_rate and abs(comparison.best_short_rate.rate_8h) > 0.0001:
                print(f"\n  SHORT SPOT OPPORTUNITY (negative funding):")
                print(f"    Exchange: {comparison.best_short_rate.exchange.value}")
                print(f"    APY: {abs(comparison.best_short_rate.apy_pct):.1f}%")
                print(f"    Strategy: Sell/Short spot, Long perp on {comparison.best_short_rate.exchange.value}")
                all_opportunities.append((symbol, "short_spot", comparison.best_short_rate))

            # Cross-exchange arbitrage
            arb = comparison.get_arbitrage_opportunity()
            if arb:
                long_ex, short_ex, spread = arb
                print(f"\n  CROSS-EXCHANGE ARBITRAGE:")
                print(f"    Long perp on {long_ex.value} (pay lower funding)")
                print(f"    Short perp on {short_ex.value} (receive higher funding)")
                print(f"    Net Spread: {spread * 100:.4f}% per 8h ({spread * 100 * 3 * 365:.1f}% APY)")

            print()

        # Summary
        print("=" * 70)
        print("  SUMMARY")
        print("=" * 70)

        if all_opportunities:
            print(f"\n  Found {len(all_opportunities)} opportunity(ies):\n")

            # Sort by APY
            all_opportunities.sort(key=lambda x: abs(x[2].rate_annualized), reverse=True)

            for symbol, direction, rate in all_opportunities:
                dir_str = "LONG SPOT" if direction == "long_spot" else "SHORT SPOT"
                print(f"  {symbol:5} | {dir_str:12} | {rate.exchange.value:10} | {abs(rate.apy_pct):5.1f}% APY")

            print(f"\n  Best opportunity: {all_opportunities[0][0]} {all_opportunities[0][1]} on {all_opportunities[0][2].exchange.value}")
            print(f"  Expected APY: {abs(all_opportunities[0][2].apy_pct):.1f}%")
        else:
            print("\n  No significant funding opportunities found.")
            print("  Rates are too low (<0.01% / 8h)")

        print()

    finally:
        await fetcher.close()


if __name__ == "__main__":
    asyncio.run(main())
