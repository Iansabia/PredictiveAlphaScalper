#!/usr/bin/env python3
"""
Alpha Trader - Unified CLI Entry Point

Run validated trading strategies from a single command.

Usage:
    python trade.py crypto    # Run crypto swing trading
    python trade.py stock     # Run stock swing trading
    python trade.py quant     # Run quant HFT
    python trade.py status    # Show account status
    python trade.py --help    # Show help
"""

import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def print_banner():
    """Print the Alpha Trader banner"""
    banner = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║     █████╗ ██╗     ██████╗ ██╗  ██╗ █████╗                   ║
    ║    ██╔══██╗██║     ██╔══██╗██║  ██║██╔══██╗                  ║
    ║    ███████║██║     ██████╔╝███████║███████║                  ║
    ║    ██╔══██║██║     ██╔═══╝ ██╔══██║██╔══██║                  ║
    ║    ██║  ██║███████╗██║     ██║  ██║██║  ██║                  ║
    ║    ╚═╝  ╚═╝╚══════╝╚═╝     ╚═╝  ╚═╝╚═╝  ╚═╝                  ║
    ║                                                               ║
    ║    ████████╗██████╗  █████╗ ██████╗ ███████╗██████╗          ║
    ║    ╚══██╔══╝██╔══██╗██╔══██╗██╔══██╗██╔════╝██╔══██╗         ║
    ║       ██║   ██████╔╝███████║██║  ██║█████╗  ██████╔╝         ║
    ║       ██║   ██╔══██╗██╔══██║██║  ██║██╔══╝  ██╔══██╗         ║
    ║       ██║   ██║  ██║██║  ██║██████╔╝███████╗██║  ██║         ║
    ║       ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝ ╚══════╝╚═╝  ╚═╝         ║
    ║                                                               ║
    ║              Professional Quantitative Trading                ║
    ╚═══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_strategies():
    """Print available strategies"""
    print("""
    Available Strategies:
    ─────────────────────────────────────────────────────────────────

    crypto   │ Crypto Swing Trading (24/7)
             │ • 94.9% probability of profit
             │ • Mean reversion on oversold bounces
             │ • Symbols: SUSHI, GRT, BCH, BAT, XTZ, LINK, CRV

    stock    │ Stock Swing Trading (Market Hours)
             │ • 91.6% probability of profit
             │ • RSI-based swing trading
             │ • 18 validated symbols

    quant    │ Quant HFT Engine (Market Hours)
             │ • 96.9% probability of profit
             │ • Institutional-grade multi-alpha strategy
             │ • Order flow, cross-asset, ML signals

    ─────────────────────────────────────────────────────────────────
    """)


def run_crypto(args):
    """Run crypto swing trading"""
    print("\n  Starting Crypto Swing Trading...")
    print("  Strategy: Mean Reversion | P(Profit): 94.9%\n")

    from scripts.models.live_crypto_swing import main
    main()


def run_stock(args):
    """Run stock swing trading"""
    print("\n  Starting Stock Swing Trading...")
    print("  Strategy: RSI Swing | P(Profit): 91.6%\n")

    from scripts.models.live_stock_swing import main
    main()


def run_quant(args):
    """Run quant HFT"""
    print("\n  Starting Quant HFT Engine...")
    print("  Strategy: Multi-Alpha | P(Profit): 96.9%\n")

    from scripts.models.live_quant_hft import main
    main()


def show_status(args):
    """Show account status"""
    from dotenv import load_dotenv
    load_dotenv()

    from alpaca.trading.client import TradingClient

    api_key = os.getenv('ALPACA_API_KEY')
    secret_key = os.getenv('ALPACA_SECRET_KEY')

    if not api_key or not secret_key:
        print("\n  Error: ALPACA_API_KEY and ALPACA_SECRET_KEY not set in .env")
        return

    client = TradingClient(api_key, secret_key, paper=True)
    account = client.get_account()
    positions = client.get_all_positions()

    print("""
    Account Status
    ─────────────────────────────────────────────────────────────────
    """)
    print(f"    Equity:        ${float(account.equity):,.2f}")
    print(f"    Cash:          ${float(account.cash):,.2f}")
    print(f"    Buying Power:  ${float(account.buying_power):,.2f}")
    print(f"    Day Trades:    {account.daytrade_count}")

    if positions:
        print(f"\n    Open Positions ({len(positions)}):")
        print("    " + "─" * 50)
        for pos in positions:
            pnl = float(pos.unrealized_pl)
            pnl_pct = float(pos.unrealized_plpc) * 100
            direction = "LONG" if float(pos.qty) > 0 else "SHORT"
            print(f"    {pos.symbol:8} │ {direction:5} │ {abs(float(pos.qty)):>8.2f} │ P/L: ${pnl:>8.2f} ({pnl_pct:>+.1f}%)")
    else:
        print("\n    No open positions")

    print("\n    " + "─" * 61 + "\n")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Alpha Trader - Professional Quantitative Trading',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python trade.py crypto     Run crypto swing trading (24/7)
  python trade.py stock      Run stock swing trading
  python trade.py quant      Run quant HFT engine
  python trade.py status     Show account status

All strategies use paper trading by default. Edit scripts for live trading.
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Strategy to run')

    # Crypto command
    crypto_parser = subparsers.add_parser('crypto', help='Run crypto swing trading')
    crypto_parser.set_defaults(func=run_crypto)

    # Stock command
    stock_parser = subparsers.add_parser('stock', help='Run stock swing trading')
    stock_parser.set_defaults(func=run_stock)

    # Quant command
    quant_parser = subparsers.add_parser('quant', help='Run quant HFT engine')
    quant_parser.set_defaults(func=run_quant)

    # Status command
    status_parser = subparsers.add_parser('status', help='Show account status')
    status_parser.set_defaults(func=show_status)

    args = parser.parse_args()

    print_banner()

    if args.command is None:
        print_strategies()
        print("  Usage: python trade.py <strategy>\n")
        parser.print_help()
    else:
        args.func(args)


if __name__ == '__main__':
    main()
