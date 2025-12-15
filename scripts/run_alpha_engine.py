#!/usr/bin/env python3
"""
Alpha Profit Engine Runner - Options Dashboard Edition
========================================================

Run this to start paper trading with the Alpha Profit Engine.

Usage:
    python scripts/run_alpha_engine.py              # Paper trading on TESTNET (default)
    python scripts/run_alpha_engine.py --live       # LIVE trading on testnet
    python scripts/run_alpha_engine.py --capital 50000  # Set starting capital

Paper trading = simulated trades (no execution)
Live trading = actual orders on Deribit (testnet or mainnet based on .env)

The engine will:
1. Scan for vol selling opportunities on Deribit
2. Scan for negative funding on Binance
3. Scan for cross-exchange funding arbitrage
4. Execute trades and track positions
5. Run continuously, checking every 15 minutes
"""

import asyncio
import argparse
import signal
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.strategy.alpha_profit_engine import AlphaProfitEngine
from src.alpha_trader.ui import OptionsDashboard
from loguru import logger

# Minimal logging to file
logger.remove()
logger.add("logs/alpha_engine.log", rotation="10 MB", level="INFO")


class AlphaEngineRunner:
    def __init__(self, capital: float, paper_trading: bool):
        self.engine = AlphaProfitEngine(
            starting_capital=capital,
            paper_trading=paper_trading
        )
        self.running = True
        self.scan_interval = 900  # 15 minutes between scans

        # Options-specific dashboard
        self.dashboard = OptionsDashboard("ALPHA PROFIT ENGINE - VOL SELLING")

    async def _on_stream_update(self, summary: dict):
        """Callback for real-time streaming updates"""
        try:
            # Update dashboard with real-time data
            self.dashboard.update(
                capital=summary.get('capital', self.engine.starting_capital),
                total_exposure=summary.get('total_exposure', 0),
                daily_pnl=self.engine.daily_pnl,
                expected_daily_return=summary.get('expected_daily_return', 0),
                num_positions=summary.get('num_positions', 0),
                positions=summary.get('positions', {}),
            )

            # Update Greeks from positions
            total_delta = 0
            total_theta = 0
            total_gamma = 0
            total_vega = 0
            for pos in summary.get('positions', {}).values():
                total_delta += pos.get('delta', 0)
                total_theta += pos.get('theta', 0)
                total_gamma += pos.get('gamma', 0)
                total_vega += pos.get('vega', 0)

            self.dashboard.update(
                total_delta=total_delta,
                total_theta=total_theta,
                total_gamma=total_gamma,
                total_vega=total_vega
            )

        except Exception as e:
            logger.error(f"Stream update error: {e}")

    async def run(self):
        """Main run loop with Rich dashboard"""

        if not self.engine.paper_trading:
            print("=" * 70)
            print("  WARNING: LIVE TRADING MODE - REAL MONEY AT RISK!")
            print("  Press Ctrl+C within 10 seconds to abort...")
            print("=" * 70)
            await asyncio.sleep(10)

        # Initialize
        if not await self.engine.initialize():
            print("Failed to initialize engine!")
            return

        # Get initial account info
        btc_equity = 0.0
        eth_equity = 0.0
        btc_price = 100000.0
        eth_price = 4000.0
        network = "TESTNET"

        if self.engine.deribit and self.engine.deribit.authenticated:
            # BTC account
            btc_account = await self.engine.deribit._call('private/get_account_summary', {'currency': 'BTC'})
            btc_result = btc_account.get('result', {})
            btc_equity = btc_result.get('equity', 0)

            # ETH account
            eth_account = await self.engine.deribit._call('private/get_account_summary', {'currency': 'ETH'})
            eth_result = eth_account.get('result', {})
            eth_equity = eth_result.get('equity', 0)

            # Get prices
            btc_index = await self.engine.deribit.get_index_price('BTC')
            eth_index = await self.engine.deribit.get_index_price('ETH')
            btc_price = btc_index.get('index_price', 100000)
            eth_price = eth_index.get('index_price', 4000)

            network = "TESTNET" if self.engine.deribit.testnet else "MAINNET"

        # Initialize dashboard
        mode = "PAPER" if self.engine.paper_trading else "LIVE"
        self.dashboard.update(
            mode=mode,
            network=network,
            capital=self.engine.starting_capital,
            btc_equity=btc_equity,
            eth_equity=eth_equity,
            btc_price=btc_price,
            eth_price=eth_price,
            num_positions=len(self.engine.positions)
        )

        # Start dashboard
        self.dashboard.start()

        # Log startup
        self.dashboard.log(f"Engine initialized - {mode} ({network})")
        self.dashboard.log(f"Capital: ${self.engine.starting_capital:,.0f}")
        if btc_equity > 0:
            self.dashboard.log(f"Deribit BTC: {btc_equity:.4f}")
        if eth_equity > 0:
            self.dashboard.log(f"Deribit ETH: {eth_equity:.4f}")
        self.dashboard.log(f"Loaded {len(self.engine.positions)} positions")

        # Start real-time streaming for positions
        self.engine.add_stream_callback(self._on_stream_update)
        await self.engine.start_streaming()
        if self.engine.positions:
            self.dashboard.log(f"Streaming {len(self.engine.subscribed_instruments)} instruments")
        else:
            self.dashboard.log("Ready for streaming (no positions yet)")

        # Run loop
        scan_count = 0
        while self.running:
            scan_count += 1
            now = datetime.now()
            next_scan = now + timedelta(seconds=self.scan_interval)

            # Update scan timing
            self.dashboard.update(
                last_scan=now,
                next_scan=next_scan
            )

            self.dashboard.log(f"Scan #{scan_count} starting...")

            try:
                # Manage existing positions
                if self.engine.positions:
                    mgmt = await self.engine.manage_positions()
                    if mgmt['hedged']:
                        self.dashboard.log(f"Delta hedged: {', '.join(mgmt['hedged'])}")
                    if mgmt['closed']:
                        self.dashboard.log(f"Closed: {', '.join(mgmt['closed'])}")
                    if mgmt['stopped']:
                        self.dashboard.log(f"Stopped: {', '.join(mgmt['stopped'])}")

                # Scan for opportunities
                signals = await self.engine.scan_opportunities()
                self.dashboard.log(f"Found {len(signals)} opportunities")

                # Execute new signals
                executed = 0
                for sig in signals[:5]:
                    success, reason = await self.engine.execute_signal(sig)
                    if success:
                        executed += 1
                        self.dashboard.log(f"EXEC: {sig.strategy.value} {sig.symbol}")
                    else:
                        self.dashboard.log(f"SKIP: {sig.symbol} - {reason[:30]}")

                # Get summary and update dashboard
                summary = self.engine.get_portfolio_summary()

                # Build positions dict with more detail
                positions_data = {}
                for key, pos_info in summary['positions'].items():
                    positions_data[key] = {
                        'strategy': pos_info.get('strategy', 'unknown'),
                        'symbol': pos_info.get('symbol', '?'),
                        'direction': pos_info.get('direction', ''),
                        'size_usd': pos_info.get('size_usd', 0),
                        'entry_price': pos_info.get('entry_price', 0),
                        'current_pnl': pos_info.get('current_pnl', 0),
                        'expected_daily': pos_info.get('expected_daily', 0),
                        'delta': pos_info.get('delta', 0),
                        'theta': pos_info.get('theta', 0),
                        'gamma': pos_info.get('gamma', 0),
                        'vega': pos_info.get('vega', 0),
                    }

                self.dashboard.update(
                    capital=summary['capital'],
                    total_exposure=summary['total_exposure'],
                    daily_pnl=self.engine.daily_pnl,
                    expected_daily_return=summary['expected_daily_return'],
                    num_positions=summary['num_positions'],
                    positions=positions_data,
                )

                # Update IV if available
                if self.engine.deribit:
                    try:
                        btc_ticker = await self.engine.deribit._call('public/ticker', {'instrument_name': 'BTC-PERPETUAL'})
                        eth_ticker = await self.engine.deribit._call('public/ticker', {'instrument_name': 'ETH-PERPETUAL'})
                        btc_price = btc_ticker.get('result', {}).get('last_price', btc_price)
                        eth_price = eth_ticker.get('result', {}).get('last_price', eth_price)
                        self.dashboard.update(btc_price=btc_price, eth_price=eth_price)
                    except:
                        pass

            except Exception as e:
                logger.error(f"Scan error: {e}")
                self.dashboard.log(f"ERROR: {str(e)[:50]}")

            # Sleep in chunks, updating dashboard
            for i in range(self.scan_interval // 5):
                if not self.running:
                    break

                # Update next scan countdown
                remaining = self.scan_interval - (i * 5)
                next_scan = datetime.now() + timedelta(seconds=remaining)
                self.dashboard.update(next_scan=next_scan)

                await asyncio.sleep(5)

        # Cleanup
        self.dashboard.log("Shutting down...")
        await self.engine.stop_streaming()
        self.dashboard.stop()
        await self.engine.close()

    def stop(self):
        """Stop the runner"""
        self.running = False


async def main():
    parser = argparse.ArgumentParser(description="Alpha Profit Engine Runner")
    parser.add_argument("--live", action="store_true", help="Enable LIVE trading (default: paper)")
    parser.add_argument("--capital", type=float, default=100000, help="Starting capital (default: 100000)")
    args = parser.parse_args()

    runner = AlphaEngineRunner(
        capital=args.capital,
        paper_trading=not args.live
    )

    # Handle Ctrl+C gracefully
    def signal_handler(sig, frame):
        runner.stop()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    await runner.run()


if __name__ == "__main__":
    asyncio.run(main())
