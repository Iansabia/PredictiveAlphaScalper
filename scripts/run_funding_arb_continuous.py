#!/usr/bin/env python3
"""
Continuous Funding Arbitrage Runner - Paper or Live Trading.

Run: python scripts/run_funding_arb_continuous.py [--live]

Monitors funding rates across exchanges and executes trades when opportunities arise.
Default is paper trading. Add --live flag for real trades.

Press Ctrl+C to stop.
"""

import asyncio
import sys
import os
import json
from datetime import datetime, timedelta
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load .env file
from dotenv import load_dotenv
load_dotenv()

from src.strategy.funding_arbitrage import FundingArbitrageEngine, ArbAction, ArbDirection


# Paper trading state file
PAPER_STATE_FILE = Path(__file__).parent.parent / "logs" / "paper_trading_state.json"
PAPER_TRADES_LOG = Path(__file__).parent.parent / "logs" / "paper_trades.log"


class PaperPortfolio:
    """Tracks paper trading positions and P&L"""

    def __init__(self):
        self.starting_capital = 10000.0  # $10k paper money
        self.cash = self.starting_capital
        self.positions = {}  # symbol -> {qty, entry_price, entry_time, direction, exchange}
        self.closed_trades = []
        self.funding_collected = 0.0
        self.load_state()

    def load_state(self):
        """Load state from file"""
        if PAPER_STATE_FILE.exists():
            try:
                with open(PAPER_STATE_FILE, 'r') as f:
                    data = json.load(f)
                    self.cash = data.get('cash', self.starting_capital)
                    self.positions = data.get('positions', {})
                    self.closed_trades = data.get('closed_trades', [])
                    self.funding_collected = data.get('funding_collected', 0.0)
                    self.starting_capital = data.get('starting_capital', 10000.0)
                    print(f"  Loaded paper state: ${self.get_total_value():,.2f} total value")
            except Exception as e:
                print(f"  Could not load state: {e}")

    def save_state(self):
        """Save state to file"""
        PAPER_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        data = {
            'cash': self.cash,
            'positions': self.positions,
            'closed_trades': self.closed_trades,
            'funding_collected': self.funding_collected,
            'starting_capital': self.starting_capital,
            'last_updated': datetime.now().isoformat()
        }
        with open(PAPER_STATE_FILE, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def log_trade(self, action: str, symbol: str, details: dict):
        """Log trade to file"""
        PAPER_TRADES_LOG.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().isoformat()
        log_line = f"{timestamp} | {action:6} | {symbol:5} | {json.dumps(details)}\n"
        with open(PAPER_TRADES_LOG, 'a') as f:
            f.write(log_line)

    def open_position(self, symbol: str, direction: str, size_usd: float,
                      price: float, exchange: str, apy: float):
        """Open a new paper position"""
        if symbol in self.positions:
            print(f"  Already have position in {symbol}")
            return False

        qty = size_usd / price

        self.positions[symbol] = {
            'qty': qty,
            'entry_price': price,
            'entry_time': datetime.now().isoformat(),
            'direction': direction,
            'exchange': exchange,
            'expected_apy': apy,
            'size_usd': size_usd
        }

        self.cash -= size_usd  # Reserve capital

        self.log_trade('OPEN', symbol, {
            'direction': direction,
            'qty': qty,
            'price': price,
            'size_usd': size_usd,
            'exchange': exchange,
            'apy': apy
        })

        self.save_state()
        return True

    def close_position(self, symbol: str, current_price: float, reason: str = "manual"):
        """Close a paper position"""
        if symbol not in self.positions:
            return None

        pos = self.positions[symbol]
        entry_price = pos['entry_price']
        qty = pos['qty']
        direction = pos['direction']

        # Calculate P&L
        if direction in ['long_spot', 'cross']:
            # For arb positions, P&L is mainly from funding
            # Price P&L should be near zero (delta neutral)
            price_pnl = 0  # Assume delta neutral
        else:
            price_pnl = (current_price - entry_price) * qty

        # Estimate funding collected (simplified)
        entry_time = datetime.fromisoformat(pos['entry_time'])
        hours_held = (datetime.now() - entry_time).total_seconds() / 3600
        funding_periods = hours_held / 8
        funding_rate = pos['expected_apy'] / 100 / (365 * 3)  # Per 8h period
        funding_pnl = pos['size_usd'] * funding_rate * funding_periods

        total_pnl = price_pnl + funding_pnl

        # Record closed trade
        closed = {
            'symbol': symbol,
            'direction': direction,
            'entry_price': entry_price,
            'exit_price': current_price,
            'qty': qty,
            'entry_time': pos['entry_time'],
            'exit_time': datetime.now().isoformat(),
            'hours_held': hours_held,
            'funding_pnl': funding_pnl,
            'price_pnl': price_pnl,
            'total_pnl': total_pnl,
            'reason': reason
        }
        self.closed_trades.append(closed)

        # Return capital + P&L
        self.cash += pos['size_usd'] + total_pnl
        self.funding_collected += funding_pnl

        del self.positions[symbol]

        self.log_trade('CLOSE', symbol, closed)
        self.save_state()

        return closed

    def collect_funding(self, symbol: str, current_price: float):
        """Simulate funding collection for a position"""
        if symbol not in self.positions:
            return 0

        pos = self.positions[symbol]

        # Calculate funding since last collection
        entry_time = datetime.fromisoformat(pos['entry_time'])
        hours_held = (datetime.now() - entry_time).total_seconds() / 3600
        funding_periods = hours_held / 8
        funding_rate = pos['expected_apy'] / 100 / (365 * 3)
        funding_pnl = pos['size_usd'] * funding_rate * funding_periods

        return funding_pnl

    def get_total_value(self):
        """Get total portfolio value"""
        positions_value = sum(p['size_usd'] for p in self.positions.values())
        unrealized_funding = sum(
            self.collect_funding(sym, 0) for sym in self.positions
        )
        return self.cash + positions_value + unrealized_funding

    def get_total_pnl(self):
        """Get total P&L"""
        return self.get_total_value() - self.starting_capital

    def get_summary(self):
        """Get portfolio summary"""
        total_value = self.get_total_value()
        total_pnl = self.get_total_pnl()
        pnl_pct = (total_pnl / self.starting_capital) * 100

        return {
            'starting_capital': self.starting_capital,
            'cash': self.cash,
            'positions_count': len(self.positions),
            'total_value': total_value,
            'total_pnl': total_pnl,
            'pnl_pct': pnl_pct,
            'funding_collected': self.funding_collected,
            'closed_trades': len(self.closed_trades)
        }


class ContinuousFundingArb:
    """Continuous funding arbitrage monitor and executor"""

    def __init__(self, paper_trading: bool = True):
        self.paper_trading = paper_trading
        self.engine: FundingArbitrageEngine = None

        # Paper portfolio for tracking
        self.portfolio = PaperPortfolio() if paper_trading else None

        # Trading state
        self.trades_executed = 0
        self.start_time = None

        # Settings
        self.symbols = ["BTC", "ETH", "SOL"]
        self.scan_interval = 300  # 5 minutes between scans
        self.min_confidence = 0.3
        self.min_apy = 10.0  # Minimum 10% APY to trade
        self.position_size_usd = 500  # $500 per position

    async def initialize(self) -> bool:
        """Initialize the engine"""
        self.engine = FundingArbitrageEngine(paper_trading=self.paper_trading)

        if not await self.engine.initialize():
            return False

        self.start_time = datetime.now()
        return True

    async def scan_and_trade(self):
        """Single scan and trade cycle"""
        opportunities = []

        for symbol in self.symbols:
            try:
                signal = await self.engine.check_opportunity(symbol)

                if signal.action == ArbAction.OPEN:
                    if signal.confidence >= self.min_confidence and signal.expected_apy >= self.min_apy:
                        opportunities.append((symbol, signal))

            except Exception as e:
                print(f"  Error scanning {symbol}: {e}")

        return opportunities

    async def execute_opportunities(self, opportunities):
        """Execute found opportunities"""
        for symbol, signal in opportunities:
            try:
                # Skip if already have position
                if self.portfolio and symbol in self.portfolio.positions:
                    print(f"  SKIP: {symbol} - already have position")
                    continue

                # Get current price for paper tracking
                price = await self._get_price(symbol)

                if self.portfolio:
                    # Paper trade with tracking
                    success = self.portfolio.open_position(
                        symbol=symbol,
                        direction=signal.direction.value,
                        size_usd=self.position_size_usd,
                        price=price,
                        exchange=signal.best_exchange or "deribit",
                        apy=signal.expected_apy
                    )
                else:
                    # Live trade
                    success = await self.engine.execute_arb(signal)

                if success:
                    self.trades_executed += 1
                    print(f"  TRADED: {symbol} {signal.direction.value} | ${self.position_size_usd} | {signal.expected_apy:.1f}% APY")
                else:
                    print(f"  FAILED: {symbol}")

            except Exception as e:
                print(f"  Error executing {symbol}: {e}")

    async def _get_price(self, symbol: str) -> float:
        """Get current price for a symbol"""
        try:
            if self.engine.deribit:
                index = await self.engine.deribit.get_index_price(symbol)
                return index.get("index_price", 0)
        except:
            pass
        # Fallback prices
        return {"BTC": 100000, "ETH": 3500, "SOL": 200}.get(symbol, 100)

    def print_status(self, opportunities):
        """Print current status"""
        now = datetime.now()
        runtime = now - self.start_time

        print(f"\n{'=' * 60}")
        print(f"  FUNDING ARB MONITOR | {now.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  Mode: {'PAPER' if self.paper_trading else 'LIVE'} | Runtime: {str(runtime).split('.')[0]}")
        print(f"{'=' * 60}")

        # Paper portfolio status
        if self.portfolio:
            summary = self.portfolio.get_summary()
            pnl_color = "+" if summary['total_pnl'] >= 0 else ""
            print(f"\n  PAPER PORTFOLIO")
            print(f"  Starting:    ${summary['starting_capital']:,.2f}")
            print(f"  Total Value: ${summary['total_value']:,.2f}")
            print(f"  P&L:         {pnl_color}${summary['total_pnl']:,.2f} ({pnl_color}{summary['pnl_pct']:.2f}%)")
            print(f"  Funding:     ${summary['funding_collected']:,.2f}")
            print(f"  Positions:   {summary['positions_count']} | Trades: {summary['closed_trades']}")

            if self.portfolio.positions:
                print(f"\n  Active Positions:")
                for sym, pos in self.portfolio.positions.items():
                    funding = self.portfolio.collect_funding(sym, 0)
                    print(f"    {sym}: ${pos['size_usd']:.0f} | {pos['expected_apy']:.1f}% APY | +${funding:.2f} funding")
        else:
            # Live mode - use engine state
            state = self.engine.get_state()
            print(f"\n  Positions: {len(state.positions)} | Trades: {self.trades_executed}")

        # Current opportunities
        if opportunities:
            print(f"\n  New Opportunities:")
            for symbol, signal in opportunities:
                dir_short = {
                    ArbDirection.LONG_SPOT: "L-Spot",
                    ArbDirection.SHORT_SPOT: "S-Spot",
                    ArbDirection.CROSS_EXCHANGE: "X-Exch"
                }.get(signal.direction, "?")

                print(f"    {symbol}: {dir_short} | {signal.expected_apy:.1f}% APY | {signal.best_exchange}")
        else:
            print(f"\n  No new opportunities above {self.min_apy}% APY")

        print(f"\n  Next scan in {self.scan_interval//60}m {self.scan_interval%60}s...")
        print(f"  Press Ctrl+C to stop\n")

    async def run(self):
        """Main run loop"""
        print("\n" + "=" * 60)
        print(f"  CONTINUOUS FUNDING ARBITRAGE - {'PAPER' if self.paper_trading else 'LIVE'}")
        print("=" * 60)

        if not self.paper_trading:
            print("\n  WARNING: LIVE TRADING MODE!")
            confirm = input("  Type 'YES' to confirm: ")
            if confirm != "YES":
                print("  Cancelled.")
                return

        print("\n  Initializing...")

        if not await self.initialize():
            print("  Failed to initialize. Check API keys.")
            return

        print(f"  Engine ready. Monitoring {', '.join(self.symbols)}")
        print(f"  Scan interval: {self.scan_interval}s | Min APY: {self.min_apy}%")

        try:
            while True:
                # Scan for opportunities
                opportunities = await self.scan_and_trade()

                # Print status
                self.print_status(opportunities)

                # Execute if any found
                if opportunities:
                    await self.execute_opportunities(opportunities)

                # Wait for next scan
                await asyncio.sleep(self.scan_interval)

        except KeyboardInterrupt:
            print("\n\n  Shutting down...")

        finally:
            # Final summary
            print(f"\n{'=' * 60}")
            print("  SESSION SUMMARY")
            print(f"{'=' * 60}")

            runtime = datetime.now() - self.start_time
            print(f"\n  Runtime: {str(runtime).split('.')[0]}")
            print(f"  Trades Executed: {self.trades_executed}")

            if self.portfolio:
                summary = self.portfolio.get_summary()
                pnl_color = "+" if summary['total_pnl'] >= 0 else ""
                print(f"\n  FINAL PAPER PORTFOLIO")
                print(f"  Starting Capital: ${summary['starting_capital']:,.2f}")
                print(f"  Final Value:      ${summary['total_value']:,.2f}")
                print(f"  Total P&L:        {pnl_color}${summary['total_pnl']:,.2f} ({pnl_color}{summary['pnl_pct']:.2f}%)")
                print(f"  Funding Earned:   ${summary['funding_collected']:,.2f}")
                print(f"  Open Positions:   {summary['positions_count']}")
                print(f"  Closed Trades:    {summary['closed_trades']}")

                print(f"\n  State saved to: {PAPER_STATE_FILE}")
                print(f"  Trade log: {PAPER_TRADES_LOG}")
            else:
                state = self.engine.get_state()
                print(f"  Final Positions: {len(state.positions)}")
                print(f"  Total Funding Collected: ${state.total_funding_collected:.2f}")

            await self.engine.close()
            print("\n  Done.")


async def main():
    # Check for --live flag
    live_mode = "--live" in sys.argv
    paper_mode = not live_mode

    runner = ContinuousFundingArb(paper_trading=paper_mode)
    await runner.run()


if __name__ == "__main__":
    asyncio.run(main())
