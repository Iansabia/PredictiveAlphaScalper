#!/usr/bin/env python3
"""
Ultra High-Frequency Trading Engine.

Target: 500-2000+ trades/day across multiple strategies:
1. Cross-Exchange Arbitrage (Binance vs Bybit vs Deribit)
2. Order Flow Imbalance Scalping (OFI-based)
3. Statistical Arbitrage (Pairs trading on altcoins)
4. Funding Rate Scalping (8h windows)

Based on 2024-2025 HFT research:
- Medium-frequency (100ms-10s holds) where retail can compete
- Focus on crypto where latency requirements are 10-50ms (not microseconds)
- Target Sharpe 2.0-3.5

Author: PredictiveAlpha Team
"""

import asyncio
import json
import time
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
from pathlib import Path
import numpy as np
from loguru import logger

# Load environment
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dotenv import load_dotenv
load_dotenv()


class HFTStrategy(Enum):
    """HFT Strategy types"""
    CROSS_EXCHANGE_ARB = "cross_exchange_arb"
    OFI_SCALP = "ofi_scalp"
    PAIRS_TRADING = "pairs_trading"
    FUNDING_SCALP = "funding_scalp"
    SPREAD_CAPTURE = "spread_capture"


@dataclass
class HFTSignal:
    """High-frequency trading signal"""
    strategy: HFTStrategy
    symbol: str
    direction: str  # 'long' or 'short'
    entry_price: float
    size_usd: float
    confidence: float
    expected_profit_pct: float
    max_hold_seconds: int
    stop_loss_pct: float
    take_profit_pct: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class HFTTrade:
    """Executed HFT trade"""
    trade_id: str
    strategy: HFTStrategy
    symbol: str
    direction: str
    entry_price: float
    exit_price: Optional[float]
    size_usd: float
    entry_time: datetime
    exit_time: Optional[datetime]
    pnl_usd: float
    pnl_pct: float
    exit_reason: str
    latency_ms: float


@dataclass
class ExchangePrice:
    """Price from an exchange"""
    exchange: str
    symbol: str
    bid: float
    ask: float
    mid: float
    spread_pct: float
    timestamp: datetime
    latency_ms: float


class UltraHFTEngine:
    """
    Ultra High-Frequency Trading Engine.

    Executes 500-2000+ trades/day using multiple strategies:
    - Cross-exchange arbitrage
    - OFI-based scalping
    - Statistical arbitrage (pairs)
    - Funding rate scalping

    Key optimizations:
    - Async everything for low latency
    - In-memory state (no DB round-trips)
    - Pre-calculated thresholds
    - Vectorized calculations where possible
    """

    # Strategy parameters
    MIN_ARB_SPREAD = 0.0015       # 0.15% minimum arbitrage spread
    MIN_OFI_ZSCORE = 2.0          # Z-score threshold for OFI trades
    MIN_PAIRS_ZSCORE = 2.5        # Z-score for pairs trading

    # Position sizing
    BASE_POSITION_USD = 100       # Base position size
    MAX_POSITION_USD = 500        # Maximum per trade
    MAX_TOTAL_EXPOSURE = 5000     # Maximum total exposure

    # Timing
    MAX_HOLD_SECONDS = 60         # Maximum hold time for scalps
    MIN_TRADE_INTERVAL_MS = 100   # Minimum between trades (same symbol)
    PRICE_STALENESS_MS = 500      # Max age of price data

    # Risk
    MAX_DAILY_LOSS_PCT = 0.05     # 5% daily loss limit
    MAX_DRAWDOWN_PCT = 0.10       # 10% max drawdown

    def __init__(
        self,
        starting_capital: float = 10000.0,
        paper_trading: bool = True
    ):
        self.starting_capital = starting_capital
        self.capital = starting_capital
        self.paper_trading = paper_trading

        # Exchange connections (will be initialized)
        self.exchanges: Dict[str, Any] = {}

        # Price feeds
        self.prices: Dict[str, Dict[str, ExchangePrice]] = {}  # symbol -> exchange -> price

        # Active positions
        self.positions: Dict[str, Dict] = {}  # symbol -> position

        # Trade tracking
        self.trades: List[HFTTrade] = []
        self.trade_count_today = 0
        self.daily_pnl = 0.0
        self.peak_capital = starting_capital

        # Performance metrics
        self.metrics = {
            'total_trades': 0,
            'winning_trades': 0,
            'total_pnl': 0.0,
            'max_drawdown': 0.0,
            'sharpe_ratio': 0.0,
            'trades_per_strategy': {s.value: 0 for s in HFTStrategy}
        }

        # Strategy-specific state
        self.ofi_buffers: Dict[str, deque] = {}
        self.pairs_spreads: Dict[str, deque] = {}

        # Symbols to trade
        self.symbols = ['BTC', 'ETH', 'SOL', 'AVAX', 'LINK']
        self.pairs = [
            ('ETH', 'BTC'),
            ('SOL', 'ETH'),
            ('AVAX', 'SOL'),
            ('LINK', 'ETH')
        ]

        # State file for persistence
        self.state_file = Path(__file__).parent.parent.parent / "logs" / "hft_state.json"

        logger.info(f"UltraHFTEngine initialized (paper={paper_trading}, capital=${starting_capital:,.0f})")

    async def initialize(self) -> bool:
        """Initialize exchange connections and load state"""
        try:
            # Initialize exchange clients
            await self._init_exchanges()

            # Load previous state if exists
            self._load_state()

            # Initialize buffers
            for symbol in self.symbols:
                self.ofi_buffers[symbol] = deque(maxlen=100)
                self.prices[symbol] = {}

            for pair in self.pairs:
                key = f"{pair[0]}_{pair[1]}"
                self.pairs_spreads[key] = deque(maxlen=100)

            logger.info("HFT Engine initialized successfully")
            return True

        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            return False

    async def _init_exchanges(self):
        """Initialize exchange connections"""
        # For now, use simulated prices
        # In production, connect to real WebSocket feeds

        try:
            from src.trading.deribit_client import DeribitClient
            self.exchanges['deribit'] = DeribitClient(testnet=True)
            await self.exchanges['deribit'].connect()
            logger.info("Deribit connected")
        except Exception as e:
            logger.warning(f"Deribit not available: {e}")

        # Simulated exchanges for paper trading
        if self.paper_trading:
            self.exchanges['binance_sim'] = {'name': 'binance', 'latency_ms': 5}
            self.exchanges['bybit_sim'] = {'name': 'bybit', 'latency_ms': 8}

    async def run(self, duration_hours: float = 24):
        """
        Main HFT loop.

        Continuously:
        1. Update prices from all exchanges
        2. Scan for arbitrage opportunities
        3. Check OFI signals
        4. Monitor pairs spreads
        5. Execute trades
        6. Manage positions
        """
        logger.info(f"Starting HFT loop for {duration_hours} hours")

        start_time = datetime.now()
        end_time = start_time + timedelta(hours=duration_hours)

        scan_count = 0
        last_status = datetime.now()

        try:
            while datetime.now() < end_time:
                scan_start = time.time()

                # 1. Update prices
                await self._update_all_prices()

                # 2. Check for arbitrage
                arb_signals = await self._scan_arbitrage()

                # 3. Check OFI signals
                ofi_signals = await self._scan_ofi()

                # 4. Check pairs trading
                pairs_signals = await self._scan_pairs()

                # 5. Execute best signals
                all_signals = arb_signals + ofi_signals + pairs_signals
                await self._execute_signals(all_signals)

                # 6. Manage existing positions
                await self._manage_positions()

                # 7. Risk checks
                if not self._check_risk_limits():
                    logger.warning("Risk limits breached - pausing")
                    await asyncio.sleep(60)
                    continue

                scan_count += 1
                scan_time = (time.time() - scan_start) * 1000

                # Status update every 30 seconds
                if (datetime.now() - last_status).seconds >= 30:
                    self._print_status(scan_count, scan_time)
                    last_status = datetime.now()

                # Target ~10 scans per second (100ms between scans)
                await asyncio.sleep(0.1)

        except KeyboardInterrupt:
            logger.info("Shutdown requested")

        finally:
            await self._shutdown()

    async def _update_all_prices(self):
        """Update prices from all exchanges"""
        for symbol in self.symbols:
            await self._update_symbol_prices(symbol)

    async def _update_symbol_prices(self, symbol: str):
        """Update prices for a single symbol from all exchanges"""
        now = datetime.now()

        # Get real Deribit price if available
        if 'deribit' in self.exchanges and self.exchanges['deribit']:
            try:
                client = self.exchanges['deribit']
                if hasattr(client, 'get_index_price'):
                    index = await client.get_index_price(symbol)
                    price = index.get('index_price', 0)
                    if price > 0:
                        # Simulate bid/ask around index
                        spread = 0.0005  # 0.05% spread
                        self.prices[symbol]['deribit'] = ExchangePrice(
                            exchange='deribit',
                            symbol=symbol,
                            bid=price * (1 - spread/2),
                            ask=price * (1 + spread/2),
                            mid=price,
                            spread_pct=spread * 100,
                            timestamp=now,
                            latency_ms=10
                        )
            except Exception:
                pass

        # Simulated prices for other exchanges (with slight variations)
        if symbol in self.prices and 'deribit' in self.prices[symbol]:
            base_price = self.prices[symbol]['deribit'].mid
        else:
            # Fallback prices
            base_prices = {'BTC': 100000, 'ETH': 3500, 'SOL': 200, 'AVAX': 40, 'LINK': 25}
            base_price = base_prices.get(symbol, 100)

        # Binance simulation (slightly different price)
        binance_offset = np.random.normal(0, 0.0002)  # ±0.02% noise
        binance_spread = 0.0003  # Tighter spread
        binance_mid = base_price * (1 + binance_offset)
        self.prices[symbol]['binance'] = ExchangePrice(
            exchange='binance',
            symbol=symbol,
            bid=binance_mid * (1 - binance_spread/2),
            ask=binance_mid * (1 + binance_spread/2),
            mid=binance_mid,
            spread_pct=binance_spread * 100,
            timestamp=now,
            latency_ms=5
        )

        # Bybit simulation
        bybit_offset = np.random.normal(0, 0.0003)  # Slightly more noise
        bybit_spread = 0.0004
        bybit_mid = base_price * (1 + bybit_offset)
        self.prices[symbol]['bybit'] = ExchangePrice(
            exchange='bybit',
            symbol=symbol,
            bid=bybit_mid * (1 - bybit_spread/2),
            ask=bybit_mid * (1 + bybit_spread/2),
            mid=bybit_mid,
            spread_pct=bybit_spread * 100,
            timestamp=now,
            latency_ms=8
        )

    async def _scan_arbitrage(self) -> List[HFTSignal]:
        """Scan for cross-exchange arbitrage opportunities"""
        signals = []

        for symbol in self.symbols:
            if symbol not in self.prices:
                continue

            prices = self.prices[symbol]
            if len(prices) < 2:
                continue

            exchanges = list(prices.keys())

            # Check all exchange pairs
            for i, ex1 in enumerate(exchanges):
                for ex2 in exchanges[i+1:]:
                    p1, p2 = prices[ex1], prices[ex2]

                    # Check if prices are fresh
                    now = datetime.now()
                    if (now - p1.timestamp).total_seconds() * 1000 > self.PRICE_STALENESS_MS:
                        continue
                    if (now - p2.timestamp).total_seconds() * 1000 > self.PRICE_STALENESS_MS:
                        continue

                    # Buy on ex1, sell on ex2
                    spread1 = (p2.bid - p1.ask) / p1.ask
                    # Buy on ex2, sell on ex1
                    spread2 = (p1.bid - p2.ask) / p2.ask

                    if spread1 > self.MIN_ARB_SPREAD:
                        signals.append(HFTSignal(
                            strategy=HFTStrategy.CROSS_EXCHANGE_ARB,
                            symbol=symbol,
                            direction='long',
                            entry_price=p1.ask,
                            size_usd=self._calculate_size(spread1),
                            confidence=min(1.0, spread1 / 0.005),
                            expected_profit_pct=spread1 * 100,
                            max_hold_seconds=10,
                            stop_loss_pct=0.1,
                            take_profit_pct=spread1 * 100 * 0.8,
                            metadata={
                                'buy_exchange': ex1,
                                'sell_exchange': ex2,
                                'spread': spread1
                            }
                        ))

                    if spread2 > self.MIN_ARB_SPREAD:
                        signals.append(HFTSignal(
                            strategy=HFTStrategy.CROSS_EXCHANGE_ARB,
                            symbol=symbol,
                            direction='long',
                            entry_price=p2.ask,
                            size_usd=self._calculate_size(spread2),
                            confidence=min(1.0, spread2 / 0.005),
                            expected_profit_pct=spread2 * 100,
                            max_hold_seconds=10,
                            stop_loss_pct=0.1,
                            take_profit_pct=spread2 * 100 * 0.8,
                            metadata={
                                'buy_exchange': ex2,
                                'sell_exchange': ex1,
                                'spread': spread2
                            }
                        ))

        return signals

    async def _scan_ofi(self) -> List[HFTSignal]:
        """Scan for Order Flow Imbalance signals"""
        signals = []

        for symbol in self.symbols:
            if symbol not in self.prices or not self.prices[symbol]:
                continue

            # Get best price
            best_price = None
            for ex, p in self.prices[symbol].items():
                if best_price is None or p.spread_pct < best_price.spread_pct:
                    best_price = p

            if not best_price:
                continue

            # Simulate OFI (in production, use real order flow)
            # Random walk with mean reversion tendency
            ofi = np.random.normal(0, 1)
            self.ofi_buffers[symbol].append(ofi)

            if len(self.ofi_buffers[symbol]) < 20:
                continue

            # Calculate Z-score
            ofi_array = np.array(self.ofi_buffers[symbol])
            z_score = (ofi - np.mean(ofi_array)) / (np.std(ofi_array) + 1e-8)

            if abs(z_score) > self.MIN_OFI_ZSCORE:
                direction = 'long' if z_score > 0 else 'short'

                signals.append(HFTSignal(
                    strategy=HFTStrategy.OFI_SCALP,
                    symbol=symbol,
                    direction=direction,
                    entry_price=best_price.ask if direction == 'long' else best_price.bid,
                    size_usd=self._calculate_size(abs(z_score) / 10),
                    confidence=min(1.0, abs(z_score) / 4),
                    expected_profit_pct=0.05 * abs(z_score),
                    max_hold_seconds=self.MAX_HOLD_SECONDS,
                    stop_loss_pct=0.15,
                    take_profit_pct=0.08,
                    metadata={
                        'z_score': z_score,
                        'exchange': best_price.exchange
                    }
                ))

        return signals

    async def _scan_pairs(self) -> List[HFTSignal]:
        """Scan for pairs trading opportunities"""
        signals = []

        for pair in self.pairs:
            sym1, sym2 = pair
            key = f"{sym1}_{sym2}"

            if sym1 not in self.prices or sym2 not in self.prices:
                continue

            # Get mid prices
            p1 = self.prices[sym1].get('binance')
            p2 = self.prices[sym2].get('binance')

            if not p1 or not p2:
                continue

            # Calculate spread ratio
            ratio = p1.mid / p2.mid
            self.pairs_spreads[key].append(ratio)

            if len(self.pairs_spreads[key]) < 30:
                continue

            # Calculate Z-score of ratio
            ratios = np.array(self.pairs_spreads[key])
            z_score = (ratio - np.mean(ratios)) / (np.std(ratios) + 1e-8)

            if abs(z_score) > self.MIN_PAIRS_ZSCORE:
                # If z_score > 0, ratio is high -> short sym1, long sym2
                # If z_score < 0, ratio is low -> long sym1, short sym2

                if z_score > 0:
                    signals.append(HFTSignal(
                        strategy=HFTStrategy.PAIRS_TRADING,
                        symbol=f"{sym1}/{sym2}",
                        direction='short_spread',
                        entry_price=ratio,
                        size_usd=self._calculate_size(abs(z_score) / 10),
                        confidence=min(1.0, abs(z_score) / 4),
                        expected_profit_pct=0.1 * abs(z_score),
                        max_hold_seconds=300,  # Pairs can hold longer
                        stop_loss_pct=0.3,
                        take_profit_pct=0.15,
                        metadata={
                            'z_score': z_score,
                            'ratio': ratio,
                            'sym1': sym1,
                            'sym2': sym2
                        }
                    ))
                else:
                    signals.append(HFTSignal(
                        strategy=HFTStrategy.PAIRS_TRADING,
                        symbol=f"{sym1}/{sym2}",
                        direction='long_spread',
                        entry_price=ratio,
                        size_usd=self._calculate_size(abs(z_score) / 10),
                        confidence=min(1.0, abs(z_score) / 4),
                        expected_profit_pct=0.1 * abs(z_score),
                        max_hold_seconds=300,
                        stop_loss_pct=0.3,
                        take_profit_pct=0.15,
                        metadata={
                            'z_score': z_score,
                            'ratio': ratio,
                            'sym1': sym1,
                            'sym2': sym2
                        }
                    ))

        return signals

    def _calculate_size(self, edge_factor: float) -> float:
        """Calculate position size based on edge"""
        base = self.BASE_POSITION_USD
        scaled = base * (1 + edge_factor)
        return min(self.MAX_POSITION_USD, max(base, scaled))

    async def _execute_signals(self, signals: List[HFTSignal]):
        """Execute the best signals"""
        if not signals:
            return

        # Sort by expected profit
        signals.sort(key=lambda s: s.expected_profit_pct * s.confidence, reverse=True)

        # Check exposure limit
        current_exposure = sum(p.get('size_usd', 0) for p in self.positions.values())

        for signal in signals[:5]:  # Execute top 5 signals max
            # Skip if already have position
            if signal.symbol in self.positions:
                continue

            # Check exposure
            if current_exposure + signal.size_usd > self.MAX_TOTAL_EXPOSURE:
                continue

            # Execute
            await self._execute_trade(signal)
            current_exposure += signal.size_usd

    async def _execute_trade(self, signal: HFTSignal):
        """Execute a single trade"""
        trade_start = time.time()

        if self.paper_trading:
            # Paper trade
            trade_id = f"HFT_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"

            self.positions[signal.symbol] = {
                'trade_id': trade_id,
                'strategy': signal.strategy,
                'direction': signal.direction,
                'entry_price': signal.entry_price,
                'size_usd': signal.size_usd,
                'entry_time': datetime.now(),
                'stop_loss': signal.entry_price * (1 - signal.stop_loss_pct/100),
                'take_profit': signal.entry_price * (1 + signal.take_profit_pct/100),
                'max_hold_until': datetime.now() + timedelta(seconds=signal.max_hold_seconds),
                'metadata': signal.metadata
            }

            self.trade_count_today += 1
            self.metrics['total_trades'] += 1
            self.metrics['trades_per_strategy'][signal.strategy.value] += 1

            latency = (time.time() - trade_start) * 1000
            logger.debug(f"OPEN: {signal.symbol} {signal.direction} ${signal.size_usd:.0f} "
                        f"@ {signal.entry_price:.2f} ({signal.strategy.value}) [{latency:.1f}ms]")

    async def _manage_positions(self):
        """Manage open positions - check for exits"""
        to_close = []

        for symbol, pos in self.positions.items():
            # Get current price
            if symbol not in self.prices or not self.prices[symbol]:
                continue

            current_price = list(self.prices[symbol].values())[0].mid

            # Calculate P&L
            if pos['direction'] in ['long', 'long_spread']:
                pnl_pct = (current_price - pos['entry_price']) / pos['entry_price']
            else:
                pnl_pct = (pos['entry_price'] - current_price) / pos['entry_price']

            exit_reason = None

            # Check exit conditions
            if pnl_pct <= -pos.get('stop_loss', 0.001):
                exit_reason = 'stop_loss'
            elif pnl_pct >= pos.get('take_profit', 0.0008):
                exit_reason = 'take_profit'
            elif datetime.now() >= pos['max_hold_until']:
                exit_reason = 'timeout'

            if exit_reason:
                to_close.append((symbol, current_price, pnl_pct, exit_reason))

        # Close positions
        for symbol, exit_price, pnl_pct, reason in to_close:
            await self._close_position(symbol, exit_price, pnl_pct, reason)

    async def _close_position(
        self,
        symbol: str,
        exit_price: float,
        pnl_pct: float,
        reason: str
    ):
        """Close a position"""
        pos = self.positions.pop(symbol, None)
        if not pos:
            return

        pnl_usd = pos['size_usd'] * pnl_pct

        # Record trade
        trade = HFTTrade(
            trade_id=pos['trade_id'],
            strategy=pos['strategy'],
            symbol=symbol,
            direction=pos['direction'],
            entry_price=pos['entry_price'],
            exit_price=exit_price,
            size_usd=pos['size_usd'],
            entry_time=pos['entry_time'],
            exit_time=datetime.now(),
            pnl_usd=pnl_usd,
            pnl_pct=pnl_pct * 100,
            exit_reason=reason,
            latency_ms=0
        )
        self.trades.append(trade)

        # Update metrics
        self.capital += pnl_usd
        self.daily_pnl += pnl_usd
        self.metrics['total_pnl'] += pnl_usd

        if pnl_usd > 0:
            self.metrics['winning_trades'] += 1

        # Update peak and drawdown
        if self.capital > self.peak_capital:
            self.peak_capital = self.capital
        drawdown = (self.peak_capital - self.capital) / self.peak_capital
        if drawdown > self.metrics['max_drawdown']:
            self.metrics['max_drawdown'] = drawdown

        logger.debug(f"CLOSE: {symbol} {reason} P&L: ${pnl_usd:+.2f} ({pnl_pct*100:+.3f}%)")

    def _check_risk_limits(self) -> bool:
        """Check if risk limits are breached"""
        # Daily loss limit
        if self.daily_pnl < -self.starting_capital * self.MAX_DAILY_LOSS_PCT:
            logger.warning(f"Daily loss limit hit: ${self.daily_pnl:.2f}")
            return False

        # Max drawdown
        drawdown = (self.peak_capital - self.capital) / self.peak_capital
        if drawdown > self.MAX_DRAWDOWN_PCT:
            logger.warning(f"Max drawdown hit: {drawdown*100:.1f}%")
            return False

        return True

    def _print_status(self, scan_count: int, scan_time: float):
        """Print current status"""
        win_rate = (self.metrics['winning_trades'] / max(1, self.metrics['total_trades'])) * 100

        print(f"\n{'=' * 60}")
        print(f"  HFT ENGINE STATUS | {datetime.now().strftime('%H:%M:%S')}")
        print(f"{'=' * 60}")
        print(f"  Capital:     ${self.capital:,.2f} (${self.metrics['total_pnl']:+,.2f})")
        print(f"  Today P&L:   ${self.daily_pnl:+,.2f}")
        print(f"  Trades:      {self.metrics['total_trades']} ({win_rate:.1f}% win)")
        print(f"  Positions:   {len(self.positions)}")
        print(f"  Scans:       {scan_count} ({scan_time:.1f}ms/scan)")
        print(f"  Drawdown:    {self.metrics['max_drawdown']*100:.2f}%")

        print(f"\n  Trades by Strategy:")
        for strategy, count in self.metrics['trades_per_strategy'].items():
            if count > 0:
                print(f"    {strategy}: {count}")
        print()

    def _load_state(self):
        """Load state from file"""
        if self.state_file.exists():
            try:
                with open(self.state_file, 'r') as f:
                    data = json.load(f)
                    self.capital = data.get('capital', self.starting_capital)
                    self.metrics = data.get('metrics', self.metrics)
                    logger.info(f"Loaded state: ${self.capital:,.2f}")
            except Exception as e:
                logger.warning(f"Could not load state: {e}")

    def _save_state(self):
        """Save state to file"""
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        data = {
            'capital': self.capital,
            'metrics': self.metrics,
            'last_updated': datetime.now().isoformat()
        }
        with open(self.state_file, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    async def _shutdown(self):
        """Clean shutdown"""
        # Close all positions
        for symbol in list(self.positions.keys()):
            if symbol in self.prices and self.prices[symbol]:
                price = list(self.prices[symbol].values())[0].mid
                await self._close_position(symbol, price, 0, 'shutdown')

        # Save state
        self._save_state()

        # Close exchange connections
        for name, client in self.exchanges.items():
            if hasattr(client, 'disconnect'):
                await client.disconnect()

        # Final summary
        print(f"\n{'=' * 60}")
        print("  HFT SESSION SUMMARY")
        print(f"{'=' * 60}")
        print(f"  Starting Capital: ${self.starting_capital:,.2f}")
        print(f"  Final Capital:    ${self.capital:,.2f}")
        print(f"  Total P&L:        ${self.metrics['total_pnl']:+,.2f}")
        print(f"  Return:           {(self.capital/self.starting_capital - 1)*100:+.2f}%")
        print(f"  Total Trades:     {self.metrics['total_trades']}")
        win_rate = (self.metrics['winning_trades'] / max(1, self.metrics['total_trades'])) * 100
        print(f"  Win Rate:         {win_rate:.1f}%")
        print(f"  Max Drawdown:     {self.metrics['max_drawdown']*100:.2f}%")
        print(f"\n  State saved to: {self.state_file}")


# ========== Main ==========

async def main():
    """Run the HFT engine"""
    import argparse

    parser = argparse.ArgumentParser(description='Ultra HFT Engine')
    parser.add_argument('--capital', type=float, default=10000, help='Starting capital')
    parser.add_argument('--hours', type=float, default=1, help='Hours to run')
    parser.add_argument('--live', action='store_true', help='Live trading mode')

    args = parser.parse_args()

    engine = UltraHFTEngine(
        starting_capital=args.capital,
        paper_trading=not args.live
    )

    if await engine.initialize():
        await engine.run(duration_hours=args.hours)
    else:
        print("Failed to initialize HFT engine")


if __name__ == "__main__":
    asyncio.run(main())
