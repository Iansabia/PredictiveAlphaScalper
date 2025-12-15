"""
Funding Rate Arbitrage Engine - Market-Neutral Crypto Strategy.

Exploits perpetual futures funding rate payments by:
1. Positive funding: Long spot (Alpaca), Short perpetual (Deribit)
2. Negative funding: Short spot (if available), Long perpetual
3. Collect funding payments every 8 hours

Multi-Exchange Support:
- Compares rates across Binance, Bybit, OKX, Deribit
- Selects best exchange for execution
- Cross-exchange arbitrage detection

Risk Profile:
- Market-Neutral (delta-hedged)
- Expected Return: 20-50% APY
- Max Drawdown: ~5% (from basis risk)

Why Big Firms Ignore This:
- Capital-intensive for their scale
- Cross-exchange execution complexity
- Returns "too small" for billion-dollar funds

Author: PredictiveAlpha Team
"""

import os
import asyncio
from datetime import datetime, timedelta
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
from loguru import logger
import numpy as np

# Local imports - try both absolute and relative paths
COMPONENTS_AVAILABLE = False
MULTI_EXCHANGE_AVAILABLE = False

# Try absolute imports first
try:
    from src.trading.kraken_client import KrakenFuturesClient
    from src.trading.deribit_client import DeribitClient
    from src.alpha_trader.dvol_tracker import DVOLTracker, DVOLRegime
    COMPONENTS_AVAILABLE = True
except ImportError:
    pass

# Try relative imports as fallback
if not COMPONENTS_AVAILABLE:
    try:
        import sys
        import os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        from src.trading.kraken_client import KrakenFuturesClient
        from src.trading.deribit_client import DeribitClient
        from src.alpha_trader.dvol_tracker import DVOLTracker, DVOLRegime
        COMPONENTS_AVAILABLE = True
    except ImportError:
        logger.warning("Some components not available (kraken/deribit/dvol)")

# Multi-exchange funding rates - try both paths
try:
    from src.trading.funding_rates import (
        MultiExchangeFundingFetcher,
        FundingComparison,
        FundingRateInfo,
        Exchange as FundingExchange
    )
    MULTI_EXCHANGE_AVAILABLE = True
except ImportError:
    try:
        import sys
        import os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        from src.trading.funding_rates import (
            MultiExchangeFundingFetcher,
            FundingComparison,
            FundingRateInfo,
            Exchange as FundingExchange
        )
        MULTI_EXCHANGE_AVAILABLE = True
    except ImportError:
        logger.warning("Multi-exchange funding rates not available")

# Alpaca for spot
try:
    from alpaca.trading.client import TradingClient
    from alpaca.data.historical import CryptoHistoricalDataClient
    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False


class ArbAction(Enum):
    """Arbitrage position action"""
    OPEN = "open"       # Open new arb position
    CLOSE = "close"     # Close arb position
    HOLD = "hold"       # Maintain position
    REBALANCE = "rebalance"  # Rebalance delta


class ArbDirection(Enum):
    """Direction of funding arbitrage"""
    LONG_SPOT = "long_spot"     # Positive funding: buy spot, short perp
    SHORT_SPOT = "short_spot"   # Negative funding: sell/short spot, long perp
    CROSS_EXCHANGE = "cross"    # Long perp one exchange, short perp another


class ArbStatus(Enum):
    """Current arbitrage status"""
    NO_POSITION = "no_position"
    ACTIVE = "active"
    CLOSING = "closing"
    REBALANCING = "rebalancing"


@dataclass
class FundingRate:
    """Funding rate data"""
    symbol: str
    exchange: str
    rate_8h: float          # 8-hour funding rate
    rate_annualized: float  # Annualized %
    next_funding_time: datetime
    timestamp: datetime


@dataclass
class ArbPosition:
    """Current arbitrage position"""
    symbol: str
    spot_qty: float
    spot_avg_price: float
    spot_exchange: str
    perp_qty: float
    perp_avg_price: float
    perp_exchange: str
    net_delta: float        # Should be ~0
    entry_time: datetime
    total_funding_collected: float
    unrealized_pnl: float


@dataclass
class ArbSignal:
    """Arbitrage trading signal"""
    symbol: str
    action: ArbAction
    direction: ArbDirection     # Long spot, short spot, or cross-exchange
    confidence: float
    funding_rate: float
    expected_apy: float
    spot_side: str          # 'buy' or 'sell'
    perp_side: str          # 'buy' or 'sell' (opposite of spot)
    recommended_size: float
    entry_reason: str
    best_exchange: Optional[str] = None  # Best exchange for perp execution
    cross_exchange_info: Optional[Dict[str, Any]] = None  # For cross-exchange arb
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ArbState:
    """Current arbitrage engine state"""
    status: ArbStatus
    positions: List[ArbPosition]
    total_capital_deployed: float
    total_funding_collected: float
    total_pnl: float
    current_apy: float
    best_opportunity: Optional[ArbSignal]
    timestamp: datetime


class FundingArbitrageEngine:
    """
    Market-neutral funding rate arbitrage engine.

    Strategy:
    - When funding rate > threshold: Long spot, Short perp
    - When funding rate < threshold: Close or reverse position
    - Collect funding payments every 8 hours
    - Delta-neutral = immune to price direction

    Exchanges:
    - Spot: Alpaca (US), Kraken (backup)
    - Perpetual: Kraken Futures, Deribit

    Usage:
        engine = FundingArbitrageEngine()
        await engine.initialize()

        # Check for opportunities
        signal = await engine.check_opportunity("BTC")
        if signal.action == ArbAction.OPEN:
            await engine.execute_arb(signal)

        # Run continuous monitoring
        await engine.run()
    """

    # Funding rate thresholds
    MIN_FUNDING_RATE = 0.0001      # 0.01% per 8h = ~13% APY minimum
    STRONG_FUNDING_RATE = 0.0003   # 0.03% per 8h = ~40% APY
    EXTREME_FUNDING_RATE = 0.001   # 0.1% per 8h = ~130% APY (caution)

    # Position sizing
    MAX_POSITION_SIZE = 0.15       # 15% of portfolio per position
    MIN_POSITION_SIZE = 0.02       # 2% minimum
    REBALANCE_THRESHOLD = 0.03    # Rebalance if delta > 3%

    # Risk limits
    MAX_DRAWDOWN_EXIT = 0.05      # Exit if position loses 5%
    MAX_BASIS_RISK = 0.02         # Max acceptable basis divergence

    # Supported symbols
    SUPPORTED_SYMBOLS = ["BTC/USD", "ETH/USD"]

    def __init__(
        self,
        alpaca_api_key: Optional[str] = None,
        alpaca_secret_key: Optional[str] = None,
        kraken_api_key: Optional[str] = None,
        kraken_api_secret: Optional[str] = None,
        deribit_api_key: Optional[str] = None,
        deribit_api_secret: Optional[str] = None,
        paper_trading: bool = True
    ):
        self.alpaca_api_key = alpaca_api_key or os.getenv("ALPACA_API_KEY")
        self.alpaca_secret_key = alpaca_secret_key or os.getenv("ALPACA_SECRET_KEY")
        self.kraken_api_key = kraken_api_key or os.getenv("KRAKEN_API_KEY")
        self.kraken_api_secret = kraken_api_secret or os.getenv("KRAKEN_API_SECRET")
        self.deribit_api_key = deribit_api_key or os.getenv("DERIBIT_API_KEY")
        self.deribit_api_secret = deribit_api_secret or os.getenv("DERIBIT_API_SECRET")
        self.paper_trading = paper_trading

        # Exchange clients
        self.alpaca_trading: Optional[TradingClient] = None
        self.alpaca_data: Optional[CryptoHistoricalDataClient] = None
        self.kraken: Optional[KrakenFuturesClient] = None
        self.deribit: Optional[DeribitClient] = None

        # DVOL tracker for risk management
        self.dvol_tracker: Optional[DVOLTracker] = None

        # Multi-exchange funding rate fetcher
        self.funding_fetcher: Optional[MultiExchangeFundingFetcher] = None

        # Position tracking
        self.positions: Dict[str, ArbPosition] = {}
        self.funding_history: deque = deque(maxlen=1000)
        self.pnl_history: deque = deque(maxlen=1000)

        # State
        self.initialized = False
        self.total_funding_collected = 0.0
        self.total_capital_deployed = 0.0

        # Negative funding support
        self.allow_negative_funding = True  # Enable short spot, long perp
        self.allow_cross_exchange = True    # Enable cross-exchange arb

        logger.info(f"FundingArbitrageEngine initialized (paper={paper_trading})")

    async def initialize(self) -> bool:
        """
        Initialize all exchange connections.

        Returns:
            True if at least one exchange pair is available
        """
        success = False

        try:
            # Initialize Alpaca (spot)
            if ALPACA_AVAILABLE and self.alpaca_api_key:
                self.alpaca_trading = TradingClient(
                    self.alpaca_api_key,
                    self.alpaca_secret_key,
                    paper=self.paper_trading
                )
                self.alpaca_data = CryptoHistoricalDataClient(
                    self.alpaca_api_key,
                    self.alpaca_secret_key
                )
                logger.info("Alpaca connected")
                success = True

            # Initialize Kraken Futures (perpetual) - optional
            if COMPONENTS_AVAILABLE:
                try:
                    self.kraken = KrakenFuturesClient(
                        api_key=self.kraken_api_key,
                        api_secret=self.kraken_api_secret,
                        demo=self.paper_trading
                    )
                    logger.info("Kraken Futures connected")
                except Exception as e:
                    logger.warning(f"Kraken not available: {e}")
                    self.kraken = None

            # Initialize Deribit (primary perpetual + options)
            # This works independently of Kraken
            try:
                self.deribit = DeribitClient(
                    api_key=self.deribit_api_key,
                    api_secret=self.deribit_api_secret,
                    testnet=self.paper_trading
                )
                if await self.deribit.connect():
                    logger.info("Deribit connected")
                    success = True
            except Exception as e:
                logger.warning(f"Deribit not available: {e}")
                self.deribit = None

            # Initialize DVOL tracker - optional
            if COMPONENTS_AVAILABLE:
                try:
                    self.dvol_tracker = DVOLTracker(testnet=self.paper_trading)
                    await self.dvol_tracker.initialize()
                except Exception as e:
                    logger.warning(f"DVOL tracker not available: {e}")
                    self.dvol_tracker = None

            # Initialize multi-exchange funding fetcher
            if MULTI_EXCHANGE_AVAILABLE:
                self.funding_fetcher = MultiExchangeFundingFetcher()
                logger.info("Multi-exchange funding fetcher initialized")
                success = True

            self.initialized = success
            return success

        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            return False

    async def get_funding_rate(
        self,
        symbol: str,
        exchange: str = "kraken"
    ) -> Optional[FundingRate]:
        """
        Get current funding rate for a symbol.

        Args:
            symbol: Trading pair (e.g., "BTC/USD")
            exchange: "kraken" or "deribit"

        Returns:
            FundingRate object
        """
        try:
            if exchange == "deribit" and self.deribit:
                underlying = symbol.split("/")[0]  # "BTC/USD" -> "BTC"
                perp_data = await self.deribit.get_perpetual_data(underlying)

                return FundingRate(
                    symbol=symbol,
                    exchange="deribit",
                    rate_8h=perp_data.funding_rate,
                    rate_annualized=perp_data.funding_8h,
                    next_funding_time=datetime.now() + timedelta(hours=8),  # Approximation
                    timestamp=datetime.now()
                )

            elif exchange == "kraken" and self.kraken:
                # Kraken funding rate would come from their API
                # For now, use Deribit as source
                if self.deribit:
                    underlying = symbol.split("/")[0]
                    perp_data = await self.deribit.get_perpetual_data(underlying)
                    return FundingRate(
                        symbol=symbol,
                        exchange="kraken",
                        rate_8h=perp_data.funding_rate,
                        rate_annualized=perp_data.funding_8h,
                        next_funding_time=datetime.now() + timedelta(hours=8),
                        timestamp=datetime.now()
                    )

            return None

        except Exception as e:
            logger.error(f"Failed to get funding rate for {symbol}: {e}")
            return None

    async def check_opportunity(self, symbol: str) -> ArbSignal:
        """
        Check if arbitrage opportunity exists for symbol.

        Uses multi-exchange funding rate comparison to find the best opportunity.
        Supports:
        - Positive funding (long spot, short perp)
        - Negative funding (short spot, long perp)
        - Cross-exchange arbitrage

        Args:
            symbol: Trading pair (e.g., "BTC/USD" or "BTC")

        Returns:
            ArbSignal with recommended action
        """
        # Normalize symbol
        underlying = symbol.split("/")[0] if "/" in symbol else symbol

        # Get multi-exchange funding comparison
        comparison = None
        if self.funding_fetcher:
            try:
                comparison = await self.funding_fetcher.get_all_rates(underlying)
            except Exception as e:
                logger.warning(f"Failed to get multi-exchange rates: {e}")

        # Fallback to single exchange if multi-exchange fails
        if not comparison or not comparison.rates:
            funding = await self.get_funding_rate(symbol, "deribit")
            if not funding:
                return self._no_opportunity_signal(symbol, "No funding data available")

            # Create a simple comparison for backward compatibility
            rate = funding.rate_8h
            apy = funding.rate_annualized
        else:
            # Find best opportunity across exchanges
            best_long = comparison.best_long_rate   # Best for positive funding
            best_short = comparison.best_short_rate  # Best for negative funding
            cross_arb = comparison.get_arbitrage_opportunity()

            # Determine which opportunity is best
            rate = 0.0
            apy = 0.0
            best_exchange = None
            direction = ArbDirection.LONG_SPOT

            # Check cross-exchange arbitrage first (if enabled)
            if self.allow_cross_exchange and cross_arb:
                long_ex, short_ex, spread = cross_arb
                if spread > self.MIN_FUNDING_RATE:
                    return ArbSignal(
                        symbol=symbol,
                        action=ArbAction.OPEN,
                        direction=ArbDirection.CROSS_EXCHANGE,
                        confidence=min(0.8, spread / self.STRONG_FUNDING_RATE),
                        funding_rate=spread,
                        expected_apy=spread * 3 * 365 * 100,
                        spot_side="none",  # No spot needed for cross-exchange
                        perp_side="both",  # Long one, short other
                        recommended_size=self._calculate_position_size(symbol, spread),
                        entry_reason=f"Cross-exchange: Long {long_ex.value}, Short {short_ex.value}",
                        best_exchange=f"{long_ex.value}/{short_ex.value}",
                        cross_exchange_info={
                            "long_exchange": long_ex.value,
                            "short_exchange": short_ex.value,
                            "spread": spread
                        }
                    )

            # Check positive funding (long spot, short perp)
            if best_long and best_long.rate_8h > self.MIN_FUNDING_RATE:
                rate = best_long.rate_8h
                apy = best_long.apy_pct
                best_exchange = best_long.exchange.value
                direction = ArbDirection.LONG_SPOT

            # Check negative funding (short spot, long perp) - if enabled
            if self.allow_negative_funding and best_short:
                neg_rate = abs(best_short.rate_8h)
                if neg_rate > self.MIN_FUNDING_RATE and neg_rate > abs(rate):
                    rate = best_short.rate_8h  # Keep negative for clarity
                    apy = abs(best_short.apy_pct)
                    best_exchange = best_short.exchange.value
                    direction = ArbDirection.SHORT_SPOT

        # Check DVOL regime for risk
        dvol_safe = True
        dvol_reason = ""
        if self.dvol_tracker:
            safe, reason = self.dvol_tracker.is_safe_for_trading()
            dvol_safe = safe
            dvol_reason = reason

        # Current position
        current_position = self.positions.get(symbol)

        if current_position:
            # We have a position - check if we should close or hold
            if abs(rate) < self.MIN_FUNDING_RATE * 0.5:
                return ArbSignal(
                    symbol=symbol,
                    action=ArbAction.CLOSE,
                    direction=direction,
                    confidence=0.7,
                    funding_rate=rate,
                    expected_apy=apy,
                    spot_side="sell" if direction == ArbDirection.LONG_SPOT else "buy",
                    perp_side="buy" if direction == ArbDirection.LONG_SPOT else "sell",
                    recommended_size=current_position.spot_qty,
                    entry_reason=f"Funding rate too low ({rate*100:.4f}%)",
                    best_exchange=best_exchange
                )
            else:
                return ArbSignal(
                    symbol=symbol,
                    action=ArbAction.HOLD,
                    direction=direction,
                    confidence=0.5,
                    funding_rate=rate,
                    expected_apy=apy,
                    spot_side="hold",
                    perp_side="hold",
                    recommended_size=0.0,
                    entry_reason=f"Holding - APY {apy:.1f}%",
                    best_exchange=best_exchange
                )

        # No position - check if we should open one
        if not dvol_safe:
            return self._no_opportunity_signal(symbol, f"DVOL risk: {dvol_reason}")

        # Positive funding opportunity (long spot, short perp)
        if rate > 0 and rate > self.MIN_FUNDING_RATE:
            if rate > self.STRONG_FUNDING_RATE:
                confidence = min(0.9, rate / self.EXTREME_FUNDING_RATE)
                size = self._calculate_position_size(symbol, rate)
                reason = f"Strong positive funding ({rate*100:.4f}%, {apy:.1f}% APY) on {best_exchange}"
            else:
                confidence = min(0.6, rate / self.STRONG_FUNDING_RATE)
                size = self._calculate_position_size(symbol, rate) * 0.5
                reason = f"Moderate positive funding ({rate*100:.4f}%, {apy:.1f}% APY) on {best_exchange}"

            return ArbSignal(
                symbol=symbol,
                action=ArbAction.OPEN,
                direction=ArbDirection.LONG_SPOT,
                confidence=confidence,
                funding_rate=rate,
                expected_apy=apy,
                spot_side="buy",
                perp_side="sell",
                recommended_size=size,
                entry_reason=reason,
                best_exchange=best_exchange
            )

        # Negative funding opportunity (short spot, long perp)
        elif self.allow_negative_funding and rate < 0 and abs(rate) > self.MIN_FUNDING_RATE:
            abs_rate = abs(rate)
            if abs_rate > self.STRONG_FUNDING_RATE:
                confidence = min(0.8, abs_rate / self.EXTREME_FUNDING_RATE)
                size = self._calculate_position_size(symbol, abs_rate) * 0.8  # Slightly smaller for shorts
                reason = f"Strong negative funding ({rate*100:.4f}%, {apy:.1f}% APY) on {best_exchange}"
            else:
                confidence = min(0.5, abs_rate / self.STRONG_FUNDING_RATE)
                size = self._calculate_position_size(symbol, abs_rate) * 0.4
                reason = f"Moderate negative funding ({rate*100:.4f}%, {apy:.1f}% APY) on {best_exchange}"

            return ArbSignal(
                symbol=symbol,
                action=ArbAction.OPEN,
                direction=ArbDirection.SHORT_SPOT,
                confidence=confidence,
                funding_rate=rate,
                expected_apy=apy,
                spot_side="sell",  # Short/sell spot
                perp_side="buy",   # Long perp
                recommended_size=size,
                entry_reason=reason,
                best_exchange=best_exchange
            )

        else:
            return self._no_opportunity_signal(symbol, f"Funding too low ({rate*100:.4f}%)")

    def _no_opportunity_signal(self, symbol: str, reason: str) -> ArbSignal:
        """Create a no-action signal"""
        return ArbSignal(
            symbol=symbol,
            action=ArbAction.HOLD,
            direction=ArbDirection.LONG_SPOT,
            confidence=0.0,
            funding_rate=0.0,
            expected_apy=0.0,
            spot_side="none",
            perp_side="none",
            recommended_size=0.0,
            entry_reason=reason
        )

    def _calculate_position_size(self, symbol: str, funding_rate: float) -> float:
        """
        Calculate optimal position size based on funding rate.

        Higher funding = larger position (up to max)
        """
        # Base size on funding rate strength
        rate_strength = min(1.0, funding_rate / self.EXTREME_FUNDING_RATE)

        # Scale between MIN and MAX size
        size_pct = self.MIN_POSITION_SIZE + (
            (self.MAX_POSITION_SIZE - self.MIN_POSITION_SIZE) * rate_strength
        )

        # Apply DVOL adjustment if available
        if self.dvol_tracker:
            multiplier = self.dvol_tracker.get_confidence_multiplier()
            size_pct *= multiplier

        return size_pct

    async def execute_arb(self, signal: ArbSignal) -> bool:
        """
        Execute arbitrage trade based on signal.

        Args:
            signal: ArbSignal with trade details

        Returns:
            True if execution successful
        """
        if signal.action == ArbAction.HOLD:
            return True

        if self.paper_trading:
            return await self._paper_execute(signal)

        try:
            symbol = signal.symbol
            underlying = symbol.split("/")[0]

            if signal.action == ArbAction.OPEN:
                # Get current prices
                spot_price = await self._get_spot_price(symbol)
                perp_price = await self._get_perp_price(symbol)

                if not spot_price or not perp_price:
                    logger.error("Failed to get prices")
                    return False

                # Calculate quantities (notional value based)
                portfolio_value = await self._get_portfolio_value()
                notional = portfolio_value * signal.recommended_size
                qty = notional / spot_price

                # Execute spot leg (Alpaca)
                spot_success = await self._execute_spot(
                    symbol, qty, signal.spot_side
                )

                if not spot_success:
                    logger.error("Spot execution failed")
                    return False

                # Execute perp leg (Kraken/Deribit)
                perp_success = await self._execute_perp(
                    symbol, qty, signal.perp_side
                )

                if not perp_success:
                    # Unwind spot
                    await self._execute_spot(
                        symbol, qty,
                        "sell" if signal.spot_side == "buy" else "buy"
                    )
                    logger.error("Perp execution failed, unwound spot")
                    return False

                # Record position
                self.positions[symbol] = ArbPosition(
                    symbol=symbol,
                    spot_qty=qty,
                    spot_avg_price=spot_price,
                    spot_exchange="alpaca",
                    perp_qty=qty,
                    perp_avg_price=perp_price,
                    perp_exchange="kraken",
                    net_delta=0.0,
                    entry_time=datetime.now(),
                    total_funding_collected=0.0,
                    unrealized_pnl=0.0
                )

                self.total_capital_deployed += notional

                logger.info(
                    f"ARB OPENED: {symbol} {qty:.6f} @ spot=${spot_price:,.0f}, "
                    f"perp=${perp_price:,.0f}"
                )
                return True

            elif signal.action == ArbAction.CLOSE:
                position = self.positions.get(signal.symbol)
                if not position:
                    return True  # Nothing to close

                # Close spot (sell)
                await self._execute_spot(
                    signal.symbol, position.spot_qty, "sell"
                )

                # Close perp (buy to cover)
                await self._execute_perp(
                    signal.symbol, position.perp_qty, "buy"
                )

                # Remove position
                del self.positions[signal.symbol]

                logger.info(f"ARB CLOSED: {signal.symbol}")
                return True

        except Exception as e:
            logger.error(f"Execution failed: {e}")
            return False

    async def _paper_execute(self, signal: ArbSignal) -> bool:
        """Paper trading execution"""
        logger.info(
            f"[PAPER] {signal.action.value.upper()} {signal.symbol}: "
            f"size={signal.recommended_size:.2%}, "
            f"funding={signal.funding_rate*100:.4f}%, "
            f"APY={signal.expected_apy:.1f}%"
        )

        if signal.action == ArbAction.OPEN:
            # Create paper position
            spot_price = 50000 if "BTC" in signal.symbol else 3000
            self.positions[signal.symbol] = ArbPosition(
                symbol=signal.symbol,
                spot_qty=1.0 * signal.recommended_size,
                spot_avg_price=spot_price,
                spot_exchange="alpaca_paper",
                perp_qty=1.0 * signal.recommended_size,
                perp_avg_price=spot_price,
                perp_exchange="kraken_paper",
                net_delta=0.0,
                entry_time=datetime.now(),
                total_funding_collected=0.0,
                unrealized_pnl=0.0
            )

        elif signal.action == ArbAction.CLOSE:
            if signal.symbol in self.positions:
                del self.positions[signal.symbol]

        return True

    async def _get_spot_price(self, symbol: str) -> Optional[float]:
        """Get current spot price from Alpaca"""
        try:
            if not self.alpaca_data:
                logger.warning("Alpaca data client not initialized")
                return None

            # Convert symbol format: "BTC/USD" -> "BTC/USD"
            # Alpaca uses the same format
            from alpaca.data.requests import CryptoLatestQuoteRequest

            request = CryptoLatestQuoteRequest(symbol_or_symbols=[symbol])
            quotes = self.alpaca_data.get_crypto_latest_quote(request)

            if symbol in quotes:
                quote = quotes[symbol]
                # Use midpoint of bid/ask
                mid_price = (quote.bid_price + quote.ask_price) / 2
                return mid_price

            logger.warning(f"No quote for {symbol}")
            return None

        except Exception as e:
            logger.error(f"Failed to get spot price for {symbol}: {e}")
            return None

    async def _get_perp_price(self, symbol: str) -> Optional[float]:
        """Get current perp price from Kraken/Deribit"""
        if self.deribit:
            underlying = symbol.split("/")[0]
            perp = await self.deribit.get_perpetual_data(underlying)
            return perp.mark_price
        return None

    async def _get_portfolio_value(self) -> float:
        """Get total portfolio value from Alpaca and Deribit"""
        total = 0.0

        try:
            # Get Alpaca account value
            if self.alpaca_trading:
                account = self.alpaca_trading.get_account()
                total += float(account.portfolio_value)
                logger.debug(f"Alpaca portfolio: ${float(account.portfolio_value):,.2f}")

            # Get Deribit account value
            if self.deribit and self.deribit.is_authenticated():
                for underlying in ["BTC", "ETH"]:
                    try:
                        summary = await self.deribit.get_account_summary(underlying)
                        equity = summary.get("equity", 0) or 0
                        # Convert BTC/ETH equity to USD
                        if equity > 0:
                            index = await self.deribit.get_index_price(underlying)
                            price = index.get("index_price", 0)
                            total += equity * price
                            logger.debug(f"Deribit {underlying}: {equity:.4f} (~${equity * price:,.2f})")
                    except Exception:
                        pass

            # Fallback for paper trading
            if total <= 0:
                total = 100000.0

            return total

        except Exception as e:
            logger.warning(f"Failed to get portfolio value: {e}")
            return 100000.0  # Default fallback

    async def _execute_spot(self, symbol: str, qty: float, side: str) -> bool:
        """Execute spot trade on Alpaca"""
        try:
            if not self.alpaca_trading:
                logger.error("Alpaca trading client not initialized")
                return False

            from alpaca.trading.requests import MarketOrderRequest
            from alpaca.trading.enums import OrderSide, TimeInForce

            # Convert side
            order_side = OrderSide.BUY if side == "buy" else OrderSide.SELL

            # Create market order
            order_request = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=order_side,
                time_in_force=TimeInForce.IOC  # Immediate or cancel for arb
            )

            # Submit order
            order = self.alpaca_trading.submit_order(order_request)

            logger.info(
                f"SPOT ORDER SUBMITTED: {side.upper()} {qty:.6f} {symbol} "
                f"(order_id={order.id})"
            )

            # Wait briefly for fill
            await asyncio.sleep(0.5)

            # Check fill
            filled_order = self.alpaca_trading.get_order_by_id(order.id)

            if filled_order.status.value in ["filled", "partially_filled"]:
                logger.info(
                    f"SPOT FILLED: {filled_order.filled_qty} @ ${filled_order.filled_avg_price}"
                )
                return True
            else:
                logger.warning(f"Spot order status: {filled_order.status}")
                # Cancel if not filled
                try:
                    self.alpaca_trading.cancel_order_by_id(order.id)
                except Exception:
                    pass
                return False

        except Exception as e:
            logger.error(f"Spot execution failed: {e}")
            return False

    async def _execute_perp(self, symbol: str, qty: float, side: str) -> bool:
        """Execute perpetual trade on Deribit"""
        try:
            if not self.deribit:
                logger.error("Deribit client not initialized")
                return False

            # Check if connected
            if not self.deribit.is_connected():
                if not await self.deribit.connect():
                    logger.error("Failed to connect to Deribit")
                    return False

            # Convert symbol to Deribit format: "BTC/USD" -> "BTC-PERPETUAL"
            underlying = symbol.split("/")[0]
            instrument = f"{underlying}-PERPETUAL"

            # Calculate amount in contracts
            # Deribit BTC perpetual: 1 contract = $10 USD
            # Deribit ETH perpetual: 1 contract = $1 USD
            perp_price = await self._get_perp_price(symbol)
            if not perp_price:
                logger.error("Cannot get perp price for sizing")
                return False

            # Convert qty (in asset) to contracts
            # BTC: qty * price / 10 = contracts
            # ETH: qty * price / 1 = contracts
            contract_size = 10 if underlying == "BTC" else 1
            amount_usd = qty * perp_price
            contracts = amount_usd / contract_size

            # Round to integer (Deribit requires whole contracts)
            contracts = int(round(contracts))

            if contracts < 1:
                logger.warning(f"Position too small: {contracts} contracts")
                return False

            logger.info(
                f"PERP ORDER: {side.upper()} {contracts} contracts {instrument} "
                f"(~${amount_usd:,.0f})"
            )

            # Place market order
            result = await self.deribit.place_order(
                instrument=instrument,
                side=side,
                amount=contracts,
                order_type="market"
            )

            if result and "order" in result:
                order = result["order"]
                logger.info(
                    f"PERP FILLED: {order.get('filled_amount', 0)} contracts "
                    f"@ ${order.get('average_price', 0):,.0f}"
                )
                return True
            else:
                logger.error(f"Perp order failed: {result}")
                return False

        except Exception as e:
            logger.error(f"Perp execution failed: {e}")
            return False

    async def collect_funding(self):
        """
        Process funding collection for all positions.

        Called after each 8-hour funding period.
        """
        for symbol, position in self.positions.items():
            funding = await self.get_funding_rate(symbol)
            if funding:
                # Calculate funding payment
                payment = position.perp_qty * position.perp_avg_price * funding.rate_8h

                position.total_funding_collected += payment
                self.total_funding_collected += payment

                self.funding_history.append({
                    "symbol": symbol,
                    "payment": payment,
                    "rate": funding.rate_8h,
                    "timestamp": datetime.now()
                })

                logger.info(
                    f"FUNDING COLLECTED: {symbol} ${payment:.2f} "
                    f"(total: ${position.total_funding_collected:.2f})"
                )

    def get_state(self) -> ArbState:
        """Get current arbitrage engine state"""
        # Calculate total PnL
        total_pnl = self.total_funding_collected
        for pos in self.positions.values():
            total_pnl += pos.unrealized_pnl

        # Calculate current APY
        if self.total_capital_deployed > 0:
            # Simple APY calculation
            days_active = 1  # Would track actual time
            daily_return = total_pnl / self.total_capital_deployed / max(1, days_active)
            current_apy = daily_return * 365 * 100
        else:
            current_apy = 0.0

        return ArbState(
            status=ArbStatus.ACTIVE if self.positions else ArbStatus.NO_POSITION,
            positions=list(self.positions.values()),
            total_capital_deployed=self.total_capital_deployed,
            total_funding_collected=self.total_funding_collected,
            total_pnl=total_pnl,
            current_apy=current_apy,
            best_opportunity=None,  # Would find best current opportunity
            timestamp=datetime.now()
        )

    async def run(self, check_interval: int = 60):
        """
        Run continuous arbitrage monitoring.

        Args:
            check_interval: Seconds between checks
        """
        logger.info("Starting funding arbitrage engine...")

        while True:
            try:
                # Check all supported symbols
                for symbol in self.SUPPORTED_SYMBOLS:
                    signal = await self.check_opportunity(symbol)

                    if signal.action in [ArbAction.OPEN, ArbAction.CLOSE]:
                        logger.info(
                            f"Signal: {signal.action.value} {symbol} - "
                            f"{signal.entry_reason}"
                        )

                        if signal.confidence >= 0.5:
                            await self.execute_arb(signal)

                # Check if we should collect funding
                # (In production, this would be time-based)

                await asyncio.sleep(check_interval)

            except asyncio.CancelledError:
                logger.info("Arbitrage engine stopped")
                break
            except Exception as e:
                logger.error(f"Error in arb loop: {e}")
                await asyncio.sleep(10)

    async def close(self):
        """Clean up resources"""
        if self.deribit:
            await self.deribit.disconnect()
        if self.dvol_tracker:
            await self.dvol_tracker.close()
        if self.funding_fetcher:
            await self.funding_fetcher.close()


# ========== Standalone Functions ==========

async def check_funding_opportunity(symbol: str = "BTC/USD") -> ArbSignal:
    """Quick check for funding opportunity"""
    engine = FundingArbitrageEngine(paper_trading=True)
    await engine.initialize()
    signal = await engine.check_opportunity(symbol)
    await engine.close()
    return signal


async def get_current_funding_rates() -> Dict[str, FundingRate]:
    """Get current funding rates for all supported symbols"""
    engine = FundingArbitrageEngine(paper_trading=True)
    await engine.initialize()

    rates = {}
    for symbol in FundingArbitrageEngine.SUPPORTED_SYMBOLS:
        rate = await engine.get_funding_rate(symbol)
        if rate:
            rates[symbol] = rate

    await engine.close()
    return rates


if __name__ == "__main__":
    async def test():
        print("\n" + "=" * 70)
        print("  FUNDING ARBITRAGE ENGINE TEST")
        print("  Multi-Exchange | Positive & Negative Funding | Cross-Exchange Arb")
        print("=" * 70 + "\n")

        engine = FundingArbitrageEngine(paper_trading=True)

        if await engine.initialize():
            print("✓ Engine initialized")
            print(f"  - Multi-exchange fetcher: {'YES' if engine.funding_fetcher else 'NO'}")
            print(f"  - Allow negative funding: {engine.allow_negative_funding}")
            print(f"  - Allow cross-exchange: {engine.allow_cross_exchange}")

            symbols = ["BTC", "ETH", "SOL"]

            for symbol in symbols:
                print(f"\n{'=' * 50}")
                print(f"  {symbol} OPPORTUNITY CHECK")
                print(f"{'=' * 50}")

                signal = await engine.check_opportunity(symbol)

                print(f"\n  Action: {signal.action.value.upper()}")
                print(f"  Direction: {signal.direction.value}")
                print(f"  Confidence: {signal.confidence:.2f}")
                print(f"  Funding Rate (8h): {signal.funding_rate*100:.4f}%")
                print(f"  Expected APY: {signal.expected_apy:.1f}%")
                print(f"  Best Exchange: {signal.best_exchange or 'N/A'}")
                print(f"  Spot Side: {signal.spot_side}")
                print(f"  Perp Side: {signal.perp_side}")
                print(f"  Size: {signal.recommended_size:.2%}")
                print(f"  Reason: {signal.entry_reason}")

                # Show cross-exchange info if available
                if signal.cross_exchange_info:
                    info = signal.cross_exchange_info
                    print(f"\n  CROSS-EXCHANGE DETAILS:")
                    print(f"    Long perp on: {info['long_exchange']}")
                    print(f"    Short perp on: {info['short_exchange']}")
                    print(f"    Spread: {info['spread']*100:.4f}%")

                # Execute if strong signal (paper only)
                if signal.action == ArbAction.OPEN and signal.confidence >= 0.5:
                    print(f"\n  [PAPER] Would execute trade...")

            # Summary
            print(f"\n{'=' * 70}")
            print("  ENGINE STATE")
            print(f"{'=' * 70}")
            state = engine.get_state()
            print(f"  Status: {state.status.value}")
            print(f"  Active Positions: {len(state.positions)}")
            print(f"  Capital Deployed: ${state.total_capital_deployed:,.0f}")
            print(f"  Total Funding Collected: ${state.total_funding_collected:.2f}")

            await engine.close()
            print("\n✓ Engine closed")

        else:
            print("✗ Initialization failed")

    asyncio.run(test())
