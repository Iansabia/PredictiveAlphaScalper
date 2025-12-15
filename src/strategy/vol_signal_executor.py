"""
Volatility Signal Executor - Connects vol surface signals to Deribit execution.

Takes signals from vol_surface.py and executes them as actual options trades
on Deribit. Supports:
- ATM straddle/strangle trades
- Risk reversals (skew trades)
- Butterfly spreads
- Calendar spreads

Author: PredictiveAlpha Team
"""

import asyncio
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass
from loguru import logger

# Local imports
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.trading.deribit_client import DeribitClient, OptionContract
from src.alpha_trader.vol_surface import (
    VolatilitySurfaceAnalyzer,
    VolTradeSignal,
    VolTradeType,
    VolSignal,
    SurfaceArbitrageOpportunity
)
from src.alpha_trader.dvol_tracker import DVOLTracker


@dataclass
class ExecutedTrade:
    """Record of an executed vol trade"""
    trade_id: str
    underlying: str
    trade_type: VolTradeType
    direction: VolSignal
    legs: List[Dict[str, Any]]  # Executed legs with fills
    total_premium: float         # Net premium paid/received
    net_delta: float
    net_vega: float
    entry_time: datetime
    target_profit: float
    max_loss: float


class VolSignalExecutor:
    """
    Executes volatility signals from vol_surface.py on Deribit.

    Converts abstract vol signals into concrete options trades:
    - BUY_VOL -> Buy ATM straddle
    - SELL_VOL -> Sell ATM straddle
    - BUY_SKEW -> Buy OTM puts, sell OTM calls
    - SELL_SKEW -> Sell OTM puts, buy OTM calls
    - Butterfly -> Execute 4-leg butterfly spread
    - Calendar -> Execute calendar spread

    Usage:
        executor = VolSignalExecutor(testnet=True)
        await executor.initialize()

        # Execute a vol signal
        signal = analyzer.get_trade_signal()
        if signal.signal != VolSignal.NEUTRAL:
            trade = await executor.execute_signal(signal)
    """

    # Position limits
    MAX_DELTA = 0.5          # Max absolute delta per trade
    MAX_VEGA = 1000          # Max vega exposure ($)
    MAX_NOTIONAL = 5000      # Max notional per trade ($)
    MIN_EDGE = 0.5           # Minimum expected edge (%)

    # Strike selection
    STRADDLE_DELTA_TARGET = 0.50   # ATM
    STRANGLE_DELTA_TARGET = 0.30   # OTM for strangles
    WING_DELTA_TARGET = 0.15       # Wings for butterflies

    def __init__(
        self,
        deribit_api_key: Optional[str] = None,
        deribit_api_secret: Optional[str] = None,
        testnet: bool = True,
        paper_trading: bool = True
    ):
        self.api_key = deribit_api_key or os.getenv("DERIBIT_API_KEY")
        self.api_secret = deribit_api_secret or os.getenv("DERIBIT_API_SECRET")
        self.testnet = testnet
        self.paper_trading = paper_trading

        # Clients
        self.deribit: Optional[DeribitClient] = None
        self.vol_analyzer: Optional[VolatilitySurfaceAnalyzer] = None
        self.dvol_tracker: Optional[DVOLTracker] = None

        # Trade tracking
        self.active_trades: Dict[str, ExecutedTrade] = {}
        self.trade_history: List[ExecutedTrade] = []

        # State
        self.initialized = False

        logger.info(f"VolSignalExecutor initialized (testnet={testnet}, paper={paper_trading})")

    async def initialize(self, underlying: str = "BTC") -> bool:
        """Initialize all components"""
        try:
            # Initialize Deribit client
            self.deribit = DeribitClient(
                api_key=self.api_key,
                api_secret=self.api_secret,
                testnet=self.testnet
            )

            if not await self.deribit.connect():
                logger.error("Failed to connect to Deribit")
                return False

            logger.info("Deribit connected")

            # Initialize vol surface analyzer
            self.vol_analyzer = VolatilitySurfaceAnalyzer(underlying, testnet=self.testnet)
            if not await self.vol_analyzer.initialize():
                logger.warning("Vol analyzer initialization incomplete")

            # Initialize DVOL tracker for risk checks
            self.dvol_tracker = DVOLTracker(testnet=self.testnet)
            await self.dvol_tracker.initialize()

            self.initialized = True
            return True

        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            return False

    async def execute_signal(
        self,
        signal: VolTradeSignal,
        size_override: Optional[float] = None
    ) -> Optional[ExecutedTrade]:
        """
        Execute a volatility trade signal.

        Args:
            signal: VolTradeSignal from vol_surface.py
            size_override: Override position size (notional $)

        Returns:
            ExecutedTrade if successful, None otherwise
        """
        if signal.signal == VolSignal.NEUTRAL:
            logger.info("Signal is NEUTRAL - no trade")
            return None

        # Risk checks
        if not await self._pre_trade_checks(signal):
            return None

        # Calculate position size
        notional = size_override or self._calculate_size(signal)

        logger.info(f"Executing {signal.trade_type.value} {signal.signal.value} "
                   f"for ${notional:,.0f} notional")

        # Execute based on trade type
        if signal.trade_type == VolTradeType.ATM_STRADDLE:
            return await self._execute_straddle(signal, notional)

        elif signal.trade_type == VolTradeType.RISK_REVERSAL:
            return await self._execute_risk_reversal(signal, notional)

        elif signal.trade_type == VolTradeType.BUTTERFLY:
            return await self._execute_butterfly(signal, notional)

        elif signal.trade_type == VolTradeType.CALENDAR_SPREAD:
            return await self._execute_calendar(signal, notional)

        elif signal.trade_type == VolTradeType.IRON_CONDOR:
            return await self._execute_iron_condor(signal, notional)

        else:
            logger.warning(f"Unknown trade type: {signal.trade_type}")
            return None

    async def execute_arbitrage(
        self,
        opportunity: SurfaceArbitrageOpportunity
    ) -> Optional[ExecutedTrade]:
        """
        Execute a vol surface arbitrage opportunity.

        Args:
            opportunity: SurfaceArbitrageOpportunity from vol_surface.py

        Returns:
            ExecutedTrade if successful
        """
        if opportunity.confidence < 0.5:
            logger.info(f"Arbitrage confidence too low: {opportunity.confidence:.0%}")
            return None

        logger.info(f"Executing {opportunity.opportunity_type} arbitrage: "
                   f"{opportunity.description}")

        # Execute each leg
        executed_legs = []
        for leg in opportunity.legs:
            if self.paper_trading:
                # Paper trade - log only
                logger.info(f"[PAPER] {leg.get('side', 'buy').upper()} "
                           f"{leg.get('amount', 1)} {leg.get('instrument', 'UNKNOWN')}")
                executed_legs.append({
                    **leg,
                    "fill_price": leg.get("price", 0),
                    "status": "paper_filled"
                })
            else:
                # Live execution
                result = await self._execute_leg(leg)
                if result:
                    executed_legs.append(result)
                else:
                    # Failed leg - unwind previous legs
                    await self._unwind_legs(executed_legs)
                    return None

        # Create trade record
        trade = ExecutedTrade(
            trade_id=f"arb_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            underlying=opportunity.legs[0].get("underlying", "BTC") if opportunity.legs else "BTC",
            trade_type=VolTradeType.BUTTERFLY,  # Arbitrage is similar
            direction=VolSignal.NEUTRAL,  # Delta-neutral
            legs=executed_legs,
            total_premium=sum(l.get("fill_price", 0) * l.get("amount", 0)
                            for l in executed_legs),
            net_delta=0.0,  # Arbitrage should be delta-neutral
            net_vega=0.0,
            entry_time=datetime.now(),
            target_profit=opportunity.expected_profit,
            max_loss=opportunity.max_loss
        )

        self.active_trades[trade.trade_id] = trade
        logger.info(f"Arbitrage executed: {trade.trade_id}")

        return trade

    async def _pre_trade_checks(self, signal: VolTradeSignal) -> bool:
        """Pre-trade risk checks"""

        # Check minimum edge
        if signal.expected_edge < self.MIN_EDGE:
            logger.info(f"Expected edge too low: {signal.expected_edge:.2f}%")
            return False

        # Check confidence
        if signal.confidence < 0.3:
            logger.info(f"Signal confidence too low: {signal.confidence:.0%}")
            return False

        # Check DVOL regime
        if self.dvol_tracker:
            safe, reason = self.dvol_tracker.is_safe_for_trading()
            if not safe:
                logger.warning(f"DVOL risk check failed: {reason}")
                return False

        # Check existing exposure
        total_vega = sum(t.net_vega for t in self.active_trades.values())
        if abs(total_vega) > self.MAX_VEGA * 2:
            logger.warning(f"Total vega exposure too high: ${total_vega:,.0f}")
            return False

        return True

    def _calculate_size(self, signal: VolTradeSignal) -> float:
        """Calculate position size based on signal and risk"""

        # Base size on confidence and edge
        confidence_factor = min(1.0, signal.confidence)
        edge_factor = min(1.0, signal.expected_edge / 2.0)

        # DVOL adjustment
        dvol_mult = 1.0
        if self.dvol_tracker:
            dvol_mult = self.dvol_tracker.get_confidence_multiplier()

        # Calculate notional
        notional = self.MAX_NOTIONAL * confidence_factor * edge_factor * dvol_mult

        return max(100, notional)  # Minimum $100

    async def _execute_straddle(
        self,
        signal: VolTradeSignal,
        notional: float
    ) -> Optional[ExecutedTrade]:
        """Execute ATM straddle"""

        underlying = signal.underlying
        expiration = signal.target_expiration

        # Find ATM strike
        spot = await self._get_spot_price(underlying)
        atm_strike = self._round_to_strike(spot, underlying)

        # Find options
        call_instrument = self._format_instrument(underlying, expiration, atm_strike, "C")
        put_instrument = self._format_instrument(underlying, expiration, atm_strike, "P")

        # Calculate quantities
        # For straddle: buy/sell 1 call and 1 put
        call_price = await self._get_option_price(call_instrument)
        put_price = await self._get_option_price(put_instrument)

        if not call_price or not put_price:
            logger.error("Failed to get option prices")
            return None

        straddle_price = call_price + put_price
        contracts = max(1, int(notional / (straddle_price * spot)))

        # Direction
        side = "buy" if signal.signal == VolSignal.BUY_VOL else "sell"

        legs = []

        if self.paper_trading:
            logger.info(f"[PAPER] {side.upper()} {contracts} {call_instrument} @ {call_price:.4f}")
            logger.info(f"[PAPER] {side.upper()} {contracts} {put_instrument} @ {put_price:.4f}")

            legs = [
                {"instrument": call_instrument, "side": side, "amount": contracts,
                 "fill_price": call_price, "status": "paper_filled"},
                {"instrument": put_instrument, "side": side, "amount": contracts,
                 "fill_price": put_price, "status": "paper_filled"}
            ]
        else:
            # Live execution
            call_result = await self.deribit.place_order(
                instrument=call_instrument,
                side=side,
                amount=contracts,
                order_type="market"
            )

            put_result = await self.deribit.place_order(
                instrument=put_instrument,
                side=side,
                amount=contracts,
                order_type="market"
            )

            if call_result and put_result:
                legs = [
                    {"instrument": call_instrument, "side": side, "amount": contracts,
                     "fill_price": call_result.get("order", {}).get("average_price", call_price),
                     "order_id": call_result.get("order", {}).get("order_id")},
                    {"instrument": put_instrument, "side": side, "amount": contracts,
                     "fill_price": put_result.get("order", {}).get("average_price", put_price),
                     "order_id": put_result.get("order", {}).get("order_id")}
                ]

        # Calculate greeks (simplified)
        premium_sign = 1 if side == "buy" else -1
        total_premium = premium_sign * (call_price + put_price) * contracts * spot
        net_vega = premium_sign * contracts * 2  # Approximate vega

        trade = ExecutedTrade(
            trade_id=f"straddle_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            underlying=underlying,
            trade_type=VolTradeType.ATM_STRADDLE,
            direction=signal.signal,
            legs=legs,
            total_premium=total_premium,
            net_delta=0.0,  # Straddle is delta-neutral
            net_vega=net_vega,
            entry_time=datetime.now(),
            target_profit=signal.expected_edge,
            max_loss=signal.max_loss
        )

        self.active_trades[trade.trade_id] = trade

        logger.info(f"Straddle executed: {trade.trade_id}, premium=${total_premium:,.2f}")

        return trade

    async def _execute_risk_reversal(
        self,
        signal: VolTradeSignal,
        notional: float
    ) -> Optional[ExecutedTrade]:
        """Execute risk reversal (skew trade)"""

        underlying = signal.underlying
        expiration = signal.target_expiration

        spot = await self._get_spot_price(underlying)

        # For risk reversal: OTM put vs OTM call
        # BUY_SKEW = buy puts, sell calls (bearish skew)
        # SELL_SKEW = sell puts, buy calls (bullish skew)

        put_strike = self._round_to_strike(spot * 0.95, underlying)  # 5% OTM put
        call_strike = self._round_to_strike(spot * 1.05, underlying)  # 5% OTM call

        put_instrument = self._format_instrument(underlying, expiration, put_strike, "P")
        call_instrument = self._format_instrument(underlying, expiration, call_strike, "C")

        put_price = await self._get_option_price(put_instrument) or 0.01
        call_price = await self._get_option_price(call_instrument) or 0.01

        contracts = max(1, int(notional / (max(put_price, call_price) * spot)))

        if signal.signal == VolSignal.BUY_SKEW:
            put_side, call_side = "buy", "sell"
        else:
            put_side, call_side = "sell", "buy"

        legs = []

        if self.paper_trading:
            logger.info(f"[PAPER] {put_side.upper()} {contracts} {put_instrument} @ {put_price:.4f}")
            logger.info(f"[PAPER] {call_side.upper()} {contracts} {call_instrument} @ {call_price:.4f}")

            legs = [
                {"instrument": put_instrument, "side": put_side, "amount": contracts,
                 "fill_price": put_price, "status": "paper_filled"},
                {"instrument": call_instrument, "side": call_side, "amount": contracts,
                 "fill_price": call_price, "status": "paper_filled"}
            ]
        else:
            # Live execution
            put_result = await self.deribit.place_order(
                instrument=put_instrument,
                side=put_side,
                amount=contracts,
                order_type="market"
            )

            call_result = await self.deribit.place_order(
                instrument=call_instrument,
                side=call_side,
                amount=contracts,
                order_type="market"
            )

            if put_result and call_result:
                legs = [
                    {"instrument": put_instrument, "side": put_side, "amount": contracts,
                     "fill_price": put_result.get("order", {}).get("average_price", put_price)},
                    {"instrument": call_instrument, "side": call_side, "amount": contracts,
                     "fill_price": call_result.get("order", {}).get("average_price", call_price)}
                ]

        # Calculate premium
        put_premium = (1 if put_side == "buy" else -1) * put_price * contracts * spot
        call_premium = (1 if call_side == "buy" else -1) * call_price * contracts * spot
        total_premium = put_premium + call_premium

        # Risk reversal has directional delta
        net_delta = -0.3 * contracts if signal.signal == VolSignal.BUY_SKEW else 0.3 * contracts

        trade = ExecutedTrade(
            trade_id=f"rr_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            underlying=underlying,
            trade_type=VolTradeType.RISK_REVERSAL,
            direction=signal.signal,
            legs=legs,
            total_premium=total_premium,
            net_delta=net_delta,
            net_vega=0.0,  # Risk reversal is vega-neutral
            entry_time=datetime.now(),
            target_profit=signal.expected_edge,
            max_loss=signal.max_loss
        )

        self.active_trades[trade.trade_id] = trade

        logger.info(f"Risk reversal executed: {trade.trade_id}")

        return trade

    async def _execute_butterfly(
        self,
        signal: VolTradeSignal,
        notional: float
    ) -> Optional[ExecutedTrade]:
        """Execute butterfly spread"""

        underlying = signal.underlying
        expiration = signal.target_expiration

        spot = await self._get_spot_price(underlying)

        # Butterfly: buy 1 low, sell 2 middle, buy 1 high
        strike_step = 1000 if underlying == "BTC" else 50  # Strike spacing

        low_strike = self._round_to_strike(spot - strike_step, underlying)
        mid_strike = self._round_to_strike(spot, underlying)
        high_strike = self._round_to_strike(spot + strike_step, underlying)

        # Use calls for butterfly
        low_call = self._format_instrument(underlying, expiration, low_strike, "C")
        mid_call = self._format_instrument(underlying, expiration, mid_strike, "C")
        high_call = self._format_instrument(underlying, expiration, high_strike, "C")

        contracts = max(1, int(notional / (spot * 0.01)))  # Approximate sizing

        legs = []

        if self.paper_trading:
            logger.info(f"[PAPER] BUY {contracts} {low_call}")
            logger.info(f"[PAPER] SELL {2*contracts} {mid_call}")
            logger.info(f"[PAPER] BUY {contracts} {high_call}")

            legs = [
                {"instrument": low_call, "side": "buy", "amount": contracts, "status": "paper_filled"},
                {"instrument": mid_call, "side": "sell", "amount": 2*contracts, "status": "paper_filled"},
                {"instrument": high_call, "side": "buy", "amount": contracts, "status": "paper_filled"}
            ]
        else:
            # Live execution would go here
            pass

        trade = ExecutedTrade(
            trade_id=f"fly_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            underlying=underlying,
            trade_type=VolTradeType.BUTTERFLY,
            direction=signal.signal,
            legs=legs,
            total_premium=0,  # Calculate from actual fills
            net_delta=0.0,
            net_vega=contracts * -0.5,  # Short wing vol
            entry_time=datetime.now(),
            target_profit=signal.expected_edge,
            max_loss=signal.max_loss
        )

        self.active_trades[trade.trade_id] = trade

        return trade

    async def _execute_calendar(
        self,
        signal: VolTradeSignal,
        notional: float
    ) -> Optional[ExecutedTrade]:
        """Execute calendar spread"""

        underlying = signal.underlying

        spot = await self._get_spot_price(underlying)
        atm_strike = self._round_to_strike(spot, underlying)

        # Calendar: sell near-term, buy far-term
        near_exp = signal.target_expiration
        far_exp = near_exp + timedelta(days=30)

        near_call = self._format_instrument(underlying, near_exp, atm_strike, "C")
        far_call = self._format_instrument(underlying, far_exp, atm_strike, "C")

        contracts = max(1, int(notional / (spot * 0.02)))

        legs = []

        if self.paper_trading:
            logger.info(f"[PAPER] SELL {contracts} {near_call} (near)")
            logger.info(f"[PAPER] BUY {contracts} {far_call} (far)")

            legs = [
                {"instrument": near_call, "side": "sell", "amount": contracts, "status": "paper_filled"},
                {"instrument": far_call, "side": "buy", "amount": contracts, "status": "paper_filled"}
            ]

        trade = ExecutedTrade(
            trade_id=f"cal_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            underlying=underlying,
            trade_type=VolTradeType.CALENDAR_SPREAD,
            direction=signal.signal,
            legs=legs,
            total_premium=0,
            net_delta=0.0,
            net_vega=contracts * 0.5,  # Long calendar = long vega
            entry_time=datetime.now(),
            target_profit=signal.expected_edge,
            max_loss=signal.max_loss
        )

        self.active_trades[trade.trade_id] = trade

        return trade

    async def _execute_iron_condor(
        self,
        signal: VolTradeSignal,
        notional: float
    ) -> Optional[ExecutedTrade]:
        """Execute iron condor (range-bound vol)"""

        underlying = signal.underlying
        expiration = signal.target_expiration

        spot = await self._get_spot_price(underlying)

        # Iron condor strikes
        put_buy = self._round_to_strike(spot * 0.90, underlying)
        put_sell = self._round_to_strike(spot * 0.95, underlying)
        call_sell = self._round_to_strike(spot * 1.05, underlying)
        call_buy = self._round_to_strike(spot * 1.10, underlying)

        contracts = max(1, int(notional / (spot * 0.02)))

        legs = []

        if self.paper_trading:
            logger.info(f"[PAPER] Iron Condor: {contracts} contracts")
            logger.info(f"  Buy put {put_buy}, Sell put {put_sell}")
            logger.info(f"  Sell call {call_sell}, Buy call {call_buy}")

            legs = [
                {"strike": put_buy, "type": "P", "side": "buy", "amount": contracts},
                {"strike": put_sell, "type": "P", "side": "sell", "amount": contracts},
                {"strike": call_sell, "type": "C", "side": "sell", "amount": contracts},
                {"strike": call_buy, "type": "C", "side": "buy", "amount": contracts}
            ]

        trade = ExecutedTrade(
            trade_id=f"ic_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            underlying=underlying,
            trade_type=VolTradeType.IRON_CONDOR,
            direction=signal.signal,
            legs=legs,
            total_premium=0,
            net_delta=0.0,
            net_vega=contracts * -1.0,  # Short vol
            entry_time=datetime.now(),
            target_profit=signal.expected_edge,
            max_loss=signal.max_loss
        )

        self.active_trades[trade.trade_id] = trade

        return trade

    async def _get_spot_price(self, underlying: str) -> float:
        """Get current spot price"""
        if self.deribit:
            try:
                index = await self.deribit.get_index_price(underlying)
                return index.get("index_price", 50000 if underlying == "BTC" else 3000)
            except Exception:
                pass
        return 50000 if underlying == "BTC" else 3000

    async def _get_option_price(self, instrument: str) -> Optional[float]:
        """Get option price from orderbook"""
        if self.deribit:
            try:
                ob = await self.deribit.get_orderbook(instrument)
                if ob:
                    best_bid = ob.get("best_bid_price", 0)
                    best_ask = ob.get("best_ask_price", 0)
                    if best_bid and best_ask:
                        return (best_bid + best_ask) / 2
            except Exception as e:
                logger.warning(f"Failed to get price for {instrument}: {e}")
        return None

    def _round_to_strike(self, price: float, underlying: str) -> float:
        """Round price to valid strike"""
        if underlying == "BTC":
            return round(price / 1000) * 1000
        elif underlying == "ETH":
            return round(price / 25) * 25
        else:
            return round(price / 10) * 10

    def _format_instrument(
        self,
        underlying: str,
        expiration: datetime,
        strike: float,
        option_type: str
    ) -> str:
        """Format Deribit instrument name"""
        exp_str = expiration.strftime("%d%b%y").upper()
        return f"{underlying}-{exp_str}-{int(strike)}-{option_type}"

    async def _execute_leg(self, leg: Dict) -> Optional[Dict]:
        """Execute a single leg"""
        if not self.deribit:
            return None

        try:
            result = await self.deribit.place_order(
                instrument=leg.get("instrument"),
                side=leg.get("side", "buy"),
                amount=leg.get("amount", 1),
                order_type="market"
            )

            if result and "order" in result:
                return {
                    **leg,
                    "fill_price": result["order"].get("average_price"),
                    "order_id": result["order"].get("order_id"),
                    "status": "filled"
                }
        except Exception as e:
            logger.error(f"Leg execution failed: {e}")

        return None

    async def _unwind_legs(self, legs: List[Dict]):
        """Unwind executed legs (for failed trades)"""
        for leg in legs:
            reverse_side = "sell" if leg.get("side") == "buy" else "buy"
            try:
                await self.deribit.place_order(
                    instrument=leg.get("instrument"),
                    side=reverse_side,
                    amount=leg.get("amount", 1),
                    order_type="market"
                )
                logger.info(f"Unwound leg: {leg.get('instrument')}")
            except Exception as e:
                logger.error(f"Failed to unwind leg: {e}")

    def get_active_trades(self) -> List[ExecutedTrade]:
        """Get all active trades"""
        return list(self.active_trades.values())

    def get_total_exposure(self) -> Dict[str, float]:
        """Get total portfolio exposure"""
        total_delta = sum(t.net_delta for t in self.active_trades.values())
        total_vega = sum(t.net_vega for t in self.active_trades.values())
        total_premium = sum(t.total_premium for t in self.active_trades.values())

        return {
            "delta": total_delta,
            "vega": total_vega,
            "premium_paid": total_premium,
            "trade_count": len(self.active_trades)
        }

    async def close(self):
        """Clean up resources"""
        if self.deribit:
            await self.deribit.disconnect()
        if self.vol_analyzer:
            await self.vol_analyzer.close()
        if self.dvol_tracker:
            await self.dvol_tracker.close()


# ========== Standalone Test ==========

if __name__ == "__main__":
    async def test():
        print("\n" + "=" * 60)
        print("  VOL SIGNAL EXECUTOR TEST")
        print("=" * 60 + "\n")

        executor = VolSignalExecutor(testnet=True, paper_trading=True)

        if await executor.initialize("BTC"):
            print("Executor initialized")

            # Get vol surface state and signal
            if executor.vol_analyzer:
                print("\n--- Getting Vol Signal ---")

                surface_state = await executor.vol_analyzer.get_surface_state()
                print(f"Spot: ${surface_state.spot_price:,.0f}")
                print(f"ATM IV: {surface_state.atm_iv:.1f}%")
                print(f"GARCH IV: {surface_state.garch_iv:.1f}%")
                print(f"Spread: {surface_state.iv_spread:+.1f}%")

                signal = executor.vol_analyzer.get_trade_signal()
                print(f"\nSignal: {signal.signal.value}")
                print(f"Trade Type: {signal.trade_type.value}")
                print(f"Confidence: {signal.confidence:.0%}")
                print(f"Expected Edge: {signal.expected_edge:.2f}%")
                print(f"Reason: {signal.entry_reason}")

                # Execute if not neutral
                if signal.signal != VolSignal.NEUTRAL:
                    print("\n--- Executing Trade ---")
                    trade = await executor.execute_signal(signal, size_override=500)

                    if trade:
                        print(f"Trade ID: {trade.trade_id}")
                        print(f"Legs: {len(trade.legs)}")
                        print(f"Premium: ${trade.total_premium:,.2f}")
                        print(f"Net Delta: {trade.net_delta:.2f}")
                        print(f"Net Vega: {trade.net_vega:.2f}")
                else:
                    print("\n[No trade - signal is NEUTRAL]")

                # Check arbitrage opportunities
                print("\n--- Checking Arbitrage ---")
                opportunities = executor.vol_analyzer.detect_arbitrage()

                if opportunities:
                    for opp in opportunities:
                        print(f"  {opp.opportunity_type}: {opp.expected_profit:.2f}% expected")
                else:
                    print("  No arbitrage opportunities")

                # Show exposure
                print("\n--- Portfolio Exposure ---")
                exposure = executor.get_total_exposure()
                print(f"Delta: {exposure['delta']:.2f}")
                print(f"Vega: {exposure['vega']:.2f}")
                print(f"Premium: ${exposure['premium_paid']:,.2f}")
                print(f"Trades: {exposure['trade_count']}")

            await executor.close()
            print("\nExecutor closed")
        else:
            print("Initialization failed")

    asyncio.run(test())
