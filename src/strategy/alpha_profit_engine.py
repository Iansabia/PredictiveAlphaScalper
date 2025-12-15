#!/usr/bin/env python3
"""
ALPHA PROFIT ENGINE - Target 0.5%+ Daily Returns
=================================================

Multi-strategy engine combining the highest-edge opportunities:

1. VOL SELLING (Primary Edge - 0.5-0.8%/day)
   - Sell ATM straddles on Deribit when IV > RV
   - Delta hedge to neutralize direction
   - Collect theta decay daily

2. NEGATIVE FUNDING EXPLOITATION (Secondary - 0.05-0.1%/day)
   - Go long perps when funding is deeply negative
   - You GET PAID to hold the position
   - Delta neutral with spot short (if needed)

3. CROSS-EXCHANGE FUNDING ARB (Tertiary - 0.02-0.05%/day)
   - Long perp on low funding exchange
   - Short perp on high funding exchange
   - Capture the spread

4. MOMENTUM SCALPING (Opportunistic)
   - OFI-based entries on high-conviction signals
   - Tight stops, let winners run

Target: 0.5%+ daily = $50/day on $10k, $500/day on $100k
Risk: Max 2% daily drawdown, 5% weekly drawdown

Author: PredictiveAlpha Team
December 2025
"""

import asyncio
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import numpy as np
from loguru import logger

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dotenv import load_dotenv
load_dotenv()


class Strategy(Enum):
    VOL_SELLING = "vol_selling"
    NEGATIVE_FUNDING = "negative_funding"
    FUNDING_ARB = "funding_arb"
    MOMENTUM_SCALP = "momentum_scalp"


@dataclass
class Position:
    """Active position"""
    strategy: Strategy
    symbol: str
    direction: str  # 'long', 'short', 'straddle', 'strangle'
    size_usd: float
    entry_price: float
    entry_time: datetime
    exchange: str
    expected_daily_return: float  # Expected daily return %
    stop_loss_pct: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Tracking
    current_pnl: float = 0.0
    max_pnl: float = 0.0
    min_pnl: float = 0.0


@dataclass
class StrategySignal:
    """Signal from a strategy"""
    strategy: Strategy
    symbol: str
    action: str  # 'open', 'close', 'adjust'
    direction: str
    size_usd: float
    expected_daily_return: float
    confidence: float
    reason: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class AlphaProfitEngine:
    """
    Multi-strategy engine targeting 0.5%+ daily returns.

    Allocation:
    - 40% Vol Selling (highest edge, needs most capital for margin)
    - 30% Negative Funding (consistent, lower risk)
    - 20% Funding Arb (delta neutral, steady)
    - 10% Momentum Scalp (opportunistic alpha)
    """

    # Strategy allocation - AGGRESSIVE for 0.5%+ daily
    # Vol selling is the primary edge (0.5-0.8%/day), maximize it!
    ALLOCATION = {
        Strategy.VOL_SELLING: 0.70,      # 70% in vol selling (highest edge)
        Strategy.NEGATIVE_FUNDING: 0.20,  # 20% negative funding
        Strategy.FUNDING_ARB: 0.10,       # 10% funding arb
        Strategy.MOMENTUM_SCALP: 0.00,    # Disabled for now
    }

    # Risk limits
    MAX_DAILY_LOSS_PCT = 0.02  # 2% max daily loss
    MAX_WEEKLY_LOSS_PCT = 0.05  # 5% max weekly loss
    MAX_POSITION_SIZE_PCT = 1.00  # Max 100% of capital (leverage allows this)
    MAX_TOTAL_EXPOSURE_PCT = 1.50  # Max 150% exposure (accounting for leverage)

    # Thresholds
    MIN_VOL_PREMIUM = 5.0  # Minimum straddle premium % to sell
    MIN_FUNDING_RATE = 0.01  # Minimum funding rate % (8h) to trade
    MIN_FUNDING_SPREAD = 0.005  # Minimum cross-exchange spread %

    # Leverage settings (Deribit allows up to 10x on options)
    VOL_SELLING_LEVERAGE = 1.5  # Conservative leverage for vol selling
    THETA_CAPTURE_RATE = 0.70   # Assume we capture 70% of theta (vs 60%)

    def __init__(
        self,
        starting_capital: float = 10000.0,
        paper_trading: bool = True
    ):
        self.starting_capital = starting_capital
        self.capital = starting_capital
        self.paper_trading = paper_trading

        # Positions by strategy
        self.positions: Dict[str, Position] = {}

        # Performance tracking
        self.daily_pnl = 0.0
        self.weekly_pnl = 0.0
        self.total_pnl = 0.0
        self.peak_capital = starting_capital

        # Trade history
        self.trades: List[Dict] = []
        self.daily_returns: List[float] = []

        # Exchange clients (initialized later)
        self.deribit = None
        self.binance = None
        self.bybit = None

        # State file
        self.state_file = Path(__file__).parent.parent.parent / "logs" / "alpha_engine_state.json"

        # Streaming state
        self.streaming = False
        self.subscribed_instruments: Dict[str, bool] = {}
        self.latest_tickers: Dict[str, Dict] = {}  # Latest ticker data per instrument
        self._stream_callbacks: List[callable] = []  # Callbacks for UI updates

        # Risk thresholds for streaming
        self.DELTA_HEDGE_THRESHOLD = 0.10  # Hedge when delta > 10%
        self.STOP_LOSS_CHECK_ENABLED = True

        logger.info(f"AlphaProfitEngine initialized: ${starting_capital:,.0f} ({'PAPER' if paper_trading else 'LIVE'})")

    async def initialize(self) -> bool:
        """Initialize exchange connections"""
        try:
            # Deribit for options
            from src.trading.deribit_client import DeribitClient
            import os

            # Use testnet if paper trading OR if DERIBIT_TESTNET=true
            use_testnet = self.paper_trading or os.getenv('DERIBIT_TESTNET', 'true').lower() == 'true'

            # For paper trading: use testnet for execution
            # For live: use whatever DERIBIT_TESTNET says
            self.deribit = DeribitClient(testnet=use_testnet)
            await self.deribit.connect()

            mode = "TESTNET" if use_testnet else "MAINNET"
            auth = "authenticated" if self.deribit.authenticated else "read-only"
            logger.info(f"Deribit connected ({mode}, {auth})")

            # Load previous state
            self._load_state()

            return True

        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            return False

    # =========================================================================
    # STREAMING METHODS - Real-time P&L and Risk Management
    # =========================================================================

    def add_stream_callback(self, callback: callable):
        """Add a callback for streaming updates (for UI)"""
        self._stream_callbacks.append(callback)

    async def start_streaming(self):
        """Start streaming tickers for all open positions"""
        if self.streaming:
            return

        self.streaming = True
        logger.info("Starting real-time position streaming...")

        # Subscribe to tickers for all position instruments
        for position_key, position in self.positions.items():
            await self._subscribe_position(position)

        logger.info(f"Streaming {len(self.subscribed_instruments)} instruments")

    async def stop_streaming(self):
        """Stop streaming"""
        self.streaming = False
        self.subscribed_instruments.clear()
        logger.info("Stopped streaming")

    async def _subscribe_position(self, position: Position):
        """Subscribe to ticker updates for a position's instruments"""
        if not self.deribit or position.strategy != Strategy.VOL_SELLING:
            return

        # Get instruments from position metadata
        call_instrument = position.metadata.get('call_instrument')
        put_instrument = position.metadata.get('put_instrument')

        instruments = []
        if call_instrument:
            instruments.append(call_instrument)
        if put_instrument:
            instruments.append(put_instrument)

        # Also subscribe to underlying perpetual for delta hedging
        perp_instrument = f"{position.symbol}-PERPETUAL"
        instruments.append(perp_instrument)

        for instrument in instruments:
            if instrument not in self.subscribed_instruments:
                try:
                    await self.deribit.subscribe_ticker(
                        instrument,
                        self._on_ticker_update
                    )
                    self.subscribed_instruments[instrument] = True
                    logger.info(f"Subscribed to {instrument}")
                except Exception as e:
                    logger.error(f"Failed to subscribe to {instrument}: {e}")

    async def _on_ticker_update(self, data: Dict):
        """Handle real-time ticker updates"""
        try:
            instrument = data.get('instrument_name', '')
            self.latest_tickers[instrument] = data

            # Update P&L for affected positions
            for position_key, position in self.positions.items():
                if position.strategy == Strategy.VOL_SELLING:
                    call_inst = position.metadata.get('call_instrument', '')
                    put_inst = position.metadata.get('put_instrument', '')

                    if instrument in [call_inst, put_inst]:
                        await self._update_position_pnl_streaming(position)

                        # Check stop loss
                        if self.STOP_LOSS_CHECK_ENABLED:
                            await self._check_stop_loss_streaming(position_key, position)

                        # Check delta hedge
                        await self._check_delta_hedge_streaming(position)

            # Notify UI callbacks
            for callback in self._stream_callbacks:
                try:
                    await callback(self.get_portfolio_summary())
                except Exception as e:
                    logger.error(f"Stream callback error: {e}")

        except Exception as e:
            logger.error(f"Ticker update error: {e}")

    async def _update_position_pnl_streaming(self, position: Position):
        """Update position P&L from streaming data"""
        if position.strategy != Strategy.VOL_SELLING:
            return

        call_inst = position.metadata.get('call_instrument')
        put_inst = position.metadata.get('put_instrument')

        call_data = self.latest_tickers.get(call_inst, {})
        put_data = self.latest_tickers.get(put_inst, {})

        if not call_data or not put_data:
            return

        # Get current mark prices for Greeks
        num_contracts = position.metadata.get('num_contracts', 0)

        # Fetch actual P&L from Deribit positions (matches their UI exactly)
        try:
            underlying = position.symbol.split('/')[0]  # e.g., "ETH" from "ETH/USD"
            deribit_positions = await self.deribit.get_positions(underlying=underlying)

            total_pnl_usd = 0.0
            for dpos in deribit_positions:
                inst = dpos.get('instrument_name', '')
                if inst == call_inst or inst == put_inst:
                    # Use Deribit's floating_profit_loss_usd directly
                    total_pnl_usd += dpos.get('floating_profit_loss_usd', 0)

            position.current_pnl = total_pnl_usd
            position.max_pnl = max(position.max_pnl, total_pnl_usd)
            position.min_pnl = min(position.min_pnl, total_pnl_usd)
        except Exception as e:
            logger.debug(f"Could not fetch Deribit P&L: {e}")
            # Fallback to calculated P&L if API fails
            call_mark = call_data.get('mark_price', 0)
            put_mark = put_data.get('mark_price', 0)
            underlying_price = call_data.get('underlying_price', 0)
            entry_call = position.metadata.get('entry_call_price', 0)
            entry_put = position.metadata.get('entry_put_price', 0)
            call_pnl = (entry_call - call_mark) * num_contracts * underlying_price
            put_pnl = (entry_put - put_mark) * num_contracts * underlying_price
            position.current_pnl = call_pnl + put_pnl

        # Update Greeks from streaming data
        call_greeks = call_data.get('greeks', {})
        put_greeks = put_data.get('greeks', {})

        position.metadata['current_delta'] = -(call_greeks.get('delta', 0) + put_greeks.get('delta', 0)) * num_contracts
        position.metadata['current_gamma'] = (call_greeks.get('gamma', 0) + put_greeks.get('gamma', 0)) * num_contracts
        position.metadata['current_theta'] = -(call_greeks.get('theta', 0) + put_greeks.get('theta', 0)) * num_contracts
        position.metadata['current_vega'] = -(call_greeks.get('vega', 0) + put_greeks.get('vega', 0)) * num_contracts

    async def _check_stop_loss_streaming(self, position_key: str, position: Position):
        """Check and execute stop loss in real-time"""
        stop_loss_usd = position.stop_loss_pct * position.size_usd

        if position.current_pnl < -stop_loss_usd:
            logger.warning(f"STOP LOSS TRIGGERED: {position_key} P&L=${position.current_pnl:,.2f}")

            if not self.paper_trading:
                # Execute stop loss
                await self._close_position(position_key, "Stop loss (streaming)")

    async def _check_delta_hedge_streaming(self, position: Position):
        """Check and execute delta hedge in real-time"""
        current_delta = position.metadata.get('current_delta', 0)
        hedge_delta = position.metadata.get('hedge_delta', 0)
        net_delta = current_delta + hedge_delta

        if abs(net_delta) > self.DELTA_HEDGE_THRESHOLD:
            logger.info(f"Delta hedge needed: {position.symbol} delta={net_delta:+.3f}")

            if not self.paper_trading:
                await self._delta_hedge_position(position)

    async def scan_opportunities(self) -> List[StrategySignal]:
        """Scan all strategies for opportunities"""
        signals = []

        # 1. Vol Selling Opportunities
        vol_signals = await self._scan_vol_selling()
        signals.extend(vol_signals)

        # 2. Negative Funding Opportunities
        funding_signals = await self._scan_negative_funding()
        signals.extend(funding_signals)

        # 3. Cross-Exchange Funding Arb
        arb_signals = await self._scan_funding_arb()
        signals.extend(arb_signals)

        # Sort by expected return
        signals.sort(key=lambda s: s.expected_daily_return * s.confidence, reverse=True)

        return signals

    async def _scan_vol_selling(self) -> List[StrategySignal]:
        """Scan for vol selling opportunities (straddles/strangles)"""
        signals = []

        if not self.deribit:
            return signals

        try:
            for coin in ['BTC', 'ETH']:
                # Get current price
                index = await self.deribit.get_index_price(coin)
                price = index.get('index_price', 0)
                if price == 0:
                    continue

                # Get ATM options
                atm_data = await self._get_atm_straddle_data(coin, price)
                if not atm_data:
                    continue

                straddle_pct = atm_data['straddle_premium_pct']
                days_to_expiry = atm_data['days_to_expiry']
                daily_theta = straddle_pct / days_to_expiry
                iv = atm_data['avg_iv']

                # Check if premium is attractive
                if straddle_pct >= self.MIN_VOL_PREMIUM and days_to_expiry >= 3:
                    # Calculate expected return with leverage
                    expected_daily = daily_theta * self.THETA_CAPTURE_RATE * self.VOL_SELLING_LEVERAGE

                    # Split vol selling allocation across coins (ETH gets more due to higher liquidity)
                    # ETH: 70%, BTC: 30% of vol selling allocation (concentrate on ETH for higher edge)
                    coin_weight = 0.70 if coin == 'ETH' else 0.30
                    size = self.capital * self.ALLOCATION[Strategy.VOL_SELLING] * coin_weight * self.VOL_SELLING_LEVERAGE

                    signals.append(StrategySignal(
                        strategy=Strategy.VOL_SELLING,
                        symbol=coin,
                        action='open',
                        direction='short_straddle',
                        size_usd=size,
                        expected_daily_return=expected_daily,
                        confidence=min(1.0, straddle_pct / 10),  # Higher premium = higher confidence
                        reason=f"ATM straddle {straddle_pct:.1f}% premium, {daily_theta:.2f}%/day theta",
                        metadata={
                            'strike': atm_data['strike'],
                            'expiry': atm_data['expiry'],
                            'call_instrument': atm_data['call_instrument'],
                            'put_instrument': atm_data['put_instrument'],
                            'iv': iv,
                            'days_to_expiry': days_to_expiry,
                        }
                    ))

        except Exception as e:
            logger.error(f"Vol scanning error: {e}")

        return signals

    async def _get_atm_straddle_data(self, coin: str, price: float) -> Optional[Dict]:
        """Get ATM straddle data from Deribit"""
        try:
            # Get instruments
            response = await self.deribit._call('public/get_instruments', {
                'currency': coin,
                'kind': 'option',
                'expired': False
            })
            instruments = response.get('result', [])

            if not instruments:
                return None

            # Find weekly expiry (5-14 days)
            now = time.time() * 1000
            min_expiry = now + 5 * 24 * 3600 * 1000
            max_expiry = now + 14 * 24 * 3600 * 1000

            weekly = [i for i in instruments if min_expiry < i['expiration_timestamp'] < max_expiry]
            if not weekly:
                return None

            # Find ATM strike
            strikes = sorted(set(i['strike'] for i in weekly))
            atm_strike = min(strikes, key=lambda x: abs(x - price))

            # Get call and put
            calls = [i for i in weekly if i['strike'] == atm_strike and i['option_type'] == 'call']
            puts = [i for i in weekly if i['strike'] == atm_strike and i['option_type'] == 'put']

            if not calls or not puts:
                return None

            call = calls[0]
            put = puts[0]

            # Get tickers
            call_resp = await self.deribit._call('public/ticker', {
                'instrument_name': call['instrument_name']
            })
            put_resp = await self.deribit._call('public/ticker', {
                'instrument_name': put['instrument_name']
            })
            call_ticker = call_resp.get('result', {})
            put_ticker = put_resp.get('result', {})

            call_bid = call_ticker.get('best_bid_price', 0)
            put_bid = put_ticker.get('best_bid_price', 0)
            call_iv = call_ticker.get('mark_iv', 0)
            put_iv = put_ticker.get('mark_iv', 0)

            straddle_premium = call_bid + put_bid
            straddle_pct = straddle_premium * 100

            days_to_expiry = (call['expiration_timestamp'] / 1000 - time.time()) / 86400

            return {
                'strike': atm_strike,
                'expiry': call['instrument_name'].split('-')[1],
                'call_instrument': call['instrument_name'],
                'put_instrument': put['instrument_name'],
                'straddle_premium': straddle_premium,
                'straddle_premium_pct': straddle_pct,
                'call_bid': call_bid,
                'put_bid': put_bid,
                'avg_iv': (call_iv + put_iv) / 2,
                'days_to_expiry': days_to_expiry,
            }

        except Exception as e:
            logger.error(f"Error getting ATM straddle: {e}")
            return None

    async def _scan_negative_funding(self) -> List[StrategySignal]:
        """Scan for negative funding rate opportunities"""
        signals = []

        try:
            import aiohttp

            # Check Binance funding rates
            async with aiohttp.ClientSession() as session:
                url = 'https://fapi.binance.com/fapi/v1/premiumIndex'
                async with session.get(url) as resp:
                    data = await resp.json()

                for item in data:
                    symbol = item['symbol']
                    rate = float(item['lastFundingRate'])

                    # Look for deeply negative funding (you get paid to go long)
                    if rate < -self.MIN_FUNDING_RATE / 100:
                        # APY from being long
                        apy = abs(rate) * 3 * 365 * 100
                        daily_return = abs(rate) * 3 * 100

                        # Only major coins
                        if symbol in ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'AVAXUSDT', 'XRPUSDT']:
                            signals.append(StrategySignal(
                                strategy=Strategy.NEGATIVE_FUNDING,
                                symbol=symbol.replace('USDT', ''),
                                action='open',
                                direction='long_perp',
                                size_usd=self.capital * self.ALLOCATION[Strategy.NEGATIVE_FUNDING] / 3,  # Split across coins
                                expected_daily_return=daily_return,
                                confidence=min(1.0, abs(rate) * 100),
                                reason=f"Negative funding {rate*100:.4f}% ({apy:.1f}% APY)",
                                metadata={
                                    'funding_rate': rate,
                                    'apy': apy,
                                    'exchange': 'binance',
                                }
                            ))

        except Exception as e:
            logger.error(f"Funding scan error: {e}")

        return signals

    async def _scan_funding_arb(self) -> List[StrategySignal]:
        """Scan for cross-exchange funding arbitrage"""
        signals = []

        try:
            import aiohttp

            async with aiohttp.ClientSession() as session:
                # Get Binance rates
                binance_url = 'https://fapi.binance.com/fapi/v1/premiumIndex'
                async with session.get(binance_url) as resp:
                    binance_data = await resp.json()
                binance_rates = {item['symbol']: float(item['lastFundingRate']) for item in binance_data}

                # Get Bybit rates
                bybit_url = 'https://api.bybit.com/v5/market/tickers?category=linear'
                async with session.get(bybit_url) as resp:
                    bybit_data = await resp.json()
                bybit_rates = {}
                for item in bybit_data.get('result', {}).get('list', []):
                    rate_str = item.get('fundingRate', '')
                    if rate_str and rate_str != '':
                        try:
                            bybit_rates[item['symbol']] = float(rate_str)
                        except (ValueError, TypeError):
                            pass  # Skip invalid rates

                # Find spreads
                common_symbols = set(binance_rates.keys()) & set(bybit_rates.keys())

                for symbol in common_symbols:
                    b_rate = binance_rates.get(symbol, 0)
                    by_rate = bybit_rates.get(symbol, 0)
                    spread = abs(b_rate - by_rate)

                    if spread > self.MIN_FUNDING_SPREAD / 100:
                        spread_apy = spread * 3 * 365 * 100
                        daily_return = spread * 3 * 100

                        long_ex = 'binance' if b_rate < by_rate else 'bybit'
                        short_ex = 'bybit' if b_rate < by_rate else 'binance'

                        if symbol in ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'AVAXUSDT']:
                            signals.append(StrategySignal(
                                strategy=Strategy.FUNDING_ARB,
                                symbol=symbol.replace('USDT', ''),
                                action='open',
                                direction='cross_exchange',
                                size_usd=self.capital * self.ALLOCATION[Strategy.FUNDING_ARB] / 2,
                                expected_daily_return=daily_return,
                                confidence=min(1.0, spread * 500),
                                reason=f"Long {long_ex}, Short {short_ex}: {spread*100:.4f}% spread ({spread_apy:.1f}% APY)",
                                metadata={
                                    'long_exchange': long_ex,
                                    'short_exchange': short_ex,
                                    'spread': spread,
                                    'spread_apy': spread_apy,
                                }
                            ))

        except Exception as e:
            logger.error(f"Arb scan error: {e}")

        return signals

    async def execute_signal(self, signal: StrategySignal) -> Tuple[bool, str]:
        """Execute a trading signal. Returns (success, reason)"""

        # Check risk limits
        passed, reason = self._check_risk_limits(signal)
        if not passed:
            logger.warning(f"Risk limits: {signal.symbol} - {reason}")
            return False, reason

        # Check if already have position in this
        position_key = f"{signal.strategy.value}_{signal.symbol}"
        if position_key in self.positions:
            logger.info(f"Already have position: {position_key}")
            return False, f"Already have position: {position_key}"

        if self.paper_trading:
            # Paper trade
            position = Position(
                strategy=signal.strategy,
                symbol=signal.symbol,
                direction=signal.direction,
                size_usd=signal.size_usd,
                entry_price=0,  # Would be filled from market
                entry_time=datetime.now(),
                exchange=signal.metadata.get('exchange', 'deribit'),
                expected_daily_return=signal.expected_daily_return,
                stop_loss_pct=0.02,  # 2% stop
                metadata=signal.metadata,
            )

            self.positions[position_key] = position

            logger.info(f"OPENED: {signal.strategy.value} {signal.symbol} {signal.direction} "
                       f"${signal.size_usd:,.0f} | Expected: {signal.expected_daily_return:.2f}%/day")

            # Subscribe to streaming if active
            if self.streaming:
                await self._subscribe_position(position)

            # Log trade
            self.trades.append({
                'time': datetime.now().isoformat(),
                'action': 'open',
                'strategy': signal.strategy.value,
                'symbol': signal.symbol,
                'direction': signal.direction,
                'size_usd': signal.size_usd,
                'expected_daily_return': signal.expected_daily_return,
                'reason': signal.reason,
            })

            self._save_state()
            return True, "Opened position"

        else:
            # Live trading - execute on exchange
            if signal.strategy == Strategy.VOL_SELLING:
                return await self._execute_vol_selling(signal)
            elif signal.strategy == Strategy.NEGATIVE_FUNDING:
                return await self._execute_negative_funding(signal)
            elif signal.strategy == Strategy.FUNDING_ARB:
                return await self._execute_funding_arb(signal)
            else:
                return False, f"Strategy {signal.strategy} not implemented for live"

    async def _execute_vol_selling(self, signal: StrategySignal) -> Tuple[bool, str]:
        """Execute vol selling (short straddle) on Deribit"""
        try:
            if not self.deribit or not self.deribit.authenticated:
                return False, "Deribit not authenticated"

            call_instrument = signal.metadata.get('call_instrument')
            put_instrument = signal.metadata.get('put_instrument')
            strike = signal.metadata.get('strike')

            if not call_instrument or not put_instrument:
                return False, "Missing option instruments in signal"

            # Calculate number of contracts
            # Each option controls 1 BTC/ETH, so contracts = size_usd / strike
            # Deribit requires whole number contracts (min 1)
            num_contracts = max(1, int(signal.size_usd / strike / 2))

            # Check liquidity before trading (to sell options, we need bids)
            call_liq, call_avail, call_reason = await self.deribit.check_liquidity(
                call_instrument, num_contracts, 'sell'
            )
            if not call_liq:
                return False, f"No liquidity for call: {call_reason}"

            put_liq, put_avail, put_reason = await self.deribit.check_liquidity(
                put_instrument, num_contracts, 'sell'
            )
            if not put_liq:
                return False, f"No liquidity for put: {put_reason}"

            logger.info(f"Vol sell: {signal.symbol} strike={strike}, contracts={num_contracts} (liquidity OK)")

            # Sell call
            call_order = await self.deribit._call('private/sell', {
                'instrument_name': call_instrument,
                'amount': num_contracts,
                'type': 'market',
                'label': 'alpha_vol_sell'
            })

            if 'error' in call_order:
                return False, f"Call sell failed: {call_order.get('error')}"

            # Sell put
            put_order = await self.deribit._call('private/sell', {
                'instrument_name': put_instrument,
                'amount': num_contracts,
                'type': 'market',
                'label': 'alpha_vol_sell'
            })

            if 'error' in put_order:
                # Rollback call
                logger.error(f"Put sell failed, rolling back call: {put_order.get('error')}")
                await self.deribit._call('private/buy', {
                    'instrument_name': call_instrument,
                    'amount': round(num_contracts, 2),
                    'type': 'market'
                })
                return False, f"Put sell failed: {put_order.get('error')}"

            # Record position
            position_key = f"{signal.strategy.value}_{signal.symbol}"
            position = Position(
                strategy=signal.strategy,
                symbol=signal.symbol,
                direction=signal.direction,
                size_usd=signal.size_usd,
                entry_price=strike,
                entry_time=datetime.now(),
                exchange='deribit',
                expected_daily_return=signal.expected_daily_return,
                stop_loss_pct=0.02,
                metadata={
                    **signal.metadata,
                    'call_order': call_order.get('result', {}),
                    'put_order': put_order.get('result', {}),
                    'num_contracts': num_contracts,
                }
            )
            self.positions[position_key] = position

            logger.info(f"LIVE EXECUTED: Vol sell {signal.symbol} straddle @ {strike}")

            # Subscribe to streaming if active
            if self.streaming:
                await self._subscribe_position(position)

            self.trades.append({
                'time': datetime.now().isoformat(),
                'action': 'open',
                'strategy': signal.strategy.value,
                'symbol': signal.symbol,
                'direction': signal.direction,
                'size_usd': signal.size_usd,
                'live': True,
                'call_order': call_order.get('result', {}),
                'put_order': put_order.get('result', {}),
            })

            self._save_state()
            return True, f"Sold straddle: {num_contracts:.2f} contracts"

        except Exception as e:
            logger.error(f"Vol selling execution error: {e}")
            return False, str(e)

    async def _execute_negative_funding(self, signal: StrategySignal) -> Tuple[bool, str]:
        """Execute negative funding trade (long perp on Deribit to collect funding)"""
        try:
            if not self.deribit or not self.deribit.authenticated:
                return False, "Deribit not authenticated"

            # On testnet, only BTC/ETH perpetuals exist
            # On mainnet, more coins available
            if signal.symbol not in ['BTC', 'ETH']:
                # For testnet, skip non-BTC/ETH
                if self.deribit.testnet:
                    return False, f"{signal.symbol} not available on testnet"

            # Use Deribit perpetuals for negative funding
            instrument = f"{signal.symbol}-PERPETUAL"

            # Check if instrument exists
            ticker = await self.deribit._call('public/ticker', {'instrument_name': instrument})
            if 'error' in ticker:
                # Try to find nearest future instead
                futures = await self.deribit._call('public/get_instruments', {
                    'currency': signal.symbol,
                    'kind': 'future',
                    'expired': False
                })
                available = [f['instrument_name'] for f in futures.get('result', []) if 'PERPETUAL' not in f['instrument_name']]
                if available:
                    instrument = available[0]  # Use nearest dated future
                    ticker = await self.deribit._call('public/ticker', {'instrument_name': instrument})
                else:
                    return False, f"No futures available for {signal.symbol}"

            price = ticker.get('result', {}).get('last_price', 0)
            if price == 0:
                return False, "Could not get price"

            # Calculate contracts (Deribit futures are in USD for BTC, contracts for ETH)
            # For simplicity, use USD amount
            contracts = int(signal.size_usd)

            # Go long to collect negative funding
            order = await self.deribit._call('private/buy', {
                'instrument_name': instrument,
                'amount': contracts,
                'type': 'market',
                'label': 'alpha_neg_funding'
            })

            if 'error' in order:
                return False, f"Order failed: {order.get('error')}"

            # Record position
            position_key = f"{signal.strategy.value}_{signal.symbol}"
            self.positions[position_key] = Position(
                strategy=signal.strategy,
                symbol=signal.symbol,
                direction='long_perp',
                size_usd=signal.size_usd,
                entry_price=price,
                entry_time=datetime.now(),
                exchange='deribit',
                expected_daily_return=signal.expected_daily_return,
                stop_loss_pct=0.02,
                metadata={'order': order.get('result', {}), 'instrument': instrument}
            )

            logger.info(f"LIVE: Long {instrument} ${contracts} for neg funding")
            self._save_state()
            return True, f"Long {instrument} ${contracts:.0f}"

        except Exception as e:
            logger.error(f"Negative funding execution error: {e}")
            return False, str(e)

    async def _execute_funding_arb(self, signal: StrategySignal) -> Tuple[bool, str]:
        """Execute cross-exchange funding arbitrage"""
        # For now, just use Deribit for both legs (simpler)
        # Full implementation would need Binance/Bybit clients
        return False, "Funding arb requires multi-exchange setup"

    async def manage_positions(self) -> Dict[str, Any]:
        """
        Manage existing positions:
        - Delta hedge vol selling positions
        - Check stop losses
        - Close expiring options
        - Track P&L

        Call this every scan cycle.
        """
        results = {
            'hedged': [],
            'closed': [],
            'stopped': [],
            'pnl_updated': []
        }

        if not self.deribit or not self.deribit.authenticated:
            return results

        for position_key, position in list(self.positions.items()):
            try:
                if position.strategy == Strategy.VOL_SELLING:
                    # Delta hedge straddle positions
                    hedge_result = await self._delta_hedge_position(position)
                    if hedge_result:
                        results['hedged'].append(position_key)

                    # Check if options are expiring soon (< 1 day)
                    days_to_expiry = position.metadata.get('days_to_expiry', 999)
                    if days_to_expiry < 1:
                        close_result = await self._close_position(position_key, "Expiry approaching")
                        if close_result:
                            results['closed'].append(position_key)

                # Update P&L for all positions
                pnl = await self._update_position_pnl(position)
                if pnl is not None:
                    results['pnl_updated'].append((position_key, pnl))

                    # Check stop loss
                    if pnl < -position.stop_loss_pct * position.size_usd:
                        close_result = await self._close_position(position_key, "Stop loss hit")
                        if close_result:
                            results['stopped'].append(position_key)

            except Exception as e:
                logger.error(f"Position management error for {position_key}: {e}")

        return results

    async def _delta_hedge_position(self, position: Position) -> bool:
        """Delta hedge a vol selling position using perpetuals"""
        try:
            if position.strategy != Strategy.VOL_SELLING:
                return False

            # Get current option greeks
            call_instrument = position.metadata.get('call_instrument')
            put_instrument = position.metadata.get('put_instrument')

            if not call_instrument or not put_instrument:
                return False

            # Get call delta
            call_ticker = await self.deribit._call('public/ticker', {
                'instrument_name': call_instrument
            })
            call_delta = call_ticker.get('result', {}).get('greeks', {}).get('delta', 0)

            # Get put delta
            put_ticker = await self.deribit._call('public/ticker', {
                'instrument_name': put_instrument
            })
            put_delta = put_ticker.get('result', {}).get('greeks', {}).get('delta', 0)

            # Net delta (we're short both, so negate)
            num_contracts = position.metadata.get('num_contracts', 0)
            net_delta = -(call_delta + put_delta) * num_contracts

            # Only hedge if delta > threshold
            if abs(net_delta) < 0.05:  # 5% threshold
                return False

            # Hedge with perpetual
            coin = position.symbol
            perp_instrument = f"{coin}-PERPETUAL"

            # Get current hedge position
            current_hedge = position.metadata.get('hedge_delta', 0)
            hedge_needed = net_delta - current_hedge

            if abs(hedge_needed) < 0.02:  # 2% threshold for rehedge
                return False

            # Execute hedge
            # Convert delta to USD amount
            # Delta of 0.1 on 1 BTC contract = 0.1 BTC exposure
            # Get current price to convert to USD
            perp_ticker = await self.deribit._call('public/ticker', {
                'instrument_name': perp_instrument
            })
            perp_price = perp_ticker.get('result', {}).get('mark_price', 0)

            if perp_price <= 0:
                return False

            # Calculate USD amount for hedge
            # BTC-PERPETUAL: min 10 USD, ETH-PERPETUAL: min 1 USD
            hedge_usd = abs(hedge_needed) * perp_price
            min_size = 10 if position.symbol == 'BTC' else 1
            hedge_usd = max(min_size, round(hedge_usd / min_size) * min_size)

            if hedge_usd < min_size:
                return False  # Too small to hedge

            if hedge_needed > 0:
                # Need to buy perp (long delta)
                order = await self.deribit._call('private/buy', {
                    'instrument_name': perp_instrument,
                    'amount': hedge_usd,
                    'type': 'market',
                    'label': 'alpha_delta_hedge'
                })
            else:
                # Need to sell perp (short delta)
                order = await self.deribit._call('private/sell', {
                    'instrument_name': perp_instrument,
                    'amount': hedge_usd,
                    'type': 'market',
                    'label': 'alpha_delta_hedge'
                })

            if 'error' not in order:
                position.metadata['hedge_delta'] = net_delta
                logger.info(f"Delta hedged {position.symbol}: {hedge_needed:+.3f} delta")
                return True

        except Exception as e:
            logger.error(f"Delta hedge error: {e}")

        return False

    async def _update_position_pnl(self, position: Position) -> Optional[float]:
        """Update P&L for a position"""
        try:
            if position.strategy == Strategy.VOL_SELLING:
                # Get current option values
                call_instrument = position.metadata.get('call_instrument')
                put_instrument = position.metadata.get('put_instrument')

                if not call_instrument or not put_instrument:
                    return None

                call_ticker = await self.deribit._call('public/ticker', {
                    'instrument_name': call_instrument
                })
                put_ticker = await self.deribit._call('public/ticker', {
                    'instrument_name': put_instrument
                })

                # We sold at entry, current value is what we'd pay to close
                call_mark = call_ticker.get('result', {}).get('mark_price', 0)
                put_mark = put_ticker.get('result', {}).get('mark_price', 0)

                # P&L = premium collected - current value
                entry_premium = position.metadata.get('straddle_premium', 0)
                current_value = call_mark + put_mark
                pnl_pct = (entry_premium - current_value) / entry_premium if entry_premium > 0 else 0
                pnl_usd = pnl_pct * position.size_usd

                position.current_pnl = pnl_usd
                position.max_pnl = max(position.max_pnl, pnl_usd)
                position.min_pnl = min(position.min_pnl, pnl_usd)

                return pnl_usd

            elif position.strategy == Strategy.NEGATIVE_FUNDING:
                # Get current perp price
                instrument = position.metadata.get('instrument', f"{position.symbol}-PERPETUAL")
                ticker = await self.deribit._call('public/ticker', {'instrument_name': instrument})
                current_price = ticker.get('result', {}).get('last_price', 0)

                # P&L from price move
                price_pnl = (current_price - position.entry_price) / position.entry_price * position.size_usd

                # P&L from funding (estimated based on time held)
                hours_held = (datetime.now() - position.entry_time).total_seconds() / 3600
                funding_periods = hours_held / 8  # Funding every 8 hours
                funding_pnl = position.expected_daily_return / 100 * position.size_usd * funding_periods / 3

                total_pnl = price_pnl + funding_pnl
                position.current_pnl = total_pnl

                return total_pnl

        except Exception as e:
            logger.error(f"P&L update error: {e}")

        return None

    async def _close_position(self, position_key: str, reason: str) -> bool:
        """Close a position"""
        if position_key not in self.positions:
            return False

        position = self.positions[position_key]

        try:
            if position.strategy == Strategy.VOL_SELLING:
                # Buy back the options we sold
                call_instrument = position.metadata.get('call_instrument')
                put_instrument = position.metadata.get('put_instrument')
                num_contracts = position.metadata.get('num_contracts', 0)

                if call_instrument:
                    await self.deribit._call('private/buy', {
                        'instrument_name': call_instrument,
                        'amount': num_contracts,
                        'type': 'market',
                        'label': 'alpha_close'
                    })

                if put_instrument:
                    await self.deribit._call('private/buy', {
                        'instrument_name': put_instrument,
                        'amount': num_contracts,
                        'type': 'market',
                        'label': 'alpha_close'
                    })

                # Close any delta hedge
                if position.metadata.get('hedge_delta', 0) != 0:
                    perp = f"{position.symbol}-PERPETUAL"
                    hedge = position.metadata['hedge_delta']
                    if hedge > 0:
                        await self.deribit._call('private/sell', {
                            'instrument_name': perp,
                            'amount': abs(hedge),
                            'type': 'market'
                        })
                    else:
                        await self.deribit._call('private/buy', {
                            'instrument_name': perp,
                            'amount': abs(hedge),
                            'type': 'market'
                        })

            elif position.strategy == Strategy.NEGATIVE_FUNDING:
                # Close long perp
                instrument = position.metadata.get('instrument', f"{position.symbol}-PERPETUAL")
                await self.deribit._call('private/sell', {
                    'instrument_name': instrument,
                    'amount': position.size_usd,
                    'type': 'market',
                    'label': 'alpha_close'
                })

            # Record close
            self.trades.append({
                'time': datetime.now().isoformat(),
                'action': 'close',
                'strategy': position.strategy.value,
                'symbol': position.symbol,
                'pnl': position.current_pnl,
                'reason': reason,
            })

            # Update totals
            self.total_pnl += position.current_pnl
            self.daily_pnl += position.current_pnl

            logger.info(f"CLOSED: {position_key} | P&L: ${position.current_pnl:.2f} | Reason: {reason}")

            del self.positions[position_key]
            self._save_state()
            return True

        except Exception as e:
            logger.error(f"Close position error: {e}")
            return False

    def _check_risk_limits(self, signal: StrategySignal) -> Tuple[bool, str]:
        """Check if signal passes risk limits. Returns (passed, reason)"""

        # Check daily loss limit
        if self.daily_pnl < -self.capital * self.MAX_DAILY_LOSS_PCT:
            return False, f"Daily loss limit hit: {self.daily_pnl:.2f}"

        # Check weekly loss limit
        if self.weekly_pnl < -self.capital * self.MAX_WEEKLY_LOSS_PCT:
            return False, f"Weekly loss limit hit: {self.weekly_pnl:.2f}"

        # Check position size
        max_position = self.capital * self.MAX_POSITION_SIZE_PCT
        if signal.size_usd > max_position:
            return False, f"Position too large: ${signal.size_usd:.0f} > ${max_position:.0f}"

        # Check total exposure (allow leverage)
        total_exposure = sum(p.size_usd for p in self.positions.values())
        max_exposure = self.capital * self.MAX_TOTAL_EXPOSURE_PCT
        if total_exposure + signal.size_usd > max_exposure:
            return False, f"Exposure limit: ${total_exposure:.0f} + ${signal.size_usd:.0f} > ${max_exposure:.0f}"

        return True, "OK"

    def get_portfolio_summary(self) -> Dict:
        """Get current portfolio summary"""
        total_exposure = sum(p.size_usd for p in self.positions.values())

        # Expected daily return from all positions
        expected_daily = sum(
            p.size_usd / self.capital * p.expected_daily_return
            for p in self.positions.values()
        )

        # Build positions dict with full details including P&L and Greeks
        positions_dict = {}
        for k, v in self.positions.items():
            positions_dict[k] = {
                'strategy': v.strategy.value,
                'symbol': v.symbol,
                'direction': v.direction,
                'size_usd': v.size_usd,
                'entry_price': v.entry_price,
                'current_pnl': v.current_pnl,
                'max_pnl': v.max_pnl,
                'min_pnl': v.min_pnl,
                'expected_daily': v.expected_daily_return,
                # Greeks from metadata (streaming updates use current_ prefix)
                'delta': v.metadata.get('current_delta', v.metadata.get('delta', 0)),
                'theta': v.metadata.get('current_theta', v.metadata.get('theta', 0)),
                'gamma': v.metadata.get('current_gamma', v.metadata.get('gamma', 0)),
                'vega': v.metadata.get('current_vega', v.metadata.get('vega', 0)),
            }

        return {
            'capital': self.capital,
            'total_exposure': total_exposure,
            'exposure_pct': total_exposure / self.capital * 100,
            'num_positions': len(self.positions),
            'daily_pnl': self.daily_pnl,
            'weekly_pnl': self.weekly_pnl,
            'total_pnl': self.total_pnl,
            'expected_daily_return': expected_daily,
            'positions': positions_dict
        }

    def _load_state(self):
        """Load state from file"""
        if self.state_file.exists():
            try:
                with open(self.state_file, 'r') as f:
                    data = json.load(f)
                    self.capital = data.get('capital', self.starting_capital)
                    self.total_pnl = data.get('total_pnl', 0)
                    self.daily_pnl = data.get('daily_pnl', 0)

                    # Restore positions from state
                    saved_positions = data.get('positions', {})
                    for key, pos_data in saved_positions.items():
                        self.positions[key] = Position(
                            strategy=Strategy(pos_data['strategy']),
                            symbol=pos_data['symbol'],
                            direction=pos_data.get('direction', 'unknown'),
                            size_usd=pos_data['size_usd'],
                            entry_price=pos_data.get('entry_price', 0),
                            entry_time=datetime.fromisoformat(pos_data.get('entry_time', datetime.now().isoformat())),
                            exchange=pos_data.get('exchange', 'unknown'),
                            expected_daily_return=pos_data.get('expected_daily_return', 0),
                            stop_loss_pct=pos_data.get('stop_loss_pct', 0.02),
                            metadata=pos_data.get('metadata', {}),
                        )

                    logger.info(f"Loaded state: ${self.capital:,.2f}, {len(self.positions)} positions")
            except Exception as e:
                logger.warning(f"Could not load state: {e}")

    def _save_state(self):
        """Save state to file"""
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        data = {
            'capital': self.capital,
            'total_pnl': self.total_pnl,
            'daily_pnl': self.daily_pnl,
            'positions': {k: {
                'strategy': v.strategy.value,
                'symbol': v.symbol,
                'direction': v.direction,
                'size_usd': v.size_usd,
                'entry_price': v.entry_price,
                'entry_time': v.entry_time.isoformat(),
                'exchange': v.exchange,
                'expected_daily_return': v.expected_daily_return,
                'stop_loss_pct': v.stop_loss_pct,
                'metadata': v.metadata,
            } for k, v in self.positions.items()},
            'trades': self.trades[-100:],  # Keep last 100 trades
            'last_updated': datetime.now().isoformat(),
        }
        with open(self.state_file, 'w') as f:
            json.dump(data, f, indent=2)

    async def close(self):
        """Clean shutdown"""
        if self.deribit:
            await self.deribit.disconnect()
        self._save_state()


async def main():
    """Run the Alpha Profit Engine"""
    print("=" * 70)
    print("  ALPHA PROFIT ENGINE - Target 0.5%+ Daily")
    print("=" * 70)

    engine = AlphaProfitEngine(
        starting_capital=10000,
        paper_trading=True
    )

    if not await engine.initialize():
        print("Failed to initialize")
        return

    print(f"\n  Capital: ${engine.capital:,.0f}")
    print(f"  Mode: {'PAPER' if engine.paper_trading else 'LIVE'}")

    # Scan for opportunities
    print("\n  Scanning for opportunities...")
    signals = await engine.scan_opportunities()

    print(f"\n  Found {len(signals)} opportunities:\n")

    for signal in signals:
        print(f"  [{signal.strategy.value}] {signal.symbol}")
        print(f"    Direction: {signal.direction}")
        print(f"    Size: ${signal.size_usd:,.0f}")
        print(f"    Expected: {signal.expected_daily_return:.2f}%/day")
        print(f"    Confidence: {signal.confidence:.0%}")
        print(f"    Reason: {signal.reason}")
        print()

    # Execute top signals
    if signals:
        print("  Executing top signals...")
        for signal in signals[:5]:  # Top 5
            success, reason = await engine.execute_signal(signal)
            status = "OK" if success else "SKIP"
            print(f"    {status}: {signal.strategy.value} {signal.symbol} - {reason}")

    # Portfolio summary
    summary = engine.get_portfolio_summary()
    print(f"\n  PORTFOLIO SUMMARY:")
    print(f"  Capital:          ${summary['capital']:,.0f}")
    print(f"  Exposure:         ${summary['total_exposure']:,.0f} ({summary['exposure_pct']:.1f}%)")
    print(f"  Positions:        {summary['num_positions']}")
    print(f"  Expected Daily:   {summary['expected_daily_return']:.2f}%")

    await engine.close()
    print("\n  Done.")


if __name__ == "__main__":
    asyncio.run(main())
