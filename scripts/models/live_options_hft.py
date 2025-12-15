#!/usr/bin/env python3
"""
HFT CRYPTO OPTIONS TRADING - ML-Powered Short-Term Options
============================================================

Ultra-short-term options trading using ML signals and Greeks management.

STRATEGIES:
1. GAMMA SCALPING - Buy options, delta hedge, profit from realized > implied vol
2. IV MEAN REVERSION - Trade IV spikes back to mean
3. 0DTE SCALPING - Day-of-expiry options with high gamma
4. MOMENTUM OPTIONS - Ride directional moves with leveraged options
5. STRADDLE SCALPING - Quick in/out on ATM straddles based on ML signals

KEY DIFFERENCES FROM LONG-TERM VOL SELLING:
- Holding period: Minutes to hours (not days)
- Uses ML for entry/exit timing
- Trades daily/weekly expirations (not monthly)
- Active delta management
- Higher frequency, smaller size per trade

Target: 0.5-2% daily through multiple small wins

Author: PredictiveAlpha Team
"""

import asyncio
import json
import time
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from collections import deque
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from loguru import logger
from dotenv import load_dotenv

load_dotenv()

from src.trading.deribit_client import DeribitClient
from src.alpha_trader.ui import OptionsDashboard

# Try to import ML engine, fall back to basic if not available
try:
    from src.alpha_trader.ml_adaptive_engine import MarketRegime, UnifiedMLEngine
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    # Fallback MarketRegime enum
    class MarketRegime(Enum):
        TRENDING_UP = "trending_up"
        TRENDING_DOWN = "trending_down"
        RANGING = "ranging"
        HIGH_VOLATILITY = "high_volatility"
        LOW_VOLATILITY = "low_volatility"
        BREAKOUT = "breakout"
        UNKNOWN = "unknown"

# Configure logging
logger.add(
    "logs/options_hft.log",
    rotation="10 MB",
    retention="7 days",
    level="INFO"
)


class OptionsStrategy(Enum):
    """HFT Options strategies"""
    GAMMA_SCALP = "gamma_scalp"        # Buy gamma, delta hedge
    IV_MEAN_REVERSION = "iv_reversion" # Fade IV spikes
    ZERO_DTE = "0dte"                  # Same-day expiry scalps
    MOMENTUM_CALLS = "momentum_calls"  # Ride pumps with calls
    MOMENTUM_PUTS = "momentum_puts"    # Ride dumps with puts
    STRADDLE_SCALP = "straddle_scalp"  # Quick straddle trades


@dataclass
class OptionsPosition:
    """Active options position"""
    strategy: OptionsStrategy
    instrument: str
    underlying: str
    direction: str  # 'long' or 'short'
    size: int  # Number of contracts
    entry_price: float
    entry_time: datetime
    entry_iv: float
    strike: float
    expiry: datetime
    option_type: str  # 'call', 'put', 'straddle'

    # Greeks at entry
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0

    # Tracking
    current_pnl: float = 0.0
    max_pnl: float = 0.0
    min_pnl: float = 0.0
    hedge_position: float = 0.0  # Delta hedge in underlying

    # Exit conditions
    target_pnl_pct: float = 0.02  # 2% target
    stop_loss_pct: float = 0.03   # 3% stop
    max_hold_minutes: int = 60    # Max 1 hour hold


@dataclass
class OptionsSignal:
    """ML-generated options signal"""
    strategy: OptionsStrategy
    underlying: str
    direction: str
    strike: float
    expiry: str  # Instrument suffix like "27DEC24"
    option_type: str
    confidence: float
    reason: str
    suggested_size_usd: float

    # ML features that generated signal
    iv_percentile: float = 0.0
    iv_zscore: float = 0.0
    momentum_score: float = 0.0
    regime: str = "unknown"


class OptionsHFTEngine:
    """
    High-Frequency Options Trading Engine with ML

    Uses MLAdaptiveEngine for:
    - Entry timing
    - Exit optimization
    - Regime detection
    - Risk adjustment
    """

    # Configuration
    CAPITAL = 100000  # $100k starting capital
    MAX_POSITION_PCT = 0.10  # 10% per position
    MAX_TOTAL_EXPOSURE = 0.50  # 50% max exposure

    # Strategy allocation
    STRATEGY_WEIGHTS = {
        OptionsStrategy.GAMMA_SCALP: 0.25,
        OptionsStrategy.IV_MEAN_REVERSION: 0.25,
        OptionsStrategy.ZERO_DTE: 0.15,
        OptionsStrategy.MOMENTUM_CALLS: 0.15,
        OptionsStrategy.MOMENTUM_PUTS: 0.10,
        OptionsStrategy.STRADDLE_SCALP: 0.10,
    }

    # IV thresholds
    IV_HIGH_PERCENTILE = 80  # Sell vol above this
    IV_LOW_PERCENTILE = 20   # Buy vol below this
    IV_MEAN_REVERSION_ZSCORE = 2.0  # Fade spikes > 2 std

    def __init__(self, capital: float = 100000, paper_trading: bool = True):
        self.capital = capital
        self.paper_trading = paper_trading
        self.positions: Dict[str, OptionsPosition] = {}
        self.deribit: Optional[DeribitClient] = None

        # ML Engine for signals (optional - strategy works without it)
        self.ml_engine = None
        if ML_AVAILABLE:
            try:
                self.ml_engine = UnifiedMLEngine(strategy_name="options_hft")
                logger.info("ML engine loaded for options HFT")
            except Exception as e:
                logger.warning(f"ML engine not available: {e}")

        # IV history for percentile/zscore calculations
        self.iv_history: Dict[str, deque] = {
            'BTC': deque(maxlen=1000),
            'ETH': deque(maxlen=1000)
        }

        # Price history for momentum
        self.price_history: Dict[str, deque] = {
            'BTC': deque(maxlen=500),
            'ETH': deque(maxlen=500)
        }

        # Performance tracking
        self.daily_pnl = 0.0
        self.total_trades = 0
        self.winning_trades = 0
        self.trade_history: List[Dict] = []

        # Streaming state
        self.streaming = False
        self.subscribed_instruments: Dict[str, bool] = {}
        self.latest_tickers: Dict[str, Dict] = {}
        self._stream_callbacks: List[callable] = []

        # State file
        self.state_file = Path("logs/options_hft_state.json")

    async def initialize(self) -> bool:
        """Initialize connections and load state"""
        try:
            # Connect to Deribit
            self.deribit = DeribitClient()
            if not await self.deribit.connect():
                logger.error("Failed to connect to Deribit")
                return False

            # Load historical IV for percentile calculations
            await self._load_iv_history()

            # Load state
            self._load_state()

            logger.info(f"Options HFT initialized - Capital: ${self.capital:,.0f}")
            return True

        except Exception as e:
            logger.error(f"Init error: {e}")
            return False

    async def _load_iv_history(self):
        """Load recent IV history for percentile calculations"""
        for underlying in ['BTC', 'ETH']:
            try:
                # Get DVOL (30-day IV index)
                dvol = await self.deribit._call('public/get_volatility_index_data', {
                    'currency': underlying,
                    'start_timestamp': int((datetime.now() - timedelta(days=30)).timestamp() * 1000),
                    'end_timestamp': int(datetime.now().timestamp() * 1000),
                    'resolution': '1h'
                })

                data = dvol.get('result', {}).get('data', [])
                for point in data:
                    iv = point[1] if len(point) > 1 else point.get('close', 0)
                    if iv > 0:
                        self.iv_history[underlying].append(iv)

                logger.info(f"Loaded {len(self.iv_history[underlying])} IV points for {underlying}")

            except Exception as e:
                logger.warning(f"Could not load IV history for {underlying}: {e}")
                # Use default IV range
                for iv in np.linspace(40, 80, 100):
                    self.iv_history[underlying].append(iv)

    def _calculate_iv_percentile(self, underlying: str, current_iv: float) -> float:
        """Calculate IV percentile (0-100)"""
        history = list(self.iv_history.get(underlying, []))
        if len(history) < 10:
            return 50.0
        return float(np.percentile(history, [i for i in range(101) if np.percentile(history, i) <= current_iv][-1]))

    def _calculate_iv_zscore(self, underlying: str, current_iv: float) -> float:
        """Calculate IV z-score from recent mean"""
        history = list(self.iv_history.get(underlying, []))
        if len(history) < 20:
            return 0.0
        mean = np.mean(history[-100:])  # Last 100 points
        std = np.std(history[-100:])
        if std == 0:
            return 0.0
        return (current_iv - mean) / std

    # ========== STREAMING METHODS ==========

    def add_stream_callback(self, callback: callable):
        """Add callback for streaming updates"""
        self._stream_callbacks.append(callback)

    async def start_streaming(self):
        """Start streaming tickers for all open positions"""
        if not self.deribit:
            return

        self.streaming = True
        logger.info("Starting real-time position streaming...")

        # Subscribe to all position instruments
        for key, position in self.positions.items():
            await self._subscribe_position(position)

        logger.info(f"Streaming {len(self.subscribed_instruments)} instruments")

    async def stop_streaming(self):
        """Stop streaming"""
        self.streaming = False
        logger.info("Stopped streaming")

    async def _subscribe_position(self, position: OptionsPosition):
        """Subscribe to ticker updates for a position's instrument"""
        if not self.deribit or not self.streaming:
            return

        instrument = position.instrument
        if instrument in self.subscribed_instruments:
            return

        try:
            await self.deribit.subscribe_ticker(
                instrument,
                callback=self._on_ticker_update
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
            for key, position in self.positions.items():
                if position.instrument == instrument:
                    await self._update_position_pnl_streaming(position)

            # Notify UI callbacks
            for callback in self._stream_callbacks:
                try:
                    await callback(self.get_summary())
                except Exception as e:
                    logger.error(f"Stream callback error: {e}")

        except Exception as e:
            logger.error(f"Ticker update error: {e}")

    async def _update_position_pnl_streaming(self, position: OptionsPosition):
        """Update position P&L from streaming data"""
        ticker_data = self.latest_tickers.get(position.instrument, {})
        if not ticker_data:
            return

        # Fetch actual P&L from Deribit positions (matches their UI exactly)
        try:
            deribit_positions = await self.deribit.get_positions(underlying=position.underlying)

            for dpos in deribit_positions:
                if dpos.get('instrument_name') == position.instrument:
                    # Use Deribit's floating_profit_loss_usd directly
                    pnl_usd = dpos.get('floating_profit_loss_usd', 0)
                    position.current_pnl = pnl_usd
                    position.max_pnl = max(position.max_pnl, pnl_usd)
                    position.min_pnl = min(position.min_pnl, pnl_usd)
                    break
        except Exception as e:
            # Fallback to calculated P&L if API fails
            current_price = ticker_data.get('mark_price', 0)
            underlying_price = ticker_data.get('underlying_price', 1)

            if position.direction == 'short':
                pnl = (position.entry_price - current_price) * position.size
            else:
                pnl = (current_price - position.entry_price) * position.size

            pnl_usd = pnl * underlying_price
            position.current_pnl = pnl_usd
            position.max_pnl = max(position.max_pnl, pnl_usd)
            position.min_pnl = min(position.min_pnl, pnl_usd)

        # Update Greeks from streaming
        greeks = ticker_data.get('greeks', {})
        if greeks:
            multiplier = -1 if position.direction == 'short' else 1
            position.delta = greeks.get('delta', 0) * position.size * multiplier
            position.gamma = greeks.get('gamma', 0) * position.size
            position.theta = greeks.get('theta', 0) * position.size * multiplier
            position.vega = greeks.get('vega', 0) * position.size * multiplier

    async def scan_opportunities(self) -> List[OptionsSignal]:
        """Scan for HFT options opportunities using ML"""
        signals = []

        for underlying in ['BTC', 'ETH']:
            try:
                # Get current market data
                ticker = await self.deribit._call('public/ticker', {
                    'instrument_name': f'{underlying}-PERPETUAL'
                })
                result = ticker.get('result', {})
                price = result.get('mark_price', 0)

                if price <= 0:
                    continue

                # Store price history
                self.price_history[underlying].append({
                    'price': price,
                    'time': datetime.now()
                })

                # Get DVOL (current IV)
                dvol = await self.deribit._call('public/get_index_price', {
                    'index_name': f'{underlying.lower()}_usd'
                })
                index_price = dvol.get('result', {}).get('index_price', price)

                # Get ATM options for current IV reading
                options_data = await self._get_atm_options(underlying, price)
                if not options_data:
                    continue

                current_iv = options_data.get('avg_iv', 50)

                # Store IV
                self.iv_history[underlying].append(current_iv)

                # Calculate signals
                iv_percentile = self._calculate_iv_percentile(underlying, current_iv)
                iv_zscore = self._calculate_iv_zscore(underlying, current_iv)
                momentum = self._calculate_momentum(underlying)
                regime = self._detect_regime(underlying)

                # Calculate ML features
                features = {
                    'price': price,
                    'iv': current_iv,
                    'iv_percentile': iv_percentile,
                    'iv_zscore': iv_zscore,
                    'momentum': momentum,
                    'regime': regime.value if hasattr(regime, 'value') else str(regime),
                    'hour': datetime.now().hour,
                    'day_of_week': datetime.now().weekday(),
                }

                # Generate strategy-specific signals

                # 1. GAMMA SCALPING - Buy options when IV is low, hedge delta
                if iv_percentile < self.IV_LOW_PERCENTILE and abs(momentum) > 0.5:
                    signals.append(OptionsSignal(
                        strategy=OptionsStrategy.GAMMA_SCALP,
                        underlying=underlying,
                        direction='long',
                        strike=options_data['atm_strike'],
                        expiry=options_data['near_expiry'],
                        option_type='straddle',
                        confidence=0.7 + (1 - iv_percentile/100) * 0.2,
                        reason=f"Low IV ({iv_percentile:.0f}%ile), momentum {momentum:+.2f}",
                        suggested_size_usd=self.capital * self.MAX_POSITION_PCT * 0.5,
                        iv_percentile=iv_percentile,
                        iv_zscore=iv_zscore,
                        momentum_score=momentum,
                        regime=regime.value if hasattr(regime, 'value') else str(regime)
                    ))

                # 2. IV MEAN REVERSION - Sell spikes
                if iv_zscore > self.IV_MEAN_REVERSION_ZSCORE:
                    signals.append(OptionsSignal(
                        strategy=OptionsStrategy.IV_MEAN_REVERSION,
                        underlying=underlying,
                        direction='short',
                        strike=options_data['atm_strike'],
                        expiry=options_data['near_expiry'],
                        option_type='straddle',
                        confidence=0.6 + min(0.3, (iv_zscore - 2) * 0.1),
                        reason=f"IV spike z={iv_zscore:.1f}, mean reversion expected",
                        suggested_size_usd=self.capital * self.MAX_POSITION_PCT * 0.3,
                        iv_percentile=iv_percentile,
                        iv_zscore=iv_zscore,
                        momentum_score=momentum,
                        regime=regime.value if hasattr(regime, 'value') else str(regime)
                    ))

                # 3. MOMENTUM CALLS/PUTS
                if momentum > 1.5 and regime in [MarketRegime.TRENDING_UP, MarketRegime.BREAKOUT]:
                    signals.append(OptionsSignal(
                        strategy=OptionsStrategy.MOMENTUM_CALLS,
                        underlying=underlying,
                        direction='long',
                        strike=options_data['otm_call_strike'],  # Slightly OTM
                        expiry=options_data['near_expiry'],
                        option_type='call',
                        confidence=0.5 + momentum * 0.1,
                        reason=f"Strong momentum {momentum:+.2f}, {regime}",
                        suggested_size_usd=self.capital * self.MAX_POSITION_PCT * 0.3,
                        iv_percentile=iv_percentile,
                        iv_zscore=iv_zscore,
                        momentum_score=momentum,
                        regime=regime.value if hasattr(regime, 'value') else str(regime)
                    ))
                elif momentum < -1.5 and regime in [MarketRegime.TRENDING_DOWN, MarketRegime.HIGH_VOLATILITY]:
                    signals.append(OptionsSignal(
                        strategy=OptionsStrategy.MOMENTUM_PUTS,
                        underlying=underlying,
                        direction='long',
                        strike=options_data['otm_put_strike'],  # Slightly OTM
                        expiry=options_data['near_expiry'],
                        option_type='put',
                        confidence=0.5 + abs(momentum) * 0.1,
                        reason=f"Strong down momentum {momentum:+.2f}, {regime}",
                        suggested_size_usd=self.capital * self.MAX_POSITION_PCT * 0.3,
                        iv_percentile=iv_percentile,
                        iv_zscore=iv_zscore,
                        momentum_score=momentum,
                        regime=regime.value if hasattr(regime, 'value') else str(regime)
                    ))

                # 4. 0DTE Scalping - Same day expiry
                if options_data.get('has_0dte'):
                    # Only trade 0DTE with strong signals
                    if abs(momentum) > 2.0:
                        opt_type = 'call' if momentum > 0 else 'put'
                        signals.append(OptionsSignal(
                            strategy=OptionsStrategy.ZERO_DTE,
                            underlying=underlying,
                            direction='long',
                            strike=options_data['atm_strike'],
                            expiry=options_data['0dte_expiry'],
                            option_type=opt_type,
                            confidence=0.4 + abs(momentum) * 0.1,  # Lower confidence, higher risk
                            reason=f"0DTE {opt_type} on momentum {momentum:+.2f}",
                            suggested_size_usd=self.capital * 0.02,  # Small size for 0DTE
                            iv_percentile=iv_percentile,
                            iv_zscore=iv_zscore,
                            momentum_score=momentum,
                            regime=regime.value if hasattr(regime, 'value') else str(regime)
                        ))

            except Exception as e:
                logger.error(f"Scan error for {underlying}: {e}")

        # Sort by confidence
        signals.sort(key=lambda x: x.confidence, reverse=True)
        return signals

    async def _get_atm_options(self, underlying: str, price: float) -> Optional[Dict]:
        """Get ATM option data with nearest expiry"""
        try:
            # Get available instruments
            instruments = await self.deribit._call('public/get_instruments', {
                'currency': underlying,
                'kind': 'option',
                'expired': False
            })

            options = instruments.get('result', [])
            if not options:
                return None

            # Find nearest expiry and ATM strike
            now = datetime.now()
            near_expiry = None
            near_expiry_date = None
            zero_dte_expiry = None

            # Standard strike intervals
            strike_interval = 1000 if underlying == 'BTC' else 50
            atm_strike = round(price / strike_interval) * strike_interval

            for opt in options:
                exp_ts = opt.get('expiration_timestamp', 0) / 1000
                exp_date = datetime.fromtimestamp(exp_ts)

                # Check for 0DTE
                if exp_date.date() == now.date():
                    zero_dte_expiry = opt.get('instrument_name', '').split('-')[1]

                # Find nearest non-0DTE expiry (at least 1 day out)
                days_to_exp = (exp_date - now).days
                if 1 <= days_to_exp <= 7:  # Weekly options
                    if near_expiry_date is None or exp_date < near_expiry_date:
                        near_expiry_date = exp_date
                        near_expiry = opt.get('instrument_name', '').split('-')[1]

            if not near_expiry:
                # Fall back to any available expiry
                for opt in options:
                    exp_ts = opt.get('expiration_timestamp', 0) / 1000
                    exp_date = datetime.fromtimestamp(exp_ts)
                    if exp_date > now:
                        near_expiry = opt.get('instrument_name', '').split('-')[1]
                        near_expiry_date = exp_date
                        break

            if not near_expiry:
                return None

            # Get ATM option IV
            call_name = f"{underlying}-{near_expiry}-{int(atm_strike)}-C"
            put_name = f"{underlying}-{near_expiry}-{int(atm_strike)}-P"

            call_ticker = await self.deribit._call('public/ticker', {
                'instrument_name': call_name
            })
            put_ticker = await self.deribit._call('public/ticker', {
                'instrument_name': put_name
            })

            call_iv = call_ticker.get('result', {}).get('mark_iv', 50)
            put_iv = put_ticker.get('result', {}).get('mark_iv', 50)
            avg_iv = (call_iv + put_iv) / 2

            # OTM strikes for directional trades
            otm_call_strike = atm_strike + strike_interval * 2  # 2 strikes OTM
            otm_put_strike = atm_strike - strike_interval * 2

            return {
                'atm_strike': atm_strike,
                'otm_call_strike': otm_call_strike,
                'otm_put_strike': otm_put_strike,
                'near_expiry': near_expiry,
                'near_expiry_date': near_expiry_date,
                'avg_iv': avg_iv,
                'call_iv': call_iv,
                'put_iv': put_iv,
                'has_0dte': zero_dte_expiry is not None,
                '0dte_expiry': zero_dte_expiry,
            }

        except Exception as e:
            logger.error(f"Error getting ATM options: {e}")
            return None

    def _calculate_momentum(self, underlying: str) -> float:
        """Calculate price momentum score (-3 to +3)"""
        history = list(self.price_history.get(underlying, []))
        if len(history) < 10:
            return 0.0

        prices = [h['price'] for h in history]

        # Short-term momentum (last 5 vs previous 5)
        if len(prices) >= 10:
            recent = np.mean(prices[-5:])
            prior = np.mean(prices[-10:-5])
            short_mom = (recent - prior) / prior * 100 if prior > 0 else 0
        else:
            short_mom = 0

        # Trend direction
        if len(prices) >= 20:
            trend = np.polyfit(range(len(prices[-20:])), prices[-20:], 1)[0]
            trend_score = np.sign(trend) * min(abs(trend) / (prices[-1] * 0.001), 1)
        else:
            trend_score = 0

        # Combine
        momentum = np.clip(short_mom * 0.5 + trend_score * 2, -3, 3)
        return float(momentum)

    def _detect_regime(self, underlying: str) -> MarketRegime:
        """Detect market regime from price/IV history"""
        prices = [h['price'] for h in self.price_history.get(underlying, [])]
        ivs = list(self.iv_history.get(underlying, []))

        if len(prices) < 20 or len(ivs) < 20:
            return MarketRegime.UNKNOWN

        # Calculate metrics
        returns = np.diff(prices[-50:]) / np.array(prices[-50:-1]) if len(prices) >= 50 else []
        vol = np.std(returns) * 100 if len(returns) > 5 else 0
        trend = np.mean(returns) * 100 if len(returns) > 5 else 0

        iv_recent = np.mean(ivs[-10:]) if len(ivs) >= 10 else 50
        iv_baseline = np.mean(ivs[-100:-10]) if len(ivs) >= 100 else 50

        # Classify
        if iv_recent > iv_baseline * 1.3:
            return MarketRegime.HIGH_VOLATILITY
        elif iv_recent < iv_baseline * 0.7:
            return MarketRegime.LOW_VOLATILITY
        elif trend > 0.1:
            return MarketRegime.TRENDING_UP
        elif trend < -0.1:
            return MarketRegime.TRENDING_DOWN
        elif vol < 0.5:
            return MarketRegime.RANGING
        else:
            return MarketRegime.UNKNOWN

    async def execute_signal(self, signal: OptionsSignal) -> Tuple[bool, str]:
        """Execute an options signal"""
        try:
            # Check risk limits
            current_exposure = sum(p.size * p.entry_price for p in self.positions.values())
            if current_exposure > self.capital * self.MAX_TOTAL_EXPOSURE:
                return False, "Max exposure reached"

            # Check if we already have position in this underlying
            for pos in self.positions.values():
                if pos.underlying == signal.underlying and pos.strategy == signal.strategy:
                    return False, "Already have position in strategy"

            # Build instrument name
            if signal.option_type == 'straddle':
                call_name = f"{signal.underlying}-{signal.expiry}-{int(signal.strike)}-C"
                put_name = f"{signal.underlying}-{signal.expiry}-{int(signal.strike)}-P"
            elif signal.option_type == 'call':
                call_name = f"{signal.underlying}-{signal.expiry}-{int(signal.strike)}-C"
                put_name = None
            else:
                call_name = None
                put_name = f"{signal.underlying}-{signal.expiry}-{int(signal.strike)}-P"

            # Calculate position size
            underlying_price = 0
            if call_name:
                ticker = await self.deribit._call('public/ticker', {'instrument_name': call_name})
                underlying_price = ticker.get('result', {}).get('underlying_price', 0)
            elif put_name:
                ticker = await self.deribit._call('public/ticker', {'instrument_name': put_name})
                underlying_price = ticker.get('result', {}).get('underlying_price', 0)

            if underlying_price <= 0:
                return False, "Could not get underlying price"

            # Number of contracts (1 contract = 1 underlying unit on Deribit)
            num_contracts = max(1, int(signal.suggested_size_usd / underlying_price))

            # Check liquidity before trading
            side = 'sell' if signal.direction == 'short' else 'buy'
            if call_name:
                call_liq, call_avail, call_reason = await self.deribit.check_liquidity(
                    call_name, num_contracts, side
                )
                if not call_liq:
                    return False, f"No liquidity for call: {call_reason}"

            if put_name:
                put_liq, put_avail, put_reason = await self.deribit.check_liquidity(
                    put_name, num_contracts, side
                )
                if not put_liq:
                    return False, f"No liquidity for put: {put_reason}"

            logger.info(f"Liquidity check passed for {signal.underlying} {signal.option_type}")

            # Execute
            if self.paper_trading:
                # Paper trade
                logger.info(f"PAPER: {signal.direction} {num_contracts} {signal.option_type} "
                           f"{signal.underlying} {signal.strike} {signal.expiry}")

                position = OptionsPosition(
                    strategy=signal.strategy,
                    instrument=call_name or put_name,
                    underlying=signal.underlying,
                    direction=signal.direction,
                    size=num_contracts,
                    entry_price=underlying_price * 0.05,  # Assume ~5% premium
                    entry_time=datetime.now(),
                    entry_iv=signal.iv_percentile,
                    strike=signal.strike,
                    expiry=datetime.now() + timedelta(days=7),
                    option_type=signal.option_type,
                )
            else:
                # Live execution
                if signal.option_type == 'straddle':
                    # Sell/buy both call and put
                    action = 'private/sell' if signal.direction == 'short' else 'private/buy'

                    call_order = await self.deribit._call(action, {
                        'instrument_name': call_name,
                        'amount': num_contracts,
                        'type': 'market',
                        'label': f'hft_{signal.strategy.value}'
                    })

                    put_order = await self.deribit._call(action, {
                        'instrument_name': put_name,
                        'amount': num_contracts,
                        'type': 'market',
                        'label': f'hft_{signal.strategy.value}'
                    })

                    if 'error' in call_order or 'error' in put_order:
                        error = call_order.get('error') or put_order.get('error')
                        return False, f"Order error: {error}"

                    call_fill = call_order.get('result', {}).get('order', {}).get('average_price', 0)
                    put_fill = put_order.get('result', {}).get('order', {}).get('average_price', 0)
                    entry_price = (call_fill + put_fill) / 2

                else:
                    # Single leg
                    instrument = call_name or put_name
                    action = 'private/sell' if signal.direction == 'short' else 'private/buy'

                    order = await self.deribit._call(action, {
                        'instrument_name': instrument,
                        'amount': num_contracts,
                        'type': 'market',
                        'label': f'hft_{signal.strategy.value}'
                    })

                    if 'error' in order:
                        return False, f"Order error: {order['error']}"

                    entry_price = order.get('result', {}).get('order', {}).get('average_price', 0)

                # Get Greeks
                ticker = await self.deribit._call('public/ticker', {
                    'instrument_name': call_name or put_name
                })
                greeks = ticker.get('result', {}).get('greeks', {})

                position = OptionsPosition(
                    strategy=signal.strategy,
                    instrument=call_name or put_name,
                    underlying=signal.underlying,
                    direction=signal.direction,
                    size=num_contracts,
                    entry_price=entry_price,
                    entry_time=datetime.now(),
                    entry_iv=ticker.get('result', {}).get('mark_iv', 50),
                    strike=signal.strike,
                    expiry=datetime.now() + timedelta(days=7),
                    option_type=signal.option_type,
                    delta=greeks.get('delta', 0),
                    gamma=greeks.get('gamma', 0),
                    theta=greeks.get('theta', 0),
                    vega=greeks.get('vega', 0),
                )

            # Store position
            key = f"{signal.underlying}_{signal.strategy.value}_{int(time.time())}"
            self.positions[key] = position
            self._save_state()

            # Subscribe to streaming for this position
            if self.streaming:
                await self._subscribe_position(position)

            return True, f"Opened {signal.option_type} position"

        except Exception as e:
            logger.error(f"Execute error: {e}")
            return False, str(e)

    async def manage_positions(self) -> Dict[str, List]:
        """Manage open positions - delta hedge, check exits"""
        results = {
            'hedged': [],
            'closed': [],
            'pnl_updated': []
        }

        for key, position in list(self.positions.items()):
            try:
                # Update P&L
                pnl = await self._update_position_pnl(position)
                results['pnl_updated'].append((key, pnl))

                # Check exit conditions
                pnl_pct = pnl / (position.entry_price * position.size) if position.entry_price > 0 else 0
                hold_minutes = (datetime.now() - position.entry_time).total_seconds() / 60

                should_exit = False
                exit_reason = ""

                # Target hit
                if position.direction == 'short':
                    if pnl_pct > position.target_pnl_pct:
                        should_exit = True
                        exit_reason = "Target hit"
                else:
                    if pnl_pct > position.target_pnl_pct:
                        should_exit = True
                        exit_reason = "Target hit"

                # Stop loss
                if pnl_pct < -position.stop_loss_pct:
                    should_exit = True
                    exit_reason = "Stop loss"

                # Time limit
                if hold_minutes > position.max_hold_minutes:
                    should_exit = True
                    exit_reason = "Time limit"

                if should_exit:
                    closed = await self._close_position(key, exit_reason)
                    if closed:
                        results['closed'].append(key)
                else:
                    # Delta hedge if gamma scalping
                    if position.strategy == OptionsStrategy.GAMMA_SCALP:
                        hedged = await self._delta_hedge(position)
                        if hedged:
                            results['hedged'].append(key)

            except Exception as e:
                logger.error(f"Position management error: {e}")

        return results

    async def _update_position_pnl(self, position: OptionsPosition) -> float:
        """Update position P&L"""
        try:
            ticker = await self.deribit._call('public/ticker', {
                'instrument_name': position.instrument
            })
            current_price = ticker.get('result', {}).get('mark_price', 0)

            if position.direction == 'short':
                pnl = (position.entry_price - current_price) * position.size
            else:
                pnl = (current_price - position.entry_price) * position.size

            # Convert to USD (prices are in underlying units)
            underlying_price = ticker.get('result', {}).get('underlying_price', 1)
            pnl_usd = pnl * underlying_price

            position.current_pnl = pnl_usd
            position.max_pnl = max(position.max_pnl, pnl_usd)
            position.min_pnl = min(position.min_pnl, pnl_usd)

            return pnl_usd

        except Exception as e:
            logger.error(f"P&L update error: {e}")
            return 0.0

    async def _delta_hedge(self, position: OptionsPosition) -> bool:
        """Delta hedge a position using perpetual"""
        try:
            # Get current delta
            ticker = await self.deribit._call('public/ticker', {
                'instrument_name': position.instrument
            })
            current_delta = ticker.get('result', {}).get('greeks', {}).get('delta', 0)

            # Position delta
            if position.direction == 'short':
                pos_delta = -current_delta * position.size
            else:
                pos_delta = current_delta * position.size

            # Net delta including hedge
            net_delta = pos_delta + position.hedge_position

            # Only hedge if delta > 10%
            if abs(net_delta) < 0.1:
                return False

            # Calculate hedge amount in USD
            underlying_price = ticker.get('result', {}).get('underlying_price', 0)
            hedge_usd = abs(net_delta) * underlying_price

            # Round to contract size
            min_size = 10 if position.underlying == 'BTC' else 1
            hedge_usd = max(min_size, round(hedge_usd / min_size) * min_size)

            if self.paper_trading:
                logger.info(f"PAPER HEDGE: {-net_delta:+.3f} delta via {position.underlying}-PERPETUAL")
                position.hedge_position -= net_delta
                return True

            # Execute hedge
            perp = f"{position.underlying}-PERPETUAL"
            if net_delta > 0:
                # Short perp to reduce long delta
                order = await self.deribit._call('private/sell', {
                    'instrument_name': perp,
                    'amount': hedge_usd,
                    'type': 'market',
                    'label': 'hft_delta_hedge'
                })
            else:
                # Long perp to reduce short delta
                order = await self.deribit._call('private/buy', {
                    'instrument_name': perp,
                    'amount': hedge_usd,
                    'type': 'market',
                    'label': 'hft_delta_hedge'
                })

            if 'error' not in order:
                position.hedge_position -= net_delta
                logger.info(f"Hedged {position.underlying}: {-net_delta:+.3f} delta")
                return True

        except Exception as e:
            logger.error(f"Delta hedge error: {e}")

        return False

    async def _close_position(self, key: str, reason: str) -> bool:
        """Close a position"""
        if key not in self.positions:
            return False

        position = self.positions[key]

        try:
            if not self.paper_trading:
                # Close option position
                action = 'private/buy' if position.direction == 'short' else 'private/sell'

                order = await self.deribit._call(action, {
                    'instrument_name': position.instrument,
                    'amount': position.size,
                    'type': 'market',
                    'reduce_only': True
                })

                if 'error' in order:
                    logger.error(f"Close error: {order['error']}")
                    return False

                # Close hedge if any
                if abs(position.hedge_position) > 0.01:
                    perp = f"{position.underlying}-PERPETUAL"
                    hedge_action = 'private/buy' if position.hedge_position < 0 else 'private/sell'

                    underlying_price = (await self.deribit._call('public/ticker', {
                        'instrument_name': perp
                    })).get('result', {}).get('mark_price', 0)

                    hedge_usd = abs(position.hedge_position) * underlying_price
                    min_size = 10 if position.underlying == 'BTC' else 1
                    hedge_usd = max(min_size, round(hedge_usd / min_size) * min_size)

                    await self.deribit._call(hedge_action, {
                        'instrument_name': perp,
                        'amount': hedge_usd,
                        'type': 'market',
                        'reduce_only': True
                    })

            # Record trade
            self.total_trades += 1
            if position.current_pnl > 0:
                self.winning_trades += 1
            self.daily_pnl += position.current_pnl

            self.trade_history.append({
                'time': datetime.now().isoformat(),
                'strategy': position.strategy.value,
                'underlying': position.underlying,
                'pnl': position.current_pnl,
                'reason': reason,
                'hold_minutes': (datetime.now() - position.entry_time).total_seconds() / 60
            })

            logger.info(f"Closed {key}: {reason} | P&L: ${position.current_pnl:+,.2f}")

            del self.positions[key]
            self._save_state()
            return True

        except Exception as e:
            logger.error(f"Close error: {e}")
            return False

    def _save_state(self):
        """Save state to file"""
        state = {
            'capital': self.capital,
            'daily_pnl': self.daily_pnl,
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'positions': {
                k: {
                    'strategy': v.strategy.value,
                    'instrument': v.instrument,
                    'underlying': v.underlying,
                    'direction': v.direction,
                    'size': v.size,
                    'entry_price': v.entry_price,
                    'entry_time': v.entry_time.isoformat(),
                    'strike': v.strike,
                    'option_type': v.option_type,
                    'current_pnl': v.current_pnl,
                }
                for k, v in self.positions.items()
            },
            'last_updated': datetime.now().isoformat()
        }

        with open(self.state_file, 'w') as f:
            json.dump(state, f, indent=2)

    def _load_state(self):
        """Load state from file"""
        if not self.state_file.exists():
            return

        try:
            with open(self.state_file, 'r') as f:
                state = json.load(f)

            self.daily_pnl = state.get('daily_pnl', 0)
            self.total_trades = state.get('total_trades', 0)
            self.winning_trades = state.get('winning_trades', 0)

            # Restore positions
            for k, v in state.get('positions', {}).items():
                self.positions[k] = OptionsPosition(
                    strategy=OptionsStrategy(v['strategy']),
                    instrument=v['instrument'],
                    underlying=v['underlying'],
                    direction=v['direction'],
                    size=v['size'],
                    entry_price=v['entry_price'],
                    entry_time=datetime.fromisoformat(v['entry_time']),
                    entry_iv=0,
                    strike=v['strike'],
                    expiry=datetime.now() + timedelta(days=7),
                    option_type=v['option_type'],
                    current_pnl=v.get('current_pnl', 0),
                )

            logger.info(f"Loaded {len(self.positions)} positions from state")

        except Exception as e:
            logger.error(f"Load state error: {e}")

    def get_summary(self) -> Dict:
        """Get portfolio summary"""
        total_exposure = sum(p.size * p.entry_price for p in self.positions.values())
        total_pnl = sum(p.current_pnl for p in self.positions.values())

        return {
            'capital': self.capital,
            'exposure': total_exposure,
            'exposure_pct': total_exposure / self.capital * 100 if self.capital > 0 else 0,
            'num_positions': len(self.positions),
            'total_pnl': total_pnl,
            'daily_pnl': self.daily_pnl,
            'total_trades': self.total_trades,
            'win_rate': self.winning_trades / self.total_trades * 100 if self.total_trades > 0 else 0,
            'positions': {
                k: {
                    'strategy': v.strategy.value,
                    'underlying': v.underlying,
                    'direction': v.direction,
                    'pnl': v.current_pnl,
                }
                for k, v in self.positions.items()
            }
        }


async def main():
    """Run HFT Options Engine with Rich Dashboard"""
    import argparse
    import signal as sig

    parser = argparse.ArgumentParser(description="HFT Crypto Options Trading")
    parser.add_argument("--live", action="store_true", help="Enable live trading")
    parser.add_argument("--capital", type=float, default=100000, help="Starting capital")
    args = parser.parse_args()

    engine = OptionsHFTEngine(
        capital=args.capital,
        paper_trading=not args.live
    )

    if not await engine.initialize():
        print("Failed to initialize")
        return

    # Get account info
    btc_equity = 0.0
    eth_equity = 0.0
    btc_price = 100000.0
    eth_price = 4000.0
    network = "TESTNET"

    if engine.deribit and engine.deribit.authenticated:
        # BTC account
        btc_account = await engine.deribit._call('private/get_account_summary', {'currency': 'BTC'})
        btc_result = btc_account.get('result', {})
        btc_equity = btc_result.get('equity', 0)

        # ETH account
        eth_account = await engine.deribit._call('private/get_account_summary', {'currency': 'ETH'})
        eth_result = eth_account.get('result', {})
        eth_equity = eth_result.get('equity', 0)

        # Get prices
        btc_index = await engine.deribit.get_index_price('BTC')
        eth_index = await engine.deribit.get_index_price('ETH')
        btc_price = btc_index.get('index_price', 100000)
        eth_price = eth_index.get('index_price', 4000)

        network = "TESTNET" if engine.deribit.testnet else "MAINNET"

    # Initialize Options Dashboard
    dashboard = OptionsDashboard("HFT OPTIONS ENGINE - SCALPING")

    mode = "PAPER" if engine.paper_trading else "LIVE"
    dashboard.update(
        mode=mode,
        network=network,
        capital=engine.capital,
        btc_equity=btc_equity,
        eth_equity=eth_equity,
        btc_price=btc_price,
        eth_price=eth_price,
        num_positions=len(engine.positions),
        scan_interval=60
    )

    # Start dashboard
    dashboard.start()
    dashboard.log(f"HFT Options Engine initialized - {mode} ({network})")
    dashboard.log(f"Capital: ${engine.capital:,.0f}")
    dashboard.log("Strategies: Gamma, IV Reversion, 0DTE, Momentum")

    # ========== STREAMING SETUP ==========
    async def on_stream_update(summary: dict):
        """Callback for real-time streaming updates"""
        try:
            positions_display = {}
            total_delta = 0.0
            total_theta = 0.0
            total_gamma = 0.0
            total_vega = 0.0

            for k, p in summary.get('positions', {}).items():
                pos = engine.positions.get(k)
                if pos:
                    positions_display[k] = {
                        'strategy': p.get('strategy', 'unknown'),
                        'symbol': pos.underlying,
                        'direction': pos.direction,
                        'size_usd': pos.size * pos.entry_price * 100,
                        'entry_price': pos.strike,
                        'current_pnl': pos.current_pnl,
                        'expected_daily': 0.5,
                        'delta': pos.delta,
                        'theta': pos.theta,
                        'gamma': pos.gamma,
                        'vega': pos.vega,
                    }
                    total_delta += pos.delta
                    total_theta += pos.theta
                    total_gamma += pos.gamma
                    total_vega += pos.vega

            dashboard.update(
                capital=summary.get('capital', engine.capital),
                total_exposure=summary.get('exposure', 0),
                daily_pnl=summary.get('daily_pnl', 0),
                total_pnl=summary.get('total_pnl', 0),
                num_positions=summary.get('num_positions', 0),
                positions=positions_display,
                total_delta=total_delta,
                total_theta=total_theta,
                total_gamma=total_gamma,
                total_vega=total_vega,
            )
        except Exception as e:
            logger.error(f"Stream update error: {e}")

    # Add callback and start streaming
    engine.add_stream_callback(on_stream_update)
    await engine.start_streaming()
    if engine.positions:
        dashboard.log(f"Streaming {len(engine.subscribed_instruments)} instruments")
    else:
        dashboard.log("Ready for streaming (no positions yet)")

    scan_interval = 60  # 1 minute scans
    scan_count = 0
    running = True

    def stop_handler(signum, frame):
        nonlocal running
        running = False

    sig.signal(sig.SIGINT, stop_handler)
    sig.signal(sig.SIGTERM, stop_handler)

    while running:
        scan_count += 1
        now = datetime.now()
        next_scan = now + timedelta(seconds=scan_interval)

        dashboard.update(
            last_scan=now,
            next_scan=next_scan
        )
        dashboard.log(f"Scan #{scan_count}")

        try:
            # Manage existing positions
            if engine.positions:
                mgmt = await engine.manage_positions()
                if mgmt['closed']:
                    for k in mgmt['closed']:
                        dashboard.log(f"CLOSED: {k}")
                if mgmt['hedged']:
                    dashboard.log(f"Hedged {len(mgmt['hedged'])} positions")

            # Scan for new opportunities
            signals = await engine.scan_opportunities()
            dashboard.log(f"Found {len(signals)} signals")

            # Execute top signals
            for signal in signals[:3]:
                if signal.confidence >= 0.5:
                    success, reason = await engine.execute_signal(signal)
                    if success:
                        dashboard.log(f"EXEC: {signal.strategy.value} {signal.underlying}")
                    else:
                        dashboard.log(f"SKIP: {signal.underlying} - {reason[:25]}")

            # Update dashboard with summary
            summary = engine.get_summary()

            # Build positions dict for dashboard
            positions_display = {}
            total_delta = 0.0
            total_theta = 0.0
            total_gamma = 0.0
            total_vega = 0.0

            for k, p in summary['positions'].items():
                pos = engine.positions.get(k)
                if pos:
                    positions_display[k] = {
                        'strategy': p['strategy'],
                        'symbol': p['underlying'],
                        'direction': pos.direction,
                        'size_usd': pos.size * pos.entry_price * 100,
                        'entry_price': pos.strike,
                        'current_pnl': p['pnl'],
                        'expected_daily': 0.5,
                        'delta': pos.delta,
                        'theta': pos.theta,
                        'gamma': pos.gamma,
                        'vega': pos.vega,
                    }
                    total_delta += pos.delta * pos.size
                    total_theta += pos.theta * pos.size
                    total_gamma += pos.gamma * pos.size
                    total_vega += pos.vega * pos.size

            dashboard.update(
                capital=summary['capital'],
                total_exposure=summary['exposure'],
                daily_pnl=summary['daily_pnl'],
                total_pnl=summary['total_pnl'],
                num_positions=summary['num_positions'],
                positions=positions_display,
                total_trades=summary['total_trades'],
                total_delta=total_delta,
                total_theta=total_theta,
                total_gamma=total_gamma,
                total_vega=total_vega,
            )

            # Update prices periodically
            if engine.deribit:
                try:
                    btc_ticker = await engine.deribit._call('public/ticker', {'instrument_name': 'BTC-PERPETUAL'})
                    eth_ticker = await engine.deribit._call('public/ticker', {'instrument_name': 'ETH-PERPETUAL'})
                    btc_price = btc_ticker.get('result', {}).get('last_price', btc_price)
                    eth_price = eth_ticker.get('result', {}).get('last_price', eth_price)
                    dashboard.update(btc_price=btc_price, eth_price=eth_price)
                except:
                    pass

        except Exception as e:
            logger.error(f"Scan error: {e}")
            dashboard.log(f"ERROR: {str(e)[:40]}")

        # Sleep in chunks, updating dashboard
        for i in range(scan_interval // 2):
            if not running:
                break

            remaining = scan_interval - (i * 2)
            next_scan = datetime.now() + timedelta(seconds=remaining)
            dashboard.update(next_scan=next_scan)

            await asyncio.sleep(2)

    dashboard.log("Shutting down...")
    await engine.stop_streaming()
    dashboard.stop()


if __name__ == "__main__":
    asyncio.run(main())
