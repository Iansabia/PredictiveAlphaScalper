#!/usr/bin/env python3
"""
MICROSTRUCTURE SIGNALS WRAPPER
==============================

High-performance Python wrapper for Rust-based microstructure calculations:
- VPIN (Volume-Synchronized Probability of Informed Trading)
- Kyle's Lambda (Market Impact Measurement)

These are institutional-grade signals used by market makers and HFT firms.

Reference:
- VPIN: Easley, Lopez de Prado, O'Hara (2011)
- Kyle's Lambda: Kyle (1985) - Continuous Auctions and Insider Trading
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Tuple
from loguru import logger
import threading

# Try to import the Rust extension
try:
    import alpha_core
    RUST_AVAILABLE = True
except ImportError:
    RUST_AVAILABLE = False
    logger.warning("Rust alpha_core not available. Run: cd src/rust_core && maturin develop --release")


class VPINSignal(Enum):
    """VPIN trading signals"""
    NOT_READY = "not_ready"       # Not enough data
    NORMAL = "normal"             # Safe to trade
    HIGH_INFORMED = "high_informed"  # Informed traders active - caution
    EXTREME = "extreme"           # Very high - consider exiting


class FlowDirection(Enum):
    """Order flow direction"""
    NEUTRAL = "neutral"
    BUY_PRESSURE = "buy_pressure"
    SELL_PRESSURE = "sell_pressure"


class LiquidityState(Enum):
    """Market liquidity state based on Kyle's Lambda"""
    UNKNOWN = "unknown"
    LIQUID = "liquid"
    NORMAL = "normal"
    ILLIQUID = "illiquid"
    VERY_ILLIQUID = "very_illiquid"


@dataclass
class VPINState:
    """Current VPIN state"""
    vpin: float  # Raw VPIN value (0.0 to 1.0), -1.0 if not ready
    signal: VPINSignal
    flow_direction: FlowDirection
    is_safe_to_trade: bool
    confidence_multiplier: float  # Position sizing adjustment (0.5 to 1.0)

    def __str__(self):
        if self.vpin < 0:
            return "VPIN: Not ready (need more data)"
        return f"VPIN: {self.vpin:.3f} | {self.signal.value} | Flow: {self.flow_direction.value}"


@dataclass
class LambdaState:
    """Current Kyle's Lambda state"""
    lambda_value: float  # Raw lambda value
    liquidity_state: LiquidityState
    size_multiplier: float  # Position sizing adjustment (0.5 to 1.25)
    is_liquid: bool
    estimated_impact_bps: float  # Estimated price impact in basis points

    def __str__(self):
        return f"Lambda: {self.lambda_value:.6f} | {self.liquidity_state.value} | Size: {self.size_multiplier:.2f}x"


class MicrostructureEngine:
    """
    Unified microstructure signal engine.

    Combines VPIN and Kyle's Lambda for:
    1. Informed trading detection (when to avoid trading)
    2. Position sizing based on liquidity
    3. Flow direction for trade timing

    Usage:
        engine = MicrostructureEngine()

        # Process each trade
        engine.process_trade(price=50000, volume=1.5, is_buy=True)

        # Process each quote update
        engine.process_quote(mid_price=50000, buy_volume=100, sell_volume=80)

        # Get combined signal
        vpin_state, lambda_state = engine.get_state()

        # Check if safe to trade
        if engine.is_safe_to_trade():
            position_size = base_size * engine.get_combined_size_multiplier()
    """

    def __init__(
        self,
        vpin_bucket_size: float = 1000.0,
        vpin_num_buckets: int = 50,
        vpin_threshold: float = 0.7,
        vpin_extreme_threshold: float = 0.85,
        lambda_window_size: int = 100,
        lambda_baseline: float = 0.001,
        lambda_max_for_liquid: float = 0.01
    ):
        """
        Initialize microstructure engine.

        Args:
            vpin_bucket_size: Volume per VPIN bucket (contracts)
            vpin_num_buckets: Number of buckets for VPIN calculation (typically 50)
            vpin_threshold: VPIN level that triggers caution (0.0-1.0)
            vpin_extreme_threshold: VPIN level that blocks trading
            lambda_window_size: Rolling window for Lambda calculation
            lambda_baseline: Baseline Lambda for size adjustment
            lambda_max_for_liquid: Maximum Lambda considered liquid
        """
        self.vpin_threshold = vpin_threshold
        self.vpin_extreme_threshold = vpin_extreme_threshold
        self.lambda_baseline = lambda_baseline
        self.lambda_max_for_liquid = lambda_max_for_liquid

        self._lock = threading.Lock()

        if RUST_AVAILABLE:
            self._vpin_calc = alpha_core.VPINCalculator(vpin_bucket_size, vpin_num_buckets)
            self._lambda_calc = alpha_core.KyleLambdaCalculator(lambda_window_size)
            logger.info(f"MicrostructureEngine initialized with Rust backend")
        else:
            self._vpin_calc = None
            self._lambda_calc = None
            logger.warning("MicrostructureEngine running in degraded mode (no Rust)")

    def process_trade(self, price: float, volume: float, is_buy: bool) -> float:
        """
        Process a trade for VPIN calculation.

        Args:
            price: Trade price
            volume: Trade volume
            is_buy: True if buyer-initiated (trade at ask)

        Returns:
            Current VPIN value (-1.0 if not enough data)
        """
        if not RUST_AVAILABLE or self._vpin_calc is None:
            return -1.0

        with self._lock:
            return self._vpin_calc.process_trade(price, volume, is_buy)

    def process_quote(self, mid_price: float, buy_volume: float, sell_volume: float) -> float:
        """
        Process a quote update for Kyle's Lambda calculation.

        Args:
            mid_price: Current mid price
            buy_volume: Buy-side volume (at bid or buyer-initiated)
            sell_volume: Sell-side volume (at ask or seller-initiated)

        Returns:
            Current Lambda value
        """
        if not RUST_AVAILABLE or self._lambda_calc is None:
            return 0.0

        with self._lock:
            return self._lambda_calc.process_quote(mid_price, buy_volume, sell_volume)

    def get_vpin_state(self) -> VPINState:
        """Get current VPIN state with signal interpretation."""
        if not RUST_AVAILABLE or self._vpin_calc is None:
            return VPINState(
                vpin=-1.0,
                signal=VPINSignal.NOT_READY,
                flow_direction=FlowDirection.NEUTRAL,
                is_safe_to_trade=True,
                confidence_multiplier=1.0
            )

        with self._lock:
            vpin = self._vpin_calc.get_vpin()
            raw_signal = self._vpin_calc.get_signal(self.vpin_threshold)
            raw_flow = self._vpin_calc.get_flow_direction()

        # Interpret signal
        if vpin < 0:
            signal = VPINSignal.NOT_READY
            is_safe = True
            multiplier = 1.0
        elif vpin >= self.vpin_extreme_threshold:
            signal = VPINSignal.EXTREME
            is_safe = False
            multiplier = 0.0  # Don't trade
        elif vpin >= self.vpin_threshold:
            signal = VPINSignal.HIGH_INFORMED
            is_safe = True  # Can trade but reduce size
            multiplier = 0.5
        else:
            signal = VPINSignal.NORMAL
            is_safe = True
            multiplier = 1.0

        # Interpret flow direction
        if raw_flow == 1:
            flow = FlowDirection.BUY_PRESSURE
        elif raw_flow == -1:
            flow = FlowDirection.SELL_PRESSURE
        else:
            flow = FlowDirection.NEUTRAL

        return VPINState(
            vpin=vpin,
            signal=signal,
            flow_direction=flow,
            is_safe_to_trade=is_safe,
            confidence_multiplier=multiplier
        )

    def get_lambda_state(self) -> LambdaState:
        """Get current Kyle's Lambda state with liquidity interpretation."""
        if not RUST_AVAILABLE or self._lambda_calc is None:
            return LambdaState(
                lambda_value=0.0,
                liquidity_state=LiquidityState.UNKNOWN,
                size_multiplier=1.0,
                is_liquid=True,
                estimated_impact_bps=0.0
            )

        with self._lock:
            lambda_val = self._lambda_calc.get_lambda()
            size_mult = self._lambda_calc.get_size_multiplier(self.lambda_baseline)
            is_liquid = self._lambda_calc.is_liquid(self.lambda_max_for_liquid)

        # Interpret liquidity state
        abs_lambda = abs(lambda_val)
        if abs_lambda < self.lambda_baseline * 0.5:
            liquidity = LiquidityState.LIQUID
        elif abs_lambda < self.lambda_baseline:
            liquidity = LiquidityState.NORMAL
        elif abs_lambda < self.lambda_baseline * 2:
            liquidity = LiquidityState.ILLIQUID
        else:
            liquidity = LiquidityState.VERY_ILLIQUID

        # Estimate price impact (basis points per 1% order imbalance)
        impact_bps = abs_lambda * 100 * 10000  # Convert to bps

        return LambdaState(
            lambda_value=lambda_val,
            liquidity_state=liquidity,
            size_multiplier=size_mult,
            is_liquid=is_liquid,
            estimated_impact_bps=impact_bps
        )

    def get_state(self) -> Tuple[VPINState, LambdaState]:
        """Get both VPIN and Lambda states."""
        return self.get_vpin_state(), self.get_lambda_state()

    def is_safe_to_trade(self) -> bool:
        """
        Check if conditions are safe for trading.

        Blocked if:
        - VPIN is extreme (>0.85)
        - Market is very illiquid
        """
        vpin_state = self.get_vpin_state()
        lambda_state = self.get_lambda_state()

        if not vpin_state.is_safe_to_trade:
            return False

        if lambda_state.liquidity_state == LiquidityState.VERY_ILLIQUID:
            return False

        return True

    def get_combined_size_multiplier(self) -> float:
        """
        Get combined position size multiplier.

        Takes minimum of VPIN and Lambda adjustments.
        Range: 0.0 to 1.25
        """
        vpin_state = self.get_vpin_state()
        lambda_state = self.get_lambda_state()

        # Take the more conservative multiplier
        return min(vpin_state.confidence_multiplier, lambda_state.size_multiplier)

    def get_flow_bias(self) -> int:
        """
        Get order flow bias for trade direction.

        Returns:
            1 = Buy pressure (favor longs)
            -1 = Sell pressure (favor shorts)
            0 = Neutral
        """
        vpin_state = self.get_vpin_state()

        if vpin_state.flow_direction == FlowDirection.BUY_PRESSURE:
            return 1
        elif vpin_state.flow_direction == FlowDirection.SELL_PRESSURE:
            return -1
        return 0

    def get_features_dict(self) -> Dict[str, float]:
        """
        Get microstructure features as dict for ML integration.

        Returns dict with:
            - vpin: Raw VPIN value (-1.0 if not ready)
            - vpin_signal: 0=normal, 1=high_informed, 2=extreme, -1=not_ready
            - flow_direction: 1=buy, -1=sell, 0=neutral
            - kyle_lambda: Raw lambda value
            - lambda_size_mult: Position size multiplier
            - is_liquid: 1.0 if liquid, 0.0 if not
            - estimated_impact_bps: Estimated price impact
        """
        vpin_state = self.get_vpin_state()
        lambda_state = self.get_lambda_state()

        # Convert VPIN signal to numeric
        vpin_signal_map = {
            VPINSignal.NOT_READY: -1,
            VPINSignal.NORMAL: 0,
            VPINSignal.HIGH_INFORMED: 1,
            VPINSignal.EXTREME: 2
        }

        # Convert flow direction to numeric
        flow_map = {
            FlowDirection.NEUTRAL: 0,
            FlowDirection.BUY_PRESSURE: 1,
            FlowDirection.SELL_PRESSURE: -1
        }

        return {
            'vpin': vpin_state.vpin,
            'vpin_signal': float(vpin_signal_map.get(vpin_state.signal, -1)),
            'flow_direction': float(flow_map.get(vpin_state.flow_direction, 0)),
            'kyle_lambda': lambda_state.lambda_value,
            'lambda_size_mult': lambda_state.size_multiplier,
            'is_liquid': 1.0 if lambda_state.is_liquid else 0.0,
            'estimated_impact_bps': lambda_state.estimated_impact_bps
        }


# Convenience function for quick access
_global_engine: Optional[MicrostructureEngine] = None
_engine_lock = threading.Lock()


def get_microstructure_engine() -> MicrostructureEngine:
    """Get or create the global microstructure engine instance."""
    global _global_engine

    with _engine_lock:
        if _global_engine is None:
            _global_engine = MicrostructureEngine()
        return _global_engine


def process_trade(price: float, volume: float, is_buy: bool) -> float:
    """Process trade using global engine."""
    return get_microstructure_engine().process_trade(price, volume, is_buy)


def process_quote(mid_price: float, buy_volume: float, sell_volume: float) -> float:
    """Process quote using global engine."""
    return get_microstructure_engine().process_quote(mid_price, buy_volume, sell_volume)


def get_microstructure_features() -> Dict[str, float]:
    """Get microstructure features for ML integration using global engine."""
    return get_microstructure_engine().get_features_dict()


def is_safe_to_trade() -> bool:
    """Check if trading is safe using global engine."""
    return get_microstructure_engine().is_safe_to_trade()


if __name__ == "__main__":
    # Test the wrapper
    print("=" * 60)
    print("  MICROSTRUCTURE ENGINE TEST")
    print("=" * 60)

    engine = MicrostructureEngine(
        vpin_bucket_size=100.0,  # Smaller for testing
        vpin_num_buckets=5       # Fewer buckets for faster warmup
    )

    # Simulate trades
    import random

    print("\nSimulating 1000 trades...")
    for i in range(1000):
        price = 50000 + random.gauss(0, 100)
        volume = random.uniform(0.1, 2.0)
        is_buy = random.random() > 0.45  # Slight buy bias

        engine.process_trade(price, volume, is_buy)
        engine.process_quote(price, volume if is_buy else 0, 0 if is_buy else volume)

    # Get states
    vpin_state, lambda_state = engine.get_state()

    print("\n" + "=" * 40)
    print("  VPIN STATE")
    print("=" * 40)
    print(f"  {vpin_state}")
    print(f"  Safe to trade: {vpin_state.is_safe_to_trade}")
    print(f"  Size multiplier: {vpin_state.confidence_multiplier:.2f}x")

    print("\n" + "=" * 40)
    print("  LAMBDA STATE")
    print("=" * 40)
    print(f"  {lambda_state}")
    print(f"  Is liquid: {lambda_state.is_liquid}")
    print(f"  Estimated impact: {lambda_state.estimated_impact_bps:.2f} bps")

    print("\n" + "=" * 40)
    print("  ML FEATURES")
    print("=" * 40)
    features = engine.get_features_dict()
    for k, v in features.items():
        print(f"  {k}: {v:.4f}")

    print("\n" + "=" * 40)
    print("  COMBINED ANALYSIS")
    print("=" * 40)
    print(f"  Safe to trade: {engine.is_safe_to_trade()}")
    print(f"  Combined size mult: {engine.get_combined_size_multiplier():.2f}x")
    print(f"  Flow bias: {engine.get_flow_bias()}")
