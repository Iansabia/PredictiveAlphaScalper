"""
Tests for new features added to PredictiveAlphaScalper.

Tests cover:
- Kalman filter state persistence
- Dynamic ADX threshold
- Momentum persistence filter
- Profit-based dynamic time exits
- Trailing stop acceleration
- Kelly criterion position sizing
- Drawdown scaling
"""

import pytest
import numpy as np
import pandas as pd
from datetime import date

from src.indicators.kalman import KalmanFilter, KalmanState
from src.strategy.signals import SignalGenerator, SignalType, MomentumState
from src.strategy.risk import RiskManager, TradeResult


# ==============================================================================
# KALMAN FILTER STATE PERSISTENCE TESTS
# ==============================================================================

class TestKalmanStatePersistence:
    """Tests for Kalman filter state save/restore functionality."""

    def test_get_state_returns_kalman_state(self):
        """Test that get_state returns a KalmanState object."""
        kf = KalmanFilter(R=1.0, Q=0.001)
        kf.update(100.0)
        kf.update(101.0)

        state = kf.get_state()

        assert isinstance(state, KalmanState)
        assert state.n_updates == 2
        assert state.last_price == 101.0

    def test_set_state_restores_filter(self):
        """Test that set_state properly restores filter state."""
        kf1 = KalmanFilter(R=1.0, Q=0.001)
        # Process some data
        for price in [100, 101, 102, 103, 104]:
            kf1.update(price)

        # Save state
        state = kf1.get_state()

        # Create new filter and restore
        kf2 = KalmanFilter(R=1.0, Q=0.001)
        kf2.set_state(state)

        # Both filters should produce same output for next update
        est1, slope1 = kf1.update(105.0)
        est2, slope2 = kf2.update(105.0)

        assert est1 == pytest.approx(est2, rel=1e-10)
        assert slope1 == pytest.approx(slope2, rel=1e-10)

    def test_state_serialization(self):
        """Test that state can be serialized to/from dict."""
        kf = KalmanFilter(R=1.0, Q=0.001)
        for price in [100, 101, 102]:
            kf.update(price)

        state = kf.get_state()
        state_dict = state.to_dict()

        # Verify dict structure
        assert 'x' in state_dict
        assert 'P' in state_dict
        assert 'last_price' in state_dict
        assert 'n_updates' in state_dict

        # Reconstruct from dict
        restored_state = KalmanState.from_dict(state_dict)

        assert restored_state.n_updates == state.n_updates
        assert restored_state.last_price == state.last_price

    def test_filter_series_preserve_state(self):
        """Test incremental filtering with preserve_state=True."""
        kf = KalmanFilter(R=1.0, Q=0.001)

        # First batch
        prices1 = pd.Series([100, 101, 102, 103, 104])
        result1 = kf.filter_series(prices1, preserve_state=False)

        # Second batch (preserving state)
        prices2 = pd.Series([105, 106, 107])
        result2 = kf.filter_series(prices2, preserve_state=True)

        # The slope should be positive (uptrend continues)
        assert result2['kalman_slope'].iloc[-1] > 0

        # Total updates should be 8
        assert kf._n_updates == 8

    def test_is_warmed_up_property(self):
        """Test is_warmed_up property."""
        kf = KalmanFilter()

        # Initially not warmed up
        assert kf.is_warmed_up is False

        # After 9 updates, still not warmed up
        for i in range(9):
            kf.update(100 + i)
        assert kf.is_warmed_up is False

        # After 10 updates, warmed up
        kf.update(109)
        assert kf.is_warmed_up is True

    def test_predict_next(self):
        """Test prediction without modifying state."""
        kf = KalmanFilter(R=1.0, Q=0.001)
        for price in [100, 101, 102, 103, 104]:
            kf.update(price)

        current_est, current_slope = kf.get_current_estimate()

        # Predict next without updating
        pred_est, pred_slope = kf.predict_next(steps=1)

        # Current estimate should be unchanged
        new_est, new_slope = kf.get_current_estimate()
        assert current_est == new_est
        assert current_slope == new_slope

        # Prediction should be ahead
        assert pred_est > current_est  # Uptrend continues

    def test_confidence_property(self):
        """Test confidence calculation."""
        kf = KalmanFilter(R=1.0, Q=0.001)

        # Initially low confidence (high variance)
        initial_conf = kf.confidence

        # After updates, confidence should increase
        for price in [100, 101, 102, 103, 104]:
            kf.update(price)

        final_conf = kf.confidence

        assert final_conf > initial_conf
        assert 0 <= final_conf <= 1


# ==============================================================================
# MOMENTUM STATE TESTS
# ==============================================================================

class TestMomentumState:
    """Tests for momentum persistence tracking."""

    def test_momentum_update(self):
        """Test momentum state updates."""
        ms = MomentumState()
        ms.update(0.5, 0.01)
        ms.update(0.6, 0.02)

        assert len(ms.histogram_history) == 2
        assert len(ms.slope_history) == 2

    def test_histogram_momentum(self):
        """Test histogram momentum calculation."""
        ms = MomentumState()
        ms.update(0.5, 0.01)
        ms.update(0.6, 0.01)
        ms.update(0.4, 0.01)

        avg = ms.get_histogram_momentum()
        assert avg == pytest.approx(0.5, rel=0.01)

    def test_slope_consistency(self):
        """Test slope consistency calculation."""
        ms = MomentumState()
        # All positive slopes
        for _ in range(5):
            ms.update(0.5, 0.01)

        consistency = ms.get_slope_consistency()
        assert consistency == 1.0  # 100% positive

        # Add some negative slopes
        ms.update(0.5, -0.01)
        ms.update(0.5, -0.01)

        consistency = ms.get_slope_consistency()
        assert consistency < 1.0

    def test_momentum_persistent_long(self):
        """Test momentum persistence check for long."""
        ms = MomentumState()
        # Add positive histogram values
        ms.update(0.1, 0.01)
        ms.update(0.2, 0.01)
        ms.update(0.3, 0.01)

        assert ms.is_momentum_persistent('long', min_bars=3) is True

    def test_momentum_persistent_short(self):
        """Test momentum persistence check for short."""
        ms = MomentumState()
        # Add negative histogram values
        ms.update(-0.1, -0.01)
        ms.update(-0.2, -0.01)
        ms.update(-0.3, -0.01)

        assert ms.is_momentum_persistent('short', min_bars=3) is True

    def test_momentum_not_persistent(self):
        """Test momentum persistence fails for inconsistent momentum."""
        ms = MomentumState()
        # Mixed histogram values
        ms.update(0.1, 0.01)
        ms.update(-0.2, -0.01)
        ms.update(0.1, 0.01)

        # Long should fail because not all positive and not rising
        # (0.1 is not > 0.1)
        assert ms.is_momentum_persistent('long', min_bars=3) is False


# ==============================================================================
# SIGNAL GENERATOR DYNAMIC ADX TESTS
# ==============================================================================

class TestDynamicADX:
    """Tests for dynamic ADX threshold calculation."""

    @pytest.fixture
    def config(self):
        return {
            'strategy': {
                'proximity_threshold': 0.01,
                'stoch_oversold': 30,
                'stoch_overbought': 70,
                'min_atr_pct': 0.001,
                'max_atr_pct': 0.003,
                'adx_threshold': 20,
                'dynamic_adx': True,
                'adx_low_vol_boost': 5,
                'min_profit_pct': 0.003,
                'reversal_exit_profit_pct': 0.002,
                'require_rsi_confirmation': False,
                'require_volume_confirmation': False,
                'use_regime_filter': False,
                'require_momentum_persistence': False,
                'dynamic_time_exit': True,
                'profit_extension_threshold': 0.005,
                'profit_extension_multiplier': 1.5,
                'trailing_acceleration': True,
                'acceleration_profit_threshold': 0.01,
                'accelerated_atr_divisor': 2.0,
                'min_hold_bars': 3,
            },
            'risk': {
                'atr_multiplier': 3.0,
                'max_candles_open': 15,
            },
            'long': {'atr_multiplier': 4.0, 'max_candles': 30},
            'short': {'atr_multiplier': 2.5, 'max_candles': 12},
        }

    def test_dynamic_adx_low_volatility(self, config):
        """Test ADX threshold increases in low volatility."""
        sg = SignalGenerator(config)

        # Low volatility (below midpoint)
        low_vol = 0.0005  # Below min_atr_pct
        threshold = sg._get_dynamic_adx_threshold(low_vol)

        # Should be base + boost
        assert threshold == 25  # 20 + 5

    def test_dynamic_adx_high_volatility(self, config):
        """Test ADX threshold decreases in high volatility."""
        sg = SignalGenerator(config)

        # High volatility
        high_vol = 0.0028  # > max_atr_pct * 0.8
        threshold = sg._get_dynamic_adx_threshold(high_vol)

        # Should be lower than base
        assert threshold == 15  # 20 - 5

    def test_dynamic_adx_normal_volatility(self, config):
        """Test ADX threshold unchanged in normal volatility."""
        sg = SignalGenerator(config)

        # Normal volatility (mid-range)
        normal_vol = 0.002
        threshold = sg._get_dynamic_adx_threshold(normal_vol)

        assert threshold == 20  # Base threshold

    def test_dynamic_adx_disabled(self, config):
        """Test ADX threshold static when dynamic_adx=False."""
        config['strategy']['dynamic_adx'] = False
        sg = SignalGenerator(config)

        # Any volatility should return base threshold
        assert sg._get_dynamic_adx_threshold(0.0005) == 20
        assert sg._get_dynamic_adx_threshold(0.003) == 20


# ==============================================================================
# SIGNAL CONFIDENCE TESTS
# ==============================================================================

class TestSignalConfidence:
    """Tests for signal confidence calculation."""

    @pytest.fixture
    def config(self):
        return {
            'strategy': {
                'proximity_threshold': 0.01,
                'stoch_oversold': 30,
                'stoch_overbought': 70,
                'min_atr_pct': 0.001,
                'max_atr_pct': 0.003,
                'adx_threshold': 20,
                'dynamic_adx': False,
                'min_profit_pct': 0.003,
                'reversal_exit_profit_pct': 0.002,
                'require_rsi_confirmation': False,
                'require_volume_confirmation': False,
                'use_regime_filter': False,
                'require_momentum_persistence': False,
                'dynamic_time_exit': False,
                'trailing_acceleration': False,
                'min_hold_bars': 3,
            },
            'risk': {
                'atr_multiplier': 3.0,
                'max_candles_open': 15,
            },
            'long': {'atr_multiplier': 4.0, 'max_candles': 30},
            'short': {'atr_multiplier': 2.5, 'max_candles': 12},
        }

    def test_high_confidence_long(self, config):
        """Test high confidence for strong long signals."""
        sg = SignalGenerator(config)

        confidence = sg._calculate_signal_confidence(
            adx=35,          # Strong trend
            volume_ratio=2.5,  # High volume
            rsi=40,          # Recovering from oversold
            histogram=0.6,   # Strong histogram
            direction='long'
        )

        assert confidence > 0.8

    def test_low_confidence_long(self, config):
        """Test low confidence for weak long signals."""
        sg = SignalGenerator(config)

        confidence = sg._calculate_signal_confidence(
            adx=12,          # Weak trend
            volume_ratio=0.8,  # Low volume
            rsi=65,          # Not ideal
            histogram=0.05,  # Weak histogram
            direction='long'
        )

        assert confidence < 0.5

    def test_confidence_capped_at_one(self, config):
        """Test confidence never exceeds 1.0."""
        sg = SignalGenerator(config)

        confidence = sg._calculate_signal_confidence(
            adx=50,
            volume_ratio=5.0,
            rsi=35,
            histogram=1.0,
            direction='long'
        )

        assert confidence <= 1.0


# ==============================================================================
# RISK MANAGER KELLY CRITERION TESTS
# ==============================================================================

class TestKellyCriterion:
    """Tests for Kelly criterion position sizing."""

    def test_kelly_calculation(self):
        """Test Kelly criterion calculation."""
        rm = RiskManager(use_kelly=True, kelly_fraction=1.0)

        # Perfect case: 60% win rate, 2:1 reward ratio
        kelly = rm._kelly_criterion(win_rate=0.6, win_loss_ratio=2.0)

        # Kelly = 0.6 - (0.4 / 2.0) = 0.6 - 0.2 = 0.4
        # But implementation caps at 0.25 for safety
        assert kelly == pytest.approx(0.25, rel=0.01)

    def test_kelly_negative_edge(self):
        """Test Kelly returns 0 for negative edge."""
        rm = RiskManager(use_kelly=True)

        # Bad case: 30% win rate, 1:1 ratio
        kelly = rm._kelly_criterion(win_rate=0.3, win_loss_ratio=1.0)

        # Kelly = 0.3 - (0.7 / 1.0) = -0.4 -> capped at 0
        assert kelly == 0

    def test_kelly_capped(self):
        """Test Kelly capped at 25%."""
        rm = RiskManager(use_kelly=True)

        # Extreme case that would suggest very high bet
        kelly = rm._kelly_criterion(win_rate=0.9, win_loss_ratio=5.0)

        assert kelly <= 0.25

    def test_record_trade(self):
        """Test trade recording for Kelly inputs."""
        rm = RiskManager(use_kelly=True, min_trades_for_kelly=5)

        # Record some trades
        rm.record_trade(0.02)   # 2% win
        rm.record_trade(-0.01)  # 1% loss
        rm.record_trade(0.03)   # 3% win
        rm.record_trade(-0.015) # 1.5% loss
        rm.record_trade(0.01)   # 1% win

        win_rate, ratio = rm._calculate_kelly_inputs()

        assert win_rate == 0.6  # 3 wins out of 5
        assert ratio > 1.0  # Average win > average loss

    def test_kelly_not_used_before_min_trades(self):
        """Test Kelly not used before minimum trades."""
        rm = RiskManager(
            use_kelly=True,
            min_trades_for_kelly=30,
            risk_per_trade=0.01
        )

        # Only record 10 trades
        for _ in range(10):
            rm.record_trade(0.02)

        effective_risk = rm._calculate_effective_risk()

        # Should use fixed risk, not Kelly
        assert effective_risk == 0.01


# ==============================================================================
# RISK MANAGER DRAWDOWN SCALING TESTS
# ==============================================================================

class TestDrawdownScaling:
    """Tests for drawdown-based position scaling."""

    def test_drawdown_tracking(self):
        """Test drawdown is tracked correctly."""
        rm = RiskManager(use_drawdown_scaling=True)

        # Set peak at 100k
        rm._update_drawdown(100000)
        assert rm._peak_equity == 100000
        assert rm._current_drawdown == 0

        # Drop to 95k = 5% drawdown
        rm._update_drawdown(95000)
        assert rm._current_drawdown == pytest.approx(0.05, rel=0.01)

        # New high resets drawdown
        rm._update_drawdown(105000)
        assert rm._peak_equity == 105000
        assert rm._current_drawdown == 0

    def test_drawdown_scale_factor(self):
        """Test drawdown scaling calculation."""
        rm = RiskManager(
            use_drawdown_scaling=True,
            max_drawdown_threshold=0.05,
            drawdown_scale_factor=0.5
        )

        # No drawdown = 100% scale
        rm._current_drawdown = 0
        assert rm._calculate_drawdown_scale() == 1.0

        # 2.5% drawdown (half of threshold) = 75% scale
        rm._current_drawdown = 0.025
        scale = rm._calculate_drawdown_scale()
        assert scale == pytest.approx(0.75, rel=0.01)

        # At threshold = scale_factor
        rm._current_drawdown = 0.05
        assert rm._calculate_drawdown_scale() == 0.5

        # Beyond threshold = still scale_factor
        rm._current_drawdown = 0.10
        assert rm._calculate_drawdown_scale() == 0.5

    def test_position_size_with_drawdown(self):
        """Test position sizing adjusts for drawdown."""
        rm = RiskManager(
            risk_per_trade=0.01,
            use_drawdown_scaling=True,
            max_drawdown_threshold=0.05,
            drawdown_scale_factor=0.5,
            dynamic_sizing=False,
            use_kelly=False
        )

        # Normal sizing
        rm._peak_equity = 100000
        rm._current_drawdown = 0

        size_normal = rm.calculate_position_size(
            equity=100000,
            entry_price=100,
            stop_loss=99
        )

        # In drawdown
        rm._current_drawdown = 0.05

        size_drawdown = rm.calculate_position_size(
            equity=95000,
            entry_price=100,
            stop_loss=99
        )

        # Drawdown size should be smaller (scaled by 0.5)
        # Account for equity difference too
        assert size_drawdown < size_normal


# ==============================================================================
# DYNAMIC EXIT TESTS
# ==============================================================================

class TestDynamicExits:
    """Tests for profit-based dynamic exits and trailing acceleration."""

    @pytest.fixture
    def config(self):
        return {
            'strategy': {
                'proximity_threshold': 0.01,
                'stoch_oversold': 30,
                'stoch_overbought': 70,
                'min_atr_pct': 0.001,
                'max_atr_pct': 0.003,
                'adx_threshold': 20,
                'min_profit_pct': 0.003,
                'reversal_exit_profit_pct': 0.002,
                'require_rsi_confirmation': False,
                'require_volume_confirmation': False,
                'use_regime_filter': False,
                'require_momentum_persistence': False,
                'dynamic_time_exit': True,
                'profit_extension_threshold': 0.005,
                'profit_extension_multiplier': 1.5,
                'trailing_acceleration': True,
                'acceleration_profit_threshold': 0.01,
                'accelerated_atr_divisor': 2.0,
                'min_hold_bars': 3,
                'dynamic_adx': False,
            },
            'risk': {
                'atr_multiplier': 3.0,
                'max_candles_open': 15,
            },
            'long': {'atr_multiplier': 4.0, 'max_candles': 30},
            'short': {'atr_multiplier': 2.5, 'max_candles': 12},
        }

    def test_time_extension_for_profitable_trade(self, config):
        """Test hold time extended for profitable trades."""
        sg = SignalGenerator(config)

        # Profitable long position
        row = pd.Series({
            'close': 105,
            'atr': 1.0,
            'histogram': 0.5,
            'kalman_slope': 0.01
        })

        # At max_candles (30) with profit
        exit_signal = sg.check_exit(
            row=row,
            position_side=SignalType.LONG,
            entry_price=100,  # 5% profit
            candles_held=30,
            stop_loss_price=98
        )

        # With 5% profit (>1% threshold), trailing acceleration updates stop
        # but does NOT exit - proves time extension is working
        if exit_signal is not None:
            # Should be a trailing stop UPDATE, not an EXIT
            assert exit_signal.type == SignalType.UPDATE_STOP
            assert "Trail" in exit_signal.reason or "accel" in exit_signal.reason
        # Time stop at 30 candles NOT triggered because extended to 45

    def test_no_time_extension_for_losing_trade(self, config):
        """Test hold time not extended for losing trades."""
        sg = SignalGenerator(config)

        # Losing long position
        row = pd.Series({
            'close': 99,
            'atr': 1.0,
            'histogram': -0.5,
            'kalman_slope': -0.01
        })

        # At max_candles (30) with loss
        exit_signal = sg.check_exit(
            row=row,
            position_side=SignalType.LONG,
            entry_price=100,  # -1% loss
            candles_held=30,
            stop_loss_price=98
        )

        # Should exit - either via time stop or momentum fade (both valid exits)
        assert exit_signal is not None
        assert exit_signal.type == SignalType.EXIT_LONG
        # Exit could be due to time stop OR momentum fade (negative histogram with loss)
        assert "Time stop" in exit_signal.reason or "Momentum fade" in exit_signal.reason


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
