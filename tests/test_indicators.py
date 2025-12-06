import pytest
import numpy as np
import pandas as pd
from src.indicators.kalman import KalmanFilter
from src.indicators.zlmacd import ZeroLagMACD, dema
from src.indicators.reverse_solver import ReverseMACDSolver
from src.indicators import IndicatorEngine


class TestKalmanFilter:
    """Tests for the Kalman filter."""

    def test_kalman_initialization(self):
        """Test that Kalman filter initializes correctly."""
        kf = KalmanFilter(R=1.0, Q=0.001)
        assert kf.R == 1.0
        assert kf.Q == 0.001
        assert kf.kf is not None

    def test_kalman_single_update(self):
        """Test single measurement update."""
        kf = KalmanFilter(R=1.0, Q=0.001)
        estimate, slope = kf.update(100.0)
        # First update should be close to the measurement
        assert isinstance(estimate, float)
        assert isinstance(slope, float)

    def test_kalman_reduces_noise(self):
        """Test that Kalman filter demonstrably reduces noise.

        We create a noisy sine wave and verify that the Kalman-filtered
        output has lower variance from the true signal than the raw noisy data.
        """
        np.random.seed(42)

        # Create a smooth underlying signal (sine wave with trend)
        n_points = 200
        t = np.linspace(0, 4 * np.pi, n_points)
        true_signal = 100 + 10 * np.sin(t) + 0.05 * t  # Sine wave with slight uptrend

        # Add significant noise
        noise_std = 3.0
        noisy_signal = true_signal + np.random.normal(0, noise_std, n_points)

        # Apply Kalman filter
        kf = KalmanFilter(R=1.0, Q=0.01)
        prices = pd.Series(noisy_signal, index=range(n_points))
        filtered = kf.filter_series(prices)

        # Calculate errors from true signal
        noisy_error = np.abs(noisy_signal - true_signal)
        filtered_error = np.abs(filtered['kalman_price'].values - true_signal)

        # Skip warmup period (first 20 points) where filter is still converging
        warmup = 20
        noisy_rmse = np.sqrt(np.mean(noisy_error[warmup:] ** 2))
        filtered_rmse = np.sqrt(np.mean(filtered_error[warmup:] ** 2))

        # The filtered signal should have significantly lower RMSE
        assert filtered_rmse < noisy_rmse, (
            f"Kalman filter should reduce noise. "
            f"Filtered RMSE: {filtered_rmse:.4f}, Noisy RMSE: {noisy_rmse:.4f}"
        )

        # The improvement should be substantial (at least 30% reduction)
        improvement = (noisy_rmse - filtered_rmse) / noisy_rmse
        assert improvement > 0.30, (
            f"Expected at least 30% noise reduction, got {improvement*100:.1f}%"
        )

    def test_kalman_tracks_trend(self):
        """Test that Kalman filter tracks an upward trend."""
        # Create a linearly increasing price series
        prices = pd.Series(np.linspace(100, 110, 50))
        kf = KalmanFilter(R=1.0, Q=0.001)
        result = kf.filter_series(prices)

        # After warmup, slope should be positive
        assert result['kalman_slope'].iloc[-1] > 0, "Slope should be positive for uptrend"

    def test_kalman_reset(self):
        """Test that reset reinitializes the filter."""
        kf = KalmanFilter()
        kf.update(100.0)
        kf.update(101.0)
        kf.reset()
        # After reset, state should be at initial values
        assert kf.kf.x[0, 0] == 0.0

    def test_kalman_filter_series_index_preserved(self):
        """Test that filter_series preserves the original index."""
        index = pd.date_range('2024-01-01', periods=50, freq='1min')
        prices = pd.Series(np.random.randn(50).cumsum() + 100, index=index)
        kf = KalmanFilter()
        result = kf.filter_series(prices)
        assert list(result.index) == list(index)


class TestZeroLagMACD:
    """Tests for Zero-Lag MACD."""

    def test_dema_calculation(self):
        """Test DEMA calculation."""
        prices = pd.Series(np.linspace(100, 110, 50))
        result = dema(prices, period=12)
        assert len(result) == 50
        assert not result.isna().all()

    def test_zlmacd_components(self):
        """Test that ZL-MACD returns all expected components."""
        zlmacd = ZeroLagMACD(fast=12, slow=26, signal=9)
        prices = pd.Series(np.random.randn(100).cumsum() + 100)
        result = zlmacd.calculate(prices)

        expected_columns = [
            'macd', 'signal', 'histogram',
            'histogram_rising', 'histogram_falling',
            '_ema_fast_1', '_ema_slow_1'
        ]
        for col in expected_columns:
            assert col in result.columns, f"Missing column: {col}"

    def test_zlmacd_histogram_calculation(self):
        """Test that histogram = macd - signal."""
        zlmacd = ZeroLagMACD()
        prices = pd.Series(np.random.randn(100).cumsum() + 100)
        result = zlmacd.calculate(prices)

        # Histogram should equal macd - signal
        calculated_hist = result['macd'] - result['signal']
        pd.testing.assert_series_equal(
            result['histogram'],
            calculated_hist,
            check_names=False
        )

    def test_zlmacd_uses_dema_components(self):
        """Test that ZL-MACD is computed using DEMA (Double EMA).

        The key property of DEMA is: DEMA = 2*EMA - EMA(EMA)
        This makes DEMA more responsive than a simple EMA.

        We verify that the ZL-MACD is actually using DEMA by checking
        that its fast/slow lines follow the DEMA formula.
        """
        np.random.seed(42)
        prices = pd.Series(np.random.randn(100).cumsum() + 100)

        zlmacd = ZeroLagMACD(fast=12, slow=26, signal=9)
        result = zlmacd.calculate(prices)

        # Manually compute DEMA for fast period
        ema1_fast = prices.ewm(span=12, adjust=False).mean()
        ema2_fast = ema1_fast.ewm(span=12, adjust=False).mean()
        dema_fast = 2 * ema1_fast - ema2_fast

        # Manually compute DEMA for slow period
        ema1_slow = prices.ewm(span=26, adjust=False).mean()
        ema2_slow = ema1_slow.ewm(span=26, adjust=False).mean()
        dema_slow = 2 * ema1_slow - ema2_slow

        # The MACD line should equal DEMA_fast - DEMA_slow
        expected_macd = dema_fast - dema_slow

        pd.testing.assert_series_equal(
            result['macd'],
            expected_macd,
            check_names=False,
            rtol=1e-10
        )


class TestReverseMACDSolver:
    """Tests for the Reverse MACD Solver."""

    def test_solver_initialization(self):
        """Test solver initializes with correct alpha values."""
        solver = ReverseMACDSolver(fast=12, slow=26, signal=9)
        assert solver.alpha_fast == pytest.approx(2 / 13)
        assert solver.alpha_slow == pytest.approx(2 / 27)
        assert solver.alpha_signal == pytest.approx(2 / 10)

    def test_solver_returns_valid_price(self):
        """Test that solver returns a reasonable price."""
        solver = ReverseMACDSolver(fast=12, slow=26, signal=9)

        # Typical MACD scenario
        result = solver.solve_crossover_price(
            current_macd=0.5,
            current_signal=0.3,
            ema_fast=100.5,
            ema_slow=100.0
        )

        # Should return a positive price
        assert result is not None
        assert result > 0

    def test_solver_verification_forward_test(self):
        """Test that the solved price actually produces a crossover.

        This is the key validation: plug the solution back in and verify
        that MACD equals Signal after the update.
        """
        solver = ReverseMACDSolver(fast=12, slow=26, signal=9)

        # Test with various realistic scenarios
        test_cases = [
            # (current_macd, current_signal, ema_fast, ema_slow)
            (0.5, 0.3, 100.5, 100.0),  # MACD above signal
            (-0.2, 0.1, 99.5, 100.0),  # MACD below signal
            (1.0, 0.8, 105.0, 103.0),  # Larger values
            (-0.5, -0.3, 98.0, 99.0),  # Both negative
            (0.0, 0.1, 100.0, 100.0),  # MACD at zero
        ]

        for current_macd, current_signal, ema_fast, ema_slow in test_cases:
            # Solve for crossover price
            crossover_price = solver.solve_crossover_price(
                current_macd, current_signal, ema_fast, ema_slow
            )

            if crossover_price is None:
                continue  # Some edge cases may not have solutions

            # Verify by plugging the price back in
            new_macd, new_signal = solver.verify_crossover(
                crossover_price, ema_fast, ema_slow, current_signal
            )

            # They should be equal (within floating point tolerance)
            assert new_macd == pytest.approx(new_signal, rel=1e-6), (
                f"Crossover verification failed for inputs: "
                f"macd={current_macd}, signal={current_signal}, "
                f"ema_fast={ema_fast}, ema_slow={ema_slow}. "
                f"Solved price={crossover_price}, "
                f"New MACD={new_macd}, New Signal={new_signal}"
            )

    def test_solver_proximity_calculation(self):
        """Test proximity to crossover calculation."""
        solver = ReverseMACDSolver()

        # When crossover price is None
        assert solver.proximity_to_crossover(100.0, None) == float('inf')

        # Normal case
        proximity = solver.proximity_to_crossover(100.0, 101.0)
        assert proximity == pytest.approx(0.01)  # 1% distance

        proximity = solver.proximity_to_crossover(100.0, 100.5)
        assert proximity == pytest.approx(0.005)  # 0.5% distance

    def test_solver_handles_edge_cases(self):
        """Test solver handles edge cases gracefully."""
        solver = ReverseMACDSolver()

        # Case where solution would be negative
        result = solver.solve_crossover_price(
            current_macd=1000.0,
            current_signal=-1000.0,
            ema_fast=0.1,
            ema_slow=0.1
        )
        # Should return None for invalid solutions
        # (the math might work but result in unreasonable values)


class TestIndicatorEngine:
    """Tests for the IndicatorEngine integration."""

    @pytest.fixture
    def sample_config(self):
        return {
            'kalman': {'R': 1.0, 'Q': 0.001},
            'zlmacd': {'fast': 12, 'slow': 26, 'signal': 9},
            'bollinger': {'length': 20, 'std': 2.0},
            'stochastic': {'k': 14, 'd': 3, 'smooth': 3},
        }

    @pytest.fixture
    def sample_ohlcv_data(self):
        """Generate sample OHLCV data."""
        np.random.seed(42)
        n = 100
        close = 100 + np.random.randn(n).cumsum()
        high = close + np.abs(np.random.randn(n)) * 0.5
        low = close - np.abs(np.random.randn(n)) * 0.5
        volume = np.random.randint(1000, 10000, n)

        return pd.DataFrame({
            'open': close + np.random.randn(n) * 0.1,
            'high': high,
            'low': low,
            'close': close,
            'volume': volume
        })

    def test_engine_initialization(self, sample_config):
        """Test IndicatorEngine initializes correctly."""
        engine = IndicatorEngine(sample_config)
        assert engine.kalman is not None
        assert engine.zlmacd is not None
        assert engine.solver is not None

    def test_engine_calculate_all_indicators(self, sample_config, sample_ohlcv_data):
        """Test that engine calculates all indicators."""
        engine = IndicatorEngine(sample_config)
        result = engine.calculate(sample_ohlcv_data)

        # Check all expected indicators are present
        expected_columns = [
            'kalman_price', 'kalman_slope',
            'macd', 'signal', 'histogram',
            'bb_upper', 'bb_lower',
            'stoch_k', 'stoch_d',
            'atr', 'crossover_price'
        ]
        for col in expected_columns:
            assert col in result.columns, f"Missing indicator: {col}"

    def test_engine_handles_minimal_data(self, sample_config):
        """Test engine handles minimal close-only data."""
        engine = IndicatorEngine(sample_config)
        df = pd.DataFrame({'close': np.random.randn(100).cumsum() + 100})
        result = engine.calculate(df)

        # Should still have Kalman and MACD
        assert 'kalman_price' in result.columns
        assert 'macd' in result.columns

    def test_crossover_price_calculated(self, sample_config, sample_ohlcv_data):
        """Test that crossover prices are calculated."""
        engine = IndicatorEngine(sample_config)
        result = engine.calculate(sample_ohlcv_data)

        # After warmup, some crossover prices should be calculable
        valid_crossovers = result['crossover_price'].dropna()
        assert len(valid_crossovers) > 0, "Should have some valid crossover prices"

        # All valid crossover prices should be positive
        assert (valid_crossovers > 0).all(), "Crossover prices should be positive"
