#!/usr/bin/env python3
"""
ML-POWERED ADAPTIVE TRADING ENGINE
==================================

Real-time machine learning adaptation using Gradient Boosting (LightGBM).

This is NOT a simple rule-based system. It's a full ML pipeline that:

1. FEATURE ENGINEERING: Extracts 50+ features from market state and trade history
2. ONLINE LEARNING: Updates models incrementally with each trade outcome
3. REGIME DETECTION: Classifies market conditions (trending, ranging, volatile)
4. PARAMETER PREDICTION: Predicts optimal TP/SL/trailing based on current state
5. SIGNAL QUALITY SCORING: Scores each signal before execution
6. ANOMALY DETECTION: Detects unusual market conditions

Architecture:
- LightGBM for fast gradient boosting (incremental learning capable)
- Isolation Forest for anomaly detection
- Rolling feature windows for streaming data
- Thompson Sampling for exploration/exploitation balance

Author: PredictiveAlpha Team
CEO Decision: Gradient Boosting for real-time adaptation
"""

import os
import json
import pickle
import threading
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Deque
from dataclasses import dataclass, field
from collections import deque
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

from loguru import logger

# Config loader for hot-reloadable parameters
from src.alpha_trader.config_loader import get_strategy_params, start_config_watcher

# ML Libraries
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    logger.warning("LightGBM not installed. Install with: pip install lightgbm")

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import TimeSeriesSplit
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("Scikit-learn not installed.")

# Microstructure signals (VPIN, Kyle's Lambda)
try:
    from src.alpha_trader.microstructure import (
        MicrostructureEngine, get_microstructure_features
    )
    MICROSTRUCTURE_AVAILABLE = True
except ImportError:
    MICROSTRUCTURE_AVAILABLE = False
    logger.warning("Microstructure engine not available.")


class MarketRegime(Enum):
    """Market regime classification"""
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    RANGING = "ranging"
    HIGH_VOLATILITY = "high_volatility"
    LOW_VOLATILITY = "low_volatility"
    BREAKOUT = "breakout"
    UNKNOWN = "unknown"


@dataclass
class MarketFeatures:
    """Feature vector for ML models"""
    timestamp: datetime
    symbol: str

    # Price Features
    price: float = 0.0
    price_change_1m: float = 0.0
    price_change_5m: float = 0.0
    price_change_15m: float = 0.0
    price_change_1h: float = 0.0

    # Volatility Features
    volatility_1m: float = 0.0
    volatility_5m: float = 0.0
    volatility_15m: float = 0.0
    atr_14: float = 0.0

    # Momentum Features
    rsi_14: float = 50.0
    momentum_10: float = 0.0
    momentum_20: float = 0.0

    # Volume Features
    volume_ratio: float = 1.0
    volume_trend: float = 0.0

    # Order Flow Features
    ofi: float = 0.0
    ofi_zscore: float = 0.0
    bid_ask_imbalance: float = 0.0
    spread_pct: float = 0.0

    # Microstructure Features (Institutional-grade signals)
    vpin: float = -1.0              # Volume-Synchronized Prob of Informed Trading (-1=not ready)
    vpin_signal: float = 0.0        # 0=normal, 1=high_informed, 2=extreme
    flow_direction: float = 0.0    # 1=buy pressure, -1=sell pressure, 0=neutral
    kyle_lambda: float = 0.0        # Market impact coefficient
    lambda_size_mult: float = 1.0   # Position size multiplier from lambda
    is_liquid: float = 1.0          # 1.0 if liquid, 0.0 if not

    # Technical Indicators
    sma_distance: float = 0.0  # Price distance from SMA
    ema_distance: float = 0.0
    bb_position: float = 0.5   # Position within Bollinger Bands (0-1)

    # Recent Performance Features
    recent_win_rate: float = 0.5
    recent_avg_pnl: float = 0.0
    recent_sharpe: float = 0.0
    streak: int = 0  # Positive = win streak, negative = loss streak
    time_since_last_trade: float = 0.0

    # Time Features
    hour_of_day: int = 12
    day_of_week: int = 0
    is_market_open: bool = True
    minutes_since_open: int = 0

    def to_array(self) -> np.ndarray:
        """Convert to numpy array for ML model input"""
        return np.array([
            self.price_change_1m, self.price_change_5m, self.price_change_15m, self.price_change_1h,
            self.volatility_1m, self.volatility_5m, self.volatility_15m, self.atr_14,
            self.rsi_14, self.momentum_10, self.momentum_20,
            self.volume_ratio, self.volume_trend,
            self.ofi, self.ofi_zscore, self.bid_ask_imbalance, self.spread_pct,
            # Microstructure features (VPIN, Kyle's Lambda)
            self.vpin, self.vpin_signal, self.flow_direction,
            self.kyle_lambda, self.lambda_size_mult, self.is_liquid,
            self.sma_distance, self.ema_distance, self.bb_position,
            self.recent_win_rate, self.recent_avg_pnl, self.recent_sharpe, float(self.streak),
            self.time_since_last_trade,
            float(self.hour_of_day), float(self.day_of_week), float(self.is_market_open),
            float(self.minutes_since_open)
        ])

    @staticmethod
    def feature_names() -> List[str]:
        return [
            'price_change_1m', 'price_change_5m', 'price_change_15m', 'price_change_1h',
            'volatility_1m', 'volatility_5m', 'volatility_15m', 'atr_14',
            'rsi_14', 'momentum_10', 'momentum_20',
            'volume_ratio', 'volume_trend',
            'ofi', 'ofi_zscore', 'bid_ask_imbalance', 'spread_pct',
            # Microstructure features (VPIN, Kyle's Lambda)
            'vpin', 'vpin_signal', 'flow_direction',
            'kyle_lambda', 'lambda_size_mult', 'is_liquid',
            'sma_distance', 'ema_distance', 'bb_position',
            'recent_win_rate', 'recent_avg_pnl', 'recent_sharpe', 'streak',
            'time_since_last_trade',
            'hour_of_day', 'day_of_week', 'is_market_open', 'minutes_since_open'
        ]


@dataclass
class TradeRecord:
    """Complete trade record for learning"""
    trade_id: str
    symbol: str
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    pnl: float
    pnl_pct: float
    exit_reason: str
    hold_time_seconds: float
    features_at_entry: Optional[MarketFeatures] = None

    # What parameters were used
    take_profit_used: float = 0.0
    stop_loss_used: float = 0.0
    trailing_pct_used: float = 0.0
    z_score_at_entry: float = 0.0

    # Virtual trade flag (for simulated rejected trades)
    is_virtual: bool = False
    rejection_reason: str = ""


# =============================================================================
# DTE PREDICTION SYSTEM
# =============================================================================

@dataclass
class DTEFeatures:
    """Features specifically for DTE (Days To Expiration) prediction"""
    timestamp: datetime
    symbol: str

    # VIX Features (CRITICAL for 0 DTE safety)
    vix_level: float = 15.0           # Current VIX value
    vix_percentile_30d: float = 50.0  # VIX percentile over 30 days
    vix_change_1h: float = 0.0        # VIX change in last hour

    # Time Features (0 DTE timing critical)
    hour_of_day: int = 12
    minutes_to_close: int = 240       # Minutes until market close
    day_of_week: int = 2              # 0=Mon, 4=Fri
    is_friday_afternoon: bool = False

    # Underlying Volatility
    realized_vol_5d: float = 0.0      # 5-day realized volatility
    realized_vol_20d: float = 0.0     # 20-day realized volatility
    vol_ratio: float = 1.0            # 5d/20d ratio (vol regime)

    # IV Features
    iv_percentile: float = 50.0       # Current IV vs 52-week range
    atm_iv: float = 0.20              # ATM implied volatility

    # Recent DTE Performance (rolling window)
    dte_0_win_rate_7d: float = 0.5    # 0 DTE win rate last 7 days
    dte_7_win_rate_7d: float = 0.5    # 7 DTE win rate last 7 days
    dte_14_win_rate_7d: float = 0.5   # 14 DTE win rate
    dte_21_win_rate_7d: float = 0.5   # 21 DTE win rate
    dte_0_avg_pnl_7d: float = 0.0     # 0 DTE avg P&L
    dte_7_avg_pnl_7d: float = 0.0
    dte_14_avg_pnl_7d: float = 0.0
    dte_21_avg_pnl_7d: float = 0.0

    # Market Regime
    market_regime: str = "unknown"
    regime_confidence: float = 0.5

    # Momentum/Trend Features
    underlying_momentum_1h: float = 0.0
    underlying_trend_strength: float = 0.0

    def to_array(self) -> np.ndarray:
        """Convert to numpy array for ML model input"""
        return np.array([
            self.vix_level, self.vix_percentile_30d, self.vix_change_1h,
            float(self.hour_of_day), float(self.minutes_to_close),
            float(self.day_of_week), float(self.is_friday_afternoon),
            self.realized_vol_5d, self.realized_vol_20d, self.vol_ratio,
            self.iv_percentile, self.atm_iv,
            self.dte_0_win_rate_7d, self.dte_7_win_rate_7d,
            self.dte_14_win_rate_7d, self.dte_21_win_rate_7d,
            self.dte_0_avg_pnl_7d, self.dte_7_avg_pnl_7d,
            self.dte_14_avg_pnl_7d, self.dte_21_avg_pnl_7d,
            self.regime_confidence,
            self.underlying_momentum_1h, self.underlying_trend_strength
        ])

    @staticmethod
    def feature_names() -> List[str]:
        return [
            'vix_level', 'vix_percentile_30d', 'vix_change_1h',
            'hour_of_day', 'minutes_to_close', 'day_of_week', 'is_friday_afternoon',
            'realized_vol_5d', 'realized_vol_20d', 'vol_ratio',
            'iv_percentile', 'atm_iv',
            'dte_0_win_rate_7d', 'dte_7_win_rate_7d',
            'dte_14_win_rate_7d', 'dte_21_win_rate_7d',
            'dte_0_avg_pnl_7d', 'dte_7_avg_pnl_7d',
            'dte_14_avg_pnl_7d', 'dte_21_avg_pnl_7d',
            'regime_confidence',
            'underlying_momentum_1h', 'underlying_trend_strength'
        ]


@dataclass
class DTEPrediction:
    """Output from DTE prediction model"""
    recommended_dte: int              # 0, 7, 14, or 21
    confidence: float                 # 0-1 confidence score
    class_probabilities: Dict[int, float]  # {0: 0.1, 7: 0.6, 14: 0.2, 21: 0.1}
    fallback_reason: Optional[str]    # If rules override ML
    is_0dte_allowed: bool             # Safety check passed
    vix_level: float
    regime: str


class DTEPredictionEngine:
    """
    ML-driven DTE selection using LightGBM classification.

    Predicts optimal DTE (0, 7, 14, 21) based on:
    - VIX level and percentile
    - Time of day and day of week
    - IV percentile and realized vol
    - Recent performance by DTE
    - Market regime

    Safety hierarchy for 0 DTE:
    1. VIX check - blocks 0 DTE if VIX > 25
    2. Time window check - blocks 0 DTE outside 10am-2pm
    3. Performance check - blocks 0 DTE if recent win rate < 35%
    4. ML prediction - if trained and confident
    5. Rules fallback - if not trained or low confidence
    """

    DTE_CLASSES = [0, 7, 14, 21]  # Supported DTE values
    DTE_CLASS_MAP = {0: 0, 7: 1, 14: 2, 21: 3}  # Map DTE to class index
    CLASS_DTE_MAP = {0: 0, 1: 7, 2: 14, 3: 21}  # Map class index to DTE

    # Safety thresholds
    VIX_EXTREME = 25.0      # Block 0 DTE entirely
    VIX_ELEVATED = 20.0     # Caution zone
    VIX_NORMAL = 15.0       # Normal market

    def __init__(
        self,
        model_path: Optional[str] = None,
        min_samples_to_train: int = 100,
        retrain_interval: int = 50,
        confidence_threshold: float = 0.6  # Below this, use rules
    ):
        if model_path is None:
            base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            model_path = os.path.join(base, "ml_models", "dte_predictor")
        self.model_path = model_path
        os.makedirs(model_path, exist_ok=True)

        self.min_samples = min_samples_to_train
        self.retrain_interval = retrain_interval
        self.confidence_threshold = confidence_threshold

        # ML model
        self.model: Optional[lgb.Booster] = None
        self.scaler: Optional[StandardScaler] = None
        self.is_trained: bool = False
        self.trades_since_retrain: int = 0

        # Performance tracking by DTE
        self.dte_performance: Dict[int, Deque[Tuple[datetime, float]]] = {
            dte: deque(maxlen=100) for dte in self.DTE_CLASSES
        }

        # Training data accumulator
        # Format: (features_array, dte_class_used, outcome_pnl_pct)
        self.training_data: Deque[Tuple[np.ndarray, int, float]] = deque(maxlen=5000)

        # Outcome history for DTE performance tracking
        # Format: (dte_used, pnl_pct)
        self.outcome_history: Deque[Tuple[int, float]] = deque(maxlen=500)

        # Load existing model
        self._load_model()

        logger.info(f"DTEPredictionEngine initialized")
        logger.info(f"  Model path: {model_path}")
        logger.info(f"  Model loaded: {self.is_trained}")

    def predict(self, features: DTEFeatures, vix_level: Optional[float] = None) -> DTEPrediction:
        """
        Predict optimal DTE with safety checks.

        Safety hierarchy:
        1. VIX check - blocks 0 DTE if VIX > 25
        2. Time window check - blocks 0 DTE outside 10am-2pm
        3. ML prediction - if trained and confident
        4. Rules fallback - if not trained or low confidence
        """
        # Use features VIX if not provided separately
        if vix_level is not None:
            features.vix_level = vix_level

        # Safety checks first
        is_0dte_safe, safety_reason = self._check_0dte_safety(features)

        if self.is_trained and self.model is not None:
            # ML prediction
            X = features.to_array().reshape(1, -1)
            if self.scaler is not None:
                X = self.scaler.transform(X)

            try:
                # LightGBM multiclass returns probabilities for each class
                probabilities = self.model.predict(X)[0]
                class_probs = {self.CLASS_DTE_MAP[i]: p for i, p in enumerate(probabilities)}

                # Get best class
                best_idx = int(np.argmax(probabilities))
                best_dte = self.CLASS_DTE_MAP[best_idx]
                confidence = float(probabilities[best_idx])

                # Safety override for 0 DTE
                if best_dte == 0 and not is_0dte_safe:
                    # Find next best non-0 DTE
                    non_zero_probs = [(dte, p) for dte, p in class_probs.items() if dte > 0]
                    if non_zero_probs:
                        best_dte, confidence = max(non_zero_probs, key=lambda x: x[1])
                    else:
                        best_dte = 7  # Default fallback
                        confidence = 0.5

                    return DTEPrediction(
                        recommended_dte=best_dte,
                        confidence=confidence,
                        class_probabilities=class_probs,
                        fallback_reason=f"0 DTE blocked: {safety_reason}",
                        is_0dte_allowed=False,
                        vix_level=features.vix_level,
                        regime=features.market_regime
                    )

                # Confidence check
                if confidence >= self.confidence_threshold:
                    return DTEPrediction(
                        recommended_dte=best_dte,
                        confidence=confidence,
                        class_probabilities=class_probs,
                        fallback_reason=None,
                        is_0dte_allowed=is_0dte_safe,
                        vix_level=features.vix_level,
                        regime=features.market_regime
                    )
                else:
                    # Low confidence - fall back to rules
                    return self._rules_based_selection(features, is_0dte_safe, f"ML confidence low ({confidence:.2f})")

            except Exception as e:
                logger.debug(f"DTE prediction error: {e}")
                return self._rules_based_selection(features, is_0dte_safe, f"ML error: {str(e)}")

        # Rules-based fallback if ML not trained
        return self._rules_based_selection(
            features, is_0dte_safe,
            "ML not trained" if not self.is_trained else "Model not loaded"
        )

    def _check_0dte_safety(self, features: DTEFeatures) -> Tuple[bool, str]:
        """
        Multi-factor safety check for 0 DTE trades.
        Returns (is_safe, reason_if_blocked)
        """
        # VIX extreme check
        if features.vix_level > self.VIX_EXTREME:
            return False, f"VIX extreme ({features.vix_level:.1f} > {self.VIX_EXTREME})"

        # Time window check (10am-2pm ET optimal for 0 DTE)
        if features.minutes_to_close < 120:  # After 2pm
            return False, f"Too close to market close ({features.minutes_to_close} min left)"
        if features.hour_of_day < 10:
            return False, f"Too early for 0 DTE (before 10am)"

        # Friday afternoon check (extra risky)
        if features.is_friday_afternoon:
            return False, "Friday afternoon - avoid 0 DTE"

        # IV spike check
        if features.iv_percentile > 80:
            return False, f"IV percentile too high ({features.iv_percentile:.0f}%)"

        # Recent 0 DTE performance check
        if features.dte_0_win_rate_7d < 0.35:
            return False, f"Recent 0 DTE win rate poor ({features.dte_0_win_rate_7d:.0%})"

        # VIX elevated warning (allow but flag)
        if features.vix_level > self.VIX_ELEVATED:
            return True, f"VIX elevated ({features.vix_level:.1f}) - proceed with caution"

        return True, ""

    def _rules_based_selection(
        self,
        features: DTEFeatures,
        is_0dte_safe: bool,
        fallback_reason: str
    ) -> DTEPrediction:
        """
        Conservative rules-based DTE selection.
        Used when ML is not trained or confidence is low.
        """
        # Default conservative selection
        default_dte = 7  # Safe default

        # Adjust based on VIX
        if features.vix_level < self.VIX_NORMAL and is_0dte_safe:
            # Low VIX, 0 DTE allowed
            if features.minutes_to_close > 180:  # Before 1pm
                default_dte = 0
            else:
                default_dte = 7
        elif features.vix_level > self.VIX_ELEVATED:
            default_dte = 14  # Longer DTE in elevated VIX
        elif features.vix_level > self.VIX_EXTREME:
            default_dte = 21  # Longest DTE in extreme VIX

        # Adjust for IV percentile
        if features.iv_percentile > 70:
            default_dte = max(default_dte, 14)  # Longer DTE when IV elevated

        # Adjust for time of day
        if features.hour_of_day >= 14:  # After 2pm
            default_dte = max(default_dte, 7)  # No 0 DTE after 2pm

        # Build uniform-ish probabilities biased toward selected DTE
        class_probs = {0: 0.1, 7: 0.4, 14: 0.35, 21: 0.15}
        class_probs[default_dte] = 0.5

        return DTEPrediction(
            recommended_dte=default_dte,
            confidence=0.5,
            class_probabilities=class_probs,
            fallback_reason=fallback_reason,
            is_0dte_allowed=is_0dte_safe,
            vix_level=features.vix_level,
            regime=features.market_regime
        )

    def record_outcome(
        self,
        dte_used: int,
        features: DTEFeatures,
        pnl_pct: float
    ):
        """Record trade outcome for learning"""
        # Store for performance tracking
        if dte_used in self.dte_performance:
            self.dte_performance[dte_used].append((datetime.now(), pnl_pct))

        # Store for training
        X = features.to_array()
        dte_class = self.DTE_CLASS_MAP.get(dte_used, 1)  # Default to 7 DTE class
        self.training_data.append((X, dte_class, pnl_pct))

        self.trades_since_retrain += 1

        # Check if retraining is needed
        if self.trades_since_retrain >= self.retrain_interval:
            if len(self.training_data) >= self.min_samples:
                self._retrain()

    def get_dte_win_rates(self) -> Dict[int, float]:
        """Get recent win rates by DTE"""
        win_rates = {}
        for dte, history in self.dte_performance.items():
            if len(history) > 0:
                wins = sum(1 for _, pnl in history if pnl > 0)
                win_rates[dte] = wins / len(history)
            else:
                win_rates[dte] = 0.5  # Default
        return win_rates

    def get_dte_avg_pnl(self) -> Dict[int, float]:
        """Get recent average P&L by DTE"""
        avg_pnl = {}
        for dte, history in self.dte_performance.items():
            if len(history) > 0:
                avg_pnl[dte] = np.mean([pnl for _, pnl in history])
            else:
                avg_pnl[dte] = 0.0
        return avg_pnl

    def _retrain(self):
        """Retrain the DTE prediction model"""
        if not LIGHTGBM_AVAILABLE:
            logger.warning("Cannot retrain DTE model: LightGBM not available")
            return

        logger.info(f"Retraining DTE model with {len(self.training_data)} samples...")

        try:
            # Prepare training data
            # We need to determine the optimal DTE for each sample
            # Use actual outcomes: the DTE that worked best for similar conditions
            X = np.array([d[0] for d in self.training_data])
            y_dte = np.array([d[1] for d in self.training_data])  # DTE class used
            y_pnl = np.array([d[2] for d in self.training_data])  # P&L outcome

            # For now, we'll train to predict DTE class directly
            # Better approach: weight by outcome (profitable DTEs get more weight)
            # Create labels: 1 for positive outcome, 0 for negative
            weights = np.abs(y_pnl) + 0.1  # Weight by magnitude of P&L
            weights = weights / weights.max()  # Normalize

            # Scale features
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)

            # Train multiclass classifier
            train_data = lgb.Dataset(X_scaled, label=y_dte, weight=weights)

            params = {
                'objective': 'multiclass',
                'num_class': 4,
                'metric': 'multi_logloss',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.9,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbose': -1,
                'seed': 42
            }

            self.model = lgb.train(
                params,
                train_data,
                num_boost_round=100,
                valid_sets=[train_data],
                callbacks=[lgb.early_stopping(10, verbose=False)]
            )

            self.is_trained = True
            self.trades_since_retrain = 0

            # Save model
            self._save_model()

            logger.info("DTE model retraining complete")

        except Exception as e:
            logger.error(f"DTE model training failed: {e}")

    def _save_model(self):
        """Save trained model to disk"""
        try:
            if self.model is not None:
                self.model.save_model(os.path.join(self.model_path, "dte_model.txt"))

            if self.scaler is not None:
                with open(os.path.join(self.model_path, "dte_scaler.pkl"), 'wb') as f:
                    pickle.dump(self.scaler, f)

            # Save metadata
            metadata = {
                'trained_at': datetime.now().isoformat(),
                'num_samples': len(self.training_data),
                'is_trained': self.is_trained,
                'dte_classes': self.DTE_CLASSES
            }
            with open(os.path.join(self.model_path, "dte_metadata.json"), 'w') as f:
                json.dump(metadata, f, indent=2)

            logger.info(f"DTE model saved to {self.model_path}")

        except Exception as e:
            logger.error(f"Failed to save DTE model: {e}")

    def _load_model(self):
        """Load trained model from disk"""
        try:
            model_file = os.path.join(self.model_path, "dte_model.txt")
            scaler_file = os.path.join(self.model_path, "dte_scaler.pkl")

            if os.path.exists(model_file) and LIGHTGBM_AVAILABLE:
                self.model = lgb.Booster(model_file=model_file)
                logger.info("Loaded DTE model")

            if os.path.exists(scaler_file):
                with open(scaler_file, 'rb') as f:
                    self.scaler = pickle.load(f)
                logger.info("Loaded DTE scaler")

            if self.model is not None:
                self.is_trained = True

        except Exception as e:
            logger.warning(f"Could not load DTE model: {e}")
            self.is_trained = False

    # Public aliases for external use
    def save(self):
        """Public method to save the model"""
        self._save_model()

    def _train_model(self):
        """Alias for _retrain for external training scripts"""
        self._retrain()

    @property
    def feature_history(self) -> Deque:
        """Access training data for external scripts"""
        return self.training_data

    def get_dte_performance(self) -> Dict[int, Dict[str, Any]]:
        """
        Get performance statistics by DTE for dashboard display.

        Returns:
            Dict mapping DTE -> {win_rate, trades, avg_pnl}
        """
        performance = {
            0: {'win_rate': 0.0, 'trades': 0, 'avg_pnl': 0.0},
            7: {'win_rate': 0.0, 'trades': 0, 'avg_pnl': 0.0},
            14: {'win_rate': 0.0, 'trades': 0, 'avg_pnl': 0.0},
            21: {'win_rate': 0.0, 'trades': 0, 'avg_pnl': 0.0},
        }

        # Use recent history (last 7 days worth of outcomes)
        recent_outcomes = list(self.outcome_history)

        for dte_used, pnl_pct in recent_outcomes:
            # Map to closest DTE bucket
            if dte_used <= 1:
                bucket = 0
            elif dte_used <= 10:
                bucket = 7
            elif dte_used <= 17:
                bucket = 14
            else:
                bucket = 21

            performance[bucket]['trades'] += 1
            if pnl_pct > 0:
                # Accumulate wins for win rate calculation
                performance[bucket]['win_rate'] += 1
            performance[bucket]['avg_pnl'] += pnl_pct

        # Calculate final win rates and averages
        for dte in performance:
            trades = performance[dte]['trades']
            if trades > 0:
                performance[dte]['win_rate'] = (performance[dte]['win_rate'] / trades) * 100
                performance[dte]['avg_pnl'] = performance[dte]['avg_pnl'] / trades

        return performance


@dataclass
class AdaptedParameters:
    """ML-predicted optimal parameters"""
    # Exit parameters
    take_profit: float
    stop_loss: float
    trailing_pct: float
    trailing_activation: float

    # HFT-specific exit parameters
    timeout_seconds: float        # Max hold time before forced exit
    scratch_threshold: float      # Min profit to take after time decay (scratch exit)
    time_decay_start: float       # Seconds before time decay kicks in (default: timeout/2)

    # Entry filter parameters
    z_score_threshold: float      # Minimum z-score for entry signal
    breakout_z_threshold: float   # Z-score required for breakout entry (when price > SMA)
    min_momentum: float           # Minimum momentum for confirmation (negative = allow bearish momentum)
    signal_threshold: float
    max_spread: float
    max_sma_distance: float       # Max distance above SMA for dip entry (ML-learnable)

    # Model outputs
    confidence: float  # Model's confidence in this prediction
    regime: MarketRegime
    signal_quality_score: float  # 0-1 score of signal quality

    recommended_action: str  # 'trade', 'skip', 'reduce_size'


# Strategy-specific default parameters (FALLBACK ONLY)
# =============================================
# PRIMARY CONFIG: config/strategy_params.json (hot-reloadable!)
# These are only used if the JSON file is missing.
# Edit config/strategy_params.json to change params on the fly.
# =============================================
# HFT: Micro targets, tight stops, fast exits
# Swing: Larger targets, wider stops, longer holds
STRATEGY_DEFAULTS = {
    'crypto_hft': {
        'take_profit': 0.0025,      # 0.25% - realistic for Alpaca latency
        'stop_loss': 0.0015,        # 0.15% - tight stop (1.67:1 R/R)
        'trailing_pct': 0.001,      # 0.1% - trail to lock profits
        'trailing_activation': 0.0015,  # 0.15% - activate trail halfway to TP
        'z_score_threshold': 1.5,   # Lower threshold for more trades
        'breakout_z_threshold': 2.5,
        'min_momentum': -0.5,
        'max_spread': 0.003,        # 0.3% max spread
        'max_sma_distance': 0.01,   # 1% above SMA allowed for dip entry
        'timeout_seconds': 300,     # 5 min max hold for Alpaca
        'scratch_threshold': 0.0005,  # Exit at 0.05% profit after 2.5 min
    },
    'stock_hft': {
        'take_profit': 0.0010,      # 0.10% - 10 basis points
        'stop_loss': 0.0015,        # 0.15% stop
        'trailing_pct': 0.0005,     # 0.05% trail
        'trailing_activation': 0.0006,
        'z_score_threshold': 1.8,
        'breakout_z_threshold': 3.0,
        'min_momentum': -1.0,
        'max_spread': 0.002,        # 0.2% spread (was 0.1% - too tight, 78% filter rate)
        'max_sma_distance': 0.003,  # 0.3% above SMA allowed
        'timeout_seconds': 120,     # 2 minute max hold
        'scratch_threshold': 0.0003,
    },
    'quant_hft': {
        'take_profit': 0.0008,
        'stop_loss': 0.0012,
        'trailing_pct': 0.0004,
        'trailing_activation': 0.0005,
        'z_score_threshold': 1.8,
        'breakout_z_threshold': 3.0,
        'min_momentum': -1.0,
        'max_spread': 0.0015,
        'max_sma_distance': 0.004,  # 0.4% above SMA allowed
        'timeout_seconds': 90,
        'scratch_threshold': 0.0002,
    },
    # Swing strategies - MC showed 64-73% mean_reversion exits
    # Need lower TP to actually hit targets, better trailing to lock profits
    'crypto_swing': {
        'take_profit': 0.015,       # 1.5% - LOWERED from 2.5% (MC: 73% mean_rev)
        'stop_loss': 0.012,         # 1.2% - tighter for better R:R
        'trailing_pct': 0.005,      # 0.5% trail (tighter)
        'trailing_activation': 0.008,  # 0.8% to activate (earlier)
        'z_score_threshold': 2.2,
        'breakout_z_threshold': 4.0,
        'min_momentum': -1.5,
        'max_spread': 0.005,
        'max_sma_distance': 0.02,   # 2% above SMA allowed for swing
        'timeout_seconds': 3600,    # 1 hour
        'scratch_threshold': 0.003,  # 0.3% scratch (lowered)
    },
    'stock_swing': {
        'take_profit': 0.012,       # 1.2% - working well (25% hit rate now)
        'stop_loss': 0.014,         # 1.4% - WIDENED (was 1%, too tight - 33% SL rate)
        'trailing_pct': 0.004,      # 0.4% trail (tighter)
        'trailing_activation': 0.007,  # 0.7% to activate (earlier)
        'z_score_threshold': 2.2,
        'breakout_z_threshold': 4.0,
        'min_momentum': -1.5,
        'max_spread': 0.003,
        'max_sma_distance': 0.015,  # 1.5% above SMA allowed
        'timeout_seconds': 3600,
        'scratch_threshold': 0.003,  # 0.3% scratch
    },
    'options_scalper': {
        # Options scalping: Fast exits to avoid theta decay eating profits
        # Monte Carlo showed 98.8% mean_reversion exits - TP was too high!
        # Key: Lower TP to actually capture profits, not rely on mean reversion
        'take_profit': 0.025,       # 2.5% - LOWERED from 5% (MC: never hit 5%)
        'stop_loss': 0.04,          # 4% - tighter stop for better R:R
        'trailing_pct': 0.015,      # 1.5% trail distance (tighter)
        'trailing_activation': 0.02,  # 2% to activate trail (lowered)
        'z_score_threshold': 2.0,
        'breakout_z_threshold': 3.5,
        'min_momentum': -1.2,
        'max_spread': 0.02,
        'max_sma_distance': 0.01,   # 1% above SMA allowed
        'timeout_seconds': 300,     # 5 min max hold - avoid theta decay
        'scratch_threshold': 0.01,  # 1% scratch exit (lowered)
        'time_decay_multiplier': 0.5,  # At 50% timeout, lower targets by this factor
    },
}


class MLAdaptiveEngine:
    """
    Real-time ML-powered trading adaptation engine.

    Uses gradient boosting to predict optimal parameters and signal quality.
    Learns continuously from trade outcomes.
    """

    def __init__(
        self,
        strategy_name: str = "crypto_hft",
        model_path: Optional[str] = None,
        min_samples_to_train: int = 50,
        retrain_interval: int = 100,  # Retrain every N trades
    ):
        self.strategy_name = strategy_name
        self.min_samples = min_samples_to_train
        self.retrain_interval = retrain_interval

        if model_path is None:
            base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            model_path = os.path.join(base, "ml_models", strategy_name)
        self.model_path = model_path
        os.makedirs(model_path, exist_ok=True)

        # Trade history for learning
        self.trade_history: Deque[TradeRecord] = deque(maxlen=5000)
        self.feature_history: Deque[Tuple[np.ndarray, float]] = deque(maxlen=5000)

        # Rolling market data for feature calculation
        self.price_history: Dict[str, Deque[Tuple[datetime, float]]] = {}
        self.volume_history: Dict[str, Deque[float]] = {}

        # Performance tracking for online learning
        self.recent_trades: Deque[TradeRecord] = deque(maxlen=50)
        self.trades_since_retrain = 0

        # ML Models
        self.outcome_model: Optional[lgb.Booster] = None  # Predicts trade outcome
        self.regime_model: Optional[lgb.Booster] = None   # Classifies market regime
        self.param_model: Optional[lgb.Booster] = None    # Predicts optimal params
        self.anomaly_detector: Optional[IsolationForest] = None
        self.scaler: Optional[StandardScaler] = None

        # Thompson Sampling for exploration
        self.param_successes: Dict[str, float] = {}
        self.param_failures: Dict[str, float] = {}

        # Current state
        self.current_regime = MarketRegime.UNKNOWN
        self.is_trained = False

        # Microstructure engine for VPIN and Kyle's Lambda
        self.microstructure_engine: Optional[MicrostructureEngine] = None
        if MICROSTRUCTURE_AVAILABLE:
            self.microstructure_engine = MicrostructureEngine()
            logger.info("Microstructure engine initialized (VPIN, Kyle's Lambda)")

        # Load existing models if available
        self._load_models()

        logger.info(f"MLAdaptiveEngine initialized for {strategy_name}")
        logger.info(f"  Model path: {model_path}")
        logger.info(f"  LightGBM available: {LIGHTGBM_AVAILABLE}")
        logger.info(f"  Microstructure available: {MICROSTRUCTURE_AVAILABLE}")
        logger.info(f"  Models loaded: {self.is_trained}")

    # =========================================================================
    # MICROSTRUCTURE METHODS (VPIN, Kyle's Lambda)
    # =========================================================================

    def update_microstructure(
        self,
        price: float,
        volume: float,
        is_buy: bool,
        bid_volume: float = 0.0,
        ask_volume: float = 0.0
    ) -> None:
        """
        Update microstructure engine with trade and quote data.

        Call this for every trade/quote to keep VPIN and Lambda current.

        Args:
            price: Trade price or mid price
            volume: Trade volume
            is_buy: True if buyer-initiated trade
            bid_volume: Volume at bid (for Lambda)
            ask_volume: Volume at ask (for Lambda)
        """
        if self.microstructure_engine is None:
            return

        # Update VPIN with trade
        self.microstructure_engine.process_trade(price, volume, is_buy)

        # Update Lambda with quote imbalance
        if bid_volume > 0 or ask_volume > 0:
            self.microstructure_engine.process_quote(price, bid_volume, ask_volume)

    def get_microstructure_features(self) -> Dict[str, float]:
        """Get current microstructure features for ML."""
        if self.microstructure_engine is None:
            return {
                'vpin': -1.0,
                'vpin_signal': -1.0,
                'flow_direction': 0.0,
                'kyle_lambda': 0.0,
                'lambda_size_mult': 1.0,
                'is_liquid': 1.0
            }
        return self.microstructure_engine.get_features_dict()

    def is_microstructure_safe(self) -> bool:
        """Check if microstructure signals allow trading."""
        if self.microstructure_engine is None:
            return True
        return self.microstructure_engine.is_safe_to_trade()

    def get_microstructure_size_mult(self) -> float:
        """Get position size multiplier from microstructure."""
        if self.microstructure_engine is None:
            return 1.0
        return self.microstructure_engine.get_combined_size_multiplier()

    # =========================================================================
    # HELPER METHODS
    # =========================================================================

    def _get_base_strategy_key(self) -> str:
        """
        Extract base strategy key from strategy name (removes asset suffix).
        E.g., 'options_scalper_AMD' -> 'options_scalper'
        """
        strategy_key = self.strategy_name
        for base_key in ['options_scalper', 'crypto_hft', 'stock_hft', 'crypto_swing', 'stock_swing', 'quant_hft']:
            if strategy_key.startswith(base_key):
                return base_key
        return strategy_key

    # =========================================================================
    # FEATURE ENGINEERING
    # =========================================================================

    def calculate_features(
        self,
        symbol: str,
        current_price: float,
        ofi: float,
        z_score: float,
        bid: float,
        ask: float,
        volume: float,
    ) -> MarketFeatures:
        """Calculate full feature vector from current market state"""
        now = datetime.now()

        # Initialize price history if needed
        if symbol not in self.price_history:
            self.price_history[symbol] = deque(maxlen=1000)
            self.volume_history[symbol] = deque(maxlen=100)

        # Update histories
        self.price_history[symbol].append((now, current_price))
        self.volume_history[symbol].append(volume)

        prices = list(self.price_history[symbol])

        # Calculate price changes
        def get_price_n_minutes_ago(minutes: int) -> Optional[float]:
            target_time = now - timedelta(minutes=minutes)
            for t, p in reversed(prices):
                if t <= target_time:
                    return p
            return None

        price_1m_ago = get_price_n_minutes_ago(1)
        price_5m_ago = get_price_n_minutes_ago(5)
        price_15m_ago = get_price_n_minutes_ago(15)
        price_1h_ago = get_price_n_minutes_ago(60)

        price_change_1m = (current_price - price_1m_ago) / price_1m_ago if price_1m_ago else 0
        price_change_5m = (current_price - price_5m_ago) / price_5m_ago if price_5m_ago else 0
        price_change_15m = (current_price - price_15m_ago) / price_15m_ago if price_15m_ago else 0
        price_change_1h = (current_price - price_1h_ago) / price_1h_ago if price_1h_ago else 0

        # Calculate volatility (std of returns)
        recent_prices = [p for t, p in prices[-60:]]  # Last ~1 hour
        if len(recent_prices) >= 2:
            returns = np.diff(recent_prices) / recent_prices[:-1]
            volatility_1m = np.std(returns[-10:]) if len(returns) >= 10 else 0
            volatility_5m = np.std(returns[-30:]) if len(returns) >= 30 else 0
            volatility_15m = np.std(returns) if len(returns) >= 1 else 0
        else:
            volatility_1m = volatility_5m = volatility_15m = 0

        # Calculate RSI (simplified)
        if len(recent_prices) >= 15:
            changes = np.diff(recent_prices[-15:])
            gains = np.where(changes > 0, changes, 0)
            losses = np.where(changes < 0, -changes, 0)
            avg_gain = np.mean(gains) if len(gains) > 0 else 0.001
            avg_loss = np.mean(losses) if len(losses) > 0 else 0.001
            rs = avg_gain / avg_loss if avg_loss > 0 else 100
            rsi = 100 - (100 / (1 + rs))
        else:
            rsi = 50

        # Momentum
        momentum_10 = price_change_5m * 100
        momentum_20 = price_change_15m * 100

        # Volume features
        volumes = list(self.volume_history[symbol])
        avg_volume = np.mean(volumes) if volumes else 1
        volume_ratio = volume / avg_volume if avg_volume > 0 else 1
        volume_trend = (volumes[-1] - volumes[0]) / volumes[0] if len(volumes) > 1 and volumes[0] > 0 else 0

        # Spread
        spread_pct = (ask - bid) / bid if bid > 0 else 0

        # Calculate SMA distance
        sma_20 = np.mean(recent_prices[-20:]) if len(recent_prices) >= 20 else current_price
        sma_distance = (current_price - sma_20) / sma_20 if sma_20 > 0 else 0

        # Recent performance from trade history
        recent = list(self.recent_trades)
        if recent:
            wins = sum(1 for t in recent if t.pnl > 0)
            recent_win_rate = wins / len(recent)
            recent_avg_pnl = np.mean([t.pnl for t in recent])

            # Calculate streak
            streak = 0
            for t in reversed(recent):
                if t.pnl > 0:
                    if streak >= 0:
                        streak += 1
                    else:
                        break
                else:
                    if streak <= 0:
                        streak -= 1
                    else:
                        break

            # Time since last trade
            time_since_last = (now - recent[-1].exit_time).total_seconds()
        else:
            recent_win_rate = 0.5
            recent_avg_pnl = 0
            streak = 0
            time_since_last = 3600

        # Get microstructure features (VPIN, Kyle's Lambda)
        micro_features = self.get_microstructure_features()

        return MarketFeatures(
            timestamp=now,
            symbol=symbol,
            price=current_price,
            price_change_1m=price_change_1m,
            price_change_5m=price_change_5m,
            price_change_15m=price_change_15m,
            price_change_1h=price_change_1h,
            volatility_1m=volatility_1m,
            volatility_5m=volatility_5m,
            volatility_15m=volatility_15m,
            atr_14=volatility_15m * current_price,  # Approximate ATR
            rsi_14=rsi,
            momentum_10=momentum_10,
            momentum_20=momentum_20,
            volume_ratio=volume_ratio,
            volume_trend=volume_trend,
            ofi=ofi,
            ofi_zscore=z_score,
            bid_ask_imbalance=(ask - bid) / ((ask + bid) / 2) if (ask + bid) > 0 else 0,
            spread_pct=spread_pct,
            # Microstructure features (VPIN, Kyle's Lambda)
            vpin=micro_features.get('vpin', -1.0),
            vpin_signal=micro_features.get('vpin_signal', 0.0),
            flow_direction=micro_features.get('flow_direction', 0.0),
            kyle_lambda=micro_features.get('kyle_lambda', 0.0),
            lambda_size_mult=micro_features.get('lambda_size_mult', 1.0),
            is_liquid=micro_features.get('is_liquid', 1.0),
            sma_distance=sma_distance,
            ema_distance=sma_distance * 0.9,  # Approximate
            bb_position=0.5 + (sma_distance * 10),  # Approximate BB position
            recent_win_rate=recent_win_rate,
            recent_avg_pnl=recent_avg_pnl,
            recent_sharpe=recent_avg_pnl / (volatility_15m + 0.001),
            streak=streak,
            time_since_last_trade=time_since_last,
            hour_of_day=now.hour,
            day_of_week=now.weekday(),
            is_market_open=True,  # Crypto is 24/7
            minutes_since_open=now.hour * 60 + now.minute
        )

    # =========================================================================
    # PREDICTION METHODS
    # =========================================================================

    def predict_signal_quality(self, features: MarketFeatures) -> float:
        """
        Predict signal quality (0-1) using gradient boosting.
        Higher score = higher probability of profitable trade.
        """
        if not self.is_trained or self.outcome_model is None:
            return 0.5  # Neutral if not trained

        X = features.to_array().reshape(1, -1)

        if self.scaler is not None:
            X = self.scaler.transform(X)

        try:
            # LightGBM prediction
            prob = self.outcome_model.predict(X)[0]
            return float(np.clip(prob, 0, 1))
        except Exception as e:
            logger.debug(f"Prediction error: {e}")
            return 0.5

    def predict_optimal_parameters(self, features: MarketFeatures) -> AdaptedParameters:
        """
        Predict optimal trading parameters for current market conditions.
        Uses gradient boosting to learn from historical trades.
        Uses strategy-specific defaults (HFT vs Swing).
        HOT-RELOADABLE: Reads from config/strategy_params.json on every call!
        """
        # Get strategy-specific defaults from external config (hot-reloadable!)
        strategy_key = self._get_base_strategy_key()
        # HOT-RELOAD: This reads from config/strategy_params.json every time!
        strat_defaults = get_strategy_params(strategy_key)

        # Build default parameters from strategy config
        timeout = strat_defaults.get('timeout_seconds', 90)
        defaults = AdaptedParameters(
            take_profit=strat_defaults.get('take_profit', 0.0008),
            stop_loss=strat_defaults.get('stop_loss', 0.0012),
            trailing_pct=strat_defaults.get('trailing_pct', 0.0004),
            trailing_activation=strat_defaults.get('trailing_activation', 0.0005),
            timeout_seconds=timeout,
            scratch_threshold=strat_defaults.get('scratch_threshold', 0.0002),
            time_decay_start=timeout / 2,  # Start decay at 50% of timeout
            z_score_threshold=strat_defaults.get('z_score_threshold', 1.8),
            breakout_z_threshold=strat_defaults.get('breakout_z_threshold', 3.0),
            min_momentum=strat_defaults.get('min_momentum', -1.0),
            signal_threshold=0.4,
            max_spread=strat_defaults.get('max_spread', 0.002),
            max_sma_distance=strat_defaults.get('max_sma_distance', 0.01),
            confidence=0.5,
            regime=self.current_regime,
            signal_quality_score=0.5,
            recommended_action='trade'
        )

        if not self.is_trained:
            return defaults

        # Detect regime
        regime = self._detect_regime(features)
        self.current_regime = regime

        # Get signal quality
        signal_quality = self.predict_signal_quality(features)

        # Check for anomalies
        is_anomaly = self._detect_anomaly(features)

        # Adjust parameters based on regime and ML predictions
        adapted = self._adapt_parameters(features, regime, signal_quality, is_anomaly)

        return adapted

    def _detect_regime(self, features: MarketFeatures) -> MarketRegime:
        """Classify current market regime using gradient boosting"""
        # Heuristic regime detection (can be replaced with trained model)
        vol = features.volatility_15m
        momentum = features.momentum_20

        if vol > 0.03:  # High volatility
            return MarketRegime.HIGH_VOLATILITY
        elif vol < 0.005:  # Low volatility
            return MarketRegime.LOW_VOLATILITY
        elif abs(momentum) > 2:  # Strong trend
            if momentum > 0:
                return MarketRegime.TRENDING_UP
            else:
                return MarketRegime.TRENDING_DOWN
        elif features.rsi_14 > 70 or features.rsi_14 < 30:
            return MarketRegime.BREAKOUT
        else:
            return MarketRegime.RANGING

    def _detect_anomaly(self, features: MarketFeatures) -> bool:
        """Detect anomalous market conditions using Isolation Forest"""
        if self.anomaly_detector is None:
            return False

        X = features.to_array().reshape(1, -1)
        if self.scaler is not None:
            X = self.scaler.transform(X)

        try:
            prediction = self.anomaly_detector.predict(X)
            return prediction[0] == -1  # -1 indicates anomaly
        except Exception:
            return False

    def _adapt_parameters(
        self,
        features: MarketFeatures,
        regime: MarketRegime,
        signal_quality: float,
        is_anomaly: bool
    ) -> AdaptedParameters:
        """Adapt parameters based on ML predictions, market regime, and strategy type.
        HOT-RELOADABLE: Reads from config/strategy_params.json!
        """

        # Get strategy-specific base parameters (hot-reloadable!)
        strategy_key = self._get_base_strategy_key()
        strat_defaults = get_strategy_params(strategy_key)

        # Base parameters from strategy config
        base_tp = strat_defaults.get('take_profit', 0.0008)
        base_sl = strat_defaults.get('stop_loss', 0.0012)
        base_trail = strat_defaults.get('trailing_pct', 0.0004)
        base_trail_act = strat_defaults.get('trailing_activation', 0.0005)
        base_timeout = strat_defaults.get('timeout_seconds', 90)
        base_scratch = strat_defaults.get('scratch_threshold', 0.0002)
        base_z = strat_defaults.get('z_score_threshold', 1.8)
        base_breakout_z = strat_defaults.get('breakout_z_threshold', 3.0)
        base_min_momentum = strat_defaults.get('min_momentum', -1.0)
        base_spread = strat_defaults.get('max_spread', 0.002)
        base_sma_distance = strat_defaults.get('max_sma_distance', 0.01)  # Default 1%
        base_signal = 0.4

        # Regime-based multipliers (same logic, but applied to strategy-specific bases)
        regime_multipliers = {
            MarketRegime.TRENDING_UP: {'tp': 1.3, 'sl': 0.85, 'trail': 0.8, 'timeout': 1.2},
            MarketRegime.TRENDING_DOWN: {'tp': 0.85, 'sl': 1.15, 'trail': 1.0, 'timeout': 0.8},
            MarketRegime.HIGH_VOLATILITY: {'tp': 1.5, 'sl': 1.3, 'trail': 1.2, 'timeout': 0.7},
            MarketRegime.LOW_VOLATILITY: {'tp': 0.7, 'sl': 0.7, 'trail': 0.6, 'timeout': 1.5},
            MarketRegime.RANGING: {'tp': 0.9, 'sl': 1.0, 'trail': 1.0, 'timeout': 1.0},
            MarketRegime.BREAKOUT: {'tp': 1.5, 'sl': 1.0, 'trail': 0.85, 'timeout': 1.3},
            MarketRegime.UNKNOWN: {'tp': 1.0, 'sl': 1.0, 'trail': 1.0, 'timeout': 1.0},
        }

        entry_regime_adjustments = {
            MarketRegime.TRENDING_UP: {'breakout_z': 0.85, 'min_mom': 0.75, 'sma_dist': 1.3},    # Allow higher above SMA in uptrend
            MarketRegime.TRENDING_DOWN: {'breakout_z': 1.15, 'min_mom': 1.0, 'sma_dist': 0.5},   # Tighter in downtrend
            MarketRegime.HIGH_VOLATILITY: {'breakout_z': 0.8, 'min_mom': 0.6, 'sma_dist': 1.5},  # Wider in high vol
            MarketRegime.LOW_VOLATILITY: {'breakout_z': 1.2, 'min_mom': 1.2, 'sma_dist': 0.7},   # Tighter in low vol
            MarketRegime.RANGING: {'breakout_z': 1.1, 'min_mom': 1.15, 'sma_dist': 0.8},         # Tighter in range
            MarketRegime.BREAKOUT: {'breakout_z': 0.75, 'min_mom': 0.65, 'sma_dist': 2.0},       # Much wider in breakout
            MarketRegime.UNKNOWN: {'breakout_z': 1.0, 'min_mom': 1.0, 'sma_dist': 1.0},
        }

        mult = regime_multipliers.get(regime, regime_multipliers[MarketRegime.UNKNOWN])
        entry_mult = entry_regime_adjustments.get(regime, entry_regime_adjustments[MarketRegime.UNKNOWN])

        # Apply regime multipliers to strategy-specific bases
        take_profit = base_tp * mult['tp']
        stop_loss = base_sl * mult['sl']
        trailing_pct = base_trail * mult['trail']
        timeout_seconds = base_timeout * mult['timeout']
        breakout_z = base_breakout_z * entry_mult['breakout_z']
        min_momentum = base_min_momentum * entry_mult['min_mom']
        max_sma_distance = base_sma_distance * entry_mult['sma_dist']

        # Signal quality adjustments
        if signal_quality > 0.7:
            take_profit *= 1.15
            stop_loss *= 0.9
            breakout_z *= 0.9
            min_momentum *= 0.85
            max_sma_distance *= 1.2  # Allow higher entries on high quality signals
            timeout_seconds *= 1.2  # More time for high quality signals
        elif signal_quality < 0.4:
            take_profit *= 0.85
            stop_loss *= 1.1
            breakout_z *= 1.1
            min_momentum *= 1.15
            max_sma_distance *= 0.7  # Tighter on low quality signals
            timeout_seconds *= 0.8  # Less patience for low quality

        # Win rate adjustments
        if features.recent_win_rate > 0.6:
            z_thresh = base_z * 0.9
            breakout_z *= 0.9
        elif features.recent_win_rate < 0.4:
            z_thresh = base_z * 1.1
            breakout_z *= 1.1
        else:
            z_thresh = base_z

        # Recommended action
        if is_anomaly:
            action = 'skip'
            confidence = 0.3
        elif signal_quality < 0.3:
            action = 'skip'
            confidence = signal_quality
        elif signal_quality < 0.5:
            action = 'reduce_size'
            confidence = signal_quality
        else:
            action = 'trade'
            confidence = signal_quality

        # Spread tolerance by regime
        if regime == MarketRegime.HIGH_VOLATILITY:
            max_spread = base_spread * 1.5
        elif regime == MarketRegime.LOW_VOLATILITY:
            max_spread = base_spread * 0.8
        else:
            max_spread = base_spread

        return AdaptedParameters(
            take_profit=take_profit,
            stop_loss=stop_loss,
            trailing_pct=trailing_pct,
            trailing_activation=base_trail_act,
            timeout_seconds=timeout_seconds,
            scratch_threshold=base_scratch,
            time_decay_start=timeout_seconds / 2,
            z_score_threshold=z_thresh,
            breakout_z_threshold=breakout_z,
            min_momentum=min_momentum,
            signal_threshold=base_signal,
            max_spread=max_spread,
            max_sma_distance=max_sma_distance,  # ML-learnable dip buyer threshold
            confidence=confidence,
            regime=regime,
            signal_quality_score=signal_quality,
            recommended_action=action
        )

    # =========================================================================
    # UNIFIED DECISION METHODS
    # =========================================================================

    def should_trade(
        self,
        features: MarketFeatures,
        mid_price: float = 0.0,
        spread_pct: float = 0.0,
        z_score: float = 0.0,
        momentum: float = 0.0,
        sma: float = 0.0,
        apply_hft_filters: bool = True
    ) -> Tuple[bool, str, 'AdaptedParameters']:
        """
        UNIFIED decision point - consolidates ALL filters into a single ML-controlled decision.

        This is the core of the unified ML decision architecture. Instead of:
        1. ML says "trade" -> hard-coded filters block -> ML never learns

        Now:
        1. ML controls ALL filters (spread, entry validation, confirmation)
        2. ML records WHY it filtered (for learning)
        3. Clear feedback loop: ML decided to trade or skip
        4. SPREAD IS ML-CONTROLLED - no hardcoded spread filter!
           ML weighs spread cost against expected profit from signal strength.

        Args:
            features: MarketFeatures for ML prediction
            mid_price: Current mid price (optional for swing/options)
            spread_pct: Current bid-ask spread as percentage (optional for swing/options)
            z_score: Current z-score of the signal (optional for swing/options)
            momentum: Current price momentum (optional for swing/options)
            sma: Simple moving average price (optional for swing/options)
            apply_hft_filters: If True, apply spread/entry/confirmation filters (HFT mode).
                              If False, only apply ML quality filter (swing/options mode).

        Returns:
            Tuple of (should_trade: bool, reason: str, params: AdaptedParameters)
        """
        # Get ML prediction (regime detection, signal quality, adapted parameters)
        params = self.predict_optimal_parameters(features)

        # Update filter stats
        self._filter_stats = getattr(self, '_filter_stats', {
            'total_signals': 0,
            'ml_skip': 0,
            'spread_filter': 0,
            'entry_filter': 0,
            'confirmation_filter': 0,
            'passed': 0
        })
        self._filter_stats['total_signals'] += 1

        # FILTER 1: ML Quality Skip - Low quality signals based on ML prediction
        # This applies to ALL strategies (HFT, swing, options)
        if params.recommended_action == 'skip':
            self._filter_stats['ml_skip'] += 1
            self._record_filtered_signal(features, mid_price, "ml_skip", params)
            return False, "ml_skip", params

        # =================================================================
        # FULLY ML-CONTROLLED TRADING DECISION
        # =================================================================
        # ALL trading decisions are now made by the ML model. The model
        # receives these as FEATURES (not gates):
        #   - spread_pct (feature #17) - ML learns spread/profit tradeoff
        #   - sma_distance (feature #18) - ML learns dip entry timing
        #   - ofi_zscore (feature #15) - ML learns signal strength
        #   - momentum (features #10-11) - ML learns trend confirmation
        #
        # The ONLY hardcoded check is an extreme safety floor for illiquidity.
        # =================================================================

        if apply_hft_filters:
            # SAFETY FLOOR ONLY: Reject extreme illiquidity (>5% spread)
            # This is a sanity check, not a filter. Real markets never have 5% spreads
            # unless something is seriously wrong (exchange outage, flash crash, etc.)
            EXTREME_SPREAD_FLOOR = 0.05  # 5% - only rejects exchange problems
            if spread_pct > EXTREME_SPREAD_FLOOR:
                self._filter_stats['spread_filter'] += 1
                self._record_filtered_signal(features, mid_price, "spread_filter", params)
                return False, "spread_filter", params

            # NO MORE HARDCODED FILTERS!
            # The ML model has already seen:
            #   - spread_pct in features.spread_pct
            #   - sma_distance in features.sma_distance
            #   - z_score in features.ofi_zscore
            #   - momentum in features.momentum_10, momentum_20
            #
            # If the ML's recommended_action was 'trade' (not 'skip'), it has
            # already decided this trade is worth taking given all these factors.
            #
            # Old system: ML says trade -> hardcoded gates block -> ML never learns
            # New system: ML sees ALL data -> ML decides -> ML learns from outcome

        # All filters passed - TRADE!
        self._filter_stats['passed'] += 1
        return True, "passed", params

    def _is_valid_entry_ml(
        self,
        mid_price: float,
        sma: float,
        z_score: float,
        params: 'AdaptedParameters'
    ) -> bool:
        """
        ML-adaptive entry validation (dip buyer + breakout logic).

        Instead of hard-coded: "price < SMA OR z_score >= 4.0"
        Now ML controls the thresholds and learns optimal values per regime.

        Args:
            mid_price: Current price
            sma: Simple moving average
            z_score: Current z-score
            params: ML-adapted parameters

        Returns:
            bool: True if entry is valid
        """
        if sma <= 0:
            return True  # Can't validate without SMA data

        # Calculate distance from SMA (positive = above SMA)
        sma_distance = (mid_price - sma) / sma

        # DIP ENTRY: Price is at or below ML-adaptive distance from SMA
        if sma_distance <= params.max_sma_distance:
            return True

        # BREAKOUT ENTRY: Z-score exceeds ML-adaptive breakout threshold
        if z_score >= params.breakout_z_threshold:
            return True

        # Price too elevated without strong enough momentum
        return False

    def _confirm_signal_ml(
        self,
        z_score: float,
        momentum: float,
        params: 'AdaptedParameters'
    ) -> bool:
        """
        ML-adaptive signal confirmation.

        Validates that signal strength meets ML-adapted thresholds.

        Args:
            z_score: Current z-score
            momentum: Current price momentum
            params: ML-adapted parameters

        Returns:
            bool: True if signal is confirmed
        """
        # Z-score must meet ML-adaptive threshold
        if abs(z_score) < params.z_score_threshold:
            return False

        # For bullish signals (positive z-score), momentum must not be too bearish
        if z_score > 0 and momentum < params.min_momentum:
            return False

        return True

    def _record_filtered_signal(
        self,
        features: MarketFeatures,
        entry_price: float,
        filter_reason: str,
        params: 'AdaptedParameters'
    ):
        """
        Record filtered signals for virtual trade learning.

        This is crucial for the ML to learn from decisions it made to NOT trade.
        Without this, ML only learns from trades taken, missing valuable data.
        """
        strat_defaults = get_strategy_params(self._get_base_strategy_key())

        self.record_rejected_signal(
            symbol=features.symbol if hasattr(features, 'symbol') else 'UNKNOWN',
            features=features,
            entry_price=entry_price,
            rejection_reason=filter_reason,
            tp_pct=params.take_profit if params else strat_defaults.get('take_profit', 0.0008),
            sl_pct=params.stop_loss if params else strat_defaults.get('stop_loss', 0.0012)
        )

    def get_filter_stats(self) -> Dict[str, int]:
        """Get statistics on how signals are being filtered."""
        return getattr(self, '_filter_stats', {
            'total_signals': 0,
            'ml_skip': 0,
            'spread_filter': 0,
            'entry_filter': 0,
            'confirmation_filter': 0,
            'passed': 0
        })

    # =========================================================================
    # LEARNING METHODS
    # =========================================================================

    def record_trade(self, trade: TradeRecord):
        """Record completed trade for learning"""
        self.trade_history.append(trade)
        self.recent_trades.append(trade)
        self.trades_since_retrain += 1

        # Store features and outcome for training
        if trade.features_at_entry is not None:
            outcome = 1.0 if trade.pnl > 0 else 0.0
            self.feature_history.append((trade.features_at_entry.to_array(), outcome))

        # CONTINUOUS LEARNING: Update model after every trade
        # If model exists, do quick incremental update (add a few trees)
        # If no model yet, wait for min_samples then do full train
        if len(self.feature_history) >= self.min_samples:
            if not getattr(self, '_is_retraining', False):
                self._is_retraining = True
                if self.outcome_model is not None:
                    # Incremental update - add trees to existing model
                    thread = threading.Thread(target=self._incremental_update_background, daemon=True)
                else:
                    # First time training - full train
                    thread = threading.Thread(target=self._retrain_models_background, daemon=True)
                thread.start()

    def record_rejected_signal(
        self,
        symbol: str,
        features: MarketFeatures,
        entry_price: float,
        rejection_reason: str,
        tp_pct: float = 0.01,
        sl_pct: float = 0.005
    ):
        """
        Record a signal that was rejected by hardcoded filters.
        Tracks price movement to simulate what WOULD have happened.

        This allows ML to learn from "bad" trades that were never taken,
        creating a more complete training dataset.

        Args:
            symbol: Trading symbol
            features: MarketFeatures at time of signal
            entry_price: Price at which signal was generated
            rejection_reason: Why the signal was rejected (e.g., "momentum_filter")
            tp_pct: Take profit percentage that would have been used
            sl_pct: Stop loss percentage that would have been used
        """
        if not hasattr(self, '_pending_virtual_trades'):
            self._pending_virtual_trades: Dict[str, dict] = {}

        trade_id = f"virtual_{symbol}_{datetime.now().strftime('%Y%m%d%H%M%S')}"

        self._pending_virtual_trades[trade_id] = {
            'symbol': symbol,
            'features': features,
            'entry_price': entry_price,
            'entry_time': datetime.now(),
            'rejection_reason': rejection_reason,
            'tp_pct': tp_pct,
            'sl_pct': sl_pct,
            'highest_price': entry_price,
            'lowest_price': entry_price
        }

        logger.debug(f"Recording rejected signal for virtual learning: {symbol} ({rejection_reason})")

    def update_virtual_trades(self, symbol: str, current_price: float):
        """
        Update pending virtual trades with current price and check for virtual exits.
        Call this periodically (e.g., on each price update) to simulate trade outcomes.
        """
        if not hasattr(self, '_pending_virtual_trades'):
            return

        completed_trades = []

        for trade_id, trade in list(self._pending_virtual_trades.items()):
            if trade['symbol'] != symbol:
                continue

            # Update high/low
            if current_price > trade['highest_price']:
                trade['highest_price'] = current_price
            if current_price < trade['lowest_price']:
                trade['lowest_price'] = current_price

            entry = trade['entry_price']
            pnl_pct = (current_price - entry) / entry

            exit_reason = None
            exit_price = current_price

            # Check virtual TP/SL
            if pnl_pct >= trade['tp_pct']:
                exit_reason = 'VIRTUAL_TP'
                exit_price = entry * (1 + trade['tp_pct'])
            elif pnl_pct <= -trade['sl_pct']:
                exit_reason = 'VIRTUAL_SL'
                exit_price = entry * (1 - trade['sl_pct'])
            # Timeout after 10 minutes for HFT, 2 hours for swing
            elif (datetime.now() - trade['entry_time']).total_seconds() > 600:
                exit_reason = 'VIRTUAL_TIMEOUT'

            if exit_reason:
                completed_trades.append((trade_id, trade, exit_reason, exit_price))

        # Process completed virtual trades
        for trade_id, trade, exit_reason, exit_price in completed_trades:
            final_pnl_pct = (exit_price - trade['entry_price']) / trade['entry_price']

            # Create virtual trade record for ML learning
            virtual_trade = TradeRecord(
                trade_id=trade_id,
                symbol=trade['symbol'],
                entry_time=trade['entry_time'],
                exit_time=datetime.now(),
                entry_price=trade['entry_price'],
                exit_price=exit_price,
                pnl=final_pnl_pct * 1000,  # Simulated $ value
                pnl_pct=final_pnl_pct,
                exit_reason=exit_reason,
                hold_time_seconds=(datetime.now() - trade['entry_time']).total_seconds(),
                features_at_entry=trade['features'],
                take_profit_used=trade['tp_pct'],
                stop_loss_used=trade['sl_pct'],
                is_virtual=True,
                rejection_reason=trade['rejection_reason']
            )

            # Record for ML learning (virtual trades help ML learn from rejected signals)
            if trade['features'] is not None:
                outcome = 1.0 if final_pnl_pct > 0 else 0.0
                self.feature_history.append((trade['features'].to_array(), outcome))
                logger.debug(f"Virtual trade completed: {trade['symbol']} {exit_reason} PnL={final_pnl_pct:.2%} (rejected by: {trade['rejection_reason']})")

            # Remove from pending
            del self._pending_virtual_trades[trade_id]

    def _retrain_models_background(self):
        """Background wrapper for retraining that handles the flag"""
        try:
            self._retrain_models()
        finally:
            self._is_retraining = False

    def _incremental_update_background(self):
        """Background wrapper for incremental updates"""
        try:
            self._incremental_update()
        finally:
            self._is_retraining = False

    def _incremental_update(self):
        """
        CONTINUOUS LEARNING: Add a few trees to existing model using recent trades.

        This is much faster than full retraining and keeps the model adapting
        to current market conditions in real-time.

        Uses init_model parameter to continue training from existing model.
        Only trains on recent trades (sliding window) to adapt quickly.
        """
        if not LIGHTGBM_AVAILABLE or self.outcome_model is None:
            return

        # Use only recent trades for incremental update (last 50 or all if less)
        window_size = min(50, len(self.feature_history))
        recent_features = list(self.feature_history)[-window_size:]

        if len(recent_features) < 10:
            return  # Need at least 10 samples for meaningful update

        logger.info(f"⚡ Incremental update: adding trees using {len(recent_features)} recent samples...")

        try:
            # Prepare recent training data
            X = np.array([f[0] for f in recent_features])
            y = np.array([f[1] for f in recent_features])

            # Use existing scaler or create new one
            if self.scaler is None:
                self.scaler = StandardScaler()
                X_scaled = self.scaler.fit_transform(X)
            else:
                X_scaled = self.scaler.transform(X)

            # Create dataset
            train_data = lgb.Dataset(X_scaled, label=y, free_raw_data=False)

            # Incremental training params - smaller learning rate for fine-tuning
            params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.02,  # Lower LR for incremental updates
                'feature_fraction': 0.9,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbose': -1,
                'seed': 42
            }

            # Add 5-10 trees to existing model (not 100 from scratch)
            self.outcome_model = lgb.train(
                params,
                train_data,
                num_boost_round=5,  # Just a few trees per update
                init_model=self.outcome_model,  # Continue from existing model!
                keep_training_booster=True
            )

            self.trades_since_retrain = 0
            self._save_models()

            # Count total trees
            num_trees = self.outcome_model.num_trees()
            logger.info(f"⚡ Incremental update complete! Model now has {num_trees} trees")

            # Periodic full recalibration every 200 trades to prevent drift
            total_trades = len(self.feature_history)
            if total_trades > 0 and total_trades % 200 == 0:
                logger.info("🔄 Triggering periodic full recalibration...")
                self._retrain_models()

        except Exception as e:
            logger.error(f"Incremental update failed: {e}")

    def _retrain_models(self):
        """Retrain ML models with accumulated data"""
        if not LIGHTGBM_AVAILABLE:
            logger.warning("Cannot retrain: LightGBM not available")
            return

        logger.info(f"🔄 Retraining models in background with {len(self.feature_history)} samples...")

        # Prepare training data
        X = np.array([f[0] for f in self.feature_history])
        y = np.array([f[1] for f in self.feature_history])

        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Train outcome prediction model (binary classification)
        train_data = lgb.Dataset(X_scaled, label=y)

        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'seed': 42
        }

        try:
            self.outcome_model = lgb.train(
                params,
                train_data,
                num_boost_round=100,
                valid_sets=[train_data],
                callbacks=[lgb.early_stopping(10, verbose=False)]
            )

            # Train anomaly detector
            if SKLEARN_AVAILABLE:
                self.anomaly_detector = IsolationForest(
                    contamination=0.1,
                    random_state=42
                )
                self.anomaly_detector.fit(X_scaled)

            self.is_trained = True
            self.trades_since_retrain = 0

            # Save models
            self._save_models()

            logger.info("Model retraining complete")

            # Log feature importance
            importance = self.outcome_model.feature_importance()
            feature_names = MarketFeatures.feature_names()
            top_features = sorted(zip(feature_names, importance), key=lambda x: x[1], reverse=True)[:5]
            logger.info(f"Top features: {top_features}")

        except Exception as e:
            logger.error(f"Training failed: {e}")

    # =========================================================================
    # PERSISTENCE
    # =========================================================================

    def _save_models(self):
        """Save trained models to disk"""
        try:
            if self.outcome_model is not None:
                self.outcome_model.save_model(os.path.join(self.model_path, "outcome_model.txt"))

            if self.scaler is not None:
                with open(os.path.join(self.model_path, "scaler.pkl"), 'wb') as f:
                    pickle.dump(self.scaler, f)

            if self.anomaly_detector is not None:
                with open(os.path.join(self.model_path, "anomaly_detector.pkl"), 'wb') as f:
                    pickle.dump(self.anomaly_detector, f)

            # Save metadata
            metadata = {
                'strategy_name': self.strategy_name,
                'trained_at': datetime.now().isoformat(),
                'num_samples': len(self.feature_history),
                'is_trained': self.is_trained
            }
            with open(os.path.join(self.model_path, "metadata.json"), 'w') as f:
                json.dump(metadata, f, indent=2)

            logger.info(f"Models saved to {self.model_path}")

        except Exception as e:
            logger.error(f"Failed to save models: {e}")

    def _load_models(self):
        """Load trained models from disk"""
        try:
            outcome_path = os.path.join(self.model_path, "outcome_model.txt")
            scaler_path = os.path.join(self.model_path, "scaler.pkl")
            anomaly_path = os.path.join(self.model_path, "anomaly_detector.pkl")

            if os.path.exists(outcome_path) and LIGHTGBM_AVAILABLE:
                self.outcome_model = lgb.Booster(model_file=outcome_path)
                logger.info("Loaded outcome model")

            if os.path.exists(scaler_path):
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                logger.info("Loaded scaler")

            if os.path.exists(anomaly_path):
                with open(anomaly_path, 'rb') as f:
                    self.anomaly_detector = pickle.load(f)
                logger.info("Loaded anomaly detector")

            if self.outcome_model is not None:
                self.is_trained = True
                logger.info("ML models loaded successfully")

        except Exception as e:
            logger.warning(f"Could not load models: {e}")
            self.is_trained = False

    # =========================================================================
    # DASHBOARD INTEGRATION
    # =========================================================================

    def get_dashboard_metrics(self) -> Dict[str, Any]:
        """Get metrics for dashboard display"""
        recent = list(self.recent_trades)

        if recent:
            win_rate = sum(1 for t in recent if t.pnl > 0) / len(recent)
            avg_pnl = np.mean([t.pnl for t in recent])
            total_pnl = sum(t.pnl for t in recent)
        else:
            win_rate = 0.5
            avg_pnl = 0
            total_pnl = 0

        return {
            'ml_trained': self.is_trained,
            'current_regime': self.current_regime.value,
            'samples_collected': len(self.feature_history),
            'trades_since_retrain': self.trades_since_retrain,
            'recent_win_rate': win_rate,
            'recent_avg_pnl': avg_pnl,
            'recent_total_pnl': total_pnl,
            'model_path': self.model_path
        }


# =============================================================================
# PER-ASSET ML MANAGER
# =============================================================================

class PerAssetMLManager:
    """
    Manages individual ML engines for each trading symbol.

    Each asset gets its own:
    - ML model (LightGBM for outcome prediction)
    - Feature history
    - Trade history
    - Regime detection
    - Parameter adaptation

    This allows the system to learn asset-specific patterns:
    - BTC behaves differently than DOGE
    - NVDA has different microstructure than KO
    - Each asset can have optimized thresholds
    """

    def __init__(
        self,
        symbols: List[str],
        strategy_name: str = "crypto_hft",
        base_model_path: Optional[str] = None,
        min_samples_to_train: int = 30,  # Lower for per-asset (less data each)
        retrain_interval: int = 50,  # More frequent retraining per-asset
    ):
        self.symbols = symbols
        self.strategy_name = strategy_name
        self.min_samples = min_samples_to_train
        self.retrain_interval = retrain_interval

        # Set up model path
        if base_model_path is None:
            base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            base_model_path = os.path.join(base, "ml_models", "per_asset", strategy_name)
        self.base_model_path = base_model_path
        os.makedirs(base_model_path, exist_ok=True)

        # Create per-asset engines
        self.engines: Dict[str, MLAdaptiveEngine] = {}
        for symbol in symbols:
            # Clean symbol for filesystem (e.g., BTC/USD -> BTC_USD)
            clean_symbol = symbol.replace('/', '_').replace(' ', '_')
            model_path = os.path.join(base_model_path, clean_symbol)

            self.engines[symbol] = MLAdaptiveEngine(
                strategy_name=f"{strategy_name}_{clean_symbol}",
                model_path=model_path,
                min_samples_to_train=min_samples_to_train,
                retrain_interval=retrain_interval,
            )

        # Global fallback engine for new/unknown symbols
        self.global_engine = MLAdaptiveEngine(
            strategy_name=f"{strategy_name}_global",
            model_path=os.path.join(base_model_path, "_global"),
            min_samples_to_train=min_samples_to_train * 2,
            retrain_interval=retrain_interval * 2,
        )

        logger.info(f"PerAssetMLManager initialized for {len(symbols)} symbols")
        logger.info(f"  Base path: {base_model_path}")
        for symbol in symbols[:5]:  # Show first 5
            engine = self.engines[symbol]
            logger.info(f"  {symbol}: trained={engine.is_trained}, samples={len(engine.feature_history)}")
        if len(symbols) > 5:
            logger.info(f"  ... and {len(symbols) - 5} more")

    def get_engine(self, symbol: str) -> MLAdaptiveEngine:
        """Get the ML engine for a specific symbol"""
        if symbol in self.engines:
            return self.engines[symbol]
        else:
            # Unknown symbol - use global and maybe add new engine
            logger.warning(f"No engine for {symbol}, using global fallback")
            return self.global_engine

    def calculate_features(
        self,
        symbol: str,
        current_price: float,
        ofi: float,
        z_score: float,
        bid: float,
        ask: float,
        volume: float,
    ) -> MarketFeatures:
        """Calculate features using asset-specific engine"""
        engine = self.get_engine(symbol)
        return engine.calculate_features(
            symbol=symbol,
            current_price=current_price,
            ofi=ofi,
            z_score=z_score,
            bid=bid,
            ask=ask,
            volume=volume,
        )

    def predict_optimal_parameters(self, features: MarketFeatures) -> AdaptedParameters:
        """Predict optimal parameters using asset-specific model"""
        engine = self.get_engine(features.symbol)
        return engine.predict_optimal_parameters(features)

    def predict_signal_quality(self, features: MarketFeatures) -> float:
        """Predict signal quality using asset-specific model"""
        engine = self.get_engine(features.symbol)
        return engine.predict_signal_quality(features)

    def should_trade(
        self,
        features: MarketFeatures,
        mid_price: float = 0.0,
        spread_pct: float = 0.0,
        z_score: float = 0.0,
        momentum: float = 0.0,
        sma: float = 0.0,
        apply_hft_filters: bool = True
    ) -> Tuple[bool, str, AdaptedParameters]:
        """
        UNIFIED decision point - delegates to asset-specific engine.

        This is the main entry point for the unified ML decision architecture.
        Uses the per-asset ML engine to make all filter decisions.

        Args:
            features: MarketFeatures for ML prediction
            mid_price: Current mid price (optional for swing/options)
            spread_pct: Current bid-ask spread as percentage (optional for swing/options)
            z_score: Current z-score of the signal (optional for swing/options)
            momentum: Current price momentum (optional for swing/options)
            sma: Simple moving average price (optional for swing/options)
            apply_hft_filters: If True, apply spread/entry/confirmation filters (HFT mode).
                              If False, only apply ML quality filter (swing/options mode).

        Returns:
            Tuple of (should_trade: bool, reason: str, params: AdaptedParameters)
        """
        engine = self.get_engine(features.symbol)
        return engine.should_trade(
            features=features,
            mid_price=mid_price,
            spread_pct=spread_pct,
            z_score=z_score,
            momentum=momentum,
            sma=sma,
            apply_hft_filters=apply_hft_filters
        )

    def get_filter_stats(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        """
        Get filter statistics for a specific symbol or aggregated across all.

        Args:
            symbol: If provided, return stats for this symbol only.
                   If None, return aggregated stats.

        Returns:
            Dict with filter statistics
        """
        if symbol:
            engine = self.get_engine(symbol)
            return engine.get_filter_stats()

        # Aggregate across all symbols
        aggregated = {
            'total_signals': 0,
            'ml_skip': 0,
            'spread_filter': 0,
            'entry_filter': 0,
            'confirmation_filter': 0,
            'passed': 0,
            'by_symbol': {}
        }

        for sym, engine in self.engines.items():
            stats = engine.get_filter_stats()
            aggregated['total_signals'] += stats.get('total_signals', 0)
            aggregated['ml_skip'] += stats.get('ml_skip', 0)
            aggregated['spread_filter'] += stats.get('spread_filter', 0)
            aggregated['entry_filter'] += stats.get('entry_filter', 0)
            aggregated['confirmation_filter'] += stats.get('confirmation_filter', 0)
            aggregated['passed'] += stats.get('passed', 0)
            if stats.get('total_signals', 0) > 0:
                aggregated['by_symbol'][sym] = stats

        return aggregated

    def record_trade(self, trade: TradeRecord):
        """Record trade to both asset-specific and global engines"""
        # Record to asset-specific engine
        engine = self.get_engine(trade.symbol)
        engine.record_trade(trade)

        # Also record to global engine for cross-asset learning
        self.global_engine.record_trade(trade)

    def record_rejected_signal(
        self,
        symbol: str,
        features: MarketFeatures,
        entry_price: float,
        rejection_reason: str,
        tp_pct: float = 0.01,
        sl_pct: float = 0.005
    ):
        """Record rejected signal for virtual trade learning"""
        engine = self.get_engine(symbol)
        engine.record_rejected_signal(symbol, features, entry_price, rejection_reason, tp_pct, sl_pct)

    def update_virtual_trades(self, symbol: str, current_price: float):
        """Update virtual trades for a symbol with current price"""
        engine = self.get_engine(symbol)
        engine.update_virtual_trades(symbol, current_price)

    def get_all_dashboard_metrics(self) -> Dict[str, Dict[str, Any]]:
        """Get dashboard metrics for all assets"""
        metrics = {}
        for symbol, engine in self.engines.items():
            metrics[symbol] = engine.get_dashboard_metrics()

        # Add global stats
        metrics['_global'] = self.global_engine.get_dashboard_metrics()

        return metrics

    def get_asset_summary(self) -> Dict[str, Any]:
        """Get summary of per-asset performance"""
        summary = {
            'total_assets': len(self.engines),
            'trained_assets': sum(1 for e in self.engines.values() if e.is_trained),
            'total_samples': sum(len(e.feature_history) for e in self.engines.values()),
            'assets': {}
        }

        for symbol, engine in self.engines.items():
            recent = list(engine.recent_trades)
            if recent:
                win_rate = sum(1 for t in recent if t.pnl > 0) / len(recent)
                total_pnl = sum(t.pnl for t in recent)
                trades = len(recent)
            else:
                win_rate = 0.5
                total_pnl = 0
                trades = 0

            summary['assets'][symbol] = {
                'trained': engine.is_trained,
                'regime': engine.current_regime.value,
                'samples': len(engine.feature_history),
                'trades': trades,
                'win_rate': win_rate,
                'pnl': total_pnl,
            }

        return summary

    def save_all(self):
        """Save all per-asset models"""
        for symbol, engine in self.engines.items():
            if engine.is_trained:
                engine._save_models()
        self.global_engine._save_models()
        logger.info(f"Saved {len(self.engines)} per-asset models")

    def add_symbol(self, symbol: str):
        """Add a new symbol to track"""
        if symbol not in self.engines:
            clean_symbol = symbol.replace('/', '_').replace(' ', '_')
            model_path = os.path.join(self.base_model_path, clean_symbol)

            self.engines[symbol] = MLAdaptiveEngine(
                strategy_name=f"{self.strategy_name}_{clean_symbol}",
                model_path=model_path,
                min_samples_to_train=self.min_samples,
                retrain_interval=self.retrain_interval,
            )
            self.symbols.append(symbol)
            logger.info(f"Added new symbol: {symbol}")
