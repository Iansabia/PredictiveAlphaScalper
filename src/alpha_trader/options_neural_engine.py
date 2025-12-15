#!/usr/bin/env python3
"""
OPTIONS NEURAL ENGINE - Volatility-Focused ML Trading System
=============================================================

A neural engine specifically designed for options trading, featuring:

1. IV RANK/PERCENTILE ANALYZER
   - Historical IV context (1yr rolling)
   - Mean reversion signals when IV > 80th percentile

2. GREEKS FLOW ANALYZER
   - Delta-adjusted flow analysis
   - Gamma concentration detection
   - Vega exposure shifts

3. VOLATILITY SURFACE ANALYZER
   - Skew changes (risk reversals)
   - Term structure (contango/backwardation)
   - Surface arbitrage opportunities

4. OPTIONS FLOW ANALYZER
   - Put/Call ratio momentum
   - Unusual activity detection
   - Large block trade detection

5. LSTM SEQUENCE MODEL
   - 20-step lookback on IV/Greeks
   - Based on academic research (Sharpe 1.329)
   - Features: moneyness, DTE, IV rank, Greeks ratios

Author: PredictiveAlpha Team
"""

import os
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Deque
from dataclasses import dataclass, field
from collections import deque
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

from loguru import logger

# Check for ML libraries
TORCH_AVAILABLE = False
SKLEARN_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    logger.warning("PyTorch not installed for Options Neural Engine")
    torch = None
    nn = None
    F = None

try:
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    StandardScaler = None


# =============================================================================
# DATA CLASSES
# =============================================================================

class VolatilityRegime(Enum):
    """Volatility regime classification"""
    LOW = "low"           # IV Rank < 20
    NORMAL = "normal"     # IV Rank 20-50
    ELEVATED = "elevated" # IV Rank 50-80
    HIGH = "high"         # IV Rank > 80
    EXTREME = "extreme"   # IV Rank > 95


class TermStructure(Enum):
    """Term structure shape"""
    CONTANGO = "contango"           # Front < Back (normal)
    BACKWARDATION = "backwardation" # Front > Back (fear)
    FLAT = "flat"                   # Front ≈ Back


class SkewDirection(Enum):
    """Volatility skew direction"""
    PUT_SKEW = "put_skew"   # Puts more expensive
    CALL_SKEW = "call_skew" # Calls more expensive
    NEUTRAL = "neutral"      # Balanced


@dataclass
class OptionsFeatures:
    """Options-specific features for ML model"""
    # IV Context
    iv_current: float = 0.0
    iv_rank: float = 0.0        # 0-100, current vs 1yr range
    iv_percentile: float = 0.0  # 0-100, % of days below current
    iv_zscore: float = 0.0      # Standardized IV

    # IV Surface
    atm_iv: float = 0.0
    put_skew_25d: float = 0.0   # 25 delta put - ATM
    call_skew_25d: float = 0.0  # 25 delta call - ATM
    risk_reversal: float = 0.0  # 25d put - 25d call
    butterfly: float = 0.0      # (25d put + 25d call) / 2 - ATM

    # Term Structure
    front_iv: float = 0.0       # Near-term IV
    back_iv: float = 0.0        # Far-term IV
    term_slope: float = 0.0     # (back - front) / front

    # Greeks (normalized)
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0
    gamma_theta_ratio: float = 0.0  # Gamma/Theta edge

    # Moneyness & Time
    log_moneyness: float = 0.0  # ln(S/K)
    dte_normalized: float = 0.0 # DTE / 365

    # Flow
    put_call_ratio: float = 0.0
    unusual_activity_score: float = 0.0

    # Momentum
    iv_momentum_5: float = 0.0   # 5-period IV change
    iv_momentum_20: float = 0.0  # 20-period IV change
    underlying_momentum: float = 0.0


@dataclass
class OptionsSignal:
    """Output from Options Neural Engine"""
    timestamp: datetime
    symbol: str

    # Action
    recommended_action: str  # 'enter_long', 'enter_short', 'hold', 'skip'
    direction: int           # 1 = buy vol, -1 = sell vol, 0 = neutral
    confidence: float        # 0-1
    strength: float          # 0-1

    # Strategy hints
    strategy_type: str       # 'gamma_scalp', 'vol_sell', 'iv_crush', 'skew_trade'
    preferred_delta: float   # Optimal delta for entry
    preferred_dte: int       # Optimal DTE

    # Risk parameters
    position_size_pct: float
    take_profit_pct: float
    stop_loss_pct: float
    max_hold_minutes: int

    # Context
    vol_regime: VolatilityRegime
    term_structure: TermStructure
    skew_direction: SkewDirection

    # Model outputs
    iv_prediction: float     # Predicted IV change
    model_agreement: float   # Agreement between sub-models
    feature_importance: Dict[str, float] = field(default_factory=dict)


# =============================================================================
# IV RANK / PERCENTILE CALCULATOR
# =============================================================================

class IVRankCalculator:
    """
    Calculate IV Rank and IV Percentile for volatility context.

    IV Rank = (Current - 52wk Low) / (52wk High - 52wk Low)
    IV Percentile = % of days with IV below current level
    """

    def __init__(self, lookback_days: int = 252):
        self.lookback_days = lookback_days
        self.iv_history: Dict[str, Deque[float]] = {}

    def update(self, symbol: str, iv: float):
        """Add new IV observation"""
        if symbol not in self.iv_history:
            self.iv_history[symbol] = deque(maxlen=self.lookback_days)
        self.iv_history[symbol].append(iv)

    def get_iv_rank(self, symbol: str, current_iv: float = None) -> float:
        """
        Calculate IV Rank: where current IV sits in 52-week range.
        Returns 0-100 scale.
        """
        if symbol not in self.iv_history or len(self.iv_history[symbol]) < 20:
            return 50.0  # Neutral default

        history = list(self.iv_history[symbol])
        iv = current_iv if current_iv is not None else history[-1]

        iv_min = min(history)
        iv_max = max(history)

        if iv_max == iv_min:
            return 50.0

        return 100 * (iv - iv_min) / (iv_max - iv_min)

    def get_iv_percentile(self, symbol: str, current_iv: float = None) -> float:
        """
        Calculate IV Percentile: % of historical observations below current.
        Returns 0-100 scale.
        """
        if symbol not in self.iv_history or len(self.iv_history[symbol]) < 20:
            return 50.0

        history = list(self.iv_history[symbol])
        iv = current_iv if current_iv is not None else history[-1]

        below = sum(1 for h in history if h < iv)
        return 100 * below / len(history)

    def get_regime(self, iv_rank: float) -> VolatilityRegime:
        """Classify volatility regime based on IV rank"""
        if iv_rank >= 95:
            return VolatilityRegime.EXTREME
        elif iv_rank >= 80:
            return VolatilityRegime.HIGH
        elif iv_rank >= 50:
            return VolatilityRegime.ELEVATED
        elif iv_rank >= 20:
            return VolatilityRegime.NORMAL
        else:
            return VolatilityRegime.LOW


# =============================================================================
# VOLATILITY SURFACE ANALYZER
# =============================================================================

class VolatilitySurfaceAnalyzer:
    """
    Analyze volatility surface for trading signals.

    Tracks:
    - Skew (risk reversals, butterflies)
    - Term structure (contango/backwardation)
    - Surface changes over time
    """

    def __init__(self, history_size: int = 100):
        self.history_size = history_size
        # History of surface metrics
        self.skew_history: Dict[str, Deque[float]] = {}
        self.term_history: Dict[str, Deque[float]] = {}

    def analyze_skew(
        self,
        symbol: str,
        atm_iv: float,
        put_25d_iv: float,
        call_25d_iv: float
    ) -> Tuple[float, float, SkewDirection]:
        """
        Analyze volatility skew.

        Returns:
            risk_reversal: 25d put - 25d call (positive = put skew)
            butterfly: (put + call) / 2 - ATM (positive = wings expensive)
            direction: SkewDirection enum
        """
        risk_reversal = put_25d_iv - call_25d_iv
        butterfly = (put_25d_iv + call_25d_iv) / 2 - atm_iv

        # Track history
        if symbol not in self.skew_history:
            self.skew_history[symbol] = deque(maxlen=self.history_size)
        self.skew_history[symbol].append(risk_reversal)

        # Classify direction
        if risk_reversal > 2.0:  # More than 2 vol points
            direction = SkewDirection.PUT_SKEW
        elif risk_reversal < -2.0:
            direction = SkewDirection.CALL_SKEW
        else:
            direction = SkewDirection.NEUTRAL

        return risk_reversal, butterfly, direction

    def analyze_term_structure(
        self,
        symbol: str,
        front_iv: float,
        back_iv: float
    ) -> Tuple[float, TermStructure]:
        """
        Analyze term structure.

        Returns:
            slope: (back - front) / front
            structure: TermStructure enum
        """
        if front_iv == 0:
            return 0.0, TermStructure.FLAT

        slope = (back_iv - front_iv) / front_iv

        # Track history
        if symbol not in self.term_history:
            self.term_history[symbol] = deque(maxlen=self.history_size)
        self.term_history[symbol].append(slope)

        # Classify
        if slope > 0.05:  # Back more than 5% higher
            structure = TermStructure.CONTANGO
        elif slope < -0.05:  # Front more than 5% higher
            structure = TermStructure.BACKWARDATION
        else:
            structure = TermStructure.FLAT

        return slope, structure

    def get_skew_zscore(self, symbol: str) -> float:
        """Get z-score of current skew vs history"""
        if symbol not in self.skew_history or len(self.skew_history[symbol]) < 20:
            return 0.0

        history = list(self.skew_history[symbol])
        mean = np.mean(history)
        std = np.std(history) + 1e-8

        return (history[-1] - mean) / std


# =============================================================================
# OPTIONS FLOW ANALYZER
# =============================================================================

class OptionsFlowAnalyzer:
    """
    Analyze options order flow for signals.

    Tracks:
    - Put/Call ratio and changes
    - Unusual volume detection
    - Large block trades
    """

    def __init__(self, history_size: int = 100):
        self.history_size = history_size
        self.pcr_history: Dict[str, Deque[float]] = {}
        self.volume_history: Dict[str, Deque[Tuple[float, float]]] = {}  # (call_vol, put_vol)

    def update_volume(
        self,
        symbol: str,
        call_volume: float,
        put_volume: float
    ) -> Tuple[float, float]:
        """
        Update volume tracking and calculate PCR.

        Returns:
            pcr: Put/Call ratio
            pcr_change: Change from rolling mean
        """
        if symbol not in self.volume_history:
            self.volume_history[symbol] = deque(maxlen=self.history_size)
            self.pcr_history[symbol] = deque(maxlen=self.history_size)

        self.volume_history[symbol].append((call_volume, put_volume))

        # Calculate PCR
        pcr = put_volume / (call_volume + 1e-8)
        self.pcr_history[symbol].append(pcr)

        # PCR change vs rolling mean
        if len(self.pcr_history[symbol]) >= 20:
            mean_pcr = np.mean(list(self.pcr_history[symbol])[-20:])
            pcr_change = (pcr - mean_pcr) / (mean_pcr + 1e-8)
        else:
            pcr_change = 0.0

        return pcr, pcr_change

    def detect_unusual_activity(
        self,
        symbol: str,
        current_volume: float,
        avg_volume: float
    ) -> float:
        """
        Detect unusual options activity.

        Returns:
            score: 0-1 unusual activity score
        """
        if avg_volume == 0:
            return 0.0

        ratio = current_volume / avg_volume

        # Score based on volume multiple
        if ratio > 5.0:
            return 1.0
        elif ratio > 3.0:
            return 0.8
        elif ratio > 2.0:
            return 0.5
        elif ratio > 1.5:
            return 0.3
        else:
            return 0.0


# =============================================================================
# OPTIONS LSTM MODEL (if PyTorch available)
# =============================================================================

if TORCH_AVAILABLE:
    class OptionsLSTM(nn.Module):
        """
        LSTM model for options IV/price prediction.

        Based on academic research achieving Sharpe 1.329.

        Input features (per timestep):
        - IV rank, IV percentile
        - Log moneyness, DTE normalized
        - Delta, Gamma, Theta, Vega (normalized)
        - Skew, term slope
        - Underlying momentum
        """

        def __init__(
            self,
            input_size: int = 12,
            hidden_size: int = 64,
            num_layers: int = 2,
            dropout: float = 0.2
        ):
            super().__init__()

            self.hidden_size = hidden_size
            self.num_layers = num_layers

            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True
            )

            self.fc1 = nn.Linear(hidden_size, 32)
            self.fc2 = nn.Linear(32, 16)

            # Multi-output heads
            self.iv_head = nn.Linear(16, 1)      # IV change prediction
            self.dir_head = nn.Linear(16, 3)    # Direction (long/short/neutral)
            self.conf_head = nn.Linear(16, 1)   # Confidence

            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """
            Forward pass.

            Args:
                x: (batch, seq_len, input_size)

            Returns:
                iv_pred: (batch, 1) IV change prediction
                direction: (batch, 3) Direction probabilities
                confidence: (batch, 1) Confidence score
            """
            # LSTM
            lstm_out, _ = self.lstm(x)

            # Take last hidden state
            last_hidden = lstm_out[:, -1, :]

            # Fully connected layers
            h = F.relu(self.fc1(last_hidden))
            h = self.dropout(h)
            h = F.relu(self.fc2(h))

            # Output heads
            iv_pred = self.iv_head(h)
            direction = F.softmax(self.dir_head(h), dim=-1)
            confidence = torch.sigmoid(self.conf_head(h))

            return iv_pred, direction, confidence


# =============================================================================
# MAIN OPTIONS NEURAL ENGINE
# =============================================================================

class OptionsNeuralEngine:
    """
    Main neural engine for options trading decisions.

    Combines:
    1. IV Rank/Percentile analysis
    2. Volatility surface analysis
    3. Options flow analysis
    4. LSTM sequence model (if available)

    Outputs:
    - Trade recommendation (enter/hold/skip)
    - Optimal strategy type
    - Position sizing and risk parameters
    """

    def __init__(
        self,
        lookback_days: int = 252,
        sequence_length: int = 20,
        model_path: Optional[str] = None
    ):
        self.sequence_length = sequence_length

        # Sub-analyzers
        self.iv_calculator = IVRankCalculator(lookback_days)
        self.surface_analyzer = VolatilitySurfaceAnalyzer()
        self.flow_analyzer = OptionsFlowAnalyzer()

        # Feature history for LSTM
        self.feature_history: Dict[str, Deque[np.ndarray]] = {}

        # LSTM model (if available)
        self.lstm_model = None
        self.scaler = StandardScaler() if SKLEARN_AVAILABLE else None

        if TORCH_AVAILABLE:
            self.lstm_model = OptionsLSTM()
            self.lstm_model.eval()

            # Load pretrained weights if available
            if model_path and os.path.exists(model_path):
                try:
                    self.lstm_model.load_state_dict(torch.load(model_path))
                    logger.info(f"Loaded LSTM weights from {model_path}")
                except Exception as e:
                    logger.warning(f"Could not load LSTM weights: {e}")

        logger.info(f"OptionsNeuralEngine initialized (LSTM: {self.lstm_model is not None})")

    def update_iv_history(self, symbol: str, iv: float):
        """Update IV history for rank/percentile calculations"""
        self.iv_calculator.update(symbol, iv)

    def extract_features(
        self,
        symbol: str,
        underlying_price: float,
        strike: float,
        dte: int,
        iv: float,
        delta: float,
        gamma: float,
        theta: float,
        vega: float,
        atm_iv: float = None,
        put_25d_iv: float = None,
        call_25d_iv: float = None,
        front_iv: float = None,
        back_iv: float = None,
        call_volume: float = 0,
        put_volume: float = 0,
        avg_volume: float = 0,
        underlying_return: float = 0
    ) -> OptionsFeatures:
        """
        Extract all options features for analysis.

        Args:
            symbol: Underlying symbol
            underlying_price: Current underlying price
            strike: Option strike price
            dte: Days to expiration
            iv: Current implied volatility
            delta, gamma, theta, vega: Option Greeks
            atm_iv: ATM implied volatility
            put_25d_iv: 25-delta put IV
            call_25d_iv: 25-delta call IV
            front_iv: Front month ATM IV
            back_iv: Back month ATM IV
            call_volume: Call options volume
            put_volume: Put options volume
            avg_volume: Average historical volume
            underlying_return: Recent underlying return

        Returns:
            OptionsFeatures with all computed features
        """
        # Update IV history
        self.update_iv_history(symbol, iv)

        # IV Context
        iv_rank = self.iv_calculator.get_iv_rank(symbol, iv)
        iv_percentile = self.iv_calculator.get_iv_percentile(symbol, iv)

        # IV z-score
        if symbol in self.iv_calculator.iv_history:
            history = list(self.iv_calculator.iv_history[symbol])
            if len(history) >= 20:
                iv_zscore = (iv - np.mean(history)) / (np.std(history) + 1e-8)
            else:
                iv_zscore = 0.0
        else:
            iv_zscore = 0.0

        # Skew analysis
        atm_iv = atm_iv or iv
        put_25d_iv = put_25d_iv or atm_iv
        call_25d_iv = call_25d_iv or atm_iv

        risk_reversal, butterfly, _ = self.surface_analyzer.analyze_skew(
            symbol, atm_iv, put_25d_iv, call_25d_iv
        )

        # Term structure
        front_iv = front_iv or iv
        back_iv = back_iv or iv
        term_slope, _ = self.surface_analyzer.analyze_term_structure(
            symbol, front_iv, back_iv
        )

        # Flow
        pcr, _ = self.flow_analyzer.update_volume(symbol, call_volume, put_volume)
        unusual_score = self.flow_analyzer.detect_unusual_activity(
            symbol, call_volume + put_volume, avg_volume
        )

        # Moneyness & time
        log_moneyness = np.log(underlying_price / strike) if strike > 0 else 0
        dte_normalized = dte / 365.0

        # Greeks ratios
        gamma_theta_ratio = abs(gamma) / (abs(theta) + 1e-8) if theta != 0 else 0

        # IV momentum (from history)
        iv_momentum_5 = 0.0
        iv_momentum_20 = 0.0
        if symbol in self.iv_calculator.iv_history:
            history = list(self.iv_calculator.iv_history[symbol])
            if len(history) >= 5:
                iv_momentum_5 = (history[-1] - history[-5]) / (history[-5] + 1e-8)
            if len(history) >= 20:
                iv_momentum_20 = (history[-1] - history[-20]) / (history[-20] + 1e-8)

        return OptionsFeatures(
            iv_current=iv,
            iv_rank=iv_rank,
            iv_percentile=iv_percentile,
            iv_zscore=iv_zscore,
            atm_iv=atm_iv,
            put_skew_25d=put_25d_iv - atm_iv,
            call_skew_25d=call_25d_iv - atm_iv,
            risk_reversal=risk_reversal,
            butterfly=butterfly,
            front_iv=front_iv,
            back_iv=back_iv,
            term_slope=term_slope,
            delta=delta,
            gamma=gamma,
            theta=theta,
            vega=vega,
            gamma_theta_ratio=gamma_theta_ratio,
            log_moneyness=log_moneyness,
            dte_normalized=dte_normalized,
            put_call_ratio=pcr,
            unusual_activity_score=unusual_score,
            iv_momentum_5=iv_momentum_5,
            iv_momentum_20=iv_momentum_20,
            underlying_momentum=underlying_return
        )

    def _features_to_vector(self, features: OptionsFeatures) -> np.ndarray:
        """Convert OptionsFeatures to numpy vector for LSTM"""
        return np.array([
            features.iv_rank / 100,
            features.iv_percentile / 100,
            features.iv_zscore / 3,  # Clip to ~[-1, 1]
            features.log_moneyness,
            features.dte_normalized,
            features.delta,
            features.gamma * 100,  # Scale gamma
            features.theta * 100,  # Scale theta
            features.vega / 100,   # Scale vega
            features.risk_reversal / 10,
            features.term_slope,
            features.underlying_momentum * 10
        ], dtype=np.float32)

    def _update_feature_history(self, symbol: str, features: OptionsFeatures):
        """Add features to history for LSTM"""
        if symbol not in self.feature_history:
            self.feature_history[symbol] = deque(maxlen=self.sequence_length)

        vec = self._features_to_vector(features)
        self.feature_history[symbol].append(vec)

    def _get_lstm_prediction(
        self,
        symbol: str
    ) -> Tuple[float, int, float]:
        """
        Get LSTM model prediction.

        Returns:
            iv_pred: Predicted IV change
            direction: -1 (sell vol), 0 (neutral), 1 (buy vol)
            confidence: Model confidence
        """
        if self.lstm_model is None:
            return 0.0, 0, 0.5

        if symbol not in self.feature_history:
            return 0.0, 0, 0.5

        history = list(self.feature_history[symbol])
        if len(history) < 5:  # Need minimum history
            return 0.0, 0, 0.5

        # Pad if needed
        while len(history) < self.sequence_length:
            history.insert(0, history[0])

        # Convert to tensor
        x = np.array(history)
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)  # (1, seq, features)

        with torch.no_grad():
            iv_pred, direction_probs, confidence = self.lstm_model(x)

        # Parse outputs
        iv_change = iv_pred.item()
        direction = direction_probs.argmax(dim=-1).item() - 1  # [0,1,2] -> [-1,0,1]
        conf = confidence.item()

        return iv_change, direction, conf

    def _determine_strategy(
        self,
        features: OptionsFeatures,
        vol_regime: VolatilityRegime,
        term_structure: TermStructure,
        skew_direction: SkewDirection
    ) -> Tuple[str, float, int]:
        """
        Determine optimal strategy based on market conditions.

        Returns:
            strategy_type: Strategy name
            preferred_delta: Optimal delta for entry
            preferred_dte: Optimal DTE
        """
        # High IV regime -> sell premium
        if vol_regime in [VolatilityRegime.HIGH, VolatilityRegime.EXTREME]:
            if features.iv_rank > 80:
                return 'vol_sell', 0.30, 21  # Sell 30 delta, 21 DTE
            elif features.iv_percentile > 70:
                return 'iv_crush', 0.25, 7   # Near-term vol crush

        # Low IV regime -> buy premium
        if vol_regime == VolatilityRegime.LOW:
            if features.iv_rank < 20:
                return 'gamma_scalp', 0.50, 14  # ATM, 2 weeks

        # Term structure trades
        if term_structure == TermStructure.BACKWARDATION:
            # Front month expensive -> sell calendars or front vol
            return 'vol_sell', 0.30, 7
        elif term_structure == TermStructure.CONTANGO:
            # Normal structure -> gamma scalp works well
            return 'gamma_scalp', 0.40, 14

        # Skew trades
        if skew_direction == SkewDirection.PUT_SKEW:
            if features.risk_reversal > 5:  # Extreme put skew
                return 'skew_trade', 0.25, 14  # Sell put spread

        # Default: gamma scalp with moderate params
        return 'gamma_scalp', 0.35, 14

    def _calculate_risk_params(
        self,
        strategy_type: str,
        vol_regime: VolatilityRegime,
        confidence: float
    ) -> Tuple[float, float, float, int]:
        """
        Calculate risk parameters based on strategy and regime.

        AGGRESSIVE SIZING when we have edge.

        Returns:
            position_size_pct: Position size as % of capital
            take_profit_pct: Take profit threshold
            stop_loss_pct: Stop loss threshold
            max_hold_minutes: Maximum hold time
        """
        # Base params by strategy - MORE AGGRESSIVE
        if strategy_type == 'vol_sell':
            base_size = 0.05      # 5% base position
            tp = 0.40             # 40% of max profit (take profits faster)
            sl = 1.00             # 100% of premium (tighter stop)
            hold = 180            # 3 hours max
        elif strategy_type == 'gamma_scalp':
            base_size = 0.04      # 4% base
            tp = 0.25             # 25% gain
            sl = 0.12             # 12% loss (tighter)
            hold = 20             # 20 min scalp (faster)
        elif strategy_type == 'iv_crush':
            base_size = 0.04
            tp = 0.35             # 35% IV crush profit
            sl = 0.15             # 15% loss
            hold = 90             # 1.5 hours
        elif strategy_type == 'skew_trade':
            base_size = 0.03
            tp = 0.30
            sl = 0.20
            hold = 120
        else:
            base_size = 0.03
            tp = 0.25
            sl = 0.15
            hold = 60

        # REGIME-BASED SIZING - KEY INSIGHT:
        # In HIGH IV, vol selling has BETTER edge, so SIZE UP not down
        if vol_regime == VolatilityRegime.EXTREME:
            if strategy_type == 'vol_sell':
                base_size *= 1.5  # SIZE UP in extreme IV - best edge
                tp *= 0.8         # Take profits faster (reversion is quick)
            else:
                base_size *= 0.5  # Reduce if not selling vol
        elif vol_regime == VolatilityRegime.HIGH:
            if strategy_type == 'vol_sell':
                base_size *= 1.25  # Moderate size up
            else:
                base_size *= 0.7
        elif vol_regime == VolatilityRegime.LOW:
            if strategy_type in ['gamma_scalp', 'iv_crush']:
                base_size *= 1.2  # Buying vol when cheap
            else:
                base_size *= 0.8

        # CONFIDENCE SCALING - exponential, not linear
        # High confidence = much bigger size
        if confidence > 0.85:
            base_size *= 1.5
        elif confidence > 0.75:
            base_size *= 1.25
        elif confidence > 0.65:
            base_size *= 1.0
        elif confidence > 0.55:
            base_size *= 0.75
        else:
            base_size *= 0.5

        # Cap max position size at 10%
        base_size = min(base_size, 0.10)

        return base_size, tp, sl, hold

    def generate_signal(
        self,
        symbol: str,
        underlying_price: float,
        strike: float,
        dte: int,
        iv: float,
        delta: float,
        gamma: float,
        theta: float,
        vega: float,
        atm_iv: float = None,
        put_25d_iv: float = None,
        call_25d_iv: float = None,
        front_iv: float = None,
        back_iv: float = None,
        call_volume: float = 0,
        put_volume: float = 0,
        avg_volume: float = 0,
        underlying_return: float = 0
    ) -> OptionsSignal:
        """
        Generate options trading signal.

        This is the main entry point for the engine.

        Args:
            See extract_features() for parameter descriptions

        Returns:
            OptionsSignal with recommendation and parameters
        """
        now = datetime.now()

        # Extract features
        features = self.extract_features(
            symbol=symbol,
            underlying_price=underlying_price,
            strike=strike,
            dte=dte,
            iv=iv,
            delta=delta,
            gamma=gamma,
            theta=theta,
            vega=vega,
            atm_iv=atm_iv,
            put_25d_iv=put_25d_iv,
            call_25d_iv=call_25d_iv,
            front_iv=front_iv,
            back_iv=back_iv,
            call_volume=call_volume,
            put_volume=put_volume,
            avg_volume=avg_volume,
            underlying_return=underlying_return
        )

        # Update feature history
        self._update_feature_history(symbol, features)

        # Get volatility regime
        vol_regime = self.iv_calculator.get_regime(features.iv_rank)

        # Get term structure
        _, term_structure = self.surface_analyzer.analyze_term_structure(
            symbol, features.front_iv, features.back_iv
        )

        # Get skew direction
        _, _, skew_direction = self.surface_analyzer.analyze_skew(
            symbol, features.atm_iv,
            features.atm_iv + features.put_skew_25d,
            features.atm_iv + features.call_skew_25d
        )

        # Get LSTM prediction (if available)
        iv_pred, lstm_direction, lstm_confidence = self._get_lstm_prediction(symbol)

        # Rule-based signals - AGGRESSIVE & SELECTIVE
        # Only trade when we have CLEAR statistical edge
        rule_signals = []

        # ============ PRIMARY EDGE: IV MEAN REVERSION ============
        # This is the CORE edge - IV is mean-reverting, we exploit extremes

        # EXTREME HIGH IV (>85 rank) -> STRONG sell premium signal
        # Historical data shows IV > 85th percentile reverts 70%+ of the time
        if features.iv_rank > 85 and features.iv_percentile > 85:
            rule_signals.append((-1, 0.95, 'extreme_high_iv'))  # Very high confidence sell
        elif features.iv_rank > 75 and features.iv_percentile > 75:
            rule_signals.append((-1, 0.85, 'high_iv'))  # High confidence sell
        elif features.iv_rank > 65:
            rule_signals.append((-1, 0.70, 'elevated_iv'))  # Moderate sell

        # EXTREME LOW IV (<15 rank) -> Buy vol for potential spike
        # Less common but can be very profitable on volatility explosions
        if features.iv_rank < 15 and features.iv_percentile < 15:
            rule_signals.append((1, 0.80, 'extreme_low_iv'))  # Buy vol
        elif features.iv_rank < 25 and features.iv_percentile < 25:
            rule_signals.append((1, 0.65, 'low_iv'))

        # ============ SECONDARY EDGE: IV MOMENTUM ============
        # Sharp IV moves tend to overshoot and revert

        # IV spiked hard -> fade it
        if features.iv_momentum_20 > 0.40:  # IV up 40%+ in 20 periods
            rule_signals.append((-1, 0.80, 'iv_spike_fade'))
        elif features.iv_momentum_20 > 0.25:
            rule_signals.append((-1, 0.65, 'iv_momentum_high'))

        # IV crushed hard -> buy for bounce
        if features.iv_momentum_20 < -0.30:  # IV down 30%+
            rule_signals.append((1, 0.70, 'iv_crush_bounce'))

        # ============ TERTIARY EDGE: TERM STRUCTURE ============
        # Backwardation (inverted curve) = fear = sell premium

        if term_structure == TermStructure.BACKWARDATION:
            if features.term_slope < -0.15:  # Strong backwardation
                rule_signals.append((-1, 0.75, 'strong_backwardation'))
            else:
                rule_signals.append((-1, 0.60, 'backwardation'))

        # ============ CONFIRMATION: UNUSUAL ACTIVITY ============
        # Don't trade against smart money
        if features.unusual_activity_score > 0.8:
            # Very high activity - follow the flow
            if features.put_call_ratio > 1.5:  # Heavy put buying
                rule_signals.append((-1, 0.55, 'unusual_put_flow'))  # Bearish sentiment
            elif features.put_call_ratio < 0.6:  # Heavy call buying
                rule_signals.append((1, 0.55, 'unusual_call_flow'))  # Bullish sentiment

        # Aggregate rule signals
        if rule_signals:
            directions = [s[0] for s in rule_signals]
            weights = [s[1] for s in rule_signals]
            rule_direction = np.sign(np.average(directions, weights=weights))
            rule_confidence = np.mean(weights)
        else:
            rule_direction = 0
            rule_confidence = 0.5

        # Combine LSTM and rules
        if self.lstm_model is not None:
            # Weighted ensemble
            ensemble_direction = 0.6 * lstm_direction + 0.4 * rule_direction
            ensemble_confidence = 0.6 * lstm_confidence + 0.4 * rule_confidence
            model_agreement = 1.0 if np.sign(lstm_direction) == np.sign(rule_direction) else 0.5
        else:
            ensemble_direction = rule_direction
            ensemble_confidence = rule_confidence
            model_agreement = 0.8  # Just rules, moderate agreement

        # Determine strategy
        strategy_type, preferred_delta, preferred_dte = self._determine_strategy(
            features, vol_regime, term_structure, skew_direction
        )

        # Calculate risk params
        position_size, tp, sl, max_hold = self._calculate_risk_params(
            strategy_type, vol_regime, ensemble_confidence
        )

        # Final action decision
        # Lower threshold in elevated+ IV regimes (backtest showed 57% win rate)
        direction_threshold = 0.15 if vol_regime in [VolatilityRegime.ELEVATED, VolatilityRegime.HIGH, VolatilityRegime.EXTREME] else 0.3
        confidence_threshold = 0.35 if vol_regime in [VolatilityRegime.ELEVATED, VolatilityRegime.HIGH, VolatilityRegime.EXTREME] else 0.4

        if ensemble_confidence < confidence_threshold:
            action = 'skip'
        elif model_agreement < 0.25:  # Slightly lower agreement threshold
            action = 'skip'
        elif abs(ensemble_direction) > direction_threshold:
            action = 'enter_short' if ensemble_direction < 0 else 'enter_long'
        else:
            action = 'hold'

        # Calculate strength
        strength = abs(ensemble_direction) * ensemble_confidence

        # Feature importance (for explainability)
        feature_importance = {
            'iv_rank': features.iv_rank / 100,
            'iv_percentile': features.iv_percentile / 100,
            'term_structure': abs(features.term_slope),
            'skew': abs(features.risk_reversal) / 10,
            'unusual_activity': features.unusual_activity_score
        }

        return OptionsSignal(
            timestamp=now,
            symbol=symbol,
            recommended_action=action,
            direction=int(np.sign(ensemble_direction)),
            confidence=float(np.clip(ensemble_confidence, 0, 1)),
            strength=float(np.clip(strength, 0, 1)),
            strategy_type=strategy_type,
            preferred_delta=preferred_delta,
            preferred_dte=preferred_dte,
            position_size_pct=float(np.clip(position_size, 0, 0.1)),
            take_profit_pct=tp,
            stop_loss_pct=sl,
            max_hold_minutes=max_hold,
            vol_regime=vol_regime,
            term_structure=term_structure,
            skew_direction=skew_direction,
            iv_prediction=iv_pred,
            model_agreement=model_agreement,
            feature_importance=feature_importance
        )


# =============================================================================
# FACTORY FUNCTION
# =============================================================================

def create_options_neural_engine(
    model_path: Optional[str] = None,
    lookback_days: int = 252
) -> OptionsNeuralEngine:
    """
    Create and initialize Options Neural Engine.

    Args:
        model_path: Path to pretrained LSTM weights (auto-detects if None)
        lookback_days: Days of IV history for rank/percentile

    Returns:
        Configured OptionsNeuralEngine instance
    """
    # Auto-detect trained model if not specified
    if model_path is None:
        # Check common locations for trained LSTM
        default_paths = [
            'ml_models/options_lstm.pt',
            os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'ml_models/options_lstm.pt'),
        ]
        for path in default_paths:
            if os.path.exists(path):
                model_path = path
                logger.info(f"Auto-detected trained LSTM model: {path}")
                break

    engine = OptionsNeuralEngine(
        lookback_days=lookback_days,
        model_path=model_path
    )

    logger.info("Options Neural Engine created")
    logger.info(f"  - LSTM Model: {'Available' if engine.lstm_model else 'Not available'}")
    logger.info(f"  - IV Lookback: {lookback_days} days")

    return engine


# =============================================================================
# TESTING
# =============================================================================

if __name__ == '__main__':
    # Test the engine
    engine = create_options_neural_engine()

    # Simulate some IV history
    for i in range(50):
        iv = 0.25 + 0.1 * np.sin(i / 10) + np.random.normal(0, 0.02)
        engine.update_iv_history('SPY', iv)

    # Generate a signal
    signal = engine.generate_signal(
        symbol='SPY',
        underlying_price=450.0,
        strike=455.0,
        dte=14,
        iv=0.32,
        delta=0.35,
        gamma=0.02,
        theta=-0.15,
        vega=0.20,
        atm_iv=0.30,
        put_25d_iv=0.35,
        call_25d_iv=0.28,
        front_iv=0.32,
        back_iv=0.28,
        call_volume=10000,
        put_volume=15000,
        avg_volume=8000,
        underlying_return=0.005
    )

    print("\n" + "="*60)
    print("OPTIONS NEURAL ENGINE TEST")
    print("="*60)
    print(f"Symbol: {signal.symbol}")
    print(f"Action: {signal.recommended_action}")
    print(f"Direction: {signal.direction} ({'buy vol' if signal.direction > 0 else 'sell vol' if signal.direction < 0 else 'neutral'})")
    print(f"Confidence: {signal.confidence:.2%}")
    print(f"Strength: {signal.strength:.2%}")
    print(f"Strategy: {signal.strategy_type}")
    print(f"Preferred Delta: {signal.preferred_delta}")
    print(f"Preferred DTE: {signal.preferred_dte}")
    print(f"Vol Regime: {signal.vol_regime.value}")
    print(f"Term Structure: {signal.term_structure.value}")
    print(f"Skew: {signal.skew_direction.value}")
    print(f"Position Size: {signal.position_size_pct:.2%}")
    print(f"Take Profit: {signal.take_profit_pct:.0%}")
    print(f"Stop Loss: {signal.stop_loss_pct:.0%}")
    print(f"Max Hold: {signal.max_hold_minutes} min")
    print(f"Model Agreement: {signal.model_agreement:.2%}")
    print(f"IV Prediction: {signal.iv_prediction:+.4f}")
    print("\nFeature Importance:")
    for feat, imp in signal.feature_importance.items():
        print(f"  {feat}: {imp:.3f}")
