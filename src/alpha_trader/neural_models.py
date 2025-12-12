#!/usr/bin/env python3
"""
NEURAL MODELS - PyTorch Implementations for Neural Alpha Engine
================================================================

Contains the actual neural network architectures:
1. NeuralOFIPredictor - VAR-NN Hybrid for OFI prediction
2. LOBTransformer - LiT Architecture for LOB pattern recognition
3. TradingPPOEnv - Gymnasium environment for PPO agent

Based on:
- arxiv.org/abs/2411.08382 (VAR-NN)
- Frontiers AI 2025 (LiT)
- OpenAI PPO

Author: PredictiveAlpha Team
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from collections import deque
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
from gymnasium import spaces

from loguru import logger


# =============================================================================
# NEURAL OFI PREDICTOR (VAR-NN Hybrid)
# =============================================================================

class NeuralOFIPredictor(nn.Module):
    """
    VAR-NN Hybrid Model for OFI Prediction

    Architecture:
    - VAR component: Captures linear autoregressive patterns
    - NN component: Captures non-linear patterns
    - Combines both for 50-100ms ahead prediction

    Based on: arxiv.org/abs/2411.08382
    """

    def __init__(
        self,
        input_dim: int = 10,
        hidden_dim: int = 64,
        var_lags: int = 5,
        num_layers: int = 2,
        dropout: float = 0.1,
        device: str = "cpu"
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.var_lags = var_lags
        self.device = device

        # VAR component (linear autoregressive)
        self.var_weights = nn.Parameter(torch.randn(var_lags, input_dim, input_dim) * 0.01)
        self.var_bias = nn.Parameter(torch.zeros(input_dim))

        # Non-linear NN component
        layers = []
        in_dim = input_dim * var_lags
        for i in range(num_layers):
            out_dim = hidden_dim if i < num_layers - 1 else input_dim
            layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU() if i < num_layers - 1 else nn.Identity(),
                nn.Dropout(dropout) if i < num_layers - 1 else nn.Identity()
            ])
            in_dim = out_dim
        self.nn_component = nn.Sequential(*layers)

        # Combination weights
        self.alpha = nn.Parameter(torch.tensor(0.5))  # Learnable blend weight

        # Confidence estimator
        self.confidence_head = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        self.to(device)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass

        Args:
            x: Input tensor of shape (batch, seq_len, input_dim)

        Returns:
            prediction: Next OFI prediction (batch, input_dim)
            direction: Predicted direction (-1, 0, 1)
            confidence: Confidence score (0-1)
        """
        batch_size, seq_len, _ = x.shape

        # VAR component: linear combination of lags
        var_out = self.var_bias.clone().unsqueeze(0).expand(batch_size, -1)
        for lag in range(min(self.var_lags, seq_len)):
            lag_input = x[:, -(lag+1), :]  # Get lag-th timestep from end
            var_out = var_out + torch.einsum('bi,ij->bj', lag_input, self.var_weights[lag])

        # NN component: non-linear transformation
        # Flatten last var_lags timesteps
        nn_input = x[:, -self.var_lags:, :].reshape(batch_size, -1)
        nn_out = self.nn_component(nn_input)

        # Combine VAR and NN components
        alpha = torch.sigmoid(self.alpha)  # Ensure in (0, 1)
        prediction = alpha * var_out + (1 - alpha) * nn_out

        # Direction prediction
        direction = torch.sign(prediction[:, 0])  # Use first dim (main OFI)

        # Confidence estimation
        confidence = self.confidence_head(prediction).squeeze(-1)

        return prediction, direction, confidence

    def predict(self, ofi_history: np.ndarray) -> Tuple[float, int, float]:
        """
        Predict next OFI value from history

        Args:
            ofi_history: Array of shape (seq_len, input_dim) or (seq_len,)

        Returns:
            prediction: Predicted OFI value
            direction: Predicted direction
            confidence: Confidence score
        """
        self.eval()
        with torch.no_grad():
            # Handle 1D input
            if len(ofi_history.shape) == 1:
                ofi_history = ofi_history.reshape(-1, 1)

            # Pad if necessary
            if ofi_history.shape[1] < self.input_dim:
                pad = np.zeros((ofi_history.shape[0], self.input_dim - ofi_history.shape[1]))
                ofi_history = np.concatenate([ofi_history, pad], axis=1)

            # Ensure minimum sequence length
            if ofi_history.shape[0] < self.var_lags:
                pad = np.zeros((self.var_lags - ofi_history.shape[0], ofi_history.shape[1]))
                ofi_history = np.concatenate([pad, ofi_history], axis=0)

            x = torch.tensor(ofi_history, dtype=torch.float32, device=self.device).unsqueeze(0)
            pred, direction, conf = self(x)

            return float(pred[0, 0]), int(direction[0]), float(conf[0])


# =============================================================================
# LOB TRANSFORMER (LiT Architecture)
# =============================================================================

class LOBTransformerBlock(nn.Module):
    """Single transformer block for LOB processing"""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention with residual
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        # Feed-forward with residual
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        return x


class LOBTransformer(nn.Module):
    """
    Limit Order Book Transformer (LiT Architecture)

    Architecture:
    - Bid/Ask embedding layers for price levels
    - Positional encoding for temporal patterns
    - Multi-head attention for cross-level relationships
    - Classification head for direction prediction

    Based on: Frontiers AI 2025
    """

    def __init__(
        self,
        n_levels: int = 10,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 256,
        seq_len: int = 100,
        dropout: float = 0.1,
        device: str = "cpu"
    ):
        super().__init__()
        self.n_levels = n_levels
        self.d_model = d_model
        self.seq_len = seq_len
        self.device = device

        # Each LOB snapshot has: bid_prices, bid_sizes, ask_prices, ask_sizes
        # = 4 * n_levels features per timestep
        input_dim = 4 * n_levels

        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)

        # Positional encoding
        self.pos_encoding = self._create_positional_encoding(seq_len, d_model)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            LOBTransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # Output heads
        self.direction_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 3)  # -1, 0, 1
        )

        self.magnitude_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.ReLU()  # Magnitude is non-negative
        )

        self.confidence_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        self.to(device)

    def _create_positional_encoding(self, max_len: int, d_model: int) -> torch.Tensor:
        """Create sinusoidal positional encoding"""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass

        Args:
            x: Input tensor of shape (batch, seq_len, 4*n_levels)

        Returns:
            direction: Direction logits (batch, 3)
            magnitude: Predicted magnitude (batch, 1)
            confidence: Confidence score (batch, 1)
        """
        batch_size, seq_len, _ = x.shape

        # Project input to d_model
        x = self.input_proj(x)

        # Add positional encoding
        pos_enc = self.pos_encoding[:, :seq_len, :].to(x.device)
        x = x + pos_enc

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)

        # Pool over sequence (use last timestep or mean)
        pooled = x[:, -1, :]  # Last timestep

        # Get outputs
        direction_logits = self.direction_head(pooled)
        magnitude = self.magnitude_head(pooled)
        confidence = self.confidence_head(pooled)

        return direction_logits, magnitude, confidence

    def predict(self, lob_history: np.ndarray) -> Tuple[int, float, float]:
        """
        Predict price direction from LOB history

        Args:
            lob_history: Array of shape (seq_len, 4*n_levels)

        Returns:
            direction: Predicted direction (-1, 0, 1)
            magnitude: Predicted magnitude
            confidence: Confidence score
        """
        self.eval()
        with torch.no_grad():
            # Ensure correct shape
            expected_dim = 4 * self.n_levels
            if len(lob_history.shape) == 1:
                lob_history = lob_history.reshape(-1, expected_dim)

            # Pad features if necessary
            if lob_history.shape[1] < expected_dim:
                pad = np.zeros((lob_history.shape[0], expected_dim - lob_history.shape[1]))
                lob_history = np.concatenate([lob_history, pad], axis=1)
            elif lob_history.shape[1] > expected_dim:
                lob_history = lob_history[:, :expected_dim]

            # Pad sequence if necessary
            if lob_history.shape[0] < self.seq_len:
                pad = np.zeros((self.seq_len - lob_history.shape[0], lob_history.shape[1]))
                lob_history = np.concatenate([pad, lob_history], axis=0)

            x = torch.tensor(lob_history, dtype=torch.float32, device=self.device).unsqueeze(0)
            dir_logits, magnitude, confidence = self(x)

            # Convert logits to direction
            direction = torch.argmax(dir_logits, dim=-1).item() - 1  # Shift from [0,1,2] to [-1,0,1]

            return direction, float(magnitude[0, 0]), float(confidence[0, 0])


# =============================================================================
# PPO TRADING ENVIRONMENT
# =============================================================================

class TradingPPOEnv(gym.Env):
    """
    Gymnasium environment for PPO-based position sizing

    State: Market features + current position
    Action: Position size adjustment
    Reward: Risk-adjusted returns
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        feature_dim: int = 20,
        max_position: float = 1.0,
        transaction_cost: float = 0.0001
    ):
        super().__init__()

        self.feature_dim = feature_dim
        self.max_position = max_position
        self.transaction_cost = transaction_cost

        # State: features + current position + current pnl
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(feature_dim + 2,),
            dtype=np.float32
        )

        # Action: position size as percentage of max
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )

        # Internal state
        self.current_position = 0.0
        self.current_pnl = 0.0
        self.features = None
        self.price_history = deque(maxlen=100)
        self.step_count = 0

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)

        self.current_position = 0.0
        self.current_pnl = 0.0
        self.step_count = 0
        self.price_history.clear()

        # Initialize with random features (will be overridden)
        self.features = np.zeros(self.feature_dim, dtype=np.float32)

        obs = self._get_observation()
        return obs, {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        # Get new position size
        new_position = float(action[0]) * self.max_position
        position_change = abs(new_position - self.current_position)

        # Transaction cost
        cost = position_change * self.transaction_cost

        # Calculate reward (simplified - would use actual returns in live)
        # Here we use a proxy based on position alignment with features
        signal_strength = np.mean(self.features[:5])  # Use first 5 features as signal proxy
        position_reward = new_position * signal_strength

        reward = position_reward - cost

        # Update state
        self.current_position = new_position
        self.current_pnl += reward
        self.step_count += 1

        # Episode termination
        terminated = self.step_count >= 1000
        truncated = False

        obs = self._get_observation()
        info = {
            'position': self.current_position,
            'pnl': self.current_pnl,
            'position_change': position_change
        }

        return obs, reward, terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        obs = np.concatenate([
            self.features,
            [self.current_position, self.current_pnl]
        ]).astype(np.float32)
        return obs

    def update_features(self, features: np.ndarray):
        """Update market features from external source"""
        if len(features) >= self.feature_dim:
            self.features = features[:self.feature_dim].astype(np.float32)
        else:
            self.features = np.concatenate([
                features,
                np.zeros(self.feature_dim - len(features))
            ]).astype(np.float32)


# =============================================================================
# FACTORY FUNCTIONS
# =============================================================================

def create_ofi_predictor(
    device: str = "cpu",
    input_dim: int = 10,
    hidden_dim: int = 64,
    var_lags: int = 5
) -> NeuralOFIPredictor:
    """Factory function for OFI Predictor"""
    model = NeuralOFIPredictor(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        var_lags=var_lags,
        device=device
    )
    logger.info(f"Created NeuralOFIPredictor on {device}")
    return model


def create_lob_transformer(
    device: str = "cpu",
    n_levels: int = 10,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 3,
    seq_len: int = 100
) -> LOBTransformer:
    """Factory function for LOB Transformer"""
    model = LOBTransformer(
        n_levels=n_levels,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        seq_len=seq_len,
        device=device
    )
    logger.info(f"Created LOBTransformer on {device}")
    return model


def create_trading_env(feature_dim: int = 20) -> TradingPPOEnv:
    """Factory function for Trading PPO Environment"""
    env = TradingPPOEnv(feature_dim=feature_dim)
    logger.info("Created TradingPPOEnv")
    return env


# =============================================================================
# FINBERT SENTIMENT ANALYZER
# =============================================================================

class FinBERTSentimentAnalyzer:
    """
    FinBERT-based Sentiment Analyzer for Financial News

    Uses the ProsusAI/finbert model fine-tuned on financial text.
    Provides sentiment scores that can be integrated into trading signals.

    Based on: https://arxiv.org/abs/1908.10063
    """

    def __init__(self, device: str = "cpu"):
        """
        Initialize FinBERT sentiment analyzer

        Args:
            device: Device to run model on ('cpu', 'cuda', 'mps')
        """
        self.device = device
        self.model = None
        self.tokenizer = None
        self._loaded = False

    def load_model(self):
        """Lazy load the model (only when first needed)"""
        if self._loaded:
            return

        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification

            logger.info("Loading FinBERT model (first time may take a minute)...")

            self.tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            self.model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")

            # Move to device
            if self.device == "mps":
                # FinBERT works better on CPU for inference
                self.model = self.model.to("cpu")
            else:
                self.model = self.model.to(self.device)

            self.model.eval()
            self._loaded = True
            logger.info("FinBERT model loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load FinBERT: {e}")
            raise

    def analyze(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment of a single text

        Args:
            text: Financial news text to analyze

        Returns:
            Dict with 'positive', 'negative', 'neutral' scores and 'sentiment_score'
        """
        self.load_model()

        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )

        # Move to device
        device = "cpu" if self.device == "mps" else self.device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)

        # FinBERT outputs: [positive, negative, neutral]
        probs = probs.cpu().numpy()[0]

        # Calculate composite sentiment score (-1 to 1)
        sentiment_score = probs[0] - probs[1]  # positive - negative

        return {
            "positive": float(probs[0]),
            "negative": float(probs[1]),
            "neutral": float(probs[2]),
            "sentiment_score": float(sentiment_score)
        }

    def analyze_batch(self, texts: List[str]) -> List[Dict[str, float]]:
        """
        Analyze sentiment of multiple texts

        Args:
            texts: List of financial news texts

        Returns:
            List of sentiment dictionaries
        """
        self.load_model()

        # Tokenize batch
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )

        # Move to device
        device = "cpu" if self.device == "mps" else self.device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)

        probs = probs.cpu().numpy()

        results = []
        for i in range(len(texts)):
            sentiment_score = probs[i][0] - probs[i][1]
            results.append({
                "positive": float(probs[i][0]),
                "negative": float(probs[i][1]),
                "neutral": float(probs[i][2]),
                "sentiment_score": float(sentiment_score)
            })

        return results

    def get_symbol_sentiment(self, symbol: str, news_items: List[Dict]) -> Dict[str, Any]:
        """
        Get aggregated sentiment for a symbol from news items

        Args:
            symbol: Stock/crypto symbol
            news_items: List of news items with 'headline' and optionally 'summary'

        Returns:
            Aggregated sentiment with individual scores
        """
        if not news_items:
            return {
                "symbol": symbol,
                "sentiment_score": 0.0,
                "confidence": 0.0,
                "news_count": 0,
                "individual_scores": []
            }

        # Extract text from news items
        texts = []
        for item in news_items:
            text = item.get("headline", "")
            if item.get("summary"):
                text += " " + item["summary"]
            texts.append(text)

        # Analyze all texts
        sentiments = self.analyze_batch(texts)

        # Aggregate scores (time-weighted would be better, but simple avg for now)
        avg_sentiment = np.mean([s["sentiment_score"] for s in sentiments])
        avg_confidence = 1.0 - np.mean([s["neutral"] for s in sentiments])  # Less neutral = more confident

        return {
            "symbol": symbol,
            "sentiment_score": float(avg_sentiment),
            "confidence": float(avg_confidence),
            "news_count": len(news_items),
            "individual_scores": sentiments
        }


def create_finbert_analyzer(device: str = "cpu") -> FinBERTSentimentAnalyzer:
    """Factory function for FinBERT Sentiment Analyzer"""
    analyzer = FinBERTSentimentAnalyzer(device=device)
    logger.info(f"Created FinBERTSentimentAnalyzer (lazy loading, device={device})")
    return analyzer


if __name__ == "__main__":
    # Test models
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Testing on device: {device}")

    # Test OFI Predictor
    ofi_model = create_ofi_predictor(device=device)
    ofi_history = np.random.randn(20, 10)
    pred, direction, conf = ofi_model.predict(ofi_history)
    print(f"OFI Prediction: {pred:.4f}, Direction: {direction}, Confidence: {conf:.4f}")

    # Test LOB Transformer
    lob_model = create_lob_transformer(device=device)
    lob_history = np.random.randn(50, 40)  # 10 levels * 4 features
    direction, magnitude, conf = lob_model.predict(lob_history)
    print(f"LOB Prediction: Direction={direction}, Magnitude={magnitude:.4f}, Confidence={conf:.4f}")

    # Test Trading Env
    env = create_trading_env()
    obs, _ = env.reset()
    print(f"Trading Env: obs shape={obs.shape}")

    print("\nAll models working!")
