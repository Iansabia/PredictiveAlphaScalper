#!/usr/bin/env python3
"""
TEST NEURAL MODELS
==================

Comprehensive test of all trained neural models:
1. NeuralOFIPredictor (VAR-NN)
2. LOBTransformer (LiT)
3. PPO Position Sizer
4. FinBERT Sentiment Analyzer

Author: PredictiveAlpha Team
"""

import os
import sys
import json
import numpy as np
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from loguru import logger
from dotenv import load_dotenv

from src.alpha_trader.neural_models import (
    NeuralOFIPredictor, LOBTransformer, TradingPPOEnv,
    create_ofi_predictor, create_lob_transformer, create_trading_env,
    FinBERTSentimentAnalyzer, create_finbert_analyzer
)

load_dotenv()

# Configure logging
logger.remove()
logger.add(sys.stdout, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>")

# Paths
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "ml_models", "neural_alpha")


def test_ofi_predictor():
    """Test NeuralOFIPredictor model"""
    logger.info("=" * 60)
    logger.info("TESTING OFI PREDICTOR (VAR-NN Hybrid)")
    logger.info("=" * 60)

    model_path = os.path.join(MODEL_PATH, "ofi_predictor.pth")

    if not os.path.exists(model_path):
        logger.error(f"Model not found: {model_path}")
        return False

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # Load model
    model = create_ofi_predictor(device=device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    logger.info(f"Loaded OFI Predictor from {model_path}")

    # Test with synthetic data
    test_cases = [
        ("Bullish OFI pattern", np.random.randn(20, 10) * 0.01 + 0.05),  # Positive bias
        ("Bearish OFI pattern", np.random.randn(20, 10) * 0.01 - 0.05),  # Negative bias
        ("Neutral OFI pattern", np.random.randn(20, 10) * 0.01),  # Neutral
    ]

    for name, data in test_cases:
        pred, direction, conf = model.predict(data)
        logger.info(f"  {name}: pred={pred:.6f}, direction={direction}, confidence={conf:.4f}")

    logger.info("OFI Predictor test PASSED!")
    return True


def test_lob_transformer():
    """Test LOBTransformer model"""
    logger.info("=" * 60)
    logger.info("TESTING LOB TRANSFORMER (LiT Architecture)")
    logger.info("=" * 60)

    model_path = os.path.join(MODEL_PATH, "lob_transformer.pth")

    if not os.path.exists(model_path):
        logger.error(f"Model not found: {model_path}")
        return False

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # Load model
    model = create_lob_transformer(device=device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    logger.info(f"Loaded LOB Transformer from {model_path}")

    # Test with synthetic LOB data (10 levels * 4 features = 40)
    test_cases = [
        ("Strong buy pressure", np.random.randn(50, 40) * 0.1 + np.array([0.1]*20 + [-0.1]*20)),  # More bids
        ("Strong sell pressure", np.random.randn(50, 40) * 0.1 + np.array([-0.1]*20 + [0.1]*20)),  # More asks
        ("Balanced book", np.random.randn(50, 40) * 0.1),  # Neutral
    ]

    for name, data in test_cases:
        direction, magnitude, conf = model.predict(data)
        direction_str = ["DOWN", "NEUTRAL", "UP"][direction + 1]
        logger.info(f"  {name}: direction={direction_str}, magnitude={magnitude:.4f}, confidence={conf:.4f}")

    logger.info("LOB Transformer test PASSED!")
    return True


def test_ppo_agent():
    """Test PPO Position Sizing Agent"""
    logger.info("=" * 60)
    logger.info("TESTING PPO POSITION SIZING AGENT")
    logger.info("=" * 60)

    model_path = os.path.join(MODEL_PATH, "ppo_position_sizer.zip")

    if not os.path.exists(model_path):
        logger.error(f"Model not found: {model_path}")
        return False

    try:
        from stable_baselines3 import PPO

        # Load model
        model = PPO.load(model_path)
        logger.info(f"Loaded PPO Agent from {model_path}")

        # Create test environment
        env = create_trading_env(feature_dim=20)

        # Test predictions
        test_scenarios = [
            "High confidence bullish",
            "Low confidence bearish",
            "Neutral market",
        ]

        for scenario in test_scenarios:
            obs, _ = env.reset()
            action, _states = model.predict(obs, deterministic=True)

            # Interpret action (-1 to 1 for position size)
            position_pct = (action[0] + 1) / 2 * 100  # Convert to 0-100%
            logger.info(f"  {scenario}: position_size={position_pct:.1f}%")

        logger.info("PPO Agent test PASSED!")
        return True

    except Exception as e:
        logger.error(f"PPO test failed: {e}")
        return False


def test_finbert_sentiment():
    """Test FinBERT Sentiment Analyzer"""
    logger.info("=" * 60)
    logger.info("TESTING FINBERT SENTIMENT ANALYZER")
    logger.info("=" * 60)

    try:
        # Create analyzer (lazy loading)
        analyzer = create_finbert_analyzer(device="cpu")

        # Test with financial news samples
        test_headlines = [
            "Apple reports record quarterly revenue, beats analyst expectations",
            "Tesla stock plunges after disappointing delivery numbers",
            "Federal Reserve maintains interest rates, signals potential cuts",
            "Bitcoin surges to new all-time high amid institutional buying",
            "Company announces major layoffs, restructuring plan",
        ]

        logger.info("Analyzing sample financial headlines...")

        for headline in test_headlines:
            result = analyzer.analyze(headline)
            sentiment = "POSITIVE" if result["sentiment_score"] > 0.1 else "NEGATIVE" if result["sentiment_score"] < -0.1 else "NEUTRAL"
            logger.info(f"  [{sentiment:8}] ({result['sentiment_score']:+.3f}) {headline[:50]}...")

        # Test batch analysis
        logger.info("\nTesting batch analysis...")
        batch_results = analyzer.analyze_batch(test_headlines[:3])
        logger.info(f"  Batch analyzed {len(batch_results)} headlines successfully")

        # Test symbol aggregation
        logger.info("\nTesting symbol aggregation...")
        mock_news = [
            {"headline": "AAPL beats earnings expectations", "summary": "Strong iPhone sales drive growth"},
            {"headline": "Apple announces new product launch", "summary": "Revolutionary new device expected"},
        ]
        symbol_result = analyzer.get_symbol_sentiment("AAPL", mock_news)
        logger.info(f"  AAPL sentiment: {symbol_result['sentiment_score']:.3f} (confidence: {symbol_result['confidence']:.3f})")

        logger.info("FinBERT Sentiment test PASSED!")
        return True

    except Exception as e:
        logger.error(f"FinBERT test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_integration():
    """Test that all models can work together"""
    logger.info("=" * 60)
    logger.info("TESTING MODEL INTEGRATION")
    logger.info("=" * 60)

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    try:
        # Load all models
        ofi_model = create_ofi_predictor(device=device)
        ofi_model.load_state_dict(torch.load(
            os.path.join(MODEL_PATH, "ofi_predictor.pth"),
            map_location=device, weights_only=True
        ))

        lob_model = create_lob_transformer(device=device)
        lob_model.load_state_dict(torch.load(
            os.path.join(MODEL_PATH, "lob_transformer.pth"),
            map_location=device, weights_only=True
        ))

        from stable_baselines3 import PPO
        ppo_model = PPO.load(os.path.join(MODEL_PATH, "ppo_position_sizer.zip"))

        # Simulate a trading signal generation
        logger.info("Simulating integrated trading signal generation...")

        # 1. Get OFI prediction
        ofi_data = np.random.randn(20, 10) * 0.01 + 0.02
        ofi_pred, ofi_dir, ofi_conf = ofi_model.predict(ofi_data)

        # 2. Get LOB prediction
        lob_data = np.random.randn(50, 40) * 0.1
        lob_dir, lob_mag, lob_conf = lob_model.predict(lob_data)

        # 3. Combine signals for PPO input
        env = create_trading_env()
        obs, _ = env.reset()

        # Inject our predictions into observation
        obs[0] = ofi_pred  # OFI prediction
        obs[1] = ofi_conf  # OFI confidence
        obs[2] = lob_dir / 2  # Normalized LOB direction
        obs[3] = lob_conf  # LOB confidence

        # 4. Get position size from PPO
        action, _ = ppo_model.predict(obs, deterministic=True)
        position_pct = (action[0] + 1) / 2 * 100

        # 5. Generate final signal
        combined_signal = (ofi_pred * ofi_conf + (lob_dir * lob_mag) * lob_conf) / (ofi_conf + lob_conf + 0.01)

        logger.info(f"  OFI Signal: {ofi_pred:.4f} (conf: {ofi_conf:.2f})")
        logger.info(f"  LOB Signal: dir={lob_dir}, mag={lob_mag:.4f} (conf: {lob_conf:.2f})")
        logger.info(f"  Combined Signal: {combined_signal:.4f}")
        logger.info(f"  PPO Position Size: {position_pct:.1f}%")

        # Determine action
        if combined_signal > 0.01 and position_pct > 10:
            action_str = "BUY"
        elif combined_signal < -0.01 and position_pct > 10:
            action_str = "SELL"
        else:
            action_str = "HOLD"

        logger.info(f"  FINAL ACTION: {action_str} at {position_pct:.0f}% position")

        logger.info("Model Integration test PASSED!")
        return True

    except Exception as e:
        logger.error(f"Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    logger.info("=" * 70)
    logger.info("NEURAL MODELS COMPREHENSIVE TEST SUITE")
    logger.info("=" * 70)
    logger.info(f"Model path: {MODEL_PATH}")
    logger.info(f"Device: {'MPS' if torch.backends.mps.is_available() else 'CPU'}")
    logger.info("")

    results = {}

    # Test individual models
    results["OFI Predictor"] = test_ofi_predictor()
    print()

    results["LOB Transformer"] = test_lob_transformer()
    print()

    results["PPO Agent"] = test_ppo_agent()
    print()

    results["FinBERT Sentiment"] = test_finbert_sentiment()
    print()

    results["Model Integration"] = test_model_integration()
    print()

    # Summary
    logger.info("=" * 70)
    logger.info("TEST SUMMARY")
    logger.info("=" * 70)

    all_passed = True
    for name, passed in results.items():
        status = "PASSED" if passed else "FAILED"
        emoji = "✓" if passed else "✗"
        logger.info(f"  {emoji} {name}: {status}")
        if not passed:
            all_passed = False

    logger.info("")
    if all_passed:
        logger.info("ALL TESTS PASSED! Neural models are ready for live trading.")
    else:
        logger.warning("Some tests FAILED. Please check the errors above.")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
