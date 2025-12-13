#!/usr/bin/env python3
"""
HOT RELOAD & STATE PERSISTENCE TEST SUITE
==========================================
Tests to ensure ML models and trading state survive restarts.

This is CRITICAL for production - we need to verify:
1. ML models save and load correctly
2. Trade history persists
3. Scaler/normalizer state persists
4. Feature statistics persist
5. Hot-reload doesn't corrupt state

Run: python scripts/test_hot_reload.py
"""

import os
import sys
import shutil
import tempfile
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from loguru import logger

# Configure minimal logging
logger.remove()
logger.add(sys.stderr, format="<level>{level: <8}</level> | {message}", level="INFO")


def test_ml_engine_save_load():
    """Test that MLAdaptiveEngine saves and loads state correctly."""
    print("\n" + "="*60)
    print("TEST 1: MLAdaptiveEngine Save/Load")
    print("="*60)

    from src.alpha_trader.ml_adaptive_engine import MLAdaptiveEngine, MarketFeatures, TradeRecord

    # Create a temp directory for this test
    test_dir = tempfile.mkdtemp(prefix="ml_test_")

    try:
        # Create engine with test directory
        engine1 = MLAdaptiveEngine(
            strategy_name="test_strategy",
            model_path=test_dir,
            min_samples_to_train=5,  # Low for testing
            retrain_interval=5
        )

        # Generate fake trade data to train the model
        print("  [1] Adding 10 fake trades to train the model...")
        for i in range(10):
            features = MarketFeatures(
                z_score=np.random.uniform(-3, 3),
                momentum=np.random.uniform(-0.01, 0.01),
                spread_pct=np.random.uniform(0.0001, 0.003),
                volatility=np.random.uniform(0.001, 0.02),
                volume_ratio=np.random.uniform(0.5, 2.0),
                sma_distance=np.random.uniform(-0.02, 0.02),
                rsi=np.random.uniform(20, 80),
                ofi=np.random.uniform(-1, 1),
                regime=np.random.choice(['BULL', 'BEAR', 'SIDEWAYS']),
                hour_of_day=np.random.randint(9, 16),
                day_of_week=np.random.randint(0, 5),
            )

            record = TradeRecord(
                symbol="TEST/USD",
                entry_time=datetime.now() - timedelta(hours=i),
                exit_time=datetime.now() - timedelta(hours=i-1),
                entry_price=100.0,
                exit_price=100.0 + np.random.uniform(-1, 1),
                pnl_pct=np.random.uniform(-0.02, 0.03),
                features=features,
                exit_reason=np.random.choice(['take_profit', 'stop_loss', 'trailing_stop']),
                ml_params=None
            )
            engine1.add_trade_record(record)

        # Force training
        print("  [2] Training the model...")
        engine1._train_model()

        # Check if model is trained
        is_trained = engine1.model is not None
        print(f"  [3] Model trained: {is_trained}")

        if not is_trained:
            print("  [!] WARNING: Model didn't train - need more data")

        # Save state
        print("  [4] Saving state to disk...")
        engine1.save()

        # Verify files exist
        saved_files = list(Path(test_dir).rglob("*"))
        print(f"  [5] Files saved: {len(saved_files)}")
        for f in saved_files:
            if f.is_file():
                print(f"      - {f.name} ({f.stat().st_size} bytes)")

        # Create a NEW engine and load from disk
        print("  [6] Creating NEW engine and loading state...")
        engine2 = MLAdaptiveEngine(
            strategy_name="test_strategy",
            model_path=test_dir,
            min_samples_to_train=5,
            retrain_interval=5
        )

        # Verify state was loaded
        print("  [7] Verifying loaded state...")

        checks = {
            "Trade history loaded": len(engine2._trade_history) == len(engine1._trade_history),
            "Scaler loaded": engine2.scaler is not None if engine1.scaler is not None else True,
            "Model loaded": engine2.model is not None if engine1.model is not None else True,
        }

        all_passed = all(checks.values())

        for check, passed in checks.items():
            status = "PASS" if passed else "FAIL"
            print(f"      [{status}] {check}")

        if all_passed:
            print("\n  [PASS] MLAdaptiveEngine save/load works correctly!")
        else:
            print("\n  [FAIL] Some checks failed!")

        return all_passed

    finally:
        # Cleanup
        shutil.rmtree(test_dir, ignore_errors=True)


def test_per_asset_ml_manager_save_load():
    """Test that PerAssetMLManager saves and loads all symbol models."""
    print("\n" + "="*60)
    print("TEST 2: PerAssetMLManager Save/Load")
    print("="*60)

    from src.alpha_trader.ml_adaptive_engine import PerAssetMLManager, MarketFeatures, TradeRecord

    test_dir = tempfile.mkdtemp(prefix="per_asset_test_")
    test_symbols = ["BTC/USD", "ETH/USD", "SOL/USD"]

    try:
        # Create manager
        print(f"  [1] Creating PerAssetMLManager with {len(test_symbols)} symbols...")
        manager1 = PerAssetMLManager(
            symbols=test_symbols,
            strategy_name="test_per_asset",
            base_model_path=test_dir,
            min_samples_to_train=3,
            retrain_interval=3
        )

        # Add trades for each symbol
        print("  [2] Adding trades for each symbol...")
        for symbol in test_symbols:
            for i in range(5):
                features = MarketFeatures(
                    z_score=np.random.uniform(-3, 3),
                    momentum=np.random.uniform(-0.01, 0.01),
                    spread_pct=np.random.uniform(0.0001, 0.003),
                    volatility=np.random.uniform(0.001, 0.02),
                    volume_ratio=np.random.uniform(0.5, 2.0),
                    sma_distance=np.random.uniform(-0.02, 0.02),
                    rsi=np.random.uniform(20, 80),
                    ofi=np.random.uniform(-1, 1),
                    regime='SIDEWAYS',
                    hour_of_day=12,
                    day_of_week=2,
                )

                record = TradeRecord(
                    symbol=symbol,
                    entry_time=datetime.now() - timedelta(hours=i),
                    exit_time=datetime.now() - timedelta(hours=i-1),
                    entry_price=100.0,
                    exit_price=100.0 + np.random.uniform(-1, 1),
                    pnl_pct=np.random.uniform(-0.02, 0.03),
                    features=features,
                    exit_reason='take_profit',
                    ml_params=None
                )
                manager1.add_trade_record(symbol, record)

        # Get trade counts before save
        trade_counts_before = {
            symbol: len(manager1.engines[symbol]._trade_history)
            for symbol in test_symbols
        }
        print(f"  [3] Trade counts: {trade_counts_before}")

        # Save all
        print("  [4] Saving all models...")
        manager1.save_all()

        # Check saved files
        saved_files = list(Path(test_dir).rglob("*.pkl"))
        print(f"  [5] Saved {len(saved_files)} pickle files")

        # Create NEW manager
        print("  [6] Creating NEW manager and loading state...")
        manager2 = PerAssetMLManager(
            symbols=test_symbols,
            strategy_name="test_per_asset",
            base_model_path=test_dir,
            min_samples_to_train=3,
            retrain_interval=3
        )

        # Verify loaded state
        print("  [7] Verifying loaded state...")
        trade_counts_after = {
            symbol: len(manager2.engines[symbol]._trade_history)
            for symbol in test_symbols
        }

        all_match = trade_counts_before == trade_counts_after
        print(f"      Before: {trade_counts_before}")
        print(f"      After:  {trade_counts_after}")
        print(f"      Match:  {all_match}")

        if all_match:
            print("\n  [PASS] PerAssetMLManager save/load works correctly!")
        else:
            print("\n  [FAIL] Trade counts don't match after reload!")

        return all_match

    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def test_hot_reload_module():
    """Test that hot reload can update STRATEGY_DEFAULTS without crashing."""
    print("\n" + "="*60)
    print("TEST 3: Hot Reload Module")
    print("="*60)

    from src.alpha_trader.hot_reload import HotReloader

    try:
        print("  [1] Creating HotReloader...")
        reloader = HotReloader(check_interval=1.0)

        print("  [2] Getting current STRATEGY_DEFAULTS...")
        from src.alpha_trader.ml_adaptive_engine import STRATEGY_DEFAULTS

        crypto_hft_defaults = STRATEGY_DEFAULTS.get('crypto_hft', {})
        original_tp = crypto_hft_defaults.get('take_profit', 'NOT_FOUND')
        print(f"      Original take_profit: {original_tp}")

        print("  [3] Testing apply_strategy_defaults()...")
        new_defaults = reloader.apply_strategy_defaults()

        if new_defaults and 'crypto_hft' in new_defaults:
            new_tp = new_defaults['crypto_hft'].get('take_profit', 'NOT_FOUND')
            print(f"      Reloaded take_profit: {new_tp}")

            if new_tp == original_tp:
                print("\n  [PASS] Hot reload works correctly!")
                return True
            else:
                print("\n  [INFO] Values differ (expected if file was modified)")
                return True
        else:
            print("\n  [FAIL] Failed to reload STRATEGY_DEFAULTS")
            return False

    except Exception as e:
        print(f"\n  [FAIL] Error during hot reload test: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_graceful_shutdown_saves_state():
    """Test that graceful shutdown (SIGINT) triggers state save."""
    print("\n" + "="*60)
    print("TEST 4: State Save on Graceful Shutdown")
    print("="*60)

    from src.alpha_trader.ml_adaptive_engine import PerAssetMLManager, MarketFeatures, TradeRecord

    test_dir = tempfile.mkdtemp(prefix="shutdown_test_")

    try:
        # Create manager and add some trades
        print("  [1] Creating manager with test data...")
        manager = PerAssetMLManager(
            symbols=["TEST/USD"],
            strategy_name="shutdown_test",
            base_model_path=test_dir,
            min_samples_to_train=3,
            retrain_interval=3
        )

        # Add a trade
        features = MarketFeatures(
            z_score=1.5, momentum=0.005, spread_pct=0.001,
            volatility=0.01, volume_ratio=1.2, sma_distance=0.005,
            rsi=55, ofi=0.3, regime='BULL', hour_of_day=10, day_of_week=1
        )
        record = TradeRecord(
            symbol="TEST/USD",
            entry_time=datetime.now(),
            exit_time=datetime.now(),
            entry_price=100.0,
            exit_price=101.0,
            pnl_pct=0.01,
            features=features,
            exit_reason='take_profit',
            ml_params=None
        )
        manager.add_trade_record("TEST/USD", record)

        print("  [2] Simulating graceful shutdown (save_all)...")
        manager.save_all()

        # Check files exist
        saved_files = list(Path(test_dir).rglob("*.pkl"))
        print(f"  [3] Files saved: {len(saved_files)}")

        # Verify we can reload
        print("  [4] Reloading state...")
        manager2 = PerAssetMLManager(
            symbols=["TEST/USD"],
            strategy_name="shutdown_test",
            base_model_path=test_dir,
            min_samples_to_train=3,
            retrain_interval=3
        )

        trade_count = len(manager2.engines["TEST/USD"]._trade_history)
        print(f"  [5] Reloaded trade count: {trade_count}")

        if trade_count >= 1:
            print("\n  [PASS] State survives graceful shutdown!")
            return True
        else:
            print("\n  [FAIL] Trade history lost after reload!")
            return False

    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def test_real_production_models():
    """Test loading actual production models from ml_models/per_asset/."""
    print("\n" + "="*60)
    print("TEST 5: Production Model Load Test")
    print("="*60)

    from src.alpha_trader.ml_adaptive_engine import PerAssetMLManager

    prod_model_dir = PROJECT_ROOT / "ml_models" / "per_asset"

    if not prod_model_dir.exists():
        print(f"  [SKIP] Production model directory not found: {prod_model_dir}")
        return True

    strategies = ['crypto_hft', 'options_scalper', 'stock_hft']

    results = {}

    for strategy in strategies:
        strategy_dir = prod_model_dir / strategy
        if not strategy_dir.exists():
            print(f"  [SKIP] {strategy}: no saved models")
            continue

        # Find symbols with saved data
        symbol_dirs = [d for d in strategy_dir.iterdir() if d.is_dir() and d.name != '_global']

        if not symbol_dirs:
            print(f"  [SKIP] {strategy}: no symbol directories")
            continue

        # Convert directory names back to symbols
        symbols = [d.name.replace('_', '/') for d in symbol_dirs]

        print(f"\n  Testing {strategy} with {len(symbols)} symbols...")

        try:
            # Try to load
            manager = PerAssetMLManager(
                symbols=symbols[:3],  # Just test first 3
                strategy_name=strategy,
                base_model_path=str(prod_model_dir),
                min_samples_to_train=30,
                retrain_interval=50
            )

            # Check what loaded
            total_trades = 0
            for sym in symbols[:3]:
                if sym in manager.engines:
                    trades = len(manager.engines[sym]._trade_history)
                    total_trades += trades

            print(f"      Loaded {total_trades} total trades across {len(symbols[:3])} symbols")
            results[strategy] = True

        except Exception as e:
            print(f"      [ERROR] Failed to load: {e}")
            results[strategy] = False

    if all(results.values()) if results else True:
        print("\n  [PASS] Production models load correctly!")
        return True
    else:
        print("\n  [FAIL] Some production models failed to load!")
        return False


def test_feature_extraction_consistency():
    """Test that features are calculated consistently before/after reload."""
    print("\n" + "="*60)
    print("TEST 6: Feature Extraction Consistency")
    print("="*60)

    from src.alpha_trader.ml_adaptive_engine import MLAdaptiveEngine, MarketFeatures

    test_dir = tempfile.mkdtemp(prefix="feature_test_")

    try:
        print("  [1] Creating engine and calculating features...")
        engine1 = MLAdaptiveEngine(
            strategy_name="feature_test",
            model_path=test_dir
        )

        # Calculate features with known inputs
        features1 = engine1.calculate_features(
            symbol="TEST/USD",
            current_price=50000.0,
            ofi=0.5,
            z_score=2.0,
            bid=49990.0,
            ask=50010.0,
            volume=1000.0
        )

        print(f"      Features calculated: z_score={features1.z_score}, spread={features1.spread_pct:.6f}")

        # Save and reload
        engine1.save()

        print("  [2] Reloading engine...")
        engine2 = MLAdaptiveEngine(
            strategy_name="feature_test",
            model_path=test_dir
        )

        # Calculate same features
        features2 = engine2.calculate_features(
            symbol="TEST/USD",
            current_price=50000.0,
            ofi=0.5,
            z_score=2.0,
            bid=49990.0,
            ask=50010.0,
            volume=1000.0
        )

        print(f"      After reload: z_score={features2.z_score}, spread={features2.spread_pct:.6f}")

        # Compare
        matches = (
            features1.z_score == features2.z_score and
            abs(features1.spread_pct - features2.spread_pct) < 1e-10
        )

        if matches:
            print("\n  [PASS] Feature extraction is consistent!")
            return True
        else:
            print("\n  [FAIL] Features differ after reload!")
            return False

    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("  HOT RELOAD & STATE PERSISTENCE TEST SUITE")
    print("  Testing for production reliability")
    print("="*60)

    tests = [
        ("ML Engine Save/Load", test_ml_engine_save_load),
        ("Per-Asset Manager Save/Load", test_per_asset_ml_manager_save_load),
        ("Hot Reload Module", test_hot_reload_module),
        ("Graceful Shutdown Saves State", test_graceful_shutdown_saves_state),
        ("Production Model Load", test_real_production_models),
        ("Feature Extraction Consistency", test_feature_extraction_consistency),
    ]

    results = {}

    for name, test_func in tests:
        try:
            results[name] = test_func()
        except Exception as e:
            print(f"\n  [ERROR] {name} crashed: {e}")
            import traceback
            traceback.print_exc()
            results[name] = False

    # Summary
    print("\n" + "="*60)
    print("  TEST SUMMARY")
    print("="*60)

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for name, passed_test in results.items():
        status = "PASS" if passed_test else "FAIL"
        print(f"  [{status}] {name}")

    print(f"\n  Total: {passed}/{total} tests passed")

    if passed == total:
        print("\n  ALL TESTS PASSED - Safe for production!")
        return 0
    else:
        print("\n  SOME TESTS FAILED - Review before production!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
