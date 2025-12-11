#!/usr/bin/env python3
"""
PARAMETER OPTIMIZATION FRAMEWORK
================================

Bayesian optimization + Grid Search for all trading model parameters.
Uses historical data to find optimal parameters with walk-forward validation.

This is institutional-grade parameter tuning.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable, Any
from datetime import datetime, timedelta
import json
import pickle
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
warnings.filterwarnings('ignore')

# Optimization libraries
from scipy.optimize import minimize, differential_evolution
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, ConstantKernel
from sklearn.model_selection import TimeSeriesSplit


@dataclass
class ParameterSpace:
    """Define the search space for a parameter"""
    name: str
    min_val: float
    max_val: float
    param_type: str = 'float'  # 'float', 'int', 'log'
    default: float = None

    def sample(self) -> float:
        if self.param_type == 'log':
            return np.exp(np.random.uniform(np.log(self.min_val), np.log(self.max_val)))
        elif self.param_type == 'int':
            return int(np.random.randint(self.min_val, self.max_val + 1))
        else:
            return np.random.uniform(self.min_val, self.max_val)

    def normalize(self, value: float) -> float:
        """Normalize to [0, 1]"""
        if self.param_type == 'log':
            return (np.log(value) - np.log(self.min_val)) / (np.log(self.max_val) - np.log(self.min_val))
        return (value - self.min_val) / (self.max_val - self.min_val)

    def denormalize(self, value: float) -> float:
        """Denormalize from [0, 1]"""
        if self.param_type == 'log':
            return np.exp(np.log(self.min_val) + value * (np.log(self.max_val) - np.log(self.min_val)))
        val = self.min_val + value * (self.max_val - self.min_val)
        if self.param_type == 'int':
            return int(round(val))
        return val


@dataclass
class BacktestResult:
    """Results from a single backtest run"""
    params: Dict[str, float]
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    num_trades: int
    profit_factor: float
    avg_trade_pnl: float
    avg_winner: float
    avg_loser: float
    equity_curve: List[float] = field(default_factory=list)
    trades: List[Dict] = field(default_factory=list)

    @property
    def score(self) -> float:
        """
        Combined score for optimization.
        We optimize for risk-adjusted returns with trade frequency penalty.
        """
        if self.num_trades < 10:
            return -999  # Not enough trades

        # Sharpe is primary metric
        score = self.sharpe_ratio

        # Bonus for high win rate
        if self.win_rate > 55:
            score *= 1 + (self.win_rate - 55) / 100

        # Penalty for high drawdown
        if self.max_drawdown > 0.1:
            score *= (1 - (self.max_drawdown - 0.1))

        # Bonus for good profit factor
        if self.profit_factor > 1.5:
            score *= 1 + (self.profit_factor - 1.5) / 10

        return score


class BayesianOptimizer:
    """
    Bayesian Optimization using Gaussian Process.

    More efficient than grid search for expensive objective functions (backtests).
    """

    def __init__(self, param_spaces: List[ParameterSpace],
                 objective_func: Callable,
                 n_initial: int = 10,
                 n_iterations: int = 50,
                 exploration_weight: float = 0.1):
        self.param_spaces = param_spaces
        self.objective_func = objective_func
        self.n_initial = n_initial
        self.n_iterations = n_iterations
        self.exploration_weight = exploration_weight

        # Gaussian Process with Matern kernel (good for noisy functions)
        kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5)
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=5
        )

        self.X_observed = []
        self.y_observed = []
        self.best_params = None
        self.best_score = -np.inf
        self.history = []

    def _acquisition_function(self, X: np.ndarray) -> float:
        """
        Expected Improvement (EI) acquisition function.
        Balances exploration vs exploitation.
        """
        if len(self.X_observed) < 2:
            return np.random.random()

        X = X.reshape(1, -1)
        mu, sigma = self.gp.predict(X, return_std=True)

        # Expected Improvement
        with np.errstate(divide='warn'):
            imp = mu - self.best_score - self.exploration_weight
            Z = imp / (sigma + 1e-9)
            ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
            ei[sigma == 0.0] = 0.0

        return ei[0]

    def _suggest_next_point(self) -> np.ndarray:
        """Suggest next point to evaluate using acquisition function"""
        if len(self.X_observed) < self.n_initial:
            # Random sampling for initial points
            return np.array([ps.sample() for ps in self.param_spaces])

        # Fit GP to observed data
        X = np.array(self.X_observed)
        y = np.array(self.y_observed)

        # Normalize X
        X_norm = np.array([[ps.normalize(x[i]) for i, ps in enumerate(self.param_spaces)] for x in X])
        self.gp.fit(X_norm, y)

        # Optimize acquisition function
        best_x = None
        best_acq = -np.inf

        # Multi-start optimization
        for _ in range(20):
            x0 = np.random.random(len(self.param_spaces))

            result = minimize(
                lambda x: -self._acquisition_function(x),
                x0,
                bounds=[(0, 1)] * len(self.param_spaces),
                method='L-BFGS-B'
            )

            if -result.fun > best_acq:
                best_acq = -result.fun
                best_x = result.x

        # Denormalize
        return np.array([ps.denormalize(best_x[i]) for i, ps in enumerate(self.param_spaces)])

    def optimize(self, verbose: bool = True) -> Tuple[Dict[str, float], float]:
        """Run the optimization"""
        if verbose:
            print("=" * 60)
            print("BAYESIAN OPTIMIZATION")
            print("=" * 60)
            print(f"Parameters: {[ps.name for ps in self.param_spaces]}")
            print(f"Initial samples: {self.n_initial}")
            print(f"Iterations: {self.n_iterations}")
            print()

        total_iterations = self.n_initial + self.n_iterations

        for i in range(total_iterations):
            # Get next point to evaluate
            x = self._suggest_next_point()
            params = {ps.name: x[j] for j, ps in enumerate(self.param_spaces)}

            # Evaluate objective
            result = self.objective_func(params)
            score = result.score if isinstance(result, BacktestResult) else result

            # Store observation
            self.X_observed.append(x)
            self.y_observed.append(score)

            # Track best
            if score > self.best_score:
                self.best_score = score
                self.best_params = params.copy()
                if verbose:
                    print(f"[{i+1}/{total_iterations}] NEW BEST: {score:.4f}")
                    for k, v in params.items():
                        print(f"  {k}: {v:.6f}")
            elif verbose and i % 10 == 0:
                print(f"[{i+1}/{total_iterations}] Score: {score:.4f} (best: {self.best_score:.4f})")

            self.history.append({
                'iteration': i,
                'params': params,
                'score': score,
                'best_score': self.best_score
            })

        if verbose:
            print()
            print("=" * 60)
            print("OPTIMIZATION COMPLETE")
            print("=" * 60)
            print(f"Best Score: {self.best_score:.4f}")
            print("Best Parameters:")
            for k, v in self.best_params.items():
                print(f"  {k}: {v:.6f}")

        return self.best_params, self.best_score


class WalkForwardOptimizer:
    """
    Walk-Forward Optimization to prevent overfitting.

    Splits data into multiple train/test windows and optimizes on each,
    then validates on out-of-sample data.
    """

    def __init__(self, param_spaces: List[ParameterSpace],
                 backtest_func: Callable,
                 n_splits: int = 5,
                 train_ratio: float = 0.7):
        self.param_spaces = param_spaces
        self.backtest_func = backtest_func
        self.n_splits = n_splits
        self.train_ratio = train_ratio
        self.results = []

    def optimize(self, data: pd.DataFrame, verbose: bool = True) -> Dict[str, float]:
        """
        Run walk-forward optimization.

        Returns averaged optimal parameters across all windows.
        """
        if verbose:
            print("=" * 60)
            print("WALK-FORWARD OPTIMIZATION")
            print("=" * 60)
            print(f"Data length: {len(data)}")
            print(f"Splits: {self.n_splits}")
            print()

        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        all_params = []
        all_scores = []

        for fold, (train_idx, test_idx) in enumerate(tscv.split(data)):
            if verbose:
                print(f"\n--- Fold {fold + 1}/{self.n_splits} ---")
                print(f"Train: {len(train_idx)} samples, Test: {len(test_idx)} samples")

            train_data = data.iloc[train_idx]
            test_data = data.iloc[test_idx]

            # Create objective function for this fold
            def objective(params):
                return self.backtest_func(params, train_data)

            # Run Bayesian optimization on training data
            optimizer = BayesianOptimizer(
                self.param_spaces,
                objective,
                n_initial=5,
                n_iterations=20
            )
            best_params, train_score = optimizer.optimize(verbose=False)

            # Validate on test data
            test_result = self.backtest_func(best_params, test_data)
            test_score = test_result.score if isinstance(test_result, BacktestResult) else test_result

            if verbose:
                print(f"Train Score: {train_score:.4f}, Test Score: {test_score:.4f}")

            all_params.append(best_params)
            all_scores.append(test_score)

            self.results.append({
                'fold': fold,
                'params': best_params,
                'train_score': train_score,
                'test_score': test_score
            })

        # Average parameters across folds (weighted by test score)
        weights = np.array(all_scores)
        weights = np.maximum(weights, 0)  # No negative weights
        if weights.sum() > 0:
            weights = weights / weights.sum()
        else:
            weights = np.ones(len(weights)) / len(weights)

        avg_params = {}
        for param in self.param_spaces:
            values = [p[param.name] for p in all_params]
            avg_params[param.name] = np.average(values, weights=weights)
            if param.param_type == 'int':
                avg_params[param.name] = int(round(avg_params[param.name]))

        if verbose:
            print("\n" + "=" * 60)
            print("WALK-FORWARD COMPLETE")
            print("=" * 60)
            print(f"Average Test Score: {np.mean(all_scores):.4f} (+/- {np.std(all_scores):.4f})")
            print("\nOptimal Parameters (weighted average):")
            for k, v in avg_params.items():
                print(f"  {k}: {v:.6f}")

        return avg_params


class GridSearchOptimizer:
    """
    Traditional grid search for parameter optimization.
    Good for small parameter spaces or final fine-tuning.
    """

    def __init__(self, param_grids: Dict[str, List],
                 objective_func: Callable,
                 n_jobs: int = 4):
        self.param_grids = param_grids
        self.objective_func = objective_func
        self.n_jobs = n_jobs
        self.results = []

    def _generate_combinations(self) -> List[Dict]:
        """Generate all parameter combinations"""
        import itertools

        keys = list(self.param_grids.keys())
        values = list(self.param_grids.values())

        combinations = []
        for combo in itertools.product(*values):
            combinations.append(dict(zip(keys, combo)))

        return combinations

    def optimize(self, verbose: bool = True) -> Tuple[Dict, float]:
        """Run grid search"""
        combinations = self._generate_combinations()

        if verbose:
            print("=" * 60)
            print("GRID SEARCH OPTIMIZATION")
            print("=" * 60)
            print(f"Total combinations: {len(combinations)}")
            print()

        best_params = None
        best_score = -np.inf

        for i, params in enumerate(combinations):
            result = self.objective_func(params)
            score = result.score if isinstance(result, BacktestResult) else result

            self.results.append({'params': params, 'score': score})

            if score > best_score:
                best_score = score
                best_params = params.copy()
                if verbose:
                    print(f"[{i+1}/{len(combinations)}] NEW BEST: {score:.4f}")
            elif verbose and i % 20 == 0:
                print(f"[{i+1}/{len(combinations)}] Score: {score:.4f}")

        return best_params, best_score


def save_optimized_params(params: Dict[str, float], model_name: str,
                          output_dir: str = "optimized_params"):
    """Save optimized parameters to JSON file"""
    os.makedirs(output_dir, exist_ok=True)

    filepath = os.path.join(output_dir, f"{model_name}_params.json")

    with open(filepath, 'w') as f:
        json.dump({
            'model': model_name,
            'optimized_at': datetime.now().isoformat(),
            'parameters': params
        }, f, indent=2)

    print(f"Saved optimized parameters to {filepath}")
    return filepath


def load_optimized_params(model_name: str,
                          output_dir: str = "optimized_params") -> Optional[Dict]:
    """Load optimized parameters from JSON file"""
    filepath = os.path.join(output_dir, f"{model_name}_params.json")

    if not os.path.exists(filepath):
        return None

    with open(filepath, 'r') as f:
        data = json.load(f)

    return data['parameters']
