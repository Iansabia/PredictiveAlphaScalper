#!/usr/bin/env python3
"""
ML-POWERED OPTIONS STRATEGY OPTIMIZER
======================================
Uses Bayesian Optimization + Genetic Algorithms to continuously learn
and evolve the optimal trading parameters.

Approach:
1. Bayesian Optimization: Intelligently explore parameter space
2. Genetic Algorithm: Evolve best configurations over generations
3. Multi-Objective: Optimize for profit factor, Sharpe, win rate, drawdown
4. Adaptive Learning: Weight recent performance more heavily

This will run for as long as needed to converge on optimal parameters.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import pickle
from datetime import datetime
from scipy.optimize import differential_evolution
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
import warnings
warnings.filterwarnings('ignore')

# Import our backtest framework
from backtest_options_params import (
    BacktestConfig, OptionsBacktester, BacktestMetrics
)


@dataclass
class MLOptimizationResult:
    """Results from ML optimization"""
    best_config: BacktestConfig
    best_metrics: BacktestMetrics
    generation: int
    total_evaluations: int
    convergence_history: List[float]
    parameter_evolution: List[Dict]


class BayesianOptimizer:
    """
    Bayesian Optimization for intelligent parameter search.
    Uses Gaussian Process to model the objective function and
    intelligently select next parameters to test.
    """

    def __init__(self, bounds: Dict[str, Tuple[float, float]]):
        self.bounds = bounds
        self.param_names = list(bounds.keys())
        self.X_observed = []
        self.y_observed = []

        # Gaussian Process with Matern kernel
        kernel = Matern(nu=2.5)
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=10
        )

    def suggest_next_params(self) -> Dict[str, float]:
        """
        Suggest next parameters to evaluate using Expected Improvement.
        """
        if len(self.X_observed) < 5:
            # Random exploration for first few iterations
            return {
                name: np.random.uniform(low, high)
                for name, (low, high) in self.bounds.items()
            }

        # Fit GP on observed data
        X = np.array(self.X_observed)
        y = np.array(self.y_observed)
        self.gp.fit(X, y)

        # Find parameters that maximize Expected Improvement
        def neg_expected_improvement(params):
            """Negative EI for minimization"""
            params_reshaped = params.reshape(1, -1)
            mu, sigma = self.gp.predict(params_reshaped, return_std=True)

            # Current best
            y_max = np.max(y)

            # Expected Improvement
            with np.errstate(divide='warn'):
                imp = mu - y_max
                Z = imp / sigma
                ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
                ei[sigma == 0.0] = 0.0

            return -ei[0]

        from scipy.stats import norm

        # Optimize acquisition function
        bounds_list = [self.bounds[name] for name in self.param_names]
        result = differential_evolution(
            neg_expected_improvement,
            bounds_list,
            maxiter=50,
            seed=42
        )

        # Convert back to dict
        suggested = {
            name: float(val)
            for name, val in zip(self.param_names, result.x)
        }

        return suggested

    def update(self, params: Dict[str, float], score: float):
        """Update GP with new observation"""
        x = [params[name] for name in self.param_names]
        self.X_observed.append(x)
        self.y_observed.append(score)


class GeneticOptimizer:
    """
    Genetic Algorithm for evolving optimal parameters.
    Each generation:
    1. Evaluate fitness of all individuals
    2. Select best performers
    3. Crossover + mutation to create next generation
    """

    def __init__(
        self,
        bounds: Dict[str, Tuple[float, float]],
        population_size: int = 20,
        mutation_rate: float = 0.2
    ):
        self.bounds = bounds
        self.param_names = list(bounds.keys())
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.population = self._initialize_population()
        self.fitness_history = []

    def _initialize_population(self) -> List[Dict[str, float]]:
        """Create initial random population"""
        population = []
        for _ in range(self.population_size):
            individual = {
                name: np.random.uniform(low, high)
                for name, (low, high) in self.bounds.items()
            }
            population.append(individual)
        return population

    def evolve_generation(self, fitness_scores: List[float]) -> List[Dict[str, float]]:
        """
        Evolve population based on fitness scores.
        Returns new generation.
        """
        # Sort by fitness (higher is better)
        sorted_indices = np.argsort(fitness_scores)[::-1]
        sorted_population = [self.population[i] for i in sorted_indices]
        sorted_fitness = [fitness_scores[i] for i in sorted_indices]

        self.fitness_history.append(sorted_fitness[0])  # Track best fitness

        # Elite selection (top 20%)
        elite_count = max(2, self.population_size // 5)
        elites = sorted_population[:elite_count]

        # Create next generation
        next_generation = elites.copy()

        # Crossover + Mutation
        while len(next_generation) < self.population_size:
            # Select two parents (tournament selection)
            parent1 = self._tournament_select(sorted_population, sorted_fitness)
            parent2 = self._tournament_select(sorted_population, sorted_fitness)

            # Crossover
            child = self._crossover(parent1, parent2)

            # Mutation
            if np.random.random() < self.mutation_rate:
                child = self._mutate(child)

            next_generation.append(child)

        self.population = next_generation
        return next_generation

    def _tournament_select(
        self,
        population: List[Dict],
        fitness: List[float],
        tournament_size: int = 3
    ) -> Dict[str, float]:
        """Select individual via tournament"""
        indices = np.random.choice(len(population), tournament_size, replace=False)
        tournament_fitness = [fitness[i] for i in indices]
        winner_idx = indices[np.argmax(tournament_fitness)]
        return population[winner_idx]

    def _crossover(self, parent1: Dict, parent2: Dict) -> Dict[str, float]:
        """Uniform crossover"""
        child = {}
        for name in self.param_names:
            child[name] = parent1[name] if np.random.random() < 0.5 else parent2[name]
        return child

    def _mutate(self, individual: Dict) -> Dict[str, float]:
        """Gaussian mutation"""
        mutated = individual.copy()
        param_to_mutate = np.random.choice(self.param_names)
        low, high = self.bounds[param_to_mutate]

        # Add Gaussian noise
        current_val = mutated[param_to_mutate]
        noise = np.random.normal(0, (high - low) * 0.1)
        new_val = np.clip(current_val + noise, low, high)

        mutated[param_to_mutate] = new_val
        return mutated


class MLOptionsOptimizer:
    """
    Master optimizer combining Bayesian Optimization + Genetic Algorithms.
    Runs multiple generations of learning to find optimal parameters.
    """

    def __init__(
        self,
        max_generations: int = 50,
        evaluations_per_generation: int = 20,
        num_simulations_per_eval: int = 200
    ):
        self.max_generations = max_generations
        self.evaluations_per_generation = evaluations_per_generation
        self.num_simulations = num_simulations_per_eval

        # Parameter bounds
        self.bounds = {
            'profit_target_pct': (0.05, 0.25),     # 5% to 25%
            'stop_loss_pct': (0.03, 0.15),         # 3% to 15%
            'max_hold_minutes': (10, 45),          # 10 to 45 minutes
            'trailing_activation': (0.03, 0.15),   # 3% to 15%
            'trailing_distance': (0.02, 0.10)      # 2% to 10%
        }

        self.backtester = OptionsBacktester(initial_capital=10000)

        # Initialize optimizers
        self.bayesian_opt = BayesianOptimizer(self.bounds)
        self.genetic_opt = GeneticOptimizer(self.bounds, population_size=evaluations_per_generation)

        # Results tracking
        self.best_config = None
        self.best_metrics = None
        self.best_score = -np.inf
        self.convergence_history = []
        self.all_results = []

    def _params_to_config(self, params: Dict[str, float]) -> BacktestConfig:
        """Convert parameter dict to BacktestConfig"""
        return BacktestConfig(
            profit_target_pct=params['profit_target_pct'],
            stop_loss_pct=params['stop_loss_pct'],
            max_hold_minutes=int(params['max_hold_minutes']),
            trailing_stop_activation=params['trailing_activation'],
            trailing_stop_distance=params['trailing_distance']
        )

    def _compute_fitness(self, metrics: BacktestMetrics) -> float:
        """
        Multi-objective fitness function.
        Optimize for: profit factor, Sharpe ratio, win rate, low drawdown
        """
        # Weighted combination of metrics
        fitness = (
            metrics.profit_factor * 3.0 +          # Most important
            metrics.sharpe_ratio * 0.5 +           # Risk-adjusted returns
            metrics.win_rate * 2.0 +               # Consistency
            (1 - metrics.max_drawdown_pct) * 1.0 + # Safety
            (metrics.trades_per_day / 30) * 0.5    # Frequency bonus
        )

        return fitness

    def _evaluate_config(self, params: Dict[str, float]) -> Tuple[BacktestMetrics, float]:
        """Evaluate a configuration and return metrics + fitness"""
        config = self._params_to_config(params)

        # Run backtest
        metrics = self.backtester.backtest_configuration(
            config,
            num_simulations=self.num_simulations
        )

        # Compute fitness
        fitness = self._compute_fitness(metrics)

        return metrics, fitness

    def run_optimization(self) -> MLOptimizationResult:
        """
        Run ML optimization for specified number of generations.
        Uses hybrid approach: Bayesian Optimization + Genetic Algorithm
        """
        print("="*80)
        print("ML-POWERED OPTIONS OPTIMIZER")
        print("="*80)
        print(f"Generations: {self.max_generations}")
        print(f"Population Size: {self.evaluations_per_generation}")
        print(f"Simulations per Eval: {self.num_simulations}")
        print(f"Total Evaluations: {self.max_generations * self.evaluations_per_generation}")
        print(f"Total Simulations: {self.max_generations * self.evaluations_per_generation * self.num_simulations}")
        print()

        start_time = datetime.now()

        for generation in range(self.max_generations):
            print(f"\n{'='*80}")
            print(f"GENERATION {generation + 1}/{self.max_generations}")
            print(f"{'='*80}")

            # Phase 1: Bayesian Optimization (first half of evaluations)
            if generation < self.max_generations // 2:
                print(f"Phase: BAYESIAN OPTIMIZATION (Intelligent Search)")
                population = [
                    self.bayesian_opt.suggest_next_params()
                    for _ in range(self.evaluations_per_generation)
                ]
            # Phase 2: Genetic Algorithm (second half)
            else:
                print(f"Phase: GENETIC ALGORITHM (Evolution)")
                population = self.genetic_opt.population

            # Evaluate all individuals
            fitness_scores = []
            for i, params in enumerate(population):
                print(f"  Evaluating {i+1}/{len(population)}...", end='\r')

                metrics, fitness = self._evaluate_config(params)
                fitness_scores.append(fitness)

                # Update Bayesian optimizer
                self.bayesian_opt.update(params, fitness)

                # Track best
                if fitness > self.best_score:
                    self.best_score = fitness
                    self.best_config = self._params_to_config(params)
                    self.best_metrics = metrics

                    print()  # New line before update
                    print(f"  🎯 NEW BEST! Fitness={fitness:.2f}")
                    print(f"     TP={params['profit_target_pct']:.1%}, SL={params['stop_loss_pct']:.1%}")
                    print(f"     PF={metrics.profit_factor:.2f}, Win={metrics.win_rate:.1%}, Sharpe={metrics.sharpe_ratio:.2f}")

                self.all_results.append({
                    'generation': generation,
                    'params': params,
                    'metrics': metrics,
                    'fitness': fitness
                })

            # Evolve population (if using GA)
            if generation >= self.max_generations // 2:
                self.genetic_opt.evolve_generation(fitness_scores)

            # Track convergence
            self.convergence_history.append(self.best_score)

            # Generation summary
            avg_fitness = np.mean(fitness_scores)
            max_fitness = np.max(fitness_scores)
            print()
            print(f"Generation {generation + 1} Summary:")
            print(f"  Avg Fitness: {avg_fitness:.2f}")
            print(f"  Max Fitness: {max_fitness:.2f}")
            print(f"  Best Overall: {self.best_score:.2f}")

            # Check convergence
            if generation > 10:
                recent_improvement = self.convergence_history[-1] - self.convergence_history[-10]
                if abs(recent_improvement) < 0.01:
                    print()
                    print("⚠️  Convergence detected (no improvement in 10 generations)")
                    print("   Early stopping...")
                    break

        elapsed = (datetime.now() - start_time).total_seconds()

        print()
        print("="*80)
        print("OPTIMIZATION COMPLETE!")
        print("="*80)
        print(f"Time Elapsed: {elapsed/60:.1f} minutes")
        print(f"Total Evaluations: {len(self.all_results)}")
        print(f"Total Simulations: {len(self.all_results) * self.num_simulations}")
        print()

        return MLOptimizationResult(
            best_config=self.best_config,
            best_metrics=self.best_metrics,
            generation=generation + 1,
            total_evaluations=len(self.all_results),
            convergence_history=self.convergence_history,
            parameter_evolution=[r['params'] for r in self.all_results]
        )


def main():
    """Run ML optimization and save results"""

    # Create optimizer
    optimizer = MLOptionsOptimizer(
        max_generations=50,              # 50 generations
        evaluations_per_generation=20,   # 20 individuals per generation
        num_simulations_per_eval=300     # 300 simulations per evaluation
    )

    # Run optimization
    result = optimizer.run_optimization()

    # Display final results
    print("\n" + "="*80)
    print("BEST CONFIGURATION FOUND")
    print("="*80)
    print(f"Profit Target:    {result.best_config.profit_target_pct:.1%}")
    print(f"Stop Loss:        {result.best_config.stop_loss_pct:.1%}")
    print(f"Max Hold Time:    {result.best_config.max_hold_minutes} minutes")
    print(f"Trailing Activate:{result.best_config.trailing_stop_activation:.1%}")
    print(f"Trailing Distance:{result.best_config.trailing_stop_distance:.1%}")
    print()
    print("PERFORMANCE METRICS")
    print("-" * 40)
    print(f"Win Rate:         {result.best_metrics.win_rate:.1%}")
    print(f"Profit Factor:    {result.best_metrics.profit_factor:.2f}")
    print(f"Sharpe Ratio:     {result.best_metrics.sharpe_ratio:.2f}")
    print(f"Max Drawdown:     {result.best_metrics.max_drawdown_pct:.1%}")
    print(f"Trades/Day:       {result.best_metrics.trades_per_day:.1f}")
    print(f"Avg Win:          +{result.best_metrics.avg_win_pct:.1%}")
    print(f"Avg Loss:         {result.best_metrics.avg_loss_pct:.1%}")
    print()

    # Save results
    output_file = f"ml_optimization_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
    with open(output_file, 'wb') as f:
        pickle.dump(result, f)

    print(f"Results saved to: {output_file}")
    print()

    # Plot convergence
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 6))
        plt.plot(result.convergence_history, linewidth=2)
        plt.xlabel('Generation')
        plt.ylabel('Best Fitness Score')
        plt.title('ML Optimization Convergence')
        plt.grid(True, alpha=0.3)
        plt.savefig('ml_optimization_convergence.png', dpi=150)
        print("Convergence plot saved to: ml_optimization_convergence.png")
    except ImportError:
        print("(matplotlib not available for plotting)")

    print()
    print("="*80)
    print("RECOMMENDATION: Update live scalper with these parameters!")
    print("="*80)


if __name__ == "__main__":
    main()
