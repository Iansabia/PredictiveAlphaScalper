"""
Pairs Trading Strategy using a Kalman Filter for dynamic hedge ratio estimation.

This strategy identifies pairs of cointegrated assets and trades on the
mean reversion of their spread. The hedge ratio is calculated dynamically
using a Kalman Filter to adapt to changing market conditions.
"""

import json
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
from loguru import logger

from src.strategy.signals import Signal, SignalType
from src.strategy.dynamic_hedge_kalman import DynamicHedgeKalmanFilter


class PairsTradingStrategy:
    """
    Manages a portfolio of cointegrated pairs and generates trading signals.
    """

    def __init__(self, config: dict):
        """
        Initializes the Pairs Trading Strategy.

        Args:
            config: A dictionary containing strategy parameters.
        """
        pairs_config = config.get('pairs_trading', {})
        self.pairs_filepath = Path(pairs_config.get('pairs_json_path', 'cointegrated_pairs.json'))
        self.z_score_entry = pairs_config.get('z_score_entry', 2.0)
        self.z_score_exit = pairs_config.get('z_score_exit', 0.5)
        self.spread_window = pairs_config.get('spread_window', 100) # Rolling window for Z-score

        self.pair_states = {}
        self._load_pairs()

    def _load_pairs(self):
        """
        Loads cointegrated pairs from the JSON file and initializes their state.
        """
        logger.info("Loading cointegrated pairs for trading...")
        if not self.pairs_filepath.exists():
            logger.error(f"Pairs file not found at: {self.pairs_filepath}")
            return

        with open(self.pairs_filepath, 'r') as f:
            pairs_data = json.load(f)

        for pair_info in pairs_data:
            sym1 = pair_info['Symbol 1']
            sym2 = pair_info['Symbol 2']
            pair = (sym1, sym2)
            
            self.pair_states[pair] = {
                "kalman_filter": DynamicHedgeKalmanFilter(),
                "spread_history": deque(maxlen=self.spread_window),
                "z_score": 0.0,
                "in_position": None,  # Can be 'long' (spread), 'short' (spread), or None
            }
            logger.success(f"Initialized state for pair: {pair}")

    def calculate_signals(self, market_data: dict, open_positions: dict) -> list[Signal]:
        """
        Calculates trading signals for all managed pairs.

        Args:
            market_data: A dictionary mapping symbol to its latest price data (e.g., a pd.Series).
            open_positions: A dictionary mapping pair tuple to position side ('long' or 'short').

        Returns:
            A list of Signal objects for the executor.
        """
        signals = []
        
        # Update our internal position state based on the executor's view
        for pair in self.pair_states:
             self.pair_states[pair]['in_position'] = open_positions.get(pair)

        for pair, state in self.pair_states.items():
            sym1, sym2 = pair
            
            if sym1 not in market_data or sym2 not in market_data:
                continue

            # Prices for y and x
            y = market_data[sym1]['close']
            x = market_data[sym2]['close']

            # 1. Update the Kalman Filter with the latest prices
            state['kalman_filter'].update(y, x)

            # 2. Calculate the current spread using the dynamic hedge
            spread = state['kalman_filter'].get_spread(y, x)
            state['spread_history'].append(spread)

            # 3. Check if we have enough data to calculate Z-score
            if len(state['spread_history']) < self.spread_window:
                continue # Not enough data for a reliable Z-score yet

            # 4. Calculate Z-score
            spread_mean = np.mean(state['spread_history'])
            spread_std = np.std(state['spread_history'])
            
            if spread_std == 0:
                continue # Avoid division by zero

            z_score = (spread - spread_mean) / spread_std
            state['z_score'] = z_score

            # --- 5. Generate Signals based on Z-score ---
            
            # Check for EXIT signals first
            if state['in_position'] == 'long' and z_score >= -self.z_score_exit:
                signals.append(Signal(
                    type=SignalType.EXIT_PAIR,
                    symbols=pair,
                    price=spread, # Price is the spread value
                    reason=f"Exit Long Pair: Z-score {z_score:.2f} crossed exit threshold {-self.z_score_exit:.2f}"
                ))
                logger.info(f"Generated EXIT_PAIR (Long) for {pair} at Z-score {z_score:.2f}")
            
            elif state['in_position'] == 'short' and z_score <= self.z_score_exit:
                signals.append(Signal(
                    type=SignalType.EXIT_PAIR,
                    symbols=pair,
                    price=spread,
                    reason=f"Exit Short Pair: Z-score {z_score:.2f} crossed exit threshold {self.z_score_exit:.2f}"
                ))
                logger.info(f"Generated EXIT_PAIR (Short) for {pair} at Z-score {z_score:.2f}")

            # Check for ENTRY signals if not in a position for this pair
            elif state['in_position'] is None:
                hedge_ratio = state['kalman_filter'].get_hedge_ratio()

                if z_score < -self.z_score_entry:
                    signals.append(Signal(
                        type=SignalType.LONG_PAIR,
                        symbols=pair,
                        price=spread,
                        reason=f"Long Pair Entry: Z-score {z_score:.2f} < {-self.z_score_entry:.2f}",
                        meta={'hedge_ratio': hedge_ratio}
                    ))
                    logger.info(f"Generated LONG_PAIR for {pair} at Z-score {z_score:.2f}")

                elif z_score > self.z_score_entry:
                    signals.append(Signal(
                        type=SignalType.SHORT_PAIR,
                        symbols=pair,
                        price=spread,
                        reason=f"Short Pair Entry: Z-score {z_score:.2f} > {self.z_score_entry:.2f}",
                        meta={'hedge_ratio': hedge_ratio}
                    ))
                    logger.info(f"Generated SHORT_PAIR for {pair} at Z-score {z_score:.2f}")
        
        return signals