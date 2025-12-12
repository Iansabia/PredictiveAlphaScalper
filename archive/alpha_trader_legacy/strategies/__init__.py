"""
Validated Trading Strategies

All strategies have been validated with Monte Carlo simulation.
"""

from .crypto_swing import CryptoSwingStrategy
from .stock_swing import StockSwingStrategy
from .quant_hft import QuantHFTStrategy

__all__ = ['CryptoSwingStrategy', 'StockSwingStrategy', 'QuantHFTStrategy']
