"""
Deribit Options Historical Backtesting System
=============================================

A comprehensive backtesting framework for options strategies using
real historical data from Tardis.dev.

Modules:
- tardis_downloader: Download historical options data
- options_parser: Parse options chain data
- data_store: Efficient Parquet storage layer
- greeks_calculator: Black-Scholes pricing and Greeks
- iv_surface_builder: Reconstruct IV surfaces
- execution_simulator: Realistic trade execution
- position_tracker: Track positions and portfolio Greeks
- options_backtester: Main event-driven backtester
- strategy_adapter: Adapters for existing strategies
- performance_report: Metrics and reporting
"""

from .tardis_downloader import TardisDownloader
from .options_parser import OptionsChainParser, ParsedOptionTick
from .data_store import OptionsDataStore
from .greeks_calculator import BlackScholesCalculator, OptionGreeks
from .iv_surface_builder import IVSurfaceBuilder, IVSurfaceSnapshot
from .execution_simulator import ExecutionSimulator, ExecutionConfig
from .position_tracker import OptionsPositionTracker, BacktestOptionsPosition
from .options_backtester import OptionsBacktester, OptionsBacktestResult
from .strategy_adapter import (
    VolatilitySellingAdapter,
    GammaScalpingAdapter,
    IVMeanReversionAdapter,
    TermStructureAdapter,
    AdapterConfig,
    create_conservative_vol_seller,
    create_aggressive_vol_seller,
    create_gamma_scalper
)
from .options_backtester import BaseOptionsStrategy
from .performance_report import PerformanceReporter

__all__ = [
    # Data Pipeline
    'TardisDownloader',
    'OptionsChainParser',
    'ParsedOptionTick',
    'OptionsDataStore',
    # Pricing
    'BlackScholesCalculator',
    'OptionGreeks',
    'IVSurfaceBuilder',
    'IVSurfaceSnapshot',
    # Execution
    'ExecutionSimulator',
    'ExecutionConfig',
    # Position Tracking
    'OptionsPositionTracker',
    'BacktestOptionsPosition',
    # Backtester
    'OptionsBacktester',
    'OptionsBacktestResult',
    'BaseOptionsStrategy',
    # Strategy Adapters
    'VolatilitySellingAdapter',
    'GammaScalpingAdapter',
    'IVMeanReversionAdapter',
    'TermStructureAdapter',
    'AdapterConfig',
    'create_conservative_vol_seller',
    'create_aggressive_vol_seller',
    'create_gamma_scalper',
    # Reporting
    'PerformanceReporter',
]
