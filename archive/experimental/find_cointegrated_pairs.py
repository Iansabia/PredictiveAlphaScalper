"""
Finds cointegrated pairs of assets from a given universe, including
advanced analysis of hedge ratio and the half-life of mean reversion.

This script fetches historical price data for a list of assets, performs
the Engle-Granger two-step cointegration test, and for significant pairs,
calculates the hedge ratio and the speed at which their spread reverts to the mean.

This provides a more robust filter for selecting pairs suitable for a
mean-reversion (pairs trading) strategy.
"""

import os
import sys
from datetime import datetime, timedelta
from itertools import combinations
import pandas as pd
import numpy as np
from loguru import logger
from statsmodels.tsa.stattools import coint
import statsmodels.api as sm
import warnings

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from src.trading.alpaca_client import AlpacaClient
except ImportError:
    logger.error("Could not import AlpacaClient. Make sure you are running from the project root.")
    sys.exit(1)

# --- Configuration ---
UNIVERSE = [
    "BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "ADA/USD", "AVAX/USD",
    "DOGE/USD", "DOT/USD", "LINK/USD", "MATIC/USD", "SHIB/USD",
    "LTC/USD", "BCH/USD", "UNI/USD", "TRX/USD", "NEAR/USD",
]
START_DATE = datetime.now() - timedelta(days=2 * 365) # 2 years
SIGNIFICANCE_LEVEL = 0.05
HALF_LIFE_MIN = 1   # Minimum half-life in days to be considered
HALF_LIFE_MAX = 100 # Maximum half-life in days to be considered

# Suppress harmless warnings
warnings.filterwarnings("ignore", category=FutureWarning)

def calculate_half_life(series: pd.Series) -> float:
    """
    Calculates the half-life of mean reversion for a time series.
    This is based on the Ornstein-Uhlenbeck process.
    """
    # Lag the series by 1 period
    lagged = series.shift(1).fillna(method='bfill')
    # Calculate the change in the series
    delta = series - lagged
    
    # Run a regression of the change against the lagged series
    # spread_t - spread_{t-1} = lambda * spread_{t-1} + error
    model = sm.OLS(delta, sm.add_constant(lagged))
    result = model.fit()
    
    # The coefficient of the lagged series is lambda
    lambda_ = result.params.iloc[1]
    
    # Half-life is -ln(2) / lambda
    # A negative lambda indicates mean reversion
    if lambda_ < 0:
        return -np.log(2) / lambda_
    else:
        return np.inf # No mean reversion

def find_cointegrated_pairs(client: AlpacaClient, universe: list[str]) -> pd.DataFrame:
    """
    Fetches data and finds cointegrated pairs, including hedge ratio and half-life.
    """
    logger.info(f"Fetching historical data for {len(universe)} assets since {START_DATE.date()}...")
    
    close_prices = {}
    for symbol in universe:
        try:
            bars = client.get_bars(symbol, timeframe="1Day", start_date=START_DATE)
            if not bars.empty:
                close_prices[symbol] = bars['close']
                logger.success(f"Successfully fetched {len(bars)} bars for {symbol}")
            else:
                logger.warning(f"No data returned for {symbol}")
        except Exception as e:
            logger.error(f"Could not fetch data for {symbol}: {e}")

    valid_symbols = list(close_prices.keys())
    if len(valid_symbols) < 2:
        logger.error("Not enough assets with valid data to find pairs. Exiting.")
        return pd.DataFrame()

    logger.info(f"Analyzing {len(valid_symbols)} assets with sufficient data.")
    
    df_prices = pd.DataFrame(close_prices)
    logger.info(f"Initial price data shape: {df_prices.shape}")

    n_pairs = len(list(combinations(valid_symbols, 2)))
    logger.info(f"Testing {n_pairs} unique pairs for cointegration and half-life...")
    
    results = []
    
    for sym1, sym2 in combinations(valid_symbols, 2):
        pair_df = df_prices[[sym1, sym2]].dropna()
        if len(pair_df) < 100:
            continue
            
        series1 = pair_df[sym1]
        series2 = pair_df[sym2]

        coint_test_result = coint(series1, series2)
        p_value = coint_test_result[1]
        
        if p_value < SIGNIFICANCE_LEVEL:
            # Cointegration test passed, now calculate hedge ratio and half-life
            model = sm.OLS(series1, sm.add_constant(series2)).fit()
            hedge_ratio = model.params.iloc[1]
            
            spread = series1 - hedge_ratio * series2
            half_life = calculate_half_life(spread)
            
            # Only consider pairs with a practical half-life
            if HALF_LIFE_MIN <= half_life <= HALF_LIFE_MAX:
                logger.success(
                    f"Found viable pair: ({sym1}, {sym2}), "
                    f"p-value: {p_value:.4f}, half-life: {half_life:.2f} days"
                )
                results.append({
                    "Symbol 1": sym1,
                    "Symbol 2": sym2,
                    "P-Value": p_value,
                    "Hedge Ratio": hedge_ratio,
                    "Half-Life (days)": half_life,
                })

    if not results:
        logger.warning("No viable cointegrated pairs found with a practical half-life.")
        return pd.DataFrame()

    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values(by="Half-Life (days)", ascending=True)
    
    return df_results


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(override=True)

    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")

    try:
        alpaca_client = AlpacaClient()
    except Exception as e:
        logger.error(f"Failed to initialize Alpaca Client: {e}")
        logger.error("Please ensure your ALPACA_API_KEY and ALPACA_SECRET_KEY are set in your .env file.")
        sys.exit(1)

    cointegrated_pairs_df = find_cointegrated_pairs(alpaca_client, UNIVERSE)

    if not cointegrated_pairs_df.empty:
        logger.info("--- Cointegration Analysis Summary ---")
        print("\nThe following pairs are viable for a mean-reversion strategy:")
        print(cointegrated_pairs_df.to_string(index=False))
        
        output_path = "cointegrated_pairs.json"
        cointegrated_pairs_df.to_json(output_path, orient="records", indent=2)
        logger.info(f"\nResults saved to {output_path}")
    else:
        logger.info("--- Cointegration Analysis Summary ---")
        logger.info("No statistically significant pairs with a practical half-life were found.")
