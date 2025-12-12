"""
INSTITUTIONAL ASSET UNIVERSE
Centralized configuration for all trading models.
"""

# TOP 50 LIQUID US STOCKS (High Volume, Tight Spreads)
STOCKS = [
    # Mega Cap Tech (Mag 7)
    'NVDA', 'AAPL', 'MSFT', 'AMZN', 'GOOGL', 'META', 'TSLA',
    # Semiconductors
    'AMD', 'AVGO', 'MU', 'INTC', 'QCOM', 'ARM', 'TSM',
    # FinTech & Finance
    'JPM', 'BAC', 'GS', 'V', 'MA', 'PYPL', 'COIN', 'HOOD',
    # Enterprise & SaaS
    'CRM', 'ORCL', 'ADBE', 'NOW', 'IBM', 'PLTR', 'SNOW',
    # Consumer & Retail
    'NFLX', 'DIS', 'NKE', 'SBUX', 'WMT', 'COST', 'KO',
    # EV & Auto
    'RIVN', 'F', 'GM',
    # Indices/ETFs (For hedging/correlation)
    'SPY', 'QQQ', 'IWM', 'TLT', 'GLD'
]

# TOP LIQUID CRYPTO PAIRS (Alpaca Supported - USD pairs only for simplicity)
# Sorted by typical liquidity/volume
CRYPTO = [
    # Tier 1: Highest Liquidity (BTC, ETH) - Always trade
    'BTC/USD', 'ETH/USD',

    # Tier 2: Major Alts - High volume, good spreads
    'SOL/USD', 'XRP/USD', 'DOGE/USD', 'LTC/USD', 'AVAX/USD', 'LINK/USD',

    # Tier 3: Mid-cap with decent volume
    'DOT/USD', 'BCH/USD', 'UNI/USD', 'AAVE/USD', 'SHIB/USD',

    # Tier 4: Smaller but tradable
    'CRV/USD', 'GRT/USD', 'BAT/USD', 'SUSHI/USD', 'XTZ/USD', 'YFI/USD',

    # Tier 5: Meme/Speculative (Higher volatility, wider spreads)
    'PEPE/USD', 'TRUMP/USD'
]

# Subset for HFT (most liquid only - tighter spreads matter)
CRYPTO_HFT = [
    'BTC/USD', 'ETH/USD', 'SOL/USD', 'XRP/USD', 'DOGE/USD',
    'LTC/USD', 'AVAX/USD', 'LINK/USD', 'DOT/USD', 'BCH/USD'
]

# Subset for Swing (can handle wider spreads, want volatility)
CRYPTO_SWING = [
    'BTC/USD', 'ETH/USD', 'SOL/USD', 'AVAX/USD', 'LINK/USD',
    'DOT/USD', 'UNI/USD', 'AAVE/USD', 'SHIB/USD', 'PEPE/USD'
]

# OPTIONS UNIVERSE (High Liquidity Underlying)
OPTIONS = [
    'SPY', 'QQQ', 'IWM', 
    'NVDA', 'TSLA', 'AAPL', 'AMD', 'AMZN', 'META', 'GOOGL'
]
