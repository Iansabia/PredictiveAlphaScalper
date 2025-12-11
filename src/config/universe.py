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

# TOP 20 LIQUID CRYPTO PAIRS (Alpaca Supported)
CRYPTO = [
    # Layer 1s
    'BTC/USD', 'ETH/USD', 'SOL/USD', 'AVAX/USD', 'DOGE/USD', 
    'DOT/USD', 'NEAR/USD', 'ALGO/USD', 'ATOM/USD',
    # DeFi / Oracle
    'LINK/USD', 'UNI/USD', 'AAVE/USD', 'CRV/USD', 'MKR/USD',
    # Layer 2s
    'MATIC/USD', 'OP/USD', 'ARB/USD',
    # Meme / Community (High Volatility)
    'DOGE/USD', 'SHIB/USD', 'LTC/USD', 'BCH/USD'
]

# OPTIONS UNIVERSE (High Liquidity Underlying)
OPTIONS = [
    'SPY', 'QQQ', 'IWM', 
    'NVDA', 'TSLA', 'AAPL', 'AMD', 'AMZN', 'META', 'GOOGL'
]
