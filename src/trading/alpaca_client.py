import os
from datetime import datetime, timedelta
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderStatus
from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame
import pandas as pd
from loguru import logger

class AlpacaClient:
    """Wrapper for Alpaca Trading and Data APIs."""

    def __init__(self):
        api_key = os.getenv('ALPACA_API_KEY')
        secret_key = os.getenv('ALPACA_SECRET_KEY')
        paper = os.getenv('ALPACA_PAPER', 'true').lower() == 'true'

        self.trading = TradingClient(api_key, secret_key, paper=paper)
        self.stock_data = StockHistoricalDataClient(api_key, secret_key)
        self.crypto_data = CryptoHistoricalDataClient(api_key, secret_key)
        self.paper = paper

        logger.info(f"Alpaca client initialized (paper={paper})")
    
    def get_account(self) -> dict:
        """Get account info."""
        account = self.trading.get_account()
        return {
            'equity': float(account.equity),
            'cash': float(account.cash),
            'buying_power': float(account.buying_power),
            'day_trade_count': account.daytrade_count,
        }
    
    def get_position(self, symbol: str) -> dict | None:
        """Get current position for symbol."""
        try:
            pos = self.trading.get_open_position(symbol)
            return {
                'symbol': pos.symbol,
                'qty': int(pos.qty),
                'side': 'long' if int(pos.qty) > 0 else 'short',
                'entry_price': float(pos.avg_entry_price),
                'current_price': float(pos.current_price),
                'unrealized_pnl': float(pos.unrealized_pl),
            }
        except Exception:
            return None
    
    def get_bars(
        self,
        symbol: str,
        timeframe: str = "1Min",
        limit: int = 200
    ) -> pd.DataFrame:
        """Get historical bars for stocks or crypto."""
        tf_map = {
            "1Min": TimeFrame.Minute,
            "5Min": TimeFrame(5, "Min"),
            "15Min": TimeFrame(15, "Min"),
            "1Hour": TimeFrame.Hour,
            "1Day": TimeFrame.Day,
        }

        # Detect if this is a crypto symbol (contains /)
        is_crypto = '/' in symbol

        if is_crypto:
            # Crypto request
            request = CryptoBarsRequest(
                symbol_or_symbols=[symbol],
                timeframe=tf_map.get(timeframe, TimeFrame.Minute),
                start=datetime.now() - timedelta(days=5),
                limit=limit
            )
            bars = self.crypto_data.get_crypto_bars(request)
        else:
            # Stock request
            request = StockBarsRequest(
                symbol_or_symbols=[symbol],
                timeframe=tf_map.get(timeframe, TimeFrame.Minute),
                start=datetime.now() - timedelta(days=5),
                limit=limit
            )
            bars = self.stock_data.get_stock_bars(request)

        df = bars.df

        # Remove symbol from MultiIndex if present and set timestamp as index
        if isinstance(df.index, pd.MultiIndex):
            df = df.reset_index(level='symbol', drop=True)

        # Standardize columns
        df.columns = [c.lower() for c in df.columns]

        # Ensure index is sorted DatetimeIndex
        df = df.sort_index()

        return df
    
    def submit_market_order(
        self,
        symbol: str,
        qty: float,  # Changed to float for crypto fractional shares
        side: str
    ) -> str:
        """Submit market order. Returns order ID."""
        # Crypto needs GTC or IOC, stocks use DAY
        is_crypto = '/' in symbol
        tif = TimeInForce.GTC if is_crypto else TimeInForce.DAY

        # Round qty for stocks, keep fractional for crypto
        if not is_crypto:
            qty = int(qty)

        request = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.BUY if side == 'buy' else OrderSide.SELL,
            time_in_force=tif
        )

        order = self.trading.submit_order(request)
        logger.info(f"Order submitted: {side} {qty} {symbol} -> {order.id}")
        return str(order.id)
    
    def close_position(self, symbol: str) -> str | None:
        """Close all shares of a position."""
        try:
            order = self.trading.close_position(symbol)
            logger.info(f"Position closed: {symbol} -> {order.id}")
            return str(order.id)
        except Exception as e:
            logger.error(f"Failed to close position: {e}")
            return None
    
    def get_order_status(self, order_id: str) -> str:
        """Get order status."""
        order = self.trading.get_order_by_id(order_id)
        return order.status.value