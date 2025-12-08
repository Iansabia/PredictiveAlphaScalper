"""
Kraken Futures Trading Client
Enables 24/7 crypto shorting via Kraken Futures (US-legal, regulated).
"""
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
import pandas as pd
from loguru import logger

try:
    from kraken.futures import Market, User
    KRAKEN_AVAILABLE = True
except ImportError:
    KRAKEN_AVAILABLE = False
    logger.warning("python-kraken-sdk not installed. Run: pip install python-kraken-sdk")


class KrakenFuturesClient:
    """
    Kraken Futures client for crypto perpetual trading (24/7, US-legal).

    Features:
    - Crypto perpetuals (BTCUSD, ETHUSD, etc.)
    - Up to 5x leverage
    - 24/7 trading
    - US-regulated and compliant
    - Demo environment for paper trading

    Usage:
        # Demo/Paper Trading
        client = KrakenFuturesClient(demo=True)

        # Live Trading
        client = KrakenFuturesClient(
            api_key="YOUR_KEY",
            api_secret="YOUR_SECRET",
            demo=False
        )
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        demo: bool = True
    ):
        if not KRAKEN_AVAILABLE:
            raise ImportError("python-kraken-sdk is required. Install with: pip install python-kraken-sdk")

        self.demo = demo

        # Initialize Market (public data) and User (private trading) clients
        try:
            self.market = Market(sandbox=demo)

            if api_key and api_secret:
                self.user = User(key=api_key, secret=api_secret, sandbox=demo)
                self.authenticated = True
            else:
                self.user = None
                self.authenticated = False
                logger.warning("No API keys provided. Read-only mode (market data only)")

            mode = "DEMO" if demo else "LIVE"
            logger.info(f"Kraken Futures client initialized ({mode}, authenticated={self.authenticated})")

        except Exception as e:
            logger.error(f"Failed to initialize Kraken client: {e}")
            raise

    def get_account(self) -> Dict[str, Any]:
        """
        Get account balance and margin info.

        Returns:
            {
                'equity': float,           # Total account value
                'buying_power': float,     # Available margin
                'used_margin': float,      # Margin in use
                'unrealized_pnl': float    # Floating P&L
            }
        """
        if not self.authenticated:
            logger.warning("Not authenticated. Returning zero balances.")
            return {
                'equity': 0.0,
                'buying_power': 0.0,
                'used_margin': 0.0,
                'unrealized_pnl': 0.0
            }

        try:
            accounts_data = self.user.get_wallets()

            if 'accounts' not in accounts_data:
                raise Exception(f"Unexpected API response: {accounts_data}")

            # Get main futures account
            main_account = accounts_data['accounts'].get('flex', {})

            equity = float(main_account.get('balanceValue', 0))
            available = float(main_account.get('availableMargin', 0))

            # Get open positions for unrealized PnL
            positions = self.user.get_open_positions()
            unrealized_pnl = 0.0

            if 'openPositions' in positions:
                for pos in positions['openPositions']:
                    unrealized_pnl += float(pos.get('unrealizedFunding', 0))

            return {
                'equity': equity,
                'buying_power': available,
                'used_margin': equity - available,
                'unrealized_pnl': unrealized_pnl
            }

        except Exception as e:
            logger.error(f"Failed to get Kraken account: {e}")
            return {
                'equity': 0.0,
                'buying_power': 0.0,
                'used_margin': 0.0,
                'unrealized_pnl': 0.0
            }

    def get_bars(
        self,
        symbol: str,
        timeframe: str = "1",
        limit: int = 200
    ) -> pd.DataFrame:
        """
        Get historical OHLCV data.

        Args:
            symbol: Kraken symbol (e.g., 'BTC/USD', 'ETH/USD')
            timeframe: Interval in minutes (1, 5, 15, 60, 240, 1440)
            limit: Number of bars (max ~700)

        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        try:
            # Convert symbol format (BTC/USD -> PF_BTCUSD)
            kraken_symbol = self._convert_symbol(symbol)

            # Convert timeframe to Kraken format
            kraken_timeframe = self._convert_timeframe(timeframe)

            # Get historical data
            response = self.market.get_ohlc(
                tick_type=kraken_symbol,
                resolution=kraken_timeframe
            )

            if 'candles' not in response:
                raise Exception(f"No candles in response: {response}")

            candles = response['candles']

            # Limit to requested number
            candles = candles[-limit:] if len(candles) > limit else candles

            # Build DataFrame
            df = pd.DataFrame(candles)

            # Rename columns to match our format
            df = df.rename(columns={
                'time': 'timestamp',
                'open': 'open',
                'high': 'high',
                'low': 'low',
                'close': 'close',
                'volume': 'volume'
            })

            # Convert timestamp (ms) to datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

            # Ensure numeric types
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')

            return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']].reset_index(drop=True)

        except Exception as e:
            logger.error(f"Failed to get Kraken bars for {symbol}: {e}")
            return pd.DataFrame()

    def get_latest_trade(self, symbol: str) -> Optional[float]:
        """Get last traded price."""
        try:
            kraken_symbol = self._convert_symbol(symbol)

            ticker = self.market.get_ticker(kraken_symbol)

            if 'tickers' in ticker and len(ticker['tickers']) > 0:
                return float(ticker['tickers'][0]['last'])

            return None

        except Exception as e:
            logger.error(f"Failed to get Kraken price for {symbol}: {e}")
            return None

    def get_latest_quote(self, symbol: str) -> Optional[Dict[str, float]]:
        """Get current bid/ask quotes."""
        try:
            kraken_symbol = self._convert_symbol(symbol)

            orderbook = self.market.get_orderbook(kraken_symbol)

            if 'orderBook' not in orderbook:
                return None

            ob = orderbook['orderBook']

            # Get best bid/ask
            bid = float(ob['bids'][0][0]) if ob.get('bids') else 0
            ask = float(ob['asks'][0][0]) if ob.get('asks') else 0
            bid_size = float(ob['bids'][0][1]) if ob.get('bids') else 0
            ask_size = float(ob['asks'][0][1]) if ob.get('asks') else 0

            return {
                'bid': bid,
                'ask': ask,
                'bid_size': bid_size,
                'ask_size': ask_size
            }

        except Exception as e:
            logger.error(f"Failed to get Kraken quote for {symbol}: {e}")
            return None

    def submit_market_order(
        self,
        symbol: str,
        qty: float,
        side: str
    ) -> Optional[str]:
        """
        Submit market order for perpetual contract.

        Args:
            symbol: Crypto symbol (e.g., 'BTC/USD', 'ETH/USD')
            qty: Quantity in contracts (Kraken uses contract sizing)
            side: 'buy' (long) or 'sell' (short)

        Returns:
            Order ID if successful, None otherwise
        """
        if not self.authenticated:
            logger.error("Cannot submit orders - not authenticated")
            return None

        try:
            kraken_symbol = self._convert_symbol(symbol)

            # Kraken uses 'buy' and 'sell'
            kraken_side = side.lower()

            # Submit market order
            response = self.user.send_order(
                orderType='mkt',
                side=kraken_side,
                size=int(qty),  # Kraken expects integer contracts
                symbol=kraken_symbol
            )

            if 'sendStatus' in response and response['sendStatus'].get('status') == 'placed':
                order_id = response['sendStatus'].get('order_id', 'unknown')
                logger.info(f"Kraken order placed: {side.upper()} {qty} {kraken_symbol} (ID: {order_id})")
                return order_id
            else:
                error = response.get('error', 'Unknown error')
                raise Exception(f"Order rejected: {error}")

        except Exception as e:
            logger.error(f"Failed to place Kraken order: {e}")
            return None

    def get_position(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Get current position for a symbol.

        Returns:
            {
                'symbol': str,
                'side': 'long' or 'short',
                'qty': float,
                'entry_price': float,
                'unrealized_pnl': float
            }
            or None if no position
        """
        if not self.authenticated:
            return None

        try:
            kraken_symbol = self._convert_symbol(symbol)

            positions = self.user.get_open_positions()

            if 'openPositions' not in positions:
                return None

            for pos in positions['openPositions']:
                if pos['symbol'] == kraken_symbol:
                    size = float(pos['size'])

                    if size == 0:
                        continue

                    # Determine side
                    side = 'long' if size > 0 else 'short'

                    return {
                        'symbol': symbol,
                        'side': side,
                        'qty': abs(size),
                        'entry_price': float(pos.get('fillPrice', 0)),
                        'unrealized_pnl': float(pos.get('unrealizedFunding', 0))
                    }

            return None

        except Exception as e:
            logger.error(f"Failed to get Kraken position for {symbol}: {e}")
            return None

    def get_all_positions(self) -> List[Dict[str, Any]]:
        """Get all open positions."""
        if not self.authenticated:
            return []

        try:
            positions = self.user.get_open_positions()

            if 'openPositions' not in positions:
                return []

            result = []
            for pos in positions['openPositions']:
                size = float(pos['size'])

                if size == 0:
                    continue

                symbol = self._convert_symbol_back(pos['symbol'])
                side = 'long' if size > 0 else 'short'

                result.append({
                    'symbol': symbol,
                    'side': side,
                    'qty': abs(size),
                    'entry_price': float(pos.get('fillPrice', 0)),
                    'unrealized_pnl': float(pos.get('unrealizedFunding', 0))
                })

            return result

        except Exception as e:
            logger.error(f"Failed to get Kraken positions: {e}")
            return []

    def close_position(
        self,
        symbol: str,
        qty: Optional[float] = None
    ) -> Optional[str]:
        """
        Close position (or partial close).

        Args:
            symbol: Symbol to close
            qty: Quantity to close (None = close all)

        Returns:
            Order ID if successful
        """
        try:
            # Get current position to determine side
            position = self.get_position(symbol)
            if not position:
                logger.warning(f"No Kraken position to close for {symbol}")
                return None

            # Closing a long = sell, closing a short = buy
            close_side = 'sell' if position['side'] == 'long' else 'buy'
            close_qty = qty or position['qty']

            return self.submit_market_order(symbol, close_qty, close_side)

        except Exception as e:
            logger.error(f"Failed to close Kraken position: {e}")
            return None

    def _convert_symbol(self, symbol: str) -> str:
        """
        Convert Alpaca format (BTC/USD) to Kraken Futures format (PF_BTCUSD).

        Examples:
            BTC/USD -> PF_BTCUSD
            ETH/USD -> PF_ETHUSD
            PF_BTCUSD -> PF_BTCUSD (passthrough)
        """
        if symbol.startswith('PF_'):
            return symbol  # Already in Kraken format

        if '/' in symbol:
            base, quote = symbol.split('/')
            return f"PF_{base}{quote}"

        return symbol

    def _convert_symbol_back(self, kraken_symbol: str) -> str:
        """
        Convert Kraken format (PF_BTCUSD) back to Alpaca format (BTC/USD).
        """
        if kraken_symbol.startswith('PF_'):
            pair = kraken_symbol[3:]  # Remove 'PF_'
            # Assume 3-letter base (BTC, ETH) and 3-letter quote (USD)
            if len(pair) >= 6:
                base = pair[:3]
                quote = pair[3:]
                return f"{base}/{quote}"

        return kraken_symbol

    def _convert_timeframe(self, timeframe: str) -> str:
        """
        Convert Alpaca timeframe (1Min, 5Min) to Kraken format (1m, 5m).

        Kraken supports: 1m, 5m, 15m, 30m, 1h, 4h, 12h, 1d, 1w
        """
        tf_map = {
            '1': '1m',
            '1Min': '1m',
            '5': '5m',
            '5Min': '5m',
            '15': '15m',
            '15Min': '15m',
            '30': '30m',
            '30Min': '30m',
            '60': '1h',
            '1Hour': '1h',
            '240': '4h',
            '4Hour': '4h',
            '1Day': '1d',
            'D': '1d'
        }

        return tf_map.get(timeframe, '1m')  # Default to 1m

    def set_leverage(self, symbol: str, leverage: int = 2) -> bool:
        """
        Set leverage for a symbol (1-5x on Kraken).

        Note: Kraken Futures uses account-level leverage, not per-symbol.
        This method is here for API compatibility but may not work as expected.
        """
        logger.warning(f"Kraken uses account-level leverage. Cannot set per-symbol leverage for {symbol}")
        # Kraken doesn't support per-symbol leverage via API easily
        # It's managed at account level in UI
        return False
