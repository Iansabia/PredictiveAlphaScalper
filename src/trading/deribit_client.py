"""
Deribit Trading Client - Options and Perpetuals for Crypto
Best liquidity for BTC/ETH options. Enables volatility surface arbitrage.

Features:
- BTC/ETH Options trading
- Perpetual futures (funding rate arbitrage)
- Real-time IV surface data
- DVOL (crypto VIX) streaming
- WebSocket + REST support

Note: US users need VPN or offshore entity for access.

Author: PredictiveAlpha Team
"""

import os
import json
import time
import asyncio
import hashlib
import hmac
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Callable, Tuple
from dataclasses import dataclass
from enum import Enum
from collections import defaultdict
import pandas as pd
import numpy as np
from loguru import logger

try:
    import websockets
    WEBSOCKETS_AVAILABLE = True
except ImportError:
    WEBSOCKETS_AVAILABLE = False
    logger.warning("websockets not installed. Run: pip install websockets")

try:
    import aiohttp
    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False
    logger.warning("aiohttp not installed. Run: pip install aiohttp")


class DeribitEnvironment(Enum):
    """Deribit API environments"""
    MAINNET = "wss://www.deribit.com/ws/api/v2"
    TESTNET = "wss://test.deribit.com/ws/api/v2"
    MAINNET_REST = "https://www.deribit.com/api/v2"
    TESTNET_REST = "https://test.deribit.com/api/v2"


@dataclass
class OptionContract:
    """Option contract data"""
    instrument_name: str
    underlying: str  # BTC, ETH
    strike: float
    expiration: datetime
    option_type: str  # 'call' or 'put'
    bid: float
    ask: float
    mark_price: float
    mark_iv: float  # Implied volatility %
    delta: float
    gamma: float
    vega: float
    theta: float
    open_interest: float
    volume_24h: float
    timestamp: datetime


@dataclass
class PerpetualData:
    """Perpetual futures data"""
    instrument_name: str
    underlying: str
    mark_price: float
    index_price: float
    funding_rate: float  # 8-hour funding rate
    funding_8h: float  # Annualized funding
    open_interest: float
    volume_24h: float
    timestamp: datetime


@dataclass
class DVOLData:
    """DVOL (Deribit Volatility Index) data"""
    underlying: str  # BTC or ETH
    value: float  # Current DVOL
    change_24h: float  # % change
    timestamp: datetime


@dataclass
class IVSurface:
    """Implied Volatility Surface data"""
    underlying: str
    strikes: List[float]
    expirations: List[datetime]
    ivs: np.ndarray  # 2D array [strikes x expirations]
    timestamp: datetime


class DeribitClient:
    """
    Deribit API client for crypto options and perpetuals trading.

    Supports both WebSocket (real-time) and REST (historical) APIs.

    Usage:
        # Testnet (paper trading)
        client = DeribitClient(testnet=True)

        # Mainnet (live trading)
        client = DeribitClient(
            api_key="YOUR_KEY",
            api_secret="YOUR_SECRET",
            testnet=False
        )

        # Get IV surface
        await client.connect()
        surface = await client.get_iv_surface("BTC")

        # Get DVOL
        dvol = await client.get_dvol("BTC")
    """

    # Supported assets
    SUPPORTED_UNDERLYINGS = ["BTC", "ETH"]

    # Standard option expirations (Deribit uses daily, weekly, monthly, quarterly)
    EXPIRATION_TYPES = ["daily", "weekly", "monthly", "quarterly"]

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        testnet: bool = True,
        auto_reconnect: bool = True
    ):
        if not WEBSOCKETS_AVAILABLE:
            raise ImportError("websockets is required. Install with: pip install websockets")
        if not AIOHTTP_AVAILABLE:
            raise ImportError("aiohttp is required. Install with: pip install aiohttp")

        self.api_key = api_key or os.getenv("DERIBIT_API_KEY")
        self.api_secret = api_secret or os.getenv("DERIBIT_API_SECRET")
        self.testnet = testnet
        self.auto_reconnect = auto_reconnect

        # WebSocket state
        self.ws: Optional[websockets.WebSocketClientProtocol] = None
        self.ws_connected = False
        self.authenticated = False
        self.access_token: Optional[str] = None
        self.refresh_token: Optional[str] = None

        # Request tracking
        self._request_id = 0
        self._pending_requests: Dict[int, asyncio.Future] = {}

        # Subscription callbacks
        self._subscriptions: Dict[str, List[Callable]] = defaultdict(list)

        # Data cache
        self._option_cache: Dict[str, OptionContract] = {}
        self._perpetual_cache: Dict[str, PerpetualData] = {}
        self._dvol_cache: Dict[str, DVOLData] = {}

        # URLs
        self.ws_url = DeribitEnvironment.TESTNET.value if testnet else DeribitEnvironment.MAINNET.value
        self.rest_url = DeribitEnvironment.TESTNET_REST.value if testnet else DeribitEnvironment.MAINNET_REST.value

        mode = "TESTNET" if testnet else "MAINNET"
        logger.info(f"Deribit client initialized ({mode})")

    # ========== Connection Management ==========

    async def connect(self) -> bool:
        """
        Connect to Deribit WebSocket API.

        Returns:
            True if connected successfully
        """
        try:
            self.ws = await websockets.connect(self.ws_url)
            self.ws_connected = True

            # Start message handler
            asyncio.create_task(self._message_handler())

            # Authenticate if credentials provided
            if self.api_key and self.api_secret:
                self.authenticated = await self._authenticate()
                if not self.authenticated:
                    logger.warning("Authentication failed. Read-only mode.")

            logger.info(f"Connected to Deribit (authenticated={self.authenticated})")
            return True

        except Exception as e:
            logger.error(f"Failed to connect to Deribit: {e}")
            return False

    async def disconnect(self):
        """Disconnect from WebSocket"""
        if self.ws:
            await self.ws.close()
            self.ws_connected = False
            self.authenticated = False
            logger.info("Disconnected from Deribit")

    async def _authenticate(self) -> bool:
        """Authenticate with API credentials"""
        try:
            response = await self._call(
                "public/auth",
                {
                    "grant_type": "client_credentials",
                    "client_id": self.api_key,
                    "client_secret": self.api_secret
                }
            )

            if "result" in response:
                self.access_token = response["result"]["access_token"]
                self.refresh_token = response["result"]["refresh_token"]
                return True

            return False

        except Exception as e:
            logger.error(f"Authentication failed: {e}")
            return False

    async def _message_handler(self):
        """Handle incoming WebSocket messages"""
        try:
            async for message in self.ws:
                data = json.loads(message)

                # Handle RPC responses
                if "id" in data:
                    request_id = data["id"]
                    if request_id in self._pending_requests:
                        future = self._pending_requests.pop(request_id)
                        future.set_result(data)

                # Handle subscription notifications
                elif "method" in data and data["method"] == "subscription":
                    channel = data["params"]["channel"]
                    payload = data["params"]["data"]

                    # Call registered callbacks
                    for callback in self._subscriptions.get(channel, []):
                        try:
                            await callback(payload)
                        except Exception as e:
                            logger.error(f"Subscription callback error: {e}")

        except websockets.exceptions.ConnectionClosed:
            logger.warning("WebSocket connection closed")
            self.ws_connected = False

            if self.auto_reconnect:
                logger.info("Attempting reconnect...")
                await asyncio.sleep(5)
                await self.connect()
        except Exception as e:
            logger.error(f"Message handler error: {e}")

    async def _call(self, method: str, params: Optional[Dict] = None) -> Dict:
        """
        Make JSON-RPC call to Deribit.

        Args:
            method: API method (e.g., "public/get_instruments")
            params: Method parameters

        Returns:
            API response dict
        """
        if not self.ws_connected:
            raise ConnectionError("Not connected to Deribit")

        self._request_id += 1
        request_id = self._request_id

        request = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params or {}
        }

        # Create future for response
        future = asyncio.get_event_loop().create_future()
        self._pending_requests[request_id] = future

        # Send request
        await self.ws.send(json.dumps(request))

        # Wait for response with timeout
        try:
            response = await asyncio.wait_for(future, timeout=10.0)

            if "error" in response:
                raise Exception(f"Deribit error: {response['error']}")

            return response

        except asyncio.TimeoutError:
            self._pending_requests.pop(request_id, None)
            raise TimeoutError(f"Request {method} timed out")

    # ========== Market Data - Options ==========

    async def get_instruments(
        self,
        underlying: str = "BTC",
        kind: str = "option",
        expired: bool = False
    ) -> List[Dict]:
        """
        Get list of available instruments.

        Args:
            underlying: BTC or ETH
            kind: 'option', 'future', or 'spot'
            expired: Include expired instruments

        Returns:
            List of instrument data
        """
        response = await self._call(
            "public/get_instruments",
            {
                "currency": underlying,
                "kind": kind,
                "expired": expired
            }
        )
        return response.get("result", [])

    async def get_option_chain(
        self,
        underlying: str = "BTC",
        expiration: Optional[datetime] = None
    ) -> List[OptionContract]:
        """
        Get full option chain for an underlying.

        Args:
            underlying: BTC or ETH
            expiration: Optional specific expiration to filter

        Returns:
            List of OptionContract objects
        """
        instruments = await self.get_instruments(underlying, kind="option")

        contracts = []

        for inst in instruments:
            # Parse instrument name (e.g., "BTC-27DEC24-100000-C")
            name = inst["instrument_name"]
            parts = name.split("-")

            if len(parts) != 4:
                continue

            exp_str = parts[1]  # e.g., "27DEC24"
            strike = float(parts[2])
            opt_type = "call" if parts[3] == "C" else "put"

            # Parse expiration
            try:
                exp_date = datetime.strptime(exp_str, "%d%b%y")
            except ValueError:
                continue

            # Filter by expiration if specified
            if expiration and exp_date.date() != expiration.date():
                continue

            # Get ticker data for pricing
            try:
                ticker = await self.get_ticker(name)
            except Exception:
                continue

            contract = OptionContract(
                instrument_name=name,
                underlying=underlying,
                strike=strike,
                expiration=exp_date,
                option_type=opt_type,
                bid=ticker.get("best_bid_price", 0) or 0,
                ask=ticker.get("best_ask_price", 0) or 0,
                mark_price=ticker.get("mark_price", 0),
                mark_iv=ticker.get("mark_iv", 0),
                delta=ticker.get("greeks", {}).get("delta", 0) or 0,
                gamma=ticker.get("greeks", {}).get("gamma", 0) or 0,
                vega=ticker.get("greeks", {}).get("vega", 0) or 0,
                theta=ticker.get("greeks", {}).get("theta", 0) or 0,
                open_interest=ticker.get("open_interest", 0),
                volume_24h=ticker.get("stats", {}).get("volume", 0) or 0,
                timestamp=datetime.now()
            )
            contracts.append(contract)

        return contracts

    async def get_ticker(self, instrument_name: str) -> Dict:
        """Get ticker data for an instrument"""
        response = await self._call(
            "public/ticker",
            {"instrument_name": instrument_name}
        )
        return response.get("result", {})

    async def get_iv_surface(
        self,
        underlying: str = "BTC",
        num_strikes: int = 10,
        num_expirations: int = 5
    ) -> IVSurface:
        """
        Build implied volatility surface from option chain.

        Args:
            underlying: BTC or ETH
            num_strikes: Number of strikes around ATM
            num_expirations: Number of nearest expirations

        Returns:
            IVSurface object with IV grid
        """
        # Get index price for ATM reference
        index = await self.get_index_price(underlying)
        atm_price = index.get("index_price", 50000)

        # Get all options
        instruments = await self.get_instruments(underlying, kind="option")

        # Collect unique expirations and strikes
        expirations_set = set()
        strikes_set = set()

        for inst in instruments:
            name = inst["instrument_name"]
            parts = name.split("-")
            if len(parts) != 4:
                continue

            try:
                exp_date = datetime.strptime(parts[1], "%d%b%y")
                strike = float(parts[2])

                # Filter strikes near ATM (within 50%)
                if 0.5 * atm_price <= strike <= 1.5 * atm_price:
                    expirations_set.add(exp_date)
                    strikes_set.add(strike)
            except ValueError:
                continue

        # Sort and limit
        expirations = sorted(expirations_set)[:num_expirations]
        strikes = sorted(strikes_set)

        # Select strikes around ATM
        atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - atm_price))
        start_idx = max(0, atm_idx - num_strikes // 2)
        end_idx = min(len(strikes), start_idx + num_strikes)
        strikes = strikes[start_idx:end_idx]

        # Build IV matrix
        iv_matrix = np.zeros((len(strikes), len(expirations)))

        for i, strike in enumerate(strikes):
            for j, exp in enumerate(expirations):
                # Find call option at this strike/expiration
                exp_str = exp.strftime("%d%b%y").upper()
                inst_name = f"{underlying}-{exp_str}-{int(strike)}-C"

                try:
                    ticker = await self.get_ticker(inst_name)
                    iv_matrix[i, j] = ticker.get("mark_iv", 0) or 0
                except Exception:
                    iv_matrix[i, j] = 0

        return IVSurface(
            underlying=underlying,
            strikes=strikes,
            expirations=expirations,
            ivs=iv_matrix,
            timestamp=datetime.now()
        )

    # ========== Market Data - Perpetuals ==========

    async def get_perpetual_data(self, underlying: str = "BTC") -> PerpetualData:
        """
        Get perpetual futures data including funding rate.

        Args:
            underlying: BTC or ETH

        Returns:
            PerpetualData object
        """
        instrument = f"{underlying}-PERPETUAL"

        # Get ticker
        ticker = await self.get_ticker(instrument)

        # Get funding rate
        funding = await self.get_funding_rate(underlying)

        return PerpetualData(
            instrument_name=instrument,
            underlying=underlying,
            mark_price=ticker.get("mark_price", 0),
            index_price=ticker.get("index_price", 0),
            funding_rate=funding.get("current_funding", 0),
            funding_8h=funding.get("current_funding", 0) * 3 * 365 * 100,  # Annualized %
            open_interest=ticker.get("open_interest", 0),
            volume_24h=ticker.get("stats", {}).get("volume", 0) or 0,
            timestamp=datetime.now()
        )

    async def get_funding_rate(self, underlying: str = "BTC") -> Dict:
        """Get current and historical funding rate"""
        instrument = f"{underlying}-PERPETUAL"

        response = await self._call(
            "public/get_funding_rate_value",
            {
                "instrument_name": instrument,
                "start_timestamp": int((datetime.now() - timedelta(hours=8)).timestamp() * 1000),
                "end_timestamp": int(datetime.now().timestamp() * 1000)
            }
        )

        # Also get current funding
        ticker = await self.get_ticker(instrument)

        return {
            "instrument": instrument,
            "current_funding": ticker.get("current_funding", 0),
            "funding_8h": ticker.get("funding_8h", 0),
            "historical": response.get("result", [])
        }

    async def get_funding_rate_history(
        self,
        underlying: str = "BTC",
        days: int = 30
    ) -> pd.DataFrame:
        """
        Get historical funding rates.

        Args:
            underlying: BTC or ETH
            days: Number of days of history

        Returns:
            DataFrame with funding rate history
        """
        instrument = f"{underlying}-PERPETUAL"

        end_ts = int(datetime.now().timestamp() * 1000)
        start_ts = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)

        response = await self._call(
            "public/get_funding_rate_history",
            {
                "instrument_name": instrument,
                "start_timestamp": start_ts,
                "end_timestamp": end_ts
            }
        )

        data = response.get("result", [])

        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.rename(columns={"interest_8h": "funding_rate"})

        return df[["timestamp", "funding_rate", "index_price"]]

    # ========== DVOL (Crypto VIX) ==========

    async def get_dvol(self, underlying: str = "BTC") -> DVOLData:
        """
        Get DVOL (Deribit Volatility Index) - the crypto equivalent of VIX.

        DVOL represents 30-day implied volatility derived from option prices.

        Args:
            underlying: BTC or ETH

        Returns:
            DVOLData object
        """
        index_name = f"{underlying}_DVOL"

        response = await self._call(
            "public/get_index_price",
            {"index_name": index_name}
        )

        result = response.get("result", {})
        current_dvol = result.get("index_price", 0)

        # Get 24h change from historical data
        try:
            history = await self._call(
                "public/get_tradingview_chart_data",
                {
                    "instrument_name": f"{underlying}DVOL",
                    "start_timestamp": int((datetime.now() - timedelta(days=1)).timestamp() * 1000),
                    "end_timestamp": int(datetime.now().timestamp() * 1000),
                    "resolution": "1D"
                }
            )

            hist_data = history.get("result", {})
            if hist_data.get("close") and len(hist_data["close"]) > 0:
                prev_close = hist_data["close"][0]
                change_24h = ((current_dvol - prev_close) / prev_close) * 100 if prev_close > 0 else 0
            else:
                change_24h = 0
        except Exception:
            change_24h = 0

        return DVOLData(
            underlying=underlying,
            value=current_dvol,
            change_24h=change_24h,
            timestamp=datetime.now()
        )

    async def get_dvol_history(
        self,
        underlying: str = "BTC",
        days: int = 30
    ) -> pd.DataFrame:
        """
        Get historical DVOL data.

        Args:
            underlying: BTC or ETH
            days: Number of days

        Returns:
            DataFrame with DVOL history
        """
        response = await self._call(
            "public/get_tradingview_chart_data",
            {
                "instrument_name": f"{underlying}DVOL",
                "start_timestamp": int((datetime.now() - timedelta(days=days)).timestamp() * 1000),
                "end_timestamp": int(datetime.now().timestamp() * 1000),
                "resolution": "1D"
            }
        )

        result = response.get("result", {})

        if not result.get("ticks"):
            return pd.DataFrame()

        df = pd.DataFrame({
            "timestamp": pd.to_datetime(result["ticks"], unit="ms"),
            "open": result.get("open", []),
            "high": result.get("high", []),
            "low": result.get("low", []),
            "close": result.get("close", []),
            "volume": result.get("volume", [])
        })

        return df

    # ========== Index/Spot Price ==========

    async def get_index_price(self, underlying: str = "BTC") -> Dict:
        """Get current index (spot) price"""
        response = await self._call(
            "public/get_index_price",
            {"index_name": f"{underlying.lower()}_usd"}
        )
        return response.get("result", {})

    async def get_historical_bars(
        self,
        underlying: str = "BTC",
        resolution: str = "1D",
        days: int = 365
    ) -> pd.DataFrame:
        """
        Get historical price bars for GARCH model fitting.

        Args:
            underlying: BTC or ETH
            resolution: Timeframe (1, 5, 15, 30, 60, 180, 360, 1D)
            days: Number of days of history

        Returns:
            DataFrame with OHLCV data
        """
        instrument = f"{underlying}-PERPETUAL"

        response = await self._call(
            "public/get_tradingview_chart_data",
            {
                "instrument_name": instrument,
                "start_timestamp": int((datetime.now() - timedelta(days=days)).timestamp() * 1000),
                "end_timestamp": int(datetime.now().timestamp() * 1000),
                "resolution": resolution
            }
        )

        result = response.get("result", {})

        if not result.get("ticks"):
            return pd.DataFrame()

        df = pd.DataFrame({
            "timestamp": pd.to_datetime(result["ticks"], unit="ms"),
            "open": result.get("open", []),
            "high": result.get("high", []),
            "low": result.get("low", []),
            "close": result.get("close", []),
            "volume": result.get("volume", [])
        })

        return df

    # ========== Subscriptions (Real-time Data) ==========

    async def subscribe_ticker(
        self,
        instrument: str,
        callback: Callable
    ):
        """
        Subscribe to real-time ticker updates.

        Args:
            instrument: Instrument name (e.g., "BTC-PERPETUAL")
            callback: Async function called with ticker data
        """
        channel = f"ticker.{instrument}.100ms"

        self._subscriptions[channel].append(callback)

        await self._call(
            "public/subscribe",
            {"channels": [channel]}
        )

        logger.info(f"Subscribed to {channel}")

    async def subscribe_dvol(
        self,
        underlying: str,
        callback: Callable
    ):
        """Subscribe to DVOL updates"""
        channel = f"deribit_volatility_index.{underlying.lower()}_usd"

        self._subscriptions[channel].append(callback)

        await self._call(
            "public/subscribe",
            {"channels": [channel]}
        )

        logger.info(f"Subscribed to DVOL for {underlying}")

    async def subscribe_orderbook(
        self,
        instrument: str,
        callback: Callable,
        depth: int = 10
    ):
        """Subscribe to orderbook updates"""
        channel = f"book.{instrument}.{depth}.100ms"

        self._subscriptions[channel].append(callback)

        await self._call(
            "public/subscribe",
            {"channels": [channel]}
        )

        logger.info(f"Subscribed to orderbook for {instrument}")

    # ========== Trading (Requires Authentication) ==========

    async def get_account_summary(self, underlying: str = "BTC") -> Dict:
        """Get account summary including margin and positions"""
        if not self.authenticated:
            logger.warning("Not authenticated. Cannot get account summary.")
            return {}

        response = await self._call(
            "private/get_account_summary",
            {
                "currency": underlying,
                "extended": True
            }
        )
        return response.get("result", {})

    async def get_positions(self, underlying: str = "BTC") -> List[Dict]:
        """Get all positions for a currency"""
        if not self.authenticated:
            return []

        response = await self._call(
            "private/get_positions",
            {"currency": underlying}
        )
        return response.get("result", [])

    async def check_liquidity(self, instrument: str, size: float, side: str) -> Tuple[bool, float, str]:
        """
        Check if there's enough liquidity to trade an instrument.

        Args:
            instrument: Instrument name (e.g., 'ETH-26DEC25-3100-P')
            size: Number of contracts to trade
            side: 'buy' or 'sell'

        Returns:
            Tuple of (has_liquidity, available_size, reason)
        """
        try:
            # Get order book
            response = await self._call('public/get_order_book', {
                'instrument_name': instrument,
                'depth': 10
            })
            result = response.get('result', {})

            # Check the relevant side
            if side == 'buy':
                # We need asks (sellers)
                orders = result.get('asks', [])
                side_name = 'asks'
            else:
                # We need bids (buyers)
                orders = result.get('bids', [])
                side_name = 'bids'

            if not orders:
                return False, 0.0, f"No {side_name} in order book"

            # Calculate total available liquidity
            total_available = sum(order[1] for order in orders)  # [price, size]

            # Check if enough liquidity
            if total_available < size:
                return False, total_available, f"Only {total_available:.1f} contracts available (need {size})"

            # Check spread (wide spread = poor liquidity)
            best_bid = result.get('best_bid_price', 0)
            best_ask = result.get('best_ask_price', 0)

            if best_bid and best_ask:
                spread_pct = (best_ask - best_bid) / best_bid * 100 if best_bid > 0 else 100
                if spread_pct > 5:  # More than 5% spread is bad liquidity
                    return False, total_available, f"Spread too wide: {spread_pct:.1f}%"

            return True, total_available, "OK"

        except Exception as e:
            logger.warning(f"Liquidity check failed for {instrument}: {e}")
            return False, 0.0, f"Error: {e}"

    async def place_order(
        self,
        instrument: str,
        side: str,
        amount: float,
        order_type: str = "market",
        price: Optional[float] = None,
        reduce_only: bool = False,
        post_only: bool = False
    ) -> Dict:
        """
        Place an order.

        Args:
            instrument: Instrument name
            side: 'buy' or 'sell'
            amount: Order size
            order_type: 'market', 'limit', 'stop_market', 'stop_limit'
            price: Limit price (required for limit orders)
            reduce_only: Only reduce position
            post_only: Only maker orders

        Returns:
            Order response
        """
        if not self.authenticated:
            raise Exception("Not authenticated. Cannot place orders.")

        params = {
            "instrument_name": instrument,
            "amount": amount,
            "type": order_type,
            "reduce_only": reduce_only,
            "post_only": post_only
        }

        if order_type in ["limit", "stop_limit"] and price:
            params["price"] = price

        method = f"private/{side}"

        response = await self._call(method, params)

        result = response.get("result", {})

        if "order" in result:
            order = result["order"]
            logger.info(f"Order placed: {side.upper()} {amount} {instrument} @ {order.get('price', 'market')}")

        return result

    async def cancel_order(self, order_id: str) -> Dict:
        """Cancel an order by ID"""
        if not self.authenticated:
            raise Exception("Not authenticated")

        response = await self._call(
            "private/cancel",
            {"order_id": order_id}
        )
        return response.get("result", {})

    async def close_position(
        self,
        instrument: str,
        order_type: str = "market"
    ) -> Dict:
        """Close a position"""
        if not self.authenticated:
            raise Exception("Not authenticated")

        response = await self._call(
            "private/close_position",
            {
                "instrument_name": instrument,
                "type": order_type
            }
        )
        return response.get("result", {})

    # ========== Utility Methods ==========

    def is_connected(self) -> bool:
        """Check if WebSocket is connected"""
        return self.ws_connected

    def is_authenticated(self) -> bool:
        """Check if client is authenticated"""
        return self.authenticated

    async def health_check(self) -> bool:
        """Check API connectivity"""
        try:
            response = await self._call("public/test", {})
            return "result" in response
        except Exception:
            return False


# Convenience functions for quick data access
async def get_btc_dvol() -> float:
    """Quick function to get current BTC DVOL"""
    client = DeribitClient(testnet=True)
    await client.connect()
    dvol = await client.get_dvol("BTC")
    await client.disconnect()
    return dvol.value


async def get_eth_dvol() -> float:
    """Quick function to get current ETH DVOL"""
    client = DeribitClient(testnet=True)
    await client.connect()
    dvol = await client.get_dvol("ETH")
    await client.disconnect()
    return dvol.value


async def get_funding_rate(underlying: str = "BTC") -> float:
    """Quick function to get current funding rate"""
    client = DeribitClient(testnet=True)
    await client.connect()
    perp = await client.get_perpetual_data(underlying)
    await client.disconnect()
    return perp.funding_rate


if __name__ == "__main__":
    # Test the client
    async def test():
        client = DeribitClient(testnet=True)

        if await client.connect():
            print("\n=== Connected to Deribit ===\n")

            # Get DVOL
            print("Getting BTC DVOL...")
            dvol = await client.get_dvol("BTC")
            print(f"BTC DVOL: {dvol.value:.2f}%")
            print(f"24h Change: {dvol.change_24h:+.2f}%")

            # Get perpetual data
            print("\nGetting BTC Perpetual data...")
            perp = await client.get_perpetual_data("BTC")
            print(f"Mark Price: ${perp.mark_price:,.2f}")
            print(f"Index Price: ${perp.index_price:,.2f}")
            print(f"Funding Rate (8h): {perp.funding_rate*100:.4f}%")
            print(f"Annualized Funding: {perp.funding_8h:.2f}%")

            # Get IV surface (limited)
            print("\nGetting IV Surface (limited)...")
            surface = await client.get_iv_surface("BTC", num_strikes=3, num_expirations=2)
            print(f"Strikes: {surface.strikes}")
            print(f"Expirations: {[e.strftime('%Y-%m-%d') for e in surface.expirations]}")
            print(f"IV Matrix shape: {surface.ivs.shape}")

            await client.disconnect()
        else:
            print("Failed to connect")

    asyncio.run(test())
