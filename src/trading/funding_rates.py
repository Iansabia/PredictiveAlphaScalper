"""
Multi-Exchange Funding Rate Fetcher.

Fetches real-time funding rates from multiple exchanges:
- Binance (largest perp volume)
- Bybit (high perp volume)
- Deribit (options + perps)
- OKX (backup)

No API keys required - uses public endpoints.

Usage:
    fetcher = MultiExchangeFundingFetcher()
    rates = await fetcher.get_all_rates("BTC")
    best = fetcher.find_best_opportunity(rates)
"""

import asyncio
import aiohttp
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from loguru import logger


class Exchange(Enum):
    BINANCE = "binance"
    BYBIT = "bybit"
    DERIBIT = "deribit"
    OKX = "okx"


@dataclass
class FundingRateInfo:
    """Funding rate from a single exchange"""
    exchange: Exchange
    symbol: str
    rate_8h: float              # 8-hour funding rate (raw)
    rate_annualized: float      # APY equivalent
    next_funding_time: datetime
    mark_price: float
    index_price: float
    open_interest: float        # In USD
    timestamp: datetime

    @property
    def rate_pct(self) -> float:
        """Funding rate as percentage"""
        return self.rate_8h * 100

    @property
    def apy_pct(self) -> float:
        """Annualized rate as percentage"""
        return self.rate_annualized * 100


@dataclass
class FundingComparison:
    """Comparison of funding rates across exchanges"""
    symbol: str
    rates: Dict[Exchange, FundingRateInfo]
    best_long_rate: Optional[FundingRateInfo]   # Best rate for long spot, short perp
    best_short_rate: Optional[FundingRateInfo]  # Best rate for short spot, long perp
    spread: float                               # Max - Min rate
    timestamp: datetime

    def get_arbitrage_opportunity(self) -> Optional[Tuple[Exchange, Exchange, float]]:
        """
        Find cross-exchange funding arbitrage.

        Returns:
            Tuple of (long_on_exchange, short_on_exchange, spread) or None
        """
        if len(self.rates) < 2:
            return None

        # Sort by rate
        sorted_rates = sorted(self.rates.values(), key=lambda x: x.rate_8h)
        lowest = sorted_rates[0]
        highest = sorted_rates[-1]

        spread = highest.rate_8h - lowest.rate_8h

        # If spread > 0.01% (0.0001), there's potential arb
        if spread > 0.0001:
            # Long perp on lowest funding exchange, short perp on highest
            return (lowest.exchange, highest.exchange, spread)

        return None


class MultiExchangeFundingFetcher:
    """
    Fetches funding rates from multiple exchanges.

    All endpoints are public and don't require API keys.
    """

    # Public API endpoints
    BINANCE_FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
    BINANCE_PREMIUM_URL = "https://fapi.binance.com/fapi/v1/premiumIndex"
    BYBIT_FUNDING_URL = "https://api.bybit.com/v5/market/tickers"
    OKX_FUNDING_URL = "https://www.okx.com/api/v5/public/funding-rate"

    # Symbol mappings
    SYMBOL_MAP = {
        "BTC": {
            Exchange.BINANCE: "BTCUSDT",
            Exchange.BYBIT: "BTCUSDT",
            Exchange.OKX: "BTC-USDT-SWAP",
            Exchange.DERIBIT: "BTC-PERPETUAL"
        },
        "ETH": {
            Exchange.BINANCE: "ETHUSDT",
            Exchange.BYBIT: "ETHUSDT",
            Exchange.OKX: "ETH-USDT-SWAP",
            Exchange.DERIBIT: "ETH-PERPETUAL"
        },
        "SOL": {
            Exchange.BINANCE: "SOLUSDT",
            Exchange.BYBIT: "SOLUSDT",
            Exchange.OKX: "SOL-USDT-SWAP",
            Exchange.DERIBIT: "SOL-PERPETUAL"
        }
    }

    def __init__(self, timeout: int = 10):
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session"""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self.timeout)
        return self._session

    async def close(self):
        """Close the session"""
        if self._session and not self._session.closed:
            await self._session.close()

    async def get_binance_funding(self, symbol: str) -> Optional[FundingRateInfo]:
        """Fetch funding rate from Binance"""
        try:
            session = await self._get_session()
            binance_symbol = self.SYMBOL_MAP.get(symbol, {}).get(Exchange.BINANCE)

            if not binance_symbol:
                return None

            # Get premium index (includes funding rate and next funding time)
            async with session.get(
                self.BINANCE_PREMIUM_URL,
                params={"symbol": binance_symbol}
            ) as resp:
                if resp.status != 200:
                    logger.warning(f"Binance API error: {resp.status}")
                    return None

                data = await resp.json()

            rate_8h = float(data.get("lastFundingRate", 0))
            mark_price = float(data.get("markPrice", 0))
            index_price = float(data.get("indexPrice", 0))
            next_funding = int(data.get("nextFundingTime", 0))

            # Annualize: 8h rate * 3 * 365
            rate_annualized = rate_8h * 3 * 365

            return FundingRateInfo(
                exchange=Exchange.BINANCE,
                symbol=symbol,
                rate_8h=rate_8h,
                rate_annualized=rate_annualized,
                next_funding_time=datetime.fromtimestamp(next_funding / 1000) if next_funding else datetime.now(),
                mark_price=mark_price,
                index_price=index_price,
                open_interest=0.0,  # Would need separate call
                timestamp=datetime.now()
            )

        except Exception as e:
            logger.error(f"Binance funding fetch failed: {e}")
            return None

    async def get_bybit_funding(self, symbol: str) -> Optional[FundingRateInfo]:
        """Fetch funding rate from Bybit"""
        try:
            session = await self._get_session()
            bybit_symbol = self.SYMBOL_MAP.get(symbol, {}).get(Exchange.BYBIT)

            if not bybit_symbol:
                return None

            async with session.get(
                self.BYBIT_FUNDING_URL,
                params={
                    "category": "linear",
                    "symbol": bybit_symbol
                }
            ) as resp:
                if resp.status != 200:
                    logger.warning(f"Bybit API error: {resp.status}")
                    return None

                data = await resp.json()

            if data.get("retCode") != 0:
                logger.warning(f"Bybit error: {data.get('retMsg')}")
                return None

            result = data.get("result", {}).get("list", [])
            if not result:
                return None

            ticker = result[0]

            rate_8h = float(ticker.get("fundingRate", 0))
            mark_price = float(ticker.get("markPrice", 0))
            index_price = float(ticker.get("indexPrice", 0))
            next_funding = int(ticker.get("nextFundingTime", 0))
            open_interest = float(ticker.get("openInterestValue", 0))

            rate_annualized = rate_8h * 3 * 365

            return FundingRateInfo(
                exchange=Exchange.BYBIT,
                symbol=symbol,
                rate_8h=rate_8h,
                rate_annualized=rate_annualized,
                next_funding_time=datetime.fromtimestamp(next_funding / 1000) if next_funding else datetime.now(),
                mark_price=mark_price,
                index_price=index_price,
                open_interest=open_interest,
                timestamp=datetime.now()
            )

        except Exception as e:
            logger.error(f"Bybit funding fetch failed: {e}")
            return None

    async def get_okx_funding(self, symbol: str) -> Optional[FundingRateInfo]:
        """Fetch funding rate from OKX"""
        try:
            session = await self._get_session()
            okx_symbol = self.SYMBOL_MAP.get(symbol, {}).get(Exchange.OKX)

            if not okx_symbol:
                return None

            async with session.get(
                self.OKX_FUNDING_URL,
                params={"instId": okx_symbol}
            ) as resp:
                if resp.status != 200:
                    logger.warning(f"OKX API error: {resp.status}")
                    return None

                data = await resp.json()

            if data.get("code") != "0":
                logger.warning(f"OKX error: {data.get('msg')}")
                return None

            result = data.get("data", [])
            if not result:
                return None

            rate_data = result[0]

            rate_8h = float(rate_data.get("fundingRate", 0))
            next_funding = int(rate_data.get("nextFundingTime", 0))

            rate_annualized = rate_8h * 3 * 365

            return FundingRateInfo(
                exchange=Exchange.OKX,
                symbol=symbol,
                rate_8h=rate_8h,
                rate_annualized=rate_annualized,
                next_funding_time=datetime.fromtimestamp(next_funding / 1000) if next_funding else datetime.now(),
                mark_price=0.0,  # Would need separate ticker call
                index_price=0.0,
                open_interest=0.0,
                timestamp=datetime.now()
            )

        except Exception as e:
            logger.error(f"OKX funding fetch failed: {e}")
            return None

    async def get_deribit_funding(self, symbol: str) -> Optional[FundingRateInfo]:
        """Fetch funding rate from Deribit"""
        try:
            session = await self._get_session()
            deribit_symbol = self.SYMBOL_MAP.get(symbol, {}).get(Exchange.DERIBIT)

            if not deribit_symbol:
                return None

            # Deribit public API
            url = f"https://www.deribit.com/api/v2/public/get_funding_rate_value"

            async with session.get(
                url,
                params={
                    "instrument_name": deribit_symbol,
                    "start_timestamp": int((datetime.now() - timedelta(hours=1)).timestamp() * 1000),
                    "end_timestamp": int(datetime.now().timestamp() * 1000)
                }
            ) as resp:
                if resp.status != 200:
                    # Try ticker endpoint instead
                    return await self._get_deribit_from_ticker(session, symbol, deribit_symbol)

                data = await resp.json()

            if "result" not in data:
                return await self._get_deribit_from_ticker(session, symbol, deribit_symbol)

            rate_8h = data["result"]
            rate_annualized = rate_8h * 3 * 365

            return FundingRateInfo(
                exchange=Exchange.DERIBIT,
                symbol=symbol,
                rate_8h=rate_8h,
                rate_annualized=rate_annualized,
                next_funding_time=datetime.now() + timedelta(hours=8),
                mark_price=0.0,
                index_price=0.0,
                open_interest=0.0,
                timestamp=datetime.now()
            )

        except Exception as e:
            logger.error(f"Deribit funding fetch failed: {e}")
            return None

    async def _get_deribit_from_ticker(
        self,
        session: aiohttp.ClientSession,
        symbol: str,
        deribit_symbol: str
    ) -> Optional[FundingRateInfo]:
        """Fallback: get funding from ticker endpoint"""
        try:
            url = "https://www.deribit.com/api/v2/public/ticker"

            async with session.get(url, params={"instrument_name": deribit_symbol}) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()

            result = data.get("result", {})

            # Current funding is in result
            rate_8h = result.get("current_funding", 0) or result.get("funding_8h", 0) or 0
            mark_price = result.get("mark_price", 0)
            index_price = result.get("index_price", 0)
            open_interest = result.get("open_interest", 0)

            rate_annualized = rate_8h * 3 * 365

            return FundingRateInfo(
                exchange=Exchange.DERIBIT,
                symbol=symbol,
                rate_8h=rate_8h,
                rate_annualized=rate_annualized,
                next_funding_time=datetime.now() + timedelta(hours=8),
                mark_price=mark_price,
                index_price=index_price,
                open_interest=open_interest * mark_price if open_interest and mark_price else 0,
                timestamp=datetime.now()
            )

        except Exception as e:
            logger.error(f"Deribit ticker fallback failed: {e}")
            return None

    async def get_all_rates(self, symbol: str) -> FundingComparison:
        """
        Fetch funding rates from all exchanges for a symbol.

        Args:
            symbol: Base symbol (e.g., "BTC", "ETH")

        Returns:
            FundingComparison with rates from all exchanges
        """
        # Fetch all in parallel
        results = await asyncio.gather(
            self.get_binance_funding(symbol),
            self.get_bybit_funding(symbol),
            self.get_okx_funding(symbol),
            self.get_deribit_funding(symbol),
            return_exceptions=True
        )

        rates: Dict[Exchange, FundingRateInfo] = {}

        for result in results:
            if isinstance(result, FundingRateInfo):
                rates[result.exchange] = result
            elif isinstance(result, Exception):
                logger.debug(f"Exchange fetch failed: {result}")

        # Find best rates
        positive_rates = [r for r in rates.values() if r.rate_8h > 0]
        negative_rates = [r for r in rates.values() if r.rate_8h < 0]

        best_long = max(positive_rates, key=lambda x: x.rate_8h) if positive_rates else None
        best_short = min(negative_rates, key=lambda x: x.rate_8h) if negative_rates else None

        # Calculate spread
        if rates:
            all_rates = [r.rate_8h for r in rates.values()]
            spread = max(all_rates) - min(all_rates)
        else:
            spread = 0.0

        return FundingComparison(
            symbol=symbol,
            rates=rates,
            best_long_rate=best_long,
            best_short_rate=best_short,
            spread=spread,
            timestamp=datetime.now()
        )

    def find_best_opportunity(
        self,
        comparison: FundingComparison,
        min_rate: float = 0.0001  # 0.01% minimum
    ) -> Optional[Tuple[str, FundingRateInfo, str]]:
        """
        Find the best funding rate opportunity.

        Args:
            comparison: FundingComparison from get_all_rates
            min_rate: Minimum rate to consider (absolute value)

        Returns:
            Tuple of (direction, best_rate, reason) or None
            direction: "long_spot" or "short_spot"
        """
        if not comparison.rates:
            return None

        # Check for positive funding (long spot, short perp)
        if comparison.best_long_rate and comparison.best_long_rate.rate_8h >= min_rate:
            return (
                "long_spot",
                comparison.best_long_rate,
                f"Positive funding on {comparison.best_long_rate.exchange.value}: "
                f"{comparison.best_long_rate.apy_pct:.1f}% APY"
            )

        # Check for negative funding (short spot, long perp)
        if comparison.best_short_rate and abs(comparison.best_short_rate.rate_8h) >= min_rate:
            return (
                "short_spot",
                comparison.best_short_rate,
                f"Negative funding on {comparison.best_short_rate.exchange.value}: "
                f"{abs(comparison.best_short_rate.apy_pct):.1f}% APY"
            )

        return None


async def main():
    """Test the funding rate fetcher"""
    print("=" * 60)
    print("  MULTI-EXCHANGE FUNDING RATE SCANNER")
    print("=" * 60)

    fetcher = MultiExchangeFundingFetcher()

    try:
        for symbol in ["BTC", "ETH"]:
            print(f"\n{'='*40}")
            print(f"  {symbol} FUNDING RATES")
            print(f"{'='*40}")

            comparison = await fetcher.get_all_rates(symbol)

            print(f"\n  Exchange Rates:")
            for exchange, rate in sorted(comparison.rates.items(), key=lambda x: x[1].rate_8h, reverse=True):
                print(f"  {exchange.value:12} | Rate: {rate.rate_pct:+.4f}% | APY: {rate.apy_pct:+.1f}%")

            print(f"\n  Spread: {comparison.spread * 100:.4f}%")

            if comparison.best_long_rate:
                print(f"  Best for Long Spot: {comparison.best_long_rate.exchange.value} ({comparison.best_long_rate.apy_pct:.1f}% APY)")

            if comparison.best_short_rate:
                print(f"  Best for Short Spot: {comparison.best_short_rate.exchange.value} ({abs(comparison.best_short_rate.apy_pct):.1f}% APY)")

            # Check for arbitrage
            arb = comparison.get_arbitrage_opportunity()
            if arb:
                long_ex, short_ex, spread = arb
                print(f"\n  ARBITRAGE OPPORTUNITY:")
                print(f"    Long perp on {long_ex.value}, Short perp on {short_ex.value}")
                print(f"    Spread: {spread * 100:.4f}% per 8h")

            # Find best opportunity
            opp = fetcher.find_best_opportunity(comparison)
            if opp:
                direction, rate, reason = opp
                print(f"\n  RECOMMENDATION: {direction.upper()}")
                print(f"    {reason}")

    finally:
        await fetcher.close()


if __name__ == "__main__":
    asyncio.run(main())
