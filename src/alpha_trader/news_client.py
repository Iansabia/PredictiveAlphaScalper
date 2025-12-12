"""
ALPACA NEWS CLIENT
==================
Client for fetching news from Alpaca Markets News API.
Integrates with FinBERT for sentiment analysis.

API Endpoint: https://data.alpaca.markets/v1beta1/news
Data Source: Benzinga (130+ articles/day, historical since 2015)

Author: PredictiveAlpha Team
"""

import os
import requests
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
from collections import deque
from dataclasses import dataclass
from loguru import logger


@dataclass
class NewsArticle:
    """Represents a news article"""
    id: str
    headline: str
    summary: str
    content: str
    symbols: List[str]
    source: str
    author: str
    created_at: datetime
    url: str


class AlpacaNewsClient:
    """
    Client for fetching news from Alpaca Markets.

    Features:
    - Fetch news by symbol(s)
    - Caching to avoid rate limits
    - Symbol mapping (BTC/USD -> BTCUSD)
    - Time-based filtering
    """

    BASE_URL = "https://data.alpaca.markets/v1beta1/news"

    # Symbol mappings for crypto
    CRYPTO_SYMBOL_MAP = {
        "BTC/USD": "BTCUSD",
        "ETH/USD": "ETHUSD",
        "SOL/USD": "SOLUSD",
        "DOGE/USD": "DOGEUSD",
        "AVAX/USD": "AVAXUSD",
        "LINK/USD": "LINKUSD",
        "DOT/USD": "DOTUSD",
        "SHIB/USD": "SHIBUSD",
        "LTC/USD": "LTCUSD",
        "UNI/USD": "UNIUSD",
        "XRP/USD": "XRPUSD",
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        cache_ttl_seconds: int = 300  # 5 minute cache
    ):
        self.api_key = api_key or os.getenv("ALPACA_API_KEY")
        self.secret_key = secret_key or os.getenv("ALPACA_SECRET_KEY")
        self.cache_ttl = cache_ttl_seconds

        # Cache: symbol -> (timestamp, articles)
        self._cache: Dict[str, Tuple[datetime, List[NewsArticle]]] = {}

        if not self.api_key or not self.secret_key:
            logger.warning("Alpaca API keys not found - news client will not work")

    def _get_headers(self) -> Dict[str, str]:
        """Get authentication headers"""
        return {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.secret_key
        }

    def _normalize_symbol(self, symbol: str) -> str:
        """Normalize symbol for API (e.g., BTC/USD -> BTCUSD)"""
        return self.CRYPTO_SYMBOL_MAP.get(symbol, symbol)

    def _parse_article(self, data: dict) -> NewsArticle:
        """Parse API response into NewsArticle"""
        created_at = data.get("created_at", "")
        if created_at:
            # Parse ISO format
            try:
                created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            except:
                created_at = datetime.now()
        else:
            created_at = datetime.now()

        return NewsArticle(
            id=data.get("id", ""),
            headline=data.get("headline", ""),
            summary=data.get("summary", ""),
            content=data.get("content", ""),
            symbols=data.get("symbols", []),
            source=data.get("source", ""),
            author=data.get("author", ""),
            created_at=created_at,
            url=data.get("url", "")
        )

    def get_news(
        self,
        symbols: List[str],
        limit: int = 10,
        hours_back: int = 24,
        use_cache: bool = True
    ) -> List[NewsArticle]:
        """
        Fetch news for given symbols.

        Args:
            symbols: List of stock/crypto symbols
            limit: Max articles to return per symbol
            hours_back: How far back to look for news
            use_cache: Whether to use cached results

        Returns:
            List of NewsArticle objects
        """
        if not self.api_key or not self.secret_key:
            return []

        # Normalize symbols
        normalized = [self._normalize_symbol(s) for s in symbols]
        cache_key = ",".join(sorted(normalized))

        # Check cache
        if use_cache and cache_key in self._cache:
            cached_time, cached_articles = self._cache[cache_key]
            if (datetime.now() - cached_time).total_seconds() < self.cache_ttl:
                return cached_articles

        try:
            # Calculate start time
            start_time = datetime.now(timezone.utc) - timedelta(hours=hours_back)

            params = {
                "symbols": ",".join(normalized),
                "limit": limit,
                "start": start_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "sort": "desc"  # Most recent first
            }

            response = requests.get(
                self.BASE_URL,
                headers=self._get_headers(),
                params=params,
                timeout=10
            )

            if response.status_code == 200:
                data = response.json()
                articles = [self._parse_article(a) for a in data.get("news", [])]

                # Update cache
                self._cache[cache_key] = (datetime.now(), articles)

                logger.debug(f"Fetched {len(articles)} news articles for {symbols}")
                return articles
            else:
                logger.warning(f"News API error: {response.status_code} - {response.text}")
                return []

        except Exception as e:
            logger.error(f"Error fetching news: {e}")
            return []

    def get_headlines(
        self,
        symbols: List[str],
        limit: int = 5,
        hours_back: int = 24
    ) -> List[str]:
        """
        Get just headlines for sentiment analysis.

        Args:
            symbols: List of stock/crypto symbols
            limit: Max headlines to return
            hours_back: How far back to look

        Returns:
            List of headline strings
        """
        articles = self.get_news(symbols, limit=limit, hours_back=hours_back)
        return [a.headline for a in articles if a.headline]

    def get_headlines_with_summaries(
        self,
        symbols: List[str],
        limit: int = 5,
        hours_back: int = 24
    ) -> List[str]:
        """
        Get headlines + summaries for richer sentiment analysis.

        Args:
            symbols: List of stock/crypto symbols
            limit: Max articles to return
            hours_back: How far back to look

        Returns:
            List of combined headline + summary strings
        """
        articles = self.get_news(symbols, limit=limit, hours_back=hours_back)
        texts = []
        for a in articles:
            if a.headline:
                text = a.headline
                if a.summary:
                    text += f". {a.summary}"
                texts.append(text)
        return texts

    def clear_cache(self):
        """Clear the news cache"""
        self._cache.clear()


# Singleton instance for convenience
_news_client: Optional[AlpacaNewsClient] = None

def get_news_client() -> AlpacaNewsClient:
    """Get or create the singleton news client"""
    global _news_client
    if _news_client is None:
        _news_client = AlpacaNewsClient()
    return _news_client


if __name__ == "__main__":
    # Test the client
    from dotenv import load_dotenv
    load_dotenv()

    client = AlpacaNewsClient()

    # Test stocks
    print("=== Stock News (AAPL) ===")
    headlines = client.get_headlines(["AAPL"], limit=3)
    for h in headlines:
        print(f"  - {h[:70]}...")

    # Test crypto
    print("\n=== Crypto News (BTC/USD) ===")
    headlines = client.get_headlines(["BTC/USD"], limit=3)
    for h in headlines:
        print(f"  - {h[:70]}...")

    # Test with summaries
    print("\n=== Headlines + Summaries (NVDA) ===")
    texts = client.get_headlines_with_summaries(["NVDA"], limit=2)
    for t in texts:
        print(f"  - {t[:100]}...")
