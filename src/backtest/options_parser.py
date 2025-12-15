"""
Options Chain Parser
====================

Parses Tardis.dev CSV data into structured option tick data.

Handles:
- Symbol parsing (BTC-27DEC24-100000-C -> strike, expiry, type)
- Timestamp normalization
- Data validation
"""

import re
import pandas as pd
import numpy as np
from datetime import datetime, date
from typing import Dict, List, Optional, Generator, Tuple
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class ParsedOptionTick:
    """
    Single options tick from historical data.

    Contains both raw data from Tardis and calculated fields.
    """
    # Identification
    timestamp: datetime
    symbol: str               # e.g., "BTC-27DEC24-100000-C"
    underlying: str           # BTC or ETH

    # Contract specs
    strike: float
    expiry: datetime
    option_type: str          # "call" or "put"
    days_to_expiry: float

    # Market data (from Tardis)
    bid: float
    ask: float
    bid_size: float
    ask_size: float
    mark_price: float
    mark_iv: float            # Annualized IV as decimal (0.80 = 80%)
    open_interest: float
    volume: float

    # Calculated fields (to be filled by GreeksCalculator)
    mid_price: float = 0.0
    spread: float = 0.0
    spread_pct: float = 0.0
    bid_iv: float = 0.0       # IV implied from bid price
    ask_iv: float = 0.0       # IV implied from ask price
    mid_iv: float = 0.0       # Average of bid_iv and ask_iv

    # Greeks (to be filled by GreeksCalculator)
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0
    rho: float = 0.0

    # Underlying price (needed for Greeks calculation)
    underlying_price: float = 0.0

    def __post_init__(self):
        """Calculate derived fields."""
        if self.bid > 0 and self.ask > 0:
            self.mid_price = (self.bid + self.ask) / 2
            self.spread = self.ask - self.bid
            self.spread_pct = self.spread / self.mid_price if self.mid_price > 0 else 0
        elif self.mark_price > 0:
            self.mid_price = self.mark_price

        # Use mark_iv as mid_iv if bid/ask IV not calculated yet
        if self.mid_iv == 0 and self.mark_iv > 0:
            self.mid_iv = self.mark_iv

    def is_valid(self) -> bool:
        """Check if tick has valid data for trading."""
        return (
            self.bid > 0 and
            self.ask > 0 and
            self.ask > self.bid and
            self.mark_iv > 0 and
            self.days_to_expiry > 0 and
            self.spread_pct < 0.5  # Max 50% spread
        )

    def is_atm(self, tolerance: float = 0.05) -> bool:
        """Check if option is ATM within tolerance."""
        if self.underlying_price <= 0:
            return False
        moneyness = abs(self.strike / self.underlying_price - 1)
        return moneyness <= tolerance

    def moneyness(self) -> float:
        """Calculate moneyness (K/S)."""
        if self.underlying_price <= 0:
            return 0
        return self.strike / self.underlying_price


class OptionsChainParser:
    """
    Parses Tardis.dev CSV data into structured option ticks.

    Handles the Deribit symbol format:
    - BTC-27DEC24-100000-C (Call)
    - ETH-27DEC24-4000-P (Put)
    """

    # Regex to parse Deribit option symbols
    # Format: {UNDERLYING}-{EXPIRY}-{STRIKE}-{TYPE}
    SYMBOL_PATTERN = re.compile(
        r'^(?P<underlying>BTC|ETH)-'
        r'(?P<expiry>\d{1,2}[A-Z]{3}\d{2})-'
        r'(?P<strike>\d+)-'
        r'(?P<type>[CP])$'
    )

    # Month abbreviations for expiry parsing
    MONTHS = {
        'JAN': 1, 'FEB': 2, 'MAR': 3, 'APR': 4,
        'MAY': 5, 'JUN': 6, 'JUL': 7, 'AUG': 8,
        'SEP': 9, 'OCT': 10, 'NOV': 11, 'DEC': 12
    }

    def __init__(self):
        """Initialize the parser."""
        self._parse_cache: Dict[str, Tuple] = {}

    def parse_symbol(self, symbol: str) -> Optional[Tuple[str, datetime, float, str]]:
        """
        Parse a Deribit option symbol.

        Args:
            symbol: e.g., "BTC-27DEC24-100000-C"

        Returns:
            Tuple of (underlying, expiry, strike, option_type) or None
        """
        # Check cache first
        if symbol in self._parse_cache:
            return self._parse_cache[symbol]

        match = self.SYMBOL_PATTERN.match(symbol.upper())
        if not match:
            return None

        try:
            underlying = match.group('underlying')
            expiry_str = match.group('expiry')
            strike = float(match.group('strike'))
            opt_type = 'call' if match.group('type') == 'C' else 'put'

            # Parse expiry: "27DEC24" -> datetime(2024, 12, 27)
            day = int(expiry_str[:2] if expiry_str[1].isdigit() else expiry_str[0])
            month_start = 2 if expiry_str[1].isdigit() else 1
            month_str = expiry_str[month_start:month_start+3]
            year_str = expiry_str[month_start+3:]

            month = self.MONTHS.get(month_str.upper())
            if month is None:
                return None

            # Handle 2-digit year
            year = int(year_str)
            if year < 100:
                year += 2000

            # Deribit options expire at 08:00 UTC
            expiry = datetime(year, month, day, 8, 0, 0)

            result = (underlying, expiry, strike, opt_type)
            self._parse_cache[symbol] = result
            return result

        except (ValueError, IndexError) as e:
            logger.debug(f"Failed to parse symbol {symbol}: {e}")
            return None

    def parse_dataframe(
        self,
        df: pd.DataFrame,
        underlying_prices: Optional[Dict[datetime, float]] = None
    ) -> List[ParsedOptionTick]:
        """
        Parse a DataFrame of Tardis data into ParsedOptionTick objects.

        Args:
            df: DataFrame with Tardis data
            underlying_prices: Optional dict mapping timestamps to underlying prices

        Returns:
            List of ParsedOptionTick objects
        """
        ticks = []

        # Normalize column names (Tardis uses various formats)
        col_map = {
            'exchange_timestamp': 'timestamp',
            'local_timestamp': 'timestamp',
            'best_bid_price': 'bid',
            'best_ask_price': 'ask',
            'best_bid_amount': 'bid_size',
            'best_ask_amount': 'ask_size',
            'mark_price': 'mark_price',
            'mark_iv': 'mark_iv',
            'open_interest': 'open_interest',
            'volume': 'volume',
            'last_price': 'last_price',
            'index_price': 'index_price',
            'underlying_price': 'underlying_price',
        }

        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

        for _, row in df.iterrows():
            symbol = row.get('symbol', '')
            parsed = self.parse_symbol(symbol)

            if parsed is None:
                continue

            underlying, expiry, strike, opt_type = parsed

            # Get timestamp
            timestamp = row.get('timestamp')
            if isinstance(timestamp, str):
                timestamp = pd.to_datetime(timestamp)
            elif isinstance(timestamp, (int, float)):
                # Assume microseconds
                timestamp = pd.to_datetime(timestamp, unit='us')

            if pd.isna(timestamp):
                continue

            # Calculate days to expiry
            days_to_expiry = (expiry - timestamp).total_seconds() / 86400

            if days_to_expiry <= 0:
                continue  # Expired

            # Get underlying price
            underlying_price = 0.0
            if underlying_prices:
                # Find nearest timestamp
                underlying_price = underlying_prices.get(timestamp, 0.0)
            elif 'underlying_price' in row:
                underlying_price = float(row['underlying_price']) if not pd.isna(row['underlying_price']) else 0.0
            elif 'index_price' in row:
                underlying_price = float(row['index_price']) if not pd.isna(row['index_price']) else 0.0

            # Get market data with defaults
            bid = float(row.get('bid', 0)) if not pd.isna(row.get('bid', 0)) else 0.0
            ask = float(row.get('ask', 0)) if not pd.isna(row.get('ask', 0)) else 0.0
            bid_size = float(row.get('bid_size', 0)) if not pd.isna(row.get('bid_size', 0)) else 0.0
            ask_size = float(row.get('ask_size', 0)) if not pd.isna(row.get('ask_size', 0)) else 0.0
            mark_price = float(row.get('mark_price', 0)) if not pd.isna(row.get('mark_price', 0)) else 0.0
            mark_iv = float(row.get('mark_iv', 0)) if not pd.isna(row.get('mark_iv', 0)) else 0.0
            open_interest = float(row.get('open_interest', 0)) if not pd.isna(row.get('open_interest', 0)) else 0.0
            volume = float(row.get('volume', 0)) if not pd.isna(row.get('volume', 0)) else 0.0

            # Mark IV from Tardis is usually in percentage (80.5 = 80.5%)
            # Convert to decimal if > 1
            if mark_iv > 1:
                mark_iv = mark_iv / 100

            tick = ParsedOptionTick(
                timestamp=timestamp,
                symbol=symbol,
                underlying=underlying,
                strike=strike,
                expiry=expiry,
                option_type=opt_type,
                days_to_expiry=days_to_expiry,
                bid=bid,
                ask=ask,
                bid_size=bid_size,
                ask_size=ask_size,
                mark_price=mark_price,
                mark_iv=mark_iv,
                open_interest=open_interest,
                volume=volume,
                underlying_price=underlying_price
            )

            ticks.append(tick)

        return ticks

    def build_chain_snapshot(
        self,
        ticks: List[ParsedOptionTick],
        timestamp: datetime
    ) -> Dict[str, ParsedOptionTick]:
        """
        Build a point-in-time snapshot of the options chain.

        Args:
            ticks: List of ticks (should be for a single timestamp)
            timestamp: The timestamp for this snapshot

        Returns:
            Dict mapping symbol to ParsedOptionTick
        """
        chain = {}
        for tick in ticks:
            # Only include ticks at or before the timestamp
            if tick.timestamp <= timestamp:
                # Keep the most recent tick for each symbol
                if tick.symbol not in chain or tick.timestamp > chain[tick.symbol].timestamp:
                    chain[tick.symbol] = tick

        return chain

    def filter_chain(
        self,
        chain: Dict[str, ParsedOptionTick],
        min_dte: float = 0,
        max_dte: float = 365,
        min_volume: float = 0,
        min_oi: float = 0,
        max_spread_pct: float = 1.0
    ) -> Dict[str, ParsedOptionTick]:
        """
        Filter options chain by various criteria.

        Args:
            chain: Dict of symbol -> ParsedOptionTick
            min_dte: Minimum days to expiry
            max_dte: Maximum days to expiry
            min_volume: Minimum 24h volume
            min_oi: Minimum open interest
            max_spread_pct: Maximum spread as percentage of mid price

        Returns:
            Filtered chain
        """
        filtered = {}
        for symbol, tick in chain.items():
            if tick.days_to_expiry < min_dte or tick.days_to_expiry > max_dte:
                continue
            if tick.volume < min_volume:
                continue
            if tick.open_interest < min_oi:
                continue
            if tick.spread_pct > max_spread_pct:
                continue
            if not tick.is_valid():
                continue
            filtered[symbol] = tick

        return filtered

    def get_expiries(self, chain: Dict[str, ParsedOptionTick]) -> List[datetime]:
        """Get unique expiry dates from chain."""
        expiries = set(tick.expiry for tick in chain.values())
        return sorted(expiries)

    def get_strikes(
        self,
        chain: Dict[str, ParsedOptionTick],
        expiry: Optional[datetime] = None
    ) -> List[float]:
        """Get unique strikes from chain, optionally filtered by expiry."""
        strikes = set()
        for tick in chain.values():
            if expiry is None or tick.expiry == expiry:
                strikes.add(tick.strike)
        return sorted(strikes)

    def get_atm_options(
        self,
        chain: Dict[str, ParsedOptionTick],
        underlying_price: float,
        expiry: Optional[datetime] = None
    ) -> Dict[str, ParsedOptionTick]:
        """Get ATM call and put for each expiry."""
        atm = {}

        # Group by expiry
        by_expiry: Dict[datetime, List[ParsedOptionTick]] = {}
        for tick in chain.values():
            if expiry is not None and tick.expiry != expiry:
                continue
            if tick.expiry not in by_expiry:
                by_expiry[tick.expiry] = []
            by_expiry[tick.expiry].append(tick)

        # Find ATM for each expiry
        for exp, ticks in by_expiry.items():
            # Find strike closest to underlying
            strikes = set(t.strike for t in ticks)
            atm_strike = min(strikes, key=lambda x: abs(x - underlying_price))

            # Get call and put at ATM strike
            for tick in ticks:
                if tick.strike == atm_strike:
                    key = f"{exp.strftime('%Y%m%d')}_{tick.option_type}"
                    atm[key] = tick

        return atm
