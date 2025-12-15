"""
Black-Scholes Greeks Calculator
===============================

Full implementation of Black-Scholes option pricing and Greeks.

Supports:
- European options (standard Black-Scholes)
- Black-76 model (futures/crypto options like Deribit)
- Vectorized operations for batch calculations
- Implied volatility calculation via Newton-Raphson

Note: Deribit uses Black-76 model for crypto options where the
forward price equals the index price (no carry cost for crypto).
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass
from loguru import logger


@dataclass
class OptionGreeks:
    """Complete Greeks for a single option."""
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float
    iv: float

    def to_dict(self) -> Dict[str, float]:
        return {
            'delta': self.delta,
            'gamma': self.gamma,
            'theta': self.theta,
            'vega': self.vega,
            'rho': self.rho,
            'iv': self.iv
        }


class BlackScholesCalculator:
    """
    Black-Scholes option pricing and Greeks calculator.

    Implements both standard Black-Scholes and Black-76 models.

    For crypto options (Deribit):
    - Use Black-76 model
    - Risk-free rate can be set to 0 or funding rate
    - Forward = Spot (no cost of carry)

    Usage:
        calc = BlackScholesCalculator(model='black76')

        # Single option
        price = calc.price(S=50000, K=55000, T=0.25, r=0, sigma=0.80, option_type='call')
        greeks = calc.greeks(S=50000, K=55000, T=0.25, r=0, sigma=0.80, option_type='call')

        # Implied volatility
        iv = calc.implied_volatility(price=2500, S=50000, K=55000, T=0.25, r=0, option_type='call')

        # Batch calculation
        df = calc.batch_greeks(df)  # Adds delta, gamma, theta, vega columns
    """

    def __init__(self, model: str = 'black76'):
        """
        Initialize calculator.

        Args:
            model: 'black_scholes' or 'black76' (default for crypto)
        """
        self.model = model.lower()
        if self.model not in ['black_scholes', 'black76']:
            raise ValueError(f"Unknown model: {model}")

    def _d1(self, S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate d1 parameter."""
        if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
            return 0

        if self.model == 'black76':
            # Black-76: F = S (forward equals spot for crypto)
            return (np.log(S / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
        else:
            # Standard Black-Scholes
            return (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))

    def _d2(self, S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate d2 parameter."""
        if T <= 0 or sigma <= 0:
            return 0
        return self._d1(S, K, T, r, sigma) - sigma * np.sqrt(T)

    def price(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        option_type: str
    ) -> float:
        """
        Calculate option price.

        Args:
            S: Spot price (underlying)
            K: Strike price
            T: Time to expiry in years
            r: Risk-free rate (annualized)
            sigma: Volatility (annualized, as decimal e.g., 0.80 = 80%)
            option_type: 'call' or 'put'

        Returns:
            Option price
        """
        if T <= 0:
            # At expiry - intrinsic value only
            if option_type.lower() == 'call':
                return max(S - K, 0)
            else:
                return max(K - S, 0)

        if sigma <= 0 or S <= 0 or K <= 0:
            return 0

        d1 = self._d1(S, K, T, r, sigma)
        d2 = self._d2(S, K, T, r, sigma)

        if self.model == 'black76':
            # Black-76 model
            discount = np.exp(-r * T)
            if option_type.lower() == 'call':
                return discount * (S * norm.cdf(d1) - K * norm.cdf(d2))
            else:
                return discount * (K * norm.cdf(-d2) - S * norm.cdf(-d1))
        else:
            # Standard Black-Scholes
            if option_type.lower() == 'call':
                return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
            else:
                return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    def delta(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        option_type: str
    ) -> float:
        """
        Calculate option delta.

        Delta measures the rate of change of option price with respect to
        the underlying price. Range: -1 to 1.
        """
        if T <= 0 or sigma <= 0 or S <= 0:
            if option_type.lower() == 'call':
                return 1.0 if S > K else 0.0
            else:
                return -1.0 if S < K else 0.0

        d1 = self._d1(S, K, T, r, sigma)

        if self.model == 'black76':
            discount = np.exp(-r * T)
            if option_type.lower() == 'call':
                return discount * norm.cdf(d1)
            else:
                return discount * (norm.cdf(d1) - 1)
        else:
            if option_type.lower() == 'call':
                return norm.cdf(d1)
            else:
                return norm.cdf(d1) - 1

    def gamma(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float
    ) -> float:
        """
        Calculate option gamma.

        Gamma measures the rate of change of delta with respect to
        the underlying price. Same for calls and puts.
        """
        if T <= 0 or sigma <= 0 or S <= 0:
            return 0

        d1 = self._d1(S, K, T, r, sigma)

        if self.model == 'black76':
            discount = np.exp(-r * T)
            return discount * norm.pdf(d1) / (S * sigma * np.sqrt(T))
        else:
            return norm.pdf(d1) / (S * sigma * np.sqrt(T))

    def theta(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        option_type: str
    ) -> float:
        """
        Calculate option theta (per day).

        Theta measures the rate of decline in option value due to time decay.
        Negative for long positions.
        """
        if T <= 0 or sigma <= 0 or S <= 0:
            return 0

        d1 = self._d1(S, K, T, r, sigma)
        d2 = self._d2(S, K, T, r, sigma)

        # Time decay component
        first_term = -S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))

        if self.model == 'black76':
            discount = np.exp(-r * T)
            if option_type.lower() == 'call':
                theta_annual = first_term - r * K * discount * norm.cdf(d2)
            else:
                theta_annual = first_term + r * K * discount * norm.cdf(-d2)
        else:
            if option_type.lower() == 'call':
                theta_annual = first_term - r * K * np.exp(-r * T) * norm.cdf(d2)
            else:
                theta_annual = first_term + r * K * np.exp(-r * T) * norm.cdf(-d2)

        # Convert to daily theta
        return theta_annual / 365

    def vega(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float
    ) -> float:
        """
        Calculate option vega (per 1% IV change).

        Vega measures the rate of change of option price with respect to
        implied volatility. Same for calls and puts.
        """
        if T <= 0 or sigma <= 0 or S <= 0:
            return 0

        d1 = self._d1(S, K, T, r, sigma)

        if self.model == 'black76':
            discount = np.exp(-r * T)
            vega_raw = discount * S * np.sqrt(T) * norm.pdf(d1)
        else:
            vega_raw = S * np.sqrt(T) * norm.pdf(d1)

        # Return vega per 1% change in IV (divide by 100)
        return vega_raw / 100

    def rho(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        option_type: str
    ) -> float:
        """
        Calculate option rho (per 1% rate change).

        Rho measures the rate of change of option price with respect to
        the risk-free rate. Less relevant for crypto options.
        """
        if T <= 0 or sigma <= 0 or S <= 0:
            return 0

        d2 = self._d2(S, K, T, r, sigma)

        if option_type.lower() == 'call':
            rho_raw = K * T * np.exp(-r * T) * norm.cdf(d2)
        else:
            rho_raw = -K * T * np.exp(-r * T) * norm.cdf(-d2)

        # Return rho per 1% change in rate (divide by 100)
        return rho_raw / 100

    def greeks(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        option_type: str
    ) -> OptionGreeks:
        """
        Calculate all Greeks for an option.

        Returns:
            OptionGreeks dataclass with delta, gamma, theta, vega, rho
        """
        return OptionGreeks(
            delta=self.delta(S, K, T, r, sigma, option_type),
            gamma=self.gamma(S, K, T, r, sigma),
            theta=self.theta(S, K, T, r, sigma, option_type),
            vega=self.vega(S, K, T, r, sigma),
            rho=self.rho(S, K, T, r, sigma, option_type),
            iv=sigma
        )

    def implied_volatility(
        self,
        price: float,
        S: float,
        K: float,
        T: float,
        r: float,
        option_type: str,
        precision: float = 0.0001,
        max_iterations: int = 100
    ) -> float:
        """
        Calculate implied volatility from option price using Brent's method.

        Args:
            price: Option market price
            S: Spot price
            K: Strike price
            T: Time to expiry in years
            r: Risk-free rate
            option_type: 'call' or 'put'
            precision: Convergence precision
            max_iterations: Maximum iterations

        Returns:
            Implied volatility as decimal (0.80 = 80%)
        """
        if T <= 0:
            return 0

        # Check for intrinsic value violations
        if option_type.lower() == 'call':
            intrinsic = max(S - K * np.exp(-r * T), 0)
        else:
            intrinsic = max(K * np.exp(-r * T) - S, 0)

        if price <= intrinsic:
            return 0

        # Define the objective function
        def objective(sigma):
            return self.price(S, K, T, r, sigma, option_type) - price

        try:
            # Use Brent's method with bounds [0.01, 5.0] (1% to 500% IV)
            iv = brentq(objective, 0.01, 5.0, xtol=precision, maxiter=max_iterations)
            return iv
        except (ValueError, RuntimeError):
            # Fallback: Newton-Raphson
            return self._newton_iv(price, S, K, T, r, option_type, precision, max_iterations)

    def _newton_iv(
        self,
        price: float,
        S: float,
        K: float,
        T: float,
        r: float,
        option_type: str,
        precision: float = 0.0001,
        max_iterations: int = 100
    ) -> float:
        """Newton-Raphson IV solver (fallback)."""
        sigma = 0.5  # Initial guess

        for _ in range(max_iterations):
            calc_price = self.price(S, K, T, r, sigma, option_type)
            vega = self.vega(S, K, T, r, sigma) * 100  # Convert back to raw vega

            if vega < 1e-10:
                break

            diff = price - calc_price
            if abs(diff) < precision:
                return sigma

            sigma = sigma + diff / vega
            sigma = max(0.01, min(sigma, 5.0))  # Clamp to reasonable range

        return sigma if 0.01 < sigma < 5.0 else 0

    def batch_greeks(
        self,
        df: pd.DataFrame,
        spot_col: str = 'underlying_price',
        strike_col: str = 'strike',
        tte_col: str = 'days_to_expiry',
        iv_col: str = 'mark_iv',
        type_col: str = 'option_type',
        r: float = 0.0
    ) -> pd.DataFrame:
        """
        Calculate Greeks for all rows in a DataFrame (vectorized).

        Args:
            df: DataFrame with option data
            spot_col: Column name for underlying price
            strike_col: Column name for strike
            tte_col: Column name for days to expiry
            iv_col: Column name for implied volatility
            type_col: Column name for option type ('call'/'put')
            r: Risk-free rate

        Returns:
            DataFrame with added delta, gamma, theta, vega, rho columns
        """
        df = df.copy()

        # Convert days to years
        T = df[tte_col] / 365

        # Get arrays
        S = df[spot_col].values
        K = df[strike_col].values
        sigma = df[iv_col].values

        # Ensure sigma is decimal (not percentage)
        if np.median(sigma[sigma > 0]) > 1:
            sigma = sigma / 100

        is_call = df[type_col].str.lower() == 'call'

        # Calculate d1, d2 vectorized
        sqrt_T = np.sqrt(np.maximum(T.values, 1e-10))
        sigma_safe = np.maximum(sigma, 1e-10)

        d1 = (np.log(S / K) + 0.5 * sigma_safe**2 * T.values) / (sigma_safe * sqrt_T)
        d2 = d1 - sigma_safe * sqrt_T

        # Standard normal CDF and PDF
        N_d1 = norm.cdf(d1)
        N_d2 = norm.cdf(d2)
        n_d1 = norm.pdf(d1)

        discount = np.exp(-r * T.values)

        # Delta
        delta = np.where(is_call, discount * N_d1, discount * (N_d1 - 1))

        # Gamma (same for call and put)
        gamma = discount * n_d1 / (S * sigma_safe * sqrt_T)

        # Theta (daily)
        first_term = -S * n_d1 * sigma_safe / (2 * sqrt_T)
        theta_call = first_term - r * K * discount * N_d2
        theta_put = first_term + r * K * discount * norm.cdf(-d2)
        theta = np.where(is_call, theta_call, theta_put) / 365

        # Vega (per 1% IV)
        vega = discount * S * sqrt_T * n_d1 / 100

        # Rho (per 1% rate)
        rho_call = K * T.values * discount * N_d2 / 100
        rho_put = -K * T.values * discount * norm.cdf(-d2) / 100
        rho = np.where(is_call, rho_call, rho_put)

        # Handle edge cases (expired or invalid)
        mask = (T.values <= 0) | (sigma <= 0) | (S <= 0) | (K <= 0)
        delta = np.where(mask, 0, delta)
        gamma = np.where(mask, 0, gamma)
        theta = np.where(mask, 0, theta)
        vega = np.where(mask, 0, vega)
        rho = np.where(mask, 0, rho)

        # Add to DataFrame
        df['delta'] = delta
        df['gamma'] = gamma
        df['theta'] = theta
        df['vega'] = vega
        df['rho'] = rho

        return df

    def batch_iv(
        self,
        prices: np.ndarray,
        S: np.ndarray,
        K: np.ndarray,
        T: np.ndarray,
        r: float,
        option_types: np.ndarray
    ) -> np.ndarray:
        """
        Calculate implied volatility for multiple options (vectorized where possible).

        Args:
            prices: Array of option prices
            S: Array of spot prices
            K: Array of strikes
            T: Array of times to expiry (in years)
            r: Risk-free rate
            option_types: Array of 'call' or 'put'

        Returns:
            Array of implied volatilities
        """
        ivs = np.zeros(len(prices))

        for i in range(len(prices)):
            if prices[i] > 0 and T[i] > 0:
                ivs[i] = self.implied_volatility(
                    prices[i], S[i], K[i], T[i], r,
                    'call' if option_types[i].lower() == 'call' else 'put'
                )

        return ivs


# Convenience functions for quick calculations
def bs_price(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    """Quick Black-Scholes price calculation."""
    calc = BlackScholesCalculator(model='black76')
    return calc.price(S, K, T, r, sigma, option_type)


def bs_delta(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    """Quick delta calculation."""
    calc = BlackScholesCalculator(model='black76')
    return calc.delta(S, K, T, r, sigma, option_type)


def bs_iv(price: float, S: float, K: float, T: float, r: float, option_type: str) -> float:
    """Quick implied volatility calculation."""
    calc = BlackScholesCalculator(model='black76')
    return calc.implied_volatility(price, S, K, T, r, option_type)
