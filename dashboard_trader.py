"""
Multi-Asset Paper Trader with Interactive Live Dashboard
Real-time terminal dashboard showing trade proximity and signal analysis.
"""
import argparse
import yaml
from dotenv import load_dotenv
import time
import os
import sys
from datetime import datetime, timedelta
from collections import defaultdict
import subprocess

def play_sound(sound_name):
    """Play a system sound asynchronously."""
    try:
        # Check if the sound file exists to avoid errors, or just try to play standard ones
        sound_path = f"/System/Library/Sounds/{sound_name}.aiff"
        if os.path.exists(sound_path):
            subprocess.Popen(['afplay', sound_path], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    except Exception:
        pass


def is_stock_market_open() -> bool:
    """Check if the US stock market is currently open.
    
    Returns True if:
    - It's a weekday (Mon-Fri)
    - Current time is between 9:30 AM and 4:00 PM ET
    """
    from zoneinfo import ZoneInfo
    now_et = datetime.now(ZoneInfo('America/New_York'))
    
    # Check if it's a weekday (0=Monday, 6=Sunday)
    if now_et.weekday() >= 5:  # Saturday or Sunday
        return False
    
    # Check market hours: 9:30 AM - 4:00 PM ET
    market_open = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
    
    return market_open <= now_et <= market_close


from src.trading.alpaca_client import AlpacaClient
from src.strategy.signals import SignalType, SignalGenerator
from src.indicators import IndicatorEngine
from src.strategy.risk import RiskManager

from src.utils.performance_tracker import PerformanceTracker
from src.utils.logger import setup_logger # Import logger setup
import pandas as pd
from loguru import logger # Import logger instance

# ANSI color codes
class Colors:
    RESET = '\033[0m'

    BOLD = '\033[1m'
    DIM = '\033[2m'
    BLINK = '\033[5m'

    # Foreground
    BLACK = '\033[30m'
    RED = '\033[31m'
    GREEN = '\033[32m'
    YELLOW = '\033[33m'
    BLUE = '\033[34m'
    MAGENTA = '\033[35m'
    CYAN = '\033[36m'
    WHITE = '\033[37m'
    BRIGHT_BLACK = '\033[90m'
    BRIGHT_RED = '\033[91m'
    BRIGHT_GREEN = '\033[92m'
    BRIGHT_YELLOW = '\033[93m'
    BRIGHT_BLUE = '\033[94m'
    BRIGHT_MAGENTA = '\033[95m'
    BRIGHT_CYAN = '\033[96m'
    BRIGHT_WHITE = '\033[97m'

    # Background
    BG_BLACK = '\033[40m'
    BG_RED = '\033[41m'
    BG_GREEN = '\033[42m'
    BG_YELLOW = '\033[43m'
    BG_BLUE = '\033[44m'
    BG_MAGENTA = '\033[45m'


def clear_screen():
    """Clear terminal screen."""
    os.system('cls' if os.name == 'nt' else 'clear')


def progress_bar(value, max_val, width=20, fill_char='█', empty_char='░',
                   color_full=Colors.GREEN, color_empty=Colors.DIM):
    """Create a progress bar."""
    if max_val == 0:
        filled = 0
    else:
        filled = int(min(1, max(0, value / max_val)) * width)
    empty = width - filled
    return f"{color_full}{fill_char * filled}{color_empty}{empty_char * empty}{Colors.RESET}"


def proximity_meter(current, threshold, width=30, label=""):
    """Show how close a value is to triggering."""
    if threshold == 0:
        pct = 0
    else:
        pct = min(1, abs(current) / abs(threshold))

    filled = int(pct * width)
    empty = width - filled

    if pct >= 0.9:
        color = Colors.BRIGHT_GREEN + Colors.BLINK
        status = "🔥 IMMINENT"
    elif pct >= 0.7:
        color = Colors.BRIGHT_GREEN
        status = "⚡ CLOSE"
    elif pct >= 0.5:
        color = Colors.BRIGHT_YELLOW
        status = "📊 BUILDING"
    elif pct >= 0.3:
        color = Colors.YELLOW
        status = "📈 FORMING"
    else:
        color = Colors.DIM
        status = "💤 WAITING"

    bar = f"{color}{'█' * filled}{Colors.DIM}{'░' * empty}{Colors.RESET}"
    return f"{bar} {pct*100:5.1f}% {status}"


def spark_line(values, width=20):
    """Create a mini sparkline chart."""
    if not values or len(values) < 2:
        return "─" * width

    chars = [' ', '▂', '▃', '▄', '▅', '▆', '▇', '█']
    min_val = min(values)
    max_val = max(values)

    if max_val == min_val:
        return '▄' * min(width, len(values))

    # Sample values to fit width
    step = max(1, len(values) // width)
    sampled = values[::step][:width]

    result = ""
    for v in sampled:
        idx = int((v - min_val) / (max_val - min_val) * 7)
        idx = min(7, max(0, idx))

        # Color based on trend
        if v > values[0]:
            result += f"{Colors.GREEN}{chars[idx]}{Colors.RESET}"
        else:
            result += f"{Colors.RED}{chars[idx]}{Colors.RESET}"

    return result


def color_percent(value):
    """Color percentage value."""
    if value > 0:
        return f"{Colors.BRIGHT_GREEN}{value:+.2f}%{Colors.RESET}"
    elif value < 0:
        return f"{Colors.BRIGHT_RED}{value:+.2f}%{Colors.RESET}"
    return f"{Colors.WHITE}{value:.2f}%{Colors.RESET}"

class DashboardTrader:
    """Trades multiple assets with interactive live dashboard."""

    def __init__(self, config: dict, symbols: list):
        self.config = config
        self.symbols = symbols
        self.client = AlpacaClient()
        self.risk_manager = RiskManager(
            risk_per_trade=config['risk']['risk_per_trade'],
            max_daily_loss=config['risk']['max_daily_loss']
        )
        # Setup persistent file logger, but MUTE console output to keep TUI clean
        setup_logger()
        logger.remove() # Remove stderr handler added by setup_logger
        logger.add(
            "logs/trading_{time:YYYY-MM-DD}.log",
            rotation="1 day", 
            retention="30 days", 
            level="DEBUG"
        )

        self.positions = {s: None for s in symbols}
        self.entry_prices = {s: None for s in symbols}
        self.stop_loss_prices = {s: None for s in symbols}
        self.entry_times = {s: None for s in symbols}
        self.bars_held = {s: 0 for s in symbols}
        self.current_data = {s: {} for s in symbols}
        self.price_history = {s: [] for s in symbols}
        self.histogram_history = {s: [] for s in symbols}
        self.last_attempt_time = {s: None for s in symbols} # Anti-spam guard

        # Inverse ETF mapping for crypto shorts (for US states without perp access)
        self.inverse_etf_config = config.get('inverse_etf', {})
        self.inverse_etf_map = self.inverse_etf_config.get('mapping', {})
        # Track which crypto symbol a synthetic short is for: {'BITI': 'BTC/USD'}
        self.synthetic_short_map = {}

        # Initialize Performance Trackers for Autonomous System
        self.trackers = {}
        for s in symbols:
            # Matches autonomous_monitor.py path expectation
            self.trackers[s] = PerformanceTracker(persist_path=f"data/trades_{s.replace('/', '_')}.json")
            # Set initial equity
            try:
                acct = self.client.get_account()
                self.trackers[s].set_initial_equity(float(acct['equity']))
            except:
                pass

        # Components
        self.indicators = IndicatorEngine(config)
        self.signals = SignalGenerator(config)

        # Stats
        self.trades = {s: [] for s in symbols}
        self.pnl = {s: 0.0 for s in symbols}
        self.activity_log = []
        self.iteration = 0

        self._sync_positions() # Sync on startup

    def _sync_positions(self):
        """Sync with actual Alpaca positions on startup."""
        self.log_activity("🔄 Syncing open positions...", Colors.CYAN)
        alpaca_positions = self.client.get_all_positions()
        
        for p in alpaca_positions:
            symbol = p['symbol']
            if symbol in self.symbols:
                self.positions[symbol] = SignalType.LONG if p['side'] == 'long' else SignalType.SHORT
                self.entry_prices[symbol] = p['entry_price']
                self.entry_times[symbol] = datetime.now() # Approximate
                self.log_activity(f"Recovered {p['side'].upper()} {symbol} @ ${p['entry_price']}", Colors.GREEN)
                # Note: We don't recover stop_loss or bars_held perfectly, but this prevents double-entry

    def log_activity(self, message: str, color: str = Colors.WHITE):
        """Add entry to activity log and persistent log file."""
        timestamp = datetime.now().strftime('%H:%M:%S')
        # UI Log
        self.activity_log.append(f"{Colors.DIM}{timestamp}{Colors.RESET} {color}{message}{Colors.RESET}")
        if len(self.activity_log) > 8:
            self.activity_log.pop(0)
        
        # File Log (strip colors for cleaner file logs)
        clean_msg = message
        logger.info(clean_msg)

    def get_position_size(self, symbol: str, price: float) -> float:
        """Calculate position size based on risk per trade."""
        account = self.client.get_account()
        equity = account['equity']
        buying_power = account['buying_power']
        
        # STOP if no buying power (prevents 403 insufficient balance errors)
        if buying_power < 10: 
            return 0.0
        
        # Use risk manager to calculate position size
        # Default stop loss at 1% (used if no signal-based SL is available)
        stop_loss_price = price * 0.99
        
        # Calculate maximum allocation per asset (Equal Weighting)
        num_symbols = len(self.symbols)
        allocation_per_asset = equity / num_symbols if num_symbols > 0 else equity
        
        # Hard cap: use the lesser of available Buying Power or target allocation
        # This prevents one asset from taking 100% of cash in a multi-asset setup
        max_trade_val = min(buying_power * 0.95, allocation_per_asset * 0.95)

        return self.risk_manager.calculate_position_size(
            equity, 
            price, 
            stop_loss_price,
            max_order_value=max_trade_val
        )

    def analyze_trade_proximity(self, symbol: str, current_row: pd.Series, prev_row: pd.Series) -> dict:
        """
        Analyze how close we are to triggering a trade.
        Updated to match ACTUAL signal logic including regime, RSI, volume, momentum filters.
        """
        analysis = {
            'long_score': 0,
            'short_score': 0,
            'long_conditions': {},
            'short_conditions': {},
            'blockers': [],
            'long_blockers': [],
            'short_blockers': []
        }

        histogram = current_row.get('histogram', 0)
        prev_histogram = prev_row.get('prev_histogram', 0) # Use pre-calculated prev if avail
        if prev_histogram == 0: prev_histogram = prev_row.get('histogram', 0)
        
        macd = current_row.get('macd', 0)
        signal = current_row.get('signal', 0)
        atr_pct = current_row.get('atr_pct', 0)
        adx = current_row.get('adx', 0)
        kalman_slope = current_row.get('kalman_slope', 0)
        regime = current_row.get('regime', 'SIDEWAYS')
        rsi = current_row.get('rsi', 50)
        rsi_rising = current_row.get('rsi_rising', True)
        prev_rsi = prev_row.get('rsi', 50)
        volume_ratio = current_row.get('volume_ratio', 1.0)

        min_atr = self.config['strategy'].get('min_atr_pct', 0.001)
        max_atr = self.config['strategy'].get('max_atr_pct', 0.0025)
        adx_threshold = self.config['strategy'].get('adx_threshold', 20)
        use_regime_filter = self.config['strategy'].get('use_regime_filter', True)
        require_rsi_confirmation = self.config['strategy'].get('require_rsi_confirmation', True)
        require_volume_confirmation = self.config['strategy'].get('require_volume_confirmation', True)
        require_momentum_persistence = self.config['strategy'].get('require_momentum_persistence', True)
        min_volume_ratio = self.config['strategy'].get('min_volume_ratio', 1.0)
        rsi_oversold = self.config['strategy'].get('rsi_oversold', 30)
        rsi_overbought = self.config['strategy'].get('rsi_overbought', 70)

        # Dynamic ADX threshold (matches signals.py logic)
        if self.config['strategy'].get('dynamic_adx', True) and atr_pct and not pd.isna(atr_pct):
            mid_vol = (min_atr + max_atr) / 2
            adx_low_vol_boost = self.config['strategy'].get('adx_low_vol_boost', 5)
            if atr_pct < mid_vol:
                adx_threshold = adx_threshold + adx_low_vol_boost
            elif atr_pct > max_atr * 0.8:
                adx_threshold = max(10, adx_threshold - 5)

        # --- SHARED FILTERS (ADX & Volatility) ---
        
        # 1. Volatility
        vol_met = False
        if atr_pct and not pd.isna(atr_pct):
            atr_pct_val = atr_pct * 100
            if min_atr * 100 <= atr_pct_val <= max_atr * 100:
                vol_met = True
            elif atr_pct_val < min_atr * 100:
                msg = f"Low Vol: {atr_pct_val:.3f}% < {min_atr*100}%"
                analysis['blockers'].append(msg)
                analysis['long_blockers'].append(msg)
                analysis['short_blockers'].append(msg)
            else:
                msg = f"High Vol: {atr_pct_val:.3f}% > {max_atr*100}%"
                analysis['blockers'].append(msg)
                analysis['long_blockers'].append(msg)
                analysis['short_blockers'].append(msg)
        
        # 2. ADX (Trend Strength)
        adx_long_met = adx > adx_threshold
        adx_short_met = adx > adx_threshold
        
        if adx < adx_threshold:
            msg = f"Weak Trend: ADX {adx:.1f} < {adx_threshold}"
            analysis['blockers'].append(msg)
            analysis['long_blockers'].append(msg)
            analysis['short_blockers'].append(msg) 

        # === LONG CONDITIONS ===
        # Points: Vol(15), ADX(15), Kalman(15), MACD(15), Hist(15), Regime(10), RSI(10), Volume(5)
        
        if vol_met: analysis['long_score'] += 15
        if adx_long_met: analysis['long_score'] += 15
        
        # Kalman
        kalman_long = kalman_slope > 0
        if kalman_long: 
            analysis['long_score'] += 15
        
        # MACD
        macd_long = macd > signal
        if macd_long:
            analysis['long_score'] += 15
            
        # Histogram (Cross OR Rising)
        hist_cross_long = prev_histogram <= 0 and histogram > 0
        hist_rising_long = histogram > prev_histogram and histogram > 0
        hist_long = hist_cross_long or hist_rising_long
        
        if hist_long:
            analysis['long_score'] += 15
        
        # REGIME FILTER (CRITICAL - blocks longs in BULL)
        regime_ok = True
        if use_regime_filter and regime == 'BULL':
            regime_ok = False
            msg = f"Regime BLOCK: BULL (no longs)"
            analysis['blockers'].append(msg)
            analysis['long_blockers'].append(msg)
        elif use_regime_filter and regime == 'BEAR':
            msg = f"Regime: BEAR (shorts preferred)"
            analysis['blockers'].append(msg)
            analysis['long_blockers'].append(msg)
        
        if regime_ok:
            analysis['long_score'] += 10
        
        # RSI Confirmation
        rsi_ok = True
        if require_rsi_confirmation:
            rsi_ok = rsi_rising or (prev_rsi < rsi_oversold and rsi > prev_rsi)
            if not rsi_ok:
                msg = f"RSI: {rsi:.0f} not rising/recovering"
                analysis['blockers'].append(msg)
                analysis['long_blockers'].append(msg)
        if rsi_ok:
            analysis['long_score'] += 10
        
        # Volume Confirmation
        volume_ok = True
        if require_volume_confirmation:
            volume_ok = volume_ratio >= min_volume_ratio if not pd.isna(volume_ratio) else True
            if not volume_ok:
                msg = f"Volume: {volume_ratio:.2f}x < {min_volume_ratio}x"
                analysis['blockers'].append(msg)
                analysis['long_blockers'].append(msg)
        if volume_ok:
            analysis['long_score'] += 5
        
        analysis['long_conditions'] = {
            'Vol': {'met': vol_met, 'desc': 'Volatility OK'},
            'ADX': {'met': adx_long_met, 'desc': f'ADX {adx:.1f} > {adx_threshold}'},
            'Kalman': {'met': kalman_long, 'desc': 'Kalman UPTREND'},
            'MACD': {'met': macd_long, 'desc': 'MACD > Signal'},
            'Hist': {'met': hist_long, 'desc': 'Hist +/Rising'},
            'Regime': {'met': regime_ok, 'desc': f'Regime: {regime}'},
            'RSI': {'met': rsi_ok, 'desc': f'RSI: {rsi:.0f}'},
            'Volume': {'met': volume_ok, 'desc': f'Vol: {volume_ratio:.2f}x'}
        }

        # === SHORT CONDITIONS ===
        
        if vol_met: analysis['short_score'] += 15
        if adx_short_met: analysis['short_score'] += 15
        
        # Kalman
        kalman_short = kalman_slope < 0
        if kalman_short:
             analysis['short_score'] += 15
             
        # MACD
        macd_short = macd < signal
        if macd_short:
            analysis['short_score'] += 15
            
        # Histogram (Cross OR Falling)
        hist_cross_short = prev_histogram >= 0 and histogram < 0
        hist_falling_short = histogram < prev_histogram and histogram < 0
        hist_short = hist_cross_short or hist_falling_short
        
        if hist_short:
            analysis['short_score'] += 15

        # REGIME FILTER (CRITICAL - blocks shorts in BEAR)
        regime_ok_short = True
        if use_regime_filter and regime == 'BEAR':
            regime_ok_short = False
            msg = f"Regime BLOCK: BEAR (no shorts)"
            analysis['blockers'].append(msg)
            analysis['short_blockers'].append(msg)
        elif use_regime_filter and regime == 'BULL':
            msg = f"Regime: BULL (longs preferred)"
            analysis['blockers'].append(msg)
            analysis['short_blockers'].append(msg)
        
        if regime_ok_short:
            analysis['short_score'] += 10
        
        # RSI Confirmation
        rsi_ok_short = True
        if require_rsi_confirmation:
            rsi_falling = not rsi_rising
            rsi_ok_short = rsi_falling or (prev_rsi > rsi_overbought and rsi < prev_rsi)
            if not rsi_ok_short:
                msg = f"RSI: {rsi:.0f} not falling/rejecting"
                analysis['blockers'].append(msg)
                analysis['short_blockers'].append(msg)
        if rsi_ok_short:
            analysis['short_score'] += 10
        
        # Volume Confirmation
        volume_ok_short = True
        if require_volume_confirmation:
            volume_ok_short = volume_ratio >= min_volume_ratio if not pd.isna(volume_ratio) else True
            if not volume_ok_short:
                msg = f"Volume: {volume_ratio:.2f}x < {min_volume_ratio}x"
                analysis['blockers'].append(msg)
                analysis['short_blockers'].append(msg)
        if volume_ok_short:
            analysis['short_score'] += 5

        analysis['short_conditions'] = {
            'Vol': {'met': vol_met, 'desc': 'Volatility OK'},
            'ADX': {'met': adx_short_met, 'desc': f'ADX {adx:.1f} > {adx_threshold}'},
            'Kalman': {'met': kalman_short, 'desc': 'Kalman DOWNTREND'},
            'MACD': {'met': macd_short, 'desc': 'MACD < Signal'},
            'Hist': {'met': hist_short, 'desc': 'Hist -/Falling'},
            'Regime': {'met': regime_ok_short, 'desc': f'Regime: {regime}'},
            'RSI': {'met': rsi_ok_short, 'desc': f'RSI: {rsi:.0f}'},
            'Volume': {'met': volume_ok_short, 'desc': f'Vol: {volume_ratio:.2f}x'}
        }

        return analysis

    def process_symbol(self, symbol: str):
        """Process signals for a single symbol."""
        try:
            # Get latest bars (historical context)
            df = self.client.get_bars(symbol, timeframe="1Min", limit=100)
            if len(df) < self.config['trading']['warmup_bars']:
                return

            # Calculate indicators on historical data
            df = self.indicators.calculate(df)

            current_row = df.iloc[-1].copy() # Copy to avoid SettingWithCopy warning
            prev_row = df.iloc[-2]
            
            # --- LIVE DATA INJECTION ---
            # Fetch real-time price to update the 'close' for display and exit checks
            live_price = self.client.get_latest_trade(symbol)
            if live_price:
                current_row['close'] = live_price
                price = live_price
            else:
                price = current_row['close'] # Fallback to bar close
            # ---------------------------

            # Store history for sparklines
            self.price_history[symbol].append(price)
            if len(self.price_history[symbol]) > 60:
                self.price_history[symbol].pop(0)

            hist = current_row.get('histogram', 0)
            self.histogram_history[symbol].append(hist if not pd.isna(hist) else 0)
            if len(self.histogram_history[symbol]) > 60:
                self.histogram_history[symbol].pop(0)

            # Store current data
            self.current_data[symbol] = {
                'price': price,
                'open': current_row['open'],
                'high': max(current_row['high'], price), # Update high if live price is higher
                'low': min(current_row['low'], price),   # Update low if live price is lower
                'close': price,
                'volume': current_row['volume'],
                'vwap': current_row.get('vwap', price),
                'macd': current_row.get('macd', 0),
                'signal': current_row.get('signal', 0),
                'histogram': current_row.get('histogram', 0),
                'prev_histogram': current_row.get('prev_histogram', 0),
                'kalman_price': current_row.get('kalman_price', price),
                'kalman_slope': current_row.get('kalman_slope', 0),
                'atr_pct': current_row.get('atr_pct', 0),
                'stoch_k': current_row.get('stoch_k', 50),
                'stoch_d': current_row.get('stoch_d', 50),
                'bb_upper': current_row.get('bb_upper', price),
                'bb_lower': current_row.get('bb_lower', price),
                'prev_close': prev_row['close'],
                'change_pct': (price - prev_row['close']) / prev_row['close'] * 100,
                'analysis': self.analyze_trade_proximity(symbol, current_row, prev_row)
            }

            # Check for exit if in position
            if self.positions[symbol]:
                self.bars_held[symbol] += 1
                exit_signal = self.signals.check_exit(
                    current_row, self.positions[symbol],
                    self.entry_prices[symbol], self.bars_held[symbol],
                    stop_loss_price=self.stop_loss_prices.get(symbol)
                )
                
                if exit_signal:
                    if exit_signal.type == SignalType.UPDATE_STOP:
                        # Update trailing stop
                        old_sl = self.stop_loss_prices[symbol]
                        self.stop_loss_prices[symbol] = exit_signal.stop_loss
                        # Reduce log spam for frequent updates
                        if self.iteration % 10 == 0: 
                             self.log_activity(f"🔄 Trailing Stop {symbol}: {old_sl:.4f} -> {exit_signal.stop_loss:.4f}", Colors.CYAN)
                        play_sound("Tink")
                    else:
                        # Actual exit
                        self._close_position(symbol, price, exit_signal.reason)
                        return

            # Check for entry if no position
            else:
                
                # Check daily loss limit
                account = self.client.get_account()
                equity = account['equity']
                if not self.risk_manager.can_trade(equity):
                    self.log_activity(f"[{symbol}] Daily loss limit reached. No new trades.", Colors.YELLOW)
                    return
                
                # GLOBAL POSITION LIMIT: Max total concurrent positions
                max_concurrent = self.config.get('risk', {}).get('max_concurrent_positions', len(self.symbols))
                open_positions = sum(1 for p in self.positions.values() if p is not None)
                if open_positions >= max_concurrent:
                    # Silently skip - too many positions open
                    return

                # Cool-down check: Don't retry failed entries for 30s
                if self.last_attempt_time[symbol]:
                     elapsed = (datetime.now() - self.last_attempt_time[symbol]).total_seconds()
                     if elapsed < 30:
                         return 

                long_signal = self.signals.check_long_entry(current_row, prev_row, symbol)
                short_signal = self.signals.check_short_entry(current_row, prev_row, symbol)

                # Get analysis to check why signals might be blocked
                analysis = self.current_data[symbol].get('analysis', {})
                long_score = analysis.get('long_score', 0)
                short_score = analysis.get('short_score', 0)
                blockers = analysis.get('blockers', [])

                if long_signal:
                    self._open_position(
                        symbol, 'buy', price, 'long_entry', 
                        stop_loss=long_signal.stop_loss
                    )
                elif short_signal:
                    # Handle crypto shorts via inverse ETF (for US states without perp access)
                    if '/' in symbol:
                        if self.inverse_etf_config.get('enabled') and symbol in self.inverse_etf_map:
                            # Route to inverse ETF: BUY BITI instead of shorting BTC/USD
                            inverse_etf = self.inverse_etf_map[symbol]
                            self._open_inverse_etf_position(
                                symbol, inverse_etf, price, 
                                stop_loss=short_signal.stop_loss
                            )
                        else:
                            # No inverse ETF available, log and skip
                            if self.iteration % 12 == 0: 
                                self.log_activity(f"⚠️ No inverse ETF for {symbol}. Skipping short.", Colors.DIM)
                        return

                    self._open_position(
                        symbol, 'sell', price, 'short_entry',
                        stop_loss=short_signal.stop_loss
                    )
                else:
                    # No signal generated - log blockers if score is high (close to triggering)
                    # Only log periodically to avoid spam
                    if (long_score >= 80 or short_score >= 80) and self.iteration % 6 == 0:
                        direction = "LONG" if long_score > short_score else "SHORT"
                        score = max(long_score, short_score)
                        # Use direction-specific blockers
                        direction_blockers = analysis.get('long_blockers' if direction == 'LONG' else 'short_blockers', [])
                        blocker_summary = ", ".join(direction_blockers[:3]) if direction_blockers else "Unknown"
                        self.log_activity(
                            f"⏸️ [{symbol}] {direction} blocked @ {score:.0f}%: {blocker_summary}", 
                            Colors.YELLOW
                        )

        except Exception as e:
            err_msg = str(e).lower()
            if "unauthorized" in err_msg or "401" in err_msg:
                self.log_activity(f"[{symbol}] 🛑 API Auth Error: Please check your API Keys in .env", Colors.BRIGHT_RED)
                self.running = False # Stop the bot
            else:
                self.log_activity(f"[{symbol}] Error: {e}", Colors.RED)


    def _open_position(self, symbol: str, side: str, price: float, reason: str, stop_loss: float = None):
        """Open a new position."""
        # Check Spread BEFORE trading (Cost Protection)
        try:
            quote = self.client.get_latest_quote(symbol)
            if quote:
                spread = quote['ask'] - quote['bid']
                spread_pct = spread / quote['bid']
                # Use config value, default to 0.5% if missing (relaxed from 0.3%)
                max_spread = self.config['risk'].get('max_spread_pct', 0.005)
                
                if spread_pct > max_spread:
                    self.log_activity(f"⚠️ High Spread {symbol}: {spread_pct*100:.2f}% > {max_spread*100:.2f}%. SKIPPING.", Colors.YELLOW)
                    self.last_attempt_time[symbol] = datetime.now()
                    return
        except Exception as e:
            self.log_activity(f"Spread check failed: {e}", Colors.YELLOW)
            # Proceed with caution or return? Proceeding for now but logging it.

        qty = self.get_position_size(symbol, price)
        if qty <= 0:
            self.log_activity(f"⚠️ Insufficient BP for {symbol}. Skipping.", Colors.DIM)
            self.last_attempt_time[symbol] = datetime.now()
            return

        try:
            # Use submit_market_order instead of place_order
            order = self.client.submit_market_order(symbol, qty, side) 
            self.positions[symbol] = SignalType.LONG if side == 'buy' else SignalType.SHORT
            self.entry_prices[symbol] = price
            self.stop_loss_prices[symbol] = stop_loss
            self.entry_times[symbol] = datetime.now()
            self.bars_held[symbol] = 0

            color = Colors.BRIGHT_GREEN if side == 'buy' else Colors.BRIGHT_RED
            sl_str = f" | SL: ${stop_loss:.4f}" if stop_loss else ""
            self.log_activity(f"🚀 OPENED {side.upper()} {symbol} @ ${price:.4f}{sl_str}", color)
            play_sound("Hero")
            # Set cooldown even on success to prevent double-entry if state lags
            self.last_attempt_time[symbol] = datetime.now()
        except Exception as e:
            err_str = str(e)
            if "insufficient balance" in err_str or "code': 40310000" in err_str:
                 self.log_activity(f"⚠️ Funds Exhausted (API Rejected) for {symbol}. Cooldown 60s.", Colors.YELLOW)
                 # Longer cooldown for funds issues
                 self.last_attempt_time[symbol] = datetime.now() + timedelta(seconds=30) 
            else:
                 self.log_activity(f"Order failed {symbol}: {e}", Colors.RED)
                 self.last_attempt_time[symbol] = datetime.now()


    def _open_inverse_etf_position(self, crypto_symbol: str, etf_symbol: str, crypto_price: float, stop_loss: float = None):
        """Open inverse ETF position as synthetic short for crypto.
        
        When we want to SHORT BTC/USD, we BUY the inverse ETF (BITI) instead.
        This allows 'shorting' crypto via Alpaca in US states without perp access.
        """
        # Check if stock market is open (ETFs only trade during market hours)
        if not is_stock_market_open():
            if self.iteration % 60 == 0:  # Log once per ~5 min at 5s interval
                self.log_activity(f"⏰ Market closed. Skipping {etf_symbol} short for {crypto_symbol}.", Colors.DIM)
            return
        
        # Get ETF price for position sizing
        try:
            etf_price = self.client.get_latest_trade(etf_symbol)
            if not etf_price:
                self.log_activity(f"⚠️ Cannot get price for {etf_symbol}. Skipping inverse short.", Colors.YELLOW)
                return
        except Exception as e:
            self.log_activity(f"⚠️ Failed to get {etf_symbol} price: {e}", Colors.YELLOW)
            return

        # Calculate position size based on ETF price (stocks trade in whole shares)
        qty = self.get_position_size(etf_symbol, etf_price)
        qty = int(qty)  # ETFs trade in whole shares only
        
        if qty <= 0:
            self.log_activity(f"⚠️ Insufficient BP for {etf_symbol}. Skipping inverse short.", Colors.DIM)
            self.last_attempt_time[crypto_symbol] = datetime.now()
            return

        try:
            # BUY the inverse ETF (this goes up when crypto goes down)
            order = self.client.submit_market_order(etf_symbol, qty, 'buy')
            
            # Track as a SHORT on the original crypto symbol
            self.positions[crypto_symbol] = SignalType.SHORT
            self.entry_prices[crypto_symbol] = crypto_price  # Track crypto price for PnL display
            self.stop_loss_prices[crypto_symbol] = stop_loss
            self.entry_times[crypto_symbol] = datetime.now()
            self.bars_held[crypto_symbol] = 0
            
            # Track the mapping so we know to sell the ETF when closing
            self.synthetic_short_map[crypto_symbol] = {
                'etf_symbol': etf_symbol,
                'etf_qty': qty,
                'etf_entry_price': etf_price
            }

            sl_str = f" | SL: ${stop_loss:.4f}" if stop_loss else ""
            self.log_activity(
                f"📉 OPENED SHORT {crypto_symbol} via {etf_symbol} ({qty} shares @ ${etf_price:.2f}){sl_str}", 
                Colors.BRIGHT_MAGENTA
            )
            play_sound("Hero")
            self.last_attempt_time[crypto_symbol] = datetime.now()
            
        except Exception as e:
            err_str = str(e)
            if "insufficient balance" in err_str or "code': 40310000" in err_str:
                self.log_activity(f"⚠️ Funds Exhausted for {etf_symbol}. Cooldown 60s.", Colors.YELLOW)
                self.last_attempt_time[crypto_symbol] = datetime.now() + timedelta(seconds=30)
            else:
                self.log_activity(f"Inverse ETF order failed {etf_symbol}: {e}", Colors.RED)
                self.last_attempt_time[crypto_symbol] = datetime.now()


    def _close_position(self, symbol: str, price: float, reason: str):
        """Close existing position."""
        try:
            # Check if this is a synthetic short (inverse ETF)
            if symbol in self.synthetic_short_map:
                self._close_inverse_etf_position(symbol, price, reason)
                return
            
            # 1. Verify position still exists on Alpaca
            # If user sold manually, this will be None
            real_pos = self.client.get_position(symbol)
            
            if not real_pos:
                self.log_activity(f"ℹ️ Position {symbol} already closed externally.", Colors.YELLOW)
                # Force clear local state
                self._clear_local_position(symbol)
                return

            # 2. Attempt to close
            # Use explicit Market Order instead of close_position endpoint (more reliable for Crypto)
            qty = real_pos['qty']
            if self.positions[symbol] == SignalType.LONG:
                side = 'sell'
            else:
                side = 'buy' # Buy back to close short
            
            order_id = self.client.submit_market_order(symbol, qty, side)
            if not order_id:
                raise Exception("Alpaca rejected close order")

            # 3. Success - Update Stats
            entry = self.entry_prices[symbol]
            if self.positions[symbol] == SignalType.LONG:
                pnl_pct = (price - entry) / entry * 100
            else:
                pnl_pct = (entry - price) / entry * 100

            self.pnl[symbol] += pnl_pct
            self.trades[symbol].append({
                'entry': entry, 'exit': price, 'pnl_pct': pnl_pct,
                'bars_held': self.bars_held[symbol], 'reason': reason
            })

            color = Colors.BRIGHT_GREEN if pnl_pct > 0 else Colors.BRIGHT_RED
            emoji = "💰" if pnl_pct > 0 else "📉"
            self.log_activity(f"{emoji} CLOSED {symbol} | Est PnL: {pnl_pct:+.2f}% ({reason})", color)
            play_sound("Ping" if pnl_pct > 0 else "Basso")
            
            # Record for Autonomous System
            if symbol in self.trackers:
                self.trackers[symbol].record_trade(
                    symbol=symbol,
                    side=self.positions[symbol].name.lower(),
                    entry_price=entry,
                    exit_price=price,
                    qty=qty,
                    bars_held=self.bars_held[symbol],
                    exit_reason=reason
                )

            self._clear_local_position(symbol)

        except Exception as e:
            self.log_activity(f"⚠️ Close failed {symbol}: {e}. Retrying...", Colors.RED)
            # Do NOT clear position state so it retries next loop if it was a real error

    def _close_inverse_etf_position(self, crypto_symbol: str, crypto_price: float, reason: str):
        """Close a synthetic short by selling the inverse ETF."""
        try:
            etf_info = self.synthetic_short_map[crypto_symbol]
            etf_symbol = etf_info['etf_symbol']
            
            # Verify ETF position exists
            real_pos = self.client.get_position(etf_symbol)
            if not real_pos:
                self.log_activity(f"ℹ️ Inverse ETF {etf_symbol} already closed externally.", Colors.YELLOW)
                self._clear_local_position(crypto_symbol)
                del self.synthetic_short_map[crypto_symbol]
                return
            
            # Sell the inverse ETF to close the synthetic short
            qty = real_pos['qty']
            order_id = self.client.submit_market_order(etf_symbol, qty, 'sell')
            if not order_id:
                raise Exception(f"Alpaca rejected close order for {etf_symbol}")
            
            # Calculate PnL based on crypto movement (since that's what we're tracking)
            entry = self.entry_prices[crypto_symbol]
            # For shorts, profit when price goes DOWN
            pnl_pct = (entry - crypto_price) / entry * 100
            
            self.pnl[crypto_symbol] += pnl_pct
            self.trades[crypto_symbol].append({
                'entry': entry, 'exit': crypto_price, 'pnl_pct': pnl_pct,
                'bars_held': self.bars_held[crypto_symbol], 'reason': reason
            })
            
            color = Colors.BRIGHT_GREEN if pnl_pct > 0 else Colors.BRIGHT_RED
            emoji = "💰" if pnl_pct > 0 else "📉"
            self.log_activity(
                f"{emoji} CLOSED SHORT {crypto_symbol} (sold {etf_symbol}) | Est PnL: {pnl_pct:+.2f}% ({reason})", 
                color
            )
            play_sound("Ping" if pnl_pct > 0 else "Basso")
            
            # Record for Autonomous System
            if crypto_symbol in self.trackers:
                self.trackers[crypto_symbol].record_trade(
                    symbol=crypto_symbol,
                    side='short',
                    entry_price=entry,
                    exit_price=crypto_price,
                    qty=qty, # Uses ETF qty
                    bars_held=self.bars_held[crypto_symbol],
                    exit_reason=reason
                )

            self._clear_local_position(crypto_symbol)
            del self.synthetic_short_map[crypto_symbol]
            
        except Exception as e:
            self.log_activity(f"⚠️ Close inverse ETF failed {crypto_symbol}: {e}. Retrying...", Colors.RED)


    def _clear_local_position(self, symbol):
        """Helper to reset position state."""
        self.positions[symbol] = None
        self.entry_prices[symbol] = None
        self.stop_loss_prices[symbol] = None
        self.entry_times[symbol] = None
        self.bars_held[symbol] = 0

    def render_dashboard(self):
        """Render the interactive dashboard in compact mode."""
        clear_screen()
        now = datetime.now()

        # --- HEADER ---
        print(f"{Colors.BOLD}{Colors.BRIGHT_CYAN}╔════════════════════════════════════════════════════════════════════════════════════════════╗{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.BRIGHT_CYAN}║{Colors.RESET} {Colors.BOLD}🎯 PREDICTIVE ALPHA SCALPER{Colors.RESET} | {Colors.DIM}{now.strftime('%H:%M:%S')} | Iteration #{self.iteration:<4}{Colors.RESET}                           {Colors.BOLD}{Colors.BRIGHT_CYAN}║{Colors.RESET}")
        
        # Account Info Line
        try:
            account = self.client.get_account()
            equity = float(account['equity'])
            buying_power = float(account['buying_power'])
            print(f"{Colors.BOLD}{Colors.BRIGHT_CYAN}║{Colors.RESET} 💰 Eq: {Colors.BOLD}${equity:,.0f}{Colors.RESET} | BP: ${buying_power:,.0f} | ", end="")
            total_pnl = sum(self.pnl.values())
            print(f"Sess PnL: {color_percent(total_pnl)} | Trades: {sum(len(t) for t in self.trades.values()):<3}                      {Colors.BOLD}{Colors.BRIGHT_CYAN}║{Colors.RESET}")
        except:
             print(f"{Colors.BOLD}{Colors.BRIGHT_CYAN}║{Colors.RESET} ⏳ Loading Account...                                                                  {Colors.BOLD}{Colors.BRIGHT_CYAN}║{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.BRIGHT_CYAN}╠════════════════════════════════════════════════════════════════════════════════════════════╣{Colors.RESET}")
        
        # --- TABLE HEADER ---
        # Symbol | Price | Chg% | Trend | Signal Status | Position | PnL | Actions
        print(f"{Colors.BOLD}{Colors.BRIGHT_CYAN}║{Colors.RESET} {Colors.DIM}{'SYMBOL':<9} {'PRICE':<10} {'24h%':<7} {'MACD':<6} {'STATUS (PROXIMITY)':<22} {'POSITION':<10} {'PNL %':<9} {'HELD':<4}{Colors.RESET} {Colors.BOLD}{Colors.BRIGHT_CYAN}║{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.BRIGHT_CYAN}╟────────────────────────────────────────────────────────────────────────────────────────────╢{Colors.RESET}")

        # --- ROWS ---
        for symbol in self.symbols:
            data = self.current_data.get(symbol, {})
            if not data:
                print(f"{Colors.BOLD}{Colors.BRIGHT_CYAN}║{Colors.RESET} {symbol:<9} {Colors.DIM}Loading...{Colors.RESET}" + " "*70 + f"{Colors.BOLD}{Colors.BRIGHT_CYAN}║{Colors.RESET}")
                continue

            price = data.get('price', 0)
            change_pct = data.get('change_pct', 0)
            analysis = data.get('analysis', {})
            
            # 1. Price Column
            p_color = Colors.GREEN if change_pct > 0 else Colors.RED if change_pct < 0 else Colors.WHITE
            price_str = f"{p_color}${price:<9.4f}{Colors.RESET}"
            
            # 2. Change Column
            chg_str = f"{p_color}{change_pct:+.2f}%{Colors.RESET}"

            # 3. MACD Trend (Mini Spark/Icon)
            macd = data.get('macd', 0)
            signal = data.get('signal', 0)
            hist = data.get('histogram', 0)
            trend_icon = "↗" if macd > signal else "↘"
            trend_color = Colors.GREEN if hist > 0 else Colors.RED
            trend_str = f"{trend_color}{trend_icon} {hist:+.1f}{Colors.RESET}"

            # 4. Status / Signal Proximity
            long_score = analysis.get('long_score', 0)
            short_score = analysis.get('short_score', 0)
            
            if long_score > short_score:
                score = long_score
                color = Colors.GREEN if score > 50 else Colors.DIM
                direction = "BUY"
            else:
                score = short_score
                color = Colors.RED if score > 50 else Colors.DIM
                direction = "SELL"
            
            # Compact bar: [|||||     ]
            bar_len = 10
            filled = int((score / 100) * bar_len)
            bar_str = f"{color}{'|'*filled}{Colors.DIM}{'.'*(bar_len-filled)}{Colors.RESET}"
            status_str = f"{direction[:1]}{bar_str} {score:.0f}%"

            # 5. Position & PnL
            pos = self.positions[symbol]
            if pos == SignalType.LONG:
                pos_str = f"{Colors.BG_GREEN}{Colors.BLACK} LONG {Colors.RESET}"
                entry = self.entry_prices[symbol]
                unrealized = (price - entry) / entry * 100
                pnl_str = color_percent(unrealized)
                bars_held = str(self.bars_held[symbol])
            elif pos == SignalType.SHORT:
                pos_str = f"{Colors.BG_RED}{Colors.BLACK} SHORT{Colors.RESET}"
                entry = self.entry_prices[symbol]
                unrealized = (entry - price) / entry * 100
                pnl_str = color_percent(unrealized)
                bars_held = str(self.bars_held[symbol])
            else:
                pos_str = f"{Colors.DIM} FLAT {Colors.RESET}"
                pnl_str = f"{Colors.DIM} --  {Colors.RESET}"
                bars_held = "-"

            # PRINT ROW
            # Formatting must account for ANSI codes taking up "length" but not visible space
            # We construct the visual string carefully
            row = f"{Colors.BOLD}{Colors.BRIGHT_CYAN}║{Colors.RESET} {Colors.BOLD}{symbol:<9}{Colors.RESET} {price_str} {chg_str:<7} {trend_str:<15} {status_str:<32} {pos_str:<16} {pnl_str:<18} {bars_held:<4} {Colors.BOLD}{Colors.BRIGHT_CYAN}║{Colors.RESET}"
            print(row)

        print(f"{Colors.BOLD}{Colors.BRIGHT_CYAN}╚════════════════════════════════════════════════════════════════════════════════════════════╝{Colors.RESET}")

        # --- LOG SECTION ---
        print(f"\n{Colors.DIM}  Activity Log (Latest 5):{Colors.RESET}")
        if self.activity_log:
            for entry in self.activity_log[-5:]:
                print(f"  {entry}")
        else:
            print(f"  {Colors.DIM}Waiting for market activity...{Colors.RESET}")
        
        # Footer
        print(f"\n{Colors.DIM}  [Ctrl+C] Quit | Interval: {self.interval}s | 'Fab 5' Portfolio Active{Colors.RESET}")


    def run(self, interval: int = 60):
        """Main trading loop."""
        self.running = True
        self.interval = interval
        self.iteration = 0
        self.log_activity("🚀 Dashboard started", Colors.CYAN)

        try:
            while self.running:
                try:
                    self.iteration += 1
                    
                    # Periodic Sync (Every ~5 mins) to catch external fills or drifts
                    if self.iteration % 60 == 0:
                         self._sync_positions()

                    for symbol in self.symbols:
                        self.process_symbol(symbol)

                    self.render_dashboard()
                    time.sleep(interval)
                
                except KeyboardInterrupt:
                    raise  # Re-raise to be caught by outer block
                except Exception as e:
                    err_msg = str(e).lower()
                    if "unauthorized" in err_msg or "401" in err_msg:
                        self.log_activity("🛑 API Auth Error: Keys rejected. Check .env.", Colors.BRIGHT_RED)
                        self.running = False
                        break
                    
                    self.log_activity(f"Error: {e}. Retrying in 5s...", Colors.RED)
                    self.render_dashboard() # Force re-render to show error
                    time.sleep(5)

        except KeyboardInterrupt:
            self.log_activity("Shutdown initiated by user (Ctrl+C)", Colors.YELLOW)
        finally:
            self.running = False
            self.print_final_summary()

    def print_final_summary(self):
        """Print final summary."""
        clear_screen()
        print(f"\n{Colors.BOLD}{Colors.BRIGHT_CYAN}{'═' * 60}{Colors.RESET}")
        print(f"{Colors.BOLD}  FINAL TRADING SUMMARY{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.BRIGHT_CYAN}{'═' * 60}{Colors.RESET}\n")

        total_trades = 0
        total_pnl = 0
        total_wins = 0

        for symbol in self.symbols:
            trades = self.trades[symbol]
            total_trades += len(trades)
            total_pnl += self.pnl[symbol]
            if trades:
                wins = sum(1 for t in trades if t['pnl_pct'] > 0)
                total_wins += wins
                wr = wins / len(trades) * 100
                print(f"  {Colors.BOLD}{symbol}{Colors.RESET}: {len(trades)} trades | {wins} wins | {wr:.0f}% WR | {color_percent(self.pnl[symbol])}")
            else:
                print(f"  {Colors.BOLD}{symbol}{Colors.RESET}: No trades")
        print()

        print(f"\n{Colors.BOLD}{'─' * 60}{Colors.RESET}")
        overall_wr = (total_wins / total_trades * 100) if total_trades > 0 else 0
        print(f"  {Colors.BOLD}TOTAL:{Colors.RESET} {total_trades} trades | {overall_wr:.0f}% WR | {color_percent(total_pnl)}")
        print()


def main():
    load_dotenv(override=True)

    parser = argparse.ArgumentParser(description="Interactive Dashboard Trader")
    parser.add_argument('--symbols', nargs='+', default=['DOGE/USD', 'LINK/USD'],
                        help='Symbols to trade')
    parser.add_argument('--interval', type=int, default=5,
                        help='Seconds between updates (default: 5)')
    parser.add_argument('--config', default='config/settings.yaml')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Initialize logger
    # Assuming setup_logger is defined elsewhere or directly in main
    # For now, a basic logger or no logger setup for simplicity in this snippet
    # from src.utils.logger import setup_logger
    # setup_logger() 

    dashboard_trader = DashboardTrader(config, args.symbols)
    dashboard_trader.run(args.interval)

if __name__ == "__main__":
    main()
