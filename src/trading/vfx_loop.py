"""
Enhanced trading loop with visual effects and sounds.
"""
import time
import pandas as pd
from datetime import datetime
from src.indicators import IndicatorEngine
from src.strategy.signals import SignalGenerator, SignalType
from src.strategy.risk import RiskManager
from src.trading.alpaca_client import AlpacaClient
from src.trading.executor import OrderExecutor
from src.utils.vfx import *
from loguru import logger

class VFXTradingLoop:
    """Trading loop with cool visual effects."""

    def __init__(self, config: dict, symbol: str):
        self.config = config
        self.symbol = symbol

        self.client = AlpacaClient()
        self.indicators = IndicatorEngine(config)
        self.signals = SignalGenerator(config)
        self.risk = RiskManager(
            risk_per_trade=config['risk']['risk_per_trade'],
            max_daily_loss=config['risk']['max_daily_loss']
        )
        self.executor = OrderExecutor(self.client, symbol)

        self.warmup = config['trading']['warmup_bars']
        self.running = False

        # Statistics tracking
        self.trade_count = 0
        self.wins = 0
        self.losses = 0
        self.total_pnl = 0
        self.trade_pnls = []
        self.initial_equity = 0
        self.start_time = None

    def start(self):
        """Start the trading loop with VFX."""
        clear_screen()
        print_banner()

        # Get initial account
        account = self.client.get_account()
        self.initial_equity = account['equity']
        self.start_time = time.time()

        print(f"\n{Colors.BRIGHT_CYAN}{'═'*60}{Colors.RESET}")
        print(f"{Colors.BRIGHT_GREEN}✓{Colors.RESET} Trading bot initialized")
        print(f"{Colors.BRIGHT_GREEN}✓{Colors.RESET} Connected to Alpaca (Paper Trading)")
        print(f"{Colors.BRIGHT_GREEN}✓{Colors.RESET} Symbol: {Colors.BRIGHT_YELLOW}{self.symbol}{Colors.RESET}")
        print(f"{Colors.BRIGHT_GREEN}✓{Colors.RESET} Starting equity: {Colors.BRIGHT_GREEN}${self.initial_equity:,.2f}{Colors.RESET}")
        print(f"{Colors.BRIGHT_CYAN}{'═'*60}{Colors.RESET}\n")

        logger.info(f"Starting VFX trading loop for {self.symbol}")
        self.running = True

        while self.running:
            try:
                self._tick()
                print_waiting()
                time.sleep(15)  # Check every 15 seconds for faster response
            except KeyboardInterrupt:
                print(f"\n\n{Colors.BRIGHT_YELLOW}🛑 Shutting down gracefully...{Colors.RESET}")
                self.running = False
            except Exception as e:
                print_error(str(e))
                logger.error(f"Error in trading loop: {e}")
                time.sleep(10)

    def _tick(self):
        """Process one tick with visual effects."""
        # Get latest data
        df = self.client.get_bars(self.symbol, limit=self.warmup + 10)

        if len(df) < self.warmup:
            logger.warning(f"Not enough data: {len(df)} < {self.warmup}")
            return

        # Calculate indicators
        df = self.indicators.calculate(df)

        row = df.iloc[-1]
        prev_row = df.iloc[-2]

        # Get account info
        account = self.client.get_account()
        equity = account['equity']
        session_pnl = equity - self.initial_equity

        # Build statistics dashboard
        stats = {
            'symbol': self.symbol,
            'equity': equity,
            'session_pnl': session_pnl,
            'total_trades': self.trade_count,
            'wins': self.wins,
            'losses': self.losses,
            'avg_pnl': sum(self.trade_pnls) / len(self.trade_pnls) if self.trade_pnls else 0,
            'best_trade': max(self.trade_pnls) if self.trade_pnls else 0,
            'worst_trade': min(self.trade_pnls) if self.trade_pnls else 0,
            'position': None,
            'session_duration': time.time() - self.start_time
        }

        # Add current position if exists
        if self.executor.position:
            current_price = row['close']
            if self.executor.position.side == SignalType.LONG:
                unrealized = (current_price - self.executor.position.entry_price) * self.executor.position.qty
            else:
                unrealized = (self.executor.position.entry_price - current_price) * self.executor.position.qty

            stats['position'] = {
                'side': self.executor.position.side.name,
                'entry': self.executor.position.entry_price,
                'unrealized_pnl': unrealized
            }

        # Clear screen and show dashboard
        clear_screen()
        print_banner()
        print_dashboard(stats)

        # Check daily loss limit
        if not self.risk.can_trade(equity):
            print(f"{Colors.BRIGHT_RED}⚠️  DAILY LOSS LIMIT REACHED - NO NEW TRADES{Colors.RESET}")
            return

        # Check stop loss first
        if self.executor.position:
            self.executor.check_stop_loss(row['close'])
            self.executor.increment_candles_held()

        # Check exits
        if self.executor.position:
            exit_signal = self.signals.check_exit(
                row,
                self.executor.position.side,
                self.executor.position.entry_price,
                self.executor.position.candles_held
            )
            if exit_signal:
                # Calculate P&L
                if self.executor.position.side == SignalType.LONG:
                    pnl = (exit_signal.price - self.executor.position.entry_price) * self.executor.position.qty
                else:
                    pnl = (self.executor.position.entry_price - exit_signal.price) * self.executor.position.qty

                # Print exit with VFX
                print_exit(
                    self.executor.position.side.name,
                    self.executor.position.entry_price,
                    exit_signal.price,
                    pnl,
                    exit_signal.reason
                )

                self.executor.execute_signal(exit_signal, 0)

                # Update statistics
                self.trade_count += 1
                self.trade_pnls.append(pnl)
                if pnl > 0:
                    self.wins += 1
                else:
                    self.losses += 1

                # Update daily P&L
                if self.executor.trades:
                    last_trade = self.executor.trades[-1]
                    self.risk.update_daily_pnl(last_trade.pnl)

        # Check entries
        if self.executor.position is None:
            # Long
            signal = self.signals.check_long_entry(row, prev_row)
            if signal:
                qty = self.risk.calculate_position_size(
                    equity, signal.price, signal.stop_loss
                )
                if qty > 0:
                    # Print long entry with VFX
                    print_long_entry(self.symbol, signal.price, qty, signal.stop_loss)

                    self.executor.execute_signal(signal, qty)
                    return

            # Short (only for non-crypto)
            is_crypto = '/' in self.symbol
            if not is_crypto:
                signal = self.signals.check_short_entry(row, prev_row)
                if signal:
                    qty = self.risk.calculate_position_size(
                        equity, signal.price, signal.stop_loss
                    )
                    if qty > 0:
                        # Print short entry with VFX
                        print_short_entry(self.symbol, signal.price, qty, signal.stop_loss)

                        self.executor.execute_signal(signal, qty)

        # Print status
        pos_status = None
        if self.executor.position:
            pos_status = f"{self.executor.position.side.name} @ ${self.executor.position.entry_price:,.2f}"

        print_status(self.symbol, row['close'], pos_status, equity)
        print_separator()

    def stop(self):
        """Stop the trading loop."""
        self.running = False

        # Close any open position
        if self.executor.position:
            logger.info("Closing open position on shutdown")
            self.client.close_position(self.symbol)

        # Print final summary
        account = self.client.get_account()
        final_equity = account['equity']
        total_pnl = final_equity - self.initial_equity

        print(f"\n{Colors.BRIGHT_CYAN}{'═'*60}{Colors.RESET}")
        print(f"{Colors.BRIGHT_MAGENTA}{Colors.BOLD}📊 TRADING SESSION SUMMARY 📊{Colors.RESET}")
        print(f"{Colors.BRIGHT_CYAN}{'═'*60}{Colors.RESET}")
        print(f"{Colors.BRIGHT_WHITE}Total Trades:   {Colors.BRIGHT_YELLOW}{self.trade_count}{Colors.RESET}")
        print(f"{Colors.BRIGHT_WHITE}Starting Equity: {Colors.BRIGHT_CYAN}${self.initial_equity:,.2f}{Colors.RESET}")
        print(f"{Colors.BRIGHT_WHITE}Final Equity:    {Colors.BRIGHT_CYAN}${final_equity:,.2f}{Colors.RESET}")

        color = Colors.BRIGHT_GREEN if total_pnl >= 0 else Colors.BRIGHT_RED
        print(f"{Colors.BRIGHT_WHITE}Total P&L:       {color}${total_pnl:+,.2f}{Colors.RESET}")
        print(f"{Colors.BRIGHT_CYAN}{'═'*60}{Colors.RESET}\n")
