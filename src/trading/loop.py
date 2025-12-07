import time
import pandas as pd
from datetime import datetime
from src.indicators import IndicatorEngine
from src.strategy.signals import SignalGenerator, SignalType
from src.strategy.risk import RiskManager
from src.trading.alpaca_client import AlpacaClient
from src.trading.executor import OrderExecutor
from loguru import logger

class TradingLoop:
    """Main trading loop."""
    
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
    
    def start(self):
        """Start the trading loop."""
        logger.info(f"Starting trading loop for {self.symbol}")
        self.running = True
        
        while self.running:
            try:
                self._tick()
                time.sleep(60)  # Wait for next candle
            except KeyboardInterrupt:
                logger.info("Shutting down...")
                self.running = False
            except Exception as e:
                logger.error(f"Error in trading loop: {e}")
                time.sleep(10)
    
    def _tick(self):
        """Process one tick (candle close)."""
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
        
        # Check daily loss limit
        if not self.risk.can_trade(equity):
            logger.warning("Daily loss limit reached - no new trades")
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
                self.executor.execute_signal(exit_signal, 0)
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
                    self.executor.execute_signal(signal, qty)
                    return
            
            # Short (only for non-crypto - crypto requires owning the asset to short)
            is_crypto = '/' in self.symbol
            if not is_crypto:
                signal = self.signals.check_short_entry(row, prev_row)
                if signal:
                    qty = self.risk.calculate_position_size(
                        equity, signal.price, signal.stop_loss
                    )
                    if qty > 0:
                        self.executor.execute_signal(signal, qty)
        
        # Log status
        pos_status = f"Position: {self.executor.position.side.name if self.executor.position else 'FLAT'}"
        logger.debug(f"{row.name} | Close: {row['close']:.2f} | {pos_status}")
    
    def stop(self):
        """Stop the trading loop."""
        self.running = False
        
        # Close any open position
        if self.executor.position:
            logger.info("Closing open position on shutdown")
            self.client.close_position(self.symbol)