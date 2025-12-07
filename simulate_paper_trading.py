"""
Simulate paper trading for demonstration without requiring API credentials.
"""
import yaml
import pandas as pd
import numpy as np
import time
from datetime import datetime, timedelta
from src.indicators import IndicatorEngine
from src.strategy.signals import SignalGenerator, SignalType
from src.strategy.risk import RiskManager
from src.utils.logger import setup_logger

class SimulatedPaperTrading:
    """Simulated paper trading for testing the loop logic."""

    def __init__(self, config: dict, symbol: str):
        self.config = config
        self.symbol = symbol
        self.indicators = IndicatorEngine(config)
        self.signals = SignalGenerator(config)
        self.risk = RiskManager(
            risk_per_trade=config['risk']['risk_per_trade'],
            max_daily_loss=config['risk']['max_daily_loss']
        )

        self.warmup = config['trading']['warmup_bars']
        self.running = False
        self.equity = 100000
        self.position = None
        self.trades = []

        # Generate base historical data
        self.logger = setup_logger()
        self.historical_data = self._generate_initial_data()
        self.current_bar = self.warmup

    def _generate_initial_data(self):
        """Generate initial historical data."""
        np.random.seed(int(time.time()))
        n_bars = 150
        base_price = 450

        timestamps = [datetime.now() - timedelta(minutes=n_bars-i) for i in range(n_bars)]
        close = np.zeros(n_bars)
        close[0] = base_price

        for i in range(1, n_bars):
            drift = np.random.choice([-0.0002, 0, 0.0002])
            volatility = 0.002
            close[i] = close[i-1] * (1 + drift + np.random.randn() * volatility)

        bar_volatility = 0.0015
        high = close * (1 + np.abs(np.random.randn(n_bars)) * bar_volatility)
        low = close * (1 - np.abs(np.random.randn(n_bars)) * bar_volatility)
        open_price = close + np.random.randn(n_bars) * bar_volatility * close
        volume = np.random.randint(100000, 1000000, n_bars)

        df = pd.DataFrame({
            'timestamp': timestamps,
            'open': open_price,
            'high': high,
            'low': low,
            'close': close,
            'volume': volume
        })
        df.set_index('timestamp', inplace=True)
        return df

    def _generate_next_bar(self):
        """Generate the next price bar."""
        last_close = self.historical_data.iloc[-1]['close']
        drift = np.random.choice([-0.0002, 0, 0.0002])
        volatility = 0.002
        new_close = last_close * (1 + drift + np.random.randn() * volatility)

        bar_volatility = 0.0015
        new_high = new_close * (1 + abs(np.random.randn()) * bar_volatility)
        new_low = new_close * (1 - abs(np.random.randn()) * bar_volatility)
        new_open = new_close + np.random.randn() * bar_volatility * new_close
        new_volume = np.random.randint(100000, 1000000)

        timestamp = self.historical_data.index[-1] + timedelta(minutes=1)

        new_row = pd.DataFrame({
            'open': [new_open],
            'high': [new_high],
            'low': [new_low],
            'close': [new_close],
            'volume': [new_volume]
        }, index=[timestamp])

        self.historical_data = pd.concat([self.historical_data, new_row])
        return new_row

    def _tick(self):
        """Process one tick."""
        # Generate next bar
        new_bar = self._generate_next_bar()

        # Get recent data for indicators
        df = self.historical_data.tail(self.warmup + 10).copy()

        # Calculate indicators
        df = self.indicators.calculate(df)

        row = df.iloc[-1]
        prev_row = df.iloc[-2]

        # Check daily loss limit
        if not self.risk.can_trade(self.equity):
            self.logger.warning("Daily loss limit reached - no new trades")
            return

        # Check stop loss first
        if self.position:
            if self.position['side'] == SignalType.LONG and row['low'] <= self.position['stop_loss']:
                exit_price = self.position['stop_loss']
                pnl = (exit_price - self.position['entry_price']) * self.position['qty']
                self.equity += pnl
                self.trades.append({
                    'side': self.position['side'],
                    'entry': self.position['entry_price'],
                    'exit': exit_price,
                    'pnl': pnl,
                    'reason': 'stop_loss'
                })
                self.logger.info(f"❌ STOP LOSS: {self.position['side'].name} @ ${exit_price:.2f}, PnL: ${pnl:.2f}")
                self.position = None
                return
            elif self.position['side'] == SignalType.SHORT and row['high'] >= self.position['stop_loss']:
                exit_price = self.position['stop_loss']
                pnl = (self.position['entry_price'] - exit_price) * self.position['qty']
                self.equity += pnl
                self.trades.append({
                    'side': self.position['side'],
                    'entry': self.position['entry_price'],
                    'exit': exit_price,
                    'pnl': pnl,
                    'reason': 'stop_loss'
                })
                self.logger.info(f"❌ STOP LOSS: {self.position['side'].name} @ ${exit_price:.2f}, PnL: ${pnl:.2f}")
                self.position = None
                return

            self.position['candles_held'] += 1

        # Check exits
        if self.position:
            exit_signal = self.signals.check_exit(
                row,
                self.position['side'],
                self.position['entry_price'],
                self.position['candles_held']
            )
            if exit_signal:
                exit_price = exit_signal.price
                if self.position['side'] == SignalType.LONG:
                    pnl = (exit_price - self.position['entry_price']) * self.position['qty']
                else:
                    pnl = (self.position['entry_price'] - exit_price) * self.position['qty']

                self.equity += pnl
                self.risk.update_daily_pnl(pnl)
                self.trades.append({
                    'side': self.position['side'],
                    'entry': self.position['entry_price'],
                    'exit': exit_price,
                    'pnl': pnl,
                    'reason': exit_signal.reason
                })
                self.logger.info(f"✅ EXIT: {self.position['side'].name} @ ${exit_price:.2f}, PnL: ${pnl:.2f} - {exit_signal.reason}")
                self.position = None

        # Check entries
        if self.position is None:
            # Long
            signal = self.signals.check_long_entry(row, prev_row)
            if signal:
                qty = self.risk.calculate_position_size(
                    self.equity, signal.price, signal.stop_loss
                )
                if qty > 0:
                    self.position = {
                        'side': SignalType.LONG,
                        'entry_price': signal.price,
                        'stop_loss': signal.stop_loss,
                        'qty': qty,
                        'candles_held': 0
                    }
                    self.logger.info(f"🟢 LONG ENTRY: ${signal.price:.2f}, Qty: {qty:.0f}, Stop: ${signal.stop_loss:.2f}")
                    return

            # Short
            signal = self.signals.check_short_entry(row, prev_row)
            if signal:
                qty = self.risk.calculate_position_size(
                    self.equity, signal.price, signal.stop_loss
                )
                if qty > 0:
                    self.position = {
                        'side': SignalType.SHORT,
                        'entry_price': signal.price,
                        'stop_loss': signal.stop_loss,
                        'qty': qty,
                        'candles_held': 0
                    }
                    self.logger.info(f"🔴 SHORT ENTRY: ${signal.price:.2f}, Qty: {qty:.0f}, Stop: ${signal.stop_loss:.2f}")
                    return

        # Log status
        pos_status = f"{self.position['side'].name} @ ${self.position['entry_price']:.2f}" if self.position else "FLAT"
        self.logger.info(f"⏰ {row.name.strftime('%H:%M:%S')} | {self.symbol} ${row['close']:.2f} | {pos_status} | Equity: ${self.equity:.2f}")

    def run(self, duration_seconds=120):
        """Run simulated paper trading for specified duration."""
        self.logger.info(f"🚀 Starting simulated paper trading for {duration_seconds} seconds...")
        self.logger.info(f"Initial Equity: ${self.equity:.2f}")

        start_time = time.time()
        self.running = True
        tick_count = 0

        while self.running and (time.time() - start_time) < duration_seconds:
            self._tick()
            tick_count += 1
            time.sleep(5)  # Simulate 1 bar every 5 seconds for demo

        self.stop()

        # Print summary
        print("\n" + "="*60)
        print("PAPER TRADING SIMULATION COMPLETE")
        print("="*60)
        print(f"Duration:        {tick_count * 5} seconds ({tick_count} ticks)")
        print(f"Final Equity:    ${self.equity:.2f}")
        print(f"Total P&L:       ${self.equity - 100000:.2f}")
        print(f"Total Trades:    {len(self.trades)}")
        if self.trades:
            pnls = [t['pnl'] for t in self.trades]
            print(f"Avg Trade P&L:   ${np.mean(pnls):.2f}")
            winners = [p for p in pnls if p > 0]
            print(f"Win Rate:        {len(winners)/len(self.trades)*100:.1f}%")
        print("="*60)

        if self.trades:
            print("\nTrade History:")
            for i, trade in enumerate(self.trades):
                print(f"  {i+1}. {trade['side'].name}: Entry=${trade['entry']:.2f}, "
                      f"Exit=${trade['exit']:.2f}, PnL=${trade['pnl']:.2f} - {trade['reason']}")

    def stop(self):
        """Stop the trading loop."""
        self.running = False

        # Close any open position
        if self.position:
            self.logger.info("📊 Closing open position on shutdown")
            exit_price = self.historical_data.iloc[-1]['close']
            if self.position['side'] == SignalType.LONG:
                pnl = (exit_price - self.position['entry_price']) * self.position['qty']
            else:
                pnl = (self.position['entry_price'] - exit_price) * self.position['qty']

            self.equity += pnl
            self.trades.append({
                'side': self.position['side'],
                'entry': self.position['entry_price'],
                'exit': exit_price,
                'pnl': pnl,
                'reason': 'simulation_end'
            })
            self.logger.info(f"✅ CLOSED: {self.position['side'].name} @ ${exit_price:.2f}, PnL: ${pnl:.2f}")
            self.position = None


if __name__ == "__main__":
    # Load config
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)

    # Run simulation
    sim = SimulatedPaperTrading(config, 'SPY')
    sim.run(duration_seconds=120)  # Run for 2 minutes
