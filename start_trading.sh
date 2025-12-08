#!/bin/bash

# Configuration
LOG_DIR="logs"
mkdir -p $LOG_DIR

# Function to start trading logic
start_trading() {
    SYMBOL=$1
    echo "🚀 Starting Trading Bot for $SYMBOL..."
    PYTHONPATH=. python scripts/main_vfx.py --symbol $SYMBOL > "$LOG_DIR/trading_${SYMBOL//\//_}.log" 2>&1 &
    PID=$!
    echo $PID > "$LOG_DIR/trading_${SYMBOL//\//_}.pid"
    echo "   ✅ PID: $PID"
}

# Function to start autonomous monitor
start_monitor() {
    SYMBOL=$1
    echo "🧠 Starting Autonomous Monitor for $SYMBOL..."
    PYTHONPATH=. python scripts/autonomous_monitor.py --symbol $SYMBOL --llm gemini > "$LOG_DIR/monitor_${SYMBOL//\//_}.log" 2>&1 &
    PID=$!
    echo $PID > "$LOG_DIR/monitor_${SYMBOL//\//_}.pid"
    echo "   ✅ PID: $PID"
}

echo "==================================================="
echo "   ALPHA SCALPER - 24/7 AUTONOMOUS SYSTEM START    "
echo "==================================================="
echo "   Mode: Multi-Asset Dashboard + AI Monitoring"

# Kill existing python processes if needed (optional, safeguard)
# echo "Cleaning up old processes..."
# pkill -f "dashboard_trader.py"
# pkill -f "autonomous_monitor.py"

# Start Monitors (Background)
start_monitor "BTC/USD"
start_monitor "ETH/USD"

echo "==================================================="
echo "🚀 Starting Dashboard Trader (Foreground)..."
echo "   Symbols: BTC/USD ETH/USD"
echo "   Logs: $LOG_DIR/trading_today.log"
echo "==================================================="
echo ""

# Start Dashboard (Foreground)
export PYTHONPATH=$PYTHONPATH:.
python dashboard_trader.py --symbols BTC/USD ETH/USD
