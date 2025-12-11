# Autonomous 24/7 Trading System

This system provides fully autonomous monitoring and continuous improvement of your trading algorithm using Claude Code orchestration.

## 🎯 Key Features

### ✅ Fully Autonomous Operation
- **24/7 Monitoring**: Continuously tracks algorithm performance
- **Auto-Improvement**: Claude Code analyzes and optimizes strategy parameters
- **Self-Healing**: Detects issues and applies corrections automatically
- **Safety Limits**: Built-in guards prevent catastrophic changes

### ✅ Time-Based Exits REMOVED
- Positions can now run indefinitely if momentum persists
- Exits are purely signal-based:
  - Stop loss hits
  - MACD reversal signals
  - Momentum fade (losing money after extended hold)
- Allows algorithm to capture long-term trending moves

### ✅ Safety Features
- **Emergency Stop**: Automatically halts trading on severe losses
- **Parameter Bounds**: Prevents extreme configuration changes
- **Human Approval**: Optional approval for major changes
- **Kill Switches**: Multiple safety thresholds

## 📊 How It Works

```
┌─────────────────────────────────────────────────────────────┐
│                  Live Trading Algorithm                      │
│              (vfx_loop.py with VFX dashboard)               │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  │ Records every trade
                  ▼
┌─────────────────────────────────────────────────────────────┐
│              Performance Tracker                             │
│         (Stores trades.json with metrics)                    │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  │ Monitors periodically
                  ▼
┌─────────────────────────────────────────────────────────────┐
│            Autonomous Monitor                                │
│       (24/7 monitoring + safety checks)                      │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  │ Every 4 hours
                  ▼
┌─────────────────────────────────────────────────────────────┐
│           Claude Code Analysis                               │
│   (Analyzes performance + suggests improvements)             │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  │ Auto-apply if safe
                  ▼
┌─────────────────────────────────────────────────────────────┐
│         Updated Strategy Configuration                       │
│              (config/settings.yaml)                          │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### 1. Start Live Trading (with performance tracking)

```bash
# Terminal 1: Run the live trading algorithm (Multi-Symbol Support)
cd /Users/jaredmarcus/projects/Alpha_scalper/PredictiveAlphaScalper
export PYTHONPATH=$PYTHONPATH:.
python dashboard_trader.py --symbols BTC/USD ETH/USD
```

This will:
- Start live paper trading for both assets
- Display the multi-asset dashboard
- Automatically record all trades to `data/trades_BTC_USD.json` and `data/trades_ETH_USD.json`

### 2. Start Autonomous Monitor (in separated terminals)

```bash
# Terminal 2: Run the autonomous monitor with Gemini (FREE)
cd /Users/jaredmarcus/projects/Alpha_scalper/PredictiveAlphaScalper

# First, set your Gemini API key (get one free at https://aistudio.google.com/apikey)
export GEMINI_API_KEY="your-key-here"

# Run monitor with Gemini (default)
PYTHONPATH=. python scripts/autonomous_monitor.py --symbol SPY --llm gemini

# Or with Claude (requires ANTHROPIC_API_KEY)
export ANTHROPIC_API_KEY="your-claude-key"
PYTHONPATH=. python scripts/autonomous_monitor.py --symbol SPY --llm claude

# With custom intervals:
PYTHONPATH=. python scripts/autonomous_monitor.py \
  --symbol SPY \
  --llm gemini \
  --check-interval 30 \
  --analysis-interval 2

# Monitoring only (no auto-changes):
PYTHONPATH=. python scripts/autonomous_monitor.py \
  --symbol SPY \
  --llm gemini \
  --disable-auto-changes
```

The monitor will:
- Check status every hour (configurable)
- Run deep analysis every 4 hours (configurable)
- Apply safe improvements automatically
- Send notifications for major changes
- Emergency stop if safety limits violated

## 📋 Configuration

### Safety Limits (in `autonomous_monitor.py`)

```python
class SafetyLimits:
    max_risk_per_trade: float = 0.05      # Never risk >5% per trade
    min_risk_per_trade: float = 0.005     # Never risk <0.5% per trade
    max_daily_loss: float = 0.15          # Max 15% daily loss
    min_adx_threshold: int = 10           # ADX bounds
    max_adx_threshold: int = 40
    min_profit_target: float = 0.005      # 0.5%
    max_profit_target: float = 0.05       # 5%
    max_consecutive_losses: int = 10      # Emergency stop threshold
    min_win_rate_threshold: float = 0.30  # Emergency stop if <30%
```

### Current Strategy Config (`config/settings.yaml`)

Key changes from original:
- **Time stops: REMOVED** - No forced exits at 30/45 bars
- **Min hold time: 15 bars** (was 5) - Give trades room to develop
- **ADX threshold: 25** (was 15) - More selective entries
- **Profit targets: 1.0%** (was 0.5%) - Wider targets overcome spread
- **Position size: 2%** (was 1%) - Fewer, larger positions
- **Max spread: 0.50%** (was 0.75%) - Tighter spread tolerance
- **Limit orders** instead of market orders - Avoid slippage

## 📈 Performance Tracking

### View Current Performance

```python
from src.utils.performance_tracker import PerformanceTracker

tracker = PerformanceTracker(persist_path="data/trades_SPY.json")

# Get recent metrics
metrics = tracker.get_metrics(lookback=20)  # Last 20 trades
print(tracker.get_summary())

# Export to CSV for analysis
tracker.export_to_csv("data/trades_export.csv")
```

### Metrics Tracked

- Total trades
- Win rate
- Profit factor
- Total P&L
- Average P&L per trade
- Average winner/loser
- Average hold time
- Sharpe ratio
- Max drawdown
- Consecutive wins/losses
- Max consecutive streaks

## 🔔 Notifications

The system can send notifications via:
- Email (SMTP)
- SMS (Twilio)
- Slack webhooks
- Discord webhooks
- Push notifications

**To enable notifications**, edit `autonomous_monitor.py` and implement the `_send_notification()` method with your preferred service.

## 🛡️ Safety Features

### 1. Emergency Stop Triggers
- **Consecutive losses**: >10 losses in a row
- **Low win rate**: <30% after 10+ trades
- **Max drawdown**: >15% daily loss

When triggered:
1. All positions immediately closed
2. Trading halted
3. Urgent notification sent
4. Manual intervention required

### 2. Parameter Validation
All suggested changes are validated against safety limits before application:
- Risk per trade: 0.5% to 5%
- ADX threshold: 10 to 40
- Profit targets: 0.5% to 5%

### 3. Human Approval Mode
For critical changes, the system will:
- Send notification with suggested changes
- Wait for manual approval
- Apply changes only after confirmation

## 🤖 LLM Provider Support

The system supports **two LLM providers** for autonomous analysis:

### **Gemini (Recommended - FREE)**
- Google's Gemini 2.0 Flash
- **FREE during preview period**
- Very fast responses
- 1M token context window
- [Setup Guide](GEMINI_SETUP.md)

### **Claude**
- Anthropic's Claude Sonnet 4
- Requires API key ($3-15 per 1M tokens)
- Excellent code analysis
- Native JSON mode

**Default:** The system uses **Gemini** by default because it's free!

---

## 📊 LLM Analysis Process

The system invokes your chosen LLM every N hours to:

1. **Analyze recent performance**
   - Win rate trends
   - P&L distribution
   - Hold time patterns
   - Drawdown severity

2. **Identify issues**
   - Overtrading
   - Poor win rate
   - Large drawdowns
   - Suboptimal exits

3. **Suggest improvements**
   - Parameter adjustments within safety limits
   - Strategy optimizations
   - Risk management tweaks

4. **Apply changes automatically** (if safe)
   - Updates `config/settings.yaml`
   - Logs all changes
   - Sends notification

## 🔧 Advanced Usage

### Custom Analysis Intervals

```bash
# Check every 15 minutes, analyze every hour
python scripts/autonomous_monitor.py \
  --symbol BTC/USD \
  --check-interval 15 \
  --analysis-interval 1
```

### Monitoring Multiple Symbols

```bash
# Terminal 1: Trade SPY
PYTHONPATH=. python scripts/main_vfx.py --symbol SPY

# Terminal 2: Trade BTC/USD
PYTHONPATH=. python scripts/main_vfx.py --symbol BTC/USD

# Terminal 3: Monitor SPY
PYTHONPATH=. python scripts/autonomous_monitor.py --symbol SPY

# Terminal 4: Monitor BTC/USD
PYTHONPATH=. python scripts/autonomous_monitor.py --symbol BTC/USD
```

### Viewing Trade History

```bash
# Pretty-print recent trades
python -c "
from src.utils.performance_tracker import PerformanceTracker
tracker = PerformanceTracker('data/trades_SPY.json')
print(tracker.get_summary(lookback=50))
"
```

## 🐛 Troubleshooting

### Issue: Monitor not detecting trades
**Solution**: Ensure both scripts use the same symbol and trades file path matches

### Issue: Auto-changes not applying
**Solution**: Check that `--disable-auto-changes` flag is NOT set

### Issue: Emergency stop triggered
**Solution**: Review logs, check safety limits, address root cause before restarting

### Issue: Claude Code not available
**Solution**: The system uses a placeholder wrapper. For full Claude Code integration, implement the actual CLI/API calls in `claude_code_wrapper.py`

## 📝 Files Created

```
scripts/
├── autonomous_monitor.py       # 24/7 monitoring system
├── claude_code_wrapper.py      # Claude Code invocation wrapper
└── main_vfx.py                 # Live trading with VFX (existing)

src/utils/
└── performance_tracker.py      # Trade tracking and metrics

data/
├── trades_{SYMBOL}.json        # Trade history per symbol
├── performance_history.json    # Historical metrics snapshots
└── claude_suggestions.json     # Latest Claude Code suggestions

config/
└── settings.yaml               # Strategy configuration (auto-updated)
```

## 🎯 Next Steps

1. **Run the system** for at least 50 trades to gather data
2. **Monitor the logs** to see Claude Code's suggestions
3. **Review auto-applied changes** in git diff
4. **Tune safety limits** based on your risk tolerance
5. **Implement notifications** for real-time alerts
6. **Backtest changes** before live deployment

## ⚠️ Important Notes

- **Paper trading only**: Always test thoroughly before live
- **Safety first**: The system has multiple safeguards, but monitor regularly
- **No time stops**: Positions can run indefinitely - monitor margin requirements
- **Limit orders**: May miss trades if price moves quickly
- **Autonomous changes**: Review git history to see what Claude Code changed

## 🚀 Pro Tips

1. **Start conservative**: Use `--disable-auto-changes` initially to observe
2. **Review history**: Check `data/performance_history.json` for trends
3. **Adjust intervals**: More frequent checks for volatile markets
4. **Safety margins**: Keep limits tighter than your risk tolerance
5. **Backup configs**: Git commit before enabling auto-changes

---

**System is ready for 24/7 autonomous operation!** 🤖

Run both scripts in parallel and the system will continuously optimize itself while respecting safety limits.
