# Using Gemini Instead of Claude

Yes! The autonomous system now supports **Google Gemini** as an alternative to Claude.

## 🚀 Quick Setup (3 steps)

### Step 1: Install Gemini SDK

```bash
pip install google-generativeai
```

### Step 2: Get Gemini API Key

1. Go to [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Click "Get API Key"
3. Copy your API key

### Step 3: Set Environment Variable

```bash
# Add to your ~/.bashrc or ~/.zshrc
export GEMINI_API_KEY="your-api-key-here"

# Or set for current session only
export GEMINI_API_KEY="your-api-key-here"
```

---

## 🎯 Running with Gemini

### Using Gemini (Default)

```bash
# Terminal 1: Live Trading
PYTHONPATH=. python scripts/main_vfx.py --symbol SPY

# Terminal 2: Autonomous Monitor with Gemini
PYTHONPATH=. python scripts/autonomous_monitor.py --symbol SPY --llm gemini
```

### Using Claude (if you have Claude API access)

```bash
# Set Claude API key
export ANTHROPIC_API_KEY="your-claude-key"

# Run with Claude
PYTHONPATH=. python scripts/autonomous_monitor.py --symbol SPY --llm claude
```

---

## 💰 Cost Comparison

| Provider | Model | Cost per 1M tokens | Speed |
|----------|-------|-------------------|-------|
| **Gemini** | gemini-2.0-flash-exp | **FREE** (during preview) | Very Fast |
| Gemini | gemini-1.5-pro | $1.25 (input) / $5 (output) | Fast |
| Claude | claude-sonnet-4 | $3 (input) / $15 (output) | Fast |

**Recommendation:** Use **Gemini 2.0 Flash** - it's **free** during preview and very capable!

---

## 🔧 How It Works

The autonomous monitor will:

1. Collect performance metrics every hour
2. Every 4 hours, invoke **Gemini API** with:
   - Recent trade performance
   - Current strategy configuration
   - Safety limit constraints
3. **Gemini analyzes** and returns JSON with:
   - Performance analysis
   - Suggested parameter changes
   - Urgency level
4. System **auto-applies** safe changes to `config/settings.yaml`

---

## 📊 What Gemini Analyzes

Gemini gets a detailed prompt including:

```json
{
  "current_performance": {
    "total_trades": 15,
    "win_rate": 0.467,
    "avg_pnl": 12.50,
    "sharpe_ratio": 1.2,
    "max_drawdown": -2.5,
    "consecutive_losses": 2
  },
  "current_config": {
    "strategy.adx_threshold": 25,
    "strategy.min_profit_pct": 0.01,
    "risk.risk_per_trade": 0.02
  },
  "safety_limits": {
    "max_risk_per_trade": 0.05,
    "min_adx_threshold": 10,
    "max_adx_threshold": 40
  }
}
```

**Gemini responds with:**

```json
{
  "analysis": "Win rate at 46.7% is acceptable but could be improved...",
  "suggested_changes": {
    "changes": [
      {
        "path": "strategy.adx_threshold",
        "old_value": 25,
        "new_value": 28,
        "reason": "Tighten entry criteria to improve win rate"
      }
    ]
  },
  "urgency": "medium",
  "requires_human_approval": false
}
```

---

## 🎛️ Gemini vs Claude

| Feature | Gemini 2.0 Flash | Claude Sonnet 4 |
|---------|------------------|-----------------|
| **Cost** | FREE (preview) | $3-15 per 1M tokens |
| **Speed** | Very Fast | Fast |
| **Context** | 1M tokens | 200K tokens |
| **JSON Mode** | ✅ Via prompt | ✅ Native |
| **Reasoning** | Excellent | Excellent |
| **Code Analysis** | Strong | Very Strong |

**Bottom line:** Gemini is **free and fast** - perfect for this use case!

---

## 🧪 Testing Gemini

### Test the Gemini wrapper directly:

```bash
# Create a test prompt
cat > /tmp/test_prompt.txt << 'EOF'
Analyze this trading performance:
- Win rate: 45%
- 10 trades total
- Average P&L: $15

Suggest improvements within these limits:
- ADX threshold: 10-40
- Risk per trade: 0.005-0.05

Return JSON only.
EOF

# Test Gemini
export GEMINI_API_KEY="your-key"
PYTHONPATH=. python scripts/gemini_wrapper.py --prompt-file /tmp/test_prompt.txt

# You should see JSON output with analysis and suggestions
```

---

## 🔍 Monitoring Gemini Usage

```bash
# Check how many API calls
grep "Invoking GEMINI" logs/*.log | wc -l

# See what Gemini suggested
cat data/gemini_suggestions.json

# View applied changes
git diff config/settings.yaml
```

---

## 🚨 Troubleshooting

### Error: "GEMINI_API_KEY not found"
```bash
# Check if set
echo $GEMINI_API_KEY

# Set it
export GEMINI_API_KEY="your-key-here"
```

### Error: "google-generativeai not installed"
```bash
pip install google-generativeai
```

### Error: "Invalid JSON response"
- Gemini occasionally returns text instead of JSON
- The wrapper automatically retries and cleans the response
- Check logs for the raw response

### Gemini returns empty suggestions
- This is normal if performance is good!
- Gemini won't suggest changes unless there's a clear issue

---

## 📈 Example Session

```bash
# 1. Export API key
export GEMINI_API_KEY="AIza..."

# 2. Start trading
PYTHONPATH=. python scripts/main_vfx.py --symbol SPY &

# 3. Start Gemini monitor
PYTHONPATH=. python scripts/autonomous_monitor.py \
  --symbol SPY \
  --llm gemini \
  --check-interval 30 \
  --analysis-interval 2

# Output:
# [INFO] Autonomous Monitor initialized
# [INFO] LLM Provider: GEMINI
# [INFO] Check interval: 30 minutes
# [INFO] Analysis interval: 2 hours
# ...
# [INFO] Running periodic analysis...
# [INFO] Invoking GEMINI for analysis...
# [SUCCESS] GEMINI analysis completed successfully
# [SUCCESS] Applied 2 changes to config
```

---

## 🎯 Best Practices

1. **Start with monitoring only:**
   ```bash
   python scripts/autonomous_monitor.py --llm gemini --disable-auto-changes
   ```

2. **Review Gemini's suggestions:**
   ```bash
   cat data/gemini_suggestions.json
   ```

3. **Enable auto-changes when ready:**
   ```bash
   python scripts/autonomous_monitor.py --llm gemini
   ```

4. **Check git diffs regularly:**
   ```bash
   git diff config/settings.yaml
   ```

---

## 🆚 When to Use Which

**Use Gemini if:**
- ✅ You want **free** analysis
- ✅ You're okay with occasional JSON parsing issues
- ✅ You want **fast** responses
- ✅ You need **large context** (1M tokens)

**Use Claude if:**
- ✅ You have Claude API access
- ✅ You want **more reliable** JSON output
- ✅ You prefer Anthropic's reasoning style
- ✅ You're doing code modifications (Claude Code)

---

## 🎁 Free Credits

Google currently offers:
- **Gemini 2.0 Flash**: FREE during preview
- **15 requests per minute** rate limit
- **1M token context** window

Perfect for autonomous trading monitoring! 🚀

---

**You're all set!** Run the system with Gemini and enjoy free autonomous strategy optimization.
