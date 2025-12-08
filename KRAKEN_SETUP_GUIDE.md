# 🚀 Kraken Futures Setup Guide

Your trading bot has been successfully migrated from Bybit to **Kraken Futures** for 24/7 crypto shorting!

---

## ✅ What Was Done

### 1. Removed Bybit Integration
- ❌ Deleted `src/trading/bybit_client.py`
- ❌ Deleted `test_bybit_connection.py`
- ❌ Removed Bybit config from `settings.yaml`

### 2. Added Kraken Futures Integration
- ✅ Created `src/trading/kraken_client.py` (full Futures API support)
- ✅ Updated `src/trading/exchange_router.py` to route to Kraken
- ✅ Updated `config/settings.yaml` with Kraken config
- ✅ Created `test_kraken_connection.py` for testing
- ✅ Installed `python-kraken-sdk` library

---

## 🎯 Current Status

**Your bot is currently using Inverse ETFs as a fallback** since Kraken is not enabled yet.

| Exchange | Status | Purpose |
|----------|--------|---------|
| **Alpaca** | ✅ ACTIVE | Stocks (long/short), Crypto (longs only) |
| **Kraken Futures** | ⚪ DISABLED | Waiting for API keys |
| **Inverse ETFs** | ✅ ACTIVE | Crypto shorts during market hours |

---

## 📋 Steps to Enable Kraken (24/7 Trading)

### Step 1: Create Kraken Account

1. Go to https://www.kraken.com/
2. Click "Create Account"
3. Complete email verification
4. **Important**: Complete KYC (Know Your Customer) verification
   - Upload government ID
   - Provide proof of address
   - This can take 1-3 business days

### Step 2: Apply for Futures Trading

1. Log into your Kraken account
2. Go to **Futures** section
3. Click "Activate Futures Trading"
4. Accept the risk disclosure
5. Wait for approval (usually instant if KYC is done)

### Step 3: Generate API Keys

1. Go to https://www.kraken.com/u/security/api
2. Click "Add Key"
3. **Name**: "Trading Bot" (or whatever you prefer)
4. **Permissions** - Select these:
   - ✅ Query Funds
   - ✅ Query Open Orders & Trades
   - ✅ Create & Modify Orders
   - ❌ Do NOT enable "Withdraw Funds" (for security)
5. **2FA**: Enter your 2FA code
6. Click "Generate Key"
7. **IMPORTANT**: Copy both:
   - API Key (public)
   - Private Key (secret) - **You can only see this once!**

### Step 4: Add Keys to Config

Open `config/settings.yaml` and update the Kraken section:

```yaml
kraken:
  enabled: true              # ← Change to true
  demo: false                # ← Use false for LIVE trading

  api_key: "YOUR_API_KEY_HERE"       # ← Paste your key
  api_secret: "YOUR_SECRET_HERE"     # ← Paste your secret

  max_leverage: 5
  max_position_value: 10000
```

**For Paper Trading (Demo):**
```yaml
kraken:
  enabled: true
  demo: true                 # ← Keep true for demo

  api_key: ""                # ← Demo keys (if you have them)
  api_secret: ""
```

### Step 5: Test Connection

Run the connection test:

```bash
python test_kraken_connection.py
```

**Expected output:**
```
✅ ✅ ✅  ALL TESTS PASSED! ✅ ✅ ✅
🚀 Kraken Futures is ready to use!
```

### Step 6: Verify Routing

Test the exchange routing logic:

```bash
python test_exchange_routing.py
```

You should see:
```
🟣 KRAKEN FUTURES:
   Status: ✅ ENABLED
   Mode: LIVE (or DEMO)
   Supports: crypto_short_perpetuals_24_7

   ✅ BTC/USD    → Kraken Futures (24/7)
   ✅ ETH/USD    → Kraken Futures (24/7)
```

### Step 7: Start Trading!

```bash
python dashboard_trader.py --symbols BTC/USD ETH/USD --interval 5
```

**What to expect:**
- When a SHORT signal fires on crypto, you'll see:
  ```
  ✅ Routed SHORT BTC/USD to Kraken Futures (perpetual)
  🚀 OPENED SHORT BTC/USD @ $43250.00
  ```

- You can trade **24/7** - no more market hour restrictions!
- Monitor positions at: https://futures.kraken.com/

---

## 🔐 Security Best Practices

1. **Never share your API keys** with anyone
2. **Never commit keys to git** - they're in `.gitignore`
3. **Use 2FA** on your Kraken account
4. **Disable withdrawal permissions** on API keys
5. **Start small** - test with small amounts first
6. **Monitor regularly** - check your positions daily

---

## 📊 Kraken vs Inverse ETFs Comparison

| Feature | Kraken Futures | Inverse ETFs (Current Fallback) |
|---------|---------------|----------------------------------|
| **Trading Hours** | 24/7 ⭐ | 9:30am-4pm ET only |
| **Leverage** | Up to 5x | 1-2x (ETF built-in) |
| **Liquidity** | Very High | Medium |
| **Shorting Method** | Direct perpetuals | Buy inverse ETF |
| **Fees** | Maker/Taker + Funding | ETF expense ratio |
| **Complexity** | Higher | Lower |
| **Best For** | Active 24/7 trading | Set-and-forget during market hours |

---

## 🔄 Routing Logic (How It Works)

Your `ExchangeRouter` automatically handles everything:

### When you get a LONG signal on crypto:
```
BTC/USD LONG → Alpaca (spot purchase)
```

### When you get a SHORT signal on crypto:
```
Priority 1: Try Kraken Futures (if enabled)
   └─ Success? → Done! ✅
   └─ Failed?  → Try fallback...

Priority 2: Try Inverse ETF (if market open)
   └─ BTC/USD → Buy SBIT (inverse ETF)
   └─ ETH/USD → Buy SETH (inverse ETF)

Priority 3: Skip trade
   └─ Log warning: "Cannot short - no route available"
```

### Stock shorts:
```
SPY SHORT → Alpaca (normal stock short)
```

---

## 🐛 Troubleshooting

### "❌ API keys are EMPTY"
- Make sure you pasted keys into `config/settings.yaml`
- Remove any quotes or spaces around the keys

### "❌ Failed to get account: Unauthorized"
- Check you're using the correct keys (live vs demo)
- Verify permissions include "Query Funds"
- Make sure Futures trading is activated

### "⚠️ Account found but ZERO balance"
- Deposit funds: https://www.kraken.com/u/funding
- For futures, you need USD or USDT in your futures wallet

### "Cannot short - Kraken unavailable"
- Check `kraken.enabled: true` in config
- Run `test_kraken_connection.py` to diagnose
- Falls back to inverse ETFs during market hours

### Kraken API Errors
- **429 Rate Limit**: Too many requests - increase `--interval`
- **503 Service Unavailable**: Kraken maintenance - try later
- **Insufficient Margin**: Not enough balance or leverage too high

---

## 💡 Pro Tips

1. **Start with Demo Mode**
   - Set `demo: true` to test risk-free
   - Once confident, switch to `demo: false`

2. **Use Conservative Leverage**
   - Recommended: 2-3x max
   - Kraken allows 5x, but higher leverage = higher risk

3. **Monitor Funding Rates**
   - Perpetuals charge/pay funding every 8 hours
   - Check at: https://futures.kraken.com/derivatives/fees-and-rebates

4. **Set Position Limits**
   ```yaml
   max_position_value: 10000  # Max $10k per position
   ```

5. **Keep Inverse ETFs Enabled**
   ```yaml
   inverse_etf:
     enabled: true  # ← Keep as fallback
   ```
   This provides redundancy if Kraken has issues

---

## 📞 Support

- **Kraken Support**: https://support.kraken.com/
- **Kraken API Docs**: https://docs.kraken.com/api/
- **Futures Guide**: https://support.kraken.com/hc/en-us/categories/360001806372-Futures

---

## 🎊 You're All Set!

Your bot is now configured for **24/7 crypto shorting** with Kraken Futures, while keeping inverse ETFs as a safe fallback.

**Next**: Get your Kraken API keys and enable it in the config! 🚀
