# PredictiveAlphaScalper - Revolutionary HFT Roadmap

## Mission
Build a crypto HFT system that competes with institutional firms by exploiting market inefficiencies they're too large to care about.

## Target Metrics
- **Sharpe Ratio:** 2-5
- **Win Rate:** 52-58%
- **Annual Return:** 50-100%
- **Max Drawdown:** 10-20%

---

## PHASE 1: Fix & Optimize (Week 1-2)

### 1.1 Exit Logic Fix
- [x] Fix TIMEOUT bug - move to first position in exit hierarchy
- [x] Fix options scalper exit logic (same bug)
- [x] Commit and push fix

### 1.2 HFT Parameter Tuning
- [x] Update `config/strategy_params.json` with true HFT parameters
- [x] Verify take_profit: 0.0008 (0.08%) for micro targets
- [x] Verify timeout: 90 seconds max for crypto HFT
- [x] Verify trailing_activation: 0.0005 (0.05%)
- [x] Remove swing-trading defaults from `optimized_params/crypto_hft_params.json`

### 1.3 Funding Arbitrage Execution
- [x] Review existing `src/strategy/funding_arbitrage.py`
- [x] Connect to live execution via Deribit client
- [x] Implement `_get_spot_price` using Alpaca data
- [x] Implement `_execute_spot` using Alpaca trading
- [x] Implement `_execute_perp` using Deribit perpetual API
- [x] Create `scripts/check_funding.py` scanner tool
- [x] Add multi-exchange funding rate comparison (Binance, Bybit, OKX, Deribit)
- [x] Implement negative funding opportunities (short spot, long perp)
- [x] Add cross-exchange arbitrage detection (long perp A, short perp B)
- [x] Test with paper trading (cross-exchange arb: ETH 19.2% APY, SOL 15.3% APY)

### 1.4 Execute Detected Signals
- [x] Audit `vol_surface.py` - execute butterfly/calendar/skew arb
- [x] Audit `dvol_tracker.py` - execute DVOL regime trades
- [x] Create `scripts/check_vol_signals.py` scanner tool
- [x] Connect signal detection to order execution (`src/strategy/vol_signal_executor.py`)
- [x] Support ATM straddle, risk reversal, butterfly, calendar, iron condor

---

## PHASE 2: Mathematical Edge (Week 3-6)

### 2.1 VPIN (Volume-Synchronized Probability of Informed Trading)
- [x] Research VPIN formula and implementation details
- [x] Add VPIN calculation to Rust engine (`alpha_core.VPINCalculator`)
- [x] Volume bucket-based calculation for real-time updates
- [x] `get_vpin()` - current VPIN value (0.0 to 1.0)
- [x] `get_signal(threshold)` - trading signal based on VPIN level
- [x] `get_flow_direction()` - buy/sell pressure direction
- [x] Create Python wrapper for VPIN signals (`src/alpha_trader/microstructure.py`)
- [x] Integrate VPIN into ML feature set (features #18-23 in MarketFeatures)
- [ ] Backtest VPIN signals on historical data
- [ ] Tune VPIN thresholds for crypto markets

### 2.2 Kyle's Lambda (Market Impact)
- [x] Implement Kyle's Lambda estimation in Rust (`alpha_core.KyleLambdaCalculator`)
- [x] Rolling OLS regression: ΔP = λ * OrderImbalance + ε
- [x] `get_lambda()` - current market impact coefficient
- [x] `get_size_multiplier(baseline)` - dynamic position sizing (0.5x to 1.25x)
- [x] `is_liquid(max_lambda)` - liquidity check before trading
- [x] Add to risk management layer (MicrostructureEngine.is_safe_to_trade())
- [x] Integrate into ML feature set with VPIN

### 2.3 Hawkes Process (Order Clustering Prediction)
- [ ] Research Hawkes process implementation
- [ ] Implement in Rust for speed (or Python with `tick` library)
- [ ] Predict order arrival intensity
- [ ] Use to detect liquidity dry-ups before they happen
- [ ] Integrate into entry/exit timing

### 2.4 Ornstein-Uhlenbeck Calibration
- [ ] Implement formal OU parameter estimation (MLE)
- [ ] Calculate half-life for optimal holding periods
- [ ] Replace heuristic Z-score with calibrated OU spread
- [ ] Add to pairs trading strategy

---

## PHASE 3: Crypto-Specific Alpha (Week 7-10)

### 3.1 Cross-Exchange Arbitrage
- [ ] Add Binance API integration
- [ ] Add Coinbase API integration (optional)
- [ ] Build real-time cross-exchange spread monitor
- [ ] Implement spatial arbitrage execution
- [ ] Target: 0.3%+ spreads after fees

### 3.2 Liquidation Cascade Prediction
- [ ] Integrate Coinglass API (free tier)
- [ ] Build liquidation heatmap tracker
- [ ] Monitor Open Interest vs Price divergence
- [ ] Detect overleveraged conditions (high OI + extreme funding)
- [ ] Place limit orders 3-5% below major liquidation clusters
- [ ] Backtest on historical liquidation events

### 3.3 Token Unlock Calendar
- [ ] Integrate Tokenomist.ai API
- [ ] Build unlock event calendar
- [ ] Implement short strategy 1-2 weeks before >10% unlocks
- [ ] Implement buy strategy 1-3 days after unlock exhaustion
- [ ] Track performance per event

### 3.4 Weekend/Time-of-Day Effects
- [ ] Add time-based filters to all strategies
- [ ] Disable trading during Asian lull (2-6 AM UTC)
- [ ] Increase position sizes during US hours (2-9 PM UTC)
- [ ] Bias momentum trades to weekends
- [ ] Reduce positions by 30% Friday-Sunday for high-vol assets

### 3.5 Order Book Microstructure
- [ ] Place limit orders away from round numbers ($50,001 not $50,000)
- [ ] Monitor order book depth at psychological levels
- [ ] Detect iceberg orders (hidden liquidity)
- [ ] Track aggressive vs passive flow ratio

---

## PHASE 4: Alternative Data (Week 11-16)

### 4.1 Whale Wallet Tracking
- [ ] Evaluate Nansen vs Arkham vs free alternatives
- [ ] Integrate whale alert API
- [ ] Track exchange inflows/outflows
- [ ] Alert on >$1M transfers
- [ ] Use as veto signal (don't trade if whales dumping)

### 4.2 On-Chain Analytics
- [ ] Integrate Glassnode free tier
- [ ] Track exchange reserves
- [ ] Monitor mining difficulty changes
- [ ] Add MVRV ratio as regime indicator

### 4.3 Sentiment Analysis Enhancement
- [ ] Enhance FinBERT with crypto-specific training
- [ ] Add Reddit r/CryptoCurrency sentiment
- [ ] Implement CARVS algorithm for Reddit
- [ ] Filter bot accounts (14% of crypto Twitter)

### 4.4 News Event Detection
- [ ] Add RSS feeds (CoinDesk, The Block)
- [ ] NLP event classification (regulatory, technical, hack)
- [ ] Execute within 60 seconds of major news
- [ ] Track SEC meeting calendar

---

## PHASE 5: Infrastructure Optimization (Ongoing)

### 5.1 Latency Reduction
- [ ] Move order submission to Rust
- [ ] Implement binary WebSocket parsing
- [ ] Evaluate AWS region closest to exchanges
- [ ] Profile and optimize critical path

### 5.2 Risk Management Enhancement
- [ ] Implement Conditional VaR (CVaR)
- [ ] Add portfolio-level correlation matrix
- [ ] Stress testing framework
- [ ] Tail risk hedging with options

### 5.3 Execution Quality
- [ ] Track slippage per venue
- [ ] Implement smart order routing (SOR)
- [ ] Optimize venue selection
- [ ] Track implementation shortfall

---

## Progress Summary

| Phase | Status | Completion |
|-------|--------|------------|
| Phase 1: Fix & Optimize | COMPLETE | 100% |
| Phase 2: Mathematical Edge | IN PROGRESS | 60% |
| Phase 3: Crypto-Specific Alpha | NOT STARTED | 0% |
| Phase 4: Alternative Data | NOT STARTED | 0% |
| Phase 5: Infrastructure | NOT STARTED | 0% |

---

## Current Focus
**Phase 1 COMPLETE!** All items done except live testing with real capital.

Completed in Phase 1:
- Multi-exchange funding rate comparison (Binance, Bybit, OKX, Deribit)
- Negative funding opportunities (short spot, long perp)
- Cross-exchange funding arbitrage detection
- Vol signal executor for options trades (straddle, risk reversal, butterfly, calendar, iron condor)

**Next: Phase 2 remaining items (Hawkes Process, OU Calibration) and live testing.**

---

## Notes
- Each completed item should be committed with descriptive message
- Test each feature before moving to next
- Document learnings and edge cases
- Track actual performance vs expected

---

*Last Updated: 2025-12-14*
