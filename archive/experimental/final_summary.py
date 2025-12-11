"""
Final summary of strategy optimization findings.
"""

print("""
================================================================================
                    PREDICTIVE ALPHA SCALPER - OPTIMIZATION SUMMARY
================================================================================

OBJECTIVE:
Find high-volatility assets where our MACD scalping strategy consistently profits.

================================================================================
KEY FINDINGS
================================================================================

1. VOLATILITY GOLDILOCKS ZONE
   - Too low (<0.10% ATR): Not enough price movement for profits
   - Just right (0.10-0.20% ATR): Optimal for our strategy
   - Too high (>0.25% ATR): Too much noise, stops hit randomly

2. BEST PERFORMING ASSETS (95-100% probability of profit):

   | Asset    | Prob Profit | Avg Return | Win Rate | Profit Factor | Trades |
   |----------|-------------|------------|----------|---------------|--------|
   | ROKU     | 100%        | +2.3%      | 45.4%    | 1.21          | 131    |
   | DOGE/USD | 97%         | +1.7%      | 43.5%    | 1.24          | 99     |
   | AFRM     | 100%        | +3.8%      | 42.8%    | 1.24          | 187    |
   | LINK/USD | 99%         | +2.7%      | 38.9%    | 1.15          | 229    |

3. WORST PERFORMING ASSETS (0% probability of profit):

   | Asset    | Prob Profit | Avg Return | Win Rate | Profit Factor | Issue           |
   |----------|-------------|------------|----------|---------------|-----------------|
   | BTC/USD  | 0%          | -5.3%      | 36.4%    | 0.57          | Low volatility  |
   | AMC      | 0%          | -2.2%      | 25.8%    | 0.53          | Too volatile    |
   | MARA     | 0%          | -1.0%      | 38.5%    | 0.92          | Too volatile    |
   | RIOT     | 0%          | -3.8%      | 38.8%    | 0.85          | Too volatile    |

4. CRITICAL SUCCESS FACTORS:
   - Win rate > 40%
   - Profit factor > 1.15
   - ATR% in 0.10-0.20% range
   - Low MACD zero-cross rate (cleaner trends)

================================================================================
STRATEGY PARAMETERS (OPTIMIZED)
================================================================================

# config/settings.yaml
zlmacd:
  fast: 8    # Balanced (was 5)
  slow: 17   # Balanced (was 13)
  signal: 5  # Smoother (was 3)

strategy:
  min_atr_pct: 0.0010     # 0.10% minimum volatility
  max_atr_pct: 0.0025     # 0.25% maximum volatility
  min_profit_pct: 0.003   # 0.3% profit target

risk:
  atr_multiplier: 1.3     # Wider stops (was 1.0)
  max_candles_open: 5     # Hold longer (was 1)

================================================================================
RECOMMENDATIONS
================================================================================

1. TRADE THESE ASSETS:
   - ROKU (consumer tech, moderate volatility)
   - DOGE/USD (crypto, good momentum characteristics)
   - AFRM (fintech, strong trends)
   - LINK/USD (crypto oracle, clean signals)

2. AVOID THESE ASSETS:
   - BTC/USD (too much institutional flow, doesn't trend cleanly)
   - AMC (meme stock, too choppy)
   - Mining stocks (MARA, RIOT) - high correlation with BTC issues

3. ASSET SCREENING CRITERIA:
   - Check ATR% is in 0.10-0.20% range
   - Test with Monte Carlo before live trading
   - Verify profit factor > 1.15

================================================================================
NEXT STEPS
================================================================================

1. Build asset scanner to automatically find qualifying assets daily
2. Implement paper trading on best performers
3. Add position sizing based on Kelly Criterion
4. Monitor performance and adjust parameters monthly

================================================================================
""")
