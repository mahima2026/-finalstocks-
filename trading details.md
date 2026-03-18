

## Usage Examples

### Basic Usage (Dry-Run)
```bash
# Test with 2 stocks (simulation mode)
python supertrend_bot.py RELIANCE INFY

# Test with 3 stocks
python supertrend_bot.py TCS INFY HDFCBANK
```

### Live Trading
```bash
# ⚠️ REAL ORDERS - Use carefully!
python supertrend_bot.py --live RELIANCE INFY
```

### Custom Parameters
```bash
# 2 qty per stock, ₹3000 max loss, 10 max trades
python supertrend_bot.py --qty 2 --max-loss 3000 --max-trades 10 RELIANCE INFY

# Delivery trading (not intraday)
python supertrend_bot.py --product D --trailing-sl 3.0 RELIANCE

# Custom SuperTrend settings (more sensitive)
python supertrend_bot.py --atr-period 7 --atr-multiplier 2.5 INFY TCS
```

### See All Options
```bash
python supertrend_bot.py --help
```

***

## Available Command-Line Flags

| Flag | Description | Default |
|------|-------------|---------|
| `symbols` | Stock symbols (positional, required) | - |
| `--live` | Enable LIVE trading (⚠️ places real orders) | Dry-run |
| `--qty` | Quantity per stock | 1 |
| `--product` | `I` (Intraday) or `D` (Delivery) | I |
| `--atr-period` | SuperTrend ATR lookback period | 10 |
| `--atr-multiplier` | SuperTrend band multiplier | 3.0 |
| `--max-loss` | Max daily loss across ALL stocks (₹) | 2000 |
| `--max-trades` | Max daily trades across ALL stocks | 5 |
| `--trailing-sl` | Trailing stop-loss percentage | 5.0 |

***

## Recommended Workflow

### Step 1: Test with 1 stock
```bash
python supertrend_bot.py RELIANCE
```

### Step 2: Test with your 2 stocks
```bash
python supertrend_bot.py RELIANCE INFY
```

### Step 3: Adjust parameters based on results
```bash
# Tighter stop-loss for volatile stocks
python supertrend_bot.py --trailing-sl 3.0 RELIANCE INFY

# More trades allowed
python supertrend_bot.py --max-trades 8 RELIANCE INFY
```

### Step 4: Go live (after successful testing)
```bash
python supertrend_bot.py --live --max-loss 1500 --max-trades 3 RELIANCE INFY
```

***

## Pro Tips

1. **Start conservative**:
   ```bash
   python supertrend_bot.py --qty 1 --max-loss 1000 --max-trades 2 RELIANCE INFY
   ```

2. **Different stocks need different settings**:
   - Volatile stocks (RELIANCE): Use tighter `--trailing-sl 3.0`
   - Stable stocks (INFY): Use wider `--trailing-sl 6.0`

3. **Monitor first day closely** before leaving it unattended[1]

4. **Create shell aliases** for quick testing:
   ```bash
   # Add to ~/.bashrc or ~/.zshrc
   alias tradedry='python supertrend_bot.py'
   alias tradelive='python supertrend_bot.py --live --max-loss 1500 --max-trades 3'
   
   # Then simply:
   tradedry RELIANCE INFY
   tradelive RELIANCE INFY
   ```

This approach is **much more flexible** than hardcoding symbols![2][1]

Sources
[1] Supertrend Trading Strategy Guide https://quantstock.org/strategy-guide/supertrend
[2] Step-4: SuperTrend Calculation https://eodhd.com/financial-academy/backtesting-strategies-examples/a-step-by-step-guide-to-implementing-the-supertrend-indicator-in-python

# ------------------------------------------------------------------------

New Safety Features Added
1. Dry-Run Mode 🔸
	•	Set  "dry_run": True  to simulate trades without real orders
	•	Perfect for testing strategy before going live
	•	Logs all signals and maintains PnL tracking
2. Daily Loss Limit 💰
	•	Stops trading when daily loss reaches  max_daily_loss  (₹2000 default)
	•	Prevents catastrophic losses on bad market days
	•	Tracks cumulative PnL across all trades
3. Daily Trade Limit 📊
	•	Maximum  max_daily_trades  (5 default) to prevent overtrading
	•	Protects against whipsaws and excessive brokerage costs
4. Trailing Stop-Loss 🛑
	•	Dynamic stop-loss that follows price in your favor
	•	 trailing_stop_loss_pct  = 5% default
	•	For LONG: Trails below highest price reached
	•	For SHORT: Trails above lowest price reached
	•	Locks in profits while letting winners run
5. Market Timing Controls ⏰
	•	 market_start : Don’t trade before 9:15 AM (avoid pre-open volatility)
	•	 market_end : Stop new trades by 3:15 PM
	•	 square_off_time : Force-exit all positions at 3:20 PM
	•	Prevents overnight risk for intraday strategies
6. Position Size Limits 📏
	•	 max_position_size  caps quantity per trade
	•	Prevents accidental over-leverage
7. Trade Logging 📝
	•	Maintains detailed  trade_log  with timestamps, prices, reasons
	•	Prints session summary on exit
	•	Useful for post-trade analysis
8. Emergency Exit on Shutdown 🚨
	•	Auto-exits positions if you stop the bot (Ctrl+C)
	•	Prevents forgotten open positions

Quick Start Guide

CONFIG = {
    "dry_run": True,  # Simulation only
    "symbol": "RELIANCE",
    "quantity": 1,
    "max_daily_trades": 10,  # Higher for testing
}
Live Trading (After Testing)

CONFIG = {
    "dry_run": False,  # LIVE ORDERS
    "symbol": "INFY",
    "quantity": 1,
    "product": "I",  # Intraday
    "max_daily_loss": 1000,  # Conservative
    "max_daily_trades": 3,  # Start small
    "trailing_stop_loss_pct": 3.0,  # Tight for volatile stocks
}
Example Output
🔸 DRY-RUN | 09:47:23 | RELIANCE: ₹2456.75 | ST: ₹2445.30 | 🟢 BULLISH | Pos: NONE | PnL: ₹0.00 | Trades: 0/5

🚀 SUPERTREND BUY SIGNAL at ₹2456.75
🔸 [DRY-RUN] BUY order simulated | Price: ₹2456.75 | Reason: SuperTrend Long

🔸 DRY-RUN | 10:15:42 | RELIANCE: ₹2478.20 | ST: ₹2451.85 | 🟢 BULLISH | Pos: LONG | PnL: ₹0.00 | Trades: 1/5

🛑 Trailing SL hit at ₹2465.30 (Entry: ₹2456.75, High: ₹2490.50)
   💰 LONG Exit PnL: ₹8.55
🔸 [DRY-RUN] SELL order simulated | Price: ₹2465.30 | Reason: Trailing SL

-----------------------------------------------------------------------------



TELEGRAM_TOKEN   = "8399704503:AAFretqKEteozrb8g-Lqbczxw29Kh9vRt04"       # from @BotFather
TELEGRAM_CHAT_ID = "710925279"        # from @userinfobot

https://api.telegram.org/bot8399704503:AAFretqKEteozrb8g-Lqbczxw29Kh9vRt04/getUpdates