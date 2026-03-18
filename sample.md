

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
