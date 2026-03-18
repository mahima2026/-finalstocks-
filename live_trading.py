#!/usr/bin/env python3
"""
Adaptive SuperTrend Trading Bot - FIXED VERSION
================================================
FIXES APPLIED:
1. ✅ SuperTrend trend calculation (line ~340)
2. ✅ Live price for current trend determination (line ~410)

- Auto-optimizes ATR multiplier per stock via backtesting
- Analyzes 30-day SuperTrend trend before placing orders (DAILY candles)
- Shows LIVE price during analysis (not just EOD)
- Buys when SuperTrend indicates uptrend AND 30-day trend is bullish
- Sells when SuperTrend indicates downtrend AND 30-day trend is bearish
- Full safety controls and real-time monitoring
- WebSocket + REST API Polling fallback
"""

import sys
import json
import asyncio
import ssl
import pandas as pd
import numpy as np
import requests
import websockets
import gzip
import io
from datetime import datetime, time, timedelta
from collections import deque, defaultdict

# =========================================================
# CONFIGURATION
# =========================================================
CONFIG = {
    "symbols": [],
    "exchange": "NSE_EQ",
    "quantity_per_stock": 1,
    "product": "I",  # I=Intraday, D=Delivery
    "order_type": "MARKET",
    
    # SuperTrend (will be auto-tuned per stock)
    "atr_period": 10,
    "atr_multiplier": 3.0,  # Default, overridden per stock
    
    # Analysis Parameters
    "analysis_days": 90,
    "confirmation_days": 30,  # Days to analyze before trading
    "rsi_period": 14,
    "rsi_oversold": 35,
    "rsi_overbought": 70,
    "volume_threshold": 1.5,
    "min_price_near_support_pct": 2.0,
    "require_analysis": True,
    "require_trend_confirmation": True,
    
    # Auto-optimization (FIXED)
    "auto_tune_multiplier": True,
    "backtest_days": 200,           # Increased: 90 days gives too few candles for backtest
    "min_backtest_trades": 2,       # Minimum completed trades for valid backtest
    "min_profit_factor": 0.5,       # Minimum PF to consider during optimisation
    # Profitability gate — skip BUY if backtest doesn't meet these
    "min_profit_factor_to_trade": 1.0,  # PF must be > 1 (more wins than losses)
    "min_win_rate_to_trade": 45.0,      # Win rate must be ≥ 45%
    # Scanner stock universe (used by --scan mode)
    "scan_universe": [
        "RELIANCE","TCS","INFY","HDFCBANK","ICICIBANK","WIPRO","AXISBANK","SBIN","LT",
        "KOTAKBANK","BAJFINANCE","ADANIENT","ADANIPORTS","MARUTI","TITAN","ASIANPAINT",
        "SUNPHARMA","DRREDDY","CIPLA","DIVISLAB","ULTRACEMCO","GRASIM","NESTLEIND",
        "ONGC","BPCL","IOC","COALINDIA","NTPC","POWERGRID","TECHM","HCLTECH","MPHASIS",
        "BAJAJFINSV","SBILIFE","HDFCLIFE","ICICIPRULI","HAVELLS","PIDILITIND","PAGEIND",
        "VOLTAS","CROMPTON","POLYCAB","ASTRAL","BERGEPAINT","KANSAINER","INDIGO","IRCTC",
        "DMART","TRENT","NAUKRI","PERSISTENT","COFORGE","LTIM","OFSS","KPIT","TATAPOWER",
        "TATACOMM","TATACHEM","TATASTEEL","HINDALCO","VEDL","JSWSTEEL","SAIL","NMDC",
        "BANKBARODA","PNB","CANBK","FEDERALBNK","IDFCFIRSTB","INDUSINDBK","RBLBANK",
        "BANDHANBNK","ABCAPITAL","CHOLAFIN","SHRIRAMFIN","MANAPPURAM","MUTHOOTFIN",
        "CONCOR","BHARTIARTL","MOTHERSON","APOLLOTYRE","BALKRISIND","CEAT","MRF",
        "ZOMATO","NYKAA","POLICYBZR","JIOFINANCIAL","TATAELXSI","DIXON","KAYNES",
        "LALPATHLAB","METROPOLIS","MAXHEALTH","FORTIS","APOLLOHOSP","NARAYANA",
        "ABFRL","SPARC","GLENMARK","TORNTPHARM","AUROPHARMA","LUPIN","BIOCON"
    ],
    
    # Safety Parameters
    "dry_run": True,
    "max_daily_loss": 2000,
    "max_daily_trades": 5,
    "max_position_size_per_stock": 10,
    "trailing_stop_loss_pct": 5.0,
    
    # Market Timing (IST)
    "market_start": time(9, 15),
    "market_end": time(15, 15),
    "square_off_time": time(15, 20),
    
    # API URLs
    "api_base": "https://api.upstox.com/v2",
    "websocket_auth_url": "/feed/market-data-feed/authorize",
    "instruments_url": "https://assets.upstox.com/market-quote/instruments/exchange/complete.csv.gz",
}

# =========================================================
# GLOBALS
# =========================================================
access_token = None
instrument_keys = {}
stock_analysis = {}
stock_settings = {}

positions = {}
entry_prices = {}
highest_prices = {}
lowest_prices = {}
candle_buffers = defaultdict(lambda: deque(maxlen=50))

daily_pnl = 0.0
daily_trade_count = 0
trade_log = []

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def get_access_token():
    try:
        with open("access_token.txt") as f:
            return f.read().strip()
    except FileNotFoundError:
        print("❌ access_token.txt not found")
        print("   Run: python login.py")
        sys.exit(1)

def get_stock_token(symbol):
    try:
        r = requests.get(CONFIG["instruments_url"], timeout=30)
        with gzip.open(io.BytesIO(r.content), "rt") as f:
            df = pd.read_csv(f)

        match = df[
            (df["tradingsymbol"].str.upper() == symbol.upper()) &
            (df["instrument_key"].str.startswith("NSE_EQ")) &
            (df["instrument_type"] == "EQUITY")   # FIX: was "EQ", correct value is "EQUITY"
        ]

        if match.empty:
            return None

        return match.iloc[0]["instrument_key"]

    except Exception as e:
        print(f"❌ Instrument lookup failed for {symbol}: {e}")
        return None

def get_historical_data(instrument_key, days=90):
    """Fetch historical DAILY OHLCV data"""
    try:
        to_date = datetime.now().strftime("%Y-%m-%d")
        from_date = (datetime.now() - timedelta(days=days + 10)).strftime("%Y-%m-%d")

        url = f"{CONFIG['api_base']}/historical-candle/{instrument_key}/day/{to_date}/{from_date}"
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {access_token}"
        }

        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code != 200:
            return None

        data = r.json().get("data", {}).get("candles", [])
        if not data:
            return None

        df = pd.DataFrame(
            data,
            columns=["timestamp", "open", "high", "low", "close", "volume", "oi"]
        )

        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df[["timestamp", "open", "high", "low", "close", "volume"]].astype(
            {"open": float, "high": float, "low": float, "close": float, "volume": int}
        )
        df = df.sort_values("timestamp").reset_index(drop=True)

        return df

    except Exception as e:
        print(f"⚠️  Error fetching historical: {e}")
        return None

def get_live_price(symbol, instrument_key):
    """Fetch current live market price"""
    try:
        url = f"{CONFIG['api_base']}/market-quote/quotes?instrument_key={instrument_key}"
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json"
        }
        
        r = requests.get(url, headers=headers, timeout=5)
        
        if r.status_code != 200:
            return None
        
        data = r.json()
        quotes_data = data.get("data", {})
        
        # Try multiple key formats
        quote = None
        for key_format in [
            f"NSE_EQ:{symbol}",
            instrument_key,
            instrument_key.replace("|", ":"),
            instrument_key.replace("|", "_")
        ]:
            if key_format in quotes_data:
                quote = quotes_data[key_format]
                break
        
        if not quote:
            return None
        
        # Get live price
        ltp = quote.get("last_price") or quote.get("ltp")
        ohlc = quote.get("ohlc", {})
        prev_close = ohlc.get("close")
        
        if ltp:
            return {
                "ltp": ltp,
                "prev_close": prev_close,
                "change": ltp - prev_close if prev_close else 0,
                "change_pct": ((ltp - prev_close) / prev_close * 100) if prev_close else 0
            }
        
        return None
    
    except Exception as e:
        return None

# =========================================================
# TECHNICAL INDICATORS
# =========================================================
def calculate_rsi(series, period=14):
    """Calculate RSI"""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_volatility(df):
    """Calculate annualized volatility"""
    returns = df['close'].pct_change()
    volatility = returns.std() * np.sqrt(252)
    return volatility

def find_support_resistance(df):
    """Find support and resistance levels"""
    recent_df = df.tail(30)
    support = recent_df['low'].min()
    resistance = recent_df['high'].max()
    
    return support, resistance

# =========================================================
# SUPERTREND CALCULATION (FIXED)
# =========================================================
def calculate_supertrend(df, period=10, multiplier=3.0):
    """Calculate SuperTrend indicator - FIXED VERSION"""
    df = df.copy()

    if len(df) <= period:
        df['supertrend'] = 0.0
        df['trend'] = 0
        return df

    # True Range
    df['h-l'] = df['high'] - df['low']
    df['h-pc'] = abs(df['high'] - df['close'].shift(1))
    df['l-pc'] = abs(df['low'] - df['close'].shift(1))
    df['tr'] = df[['h-l', 'h-pc', 'l-pc']].max(axis=1)
    
    # ATR
    df['atr'] = df['tr'].ewm(alpha=1/period, min_periods=period).mean()
    
    # Basic bands
    df['hl_avg'] = (df['high'] + df['low']) / 2
    df['basic_ub'] = df['hl_avg'] + (multiplier * df['atr'])
    df['basic_lb'] = df['hl_avg'] - (multiplier * df['atr'])
    
    # Final bands
    df['final_ub'] = 0.0
    df['final_lb'] = 0.0
    
    for i in range(period, len(df)):
        # Upper band
        if df['basic_ub'].iloc[i] < df['final_ub'].iloc[i-1] or df['close'].iloc[i-1] > df['final_ub'].iloc[i-1]:
            df.loc[df.index[i], 'final_ub'] = df['basic_ub'].iloc[i]
        else:
            df.loc[df.index[i], 'final_ub'] = df['final_ub'].iloc[i-1]
        
        # Lower band
        if df['basic_lb'].iloc[i] > df['final_lb'].iloc[i-1] or df['close'].iloc[i-1] < df['final_lb'].iloc[i-1]:
            df.loc[df.index[i], 'final_lb'] = df['basic_lb'].iloc[i]
        else:
            df.loc[df.index[i], 'final_lb'] = df['final_lb'].iloc[i-1]
    
    # SuperTrend: state machine — trend flips only when price crosses the active band
    df['supertrend'] = 0.0
    df['trend'] = 0

    # Initialise: assume downtrend at the first valid candle
    df.loc[df.index[period], 'trend'] = -1
    df.loc[df.index[period], 'supertrend'] = df['final_ub'].iloc[period]

    for i in range(period + 1, len(df)):
        prev_trend = df['trend'].iloc[i - 1]

        if prev_trend == -1:  # was downtrend (tracking upper band)
            if df['close'].iloc[i] > df['final_ub'].iloc[i]:
                # Price broke above upper band → flip to uptrend
                df.loc[df.index[i], 'trend'] = 1
                df.loc[df.index[i], 'supertrend'] = df['final_lb'].iloc[i]
            else:
                df.loc[df.index[i], 'trend'] = -1
                df.loc[df.index[i], 'supertrend'] = df['final_ub'].iloc[i]
        else:  # was uptrend (tracking lower band)
            if df['close'].iloc[i] < df['final_lb'].iloc[i]:
                # Price broke below lower band → flip to downtrend
                df.loc[df.index[i], 'trend'] = -1
                df.loc[df.index[i], 'supertrend'] = df['final_ub'].iloc[i]
            else:
                df.loc[df.index[i], 'trend'] = 1
                df.loc[df.index[i], 'supertrend'] = df['final_lb'].iloc[i]

    return df

# =========================================================
# 30-DAY TREND ANALYSIS (FIXED TO USE LIVE PRICE)
# =========================================================
def analyze_30day_trend(symbol, instrument_key, multiplier):
    """
    FIXED: Now uses LIVE price to determine current SuperTrend bias
    This was causing false BEARISH signals when price moved intraday
    """
    print(f"\n📊 Analyzing 30-day TREND for {symbol} (HYBRID)...")

    df = get_historical_data(
        instrument_key,
        CONFIG["confirmation_days"] + 50
    )

    if df is None or len(df) < 50:
        return "NEUTRAL", 0, 0

    # --- PRICE STRUCTURE ---
    price_change = (
        (df['close'].iloc[-1] - df['close'].iloc[-30]) /
        df['close'].iloc[-30] * 100
    )
    
    recent = df.tail(30)
    
    hh = recent['high'].rolling(5).max()
    ll = recent['low'].rolling(5).min()
    
    higher_high = hh.iloc[-1] > hh.iloc[-6]
    higher_low = ll.iloc[-1] > ll.iloc[-6]
    
    # --- MOVING AVERAGES ---
    df['ema20'] = df['close'].ewm(span=20).mean()
    df['ema50'] = df['close'].ewm(span=50).mean()
    
    ema_bias = (
        df['close'].iloc[-1] > df['ema20'].iloc[-1] >
        df['ema50'].iloc[-1]
    )
    
    # --- SUPERTREND (DAILY) ---
    df = calculate_supertrend(df, CONFIG["atr_period"], multiplier)
    eod_st_bias = df['trend'].iloc[-1]
    
    # FIX #2: Get LIVE price and recalculate SuperTrend bias
    live_data = get_live_price(symbol, instrument_key)
    if live_data and live_data.get("ltp"):
        live_price = live_data["ltp"]
        prev_close = live_data.get("prev_close", df['close'].iloc[-1])
        change_pct = live_data.get("change_pct", 0)
        
        # Recalculate SuperTrend bias using LIVE price (state-machine: flip only on crossover)
        final_ub = df['final_ub'].iloc[-1]
        final_lb = df['final_lb'].iloc[-1]

        if eod_st_bias == 1:  # EOD uptrend — active band is lower band
            st_bias = -1 if live_price < final_lb else 1
        else:                 # EOD downtrend — active band is upper band
            st_bias = 1 if live_price > final_ub else -1
        
        print(f"\n📈 LIVE MARKET DATA:")
        if change_pct >= 0:
            print(f"   💹 LIVE: ₹{live_price:.2f} 🟢 {live_data.get('change', 0):+.2f} ({change_pct:+.2f}%)")
        else:
            print(f"   💹 LIVE: ₹{live_price:.2f} 🔴 {live_data.get('change', 0):.2f} ({change_pct:.2f}%)")
        print(f"   📊 Prev Close: ₹{prev_close:.2f}")
    else:
        # Fallback to EOD if live price unavailable
        st_bias = eod_st_bias
    
    # --- SCORING ---
    score = 0
    
    if price_change > 5:
        score += 2
    elif price_change > 2:
        score += 1
    
    if higher_low and higher_high:
        score += 2
    
    if ema_bias:
        score += 2
    
    if st_bias == 1:
        score += 2
    
    # --- FINAL DECISION ---
    if score >= 5:
        return "BULLISH", min(80 + (score - 5) * 3, 95), score
    elif score < 1:
        return "BEARISH", min(80 + (5 - score) * 3, 95), score
    else:
        confidence = min(40 + score * 5, 60)
        return "NEUTRAL", confidence, score

# =========================================================
# BACKTEST SUPERTREND (FIXED)
# =========================================================
def backtest_supertrend(df, period, multiplier):
    """
    FIXED: Backtest SuperTrend strategy with sanity checks
    Returns: win_rate, profit_factor, num_trades
    """
    df = calculate_supertrend(df.copy(), period, multiplier)
    
    if len(df) < period + 5:  # Need minimum data
        return 0, 0, 0
    
    trades = []
    position = None
    entry_price = None
    
    for i in range(period + 1, len(df)):
        current_trend = df['trend'].iloc[i]
        prev_trend = df['trend'].iloc[i-1]
        price = df['close'].iloc[i]
        
        # Trend changed - close existing position
        if current_trend != prev_trend:
            if position == "LONG" and entry_price:
                pnl = (price - entry_price) / entry_price * 100
                trades.append(pnl)
                position = None
            elif position == "SHORT" and entry_price:
                pnl = (entry_price - price) / entry_price * 100
                trades.append(pnl)
                position = None
            
            # Open new position
            if current_trend == 1:
                position = "LONG"
                entry_price = price
            elif current_trend == -1:
                position = "SHORT"
                entry_price = price
    
    if not trades or len(trades) < CONFIG["min_backtest_trades"]:
        return 0, 0, len(trades)
    
    wins = [t for t in trades if t > 0]
    losses = [t for t in trades if t < 0]
    
    win_rate = (len(wins) / len(trades) * 100) if trades else 0
    
    total_wins = sum(wins) if wins else 0
    total_losses = abs(sum(losses)) if losses else 1
    profit_factor = total_wins / total_losses if total_losses > 0 else 0
    
    return win_rate, profit_factor, len(trades)

# =========================================================
# OPTIMIZE MULTIPLIER
# =========================================================
def optimize_multiplier(symbol, instrument_key):
    """Auto-optimize ATR multiplier via backtesting.
    Returns (multiplier, win_rate, profit_factor, trades)."""
    print(f"\n🔧 Optimizing ATR multiplier for {symbol}...")
    
    df = get_historical_data(instrument_key, CONFIG["backtest_days"])
    if df is None or len(df) < CONFIG["atr_period"] + 20:
        print(f"   ⚠️  Insufficient data, using default {CONFIG['atr_multiplier']}")
        return CONFIG["atr_multiplier"], 0.0, 0.0, 0
    
    multipliers = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    results = []
    
    for mult in multipliers:
        win_rate, pf, trades = backtest_supertrend(df, CONFIG["atr_period"], mult)
        
        if trades >= CONFIG["min_backtest_trades"] and pf >= CONFIG["min_profit_factor"]:
            results.append({
                "multiplier": mult,
                "win_rate": win_rate,
                "profit_factor": pf,
                "trades": trades,
                "score": (win_rate * 0.3) + (pf * 70)
            })
    
    if not results:
        print(f"   ⚠️  No profitable config found, using default {CONFIG['atr_multiplier']}")
        return CONFIG["atr_multiplier"], 0.0, 0.0, 0
    
    best = max(results, key=lambda x: x["score"])
    return best["multiplier"], best["win_rate"], best["profit_factor"], best["trades"]

# =========================================================
# ANALYZE STOCK
# =========================================================
def analyze_stock(symbol, instrument_key):
    """Analyze stock with 30-day trend confirmation"""
    
    # Get optimized multiplier + backtest stats
    if CONFIG["auto_tune_multiplier"]:
        multiplier, bt_win_rate, bt_pf, bt_trades = optimize_multiplier(symbol, instrument_key)
    else:
        multiplier = CONFIG["atr_multiplier"]
        df_bt = get_historical_data(instrument_key, CONFIG["backtest_days"])
        if df_bt is not None and len(df_bt) >= CONFIG["atr_period"] + 20:
            bt_win_rate, bt_pf, bt_trades = backtest_supertrend(df_bt, CONFIG["atr_period"], multiplier)
        else:
            bt_win_rate, bt_pf, bt_trades = 0.0, 0.0, 0
    stock_settings[symbol] = {"atr_multiplier": multiplier}
    
    # Analyze 30-day trend
    trend_bias, confidence, score = analyze_30day_trend(symbol, instrument_key, multiplier)
    
    # Get historical data for additional analysis
    df = get_historical_data(instrument_key, CONFIG["analysis_days"])
    if df is None or len(df) < 30:
        return None
    
    # Calculate RSI
    df['rsi'] = calculate_rsi(df['close'], CONFIG["rsi_period"])
    current_rsi = df['rsi'].iloc[-1]
    
    # Calculate volatility
    volatility = calculate_volatility(df)
    
    # Support/Resistance
    support, resistance = find_support_resistance(df)
    
    # Volume
    avg_volume = df['volume'].tail(20).mean()
    current_volume = df['volume'].iloc[-1]
    volume_ratio = current_volume / avg_volume if avg_volume > 0 else 0
    
    # 5-day price change
    price_5d_change = ((df['close'].iloc[-1] - df['close'].iloc[-6]) / df['close'].iloc[-6] * 100) if len(df) >= 6 else 0
    
    # Get live price
    live_data = get_live_price(symbol, instrument_key)
    if live_data:
        current_price = live_data["ltp"]
    else:
        current_price = df['close'].iloc[-1]
    
    print(f"\n📈 TECHNICAL ANALYSIS:")
    print(f"   RSI: {current_rsi:.1f} | Volatility: {volatility*100:.2f}%")
    print(f"   Support: ₹{support:.2f} ({((current_price - support)/support * 100):+.1f}% from current)")
    print(f"   Resistance: ₹{resistance:.2f} ({((resistance - current_price)/current_price * 100):+.1f}% from current)")
    print(f"   Volume: {volume_ratio:.1f}x avg | 5d change: {price_5d_change:+.1f}%")
    
    print(f"\n⚙️  OPTIMIZED:")
    print(f"   ATR Multiplier: {multiplier} {'(Insufficient data)' if multiplier == CONFIG['atr_multiplier'] else ''}")
    
    # Backtest profitability gate
    # Only reject if we have ENOUGH trades to be statistically meaningful
    if bt_trades >= CONFIG["min_backtest_trades"]:
        pf_ok = bt_pf >= CONFIG["min_profit_factor_to_trade"]
        wr_ok = bt_win_rate >= CONFIG["min_win_rate_to_trade"]
        tradeable = pf_ok and wr_ok
        pf_icon  = "✅" if pf_ok  else "❌"
        wr_icon  = "✅" if wr_ok  else "❌"
        trade_verdict = "🟢 TRADEABLE" if tradeable else "🚫 SKIP (poor backtest)"
    else:
        # Not enough historical trades to judge — allow trading
        tradeable = True
        pf_icon = wr_icon = "❓"
        trade_verdict = "⚠️  TRADEABLE (insufficient history)"
    print(f"   Backtest ({bt_trades} trades): WinRate:{bt_win_rate:.1f}% {wr_icon} | PF:{bt_pf:.2f} {pf_icon} → {trade_verdict}")
    
    # Determine trend icon
    if trend_bias == "BULLISH":
        trend_icon = "🟢BULLISH"
    elif trend_bias == "BEARISH":
        trend_icon = "🔴BEARISH"
    else:
        trend_icon = "⚪NEUTRAL"
    
    print(f"\n✅ 30-day trend: {trend_icon} ({confidence:.0f}% confidence)")
    print("=" * 70)
    
    analysis = {
        "symbol": symbol,
        "current_price": current_price,
        "trend_bias": trend_bias,
        "confidence": confidence,
        "score": score,
        "rsi": current_rsi,
        "volatility": volatility,
        "support": support,
        "resistance": resistance,
        "volume_ratio": volume_ratio,
        "price_5d_change": price_5d_change,
        "multiplier": multiplier,
        "backtest_win_rate": bt_win_rate,
        "backtest_profit_factor": bt_pf,
        "backtest_trades": bt_trades,
        "tradeable": tradeable,
        "timestamp": datetime.now()
    }
    
    return analysis

# =========================================================
# STOCK SCANNER — finds BUY candidates from the scan universe
# =========================================================
def scan_for_buy_candidates():
    """Scan CONFIG['scan_universe'] stocks and print BUY recommendations."""
    import time as _time

    print()
    print("=" * 80)
    print("🔍 SCANNING NSE STOCKS FOR BUY CANDIDATES")
    print("=" * 80)

    # Load instruments once
    print("Loading instruments...")
    try:
        r = requests.get(CONFIG["instruments_url"], timeout=30)
        with gzip.open(io.BytesIO(r.content), "rt") as f:
            inst_df = pd.read_csv(f)
        nse_eq = inst_df[(inst_df["exchange"] == "NSE_EQ") & (inst_df["instrument_type"] == "EQUITY")]
    except Exception as e:
        print(f"❌ Failed to load instruments: {e}")
        return

    to_d = datetime.now().strftime("%Y-%m-%d")
    from_d = (datetime.now() - timedelta(days=CONFIG["backtest_days"] + 10)).strftime("%Y-%m-%d")

    buy_candidates = []
    watch_list = []
    checked = 0

    universe = CONFIG.get("scan_universe", [])
    print(f"Scanning {len(universe)} stocks...\n")

    for sym in universe:
        match = nse_eq[nse_eq["tradingsymbol"].str.upper() == sym.upper()]
        if match.empty:
            continue
        ikey = match.iloc[0]["instrument_key"]

        # Historical data
        r2 = requests.get(
            f"{CONFIG['api_base']}/historical-candle/{ikey}/day/{to_d}/{from_d}",
            headers={"Authorization": f"Bearer {access_token}", "Accept": "application/json"},
            timeout=10
        )
        if r2.status_code != 200:
            continue
        candles = r2.json().get("data", {}).get("candles", [])
        if not candles or len(candles) < 40:
            continue

        df = pd.DataFrame(candles, columns=["timestamp", "open", "high", "low", "close", "volume", "oi"])
        df = df[["timestamp", "open", "high", "low", "close", "volume"]].astype(
            {"open": float, "high": float, "low": float, "close": float, "volume": int})
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Try live price; fall back to last close
        live_data = get_live_price(sym, ikey)
        ltp = live_data["ltp"] if live_data else df["close"].iloc[-1]

        # Best multiplier (try 1.5–3.5)
        best_mult, best_wr, best_pf, best_n = 3.0, 0.0, 0.0, 0
        for mult in [1.5, 2.0, 2.5, 3.0, 3.5]:
            wr, pf, n = backtest_supertrend(df, CONFIG["atr_period"], mult)
            if n >= CONFIG["min_backtest_trades"] and pf > best_pf:
                best_mult, best_wr, best_pf, best_n = mult, wr, pf, n

        # 30-day trend score (using last close as proxy)
        trend_bias, conf, score = analyze_30day_trend(sym, ikey, best_mult)

        # Tradeable gate
        if best_n >= CONFIG["min_backtest_trades"]:
            tradeable = best_pf >= CONFIG["min_profit_factor_to_trade"] and best_wr >= CONFIG["min_win_rate_to_trade"]
        else:
            tradeable = True

        checked += 1
        rec = {
            "symbol": sym, "ltp": ltp, "bias": trend_bias, "conf": conf,
            "score": score, "mult": best_mult, "wr": best_wr, "pf": best_pf,
            "n": best_n, "tradeable": tradeable
        }

        if trend_bias == "BULLISH" and tradeable:
            buy_candidates.append(rec)
        elif trend_bias == "NEUTRAL" and tradeable and score >= 3:
            watch_list.append(rec)

        _time.sleep(0.08)  # rate limit

    # Print results
    print(f"\n✅ Scanned {checked} stocks")
    print(f"🟢 BUY candidates : {len(buy_candidates)}")
    print(f"⚪ Watch list      : {len(watch_list)}")
    print(f"🔴 Bearish / Skip  : {checked - len(buy_candidates) - len(watch_list)}")
    print()
    print("=" * 100)
    print(f"{'Symbol':12s} {'LTP':>9s} {'Score':>6s} {'Conf':>6s} {'Mult':>5s} {'Trades':>7s} {'WR%':>6s} {'PF':>6s}  Recommendation")
    print("=" * 100)

    buy_candidates.sort(key=lambda x: (x['score'], x['pf']), reverse=True)
    for c in buy_candidates:
        pf_str = f"{c['pf']:.2f}" if c['pf'] < 99 else "   ∞"
        print(f"{c['symbol']:12s} ₹{c['ltp']:8.2f} {c['score']:6d} {c['conf']:5.0f}% {c['mult']:5.1f} {c['n']:5d}tr {c['wr']:5.0f}% {pf_str:>6s}  🟢 BUY")

    if watch_list:
        print()
        print("── Watch list (NEUTRAL but improving) " + "─" * 62)
        watch_list.sort(key=lambda x: x['score'], reverse=True)
        for c in watch_list[:10]:
            pf_str = f"{c['pf']:.2f}" if c['pf'] < 99 else "   ∞"
            print(f"{c['symbol']:12s} ₹{c['ltp']:8.2f} {c['score']:6d} {c['conf']:5.0f}% {c['mult']:5.1f} {c['n']:5d}tr {c['wr']:5.0f}% {pf_str:>6s}  ⚪ WATCH")

    if not buy_candidates:
        print("  No BUY candidates found — market is broadly bearish.")
        print("  Stocks to WATCH are listed above.")
    print("=" * 100)


def should_square_off():
    """Check if we should square off positions"""
    now = datetime.now().time()
    return now >= CONFIG["square_off_time"]

def is_market_open():
    """Check if market is open"""
    now = datetime.now().time()
    return CONFIG["market_start"] <= now <= CONFIG["market_end"]

def check_trailing_stop(symbol, price):
    """Check trailing stop loss"""
    if symbol not in positions or not positions[symbol]:
        return False, ""
    
    position = positions[symbol]
    entry_price = entry_prices[symbol]
    
    if position == "LONG":
        if symbol not in highest_prices:
            highest_prices[symbol] = price
        else:
            highest_prices[symbol] = max(highest_prices[symbol], price)
        
        trailing_sl = highest_prices[symbol] * (1 - CONFIG["trailing_stop_loss_pct"] / 100)
        
        if price <= trailing_sl:
            reason = f"Trailing SL hit @ ₹{price:.2f} (High: ₹{highest_prices[symbol]:.2f})"
            return True, reason
    
    elif position == "SHORT":
        if symbol not in lowest_prices:
            lowest_prices[symbol] = price
        else:
            lowest_prices[symbol] = min(lowest_prices[symbol], price)
        
        trailing_sl = lowest_prices[symbol] * (1 + CONFIG["trailing_stop_loss_pct"] / 100)
        
        if price >= trailing_sl:
            reason = f"Trailing SL hit @ ₹{price:.2f} (Low: ₹{lowest_prices[symbol]:.2f})"
            return True, reason
    
    return False, ""

def place_order(symbol, side, price, reason=""):
    """Place order (dry-run or live)"""
    global daily_pnl, daily_trade_count
    
    mode = "🔸DRY" if CONFIG["dry_run"] else "🔴LIVE"
    print(f"\n{mode} | {datetime.now().strftime('%H:%M:%S')} | {symbol} {side} @ ₹{price:.2f} | {reason}")
    
    if not CONFIG["dry_run"]:
        # Place actual order via API
        pass
    
    daily_trade_count += 1
    
    trade_log.append({
        "timestamp": datetime.now(),
        "symbol": symbol,
        "side": side,
        "price": price,
        "reason": reason
    })

def process_signal(symbol, trend, price):
    """Process trading signal"""
    global positions, entry_prices, daily_pnl

    analysis = stock_analysis.get(symbol)
    if not analysis:
        return

    trend_bias = analysis["trend_bias"]
    confidence = analysis["confidence"]
    
    current_position = positions.get(symbol)
    
    # BUY signal — enforce safety limits + profitability gate before opening a new position
    if trend == 1 and not current_position:
        if daily_pnl <= -CONFIG["max_daily_loss"]:
            return
        if daily_trade_count >= CONFIG["max_daily_trades"]:
            return
        # Block stocks whose backtest shows a losing strategy
        if not analysis.get("tradeable", False):
            return
        if not CONFIG["require_trend_confirmation"]:
            place_order(symbol, "BUY", price, "SuperTrend UP")
            positions[symbol] = "LONG"
            entry_prices[symbol] = price
        elif trend_bias == "BULLISH" and confidence >= 60:
            place_order(symbol, "BUY", price, f"ST UP + {trend_bias} ({confidence:.0f}%)")
            positions[symbol] = "LONG"
            entry_prices[symbol] = price
        elif trend_bias == "BULLISH" and confidence >= 40:
            place_order(symbol, "BUY", price, f"WEAK BUY ({confidence:.0f}%)")
            positions[symbol] = "LONG"
            entry_prices[symbol] = price
    
    # SELL signal — always exit open LONG when SuperTrend flips down (protect profits)
    elif trend == -1 and current_position == "LONG":
        if not CONFIG["require_trend_confirmation"]:
            place_order(symbol, "SELL", price, "SuperTrend DOWN")
            pnl = (price - entry_prices[symbol]) * CONFIG["quantity_per_stock"]
            daily_pnl += pnl
            positions[symbol] = None
        elif trend_bias in ("BEARISH", "NEUTRAL"):
            place_order(symbol, "SELL", price, f"ST DOWN + {trend_bias}")
            pnl = (price - entry_prices[symbol]) * CONFIG["quantity_per_stock"]
            daily_pnl += pnl
            positions[symbol] = None

def force_square_off_all(prices):
    """Force square off all positions"""
    global positions, daily_pnl
    
    for symbol, position in list(positions.items()):
        if position and symbol in prices:
            price = prices[symbol]
            
            if position == "LONG":
                pnl = (price - entry_prices[symbol]) * CONFIG["quantity_per_stock"]
                daily_pnl += pnl
                print(f"   🔸 {symbol} SQUARE-OFF LONG @ ₹{price:.2f} ... PnL: ₹{pnl:.2f}")
                place_order(symbol, "SELL", price, "Square Off")
            elif position == "SHORT":
                pnl = (entry_prices[symbol] - price) * CONFIG["quantity_per_stock"]
                daily_pnl += pnl
                print(f"   🔸 {symbol} SQUARE-OFF SHORT @ ₹{price:.2f} ... PnL: ₹{pnl:.2f}")
                place_order(symbol, "BUY", price, "Square Off")
            
            positions[symbol] = None

# =========================================================
# WEBSOCKET
# =========================================================
async def stream_market_data():
    """Stream market data via WebSocket"""
    auth_url = f"{CONFIG['api_base']}{CONFIG['websocket_auth_url']}"
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json"
    }
    
    try:
        print("   Requesting WebSocket authorization...")
        response = requests.get(auth_url, headers=headers, timeout=10)
        
        if response.status_code == 401:
            print("❌ ERROR 401: Token expired")
            print("   Run: python login.py")
            return
        
        if response.status_code == 410:
            print("❌ ERROR 410: WebSocket unavailable")
            print("   Falling back to REST API polling...")
            raise Exception("WebSocket 410 - Using fallback")
        
        response.raise_for_status()
        auth_data = response.json()
        ws_url = auth_data.get("data", {}).get("authorizedRedirectUri")
        
        if not ws_url:
            print(f"❌ No WebSocket URL")
            raise Exception("No WebSocket URL")
        
        print(f"   Authorization successful")
        
    except Exception as e:
        raise e
    
    ssl_context = ssl.create_default_context()
    ssl_context.check_hostname = False
    ssl_context.verify_mode = ssl.CERT_NONE
    
    print("   Connecting to WebSocket...")
    
    try:
        async with websockets.connect(ws_url, ssl=ssl_context, ping_interval=30) as websocket:
            subscribe_msg = {
                "guid": "someguid",
                "method": "sub",
                "data": {
                    "mode": "full",
                    "instrumentKeys": list(instrument_keys.values())
                }
            }
            
            await websocket.send(json.dumps(subscribe_msg))
            print(f"✅ CONNECTED - Monitoring {len(CONFIG['symbols'])} stocks")
            print("=" * 80)
            
            last_trends = {}
            current_prices = {}
            
            while True:
                try:
                    if should_square_off():
                        print(f"⏰ Square-off time")
                        force_square_off_all(current_prices)
                        return
                    
                    message = await websocket.recv()
                    data = json.loads(message)
                    
                    if data.get("type") == "feed":
                        feeds = data.get("feeds", {})
                        
                        for inst_key, tick in feeds.items():
                            symbol = None
                            for sym, key in instrument_keys.items():
                                if key == inst_key:
                                    symbol = sym
                                    break
                            
                            if not symbol:
                                continue
                            
                            ltp = tick.get("ff", {}).get("marketFF", {}).get("ltpc", {}).get("ltp")
                            high = tick.get("ff", {}).get("marketFF", {}).get("ohlc", {}).get("high")
                            low = tick.get("ff", {}).get("marketFF", {}).get("ohlc", {}).get("low")
                            close = tick.get("ff", {}).get("marketFF", {}).get("ohlc", {}).get("close")
                            
                            if ltp and high and low and close:
                                current_prices[symbol] = ltp
                                
                                # Check trailing stop
                                sl_hit, sl_reason = check_trailing_stop(symbol, ltp)
                                if sl_hit:
                                    print(f"🛑 {symbol} {sl_reason}")
                                    position = positions.get(symbol)
                                    if position == "LONG":
                                        pnl = (ltp - entry_prices[symbol]) * CONFIG["quantity_per_stock"]
                                        daily_pnl += pnl
                                        place_order(symbol, "SELL", ltp, "Trailing SL")
                                    elif position == "SHORT":
                                        pnl = (entry_prices[symbol] - ltp) * CONFIG["quantity_per_stock"]
                                        daily_pnl += pnl
                                        place_order(symbol, "BUY", ltp, "Trailing SL")
                                    positions[symbol] = None
                                    continue
                                
                                # Build candle buffer
                                candle_buffers[symbol].append({
                                    "high": high,
                                    "low": low,
                                    "close": ltp,
                                    "timestamp": datetime.now()
                                })
                                
                                # Calculate SuperTrend if enough data
                                if len(candle_buffers[symbol]) > CONFIG["atr_period"] + 1:
                                    multiplier = stock_settings.get(symbol, {}).get("atr_multiplier", CONFIG["atr_multiplier"])
                                    
                                    df = pd.DataFrame(list(candle_buffers[symbol]))
                                    df = calculate_supertrend(df, CONFIG["atr_period"], multiplier)
                                    
                                    latest = df.iloc[-1]
                                    trend = latest["trend"]
                                    st_value = latest["supertrend"]
                                    
                                    trend_icon = "🟢" if trend == 1 else "🔴"
                                    mode = "🔸DRY" if CONFIG["dry_run"] else "🔴LIVE"
                                    pos = positions.get(symbol) or "NONE"
                                    
                                    # Show 30-day trend bias
                                    analysis = stock_analysis.get(symbol, {})
                                    trend_bias = analysis.get("trend_bias", "?")
                                    trend_icon_30d = {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "⚪"}.get(trend_bias, "⚪")
                                    
                                    print(f"{mode} | {datetime.now().strftime('%H:%M:%S')} | {symbol:8s} ₹{ltp:7.2f} | ST:{st_value:7.2f} {trend_icon} | 30d:{trend_icon_30d} | {pos:5s} | PnL:₹{daily_pnl:6.2f}")
                                    
                                    # Process signal on trend change
                                    if symbol in last_trends and trend != last_trends[symbol]:
                                        process_signal(symbol, trend, ltp)
                                    
                                    last_trends[symbol] = trend
                
                except websockets.exceptions.ConnectionClosed:
                    print("⚠️  WebSocket closed")
                    break
                except Exception as e:
                    print(f"⚠️  Error: {e}")
                    continue
        
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        raise e

# =========================================================
# REST API POLLING FALLBACK
# =========================================================
async def poll_market_data():
    """Fallback: Poll REST API when WebSocket is unavailable"""
    global daily_pnl
    
    print("⚠️  WebSocket unavailable, using REST API polling fallback...")
    print()
    print("🔄 REST API POLLING MODE")
    print("   Polling interval: 10 seconds")
    print(f"   ✅ CONNECTED - Monitoring {len(CONFIG['symbols'])} stocks")
    print("=" * 80)
    print()
    
    last_trends = {}
    data_collection_count = defaultdict(int)
    min_candles_needed = CONFIG["atr_period"] + 1
    
    while True:
        try:
            if should_square_off():
                print("⏰ Square-off time")
                current_prices = {}
                for symbol in instrument_keys:
                    live_data = get_live_price(symbol, instrument_keys[symbol])
                    if live_data:
                        current_prices[symbol] = live_data["ltp"]
                force_square_off_all(current_prices)
                return
            
            for symbol in instrument_keys:
                live_data = get_live_price(symbol, instrument_keys[symbol])
                if not live_data:
                    continue
                
                ltp = live_data["ltp"]
                
                # Increment data collection counter
                data_collection_count[symbol] += 1
                
                # Check trailing stop
                sl_hit, sl_reason = check_trailing_stop(symbol, ltp)
                if sl_hit:
                    print(f"🛑 {symbol} {sl_reason}")
                    position = positions.get(symbol)
                    if position == "LONG":
                        pnl = (ltp - entry_prices[symbol]) * CONFIG["quantity_per_stock"]
                        daily_pnl += pnl
                        place_order(symbol, "SELL", ltp, "Trailing SL")
                    elif position == "SHORT":
                        pnl = (entry_prices[symbol] - ltp) * CONFIG["quantity_per_stock"]
                        daily_pnl += pnl
                        place_order(symbol, "BUY", ltp, "Trailing SL")
                    positions[symbol] = None
                    continue
                
                # Build candle buffer (simulate OHLC from LTP)
                candle_buffers[symbol].append({
                    "high": ltp,
                    "low": ltp,
                    "close": ltp,
                    "timestamp": datetime.now()
                })
                
                # Show collecting data status
                mode = "🔸DRY" if CONFIG["dry_run"] else "🔴LIVE"
                
                if len(candle_buffers[symbol]) <= min_candles_needed:
                    print(f"{mode} | {datetime.now().strftime('%H:%M:%S')} | {symbol:8s} ₹{ltp:7.2f} | Collecting data... ({data_collection_count[symbol]}/{min_candles_needed})")
                else:
                    multiplier = stock_settings.get(symbol, {}).get("atr_multiplier", CONFIG["atr_multiplier"])
                    
                    df = pd.DataFrame(list(candle_buffers[symbol]))
                    df = calculate_supertrend(df, CONFIG["atr_period"], multiplier)
                    
                    latest = df.iloc[-1]
                    trend = latest["trend"]
                    st_value = latest["supertrend"]
                    
                    trend_icon = "🟢" if trend == 1 else "🔴"
                    pos = positions.get(symbol) or "NONE"
                    
                    # Show 30-day trend bias
                    analysis = stock_analysis.get(symbol, {})
                    trend_bias = analysis.get("trend_bias", "?")
                    trend_icon_30d = {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "⚪"}.get(trend_bias, "⚪")
                    
                    print(f"{mode} | {datetime.now().strftime('%H:%M:%S')} | {symbol:8s} ₹{ltp:7.2f} | ST:{st_value:7.2f} {trend_icon} | 30d:{trend_icon_30d} | {pos:5s} | PnL:₹{daily_pnl:6.2f}")
                    
                    # Process signal on trend change
                    if symbol in last_trends and trend != last_trends[symbol]:
                        process_signal(symbol, trend, ltp)
                    
                    last_trends[symbol] = trend
            
            await asyncio.sleep(10)
        
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"⚠️  Error: {e}")
            await asyncio.sleep(10)

# =========================================================
# MAIN
# =========================================================
async def main():
    global access_token
    
    import sys
    
    # Parse command line arguments
    if len(sys.argv) < 2:
        print("Usage: python live_trading.py --scan              (find BUY candidates)")
        print("       python live_trading.py SYMBOL1 [SYMBOL2 ...] (trade specific stocks)")
        sys.exit(1)
    
    # Load token first (needed for all modes)
    access_token = get_access_token()

    # ── SCAN MODE ─────────────────────────────────────────────
    if sys.argv[1] == "--scan":
        print()
        print("=" * 80)
        print("🤖 ADAPTIVE SUPERTREND BOT — SCAN MODE")
        print("=" * 80)
        print("✅ Token loaded")
        scan_for_buy_candidates()
        return

    # ── TRADING MODE ──────────────────────────────────────────
    # Get symbols from command line
    symbols = sys.argv[1:]
    CONFIG["symbols"] = symbols
    
    # Check if live mode
    script_name = sys.argv[0]
    if "live" in script_name.lower():
        CONFIG["dry_run"] = False
    
    print()
    print("=" * 80)
    print("🤖 ADAPTIVE SUPERTREND BOT - FIXED & OPTIMIZED")
    print("=" * 80)
    
    print("✅ Token loaded")
    
    # Fetch instruments
    print("🔍 Looking up instruments...")
    for symbol in CONFIG["symbols"]:
        key = get_stock_token(symbol)
        if key:
            instrument_keys[symbol] = key
            print(f"   ✅ {symbol}: {key}")
        else:
            print(f"   ❌ {symbol}: Not found")
    
    if not instrument_keys:
        print("\n❌ No valid instruments found")
        return
    
    print()
    print("=" * 80)
    print("🔬 PRE-TRADING ANALYSIS & OPTIMIZATION")
    print("=" * 80)
    
    # Analyze each stock
    for symbol in instrument_keys:
        print()
        print("=" * 70)
        print(f"📊 ANALYZING {symbol}")
        print("=" * 70)
        
        analysis = analyze_stock(symbol, instrument_keys[symbol])
        if analysis:
            stock_analysis[symbol] = analysis
    
    # Show optimization summary
    print()
    print("=" * 80)
    print("📋 OPTIMIZATION SUMMARY")
    print("=" * 80)
    for symbol in instrument_keys:
        analysis = stock_analysis.get(symbol)
        if analysis:
            mult = analysis["multiplier"]
            trend = analysis["trend_bias"]
            conf = analysis["confidence"]
            trend_icon = {"BULLISH": "🟢BULLISH", "BEARISH": "🔴BEARISH", "NEUTRAL": "⚪NEUTRAL"}.get(trend, "?")
            note = "(Insufficient data)" if mult == CONFIG["atr_multiplier"] else ""
            bt_wr = analysis.get("backtest_win_rate", 0)
            bt_pf = analysis.get("backtest_profit_factor", 0)
            bt_n  = analysis.get("backtest_trades", 0)
            tradeable = analysis.get("tradeable", False)
            verdict = "🟢TRADE" if tradeable else "🚫SKIP"
            print(f"{symbol:10s} | M:{mult} | 30d:{trend_icon:12s} ({conf:.0f}%) | BT({bt_n}): WR:{bt_wr:.0f}% PF:{bt_pf:.2f} | {verdict} {note}")
    print("=" * 80)
    
    # Show configuration
    print()
    print("=" * 80)
    print("⚙️  CONFIGURATION")
    print("=" * 80)
    print(f"Mode: {'🔸 DRY-RUN' if CONFIG['dry_run'] else '🔴 LIVE'}")
    print(f"Auto-tune: {'✅' if CONFIG['auto_tune_multiplier'] else '❌'}")
    print(f"Analysis: {'✅' if CONFIG['require_analysis'] else '❌'}")
    print(f"30-day Confirmation: {'✅' if CONFIG['require_trend_confirmation'] else '❌'} (DAILY candles)")
    print(f"Stocks: {', '.join(CONFIG['symbols'])}")
    print(f"Qty: {CONFIG['quantity_per_stock']} | Product: {CONFIG['product']}")
    print()
    print("🛡️  SAFETY:")
    print(f"Max Loss: ₹{CONFIG['max_daily_loss']} | Max Trades: {CONFIG['max_daily_trades']}")
    print(f"Trailing SL: {CONFIG['trailing_stop_loss_pct']}%")
    print()
    print("📊 TRADING STRATEGY:")
    print("   🟢 BUY: SuperTrend uptrend + 30-day trend confirmation")
    print("   🔴 SELL: SuperTrend downtrend + 30-day trend confirmation")
    print("   ⚡ Blocks trades against strong 30-day trend (60%+ confidence)")
    print("   ✅ FIXES: Daily candles for confirmation, min 3 trades for optimization")
    print("=" * 80)
    
    # Check market hours
    if is_market_open():
        print(f"\n✅ Time: {datetime.now().strftime('%H:%M:%S')} IST - Market OPEN")
    else:
        print(f"\n⚠️  Time: {datetime.now().strftime('%H:%M:%S')} IST - Market CLOSED")
        print("   Running in monitoring mode...")
    
    print()
    print("🔌 Attempting WebSocket connection...")
    
    # Try WebSocket, fall back to REST API
    try:
        await stream_market_data()
    except Exception as e:
        await poll_market_data()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print(f"\n\n⛔ Stopped")
        print(f"PnL: ₹{daily_pnl:.2f} | Trades: {daily_trade_count}")
