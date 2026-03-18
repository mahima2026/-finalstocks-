# single_stock_analyze.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
  SUPER TREND PRO — COMPLETE DECISION SUPPORT SYSTEM
  Full Market Structure + Multi-Timeframe + Risk Management
================================================================================
"""

import pandas as pd
import requests
import gzip, io, sys, pytz, json, os, sqlite3
from datetime import datetime, timedelta, time
import numpy as np
from pathlib import Path

# =========================================================
# CONFIG
# =========================================================
INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz"
LTP_URL         = "https://api.upstox.com/v2/market-quote/ltp"
DB_PATH         = "trades.db"
RISK_PCT        = 1.0      # % of capital to risk per trade
CAPITAL         = 100000   # Default capital (update as needed)

# =========================================================
# ACCESS TOKEN (cached)
# =========================================================
_ACCESS_TOKEN = None

def get_access_token():
    global _ACCESS_TOKEN
    if _ACCESS_TOKEN is None:
        try:
            with open("access_token.txt") as f:
                _ACCESS_TOKEN = f.read().strip()
        except FileNotFoundError:
            print("❌ access_token.txt not found")
            sys.exit(1)
    return _ACCESS_TOKEN

# =========================================================
# DATABASE — POSITION & TRADE TRACKER
# =========================================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS positions (
            symbol      TEXT PRIMARY KEY,
            token       TEXT,
            entry_price REAL,
            entry_date  TEXT,
            stop_loss   REAL,
            target      REAL,
            qty         INTEGER,
            strategy    TEXT,
            status      TEXT DEFAULT 'OPEN'
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS trade_log (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol      TEXT,
            action      TEXT,
            price       REAL,
            qty         INTEGER,
            pnl         REAL,
            date        TEXT,
            reason      TEXT
        )
    """)
    conn.commit()
    conn.close()

def get_position(symbol):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM positions WHERE symbol=? AND status='OPEN'", (symbol,))
    row = c.fetchone()
    conn.close()
    if row:
        cols = ["symbol","token","entry_price","entry_date","stop_loss","target","qty","strategy","status"]
        return dict(zip(cols, row))
    return None

def save_position(symbol, token, entry_price, stop_loss, target, qty, strategy):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        INSERT OR REPLACE INTO positions
        (symbol, token, entry_price, entry_date, stop_loss, target, qty, strategy, status)
        VALUES (?,?,?,?,?,?,?,?,'OPEN')
    """, (symbol, token, entry_price, datetime.now().strftime("%Y-%m-%d"), stop_loss, target, qty, strategy))
    conn.commit()
    conn.close()

def close_position(symbol, exit_price, reason):
    pos = get_position(symbol)
    if not pos:
        return
    pnl = (exit_price - pos["entry_price"]) * pos["qty"]
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("UPDATE positions SET status='CLOSED' WHERE symbol=?", (symbol,))
    c.execute("""
        INSERT INTO trade_log (symbol, action, price, qty, pnl, date, reason)
        VALUES (?,?,?,?,?,?,?)
    """, (symbol, "SELL", exit_price, pos["qty"], pnl, datetime.now().strftime("%Y-%m-%d"), reason))
    conn.commit()
    conn.close()
    return pnl

# =========================================================
# INSTRUMENT LOOKUP (cached per session)
# =========================================================
_instrument_cache = {}

def get_stock_token(symbol):
    if symbol in _instrument_cache:
        return _instrument_cache[symbol]
    try:
        print(f"🔍 Looking up {symbol}...")
        r = requests.get(INSTRUMENTS_URL, timeout=30)
        with gzip.open(io.BytesIO(r.content), "rt") as f:
            df = pd.read_csv(f)
        match = df[
            (df["tradingsymbol"].str.upper() == symbol.upper()) &
            (df["instrument_key"].str.startswith("NSE_EQ"))
        ]
        if match.empty:
            return None
        token = match.iloc[0]["instrument_key"]
        _instrument_cache[symbol] = token
        print(f"✅ Token: {token}")
        return token
    except Exception as e:
        print(f"❌ Lookup failed: {e}")
        return None

# =========================================================
# MARKET STATUS
# =========================================================
def is_market_open():
    ist = pytz.timezone("Asia/Kolkata")
    now = datetime.now(ist)
    open_t  = time(9, 15)
    close_t = time(15, 30)
    status = now.weekday() < 5 and open_t <= now.time() <= close_t
    print(f"🕐 IST {now.strftime('%H:%M:%S')} | Market Open: {status}")
    return status

# =========================================================
# LIVE PRICE
# =========================================================
def get_live_price(token):
    try:
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {get_access_token()}"
        }
        r = requests.get(LTP_URL, headers=headers, params={"instrument_key": token}, timeout=10)
        if r.status_code != 200:
            return None
        data = r.json()
        instrument_data = next(iter(data.get("data", {}).values()), None)
        if instrument_data:
            return float(instrument_data["last_price"])
        return None
    except Exception as e:
        print(f"❌ Live Price Error: {e}")
        return None

# =========================================================
# HISTORICAL DATA
# =========================================================
def get_historical_data(token, days=1200):
    try:
        to_date   = datetime.now().strftime("%Y-%m-%d")
        from_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        url = f"https://api.upstox.com/v2/historical-candle/{token}/day/{to_date}/{from_date}"
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {get_access_token()}"
        }
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code != 200:
            return None
        candles = r.json().get("data", {}).get("candles", [])
        if not candles:
            return None
        df = pd.DataFrame(candles, columns=["timestamp","open","high","low","close","volume","oi"])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df.set_index("timestamp", inplace=True)
        return df[["open","high","low","close","volume"]].astype(float).sort_index()
    except Exception as e:
        print(f"❌ Historical Exception: {e}")
        return None

# =========================================================
# ── LAYER 1: MARKET STRUCTURE (Price Action)
# =========================================================
def analyze_market_structure(df):
    """
    Identifies:
    - Trend via 200 EMA
    - Higher Highs / Higher Lows (bullish structure)
    - Lower Lows / Lower Highs (bearish structure)
    - Key Support / Resistance levels
    - Consolidation zones (tight range detection)
    """
    close = df["close"]

    ema200 = close.ewm(span=200, adjust=False).mean()
    ema50  = close.ewm(span=50,  adjust=False).mean()
    ema20  = close.ewm(span=20,  adjust=False).mean()

    last_close = close.iloc[-1]
    above_200  = last_close > ema200.iloc[-1]
    above_50   = last_close > ema50.iloc[-1]
    above_20   = last_close > ema20.iloc[-1]

    # EMA alignment (bullish stack: price > 20 > 50 > 200)
    ema_bullish_stack = (ema20.iloc[-1] > ema50.iloc[-1] > ema200.iloc[-1])
    ema_bearish_stack = (ema20.iloc[-1] < ema50.iloc[-1] < ema200.iloc[-1])

    # Swing highs/lows (last 20 candles)
    recent = df.tail(30)
    swing_highs = recent["high"][(recent["high"].shift(1) < recent["high"]) & (recent["high"].shift(-1) < recent["high"])]
    swing_lows  = recent["low"][ (recent["low"].shift(1)  > recent["low"])  & (recent["low"].shift(-1)  > recent["low"])]

    hh_hl = False  # Higher Highs & Higher Lows
    ll_lh = False  # Lower Lows & Lower Highs

    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        hh_hl = swing_highs.iloc[-1] > swing_highs.iloc[-2] and swing_lows.iloc[-1] > swing_lows.iloc[-2]
        ll_lh = swing_highs.iloc[-1] < swing_highs.iloc[-2] and swing_lows.iloc[-1] < swing_lows.iloc[-2]

    # 52-week range position
    high_52w = close.tail(252).max()
    low_52w  = close.tail(252).min()
    range_52w = high_52w - low_52w
    position_in_range = ((last_close - low_52w) / range_52w * 100) if range_52w > 0 else 50

    # Consolidation: ATR relative to its own average (low ATR = tight range)
    atr = (df["high"] - df["low"]).rolling(14).mean()
    atr_avg = atr.rolling(50).mean()
    consolidating = atr.iloc[-1] < (atr_avg.iloc[-1] * 0.75)

    # Support / Resistance (simple: recent pivot zones)
    resistance = swing_highs.max() if len(swing_highs) > 0 else high_52w
    support    = swing_lows.min()  if len(swing_lows)  > 0 else low_52w

    # Structure score
    score = 0
    if above_200:       score += 2
    if above_50:        score += 1
    if above_20:        score += 1
    if ema_bullish_stack: score += 2
    if hh_hl:           score += 2
    score = min(score, 8)

    structure_bias = "BULLISH" if score >= 5 else "BEARISH" if score <= 2 else "NEUTRAL"

    return {
        "ema200": round(ema200.iloc[-1], 2),
        "ema50":  round(ema50.iloc[-1], 2),
        "ema20":  round(ema20.iloc[-1], 2),
        "above_200": above_200,
        "above_50":  above_50,
        "above_20":  above_20,
        "ema_bullish_stack": ema_bullish_stack,
        "ema_bearish_stack": ema_bearish_stack,
        "hh_hl": hh_hl,
        "ll_lh": ll_lh,
        "support":    round(support, 2),
        "resistance": round(resistance, 2),
        "high_52w":   round(high_52w, 2),
        "low_52w":    round(low_52w, 2),
        "position_in_52w_range": round(position_in_range, 1),
        "consolidating": consolidating,
        "score": score,
        "bias": structure_bias,
        "df": df.assign(ema200=ema200, ema50=ema50, ema20=ema20)
    }

# =========================================================
# ── LAYER 2: MOMENTUM & TREND STRENGTH
# =========================================================
def calculate_rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def calculate_macd(series, fast=12, slow=26, signal=9):
    ema_fast   = series.ewm(span=fast, adjust=False).mean()
    ema_slow   = series.ewm(span=slow, adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram  = macd_line - signal_line
    return macd_line, signal_line, histogram

def calculate_atr(df, period=14):
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"]  - df["close"].shift()).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def calculate_adx(df, period=14):
    high, low, close = df["high"], df["low"], df["close"]
    plus_dm  = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    plus_dm  = plus_dm.where(plus_dm > minus_dm, 0)
    minus_dm = minus_dm.where(minus_dm > plus_dm, 0)
    tr  = pd.concat([high-low, (high-close.shift()).abs(), (low-close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    plus_di  = 100 * plus_dm.rolling(period).mean() / atr
    minus_di = 100 * minus_dm.rolling(period).mean() / atr
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
    adx = dx.rolling(period).mean()
    return adx, plus_di, minus_di

def calculate_supertrend(df, period=10, multiplier=3):
    atr = calculate_atr(df, period)
    hl2 = (df["high"] + df["low"]) / 2
    upper = (hl2 + multiplier * atr).values.copy()
    lower = (hl2 - multiplier * atr).values.copy()
    close = df["close"].values
    trend = np.ones(len(df), dtype=bool)

    for i in range(1, len(df)):
        if close[i] > upper[i-1]:
            trend[i] = True
        elif close[i] < lower[i-1]:
            trend[i] = False
        else:
            trend[i] = trend[i-1]
            if trend[i] and lower[i] < lower[i-1]:
                lower[i] = lower[i-1]
            if not trend[i] and upper[i] > upper[i-1]:
                upper[i] = upper[i-1]

    return pd.Series(trend, index=df.index), pd.Series(upper, index=df.index), pd.Series(lower, index=df.index)

def analyze_momentum(df):
    """
    RSI, MACD, SuperTrend, ADX — with direction and slope awareness
    """
    close = df["close"]

    rsi  = calculate_rsi(close, 14)
    macd_line, macd_signal, macd_hist = calculate_macd(close)
    adx, plus_di, minus_di = calculate_adx(df)
    atr  = calculate_atr(df)
    supertrend, st_upper, st_lower = calculate_supertrend(df)

    last  = -1
    prev  = -2

    rsi_val   = rsi.iloc[last]
    rsi_prev  = rsi.iloc[prev]
    adx_val   = adx.iloc[last]
    adx_rising = adx.iloc[last] > adx.iloc[prev]

    macd_cross_up   = macd_hist.iloc[last] > 0 and macd_hist.iloc[prev] <= 0
    macd_cross_down = macd_hist.iloc[last] < 0 and macd_hist.iloc[prev] >= 0
    macd_positive   = macd_hist.iloc[last] > 0
    macd_negative   = macd_hist.iloc[last] < 0

    st_bullish      = bool(supertrend.iloc[last])
    st_flipped_bull = bool(supertrend.iloc[last]) and not bool(supertrend.iloc[prev])
    st_flipped_bear = not bool(supertrend.iloc[last]) and bool(supertrend.iloc[prev])

    # RSI zones
    rsi_zone = "OVERBOUGHT" if rsi_val > 70 else "OVERSOLD" if rsi_val < 30 else \
               "STRONG" if rsi_val > 55 else "WEAK" if rsi_val < 45 else "NEUTRAL"

    # Trending regime
    trending = adx_val > 25

    score = 0
    signals = []

    if st_bullish:
        score += 2; signals.append("ST_BULLISH")
    if st_flipped_bull:
        score += 2; signals.append("ST_FLIP_BULLISH")
    if macd_positive:
        score += 1; signals.append("MACD_POSITIVE")
    if macd_cross_up:
        score += 2; signals.append("MACD_BULLISH_CROSS")
    if rsi_val > 50 and rsi_prev <= 50:
        score += 2; signals.append("RSI_CROSS_50")
    if rsi_zone == "STRONG":
        score += 1; signals.append("RSI_STRONG")
    if trending and adx_rising:
        score += 1; signals.append("ADX_RISING")

    sell_score = 0
    sell_signals = []

    if not st_bullish:
        sell_score += 2; sell_signals.append("ST_BEARISH")
    if st_flipped_bear:
        sell_score += 2; sell_signals.append("ST_FLIP_BEARISH")
    if macd_negative:
        sell_score += 1; sell_signals.append("MACD_NEGATIVE")
    if macd_cross_down:
        sell_score += 2; sell_signals.append("MACD_BEARISH_CROSS")
    if rsi_val < 50 and rsi_prev >= 50:
        sell_score += 2; sell_signals.append("RSI_BREAKDOWN_50")
    if rsi_zone == "WEAK":
        sell_score += 1; sell_signals.append("RSI_WEAK")

    return {
        "rsi":       round(rsi_val, 2),
        "rsi_zone":  rsi_zone,
        "macd":      round(macd_line.iloc[last], 4),
        "macd_hist": round(macd_hist.iloc[last], 4),
        "macd_cross_up":   macd_cross_up,
        "macd_cross_down": macd_cross_down,
        "adx":       round(adx_val, 2),
        "adx_rising": adx_rising,
        "plus_di":   round(plus_di.iloc[last], 2),
        "minus_di":  round(minus_di.iloc[last], 2),
        "trending":  trending,
        "atr":       round(atr.iloc[last], 2),
        "st_bullish":      st_bullish,
        "st_flipped_bull": st_flipped_bull,
        "st_flipped_bear": st_flipped_bear,
        "st_support":  round(st_lower.iloc[last], 2),
        "st_resistance": round(st_upper.iloc[last], 2),
        "score":       score,
        "sell_score":  sell_score,
        "signals":     signals,
        "sell_signals": sell_signals
    }

# =========================================================
# ── LAYER 3: VOLUME ANALYSIS
# =========================================================
def calculate_obv(df):
    direction = np.sign(df["close"].diff().fillna(0))
    obv = (direction * df["volume"]).cumsum()
    return obv

def analyze_volume(df):
    """
    OBV trend, Volume surge detection, Volume-price confirmation
    """
    close  = df["close"]
    volume = df["volume"]

    obv     = calculate_obv(df)
    obv_ema = obv.ewm(span=20, adjust=False).mean()

    vol_ma20  = volume.rolling(20).mean()
    vol_ratio = volume.iloc[-1] / vol_ma20.iloc[-1]

    # OBV trend (is OBV making higher highs?)
    obv_bullish = obv.iloc[-1] > obv_ema.iloc[-1]
    obv_rising  = obv.iloc[-1] > obv.iloc[-5]  # OBV rising over 5 days

    # Volume surge (current vs 20-day average)
    vol_surge = vol_ratio > 1.5

    # Price-Volume confirmation
    price_up   = close.iloc[-1] > close.iloc[-2]
    price_down = close.iloc[-1] < close.iloc[-2]

    pv_bullish = price_up   and vol_surge   # Buying on high volume
    pv_bearish = price_down and vol_surge   # Selling on high volume

    # Climax volume (abnormal — can signal exhaustion)
    climax = vol_ratio > 3.0

    score = 0
    signals = []

    if obv_bullish: score += 1; signals.append("OBV_ABOVE_EMA")
    if obv_rising:  score += 1; signals.append("OBV_RISING")
    if pv_bullish:  score += 2; signals.append("VOL_PRICE_CONFIRM")
    if vol_surge and not climax: score += 1; signals.append("VOL_SURGE")
    if climax:      signals.append("VOL_CLIMAX_WARNING")

    return {
        "obv":         round(obv.iloc[-1], 0),
        "obv_bullish": obv_bullish,
        "obv_rising":  obv_rising,
        "vol_ratio":   round(vol_ratio, 2),
        "vol_surge":   vol_surge,
        "pv_bullish":  pv_bullish,
        "pv_bearish":  pv_bearish,
        "climax":      climax,
        "score":       score,
        "signals":     signals
    }

# =========================================================
# ── LAYER 4: MULTI-TIMEFRAME ANALYSIS
# =========================================================
def analyze_timeframes(df):
    """
    Weekly and Monthly bias using SuperTrend + EMA structure
    Daily is primary signal — weekly/monthly set the bias
    """
    results = {}

    for label, freq in [("weekly", "W"), ("monthly", "ME")]:
        tf = df.resample(freq).agg({
            "open": "first", "high": "max",
            "low": "min",    "close": "last",
            "volume": "sum"
        }).dropna()

        if len(tf) < 15:
            results[label] = {"bias": "INSUFFICIENT", "score": 0}
            continue

        st, _, _ = calculate_supertrend(tf)
        ema50_tf = tf["close"].ewm(span=50, adjust=False).mean()

        st_bull = bool(st.iloc[-1])
        above_50 = tf["close"].iloc[-1] > ema50_tf.iloc[-1]

        bias = "BULLISH" if (st_bull and above_50) else \
               "BEARISH" if (not st_bull and not above_50) else "MIXED"

        results[label] = {
            "bias": bias,
            "st_bullish": st_bull,
            "above_ema50": above_50,
            "score": 2 if bias == "BULLISH" else 0 if bias == "BEARISH" else 1
        }

    # Alignment
    w = results.get("weekly", {}).get("bias", "MIXED")
    m = results.get("monthly", {}).get("bias", "MIXED")

    all_bullish = w == "BULLISH" and m == "BULLISH"
    all_bearish = w == "BEARISH" and m == "BEARISH"

    results["alignment"] = "BULLISH" if all_bullish else "BEARISH" if all_bearish else "MIXED"
    results["score"] = results.get("weekly", {}).get("score", 0) + \
                       results.get("monthly", {}).get("score", 0)

    return results

# =========================================================
# ── LAYER 5: RELATIVE STRENGTH vs NIFTY 50
# =========================================================
def get_nifty_token():
    """Get Nifty 50 instrument token"""
    try:
        r = requests.get(INSTRUMENTS_URL, timeout=30)
        with gzip.open(io.BytesIO(r.content), "rt") as f:
            df = pd.read_csv(f)
        match = df[df["tradingsymbol"].str.upper() == "NIFTY 50"]
        if not match.empty:
            return match.iloc[0]["instrument_key"]
        # Fallback: use index token directly
        return "NSE_INDEX|Nifty 50"
    except:
        return "NSE_INDEX|Nifty 50"

def analyze_relative_strength(stock_df, nifty_token, lookback=50):
    """
    Compare stock performance vs Nifty 50 over lookback days
    RS > 1 means stock is outperforming the index
    """
    try:
        nifty_df = get_historical_data(nifty_token)
        if nifty_df is None or len(nifty_df) < lookback:
            return {"rs_ratio": None, "outperforming": False, "score": 0,
                    "status": "Nifty data unavailable"}

        # Align dates
        common = stock_df.index.intersection(nifty_df.index)
        if len(common) < lookback:
            return {"rs_ratio": None, "outperforming": False, "score": 0,
                    "status": "Insufficient common dates"}

        stock_ret = stock_df.loc[common, "close"].pct_change(lookback).iloc[-1]
        nifty_ret = nifty_df.loc[common, "close"].pct_change(lookback).iloc[-1]

        rs_ratio = (1 + stock_ret) / (1 + nifty_ret)
        outperforming = rs_ratio > 1.0

        # RS trend (is stock increasingly outperforming?)
        rs_series = (stock_df.loc[common, "close"] / stock_df.loc[common, "close"].iloc[0]) / \
                    (nifty_df.loc[common, "close"] / nifty_df.loc[common, "close"].iloc[0])
        rs_ema = rs_series.ewm(span=20, adjust=False).mean()
        rs_trending_up = rs_ema.iloc[-1] > rs_ema.iloc[-5]

        score = 0
        if outperforming:     score += 2
        if rs_trending_up:    score += 1

        return {
            "stock_return_pct":  round(stock_ret * 100, 2),
            "nifty_return_pct":  round(nifty_ret * 100, 2),
            "rs_ratio":          round(rs_ratio, 3),
            "outperforming":     outperforming,
            "rs_trending_up":    rs_trending_up,
            "score":             score,
            "status":            "OUTPERFORMING" if outperforming else "UNDERPERFORMING"
        }

    except Exception as e:
        return {"rs_ratio": None, "outperforming": False, "score": 0, "status": f"Error: {e}"}

# =========================================================
# ── LAYER 6: BREAKOUT DETECTION
# =========================================================
def analyze_breakout(df):
    """
    Detects:
    - Consolidation followed by breakout
    - Volume-confirmed breakout
    - False breakout risk
    """
    close  = df["close"]
    volume = df["volume"]
    high   = df["high"]

    # Donchian Channel (20-day)
    dc_high = high.rolling(20).max()
    dc_low  = df["low"].rolling(20).min()

    # Current vs previous range
    prev_dc_high = dc_high.iloc[-2]
    curr_close   = close.iloc[-1]
    curr_high    = high.iloc[-1]

    breakout = curr_high > prev_dc_high and curr_close > prev_dc_high

    # Bollinger Bands
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    bb_upper = sma20 + 2 * std20
    bb_lower = sma20 - 2 * std20
    bb_width  = (bb_upper - bb_lower) / sma20

    # Squeeze: BB width at lowest in 50 days (tight range before explosion)
    bb_squeeze = bb_width.iloc[-1] < bb_width.rolling(50).min().iloc[-1] * 1.1

    # Volume on breakout day
    vol_ma = volume.rolling(20).mean()
    breakout_vol_confirmed = breakout and (volume.iloc[-1] > vol_ma.iloc[-1] * 1.5)

    # Near resistance (within 2%)
    near_resistance = curr_close >= prev_dc_high * 0.98

    score = 0
    signals = []

    if breakout:                   score += 3; signals.append("DONCHIAN_BREAKOUT")
    if breakout_vol_confirmed:     score += 2; signals.append("BREAKOUT_VOL_CONFIRMED")
    if bb_squeeze:                 score += 1; signals.append("BB_SQUEEZE")
    if near_resistance:            score += 1; signals.append("NEAR_RESISTANCE")

    return {
        "donchian_high":    round(prev_dc_high, 2),
        "bb_upper":         round(bb_upper.iloc[-1], 2),
        "bb_lower":         round(bb_lower.iloc[-1], 2),
        "bb_squeeze":       bb_squeeze,
        "breakout":         breakout,
        "breakout_vol_conf": breakout_vol_confirmed,
        "near_resistance":  near_resistance,
        "score":            score,
        "signals":          signals
    }

# =========================================================
# ── LAYER 7: RISK MANAGEMENT
# =========================================================
def calculate_risk(current_price, structure, momentum, capital=CAPITAL, risk_pct=RISK_PCT):
    """
    ATR-based stop loss, 2:1 minimum R:R target, position sizing
    """
    atr = momentum["atr"]

    # Stop loss: below SuperTrend support or 1.5x ATR below entry
    st_support = momentum["st_support"]
    atr_stop   = current_price - (1.5 * atr)
    stop_loss  = max(st_support, atr_stop)  # Tighter of the two

    # Ensure stop isn't above current price
    if stop_loss >= current_price:
        stop_loss = current_price - (2 * atr)

    risk_per_share = current_price - stop_loss
    if risk_per_share <= 0:
        risk_per_share = atr

    # Target: minimum 2:1 R:R, ideal 3:1
    target_2r = current_price + (2 * risk_per_share)
    target_3r = current_price + (3 * risk_per_share)

    # Also check resistance as target ceiling
    resistance = structure.get("resistance", target_3r)
    if resistance > current_price:
        target = min(target_3r, resistance)
    else:
        target = target_2r

    # Position sizing
    risk_amount = capital * (risk_pct / 100)
    qty = int(risk_amount / risk_per_share) if risk_per_share > 0 else 0

    rr_ratio = (target - current_price) / risk_per_share if risk_per_share > 0 else 0

    return {
        "entry":          round(current_price, 2),
        "stop_loss":      round(stop_loss, 2),
        "target_2r":      round(target_2r, 2),
        "target_3r":      round(target_3r, 2),
        "target":         round(target, 2),
        "risk_per_share": round(risk_per_share, 2),
        "risk_amount":    round(risk_amount, 2),
        "qty":            qty,
        "rr_ratio":       round(rr_ratio, 2),
        "capital_used":   round(qty * current_price, 2)
    }

def check_trailing_stop(position, current_price, atr):
    """
    Check if trailing stop should be updated
    Trail at 1.5x ATR below current price once in profit
    """
    if not position:
        return None
    entry = position["entry_price"]
    current_stop = position["stop_loss"]

    if current_price > entry:  # In profit
        new_stop = current_price - (1.5 * atr)
        if new_stop > current_stop:
            return round(new_stop, 2)  # Raise the stop
    return None

# =========================================================
# ── FINAL SIGNAL ENGINE
# =========================================================
def generate_final_signal(structure, momentum, volume, timeframes, rs, breakout, position):
    """
    Combines all layers into a final actionable signal with confidence grade
    """
    in_position = position is not None

    # Score aggregation
    total_buy_score = (
        structure["score"] +          # Max 8
        momentum["score"] +            # Max ~9
        volume["score"] +              # Max 5
        timeframes["score"] +          # Max 4
        rs.get("score", 0) +           # Max 3
        breakout["score"]              # Max 6
    )

    total_sell_score = momentum["sell_score"]  # Sell pressure from momentum

    # Max possible ~ 35, normalize to percentage
    confidence_pct = min(round((total_buy_score / 35) * 100, 1), 100)

    # ── Signal Logic ──
    signal = "HOLD"
    reason_parts = []

    if not in_position:
        # ENTRY CONDITIONS
        # Minimum requirements: structure bullish + momentum bullish + timeframe aligned
        structure_ok  = structure["bias"] == "BULLISH"
        momentum_ok   = momentum["score"] >= 4 and momentum["st_bullish"]
        timeframe_ok  = timeframes["alignment"] in ["BULLISH", "MIXED"]
        volume_ok     = volume["score"] >= 2
        rs_ok         = rs.get("outperforming", False)
        breakout_ok   = breakout["score"] >= 2

        # Grade the signal
        conditions_met = sum([structure_ok, momentum_ok, timeframe_ok, volume_ok, rs_ok, breakout_ok])

        if conditions_met >= 5:
            signal = "STRONG BUY"
        elif conditions_met >= 4 and structure_ok and momentum_ok:
            signal = "BUY"
        elif conditions_met >= 3 and structure_ok:
            signal = "WATCH"
        else:
            signal = "HOLD"

        if structure_ok:  reason_parts.append("Structure Bullish")
        if momentum_ok:   reason_parts.append("Momentum Confirmed")
        if timeframe_ok:  reason_parts.append("TF Aligned")
        if volume_ok:     reason_parts.append("Volume Supports")
        if rs_ok:         reason_parts.append("Outperforming Nifty")
        if breakout_ok:   reason_parts.append("Breakout Signal")

    else:
        # EXIT CONDITIONS
        st_flipped = momentum["st_flipped_bear"]
        macd_down  = momentum["macd_cross_down"]
        rsi_weak   = momentum["rsi_zone"] == "WEAK"
        structure_broken = structure["bias"] == "BEARISH"

        exit_conditions = sum([st_flipped, macd_down, rsi_weak, structure_broken])

        if exit_conditions >= 3 or st_flipped:
            signal = "SELL"
            reason_parts.append("Exit: Multiple bearish signals")
        elif exit_conditions >= 2:
            signal = "PARTIAL SELL"
            reason_parts.append("Exit: Weakening momentum")
        elif total_sell_score >= 5:
            signal = "TIGHTEN STOP"
            reason_parts.append("Exit: Sell pressure building")
        else:
            signal = "HOLD"
            reason_parts.append("Position still valid")

    return {
        "signal":         signal,
        "total_score":    total_buy_score,
        "sell_score":     total_sell_score,
        "confidence_pct": confidence_pct,
        "reason":         " | ".join(reason_parts) if reason_parts else "Insufficient signals",
        "in_position":    in_position
    }

# =========================================================
# DISPLAY ENGINE
# =========================================================
def print_section(title):
    print(f"\n{'='*80}")
    print(f"  {title}")
    print('='*80)

def icon(condition, true_icon="✅", false_icon="❌"):
    return true_icon if condition else false_icon

def analyze_stock(symbol):
    init_db()

    print_section(f"📈 SUPER TREND PRO — COMPLETE ANALYSIS : {symbol.upper()}")

    # ── Data Fetch ──
    token = get_stock_token(symbol)
    if not token:
        print("❌ Symbol not found"); return

    df = get_historical_data(token)
    if df is None:
        print("❌ Historical data unavailable"); return

    market_open = is_market_open()
    live_price  = get_live_price(token) if market_open else None
    current_price = live_price if live_price else df["close"].iloc[-1]
    price_source  = "LIVE 🟢" if live_price else "EOD 🔴"

    prev_close  = df["close"].iloc[-2]
    change      = current_price - prev_close
    change_pct  = (change / prev_close) * 100

    # ── Check Existing Position ──
    position = get_position(symbol)

    # ── Run All Layers ──
    print("\n⏳ Running analysis layers...")
    structure   = analyze_market_structure(df)
    momentum    = analyze_momentum(df)
    volume      = analyze_volume(df)
    timeframes  = analyze_timeframes(df)
    nifty_token = get_nifty_token()
    rs          = analyze_relative_strength(df, nifty_token)
    breakout    = analyze_breakout(df)

    # ── Final Signal ──
    final = generate_final_signal(structure, momentum, volume, timeframes, rs, breakout, position)

    # ── Risk Parameters ──
    risk = calculate_risk(current_price, structure, momentum)

    # ── Trailing Stop Check ──
    trailing_update = None
    if position:
        trailing_update = check_trailing_stop(position, current_price, momentum["atr"])

    # =========================================================
    # OUTPUT
    # =========================================================

    # PRICE
    print_section("💰 PRICE DATA")
    print(f"  Symbol       : {symbol.upper()}")
    print(f"  Price        : ₹{current_price:.2f}  [{price_source}]")
    print(f"  Change       : {change:+.2f}  ({change_pct:+.2f}%)")
    print(f"  52W Range    : ₹{structure['low_52w']} — ₹{structure['high_52w']}")
    print(f"  Range Pos    : {structure['position_in_52w_range']}%  (0=52W Low, 100=52W High)")

    # POSITION STATUS
    if position:
        pos_pnl = (current_price - position["entry_price"]) * position["qty"]
        pos_pnl_pct = ((current_price - position["entry_price"]) / position["entry_price"]) * 100
        print_section("📂 OPEN POSITION")
        print(f"  Entry        : ₹{position['entry_price']}  on {position['entry_date']}")
        print(f"  Qty          : {position['qty']} shares")
        print(f"  Stop Loss    : ₹{position['stop_loss']}")
        print(f"  Target       : ₹{position['target']}")
        print(f"  P&L          : ₹{pos_pnl:+.2f}  ({pos_pnl_pct:+.2f}%)")
        if trailing_update:
            print(f"  ⚠️  TRAIL STOP : Raise stop to ₹{trailing_update}")

    # LAYER 1: MARKET STRUCTURE
    print_section("🏗️  LAYER 1 — MARKET STRUCTURE")
    print(f"  EMA Stack    : 20({structure['ema20']}) / 50({structure['ema50']}) / 200({structure['ema200']})")
    print(f"  Above 200    : {icon(structure['above_200'])}   Above 50: {icon(structure['above_50'])}   Above 20: {icon(structure['above_20'])}")
    print(f"  EMA Aligned  : {icon(structure['ema_bullish_stack'])} {'Bullish Stack' if structure['ema_bullish_stack'] else 'Not Stacked'}")
    print(f"  HH/HL Pattern: {icon(structure['hh_hl'])} {'Yes — Uptrend Structure' if structure['hh_hl'] else 'No'}")
    print(f"  LH/LL Pattern: {icon(structure['ll_lh'], '🔴', '✅')} {'Yes — Downtrend Structure' if structure['ll_lh'] else 'No'}")
    print(f"  Support      : ₹{structure['support']}    Resistance: ₹{structure['resistance']}")
    print(f"  Consolidating: {icon(structure['consolidating'], '⚠️ ', '✅')} {'Yes (Tight Range)' if structure['consolidating'] else 'No'}")
    print(f"  Bias Score   : {structure['score']}/8  → {structure['bias']}")

    # LAYER 2: MOMENTUM
    print_section("⚡ LAYER 2 — MOMENTUM & TREND STRENGTH")
    print(f"  RSI (14)     : {momentum['rsi']}  [{momentum['rsi_zone']}]")
    print(f"  MACD Hist    : {momentum['macd_hist']}  {'📈 Positive' if momentum['macd_hist'] > 0 else '📉 Negative'}")
    print(f"  MACD Cross   : {'🟢 BULLISH CROSS' if momentum['macd_cross_up'] else '🔴 BEARISH CROSS' if momentum['macd_cross_down'] else '—'}")
    print(f"  SuperTrend   : {'🟢 BULLISH' if momentum['st_bullish'] else '🔴 BEARISH'}")
    if momentum['st_flipped_bull']: print(f"  ⭐ SuperTrend JUST FLIPPED BULLISH")
    if momentum['st_flipped_bear']: print(f"  ⚠️  SuperTrend JUST FLIPPED BEARISH")
    print(f"  ST Support   : ₹{momentum['st_support']}")
    print(f"  ADX          : {momentum['adx']}  ({'Trending ↑' if momentum['adx_rising'] else 'Weakening ↓'})  +DI:{momentum['plus_di']}  -DI:{momentum['minus_di']}")
    print(f"  ATR (14)     : ₹{momentum['atr']}")
    print(f"  Buy Signals  : {', '.join(momentum['signals']) if momentum['signals'] else 'None'}")
    print(f"  Sell Signals : {', '.join(momentum['sell_signals']) if momentum['sell_signals'] else 'None'}")
    print(f"  Buy Score    : {momentum['score']}   Sell Score: {momentum['sell_score']}")

    # LAYER 3: VOLUME
    print_section("📊 LAYER 3 — VOLUME ANALYSIS")
    print(f"  Vol Ratio    : {volume['vol_ratio']}x avg  {'⚡ SURGE' if volume['vol_surge'] else ''}")
    print(f"  OBV Trend    : {icon(volume['obv_bullish'])} {'Above EMA — Accumulation' if volume['obv_bullish'] else 'Below EMA — Distribution'}")
    print(f"  OBV Rising   : {icon(volume['obv_rising'])}")
    print(f"  Price-Vol    : {'🟢 Buying on volume' if volume['pv_bullish'] else '🔴 Selling on volume' if volume['pv_bearish'] else '—'}")
    if volume['climax']:
        print(f"  ⚠️  CLIMAX VOLUME — Possible exhaustion")
    print(f"  Signals      : {', '.join(volume['signals']) if volume['signals'] else 'None'}")
    print(f"  Volume Score : {volume['score']}/5")

    # LAYER 4: MULTI-TIMEFRAME
    print_section("🗓️  LAYER 4 — MULTI-TIMEFRAME ALIGNMENT")
    weekly  = timeframes.get("weekly",  {})
    monthly = timeframes.get("monthly", {})
    print(f"  Weekly Bias  : {icon(weekly.get('bias')=='BULLISH')} {weekly.get('bias','N/A')}  (ST: {'Bullish' if weekly.get('st_bullish') else 'Bearish'}, EMA50: {'Above' if weekly.get('above_ema50') else 'Below'})")
    print(f"  Monthly Bias : {icon(monthly.get('bias')=='BULLISH')} {monthly.get('bias','N/A')}  (ST: {'Bullish' if monthly.get('st_bullish') else 'Bearish'}, EMA50: {'Above' if monthly.get('above_ema50') else 'Below'})")
    print(f"  Alignment    : {timeframes['alignment']}   Score: {timeframes['score']}/4")

    # LAYER 5: RELATIVE STRENGTH
    print_section("📡 LAYER 5 — RELATIVE STRENGTH vs NIFTY 50")
    if rs.get("rs_ratio"):
        print(f"  50D Return   : Stock {rs['stock_return_pct']:+.2f}%  vs  Nifty {rs['nifty_return_pct']:+.2f}%")
        print(f"  RS Ratio     : {rs['rs_ratio']}  ({'> 1.0 Outperforming 🟢' if rs['outperforming'] else '< 1.0 Underperforming 🔴'})")
        print(f"  RS Trending  : {icon(rs.get('rs_trending_up'))} {'Rising' if rs.get('rs_trending_up') else 'Falling'}")
        print(f"  Status       : {rs['status']}")
    else:
        print(f"  Status       : {rs.get('status', 'N/A')}")
    print(f"  RS Score     : {rs.get('score', 0)}/3")

    # LAYER 6: BREAKOUT
    print_section("🚀 LAYER 6 — BREAKOUT DETECTION")
    print(f"  Donchian High: ₹{breakout['donchian_high']}   BB Upper: ₹{breakout['bb_upper']}")
    print(f"  Breakout     : {icon(breakout['breakout'])} {'YES' if breakout['breakout'] else 'No'}")
    print(f"  Vol Confirmed: {icon(breakout['breakout_vol_conf'])} {'YES' if breakout['breakout_vol_conf'] else 'No'}")
    print(f"  BB Squeeze   : {icon(breakout['bb_squeeze'], '⚠️ ', '—')} {'YES — Watch for expansion' if breakout['bb_squeeze'] else 'No'}")
    print(f"  Near Resist. : {icon(breakout['near_resistance'], '⚠️ ', '✅')} {'Yes' if breakout['near_resistance'] else 'No'}")
    print(f"  Signals      : {', '.join(breakout['signals']) if breakout['signals'] else 'None'}")
    print(f"  Breakout Score: {breakout['score']}/6")

    # RISK MANAGEMENT
    print_section("🛡️  RISK MANAGEMENT")
    print(f"  Entry Price  : ₹{risk['entry']}")
    print(f"  Stop Loss    : ₹{risk['stop_loss']}  (Risk: ₹{risk['risk_per_share']}/share)")
    print(f"  Target (2R)  : ₹{risk['target_2r']}")
    print(f"  Target (3R)  : ₹{risk['target_3r']}")
    print(f"  R:R Ratio    : {risk['rr_ratio']}:1  {'✅ Acceptable' if risk['rr_ratio'] >= 2 else '❌ Below 2:1 — Skip'}")
    print(f"  Qty (1% Risk): {risk['qty']} shares  (₹{risk['capital_used']} deployed)")
    print(f"  Risk Amount  : ₹{risk['risk_amount']}  (1% of ₹{CAPITAL:,})")

    # FINAL VERDICT
    signal_icons = {
        "STRONG BUY": "🟢🟢",
        "BUY":        "🟢",
        "WATCH":      "🟡",
        "HOLD":       "⚪",
        "TIGHTEN STOP": "🟠",
        "PARTIAL SELL": "🔶",
        "SELL":       "🔴"
    }
    sig_icon = signal_icons.get(final["signal"], "⚪")

    print_section("🏆 FINAL DECISION")
    print(f"  SIGNAL       : {sig_icon} {final['signal']}")
    print(f"  Confidence   : {final['confidence_pct']}%  (Score: {final['total_score']}/35)")
    print(f"  Reason       : {final['reason']}")
    print(f"  In Position  : {'Yes' if final['in_position'] else 'No'}")

    # Score summary table
    print(f"\n  Layer Scores:")
    print(f"  {'Structure':<20} {structure['score']}/8    {structure['bias']}")
    print(f"  {'Momentum':<20} {momentum['score']}/9    Sell: {momentum['sell_score']}")
    print(f"  {'Volume':<20} {volume['score']}/5")
    print(f"  {'Multi-Timeframe':<20} {timeframes['score']}/4    {timeframes['alignment']}")
    print(f"  {'Relative Strength':<20} {rs.get('score',0)}/3    {rs.get('status','N/A')}")
    print(f"  {'Breakout':<20} {breakout['score']}/6")
    print(f"  {'TOTAL':<20} {final['total_score']}/35")

    # ACTION GUIDE
    print(f"\n  Next Steps:")
    if final["signal"] in ["STRONG BUY", "BUY"]:
        print(f"  1. Enter at ₹{risk['entry']} or next day open")
        print(f"  2. Place stop loss at ₹{risk['stop_loss']}")
        print(f"  3. First target ₹{risk['target_2r']}  |  Final target ₹{risk['target_3r']}")
        print(f"  4. Buy {risk['qty']} shares — risks ₹{risk['risk_amount']} (1% capital)")
        print(f"  5. Trail stop as price moves up (ATR-based)")
        print(f"  Run: python analyzer_pro.py {symbol} --save-position")
    elif final["signal"] == "WATCH":
        print(f"  → Add to watchlist. Wait for:")
        print(f"     - Volume expansion above {volume['vol_ratio']:.1f}x")
        print(f"     - Breakout above ₹{breakout['donchian_high']}")
    elif final["signal"] == "SELL":
        print(f"  → Exit position immediately")
        print(f"     Run: python analyzer_pro.py {symbol} --close-position")
    elif final["signal"] == "TIGHTEN STOP":
        print(f"  → Raise stop loss to ₹{risk['stop_loss']}")
    elif trailing_update:
        print(f"  → Trail stop to ₹{trailing_update}")
    else:
        print(f"  → No action needed. Monitor daily.")

    print("=" * 80)
    print()

    return final

# =========================================================
# CLI ENTRY
# =========================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Super Trend Pro — Complete Stock Analyzer")
    parser.add_argument("symbol",           nargs="?", help="Stock symbol (e.g., RELIANCE)")
    parser.add_argument("--capital",        type=float, default=100000, help="Trading capital")
    parser.add_argument("--risk",           type=float, default=1.0, help="Risk % per trade")
    parser.add_argument("--save-position",  action="store_true", help="Save entry to DB")
    parser.add_argument("--close-position", action="store_true", help="Close open position in DB")
    parser.add_argument("--show-trades",    action="store_true", help="Show trade history")

    args = parser.parse_args()

    CAPITAL  = args.capital
    RISK_PCT = args.risk

    init_db()

    if args.show_trades:
        conn = sqlite3.connect(DB_PATH)
        trades = pd.read_sql("SELECT * FROM trade_log ORDER BY date DESC LIMIT 20", conn)
        conn.close()
        if trades.empty:
            print("No trades recorded yet.")
        else:
            total_pnl = trades["pnl"].sum()
            print(trades.to_string(index=False))
            print(f"\nTotal P&L: ₹{total_pnl:+.2f}")
        sys.exit(0)

    symbol = args.symbol or input("Enter stock symbol: ").strip()

    try:
        result = analyze_stock(symbol.upper())

        if result and args.save_position and result["signal"] in ["BUY", "STRONG BUY"]:
            token = get_stock_token(symbol.upper())
            df    = get_historical_data(token)
            mom   = analyze_momentum(df)
            struct = analyze_market_structure(df)
            cp    = df["close"].iloc[-1]
            risk  = calculate_risk(cp, struct, mom)
            save_position(
                symbol.upper(), token,
                risk["entry"], risk["stop_loss"], risk["target"],
                risk["qty"], "COMBINED_6L"
            )
            print(f"✅ Position saved: {risk['qty']} shares @ ₹{risk['entry']}")

        if result and args.close_position:
            token = get_stock_token(symbol.upper())
            cp    = get_live_price(token) or get_historical_data(token)["close"].iloc[-1]
            pnl   = close_position(symbol.upper(), cp, "Manual close via CLI")
            if pnl is not None:
                print(f"✅ Position closed. P&L: ₹{pnl:+.2f}")

    except KeyboardInterrupt:
        print("\n❌ Interrupted")