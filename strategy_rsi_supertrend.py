#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
strategy_rsi_supertrend.py  —  Professional-Grade Signal Engine
================================================================
Signal logic layers (in order of application):

  1. Regime Detection      — ADX: are we trending or ranging?
  2. Multi-Timeframe       — Weekly trend must agree with daily
  3. Market Structure      — HH/HL (uptrend) or LH/LL (downtrend) + Break of Structure
  4. SuperTrend            — Trend direction confirmation
  5. EMA Stack             — 20 / 50 / 200 EMA alignment
  6. RSI                   — Momentum filter (context-aware thresholds)
  7. MACD                  — Momentum crossover confirmation
  8. Volume                — Confirm signals with volume participation
  9. Relative Strength     — Stock vs Nifty 50 (passed in optionally)
 10. Scoring & Thresholds  — Weighted score → BUY / SELL / HOLD

Same function signature as before — portfolio_analyzer.py needs zero changes.
"""

import pandas as pd
import numpy as np

# ─────────────────────────────────────────────
# 1. RSI
# ─────────────────────────────────────────────
def calculate_rsi(df, period=14):
    delta = df['close'].diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


# ─────────────────────────────────────────────
# 2. ATR  (True Range — correct formula)
# ─────────────────────────────────────────────
def calculate_atr(df, period=14):
    prev_close = df['close'].shift(1)
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - prev_close).abs(),
        (df['low']  - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


# ─────────────────────────────────────────────
# 3. SuperTrend
# ─────────────────────────────────────────────
def calculate_supertrend(df, period=10, multiplier=3):
    atr   = calculate_atr(df, period)
    hl2   = (df['high'] + df['low']) / 2
    upper = (hl2 + multiplier * atr).copy()
    lower = (hl2 - multiplier * atr).copy()
    trend = [True]

    for i in range(1, len(df)):
        if df['close'].iloc[i] > upper.iloc[i - 1]:
            trend.append(True)
        elif df['close'].iloc[i] < lower.iloc[i - 1]:
            trend.append(False)
        else:
            trend.append(trend[i - 1])
            if trend[i] and lower.iloc[i] < lower.iloc[i - 1]:
                lower.iloc[i] = lower.iloc[i - 1]
            if not trend[i] and upper.iloc[i] > upper.iloc[i - 1]:
                upper.iloc[i] = upper.iloc[i - 1]

    df['SuperTrend'] = trend
    df['ATR']        = atr
    return df


# ─────────────────────────────────────────────
# 4. EMA Stack  (20 / 50 / 200)
# ─────────────────────────────────────────────
def calculate_emas(df):
    df['EMA20']  = df['close'].ewm(span=20,  adjust=False).mean()
    df['EMA50']  = df['close'].ewm(span=50,  adjust=False).mean()
    df['EMA200'] = df['close'].ewm(span=200, adjust=False).mean()
    return df


# ─────────────────────────────────────────────
# 5. MACD  (12/26/9)
# ─────────────────────────────────────────────
def calculate_macd(df):
    ema12          = df['close'].ewm(span=12, adjust=False).mean()
    ema26          = df['close'].ewm(span=26, adjust=False).mean()
    df['MACD']     = ema12 - ema26
    df['MACD_sig'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_hist'] = df['MACD'] - df['MACD_sig']
    return df


# ─────────────────────────────────────────────
# 6. ADX  (Average Directional Index)
#    Used for regime detection: trending vs ranging
# ─────────────────────────────────────────────
def calculate_adx(df, period=14):
    high  = df['high']
    low   = df['low']
    close = df['close']

    up_move   = high.diff()
    down_move = -low.diff()

    plus_dm  = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr      = calculate_atr(df, period)
    plus_di  = 100 * pd.Series(plus_dm,  index=df.index).rolling(period).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(period).mean() / atr

    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    df['ADX']      = dx.rolling(period).mean()
    df['Plus_DI']  = plus_di
    df['Minus_DI'] = minus_di
    return df


# ─────────────────────────────────────────────
# 7. Market Structure
#    Identifies swing highs/lows and HH/HL/LH/LL
# ─────────────────────────────────────────────
def calculate_market_structure(df, swing_window=5):
    """
    Detects:
      - swing highs / swing lows (local pivots)
      - HH (Higher High), HL (Higher Low)  → bullish structure
      - LH (Lower High),  LL (Lower Low)   → bearish structure
      - Break of Structure (BOS)
    Returns a dict with the last known structural bias.
    """
    highs = df['high'].values
    lows  = df['low'].values
    n     = len(highs)
    w     = swing_window

    swing_highs = []
    swing_lows  = []

    for i in range(w, n - w):
        if highs[i] == max(highs[i - w: i + w + 1]):
            swing_highs.append((i, highs[i]))
        if lows[i] == min(lows[i - w: i + w + 1]):
            swing_lows.append((i, lows[i]))

    # Need at least 2 swing points to determine structure
    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return {'bias': 'NEUTRAL', 'bos': False, 'last_swing_high': None, 'last_swing_low': None}

    # Last two swing highs and lows
    sh1_val = swing_highs[-2][1]
    sh2_val = swing_highs[-1][1]
    sl1_val = swing_lows[-2][1]
    sl2_val = swing_lows[-1][1]

    hh = sh2_val > sh1_val   # Higher High
    hl = sl2_val > sl1_val   # Higher Low
    lh = sh2_val < sh1_val   # Lower High
    ll = sl2_val < sl1_val   # Lower Low

    if hh and hl:
        bias = 'BULLISH'
    elif lh and ll:
        bias = 'BEARISH'
    elif hh and ll:
        bias = 'NEUTRAL'   # Mixed — expanding range
    elif lh and hl:
        bias = 'NEUTRAL'   # Mixed — contracting range
    else:
        bias = 'NEUTRAL'

    # Break of Structure: current close breaks last swing high (bullish BOS)
    # or breaks last swing low (bearish BOS)
    current_close = df['close'].iloc[-1]
    bos_bullish   = current_close > sh2_val
    bos_bearish   = current_close < sl2_val
    bos           = bos_bullish or bos_bearish
    bos_direction = 'UP' if bos_bullish else ('DOWN' if bos_bearish else None)

    return {
        'bias':            bias,
        'bos':             bos,
        'bos_direction':   bos_direction,
        'last_swing_high': sh2_val,
        'last_swing_low':  sl2_val
    }


# ─────────────────────────────────────────────
# 8. Weekly Trend  (resample daily → weekly)
# ─────────────────────────────────────────────
def get_weekly_trend(df):
    """
    Resample daily OHLCV to weekly and check:
      - Price above/below weekly EMA20
      - Weekly SuperTrend direction
    Returns: 'BULLISH', 'BEARISH', or 'NEUTRAL'
    """
    try:
        weekly = df.resample('W').agg({
            'open':   'first',
            'high':   'max',
            'low':    'min',
            'close':  'last',
            'volume': 'sum'
        }).dropna()

        if len(weekly) < 25:
            return 'NEUTRAL'

        weekly['EMA20'] = weekly['close'].ewm(span=20, adjust=False).mean()
        weekly = calculate_supertrend(weekly.copy(), period=7, multiplier=3)

        last_weekly = weekly.iloc[-1]

        bullish_count = 0
        bearish_count = 0

        if last_weekly['close'] > last_weekly['EMA20']:
            bullish_count += 1
        else:
            bearish_count += 1

        if last_weekly['SuperTrend']:
            bullish_count += 1
        else:
            bearish_count += 1

        if bullish_count > bearish_count:
            return 'BULLISH'
        elif bearish_count > bullish_count:
            return 'BEARISH'
        else:
            return 'NEUTRAL'

    except Exception:
        return 'NEUTRAL'


# ─────────────────────────────────────────────
# 9. Volume Analysis
# ─────────────────────────────────────────────
def analyse_volume(df, period=20):
    """
    Returns:
      - volume_ratio: current volume / average volume
      - volume_trend: 'HIGH', 'NORMAL', or 'LOW'
      - volume_confirms_up:   price up + high volume
      - volume_confirms_down: price down + high volume
    """
    avg_vol      = df['volume'].rolling(period).mean()
    last_vol     = df['volume'].iloc[-1]
    last_avg     = avg_vol.iloc[-1]
    volume_ratio = last_vol / last_avg if last_avg > 0 else 1.0

    price_up   = df['close'].iloc[-1] > df['close'].iloc[-2]
    price_down = df['close'].iloc[-1] < df['close'].iloc[-2]

    return {
        'volume_ratio':         volume_ratio,
        'volume_trend':         'HIGH' if volume_ratio > 1.5 else ('LOW' if volume_ratio < 0.7 else 'NORMAL'),
        'volume_confirms_up':   price_up   and volume_ratio > 1.3,
        'volume_confirms_down': price_down and volume_ratio > 1.3
    }


# ─────────────────────────────────────────────
# 10. Relative Strength vs Nifty
# ─────────────────────────────────────────────
def calculate_relative_strength(df, nifty_df=None, period=20):
    """
    Compares stock's 20-day return vs Nifty's 20-day return.
    If nifty_df not provided, returns NEUTRAL.
    """
    if nifty_df is None or len(nifty_df) < period:
        return {'rs_value': 0, 'rs_bias': 'NEUTRAL'}

    try:
        stock_return = (df['close'].iloc[-1] / df['close'].iloc[-period] - 1) * 100
        nifty_return = (nifty_df['close'].iloc[-1] / nifty_df['close'].iloc[-period] - 1) * 100
        rs_value     = stock_return - nifty_return

        if rs_value > 2:
            rs_bias = 'STRONG'       # Outperforming market
        elif rs_value > 0:
            rs_bias = 'MILD'         # Slightly outperforming
        elif rs_value > -2:
            rs_bias = 'NEUTRAL'
        else:
            rs_bias = 'WEAK'         # Underperforming market

        return {'rs_value': round(rs_value, 2), 'rs_bias': rs_bias}

    except Exception:
        return {'rs_value': 0, 'rs_bias': 'NEUTRAL'}


# ─────────────────────────────────────────────
# 11. Add All Indicators
# ─────────────────────────────────────────────
def add_indicators(df):
    df = df.copy()
    df['RSI']  = calculate_rsi(df, 14)
    df         = calculate_supertrend(df, period=10, multiplier=3)
    df         = calculate_emas(df)
    df         = calculate_macd(df)
    df         = calculate_adx(df)
    return df


# ─────────────────────────────────────────────
# 12. BUY SCORING  (max possible: 17)
# ─────────────────────────────────────────────
def get_buy_score(last, prev, structure, weekly_trend, vol, rs):
    score   = 0
    signals = []

    # ── Weekly MTF alignment (gate — high weight) ──────────────────
    if weekly_trend == 'BULLISH':
        score += 3
        signals.append("WEEKLY_TREND_BULLISH")
    elif weekly_trend == 'NEUTRAL':
        score += 1
        signals.append("WEEKLY_TREND_NEUTRAL")
    # BEARISH weekly = 0 points (major drag)

    # ── Market Structure ────────────────────────────────────────────
    if structure['bias'] == 'BULLISH':
        score += 3
        signals.append("MARKET_STRUCTURE_BULLISH")
    elif structure['bias'] == 'NEUTRAL':
        score += 1

    if structure['bos'] and structure.get('bos_direction') == 'UP':
        score += 2
        signals.append("BREAK_OF_STRUCTURE_UP")

    # ── SuperTrend ──────────────────────────────────────────────────
    if last.SuperTrend:
        score += 2
        signals.append("SUPERTREND_BULLISH")

    # ── EMA Stack alignment ─────────────────────────────────────────
    ema_bullish = last.close > last.EMA20 > last.EMA50 > last.EMA200
    if ema_bullish:
        score += 2
        signals.append("EMA_STACK_BULLISH")
    elif last.close > last.EMA50:
        score += 1
        signals.append("PRICE_ABOVE_EMA50")

    # ── RSI (context-aware) ─────────────────────────────────────────
    if 45 <= last.RSI <= 65:
        score += 1
        signals.append("RSI_HEALTHY_ZONE")
    if prev.RSI < 50 and last.RSI >= 50:
        score += 1
        signals.append("RSI_CROSS_50_UP")
    if last.RSI < 40 and last.SuperTrend:
        # Oversold pullback in uptrend = strong buy zone
        score += 2
        signals.append("RSI_OVERSOLD_PULLBACK")

    # ── MACD ────────────────────────────────────────────────────────
    if prev.MACD < prev.MACD_sig and last.MACD > last.MACD_sig:
        score += 2
        signals.append("MACD_BULLISH_CROSS")
    elif last.MACD > last.MACD_sig and last.MACD_hist > 0:
        score += 1
        signals.append("MACD_BULLISH_MOMENTUM")

    # ── ADX (trend strength) ────────────────────────────────────────
    if last.ADX > 25 and last.Plus_DI > last.Minus_DI:
        score += 1
        signals.append("ADX_TRENDING_UP")

    # ── Volume ──────────────────────────────────────────────────────
    if vol['volume_confirms_up']:
        score += 1
        signals.append("VOLUME_CONFIRMS_UP")
    elif vol['volume_trend'] == 'LOW':
        score -= 1   # Weak participation — penalise

    # ── Relative Strength ───────────────────────────────────────────
    if rs['rs_bias'] == 'STRONG':
        score += 1
        signals.append("RS_OUTPERFORMING")
    elif rs['rs_bias'] == 'WEAK':
        score -= 1   # Underperforming market — penalise

    return max(score, 0), signals


# ─────────────────────────────────────────────
# 13. SELL SCORING  (max possible: 17)
# ─────────────────────────────────────────────
def get_sell_score(last, prev, structure, weekly_trend, vol, rs):
    score   = 0
    signals = []

    # ── Weekly MTF alignment ────────────────────────────────────────
    if weekly_trend == 'BEARISH':
        score += 3
        signals.append("WEEKLY_TREND_BEARISH")
    elif weekly_trend == 'NEUTRAL':
        score += 1

    # ── Market Structure ────────────────────────────────────────────
    if structure['bias'] == 'BEARISH':
        score += 3
        signals.append("MARKET_STRUCTURE_BEARISH")
    elif structure['bias'] == 'NEUTRAL':
        score += 1

    if structure['bos'] and structure.get('bos_direction') == 'DOWN':
        score += 2
        signals.append("BREAK_OF_STRUCTURE_DOWN")

    # ── SuperTrend ──────────────────────────────────────────────────
    if not last.SuperTrend:
        score += 2
        signals.append("SUPERTREND_BEARISH")

    # ── EMA Stack ───────────────────────────────────────────────────
    ema_bearish = last.close < last.EMA20 < last.EMA50 < last.EMA200
    if ema_bearish:
        score += 2
        signals.append("EMA_STACK_BEARISH")
    elif last.close < last.EMA50:
        score += 1
        signals.append("PRICE_BELOW_EMA50")

    # ── RSI (context-aware) ─────────────────────────────────────────
    if last.RSI > 60 and not last.SuperTrend:
        # Overbought in downtrend = strong sell zone
        score += 2
        signals.append("RSI_OVERBOUGHT_DOWNTREND")
    if prev.RSI > 50 and last.RSI <= 50:
        score += 1
        signals.append("RSI_CROSS_50_DOWN")
    if last.RSI < 40:
        score += 1
        signals.append("RSI_WEAK_ZONE")

    # ── MACD ────────────────────────────────────────────────────────
    if prev.MACD > prev.MACD_sig and last.MACD < last.MACD_sig:
        score += 2
        signals.append("MACD_BEARISH_CROSS")
    elif last.MACD < last.MACD_sig and last.MACD_hist < 0:
        score += 1
        signals.append("MACD_BEARISH_MOMENTUM")

    # ── ADX ─────────────────────────────────────────────────────────
    if last.ADX > 25 and last.Minus_DI > last.Plus_DI:
        score += 1
        signals.append("ADX_TRENDING_DOWN")

    # ── Volume ──────────────────────────────────────────────────────
    if vol['volume_confirms_down']:
        score += 1
        signals.append("VOLUME_CONFIRMS_DOWN")
    elif vol['volume_trend'] == 'LOW':
        score -= 1

    # ── Relative Strength ───────────────────────────────────────────
    if rs['rs_bias'] == 'WEAK':
        score += 1
        signals.append("RS_UNDERPERFORMING")
    elif rs['rs_bias'] == 'STRONG':
        score -= 1

    return max(score, 0), signals


# ─────────────────────────────────────────────
# 14. REGIME DETECTION
# ─────────────────────────────────────────────
def detect_regime(last):
    """
    Returns the market regime based on ADX:
      TRENDING  — ADX > 25  → use trend-following signals
      RANGING   — ADX < 20  → signals are less reliable, widen HOLD band
      TRANSITION— 20-25     → moderate confidence
    """
    adx = last.ADX
    if pd.isna(adx):
        return 'UNKNOWN'
    if adx > 25:
        return 'TRENDING'
    elif adx < 20:
        return 'RANGING'
    else:
        return 'TRANSITION'


# ─────────────────────────────────────────────
# 15. ATR-Based Position Size Recommendation
# ─────────────────────────────────────────────
def recommend_position_size(current_price, stop_loss, portfolio_value=100000, risk_pct=0.015):
    """
    Risk-based position sizing:
      shares = (portfolio × risk%) / (entry - stop_loss)
    Default: risk 1.5% of portfolio per trade.
    """
    if stop_loss is None or stop_loss >= current_price:
        return None
    risk_per_share = current_price - stop_loss
    if risk_per_share <= 0:
        return None
    risk_amount = portfolio_value * risk_pct
    shares      = int(risk_amount / risk_per_share)
    return {
        'shares':          shares,
        'position_value':  round(shares * current_price, 2),
        'risk_amount':     round(risk_amount, 2),
        'risk_per_share':  round(risk_per_share, 2)
    }


# ─────────────────────────────────────────────
# 16. MAIN STRATEGY FUNCTION
#     Same signature as before — drop-in replacement
# ─────────────────────────────────────────────
def strategy_rsi_supertrend(
    df,
    in_position,
    buy_threshold=10,
    sell_threshold=10,
    nifty_df=None
):
    """
    Parameters
    ----------
    df             : Daily OHLCV DataFrame (indexed by datetime)
    in_position    : bool — currently holding this stock?
                     NOTE: portfolio_analyzer passes False always;
                     the strategy now evaluates SELL independently
                     of this flag using score thresholds.
    buy_threshold  : minimum buy score  to trigger BUY  (default 10 / 17)
    sell_threshold : minimum sell score to trigger SELL (default 10 / 17)
    nifty_df       : optional daily OHLCV for Nifty 50 (same date range)

    Returns
    -------
    signal         : 'BUY' | 'SELL' | 'HOLD'
    df             : DataFrame with all indicator columns added
    buy_score      : int
    sell_score     : int
    signal_details : dict with full breakdown
    """

    df = add_indicators(df.copy())

    if len(df) < 60:
        return "HOLD", df, 0, 0, {"error": "Insufficient data (need 60+ candles)"}

    last = df.iloc[-1]
    prev = df.iloc[-2]

    # ── Regime ──────────────────────────────────────────────────────
    regime = detect_regime(last)

    # ── Weekly MTF ──────────────────────────────────────────────────
    weekly_trend = get_weekly_trend(df)

    # ── Market Structure ────────────────────────────────────────────
    structure = calculate_market_structure(df, swing_window=5)

    # ── Volume ──────────────────────────────────────────────────────
    vol = analyse_volume(df, period=20)

    # ── Relative Strength ───────────────────────────────────────────
    rs = calculate_relative_strength(df, nifty_df, period=20)

    # ── Scores ──────────────────────────────────────────────────────
    buy_score,  buy_signals  = get_buy_score(last, prev, structure, weekly_trend, vol, rs)
    sell_score, sell_signals = get_sell_score(last, prev, structure, weekly_trend, vol, rs)

    # ── Regime adjustment ───────────────────────────────────────────
    # In a ranging market, raise the bar — require stronger signals
    effective_buy_threshold  = buy_threshold  + (2 if regime == 'RANGING' else 0)
    effective_sell_threshold = sell_threshold + (2 if regime == 'RANGING' else 0)

    # ── Signal Decision ─────────────────────────────────────────────
    # SELL is evaluated independently of in_position because
    # portfolio_analyzer always passes in_position=False
    signal = "HOLD"

    if buy_score >= effective_buy_threshold and buy_score > sell_score:
        signal = "BUY"
    elif sell_score >= effective_sell_threshold and sell_score > buy_score:
        signal = "SELL"

    # ── Conviction Level ─────────────────────────────────────────────
    max_score = 17
    if signal == "BUY":
        conviction_pct = (buy_score / max_score) * 100
    elif signal == "SELL":
        conviction_pct = (sell_score / max_score) * 100
    else:
        conviction_pct = 0

    if conviction_pct >= 75:
        conviction = "HIGH"
    elif conviction_pct >= 55:
        conviction = "MEDIUM"
    else:
        conviction = "LOW"

    # ── Full Signal Details ──────────────────────────────────────────
    signal_details = {
        "signal":           signal,
        "conviction":       conviction,
        "conviction_pct":   round(conviction_pct, 1),

        "buy_score":        buy_score,
        "sell_score":       sell_score,
        "max_score":        max_score,
        "buy_signals":      buy_signals,
        "sell_signals":     sell_signals,

        "regime":           regime,
        "weekly_trend":     weekly_trend,
        "market_structure": structure['bias'],
        "bos":              structure['bos'],
        "bos_direction":    structure.get('bos_direction'),

        "rsi":              round(last.RSI,  2) if not pd.isna(last.RSI)  else None,
        "adx":              round(last.ADX,  2) if not pd.isna(last.ADX)  else None,
        "supertrend":       "BULLISH" if last.SuperTrend else "BEARISH",
        "macd":             round(last.MACD, 4) if not pd.isna(last.MACD) else None,
        "macd_signal":      round(last.MACD_sig, 4) if not pd.isna(last.MACD_sig) else None,
        "ema20":            round(last.EMA20,  2),
        "ema50":            round(last.EMA50,  2),
        "ema200":           round(last.EMA200, 2),

        "volume_ratio":     round(vol['volume_ratio'], 2),
        "volume_trend":     vol['volume_trend'],

        "rs_value":         rs['rs_value'],
        "rs_bias":          rs['rs_bias'],

        "last_swing_high":  structure['last_swing_high'],
        "last_swing_low":   structure['last_swing_low'],
    }

    return signal, df, buy_score, sell_score, signal_details