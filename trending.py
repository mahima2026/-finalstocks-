"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   NSE SWING TRADING SCANNER v3.7  — MATH + VOLUME MOMENTUM EDITION        ║
║   27 Indicators · Corrected Probability Engine · Volume Momentum Engine    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  CHANGES vs v3.6 FIXED:                                                    ║
║                                                                            ║
║  [v3.7-FIX-A]  calc_quant_probability() — sigmoid math recalibration       ║
║    PROBLEM: _B0=-0.650, _B1=0.0164, _SIG_CAP=1.0 produced a flat, weak    ║
║    probability spread. A score=99 stock with max signals only reached      ║
║    76% p_win. A score=50 stock never fell below ~40%. The logistic         ║
║    regression intercept was far too high, compressing everything into      ║
║    a 40–76% band regardless of setup quality.                              ║
║                                                                            ║
║    FORMAL MODEL:                                                           ║
║      logit = B0 + B1*(score-50) + Σ(signal_weights) + atr_penalty         ║
║      P(win) = sigmoid(logit) = 1 / (1 + e^{-logit})                       ║
║                                                                            ║
║    FIX: Recalibrated three constants:                                      ║
║      _B0  : -0.650 → -0.90   (lower baseline; score=50 → ~29% before      ║
║              signals, enforcing honest skepticism on weak setups)          ║
║      _B1  : 0.0164 → 0.0185  (slightly steeper; score 50→99 contributes   ║
║              0.908 log-odds vs 0.803 prior — meaningful but not extreme)   ║
║      _SIG_CAP: 1.0 → 0.85    (tighter cap; prevents saturation above 73%) ║
║      BULLISH adj: +0.20 → +0.15  (modest tailwind)                        ║
║      BEARISH adj: -0.28 → -0.35  (stronger headwind; losses hurt more)    ║
║      _N_EFF_BASE: 200 → 250      (wider CI for more honest uncertainty)    ║
║                                                                            ║
║    RESULTING P(WIN) RANGES (neutral market, ATR~2%, typical signal set):   ║
║      score=50 (neutral)   + no signals    → ~29%  (was ~34%)              ║
║      score=70 (WATCH)     + B signals     → ~56%  (was ~62%)              ║
║      score=80 (A grade)   + A signals     → ~62%  (was ~70%)              ║
║      score=99 (A+)        + max signals   → ~70%  (was 70% ceiling)       ║
║      score=99 + BULLISH market            → ~73%  (new reachable ceiling) ║
║      score=80 + BEARISH market            → ~53%  (was ~67% — too easy)   ║
║                                                                            ║
║  [v3.7-FIX-B]  Volume Momentum Engine — new calc_volume_momentum()        ║
║    PROBLEM: Volume was a single vol_ratio scalar (today / 20d avg).       ║
║    This missed: (a) whether volume itself is trending up, (b) whether     ║
║    price-volume moves are confirming or diverging, (c) consecutive        ║
║    above-avg volume streaks (institutional accumulation signal).           ║
║                                                                            ║
║    FIX: New calc_volume_momentum(df) returns 4 components:                ║
║      1. vol_trend_pct   — 5-bar linear slope of volume / mean vol (%)    ║
║      2. bull_confirm    — count of up-price + up-vol bars in last 5       ║
║      3. bear_confirm    — count of down-price + down-vol bars in last 5   ║
║      4. surge_streak    — consecutive bars above 20d avg vol              ║
║                                                                            ║
║    Integrated into swing_score() Block 3 (STRUCTURE) replacing the old    ║
║    single vol_sig scalar. Max vol contribution raised from 12 to 15       ║
║    points to reflect the richer signal. The vol_signal breakdown is also  ║
║    exposed in the detail dict (det) for display and quant engine use.     ║
║                                                                            ║
║    New signal in calc_quant_probability():                                 ║
║      "Vol Trending Up"   → +0.18  (5-bar vol slope > +5%/bar)            ║
║      "Vol Price Confirm" → +0.20  (4-5 of 5 bars price+vol confirm)      ║
║      "Vol Surge Streak"  → +0.15  (≥3 consecutive above-avg vol bars)    ║
║      "Vol Diverge"       → -0.22  (price up but vol down trend)           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, sys, json, time, logging, argparse, hashlib, re, math, sqlite3
import gzip, io, threading, asyncio

try:
    import aiohttp

    _AIOHTTP_OK = True
except ImportError:
    _AIOHTTP_OK = False
import pandas as pd
import numpy as np
import yfinance as yf
import requests
from datetime import datetime, timedelta
from tabulate import tabulate
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote_plus, urlencode
import warnings

try:
    from bs4 import BeautifulSoup

    BS4_OK = True
except ImportError:
    BS4_OK = False

warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)

# ═══════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

TELEGRAM_TOKEN = ""
TELEGRAM_CHAT_ID = ""

CAPITAL = 100_000
MAX_PER_STOCK = 0.10
MAX_POSITIONS = 8

HOLDING_PERIOD = "1month"  # "1week" | "2weeks" | "1month"

ST_PERIOD, ST_MULT = 10, 3
RSI_PERIOD = 14
EMA_S, EMA_M, EMA_L = 20, 50, 200
ADX_PERIOD = 14
BB_PERIOD = 20

MIN_SWING_SCORE = 50
SCAN_COUNT = 500
MAX_WORKERS = 20

MIN_PRICE = 20.0
MIN_VOLUME_LAKH = 1.0

NEAR_BREAKOUT_PCT = -1.0
APPROACHING_PCT = -4.0

MONITOR_INTERVAL_MINUTES = 30
MONITOR_START_TIME = "09:15"
MONITOR_END_TIME = "15:15"
STATE_FILE = "scanner_state.json"
META_DB_FILE = "scanner_meta.db"
META_CACHE_DAYS = 30
ALERT_TTL_DAYS = 30

LIVE_REFRESH_INTERVAL = 1
LIVE_MAX_BUY_ROWS = 15
LIVE_MAX_WATCH_ROWS = 10
UPSTOX_LTP_URL = "https://api.upstox.com/v2/market-quote/ltp"
UPSTOX_INSTRUMENTS_URL = (
    "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz"
)
ACCESS_TOKEN_FILE = "access_token.txt"

NEWS_ENABLED = True
NEWS_LOOKBACK_DAYS = 90
NEWS_CACHE_MINUTES = 60
NEWS_MAX_ARTICLES = 30
NEWS_TIMEOUT = 8
NEWS_MIN_SCORE = 30
_NEWS_CACHE = {}

PERIOD_CONFIG = {
    "1week": {
        "target_pct": 4.0,
        "sl_pct": 2.5,
        "label": "1 Week",
        "rr_t1": 1.5,
        "rr_t2": 2.5,
    },
    "2weeks": {
        "target_pct": 7.0,
        "sl_pct": 4.0,
        "label": "2 Weeks",
        "rr_t1": 1.5,
        "rr_t2": 2.5,
    },
    "1month": {
        "target_pct": 12.0,
        "sl_pct": 6.0,
        "label": "1 Month",
        "rr_t1": 1.5,
        "rr_t2": 2.5,
    },
}
PERIOD = PERIOD_CONFIG.get(HOLDING_PERIOD, PERIOD_CONFIG["1month"])

_ST_MAX_HOLD_DAYS = {"A+": 30, "A": 20, "B": 10}

NIFTY_TICKER = "^NSEI"
MARKET_TREND_ENABLED = False


# ═══════════════════════════════════════════════════════════════════════════
#  COLOUR PALETTE
# ═══════════════════════════════════════════════════════════════════════════


class _C:
    RST = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    UL = "\033[4m"
    BLK = "\033[30m"
    RED = "\033[91m"
    GRN = "\033[92m"
    YLW = "\033[93m"
    BLU = "\033[94m"
    PUR = "\033[95m"
    CYN = "\033[96m"
    WHT = "\033[97m"
    GRY = "\033[90m"
    ORG = "\033[38;5;208m"
    TEAL = "\033[38;5;43m"
    GOLD = "\033[38;5;220m"
    LIME = "\033[38;5;154m"
    PINK = "\033[38;5;205m"
    BG_BLK = "\033[40m"
    BG_RED = "\033[41m"
    BG_GRN = "\033[42m"
    BG_YLW = "\033[43m"
    BG_BLU = "\033[44m"
    BG_PUR = "\033[45m"
    BG_CYN = "\033[46m"
    BG_GRY = "\033[100m"
    BG_DARK = "\033[48;5;235m"
    BG_NAVY = "\033[48;5;17m"


C = _C
_W = 80

TREND_ICON: dict = {"BULLISH": "🟢", "NEUTRAL": "🟡", "BEARISH": "🔴", "UNKNOWN": "⚪"}
SESSION_LABEL: dict = {
    "MARKET": "🟢 LIVE",
    "PREMARKET": "🌅 PRE-MARKET",
    "POSTMARKET": "🌙 AFTER HOURS",
    "WEEKEND": "📅 WEEKEND",
}


def _now_ist(fmt: str = "%d-%b-%Y %H:%M") -> str:
    return datetime.now().strftime(fmt)


def _trend_icon(trend: str) -> str:
    return TREND_ICON.get(trend, "⚪")


def safe_indicator(default):
    import functools

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception:
                return default

        return wrapper

    return decorator


# ═══════════════════════════════════════════════════════════════════════════
#  DISPLAY MICRO-HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def _c(text, *codes):
    return "".join(codes) + str(text) + C.RST


def _bar(value, max_val, width=20, fill="█", empty="░", color=None):
    color = color or C.GRN
    filled = round((value / max_val) * width) if max_val else 0
    filled = max(0, min(filled, width))
    return _c(fill * filled, color) + _c(empty * (width - filled), C.GRY)


def _score_bar(score, width=15):
    if score >= 80:
        color = C.GRN
    elif score >= 65:
        color = C.LIME
    elif score >= 50:
        color = C.YLW
    else:
        color = C.RED
    return _bar(score, 100, width, color=color)


def _grade_badge(grade):
    colors = {
        "A+": C.BG_GRN + C.BLK + C.BOLD,
        "A": C.BG_GRN + C.BLK,
        "B": C.BG_YLW + C.BLK,
        "C": C.BG_GRY + C.WHT,
        "D": C.BG_RED + C.WHT,
    }
    bg = colors.get(grade, C.BG_GRY + C.WHT)
    return f"{bg} {grade} {C.RST}"


def _pct_color(pct):
    if pct > 0:
        return _c(f"+{pct:.2f}%", C.GRN, C.BOLD)
    elif pct < 0:
        return _c(f"{pct:.2f}%", C.RED, C.BOLD)
    return _c(f"{pct:.2f}%", C.GRY)


def _win_color(p_win):
    if p_win >= 65:
        return _c(f"{p_win:.0f}%", C.GRN, C.BOLD)
    elif p_win >= 55:
        return _c(f"{p_win:.0f}%", C.TEAL)
    elif p_win >= 45:
        return _c(f"{p_win:.0f}%", C.YLW)
    else:
        return _c(f"{p_win:.0f}%", C.RED)


def _sector_badge(sector):
    sector_colors = {
        "BANK": C.BLU,
        "IT": C.CYN,
        "PHARMA": C.TEAL,
        "CAPGOODS": C.ORG,
        "METAL": C.GRY,
        "ENERGY": C.YLW,
        "FINANCE": C.PUR,
        "CONSUMER": C.PINK,
        "FMCG": C.LIME,
        "TELECOM": C.CYN,
        "REALTY": C.GOLD,
        "CHEM": C.GRN,
    }
    col = sector_colors.get(sector, C.GRY)
    return _c(f"[{sector}]", col)


def _divider(char="═", width=_W, color=None):
    return _c(char * width, color or C.GRY)


def _thin_divider(width=_W):
    return _c("─" * width, C.GRY)


def _section_header(title, icon="", color=None):
    color = color or C.CYN
    pad = (_W - len(title) - len(icon) - 4) // 2
    line = (
        _c("▌", color)
        + " " * pad
        + _c(f"{icon} {title}", C.BOLD + color)
        + " " * pad
        + _c("▐", color)
    )
    return f"\n{_divider()}\n{line}\n{_divider()}"


def _signal_sparkline(det: dict):
    checks = [
        (
            "ST",
            "UPTREND" in det.get("supertrend", "")
            or "FRESH BUY" in det.get("supertrend", ""),
        ),
        ("EMA", "ABOVE" in det.get("ema", "")),
        ("RSI", 50 <= det.get("rsi", 0) <= 70),
        ("MACD", "BULL" in det.get("macd", "")),
        ("ADX", det.get("adx", 0) >= 25),
        ("VOL", det.get("vol_ratio", 0) >= 1.3),
        ("VTR", det.get("vol_trend_pct", 0) > 3),  # v3.7: vol trend
        ("VPC", det.get("vol_bull_confirm", 0) >= 3),  # v3.7: vol-price confirm
        ("OBV", "CONFIRM" in det.get("obv", "")),
        ("BB", "BULL" in det.get("bb", "")),
        ("WKL", "ABOVE" in det.get("weekly", "")),
        ("BRK", bool(det.get("breakout", "")) and "NO" not in det.get("breakout", "")),
        ("RS", det.get("rs_val", 1.0) >= 1.02),
        ("R²", det.get("r2_val", 0) >= 0.50),
    ]
    cells = []
    for label, ok in checks:
        if ok:
            cells.append(_c(f" {label} ", C.BG_GRN + C.BLK + C.BOLD))
        else:
            cells.append(_c(f" {label} ", C.BG_GRY + C.DIM))
    return "".join(cells)


def _probability_display(qp: dict):
    pw = qp.get("p_win", 50)
    ev = qp.get("ev_pct", 0)
    ci_lo = qp.get("ci_lo", 0)
    ci_hi = qp.get("ci_hi", 100)
    pt1 = qp.get("p_t1", 0)
    pt2 = qp.get("p_t2", 0)
    pt3 = qp.get("p_t3", 0)
    ev_q = qp.get("ev_quality", "")
    kelly = qp.get("half_kelly", 0)
    bar_w = 30
    win_fill = round(pw / 100 * bar_w)
    loss_fill = bar_w - win_fill
    win_bar = _c("█" * win_fill, C.GRN)
    loss_bar = _c("█" * loss_fill, C.RED)
    ci_str = f"95% CI [{ci_lo:.0f}%–{ci_hi:.0f}%]"
    ev_color = C.GRN if ev >= 1.8 else (C.YLW if ev >= 0 else C.RED)
    return [
        f"  {_c('WIN PROBABILITY', C.BOLD)}  "
        f"{_win_color(pw)}  {win_bar}{loss_bar}  {_c(ci_str, C.GRY)}",
        f"  {_c('EXP. VALUE', C.BOLD)}      "
        f"{_c(f'{ev:+.2f}%', C.BOLD + ev_color)}  │  {_c(ev_q, ev_color)}",
        f"  {_c('TARGET HIT PROBS', C.BOLD)}  "
        f"T1:{_c(f'{pt1:.0f}%', C.LIME)}  "
        f"T2:{_c(f'{pt2:.0f}%', C.GRN)}  "
        f"T3:{_c(f'{pt3:.0f}%', C.TEAL)}  "
        f"│  Half-Kelly: {_c(f'{kelly:.1f}%', C.GOLD)} of capital",
    ]


def _entry_exit_display(r: dict):
    ltp = r.get("ltp", 0)
    be = r.get("best_entry", ltp)
    se = r.get("safe_entry", ltp)
    sl = r.get("stop_loss", ltp * 0.94)
    t1 = r.get("t1", ltp * 1.05)
    t2 = r.get("t2", ltp * 1.09)
    t3 = r.get("t3", ltp * 1.13)
    sl_pct = r.get("sl_pct", 0)
    t1pct = r.get("t1_pct", 0)
    t2pct = r.get("t2_pct", 0)
    t3pct = r.get("t3_pct", 0)
    rr1 = r.get("rr1", 0)
    rr2 = r.get("rr2", 0)
    qty = r.get("qty", 0)
    inv = r.get("investment", 0)
    max_p = r.get("max_profit", 0)
    max_r = r.get("max_risk", 0)
    return [
        f"  {'─'*74}",
        f"  {_c('📥 ENTRY ZONES', C.BOLD + C.CYN)}",
        f"    {_c('Best (limit at support):', C.GRY)}  {_c(f'₹{be:,.2f}', C.BOLD + C.WHT)}",
        f"    {_c('Safe (market order):    ', C.GRY)}  {_c(f'₹{se:,.2f}', C.BOLD + C.WHT)}",
        "",
        f"  {_c('🛡️  STOP LOSS', C.BOLD + C.RED)}",
        f"    {_c(f'₹{sl:,.2f}', C.BOLD + C.RED)}  ({_c(f'-{sl_pct:.1f}%', C.RED)} from LTP)  "
        f"{_c('→ Place GTT immediately after entry', C.GRY)}",
        "",
        f"  {_c('🎯 TARGETS  (40% / 40% / trail 20%)', C.BOLD + C.GRN)}",
        f"    {_c('T1:', C.BOLD)}  {_c(f'₹{t1:,.2f}', C.LIME)}  "
        f"({_c(f'+{t1pct:.1f}%', C.LIME)})  RR: {_c(f'{rr1:.1f}×', C.BOLD + C.TEAL)}",
        f"    {_c('T2:', C.BOLD)}  {_c(f'₹{t2:,.2f}', C.GRN)}   "
        f"({_c(f'+{t2pct:.1f}%', C.GRN)})  RR: {_c(f'{rr2:.1f}×', C.BOLD + C.TEAL)}",
        f"    {_c('T3:', C.BOLD)}  {_c(f'₹{t3:,.2f}', C.TEAL)}  "
        f"({_c(f'+{t3pct:.1f}%', C.TEAL)})  Trail 20% after T2",
        "",
        f"  {_c('💼 POSITION SIZE', C.BOLD + C.GOLD)}",
        f"    {_c('Qty:', C.GRY)} {_c(str(qty), C.BOLD + C.WHT)} shares  │  "
        f"{_c('Investment:', C.GRY)} {_c(f'₹{inv:,.2f}', C.BOLD + C.WHT)}  │  "
        f"{_c('Max Profit:', C.GRY)} {_c(f'₹{max_p:,.0f}', C.GRN)}  │  "
        f"{_c('Max Risk:', C.GRY)} {_c(f'₹{max_r:,.0f}', C.RED)}",
    ]


def _indicators_grid(r: dict):
    ind = [
        ("SuperTrend", r.get("supertrend", "N/A")),
        ("EMA Stack", r.get("ema", "N/A")),
        ("RSI", f"{r.get('rsi',0):.1f}  —  {r.get('rsi_sig','N/A')}"),
        ("MACD", r.get("macd", "N/A")),
        ("ADX", f"{r.get('adx',0):.1f}  —  {r.get('adx_sig','N/A')}"),
        ("Volume", f"{r.get('vol_ratio',0):.2f}×  —  {r.get('vol_sig','N/A')}"),
        ("Vol Trend", r.get("vol_momentum_label", "N/A")),  # v3.7
        ("Stoch RSI", r.get("stoch", "N/A")),
        ("ROC 10/20", r.get("roc", "N/A")),
        ("OBV", r.get("obv", "N/A")),
        ("Bollinger", r.get("bb", "N/A")),
        ("Weekly", r.get("weekly", "N/A")),
        ("R² Trend", r.get("r2", "N/A")),
        ("Rel. Strength", r.get("rs", "N/A")),
        ("VWAP", r.get("vwap", "N/A")),
        ("S/R Level", r.get("sr", "N/A")),
        ("Breakout", r.get("breakout", "N/A")),
        ("Candle", r.get("candle", "N/A")),
        ("52-Week", r.get("52w", "N/A")),
        ("Gap", r.get("gap", "N/A")),
        ("Body Quality", r.get("body", "N/A")),
    ]
    lines = []
    for i in range(0, len(ind), 2):
        l_ind = ind[i]
        r_ind = ind[i + 1] if (i + 1) < len(ind) else None

        def _fmt(label, val):
            val_str = str(val)
            ok = any(
                x in val_str
                for x in [
                    "✅",
                    "🟢",
                    "🚀",
                    "⚡",
                    "BULL",
                    "ABOVE",
                    "CONFIRM",
                    "STRONG",
                    "IDEAL",
                    "CLEAN",
                    "HIGH",
                    "TRENDING UP",
                ]
            )
            bad = any(
                x in val_str
                for x in [
                    "❌",
                    "🔴",
                    "BEAR",
                    "BELOW",
                    "DIVERGE",
                    "WEAK",
                    "OVERSOLD",
                    "SIDEWAYS",
                ]
            )
            col = C.GRN if ok else (C.RED if bad else C.YLW)
            return f"  {_c(f'{label:<16}', C.GRY)} {_c(val_str[:42], col)}"

        left = _fmt(l_ind[0], l_ind[1])
        if r_ind:
            lines.append(f"{left:<72} {_fmt(r_ind[0], r_ind[1])}")
        else:
            lines.append(left)
    return lines


def _quant_signals_display(sig_breakdown: dict):
    sorted_sigs = sorted(sig_breakdown.items(), key=lambda x: abs(x[1]), reverse=True)[
        :8
    ]
    lines = []
    for name, val in sorted_sigs:
        bar_w = 15
        filled = round(min(abs(val) / 0.8, 1.0) * bar_w)
        col = C.GRN if val > 0 else C.RED
        bar = _c("▪" * filled, col) + _c("·" * (bar_w - filled), C.GRY)
        lines.append(f"    {bar}  {_c(f'{val:+.3f}', C.BOLD + col)}  {_c(name, C.GRY)}")
    return lines


def _news_summary_lines(news: dict):
    if not news:
        return [f"  {_c('📰 NEWS', C.BOLD)}  {_c('No data', C.GRY)}"]
    score = news.get("score", 50)
    sent = news.get("sentiment", "NEUTRAL 🟡")
    delta = news.get("delta", 0)
    count = news.get("article_count", 0)
    top_hl = news.get("top_headline", "")
    events = news.get("events", {})
    score_col = C.GRN if score >= 65 else (C.RED if score < 40 else C.YLW)
    d_str = f"+{delta}" if delta >= 0 else str(delta)
    evt_str = "  ·  ".join(f"{k}({v})" for k, v in list(events.items())[:3])
    lines = [
        f"  {_c('📰 NEWS SCORE', C.BOLD)}  "
        f"{_c(f'{score:.0f}/100', C.BOLD + score_col)}  {sent}  "
        f"{_c(f'[{d_str} pts]', score_col)}  │  {count} articles",
    ]
    if evt_str:
        lines.append(f"  {_c('Events:', C.GRY)}  {_c(evt_str, C.CYN)}")
    if top_hl:
        headline_short = top_hl[:76] + ("…" if len(top_hl) > 76 else "")
        lines.append(f"  {_c('Top:', C.GRY)}    {_c(headline_short, C.WHT)}")
    for art in news.get("articles", [])[:3]:
        icon = (
            "🟢"
            if art.get("sentiment") == "BULLISH"
            else ("🔴" if art.get("sentiment") == "BEARISH" else "🟡")
        )
        hl = art.get("headline", "")[:72]
        src = art.get("source", "")[:20]
        lines.append(f"    {icon} {_c(hl, C.DIM)}  {_c(f'[{src}]', C.GRY)}")
    return lines


def _card_header_lines(rank: int, r: dict):
    sym = r.get("symbol", "")
    ltp = r.get("ltp", 0)
    chg = r.get("change_pct", 0)
    score = int(r.get("score", 0))
    grade = r.get("grade", "?")
    sig = r.get("signal", "")
    sector = r.get("sector", "OTHER")
    tech = r.get("tech_grade", grade)
    over = r.get("override_reason", "")
    pw = r.get("p_win", 50)
    st_d = r.get("st_dist_str", "N/A")
    rank_icons = {1: "🥇", 2: "🥈", 3: "🥉", 4: "4️⃣", 5: "5️⃣"}
    rank_icon = rank_icons.get(rank, f"#{rank}")
    override_note = ""
    if isinstance(over, str) and over and tech != grade:
        override_note = f"  ⚠️  Quant override: {tech}→{grade}"
    return [
        "",
        _c("▓" * _W, C.BG_NAVY + C.GRY),
        _c(
            f"  {rank_icon}  {sym}   ₹{ltp:,.2f}  ({chg:+.2f}%)   Score: {score}/100   Grade: {grade}   P(Win): {pw:.0f}%   {sig}".ljust(
                _W
            ),
            C.BG_NAVY + C.BOLD + C.GOLD,
        ),
        _c(
            f"  ST Dist: {st_d}   Sector: {sector}{override_note}".ljust(_W),
            C.BG_NAVY + C.GRY,
        ),
        _c("▓" * _W, C.BG_NAVY + C.GRY),
    ]


def _render_buy_table(buy_df):
    rows = []
    for _, r in buy_df.head(25).iterrows():
        grade = r.get("grade", "?")
        tech = r.get("tech_grade", grade)
        override = r.get("override_reason", "")
        grade_str = (
            f"{tech}→{grade}⚠"
            if isinstance(override, str) and override and tech != grade
            else grade
        )
        score = int(r.get("score", 0))
        ltp = r.get("ltp", 0)
        chg = r.get("change_pct", 0)
        rsi = r.get("rsi", 0)
        adx = r.get("adx", 0)
        vr = r.get("vol_ratio", 0)
        pw = r.get("p_win", 50)
        ev = r.get("ev_pct", 0)
        st = r.get("st_dist_str", "N/A")
        sector = r.get("sector", "OTHER")
        sym_col = _c(f"{r['symbol']:<12}", C.BOLD + C.WHT)
        ltp_col = _c(f"₹{ltp:>9,.2f}", C.GOLD)
        chg_col = (
            _c(f"{chg:>+6.2f}%", C.GRN) if chg >= 0 else _c(f"{chg:>+6.2f}%", C.RED)
        )
        st_col = _c(f"{st:>9}", C.TEAL) if "+" in st else _c(f"{st:>9}", C.ORG)
        score_col = _c(f"{score:>3}", C.BOLD + (C.GRN if score >= 80 else C.YLW))
        grade_col = _grade_badge(grade)
        bar = _score_bar(score, 10)
        rsi_col = _c(f"{rsi:>5.1f}", C.CYN if 50 <= rsi <= 70 else C.YLW)
        adx_col = _c(f"{adx:>5.1f}", C.PUR if adx >= 25 else C.GRY)
        vr_col = _c(f"{vr:>4.1f}×", C.GRN if vr >= 1.5 else C.GRY)
        pw_col = _win_color(pw)
        ev_col = _c(f"{ev:>+5.1f}%", C.GRN) if ev >= 0 else _c(f"{ev:>+5.1f}%", C.RED)
        sec_col = _sector_badge(sector)
        rows.append(
            f"  {sym_col}  {ltp_col}  {chg_col}  {st_col}  "
            f"{score_col} {bar}  {grade_col}  "
            f"RSI:{rsi_col}  ADX:{adx_col}  VOL:{vr_col}  "
            f"P(W):{pw_col}  EV:{ev_col}  {sec_col}"
        )
    return rows


def _render_watch_table(watch_df):
    rows = []
    for _, r in watch_df.head(15).iterrows():
        sym = r.get("symbol", "")
        ltp = r.get("ltp", 0)
        chg = r.get("change_pct", 0)
        st_str = r.get("st_dist_str", "N/A")
        score = int(r.get("score", 0))
        rsi = r.get("rsi", 0)
        adx = r.get("adx", 0)
        st_sig = r.get("supertrend", "")
        t1 = r.get("t1", 0)
        sl = r.get("stop_loss", 0)
        sym_col = _c(f"{sym:<12}", C.BOLD + C.WHT)
        ltp_col = _c(f"₹{ltp:>9,.2f}", C.GOLD)
        chg_col = (
            _c(f"{chg:>+6.2f}%", C.GRN) if chg >= 0 else _c(f"{chg:>+6.2f}%", C.RED)
        )
        st_col = (
            _c(f"{st_str:>9}", C.TEAL) if "+" in st_str else _c(f"{st_str:>9}", C.ORG)
        )
        score_col = _c(f"{score:>3}", C.YLW)
        bar = _score_bar(score, 10)
        rsi_col = _c(f"{rsi:>5.1f}", C.CYN)
        adx_col = _c(f"{adx:>5.1f}", C.PUR)
        st_sig_c = (
            _c("UPTREND ✅", C.GRN)
            if "UPTREND" in st_sig
            else (
                _c("DOWNTREND ❌", C.RED)
                if "DOWNTREND" in st_sig
                else _c(st_sig[:16], C.YLW)
            )
        )
        t1_col = _c(f"₹{t1:,.2f}", C.LIME)
        sl_col = _c(f"₹{sl:,.2f}", C.RED)
        rows.append(
            f"  {sym_col}  {ltp_col}  {chg_col}  {st_col}  "
            f"{score_col} {bar}  RSI:{rsi_col}  ADX:{adx_col}  "
            f"│ {st_sig_c}  T1:{t1_col}  SL:{sl_col}"
        )
    return rows


def _print_scan_banner(market_trend_info, session, results):
    mt_label = market_trend_info.get("trend", "?") if market_trend_info else "?"
    mt_icon = TREND_ICON.get(mt_label, "⚪")
    sess_lbl = SESSION_LABEL.get(session, "")
    ts = datetime.now().strftime("%d %b %Y  %H:%M")
    nifty = market_trend_info.get("nifty_ltp", 0) if market_trend_info else 0
    rsi_n = market_trend_info.get("rsi", 0) if market_trend_info else 0
    pct5 = market_trend_info.get("pct5", 0) if market_trend_info else 0
    print("\n" + _c("▓" * _W, C.BG_DARK + C.GRY))
    print(
        _c(
            f"  NSE SWING SCANNER  ·  v3.7 MATH+VOL".ljust(_W),
            C.BG_DARK + C.BOLD + C.GOLD,
        )
    )
    print(_c(f"  {ts}   {sess_lbl}".ljust(_W), C.BG_DARK + C.GRY))
    print(_c("▓" * _W, C.BG_DARK + C.GRY))
    trend_color = (
        C.GRN if mt_label == "BULLISH" else (C.RED if mt_label == "BEARISH" else C.YLW)
    )
    print()
    print(
        f"  {mt_icon} {_c('NIFTY 50', C.BOLD)}  "
        f"{_c(f'₹{nifty:,.2f}', C.BOLD + C.WHT)}  "
        f"5d: {_pct_color(pct5)}  "
        f"RSI: {_c(f'{rsi_n:.1f}', C.YLW)}  "
        f"│  Trend: {_c(mt_label, C.BOLD + trend_color)}  "
        f"│  {_c('1 Month Hold', C.GRY)}"
    )
    df = pd.DataFrame(results)
    buy_ct = len(df[df["score"] >= 70])
    watch_ct = len(df[(df["score"] >= 58) & (df["score"] < 70)])
    total_ct = len(df)
    up_ct = len(df[df["st_dir"] == 1]) if "st_dir" in df.columns else 0
    avg_rsi = df["rsi"].mean() if "rsi" in df.columns else 0
    avg_adx = df["adx"].mean() if "adx" in df.columns else 0
    print()
    print(_thin_divider())
    row = "  "
    for label, val in [
        (_c("QUALIFIED", C.GRY), _c(f"{total_ct}", C.BOLD + C.WHT)),
        (_c("BUY", C.GRY), _c(f"{buy_ct}", C.BOLD + C.GRN)),
        (_c("WATCH", C.GRY), _c(f"{watch_ct}", C.BOLD + C.YLW)),
        (_c("ST UPTREND", C.GRY), _c(f"{up_ct}/{total_ct}", C.BOLD + C.TEAL)),
        (_c("AVG RSI", C.GRY), _c(f"{avg_rsi:.1f}", C.BOLD + C.CYN)),
        (_c("AVG ADX", C.GRY), _c(f"{avg_adx:.1f}", C.BOLD + C.PUR)),
    ]:
        row += f"{label}: {val}    "
    print(row)
    print(_thin_divider())


# ═══════════════════════════════════════════════════════════════════════════
#  MARKET SESSION
# ═══════════════════════════════════════════════════════════════════════════


def get_session_info():
    now = datetime.now()
    t = now.strftime("%H:%M")
    wday = now.weekday()
    if wday >= 5:
        return "WEEKEND", 0.0
    if t < "09:15":
        return "PREMARKET", 0.0
    if t > "15:30":
        return "POSTMARKET", 1.0
    start_min = 9 * 60 + 15
    end_min = 15 * 60 + 30
    now_min = now.hour * 60 + now.minute
    frac = min((now_min - start_min) / (end_min - start_min), 1.0)
    return "MARKET", max(frac, 0.01)


def _ema(s, p):
    return s.ewm(span=p, adjust=False).mean()


# ═══════════════════════════════════════════════════════════════════════════
#  MARKET TREND
# ═══════════════════════════════════════════════════════════════════════════


def get_market_trend():
    try:
        df = yf.Ticker(NIFTY_TICKER).history(period="60d", interval="1d")
        if df.empty or len(df) < 20:
            return {
                "trend": "UNKNOWN",
                "score": 50,
                "ok_to_trade": True,
                "details": {},
                "nifty_ltp": 0,
                "rsi": 50,
                "pct5": 0,
            }
        df = df.reset_index()
        df.columns = [c.lower() for c in df.columns]
        close = df["close"]
        ltp = float(close.iloc[-1])
        score = 0
        signals = {}
        e20 = _ema(close, 20).iloc[-1]
        e50 = _ema(close, 50).iloc[-1]
        if ltp > e20:
            score += 20
            signals["Price vs EMA20"] = f"ABOVE ✅ ({ltp:.0f}>{e20:.0f})"
        else:
            signals["Price vs EMA20"] = f"BELOW ❌ ({ltp:.0f}<{e20:.0f})"
        if ltp > e50:
            score += 20
            signals["Price vs EMA50"] = f"ABOVE ✅ ({ltp:.0f}>{e50:.0f})"
        else:
            signals["Price vs EMA50"] = f"BELOW ❌ ({ltp:.0f}<{e50:.0f})"
        if e20 > e50:
            score += 15
            signals["EMA20 vs EMA50"] = f"BULLISH ✅ ({e20:.0f}>{e50:.0f})"
        else:
            signals["EMA20 vs EMA50"] = f"BEARISH ❌ ({e20:.0f}<{e50:.0f})"
        pct5 = (
            (float(close.iloc[-1]) - float(close.iloc[-6])) / float(close.iloc[-6])
        ) * 100
        if pct5 > 2:
            score += 20
            signals["5-Day Momentum"] = f"+{pct5:.1f}% 🚀"
        elif pct5 > 0:
            score += 12
            signals["5-Day Momentum"] = f"+{pct5:.1f}% ✅"
        elif pct5 > -2:
            score += 5
            signals["5-Day Momentum"] = f"{pct5:.1f}% ⚠️"
        else:
            signals["5-Day Momentum"] = f"{pct5:.1f}% ❌"
        delta = close.diff()
        gain = _ema(delta.clip(lower=0), 14)
        loss = _ema(-delta.clip(upper=0), 14)
        rsi_v = float((100 - 100 / (1 + gain / loss.replace(0, np.nan))).iloc[-1])
        if rsi_v >= 55:
            score += 15
            signals["NIFTY RSI"] = f"{rsi_v:.1f} — Bullish ✅"
        elif rsi_v >= 45:
            score += 8
            signals["NIFTY RSI"] = f"{rsi_v:.1f} — Neutral 🟡"
        else:
            signals["NIFTY RSI"] = f"{rsi_v:.1f} — Bearish ❌"
        highs = df["high"].tail(20).values
        lows = df["low"].tail(20).values
        hh = all(highs[i] >= highs[i - 1] for i in range(1, len(highs)))
        hl = all(lows[i] >= lows[i - 1] for i in range(1, len(lows)))
        if hh and hl:
            score += 10
            signals["Structure"] = "HH + HL ✅ (uptrend)"
        elif hh or hl:
            score += 5
            signals["Structure"] = "Partial ✅"
        else:
            signals["Structure"] = "LL + LH ❌ (downtrend)"
        trend = "BULLISH" if score >= 65 else ("NEUTRAL" if score >= 40 else "BEARISH")
        return {
            "trend": trend,
            "score": score,
            "nifty_ltp": round(ltp, 2),
            "ok_to_trade": score >= 40,
            "details": signals,
            "rsi": round(rsi_v, 1),
            "pct5": round(pct5, 2),
        }
    except Exception as e:
        return {
            "trend": "UNKNOWN",
            "score": 50,
            "ok_to_trade": True,
            "details": {"Error": str(e)},
            "nifty_ltp": 0,
            "rsi": 50,
            "pct5": 0,
        }


def print_market_trend(mt, session):
    icon = TREND_ICON.get(mt["trend"], "⚪")
    sess = SESSION_LABEL.get(session, "")
    score = mt.get("score", 0)
    trend = mt.get("trend", "UNKNOWN")
    t_color = C.GRN if trend == "BULLISH" else (C.RED if trend == "BEARISH" else C.YLW)
    nifty_ltp = mt.get("nifty_ltp", 0)
    pct5 = mt.get("pct5", 0)
    rsi_v = mt.get("rsi", 50)
    print("\n" + _c("═" * _W, C.GRY))
    print(
        _c(
            f"  {icon} MARKET TREND — NIFTY 50  │  {sess}".ljust(_W),
            C.BG_DARK + C.BOLD + t_color,
        )
    )
    print(_c("═" * _W, C.GRY))
    print()
    print(
        f"  {_c('Trend Score', C.GRY)}  {_score_bar(score, 20)}  "
        f"{_c(f'{score}/100', C.BOLD + t_color)}  │  {_c(trend, C.BOLD + t_color)}  {icon}"
    )
    print(
        f"  {_c('NIFTY LTP  ', C.GRY)}  {_c(f'₹{nifty_ltp:,.2f}', C.BOLD + C.WHT)}  │  "
        f"5-Day: {_pct_color(pct5)}  │  RSI: {_c(f'{rsi_v:.1f}', C.CYN)}"
    )
    print()
    print(f"  {_c('Signal Breakdown:', C.BOLD)}")
    for k, v in mt.get("details", {}).items():
        ok = "✅" in v or "🚀" in v
        bad = "❌" in v
        col = C.GRN if ok else (C.RED if bad else C.YLW)
        print(f"    {_c(f'{k:<26}', C.GRY)}  {_c(v, col)}")
    print()
    if session in ("POSTMARKET", "WEEKEND"):
        print(f"  {_c('ℹ️  EOD prices. Best entry: tomorrow 10–11 AM.', C.YLW)}")
    if trend == "BEARISH":
        print(
            f"  {_c('⛔ BEARISH — scanner paused. Re-scan when NIFTY > EMA20 & EMA50.', C.RED + C.BOLD)}"
        )
    elif trend == "NEUTRAL":
        print(
            f"  {_c('⚠️  NEUTRAL — only A+ setups. Reduce position sizes by 50%.', C.YLW + C.BOLD)}"
        )
    else:
        print(
            f"  {_c('✅ BULLISH — conditions favourable for swing entries.', C.GRN + C.BOLD)}"
        )
    print(_c("═" * _W, C.GRY) + "\n")


# ═══════════════════════════════════════════════════════════════════════════
#  TELEGRAM
# ═══════════════════════════════════════════════════════════════════════════


def _tg_ok():
    return (
        bool(TELEGRAM_TOKEN)
        and "YOUR_BOT_TOKEN_HERE" not in TELEGRAM_TOKEN
        and bool(TELEGRAM_CHAT_ID)
        and "YOUR_CHAT_ID_HERE" not in TELEGRAM_CHAT_ID
    )


def send_telegram(msg, parse_mode="HTML"):
    if not _tg_ok():
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            data={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": msg,
                "parse_mode": parse_mode,
                "disable_web_page_preview": True,
            },
            timeout=10,
        )
        return r.status_code == 200
    except:
        return False


def alert_market_trend(mt, session):
    icon = TREND_ICON.get(mt["trend"], "⚪")
    sess = SESSION_LABEL.get(session, "")
    send_telegram(
        f"{icon} <b>NIFTY TREND: {mt['trend']}</b>  {sess}\n━━━━━━━━━━━━━━━━━━━━\n"
        f"NIFTY : ₹{mt.get('nifty_ltp',0):,.2f}  |  5d: {mt.get('pct5',0):+.2f}%\n"
        f"RSI   : {mt.get('rsi',0):.1f}  |  Score: {mt['score']}/100\n"
        f"⏰ {_now_ist('%d-%b %H:%M IST')}"
    )


def alert_bearish(mt):
    send_telegram(
        f"🔴 <b>BEARISH MARKET — SCANNER PAUSED</b>\n"
        f"NIFTY: ₹{mt.get('nifty_ltp',0):,.2f}  5d:{mt.get('pct5',0):+.2f}%\n"
        f"Score: {mt['score']}/100  ⚠️ Protect capital.\n"
        f"⏰ {_now_ist('%d-%b %H:%M IST')}"
    )


def send_scan_summary(results, market_trend, session, scan_num=None):
    buy = [r for r in results if r["score"] >= 70]
    watch = [r for r in results if 58 <= r["score"] < 70]
    near = [r for r in results if "NEAR" in r.get("supertrend", "")]
    icon = TREND_ICON.get(market_trend, "⚪")
    sess = SESSION_LABEL.get(session, "")
    label = f" #{scan_num}" if scan_num else ""
    msg = (
        f"📊 <b>SCAN{label} DONE</b>  {icon} {market_trend}  {sess}\n━━━━━━━━━━━━━━━━━━━━\n"
        f"🟢 BUY    : {len(buy)}\n🟡 WATCH  : {len(watch)}\n"
        f"🎯 Near ST: {len(near)}\n📋 Total  : {len(results)}\n"
    )
    if buy:
        msg += "\n<b>Top BUY picks:</b>\n"
        for s in sorted(buy, key=lambda x: x["score"], reverse=True)[:5]:
            msg += f"  {s['symbol']} ₹{s['ltp']:,.2f}  Score:{s['score']}  ST:{s['st_dist_str']}\n"
    msg += f"\n⏰ {_now_ist('%d-%b-%Y %H:%M IST')}"
    send_telegram(msg)


# ═══════════════════════════════════════════════════════════════════════════
#  STATE MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE) as f:
                return json.load(f)
        except:
            pass
    return {
        "buy_signals": {},
        "watch_signals": {},
        "alerted_buys": [],
        "alerted_buys_ts": {},
        "last_market_trend": None,
        "scan_count": 0,
    }


def save_state(state):
    try:
        with open(STATE_FILE, "w") as f:
            json.dump(state, f, indent=2, default=str)
    except:
        pass


def process_alerts(results, state, market_trend, session):
    cur_buys = {r["symbol"]: r for r in results if r["score"] >= 70}
    cur_watch = {r["symbol"]: r for r in results if 58 <= r["score"] < 70}
    now_ts = datetime.now().isoformat()
    cutoff_dt = datetime.now() - timedelta(days=ALERT_TTL_DAYS)
    ts_map = state.get("alerted_buys_ts", {})
    alerted = set()
    for sym in state.get("alerted_buys", []):
        last = ts_map.get(sym)
        if last:
            try:
                if datetime.fromisoformat(last) > cutoff_dt:
                    alerted.add(sym)
            except:
                alerted.add(sym)
        else:
            alerted.add(sym)
    new_buys = [s for sym, s in cur_buys.items() if sym not in alerted]
    upgrades = [
        (s, state.get("watch_signals", {}).get(sym, {}).get("grade", "B"))
        for sym, s in cur_buys.items()
        if sym in state.get("watch_signals", {})
        and state["watch_signals"][sym].get("grade") in ("B", "C")
        and s["grade"] in ("A", "A+")
        and sym not in [x["symbol"] for x in new_buys]
    ]
    alerted_now = []
    all_alerts = [(s, None) for s in new_buys] + [(s, og) for s, og in upgrades]
    if all_alerts:
        mt_icon = TREND_ICON.get(market_trend, "⚪")
        sess_note = " | 🌙 After Hours" if session == "POSTMARKET" else ""
        total = len(all_alerts)
        msg = (
            f"🚨 <b>{total} NEW SIGNAL{'S' if total>1 else ''} FOUND</b>  "
            f"{mt_icon} {market_trend}{sess_note}\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        )
        for stock, old_grade in all_alerts:
            sym = stock["symbol"]
            is_upgrade = old_grade is not None
            tag = (
                f"⬆️ UPGRADE {old_grade}→{stock['grade']}"
                if is_upgrade
                else f"{stock['grade']} {stock['signal']}"
            )
            msg += (
                f"\n{'⬆️' if is_upgrade else '🔔'} <b>{sym}</b>  {tag}\n"
                f"  💰 LTP   ₹{stock['ltp']:,.2f}  ({stock['change_pct']:+.2f}%)\n"
                f"  🎯 Score {stock['score']}/100  |  ST: {stock['st_dist_str']}\n"
                f"  📥 Entry ₹{stock['best_entry']:,.2f}  🛡 SL ₹{stock['stop_loss']:,.2f} (-{stock['sl_pct']:.1f}%)\n"
                f"  🎯 T1 ₹{stock['t1']:,.2f} (+{stock['t1_pct']:.1f}%)\n"
                f"  📐 P(Win):{stock.get('p_win',50):.0f}%  EV:{stock.get('ev_pct',0):+.1f}%\n"
                f"{'─'*33}\n"
            )
            alerted_now.append(sym)
        msg += f"\n⏰ {_now_ist('%d-%b-%Y %H:%M IST')}"
        send_telegram(msg)
    state["buy_signals"] = {
        s: {"grade": r["grade"], "score": r["score"]} for s, r in cur_buys.items()
    }
    state["watch_signals"] = {
        s: {"grade": r["grade"], "score": r["score"]} for s, r in cur_watch.items()
    }
    alerted |= set(alerted_now)
    state["alerted_buys"] = list(alerted)
    for sym in alerted_now:
        ts_map[sym] = now_ts
    state["alerted_buys_ts"] = ts_map
    state["last_market_trend"] = market_trend
    state["scan_count"] = state.get("scan_count", 0) + 1
    state["last_scan_time"] = now_ts
    return state, new_buys, upgrades


# ═══════════════════════════════════════════════════════════════════════════
#  NSE STOCK FETCHING
# ═══════════════════════════════════════════════════════════════════════════


def _nse_get(url):
    h = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
        "Referer": "https://www.nseindia.com/",
    }
    s = requests.Session()
    try:
        s.get("https://www.nseindia.com", headers=h, timeout=8)
        r = s.get(url, headers=h, timeout=10)
        if r.status_code == 200:
            return r.json()
    except:
        pass
    return None


def fetch_fo():
    d = _nse_get(
        "https://www.nseindia.com/api/equity-stockIndices?index=SECURITIES%20IN%20F%26O"
    )
    return [x["symbol"] for x in (d or {}).get("data", [])]


def fetch_idx(code):
    d = _nse_get(f"https://www.nseindia.com/api/equity-stockIndices?index={code}")
    return [
        x["symbol"]
        for x in (d or {}).get("data", [])
        if "symbol" in x and not x["symbol"].startswith("NIFTY")
    ]


def get_nse_stocks():
    print("\n" + "═" * 72)
    print("  FETCHING NSE STOCK UNIVERSE")
    print("═" * 72)
    pool = set()
    print("  📥 F&O stocks...", end=" ", flush=True)
    fo = fetch_fo()
    pool.update(fo)
    print(f"✓ {len(fo)}")
    time.sleep(0.5)
    indices = [
        ("NIFTY%20500", "NIFTY 500"),
        ("NIFTY%2050", "NIFTY 50"),
        ("NIFTY%20NEXT%2050", "NIFTY NEXT 50"),
        ("NIFTY%20MIDCAP%20100", "MIDCAP 100"),
        ("NIFTY%20BANK", "BANK NIFTY"),
        ("NIFTY%20IT", "IT"),
        ("NIFTY%20PHARMA", "PHARMA"),
        ("NIFTY%20AUTO", "AUTO"),
        ("NIFTY%20FMCG", "FMCG"),
        ("NIFTY%20METAL", "METAL"),
    ]
    for code, name in indices:
        syms = fetch_idx(code)
        if syms:
            pool.update(syms)
            print(f"  📥 {name:<18} ✓ {len(syms)}")
        time.sleep(0.3)
    clean = sorted(
        [
            s
            for s in pool
            if not any(x in s for x in ["NIFTY", "SENSEX", "INDIA VIX", "BANKEX"])
        ]
    )
    print(f"\n  ✅ Total unique stocks: {len(clean)}\n")
    return pd.DataFrame([{"symbol": s, "ticker": f"{s}.NS"} for s in clean])


# ═══════════════════════════════════════════════════════════════════════════
#  DATA FETCHING
# ═══════════════════════════════════════════════════════════════════════════

_NIFTY_CACHE = None
_NIFTY_LOCK = threading.Lock()
_SECTOR_MAP_CACHE = {}


def get_nifty_data():
    global _NIFTY_CACHE
    with _NIFTY_LOCK:
        if _NIFTY_CACHE is not None:
            return _NIFTY_CACHE
    try:
        df = yf.Ticker(NIFTY_TICKER).history(period="60d", interval="1d")
        if df.empty:
            return None
        df = df.reset_index()
        df.columns = [c.lower() for c in df.columns]
        with _NIFTY_LOCK:
            _NIFTY_CACHE = df
        return df
    except:
        return None


def reset_nifty_cache():
    global _NIFTY_CACHE, _SECTOR_MAP_CACHE
    with _NIFTY_LOCK:
        _NIFTY_CACHE = None
    _SECTOR_MAP_CACHE = {}


def get_data(ticker, session):
    try:
        obj = yf.Ticker(ticker)
        daily = obj.history(period="200d", interval="1d")
        if daily.empty or len(daily) < 30:
            return pd.DataFrame()
        daily = daily.reset_index()
        daily.columns = [c.lower() for c in daily.columns]
        if "date" in daily.columns:
            daily["date"] = pd.to_datetime(daily["date"]).dt.tz_localize(None)
        if session == "MARKET":
            try:
                intra = obj.history(period="1d", interval="1m")
                if not intra.empty:
                    last_daily_date = pd.to_datetime(daily["date"].iloc[-1]).date()
                    if last_daily_date < datetime.now().date():
                        live = {
                            "date": datetime.now().replace(
                                hour=0, minute=0, second=0, microsecond=0
                            ),
                            "open": float(intra["Open"].iloc[0]),
                            "high": float(intra["High"].max()),
                            "low": float(intra["Low"].min()),
                            "close": float(intra["Close"].iloc[-1]),
                            "volume": int(intra["Volume"].sum()),
                        }
                        row = pd.DataFrame([live])
                        for col in daily.columns:
                            if col not in row.columns:
                                row[col] = 0
                        daily = pd.concat(
                            [daily, row[daily.columns]], ignore_index=True
                        )
            except:
                pass
        return daily
    except:
        return pd.DataFrame()


def build_quote(df, session):
    if df.empty or len(df) < 3:
        return None
    try:
        last = df.iloc[-1]
        prev = df.iloc[-2]
        return {
            "ltp": float(last["close"]),
            "change_pct": (
                (float(last["close"]) - float(prev["close"])) / float(prev["close"])
            )
            * 100,
            "volume_today": float(last["volume"]),
            "session": session,
        }
    except:
        return None


# ═══════════════════════════════════════════════════════════════════════════
#  INDICATORS
# ═══════════════════════════════════════════════════════════════════════════


def _atr(df, p=14):
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(
        axis=1
    )
    return _ema(tr, p)


def calc_rsi(close, p=14):
    if len(close) < p + 1:
        return 50.0
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / p, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / p, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-9)  # numerical stability — no NaN spikes
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return float(val) if not pd.isna(val) else 50.0


def calc_supertrend(df, p=10, m=3):
    if len(df) < p + 5:
        return (
            pd.Series(dtype=float),
            pd.Series(dtype=int),
            float("nan"),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
        )
    hl2 = (df["high"] + df["low"]) / 2
    _tr = pd.concat(
        [
            (df["high"] - df["low"]),
            (df["high"] - df["close"].shift()).abs(),
            (df["low"] - df["close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atrv = _ema(_tr, p)
    up_arr = (hl2 + m * atrv).values.astype(float)
    lo_arr = (hl2 - m * atrv).values.astype(float)
    cl_arr = df["close"].values.astype(float)
    n = len(cl_arr)
    fu_arr = up_arr.copy()
    fl_arr = lo_arr.copy()
    for i in range(1, n):
        cp = cl_arr[i - 1]
        fu_arr[i] = (
            up_arr[i]
            if (up_arr[i] < fu_arr[i - 1] or cp > fu_arr[i - 1])
            else fu_arr[i - 1]
        )
        fl_arr[i] = (
            lo_arr[i]
            if (lo_arr[i] > fl_arr[i - 1] or cp < fl_arr[i - 1])
            else fl_arr[i - 1]
        )
    st_arr = np.full(n, np.nan)
    dir_arr = np.zeros(n, dtype=int)
    st_arr[0] = fu_arr[0]
    dir_arr[0] = -1
    for i in range(1, n):
        c = cl_arr[i]
        if st_arr[i - 1] == fu_arr[i - 1]:
            if c <= fu_arr[i]:
                st_arr[i] = fu_arr[i]
                dir_arr[i] = -1
            else:
                st_arr[i] = fl_arr[i]
                dir_arr[i] = 1
        else:
            if c >= fl_arr[i]:
                st_arr[i] = fl_arr[i]
                dir_arr[i] = 1
            else:
                st_arr[i] = fu_arr[i]
                dir_arr[i] = -1
    st = pd.Series(st_arr, index=df.index)
    dir_ = pd.Series(dir_arr, index=df.index)
    fu = pd.Series(fu_arr, index=df.index)
    fl = pd.Series(fl_arr, index=df.index)
    last_close = float(cl_arr[-1])
    last_dir = int(dir_arr[-1])
    last_fu = float(fu_arr[-1])
    last_fl = float(fl_arr[-1])
    if last_dir == -1 and last_fu != 0 and not np.isnan(last_fu):
        raw_dist = abs((last_close - last_fu) / last_fu) * 100.0
    elif last_dir == 1 and last_fl != 0 and not np.isnan(last_fl):
        raw_dist = abs((last_close - last_fl) / last_fl) * 100.0
    else:
        raw_dist = 0.0
    return st, dir_, raw_dist, fu, fl


def calc_macd(close):
    ml = _ema(close, 12) - _ema(close, 26)
    sl = _ema(ml, 9)
    return ml, sl, ml - sl


def calc_adx(df, p=14):
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(
        axis=1
    )
    dp = h.diff().clip(lower=0)
    dm = (-l.diff()).clip(lower=0)
    dp = dp.where(dp > dm, 0)
    dm = dm.where(dm > dp, 0)
    a = 1 / p
    trs = tr.ewm(alpha=a, adjust=False).mean()
    dip = 100 * dp.ewm(alpha=a, adjust=False).mean() / trs.replace(0, np.nan)
    dim = 100 * dm.ewm(alpha=a, adjust=False).mean() / trs.replace(0, np.nan)
    v = (
        (100 * (dip - dim).abs() / (dip + dim).replace(0, np.nan))
        .ewm(alpha=a, adjust=False)
        .mean()
        .iloc[-1]
    )
    return float(v) if not pd.isna(v) else 0.0


def calc_candlestick(df):
    if len(df) < 3:
        return "NONE", 0
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    o1, h1, l1, c1 = o[-3], h[-3], l[-3], c[-3]
    o2, h2, l2, c2 = o[-2], h[-2], l[-2], c[-2]
    o3, h3, l3, c3 = o[-1], h[-1], l[-1], c[-1]
    body3 = abs(c3 - o3)
    rng3 = h3 - l3
    body2 = abs(c2 - o2)
    rng2 = h2 - l2 if h2 > l2 else 0.001
    upper3 = h3 - max(o3, c3)
    lower3 = min(o3, c3) - l3
    if c2 < o2 and c3 > o3 and c3 >= o2 and o3 <= c2 and body3 > body2:
        return "BULL ENGULFING 🕯️", 10
    if (
        lower3 >= 2 * body3
        and upper3 <= 0.3 * body3
        and rng3 > 0
        and lower3 / rng3 >= 0.55
    ):
        return "HAMMER 🔨", 8
    if c1 < o1 and body2 < 0.3 * rng2 and c3 > o3 and c3 > (o1 + c1) / 2:
        return "MORNING STAR ⭐", 9
    if lower3 >= 2.5 * body3 and body3 > 0 and upper3 < 0.5 * body3 and c3 > o3:
        return "PIN BAR 📌", 7
    if body3 < 0.1 * rng3 and rng3 > 0 and lower3 > upper3 and c2 < o2:
        return "DOJI REVERSAL ✴️", 5
    if c3 > o3 and body3 > 0.6 * rng3 and c3 > c2 and c3 > c1:
        return "STRONG BULL 💪", 4
    return "NEUTRAL ⬜", 0


def calc_52w(df):
    if len(df) < 50:
        return {
            "flag": "INSUFFICIENT",
            "near_52h": False,
            "near_52l": False,
            "pct_from_52h": 0,
        }
    w52 = df.tail(252) if len(df) >= 252 else df
    h52 = float(w52["high"].max())
    l52 = float(w52["low"].min())
    ltp = float(df["close"].iloc[-1])
    pct_from_high = ((ltp - h52) / h52) * 100
    pct_from_low = ((ltp - l52) / l52) * 100
    near_high = pct_from_high >= -5.0
    near_low = pct_from_low <= 10.0
    flag = (
        "NEAR 52W HIGH 🔝"
        if near_high
        else ("NEAR 52W LOW ⚠️" if near_low else "MID RANGE ✅")
    )
    return {
        "flag": flag,
        "near_52h": near_high,
        "near_52l": near_low,
        "pct_from_52h": round(pct_from_high, 1),
        "h52": round(h52, 2),
        "l52": round(l52, 2),
    }


def calc_gap(df):
    if len(df) < 2:
        return 0.0, "NO GAP"
    prev_close = float(df["close"].iloc[-2])
    today_open = float(df["open"].iloc[-1])
    gap_pct = ((today_open - prev_close) / prev_close) * 100
    if gap_pct > 2.0:
        label = f"GAP UP +{gap_pct:.1f}% ⚠️"
    elif gap_pct < -2.0:
        label = f"GAP DOWN {gap_pct:.1f}% ❌"
    else:
        label = f"NO GAP ({gap_pct:+.1f}%)"
    return round(gap_pct, 2), label


def calc_red_candles(df):
    if len(df) < 3:
        return 0, 0
    count = 0
    for i in range(len(df) - 1, max(len(df) - 7, 0), -1):
        if float(df["close"].iloc[i]) < float(df["open"].iloc[i]):
            count += 1
        else:
            break
    penalty = 10 if count >= 5 else (6 if count >= 3 else (2 if count == 2 else 0))
    return count, penalty


def calc_weekly_trend(df):
    if len(df) < 30:
        return True, "INSUFFICIENT"
    df2 = df.copy()
    if not isinstance(df2.index, pd.DatetimeIndex):
        df2 = df2.set_index(pd.date_range("2020-01-01", periods=len(df2), freq="B"))
    weekly = df2["close"].resample("W").last().dropna()
    if len(weekly) < 5:
        return True, "INSUFFICIENT"
    w_ema20 = _ema(weekly, 20).iloc[-1]
    w_close = float(weekly.iloc[-1])
    if w_close > w_ema20:
        return True, f"ABOVE W-EMA20 ✅ ({w_close:.0f}>{w_ema20:.0f})"
    else:
        return False, f"BELOW W-EMA20 ❌ ({w_close:.0f}<{w_ema20:.0f})"


def calc_obv_trend(df):
    if len(df) < 20:
        return True, "NEUTRAL"
    close = df["close"]
    vol = df["volume"]
    direction = close.diff().apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    obv = (direction * vol).cumsum()
    obv_recent = float(obv.iloc[-10:].mean())
    obv_prior = float(obv.iloc[-20:-10].mean())
    price_recent = float(close.iloc[-10:].mean())
    price_prior = float(close.iloc[-20:-10].mean())
    price_up = price_recent > price_prior
    obv_up = obv_recent > obv_prior
    if price_up and obv_up:
        return True, "OBV CONFIRM ✅"
    if price_up and not obv_up:
        return False, "OBV DIVERGE ⚠️"
    return True, "OBV NEUTRAL 🟡"


# ═══════════════════════════════════════════════════════════════════════════
#  v3.7-FIX-B: VOLUME MOMENTUM ENGINE
#  Replaces the single vol_ratio scalar with a 4-component analysis:
#    1. vol_trend_pct  — 5-bar linear slope of volume / mean vol (%)
#    2. bull_confirm   — bars in last 5 where price UP and vol UP
#    3. bear_confirm   — bars in last 5 where price DOWN and vol DOWN
#    4. surge_streak   — consecutive bars above 20d average volume
# ═══════════════════════════════════════════════════════════════════════════


def calc_volume_momentum(df):
    """
    v3.7-FIX-B: Multi-component volume momentum analysis.

    Returns dict with:
      vol_trend_pct   : float  — 5-bar vol slope normalised by mean (% per bar)
      bull_confirm    : int    — 0..5 bars where price ↑ AND vol ↑
      bear_confirm    : int    — 0..5 bars where price ↓ AND vol ↓
      surge_streak    : int    — consecutive above-avg-volume bars (most recent)
      vol_diverge     : bool   — price rising but vol falling (bearish divergence)
      vol_label       : str    — human-readable summary
      vol_score       : int    — contribution points (0–15) for Block 3
    """
    try:
        if len(df) < 10:
            return {
                "vol_trend_pct": 0.0,
                "bull_confirm": 0,
                "bear_confirm": 0,
                "surge_streak": 0,
                "vol_diverge": False,
                "vol_label": "VOL N/A",
                "vol_score": 0,
            }

        vol = df["volume"].values.astype(float)
        close = df["close"].values.astype(float)

        # ── 1. Volume trend: linear slope over last 5 bars ──────────────
        v5 = vol[-5:]
        x = np.arange(5, dtype=float)
        mean_v5 = v5.mean()
        if mean_v5 > 0:
            slope_raw = np.polyfit(x, v5, 1)[0]  # raw shares/bar
            vol_trend_pct = (slope_raw / mean_v5) * 100  # normalised %/bar
        else:
            vol_trend_pct = 0.0

        # ── 2. Price-volume confirmation (last 5 complete bars) ─────────
        price_chg = np.diff(close[-6:])  # 5 price changes
        vol_chg = np.diff(vol[-6:])  # 5 vol changes
        bull_confirm = int(
            sum(1 for p, v in zip(price_chg, vol_chg) if p > 0 and v > 0)
        )
        bear_confirm = int(
            sum(1 for p, v in zip(price_chg, vol_chg) if p < 0 and v < 0)
        )

        # ── 3. Surge streak: consecutive bars above 20d avg ─────────────
        avg20 = (
            float(df["volume"].iloc[-21:-1].mean())
            if len(df) >= 21
            else float(df["volume"].mean())
        )
        streak = 0
        for v in reversed(vol[:-1]):  # exclude today's partial bar
            if avg20 > 0 and v > avg20:
                streak += 1
            else:
                break

        # ── 4. Divergence flag ──────────────────────────────────────────
        price_5d_up = (close[-1] > close[-6]) if len(close) >= 6 else False
        vol_diverge = price_5d_up and (vol_trend_pct < -5.0)

        # ── 5. Score (0–15) ─────────────────────────────────────────────
        score = 0

        # Volume trend component (0–5)
        if vol_trend_pct > 15:
            score += 5
        elif vol_trend_pct > 8:
            score += 4
        elif vol_trend_pct > 3:
            score += 3
        elif vol_trend_pct > 0:
            score += 2
        elif vol_trend_pct < -10:
            score -= 2

        # Price-vol confirmation component (0–6)
        if bull_confirm >= 4:
            score += 6
        elif bull_confirm == 3:
            score += 4
        elif bull_confirm == 2:
            score += 2
        elif bear_confirm >= 4:
            score -= 4

        # Streak component (0–4)
        if streak >= 5:
            score += 4
        elif streak >= 3:
            score += 3
        elif streak >= 2:
            score += 2
        elif streak >= 1:
            score += 1

        # Divergence penalty
        if vol_diverge:
            score -= 4

        score = max(0, min(score, 15))

        # ── 6. Label ────────────────────────────────────────────────────
        if vol_diverge:
            vol_label = f"DIVERGE ⚠️ (price↑ vol↓ trend {vol_trend_pct:+.1f}%/bar)"
        elif vol_trend_pct > 8 and bull_confirm >= 3:
            vol_label = f"TRENDING UP 🚀 (+{vol_trend_pct:.1f}%/bar, {bull_confirm}/5 confirm, {streak}d streak)"
        elif vol_trend_pct > 3 and bull_confirm >= 2:
            vol_label = (
                f"EXPANDING ✅ (+{vol_trend_pct:.1f}%/bar, {bull_confirm}/5 confirm)"
            )
        elif streak >= 3:
            vol_label = (
                f"ACCUMULATING ✅ ({streak}d above avg, {bull_confirm}/5 confirm)"
            )
        elif bull_confirm >= 3:
            vol_label = f"PRICE-VOL CONFIRM ✅ ({bull_confirm}/5 bars)"
        elif vol_trend_pct < -5:
            vol_label = f"CONTRACTING ❌ ({vol_trend_pct:+.1f}%/bar)"
        else:
            vol_label = (
                f"NEUTRAL 🟡 ({vol_trend_pct:+.1f}%/bar, {bull_confirm}/5 confirm)"
            )

        # Truncate label to 70 chars to prevent column overflow
        if len(vol_label) > 70:
            vol_label = vol_label[:67] + "..."

        return {
            "vol_trend_pct": round(vol_trend_pct, 2),
            "bull_confirm": bull_confirm,
            "bear_confirm": bear_confirm,
            "surge_streak": streak,
            "vol_diverge": vol_diverge,
            "vol_label": vol_label,
            "vol_score": score,
        }

    except Exception:
        return {
            "vol_trend_pct": 0.0,
            "bull_confirm": 0,
            "bear_confirm": 0,
            "surge_streak": 0,
            "vol_diverge": False,
            "vol_label": "VOL N/A",
            "vol_score": 0,
        }


# ═══════════════════════════════════════════════════════════════════════════
#  SECTOR / COMPANY METADATA
# ═══════════════════════════════════════════════════════════════════════════

_YF_SECTOR_MAP = {
    "Technology": "IT",
    "Financial Services": "FINANCE",
    "Healthcare": "PHARMA",
    "Consumer Cyclical": "CONSUMER",
    "Consumer Defensive": "FMCG",
    "Industrials": "CAPGOODS",
    "Basic Materials": "METAL",
    "Energy": "ENERGY",
    "Communication Services": "TELECOM",
    "Real Estate": "REALTY",
    "Utilities": "ENERGY",
}
_FS_SUBTYPE_KEYWORDS = {
    "BANK": ["bank", "banking"],
    "INSURANCE": ["life insurance", "general insurance", "insur", "reinsur"],
    "FINANCE": [
        "finance",
        "financial",
        "lending",
        "credit",
        "capital",
        "asset management",
        "mutual fund",
        "amc",
        "securities",
        "broking",
    ],
}
_BASIC_MATERIALS_CHEM_KEYWORDS = [
    "chemical",
    "chemicals",
    "pharma intermediate",
    "agrochemical",
    "dye",
    "pigment",
    "specialty",
    "speciality",
    "fertilizer",
    "fertiliser",
    "petrochemical",
    "polymer",
    "resin",
    "adhesive",
    "coatings",
    "paint",
    "ink",
    "rubber",
    "fluoro",
    "fluorine",
    "nitro",
    "benzene",
    "toluene",
    "chlor",
    "amine",
    "acid",
    "oxide",
]
_INDUSTRIALS_CONSUMER_KEYWORDS = [
    "air condition",
    "refrigerator",
    "refrigeration",
    "air cooler",
    "home appliance",
    "consumer durable",
    "cooling",
    "voltas",
    "blue star",
    "whirlpool",
    "daikin",
    "carrier",
]


def _init_meta_db():
    conn = sqlite3.connect(META_DB_FILE)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS stock_meta (
        symbol TEXT PRIMARY KEY, ticker TEXT NOT NULL,
        sector TEXT NOT NULL DEFAULT 'OTHER',
        company_name TEXT NOT NULL DEFAULT '', last_updated TEXT NOT NULL)"""
    )
    conn.commit()
    conn.close()


def _fetch_meta_from_yf(ticker_str, symbol):
    try:
        info = yf.Ticker(ticker_str).info
        yf_sector = info.get("sector", "") or ""
        company_name = (info.get("longName") or info.get("shortName") or symbol).strip()
        industry = (info.get("industry", "") or "").lower()
        sector = _YF_SECTOR_MAP.get(yf_sector, "OTHER")
        if yf_sector == "Financial Services":
            name_lower = company_name.lower()
            for sub, kws in _FS_SUBTYPE_KEYWORDS.items():
                if any(k in name_lower for k in kws):
                    sector = sub
                    break
            else:
                sector = "FINANCE"
        elif yf_sector == "Basic Materials":
            name_lower = company_name.lower()
            sector = (
                "CHEM"
                if any(k in name_lower for k in _BASIC_MATERIALS_CHEM_KEYWORDS)
                or any(k in industry for k in ["chemical", "specialty", "agrochemical"])
                else "METAL"
            )
        elif yf_sector == "Industrials":
            name_lower = company_name.lower()
            sector = (
                "CONSUMER"
                if any(k in name_lower for k in _INDUSTRIALS_CONSUMER_KEYWORDS)
                or any(
                    k in industry
                    for k in ["air condition", "home appliance", "cooling"]
                )
                else "CAPGOODS"
            )
        return sector, company_name
    except:
        return "OTHER", symbol


def _load_db_meta(symbols):
    if not symbols:
        return {}
    cutoff = (datetime.now() - timedelta(days=META_CACHE_DAYS)).strftime("%Y-%m-%d")
    result = {}
    try:
        conn = sqlite3.connect(META_DB_FILE)
        phs = ",".join("?" * len(symbols))
        rows = conn.execute(
            f"SELECT symbol,sector,company_name,last_updated FROM stock_meta WHERE symbol IN ({phs})",
            list(symbols),
        ).fetchall()
        conn.close()
        for sym, sec, name, updated in rows:
            result[sym] = {
                "sector": sec,
                "company_name": name,
                "stale": updated < cutoff,
            }
    except:
        pass
    return result


def _save_db_meta(rows):
    if not rows:
        return
    now_str = _now_ist("%Y-%m-%d")
    try:
        conn = sqlite3.connect(META_DB_FILE)
        conn.executemany(
            "INSERT OR REPLACE INTO stock_meta (symbol,ticker,sector,company_name,last_updated) VALUES (?,?,?,?,?)",
            [(sym, tkr, sec, name, now_str) for sym, tkr, sec, name in rows],
        )
        conn.commit()
        conn.close()
    except:
        pass


def init_sector_cache(stocks_df):
    global _SECTOR_MAP_CACHE
    _SECTOR_MAP_CACHE = {}
    _init_meta_db()
    symbols = list(stocks_df["symbol"].unique())
    tickers = dict(zip(stocks_df["symbol"], stocks_df["ticker"]))
    db_data = _load_db_meta(symbols)
    need_fetch = [
        (sym, tickers.get(sym, sym + ".NS"))
        for sym in symbols
        if sym not in db_data or db_data[sym]["stale"]
    ]
    fresh_rows = []
    if need_fetch:
        print(f"  🔄 Fetching meta for {len(need_fetch)} stocks...")
        done = 0

        def _fetch_one(args):
            nonlocal done
            sym, tkr = args
            sec, name = _fetch_meta_from_yf(tkr, sym)
            done += 1
            if done % 50 == 0 or done == len(need_fetch):
                print(
                    f"     [{done:>3}/{len(need_fetch)}] meta fetched",
                    end="\r",
                    flush=True,
                )
            return sym, tkr, sec, name

        with ThreadPoolExecutor(max_workers=20) as ex:
            for r in ex.map(_fetch_one, need_fetch):
                fresh_rows.append(r)
        if fresh_rows:
            print()
        _save_db_meta(fresh_rows)
    for sym, tkr, sec, name in fresh_rows:
        _SECTOR_MAP_CACHE[sym] = {"sector": sec, "company_name": name}
    for sym, data in db_data.items():
        if sym not in _SECTOR_MAP_CACHE:
            _SECTOR_MAP_CACHE[sym] = {
                "sector": data["sector"],
                "company_name": data["company_name"],
            }
    return _SECTOR_MAP_CACHE


def get_sector(symbol):
    return _SECTOR_MAP_CACHE.get(symbol, {}).get("sector", "OTHER")


def get_company_name(symbol):
    cached = _SECTOR_MAP_CACHE.get(symbol, {}).get("company_name", "")
    return cached if cached else symbol


# ═══════════════════════════════════════════════════════════════════════════
#  ADVANCED INDICATORS
# ═══════════════════════════════════════════════════════════════════════════


@safe_indicator((1.0, "RS N/A ⚪"))
def calc_relative_strength(df, nifty_df, period=20):
    if nifty_df is None or nifty_df.empty or len(df) < period or len(nifty_df) < period:
        return 1.0, "RS N/A ⚪"
    stock_ret = float(df["close"].iloc[-1]) / float(df["close"].iloc[-period]) - 1
    nifty_ret = (
        float(nifty_df["close"].iloc[-1]) / float(nifty_df["close"].iloc[-period]) - 1
    )
    if nifty_ret == 0:
        return 1.0, "RS N/A ⚪"
    rs = (1 + stock_ret) / (1 + nifty_ret)
    if rs >= 1.10:
        label = f"RS {rs:.2f} — VERY STRONG 🚀"
    elif rs >= 1.05:
        label = f"RS {rs:.2f} — STRONG ✅"
    elif rs >= 1.02:
        label = f"RS {rs:.2f} — OUTPERFORM ✅"
    elif rs >= 0.98:
        label = f"RS {rs:.2f} — IN LINE 🟡"
    elif rs >= 0.95:
        label = f"RS {rs:.2f} — WEAK ⚠️"
    else:
        label = f"RS {rs:.2f} — UNDERPERFORM ❌"
    return round(rs, 3), label


@safe_indicator((float("nan"), "VWAP N/A"))
def calc_vwap(df):
    if len(df) < 2:
        return float("nan"), "VWAP N/A"
    tp = (df["high"] + df["low"] + df["close"]) / 3
    vol = df["volume"].replace(0, np.nan)
    cumtp = (tp * vol).rolling(20).sum()
    cumvol = vol.rolling(20).sum()
    vwap_series = cumtp / cumvol
    vwap = float(vwap_series.iloc[-1])
    ltp = float(df["close"].iloc[-1])
    if np.isnan(vwap) or vwap <= 0:
        return float("nan"), "VWAP N/A"
    pct = ((ltp - vwap) / vwap) * 100
    if pct > 1.0:
        label = f"ABOVE VWAP +{pct:.1f}% ✅"
    elif pct > 0.0:
        label = f"ABOVE VWAP +{pct:.1f}% 🟡"
    elif pct > -1.0:
        label = f"BELOW VWAP {pct:.1f}% ⚠️"
    else:
        label = f"BELOW VWAP {pct:.1f}% ❌"
    return round(vwap, 2), label


def calc_sr_quality(df, ltp):
    try:
        if len(df) < 30:
            return ltp * 0.95, 0, "SR N/A"
        lows = df["low"].values
        tolerance = ltp * 0.02
        support_touches = {}
        for i in range(2, len(lows) - 2):
            lo = lows[i]
            if (
                lo < lows[i - 1]
                and lo < lows[i - 2]
                and lo < lows[i + 1]
                and lo < lows[i + 2]
            ):
                if ltp * 0.70 < lo < ltp * 1.05:
                    key = round(lo / tolerance) * tolerance
                    support_touches[key] = support_touches.get(key, 0) + 1
        if not support_touches:
            return ltp * 0.95, 2, "SUPPORT WEAK ⚠️"
        best_sup = max(
            ((lvl, cnt) for lvl, cnt in support_touches.items() if lvl < ltp),
            key=lambda x: x[1],
            default=(ltp * 0.95, 1),
        )
        level, touches = best_sup
        if touches >= 4:
            score = 10
            label = f"SR STRONG ×{touches} ✅"
        elif touches >= 3:
            score = 7
            label = f"SR TESTED ×{touches} ✅"
        elif touches >= 2:
            score = 4
            label = f"SR FORMING ×{touches} 🟡"
        else:
            score = 1
            label = f"SR WEAK ×{touches} ⚠️"
        return round(level, 2), score, label
    except:
        return ltp * 0.95, 0, "SR N/A"


@safe_indicator((0.5, "TREND N/A"))
def calc_trend_consistency(close, period=20):
    if len(close) < period:
        return 0.5, "TREND N/A"
    y = np.log(close.iloc[-period:].values.astype(float))
    x = np.arange(len(y))
    xm, ym = x.mean(), y.mean()
    ss_tot = ((y - ym) ** 2).sum()
    slope = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
    ss_res = (y - (ym + slope * (x - xm))) ** 2
    r2 = max(0.0, 1 - ss_res.sum() / ss_tot) if ss_tot > 0 else 0.0
    trending_up = slope > 0
    if r2 >= 0.85 and trending_up:
        label = f"R²={r2:.2f} CLEAN UPTREND 🚀"
    elif r2 >= 0.70 and trending_up:
        label = f"R²={r2:.2f} STEADY RISE ✅"
    elif r2 >= 0.50 and trending_up:
        label = f"R²={r2:.2f} MODERATE ✅"
    elif r2 >= 0.30:
        label = f"R²={r2:.2f} CHOPPY 🟡"
    else:
        label = f"R²={r2:.2f} SIDEWAYS ⚠️"
    return round(r2, 3), label


@safe_indicator((50.0, 50.0, "STOCH RSI N/A"))
def calc_stoch_rsi(close, rsi_period=14, stoch_period=14, smooth_k=3, smooth_d=3):
    if len(close) < rsi_period + stoch_period + smooth_k + 5:
        return 50.0, 50.0, "STOCH RSI N/A"
    d = close.diff()
    gain = _ema(d.clip(lower=0), rsi_period)
    loss = _ema(-d.clip(upper=0), rsi_period)
    rsi_series = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).dropna()
    if len(rsi_series) < stoch_period:
        return 50.0, 50.0, "STOCH RSI N/A"
    rsi_min = rsi_series.rolling(stoch_period).min()
    rsi_max = rsi_series.rolling(stoch_period).max()
    denom = (rsi_max - rsi_min).replace(0, np.nan)
    stoch_k_raw = 100 * (rsi_series - rsi_min) / denom
    stoch_k_sm = _ema(stoch_k_raw, smooth_k)
    stoch_d_sm = _ema(stoch_k_sm, smooth_d)
    k = float(stoch_k_sm.iloc[-1]) if not pd.isna(stoch_k_sm.iloc[-1]) else 50.0
    d_val = float(stoch_d_sm.iloc[-1]) if not pd.isna(stoch_d_sm.iloc[-1]) else 50.0
    k_prev = float(stoch_k_sm.iloc[-2]) if len(stoch_k_sm) >= 2 else k
    d_prev = float(stoch_d_sm.iloc[-2]) if len(stoch_d_sm) >= 2 else d_val
    bull_cross = k > d_val and k_prev <= d_prev
    if k < 20 and bull_cross:
        label = "STOCH OVERSOLD CROSS 🚀"
    elif k < 20:
        label = f"STOCH OVERSOLD {k:.0f} 🟡"
    elif k > 80:
        label = f"STOCH OVERBOUGHT {k:.0f} ⚠️"
    elif bull_cross:
        label = f"STOCH BULL CROSS {k:.0f} ✅"
    elif k > d_val:
        label = f"STOCH BULLISH {k:.0f} ✅"
    else:
        label = f"STOCH BEARISH {k:.0f} ❌"
    return round(k, 1), round(d_val, 1), label


@safe_indicator((0.0, 0.0, "ROC N/A"))
def calc_roc(close, period_short=10, period_long=20):
    if len(close) < period_long + 1:
        return 0.0, 0.0, "ROC N/A"
    ltp = float(close.iloc[-1])
    roc10 = (
        (ltp - float(close.iloc[-period_short - 1]))
        / float(close.iloc[-period_short - 1])
    ) * 100
    roc20 = (
        (ltp - float(close.iloc[-period_long - 1]))
        / float(close.iloc[-period_long - 1])
    ) * 100
    if roc10 > 5 and roc20 > 8:
        label = f"ROC STRONG MOMENTUM 🚀 ({roc10:+.1f}%/{roc20:+.1f}%)"
    elif roc10 > 2 and roc20 > 3:
        label = f"ROC BULLISH ✅ ({roc10:+.1f}%/{roc20:+.1f}%)"
    elif roc10 > 0 and roc20 > 0:
        label = f"ROC MILD ✅ ({roc10:+.1f}%/{roc20:+.1f}%)"
    elif roc10 < 0 and roc20 < 0:
        label = f"ROC BEARISH ❌ ({roc10:+.1f}%/{roc20:+.1f}%)"
    else:
        label = f"ROC MIXED 🟡 ({roc10:+.1f}%/{roc20:+.1f}%)"
    return round(roc10, 2), round(roc20, 2), label


def calc_breakout(df, ltp):
    try:
        if len(df) < 25:
            return False, "BREAKOUT N/A"
        high_20 = float(df["high"].iloc[-21:-1].max())
        high_50 = float(df["high"].iloc[-51:-1].max()) if len(df) >= 51 else high_20
        vol_today = float(df["volume"].iloc[-1])
        vol_avg = float(df["volume"].iloc[-21:-1].mean())
        vol_surge = vol_today > vol_avg * 1.5
        broke_20 = ltp > high_20
        broke_50 = ltp > high_50
        if broke_50 and vol_surge:
            return True, f"50D BREAKOUT 🚀 (vol {vol_today/vol_avg:.1f}×)"
        elif broke_20 and vol_surge:
            return True, f"20D BREAKOUT ⚡ (vol {vol_today/vol_avg:.1f}×)"
        elif broke_20:
            return False, f"BREAKOUT NO VOL ⚠️ (vol {vol_today/vol_avg:.1f}×)"
        else:
            pct_to_20 = ((high_20 - ltp) / ltp) * 100
            return False, f"NO BREAKOUT (₹{high_20:.0f} = {pct_to_20:.1f}% away)"
    except:
        return False, "BREAKOUT N/A"


@safe_indicator((0.5, "BODY N/A"))
def calc_candle_body_quality(df, period=10):
    if len(df) < period:
        return 0.5, "BODY N/A"
    recent = df.tail(period)
    bodies = (recent["close"] - recent["open"]).abs()
    ranges = (recent["high"] - recent["low"]).replace(0, np.nan)
    ratio = float((bodies / ranges).mean())
    if np.isnan(ratio):
        return 0.5, "BODY N/A"
    if ratio >= 0.65:
        label = f"CONVICTION {ratio:.2f} ✅"
    elif ratio >= 0.50:
        label = f"MODERATE {ratio:.2f} 🟡"
    elif ratio >= 0.35:
        label = f"WEAK {ratio:.2f} ⚠️"
    else:
        label = f"INDECISION {ratio:.2f} ❌"
    return round(ratio, 3), label


def calc_bb(close, p=20):
    if len(close) < 5:
        return 0.5
    sma = _ema(close, p)
    win = max(min(p, len(close) // 2), 2)
    sig = close.rolling(win).std().fillna(close.std())
    up = sma + 2 * sig
    lo = sma - 2 * sig
    denom = (up - lo).replace(0, np.nan)
    pb = (close - lo) / denom
    pv = pb.iloc[-1]
    return float(np.clip(pv, -0.5, 1.5)) if not pd.isna(pv) else 0.5


# ═══════════════════════════════════════════════════════════════════════════
#  NEWS ANALYSIS ENGINE
# ═══════════════════════════════════════════════════════════════════════════

NEWS_KEYWORDS = [
    (r"profit.{0,20}(surge|jump|rise|soar|beat|record)", +28, "EARNINGS"),
    (r"(record|highest).{0,20}profit", +25, "EARNINGS"),
    (r"net profit.{0,10}(up|rise|grow|jump)", +22, "EARNINGS"),
    (r"revenue.{0,20}(beat|exceed|surpass|record)", +20, "EARNINGS"),
    (r"(result|earnings).{0,20}beat", +22, "EARNINGS"),
    (r"guidance.{0,15}(raised|upgraded|increased)", +18, "EARNINGS"),
    (r"ebitda.{0,20}(grow|rise|expand|beat)", +15, "EARNINGS"),
    (r"margin.{0,20}(expand|improve|widen)", +15, "EARNINGS"),
    (r"profit.{0,20}(fall|drop|decline|miss|disappoint)", -25, "EARNINGS"),
    (r"net loss", -28, "EARNINGS"),
    (r"revenue.{0,20}(miss|disappoint|decline|fall)", -20, "EARNINGS"),
    (r"guidance.{0,15}(cut|lower|reduce|withdraw)", -22, "EARNINGS"),
    (r"margin.{0,20}(compress|squeeze|shrink)", -18, "EARNINGS"),
    (r"buyback", +20, "CORPORATE"),
    (r"dividend.{0,15}(special|increase|higher)", +15, "CORPORATE"),
    (r"bonus share", +12, "CORPORATE"),
    (r"stock split", +10, "CORPORATE"),
    (r"(acquire|acquisition|takeover|merger)", +12, "CORPORATE"),
    (r"strategic.{0,15}(partner|deal|alliance)", +10, "CORPORATE"),
    (r"demerger|spin.?off", +10, "CORPORATE"),
    (r"(rights issue|QIP|preferential allot)", -8, "CORPORATE"),
    (r"(promoter.{0,15}(sell|pledge|reduce))", -15, "CORPORATE"),
    (r"promoter.{0,15}(buy|increase|stake)", +15, "CORPORATE"),
    (r"pledg.{0,10}(increase|rise|up)", -18, "CORPORATE"),
    (r"(win|bag|secure|receive).{0,20}order", +18, "ORDER"),
    (r"order.{0,20}(crore|billion|million)", +15, "ORDER"),
    (r"contract.{0,20}(win|award|secure)", +18, "ORDER"),
    (r"new.{0,15}(client|customer|deal)", +12, "ORDER"),
    (r"(capacity|plant).{0,20}(expand|add|commission)", +12, "ORDER"),
    (r"(launch|introduce).{0,20}(product|service)", +10, "ORDER"),
    (r"order.{0,20}cancel", -15, "ORDER"),
    (r"order.{0,20}(slow|weak|shortfall)", -12, "ORDER"),
    (r"(upgrade|buy|accumulate|overweight).{0,20}target", +18, "ANALYST"),
    (r"target.{0,20}(raise|hike|increase)", +15, "ANALYST"),
    (r"initiates.{0,20}(buy|outperform)", +15, "ANALYST"),
    (r"(downgrade|sell|underweight|reduce).{0,20}target", -20, "ANALYST"),
    (r"target.{0,20}(cut|reduce|lower)", -18, "ANALYST"),
    (r"initiates.{0,20}(sell|underperform)", -18, "ANALYST"),
    (r"(fii|fpi|dii).{0,20}(buy|purchas|invest)", +15, "INSTITUTION"),
    (r"mutual fund.{0,15}(buy|increas)", +12, "INSTITUTION"),
    (r"(fii|fpi).{0,20}(sell|reduc|exit)", -15, "INSTITUTION"),
    (r"mutual fund.{0,15}(sell|reduc|exit)", -10, "INSTITUTION"),
    (r"(sebi|rbi|nse|bse).{0,20}approv", +12, "REGULATORY"),
    (r"(drug|fda|dcgi).{0,20}approv", +20, "REGULATORY"),
    (r"(nod|clearance|green.?light).{0,15}(get|receive)", +15, "REGULATORY"),
    (
        r"(sebi|court|cbi|ed|it.dept).{0,20}(notice|probe|action|raid)",
        -25,
        "REGULATORY",
    ),
    (r"(penalty|fine|sanction).{0,20}(crore|lakh|million)", -20, "REGULATORY"),
    (r"\bban(?!k)\w*|\bsuspend\w*|\bdebar\w*", -25, "REGULATORY"),
    (r"(fraud|scam|misappropriat|embezzl)", -35, "RISK"),
    (r"(default|npa|bad loan|write.?off)", -28, "RISK"),
    (r"(fire|explosion|accident|disaster).{0,20}plant", -22, "RISK"),
    (r"(whistleblower|allegat|investigat)", -18, "RISK"),
    (r"in.line.with.estimate", -8, "EARNINGS"),
    (r"(in.line|as expected|meets estimate)", -6, "EARNINGS"),
    (r"(profit|revenue).{0,15}(modest|marginal|slight)", -8, "EARNINGS"),
    (r"loan.{0,15}(growth|book).{0,15}slow", -10, "EARNINGS"),
    (r"nim.{0,20}(pressure|compress|decline|fall)", -12, "EARNINGS"),
    (r"analyst.{0,15}(mixed|cautious|divided)", -10, "ANALYST"),
    (r"(concern|worry|caution).{0,20}(growth|margin)", -8, "EARNINGS"),
    (r"bond.{0,10}issu", -5, "CORPORATE"),
    (r"(rate cut|repo cut|rbi cut)", +15, "MACRO"),
    (r"(rate hike|repo hike|rbi hike)", -12, "MACRO"),
    (r"(export ban|import duty|anti.?dump)", -15, "MACRO"),
    (r"(pli scheme|government order|subsidy)", +15, "MACRO"),
    (r"(crude.{0,15}(fall|drop|low))", +10, "MACRO"),
    (r"(crude.{0,15}(rise|high|surge))", -8, "MACRO"),
    (r"rupee.{0,10}(strengthen|appreciate)", +8, "MACRO"),
    (r"rupee.{0,10}(weak|depreciat|fall)", -10, "MACRO"),
    (r"(ceo|md|cfo).{0,20}(resign|quit|step.?down)", -18, "MANAGEMENT"),
    (r"(ceo|md).{0,20}(appoint|join|hire)", +8, "MANAGEMENT"),
    (r"(insider|employee).{0,20}buy", +12, "MANAGEMENT"),
]
_COMPILED_KEYWORDS = [
    (re.compile(pat, re.IGNORECASE), score, evt) for pat, score, evt in NEWS_KEYWORDS
]

_VADER_LEXICON = {
    "surge": 0.9,
    "soar": 0.9,
    "record": 0.7,
    "beat": 0.8,
    "exceed": 0.8,
    "strong": 0.6,
    "robust": 0.7,
    "excellent": 0.8,
    "outperform": 0.8,
    "upgrade": 0.7,
    "rise": 0.5,
    "growth": 0.6,
    "bullish": 0.8,
    "rally": 0.7,
    "boom": 0.8,
    "recover": 0.6,
    "momentum": 0.5,
    "expand": 0.6,
    "improve": 0.6,
    "win": 0.7,
    "acquire": 0.5,
    "approve": 0.6,
    "positive": 0.6,
    "increase": 0.5,
    "higher": 0.5,
    "gain": 0.5,
    "profit": 0.5,
    "dividend": 0.5,
    "buyback": 0.6,
    "turnaround": 0.7,
    "rebound": 0.6,
    "breakout": 0.7,
    "upside": 0.6,
    "benefit": 0.5,
    "boost": 0.6,
    "optimistic": 0.6,
    "raised": 0.5,
    "grew": 0.6,
    "growing": 0.5,
    "jumps": 0.7,
    "jumped": 0.6,
    "outpace": 0.6,
    "ahead": 0.4,
    "accelerate": 0.6,
    "solid": 0.5,
    "healthy": 0.5,
    "commissions": 0.4,
    "milestone": 0.5,
    "fall": -0.5,
    "drop": -0.5,
    "decline": -0.6,
    "miss": -0.7,
    "loss": -0.7,
    "fraud": -0.9,
    "scam": -0.9,
    "penalty": -0.7,
    "fine": -0.6,
    "probe": -0.6,
    "raid": -0.7,
    "default": -0.8,
    "downgrade": -0.7,
    "bearish": -0.7,
    "crash": -0.8,
    "weak": -0.5,
    "disappointing": -0.7,
    "concern": -0.5,
    "risk": -0.4,
    "worry": -0.5,
    "caution": -0.4,
    "reduce": -0.3,
    "slowdown": -0.5,
    "headwind": -0.5,
    "pressure": -0.4,
    "resign": -0.6,
    "sell": -0.3,
    "underperform": -0.6,
    "suspend": -0.7,
    "halt": -0.5,
    "cancel": -0.6,
    "delay": -0.4,
    "slows": -0.4,
    "slower": -0.4,
    "slowed": -0.4,
    "mixed": -0.2,
    "narrows": -0.3,
    "widens": -0.3,
    "compress": -0.5,
    "not": -1.0,
    "no": -0.8,
    "never": -0.9,
    "without": -0.5,
}


def _vader_lite(text):
    if not text:
        return 0.0
    words = re.findall(r"\b\w+\b", text.lower())
    scores = []
    for i, w in enumerate(words):
        if w in _VADER_LEXICON:
            score = _VADER_LEXICON[w]
            if i > 0 and words[i - 1] in (
                "not",
                "no",
                "never",
                "without",
                "dont",
                "don't",
            ):
                score *= -0.8
            if i > 0 and words[i - 1] in (
                "very",
                "extremely",
                "highly",
                "significantly",
                "sharply",
            ):
                score *= 1.3
            scores.append(score)
    if not scores:
        return 0.0
    raw = sum(scores)
    compound = raw / (1 + abs(raw)) * (1 + 0.1 * len(scores))
    return max(-1.0, min(1.0, compound))


def _recency_weight(pub_date_str, lookback_days=7):
    try:
        now = datetime.now()
        for fmt in (
            "%Y-%m-%dT%H:%M:%S",
            "%a, %d %b %Y %H:%M:%S %z",
            "%Y-%m-%d",
            "%d %b %Y",
            "%b %d, %Y",
        ):
            try:
                pub = datetime.strptime(pub_date_str[:25].strip(), fmt).replace(
                    tzinfo=None
                )
                hours_old = (now - pub).total_seconds() / 3600
                if hours_old < 6:
                    return 1.5
                if hours_old < 24:
                    return 1.3
                if hours_old < 48:
                    return 1.0
                if hours_old < 168:
                    return 0.7
                return 0.5
            except:
                continue
    except:
        pass
    return 0.8


def _score_headline(headline, pub_date=""):
    text = headline.lower()
    keyword_score = 0
    events = []
    for pattern, delta, evt in _COMPILED_KEYWORDS:
        if pattern.search(text):
            keyword_score += delta
            events.append(evt)
    vader = _vader_lite(headline)
    base = vader * 30
    total = base + keyword_score
    weight = _recency_weight(pub_date)
    weighted = total * weight
    event = events[0] if events else "GENERAL"
    sentiment = (
        "BULLISH" if weighted > 10 else ("BEARISH" if weighted < -10 else "NEUTRAL")
    )
    return weighted, event, sentiment


_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


def _safe_get(url, timeout=NEWS_TIMEOUT, params=None):
    try:
        r = requests.get(url, headers=_HEADERS, timeout=timeout, params=params)
        if r.status_code == 200:
            return r
    except:
        pass
    return None


def fetch_google_news(symbol, company_name=""):
    articles = []
    queries = (
        [f"{symbol} NSE stock", f"{company_name} results profit"]
        if company_name
        else [f"{symbol} NSE India stock"]
    )
    for q in queries[:2]:
        resp = _safe_get(
            "https://news.google.com/rss/search",
            params={"q": q, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
        )
        if not resp:
            continue
        try:
            content = resp.text
            items = re.findall(r"<item>(.*?)</item>", content, re.DOTALL)
            for item in items[:NEWS_MAX_ARTICLES]:
                title = re.search(r"<title><!\[CDATA\[(.*?)\]\]></title>", item)
                pubdate = re.search(r"<pubDate>(.*?)</pubDate>", item)
                source = re.search(r"<source.*?>(.*?)</source>", item)
                link = re.search(r"<link>(.*?)</link>", item)
                if title:
                    articles.append(
                        (
                            title.group(1).strip(),
                            pubdate.group(1).strip() if pubdate else "",
                            source.group(1).strip() if source else "Google News",
                            link.group(1).strip() if link else "",
                        )
                    )
        except:
            pass
        time.sleep(0.3)
    return articles


def fetch_moneycontrol_news(symbol):
    articles = []
    url = f"https://www.moneycontrol.com/news/tags/{symbol.lower()}.html"
    resp = _safe_get(url, timeout=NEWS_TIMEOUT)
    if resp and BS4_OK:
        try:
            soup = BeautifulSoup(resp.text, "html.parser")
            for item in soup.select("li.clearfix")[:NEWS_MAX_ARTICLES]:
                h = item.find("h2") or item.find("h3") or item.find("a")
                t = item.find("span", class_=re.compile("ago|time|date", re.I))
                if h:
                    headline = h.get_text(strip=True)
                    pub_date = t.get_text(strip=True) if t else ""
                    link_tag = h.find("a") or item.find("a")
                    url_out = (
                        link_tag["href"] if link_tag and link_tag.get("href") else ""
                    )
                    if len(headline) > 10:
                        articles.append((headline, pub_date, "MoneyControl", url_out))
        except:
            pass
    elif resp and not BS4_OK:
        try:
            pattern = r'<h[23][^>]*>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>'
            for url_out, title in re.findall(pattern, resp.text, re.DOTALL)[
                :NEWS_MAX_ARTICLES
            ]:
                title = re.sub(r"<[^>]+>", "", title).strip()
                if len(title) > 15:
                    articles.append((title, "", "MoneyControl", url_out))
        except:
            pass
    return articles


def fetch_yfinance_news(ticker_symbol):
    articles = []
    try:
        news = yf.Ticker(ticker_symbol).news or []
        for item in news[:NEWS_MAX_ARTICLES]:
            title = item.get("title", "")
            pub_time = item.get("providerPublishTime", 0)
            source = item.get("publisher", "Yahoo Finance")
            link = item.get("link", "")
            if pub_time and (time.time() - pub_time) / 86400 > NEWS_LOOKBACK_DAYS:
                continue
            pub_date = (
                datetime.fromtimestamp(pub_time).strftime("%Y-%m-%dT%H:%M:%S")
                if pub_time
                else ""
            )
            if title:
                articles.append((title, pub_date, source, link))
    except:
        pass
    return articles


def _neutral_news_result(sources, error):
    return {
        "score": 50,
        "delta": 0,
        "sentiment": "NEUTRAL",
        "articles": [],
        "events": {},
        "top_headline": error,
        "sources": sources,
        "article_count": 0,
        "error": error,
    }


def analyse_news(symbol, ticker):
    global _NEWS_CACHE
    if symbol in _NEWS_CACHE:
        cached_time, cached_result = _NEWS_CACHE[symbol]
        if (datetime.now() - cached_time).total_seconds() / 60 < NEWS_CACHE_MINUTES:
            return cached_result
    company = get_company_name(symbol)
    with ThreadPoolExecutor(max_workers=3) as ex:
        f_g = ex.submit(fetch_google_news, symbol, company)
        f_m = ex.submit(fetch_moneycontrol_news, symbol)
        f_y = ex.submit(fetch_yfinance_news, ticker)
        google_arts = f_g.result() or []
        mc_arts = f_m.result() or []
        yf_arts = f_y.result() or []
    sources_used = []
    if google_arts:
        sources_used.append(f"Google News ({len(google_arts)})")
    if mc_arts:
        sources_used.append(f"MoneyControl ({len(mc_arts)})")
    if yf_arts:
        sources_used.append(f"Yahoo Finance ({len(yf_arts)})")
    all_articles = google_arts + mc_arts + yf_arts
    company_lower = company.lower()
    sym_lower = symbol.lower()
    name_tokens = [t for t in company_lower.split() if len(t) >= 4]
    name_tokens_3 = [t for t in company_lower.split() if len(t) >= 3]
    _GENERIC = {
        "india",
        "limited",
        "private",
        "public",
        "industries",
        "company",
        "technologies",
        "technology",
        "services",
        "power",
        "energy",
        "bank",
        "finance",
        "capital",
        "group",
        "holdings",
        "enterprises",
        "international",
        "national",
        "corporation",
    }
    relevant = []
    for art in all_articles:
        hl = art[0].lower()
        if sym_lower in hl or company_lower in hl:
            relevant.append(art)
            continue
        if len(name_tokens) >= 2 and sum(1 for t in name_tokens if t in hl) >= 2:
            relevant.append(art)
            continue
        if any(len(t) >= 8 and t in hl for t in name_tokens):
            relevant.append(art)
            continue
        distinctive = [t for t in name_tokens_3 if len(t) >= 5 and t not in _GENERIC]
        if distinctive and any(t in hl for t in distinctive):
            relevant.append(art)
            continue
        if len(all_articles) <= 3:
            relevant.append(art)
    if not relevant:
        result = _neutral_news_result(sources_used, "No company-specific news found")
        _NEWS_CACHE[symbol] = (datetime.now(), result)
        return result
    seen = set()
    unique = []
    for art in relevant:
        fp = " ".join(art[0].lower().split()[:5])
        if fp not in seen and len(art[0]) > 15:
            seen.add(fp)
            unique.append(art)
    if not unique:
        result = _neutral_news_result([], "No news found")
        _NEWS_CACHE[symbol] = (datetime.now(), result)
        return result
    scored = []
    events = {}
    for headline, pub_date, source, url in unique:
        raw, evt, sent = _score_headline(headline, pub_date)
        scored.append(
            {
                "headline": headline,
                "score": raw,
                "event": evt,
                "sentiment": sent,
                "source": source,
                "pub_date": pub_date,
                "url": url,
            }
        )
        events[evt] = events.get(evt, 0) + 1
    n = len(scored)
    agg_raw = sum(s["score"] for s in scored) / n if n else 0.0
    vol_bonus = min(n * 1.5, 10) if n >= 5 else n * 0.5
    agg_raw += vol_bonus if agg_raw > 0 else (-vol_bonus if agg_raw < 0 else 0)
    risk_articles = [s for s in scored if s["event"] == "RISK"]
    if risk_articles:
        worst = min(s["score"] for s in risk_articles)
        if worst < -20:
            agg_raw = min(agg_raw, worst * 0.7)
    news_score = max(0, min(100, 50 + (agg_raw / 60) * 50))
    if news_score >= 75:
        delta = +10
    elif news_score >= 65:
        delta = +7
    elif news_score >= 58:
        delta = +3
    elif news_score >= 45:
        delta = 0
    elif news_score >= 35:
        delta = -3
    elif news_score >= 25:
        delta = -7
    else:
        delta = -10
    sentiment = (
        "BULLISH 📈"
        if news_score >= 62
        else ("NEUTRAL 🟡" if news_score >= 45 else "BEARISH 📉")
    )
    scored_sorted = sorted(scored, key=lambda x: abs(x["score"]), reverse=True)
    top_article = scored_sorted[0] if scored_sorted else None
    top_headline = top_article["headline"] if top_article else "N/A"
    top5 = sorted(scored, key=lambda x: x["score"], reverse=True)[:5]
    result = {
        "score": news_score,
        "delta": delta,
        "sentiment": sentiment,
        "articles": top5,
        "all_count": n,
        "events": events,
        "top_headline": top_headline,
        "top_sentiment": top_article["sentiment"] if top_article else "NEUTRAL",
        "sources": sources_used,
        "article_count": n,
        "agg_raw": round(agg_raw, 2),
    }
    _NEWS_CACHE[symbol] = (datetime.now(), result)
    return result


def format_news_block(news_result, symbol):
    if not news_result or news_result.get("error") == "No articles fetched":
        return f"  📰 NEWS: No recent news found\n"
    score = news_result["score"]
    sent = news_result["sentiment"]
    delta = news_result["delta"]
    count = news_result["article_count"]
    events = news_result["events"]
    top = news_result["top_headline"]
    srcs_raw = ", ".join(news_result["sources"])

    def _parse_count(s):
        try:
            return int(s.split("(")[1].rstrip(")"))
        except:
            return 0

    fetched_n = sum(_parse_count(s) for s in news_result["sources"] if "(" in s)
    if count == 0 and fetched_n > 0:
        srcs = f"fetched {fetched_n}, all rejected as irrelevant"
    elif count == 0:
        srcs = "no articles found"
    else:
        srcs = srcs_raw
    delta_str = f"+{delta}" if delta >= 0 else str(delta)
    event_str = " · ".join(
        f"{k}({v})"
        for k, v in sorted(events.items(), key=lambda x: x[1], reverse=True)[:3]
    )
    lines = [
        f"  {'═'*65}",
        f"  📰 NEWS  Score:{score:.0f}/100  {sent}  [{delta_str} pts]",
        f"  {'─'*65}",
        f"  Articles : {count} ({srcs})",
        f"  Events   : {event_str if event_str else 'General'}",
        f"  Top News : {top[:80]}{'...' if len(top)>80 else ''}",
    ]
    if news_result.get("articles"):
        lines.append(f"  {'─'*65}")
        lines.append("  Recent headlines:")
        for art in news_result["articles"][:4]:
            icon = (
                "🟢"
                if art["sentiment"] == "BULLISH"
                else ("🔴" if art["sentiment"] == "BEARISH" else "🟡")
            )
            hl = art["headline"][:70] + ("..." if len(art["headline"]) > 70 else "")
            lines.append(f"    {icon} {hl}")
            lines.append(
                f"       [{art['event']}] {art['source']}  {art['pub_date'][:10]}"
            )
    return "\n".join(lines) + "\n"


# ═══════════════════════════════════════════════════════════════════════════
#  ENTRY / EXIT ENGINE
# ═══════════════════════════════════════════════════════════════════════════


def find_swing_lows(df, lb=60, n=3):
    lows = []
    w = df.tail(lb)
    for i in range(2, len(w) - 2):
        lo = w["low"].iloc[i]
        if (
            lo < w["low"].iloc[i - 1]
            and lo < w["low"].iloc[i - 2]
            and lo < w["low"].iloc[i + 1]
            and lo < w["low"].iloc[i + 2]
        ):
            lows.append(lo)
    return sorted(set(lows))[-n:] if lows else []


def find_swing_highs(df, lb=40, n=4):
    highs = []
    w = df.tail(lb)
    for i in range(2, len(w) - 2):
        hi = w["high"].iloc[i]
        if (
            hi > w["high"].iloc[i - 1]
            and hi > w["high"].iloc[i - 2]
            and hi > w["high"].iloc[i + 1]
            and hi > w["high"].iloc[i + 2]
        ):
            highs.append(hi)
    return sorted(set(highs))[:n] if highs else []


def calc_atr_percentile(df, period=14, lookback_bars=50):
    """ATR percentile rank vs history — higher = volatility regime expanded"""
    atr_vals = _atr(df, period)
    if len(atr_vals) < lookback_bars:
        return 50.0  # default neutral
    recent_atr = float(atr_vals.iloc[-1])
    hist_atr = atr_vals.iloc[-lookback_bars:]
    percentile = (hist_atr < recent_atr).sum() / len(hist_atr) * 100
    return float(percentile)


def calc_ichimoku(df):
    """Ichimoku cloud signal — cloud above = bullish, cloud below = bearish"""
    if len(df) < 52:
        return "N/A", 0.0, 0.0
    high9 = df["high"].tail(9).max()
    low9 = df["low"].tail(9).min()
    tenkan = (high9 + low9) / 2
    high26 = df["high"].tail(26).max()
    low26 = df["low"].tail(26).min()
    kijun = (high26 + low26) / 2
    senkou_a = (tenkan + kijun) / 2
    high52 = df["high"].tail(52).max()
    low52 = df["low"].tail(52).min()
    senkou_b = (high52 + low52) / 2
    cloud_top = max(senkou_a, senkou_b)
    cloud_bot = min(senkou_a, senkou_b)
    ltp = df["close"].iloc[-1]
    if ltp > cloud_top:
        signal = "ABOVE CLOUD 🟢"
    elif ltp < cloud_bot:
        signal = "BELOW CLOUD 🔴"
    elif ltp > kijun:
        signal = "IN CLOUD (above kijun) 🟡"
    else:
        signal = "IN CLOUD (below kijun) ⚠️"
    cloud_width = cloud_top - cloud_bot
    return signal, cloud_top, cloud_bot


def fib_ext(sl, sh):
    d = sh - sl
    return {"f1272": sh + 0.272 * d, "f1618": sh + 0.618 * d, "f2618": sh + 1.618 * d}


def calc_entry_exit(df, quote, st_line, atr_val, ema20, ema50):
    ltp = quote["ltp"]
    atr = atr_val if atr_val > 0 else ltp * 0.015
    sw_lows = find_swing_lows(df)
    sw_highs = find_swing_highs(df)
    sup = [s for s in sw_lows if s < ltp]
    rec_sw_low = max(sup) if sup else ltp * 0.93
    res_above = sorted([h for h in sw_highs if h > ltp])
    fib = fib_ext(float(df["low"].tail(60).min()), float(df["high"].tail(60).max()))
    sl_candidates = [
        s
        for s in [
            rec_sw_low * 0.995,
            ltp - 1.5 * atr,
            ema50 * 0.99 if ema50 > 0 else ltp * 0.94,
            ltp * (1 - PERIOD["sl_pct"] / 100),
        ]
        if s < ltp
    ]
    stop = round(
        max(sl_candidates) if sl_candidates else ltp * (1 - PERIOD["sl_pct"] / 100), 2
    )
    rps = max(ltp - stop, ltp * 0.01)
    sup_e = [s for s in [rec_sw_low, ema20, st_line] if stop < s < ltp]
    best_entry = round(max(sup_e) * 1.002, 2) if sup_e else round(ltp * 0.998, 2)
    safe_entry = round(ltp, 2)
    pull_entry = round(ltp * 0.995, 2)
    rr_t1 = ltp + PERIOD["rr_t1"] * rps
    t1_res = res_above[0] if res_above and res_above[0] > ltp * 1.01 else None
    t1 = min(t1_res, rr_t1 * 1.05) if t1_res and (t1_res - ltp) >= rps else rr_t1
    rr_t2 = ltp + PERIOD["rr_t2"] * rps
    f2 = fib["f1272"]
    t2 = (
        max(rr_t2, min(res_above[1], f2))
        if len(res_above) >= 2
        else max(rr_t2, f2 if f2 > t1 else rr_t2)
    )
    t3 = fib["f1618"] if fib["f1618"] > t2 else ltp + 4.0 * rps
    t1 = round(max(t1, ltp * 1.03), 2)
    t2 = round(max(t2, t1 * 1.03), 2)
    t3 = round(max(t3, t2 * 1.03), 2)
    trailing_stop = round(t1 - atr, 2)
    qty = max(
        min(
            int((CAPITAL * 0.02) / rps) if rps > 0 else 0,
            int((CAPITAL * MAX_PER_STOCK) / ltp),
        ),
        1,
    )
    inv = round(qty * ltp, 2)
    return {
        "best_entry": best_entry,
        "safe_entry": safe_entry,
        "pullback_entry": pull_entry,
        "stop_loss": stop,
        "sl_pct": round((ltp - stop) / ltp * 100, 2),
        "trailing_stop": trailing_stop,
        "t1": t1,
        "t1_pct": round((t1 - ltp) / ltp * 100, 2),
        "rr1": round((t1 - ltp) / rps, 2),
        "t2": t2,
        "t2_pct": round((t2 - ltp) / ltp * 100, 2),
        "rr2": round((t2 - ltp) / rps, 2),
        "t3": t3,
        "t3_pct": round((t3 - ltp) / ltp * 100, 2),
        "rr3": round((t3 - ltp) / rps, 2),
        "qty": qty,
        "investment": inv,
        "max_profit": round(qty * (t2 - ltp), 2),
        "max_risk": round(qty * rps, 2),
    }


# ═══════════════════════════════════════════════════════════════════════════
#  SWING SCORE  (0–100, 3-block capped architecture)
#  v3.7-FIX-B: Block 3 STRUCTURE uses calc_volume_momentum() for vol score
# ═══════════════════════════════════════════════════════════════════════════


def swing_score(df, quote, session):
    if df.empty or len(df) < 30:
        return 0, {}
    close = df["close"]
    ltp = quote["ltp"]
    d = {}
    atr_val = float(_atr(df, 14).iloc[-1])
    atr_pct = (atr_val / ltp) * 100 if ltp > 0 else 2.0
    d["atr_pct"] = round(atr_pct, 2)
    atr_scale = max(0.5, min(2.0, atr_pct / 2.0))

    # ── New: ATR percentile & Ichimoku ──────────────────────────────────────
    atr_percentile = calc_atr_percentile(df, 14, 50)
    d["atr_percentile"] = round(atr_percentile, 1)
    ichi_sig, ichi_top, ichi_bot = calc_ichimoku(df)
    d["ichimoku"] = ichi_sig
    d["ichimoku_cloud_top"] = round(ichi_top, 2) if isinstance(ichi_top, float) else 0
    d["ichimoku_cloud_bot"] = round(ichi_bot, 2) if isinstance(ichi_bot, float) else 0

    # ── BLOCK 1: TREND (max 40) ─────────────────────────────────────────
    trend_sc = 0
    try:
        st, dir_, raw_dist, fu, fl = calc_supertrend(df, ST_PERIOD, ST_MULT)
    except:
        st = pd.Series(dtype=float)
        dir_ = pd.Series(dtype=int)
        raw_dist = float("nan")
        fu = pd.Series(dtype=float)
        fl = pd.Series(dtype=float)
    d["st_dist_raw"] = raw_dist
    if len(dir_) >= 2 and not (isinstance(raw_dist, float) and np.isnan(raw_dist)):
        cur, prev = int(dir_.iloc[-1]), int(dir_.iloc[-2])
        stv = float(st.iloc[-1]) if not pd.isna(st.iloc[-1]) else ltp
        barrier = float(fu.iloc[-1]) if cur == -1 else float(fl.iloc[-1])
        d["st_barrier"] = round(barrier, 2)
        if cur == 1 and prev == -1:
            trend_sc += 20
            d["supertrend"] = "FRESH BUY ⚡"
        elif cur == 1:
            trend_sc += 14
            d["supertrend"] = "UPTREND ✅"
        elif cur == -1 and prev == 1:
            trend_sc += 5 if raw_dist > -1.0 else 2
            d["supertrend"] = "FRESH SELL 🔴"
        else:
            if raw_dist >= NEAR_BREAKOUT_PCT:
                trend_sc += 6
                d["supertrend"] = "NEAR BREAKOUT 🟡"
            elif raw_dist >= APPROACHING_PCT:
                trend_sc += 2
                d["supertrend"] = "APPROACHING 🟠"
            else:
                trend_sc += 0
                d["supertrend"] = "DOWNTREND ❌"
        d["st_dir"] = cur
        d["st_val"] = round(stv, 2)
        d["st_line"] = barrier
    else:
        d["supertrend"] = "N/A"
        d["st_dir"] = 0
        d["st_dist_raw"] = float("nan")
        d["st_line"] = ltp
        d["st_barrier"] = ltp
    e20 = _ema(close, EMA_S).iloc[-1]
    e50 = _ema(close, EMA_M).iloc[-1]
    e200 = _ema(close, EMA_L).iloc[-1] if len(close) >= EMA_L else None
    if e200 and ltp > e20 > e50 > e200:
        trend_sc += 12
        d["ema"] = "PERFECT STACK ✅"
    elif ltp > e20 > e50:
        trend_sc += 9
        d["ema"] = "ABOVE 20&50 ✅"
    elif ltp > e50:
        trend_sc += 5
        d["ema"] = "ABOVE 50EMA 🟡"
    elif e200 and ltp > e200:
        trend_sc += 2
        d["ema"] = "ABOVE 200EMA 🟡"
    else:
        trend_sc += 0
        d["ema"] = "BELOW EMAs ❌"
    d["e20"] = e20
    d["e50"] = e50
    av = calc_adx(df, ADX_PERIOD)
    if av >= 35:
        trend_sc += 8
        d["adx_sig"] = "STRONG ✅"
    elif av >= 25:
        trend_sc += 6
        d["adx_sig"] = "TRENDING ✅"
    elif av >= 18:
        trend_sc += 3
        d["adx_sig"] = "WEAK 🟡"
    else:
        trend_sc += 0
        d["adx_sig"] = "SIDEWAYS ⚠️"
    d["adx"] = round(av, 1)
    trend_sc = min(trend_sc, 40)
    d["block_trend"] = trend_sc

    # ── BLOCK 2: MOMENTUM (max 30) ──────────────────────────────────────
    mom_sc = 0
    rv = calc_rsi(close, RSI_PERIOD)
    if 50 <= rv <= 70:
        mom_sc += 12
        d["rsi_sig"] = "IDEAL ✅"
    elif 70 < rv <= 80:
        mom_sc += 8
        d["rsi_sig"] = "OB-LIGHT ⚠️"
    elif 80 < rv <= 85:
        mom_sc += 4
        d["rsi_sig"] = "OVERBOUGHT ⚠️"
    elif rv > 85:
        mom_sc += 1
        d["rsi_sig"] = "EXTREME OB ❌"
    elif 40 <= rv < 50:
        mom_sc += 6
        d["rsi_sig"] = "BUILDING 🟡"
    elif 30 <= rv < 40:
        mom_sc += 3
        d["rsi_sig"] = "WEAK 🔴"
    else:
        mom_sc += 1
        d["rsi_sig"] = "OVERSOLD 🔴"
    d["rsi"] = round(rv, 1)
    ml, sl2, h2 = calc_macd(close)
    if len(ml) >= 2:
        mc, sc2 = ml.iloc[-1], sl2.iloc[-1]
        mp, sp = ml.iloc[-2], sl2.iloc[-2]
        hc, hp = h2.iloc[-1], h2.iloc[-2]
        if mc > sc2 and mp <= sp:
            mom_sc += 12
            d["macd"] = "BULL CROSS ⚡"
        elif mc > sc2 and hc > 0 and hc > hp:
            mom_sc += 9
            d["macd"] = "BULL GROWING ✅"
        elif mc > sc2:
            mom_sc += 6
            d["macd"] = "BULLISH ✅"
        elif mc < sc2 and mp >= sp:
            mom_sc += 1
            d["macd"] = "BEAR CROSS 🔴"
        else:
            mom_sc += 0
            d["macd"] = "BEARISH ❌"
    else:
        d["macd"] = "N/A"
    roc10, roc20, roc_label = calc_roc(close)
    d["roc"] = roc_label
    d["roc10"] = roc10
    d["roc20"] = roc20
    if roc10 > 5 and roc20 > 8:
        mom_sc += 4
    elif roc10 > 2 and roc20 > 3:
        mom_sc += 3
    elif roc10 > 0 and roc20 > 0:
        mom_sc += 1
    elif roc10 < 0 and roc20 < 0:
        mom_sc -= 2
    stoch_k, stoch_d, stoch_label = calc_stoch_rsi(close)
    d["stoch"] = stoch_label
    d["stoch_k"] = stoch_k
    d["stoch_d"] = stoch_d
    if stoch_k < 20:
        mom_sc += 4
    elif stoch_k < 50 and stoch_k > stoch_d:
        mom_sc += 2
    elif stoch_k > 80:
        mom_sc -= 2
    mom_sc = min(max(mom_sc, 0), 30)
    d["block_momentum"] = mom_sc

    # ── BLOCK 3: STRUCTURE (max 30) ─────────────────────────────────────
    struct_sc = 0

    # ── v3.7-FIX-B: Volume Momentum (max 15, replaces old max 12) ──────
    raw_vol = quote["volume_today"]
    if session == "MARKET":
        now_min = datetime.now().hour * 60 + datetime.now().minute
        elapsed = max(now_min - (9 * 60 + 15), 1)
        frac = min(elapsed / 375, 1.0)
        proj_vol = raw_vol / frac if frac > 0.05 else raw_vol
    else:
        proj_vol = raw_vol

    h20 = df.iloc[-21:-1] if len(df) >= 21 else df.iloc[:-1]
    avg5 = (
        h20["volume"].mean() if not h20.empty and h20["volume"].mean() > 0 else proj_vol
    )
    vr = proj_vol / avg5 if avg5 > 0 else 1.0
    d["vol_ratio"] = round(vr, 2)

    # Traditional vol_ratio label (kept for display/compat)
    if vr >= 2.5:
        d["vol_sig"] = "MASSIVE SURGE 🚀"
    elif vr >= 1.8:
        d["vol_sig"] = "HIGH VOLUME ✅"
    elif vr >= 1.3:
        d["vol_sig"] = "ABOVE AVG ✅"
    elif vr >= 1.0:
        d["vol_sig"] = "NORMAL 🟡"
    elif vr >= 0.6:
        d["vol_sig"] = "BELOW AVG ⚠️"
    else:
        d["vol_sig"] = "LOW ❌"

    # NEW: Volume momentum multi-component analysis
    vm = calc_volume_momentum(df)
    d["vol_trend_pct"] = vm["vol_trend_pct"]
    d["vol_bull_confirm"] = vm["bull_confirm"]
    d["vol_bear_confirm"] = vm["bear_confirm"]
    d["vol_surge_streak"] = vm["surge_streak"]
    d["vol_diverge"] = vm["vol_diverge"]
    d["vol_momentum_label"] = vm["vol_label"]

    # Base vol_ratio score (0–12) + vol momentum bonus (0–3) = max 15
    base_vol_sc = 0
    if vr >= 2.5:
        base_vol_sc = 12
    elif vr >= 1.8:
        base_vol_sc = 9
    elif vr >= 1.3:
        base_vol_sc = 7
    elif vr >= 1.0:
        base_vol_sc = 5
    elif vr >= 0.6:
        base_vol_sc = 2
    else:
        base_vol_sc = 0

    # Volume momentum bonus: max +3 on top of base_vol_sc
    vol_mom_bonus = min(vm["vol_score"] // 5, 3)  # 0, 1, 2, or 3
    if vm["vol_diverge"]:
        vol_mom_bonus = max(vol_mom_bonus - 2, 0)  # penalise divergence

    struct_sc += min(base_vol_sc + vol_mom_bonus, 15)
    # ── End v3.7-FIX-B vol block ────────────────────────────────────────

    pb = calc_bb(close, BB_PERIOD)
    if 0.5 <= pb <= 0.85:
        struct_sc += 4
        d["bb"] = "BULL ZONE ✅"
    elif 0.3 <= pb < 0.5:
        struct_sc += 2
        d["bb"] = "MID ZONE 🟡"
    elif 0.85 < pb <= 1.0:
        struct_sc += 1
        d["bb"] = "UPPER BAND ⚠️"
    else:
        struct_sc += 0
        d["bb"] = "LOWER ZONE ❌"

    sr_level, sr_score, sr_label = calc_sr_quality(df, ltp)
    d["sr"] = sr_label
    d["sr_level"] = sr_level
    struct_sc += min(sr_score, 6)

    r2_val, r2_label = calc_trend_consistency(close, period=20)
    d["r2"] = r2_label
    d["r2_val"] = r2_val
    if r2_val >= 0.85:
        struct_sc += 5
    elif r2_val >= 0.70:
        struct_sc += 4
    elif r2_val >= 0.50:
        struct_sc += 2
    elif r2_val >= 0.30:
        struct_sc += 1

    is_breakout, breakout_label = calc_breakout(df, ltp)
    d["breakout"] = breakout_label
    if is_breakout:
        struct_sc += 6

    body_ratio, body_label = calc_candle_body_quality(df)
    d["body"] = body_label
    if body_ratio >= 0.65:
        struct_sc += 3
    elif body_ratio >= 0.50:
        struct_sc += 2

    struct_sc = min(max(struct_sc, 0), 30)
    d["block_structure"] = struct_sc

    # ── Base score ───────────────────────────────────────────────────────
    sc = trend_sc + mom_sc + struct_sc

    # ── Adjustments ──────────────────────────────────────────────────────
    cpat, cbonus = calc_candlestick(df)
    sc += min(cbonus, 8)
    d["candle"] = cpat
    w52 = calc_52w(df)
    d["52w"] = w52["flag"]
    d["pct_from_52h"] = w52["pct_from_52h"]
    if w52["near_52h"]:
        sc += 5
    elif w52["near_52l"]:
        sc -= 5
    gap_pct, gap_label = calc_gap(df)
    d["gap"] = gap_label
    if gap_pct > 3.0:
        sc -= 5
    elif gap_pct < -3.0:
        sc -= 3
    red_count, red_penalty = calc_red_candles(df)
    d["red_candles"] = red_count
    sc -= red_penalty
    w_ok, w_label = calc_weekly_trend(df)
    d["weekly"] = w_label
    if w_ok:
        sc += 5
    else:
        weekly_pen = min(round(6 * atr_scale), 10)
        sc -= weekly_pen
        d["weekly"] = f"{w_label} (-{weekly_pen})"
    obv_ok, obv_label = calc_obv_trend(df)
    d["obv"] = obv_label
    if not obv_ok:
        obv_pen = min(round(4 * atr_scale), 7)
        sc -= obv_pen
    nifty_df = get_nifty_data()
    rs_val, rs_label = calc_relative_strength(df, nifty_df, period=20)
    d["rs"] = rs_label
    d["rs_val"] = rs_val
    if rs_val >= 1.10:
        sc += 10
    elif rs_val >= 1.05:
        sc += 8
    elif rs_val >= 1.02:
        sc += 5
    elif rs_val >= 0.98:
        sc += 0
    elif rs_val >= 0.95:
        sc -= 5
    else:
        sc -= 10
    vwap_val, vwap_label = calc_vwap(df)
    d["vwap"] = vwap_label
    d["vwap_val"] = vwap_val
    if not np.isnan(vwap_val) and vwap_val > 0:
        vwap_pct = ((ltp - vwap_val) / vwap_val) * 100
        if vwap_pct > 1.0:
            sc += 5
        elif vwap_pct > 0.0:
            sc += 3
        elif vwap_pct > -1.0:
            sc -= 2
        else:
            sc -= 5
    d["vol_filter"] = "NORMAL ✅"
    if atr_pct > 6.0:
        sc -= 8
        d["vol_filter"] = f"TOO VOLATILE ⚠️ (ATR {atr_pct:.1f}%)"
    elif atr_pct > 4.5:
        sc -= 4
        d["vol_filter"] = f"HIGH VOL ⚠️ (ATR {atr_pct:.1f}%)"
    elif atr_pct < 1.0:
        sc -= 5
        d["vol_filter"] = f"DEAD STOCK ⚠️ (ATR {atr_pct:.1f}%)"
    elif atr_pct < 1.5:
        sc -= 2
        d["vol_filter"] = f"LOW VOL ⚠️ (ATR {atr_pct:.1f}%)"

    # ── IMPROVEMENT 2: ADX weak-trend hard penalty ───────────────────────
    # ADX < 18 already earns 0 trend points; below 15 is "no trend at all"
    # and the missing bonus is not enough — add explicit penalty so weak
    # trend stocks don't coast on momentum/structure to reach BUY grade.
    if av < 15:
        sc -= 6
        d["adx_sig"] = f"NO TREND ❌ (ADX {av:.1f})"
    elif av < 18:
        sc -= 3
        # label already set above to "SIDEWAYS ⚠️"

    # ── IMPROVEMENT 3: Volume divergence score brake ──────────────────────
    # vol_diverge already reduces probability (-0.22) but not raw score.
    # Penalise directly so diverging stocks don't appear as strong BUYs.
    if d.get("vol_diverge"):
        sc -= 5
        d["vol_filter"] = d["vol_filter"] + "  ⚠️ VOL DIV -5"

    # ── IMPROVEMENT 4: RSI extreme overbought score brake ─────────────────
    # Momentum block already gives only 1–4 pts for RSI > 80, but doesn't
    # penalise. A stock at RSI 83+ is stretched and a poor new-entry signal.
    if rv > 85:
        sc -= 8
        d["rsi_sig"] = f"EXTREME OB ❌ (RSI {rv:.1f})"
    elif rv > 82:
        sc -= 5
        d["rsi_sig"] = f"OVERBOUGHT ⚠️ (RSI {rv:.1f})"

    # ── FIX 3: Trend correlation dampener ────────────────────────────────
    trend_signals = 0
    if "UPTREND" in d.get("supertrend", "") or "FRESH BUY" in d.get("supertrend", ""):
        trend_signals += 1
    if "ABOVE" in d.get("ema", ""):
        trend_signals += 1
    if "BULL" in d.get("macd", ""):
        trend_signals += 1
    if trend_signals >= 3:
        sc -= 4

    # ── Adjustment bonus cap ──────────────────────────────────────────────
    # The three blocks (trend+momentum+structure) already total up to 100.
    # Adjustments (candle, 52w, weekly, RS, VWAP, gap, red candles, OBV)
    # can push positive or negative.  Without a cap, many stocks pile at 100
    # making rank order meaningless (6 stocks at 100 in the live output).
    # Cap NET adjustment bonus at +18 so the top scores span 82–100 instead
    # of all clustering at 100.  Penalties are NOT capped — bad signals must
    # flow through fully.
    base_block_score = trend_sc + mom_sc + struct_sc
    adj_total = sc - base_block_score
    if adj_total > 18:
        sc = base_block_score + 18

    return max(min(sc, 100), 0), d


# ═══════════════════════════════════════════════════════════════════════════
#  QUANT PROBABILITY ENGINE
#
#  v3.7-FIX-A: Recalibrated constants — see docstring at top of file.
#  v3.7-FIX-B: Three new volume momentum signals integrated.
#
#  Formal model:
#    logit = B0 + B1*(score-50) + Σ(signal_weights) + atr_regime_adj
#    P(win) = sigmoid(logit) = 1 / (1 + e^{-logit})
# ═══════════════════════════════════════════════════════════════════════════

# ── v3.7-FIX-A: recalibrated constants ──────────────────────────────────
_B0 = (
    -0.90
)  # recalibrated: score=50+avg signals → ~40%; was -1.10 (too aggressive, gave 83-88% for A+)
_B1 = 0.0185  # recalibrated: steeper than v3.6(0.0164) but not as wild as v3.7(0.030)
# score 50→99 contributes 0.908 log-odds (vs 0.80 old, 1.47 v3.7-uncorrected)
_SIG_CAP = 0.85  # recalibrated: tighter cap prevents signal stacking from saturating above ~73%
# was 1.5 which let A+ hit 83-88% — unrealistic for a 1-month swing trade
# ── resulting P(win) reference (neutral market, typical ATR~2%): ────────
#   score=50 + no signals   → ~29%   (honest: neutral stock is not a coin flip)
#   score=70 + B signals    → ~56%   (slight edge but uncertain)
#   score=80 + A signals    → ~62%   (solid setup)
#   score=99 + A+ signals   → ~70%   (best case — 30% of 1-month swings still fail)
#   score=99 + BULLISH mkt  → ~73%   (market tailwind adds meaningful edge)
#   score=80 + BEARISH mkt  → ~53%   (good setup, wrong environment)
# ── unchanged regime constants ───────────────────────────────────────────
_ATR_CENTRE = 2.5
_ATR_WIDTH = 2.0
_ATR_SCALE = 0.40
_N_EFF_BASE = 250  # slightly wider CI for more honest uncertainty


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(min(x, 50), -50)))


def _wilson_ci(p, n, z=1.96):
    n = max(n, 1)
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    denom = 1 + z * z / n
    return max(0.0, (centre - margin) / denom), min(1.0, (centre + margin) / denom)


def calc_quant_probability(score, det, ep, atr_pct, news_score=None, market_trend=None):
    """
    Logistic probability model.

    logit = B0 + B1*(score-50) + Σ(signal_weights) + atr_regime_adj

    v3.7-FIX-A recalibrated constants (corrected from initial v3.7 draft):
      _B0=-0.90, _B1=0.0185, _SIG_CAP=0.85, _N_EFF_BASE=250
      BULLISH adj +0.15, BEARISH adj -0.35 (asymmetric — downside costs more)

      Expected P(win) spread in NEUTRAL market:
        score=50, no signals  → ~29%   score=80, A setup → ~62%
        score=70, B setup     → ~56%   score=99, A+ max  → ~70%
        score=99, BULLISH     → ~73%   score=80, BEARISH → ~53%

    v3.7-FIX-B: Three volume momentum signals added (vol_trend, price_vol_confirm,
      surge_streak) from calc_volume_momentum(); dead-code streak order fixed.
    """
    b0 = _B0
    if market_trend == "BULLISH":
        b0 += 0.15  # modest tailwind (was +0.20 — too generous)
    elif market_trend == "BEARISH":
        b0 -= 0.35  # stronger headwind (was -0.28 — losses hurt more)
    lo_score = b0 + _B1 * (score - 50)
    raw_adj = 0.0
    sig_breakdown = {}

    def _add(name, val):
        nonlocal raw_adj
        raw_adj += val
        sig_breakdown[name] = round(val, 3)

    # ── SuperTrend ───────────────────────────────────────────────────────
    st = det.get("supertrend", "")
    if "FRESH BUY" in st:
        _add("ST Fresh Buy", +0.60)
    elif "UPTREND" in st:
        _add("ST Uptrend", +0.35)
    elif "NEAR BREAK" in st:
        _add("ST Near Break", +0.12)
    elif "APPROACHING" in st:
        _add("ST Approaching", +0.05)
    elif "FRESH SELL" in st:
        _add("ST Fresh Sell", -0.50)
    elif "DOWNTREND" in st:
        _add("ST Downtrend", -0.65)

    # ── EMA ─────────────────────────────────────────────────────────────
    ema = det.get("ema", "")
    if "PERFECT STACK" in ema:
        _add("EMA Perfect", +0.32)
    elif "ABOVE 20&50" in ema:
        _add("EMA 20&50", +0.18)
    elif "ABOVE 50" in ema:
        _add("EMA 50", +0.05)
    elif "BELOW" in ema:
        _add("EMA Below", -0.30)

    # ── RSI ─────────────────────────────────────────────────────────────
    rsi = det.get("rsi", 50)
    if 50 <= rsi <= 70:
        _add("RSI Ideal", +0.28)
    elif 70 < rsi <= 80:
        _add("RSI OB-Lite", +0.06)
    elif rsi > 80:
        _add("RSI Overbought", -0.40)
    elif 40 <= rsi < 50:
        _add("RSI Building", -0.05)
    elif rsi < 40:
        _add("RSI Weak", -0.25)

    # ── MACD ────────────────────────────────────────────────────────────
    macd = det.get("macd", "")
    if "BULL CROSS" in macd:
        _add("MACD Cross", +0.40)
    elif "BULL GROWING" in macd:
        _add("MACD Growing", +0.26)
    elif "BULLISH" in macd:
        _add("MACD Bull", +0.14)
    elif "BEAR CROSS" in macd:
        _add("MACD Bear ✕", -0.40)
    elif "BEARISH" in macd:
        _add("MACD Bear", -0.20)

    # ── Volume ratio (original) ──────────────────────────────────────────
    vr = det.get("vol_ratio", 1.0)
    if vr >= 2.5:
        _add("Vol Massive", +0.38)
    elif vr >= 1.8:
        _add("Vol High", +0.26)
    elif vr >= 1.3:
        _add("Vol Above", +0.12)
    elif vr < 0.6:
        _add("Vol Low", -0.30)

    # ── v3.7-FIX-B: Volume Momentum signals ─────────────────────────────
    vol_trend = det.get("vol_trend_pct", 0.0)
    bull_conf = det.get("vol_bull_confirm", 0)
    streak = det.get("vol_surge_streak", 0)
    vol_div = det.get("vol_diverge", False)

    if vol_trend > 8:
        _add("Vol Trending Up", +0.18)
    elif vol_trend > 3:
        _add("Vol Rising", +0.08)
    elif vol_trend < -10:
        _add("Vol Contracting", -0.15)

    if bull_conf >= 4:
        _add("Vol Price Confirm", +0.20)
    elif bull_conf >= 3:
        _add("Vol Price Confirm 3", +0.10)

    if streak >= 5:
        _add("Vol Surge Streak+", +0.22)
    elif streak >= 3:
        _add("Vol Surge Streak", +0.15)

    if vol_div:
        _add("Vol Diverge", -0.22)
    # ── End v3.7-FIX-B vol signals ──────────────────────────────────────

    # ── ADX ─────────────────────────────────────────────────────────────
    adx = det.get("adx", 20)
    if adx >= 35:
        _add("ADX Strong", +0.18)
    elif adx >= 25:
        _add("ADX Trending", +0.10)
    elif adx < 18:
        _add("ADX Sideways", -0.18)

    # ── Stoch RSI ────────────────────────────────────────────────────────
    stk = det.get("stoch_k", 50)
    if stk < 20:
        _add("Stoch Oversold", +0.22)
    elif stk < 50 and det.get("stoch_k", 50) > det.get("stoch_d", stk):
        _add("Stoch Building", +0.08)
    elif stk > 80:
        _add("Stoch OB", -0.20)

    # ── VWAP ─────────────────────────────────────────────────────────────
    vwap_val = det.get("vwap_val", 0)
    ltp_ref = ep.get("best_entry", 0) or ep.get("safe_entry", 0)
    if vwap_val and vwap_val > 0 and ltp_ref > 0:
        vwap_pct = (ltp_ref - vwap_val) / vwap_val * 100
        if vwap_pct > 1.0:
            _add("VWAP Above", +0.15)
        elif vwap_pct > 0.0:
            _add("VWAP Just Above", +0.05)
        elif vwap_pct > -1.0:
            _add("VWAP Just Below", -0.08)
        else:
            _add("VWAP Below", -0.18)

    # ── Candlestick ───────────────────────────────────────────────────────
    candle = det.get("candle", "")
    if "MORNING STAR" in candle:
        _add("Candle MornStar", +0.24)
    elif "BULL ENGULFING" in candle:
        _add("Candle Engulf", +0.20)
    elif "HAMMER" in candle:
        _add("Candle Hammer", +0.18)
    elif "STRONG BULL" in candle:
        _add("Candle StrBull", +0.16)
    elif "DOJI" in candle:
        _add("Candle Doji", -0.06)
    elif "BEARISH" in candle:
        _add("Candle Bearish", -0.20)

    # ── Relative Strength ─────────────────────────────────────────────────
    rs = det.get("rs_val", 1.0)
    if rs >= 1.10:
        _add("RS Very Strong", +0.38)
    elif rs >= 1.05:
        _add("RS Strong", +0.26)
    elif rs >= 1.02:
        _add("RS Outperform", +0.12)
    elif rs < 0.95:
        _add("RS Underperform", -0.32)
    elif rs < 0.98:
        _add("RS Weak", -0.14)

    # ── Breakout ──────────────────────────────────────────────────────────
    if "BREAKOUT 🚀" in det.get("breakout", ""):
        _add("Breakout Confirmed", +0.52)

    # ── Weekly ────────────────────────────────────────────────────────────
    wkly = det.get("weekly", "")
    if "ABOVE" in wkly:
        _add("Weekly Confirm", +0.24)
    elif wkly:
        _add("Weekly Down", -0.32)

    # ── OBV ───────────────────────────────────────────────────────────────
    obv = det.get("obv", "")
    if obv and ("DIVERGE" in obv or "BEARISH" in obv):
        _add("OBV Divergence", -0.35)

    # ── Red candles ────────────────────────────────────────────────────────
    red = det.get("red_candles", 0)
    if red >= 3:
        _add(f"{red} Red Candles", -0.48)
    elif red == 2:
        _add("2 Red Candles", -0.25)

    # ── R² ────────────────────────────────────────────────────────────────
    r2 = det.get("r2_val", 0.5)
    if r2 >= 0.85:
        _add("R² Clean Trend", +0.22)
    elif r2 >= 0.70:
        _add("R² Solid", +0.12)
    elif r2 < 0.30:
        _add("R² No Trend", -0.22)

    # ── Ichimoku Cloud ───────────────────────────────────────────────────────
    ichi = det.get("ichimoku", "")
    if "ABOVE CLOUD" in ichi:
        _add("Ichimoku Above Cloud", +0.20)
    elif "below kijun" in ichi.lower():
        _add("Ichimoku Below Cloud", -0.15)

    # ── ATR Percentile (volatility regime) ────────────────────────────────────
    atr_pctl = det.get("atr_percentile", 50)
    if atr_pctl >= 75:
        _add("ATR High (vol surge)", +0.12)
    elif atr_pctl < 30:
        _add("ATR Low (quiet)", -0.08)

    # ── News ───────────────────────────────────────────────────────────────
    if news_score is not None:
        ns = float(news_score)
        if ns >= 75:
            _add("News Bullish", +0.20)
        elif ns >= 65:
            _add("News Positive", +0.10)
        elif ns >= 58:
            _add("News Slight+", +0.04)
        elif ns >= 45:
            pass
        elif ns >= 35:
            _add("News Slight-", -0.04)
        elif ns >= 25:
            _add("News Negative", -0.12)
        else:
            _add("News Bearish", -0.20)

    # ── Apply signal cap (v3.7: raised to 1.5) ────────────────────────────
    sig_adj = max(min(raw_adj, _SIG_CAP), -_SIG_CAP)
    sig_clipped = abs(raw_adj) > _SIG_CAP

    # ── ATR regime penalty ─────────────────────────────────────────────────
    atr_adj = -_ATR_SCALE * ((atr_pct - _ATR_CENTRE) / _ATR_WIDTH) ** 2
    sig_breakdown[f"ATR {atr_pct:.1f}% (regime)"] = round(atr_adj, 3)

    # ── Final logit & probability ─────────────────────────────────────────
    total_lo = lo_score + sig_adj + atr_adj

    # FIX 4: Linear remap of sigmoid output to realistic [low_cap, high_cap] range.
    # raw_p ∈ (0,1) from sigmoid is rescaled so that:
    #   raw_p → 0  maps to low_cap  (15%  — no setup is hopeless)
    #   raw_p → 1  maps to high_cap (73%  — no setup is near-certain)
    # This eliminates fantasy 85-95% outputs while preserving rank-order.
    raw_p = _sigmoid(total_lo)
    low_cap = 0.15
    high_cap = 0.73
    p_win = low_cap + (high_cap - low_cap) * raw_p

    # ── Confidence interval ────────────────────────────────────────────────
    ci_lo, ci_hi = _wilson_ci(p_win, _N_EFF_BASE)

    # ── Target hit probabilities & EV ──────────────────────────────────────
    p_loss = 1.0 - p_win
    p_t1 = p_win * 0.95
    p_t2 = p_t1 * 0.72
    p_t3 = p_t2 * 0.45
    t1_pct = ep.get("t1_pct", 6.0)
    t2_pct = ep.get("t2_pct", 11.0)
    t3_pct = ep.get("t3_pct", 16.0)
    sl_pct = ep.get("sl_pct", 5.0)
    ev_o1 = (1.0 - p_t1) * (-sl_pct)
    ev_o2 = (p_t1 - p_t2) * (0.40 * t1_pct - 0.60 * sl_pct)
    ev_o3 = (p_t2 - p_t3) * (0.40 * t1_pct + 0.40 * t2_pct - 0.20 * sl_pct)
    ev_o4 = p_t3 * (0.40 * t1_pct + 0.40 * t2_pct + 0.20 * t3_pct)
    ev_total = ev_o1 + ev_o2 + ev_o3 + ev_o4
    if p_t1 > 0:
        avg_win = (
            (p_t1 - p_t2) * (0.40 * t1_pct - 0.60 * sl_pct)
            + (p_t2 - p_t3) * (0.40 * t1_pct + 0.40 * t2_pct - 0.20 * sl_pct)
            + p_t3 * (0.40 * t1_pct + 0.40 * t2_pct + 0.20 * t3_pct)
        ) / p_t1
    else:
        avg_win = t1_pct * 0.40
    avg_loss = sl_pct
    b_k = avg_win / avg_loss if avg_loss > 0 else 1.0
    kelly_raw = (p_t1 * b_k - (1 - p_t1)) / b_k if b_k > 0 else 0.0
    kelly = max(
        0, min(kelly_raw, 0.25)
    )  # FIX 5: hard cap at 25% — prevents explosion in regime shifts
    half_kelly = kelly / 2
    kelly_pct = round(kelly * 100, 1)
    if ev_total >= 3.0:
        ev_q = "EXCELLENT 🟢🟢"
    elif ev_total >= 1.8:
        ev_q = "GOOD 🟢"
    elif ev_total >= 0.8:
        ev_q = "ACCEPTABLE 🟡"
    elif ev_total >= 0.0:
        ev_q = "MARGINAL ⚠️"
    else:
        ev_q = "NEGATIVE ❌ SKIP"
    top_sigs = dict(
        sorted(sig_breakdown.items(), key=lambda x: abs(x[1]), reverse=True)[:6]
    )
    return {
        "p_win": round(p_win * 100, 1),
        "p_loss": round(p_loss * 100, 1),
        "ci_lo": round(ci_lo * 100, 1),
        "ci_hi": round(ci_hi * 100, 1),
        "n_eff": _N_EFF_BASE,
        "lo_score": round(lo_score, 3),
        "sig_adj_raw": round(raw_adj, 3),
        "sig_adj_capped": round(sig_adj, 3),
        "sig_clipped": sig_clipped,
        "atr_adj": round(atr_adj, 3),
        "log_odds_total": round(total_lo, 3),
        "sig_breakdown": top_sigs,
        "p_t1": round(p_t1 * 100, 1),
        "p_t2": round(p_t2 * 100, 1),
        "p_t3": round(p_t3 * 100, 1),
        "ev_pct": round(ev_total, 2),
        "ev_quality": ev_q,
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "kelly_pct": round(kelly_pct, 1),
        "half_kelly": round(half_kelly * 100, 1),
        "market_trend": market_trend,
        "news_score": news_score,
        "win_rate": round(p_win * 100, 1),
        "loss_rate": round(p_loss * 100, 1),
    }


def get_grade(score, p_win=None, atr_pct=None, market_trend=None):
    grade_order = {"A+": 0, "A": 1, "B": 2, "C": 3, "D": 4}
    if score >= 82:
        tech_grade, tech_sig = "A+", "STRONG BUY 🟢🟢"
    elif score >= 70:
        tech_grade, tech_sig = "A", "BUY 🟢"
    elif score >= 58:
        tech_grade, tech_sig = "B", "WATCH 🟡"
    elif score >= 45:
        tech_grade, tech_sig = "C", "NEUTRAL ⚪"
    else:
        tech_grade, tech_sig = "D", "AVOID 🔴"
    if p_win is None:
        return tech_grade, tech_sig, tech_grade, None
    if p_win < 45.0:
        cap_grade, threshold = "C", "< 45%"
    elif p_win < 50.0:
        cap_grade, threshold = "B", "< 50%"
    elif p_win < 55.0:
        cap_grade, threshold = "A", "< 55%"
    else:
        return tech_grade, tech_sig, tech_grade, None
    if grade_order.get(tech_grade, 4) >= grade_order.get(cap_grade, 4):
        return tech_grade, tech_sig, tech_grade, None
    reasons = []
    wait_for = []
    if atr_pct and atr_pct >= 4.0:
        reasons.append(f"ATR {atr_pct:.1f}% (wide stops)")
        wait_for.append("ATR < 4%")
    if market_trend == "BEARISH":
        reasons.append("BEARISH market")
        wait_for.append("NIFTY > EMA20")
    if not reasons:
        reasons.append(f"P(Win)={p_win:.0f}%")
    wait_str = " OR ".join(wait_for) if wait_for else "conditions improve"
    override_reason = (
        f"Quant override: P(Win)={p_win:.0f}% {threshold} threshold  "
        f"[{', '.join(reasons)}]\n"
        f"  Strong setup, wrong conditions. Watch for: {wait_str}"
    )
    return cap_grade, "SPECULATIVE ⚠️", tech_grade, override_reason


# ═══════════════════════════════════════════════════════════════════════════
#  PER-STOCK ANALYSIS  (market_trend as explicit arg — FIX 2 from v3.6)
# ═══════════════════════════════════════════════════════════════════════════


def analyze(row, session, market_trend=None):
    try:
        df = get_data(row["ticker"], session)
        if df.empty or len(df) < 30:
            return None
        q = build_quote(df, session)
        if not q or q["ltp"] <= 0:
            return None
        if q["ltp"] < MIN_PRICE:
            return None
        avg_vol = (
            float(df["volume"].tail(20).mean())
            if len(df) >= 20
            else float(df["volume"].mean())
        )
        if avg_vol < MIN_VOLUME_LAKH * 100000:
            return None
        sc, det = swing_score(df, q, session)
        if sc < MIN_SWING_SCORE:
            return None
        # ── IMPROVEMENT 1: Market-aware score penalty ────────────────────
        # swing_score() is market-blind; it scores each stock on pure technicals.
        # In BEARISH conditions the whole market is against the trade — apply
        # a direct score penalty so only the strongest setups survive as BUY.
        #   BEARISH : -15 pts → effective BUY threshold becomes score ≥ 85
        #   NEUTRAL : -5  pts → effective BUY threshold becomes score ≥ 75
        # This is stored in det for transparency in the detail card.
        if market_trend == "BEARISH":
            _mpen = 15
        elif market_trend == "NEUTRAL":
            _mpen = 5
        else:
            _mpen = 0
        if _mpen:
            sc = max(sc - _mpen, 0)
            det["market_penalty"] = f"−{_mpen} ({market_trend} market)"
        else:
            det["market_penalty"] = ""
        if sc < MIN_SWING_SCORE:
            return None
        news = None
        if NEWS_ENABLED:
            try:
                news = analyse_news(row["symbol"], row["ticker"])
                sc = max(min(sc + news.get("delta", 0), 100), 0)
            except:
                news = None
        av = float(_atr(df, 14).iloc[-1])
        ep = calc_entry_exit(
            df,
            q,
            det.get("st_line", q["ltp"]),
            av,
            det.get("e20", q["ltp"]),
            det.get("e50", q["ltp"]),
        )
        _news_score = news["score"] if news else None
        qp = calc_quant_probability(
            sc,
            det,
            ep,
            det.get("atr_pct", 2.0),
            news_score=_news_score,
            market_trend=market_trend,
        )
        gr, sig, tech_gr, override_reason = get_grade(
            sc,
            p_win=qp["p_win"],
            atr_pct=det.get("atr_pct", 2.0),
            market_trend=market_trend,
        )
        rd = det.get("st_dist_raw", float("nan"))
        if np.isnan(rd):
            st_dist_str = "N/A"
        elif abs(rd) < 0.005:
            st_dist_str = f"{rd:+.3f}%"
        else:
            st_dist_str = f"{rd:+.2f}%"
        sector = get_sector(row["symbol"])
        return {
            "symbol": row["symbol"],
            "ltp": round(q["ltp"], 2),
            "change_pct": round(q["change_pct"], 2),
            "score": sc,
            "grade": gr,
            "signal": sig,
            "tech_grade": tech_gr,
            "override_reason": override_reason,
            "sector": sector,
            "rsi": det.get("rsi", 50),
            "adx": det.get("adx", 0),
            "vol_ratio": det.get("vol_ratio", 1.0),
            "supertrend": det.get("supertrend", "N/A"),
            "st_dist": round(rd, 4) if not np.isnan(rd) else 0.0,
            "st_dist_str": st_dist_str,
            "ema": det.get("ema", "N/A"),
            "macd": det.get("macd", "N/A"),
            "rsi_sig": det.get("rsi_sig", "N/A"),
            "vol_sig": det.get("vol_sig", "N/A"),
            "adx_sig": det.get("adx_sig", "N/A"),
            "bb": det.get("bb", "N/A"),
            "candle": det.get("candle", "NONE"),
            "52w": det.get("52w", "N/A"),
            "gap": det.get("gap", "N/A"),
            "red_candles": det.get("red_candles", 0),
            "weekly": det.get("weekly", "N/A"),
            "obv": det.get("obv", "N/A"),
            "rs": det.get("rs", "N/A"),
            "rs_val": det.get("rs_val", 1.0),
            "vwap": det.get("vwap", "N/A"),
            "vwap_val": det.get("vwap_val", 0.0),
            "sr": det.get("sr", "N/A"),
            "sr_level": det.get("sr_level", 0.0),
            "r2": det.get("r2", "N/A"),
            "r2_val": det.get("r2_val", 0.5),
            "stoch": det.get("stoch", "N/A"),
            "stoch_k": det.get("stoch_k", 50.0),
            "stoch_d": det.get("stoch_d", 50.0),
            "roc": det.get("roc", "N/A"),
            "roc10": det.get("roc10", 0.0),
            "roc20": det.get("roc20", 0.0),
            "breakout": det.get("breakout", "N/A"),
            "body": det.get("body", "N/A"),
            "st_dir": det.get("st_dir", 0),
            "block_trend": det.get("block_trend", 0),
            "block_momentum": det.get("block_momentum", 0),
            "block_structure": det.get("block_structure", 0),
            "vol_filter": det.get("vol_filter", "NORMAL ✅"),
            "atr_pct": det.get("atr_pct", 2.0),
            "market_penalty": det.get("market_penalty", ""),
            # v3.7: volume momentum fields
            "vol_trend_pct": det.get("vol_trend_pct", 0.0),
            "vol_bull_confirm": det.get("vol_bull_confirm", 0),
            "vol_surge_streak": det.get("vol_surge_streak", 0),
            "vol_diverge": det.get("vol_diverge", False),
            "vol_momentum_label": det.get("vol_momentum_label", "N/A"),
            # quant probability
            "p_win": qp["p_win"],
            "p_loss": qp["p_loss"],
            "ci_lo": qp["ci_lo"],
            "ci_hi": qp["ci_hi"],
            "n_eff": qp["n_eff"],
            "p_t1": qp["p_t1"],
            "p_t2": qp["p_t2"],
            "p_t3": qp["p_t3"],
            "ev_pct": qp["ev_pct"],
            "ev_quality": qp["ev_quality"],
            "kelly_pct": qp["kelly_pct"],
            "half_kelly": qp["half_kelly"],
            "log_odds_total": qp["log_odds_total"],
            "sig_breakdown": qp["sig_breakdown"],
            "avg_win": qp["avg_win"],
            "avg_loss": qp["avg_loss"],
            "win_rate": qp["win_rate"],
            "loss_rate": qp["loss_rate"],
            "news": news,
            "news_score": news["score"] if news else 50,
            "news_sentiment": news["sentiment"] if news else "NEUTRAL 🟡",
            "news_delta": news["delta"] if news else 0,
            "news_headline": news["top_headline"] if news else "",
            "news_count": news["article_count"] if news else 0,
            **ep,
        }
    except:
        return None


# ═══════════════════════════════════════════════════════════════════════════
#  SCANNER
# ═══════════════════════════════════════════════════════════════════════════


def run_scan(stocks_df, session, quiet=False, market_trend=None):
    total = min(len(stocks_df), SCAN_COUNT)
    stocks = stocks_df.head(total)
    if not quiet:
        sess_label = SESSION_LABEL.get(session, "")
        print(f"  📊 Scanning {total} stocks  {sess_label}")
        print(f"  ⏳ Estimated: ~{total//MAX_WORKERS*2}–{total//MAX_WORKERS*4}s\n")
    results = []
    done = failed = 0
    t0 = time.time()
    reset_nifty_cache()
    get_nifty_data()
    init_sector_cache(stocks)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        fs = {
            ex.submit(analyze, row, session, market_trend): row["symbol"]
            for _, row in stocks.iterrows()
        }
        for f in as_completed(fs):
            sym = fs[f]
            done += 1
            eta = (total - done) * (time.time() - t0) / done if done else 0
            try:
                r = f.result()
                if r:
                    results.append(r)
                    tag = f"✓ {r['score']:>3}/100  {r['signal']}  ST:{r['st_dist_str']}"
                else:
                    failed += 1
                    tag = "○ below threshold"
            except Exception as e:
                failed += 1
                tag = f"✗ {str(e)[:25]}"
            if not quiet:
                print(
                    f"  [{done:>4}/{total}] {sym:<15} {tag:<50}| Found:{len(results):>3} | ETA:{int(eta)}s  ",
                    end="\r",
                    flush=True,
                )
    if not quiet:
        print(
            f"\n\n  ✅ Done in {int(time.time()-t0)}s  |  Qualifying: {len(results)}  |  Skipped: {failed}\n"
        )
    return sorted(results, key=lambda x: x["score"], reverse=True)


# ═══════════════════════════════════════════════════════════════════════════
#  REPORT DISPLAY
# ═══════════════════════════════════════════════════════════════════════════


def show_report(results, market_trend_info, session):
    if not results:
        print(f"\n  {_c('⚠️  No qualifying stocks.', C.YLW)}\n")
        return
    df = pd.DataFrame(results)
    buy = df[df["score"] >= 70].sort_values("score", ascending=False)
    watch = df[(df["score"] >= 58) & (df["score"] < 70)].sort_values(
        "st_dist", ascending=True
    )
    _print_scan_banner(market_trend_info, session, results)
    if session in ("POSTMARKET", "WEEKEND"):
        print(
            f"\n  {_c('ℹ️  AFTER HOURS:', C.YLW + C.BOLD)} EOD prices shown. {_c('Best entry time: tomorrow 10–11 AM.', C.GRY)}\n"
        )
    print(_section_header("BUY SIGNALS", "🟢", C.GRN))
    if buy.empty:
        print(f"  {_c('None — check Watch List below.', C.GRY)}\n")
    else:
        print()
        print(
            _c(
                f"  {'SYMBOL':<12}  {'LTP':>11}  {'CHG%':>8}  {'ST DIST':>9}  {'SCR':>3} {'SIGNAL BAR':<12}  {'GR':>4}  {'RSI':>9}  {'ADX':>9}  {'VOL':>7}  {'P(WIN)':>7}  {'EV':>7}  SECTOR",
                C.BOLD + C.GRY,
            )
        )
        print(_c("  " + "─" * 118, C.GRY))
        for line in _render_buy_table(buy):
            print(line)
        print()
    if not watch.empty:
        print(_section_header("WATCH LIST", "🟡", C.YLW))
        print()
        print(
            _c(
                f"  {'SYMBOL':<12}  {'LTP':>11}  {'CHG%':>8}  {'ST DIST':>9}  {'SCR':>3} {'BAR':<12}  {'RSI':>9}  {'ADX':>9}  │  {'SUPERTREND':<20}  {'T1':>11}  {'SL':>11}",
                C.BOLD + C.GRY,
            )
        )
        print(_c("  " + "─" * 118, C.GRY))
        for line in _render_watch_table(watch):
            print(line)
        print()
    if "sector" in df.columns:
        print(_section_header("SECTOR BREAKDOWN", "📊", C.CYN))
        print()
        sector_buy = buy["sector"].value_counts() if not buy.empty else pd.Series()
        for sec, cnt in sector_buy.head(8).items():
            bar = _bar(cnt, max(sector_buy.values) if len(sector_buy) else 1, width=20)
            print(
                f"  {_sector_badge(sec):<30}  {bar}  {_c(str(cnt), C.BOLD + C.WHT)} stocks"
            )
        print()
    print(_divider("─"))
    print(f"  {_c('📋 EXECUTION GUIDE', C.BOLD + C.CYN)}")
    print(_divider("─"))
    for guide_line in [
        f"  {_c('ENTRY:', C.BOLD)}  Best → limit order at support  │  Safe → market order  │  Dip → wait 0.5%",
        f"  {_c('STOP :', C.BOLD)}  Place GTT immediately. After T1 hit → shift SL to Trailing SL.",
        f"  {_c('BOOK  :', C.BOLD)} T1 → sell {_c('40%', C.YLW)}  │  T2 → sell {_c('40%', C.YLW)}  │  T3 → trail {_c('20%', C.YLW)}",
        f"  {_c('ST DIST:', C.BOLD)} {_c('+X.XX%', C.GRN)} = above ST support ✅   {_c('-X.XX%', C.ORG)} = below ST band (needs breakout)",
    ]:
        print(guide_line)
    print()


def show_top5_detail(results, n=5):
    grade_order = {"A+": 0, "A": 1, "B": 2, "C": 3, "D": 4}
    top = sorted(
        results,
        key=lambda x: (grade_order.get(x.get("grade", "D"), 4), -x.get("score", 0)),
    )[:n]
    if not top:
        print(f"\n  {_c('No results to detail.', C.GRY)}\n")
        return
    print("\n" + _c("═" * _W, C.GOLD))
    print(
        _c(
            f"  🔬  DEEP ANALYSIS — TOP {len(top)} BEST SETUPS".ljust(_W),
            C.BOLD + C.GOLD,
        )
    )
    print(_c("═" * _W, C.GOLD))
    for rank, r in enumerate(top, 1):
        for line in _card_header_lines(rank, r):
            print(line)
        print(f"\n  {_c('INDICATOR SPARKLINE', C.DIM)}")
        print(f"  {_signal_sparkline(r)}\n")
        bt = r.get("block_trend", 0)
        bm = r.get("block_momentum", 0)
        bs = r.get("block_structure", 0)
        total_score = r.get("score", 0)
        print(
            f"  {_c('SCORE BREAKDOWN  (Trend 40 + Momentum 30 + Structure 30 = 100)', C.BOLD)}"
        )
        print()
        print(
            f"  TREND      {_bar(bt,40,20)}  {_c(f'{bt:>2}/40', C.BOLD+(C.GRN if bt>=30 else C.YLW))}"
        )
        print(
            f"  MOMENTUM   {_bar(bm,30,20)}  {_c(f'{bm:>2}/30', C.BOLD+(C.GRN if bm>=22 else C.YLW))}"
        )
        print(
            f"  STRUCTURE  {_bar(bs,30,20)}  {_c(f'{bs:>2}/30', C.BOLD+(C.GRN if bs>=22 else C.YLW))}"
        )
        print(
            f"  TOTAL      {_score_bar(total_score,20)}  {_c(f'{total_score:>3}/100', C.BOLD+C.WHT)}"
        )
        print()
        print(_c("  " + "─" * 74, C.GRY))
        print(
            f"  {_c('⚡ QUANT PROBABILITY ENGINE  (v3.7 — recalibrated sigmoid)', C.BOLD+C.PUR)}"
        )
        for line in _probability_display(r):
            print(line)
        sig_bd = r.get("sig_breakdown", {})
        if sig_bd:
            print()
            print(f"  {_c('Signal contributors:', C.GRY)}")
            for line in _quant_signals_display(sig_bd):
                print(line)
        print()
        # v3.7: show volume momentum detail
        vm_label = r.get("vol_momentum_label", "")
        if vm_label and vm_label != "N/A":
            vt = r.get("vol_trend_pct", 0)
            bc = r.get("vol_bull_confirm", 0)
            ss = r.get("vol_surge_streak", 0)
            vdiv = r.get("vol_diverge", False)
            vt_col = C.GRN if vt > 3 else (C.RED if vt < -5 else C.YLW)
            print(
                f"  {_c('📊 VOL MOMENTUM', C.BOLD+C.TEAL)}  "
                f"{_c(f'Trend:{vt:+.1f}%/bar', vt_col)}  "
                f"P↑V↑:{_c(f'{bc}/5', C.GRN if bc>=3 else C.YLW)}  "
                f"Streak:{_c(str(ss), C.GRN if ss>=3 else C.GRY)}d  "
                f"{'⚠️ DIVERGE' if vdiv else ''}"
            )
            print(f"  {_c(vm_label, C.GRY)}")
            print()
        print(_c("  " + "─" * 74, C.GRY))
        print(f"  {_c('📐 TRADE PLAN', C.BOLD+C.CYN)}")
        for line in _entry_exit_display(r):
            print(line)
        print()
        print(_c("  " + "─" * 74, C.GRY))
        print(f"  {_c('📊 ALL INDICATORS', C.BOLD+C.CYN)}")
        print()
        for line in _indicators_grid(r):
            print(line)
        print()
        mpen = r.get("market_penalty", "")
        if mpen:
            print(_c("  " + "─" * 74, C.GRY))
            print(
                f"  {_c('🌐 MARKET PENALTY', C.BOLD+C.RED)}  {_c(mpen, C.RED)}  "
                f"{_c('— macro headwind deducted from raw score', C.GRY)}"
            )
            print()
        override = r.get("override_reason", "")
        if isinstance(override, str) and override:
            print(_c("  " + "─" * 74, C.GRY))
            print(f"  {_c('⚠️  QUANT OVERRIDE NOTE', C.BOLD+C.YLW)}")
            for oline in override.strip().split("\n"):
                print(f"  {_c(oline, C.YLW)}")
            print()
        news = r.get("news")
        print(_c("  " + "─" * 74, C.GRY))
        for line in _news_summary_lines(news):
            print(line)
        print()
        print(_c("▒" * _W, C.GRY + C.DIM))
    print("\n" + _c("═" * _W, C.GOLD))
    print(f"  {_c('📋 TOP PICKS COMPARISON', C.BOLD+C.GOLD)}")
    print(_c("═" * _W, C.GOLD))
    print()
    tbl_rows = []
    for rank, r in enumerate(top, 1):
        tbl_rows.append(
            [
                f"#{rank} {r.get('symbol','')}",
                f"₹{r.get('ltp',0):,.2f}",
                f"{r.get('change_pct',0):+.2f}%",
                f"{r.get('score',0)}/100",
                r.get("grade", "?"),
                f"{r.get('p_win',0):.0f}%",
                f"{r.get('ev_pct',0):+.2f}%",
                r.get("ev_quality", "").split()[0],
                f"₹{r.get('best_entry',0):,.2f}",
                f"₹{r.get('stop_loss',0):,.2f}",
                f"₹{r.get('t1',0):,.2f}",
                f"{r.get('rr1',0):.1f}×",
                r.get("sector", ""),
            ]
        )
    print(
        tabulate(
            tbl_rows,
            headers=[
                "Stock",
                "LTP",
                "Chg%",
                "Score",
                "Grade",
                "P(Win)",
                "EV",
                "EV Quality",
                "Entry",
                "SL",
                "T1",
                "RR1",
                "Sector",
            ],
            tablefmt="rounded_outline",
            numalign="right",
            stralign="left",
        )
    )
    print(
        f"\n  {_c('✅ Deep analysis complete — verify with fresh EOD data before entry.', C.GRY)}"
    )
    print(_c("═" * _W, C.GOLD) + "\n")


# ═══════════════════════════════════════════════════════════════════════════
#  ASYNC LIVE MONITOR  (v3.7 — aiohttp + in-place terminal table)
#
#  Architecture — three concurrent asyncio coroutines:
#    scan_task    : full stock scan every MONITOR_INTERVAL_MINUTES
#                   (blocking yfinance calls run in ThreadPoolExecutor)
#    ltp_task     : polls Upstox /v2/market-quote/ltp every LIVE_REFRESH_INTERVAL
#                   via aiohttp (true async HTTP — no thread blocked)
#    display_task : calls LiveBuyTable.render() every LIVE_REFRESH_INTERVAL
#
#  LiveBuyTable layout
#    ┌─ STATIC (printed once, never re-drawn) ──────────────┐
#    │ banner     (3 lines)                                  │
#    │ col header + separator (2 lines)                      │
#    └───────────────────────────────────────────────────────┘
#    ┌─ REFRESH ZONE (cursor moved up + overwritten each tick) ─┐
#    │ status bar   (1 line)  ← timestamp / NIFTY / next-scan   │
#    │ separator    (1 line)                                     │
#    │ data rows    (LIVE_MAX_BUY_ROWS lines, blank-padded)      │
#    │ footer       (1 line)  ← totals / legend                  │
#    └────────────────────────────────────────────────────────────┘
#
#  Δ% column  = (live LTP − scan LTP) / scan LTP × 100
#  ● gold LTP = Upstox live;  ○ grey LTP = cached EOD
# ═══════════════════════════════════════════════════════════════════════════

# ── Upstox helpers ────────────────────────────────────────────────────────

_instruments_df = None
_ikey_cache: dict = {}
_upstox_token = None


def _get_upstox_token() -> str | None:
    global _upstox_token
    if _upstox_token:
        return _upstox_token
    try:
        with open(ACCESS_TOKEN_FILE) as f:
            _upstox_token = f.read().strip()
        return _upstox_token
    except FileNotFoundError:
        return None


def _load_instruments() -> pd.DataFrame:
    global _instruments_df
    if _instruments_df is not None:
        return _instruments_df
    try:
        r = requests.get(UPSTOX_INSTRUMENTS_URL, timeout=30)
        with gzip.open(io.BytesIO(r.content), "rt") as f:
            _instruments_df = pd.read_csv(f)
    except Exception:
        _instruments_df = pd.DataFrame()
    return _instruments_df


def _get_ikey(symbol: str) -> str | None:
    if symbol in _ikey_cache:
        return _ikey_cache[symbol]
    df = _instruments_df
    if df is None or df.empty:
        return None
    m = df[
        (df["tradingsymbol"].str.upper() == symbol.upper())
        & df["instrument_key"].str.startswith("NSE_EQ")
    ]
    key = m.iloc[0]["instrument_key"] if not m.empty else None
    _ikey_cache[symbol] = key
    return key


def _fetch_ltp_batch(ikeys: list) -> dict:
    """
    Synchronous Upstox LTP fetch — used by the executor fallback path
    when aiohttp is not installed.
    Returns {normalised_key: ltp_float}  (separator normalised to ÷).
    """
    token = _get_upstox_token()
    if not token or not ikeys:
        return {}
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
        "Api-Version": "2.0",
    }
    result: dict = {}
    for i in range(0, len(ikeys), 100):
        chunk = ikeys[i : i + 100]
        try:
            r = requests.get(
                UPSTOX_LTP_URL,
                headers=headers,
                params={"instrument_key": ",".join(chunk)},
                timeout=8,
            )
            if r.status_code == 200:
                data = r.json().get("data", {})
                for resp_key, val in data.items():
                    ltp = (
                        val.get("last_price")
                        or val.get("ltp")
                        or val.get("close_price")
                    )
                    if ltp:
                        result[resp_key] = float(ltp)
        except Exception as ex:
            logging.getLogger("trending").warning(f"_fetch_ltp_batch: {ex}")
    return result


def is_scan_time() -> bool:
    now = datetime.now()
    t = now.strftime("%H:%M")
    return MONITOR_START_TIME <= t <= MONITOR_END_TIME and now.weekday() < 5


# ── Async Upstox LTP fetch ────────────────────────────────────────────────


async def _async_fetch_ltp(
    session_http: "aiohttp.ClientSession", ikeys: list, token: str
) -> dict:
    """
    True-async GET to Upstox /v2/market-quote/ltp for up to 100 keys per call.
    Returns {instrument_key_str: ltp_float}.

    IMPORTANT: aiohttp percent-encodes '|' as %7C which Upstox rejects.
    We build the query string manually with urllib.parse.quote(safe='|,')
    so pipe and comma pass through unencoded — same behaviour as requests.
    """
    import urllib.parse

    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
        "Api-Version": "2.0",
    }
    result: dict = {}
    log = logging.getLogger("trending")
    for i in range(0, len(ikeys), 100):
        chunk = ikeys[i : i + 100]
        # Build URL with safe pipe chars — avoid aiohttp's aggressive encoding
        qs = urllib.parse.quote(",".join(chunk), safe="|,")
        full_url = f"{UPSTOX_LTP_URL}?instrument_key={qs}"
        try:
            async with session_http.get(
                full_url,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=6),
            ) as resp:
                body = await resp.json(content_type=None)
                if resp.status == 200:
                    data = body.get("data", {})
                    for k, v in data.items():
                        ltp = (
                            v.get("last_price") or v.get("ltp") or v.get("close_price")
                        )
                        if ltp:
                            result[k] = float(ltp)
                else:
                    log.debug(
                        f"Upstox LTP HTTP {resp.status}: "
                        f"{body.get('errors') or body.get('message', '')}"
                    )
        except Exception as ex:
            log.warning(f"_async_fetch_ltp chunk {i//100}: {type(ex).__name__}: {ex}")
    return result


# ── LiveBuyTable ───────────────────────────────────────────────────────────


class LiveBuyTable:
    """
    Terminal-resident in-place table.
    Only the REFRESH ZONE is overwritten on each tick; the static
    header is printed once and the cursor never goes back past it.
    """

    # Column header (plain text — colour applied separately)
    _COL_HDR = (
        f"  {'#':>3}  {'SYMBOL':<13}"
        f"{'LTP':>11}{'Δ%':>7}  "
        f"{'SCR':>3} {'GR':>2}  "
        f"{'P(W)':>5}{'EV':>6}  "
        f"{'ST DIST':>8}  {'VT':>5}  "
        f"{'RSI':>5} {'ADX':>5} {'VOL':>5}  "
        f"SECTOR"
    )

    def __init__(self, max_rows: int = LIVE_MAX_BUY_ROWS):
        self.max_rows = max_rows
        self._first = True
        self._refresh_h = max_rows + 3  # status + sep + rows + footer
        self._scan_ltps: dict = {}  # symbol → LTP at scan time

    # ── Public ────────────────────────────────────────────────────────────

    def seed_scan_ltps(self, results: list):
        """Store baseline LTPs after each scan (used for Δ% calculation)."""
        self._scan_ltps = {r["symbol"]: r.get("ltp", 0) for r in results}

    def render(
        self,
        buy_results: list,
        live_ltp: dict,
        scan_time: str,
        session: str,
        mt_label: str,
        nifty_ltp: float,
        ltp_ok: bool,
        next_scan_secs: int,
        ltp_err: str = "",
    ):
        """
        First call  → print static header then refresh zone.
        Later calls → move cursor up refresh_h lines, overwrite refresh zone.
        """
        lines = (
            [
                self._status_line(
                    scan_time, mt_label, nifty_ltp, ltp_ok, next_scan_secs, session
                ),
                _c("─" * _W, C.GRY),
            ]
            + self._data_rows(buy_results, live_ltp)
            + [self._footer_line(buy_results, live_ltp, ltp_err)]
        )

        if self._first:
            self._print_static_header()
            self._first = False
            for ln in lines:
                sys.stdout.write(f"\033[2K{ln}\n")
        else:
            sys.stdout.write(f"\033[{self._refresh_h}A")
            for ln in lines:
                sys.stdout.write(f"\033[2K{ln}\n")
        sys.stdout.flush()

    def force_redraw(self):
        """Call after scan output scrolls the terminal — next render() reprints header."""
        self._first = True

    # ── Private helpers ───────────────────────────────────────────────────

    def _print_static_header(self):
        print(_c("▓" * _W, C.BG_NAVY + C.GRY))
        print(
            _c(
                f"  🟢 LIVE BUY SIGNALS — Async Monitor  │  "
                f"{PERIOD['label']} Hold  │  "
                f"Max rows: {self.max_rows}".ljust(_W),
                C.BG_NAVY + C.BOLD + C.GOLD,
            )
        )
        print(_c("▓" * _W, C.BG_NAVY + C.GRY))
        print(_c(self._COL_HDR, C.BOLD + C.GRY))
        print(_c("═" * _W, C.GRY))

    def _status_line(
        self,
        scan_time: str,
        mt_label: str,
        nifty_ltp: float,
        ltp_ok: bool,
        next_scan_secs: int,
        session: str,
    ) -> str:
        mt_col = (
            C.GRN
            if mt_label == "BULLISH"
            else (C.RED if mt_label == "BEARISH" else C.YLW)
        )
        icon = TREND_ICON.get(mt_label, "⚪")
        src = (
            _c("● UPSTOX LIVE", C.GRN + C.BOLD) if ltp_ok else _c("○ EOD CACHE ", C.GRY)
        )
        ts = datetime.now().strftime("%H:%M:%S")
        m, s = divmod(max(next_scan_secs, 0), 60)
        sess = SESSION_LABEL.get(session, "")
        return (
            f"  {_c(ts, C.BOLD + C.WHT)}  │  "
            f"NIFTY {icon} {_c(f'₹{nifty_ltp:,.0f}', C.BOLD + mt_col)} "
            f"{_c(mt_label, mt_col)}  │  "
            f"Scan: {_c(scan_time, C.CYN)}  │  "
            f"{src}  │  "
            f"Next: {_c(f'{m:02d}:{s:02d}', C.GRY)}  "
            f"{sess}"
        )

    def _data_rows(self, buy_results: list, live_ltp: dict) -> list:
        rows = [
            self._fmt_row(i + 1, r, live_ltp)
            for i, r in enumerate(buy_results[: self.max_rows])
        ]
        # Pad with blank lines so we always overwrite all max_rows slots
        while len(rows) < self.max_rows:
            rows.append("")
        return rows

    def _fmt_row(self, rank: int, r: dict, live_ltp: dict) -> str:
        sym = r.get("symbol", "")
        scan_l = r.get("ltp", 0)
        ltp = live_ltp.get(sym, scan_l)
        base = self._scan_ltps.get(sym, scan_l) or scan_l
        delta = ((ltp - base) / base * 100) if base else 0.0

        score = int(r.get("score", 0))
        grade = r.get("grade", "?")
        pw = r.get("p_win", 50)
        ev = r.get("ev_pct", 0)
        st = r.get("st_dist_str", "N/A")
        rsi = r.get("rsi", 0)
        adx = r.get("adx", 0)
        vr = r.get("vol_ratio", 0)
        vt = r.get("vol_trend_pct", 0.0)
        vdiv = r.get("vol_diverge", False)
        sector = r.get("sector", "")[:8]

        is_live = sym in live_ltp
        ltp_c = C.GOLD if is_live else C.GRY
        chg_c = C.GRN if delta >= 0 else C.RED
        st_c = C.GRN if "+" in str(st) else C.ORG
        pw_c = C.GRN if pw >= 60 else (C.YLW if pw >= 50 else C.RED)
        ev_c = C.GRN if ev >= 1.5 else (C.YLW if ev >= 0 else C.RED)
        gr_bg = C.BG_GRN + C.BLK + C.BOLD if "A" in grade else C.BG_YLW + C.BLK
        vt_c = C.RED if vdiv else (C.GRN if vt > 5 else (C.YLW if vt > 0 else C.GRY))
        vt_s = f"{'⚠' if vdiv else ''}{vt:+.0f}%"

        return (
            f"  {_c(f'{rank:>3}', C.GRY)}  "
            f"{_c(f'{sym:<13}', C.BOLD + C.WHT)}"
            f"{_c(f'₹{ltp:>9,.2f}', ltp_c)}"
            f"{_c(f'{delta:>+6.1f}%', chg_c)}  "
            f"{_c(f'{score:>3}', C.BOLD)} "
            f"{_c(f'{grade:>2}', gr_bg)}  "
            f"{_c(f'{pw:>4.0f}%', pw_c)}"
            f"{_c(f'{ev:>+5.1f}%', ev_c)}  "
            f"{_c(f'{st:>8}', st_c)}  "
            f"{_c(f'{vt_s:>5}', vt_c)}  "
            f"{_c(f'{rsi:>5.1f}', C.CYN)} "
            f"{_c(f'{adx:>5.1f}', C.PUR)} "
            f"{_c(f'{vr:>4.1f}×', C.YLW)}  "
            f"{_c(sector, C.GRY)}"
        )

    def _footer_line(self, buy_results: list, live_ltp: dict, ltp_err: str = "") -> str:
        n = len(buy_results)
        n_live = sum(1 for r in buy_results if r["symbol"] in live_ltp)
        avg_pw = (sum(r.get("p_win", 50) for r in buy_results) / n) if n else 0
        avg_ev = (sum(r.get("ev_pct", 0) for r in buy_results) / n) if n else 0
        n_div = sum(1 for r in buy_results if r.get("vol_diverge"))
        # Show market penalty if active on any buy result
        mpen_str = ""
        if buy_results:
            mp = buy_results[0].get("market_penalty", "")
            if mp:
                mpen_str = f"  │  {_c(mp, C.RED)}"
        err_part = (
            f"  ⚠️  {_c(ltp_err[:40], C.RED)}"
            if ltp_err
            else f"  │  {_c('● live LTP  ○ EOD  Δ% vs scan price', C.DIM)}"
        )
        return (
            f"  {_c(f'{n} BUY signals', C.BOLD + C.GRN)}  │  "
            f"{_c(f'{n_live}/{n} live', C.GRN if n_live else C.GRY)}  │  "
            f"Avg P(W): {_c(f'{avg_pw:.0f}%', C.CYN)}  │  "
            f"Avg EV: {_c(f'{avg_ev:+.2f}%', C.GRN if avg_ev > 0 else C.RED)}  │  "
            f"Vol Diverge: {_c(str(n_div), C.RED if n_div else C.GRY)}"
            f"{mpen_str}"
            f"{err_part}"
        )


# ── Main async monitor entry point ────────────────────────────────────────


async def async_monitor_loop(stocks_df: pd.DataFrame):
    """
    Runs three coroutines concurrently via asyncio.gather():

      scan_task    — triggers run_scan() in executor every 30 min
      ltp_task     — polls Upstox async via aiohttp every 1 s
      display_task — refreshes LiveBuyTable in-place every 1 s

    All shared state lives in a plain dict accessed only from the
    event-loop thread → no locks required.
    """
    loop = asyncio.get_running_loop()
    state = load_state()
    table = LiveBuyTable(max_rows=LIVE_MAX_BUY_ROWS)

    shared: dict = {
        "buy": [],
        "ltp_map": {},
        "ltp_ok": False,
        "ltp_err": "",  # last error string — shown in footer
        "scan_time": "—",
        "mt_label": "UNKNOWN",
        "nifty_ltp": 0.0,
        "session": "MARKET",
        "sym_to_key": {},
        "scan_num": state.get("scan_count", 0),
        "next_scan_at": time.time(),
    }

    # ── 1. Scan coroutine ─────────────────────────────────────────────────
    async def scan_task():
        nonlocal state
        while True:
            session, _ = get_session_info()
            shared["session"] = session

            if is_scan_time() and time.time() >= shared["next_scan_at"]:
                shared["scan_num"] += 1
                n = shared["scan_num"]
                # Announce scan (will scroll terminal; next render() redraws header)
                print(
                    f"\n\n  {'─'*70}"
                    f"\n  🔍 SCAN #{n}  │  {datetime.now():%d-%b-%Y %H:%M:%S}\n"
                )
                table.force_redraw()

                # Blocking calls → executor
                mt = await loop.run_in_executor(None, get_market_trend)
                shared["mt_label"] = mt["trend"]
                shared["nifty_ltp"] = mt.get("nifty_ltp", 0.0)
                alert_market_trend(mt, session)
                print(
                    f"  NIFTY: {mt['trend']} ({mt['score']}/100)  "
                    f"₹{shared['nifty_ltp']:,.0f}\n"
                )

                raw = await loop.run_in_executor(
                    None,
                    lambda: run_scan(
                        stocks_df, session, quiet=False, market_trend=mt["trend"]
                    ),
                )

                if raw:
                    _grade_ord = {"A+": 0, "A": 1, "B": 2, "C": 3, "D": 4}
                    buy = sorted(
                        [r for r in raw if r["score"] >= 70],
                        key=lambda x: (
                            _grade_ord.get(x.get("grade", "D"), 4),
                            -x.get("score", 0),
                        ),
                    )
                    shared["buy"] = buy
                    shared["scan_time"] = _now_ist("%d-%b %H:%M")
                    table.seed_scan_ltps(buy)

                    # Rebuild Upstox key map for the new symbol set
                    s2k = {r["symbol"]: k for r in buy if (k := _get_ikey(r["symbol"]))}
                    shared["sym_to_key"] = s2k
                    shared["ltp_map"] = {}  # clear stale LTPs
                    shared["ltp_ok"] = False

                    state, new_buys, _ = process_alerts(
                        raw, state, mt["trend"], session
                    )
                    send_scan_summary(raw, mt["trend"], session, n)
                    save_state(state)

                    print(
                        f"\n  BUY: {len(buy)}  │  "
                        f"WATCH: {len([r for r in raw if 58<=r['score']<70])}  │  "
                        f"New alerts: {len(new_buys)}  │  "
                        f"Upstox keys: {len(s2k)}\n"
                    )

                shared["next_scan_at"] = time.time() + MONITOR_INTERVAL_MINUTES * 60

            await asyncio.sleep(10)

    # ── 2. LTP polling coroutine ──────────────────────────────────────────
    #
    #  Strategy A — aiohttp available:
    #    True async HTTP; event loop never blocked.
    #
    #  Strategy B — aiohttp missing (fallback):
    #    loop.run_in_executor runs the existing requests-based
    #    _fetch_ltp_batch in a thread-pool thread.  The event loop
    #    stays unblocked; only that one thread is occupied during fetch.
    #
    async def ltp_task():
        token = _get_upstox_token()
        if not token:
            logging.getLogger("trending").info(
                "No Upstox token — LTP polling disabled."
            )
            return

        def _resolve_ltp(raw_data: dict, k2s: dict) -> dict:
            """
            Symbol-based mapping.
            k2s looks like: {'NSE_EQ|INE263A01024': 'BEL'}
            raw_data looks like: {'NSE_EQ:BEL': {"last_price": 453.40}}
            """
            out: dict = {}

            # 1. Create a fast lookup list of all our valid symbols
            valid_symbols = set(k2s.values())

            # 2. Extract the symbol directly from the Upstox response key
            for raw_key, ltp in raw_data.items():
                # Split 'NSE_EQ:BEL' by colon, take the last part -> 'BEL'
                sym = raw_key.split(":")[-1]

                # Double check with pipe just in case Upstox changes their mind
                if "|" in sym:
                    sym = sym.split("|")[-1]

                if sym in valid_symbols:
                    out[sym] = ltp

            return out

        if _AIOHTTP_OK:
            # ── Strategy A: pure async aiohttp ───────────────────────────
            async with aiohttp.ClientSession() as http:
                while True:
                    s2k = shared["sym_to_key"]
                    if s2k:
                        ikeys = list(s2k.values())
                        k2s = {v: k for k, v in s2k.items()}
                        try:
                            raw = await _async_fetch_ltp(http, ikeys, token)
                            nmap = _resolve_ltp(raw, k2s)
                            if nmap:
                                shared["ltp_map"].update(nmap)
                                shared["ltp_ok"] = True
                                shared["ltp_err"] = ""
                            else:
                                shared["ltp_ok"] = False
                                shared["ltp_err"] = "Upstox: 0 prices resolved"
                        except Exception as ex:
                            logging.getLogger("trending").debug(
                                f"ltp_task(aiohttp): {ex}"
                            )
                            shared["ltp_ok"] = False
                            shared["ltp_err"] = f"{type(ex).__name__}: {ex}"
                    await asyncio.sleep(LIVE_REFRESH_INTERVAL)
        else:
            # ── Strategy B: requests via executor (non-blocking to loop) ──
            def _sync_fetch(ikeys: list) -> dict:
                return _fetch_ltp_batch(ikeys)

            while True:
                s2k = shared["sym_to_key"]
                if s2k:
                    ikeys = list(s2k.values())
                    k2s = {v: k for k, v in s2k.items()}
                    try:
                        raw = await loop.run_in_executor(None, _sync_fetch, ikeys)
                        # _fetch_ltp_batch returns raw Upstox keys (colon sep)
                        nmap = _resolve_ltp(raw, k2s)
                        if nmap:
                            shared["ltp_map"].update(nmap)
                            shared["ltp_ok"] = True
                            shared["ltp_err"] = ""
                        else:
                            shared["ltp_ok"] = False
                            shared["ltp_err"] = "Upstox: 0 prices resolved"
                    except Exception as ex:
                        logging.getLogger("trending").debug(f"ltp_task(executor): {ex}")
                        shared["ltp_ok"] = False
                        shared["ltp_err"] = f"{type(ex).__name__}: {ex}"
                await asyncio.sleep(LIVE_REFRESH_INTERVAL)

    # ── 3. Display coroutine ──────────────────────────────────────────────
    async def display_task():
        while True:
            if shared["buy"]:
                secs_left = max(0, int(shared["next_scan_at"] - time.time()))
                table.render(
                    buy_results=shared["buy"],
                    live_ltp=shared["ltp_map"],
                    scan_time=shared["scan_time"],
                    session=shared["session"],
                    mt_label=shared["mt_label"],
                    nifty_ltp=shared["nifty_ltp"],
                    ltp_ok=shared["ltp_ok"],
                    next_scan_secs=secs_left,
                    ltp_err=shared["ltp_err"],
                )
            else:
                ts = datetime.now().strftime("%H:%M:%S")
                sess, _ = get_session_info()
                print(
                    f"  [{ts}] {SESSION_LABEL.get(sess, '')} — "
                    f"waiting for first scan …",
                    end="\r",
                    flush=True,
                )
            await asyncio.sleep(LIVE_REFRESH_INTERVAL)

    # ── Startup banner ────────────────────────────────────────────────────
    print("\n" + "═" * 72)
    print("  🔄 ASYNC MONITOR MODE  (aiohttp + in-place live table)")
    print(f"  Scan interval : {MONITOR_INTERVAL_MINUTES} min")
    print(f"  LTP refresh   : {LIVE_REFRESH_INTERVAL} s")
    print(f"  Telegram      : {'✅ Connected' if _tg_ok() else '⚠️  NOT configured'}")
    print(
        f"  aiohttp       : {'✅ installed' if _AIOHTTP_OK else '⚠️  missing — pip install aiohttp'}"
    )

    tok = _get_upstox_token()
    if tok:
        print("  Upstox LTP    : ✅ token found — loading instruments …")
        await loop.run_in_executor(None, _load_instruments)
        n_inst = len(_instruments_df) if _instruments_df is not None else 0
        print(f"  Instruments   : {n_inst:,} rows loaded")
    else:
        print("  Upstox LTP    : ⚠️  access_token.txt not found — EOD prices only")

    print("  Press Ctrl+C to stop.\n" + "=" * 72 + "\n")

    try:
        await asyncio.gather(scan_task(), ltp_task(), display_task())
    except (asyncio.CancelledError, KeyboardInterrupt):
        pass
    finally:
        print("\n\n  🛑 Monitor stopped.")
        save_state(state)


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="NSE Swing Scanner v3.7 (Math+Vol)")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--reset-state", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--refresh-meta", action="store_true")
    args = parser.parse_args()

    session, _ = get_session_info()
    print("\n" + "═" * 72)
    print("  🇮🇳 NSE SWING TRADING SCANNER  v3.7 (MATH + VOLUME MOMENTUM)")
    print("═" * 72)
    print(f"  Date/Time  : {_now_ist('%d-%b-%Y %H:%M:%S IST')}")
    print(f"  Session    : {SESSION_LABEL.get(session,'')}")
    print(f"  Capital    : ₹{CAPITAL:,.0f}  |  Period: {PERIOD['label']}")
    print(f"  Telegram   : {'✅ Configured' if _tg_ok() else '⚠️  NOT set'}")
    print(
        f"  Prob Model : B0={_B0}  B1={_B1}  SIG_CAP={_SIG_CAP}  (v3.7 corrected — 29-73% range)"
    )
    print("═" * 72)

    if args.reset_state:
        if os.path.exists(STATE_FILE):
            os.remove(STATE_FILE)
        print("\n  ✅ State cleared.\n")

    if args.refresh_meta:
        try:
            conn = sqlite3.connect(META_DB_FILE)
            count = conn.execute("SELECT COUNT(*) FROM stock_meta").fetchone()[0]
            conn.execute("DELETE FROM stock_meta")
            conn.commit()
            conn.close()
            print(
                f"\n  🔄 Meta DB cleared ({count} rows). Re-fetching from yfinance.\n"
            )
        except Exception as e:
            print(f"\n  ⚠️  Could not clear meta DB: {e}\n")

    print("\n  📡 Analysing NIFTY 50...")
    mt = get_market_trend()
    print_market_trend(mt, session)
    alert_market_trend(mt, session)

    if (
        MARKET_TREND_ENABLED
        and not mt["ok_to_trade"]
        and not args.monitor
        and not args.force
    ):
        print("  ⛔ BEARISH market — scan aborted. Use --force to override.\n")
        return

    stocks_df = get_nse_stocks()
    if stocks_df.empty:
        print("❌ Could not fetch stocks.")
        return

    if args.monitor:
        asyncio.run(async_monitor_loop(stocks_df))
    else:
        results = run_scan(stocks_df, session, market_trend=mt.get("trend"))
        if not results:
            print(f"  ⚠️  0 stocks passed score gate {MIN_SWING_SCORE}.\n")
            return
        state = load_state()
        state, new_buys, upgrades = process_alerts(results, state, mt["trend"], session)
        save_state(state)
        if new_buys:
            print(f"\n  🔔 BUY alerts: {', '.join(s['symbol'] for s in new_buys)}")
        send_scan_summary(results, mt["trend"], session)
        show_report(results, mt, session)
        show_top5_detail(results, n=5)


if __name__ == "__main__":
    main()
