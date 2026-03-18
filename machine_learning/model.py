#!/usr/bin/env python3

"""
╔══════════════════════════════════════════════════════════════╗
║        NSE ML TRADING SYSTEM  —  Full Upstox Edition        ║
╠══════════════════════════════════════════════════════════════╣
║  ✔ LightGBM training + isotonic calibration                 ║
║  ✔ ATR-based best-price entry (limit orders)                ║
║  ✔ Probability threshold filter  (default >= 0.60)          ║
║  ✔ Dynamic position sizing  (2% equity risk per trade)      ║
║  ✔ Duplicate / already-held guard                           ║
║  ✔ Real Upstox BUY order placement (LIMIT)                  ║
║  ✔ Real Upstox SELL order placement (TP / SL)               ║
║  ✔ HOLD logic  — skips re-entry while position open         ║
║  ✔ Exit manager  — monitors open trades, fires sell orders  ║
║  ✔ Daily scheduler  (APScheduler 3.x + 4.x compatible)     ║
║  ✔ Paper-trade mode  (no real orders, safe for testing)     ║
║  ✔ Outcome evaluation + calibration report                  ║
║  ✔ Portfolio risk report  (equity curve, max drawdown)      ║
║  ✔ Upstox portfolio summary  (holdings, positions, LTP)     ║
║  ✔ Dynamic watchlist from portfolio / Nifty indices         ║
║  ✔ Cross-folder access_token.txt lookup                     ║
╚══════════════════════════════════════════════════════════════╝

DISCLAIMER: Educational purposes only. Algorithmic trading
carries substantial financial risk. Always paper-trade first.
"""

import gzip
import io
import json
import logging
import os
import sys
import time
import joblib
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, date
from pathlib import Path
from zoneinfo import ZoneInfo
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import brier_score_loss
import warnings

# ──────────────────────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/system.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("NSE_ML")
IST = ZoneInfo("Asia/Kolkata")

# ══════════════════════════════════════════════════════════════
# CONFIG  — edit to customise behaviour
# ══════════════════════════════════════════════════════════════

# ── Access token location ──────────────────────────────────────
# The system searches these paths IN ORDER and uses the first one found.
# Add or rearrange paths to match your folder structure.
# Relative paths are resolved from the directory this script lives in.
#
# Your setup:  access_token.txt is in  ../finalstocks/
#              this script is in       machine_learning/
#
TOKEN_SEARCH_PATHS = [
    "../finalstocks/access_token.txt",  # sibling folder (your setup)
    "access_token.txt",  # same folder as script
    "~/access_token.txt",  # home directory
    "../access_token.txt",  # one level up
]

# ── Watchlist source ───────────────────────────────────────────
# "portfolio"  → symbols from your live Upstox holdings + positions
# "nifty100"   → live Nifty 100 index constituents (from NSE)
# "nifty50"    → live Nifty 50 index constituents  (from NSE)
# "both"       → portfolio union nifty100 (deduped, recommended)
# "manual"     → use MANUAL_WATCHLIST below (static fallback)
WATCHLIST_SOURCE = "both"
MANUAL_WATCHLIST = ["RELIANCE", "TCS", "INFY"]
MAX_WATCHLIST_SIZE = 50

# ── Trading parameters ─────────────────────────────────────────
TP = 0.08
SL = 0.06
RR = TP / SL

PROB_THRESHOLD = 0.60
ATR_ENTRY_FACTOR = 0.5
RSI_MAX_ENTRY = 65
RISK_PER_TRADE = 0.02
INITIAL_CAPITAL = 1_000_000

# PAPER_MODE = True  -> signals logged, NO real orders sent
# PAPER_MODE = False -> real Upstox orders placed (USE WITH CAUTION)
PAPER_MODE = True

MODEL_DIR = "models"
LOG_DIR = "logs"
MODEL_VERSION = "v1"

PAPER_LOG = f"{LOG_DIR}/paper_trades.csv"
EVAL_LOG = f"{LOG_DIR}/evaluated_trades.csv"
LIVE_TRADES_FILE = f"{LOG_DIR}/live_trades.json"
WATCHLIST_CACHE = f"{LOG_DIR}/watchlist_cache.json"

FEATURES = ["EMA_stack", "RSI", "ATR_pct"]

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ── NSE index CSV URLs (no auth needed, published by NSE India) ──
_INDEX_URLS = {
    "nifty50": "https://archives.nseindia.com/content/indices/ind_nifty50list.csv",
    "nifty100": "https://archives.nseindia.com/content/indices/ind_nifty100list.csv",
    "nifty200": "https://archives.nseindia.com/content/indices/ind_nifty200list.csv",
    "niftymidcap50": "https://archives.nseindia.com/content/indices/ind_niftymidcap50list.csv",
}

_NIFTY100_FALLBACK = [
    "RELIANCE",
    "TCS",
    "HDFCBANK",
    "BHARTIARTL",
    "ICICIBANK",
    "INFY",
    "SBIN",
    "ITC",
    "HINDUNILVR",
    "LT",
    "KOTAKBANK",
    "AXISBANK",
    "BAJFINANCE",
    "MARUTI",
    "HCLTECH",
    "ADANIENT",
    "SUNPHARMA",
    "ONGC",
    "NTPC",
    "POWERGRID",
    "ULTRACEMCO",
    "WIPRO",
    "TATAMOTORS",
    "TATASTEEL",
    "JSWSTEEL",
    "HINDALCO",
    "COALINDIA",
    "INDUSINDBK",
    "ASIANPAINT",
    "NESTLEIND",
    "TITAN",
    "BAJAJFINSV",
    "DMART",
    "DRREDDY",
    "DIVISLAB",
    "CIPLA",
    "BPCL",
    "APOLLOHOSP",
    "TECHM",
    "M&M",
    "EICHERMOT",
    "TATACONSUM",
    "BRITANNIA",
    "GRASIM",
    "HEROMOTOCO",
    "SHREECEM",
    "ADANIPORTS",
    "BAJAJ-AUTO",
    "PIDILITIND",
    "SBILIFE",
    "HDFCLIFE",
    "HAVELLS",
    "MUTHOOTFIN",
    "DABUR",
    "MARICO",
    "COLPAL",
    "GODREJCP",
    "BERGEPAINT",
    "AMBUJACEM",
    "SIEMENS",
    "ABB",
    "BOSCHLTD",
    "ICICIGI",
    "BANDHANBNK",
    "FEDERALBNK",
    "AUBANK",
    "IDFCFIRSTB",
    "MFSL",
    "IRCTC",
    "TRENT",
    "NAUKRI",
    "ZOMATO",
    "NYKAA",
    "VOLTAS",
    "BATAINDIA",
    "PAGEIND",
    "JUBLFOOD",
    "TATACOMM",
    "MPHASIS",
    "LTIM",
    "PERSISTENT",
    "COFORGE",
    "OFSS",
    "KPITTECH",
    "TATAELXSI",
    "CESC",
    "TORNTPOWER",
    "TATAPOWER",
    "ADANIGREEN",
    "ADANITRANS",
    "ADANIGAS",
    "MGL",
    "IGL",
    "GAIL",
    "PETRONET",
    "NMDC",
    "SAIL",
    "VEDL",
    "RECLTD",
    "PFC",
    "CANBK",
    "BANKBARODA",
    "UNIONBANK",
    "BHEL",
]

# ══════════════════════════════════════════════════════════════
# UPSTOX API ENDPOINTS
# ══════════════════════════════════════════════════════════════
BASE_URL = "https://api.upstox.com/v2"
HOLDINGS_URL = f"{BASE_URL}/portfolio/long-term-holdings"
POSITIONS_URL = f"{BASE_URL}/portfolio/short-term-positions"
LTP_URL = f"{BASE_URL}/market-quote/ltp"
ORDER_URL = f"{BASE_URL}/order/place"
FUNDS_URL = f"{BASE_URL}/user/get-funds-and-margin"
INSTRUMENTS_URL = (
    "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz"
)

# ══════════════════════════════════════════════════════════════
# ACCESS TOKEN  — cross-folder search
# ══════════════════════════════════════════════════════════════
_access_token_cache = None


def _find_token_file() -> Path | None:
    """
    Search TOKEN_SEARCH_PATHS (relative to this script's directory)
    and return the first path that exists, or None.

    Why relative to the script rather than CWD?
    Because you run the script from different directories (e.g.
    `cd machine_learning && python3 model.py`  vs
    `python3 machine_learning/model.py`) and the relative path
    ../finalstocks/ must always be anchored to where the script
    file actually lives, not where you launched it from.
    """
    script_dir = Path(__file__).resolve().parent

    for raw_path in TOKEN_SEARCH_PATHS:
        # Expand ~ for home directory
        expanded = Path(raw_path).expanduser()
        # If relative, resolve from script's directory
        if not expanded.is_absolute():
            expanded = (script_dir / expanded).resolve()
        if expanded.exists():
            log.info(f"Access token found: {expanded}")
            return expanded

    return None


def get_access_token() -> str:
    global _access_token_cache
    if _access_token_cache is None:
        token_path = _find_token_file()
        if token_path is None:
            searched = "\n  ".join(
                str((Path(__file__).resolve().parent / p).resolve())
                for p in TOKEN_SEARCH_PATHS
            )
            log.error(
                f"access_token.txt not found. Searched:\n  {searched}\n"
                "Create the file with your Upstox access token, or add its "
                "path to TOKEN_SEARCH_PATHS in the CONFIG section."
            )
            sys.exit(1)
        token = token_path.read_text().strip()
        if not token:
            log.error(f"Token file is empty: {token_path}")
            sys.exit(1)
        _access_token_cache = token
    return _access_token_cache


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {get_access_token()}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


# ══════════════════════════════════════════════════════════════
# INSTRUMENT LOOKUP
# ══════════════════════════════════════════════════════════════
_instruments_cache = None


def _load_instruments() -> pd.DataFrame:
    global _instruments_cache
    if _instruments_cache is None:
        log.info("Downloading NSE instruments master...")
        r = requests.get(INSTRUMENTS_URL, timeout=30)
        r.raise_for_status()
        with gzip.open(io.BytesIO(r.content), "rt") as f:
            _instruments_cache = pd.read_csv(f)
    return _instruments_cache


def get_instrument_key(symbol: str) -> str | None:
    try:
        df = _load_instruments()
        match = df[
            (df["tradingsymbol"].str.upper() == symbol.upper())
            & (df["instrument_key"].str.startswith("NSE_EQ"))
        ]
        if match.empty:
            log.warning(f"No instrument key for {symbol}")
            return None
        return match.iloc[0]["instrument_key"]
    except Exception as e:
        log.error(f"Instrument lookup failed for {symbol}: {e}")
        return None


# ══════════════════════════════════════════════════════════════
# UPSTOX MARKET DATA
# ══════════════════════════════════════════════════════════════
def get_ltp(symbols: list) -> dict:
    tokens = {sym: get_instrument_key(sym) for sym in symbols}
    tokens = {k: v for k, v in tokens.items() if v}
    if not tokens:
        return {}
    try:
        resp = requests.get(
            LTP_URL,
            headers=_headers(),
            params={"instrument_key": ",".join(tokens.values())},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json().get("data", {})
        result = {}
        for sym, key in tokens.items():
            entry = data.get(key) or data.get(key.replace("NSE_EQ|", "NSE_EQ:"))
            if entry:
                result[sym] = entry.get("last_price")
        return result
    except Exception as e:
        log.error(f"LTP fetch failed: {e}")
        return {}


def get_available_funds() -> float:
    try:
        resp = requests.get(FUNDS_URL, headers=_headers(), timeout=10)
        resp.raise_for_status()
        equity = resp.json().get("data", {}).get("equity", {})
        return float(equity.get("available_margin", 0))
    except Exception as e:
        log.error(f"Funds fetch failed: {e}")
        return 0.0


def get_holdings() -> pd.DataFrame:
    try:
        resp = requests.get(HOLDINGS_URL, headers=_headers(), timeout=10)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        return pd.DataFrame(data) if data else pd.DataFrame()
    except Exception as e:
        log.error(f"Holdings fetch failed: {e}")
        return pd.DataFrame()


def get_positions() -> pd.DataFrame:
    try:
        resp = requests.get(POSITIONS_URL, headers=_headers(), timeout=10)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        return pd.DataFrame(data) if data else pd.DataFrame()
    except Exception as e:
        log.error(f"Positions fetch failed: {e}")
        return pd.DataFrame()


# ══════════════════════════════════════════════════════════════
# DYNAMIC WATCHLIST
# ══════════════════════════════════════════════════════════════
def _fetch_nse_index(index_key: str = "nifty100") -> list:
    url = _INDEX_URLS.get(index_key.lower(), _INDEX_URLS["nifty100"])
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        df.columns = [c.strip().upper() for c in df.columns]
        symbol_col = next((c for c in df.columns if "SYMBOL" in c), None)
        if symbol_col is None:
            raise ValueError(f"No Symbol column. Got: {list(df.columns)}")
        symbols = df[symbol_col].str.strip().str.upper().dropna().tolist()
        log.info(f"  NSE {index_key.upper()}: fetched {len(symbols)} constituents")
        return symbols
    except Exception as e:
        log.warning(f"  NSE index fetch failed ({e}) — using fallback list")
        return list(_NIFTY100_FALLBACK)


def _get_portfolio_symbols() -> list:
    symbols = set()
    try:
        for df in [get_holdings(), get_positions()]:
            if df.empty:
                continue
            col = next(
                (
                    c
                    for c in df.columns
                    if c.lower() in ("tradingsymbol", "trading_symbol")
                ),
                None,
            )
            if col:
                for sym in df[col].dropna().tolist():
                    clean = str(sym).upper().split("-")[0].strip()
                    if clean:
                        symbols.add(clean)
    except Exception as e:
        log.warning(f"  Portfolio fetch failed: {e}")

    if symbols:
        log.info(f"  Portfolio symbols ({len(symbols)}): {sorted(symbols)}")
    else:
        log.warning("  No portfolio symbols found (empty account or API error)")
    return sorted(symbols)


def get_watchlist() -> list:
    log.info(f"Building watchlist  [source='{WATCHLIST_SOURCE}']")
    src = WATCHLIST_SOURCE.lower().strip()

    if src == "manual":
        symbols = [s.upper().strip() for s in MANUAL_WATCHLIST]

    elif src == "portfolio":
        symbols = _get_portfolio_symbols()
        if not symbols:
            log.warning("  Portfolio empty — falling back to MANUAL_WATCHLIST")
            symbols = [s.upper() for s in MANUAL_WATCHLIST]

    elif src in _INDEX_URLS:
        symbols = _fetch_nse_index(src)

    elif src == "both":
        portfolio = _get_portfolio_symbols()
        index = _fetch_nse_index("nifty100")
        seen, symbols = set(), []
        for sym in portfolio + index:
            if sym not in seen:
                seen.add(sym)
                symbols.append(sym)
        log.info(
            f"  Combined: {len(portfolio)} portfolio + {len(index)} Nifty100 "
            f"= {len(symbols)} unique"
        )
    else:
        log.warning(f"  Unknown source '{WATCHLIST_SOURCE}' — using manual")
        symbols = [s.upper() for s in MANUAL_WATCHLIST]

    # Dedup + cap
    symbols = list(dict.fromkeys(s for s in symbols if s))
    if MAX_WATCHLIST_SIZE and len(symbols) > MAX_WATCHLIST_SIZE:
        log.info(f"  Capping {len(symbols)} → {MAX_WATCHLIST_SIZE} stocks")
        symbols = symbols[:MAX_WATCHLIST_SIZE]

    # Cache to disk
    try:
        with open(WATCHLIST_CACHE, "w") as f:
            json.dump(
                {
                    "generated_at": str(datetime.now(IST)),
                    "source": WATCHLIST_SOURCE,
                    "count": len(symbols),
                    "symbols": symbols,
                },
                f,
                indent=2,
            )
    except Exception as e:
        log.warning(f"  Could not save watchlist cache: {e}")

    log.info(f"  Final watchlist: {len(symbols)} stocks")
    return symbols


def show_watchlist():
    wl = get_watchlist()
    print(f"\n{'='*55}")
    print(f"  ACTIVE WATCHLIST  [{WATCHLIST_SOURCE.upper()}]  —  {len(wl)} stocks")
    print(f"{'='*55}")
    for i, sym in enumerate(wl, 1):
        end = "\n" if i % 5 == 0 else "  "
        print(f"  {sym:<14}", end=end)
    if len(wl) % 5 != 0:
        print()
    if os.path.exists(WATCHLIST_CACHE):
        with open(WATCHLIST_CACHE) as f:
            meta = json.load(f)
        print(f"\n  Last refreshed : {meta.get('generated_at', 'unknown')}")
    print()


# ══════════════════════════════════════════════════════════════
# LIVE TRADE STATE
# ══════════════════════════════════════════════════════════════
def _load_live_trades() -> dict:
    if os.path.exists(LIVE_TRADES_FILE):
        with open(LIVE_TRADES_FILE) as f:
            return json.load(f)
    return {}


def _save_live_trades(trades: dict):
    with open(LIVE_TRADES_FILE, "w") as f:
        json.dump(trades, f, indent=2, default=str)


def _is_position_open(symbol: str) -> bool:
    if symbol in _load_live_trades():
        return True
    pos = get_positions()
    if not pos.empty and "tradingsymbol" in pos.columns:
        held = pos[pos["tradingsymbol"].str.upper() == symbol.upper()]
        if not held.empty and int(held.iloc[0].get("quantity", 0)) != 0:
            return True
    return False


# ══════════════════════════════════════════════════════════════
# ORDER PLACEMENT
# ══════════════════════════════════════════════════════════════
def _place_order(
    symbol: str,
    transaction_type: str,
    quantity: int,
    price: float,
    order_type: str = "LIMIT",
    tag: str = "",
) -> str | None:
    if PAPER_MODE:
        fake_id = f"PAPER_{symbol}_{transaction_type}_{int(time.time())}"
        log.info(
            f"[PAPER] {transaction_type:4s} {quantity:4d} x {symbol:12s} "
            f"@ Rs{price:.2f}  id={fake_id}"
        )
        return fake_id

    instrument_key = get_instrument_key(symbol)
    if not instrument_key:
        log.error(f"Cannot place order — no instrument key for {symbol}")
        return None

    payload = {
        "quantity": quantity,
        "product": "D",
        "validity": "DAY",
        "price": round(price, 2),
        "tag": tag or f"ML_{symbol}",
        "instrument_token": instrument_key,
        "order_type": order_type,
        "transaction_type": transaction_type,
        "disclosed_quantity": 0,
        "trigger_price": 0,
        "is_amo": False,
    }
    try:
        resp = requests.post(ORDER_URL, headers=_headers(), json=payload, timeout=10)
        resp.raise_for_status()
        order_id = resp.json().get("data", {}).get("order_id")
        log.info(
            f"ORDER {transaction_type} {quantity} x {symbol} @ Rs{price:.2f}  id={order_id}"
        )
        return order_id
    except Exception as e:
        log.error(f"Order placement failed for {symbol}: {e}")
        return None


# ══════════════════════════════════════════════════════════════
# POSITION SIZING
# ══════════════════════════════════════════════════════════════
def calculate_quantity(entry_price: float, stop_price: float, capital: float) -> int:
    risk_amount = capital * RISK_PER_TRADE
    risk_per_share = entry_price - stop_price
    if risk_per_share <= 0:
        return 1
    return max(int(risk_amount / risk_per_share), 1)


# ══════════════════════════════════════════════════════════════
# DATA FETCH + FEATURES
# ══════════════════════════════════════════════════════════════
def fetch_data(symbol: str, period: str = "3y") -> pd.DataFrame:
    df = yf.download(
        symbol + ".NS",
        period=period,
        interval="1d",
        progress=False,
        auto_adjust=True,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.dropna(inplace=True)
    if df.empty:
        raise ValueError(f"No data returned for {symbol}")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["EMA20"] = df["Close"].ewm(span=20).mean()
    df["EMA50"] = df["Close"].ewm(span=50).mean()
    df["EMA_stack"] = (df["EMA20"] > df["EMA50"]).astype(int)

    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = gain.rolling(14).mean() / loss.rolling(14).mean().replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - df["Close"].shift()).abs()
    tr3 = (df["Low"] - df["Close"].shift()).abs()
    df["TR"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["ATR"] = df["TR"].rolling(14).mean()
    df["ATR_pct"] = df["ATR"] / df["Close"] * 100
    df.dropna(inplace=True)
    return df


# ══════════════════════════════════════════════════════════════
# LABEL CREATION
# ══════════════════════════════════════════════════════════════
def create_label(df: pd.DataFrame) -> pd.DataFrame:
    df, labels = df.copy(), []
    for i in range(len(df) - 10):
        entry = df["Close"].iloc[i]
        future = df.iloc[i + 1 : i + 10]
        hit_tp = (future["High"] >= entry * (1 + TP)).any()
        hit_sl = (future["Low"] <= entry * (1 - SL)).any()
        if hit_tp and hit_sl:
            tp_idx = future[future["High"] >= entry * (1 + TP)].index[0]
            sl_idx = future[future["Low"] <= entry * (1 - SL)].index[0]
            labels.append(1 if tp_idx <= sl_idx else 0)
        elif hit_tp:
            labels.append(1)
        else:
            labels.append(0)
    df = df.iloc[:-10].copy()
    df["Target"] = labels
    return df


# ══════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════
def train_all():
    log.info("=" * 55)
    log.info("TRAINING STARTED")
    watchlist = get_watchlist()
    log.info(f"Stocks to train: {len(watchlist)}")

    for symbol in watchlist:
        log.info(f"Training {symbol}...")
        try:
            df = fetch_data(symbol)
            df = add_features(df)
            df = create_label(df)
            X, y = df[FEATURES], df["Target"]
            if y.nunique() < 2:
                log.warning(f"{symbol}: only one class — skipping.")
                continue
            log.info(f"  {symbol}: {len(df)} rows | positive rate = {y.mean():.1%}")
            # 3-way temporal split: fit(60%) / calibrate(20%) / eval(20%)
            # sklearn >= 1.2 dropped cv="prefit" — this approach works on ALL versions.
            X_main, X_eval, y_main, y_eval = train_test_split(
                X, y, test_size=0.2, shuffle=False
            )
            split = int(len(X_main) * 0.75)  # 75% fit, 25% calibrate
            X_fit = X_main.iloc[:split]
            y_fit = y_main.iloc[:split]
            X_cal = X_main.iloc[split:]
            y_cal = y_main.iloc[split:]

            base = LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=20,
                verbose=-1,
            )
            base.fit(X_fit, y_fit)

            # cv=5: fits 5-fold calibration on X_cal — no cv="prefit" needed.
            # Works on sklearn 1.0 through 1.8+ without modification.
            cal = CalibratedClassifierCV(base, method="isotonic", cv=5)
            cal.fit(X_cal, y_cal)
            path = f"{MODEL_DIR}/{symbol}_{MODEL_VERSION}.pkl"
            joblib.dump(cal, path)
            log.info(f"  Saved {path}")
        except Exception as e:
            log.error(f"Training failed for {symbol}: {e}")

    log.info("TRAINING COMPLETE")


# ══════════════════════════════════════════════════════════════
# SIGNAL GENERATION
# ══════════════════════════════════════════════════════════════
def generate_signal(symbol: str) -> dict | None:
    model_path = f"{MODEL_DIR}/{symbol}_{MODEL_VERSION}.pkl"
    if not os.path.exists(model_path):
        log.warning(f"No model for {symbol} — run Train first.")
        return None
    try:
        model = joblib.load(model_path)
        df = fetch_data(symbol, period="6mo")
        df = add_features(df)
        latest = df.iloc[-1]
        # Pass a DataFrame so LightGBM recognises feature names — silences UserWarning
        prob = float(model.predict_proba(pd.DataFrame([latest[FEATURES]]))[0][1])
        close = float(latest["Close"])
        atr = float(latest["ATR"])
        rsi = float(latest["RSI"])
        ema_stack = int(latest["EMA_stack"])
        entry_limit = round(close - ATR_ENTRY_FACTOR * atr, 2)
        stop = round(entry_limit * (1 - SL), 2)
        target = round(entry_limit * (1 + TP), 2)
        reasons = []
        if prob < PROB_THRESHOLD:
            reasons.append(f"prob {prob:.2%} < threshold {PROB_THRESHOLD:.0%}")
        if ema_stack == 0:
            reasons.append("bearish trend (EMA20 < EMA50)")
        if rsi > RSI_MAX_ENTRY:
            reasons.append(f"RSI {rsi:.1f} overbought (>{RSI_MAX_ENTRY})")
        return {
            "symbol": symbol,
            "date": str(date.today()),
            "close": close,
            "entry_limit": entry_limit,
            "stop": stop,
            "target": target,
            "probability": round(prob, 4),
            "rsi": round(rsi, 2),
            "ema_stack": ema_stack,
            "atr": round(atr, 2),
            "action": "SKIP" if reasons else "BUY",
            "skip_reason": "; ".join(reasons) if reasons else "",
        }
    except Exception as e:
        log.error(f"Signal generation failed for {symbol}: {e}")
        return None


# ══════════════════════════════════════════════════════════════
# TRADE ENGINE  (auto BUY)
# ══════════════════════════════════════════════════════════════
def run_trade_engine():
    log.info("=" * 55)
    log.info(f"TRADE ENGINE  [PAPER_MODE={PAPER_MODE}]")
    log.info("=" * 55)
    capital = get_available_funds() if not PAPER_MODE else float(INITIAL_CAPITAL)
    live_trades = _load_live_trades()
    watchlist = get_watchlist()
    log.info(f"Scanning {len(watchlist)} stocks for entry signals")

    for symbol in watchlist:
        if _is_position_open(symbol):
            log.info(f"  {symbol}: HOLD — position already open")
            continue
        signal = generate_signal(symbol)
        if signal is None:
            continue
        trend = "UP" if signal["ema_stack"] else "DOWN"
        log.info(
            f"  {symbol}: prob={signal['probability']:.2%}  "
            f"RSI={signal['rsi']:.1f}  trend={trend}  action={signal['action']}"
        )
        if signal["action"] == "SKIP":
            log.info(f"    SKIP: {signal['skip_reason']}")
            _log_paper(signal, outcome="SKIP")
            continue
        qty = calculate_quantity(signal["entry_limit"], signal["stop"], capital)
        cost = qty * signal["entry_limit"]
        log.info(
            f"    BUY {qty} shares @ Rs{signal['entry_limit']}  "
            f"(cost ~Rs{cost:,.0f})  TP=Rs{signal['target']}  SL=Rs{signal['stop']}"
        )
        order_id = _place_order(
            symbol=symbol,
            transaction_type="BUY",
            quantity=qty,
            price=signal["entry_limit"],
            tag=f"ML_BUY_{symbol}",
        )
        if order_id:
            live_trades[symbol] = {
                **signal,
                "quantity": qty,
                "buy_order_id": order_id,
                "status": "OPEN",
                "opened_date": str(date.today()),
            }
            _save_live_trades(live_trades)
            _log_paper(signal, outcome="OPEN", qty=qty)

    log.info("TRADE ENGINE — done")


# ══════════════════════════════════════════════════════════════
# EXIT MANAGER  (auto SELL)
# ══════════════════════════════════════════════════════════════
def run_exit_manager():
    log.info("=" * 55)
    log.info("EXIT MANAGER — checking open positions")
    log.info("=" * 55)
    live_trades = _load_live_trades()
    if not live_trades:
        log.info("  No open positions to monitor.")
        return
    ltp_map = get_ltp(list(live_trades.keys()))
    updated_trades = dict(live_trades)

    for symbol, trade in live_trades.items():
        ltp = ltp_map.get(symbol)
        if ltp is None:
            log.warning(f"  {symbol}: LTP unavailable — HOLD")
            continue
        target, stop, qty = trade["target"], trade["stop"], trade["quantity"]
        log.info(
            f"  {symbol}: LTP=Rs{ltp:.2f}  TP=Rs{target:.2f}  SL=Rs{stop:.2f}  qty={qty}"
        )

        if ltp >= target:
            action, outcome = "SELL_TP", "WIN"
            log.info("    TARGET HIT — placing SELL order")
        elif ltp <= stop:
            action, outcome = "SELL_SL", "LOSS"
            log.info("    STOP HIT   — placing SELL order")
        else:
            log.info("    HOLD  (price between SL and TP)")
            continue

        order_id = _place_order(
            symbol=symbol,
            transaction_type="SELL",
            quantity=qty,
            price=round(ltp, 2),
            tag=f"ML_{action}_{symbol}",
        )
        if order_id:
            pnl = (ltp - trade["entry_limit"]) * qty
            log.info(f"    {outcome}  PnL ~Rs{pnl:+,.0f}  order_id={order_id}")
            _update_paper_outcome(symbol, trade["date"], outcome)
            del updated_trades[symbol]

    _save_live_trades(updated_trades)
    log.info("EXIT MANAGER — done")


# ══════════════════════════════════════════════════════════════
# PAPER TRADE LOGGING HELPERS
# ══════════════════════════════════════════════════════════════
def _log_paper(signal: dict, outcome: str = "OPEN", qty: int = 0):
    row = {
        "date": signal["date"],
        "symbol": signal["symbol"],
        "entry": signal["entry_limit"],
        "stop": signal["stop"],
        "target": signal["target"],
        "probability": signal["probability"],
        "rsi": signal["rsi"],
        "ema_stack": signal["ema_stack"],
        "quantity": qty,
        "outcome": outcome,
    }
    df_row = pd.DataFrame([row])
    write_header = not os.path.exists(PAPER_LOG)
    df_row.to_csv(PAPER_LOG, mode="a", header=write_header, index=False)


def _update_paper_outcome(symbol: str, trade_date: str, outcome: str):
    if not os.path.exists(PAPER_LOG):
        return
    df = pd.read_csv(PAPER_LOG)
    mask = (
        (df["symbol"] == symbol)
        & (df["date"] == trade_date)
        & (df["outcome"] == "OPEN")
    )
    df.loc[mask, "outcome"] = outcome
    df.to_csv(PAPER_LOG, index=False)


# ══════════════════════════════════════════════════════════════
# PAPER TRADE SCAN
# ══════════════════════════════════════════════════════════════
def paper_trade_all():
    log.info("=" * 55)
    log.info("PAPER TRADE SCAN")
    log.info("=" * 55)
    watchlist = get_watchlist()
    log.info(f"Scanning {len(watchlist)} stocks")

    for symbol in watchlist:
        signal = generate_signal(symbol)
        if signal is None:
            continue
        if signal["action"] == "BUY":
            qty = calculate_quantity(
                signal["entry_limit"], signal["stop"], INITIAL_CAPITAL
            )
            log.info(
                f"  BUY  {symbol}: prob={signal['probability']:.2%} | "
                f"entry=Rs{signal['entry_limit']} | qty={qty} | "
                f"TP=Rs{signal['target']} | SL=Rs{signal['stop']}"
            )
            _log_paper(signal, outcome="OPEN", qty=qty)
        else:
            log.info(
                f"  SKIP {symbol}: prob={signal['probability']:.2%} | {signal['skip_reason']}"
            )
            _log_paper(signal, outcome="SKIP")


# ══════════════════════════════════════════════════════════════
# EVALUATE + CALIBRATION REPORT
# ══════════════════════════════════════════════════════════════
def evaluate_all():
    if not os.path.exists(PAPER_LOG):
        log.warning("No paper trades found.")
        return
    df_trades = pd.read_csv(PAPER_LOG)
    results = []
    for _, trade in df_trades.iterrows():
        if trade["outcome"] != "OPEN":
            results.append(trade)
            continue
        try:
            df_price = fetch_data(trade["symbol"], period="60d")
            entry_date = pd.to_datetime(trade["date"])
            future = df_price[df_price.index > entry_date]
            outcome = "OPEN"
            for _, row in future.iterrows():
                if row["High"] >= trade["target"]:
                    outcome = "WIN"
                    break
                if row["Low"] <= trade["stop"]:
                    outcome = "LOSS"
                    break
            trade = trade.copy()
            trade["outcome"] = outcome
        except Exception as e:
            log.error(f"Evaluation failed for {trade['symbol']}: {e}")
        results.append(trade)

    df_results = pd.DataFrame(results)
    df_results.to_csv(EVAL_LOG, index=False)
    completed = df_results[df_results["outcome"].isin(["WIN", "LOSS"])].copy()
    if completed.empty:
        log.info("No completed trades yet.")
        return

    win_rate = (completed["outcome"] == "WIN").mean()
    brier = brier_score_loss(
        (completed["outcome"] == "WIN").astype(int), completed["probability"]
    )
    print("\n" + "=" * 52)
    print("  PERFORMANCE REPORT")
    print("=" * 52)
    print(f"  Trades Evaluated : {len(completed)}")
    print(f"  Win Rate         : {win_rate:.2%}")
    print(f"  Brier Score      : {brier:.4f}  (0=perfect, 0.25=random)")
    print(f"  Prob Threshold   : {PROB_THRESHOLD:.0%}")
    print(f"  TP / SL          : {TP:.0%} / {SL:.0%}   R:R = {RR:.2f}")
    completed["prob_bin"] = pd.cut(completed["probability"], bins=np.linspace(0, 1, 6))
    calib = completed.groupby("prob_bin", observed=True).agg(
        avg_prob=("probability", "mean"),
        actual_win=("outcome", lambda x: (x == "WIN").mean()),
        count=("outcome", "count"),
    )
    print("\n  CALIBRATION TABLE")
    print(calib.to_string())
    print()


# ══════════════════════════════════════════════════════════════
# PORTFOLIO RISK REPORT
# ══════════════════════════════════════════════════════════════
def portfolio_risk_report():
    if not os.path.exists(EVAL_LOG):
        log.warning("No evaluated trades — run Evaluate first.")
        return
    df = pd.read_csv(EVAL_LOG)
    completed = df[df["outcome"].isin(["WIN", "LOSS"])].copy()
    if completed.empty:
        log.info("No completed trades.")
        return

    capital = float(INITIAL_CAPITAL)
    equity_curve = []
    win_streak = loss_streak = max_win_s = max_loss_s = 0
    for _, trade in completed.iterrows():
        risk_amount = capital * RISK_PER_TRADE
        if trade["outcome"] == "WIN":
            capital += risk_amount * RR
            win_streak += 1
            loss_streak = 0
            max_win_s = max(max_win_s, win_streak)
        else:
            capital -= risk_amount
            loss_streak += 1
            win_streak = 0
            max_loss_s = max(max_loss_s, loss_streak)
        equity_curve.append(capital)

    eq = np.array(equity_curve)
    dd = (eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq)
    wins = (completed["outcome"] == "WIN").sum()
    print("\n" + "=" * 52)
    print("  PORTFOLIO RISK REPORT")
    print("=" * 52)
    print(f"  Initial Capital  : Rs{INITIAL_CAPITAL:>12,.0f}")
    print(f"  Final Capital    : Rs{capital:>12,.0f}")
    print(f"  Total Return     : {(capital-INITIAL_CAPITAL)/INITIAL_CAPITAL:>+.2%}")
    print(f"  Max Drawdown     : {dd.min():.2%}")
    print(f"  Total Trades     : {len(completed)}  (W:{wins}  L:{len(completed)-wins})")
    print(f"  Win Rate         : {wins/len(completed):.2%}")
    print(f"  Max Win Streak   : {max_win_s}")
    print(f"  Max Loss Streak  : {max_loss_s}")
    print(f"  Risk/Trade       : {RISK_PER_TRADE:.0%} of equity")
    print()


# ══════════════════════════════════════════════════════════════
# UPSTOX PORTFOLIO SUMMARY
# ══════════════════════════════════════════════════════════════
def upstox_portfolio_summary():
    print("\n" + "=" * 52)
    print("  UPSTOX PORTFOLIO SUMMARY")
    print("=" * 52)
    holdings = get_holdings()
    positions = get_positions()
    if not holdings.empty:
        cols = [
            c
            for c in ["tradingsymbol", "quantity", "average_price", "last_price", "pnl"]
            if c in holdings.columns
        ]
        print(f"\n  HOLDINGS ({len(holdings)} stocks)")
        print(holdings[cols].to_string(index=False))
    else:
        print("  No holdings found.")
    if not positions.empty:
        cols = [
            c
            for c in ["tradingsymbol", "quantity", "average_price", "last_price", "pnl"]
            if c in positions.columns
        ]
        print(f"\n  POSITIONS ({len(positions)} entries)")
        print(positions[cols].to_string(index=False))
    else:
        print("  No open positions.")

    funds = get_available_funds()
    wl = get_watchlist()
    ltp_map = get_ltp(wl)
    print(f"\n  Available Margin : Rs{funds:,.2f}")
    print(f"\n  Live LTP — Watchlist ({len(wl)} stocks)")
    for sym in wl:
        price = ltp_map.get(sym, "N/A")
        pstr = f"Rs{price:,.2f}" if isinstance(price, (int, float)) else str(price)
        print(f"    {sym:14s}  {pstr}")
    live = _load_live_trades()
    if live:
        print(f"\n  Open ML Trades ({len(live)})")
        for sym, t in live.items():
            ltp = ltp_map.get(sym, "?")
            print(
                f"    {sym:14s}  entry=Rs{t['entry_limit']}  "
                f"TP=Rs{t['target']}  SL=Rs{t['stop']}  qty={t['quantity']}  LTP=Rs{ltp}"
            )
    print()


# ══════════════════════════════════════════════════════════════
# SCHEDULER  — APScheduler 3.x and 4.x compatible
# ══════════════════════════════════════════════════════════════
def _detect_apscheduler_version() -> tuple:
    """
    Returns (major_version, BlockingScheduler_class).

    APScheduler 3.x:  apscheduler.schedulers.blocking.BlockingScheduler
    APScheduler 4.x:  apscheduler.schedulers.sync.BlockingScheduler
                      (completely rewritten API — add_schedule vs add_job)
    """
    try:
        import apscheduler

        ver = tuple(int(x) for x in apscheduler.__version__.split(".")[:2])
    except Exception:
        ver = (0, 0)

    if ver[0] >= 4:
        try:
            from apscheduler.schedulers.sync import BlockingScheduler  # type: ignore[import]

            return (4, BlockingScheduler)
        except ImportError:
            pass

    try:
        from apscheduler.schedulers.blocking import BlockingScheduler  # type: ignore[import]

        return (3, BlockingScheduler)
    except ImportError:
        return (0, None)


def start_scheduler():
    """
    Runs the full trade cycle automatically every market day (IST).

    Schedule (IST, Mon–Fri):
      09:00 — Exit manager  (catch overnight gap-up / gap-down)
      09:15 — Trade engine  (place new BUY limit orders)
      15:45 — Exit manager  (end-of-day TP/SL check)

    Compatible with APScheduler 3.x and 4.x.
    Install:  pip install "apscheduler>=3.6,<4"
    """
    ver, BlockingScheduler = _detect_apscheduler_version()

    if ver == 0:
        log.error(
            "APScheduler not found.\n" '  Install:  pip install "apscheduler>=3.6,<4"'
        )
        return

    log.info(f"APScheduler v{ver}.x detected")

    if ver == 3:
        from apscheduler.triggers.cron import CronTrigger  # type: ignore[import]

        sched = BlockingScheduler(timezone=IST)
        sched.add_job(
            run_exit_manager,
            CronTrigger(day_of_week="mon-fri", hour=9, minute=0, timezone=IST),
            id="exit_pre",
            replace_existing=True,
        )
        sched.add_job(
            run_trade_engine,
            CronTrigger(day_of_week="mon-fri", hour=9, minute=15, timezone=IST),
            id="entry",
            replace_existing=True,
        )
        sched.add_job(
            run_exit_manager,
            CronTrigger(day_of_week="mon-fri", hour=15, minute=45, timezone=IST),
            id="exit_eod",
            replace_existing=True,
        )
        log.info("Scheduled (IST Mon-Fri):  09:00 exit | 09:15 entry | 15:45 exit")
        log.info("Press Ctrl+C to stop.")
        try:
            sched.start()
        except (KeyboardInterrupt, SystemExit):
            log.info("Scheduler stopped.")

    elif ver == 4:
        try:
            from apscheduler.triggers.cron import CronTrigger  # type: ignore[import]
        except ImportError:
            from apscheduler import CronTrigger  # type: ignore[import]
        sched = BlockingScheduler()
        sched.add_schedule(
            run_exit_manager,
            CronTrigger(day_of_week="mon-fri", hour=9, minute=0, timezone=IST),
            id="exit_pre",
        )
        sched.add_schedule(
            run_trade_engine,
            CronTrigger(day_of_week="mon-fri", hour=9, minute=15, timezone=IST),
            id="entry",
        )
        sched.add_schedule(
            run_exit_manager,
            CronTrigger(day_of_week="mon-fri", hour=15, minute=45, timezone=IST),
            id="exit_eod",
        )
        log.info("Scheduled (IST Mon-Fri):  09:00 exit | 09:15 entry | 15:45 exit")
        log.info("Press Ctrl+C to stop.")
        try:
            sched.run_until_stopped()
        except (KeyboardInterrupt, SystemExit):
            log.info("Scheduler stopped.")


# ══════════════════════════════════════════════════════════════
# MAIN MENU
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # Show where the token was found (or will be searched)
    token_path = _find_token_file()
    token_status = (
        str(token_path) if token_path else "NOT FOUND — will exit on first API call"
    )

    print(
        f"""
+----------------------------------------------------------+
|        NSE ML TRADING SYSTEM  —  Upstox Edition         |
|  PAPER_MODE = {str(PAPER_MODE):<5}   Source = {WATCHLIST_SOURCE:<12}           |
+----------------------------------------------------------+
  Token : {token_status}

  1  Train All Stocks
  2  Paper Trade Scan       (signals only, no real orders)
  3  Live Trade Engine      (BUY orders — honours PAPER_MODE)
  4  Exit Manager           (SELL orders — honours PAPER_MODE)
  5  Evaluate + Calibration Report
  6  Portfolio Risk Report
  7  Upstox Portfolio Summary (live)
  8  Start Daily Scheduler  (09:00 / 09:15 / 15:45 IST auto-run)
  9  Show Active Watchlist
  q  Quit
"""
    )

    dispatch = {
        "1": train_all,
        "2": paper_trade_all,
        "3": run_trade_engine,
        "4": run_exit_manager,
        "5": evaluate_all,
        "6": portfolio_risk_report,
        "7": upstox_portfolio_summary,
        "8": start_scheduler,
        "9": show_watchlist,
    }

    choice = input("Select option: ").strip().lower()
    if choice == "q":
        log.info("Goodbye.")
    elif choice in dispatch:
        dispatch[choice]()
    else:
        print("Invalid option.")
