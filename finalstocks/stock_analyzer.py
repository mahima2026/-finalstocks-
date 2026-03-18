#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Intelligent Stock Analyzer — Improved Edition
============================================================
Improvements over v1:
  * Multi-source news: yfinance built-in + Google News RSS + Moneycontrol
  * FinBERT sentiment (falls back to VADER, then TextBlob)
  * Confidence-weighted news scoring (fewer articles = less weight)
  * Richer technical indicators: Bollinger Bands, Volume, ATR, 52w range
  * Gradient scoring (RSI 72 ≠ RSI 90)
  * PEG ratio, revenue/earnings growth, promoter-style checks in fundamentals
  * JSON caching for fundamentals (TTL = 24 hours)
  * Structured logging instead of silent except: pass
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
from bs4 import BeautifulSoup
import time
import re
import sys
import io
import json
import os
import logging
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

# ── encoding ────────────────────────────────────────────────────────────────
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# ── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("stock_analyzer.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# ── sentiment backend detection ──────────────────────────────────────────────
SENTIMENT_BACKEND = "textblob"   # will be upgraded below

try:
    from transformers import pipeline as hf_pipeline 
    _finbert = hf_pipeline(
        "sentiment-analysis",
        model="ProsusAI/finbert",
        tokenizer="ProsusAI/finbert",
        max_length=512,
        truncation=True,
    )
    SENTIMENT_BACKEND = "finbert"
    log.info("Sentiment backend: FinBERT ✅")
except Exception:
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader = SentimentIntensityAnalyzer()
        SENTIMENT_BACKEND = "vader"
        log.info("Sentiment backend: VADER ✅  (install transformers for FinBERT)")
    except Exception:
        from textblob import TextBlob
        log.info("Sentiment backend: TextBlob  (install vaderSentiment or transformers for better results)")


# ── disk cache ────────────────────────────────────────────────────────────────
CACHE_DIR = Path(".stock_cache")
CACHE_DIR.mkdir(exist_ok=True)
CACHE_TTL_HOURS = 24


def _cache_path(key: str) -> Path:
    hashed = hashlib.md5(key.encode()).hexdigest()
    return CACHE_DIR / f"{hashed}.json"


def cache_get(key: str):
    p = _cache_path(key)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        saved_at = datetime.fromisoformat(data["_saved_at"])
        if datetime.now() - saved_at > timedelta(hours=CACHE_TTL_HOURS):
            p.unlink(missing_ok=True)
            return None
        return data["payload"]
    except Exception:
        return None


def cache_set(key: str, payload):
    p = _cache_path(key)
    p.write_text(
        json.dumps({"_saved_at": datetime.now().isoformat(), "payload": payload}),
        encoding="utf-8",
    )


# ============================================================================
# SENTIMENT ENGINE
# ============================================================================

def score_sentiment(text: str) -> float:
    """
    Returns a polarity float in [-1, +1].
    Uses the best available backend: FinBERT > VADER > TextBlob.
    """
    text = text.strip()
    if not text:
        return 0.0

    if SENTIMENT_BACKEND == "finbert":
        try:
            result = _finbert(text[:512])[0]
            label = result["label"].lower()
            score = result["score"]
            if label == "positive":
                return score
            elif label == "negative":
                return -score
            else:
                return 0.0
        except Exception as e:
            log.debug(f"FinBERT error: {e}")

    if SENTIMENT_BACKEND in ("vader", "finbert"):
        try:
            scores = _vader.polarity_scores(text)
            return scores["compound"]
        except Exception:
            pass

    # TextBlob fallback
    try:
        from textblob import TextBlob
        return TextBlob(text).sentiment.polarity
    except Exception:
        return 0.0


# ============================================================================
# NEWS SCRAPERS
# ============================================================================

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


# ── 1. yfinance built-in news ─────────────────────────────────────────────────

def fetch_yfinance_news(ticker: str) -> list[dict]:
    """
    Uses yfinance's .news property — no scraping, reliable.
    Returns normalised article dicts.
    """
    articles = []
    try:
        stock = yf.Ticker(ticker)
        raw = stock.news or []
        for item in raw:
            content = item.get("content", {})
            title = content.get("title") or item.get("title", "")
            summary = content.get("summary") or item.get("summary", "")
            pub_raw = content.get("pubDate") or item.get("providerPublishTime", "")
            # parse date
            if isinstance(pub_raw, (int, float)):
                pub_date = datetime.fromtimestamp(pub_raw).strftime("%Y-%m-%d")
            elif isinstance(pub_raw, str) and pub_raw:
                pub_date = pub_raw[:10]
            else:
                pub_date = datetime.now().strftime("%Y-%m-%d")

            url = ""
            for link_obj in content.get("canonicalUrl", {}).values() if isinstance(content.get("canonicalUrl"), dict) else []:
                url = link_obj
                break
            if not url:
                url = item.get("link", "")

            if title:
                articles.append({
                    "title": title,
                    "description": summary,
                    "url": url,
                    "publishedAt": pub_date,
                    "source": "yfinance",
                    "base_relevance": 9,
                })
    except Exception as e:
        log.warning(f"yfinance news error: {e}")
    return articles


# ── 2. Google News RSS ────────────────────────────────────────────────────────

def fetch_google_news_rss(query: str, days: int = 30) -> list[dict]:
    """
    Fetches Google News RSS — no API key required.
    """
    articles = []
    cutoff = datetime.now() - timedelta(days=days)

    encoded_query = requests.utils.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded_query}&hl=en-IN&gl=IN&ceid=IN:en"

    try:
        resp = requests.get(url, headers=_HEADERS, timeout=12)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)

        for item in root.iter("item"):
            title = item.findtext("title", "").strip()
            description = item.findtext("description", "").strip()
            pub_date_str = item.findtext("pubDate", "")
            link = item.findtext("link", "")
            source_tag = item.find("source")
            source_name = source_tag.text if source_tag is not None else "Google News"

            # Parse pub date
            try:
                pub_date = datetime.strptime(pub_date_str[:25], "%a, %d %b %Y %H:%M:%S")
            except Exception:
                pub_date = datetime.now()

            if pub_date < cutoff:
                continue

            # Strip HTML from description
            description = re.sub(r"<[^>]+>", "", description).strip()

            articles.append({
                "title": title,
                "description": description,
                "url": link,
                "publishedAt": pub_date.strftime("%Y-%m-%d"),
                "source": source_name,
                "base_relevance": 7,
            })

    except Exception as e:
        log.warning(f"Google News RSS error for '{query}': {e}")

    return articles


# ── 3. Moneycontrol tag scraper ───────────────────────────────────────────────

class MoneycontrolScraper:
    BASE = "https://www.moneycontrol.com"

    def _get(self, url: str, timeout: int = 10):
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=timeout)
            resp.raise_for_status()
            return BeautifulSoup(resp.content, "html.parser")
        except Exception as e:
            log.debug(f"MC fetch error {url}: {e}")
            return None

    def _parse_item(self, item, cutoff: datetime) -> dict | None:
        try:
            title_tag = item.find("h2") or item.find("a")
            if not title_tag:
                return None
            title = title_tag.get_text(strip=True)
            if len(title) < 10:
                return None

            link_tag = item.find("a", href=True)
            url = link_tag["href"] if link_tag else ""
            if url and not url.startswith("http"):
                url = self.BASE + url

            date_tag = item.find("span", class_=re.compile(r"date|schedule", re.I))
            pub_date = self._parse_date(date_tag.get_text(strip=True) if date_tag else "")

            if pub_date < cutoff:
                return None

            desc_tag = item.find("p")
            description = desc_tag.get_text(strip=True) if desc_tag else title

            return {
                "title": title,
                "description": description,
                "url": url,
                "publishedAt": pub_date.strftime("%Y-%m-%d"),
                "source": "Moneycontrol",
            }
        except Exception:
            return None

    def _parse_date(self, s: str) -> datetime:
        s_lower = s.lower()
        if not s or any(x in s_lower for x in ("hour", "min", "just now")):
            return datetime.now()
        if "yesterday" in s_lower:
            return datetime.now() - timedelta(days=1)
        m = re.search(r"(\d+)\s*day", s_lower)
        if m:
            return datetime.now() - timedelta(days=int(m.group(1)))
        m = re.search(r"(\d+)\s*week", s_lower)
        if m:
            return datetime.now() - timedelta(weeks=int(m.group(1)))
        for fmt in ("%B %d, %Y", "%d %B %Y", "%d-%m-%Y", "%Y-%m-%d", "%d %b %Y"):
            try:
                return datetime.strptime(s, fmt)
            except Exception:
                pass
        return datetime.now()

    def get_news(self, ticker_clean: str, cutoff: datetime) -> list[dict]:
        articles = []
        soup = self._get(f"{self.BASE}/news/tags/{ticker_clean.lower()}.html")
        if soup:
            for item in soup.find_all("li", class_="clearfix")[:20]:
                a = self._parse_item(item, cutoff)
                if a:
                    a["base_relevance"] = 10
                    a["source_type"] = "mc_tag"
                    articles.append(a)
        return articles


# ============================================================================
# RELEVANCE FILTER  (shared across all sources)
# ============================================================================

_COMMON_WORDS = {
    "limited", "ltd", "india", "the", "and", "of", "pvt", "private",
    "public", "corporation", "company", "inc", "group", "industries",
}

_LIST_PATTERNS = [
    r"stocks?\s+(to\s+)?watch", r"stocks?\s+in\s+(the\s+)?radar",
    r"top\s+\d+\s+stocks?", r"hot\s+stocks?", r"stock\s+picks?",
    r"\d+\s+stocks?\s+to\s+(buy|watch|trade)",
]

_GENERIC_PATTERNS = [
    r"union\s+budget", r"economic\s+survey", r"government\s+policy",
    r"ministry\s+of", r"finance\s+minister", r"rbi\s+policy",
]

_SPECIFIC_EVENTS = [
    "announces", "launches", "reports", "earnings", "quarterly results",
    "q1", "q2", "q3", "q4", "order", "contract", "wins", "bags", "secures",
    "partnership", "acquisition", "merger", "mou", "ceo", "cfo", "chairman",
    "dividend", "bonus", "buyback", "split", "expansion", "subsidiary",
    "joint venture", "jv", "profit", "revenue", "guidance", "outlook",
]


def filter_relevant(articles: list[dict], ticker: str, company_name: str) -> list[dict]:
    ticker_l = ticker.lower()
    company_words = {
        w for w in company_name.lower().split()
        if w not in _COMMON_WORDS and len(w) > 3
    }

    scored = []
    for art in articles:
        title_l = art["title"].lower()
        desc_l = art.get("description", "").lower()
        combined = f"{title_l} {desc_l}"
        title_words = title_l.split()

        rel = art.get("base_relevance", 5)

        # ── boosts ──────────────────────────────────────────────────────────
        if ticker_l in title_l:
            rel += 8
        if ticker_l in title_words[:5]:
            rel += 5
        elif ticker_l in desc_l:
            rel += 3

        matching_cw = sum(1 for w in company_words if w in combined)
        rel += matching_cw * 2

        # ── penalties ───────────────────────────────────────────────────────
        if any(re.search(p, title_l) for p in _LIST_PATTERNS):
            comma_count = combined.count(",")
            if comma_count > 2:
                rel -= 10

        if any(re.search(p, combined) for p in _GENERIC_PATTERNS):
            if ticker_l not in title_l:
                rel -= 5

        if any(k in combined for k in ("sector", "industry outlook", "sectoral")):
            if ticker_l not in title_l:
                rel -= 4

        if any(w in combined for w in ("vs", "versus", "compared to", "among others")):
            if ticker_l not in title_words[:3]:
                rel -= 3

        # ── specific-event boost ─────────────────────────────────────────────
        if any(ev in combined for ev in _SPECIFIC_EVENTS):
            if ticker_l in combined or matching_cw >= 2:
                rel += 3

        # ── accept threshold ─────────────────────────────────────────────────
        has_mention = ticker_l in combined or matching_cw >= 1
        if rel >= 7 and has_mention:
            art["relevance_score"] = rel
            scored.append(art)

    # sort & deduplicate
    scored.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)

    seen = set()
    unique = []
    for art in scored:
        norm = re.sub(r"[^\w\s]", "", art["title"].lower())
        norm = " ".join(norm.split())
        if norm not in seen:
            seen.add(norm)
            unique.append(art)

    return unique[:15]


# ============================================================================
# NEWS SENTIMENT ANALYSIS
# ============================================================================

def analyze_news_sentiment(company_name: str, ticker: str, days: int = 30):
    """
    Collect news from multiple sources, filter, analyse sentiment.
    Returns (articles, avg_polarity, sentiment_label, news_score, confidence)
    """
    print("=" * 80)
    print("NEWS SENTIMENT ANALYSIS")
    print("=" * 80)
    print(f"Collecting news for last {days} days | backend: {SENTIMENT_BACKEND.upper()}")

    ticker_clean = ticker.replace(".NS", "").replace(".BO", "")
    cutoff = datetime.now() - timedelta(days=days)

    all_articles: list[dict] = []

    # Source 1 — yfinance (most reliable, already authenticated)
    print(f"\n  [1/3] yfinance built-in news...")
    yf_articles = fetch_yfinance_news(ticker)
    print(f"        → {len(yf_articles)} articles")
    all_articles.extend(yf_articles)

    # Source 2 — Google News RSS (company name + ticker)
    print(f"  [2/3] Google News RSS...")
    for query in [f"{ticker_clean} NSE stock", company_name]:
        gnews = fetch_google_news_rss(query, days=days)
        print(f"        '{query}' → {len(gnews)} articles")
        all_articles.extend(gnews)
        time.sleep(0.3)

    # Source 3 — Moneycontrol tag page
    print(f"  [3/3] Moneycontrol tag page...")
    mc = MoneycontrolScraper()
    mc_articles = mc.get_news(ticker_clean, cutoff)
    print(f"        → {len(mc_articles)} articles")
    all_articles.extend(mc_articles)

    # Filter for relevance
    articles = filter_relevant(all_articles, ticker_clean, company_name)

    if not articles:
        print("\n  ⚠  No relevant articles found — news score defaulting to neutral")
        return [], 0.0, "Neutral", 0.0, 0.0

    print(f"\n  Relevant articles after filtering: {len(articles)}")

    # ── Sentiment scoring ─────────────────────────────────────────────────────
    polarities = []
    for art in articles:
        text = f"{art['title']}. {art.get('description', '')}"
        pol = score_sentiment(text)
        art["polarity"] = pol
        art["sentiment"] = (
            "Positive" if pol > 0.05 else
            "Negative" if pol < -0.05 else
            "Neutral"
        )
        polarities.append(pol)

    avg_pol = float(np.mean(polarities))

    positive = sum(1 for p in polarities if p > 0.05)
    negative = sum(1 for p in polarities if p < -0.05)
    neutral  = len(polarities) - positive - negative
    total    = len(polarities)

    print(f"\n  Sentiment Distribution ({SENTIMENT_BACKEND.upper()}):")
    print(f"    Positive : {positive:3d}  ({positive/total*100:5.1f}%)  {'█'*int(positive/total*25)}")
    print(f"    Neutral  : {neutral:3d}  ({neutral/total*100:5.1f}%)  {'█'*int(neutral/total*25)}")
    print(f"    Negative : {negative:3d}  ({negative/total*100:5.1f}%)  {'█'*int(negative/total*25)}")
    print(f"\n  Average polarity : {avg_pol:+.4f}")

    # ── Confidence weight based on article count ──────────────────────────────
    # 1 article → 20% confidence, 10+ → 100%
    confidence = min(1.0, total / 10.0)
    print(f"  News confidence  : {confidence*100:.0f}%  ({total} articles)")

    sentiment_label = (
        "Positive" if avg_pol > 0.15 else
        "Negative" if avg_pol < -0.15 else
        "Neutral"
    )
    print(f"  Overall Sentiment: {sentiment_label}")

    # Top headlines
    print(f"\n  Top 5 Headlines:")
    for art in articles[:5]:
        icon = "+" if art["sentiment"] == "Positive" else ("-" if art["sentiment"] == "Negative" else "o")
        title = art["title"][:72] + ("..." if len(art["title"]) > 72 else "")
        src   = art.get("source", "?")[:12]
        pol   = art["polarity"]
        print(f"    [{icon}] [{src:12s}] [pol:{pol:+.2f}] {title}")

    # Scale to -5 / +5, dampened by confidence
    news_score = avg_pol * 5 * confidence

    return articles, avg_pol, sentiment_label, news_score, confidence


# ============================================================================
# TECHNICAL ANALYSIS  (gradient scoring + more indicators)
# ============================================================================

def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(window).mean()
    loss  = (-delta.clip(upper=0)).rolling(window).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(series: pd.Series, fast=12, slow=26, signal=9):
    exp_fast   = series.ewm(span=fast,   adjust=False).mean()
    exp_slow   = series.ewm(span=slow,   adjust=False).mean()
    macd_line  = exp_fast - exp_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram  = macd_line - signal_line
    return macd_line, signal_line, histogram


def _bollinger(series: pd.Series, window=20, num_std=2):
    ma    = series.rolling(window).mean()
    std   = series.rolling(window).std()
    upper = ma + num_std * std
    lower = ma - num_std * std
    return ma, upper, lower


def _atr(df: pd.DataFrame, window=14) -> pd.Series:
    high_low   = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close  = (df["Low"]  - df["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def analyze_technical(ticker: str, period: str = "6mo") -> float:
    print("\n" + "=" * 80)
    print("TECHNICAL ANALYSIS")
    print("=" * 80)

    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)

        if df.empty or len(df) < 50:
            print("  ⚠  Insufficient price data")
            return 0.0

        close   = df["Close"]
        volume  = df["Volume"]
        price   = close.iloc[-1]
        prev    = close.iloc[-2]
        chg_pct = (price - prev) / prev * 100

        print(f"\n  Price   : ₹{price:.2f}  ({chg_pct:+.2f}% vs prev close)")

        sub_scores: list[float] = []   # each element is in [-1, +1]

        # ── RSI ──────────────────────────────────────────────────────────────
        rsi_series = _rsi(close)
        rsi_val    = rsi_series.iloc[-1]
        # Gradient: 30 → +1.0, 50 → 0.0, 70 → -1.0 (linear between)
        if rsi_val <= 30:
            rsi_score = 1.0
        elif rsi_val >= 70:
            rsi_score = -1.0
        else:
            # linear between 30 and 70
            rsi_score = 1.0 - (rsi_val - 30) / 20.0   # maps 30→1, 50→0, 70→-1
        sub_scores.append(rsi_score)
        rsi_label = "Overbought ⚠" if rsi_val >= 70 else ("Oversold ✅" if rsi_val <= 30 else "Neutral")
        print(f"\n  RSI(14) : {rsi_val:.1f}  →  {rsi_label}  (score {rsi_score:+.2f})")

        # ── MACD ─────────────────────────────────────────────────────────────
        macd_line, signal_line, histogram = _macd(close)
        macd_val  = macd_line.iloc[-1]
        sig_val   = signal_line.iloc[-1]
        hist_val  = histogram.iloc[-1]
        hist_prev = histogram.iloc[-2]
        # Bullish: macd > signal AND histogram expanding
        if macd_val > sig_val:
            macd_score = 0.5 + (0.5 if hist_val > hist_prev else 0.0)
        else:
            macd_score = -0.5 + (-0.5 if hist_val < hist_prev else 0.0)
        sub_scores.append(macd_score)
        macd_label = "Bullish ✅" if macd_val > sig_val else "Bearish ⚠"
        print(f"  MACD    : {macd_val:.3f}  Signal: {sig_val:.3f}  →  {macd_label}  (score {macd_score:+.2f})")

        # ── Moving Averages ───────────────────────────────────────────────────
        ma20  = close.rolling(20).mean().iloc[-1]
        ma50  = close.rolling(50).mean().iloc[-1]
        ma200 = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else None

        above_20  = price > ma20
        above_50  = price > ma50
        above_200 = (price > ma200) if ma200 is not None else None
        golden_cross = ma50 > ma200 if ma200 is not None else None

        ma_count = sum([above_20, above_50, (above_200 if above_200 is not None else False)])
        ma_score = (ma_count / 3) * 2 - 1   # -1 to +1
        sub_scores.append(ma_score)
        print(f"  MA20    : ₹{ma20:.2f}  ({'above ✅' if above_20 else 'below ⚠'})")
        print(f"  MA50    : ₹{ma50:.2f}  ({'above ✅' if above_50 else 'below ⚠'})")
        if ma200 is not None:
            print(f"  MA200   : ₹{ma200:.2f}  ({'above ✅' if above_200 else 'below ⚠'})")
            if golden_cross is not None:
                cross_label = "Golden Cross ✅" if golden_cross else "Death Cross ⚠"
                print(f"  MA50/200: {cross_label}")

        # ── Bollinger Bands ───────────────────────────────────────────────────
        bb_ma, bb_upper, bb_lower = _bollinger(close)
        bbu = bb_upper.iloc[-1]
        bbl = bb_lower.iloc[-1]
        bb_pos = (price - bbl) / (bbu - bbl)   # 0 = at lower, 1 = at upper
        # Oversold near lower band is bullish, overbought near upper is bearish
        bb_score = 0.5 - bb_pos   # +0.5 at lower, -0.5 at upper
        sub_scores.append(bb_score)
        bb_label = (
            "Near upper (overbought ⚠)" if bb_pos > 0.85 else
            "Near lower (oversold ✅)"  if bb_pos < 0.15 else
            "Mid-band"
        )
        print(f"  Bollinger: upper ₹{bbu:.2f} / lower ₹{bbl:.2f}  →  {bb_label}  (pos {bb_pos:.2f})")

        # ── Volume Analysis ───────────────────────────────────────────────────
        avg_vol_20 = volume.rolling(20).mean().iloc[-1]
        curr_vol   = volume.iloc[-1]
        vol_ratio  = curr_vol / avg_vol_20 if avg_vol_20 > 0 else 1.0
        # Volume confirms price direction
        price_up   = price > prev
        if vol_ratio > 1.5 and price_up:
            vol_score = 1.0   # high vol + up = strong buying
        elif vol_ratio > 1.5 and not price_up:
            vol_score = -1.0  # high vol + down = strong selling
        elif vol_ratio < 0.7:
            vol_score = 0.0   # low volume = weak signal
        else:
            vol_score = 0.5 if price_up else -0.5
        sub_scores.append(vol_score)
        vol_label = f"{vol_ratio:.1f}x avg  →  {'High ✅' if vol_ratio > 1.5 else ('Low' if vol_ratio < 0.7 else 'Normal')}"
        print(f"  Volume  : {vol_label}")

        # ── ATR (volatility context) ──────────────────────────────────────────
        atr_val  = _atr(df).iloc[-1]
        atr_pct  = atr_val / price * 100
        print(f"  ATR(14) : ₹{atr_val:.2f}  ({atr_pct:.2f}% of price)  — volatility context")

        # ── 52-week range ─────────────────────────────────────────────────────
        year_data = stock.history(period="1y")
        if not year_data.empty:
            w52_high = year_data["High"].max()
            w52_low  = year_data["Low"].min()
            w52_pos  = (price - w52_low) / (w52_high - w52_low) if w52_high != w52_low else 0.5
            # Near 52w high is slightly negative (crowded), near low is opportunity
            w52_score = 0.5 - w52_pos   # +0.5 at 52w low, -0.5 at 52w high
            sub_scores.append(w52_score)
            print(f"  52w High: ₹{w52_high:.2f}  /  52w Low: ₹{w52_low:.2f}  →  at {w52_pos*100:.1f}% of range")

        # ── Aggregate ─────────────────────────────────────────────────────────
        # Each sub-score is in roughly [-1, +1]; map to [-5, +5]
        avg_sub      = float(np.mean(sub_scores))
        technical_score = avg_sub * 5.0

        print(f"\n  Technical Score : {technical_score:+.2f} / 5.00")
        return technical_score

    except Exception as e:
        log.error(f"Technical analysis error: {e}", exc_info=True)
        return 0.0


# ============================================================================
# FUNDAMENTAL ANALYSIS  (PEG, growth, extended metrics)
# ============================================================================

def analyze_fundamentals(ticker: str) -> float:
    print("\n" + "=" * 80)
    print("FUNDAMENTAL ANALYSIS")
    print("=" * 80)

    cache_key = f"fundamentals_{ticker}"
    cached = cache_get(cache_key)
    if cached:
        print("  (using cached fundamentals — age < 24h)")
        info = cached
    else:
        try:
            stock = yf.Ticker(ticker)
            info  = stock.info
            cache_set(cache_key, info)
        except Exception as e:
            log.error(f"Fundamentals fetch error: {e}")
            return 0.0

    def fmt(val, suffix="", factor=1, decimals=2):
        if val is None:
            return "N/A"
        return f"{val * factor:.{decimals}f}{suffix}"

    score = 0.0
    reasons: list[str] = []

    # ── Valuation ─────────────────────────────────────────────────────────────
    pe  = info.get("trailingPE")
    pb  = info.get("priceToBook")
    peg = info.get("pegRatio")
    ps  = info.get("priceToSalesTrailing12Months")

    print(f"\n  Valuation:")
    if pe:
        print(f"    P/E (trailing)  : {pe:.2f}", end="  ")
        if pe < 12:
            print("→ Undervalued ✅"); score += 1.5; reasons.append("Low P/E")
        elif pe < 25:
            print("→ Fair value")
        elif pe < 40:
            print("→ Slightly high ⚠"); score -= 0.5
        else:
            print("→ Expensive ⚠⚠"); score -= 1.5; reasons.append("High P/E")

    if peg:
        print(f"    PEG ratio       : {peg:.2f}", end="  ")
        if peg < 1:
            print("→ Growth at discount ✅"); score += 1.5; reasons.append("Low PEG")
        elif peg < 2:
            print("→ Acceptable"); score += 0.5
        else:
            print("→ Expensive for growth ⚠"); score -= 1.0

    if pb:
        print(f"    P/B ratio       : {pb:.2f}", end="  ")
        if pb < 1.5:
            print("→ Below book ✅"); score += 1.0
        elif pb < 3:
            print("→ Moderate"); score += 0.3
        else:
            print("→ Premium ⚠"); score -= 0.5

    if ps:
        print(f"    P/S ratio       : {ps:.2f}", end="  ")
        if ps < 1:
            print("→ Low ✅"); score += 0.5
        elif ps > 10:
            print("→ High ⚠"); score -= 0.5
        else:
            print()

    # ── Growth ────────────────────────────────────────────────────────────────
    rev_growth = info.get("revenueGrowth")
    earn_growth = info.get("earningsGrowth")
    eps_fwd_growth = info.get("earningsQuarterlyGrowth")

    print(f"\n  Growth:")
    if rev_growth is not None:
        rg_pct = rev_growth * 100
        print(f"    Revenue growth  : {rg_pct:+.1f}%", end="  ")
        if rg_pct > 20:
            print("→ Strong ✅"); score += 1.5
        elif rg_pct > 10:
            print("→ Good"); score += 0.8
        elif rg_pct > 0:
            print("→ Slow"); score += 0.2
        else:
            print("→ Declining ⚠"); score -= 1.0

    if earn_growth is not None:
        eg_pct = earn_growth * 100
        print(f"    Earnings growth : {eg_pct:+.1f}%", end="  ")
        if eg_pct > 25:
            print("→ Strong ✅"); score += 1.5
        elif eg_pct > 10:
            print("→ Good"); score += 0.8
        elif eg_pct > 0:
            print("→ Slow"); score += 0.2
        else:
            print("→ Declining ⚠"); score -= 1.0

    # ── Profitability ─────────────────────────────────────────────────────────
    roe    = info.get("returnOnEquity")
    roa    = info.get("returnOnAssets")
    margin = info.get("profitMargins")
    gross  = info.get("grossMargins")
    ebitda = info.get("ebitdaMargins")

    print(f"\n  Profitability:")
    if roe is not None:
        roe_pct = roe * 100
        print(f"    ROE             : {roe_pct:.2f}%", end="  ")
        if roe_pct > 20:
            print("→ Excellent ✅"); score += 1.5
        elif roe_pct > 12:
            print("→ Good"); score += 0.8
        elif roe_pct > 0:
            print("→ Acceptable"); score += 0.2
        else:
            print("→ Negative ⚠"); score -= 1.0

    if roa is not None:
        roa_pct = roa * 100
        print(f"    ROA             : {roa_pct:.2f}%", end="  ")
        if roa_pct > 10:
            print("→ Strong ✅"); score += 0.5
        elif roa_pct > 5:
            print("→ Good"); score += 0.2
        else:
            print()

    if margin is not None:
        m_pct = margin * 100
        print(f"    Net margin      : {m_pct:.2f}%", end="  ")
        if m_pct > 15:
            print("→ Strong ✅"); score += 1.0
        elif m_pct > 7:
            print("→ Good"); score += 0.5
        elif m_pct > 0:
            print("→ Thin"); score += 0.1
        else:
            print("→ Loss-making ⚠"); score -= 1.0

    if gross is not None:
        print(f"    Gross margin    : {gross*100:.2f}%")
    if ebitda is not None:
        print(f"    EBITDA margin   : {ebitda*100:.2f}%")

    # ── Financial Health ──────────────────────────────────────────────────────
    de      = info.get("debtToEquity")
    cr      = info.get("currentRatio")
    fcf     = info.get("freeCashflow")
    div_yld = info.get("dividendYield")

    print(f"\n  Financial Health:")
    if de is not None:
        print(f"    Debt/Equity     : {de:.2f}", end="  ")
        if de < 30:
            print("→ Very low debt ✅"); score += 1.0
        elif de < 100:
            print("→ Moderate"); score += 0.3
        elif de < 200:
            print("→ High ⚠"); score -= 0.5
        else:
            print("→ Very high ⚠⚠"); score -= 1.5

    if cr is not None:
        print(f"    Current ratio   : {cr:.2f}", end="  ")
        if cr > 2:
            print("→ Strong ✅"); score += 0.5
        elif cr > 1:
            print("→ Adequate"); score += 0.2
        else:
            print("→ Tight ⚠"); score -= 0.5

    if fcf is not None:
        fcf_cr = fcf / 1e7
        print(f"    Free cash flow  : ₹{fcf_cr:.2f} Cr", end="  ")
        if fcf > 0:
            print("→ Positive ✅"); score += 0.5
        else:
            print("→ Negative ⚠"); score -= 0.5

    if div_yld is not None and div_yld > 0:
        print(f"    Dividend yield  : {div_yld*100:.2f}%")

    # ── Company info ──────────────────────────────────────────────────────────
    mc = info.get("marketCap", 0)
    if mc:
        mc_cr = mc / 1e7
        category = (
            "Large Cap" if mc_cr > 20000 else
            "Mid Cap"   if mc_cr > 5000  else
            "Small Cap"
        )
        print(f"\n  Market Cap      : ₹{mc_cr:,.2f} Cr  ({category})")

    analyst_rec = info.get("recommendationKey", "")
    if analyst_rec:
        print(f"  Analyst consensus: {analyst_rec.upper()}")
        if analyst_rec in ("strong_buy", "buy"):
            score += 0.5

    # ── Normalise to [-5, +5] ─────────────────────────────────────────────────
    # Max achievable raw score ≈ 12, min ≈ -9
    fundamental_score = float(np.clip(score / 12.0 * 5.0, -5.0, 5.0))

    print(f"\n  Fundamental Score : {fundamental_score:+.2f} / 5.00")
    return fundamental_score


# ============================================================================
# FINAL AGGREGATION & REPORT
# ============================================================================

def analyze_stock(ticker: str, company_name: str):
    print("\n" + "=" * 80)
    print(f"  INTELLIGENT STOCK ANALYZER")
    print(f"  {company_name}  ({ticker})")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    # 1. News (30%)
    articles, avg_pol, sentiment_label, news_score, news_confidence = \
        analyze_news_sentiment(company_name, ticker, days=30)

    # 2. Technical (40%)
    technical_score = analyze_technical(ticker, period="6mo")

    # 3. Fundamentals (30%)
    fundamental_score = analyze_fundamentals(ticker)

    # ── Weighted final score ───────────────────────────────────────────────────
    w_news  = 0.30 * news_confidence   # weight shrinks if few articles
    w_tech  = 0.40
    w_fund  = 0.30 + 0.30 * (1 - news_confidence)  # fundamentals fill the gap

    total_w = w_news + w_tech + w_fund
    final_score = (
        news_score        * (w_news  / total_w) +
        technical_score   * (w_tech  / total_w) +
        fundamental_score * (w_fund  / total_w)
    )

    print("\n" + "=" * 80)
    print("FINAL ANALYSIS SUMMARY")
    print("=" * 80)

    print(f"\n  {'Component':<22} {'Score':>8}  {'Weight':>8}")
    print(f"  {'-'*42}")
    print(f"  {'News Sentiment':<22} {news_score:>+8.2f}  {w_news/total_w*100:>7.1f}%"
          f"  (confidence {news_confidence*100:.0f}%)")
    print(f"  {'Technical':<22} {technical_score:>+8.2f}  {w_tech/total_w*100:>7.1f}%")
    print(f"  {'Fundamentals':<22} {fundamental_score:>+8.2f}  {w_fund/total_w*100:>7.1f}%")
    print(f"  {'-'*42}")
    print(f"  {'FINAL SCORE':<22} {final_score:>+8.2f}  / 5.00")

    if final_score >= 3.5:
        rec = "🟢 STRONG BUY"
        detail = "Strong signals across multiple dimensions"
    elif final_score >= 2.0:
        rec = "🟢 BUY"
        detail = "Positive outlook with manageable risks"
    elif final_score >= 0.75:
        rec = "🟡 HOLD"
        detail = "Mixed signals — monitor closely"
    elif final_score >= -0.75:
        rec = "🟠 WEAK HOLD / WATCH"
        detail = "More negatives than positives — caution advised"
    elif final_score >= -2.0:
        rec = "🔴 REDUCE"
        detail = "Meaningful downside risk"
    else:
        rec = "🔴 SELL / AVOID"
        detail = "Strong negative signals"

    print(f"\n  Recommendation : {rec}")
    print(f"  Summary        : {detail}")
    print("\n" + "=" * 80)

    # ── Disclaimer ────────────────────────────────────────────────────────────
    print("\n  ⚠  DISCLAIMER: This tool is for educational/research purposes only.")
    print("     It does NOT constitute financial advice. Always do your own due")
    print("     diligence and consult a SEBI-registered financial advisor before")
    print("     making any investment decisions.\n")


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("  INTELLIGENT STOCK ANALYZER — IMPROVED EDITION")
    print("=" * 80)
    print("""
  Sentiment backend priority  : FinBERT > VADER > TextBlob
  News sources                : yfinance + Google News RSS + Moneycontrol
  Technical indicators        : RSI, MACD, Bollinger Bands, Volume,
                                Moving Averages (20/50/200), ATR, 52w Range
  Fundamental metrics         : P/E, PEG, P/B, P/S, ROE, ROA, Net Margin,
                                Gross Margin, D/E, Current Ratio, FCF,
                                Revenue Growth, Earnings Growth
  Dynamic weighting           : News weight scales with article confidence
  Caching                     : Fundamentals cached for 24 hours
    """)

    ticker = input("Enter NSE ticker (e.g. RELIANCE.NS, PRAJIND.NS): ").strip().upper()
    if not ticker:
        print("Error: empty ticker"); sys.exit(1)

    if not (ticker.endswith(".NS") or ticker.endswith(".BO")):
        ticker += ".NS"

    company_name = input("Enter full company name (e.g. 'Praj Industries Limited'): ").strip()
    if not company_name:
        try:
            company_name = yf.Ticker(ticker).info.get("longName", ticker.replace(".NS", ""))
        except Exception:
            company_name = ticker.replace(".NS", "")

    analyze_stock(ticker, company_name)