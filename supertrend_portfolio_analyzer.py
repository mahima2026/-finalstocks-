# supertrend_portfolio_analyzer.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import requests
import gzip
import io
import sys
import time
from datetime import datetime, timedelta
from tabulate import tabulate

# Import your existing strategy function
from strategy_rsi_supertrend import strategy_rsi_supertrend

# =========================================================
# UPSTOX API ENDPOINTS
# =========================================================
HOLDINGS_URL = "https://api.upstox.com/v2/portfolio/long-term-holdings"
POSITIONS_URL = "https://api.upstox.com/v2/portfolio/short-term-positions"
LTP_URL = "https://api.upstox.com/v2/market-quote/ltp"
INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz"

# =========================================================
# ACCESS TOKEN — read once and cache
# =========================================================
_access_token_cache = None

def get_access_token():
    global _access_token_cache
    if _access_token_cache is None:
        try:
            with open("access_token.txt") as f:
                _access_token_cache = f.read().strip()
        except FileNotFoundError:
            print("❌ access_token.txt not found")
            sys.exit(1)
    return _access_token_cache

# =========================================================
# INSTRUMENT LOOKUP
# =========================================================
def get_stock_token(symbol):
    try:
        r = requests.get(INSTRUMENTS_URL, timeout=30)
        with gzip.open(io.BytesIO(r.content), "rt") as f:
            df = pd.read_csv(f)

        match = df[
            (df["tradingsymbol"].str.upper() == symbol.upper()) &
            (df["instrument_key"].str.startswith("NSE_EQ"))
        ]

        if match.empty:
            return None

        return match.iloc[0]["instrument_key"]

    except Exception as e:
        print(f"❌ Instrument lookup failed for {symbol}: {e}")
        return None

# =========================================================
# HISTORICAL DATA — with retry logic
# =========================================================
def get_historical_data(token, days=365, retries=3):
    to_date = datetime.now().strftime("%Y-%m-%d")
    from_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    url = f"https://api.upstox.com/v2/historical-candle/{token}/day/{to_date}/{from_date}"
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {get_access_token()}"
    }

    for attempt in range(retries):
        try:
            r = requests.get(url, headers=headers, timeout=10)
            if r.status_code == 200:
                break
            time.sleep(1)
        except Exception:
            if attempt < retries - 1:
                time.sleep(1)
                continue
            return None
    else:
        return None

    try:
        candles = r.json().get("data", {}).get("candles", [])
        if not candles:
            return None

        df = pd.DataFrame(
            candles,
            columns=["timestamp", "open", "high", "low", "close", "volume", "oi"]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df.set_index("timestamp", inplace=True)
        return df[["open", "high", "low", "close", "volume"]].astype(float).sort_index()

    except Exception:
        return None

# =========================================================
# SUPPORT & RESISTANCE — local pivot-based
# =========================================================
def calculate_support_resistance(df, lookback=60, window=5):
    """
    Identify S&R using local pivot highs/lows rather than simply
    picking the top-N values (which tend to cluster in the same candles).
    """
    recent = df.tail(lookback)
    highs = recent['high'].values
    lows = recent['low'].values

    resistance = [
        highs[i]
        for i in range(window, len(highs) - window)
        if highs[i] == max(highs[i - window: i + window + 1])
    ]

    support = [
        lows[i]
        for i in range(window, len(lows) - window)
        if lows[i] == min(lows[i - window: i + window + 1])
    ]

    return {
        'resistance': sorted(set(resistance), reverse=True)[:3],
        'support':    sorted(set(support),    reverse=True)[:3]
    }

# =========================================================
# CORRECT ATR CALCULATION
# =========================================================
def calculate_atr(df, period=14):
    """True ATR: max(H-L, |H-prev_close|, |L-prev_close|)"""
    prev_close = df['close'].shift(1)
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - prev_close).abs(),
        (df['low']  - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.tail(period).mean()

# =========================================================
# UPSIDE / DOWNSIDE PROJECTION
# =========================================================
def calculate_price_targets(current_price, df_ind, signal):
    """Calculate potential upside/downside based on SuperTrend and S&R levels"""
    try:
        atr        = calculate_atr(df_ind)
        sr_levels  = calculate_support_resistance(df_ind)

        # 52-week context (informational — used in target fallback)
        high_52w = df_ind['close'].tail(252).max()
        low_52w  = df_ind['close'].tail(252).min()

        targets = {
            'current_price':      current_price,
            'atr':                atr,
            'high_52w':           high_52w,
            'low_52w':            low_52w,
            'resistance_1':       None,
            'resistance_2':       None,
            'support_1':          None,
            'support_2':          None,
            'target_price':       None,
            'stop_loss':          None,
            'upside_pct':         0,
            'downside_risk_pct':  0
        }

        if signal == "BUY":
            resistances = [r for r in sr_levels['resistance'] if r > current_price]

            if len(resistances) >= 1:
                targets['resistance_1'] = resistances[0]
                targets['target_price'] = resistances[0]
            if len(resistances) >= 2:
                targets['resistance_2'] = resistances[1]

            # Fallback: use 52w high if above current price, else ATR-based
            if targets['target_price'] is None:
                if high_52w > current_price:
                    targets['target_price'] = high_52w
                else:
                    targets['target_price'] = current_price + (2 * atr)

            targets['upside_pct'] = (
                (targets['target_price'] - current_price) / current_price
            ) * 100

            supports = [s for s in sr_levels['support'] if s < current_price]
            if supports:
                targets['support_1'] = supports[0]
                targets['stop_loss'] = supports[0]
            else:
                targets['stop_loss'] = current_price - (1.5 * atr)

            targets['downside_risk_pct'] = (
                (current_price - targets['stop_loss']) / current_price
            ) * 100

        elif signal == "SELL":
            supports = [s for s in sr_levels['support'] if s < current_price]

            if len(supports) >= 1:
                targets['support_1'] = supports[0]
                targets['target_price'] = supports[0]
            if len(supports) >= 2:
                targets['support_2'] = supports[1]

            # Fallback: use 52w low if below current price, else ATR-based
            if targets['target_price'] is None:
                if low_52w < current_price:
                    targets['target_price'] = low_52w
                else:
                    targets['target_price'] = current_price - (2 * atr)

            targets['downside_risk_pct'] = (
                (current_price - targets['target_price']) / current_price
            ) * 100

            resistances = [r for r in sr_levels['resistance'] if r > current_price]
            if resistances:
                targets['resistance_1'] = resistances[0]
                targets['stop_loss']    = resistances[0]
            else:
                targets['stop_loss'] = current_price + (1.5 * atr)

            targets['upside_pct'] = -(
                (targets['stop_loss'] - current_price) / current_price
            ) * 100

        else:  # HOLD
            resistances = [r for r in sr_levels['resistance'] if r > current_price]
            supports    = [s for s in sr_levels['support']    if s < current_price]

            if resistances:
                targets['resistance_1'] = resistances[0]
            if supports:
                targets['support_1'] = supports[0]

        return targets

    except Exception as e:
        print(f"Error calculating targets: {e}")
        return None

# =========================================================
# SUPERTREND ANALYSIS FOR SINGLE STOCK
# =========================================================
def analyze_stock_supertrend(symbol, current_price):
    """Analyze a single stock using SuperTrend strategy"""
    try:
        token = get_stock_token(symbol)
        if not token:
            return None

        df = get_historical_data(token, days=365)
        if df is None or len(df) < 50:
            return None

        signal, df_ind, buy_score, sell_score, _ = strategy_rsi_supertrend(df, False, 4, 4)

        last    = df_ind.iloc[-1]
        targets = calculate_price_targets(current_price, df_ind, signal)

        return {
            'symbol':            symbol,
            'signal':            signal,
            'current_price':     current_price,
            'rsi':               last.RSI,
            'supertrend':        'BULLISH' if last.SuperTrend else 'BEARISH',
            'buy_score':         buy_score,
            'sell_score':        sell_score,
            'target_price':      targets['target_price']     if targets else None,
            'stop_loss':         targets['stop_loss']        if targets else None,
            'upside_pct':        targets['upside_pct']       if targets else 0,
            'downside_risk_pct': targets['downside_risk_pct'] if targets else 0,
            'resistance_1':      targets['resistance_1']     if targets else None,
            'support_1':         targets['support_1']        if targets else None,
            'high_52w':          targets['high_52w']         if targets else None,
            'low_52w':           targets['low_52w']          if targets else None,
            'atr':               targets['atr']              if targets else None
        }

    except Exception as e:
        print(f"Error analyzing {symbol}: {e}")
        return None

# =========================================================
# FETCH PORTFOLIO DATA
# =========================================================
def get_holdings():
    try:
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {get_access_token()}"
        }
        response = requests.get(HOLDINGS_URL, headers=headers, timeout=10)
        if response.status_code != 200:
            print(f"❌ Holdings API Error: {response.status_code}")
            return []
        return response.json().get("data", [])

    except Exception as e:
        print(f"❌ Error fetching holdings: {e}")
        return []

def get_positions():
    try:
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {get_access_token()}"
        }
        response = requests.get(POSITIONS_URL, headers=headers, timeout=10)
        if response.status_code != 200:
            return []
        return response.json().get("data", [])

    except Exception as e:
        return []

# =========================================================
# PORTFOLIO ANALYZER WITH SUPERTREND
# =========================================================
class PortfolioAnalyzer:
    def __init__(self):
        self.holdings            = []
        self.positions           = []
        self.portfolio_df        = None
        self.supertrend_analysis = []

    def fetch_data(self):
        print("📊 Fetching portfolio data...\n")
        self.holdings  = get_holdings()
        self.positions = get_positions()

        if not self.holdings and not self.positions:
            print("❌ No holdings or positions found")
            return False
        return True

    def process_holdings(self):
        holdings_data = []
        for h in self.holdings:
            holdings_data.append({
                'Symbol':        h.get('tradingsymbol', 'N/A'),
                'Quantity':      h.get('quantity', 0),
                'Avg_Price':     h.get('average_price', 0),
                'LTP':           h.get('last_price', 0),
                'Current_Value': h.get('quantity', 0) * h.get('last_price', 0),
                'Investment':    h.get('quantity', 0) * h.get('average_price', 0),
                'PnL':           h.get('pnl', 0),
                'Day_Change':    h.get('day_change', 0),
                'Day_Change_Pct': h.get('day_change_percentage', 0),
                'Type':          'Holding'
            })
        return pd.DataFrame(holdings_data)

    def process_positions(self):
        positions_data = []
        for p in self.positions:
            qty = p.get('quantity', 0)
            positions_data.append({
                'Symbol':        p.get('tradingsymbol', 'N/A'),
                'Quantity':      qty,
                'Avg_Price':     p.get('average_price', 0),
                'LTP':           p.get('last_price', 0),
                'Current_Value': qty * p.get('last_price', 0),
                'Investment':    qty * p.get('average_price', 0),
                'PnL':           p.get('pnl', 0),
                'Day_Change':    p.get('day_change', 0),
                # Use API field if available, otherwise 0
                'Day_Change_Pct': p.get('day_change_percentage', 0),
                'Type':          'Position'
            })
        return pd.DataFrame(positions_data)

    def combine_portfolio(self):
        holdings_df  = self.process_holdings()
        positions_df = self.process_positions()

        if not holdings_df.empty and not positions_df.empty:
            self.portfolio_df = pd.concat([holdings_df, positions_df], ignore_index=True)
        elif not holdings_df.empty:
            self.portfolio_df = holdings_df
        elif not positions_df.empty:
            self.portfolio_df = positions_df
        else:
            self.portfolio_df = pd.DataFrame()

        if not self.portfolio_df.empty:
            self.portfolio_df['PnL_Pct'] = (
                self.portfolio_df['PnL'] / self.portfolio_df['Investment'].replace(0, np.nan)
            ) * 100

            total_value = self.portfolio_df['Current_Value'].sum()
            self.portfolio_df['Weight'] = (
                self.portfolio_df['Current_Value'] / total_value
            ) * 100 if total_value > 0 else 0

    def run_supertrend_analysis(self):
        print("\n🔍 Running SuperTrend analysis on portfolio stocks...")
        print("This may take a moment...\n")

        for _, row in self.portfolio_df.iterrows():
            symbol        = row['Symbol']
            current_price = row['LTP']

            print(f"Analyzing {symbol}... ", end='', flush=True)
            analysis = analyze_stock_supertrend(symbol, current_price)

            if analysis:
                self.supertrend_analysis.append(analysis)
                print(f"✅ {analysis['signal']}")
            else:
                print("❌ Failed")

    def calculate_metrics(self):
        if self.portfolio_df is None or self.portfolio_df.empty:
            return {}

        total_investment = self.portfolio_df['Investment'].sum()
        total_current    = self.portfolio_df['Current_Value'].sum()
        total_pnl        = self.portfolio_df['PnL'].sum()
        total_pnl_pct    = (total_pnl / total_investment * 100) if total_investment > 0 else 0

        # Note: volatility & Sharpe below are computed from unrealized PnL snapshots,
        # not time-series returns — treat as a rough relative dispersion metric only.
        returns              = self.portfolio_df['PnL_Pct'].dropna().values
        portfolio_volatility = np.std(returns) if len(returns) > 1 else 0

        risk_free_rate = 2.0  # percent
        avg_return     = np.mean(returns) if len(returns) > 0 else 0
        sharpe_ratio   = (
            (avg_return - risk_free_rate) / portfolio_volatility
            if portfolio_volatility > 0 else 0
        )

        return {
            'Total Investment':   total_investment,
            'Current Value':      total_current,
            'Total PnL':          total_pnl,
            'Total PnL %':        total_pnl_pct,
            'Number of Stocks':   len(self.portfolio_df),
            'Portfolio Volatility': portfolio_volatility,
            'Sharpe Ratio':       sharpe_ratio,
            'Best Performer':     self.portfolio_df.loc[self.portfolio_df['PnL_Pct'].idxmax(), 'Symbol'],
            'Worst Performer':    self.portfolio_df.loc[self.portfolio_df['PnL_Pct'].idxmin(), 'Symbol'],
            'Highest Weight':     self.portfolio_df.loc[self.portfolio_df['Weight'].idxmax(), 'Symbol']
        }

    def print_summary(self):
        print("\n" + "=" * 80)
        print("💼 PORTFOLIO SUMMARY")
        print("=" * 80)

        metrics = self.calculate_metrics()

        print(f"\n📈 Overall Performance:")
        print(f"  Total Investment    : ₹{metrics['Total Investment']:,.2f}")
        print(f"  Current Value       : ₹{metrics['Current Value']:,.2f}")
        print(f"  Total P&L           : ₹{metrics['Total PnL']:,.2f} ({metrics['Total PnL %']:+.2f}%)")
        print(f"  Number of Stocks    : {metrics['Number of Stocks']}")

        print(f"\n📊 Risk Metrics (approximate — based on unrealized PnL snapshot):")
        print(f"  Portfolio Volatility: {metrics['Portfolio Volatility']:.2f}%")
        print(f"  Sharpe Ratio        : {metrics['Sharpe Ratio']:.2f}")

        print(f"\n🏆 Top Performers:")
        print(f"  Best Stock          : {metrics['Best Performer']}")
        print(f"  Worst Stock         : {metrics['Worst Performer']}")
        print(f"  Highest Allocation  : {metrics['Highest Weight']}")

    def print_holdings_table(self):
        if self.portfolio_df is None or self.portfolio_df.empty:
            print("❌ No holdings to display")
            return

        print("\n" + "=" * 80)
        print("📋 DETAILED HOLDINGS")
        print("=" * 80 + "\n")

        display_df = self.portfolio_df.sort_values('PnL_Pct', ascending=False).copy()

        display_df['Investment']   = display_df['Investment'].apply(lambda x: f"₹{x:,.0f}")
        display_df['Current_Value'] = display_df['Current_Value'].apply(lambda x: f"₹{x:,.0f}")
        display_df['PnL']          = display_df['PnL'].apply(lambda x: f"₹{x:,.0f}")
        display_df['PnL_Pct']      = display_df['PnL_Pct'].apply(
            lambda x: f"{x:+.2f}%" if pd.notna(x) else "N/A"
        )
        display_df['Weight']       = display_df['Weight'].apply(lambda x: f"{x:.1f}%")
        display_df['LTP']          = display_df['LTP'].apply(lambda x: f"₹{x:.2f}")

        cols = ['Symbol', 'Quantity', 'Avg_Price', 'LTP', 'Investment',
                'Current_Value', 'PnL', 'PnL_Pct', 'Weight', 'Type']

        print(tabulate(display_df[cols], headers='keys', tablefmt='grid', showindex=False))

    def _safe_risk_reward(self, upside, downside):
        """Return risk-reward string, guarding against zero downside."""
        if downside and downside > 0:
            return f"1:{upside / downside:.2f}"
        return "N/A"

    def print_supertrend_report(self):
        if not self.supertrend_analysis:
            print("\n❌ No SuperTrend analysis available")
            return

        print("\n" + "=" * 100)
        print("🎯 SUPERTREND STRATEGY REPORT")
        print("=" * 100)

        st_df = pd.DataFrame(self.supertrend_analysis)

        buy_stocks  = st_df[st_df['signal'] == 'BUY'].copy()
        sell_stocks = st_df[st_df['signal'] == 'SELL'].copy()
        hold_stocks = st_df[st_df['signal'] == 'HOLD'].copy()

        # ===== BUY SIGNALS =====
        if not buy_stocks.empty:
            print("\n🟢 BUY SIGNALS")
            print("-" * 100)

            buy_display = buy_stocks[[
                'symbol', 'current_price', 'rsi', 'supertrend',
                'target_price', 'stop_loss', 'upside_pct',
                'buy_score', 'resistance_1', 'high_52w'
            ]].copy()
            buy_display.columns = [
                'Symbol', 'CMP', 'RSI', 'Trend', 'Target',
                'Stop Loss', 'Upside %', 'Score', 'R1', '52W High'
            ]

            buy_display['CMP']      = buy_display['CMP'].apply(lambda x: f"₹{x:.2f}")
            buy_display['Target']   = buy_display['Target'].apply(lambda x: f"₹{x:.2f}" if pd.notna(x) else "-")
            buy_display['Stop Loss'] = buy_display['Stop Loss'].apply(lambda x: f"₹{x:.2f}" if pd.notna(x) else "-")
            buy_display['Upside %'] = buy_display['Upside %'].apply(lambda x: f"+{x:.1f}%" if x > 0 else f"{x:.1f}%")
            buy_display['RSI']      = buy_display['RSI'].apply(lambda x: f"{x:.1f}")
            buy_display['Score']    = buy_display['Score'].apply(lambda x: f"{x:.1f}")
            buy_display['R1']       = buy_display['R1'].apply(lambda x: f"₹{x:.2f}" if pd.notna(x) else "-")
            buy_display['52W High'] = buy_display['52W High'].apply(lambda x: f"₹{x:.2f}" if pd.notna(x) else "-")

            print(tabulate(buy_display, headers='keys', tablefmt='grid', showindex=False))

            print("\n💡 Buy Recommendations:")
            for _, stock in buy_stocks.iterrows():
                rr = self._safe_risk_reward(stock['upside_pct'], stock['downside_risk_pct'])
                print(f"\n  📌 {stock['symbol']}")
                print(f"     Current: ₹{stock['current_price']:.2f} | Target: ₹{stock['target_price']:.2f} | Stop Loss: ₹{stock['stop_loss']:.2f}")
                print(f"     Potential Upside: +{stock['upside_pct']:.1f}% | Risk: -{stock['downside_risk_pct']:.1f}%")
                print(f"     Risk-Reward Ratio: {rr}")
                print(f"     52W Range: ₹{stock['low_52w']:.2f} – ₹{stock['high_52w']:.2f}")

                if stock['upside_pct'] > 10:
                    print(f"     🚀 Strong upside potential - Consider accumulating")
                elif stock['upside_pct'] > 5:
                    print(f"     ✅ Moderate upside - Good for swing trade")
                else:
                    print(f"     ⚠️  Limited upside - Wait for better entry")

        # ===== SELL SIGNALS =====
        if not sell_stocks.empty:
            print("\n\n🔴 SELL SIGNALS")
            print("-" * 100)

            sell_display = sell_stocks[[
                'symbol', 'current_price', 'rsi', 'supertrend',
                'target_price', 'stop_loss', 'downside_risk_pct',
                'sell_score', 'support_1', 'low_52w'
            ]].copy()
            sell_display.columns = [
                'Symbol', 'CMP', 'RSI', 'Trend', 'Target',
                'Stop Loss', 'Downside %', 'Score', 'S1', '52W Low'
            ]

            sell_display['CMP']        = sell_display['CMP'].apply(lambda x: f"₹{x:.2f}")
            sell_display['Target']     = sell_display['Target'].apply(lambda x: f"₹{x:.2f}" if pd.notna(x) else "-")
            sell_display['Stop Loss']  = sell_display['Stop Loss'].apply(lambda x: f"₹{x:.2f}" if pd.notna(x) else "-")
            sell_display['Downside %'] = sell_display['Downside %'].apply(lambda x: f"-{x:.1f}%" if x > 0 else f"{x:.1f}%")
            sell_display['RSI']        = sell_display['RSI'].apply(lambda x: f"{x:.1f}")
            sell_display['Score']      = sell_display['Score'].apply(lambda x: f"{x:.1f}")
            sell_display['S1']         = sell_display['S1'].apply(lambda x: f"₹{x:.2f}" if pd.notna(x) else "-")
            sell_display['52W Low']    = sell_display['52W Low'].apply(lambda x: f"₹{x:.2f}" if pd.notna(x) else "-")

            print(tabulate(sell_display, headers='keys', tablefmt='grid', showindex=False))

            print("\n💡 Sell Recommendations:")
            for _, stock in sell_stocks.iterrows():
                print(f"\n  📌 {stock['symbol']}")
                print(f"     Current: ₹{stock['current_price']:.2f} | Target: ₹{stock['target_price']:.2f} | Stop Loss: ₹{stock['stop_loss']:.2f}")
                print(f"     ⚠️  Exit recommended - Trend turned bearish")
                print(f"     RSI: {stock['rsi']:.1f} | Sell Score: {stock['sell_score']:.1f}")
                print(f"     52W Range: ₹{stock['low_52w']:.2f} – ₹{stock['high_52w']:.2f}")

        # ===== HOLD SIGNALS =====
        if not hold_stocks.empty:
            print("\n\n🟡 HOLD SIGNALS")
            print("-" * 100)

            hold_display = hold_stocks[[
                'symbol', 'current_price', 'rsi', 'supertrend',
                'resistance_1', 'support_1'
            ]].copy()
            hold_display.columns = ['Symbol', 'CMP', 'RSI', 'Trend', 'Resistance', 'Support']

            hold_display['CMP']        = hold_display['CMP'].apply(lambda x: f"₹{x:.2f}")
            hold_display['RSI']        = hold_display['RSI'].apply(lambda x: f"{x:.1f}")
            hold_display['Resistance'] = hold_display['Resistance'].apply(lambda x: f"₹{x:.2f}" if pd.notna(x) else "-")
            hold_display['Support']    = hold_display['Support'].apply(lambda x: f"₹{x:.2f}" if pd.notna(x) else "-")

            print(tabulate(hold_display, headers='keys', tablefmt='grid', showindex=False))

            print("\n💡 Hold Recommendations:")
            for _, stock in hold_stocks.iterrows():
                print(f"  📌 {stock['symbol']}: No clear signal - Monitor price action near support/resistance")

        # ===== SUMMARY =====
        print("\n" + "=" * 100)
        print("📊 PORTFOLIO ACTION SUMMARY")
        print("=" * 100)
        print(f"\n  🟢 BUY Signals  : {len(buy_stocks)} stocks")
        print(f"  🔴 SELL Signals : {len(sell_stocks)} stocks")
        print(f"  🟡 HOLD Signals : {len(hold_stocks)} stocks")

        if not buy_stocks.empty:
            avg_upside = buy_stocks['upside_pct'].mean()
            max_upside = buy_stocks['upside_pct'].max()
            best_stock = buy_stocks.loc[buy_stocks['upside_pct'].idxmax(), 'symbol']

            print(f"\n  🚀 Average Upside Potential: +{avg_upside:.1f}%")
            print(f"  🌟 Best Opportunity: {best_stock} (+{max_upside:.1f}%)")

        print("\n" + "=" * 100)

    def analyze(self):
        if not self.fetch_data():
            return

        self.combine_portfolio()
        self.print_summary()
        self.print_holdings_table()
        self.run_supertrend_analysis()
        self.print_supertrend_report()


# =========================================================
# MAIN ENTRY POINT
# =========================================================
if __name__ == "__main__":
    try:
        analyzer = PortfolioAnalyzer()
        analyzer.analyze()

    except KeyboardInterrupt:
        print("\n❌ Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()