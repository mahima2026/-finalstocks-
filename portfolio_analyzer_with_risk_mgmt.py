# portfolio_analyzer.py - UPSTOX PORTFOLIO ANALYZER (RSI + SUPERTREND) with RISK MANAGEMENT ✅

import pandas as pd
import requests
from datetime import datetime, timedelta
import numpy as np

# 🔁 ONLY CHANGE: strategy import
from strategy_rsi_supertrend import strategy_rsi_supertrend


# ==================== RISK MANAGEMENT CONFIGURATION ====================
RISK_CONFIG = {
    # Position Sizing
    'max_position_size_pct': 10.0,      # Max % of portfolio per stock
    'max_sector_exposure_pct': 30.0,     # Max % per sector (requires sector data)
    
    # Stop Loss Rules
    'max_loss_per_stock_pct': -8.0,      # Hard stop loss (e.g., -8%)
    'trailing_stop_pct': 15.0,            # Trailing stop from peak (e.g., 15% from high)
    'deep_loss_threshold_pct': -40.0,     # Deep loss requiring immediate attention
    
    # Portfolio Risk Limits
    'max_portfolio_risk_pct': 2.0,        # Max % of portfolio to risk per trade
    'total_exposure_limit_pct': 95.0,     # Max % of capital deployed
    
    # Risk-Reward
    'min_risk_reward_ratio': 2.0,         # Minimum R:R for new positions
    
    # Diversification
    'min_stocks': 8,                      # Minimum stocks for diversification
    'max_stocks': 25,                     # Maximum stocks to manage effectively
    'max_correlated_positions': 3,        # Max highly correlated stocks
    
    # Volatility Management
    'high_volatility_threshold': 40.0,    # ATR% threshold for high volatility
    'reduce_size_on_high_vol': True,      # Reduce position on high volatility
}


def get_access_token():
    """Read access token from file"""
    with open('access_token.txt', 'r') as f:
        return f.read().strip()


def is_market_open():
    """
    Check if NSE market is currently open
    Trading hours: 9:15 AM - 3:30 PM IST (Mon-Fri)
    """
    now = datetime.now()
    
    # Check if weekend
    if now.weekday() >= 5:  # Saturday = 5, Sunday = 6
        return False
    
    # Check if within trading hours
    market_open = now.replace(hour=9, minute=15, second=0, microsecond=0)
    market_close = now.replace(hour=15, minute=30, second=0, microsecond=0)
    
    return market_open <= now <= market_close


def get_live_prices_batch(instrument_keys):
    """
    Fetch live prices for multiple stocks in one API call
    Returns dict: {instrument_key: live_price}
    """
    if not instrument_keys:
        return {}
    
    try:
        access_token = get_access_token()
        
        # V3 LTP endpoint supports batch requests
        url = "https://api.upstox.com/v3/market-quote/ltp"
        
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {access_token}"
        }

        # Join multiple instrument keys with comma
        params = {
            "instrument_key": ",".join(instrument_keys)
        }
        
        response = requests.get(url, headers=headers, params=params, timeout=10)

        if response.status_code != 200:
            print(f"⚠️  Live price API error: {response.status_code}")
            return {}

        data = response.json()
        
        if "data" not in data:
            return {}
        
        # Extract live prices
        live_prices = {}
        for key in instrument_keys:
            if key in data["data"]:
                try:
                    live_prices[key] = float(data["data"][key]["last_price"])
                except (KeyError, ValueError):
                    pass
        
        return live_prices

    except Exception as e:
        print(f"⚠️  Error fetching live prices: {e}")
        return {}


def get_upstox_holdings(use_live_price=True):
    """Fetch your portfolio from Upstox API"""
    try:
        access_token = get_access_token()
        url = "https://api.upstox.com/v2/portfolio/long-term-holdings"

        headers = {
            'Accept': 'application/json',
            'Authorization': f'Bearer {access_token}'
        }

        response = requests.get(url, headers=headers, timeout=10)

        if response.status_code != 200:
            raise Exception(f"API Error {response.status_code}")

        data = response.json()
        
        # Extract holdings data
        holdings = []
        instrument_keys = []
        
        for item in data['data']:
            instrument_key = item.get('instrument_token', '')
            instrument_keys.append(instrument_key)
            
            holdings.append({
                'symbol': item['tradingsymbol'],
                'quantity': item['quantity'],
                'avg_price': item['average_price'],
                'ltp': item['last_price'],  # This is EOD price from holdings API
                'invested': item['quantity'] * item['average_price'],
                'instrument_key': instrument_key
            })

        df = pd.DataFrame(holdings)
        
        # Fetch live prices if market is open
        if use_live_price and is_market_open():
            print("🔴 Market OPEN - Fetching LIVE prices...")
            live_prices = get_live_prices_batch(instrument_keys)
            
            if live_prices:
                # Update LTP with live prices
                df['ltp_source'] = 'EOD'
                for idx, row in df.iterrows():
                    if row['instrument_key'] in live_prices:
                        df.at[idx, 'ltp'] = live_prices[row['instrument_key']]
                        df.at[idx, 'ltp_source'] = 'LIVE'
                
                live_count = (df['ltp_source'] == 'LIVE').sum()
                print(f"✅ Got LIVE prices for {live_count}/{len(df)} stocks")
            else:
                print("⚠️  Live prices unavailable - using EOD prices")
                df['ltp_source'] = 'EOD'
        else:
            print("⏸️  Market CLOSED - Using EOD prices")
            df['ltp_source'] = 'EOD'
        
        # Calculate P&L with updated LTP
        df['current_value'] = df['quantity'] * df['ltp']
        df['pnl'] = df['current_value'] - df['invested']
        df['pnl_pct'] = (df['pnl'] / df['invested']) * 100

        print(f"✅ Fetched {len(holdings)} holdings from Upstox")
        return df

    except Exception as e:
        print(f"❌ Error fetching holdings: {e}")
        return None


def get_historical_data(token):
    """Fetch historical data for analysis"""
    try:
        access_token = get_access_token()

        to_date = datetime.now().strftime('%Y-%m-%d')
        from_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')

        url = f"https://api.upstox.com/v2/historical-candle/{token}/day/{to_date}/{from_date}"

        headers = {
            'Accept': 'application/json',
            'Authorization': f'Bearer {access_token}'
        }

        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code != 200:
            return None

        candles = response.json()['data']['candles']

        df = pd.DataFrame(
            candles,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'oi']
        )

        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        df = df[['open', 'high', 'low', 'close', 'volume']].astype(float)

        return df.sort_index()

    except Exception:
        return None


# ==================== RISK MANAGEMENT FUNCTIONS ====================

def calculate_atr(df, period=14):
    """Calculate Average True Range (ATR) for volatility measurement"""
    high = df['high']
    low = df['low']
    close = df['close']
    
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    
    return atr


def calculate_position_risk_metrics(row, df_hist, total_portfolio_value):
    """
    Calculate comprehensive risk metrics for a position
    Returns dict with risk indicators
    """
    metrics = {}
    
    # Position size as % of portfolio
    metrics['position_size_pct'] = (row['current_value'] / total_portfolio_value) * 100
    
    # Stop loss levels
    metrics['hard_stop_price'] = row['avg_price'] * (1 + RISK_CONFIG['max_loss_per_stock_pct'] / 100)
    metrics['hard_stop_distance_pct'] = ((row['ltp'] - metrics['hard_stop_price']) / row['ltp']) * 100
    
    # Trailing stop from 52-week high
    if df_hist is not None and len(df_hist) > 0:
        high_52w = df_hist['high'].tail(252).max()
        metrics['high_52w'] = high_52w
        metrics['trailing_stop_price'] = high_52w * (1 - RISK_CONFIG['trailing_stop_pct'] / 100)
        metrics['distance_from_52w_high_pct'] = ((row['ltp'] - high_52w) / high_52w) * 100
        
        # ATR and volatility
        atr = calculate_atr(df_hist)
        if not atr.empty:
            current_atr = atr.iloc[-1]
            metrics['atr'] = current_atr
            metrics['atr_pct'] = (current_atr / row['ltp']) * 100
            metrics['volatility_level'] = 'HIGH' if metrics['atr_pct'] > RISK_CONFIG['high_volatility_threshold'] else 'NORMAL'
        else:
            metrics['atr'] = 0
            metrics['atr_pct'] = 0
            metrics['volatility_level'] = 'UNKNOWN'
    else:
        metrics['high_52w'] = row['ltp']
        metrics['trailing_stop_price'] = row['ltp']
        metrics['distance_from_52w_high_pct'] = 0
        metrics['atr'] = 0
        metrics['atr_pct'] = 0
        metrics['volatility_level'] = 'UNKNOWN'
    
    # Risk amount in rupees
    metrics['risk_amount_hard_stop'] = max(0, row['current_value'] - (row['quantity'] * metrics['hard_stop_price']))
    metrics['risk_amount_trailing_stop'] = max(0, row['current_value'] - (row['quantity'] * metrics['trailing_stop_price']))
    
    # Risk flags
    metrics['exceeds_max_position_size'] = metrics['position_size_pct'] > RISK_CONFIG['max_position_size_pct']
    metrics['below_hard_stop'] = row['ltp'] < metrics['hard_stop_price']
    metrics['below_trailing_stop'] = row['ltp'] < metrics['trailing_stop_price']
    metrics['deep_loss'] = row['pnl_pct'] < RISK_CONFIG['deep_loss_threshold_pct']
    
    return metrics


def evaluate_portfolio_risk(df_analysis, total_portfolio_value):
    """
    Evaluate overall portfolio risk metrics
    Returns dict with portfolio-level risk indicators
    """
    portfolio_risk = {}
    
    # Concentration risk
    portfolio_risk['largest_position_pct'] = df_analysis['position_size_pct'].max()
    portfolio_risk['top_3_concentration_pct'] = df_analysis.nlargest(3, 'position_size_pct')['position_size_pct'].sum()
    
    # Diversification
    portfolio_risk['num_positions'] = len(df_analysis)
    portfolio_risk['under_diversified'] = portfolio_risk['num_positions'] < RISK_CONFIG['min_stocks']
    portfolio_risk['over_diversified'] = portfolio_risk['num_positions'] > RISK_CONFIG['max_stocks']
    
    # Total risk exposure
    total_at_risk_hard_stop = df_analysis['risk_amount_hard_stop'].sum()
    total_at_risk_trailing = df_analysis['risk_amount_trailing_stop'].sum()
    
    portfolio_risk['total_risk_hard_stop_pct'] = (total_at_risk_hard_stop / total_portfolio_value) * 100
    portfolio_risk['total_risk_trailing_stop_pct'] = (total_at_risk_trailing / total_portfolio_value) * 100
    
    # Positions violating risk rules
    portfolio_risk['oversized_positions'] = df_analysis['exceeds_max_position_size'].sum()
    portfolio_risk['below_hard_stop_count'] = df_analysis['below_hard_stop'].sum()
    portfolio_risk['below_trailing_stop_count'] = df_analysis['below_trailing_stop'].sum()
    portfolio_risk['deep_loss_count'] = df_analysis['deep_loss'].sum()
    portfolio_risk['high_volatility_count'] = (df_analysis['volatility_level'] == 'HIGH').sum()
    
    # Portfolio volatility (simplified - weighted average of individual volatilities)
    portfolio_risk['avg_position_volatility'] = df_analysis['atr_pct'].mean()
    
    return portfolio_risk


def generate_risk_based_action(row, risk_metrics):
    """
    Generate action recommendation based on risk management rules
    Priority: Risk management > Technical signals
    """
    risk_flags = []
    action = None
    reason = None
    priority = 'NORMAL'
    
    # CRITICAL RISK - Immediate action required
    if risk_metrics['below_hard_stop']:
        action = 'EXIT_NOW'
        reason = f"Below hard stop ₹{risk_metrics['hard_stop_price']:.2f}"
        priority = 'CRITICAL'
        risk_flags.append('HARD_STOP_BREACH')
    
    elif risk_metrics['deep_loss']:
        action = 'EXIT_ON_BOUNCE'
        reason = f"Deep loss {row['pnl_pct']:.1f}% - exit on next bounce"
        priority = 'CRITICAL'
        risk_flags.append('DEEP_LOSS')
    
    elif risk_metrics['below_trailing_stop']:
        action = 'EXIT'
        reason = f"Below trailing stop ₹{risk_metrics['trailing_stop_price']:.2f} (from high ₹{risk_metrics['high_52w']:.2f})"
        priority = 'HIGH'
        risk_flags.append('TRAILING_STOP_BREACH')
    
    # HIGH RISK - Reduce exposure
    elif risk_metrics['exceeds_max_position_size'] and row['sell_score'] > row['buy_score']:
        action = 'REDUCE'
        reason = f"Oversized position {risk_metrics['position_size_pct']:.1f}% + bearish signal"
        priority = 'HIGH'
        risk_flags.append('OVERSIZED')
    
    elif risk_metrics['volatility_level'] == 'HIGH' and RISK_CONFIG['reduce_size_on_high_vol']:
        if row['sell_score'] >= 3.0:
            action = 'REDUCE'
            reason = f"High volatility (ATR {risk_metrics['atr_pct']:.1f}%) + sell pressure"
            priority = 'MEDIUM'
            risk_flags.append('HIGH_VOLATILITY')
    
    # Return risk assessment
    return action, reason, priority, risk_flags


def analyze_portfolio():
    print("\n🔍 PORTFOLIO ANALYZER – RSI + SUPERTREND + RISK MANAGEMENT")
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')}")
    print("=" * 80)

    # Fetch holdings with live prices
    df_holdings = get_upstox_holdings(use_live_price=True)
    
    if df_holdings is None or df_holdings.empty:
        print("❌ No holdings found")
        return None

    # ================= PORTFOLIO SUMMARY =================
    total_invested = df_holdings['invested'].sum()
    total_current = df_holdings['current_value'].sum()
    total_pnl = df_holdings['pnl'].sum()
    total_pnl_pct = (total_pnl / total_invested) * 100
    
    live_count = (df_holdings['ltp_source'] == 'LIVE').sum()
    price_type = f"({live_count} LIVE, {len(df_holdings)-live_count} EOD)" if live_count > 0 else "(All EOD)"

    print("\n📊 PORTFOLIO SUMMARY")
    print("=" * 80)
    print(f"Total Invested:    ₹{total_invested:,.2f}")
    print(f"Current Value:     ₹{total_current:,.2f} {price_type}")
    print(f"Total P&L:         ₹{total_pnl:,.2f} ({total_pnl_pct:+.2f}%)")
    print(f"Stocks Count:      {len(df_holdings)}")

    # ================= STOCK ANALYSIS =================
    print("\n🔬 ANALYZING EACH STOCK (RSI + SUPERTREND + RISK METRICS)")
    print("=" * 80)

    analysis_results = []

    for idx, row in df_holdings.iterrows():
        symbol = row['symbol']
        token = row['instrument_key']
        price_src = "🔴" if row['ltp_source'] == 'LIVE' else "⚪"

        print(f"[{idx+1}/{len(df_holdings)}] {symbol:12s} {price_src}", end=" ")

        df_hist = get_historical_data(token)
        
        # ✅ FIX: Initialize default risk metrics for NO_DATA case
        default_risk_metrics = {
            'position_size_pct': (row['current_value'] / total_current) * 100,
            'hard_stop_price': 0,
            'trailing_stop_price': 0,
            'volatility_level': 'UNKNOWN',
            'atr_pct': 0,
            'risk_amount_hard_stop': 0,
            'risk_amount_trailing_stop': 0,
            'exceeds_max_position_size': False,
            'below_hard_stop': False,
            'below_trailing_stop': False,
            'deep_loss': row['pnl_pct'] < RISK_CONFIG['deep_loss_threshold_pct'],
            'high_52w': row['ltp']
        }
        
        if df_hist is None or len(df_hist) < 50:
            print("❌ NO DATA")
            analysis_results.append({
                'symbol': symbol,
                'quantity': row['quantity'],
                'avg_price': row['avg_price'],
                'ltp': row['ltp'],
                'ltp_source': row['ltp_source'],
                'invested': row['invested'],
                'current_value': row['current_value'],
                'pnl': row['pnl'],
                'pnl_pct': row['pnl_pct'],
                'signal': 'NO_DATA',
                'buy_score': 0,
                'sell_score': 0,
                'action': 'HOLD',
                'reason': 'Insufficient data',
                'priority': 'LOW',
                'risk_flags': [],
                **default_risk_metrics  # ✅ Add all risk metrics
            })
            continue

        # Technical analysis
        signal, df_ind, buy_score, sell_score, details = strategy_rsi_supertrend(
            df_hist,
            in_position=True,
            buy_threshold=4.0,
            sell_threshold=4.0
        )

        # Risk analysis
        risk_metrics = calculate_position_risk_metrics(row, df_hist, total_current)
        
        # Generate risk-based action
        risk_action, risk_reason, priority, risk_flags = generate_risk_based_action(
            {**row, 'buy_score': buy_score, 'sell_score': sell_score},
            risk_metrics
        )
        
        # Final action logic: Risk management overrides technical signals
        if risk_action:
            action = risk_action
            reason = risk_reason
            emoji = "🔴" if priority == 'CRITICAL' else ("🟠" if priority == 'HIGH' else "🟡")
        elif signal == "SELL" or sell_score >= 4.0:
            action = "EXIT"
            reason = f"Sell signal ({', '.join(details.get('sell_signals', [])[:2])})"
            priority = 'MEDIUM'
            emoji = "🔴"
        elif sell_score > buy_score and sell_score >= 3.0:
            action = "REDUCE"
            reason = f"Bearish bias (Sell:{sell_score:.1f} > Buy:{buy_score:.1f})"
            priority = 'MEDIUM'
            emoji = "🟡"
        elif buy_score >= 4.0:
            action = "HOLD"
            reason = f"Buy signal - Hold/Add (Buy:{buy_score:.1f})"
            priority = 'LOW'
            emoji = "🟢"
        else:
            action = "HOLD"
            reason = f"Neutral (Buy:{buy_score:.1f} Sell:{sell_score:.1f})"
            priority = 'LOW'
            emoji = "⚪"

        print(f"{emoji} {action:15s} {reason}")
        if risk_flags:
            print(f"      ⚠️  Risk: {', '.join(risk_flags)}")

        # ✅ FIX: Add ALL risk metrics to analysis_results
        analysis_results.append({
            'symbol': symbol,
            'quantity': row['quantity'],
            'avg_price': row['avg_price'],
            'ltp': row['ltp'],
            'ltp_source': row['ltp_source'],
            'invested': row['invested'],
            'current_value': row['current_value'],
            'pnl': row['pnl'],
            'pnl_pct': row['pnl_pct'],
            'signal': signal,
            'buy_score': buy_score,
            'sell_score': sell_score,
            'action': action,
            'reason': reason,
            'priority': priority,
            'risk_flags': risk_flags,
            'position_size_pct': risk_metrics['position_size_pct'],
            'hard_stop_price': risk_metrics['hard_stop_price'],
            'trailing_stop_price': risk_metrics['trailing_stop_price'],
            'volatility_level': risk_metrics['volatility_level'],
            'atr_pct': risk_metrics['atr_pct'],
            'risk_amount_hard_stop': risk_metrics['risk_amount_hard_stop'],
            'risk_amount_trailing_stop': risk_metrics['risk_amount_trailing_stop'],
            'exceeds_max_position_size': risk_metrics['exceeds_max_position_size'],
            'below_hard_stop': risk_metrics['below_hard_stop'],
            'below_trailing_stop': risk_metrics['below_trailing_stop'],
            'deep_loss': risk_metrics['deep_loss'],
            'high_52w': risk_metrics['high_52w']
        })

    df_analysis = pd.DataFrame(analysis_results)

    # ================= PORTFOLIO RISK ASSESSMENT =================
    portfolio_risk = evaluate_portfolio_risk(df_analysis, total_current)
    
    print("\n⚠️  PORTFOLIO RISK ASSESSMENT")
    print("=" * 80)
    print(f"Position Count:           {portfolio_risk['num_positions']} ", end="")
    if portfolio_risk['under_diversified']:
        print(f"⚠️  UNDER-DIVERSIFIED (min: {RISK_CONFIG['min_stocks']})")
    elif portfolio_risk['over_diversified']:
        print(f"⚠️  OVER-DIVERSIFIED (max: {RISK_CONFIG['max_stocks']})")
    else:
        print("✅ ADEQUATE")
    
    print(f"Largest Position:         {portfolio_risk['largest_position_pct']:.1f}% ", end="")
    if portfolio_risk['largest_position_pct'] > RISK_CONFIG['max_position_size_pct']:
        print(f"⚠️  EXCEEDS {RISK_CONFIG['max_position_size_pct']}% LIMIT")
    else:
        print("✅")
    
    print(f"Top 3 Concentration:      {portfolio_risk['top_3_concentration_pct']:.1f}%")
    print(f"Avg Position Volatility:  {portfolio_risk['avg_position_volatility']:.1f}%")
    print(f"\nTotal Risk @ Hard Stop:   ₹{df_analysis['risk_amount_hard_stop'].sum():,.2f} ({portfolio_risk['total_risk_hard_stop_pct']:.2f}%)")
    print(f"Total Risk @ Trail Stop:  ₹{df_analysis['risk_amount_trailing_stop'].sum():,.2f} ({portfolio_risk['total_risk_trailing_stop_pct']:.2f}%)")
    
    print(f"\n🚨 Risk Violations:")
    print(f"   Below Hard Stop:       {portfolio_risk['below_hard_stop_count']}")
    print(f"   Below Trailing Stop:   {portfolio_risk['below_trailing_stop_count']}")
    print(f"   Deep Losses (<{RISK_CONFIG['deep_loss_threshold_pct']}%):    {portfolio_risk['deep_loss_count']}")
    print(f"   Oversized Positions:   {portfolio_risk['oversized_positions']}")
    print(f"   High Volatility:       {portfolio_risk['high_volatility_count']}")

    # ================= ACTION PLAN =================
    print("\n📋 ACTION PLAN (Priority Order)")
    print("=" * 80)

    # Sort by priority
    priority_order = {'CRITICAL': 0, 'HIGH': 1, 'MEDIUM': 2, 'LOW': 3}
    df_analysis['priority_rank'] = df_analysis['priority'].map(priority_order)
    df_sorted = df_analysis.sort_values('priority_rank')

    critical_stocks = df_sorted[df_sorted['priority'] == 'CRITICAL']
    high_stocks = df_sorted[df_sorted['priority'] == 'HIGH']
    medium_stocks = df_sorted[(df_sorted['priority'] == 'MEDIUM') & (df_sorted['action'].str.contains("EXIT|REDUCE"))]
    hold_stocks = df_sorted[df_sorted['action'] == 'HOLD']

    if not critical_stocks.empty:
        print("\n🚨 CRITICAL - IMMEDIATE ACTION REQUIRED:")
        for _, stock in critical_stocks.iterrows():
            print(f"   {stock['symbol']:12s} | {stock['action']:15s} | {stock['reason']}")
            if stock['hard_stop_price'] > 0:
                print(f"      └─ Hard Stop: ₹{stock['hard_stop_price']:.2f} | Current: ₹{stock['ltp']:.2f} | Loss: {stock['pnl_pct']:.1f}%")

    if not high_stocks.empty:
        print("\n🟠 HIGH PRIORITY - ACT SOON:")
        for _, stock in high_stocks.iterrows():
            print(f"   {stock['symbol']:12s} | {stock['action']:15s} | {stock['reason']}")
            if stock['trailing_stop_price'] > 0:
                print(f"      └─ Trail Stop: ₹{stock['trailing_stop_price']:.2f} | Current: ₹{stock['ltp']:.2f}")

    if not medium_stocks.empty:
        print("\n🟡 MEDIUM PRIORITY - MONITOR CLOSELY:")
        print(medium_stocks[['symbol', 'action', 'pnl_pct', 'position_size_pct', 'reason']].to_string(index=False))

    if not hold_stocks.empty:
        print("\n🟢 HOLD - PERFORMING WELL:")
        top_performers = hold_stocks.nlargest(min(5, len(hold_stocks)), 'buy_score')
        print(top_performers[['symbol', 'ltp_source', 'pnl_pct', 'buy_score', 'position_size_pct']].to_string(index=False))

    # ================= RISK MANAGEMENT TIPS =================
    print("\n💡 RISK MANAGEMENT RECOMMENDATIONS")
    print("=" * 80)
    
    if portfolio_risk['oversized_positions'] > 0:
        print(f"• Rebalance {portfolio_risk['oversized_positions']} oversized positions to <{RISK_CONFIG['max_position_size_pct']}% each")
    
    if portfolio_risk['under_diversified']:
        print(f"• Add {RISK_CONFIG['min_stocks'] - portfolio_risk['num_positions']} more positions for better diversification")
    
    if portfolio_risk['deep_loss_count'] > 0:
        print(f"• Review {portfolio_risk['deep_loss_count']} deeply losing positions - consider tax loss harvesting")
    
    if portfolio_risk['total_risk_hard_stop_pct'] > 10:
        print(f"• Total portfolio risk at {portfolio_risk['total_risk_hard_stop_pct']:.1f}% - consider tighter stops")
    
    print(f"• Always maintain stop losses: Hard stop at {RISK_CONFIG['max_loss_per_stock_pct']}%, Trailing stop at {RISK_CONFIG['trailing_stop_pct']}%")
    print(f"• Review positions daily when market is open, weekly otherwise")

    return df_analysis


if __name__ == "__main__":
    analyze_portfolio()
