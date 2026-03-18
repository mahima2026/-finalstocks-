import yfinance as yf
import pandas as pd
from tabulate import tabulate

pd.set_option("display.float_format", "{:,.2f}".format)


# =========================================================
# HELPERS
# =========================================================
def pct_change(curr, prev):
    if curr is None or prev in (None, 0):
        return None
    return ((curr - prev) / abs(prev)) * 100


def find_row(df, keywords):
    """Safely find a row in Yahoo statements using keyword match"""
    for idx in df.index:
        for k in keywords:
            if k.lower() in idx.lower():
                return df.loc[idx].iloc[0]
    return None


# =========================================================
# MAIN FUNDAMENTAL ANALYSIS
# =========================================================
def analyze_fundamentals(symbol):
    stock = yf.Ticker(symbol)

    info = stock.info
    financials = stock.financials
    balance = stock.balance_sheet
    cashflow = stock.cashflow

    # =====================================================
    # PRICE DETAILS
    # =====================================================
    current_price = info.get("currentPrice") or info.get("previousClose")
    prev_close = info.get("previousClose")
    change = (current_price - prev_close) if current_price and prev_close else None
    change_pct = pct_change(current_price, prev_close) if prev_close else None

    print("\n" + "=" * 80)
    print(f"📊 FUNDAMENTAL + PRICE ANALYSIS : {symbol.upper()}")
    print("=" * 80)

    print("\n📈 PRICE INFORMATION")
    print("=" * 80)
    print(f"Current Price     : ₹{current_price:,.2f}")
    print(f"Previous Close    : ₹{prev_close:,.2f}")
    if change is not None:
        print(f"Day Change        : {change:+.2f} ({change_pct:+.2f}%)")
    print(f"52W High          : ₹{info.get('fiftyTwoWeekHigh')}")
    print(f"52W Low           : ₹{info.get('fiftyTwoWeekLow')}")
    print(f"Average Volume    : {info.get('averageVolume', 0):,}")

    # =====================================================
    # BUSINESS OVERVIEW
    # =====================================================
    print("\n📌 BUSINESS OVERVIEW")
    print("=" * 80)
    print(f"Company     : {info.get('longName', 'N/A')}")
    print(f"Sector      : {info.get('sector', 'N/A')}")
    print(f"Industry    : {info.get('industry', 'N/A')}")
    print(f"Market Cap  : ₹{info.get('marketCap', 0):,}")
    print(f"Country     : {info.get('country', 'N/A')}")

    summary = info.get("longBusinessSummary", "N/A")
    print(f"\nSummary:\n{summary[:500]}...")

    # =====================================================
    # REVENUE & EARNINGS GROWTH
    # =====================================================
    print("\n📈 REVENUE & EARNINGS GROWTH")
    print("=" * 80)

    if not financials.empty:
        revenue = financials.loc['Total Revenue']
        net_income = financials.loc['Net Income']

        growth = {
            "Revenue Growth %": pct_change(revenue.iloc[0], revenue.iloc[1]),
            "Net Income Growth %": pct_change(net_income.iloc[0], net_income.iloc[1])
        }

        print(tabulate(growth.items(), headers=["Metric", "Value"], tablefmt="pretty"))
    else:
        print("❌ Financial data unavailable")

    # =====================================================
    # PROFITABILITY RATIOS
    # =====================================================
    print("\n📊 PROFITABILITY RATIOS")
    print("=" * 80)

    profitability = {
        "Operating Margin %": info.get("operatingMargins", 0) * 100 if info.get("operatingMargins") else None,
        "Net Margin %": info.get("profitMargins", 0) * 100 if info.get("profitMargins") else None,
        "ROE %": info.get("returnOnEquity", None) * 100 if info.get("returnOnEquity") else None,
        "ROA %": info.get("returnOnAssets", None) * 100 if info.get("returnOnAssets") else None
    }

    print(tabulate(profitability.items(), headers=["Metric", "Value"], tablefmt="pretty"))

    # =====================================================
    # VALUATION RATIOS
    # =====================================================
    print("\n💰 VALUATION RATIOS")
    print("=" * 80)

    valuation = {
        "P/E Ratio": info.get("trailingPE"),
        "Forward P/E": info.get("forwardPE"),
        "P/B Ratio": info.get("priceToBook"),
        "PEG Ratio": info.get("pegRatio"),
        "EV / EBITDA": info.get("enterpriseToEbitda")
    }

    print(tabulate(valuation.items(), headers=["Metric", "Value"], tablefmt="pretty"))

    # =====================================================
    # DIVIDEND METRICS
    # =====================================================
    print("\n💵 DIVIDEND METRICS")
    print("=" * 80)

    dividend_rate = info.get("dividendRate", 0)
    dividend_yield = (dividend_rate / current_price * 100) if current_price else None

    dividends = {
        "Dividend Yield %": dividend_yield,
        "Payout Ratio %": info.get("payoutRatio", 0) * 100 if info.get("payoutRatio") else None,
        "Dividend / Share": dividend_rate
    }

    print(tabulate(dividends.items(), headers=["Metric", "Value"], tablefmt="pretty"))

    # =====================================================
    # BALANCE SHEET STRENGTH (BANK SAFE)
    # =====================================================
    print("\n🏦 BALANCE SHEET STRENGTH")
    print("=" * 80)

    if not balance.empty:
        total_assets = find_row(balance, ["Total Assets"])
        is_bank = "bank" in info.get("industry", "").lower()

        if is_bank:
            total_liabilities = find_row(balance, ["Liabilities"])
            equity = find_row(balance, ["Equity"])
            bs = {
                "Bank Type": "YES",
                "Equity / Assets %": (equity / total_assets * 100) if equity and total_assets else None
            }
        else:
            total_liabilities = find_row(balance, ["Total Liab", "Total Liabilities"])
            equity = find_row(balance, ["Stockholder Equity", "Equity"])
            bs = {
                "Debt / Equity": total_liabilities / equity if equity else None,
                "Equity Ratio %": (equity / total_assets * 100) if equity and total_assets else None
            }

        print(tabulate(bs.items(), headers=["Metric", "Value"], tablefmt="pretty"))
    else:
        print("❌ Balance sheet data unavailable")

    # =====================================================
    # CASH FLOW HEALTH (FIXED)
    # =====================================================
    print("\n💸 CASH FLOW HEALTH")
    print("=" * 80)

    if not cashflow.empty and not financials.empty:
        ocf = find_row(cashflow, [
            "Operating Cash Flow",
            "Cash Flow From Operating",
            "Total Cash From Operating"
        ])
        fcf = find_row(cashflow, ["Free Cash Flow"])
        ni = net_income.iloc[0]

        cf = {
            "Operating Cash Flow": ocf,
            "Free Cash Flow": fcf,
            "OCF > Net Income": "YES" if ocf and ocf > ni else "NO"
        }

        print(tabulate(cf.items(), headers=["Metric", "Value"], tablefmt="pretty"))
    else:
        print("❌ Cash flow data unavailable")

    # =====================================================
    # ANALYST RATINGS
    # =====================================================
    print("\n🧠 ANALYST RATINGS / OUTLOOK")
    print("=" * 80)
    print(f"Recommendation : {info.get('recommendationKey', 'N/A')}")
    print(f"Target Mean    : {info.get('targetMeanPrice', 'N/A')}")
    print(f"Target High    : {info.get('targetHighPrice', 'N/A')}")
    print(f"Target Low     : {info.get('targetLowPrice', 'N/A')}")

    print("\n" + "=" * 80)
    print("✅ FUNDAMENTAL + PRICE ANALYSIS COMPLETE")


# =========================================================
# CLI
# =========================================================
if __name__ == "__main__":
    symbol = input("Enter stock symbol (e.g. SBIN.NS, RELIANCE.NS): ").strip()
    analyze_fundamentals(symbol)
