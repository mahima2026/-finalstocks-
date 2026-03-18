"""
Comprehensive Stock Analyzer with Buy/Hold/Sell Recommendation
Combines news sentiment, technical indicators, and fundamental analysis
FIXED VERSION - Better news filtering for specific stocks
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from newsapi import NewsApiClient
import requests
from bs4 import BeautifulSoup
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import time
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

NEWS_API_KEY = '7c5b4c72e8464191809e018929a9092b'  # Your API key
ANALYSIS_DAYS = 30

# ============================================================================
# NEWS COLLECTION - IMPROVED VERSION
# ============================================================================

vader_analyzer = SentimentIntensityAnalyzer()

def get_stock_info(ticker):
    """Get basic stock information"""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return {
            'name': info.get('longName', ticker),
            'sector': info.get('sector', 'N/A'),
            'industry': info.get('industry', 'N/A'),
            'market_cap': info.get('marketCap', 0),
            'currency': info.get('currency', 'INR')
        }
    except:
        return {'name': ticker, 'sector': 'N/A', 'industry': 'N/A', 'market_cap': 0, 'currency': 'INR'}

def filter_relevant_news(articles, company_name, ticker):
    """Strictly filter news to only relevant articles"""
    ticker_base = ticker.replace('.NS', '').replace('.BO', '').lower()
    company_words = company_name.lower().split()
    
    # Key company identifiers
    key_identifiers = [ticker_base]
    if len(company_words) > 0:
        key_identifiers.append(company_words[0])  # First word (e.g., "Reliance")
    if len(company_words) > 1:
        key_identifiers.append(company_words[1])  # Second word
    
    filtered = []
    
    for article in articles:
        title = article.get('title', '').lower()
        desc = article.get('description', '').lower()
        full_text = title + ' ' + desc
        
        # Must contain at least one key identifier
        relevant = False
        for identifier in key_identifiers:
            if len(identifier) > 2 and identifier in full_text:
                relevant = True
                break
        
        # Exclude generic market news that doesn't specifically mention company
        generic_only_terms = ['q3 results today', 'stocks today', 'market today', 'trade on']
        is_generic_only = any(term in title for term in generic_only_terms)
        
        # If generic headline, must have strong company presence
        if is_generic_only:
            if ticker_base in title or (len(company_words) > 0 and company_words[0] in title):
                relevant = True
            else:
                relevant = False
        
        if relevant:
            filtered.append(article)
    
    return filtered

def collect_news(company_name, ticker, days=30):
    """Collect news from multiple sources - IMPROVED VERSION"""
    newsapi = NewsApiClient(api_key=NEWS_API_KEY)
    start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
    end_date = datetime.now().strftime('%Y-%m-%d')
    
    all_articles = []
    
    # Extract company keywords for better filtering
    company_keywords = company_name.lower().replace('limited', '').replace('ltd', '').replace('ltd.', '').strip()
    ticker_base = ticker.replace('.NS', '').replace('.BO', '')
    
    print(f"  Searching for: {company_name} ({ticker_base})")
    
    # Try NewsAPI with better query
    try:
        # Try multiple search queries
        search_queries = [
            f'"{ticker_base}"',  # Exact ticker match
            f'"{company_name}"',  # Exact company name
            ticker_base,
            company_keywords.split()[0] if company_keywords else ticker_base
        ]
        
        for query in search_queries[:3]:  # Try first 3 queries to avoid rate limit
            try:
                articles = newsapi.get_everything(
                    q=query,
                    from_param=start_date,
                    to=end_date,
                    language='en',
                    sort_by='publishedAt',
                    page_size=50
                )
                
                for article in articles['articles']:
                    all_articles.append({
                        'date': article['publishedAt'],
                        'source': article['source']['name'],
                        'title': article['title'],
                        'description': article.get('description', ''),
                        'url': article['url']
                    })
                
                time.sleep(0.5)  # Rate limiting
            except Exception as e:
                print(f"  Query '{query}' failed: {e}")
                continue
                
    except Exception as e:
        print(f"  NewsAPI error: {e}")
    
    # Remove duplicates by title
    seen_titles = set()
    unique_articles = []
    for article in all_articles:
        title_key = article['title'][:60].lower().strip()
        if title_key not in seen_titles and title_key:
            seen_titles.add(title_key)
            unique_articles.append(article)
    
    print(f"  Found {len(unique_articles)} unique articles from NewsAPI")
    
    # Apply relevance filter
    filtered_articles = filter_relevant_news(unique_articles, company_name, ticker)
    print(f"  After filtering: {len(filtered_articles)} relevant articles")
    
    # Try Moneycontrol scraping with better URL if not enough results
    if len(filtered_articles) < 10:
        print(f"  Supplementing with Moneycontrol...")
        try:
            # Try multiple URL formats
            search_terms = [
                company_keywords.replace(' ', '-'),
                ticker_base.lower(),
                company_name.split()[0].lower() if company_name else ticker_base.lower()
            ]
            
            for search_term in search_terms:
                if not search_term:
                    continue
                    
                url = f"https://www.moneycontrol.com/news/tags/{search_term}.html"
                headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
                }
                
                try:
                    response = requests.get(url, headers=headers, timeout=10)
                    if response.status_code == 200:
                        soup = BeautifulSoup(response.content, 'html.parser')
                        
                        news_items = soup.find_all('li', class_='clearfix')[:30]
                        
                        scraped_count = 0
                        for item in news_items:
                            try:
                                title_tag = item.find('h2')
                                date_tag = item.find('span')
                                
                                if title_tag:
                                    title = title_tag.text.strip()
                                    link_tag = title_tag.find('a')
                                    
                                    filtered_articles.append({
                                        'date': date_tag.text.strip() if date_tag else datetime.now().isoformat(),
                                        'source': 'Moneycontrol',
                                        'title': title,
                                        'description': '',
                                        'url': link_tag['href'] if link_tag and link_tag.get('href') else ''
                                    })
                                    scraped_count += 1
                            except:
                                continue
                        
                        if scraped_count > 0:
                            print(f"  Added {scraped_count} articles from Moneycontrol")
                        
                        if len(filtered_articles) >= 10:
                            break
                            
                except Exception as e:
                    continue
                    
        except Exception as e:
            print(f"  Moneycontrol scraping error: {e}")
    
    # Final filtering on scraped content too
    if len(filtered_articles) > len(unique_articles):
        filtered_articles = filter_relevant_news(filtered_articles, company_name, ticker)
    
    print(f"  Total relevant articles: {len(filtered_articles)}")
    return filtered_articles

def analyze_sentiment(text):
    """Analyze sentiment using VADER"""
    if not text or pd.isna(text):
        return 0, 'Neutral'
    
    try:
        scores = vader_analyzer.polarity_scores(str(text))
        compound = scores['compound']
        
        if compound >= 0.05:
            sentiment = 'Positive'
        elif compound <= -0.05:
            sentiment = 'Negative'
        else:
            sentiment = 'Neutral'
        
        return compound, sentiment
    except:
        return 0, 'Neutral'

# ============================================================================
# TECHNICAL ANALYSIS
# ============================================================================

def calculate_technical_indicators(hist):
    """Calculate key technical indicators"""
    df = hist.copy()
    
    # Moving Averages
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['EMA_12'] = df['Close'].ewm(span=12).mean()
    df['EMA_26'] = df['Close'].ewm(span=26).mean()
    
    # MACD
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
    df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
    
    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    df['BB_Middle'] = df['Close'].rolling(window=20).mean()
    bb_std = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
    df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
    
    # Volume Analysis
    df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
    
    return df

def get_technical_signals(df):
    """Generate buy/sell signals from technical indicators"""
    latest = df.iloc[-1]
    signals = []
    score = 0
    
    # Moving Average signals
    if latest['Close'] > latest['SMA_20']:
        signals.append("✓ Price above 20-day SMA (Bullish)")
        score += 1
    else:
        signals.append("✗ Price below 20-day SMA (Bearish)")
        score -= 1
    
    if latest['Close'] > latest['SMA_50']:
        signals.append("✓ Price above 50-day SMA (Bullish)")
        score += 1
    else:
        signals.append("✗ Price below 50-day SMA (Bearish)")
        score -= 1
    
    if latest['SMA_20'] > latest['SMA_50']:
        signals.append("✓ 20-day SMA above 50-day SMA (Golden Cross territory)")
        score += 1
    else:
        signals.append("✗ 20-day SMA below 50-day SMA (Death Cross territory)")
        score -= 1
    
    # RSI signals
    if latest['RSI'] < 30:
        signals.append(f"✓ RSI at {latest['RSI']:.1f} (Oversold - Bullish)")
        score += 2
    elif latest['RSI'] > 70:
        signals.append(f"✗ RSI at {latest['RSI']:.1f} (Overbought - Bearish)")
        score -= 2
    else:
        signals.append(f"○ RSI at {latest['RSI']:.1f} (Neutral)")
    
    # MACD signals
    if latest['MACD'] > latest['MACD_Signal']:
        signals.append("✓ MACD above signal line (Bullish)")
        score += 1
    else:
        signals.append("✗ MACD below signal line (Bearish)")
        score -= 1
    
    # Bollinger Bands
    if latest['Close'] < latest['BB_Lower']:
        signals.append("✓ Price below lower Bollinger Band (Oversold)")
        score += 1
    elif latest['Close'] > latest['BB_Upper']:
        signals.append("✗ Price above upper Bollinger Band (Overbought)")
        score -= 1
    
    # Volume
    if latest['Volume'] > latest['Volume_MA']:
        signals.append("○ Above average volume (Strong momentum)")
    else:
        signals.append("○ Below average volume (Weak momentum)")
    
    return signals, score

# ============================================================================
# FUNDAMENTAL ANALYSIS
# ============================================================================

def get_fundamental_metrics(ticker):
    """Get key fundamental metrics"""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        metrics = {
            'P/E Ratio': info.get('trailingPE', 'N/A'),
            'Forward P/E': info.get('forwardPE', 'N/A'),
            'P/B Ratio': info.get('priceToBook', 'N/A'),
            'EPS': info.get('trailingEps', 'N/A'),
            'ROE': info.get('returnOnEquity', 'N/A'),
            'Profit Margin': info.get('profitMargins', 'N/A'),
            'Debt to Equity': info.get('debtToEquity', 'N/A'),
            'Current Price': info.get('currentPrice', 'N/A'),
            'Target Price': info.get('targetMeanPrice', 'N/A'),
            '52 Week High': info.get('fiftyTwoWeekHigh', 'N/A'),
            '52 Week Low': info.get('fiftyTwoWeekLow', 'N/A'),
            'Dividend Yield': info.get('dividendYield', 'N/A'),
            'Recommendation': info.get('recommendationKey', 'N/A')
        }
        
        return metrics
    except:
        return {}

def evaluate_fundamentals(metrics):
    """Evaluate fundamental strength"""
    signals = []
    score = 0
    
    # P/E Ratio
    pe = metrics.get('P/E Ratio', 'N/A')
    if pe != 'N/A' and pe is not None:
        if pe < 15:
            signals.append(f"✓ P/E Ratio: {pe:.2f} (Undervalued)")
            score += 2
        elif pe < 25:
            signals.append(f"○ P/E Ratio: {pe:.2f} (Fair value)")
            score += 1
        else:
            signals.append(f"✗ P/E Ratio: {pe:.2f} (Overvalued)")
            score -= 1
    
    # ROE
    roe = metrics.get('ROE', 'N/A')
    if roe != 'N/A' and roe is not None:
        roe_pct = roe * 100
        if roe_pct > 15:
            signals.append(f"✓ ROE: {roe_pct:.1f}% (Strong)")
            score += 1
        elif roe_pct > 10:
            signals.append(f"○ ROE: {roe_pct:.1f}% (Average)")
        else:
            signals.append(f"✗ ROE: {roe_pct:.1f}% (Weak)")
            score -= 1
    
    # Profit Margin
    margin = metrics.get('Profit Margin', 'N/A')
    if margin != 'N/A' and margin is not None:
        margin_pct = margin * 100
        if margin_pct > 10:
            signals.append(f"✓ Profit Margin: {margin_pct:.1f}% (Healthy)")
            score += 1
        elif margin_pct > 5:
            signals.append(f"○ Profit Margin: {margin_pct:.1f}% (Average)")
        else:
            signals.append(f"✗ Profit Margin: {margin_pct:.1f}% (Low)")
            score -= 1
    
    # Debt to Equity
    dte = metrics.get('Debt to Equity', 'N/A')
    if dte != 'N/A' and dte is not None:
        if dte < 50:
            signals.append(f"✓ Debt/Equity: {dte:.1f}% (Low debt)")
            score += 1
        elif dte < 100:
            signals.append(f"○ Debt/Equity: {dte:.1f}% (Moderate)")
        else:
            signals.append(f"✗ Debt/Equity: {dte:.1f}% (High debt)")
            score -= 1
    
    # Price vs Target
    current = metrics.get('Current Price', 'N/A')
    target = metrics.get('Target Price', 'N/A')
    if current != 'N/A' and target != 'N/A' and current is not None and target is not None:
        upside = ((target - current) / current) * 100
        if upside > 15:
            signals.append(f"✓ Upside potential: {upside:.1f}% (Strong)")
            score += 2
        elif upside > 5:
            signals.append(f"○ Upside potential: {upside:.1f}% (Moderate)")
            score += 1
        else:
            signals.append(f"✗ Upside potential: {upside:.1f}% (Limited)")
            score -= 1
    
    return signals, score

# ============================================================================
# RECOMMENDATION ENGINE
# ============================================================================

def generate_recommendation(sentiment_score, technical_score, fundamental_score, news_count):
    """Generate final buy/hold/sell recommendation"""
    
    # Weighted scoring
    total_score = (sentiment_score * 0.3) + (technical_score * 0.4) + (fundamental_score * 0.3)
    
    # Normalize to -10 to +10 scale
    normalized_score = (total_score / 15) * 10
    
    # Determine recommendation
    if normalized_score >= 3:
        recommendation = "🟢 STRONG BUY"
        confidence = "High"
        rationale = "Multiple positive indicators across sentiment, technical, and fundamental analysis"
    elif normalized_score >= 1:
        recommendation = "🟢 BUY"
        confidence = "Moderate"
        rationale = "Overall positive signals with some caution areas"
    elif normalized_score >= -1:
        recommendation = "🟡 HOLD"
        confidence = "Moderate"
        rationale = "Mixed signals - maintain current position and monitor"
    elif normalized_score >= -3:
        recommendation = "🔴 SELL"
        confidence = "Moderate"
        rationale = "More negative than positive indicators detected"
    else:
        recommendation = "🔴 STRONG SELL"
        confidence = "High"
        rationale = "Multiple negative indicators - consider reducing exposure"
    
    # Adjust for news volume
    if news_count < 5:
        confidence = "Low (Limited news data)"
    
    return {
        'recommendation': recommendation,
        'confidence': confidence,
        'score': normalized_score,
        'rationale': rationale
    }

# ============================================================================
# MAIN ANALYSIS FUNCTION
# ============================================================================

def analyze_stock(ticker):
    """Complete stock analysis with recommendation"""
    
    print("\n" + "=" * 80)
    print(" " * 25 + "COMPREHENSIVE STOCK ANALYSIS")
    print("=" * 80)
    print(f"Ticker: {ticker}")
    print(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    # Get stock info
    print("\n📊 Fetching stock information...")
    stock_info = get_stock_info(ticker)
    stock = yf.Ticker(ticker)
    
    print(f"\nCompany: {stock_info['name']}")
    print(f"Sector: {stock_info['sector']}")
    print(f"Industry: {stock_info['industry']}")
    if stock_info['market_cap'] > 0:
        market_cap_cr = stock_info['market_cap'] / 10000000
        print(f"Market Cap: ₹{market_cap_cr:,.0f} Cr")
    
    # ========================================================================
    # 1. NEWS SENTIMENT ANALYSIS
    # ========================================================================
    print("\n" + "─" * 80)
    print("📰 NEWS SENTIMENT ANALYSIS")
    print("─" * 80)
    
    print(f"Collecting news for last {ANALYSIS_DAYS} days...")
    news = collect_news(stock_info['name'], ticker, ANALYSIS_DAYS)
    
    if len(news) == 0:
        print("⚠️  No news articles found for this stock")
        print("    Using neutral sentiment for analysis")
        sentiment_score = 0
        news_count = 0
    else:
        news_df = pd.DataFrame(news)
        news_df['full_text'] = news_df['title'] + ' ' + news_df['description']
        news_df[['sentiment_score', 'sentiment']] = news_df['full_text'].apply(
            lambda x: pd.Series(analyze_sentiment(x))
        )
        
        news_count = len(news_df)
        avg_sentiment = news_df['sentiment_score'].mean()
        sentiment_counts = news_df['sentiment'].value_counts()
        
        print(f"\n✓ Total Articles: {news_count}")
        print(f"\nSentiment Distribution:")
        for sent in ['Positive', 'Neutral', 'Negative']:
            count = sentiment_counts.get(sent, 0)
            pct = (count / news_count) * 100 if news_count > 0 else 0
            bar = '█' * int(pct / 3)
            print(f"  {sent:8s}: {count:3d} ({pct:5.1f}%) {bar}")
        
        print(f"\nAverage Sentiment Score: {avg_sentiment:+.3f}")
        if avg_sentiment > 0.1:
            sentiment_label = "Positive"
            sentiment_score = 2
        elif avg_sentiment > 0.05:
            sentiment_label = "Slightly Positive"
            sentiment_score = 1
        elif avg_sentiment < -0.1:
            sentiment_label = "Negative"
            sentiment_score = -2
        elif avg_sentiment < -0.05:
            sentiment_label = "Slightly Negative"
            sentiment_score = -1
        else:
            sentiment_label = "Neutral"
            sentiment_score = 0
        
        print(f"Overall Sentiment: {sentiment_label}")
        
        # Show recent headlines
        print(f"\n📌 Recent Headlines (Top 5):")
        for idx, row in news_df.head(5).iterrows():
            emoji = "🟢" if row['sentiment'] == 'Positive' else "🔴" if row['sentiment'] == 'Negative' else "🟡"
            title = row['title'][:75] + "..." if len(row['title']) > 75 else row['title']
            print(f"  {emoji} {title}")
    
    # ========================================================================
    # 2. TECHNICAL ANALYSIS
    # ========================================================================
    print("\n" + "─" * 80)
    print("📈 TECHNICAL ANALYSIS")
    print("─" * 80)
    
    print("Fetching price data...")
    hist = stock.history(period="3mo")
    
    if len(hist) == 0:
        print("⚠️  No price data available")
        technical_score = 0
        technical_signals = []
    else:
        hist = calculate_technical_indicators(hist)
        technical_signals, technical_score = get_technical_signals(hist)
        
        latest = hist.iloc[-1]
        prev = hist.iloc[-2]
        price_change = ((latest['Close'] - prev['Close']) / prev['Close']) * 100
        
        print(f"\nCurrent Price: ₹{latest['Close']:.2f}")
        print(f"Price Change (1D): {price_change:+.2f}%")
        print(f"Volume: {latest['Volume']:,.0f}")
        
        print(f"\nTechnical Indicators:")
        for signal in technical_signals:
            print(f"  {signal}")
        
        print(f"\nTechnical Score: {technical_score}/7")
    
    # ========================================================================
    # 3. FUNDAMENTAL ANALYSIS
    # ========================================================================
    print("\n" + "─" * 80)
    print("💼 FUNDAMENTAL ANALYSIS")
    print("─" * 80)
    
    print("Fetching fundamental data...")
    fundamentals = get_fundamental_metrics(ticker)
    
    if not fundamentals:
        print("⚠️  Limited fundamental data available")
        fundamental_score = 0
        fundamental_signals = []
    else:
        # Display key metrics
        print(f"\nKey Metrics:")
        for key, value in fundamentals.items():
            if value != 'N/A' and value is not None:
                if isinstance(value, float):
                    if 'Yield' in key or 'Margin' in key or 'ROE' in key:
                        print(f"  {key}: {value*100:.2f}%")
                    else:
                        print(f"  {key}: {value:.2f}")
                else:
                    print(f"  {key}: {value}")
        
        fundamental_signals, fundamental_score = evaluate_fundamentals(fundamentals)
        
        print(f"\nFundamental Signals:")
        for signal in fundamental_signals:
            print(f"  {signal}")
        
        print(f"\nFundamental Score: {fundamental_score}/8")
    
    # ========================================================================
    # 4. FINAL RECOMMENDATION
    # ========================================================================
    print("\n" + "=" * 80)
    print(" " * 30 + "FINAL RECOMMENDATION")
    print("=" * 80)
    
    result = generate_recommendation(sentiment_score, technical_score, fundamental_score, news_count)
    
    print(f"\n🎯 Recommendation: {result['recommendation']}")
    print(f"📊 Overall Score: {result['score']:.2f}/10")
    print(f"🔍 Confidence: {result['confidence']}")
    print(f"\n💡 Rationale: {result['rationale']}")
    
    print(f"\n📋 Score Breakdown:")
    print(f"  News Sentiment Score:  {sentiment_score:+2d} (Weight: 30%)")
    print(f"  Technical Score:       {technical_score:+2d} (Weight: 40%)")
    print(f"  Fundamental Score:     {fundamental_score:+2d} (Weight: 30%)")
    
    # Risk factors
    print(f"\n⚠️  Important Notes:")
    if news_count < 10:
        print(f"  • Limited news data ({news_count} articles) - recommendation may be less reliable")
    if sentiment_score < 0 and technical_score > 0:
        print(f"  • Negative news sentiment despite positive technicals - monitor closely")
    if technical_score < -3:
        print(f"  • Weak technical indicators - consider risk management")
    if fundamental_score < 0:
        print(f"  • Fundamental concerns detected - review company financials")
    
    print(f"\n💰 Investment Suggestion:")
    if "BUY" in result['recommendation']:
        print(f"  • Consider building position gradually")
        print(f"  • Set stop-loss below recent support levels")
        print(f"  • Target: Analyst mean target or technical resistance")
    elif "HOLD" in result['recommendation']:
        print(f"  • Maintain current position")
        print(f"  • Monitor for breakout signals")
        print(f"  • Review again in 2-4 weeks")
    else:
        print(f"  • Consider reducing exposure")
        print(f"  • Implement stop-loss strategies")
        print(f"  • Look for alternative opportunities")
    
    print("\n" + "=" * 80)
    print("⚠️  DISCLAIMER: This is for educational purposes only.")
    print("Always consult a financial advisor before making investment decisions.")
    print("=" * 80 + "\n")
    
    return result

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print(" " * 20 + "🚀 INTELLIGENT STOCK ANALYZER 🚀")
    print("=" * 80)
    print("\nAnalyzes stocks using:")
    print("  • News Sentiment Analysis (30% weight)")
    print("  • Technical Indicators (40% weight)")
    print("  • Fundamental Metrics (30% weight)")
    print("\n" + "=" * 80)
    
    # Get user input
    ticker = input("\nEnter NSE stock ticker (e.g., RELIANCE.NS, TCS.NS, MARKSANS.NS): ").strip().upper()
    
    if not ticker:
        print("⚠️  No ticker entered. Exiting.")
        exit()
    
    # Add .NS if not present
    if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
        ticker += '.NS'
    
    # Run analysis
    try:
        result = analyze_stock(ticker)
    except KeyboardInterrupt:
        print("\n\n⚠️  Analysis interrupted by user.")
    except Exception as e:
        print(f"\n⚠️  Error during analysis: {e}")
        print("Please check the ticker symbol and try again.")
        import traceback
        traceback.print_exc()
