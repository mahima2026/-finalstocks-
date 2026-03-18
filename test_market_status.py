import requests
from datetime import datetime

def check_market_status():
    try:
        with open("access_token.txt") as f:
            token = f.read().strip()
        
        # Test 1: Check token validity via profile API
        print(f"⏰ Current time: {datetime.now().strftime('%H:%M:%S')} IST\n")
        
        profile_url = "https://api.upstox.com/v2/user/profile"
        headers = {"Authorization": f"Bearer {token}"}
        
        print("1️⃣ Testing access token...")
        r = requests.get(profile_url, headers=headers, timeout=10)
        
        if r.status_code == 200:
            print(f"   ✅ Token is VALID")
            user = r.json()["data"]
            print(f"   User: {user.get('user_name')}")
        elif r.status_code == 401:
            print(f"   ❌ Token EXPIRED")
            print(f"   Run: python login.py\n")
            return
        else:
            print(f"   ⚠️  Unexpected: {r.status_code}")
        
        # Test 2: Try WebSocket auth
        print(f"\n2️⃣ Testing WebSocket authorization...")
        ws_auth_url = "https://api.upstox.com/v2/feed/market-data-feed/authorize"
        
        r = requests.get(ws_auth_url, headers=headers, timeout=10)
        
        if r.status_code == 200:
            print(f"   ✅ WebSocket is AVAILABLE")
            print(f"   Market is OPEN for trading")
        elif r.status_code == 410:
            print(f"   ❌ WebSocket UNAVAILABLE (410)")
            print(f"\n   Possible reasons:")
            print(f"   • Today is a trading holiday")
            print(f"   • Pre-market session (before 9:15 AM)")
            print(f"   • Upstox API maintenance")
            print(f"   • Check: https://www.nseindia.com/holiday-calendar")
        elif r.status_code == 401:
            print(f"   ❌ Token expired during WebSocket auth")
            print(f"   Run: python login.py")
        else:
            print(f"   ⚠️  Unexpected: {r.status_code}")
            print(f"   Response: {r.text}")
        
        # Test 3: Try market quote API (alternative to WebSocket)
        print(f"\n3️⃣ Testing Market Quote API...")
        quote_url = "https://api.upstox.com/v2/market-quote/quotes?instrument_key=NSE_EQ|INE002A01018"
        
        r = requests.get(quote_url, headers=headers, timeout=10)
        
        if r.status_code == 200:
            data = r.json()["data"]["NSE_EQ:INE002A01018"]
            ltp = data["last_price"]
            print(f"   ✅ Market Quote API working")
            print(f"   RELIANCE LTP: ₹{ltp}")
            print(f"\n💡 Market data IS available via REST API (not WebSocket)")
        else:
            print(f"   ❌ Market Quote failed: {r.status_code}")
    
    except FileNotFoundError:
        print("❌ access_token.txt not found")
        print("   Run: python login.py")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    check_market_status()
