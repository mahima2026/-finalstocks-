# login.py
import webbrowser
from urllib.parse import urlparse, parse_qs
import config
import upstox_client
from upstox_client.rest import ApiException

from logger_config import setup_logger

logger = setup_logger()

# Step 1: Open authorization URL
logger.info("Starting Upstox authentication flow")
url = f"https://api.upstox.com/v2/login/authorization/dialog?response_type=code&client_id={config.API_KEY}&redirect_uri={config.redirect_uri}&state={config.state}"

print(f"Opening authorization URL...\n{url}\n")
webbrowser.open(url)

# Step 2: Get redirect URL and extract auth code
output = input("Enter the full redirect URL after login: ").strip()

try:
    parsed_url = urlparse(output)
    params = parse_qs(parsed_url.query)
    auth_code = params['code'][0]
    print(f"\n✓ Authorization code extracted: {auth_code}\n")
    logger.info(f"Authorization code extracted: {auth_code[:10]}...")
except Exception as e:
    print(f"✗ Error parsing URL: {e}")
    logger.error(f"Failed to parse redirect URL: {e}")
    exit(1)

# Step 3: Exchange auth code for access token
logger.info("Initiating token exchange")
api_instance = upstox_client.LoginApi()
api_version = '2.0'

try:
    api_response = api_instance.token(
        api_version,
        code=auth_code,
        client_id=config.API_KEY,
        client_secret=config.secret_key,
        redirect_uri=config.redirect_uri,
        grant_type='authorization_code'
    )
    
    access_token = api_response.access_token
    print(f"\n{'='*60}")
    print(f"✓ Access Token: {access_token}")
    print(f"{'='*60}\n")
    logger.info(f"Access token generated: {access_token[:20]}...")
    
    # Save to file for trading bot to use
    with open('access_token.txt', 'w') as f:
        f.write(access_token)
    
    print("✓ Access token saved to access_token.txt")
    print("✓ Update config.py with this token or load from file in trading bot\n")
    logger.info("Authentication flow completed successfully")
    
except ApiException as e:
    print(f"✗ Exception when calling LoginApi->token: {e}\n")
    logger.error(f"Token exchange failed: {e}")
