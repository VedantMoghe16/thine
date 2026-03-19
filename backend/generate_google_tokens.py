import os
import json
from dotenv import load_dotenv
from google_auth_oauthlib.flow import InstalledAppFlow

# Load your .env file
load_dotenv()

# We need the readonly scope to parse ambient emails
SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']

def generate_token():
    print("🚀 Booting up Google OAuth...")
    
    # Grab the credentials you already put in your .env file
    client_id = os.getenv("GOOGLE_CLIENT_ID")
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET")
    
    if not client_id or not client_secret:
        print("❌ ERROR: Could not find GOOGLE_CLIENT_ID or GOOGLE_CLIENT_SECRET in your .env file.")
        print("Make sure they are named exactly like that!")
        return

    # Construct the config dynamically from your .env
    client_config = {
        "installed": {
            "client_id": client_id,
            "client_secret": client_secret,
            "project_id": "thine-ambient",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
            "redirect_uris": ["http://localhost"]
        }
    }

    try:
        # This opens your web browser
        flow = InstalledAppFlow.from_client_config(client_config, SCOPES)
        creds = flow.run_local_server(port=8080)

        # Save the magical token file
        with open('token.json', 'w') as token:
            token.write(creds.to_json())
            
        print("\n✅ SUCCESS! 'token.json' has been securely generated in your folder.")
        print("Thine now has permanent, silent access to your inbox.")
        
    except Exception as e:
        print(f"\n❌ Auth failed: {e}")

if __name__ == "__main__":
    generate_token()