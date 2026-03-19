"""
Google OAuth2 flow for Thine.
Handles Calendar + Gmail authorization, token storage, and refresh.
"""
import fastapi
import os
import json
from pathlib import Path
from fastapi import APIRouter, Request, HTTPException, Depends
from fastapi.responses import RedirectResponse
from google_auth_oauthlib.flow import Flow
from google.oauth2.credentials import Credentials
from dotenv import load_dotenv

# 🚨 THE MAGIC ALIAS: We rename Google's Request so it never touches FastAPI
from google.auth.transport.requests import Request as GoogleAuthRequest

load_dotenv()

router = APIRouter(prefix="/api/auth/google", tags=["Google Auth"])

# ── Config ──
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:8000/api/auth/google/callback")

SCOPES = [
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/gmail.readonly",
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/userinfo.profile",
]

TOKEN_FILE = Path(__file__).parent / ".google_tokens.json"

# ── Client config (built from env vars, no JSON file needed) ──
def _client_config():
    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        raise HTTPException(
            status_code=500,
            detail="GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET must be set in backend/.env"
        )
    return {
        "web": {
            "client_id": GOOGLE_CLIENT_ID,
            "client_secret": GOOGLE_CLIENT_SECRET,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [REDIRECT_URI],
        }
    }


def _build_flow() -> Flow:
    flow = Flow.from_client_config(
        _client_config(),
        scopes=SCOPES,
        redirect_uri=REDIRECT_URI,
    )
    return flow


# ══════════════════════════════════
#  TOKEN STORAGE
# ══════════════════════════════════
def save_tokens(creds: Credentials):
    """Persist tokens to local JSON file."""
    data = {
        "token": creds.token,
        "refresh_token": creds.refresh_token,
        "token_uri": creds.token_uri,
        "client_id": creds.client_id,
        "client_secret": creds.client_secret,
        "scopes": list(creds.scopes) if creds.scopes else SCOPES,
    }
    TOKEN_FILE.write_text(json.dumps(data, indent=2))


def load_tokens() -> Credentials | None:
    """Load tokens from file. Returns None if not found or invalid."""
    if not TOKEN_FILE.exists():
        return None
    try:
        data = json.loads(TOKEN_FILE.read_text())
        creds = Credentials(
            token=data.get("token"),
            refresh_token=data.get("refresh_token"),
            token_uri=data.get("token_uri", "https://oauth2.googleapis.com/token"),
            client_id=data.get("client_id", GOOGLE_CLIENT_ID),
            client_secret=data.get("client_secret", GOOGLE_CLIENT_SECRET),
            scopes=data.get("scopes", SCOPES),
        )
        return creds
    except Exception:
        return None


import os
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request

def get_valid_credentials():
    creds = None
    # Force it to look exactly in your backend folder
    token_path = os.path.join(Path(__file__).parent, 'token.json') 

    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path)
    
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                # Use the newly aliased Google request here!
                creds.refresh(GoogleAuthRequest())
                
                # Save the new token safely
                with open(token_path, 'w') as token:
                    token.write(creds.to_json())
                    
            except Exception as e:
                print(f"Token refresh failed: {e}. Please re-login via the UI.")
                return None
        else:
            print("No valid Google credentials found. Please log in.")
            return None
            
    return creds


# ══════════════════════════════════
#  ROUTES
# ══════════════════════════════════
@router.get("/login")
async def google_login():
    """Step 1: Redirect founder to Google consent screen."""
    flow = _build_flow()
    auth_url, _ = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
    )
    return RedirectResponse(auth_url)


@router.get("/callback")
async def google_callback(request: fastapi.Request):
    """Step 2: Handle OAuth callback, store tokens, redirect to app."""
    code = request.query_params.get("code")
    if not code:
        raise HTTPException(400, "Missing authorization code")

    flow = _build_flow()
    flow.fetch_token(code=code)
    creds = flow.credentials
    save_tokens(creds)

    # Redirect back to the app homepage
    return RedirectResponse("/")


@router.get("/status")
async def google_status():
    """Check if Google is connected and which scopes are authorized."""
    creds = get_valid_credentials()
    if creds:
        return {
            "connected": True,
            "scopes": list(creds.scopes) if creds.scopes else [],
        }
    return {"connected": False, "scopes": []}


@router.post("/disconnect")
async def google_disconnect():
    """Revoke tokens and delete stored credentials."""
    creds = load_tokens()
    if creds and creds.token:
        try:
            import httpx
            await httpx.AsyncClient().post(
                "https://oauth2.googleapis.com/revoke",
                params={"token": creds.token},
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
        except Exception:
            pass  # Best-effort revoke

    if TOKEN_FILE.exists():
        TOKEN_FILE.unlink()

    return {"disconnected": True}
