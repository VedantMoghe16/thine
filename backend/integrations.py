"""
Data fetchers for professional tools.
Each function returns structured data or empty list if not connected.
"""

from datetime import datetime, timedelta, timezone
from googleapiclient.discovery import build
from google_auth import get_valid_credentials
from typing import List, Dict, Any


# ══════════════════════════════════
#  GOOGLE CALENDAR
# ══════════════════════════════════
def fetch_calendar_events() -> List[Dict[str, Any]]:
    """Fetch today's events from Google Calendar."""
    creds = get_valid_credentials()
    if not creds:
        return []

    try:
        service = build("calendar", "v3", credentials=creds)

        # Get today's boundaries in UTC
        now = datetime.now(timezone.utc)
        start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        end_of_day = start_of_day + timedelta(days=1)

        result = service.events().list(
            calendarId="primary",
            timeMin=start_of_day.isoformat(),
            timeMax=end_of_day.isoformat(),
            maxResults=20,
            singleEvents=True,
            orderBy="startTime",
        ).execute()

        events = []
        for event in result.get("items", []):
            start = event.get("start", {})
            end = event.get("end", {})

            # Get attendees
            attendees = []
            for a in event.get("attendees", []):
                name = a.get("displayName") or a.get("email", "")
                if not a.get("self", False):
                    attendees.append(name)

            events.append({
                "title": event.get("summary", "Untitled"),
                "start_time": start.get("dateTime", start.get("date", "")),
                "end_time": end.get("dateTime", end.get("date", "")),
                "attendees": attendees,
                "location": event.get("location", ""),
                "description": (event.get("description", "") or "")[:300],
                "meeting_link": event.get("hangoutLink", ""),
                "status": event.get("status", ""),
            })

        return events
    except Exception as e:
        print(f"[Thine] Calendar fetch error: {e}")
        return []


# ══════════════════════════════════
#  GMAIL
# ══════════════════════════════════
def fetch_gmail_summary() -> List[Dict[str, Any]]:
    """Fetch recent unread / important emails from Gmail."""
    creds = get_valid_credentials()
    if not creds:
        return []

    try:
        service = build("gmail", "v1", credentials=creds)

        # Fetch unread emails from last 24h, prioritize important
        result = service.users().messages().list(
            userId="me",
            q="is:unread newer_than:1d",
            maxResults=15,
        ).execute()

        messages = result.get("messages", [])
        emails = []

        for msg_ref in messages[:15]:
            msg = service.users().messages().get(
                userId="me",
                id=msg_ref["id"],
                format="metadata",
                metadataHeaders=["Subject", "From", "Date"],
            ).execute()

            headers = {h["name"]: h["value"] for h in msg.get("payload", {}).get("headers", [])}
            labels = msg.get("labelIds", [])

            # Determine importance signals
            is_important = "IMPORTANT" in labels
            is_starred = "STARRED" in labels
            is_category_primary = "CATEGORY_PERSONAL" in labels or "INBOX" in labels

            emails.append({
                "subject": headers.get("Subject", "No subject"),
                "from": headers.get("From", "Unknown"),
                "date": headers.get("Date", ""),
                "snippet": msg.get("snippet", "")[:200],
                "is_important": is_important,
                "is_starred": is_starred,
                "is_primary": is_category_primary,
                "thread_id": msg.get("threadId", ""),
            })

        # Sort: important/starred first
        emails.sort(key=lambda e: (not e["is_important"], not e["is_starred"]), reverse=False)

        return emails
    except Exception as e:
        print(f"[Thine] Gmail fetch error: {e}")
        return []


# ══════════════════════════════════
#  MICROSOFT TEAMS (Placeholder)
# ══════════════════════════════════
def fetch_teams_messages() -> List[Dict[str, Any]]:
    """
    Placeholder for Microsoft Teams / Graph API integration.
    To implement:
    1. Register an app in Azure AD (portal.azure.com)
    2. Grant permissions: Chat.Read, ChannelMessage.Read.All
    3. Implement OAuth2 flow similar to google_auth.py
    4. Use Microsoft Graph API: GET /me/chats, GET /me/chats/{id}/messages
    """
    return []


# ══════════════════════════════════
#  AGGREGATE FOR MORNING BRIEF
# ══════════════════════════════════
def gather_professional_data() -> Dict[str, Any]:
    """
    Fetch all available professional data.
    Returns a dict with structured data from each source.
    """
    calendar = fetch_calendar_events()
    emails = fetch_gmail_summary()
    teams = fetch_teams_messages()

    return {
        "calendar_events": calendar,
        "calendar_connected": len(calendar) > 0 or get_valid_credentials() is not None,
        "emails": emails,
        "email_connected": len(emails) > 0 or get_valid_credentials() is not None,
        "teams_messages": teams,
        "teams_connected": False,  # Placeholder
    }


def format_for_prompt(data: Dict[str, Any]) -> str:
    """Format professional data into a text block for the GPT prompt."""
    sections = []

    # Calendar
    if data["calendar_events"]:
        cal_lines = ["TODAY'S CALENDAR:"]
        for e in data["calendar_events"]:
            time_str = e.get("start_time", "")
            # Format time nicely
            try:
                dt = datetime.fromisoformat(time_str.replace("Z", "+00:00"))
                time_str = dt.strftime("%I:%M %p")
            except Exception:
                pass

            attendees_str = ", ".join(e["attendees"][:5]) if e["attendees"] else "solo"
            cal_lines.append(
                f"  • {time_str} — {e['title']} (with: {attendees_str})"
                + (f" | Location: {e['location']}" if e["location"] else "")
                + (f" | Note: {e['description'][:100]}" if e["description"] else "")
            )
        sections.append("\n".join(cal_lines))
    elif data["calendar_connected"]:
        sections.append("TODAY'S CALENDAR: No events scheduled today.")

    # Emails
    if data["emails"]:
        mail_lines = ["UNREAD EMAILS (last 24h):"]
        for e in data["emails"][:10]:
            importance = ""
            if e["is_important"]:
                importance = " ⚡IMPORTANT"
            elif e["is_starred"]:
                importance = " ★STARRED"
            mail_lines.append(
                f"  • From: {e['from'][:50]} | Subject: {e['subject'][:80]}{importance}"
                f"\n    Preview: {e['snippet'][:120]}"
            )
        sections.append("\n".join(mail_lines))
    elif data["email_connected"]:
        sections.append("UNREAD EMAILS: Inbox zero — no unread emails in last 24h.")

    # Teams
    if data["teams_messages"]:
        team_lines = ["TEAMS MESSAGES:"]
        for t in data["teams_messages"]:
            team_lines.append(f"  • {t.get('from', 'Unknown')}: {t.get('message', '')[:100]}")
        sections.append("\n".join(team_lines))

    if not sections:
        return "No professional tools connected. Working from manual input only."

    return "\n\n".join(sections)

import base64
import logging
from googleapiclient.discovery import build
from google_auth import get_valid_credentials

logger = logging.getLogger("thine.integrations")

import base64
from googleapiclient.discovery import build

def fetch_gmail_by_history(email_address: str, history_id: str):
    """Bypasses History API and grabs the most recent email in the Inbox."""
    # 1. Grab your valid Google credentials
    from google_auth import get_valid_credentials 
    creds = get_valid_credentials()
    
    if not creds:
        print("❌ [GMAIL API] No valid Google credentials found.")
        return []

    service = build('gmail', 'v1', credentials=creds)
    new_emails = []

    try:
        print("🔍 [GMAIL API] Webhook fired! Fetching the #1 most recent email from Inbox...")
        
        # 2. Grab the 1 newest email ID from the INBOX
        results = service.users().messages().list(
            userId='me', 
            labelIds=['INBOX'], 
            maxResults=1
        ).execute()
        
        messages = results.get('messages', [])

        if not messages:
            print("⚠️ [GMAIL API] Inbox is empty.")
            return []

        # 3. Fetch the full email payload using the ID
        msg_id = messages[0]['id']
        msg_data = service.users().messages().get(
            userId='me', id=msg_id, format='full'
        ).execute()

        # 4. Extract Subject and Sender
        headers = msg_data.get('payload', {}).get('headers', [])
        subject = next((h['value'] for h in headers if h['name'] == 'Subject'), 'No Subject')
        sender = next((h['value'] for h in headers if h['name'] == 'From'), 'Unknown Sender')

        # 5. Extract the body (handles nested multipart emails)
        def get_body(payload):
            if 'data' in payload.get('body', {}):
                return base64.urlsafe_b64decode(payload['body']['data']).decode('utf-8')
            if 'parts' in payload:
                for part in payload['parts']:
                    if part['mimeType'] == 'text/plain':
                        return base64.urlsafe_b64decode(part['body']['data']).decode('utf-8')
                    elif part['mimeType'] == 'multipart/alternative':
                        return get_body(part)
            return ""

        body = get_body(msg_data.get('payload', {}))
        clean_body = body.strip()[:2000] # Cap it at 2000 characters
        
        print(f"📧 [GMAIL API] Successfully parsed email: '{subject}'")
        
        new_emails.append({
            'from': sender,
            'subject': subject,
            'body': clean_body
        })
                
        return new_emails

    except Exception as e:
        import traceback
        print(f"❌ [GMAIL API ERROR] Failed to fetch email: {e}")
        traceback.print_exc()
        return []