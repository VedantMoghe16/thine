from googleapiclient.discovery import build
from google_auth import get_valid_credentials

def start_watch():
    creds = get_valid_credentials()
    if not creds:
        print("❌ No valid Google credentials found. Did you log in via the Thine UI?")
        return

    service = build("gmail", "v1", credentials=creds)
    
    # Replace this with your EXACT topic name from Google Cloud
    topic_name = "projects/thine-490208/topics/thine_gmail" 
    
    request = {
        'labelIds': ['INBOX'],
        'topicName': topic_name
    }
    
    try:
        response = service.users().watch(userId='me', body=request).execute()
        print(f"✅ Gmail Watch Successful!")
        print(f"History ID: {response.get('historyId')}")
        print("Thine is now silently listening to your inbox.")
    except Exception as e:
        print(f"❌ Failed to start watch: {e}")

if __name__ == "__main__":
    start_watch()