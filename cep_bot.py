import base64
import json
import os
import requests
from bs4 import BeautifulSoup
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

CEP_WEBHOOK_URL = os.environ["CEP_WEBHOOK_URL"]
GMAIL_TOKEN_JSON = os.environ.get("GMAIL_TOKEN_JSON")
CEP_QUERY = os.environ.get("CEP_QUERY", 'label:CEP "CEP6912_8405"')
MANIFEST_PATH = os.environ.get("CEP_MANIFEST_PATH", "assets/cep_manifest.json")
STATE_PATH = os.environ.get("CEP_STATE_PATH", "state/sent_cep.json")


def get_gmail_service():
    scopes = ["https://www.googleapis.com/auth/gmail.readonly"]
    if GMAIL_TOKEN_JSON:
        creds = Credentials.from_authorized_user_info(json.loads(GMAIL_TOKEN_JSON), scopes)
    else:
        creds = Credentials.from_authorized_user_file("token.json", scopes)
    return build("gmail", "v1", credentials=creds)


def extract_html_body(payload):
    if "parts" in payload:
        for part in payload["parts"]:
            mime = part.get("mimeType", "")
            if mime == "text/html":
                data = part["body"].get("data", "")
                return base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
            nested = extract_html_body(part)
            if nested:
                return nested
    elif payload.get("mimeType") == "text/html":
        data = payload["body"].get("data", "")
        return base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
    return ""


def get_latest_cep_email(service):
    res = service.users().messages().list(userId="me", q=CEP_QUERY, maxResults=1).execute()
    msgs = res.get("messages", [])
    if not msgs:
        return None, None, []

    msg_id = msgs[0]["id"]
    msg = service.users().messages().get(userId="me", id=msg_id, format="full").execute()
    headers = msg["payload"].get("headers", [])
    subject = next((h["value"] for h in headers if h["name"] == "Subject"), "อัปเดต CEP")
    html = extract_html_body(msg["payload"])
    soup = BeautifulSoup(html, "html.parser")

    urls, seen = [], set()
    skip_tokens = ["unsubscribe", "privacy", "mailto:", "facebook.com", "instagram.com", "line.me"]
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href.startswith("http"):
            continue
        if any(k in href.lower() for k in skip_tokens):
            continue
        if href not in seen:
            seen.add(href)
            urls.append(href)
    return msg_id, subject, urls


def load_sent_state():
    if not os.path.isfile(STATE_PATH):
        return {"sent_keys": []}
    with open(STATE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_sent_state(state):
    os.makedirs(os.path.dirname(STATE_PATH) or ".", exist_ok=True)
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def post_text(content):
    r = requests.post(CEP_WEBHOOK_URL, json={"content": content}, timeout=15)
    r.raise_for_status()


def post_file(file_path, content=""):
    with open(file_path, "rb") as fh:
        payload = {"content": content} if content else {}
        r = requests.post(
            CEP_WEBHOOK_URL,
            data={"payload_json": json.dumps(payload)},
            files={"file": (os.path.basename(file_path), fh)},
            timeout=30,
        )
        r.raise_for_status()


def send_cep_bundle(item):
    title = item.get("title", "CEP")
    url = item.get("youtube_url") or item.get("url") or ""
    image_path = item.get("image_path", "")
    benefits = item.get("benefits", [])[:3]
    slide_path = item.get("slide_path", "")

    # 1. ลิงก์เดียวโดดๆ ให้ก๊อปหรือเปิดฟังได้ทันที
    if url:
        post_text(url)

    # 2. ภาพโปรโมทจาก NotebookLM
    if image_path and os.path.isfile(image_path):
        post_file(image_path, content=f"ภาพโปรโมท: {title}")

    # 3. ประโยคประโยชน์ในการฟัง 3 ข้อ (โทน Gen Z)
    if benefits:
        lines = "\n".join(f"{i + 1}. {b}" for i, b in enumerate(benefits))
        post_text(f"**ประโยชน์ในการฟัง ({title})**\n{lines}")

    # 4. สไลด์สรุปจาก NotebookLM
    if slide_path and os.path.isfile(slide_path):
        post_file(slide_path, content=f"สไลด์สรุป: {title}")


def main():
    service = get_gmail_service()
    msg_id, subject, detected_urls = get_latest_cep_email(service)
    print(f"CEP msg_id={msg_id} | subject={subject} | links={len(detected_urls)}")

    state = load_sent_state()
    sent_set = set(state.get("sent_keys", []))

    if not os.path.isfile(MANIFEST_PATH):
        for u in detected_urls:
            key = f"{msg_id}:{u}"
            if key not in sent_set:
                post_text(u)
                sent_set.add(key)
        state["sent_keys"] = sorted(sent_set)
        save_sent_state(state)
        return

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        items = json.load(f)

    for item in items:
        key = f"{msg_id or 'manifest'}:{item.get('title', '')}:{item.get('youtube_url', '')}"
        if key in sent_set:
            print(f"ข้ามรายการที่ส่งแล้ว: {item.get('title')}")
            continue
        send_cep_bundle(item)
        sent_set.add(key)

    state["sent_keys"] = sorted(sent_set)
    save_sent_state(state)
    print("ส่งชุด CEP เข้า #cep เรียบร้อยแล้ว!")


if __name__ == "__main__":
    main()
