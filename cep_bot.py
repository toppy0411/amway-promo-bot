import base64
import json
import os
import requests
from bs4 import BeautifulSoup
from google import genai
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
CEP_WEBHOOK_URL = os.environ["CEP_WEBHOOK_URL"]
GMAIL_TOKEN_JSON = os.environ.get("GMAIL_TOKEN_JSON")
CEP_COOKIE = os.environ.get("CEP_COOKIE", "").strip()
ATTACH_FILES = [
    p.strip()
    for p in os.environ.get("CEP_ATTACH_FILES", "").split(",")
    if p.strip()
]


def get_gmail_service():
    scopes = ["https://www.googleapis.com/auth/gmail.readonly"]
    if GMAIL_TOKEN_JSON:
        info = json.loads(GMAIL_TOKEN_JSON)
        creds = Credentials.from_authorized_user_info(info, scopes)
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
            if "parts" in part:
                nested = extract_html_body(part)
                if nested:
                    return nested
    elif payload.get("mimeType") == "text/html":
        data = payload["body"].get("data", "")
        return base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
    return ""


def get_latest_cep_email(service):
    query = "label:CEP"
    res = service.users().messages().list(userId="me", q=query, maxResults=1).execute()
    messages = res.get("messages", [])
    if not messages:
        return None, None

    msg_id = messages[0]["id"]
    msg = service.users().messages().get(userId="me", id=msg_id, format="full").execute()
    headers = msg["payload"].get("headers", [])
    subject = next((h["value"] for h in headers if h["name"] == "Subject"), "อัปเดต CEP")
    html_body = extract_html_body(msg["payload"])
    return subject, html_body


def extract_cep_links(html_body, max_links=8):
    soup = BeautifulSoup(html_body, "html.parser")
    links = []
    seen = set()
    skip_tokens = [
        "unsubscribe",
        "privacy",
        "mailto:",
        "facebook.com",
        "instagram.com",
        "line.me",
    ]
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href.startswith("http"):
            continue
        if any(skip in href.lower() for skip in skip_tokens):
            continue
        label = a.get_text(" ", strip=True) or "เปิดลิงก์ CEP"
        if href not in seen:
            seen.add(href)
            links.append((label, href))
        if len(links) >= max_links:
            break
    return links


def fetch_link_preview(url, max_chars=2500):
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
    }
    if CEP_COOKIE:
        headers["Cookie"] = CEP_COOKIE

    try:
        r = requests.get(url, headers=headers, timeout=15, allow_redirects=True)
        if r.status_code in (401, 403):
            return f"[ต้องล็อกอินหรือต่ออายุ CEP_COOKIE: HTTP {r.status_code}]"
        if r.status_code != 200:
            return f"[เปิดไม่ได้: HTTP {r.status_code}]"

        lower_html = r.text.lower()
        if ("sign in" in lower_html or "login" in lower_html) and len(r.text) < 4000:
            return "[หน้าเว็บอาจติดหน้า Login / ต้องอัปเดต CEP_COOKIE]"

        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = " ".join(soup.get_text(" ", strip=True).split())
        return text[:max_chars] if text else "[หน้าเว็บไม่มีข้อความหรือใช้ JS เรนเดอร์]"
    except Exception as e:
        return f"[ดึงข้อมูลไม่สำเร็จ: {e}]"


def summarize_cep_with_gemini(subject, link_items):
    client = genai.Client(api_key=GEMINI_API_KEY)
    context = "\n".join(
        f"- ชื่อลิงก์: {label}\n  URL: {url}\n  เนื้อหาที่ดึงได้: {preview}\n"
        for label, url, preview in link_items
    )
    prompt = f"""
คุณคือผู้ช่วยสรุปคอนเทนต์และกลยุทธ์คลิปสำหรับทีม Amway / Nutrilite
นี่คือข้อมูลจากอีเมล CEP หัวข้อ: "{subject}"

{context}

1. สรุปประเด็นสำคัญจากลิงก์ที่เปิดอ่านได้ (หากลิงก์ไหนติดล็อกอินหรือเปิดไม่ได้ ให้ระบุชัดๆ)
2. คิด "ประโยคฮุคชวนกดเข้าไปดูลิงก์ CEP" 5 ประโยค สำหรับใส่ในทุกคลิป/แคปชันให้คนอยากคลิก
3. รวมลิงก์ CEP ที่สำคัญไว้ท้ายสรุป

ตอบเป็นภาษาไทย กระชับ อ่านจบใน Discord ได้ง่าย ไม่เกิน 3,500 ตัวอักษร
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text


def send_to_discord(title, description, color=0x1E88E5, file_paths=None):
    max_len = 3900
    chunks = [description[i : i + max_len] for i in range(0, len(description), max_len)]
    existing_files = [p for p in (file_paths or []) if os.path.isfile(p)]

    for idx, chunk in enumerate(chunks):
        chunk_title = title if idx == 0 else f"{title} (ต่อ {idx + 1})"
        payload = {
            "embeds": [
                {
                    "title": chunk_title,
                    "description": chunk,
                    "color": color,
                }
            ]
        }
        if idx == len(chunks) - 1 and existing_files:
            files = {}
            handles = []
            try:
                for i, path in enumerate(existing_files[:5]):
                    fh = open(path, "rb")
                    handles.append(fh)
                    files[f"file{i}"] = (os.path.basename(path), fh)
                r = requests.post(
                    CEP_WEBHOOK_URL,
                    data={"payload_json": json.dumps(payload)},
                    files=files,
                    timeout=30,
                )
            finally:
                for fh in handles:
                    fh.close()
        else:
            r = requests.post(CEP_WEBHOOK_URL, json=payload, timeout=15)
        r.raise_for_status()


def main():
    service = get_gmail_service()
    subject, html_body = get_latest_cep_email(service)
    if not html_body:
        print("ไม่พบอีเมลหมวด CEP")
        return

    links = extract_cep_links(html_body)
    print(f"พบลิงก์ CEP {len(links)} รายการ จากอีเมล: {subject}")
    if not links:
        return

    link_items = [(label, url, fetch_link_preview(url)) for label, url in links]
    summary = summarize_cep_with_gemini(subject, link_items)
    send_to_discord(
        f"🧠 CEP: {subject}",
        summary,
        color=0x1E88E5,
        file_paths=ATTACH_FILES,
    )
    print("ส่งสรุป CEP เข้า Discord สำเร็จ!")


if __name__ == "__main__":
    main()
