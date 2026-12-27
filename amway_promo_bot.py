import base64
import io
import json
import os
import requests
from bs4 import BeautifulSoup
from google import genai
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from PIL import Image

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
DISCORD_WEBHOOK_URL = os.environ["DISCORD_WEBHOOK_URL"]
GMAIL_TOKEN_JSON = os.environ.get("GMAIL_TOKEN_JSON")


def get_gmail_service():
    scopes = ["https://www.googleapis.com/auth/gmail.readonly"]
    if GMAIL_TOKEN_JSON:
        info = json.loads(GMAIL_TOKEN_JSON)
        creds = Credentials.from_authorized_user_info(info, scopes)
    else:
        creds = Credentials.from_authorized_user_file("token.json", scopes)
    return build("gmail", "v1", credentials=creds)


def get_latest_amway_promo_html(service):
    query = "from:TH_Newsletter@amway.com label:promotion"
    res = service.users().messages().list(userId="me", q=query, maxResults=1).execute()
    messages = res.get("messages", [])
    if not messages:
        return None, None

    msg_id = messages[0]["id"]
    msg = service.users().messages().get(userId="me", id=msg_id, format="full").execute()

    headers = msg["payload"].get("headers", [])
    subject = next((h["value"] for h in headers if h["name"] == "Subject"), "โปรโมชั่นแอมเวย์")

    html_body = ""
    payload = msg["payload"]
    if "parts" in payload:
        for part in payload["parts"]:
            if part.get("mimeType") == "text/html":
                data = part["body"].get("data", "")
                html_body = base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
                break
    elif payload.get("mimeType") == "text/html":
        data = payload["body"].get("data", "")
        html_body = base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")

    return subject, html_body


def extract_banner_urls(html_body):
    soup = BeautifulSoup(html_body, "html.parser")
    urls = []
    for img in soup.find_all("img"):
        src = img.get("src", "")
        if "brxcdn.com/amw-app-storage" in src and src not in urls:
            urls.append(src)
    return urls


def download_images(urls, max_images=12):
    images = []
    for url in urls[:max_images]:
        try:
            r = requests.get(url, timeout=15)
            if r.status_code == 200:
                img = Image.open(io.BytesIO(r.content)).convert("RGB")
                images.append(img)
        except Exception as e:
            print(f"โหลดรูปไม่สำเร็จ: {url} | {e}")
    return images


def analyze_promos_with_gemini(subject, images):
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""
คุณคือนักกลยุทธ์การขายและผู้เชี่ยวชาญผลิตภัณฑ์ Amway / Nutrilite
นี่คือภาพแบนเนอร์ทั้งหมดจากอีเมลหัวข้อ: "{subject}"

1. อ่านข้อความในทุกภาพแล้วสรุปรายการโปรโมชั่น (ชื่อสินค้า, ส่วนลด/ราคา, ของแถม, เงื่อนไข)
2. แบ่งกลุ่มลูกค้าเป้าหมาย (Persona) 3 กลุ่ม โดยระบุ:
   - หน้าตาลูกค้า (ช่วงวัย, ไลฟ์สไตล์, Pain Point)
   - โปรโมชั่นที่จับคู่กัน
   - ประโยคฮุคเปิดคุย (แบบทักแชทส่วนตัว และ แบบโพสต์/สตอรี่)
   - กลยุทธ์การเข้าหาแบบไม่ยัดเยียด

ตอบเป็นภาษาไทย กระชับ ไม่เกิน 3,500 ตัวอักษร
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[prompt] + images,
    )
    return response.text


def send_to_discord(subject, analysis_text):
    max_len = 3900
    chunks = [analysis_text[i : i + max_len] for i in range(0, len(analysis_text), max_len)]

    for idx, chunk in enumerate(chunks):
        title = f"📦 {subject}" if idx == 0 else f"📦 {subject} (ต่อ {idx + 1})"
        payload = {
            "embeds": [
                {
                    "title": title,
                    "description": chunk,
                    "color": 0x25548A,
                }
            ]
        }
        r = requests.post(DISCORD_WEBHOOK_URL, json=payload, timeout=15)
        r.raise_for_status()


def main():
    service = get_gmail_service()
    subject, html_body = get_latest_amway_promo_html(service)
    if not html_body:
        print("ไม่พบอีเมลโปรโมชั่น")
        return

    urls = extract_banner_urls(html_body)
    print(f"พบแบนเนอร์ {len(urls)} รูป จากอีเมล: {subject}")

    images = download_images(urls)
    if not images:
        print("ดาวน์โหลดรูปไม่สำเร็จ")
        return

    analysis = analyze_promos_with_gemini(subject, images)
    send_to_discord(subject, analysis)
    print("ส่งแผนการขายเข้า Discord เรียบร้อยแล้ว!")


if __name__ == "__main__":
    main()
