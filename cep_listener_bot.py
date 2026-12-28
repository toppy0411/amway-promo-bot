import asyncio
from datetime import datetime
import io
import json
import os
import re
import sqlite3
import time
from typing import Optional
from zoneinfo import ZoneInfo

import discord
from discord.ext import commands
from google import genai
from google.genai import types
from PIL import Image

DISCORD_BOT_TOKEN = os.environ["DISCORD_BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

CEP_INBOX_CHANNEL_ID = int(os.environ.get("CEP_INBOX_CHANNEL_ID", "1586970844133982290"))
CEP_OUTPUT_CHANNEL_ID = int(os.environ.get("CEP_OUTPUT_CHANNEL_ID", "1587033994304946216"))

TEXT_MODEL = os.environ.get("CEP_TEXT_MODEL", "gemini-3.5-flash-lite").strip()
IMAGE_MODEL = os.environ.get("CEP_IMAGE_MODEL", "gemini-2.5-flash-image").strip()
DB_PATH = os.environ.get("CEP_DB_PATH", "data/cep_archive.db").strip()
TZ_NAME = os.environ.get("CEP_TZ", "Asia/Bangkok").strip()

MAX_INPUT_CHARS = 35000
MAX_REF_IMAGES = 4
URL_RE = re.compile(r"https?://[^\s<>()]+", re.IGNORECASE)

ROLE_CHOICES = [
    "F.emd",
    "EMD",
    "F.Platinum",
    "EDC",
    "F.Diamond",
    "Diamond",
    "Founder's Diamond",
    "Platinum",
    "Silver",
    "Member",
]

SOURCE_CHOICES = [
    "cep",
    "beyond",
    "center",
    "begin",
]


def get_data_dir() -> str:
    parent = os.path.dirname(DB_PATH)
    return parent if parent else "data"


def get_images_root() -> str:
    return os.path.join(get_data_dir(), "cep_images")


def get_posters_root() -> str:
    return os.path.join(get_data_dir(), "cep_posters")


def get_now_year_month() -> tuple[int, int, str]:
    try:
        tz = ZoneInfo(TZ_NAME)
        now = datetime.now(tz)
    except Exception:
        now = datetime.now()
    return now.year, now.month, now.strftime("%Y-%m-%d %H:%M:%S")


def clean_discord_text(text: str, limit: int = 1800) -> str:
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\u200b-\u200f\ufeff]", "", text or "")
    cleaned = cleaned.replace(":-|", " - ").replace("`", "'").replace("\t", " ")
    cleaned = re.sub(r" {2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


def slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "cep").strip())
    return cleaned.strip("_")[:40] or "cep"


def init_db() -> None:
    os.makedirs(get_data_dir(), exist_ok=True)
    os.makedirs(get_images_root(), exist_ok=True)
    os.makedirs(get_posters_root(), exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cep_batches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT,
                speaker_name TEXT,
                role TEXT,
                source_type TEXT,
                year INTEGER,
                month INTEGER,
                raw_text TEXT,
                summary TEXT,
                hooks TEXT,
                poster_path TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cols = {row[1] for row in conn.execute("PRAGMA table_info(cep_batches)").fetchall()}
        if "poster_path" not in cols:
            conn.execute("ALTER TABLE cep_batches ADD COLUMN poster_path TEXT")
        if "source_type" not in cols:
            conn.execute("ALTER TABLE cep_batches ADD COLUMN source_type TEXT")
        if "year" not in cols:
            conn.execute("ALTER TABLE cep_batches ADD COLUMN year INTEGER")
        if "month" not in cols:
            conn.execute("ALTER TABLE cep_batches ADD COLUMN month INTEGER")

        # Backfill year/month อัตโนมัติสำหรับแถวเก่าที่ยังเป็น NULL
        conn.execute(
            """
            UPDATE cep_batches
            SET year = CAST(strftime('%Y', created_at) AS INTEGER),
                month = CAST(strftime('%m', created_at) AS INTEGER)
            WHERE (year IS NULL OR month IS NULL) AND created_at IS NOT NULL
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cep_batch_images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id INTEGER NOT NULL,
                file_path TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cep_batch_links (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id INTEGER NOT NULL,
                url TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def save_archive(
    topic: str,
    speaker_name: str,
    role: str,
    source_type: str,
    raw_text: str,
    summary: str,
    hooks: str,
    ref_images: list[tuple[str, bytes]],
    links: list[str],
    poster_bytes: Optional[bytes],
) -> tuple[int, list[str], Optional[str], int, int]:
    init_db()
    year, month, created_str = get_now_year_month()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO cep_batches (
                topic, speaker_name, role, source_type, year, month,
                raw_text, summary, hooks, poster_path, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                topic,
                speaker_name,
                role,
                source_type,
                year,
                month,
                raw_text[:MAX_INPUT_CHARS],
                summary,
                hooks,
                None,
                created_str,
            ),
        )
        batch_id = int(cur.lastrowid)
        saved_paths: list[str] = []

        if ref_images:
            batch_dir = os.path.join(get_images_root(), f"batch_{batch_id}")
            os.makedirs(batch_dir, exist_ok=True)
            for idx, (filename, data) in enumerate(ref_images):
                ext = os.path.splitext(filename or "")[1].lower()
                if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
                    ext = ".png"
                out_path = os.path.join(batch_dir, f"ref_{idx + 1}{ext}")
                with open(out_path, "wb") as fh:
                    fh.write(data)
                saved_paths.append(out_path)
                conn.execute(
                    "INSERT INTO cep_batch_images (batch_id, file_path) VALUES (?, ?)",
                    (batch_id, out_path),
                )

        poster_path: Optional[str] = None
        if poster_bytes:
            poster_path = os.path.join(get_posters_root(), f"batch_{batch_id}_poster.png")
            with open(poster_path, "wb") as fh:
                fh.write(poster_bytes)
            conn.execute(
                "UPDATE cep_batches SET poster_path = ? WHERE id = ?",
                (poster_path, batch_id),
            )

        for url in links:
            conn.execute(
                "INSERT INTO cep_batch_links (batch_id, url) VALUES (?, ?)",
                (batch_id, url),
            )

        conn.commit()
        return batch_id, saved_paths, poster_path, year, month


def get_batch_detail(batch_id: int):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        batch = conn.execute(
            """
            SELECT id, topic, speaker_name, role, source_type, year, month,
                   summary, hooks, poster_path, created_at
            FROM cep_batches
            WHERE id = ?
            """,
            (batch_id,),
        ).fetchone()
        if not batch:
            return None, [], []
        imgs = [
            r[0]
            for r in conn.execute(
                "SELECT file_path FROM cep_batch_images WHERE batch_id = ? ORDER BY id ASC",
                (batch_id,),
            ).fetchall()
        ]
        links = [
            r[0]
            for r in conn.execute(
                "SELECT url FROM cep_batch_links WHERE batch_id = ? ORDER BY id ASC",
                (batch_id,),
            ).fetchall()
        ]
    return batch, imgs, links


def get_monthly_summary(year_filter: Optional[int] = None):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        if year_filter is not None:
            rows = conn.execute(
                """
                SELECT year, month,
                       COUNT(*) AS total_clips,
                       SUM(CASE WHEN LOWER(COALESCE(source_type, '')) = 'cep' THEN 1 ELSE 0 END) AS cep_cnt,
                       SUM(CASE WHEN LOWER(COALESCE(source_type, '')) = 'beyond' THEN 1 ELSE 0 END) AS beyond_cnt,
                       SUM(CASE WHEN LOWER(COALESCE(source_type, '')) = 'center' THEN 1 ELSE 0 END) AS center_cnt,
                       SUM(CASE WHEN LOWER(COALESCE(source_type, '')) = 'begin' THEN 1 ELSE 0 END) AS begin_cnt,
                       SUM(CASE WHEN COALESCE(source_type, '') = '' THEN 1 ELSE 0 END) AS unspec_cnt
                FROM cep_batches
                WHERE year = ?
                GROUP BY year, month
                ORDER BY year DESC, month DESC
                """,
                (year_filter,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT year, month,
                       COUNT(*) AS total_clips,
                       SUM(CASE WHEN LOWER(COALESCE(source_type, '')) = 'cep' THEN 1 ELSE 0 END) AS cep_cnt,
                       SUM(CASE WHEN LOWER(COALESCE(source_type, '')) = 'beyond' THEN 1 ELSE 0 END) AS beyond_cnt,
                       SUM(CASE WHEN LOWER(COALESCE(source_type, '')) = 'center' THEN 1 ELSE 0 END) AS center_cnt,
                       SUM(CASE WHEN LOWER(COALESCE(source_type, '')) = 'begin' THEN 1 ELSE 0 END) AS begin_cnt,
                       SUM(CASE WHEN COALESCE(source_type, '') = '' THEN 1 ELSE 0 END) AS unspec_cnt
                FROM cep_batches
                GROUP BY year, month
                ORDER BY year DESC, month DESC
                LIMIT 24
                """
            ).fetchall()
    return rows


def search_archive(keyword: str, limit: int = 5):
    init_db()
    pattern = f"%{keyword.strip()}%"
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT id, topic, speaker_name, role, source_type, year, month, summary, created_at
            FROM cep_batches
            WHERE topic LIKE ? OR speaker_name LIKE ? OR raw_text LIKE ? OR summary LIKE ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (pattern, pattern, pattern, pattern, limit),
        ).fetchall()
    return rows


def search_by_name(name_query: str, limit: int = 10):
    init_db()
    q = f"%{name_query.strip()}%"
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT b.id, b.topic, b.speaker_name, b.role, b.source_type, b.year, b.month,
                   b.summary, b.created_at,
                   (SELECT COUNT(*) FROM cep_batch_images i WHERE i.batch_id = b.id) AS img_cnt,
                   (SELECT GROUP_CONCAT(l.url, '\n') FROM cep_batch_links l WHERE l.batch_id = b.id) AS links_txt,
                   CASE WHEN COALESCE(b.poster_path, '') != '' THEN 1 ELSE 0 END AS has_poster
            FROM cep_batches b
            WHERE LOWER(COALESCE(b.speaker_name, '')) LIKE LOWER(?)
               OR LOWER(COALESCE(b.raw_text, '')) LIKE LOWER(?)
            ORDER BY b.id DESC
            LIMIT ?
            """,
            (q, q, limit),
        ).fetchall()
    return rows


def search_by_name_and_topic(name_query: str, topic_query: str, limit: int = 10):
    init_db()
    n_pat = f"%{name_query.strip()}%"
    t_pat = f"%{topic_query.strip()}%"
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute(
            """
            SELECT id, topic, speaker_name, role, source_type, year, month, created_at
            FROM cep_batches
            WHERE LOWER(COALESCE(speaker_name, '')) LIKE LOWER(?)
              AND (
                LOWER(COALESCE(topic, '')) LIKE LOWER(?)
                OR LOWER(COALESCE(summary, '')) LIKE LOWER(?)
              )
            ORDER BY id DESC
            LIMIT ?
            """,
            (n_pat, t_pat, t_pat, limit),
        ).fetchall()


def search_by_role(role_query: str, limit: int = 10):
    init_db()
    q = f"%{role_query.strip()}%"
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT b.id, b.topic, b.speaker_name, b.role, b.source_type, b.year, b.month,
                   b.summary, b.created_at,
                   (SELECT COUNT(*) FROM cep_batch_images i WHERE i.batch_id = b.id) AS img_cnt,
                   (SELECT COUNT(*) FROM cep_batch_links l WHERE l.batch_id = b.id) AS link_cnt
            FROM cep_batches b
            WHERE LOWER(COALESCE(b.role, '')) LIKE LOWER(?)
            ORDER BY b.id DESC
            LIMIT ?
            """,
            (q, limit),
        ).fetchall()
    return rows


def search_by_topic(topic_query: str, limit: int = 10):
    init_db()
    tokens = [t.strip().lower() for t in re.split(r"[\s,]+", topic_query or "") if t.strip()]
    if not tokens:
        return []

    clauses = []
    params = []
    for tok in tokens:
        pat = f"%{tok}%"
        clauses.append(
            "("
            "LOWER(COALESCE(b.topic, '')) LIKE ? OR "
            "LOWER(COALESCE(b.summary, '')) LIKE ? OR "
            "LOWER(COALESCE(b.raw_text, '')) LIKE ?"
            ")"
        )
        params.extend([pat, pat, pat])

    where_sql = " AND ".join(clauses)
    params.append(limit)

    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            f"""
            SELECT b.id, b.topic, b.speaker_name, b.role, b.source_type, b.year, b.month,
                   b.summary, b.created_at,
                   (SELECT COUNT(*) FROM cep_batch_images i WHERE i.batch_id = b.id) AS img_cnt,
                   (SELECT GROUP_CONCAT(l.url, '\n') FROM cep_batch_links l WHERE l.batch_id = b.id) AS links_txt
            FROM cep_batches b
            WHERE {where_sql}
            ORDER BY b.id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
    return rows


def call_gemini_with_retry(fn, retries: int = 3, base_delay: float = 2.0):
    last_err = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            last_err = e
            msg = str(e)
            is_retryable = ("503" in msg) or ("UNAVAILABLE" in msg) or ("429" in msg)
            if not is_retryable or attempt == retries - 1:
                raise
            sleep_s = base_delay * (2**attempt)
            print(f"[Gemini retry {attempt + 1}/{retries}] {msg[:200]} -> sleep {sleep_s}s")
            time.sleep(sleep_s)
    raise last_err


def decode_pil_images(ref_images: list[tuple[str, bytes]]) -> list[Image.Image]:
    pil_imgs: list[Image.Image] = []
    for _, raw in ref_images[:MAX_REF_IMAGES]:
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            img.thumbnail((1280, 1280))
            pil_imgs.append(img)
        except Exception as e:
            print(f"[Ref image skip] {e}")
    return pil_imgs


def generate_cep_package(
    topic: str,
    speaker_name: str,
    role: str,
    source_type: str,
    raw_text: str,
    ref_images: list[tuple[str, bytes]],
    links: list[str],
) -> dict:
    client = genai.Client(api_key=GEMINI_API_KEY)
    clipped = (raw_text or "")[:MAX_INPUT_CHARS]
    pil_refs = decode_pil_images(ref_images)
    links_block = "\n".join(f"- {u}" for u in links) if links else "-"

    prompt = f"""
คุณเป็นผู้ช่วยสรุปคอนเทนต์ CEP ของทีม Amway / Nutrilite โทนทันสมัย อ่านง่าย
ใช้ภาษาไทยล้วนเท่านั้น ห้ามปนภาษาอื่นหรือสัญลักษณ์ตาราง ASCII เช่น :-| และห้ามเว้นวรรคยาวซ้อนกัน
หัวข้อ: {topic or "CEP Batch"}
ผู้พูด/ชื่อเล่น: {speaker_name or "-"}
ตำแหน่ง: {role or "-"}
แหล่งที่มาของงาน: {source_type or "-"}
จำนวนรูปอ้างอิงที่แนบมา: {len(pil_refs)}
ลิงก์ที่แนบมา:
{links_block}

เนื้อหาต้นฉบับ:
{clipped}

ตอบเป็น JSON เท่านั้น (ไม่ต้องมี ```json) โดยมีคีย์ดังนี้:
{{
  "summary": "สรุปประเด็นสำคัญเป็นข้อๆ สั้น กระชับ ไม่เกิน 900 ตัวอักษร",
  "hooks": ["ฮุคข้อ 1", "ฮุคข้อ 2", "ฮุคข้อ 3"],
  "poster_headline": "พาดหัวสั้นๆ สำหรับโปสเตอร์"
}}
"""

    def _text_call():
        contents = [prompt] + pil_refs
        return client.models.generate_content(model=TEXT_MODEL, contents=contents)

    resp = call_gemini_with_retry(_text_call, retries=3, base_delay=2.0)
    raw_out = (resp.text or "").strip()
    raw_out = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_out, flags=re.IGNORECASE).strip()

    try:
        data = json.loads(raw_out)
    except Exception:
        data = {
            "summary": raw_out[:900] or "สรุปไม่สำเร็จ",
            "hooks": [
                "เปิดคลิปนี้ก่อนตัดสินใจ",
                "สรุปจุดสำคัญที่หลายคนพลาด",
                "เก็บคีย์นี้ไปใช้ต่อได้ทันที",
            ],
            "poster_headline": topic or "CEP Update",
        }

    poster_bytes: Optional[bytes] = None
    img_error: Optional[str] = None
    headline = clean_discord_text(str(data.get("poster_headline") or topic), 80)
    ref_hint = (
        "Use the attached reference images for visual identity, colors, or product styling. "
        if pil_refs
        else ""
    )
    link_hint = f"Reference links: {', '.join(links[:3])}. " if links else ""
    img_prompt = (
        f"Create a clean vertical social media promo poster for Amway/Nutrilite CEP: '{headline}'. "
        f"Speaker: {speaker_name or '-'} ({role or '-'}), Source: {source_type or '-'}. "
        f"{ref_hint}{link_hint}"
        f"Modern dark navy, cyan, and gold editorial layout, high contrast, no clutter."
    )

    def _img_call():
        contents = [img_prompt] + pil_refs
        return client.models.generate_content(
            model=IMAGE_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
        )

    try:
        img_resp = call_gemini_with_retry(_img_call, retries=2, base_delay=2.0)
        for cand in getattr(img_resp, "candidates", []) or []:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", []) or []:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    poster_bytes = inline.data
                    break
            if poster_bytes:
                break
    except Exception as e:
        img_error = clean_discord_text(str(e), 300)
        print(f"[Poster skipped] {img_error}")

    hooks_raw = [clean_discord_text(str(h), 200) for h in (data.get("hooks") or []) if str(h).strip()]
    if not hooks_raw:
        hooks_raw = ["เปิดคลิปนี้ก่อนตัดสินใจ", "สรุปจุดสำคัญที่หลายคนพลาด", "เก็บคีย์นี้ไปใช้ต่อได้ทันที"]

    summary_clean = clean_discord_text(str(data.get("summary") or ""), 1200) or "ไม่มีสรุปเพิ่มเติม"
    hooks_text = "\n".join(f"{i + 1}. {h}" for i, h in enumerate(hooks_raw[:3]))
    return {
        "summary": summary_clean,
        "hooks": hooks_text,
        "poster_bytes": poster_bytes,
        "img_error": img_error,
    }


intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)

user_queues: dict[int, list[str]] = {}
user_image_queues: dict[int, list[tuple[str, bytes]]] = {}
user_link_queues: dict[int, list[str]] = {}
user_meta: dict[int, dict[str, str]] = {}


def get_meta(uid: int) -> dict[str, str]:
    return user_meta.setdefault(uid, {"topic": "CEP Batch", "name": "", "role": "", "source": ""})


def is_image_attachment(att: discord.Attachment) -> bool:
    ctype = (att.content_type or "").lower()
    if ctype.startswith("image/"):
        return True
    return os.path.splitext((att.filename or "").lower())[1] in {".png", ".jpg", ".jpeg", ".webp"}


def add_links_for_user(uid: int, urls: list[str]) -> int:
    q = user_link_queues.setdefault(uid, [])
    added = 0
    for u in urls:
        cleaned = u.strip().rstrip(".,;!?")
        if cleaned and cleaned not in q:
            q.append(cleaned)
            added += 1
    return added


async def send_chunked_reply(ctx: commands.Context, text: str, chunk_size: int = 1800):
    lines = text.splitlines()
    buf = []
    cur_len = 0
    for line in lines:
        add_len = len(line) + 1
        if buf and cur_len + add_len > chunk_size:
            await ctx.reply("\n".join(buf))
            buf = [line]
            cur_len = len(line)
        else:
            buf.append(line)
            cur_len += add_len
    if buf:
        await ctx.reply("\n".join(buf))


class RoleSelect(discord.ui.Select):
    def __init__(self, uid: int):
        self.uid = uid
        options = [discord.SelectOption(label=r, value=r) for r in ROLE_CHOICES]
        super().__init__(
            placeholder="เลือกตำแหน่ง...",
            min_values=1,
            max_values=1,
            options=options,
        )

    async def callback(self, interaction: discord.Interaction):
        if interaction.user.id != self.uid:
            await interaction.response.send_message("เฉพาะผู้สั่งคิวนี้เท่านั้นที่เลือกได้ครับ", ephemeral=True)
            return
        chosen = self.values[0]
        get_meta(self.uid)["role"] = chosen
        await interaction.response.edit_message(content=f"ตั้งตำแหน่ง: {chosen}", view=None)


class RoleSelectView(discord.ui.View):
    def __init__(self, uid: int):
        super().__init__(timeout=120)
        self.add_item(RoleSelect(uid))


class SourceSelect(discord.ui.Select):
    def __init__(self, uid: int):
        self.uid = uid
        options = [discord.SelectOption(label=s, value=s) for s in SOURCE_CHOICES]
        super().__init__(
            placeholder="เลือกแหล่งที่มาของงาน...",
            min_values=1,
            max_values=1,
            options=options,
        )

    async def callback(self, interaction: discord.Interaction):
        if interaction.user.id != self.uid:
            await interaction.response.send_message("เฉพาะผู้สั่งคิวนี้เท่านั้นที่เลือกได้ครับ", ephemeral=True)
            return
        chosen = self.values[0]
        get_meta(self.uid)["source"] = chosen
        await interaction.response.edit_message(content=f"ตั้งแหล่งที่มา: {chosen}", view=None)


class SourceSelectView(discord.ui.View):
    def __init__(self, uid: int):
        super().__init__(timeout=120)
        self.add_item(SourceSelect(uid))


class ApproveView(discord.ui.View):
    def __init__(self, uid: int):
        super().__init__(timeout=300)
        self.uid = uid

    @discord.ui.button(label="Approve & ประมวลผลทั้งหมด", style=discord.ButtonStyle.success)
    async def approve_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if interaction.user.id != self.uid:
            await interaction.response.send_message("เฉพาะผู้สั่งคิวนี้เท่านั้นที่กดได้ครับ", ephemeral=True)
            return

        await interaction.response.defer(thinking=True)
        meta = get_meta(self.uid)
        queue = list(user_queues.get(self.uid) or [])
        ref_images = list(user_image_queues.get(self.uid) or [])
        links = list(user_link_queues.get(self.uid) or [])

        topic = clean_discord_text((meta.get("topic") or "").strip() or "CEP Batch", 120)
        speaker_name = clean_discord_text((meta.get("name") or "").strip(), 80)
        role = clean_discord_text((meta.get("role") or "").strip(), 80)
        source_type = clean_discord_text((meta.get("source") or "").strip().lower(), 30)

        raw_parts = list(queue)
        if not raw_parts:
            bits = [x for x in [topic if topic != "CEP Batch" else "", speaker_name, role, source_type] if x]
            if ref_images:
                bits.append(f"แนบรูปอ้างอิง {len(ref_images)} รูป")
            if links:
                bits.append(f"ลิงก์ {len(links)} รายการ")
            raw_parts.append(" / ".join(bits) if bits else topic)
        raw_text = "\n\n---\n\n".join(raw_parts)

        try:
            pkg = await asyncio.to_thread(
                generate_cep_package,
                topic,
                speaker_name,
                role,
                source_type,
                raw_text,
                ref_images,
                links,
            )
            archive_id, _, poster_path, year, month = await asyncio.to_thread(
                save_archive,
                topic,
                speaker_name,
                role,
                source_type,
                raw_text,
                pkg["summary"],
                pkg["hooks"],
                ref_images,
                links,
                pkg["poster_bytes"],
            )

            out_ch = bot.get_channel(CEP_OUTPUT_CHANNEL_ID) or await bot.fetch_channel(CEP_OUTPUT_CHANNEL_ID)
            links_section = "\n".join(f"- {u}" for u in links[:10]) if links else "-"
            message_text = (
                f"CEP #{archive_id}: {topic}\n"
                f"ผู้พูด: {speaker_name or '-'} / ตำแหน่ง: {role or '-'} / ที่มา: {source_type or '-'}\n"
                f"รอบ: {year}-{month:02d} | รูป: {len(ref_images)} รูป | ลิงก์: {len(links)} ลิงก์\n\n"
                f"สรุป:\n{pkg['summary']}\n\n"
                f"ฮุคชวนดู 3 ข้อ:\n{pkg['hooks']}\n\n"
                f"ลิงก์ที่บันทึก:\n{links_section}"
            )
            await out_ch.send(clean_discord_text(message_text, 1900))

            slug = slugify(topic)
            if poster_path and os.path.isfile(poster_path):
                poster_file = discord.File(poster_path, filename=f"{slug}_poster.png")
                await out_ch.send(content=f"โปสเตอร์ CEP #{archive_id}", file=poster_file)

            user_queues[self.uid] = []
            user_image_queues[self.uid] = []
            user_link_queues[self.uid] = []
            note = " (ข้ามรูปภาพชั่วคราวเพราะโควตา/โหลด)" if pkg["img_error"] else ""
            await interaction.followup.send(
                clean_discord_text(f"ส่งผลลัพธ์เข้า #cep-output แล้ว (#{archive_id} | {year}-{month:02d}){note}", 1800)
            )

        except Exception as e:
            err_text = clean_discord_text(str(e), 1700)
            await interaction.followup.send(f"ประมวลผลไม่สำเร็จ: {err_text}")

    @discord.ui.button(label="ล้างคิว", style=discord.ButtonStyle.danger)
    async def clear_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if interaction.user.id != self.uid:
            await interaction.response.send_message("เฉพาะผู้สั่งคิวนี้เท่านั้นที่กดได้ครับ", ephemeral=True)
            return
        user_queues[self.uid] = []
        user_image_queues[self.uid] = []
        user_link_queues[self.uid] = []
        user_meta[self.uid] = {"topic": "CEP Batch", "name": "", "role": "", "source": ""}
        await interaction.response.send_message("ล้างคิว รูปภาพ ลิงก์ และข้อมูลเรียบร้อยแล้วครับ", ephemeral=True)


@bot.event
async def on_ready():
    init_db()
    print(f"Logged in as {bot.user} | inbox={CEP_INBOX_CHANNEL_ID} | output={CEP_OUTPUT_CHANNEL_ID}")


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    if message.channel.id == CEP_INBOX_CHANNEL_ID and not message.content.strip().startswith("!"):
        handled = False
        if message.attachments:
            imgs = [att for att in message.attachments if is_image_attachment(att)]
            if imgs:
                q_img = user_image_queues.setdefault(message.author.id, [])
                for att in imgs:
                    data = await att.read()
                    q_img.append((att.filename or "image.png", data))
                await message.reply(f"เก็บรูปเข้าคิวรอ Approve แล้ว ({len(imgs)} รูปใหม่ | รวม {len(q_img)} รูป)")
                handled = True

        urls = URL_RE.findall(message.content or "")
        if urls:
            added = add_links_for_user(message.author.id, urls)
            total = len(user_link_queues.get(message.author.id) or [])
            await message.reply(f"เก็บลิงก์เข้าคิวรอ Approve แล้ว ({added} ลิงก์ใหม่ | รวม {total} ลิงก์)")
            handled = True

        if handled:
            return

    await bot.process_commands(message)


@bot.command(name="link")
async def cmd_link(ctx: commands.Context, *, url_text: str = ""):
    if ctx.channel.id != CEP_INBOX_CHANNEL_ID:
        return
    urls = URL_RE.findall(url_text) or ([url_text.strip()] if url_text.strip() else [])
    if not urls:
        await ctx.reply("พิมพ์ลิงก์หลังคำสั่ง `!link` ด้วยครับ เช่น `!link https://...`")
        return
    added = add_links_for_user(ctx.author.id, urls)
    total = len(user_link_queues.get(ctx.author.id) or [])
    await ctx.reply(f"เก็บลิงก์เข้าคิวแล้ว ({added} ลิงก์ใหม่ | รวม {total} ลิงก์)")


@bot.command(name="links")
async def cmd_links(ctx: commands.Context):
    if ctx.channel.id != CEP_INBOX_CHANNEL_ID:
        return
    q = user_link_queues.get(ctx.author.id) or []
    if not q:
        await ctx.reply("ยังไม่มีลิงก์ในคิวครับ")
        return
    body = "\n".join(f"{i + 1}. {u}" for i, u in enumerate(q[:10]))
    await ctx.reply(clean_discord_text(f"คิวลิงก์ ({len(q)} รายการ):\n{body}", 1850))


@bot.command(name="clearlinks")
async def cmd_clearlinks(ctx: commands.Context):
    if ctx.channel.id != CEP_INBOX_CHANNEL_ID:
        return
    user_link_queues[ctx.author.id] = []
    await ctx.reply("ล้างคิวลิงก์เรียบร้อยแล้วครับ")


@bot.command(name="img")
async def cmd_img(ctx: commands.Context):
    if ctx.channel.id != CEP_INBOX_CHANNEL_ID:
        return
    imgs = [att for att in ctx.message.attachments if is_image_attachment(att)]
    if not imgs:
        await ctx.reply("แนบรูปภาพ (.png, .jpg, .webp) หลังคำสั่ง !img ด้วยครับ")
        return
    q_img = user_image_queues.setdefault(ctx.author.id, [])
    for att in imgs:
        data = await att.read()
        q_img.append((att.filename or "image.png", data))
    await ctx.reply(f"เก็บรูปเข้าคิวแล้ว (รวม {len(q_img)} รูป)")


@bot.command(name="imgs")
async def cmd_imgs(ctx: commands.Context):
    if ctx.channel.id != CEP_INBOX_CHANNEL_ID:
        return
    q_img = user_image_queues.get(ctx.author.id) or []
    names = ", ".join(name for name, _ in q_img[:10]) or "-"
    await ctx.reply(clean_discord_text(f"คิวรูปปัจจุบัน: {len(q_img)} รูป ({names})", 1800))


@bot.command(name="add")
async def cmd_add(ctx: commands.Context, *, text: str = ""):
    if ctx.channel.id != CEP_INBOX_CHANNEL_ID:
        return
    chunks = []
    urls = URL_RE.findall(text)
    if urls:
        add_links_for_user(ctx.author.id, urls)
    if text.strip():
        chunks.append(text.strip())
    imgs_added = 0
    for att in ctx.message.attachments:
        if is_image_attachment(att):
            data = await att.read()
            user_image_queues.setdefault(ctx.author.id, []).append((att.filename or "image.png", data))
            imgs_added += 1
        else:
            data = await att.read()
            chunks.append(data.decode("utf-8", errors="ignore"))
    if not chunks and imgs_added == 0 and not urls:
        await ctx.reply("แนบไฟล์ .txt, รูปภาพ, ลิงก์ หรือพิมพ์ข้อความหลัง !add ด้วยครับ")
        return
    q = user_queues.setdefault(ctx.author.id, [])
    q.extend(chunks)
    img_count = len(user_image_queues.get(ctx.author.id) or [])
    link_count = len(user_link_queues.get(ctx.author.id) or [])
    await ctx.reply(f"รับเข้าคิวแล้ว (ข้อความ {len(q)} | รูป {img_count} | ลิงก์ {link_count})")


@bot.command(name="topic")
async def cmd_topic(ctx: commands.Context, *, value: str):
    if ctx.channel.id != CEP_INBOX_CHANNEL_ID:
        return
    cleaned = clean_discord_text(value, 120)
    get_meta(ctx.author.id)["topic"] = cleaned
    await ctx.reply(f"ตั้งหัวข้อ: {cleaned}")


@bot.command(name="name")
async def cmd_name(ctx: commands.Context, *, value: str):
    if ctx.channel.id != CEP_INBOX_CHANNEL_ID:
        return
    cleaned = clean_discord_text(value, 80)
    get_meta(ctx.author.id)["name"] = cleaned
    await ctx.reply(f"ตั้งชื่อผู้พูด: {cleaned}")


@bot.command(name="role")
async def cmd_role(ctx: commands.Context, *, value: str = ""):
    if ctx.channel.id != CEP_INBOX_CHANNEL_ID:
        return
    if value.strip():
        cleaned = clean_discord_text(value, 80)
        get_meta(ctx.author.id)["role"] = cleaned
        await ctx.reply(f"ตั้งตำแหน่ง: {cleaned}")
        return
    await ctx.reply(
        "เลือกตำแหน่งจากรายการด้านล่าง (หรือพิมพ์ `!role ชื่อตำแหน่ง` เองได้):",
        view=RoleSelectView(ctx.author.id),
    )


@bot.command(name="source")
async def cmd_source(ctx: commands.Context, *, value: str = ""):
    if ctx.channel.id != CEP_INBOX_CHANNEL_ID:
        return
    cleaned = value.strip().lower()
    if cleaned in SOURCE_CHOICES:
        get_meta(ctx.author.id)["source"] = cleaned
        await ctx.reply(f"ตั้งแหล่งที่มา: {cleaned}")
        return
    await ctx.reply(
        "เลือกแหล่งที่มาของงานจากรายการด้านล่าง:",
        view=SourceSelectView(ctx.author.id),
    )


@bot.command(name="approve")
async def cmd_approve(ctx: commands.Context):
    if ctx.channel.id != CEP_INBOX_CHANNEL_ID:
        return
    meta = get_meta(ctx.author.id)
    count = len(user_queues.get(ctx.author.id) or [])
    img_count = len(user_image_queues.get(ctx.author.id) or [])
    link_count = len(user_link_queues.get(ctx.author.id) or [])
    topic = clean_discord_text((meta.get("topic") or "").strip() or "CEP Batch", 120)
    name = clean_discord_text((meta.get("name") or "").strip() or "-", 80)
    role = clean_discord_text((meta.get("role") or "").strip() or "-", 80)
    source_type = clean_discord_text((meta.get("source") or "").strip() or "-", 30)
    summary_line = (
        f"{topic} / {name} ({role}) [{source_type}] - คิว {count} | รูป {img_count} | ลิงก์ {link_count} (กด Approve ได้เลย)"
    )
    await ctx.reply(clean_discord_text(summary_line, 1800), view=ApproveView(ctx.author.id))


@bot.command(name="monthly_stats")
async def cmd_monthly_stats(ctx: commands.Context, year_arg: Optional[int] = None):
    rows = await asyncio.to_thread(get_monthly_summary, year_arg)
    if not rows:
        label = f"ปี {year_arg}" if year_arg else "ทั้งหมด"
        await ctx.reply(f"ยังไม่มีข้อมูลสรุปรายเดือนสำหรับ {label}")
        return

    header = f"สรุปจำนวนคลิป/ชุดรายเดือน ({year_arg if year_arg else 'ทุกปี'}):"
    lines = [header]
    total_all = 0
    for yr, mo, total_cnt, cep_c, beyond_c, center_c, begin_c, unspec_c in rows:
        total_all += int(total_cnt or 0)
        ym = f"{yr}-{int(mo):02d}" if yr and mo else "ไม่ระบุเดือน"
        lines.append(
            f"- {ym}: รวม {total_cnt} คลิป (cep={cep_c}, beyond={beyond_c}, center={center_c}, begin={begin_c}, ไม่ระบุ={unspec_c})"
        )
    lines.append(f"รวมทั้งหมด: {total_all} คลิป")
    await send_chunked_reply(ctx, "\n".join(lines))


@bot.command(name="find")
async def cmd_find(ctx: commands.Context, *, keyword: str):
    rows = await asyncio.to_thread(search_archive, keyword, 5)
    if not rows:
        await ctx.reply(f"ไม่พบประวัติที่ตรงกับ {clean_discord_text(keyword, 80)}")
        return
    lines = [
        f"#{r[0]} / {r[1]} / {r[2] or '-'} ({r[3] or '-'}) [{r[4] or '-'}] ({r[5]}-{int(r[6] or 0):02d})"
        for r in rows
    ]
    await ctx.reply(clean_discord_text("\n".join(lines), 1900))


@bot.command(name="name_find")
async def cmd_name_find(ctx: commands.Context, *, name_query: str):
    rows = await asyncio.to_thread(search_by_name, name_query, 10)
    key = clean_discord_text(name_query, 80)
    if not rows:
        await ctx.reply(f"ไม่พบข้อมูลของชื่อ: {key}")
        return

    parts = [f"ข้อมูลทั้งหมดของชื่อ: {key} (พบ {len(rows)} ชุด)"]
    for bid, topic, spk, role, src_type, yr, mo, summary, created_at, img_cnt, links_txt, has_poster in rows:
        links_one_line = " | ".join(u.strip() for u in (links_txt or "").splitlines() if u.strip()) or "-"
        poster_tag = "มีโปสเตอร์" if has_poster else "ไม่มีโปสเตอร์"
        ym = f"{yr}-{int(mo):02d}" if yr and mo else str(created_at)
        parts.append(
            f"\n#{bid} / {clean_discord_text(topic or '-', 80)}\n"
            f"ผู้พูด: {clean_discord_text(spk or '-', 60)} / ตำแหน่ง: {clean_discord_text(role or '-', 60)} / ที่มา: {src_type or '-'} / รอบ: {ym}\n"
            f"รูป: {img_cnt} / {poster_tag} / ลิงก์: {clean_discord_text(links_one_line, 240)}\n"
            f"สรุป: {clean_discord_text(summary or '-', 240)}"
        )
    parts.append("\nพิมพ์ `!batch <id>` เพื่อดึงรูปเก่า โปสเตอร์ และสรุปเต็มของหัวข้อนั้น")
    await send_chunked_reply(ctx, "\n".join(parts))


@bot.command(name="name_topic")
async def cmd_name_topic(ctx: commands.Context, name_query: str, *, topic_query: str):
    rows = await asyncio.to_thread(search_by_name_and_topic, name_query, topic_query, 10)
    if not rows:
        await ctx.reply(
            f"ไม่พบชุดของ {clean_discord_text(name_query, 50)} ที่ตรงกับหัวข้อ {clean_discord_text(topic_query, 80)}"
        )
        return
    lines = [f"ชุดของ {name_query} | หัวข้อ ~ {topic_query}:"]
    for bid, topic, spk, role, src_type, yr, mo, created_at in rows:
        ym = f"{yr}-{int(mo):02d}" if yr and mo else str(created_at)
        lines.append(
            f"- #{bid} : {clean_discord_text(topic or '-', 80)} ({spk or '-'} / {role or '-'} / {src_type or '-'}) [{ym}]"
        )
    lines.append("พิมพ์ `!batch <id>` เพื่อดึงรูปเก่า โปสเตอร์ และสรุปเต็มของหัวข้อนั้น")
    await send_chunked_reply(ctx, "\n".join(lines))


@bot.command(name="role_find")
async def cmd_role_find(ctx: commands.Context, *, role_query: str):
    rows = await asyncio.to_thread(search_by_role, role_query, 10)
    key = clean_discord_text(role_query, 80)
    if not rows:
        await ctx.reply(f"ไม่พบข้อมูลที่เกี่ยวกับตำแหน่ง: {key}")
        return

    speakers = sorted({(r[2] or "-").strip() for r in rows if (r[2] or "").strip()})
    parts = [
        f"ข้อมูลที่เกี่ยวกับตำแหน่ง: {key} (พบ {len(rows)} ชุด)",
        f"ผู้พูดที่เกี่ยวข้อง: {', '.join(speakers[:12]) or '-'}",
    ]
    for bid, topic, spk, role, src_type, yr, mo, summary, created_at, img_cnt, link_cnt in rows:
        ym = f"{yr}-{int(mo):02d}" if yr and mo else str(created_at)
        parts.append(
            f"\n#{bid} / {clean_discord_text(spk or '-', 50)} ({clean_discord_text(role or '-', 50)}) [{src_type or '-'}] - {clean_discord_text(topic or '-', 70)}\n"
            f"รอบ: {ym} / รูป: {img_cnt} / ลิงก์: {link_cnt}\n"
            f"สรุป: {clean_discord_text(summary or '-', 180)}"
        )
    await send_chunked_reply(ctx, "\n".join(parts))


@bot.command(name="topic_find")
async def cmd_topic_find(ctx: commands.Context, *, topic_query: str):
    rows = await asyncio.to_thread(search_by_topic, topic_query, 10)
    key = clean_discord_text(topic_query, 80)
    if not rows:
        await ctx.reply(f"ไม่พบหัวข้อที่ตรงกับบางส่วนของ: {key}")
        return

    parts = [f"ค้นหาหัวข้อ (บางส่วนได้): {key} (พบ {len(rows)} ชุด)"]
    for bid, topic, spk, role, src_type, yr, mo, summary, created_at, img_cnt, links_txt in rows:
        links_one_line = " | ".join(u.strip() for u in (links_txt or "").splitlines() if u.strip()) or "-"
        ym = f"{yr}-{int(mo):02d}" if yr and mo else str(created_at)
        parts.append(
            f"\n#{bid} / {clean_discord_text(topic or '-', 80)}\n"
            f"ผู้พูด: {clean_discord_text(spk or '-', 60)} / ตำแหน่ง: {clean_discord_text(role or '-', 60)} / ที่มา: {src_type or '-'} / รอบ: {ym}\n"
            f"รูป: {img_cnt} / ลิงก์: {clean_discord_text(links_one_line, 240)}\n"
            f"สรุป: {clean_discord_text(summary or '-', 240)}"
        )
    await send_chunked_reply(ctx, "\n".join(parts))


@bot.command(name="batch")
async def cmd_batch(ctx: commands.Context, batch_id: int):
    batch, img_paths, links = await asyncio.to_thread(get_batch_detail, batch_id)
    if not batch:
        await ctx.reply(f"ไม่พบ Batch #{batch_id}")
        return

    bid, topic, spk, role, src_type, yr, mo, summary, hooks, poster_path, created_at = batch
    ym = f"{yr}-{int(mo):02d}" if yr and mo else str(created_at)
    links_txt = "\n".join(f"- {u}" for u in links) if links else "-"
    msg = (
        f"Batch #{bid}: {clean_discord_text(topic or '-', 120)}\n"
        f"ผู้พูด: {spk or '-'} / ตำแหน่ง: {role or '-'} / ที่มา: {src_type or '-'} / รอบ: {ym}\n\n"
        f"สรุป:\n{clean_discord_text(summary or '-', 1100)}\n\n"
        f"ฮุค:\n{clean_discord_text(hooks or '-', 500)}\n\n"
        f"ลิงก์:\n{clean_discord_text(links_txt, 500)}"
    )
    await send_chunked_reply(ctx, msg)

    files = []
    if poster_path and os.path.isfile(poster_path):
        files.append(discord.File(poster_path, filename=f"batch_{bid}_poster.png"))
    for idx, p in enumerate(img_paths[:4]):
        if os.path.isfile(p):
            ext = os.path.splitext(p)[1] or ".png"
            files.append(discord.File(p, filename=f"batch_{bid}_ref_{idx + 1}{ext}"))
    if files:
        await ctx.reply(content=f"ไฟล์ที่เก็บไว้ของ Batch #{bid}", files=files[:5])
    else:
        await ctx.reply(f"Batch #{bid} ยังไม่มีไฟล์รูปหรือโปสเตอร์ที่บันทึกไว้ในดิสก์ครับ")


if __name__ == "__main__":
    bot.run(DISCORD_BOT_TOKEN)
