import asyncio
import io
import json
import os
import re
import sqlite3
import time
from typing import Optional

import discord
from discord.ext import commands
from google import genai
from google.genai import types

DISCORD_BOT_TOKEN = os.environ["DISCORD_BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

CEP_INBOX_CHANNEL_ID = int(os.environ.get("CEP_INBOX_CHANNEL_ID", "1586970844133982290"))
CEP_OUTPUT_CHANNEL_ID = int(os.environ.get("CEP_OUTPUT_CHANNEL_ID", "1587033994304946216"))

TEXT_MODEL = os.environ.get("CEP_TEXT_MODEL", "gemini-3.5-flash-lite").strip()
IMAGE_MODEL = os.environ.get("CEP_IMAGE_MODEL", "gemini-2.5-flash-image").strip()
DB_PATH = os.environ.get("CEP_DB_PATH", "data/cep_archive.db").strip()

MAX_INPUT_CHARS = 35000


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
    parent = os.path.dirname(DB_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cep_batches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT,
                speaker_name TEXT,
                role TEXT,
                raw_text TEXT,
                summary TEXT,
                hooks TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def save_archive(topic: str, speaker_name: str, role: str, raw_text: str, summary: str, hooks: str) -> int:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO cep_batches (topic, speaker_name, role, raw_text, summary, hooks)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (topic, speaker_name, role, raw_text[:MAX_INPUT_CHARS], summary, hooks),
        )
        conn.commit()
        return int(cur.lastrowid)


def search_archive(keyword: str, limit: int = 5):
    init_db()
    pattern = f"%{keyword.strip()}%"
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT id, topic, speaker_name, role, summary, created_at
            FROM cep_batches
            WHERE topic LIKE ? OR speaker_name LIKE ? OR raw_text LIKE ? OR summary LIKE ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (pattern, pattern, pattern, pattern, limit),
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


def generate_cep_package(topic: str, speaker_name: str, role: str, raw_text: str) -> dict:
    client = genai.Client(api_key=GEMINI_API_KEY)
    clipped = (raw_text or "")[:MAX_INPUT_CHARS]

    prompt = f"""
คุณเป็นผู้ช่วยสรุปคอนเทนต์ CEP ของทีม Amway / Nutrilite โทนทันสมัย อ่านง่าย
ใช้ภาษาไทยล้วนเท่านั้น ห้ามปนภาษาอื่นหรือสัญลักษณ์ตาราง ASCII เช่น :-| และห้ามเว้นวรรคยาวซ้อนกัน
หัวข้อ: {topic or "CEP Batch"}
ผู้พูด/ชื่อเล่น: {speaker_name or "-"}
ตำแหน่ง: {role or "-"}

เนื้อหาต้นฉบับ:
{clipped}

ตอบเป็น JSON เท่านั้น (ไม่ต้องมี ```json) โดยมีคีย์ดังนี้:
{{
  "summary": "สรุปประเด็นสำคัญเป็นข้อๆ สั้น กระชับ ไม่เกิน 900 ตัวอักษร",
  "hooks": ["ฮุคข้อ 1", "ฮุคข้อ 2", "ฮุคข้อ 3"],
  "slide_title": "หัวข้อสไลด์",
  "slide_bullets": ["จุดที่ 1", "จุดที่ 2", "จุดที่ 3", "จุดที่ 4"]
}}
"""

    def _text_call():
        return client.models.generate_content(model=TEXT_MODEL, contents=prompt)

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
            "slide_title": topic or "CEP Summary",
            "slide_bullets": [line.strip("-• ") for line in raw_out.splitlines() if line.strip()][:4]
            or ["ดูรายละเอียดในสรุป"],
        }

    poster_bytes: Optional[bytes] = None
    img_error: Optional[str] = None
    img_prompt = (
        f"Clean modern social media promo poster for '{topic or 'CEP Update'}' "
        f"({speaker_name or ''} {role or ''}), minimalist blue and gold corporate aesthetic, "
        f"no clutter, high contrast."
    )

    def _img_call():
        return client.models.generate_content(
            model=IMAGE_MODEL,
            contents=img_prompt,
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

    slide_title = clean_discord_text(str(data.get("slide_title") or topic), 120)
    bullets_raw = [clean_discord_text(str(b), 200) for b in (data.get("slide_bullets") or []) if str(b).strip()]
    hooks_raw = [clean_discord_text(str(h), 200) for h in (data.get("hooks") or []) if str(h).strip()]
    if not hooks_raw:
        hooks_raw = ["เปิดคลิปนี้ก่อนตัดสินใจ", "สรุปจุดสำคัญที่หลายคนพลาด", "เก็บคีย์นี้ไปใช้ต่อได้ทันที"]

    bullets_html = "".join(f"<li>{b}</li>" for b in (bullets_raw or ["ดูรายละเอียดในสรุป"]))
    hooks_html = "".join(f"<li>{h}</li>" for h in hooks_raw)
    slide_html = f"""<!doctype html>
<html lang="th">
<head>
<meta charset="utf-8">
<title>{slide_title}</title>
<style>
  body {{ font-family: sans-serif; background: #0f172a; color: #f8fafc; padding: 40px; }}
  .card {{ max-width: 900px; margin: 0 auto; background: #1e293b; border-radius: 16px; padding: 32px; }}
  h1 {{ color: #38bdf8; margin-top: 0; }}
  .meta {{ color: #94a3b8; margin-bottom: 24px; }}
  h2 {{ color: #fbbf24; font-size: 20px; }}
</style>
</head>
<body>
  <div class="card">
    <h1>{slide_title}</h1>
    <div class="meta">ผู้พูด: {clean_discord_text(speaker_name or '-', 80)} | ตำแหน่ง: {clean_discord_text(role or '-', 80)}</div>
    <h2>ประเด็นสำคัญ</h2>
    <ul>{bullets_html}</ul>
    <h2>ฮุคชวนดู</h2>
    <ol>{hooks_html}</ol>
  </div>
</body>
</html>
"""

    summary_clean = clean_discord_text(str(data.get("summary") or ""), 1200) or "ไม่มีสรุปเพิ่มเติม"
    hooks_text = "\n".join(f"{i + 1}. {h}" for i, h in enumerate(hooks_raw[:3]))
    return {
        "summary": summary_clean,
        "hooks": hooks_text,
        "poster_bytes": poster_bytes,
        "img_error": img_error,
        "slide_html": slide_html,
    }


intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)

user_queues: dict[int, list[str]] = {}
user_meta: dict[int, dict[str, str]] = {}


def get_meta(uid: int) -> dict[str, str]:
    return user_meta.setdefault(uid, {"topic": "CEP Batch", "name": "", "role": ""})


def has_any_input(uid: int) -> bool:
    meta = get_meta(uid)
    queue = user_queues.get(uid) or []
    has_topic = bool((meta.get("topic") or "").strip()) and (meta.get("topic") != "CEP Batch")
    has_name = bool((meta.get("name") or "").strip())
    has_role = bool((meta.get("role") or "").strip())
    return bool(queue or has_topic or has_name or has_role)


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
        queue = user_queues.get(self.uid) or []

        topic = clean_discord_text((meta.get("topic") or "").strip() or "CEP Batch", 120)
        speaker_name = clean_discord_text((meta.get("name") or "").strip(), 80)
        role = clean_discord_text((meta.get("role") or "").strip(), 80)

        raw_parts = list(queue)
        if not raw_parts:
            bits = [x for x in [topic if topic != "CEP Batch" else "", speaker_name, role] if x]
            raw_parts.append(" / ".join(bits) if bits else topic)
        raw_text = "\n\n---\n\n".join(raw_parts)

        try:
            pkg = await asyncio.to_thread(
                generate_cep_package,
                topic,
                speaker_name,
                role,
                raw_text,
            )
            archive_id = await asyncio.to_thread(
                save_archive,
                topic,
                speaker_name,
                role,
                raw_text,
                pkg["summary"],
                pkg["hooks"],
            )

            out_ch = bot.get_channel(CEP_OUTPUT_CHANNEL_ID) or await bot.fetch_channel(CEP_OUTPUT_CHANNEL_ID)
            message_text = (
                f"CEP #{archive_id}: {topic}\n"
                f"ผู้พูด: {speaker_name or '-'} / ตำแหน่ง: {role or '-'}\n\n"
                f"สรุป:\n{pkg['summary']}\n\n"
                f"ฮุคชวนดู 3 ข้อ:\n{pkg['hooks']}"
            )
            await out_ch.send(clean_discord_text(message_text, 1900))

            slug = slugify(topic)
            files = [discord.File(io.BytesIO(pkg["slide_html"].encode("utf-8")), filename=f"{slug}_slides.html")]
            if pkg["poster_bytes"]:
                files.insert(0, discord.File(io.BytesIO(pkg["poster_bytes"]), filename=f"{slug}_poster.png"))
            await out_ch.send(files=files)

            user_queues[self.uid] = []
            note = " (ข้ามรูปภาพชั่วคราวเพราะโควตา/โหลด)" if pkg["img_error"] else ""
            await interaction.followup.send(clean_discord_text(f"ส่งผลลัพธ์เข้า #cep-output แล้ว (#{archive_id}){note}", 1800))

        except Exception as e:
            err_text = clean_discord_text(str(e), 1700)
            await interaction.followup.send(f"ประมวลผลไม่สำเร็จ: {err_text}")

    @discord.ui.button(label="ล้างคิว", style=discord.ButtonStyle.danger)
    async def clear_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if interaction.user.id != self.uid:
            await interaction.response.send_message("เฉพาะผู้สั่งคิวนี้เท่านั้นที่กดได้ครับ", ephemeral=True)
            return
        user_queues[self.uid] = []
        user_meta[self.uid] = {"topic": "CEP Batch", "name": "", "role": ""}
        await interaction.response.send_message("ล้างคิวและข้อมูลเรียบร้อยแล้วครับ", ephemeral=True)


@bot.event
async def on_ready():
    init_db()
    print(f"Logged in as {bot.user} | inbox={CEP_INBOX_CHANNEL_ID} | output={CEP_OUTPUT_CHANNEL_ID}")


@bot.command(name="add")
async def cmd_add(ctx: commands.Context, *, text: str = ""):
    if ctx.channel.id != CEP_INBOX_CHANNEL_ID:
        return
    chunks = []
    if text.strip():
        chunks.append(text.strip())
    for att in ctx.message.attachments:
        data = await att.read()
        chunks.append(data.decode("utf-8", errors="ignore"))
    if not chunks:
        await ctx.reply("แนบไฟล์ .txt หรือพิมพ์ข้อความหลัง !add ด้วยครับ")
        return
    q = user_queues.setdefault(ctx.author.id, [])
    q.extend(chunks)
    await ctx.reply(f"รับเข้าคิวแล้ว ({len(q)} รายการ | CEP Batch)")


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
async def cmd_role(ctx: commands.Context, *, value: str):
    if ctx.channel.id != CEP_INBOX_CHANNEL_ID:
        return
    cleaned = clean_discord_text(value, 80)
    get_meta(ctx.author.id)["role"] = cleaned
    await ctx.reply(f"ตั้งตำแหน่ง: {cleaned}")


@bot.command(name="approve")
async def cmd_approve(ctx: commands.Context):
    if ctx.channel.id != CEP_INBOX_CHANNEL_ID:
        return
    meta = get_meta(ctx.author.id)
    count = len(user_queues.get(ctx.author.id) or [])
    topic = clean_discord_text((meta.get("topic") or "").strip() or "CEP Batch", 120)
    name = clean_discord_text((meta.get("name") or "").strip() or "-", 80)
    role = clean_discord_text((meta.get("role") or "").strip() or "-", 80)
    mode_note = " (พร้อมประมวลผล)" if has_any_input(ctx.author.id) else " (โหมดค่าเริ่มต้น - กด Approve ได้เลย)"
    summary_line = f"{topic} / {name} ({role}) - คิว {count} รายการ{mode_note}"
    await ctx.reply(clean_discord_text(summary_line, 1800), view=ApproveView(ctx.author.id))


@bot.command(name="find")
async def cmd_find(ctx: commands.Context, *, keyword: str):
    rows = await asyncio.to_thread(search_archive, keyword, 5)
    if not rows:
        await ctx.reply(f"ไม่พบประวัติที่ตรงกับ {clean_discord_text(keyword, 80)}")
        return
    lines = [f"#{r[0]} / {r[1]} / {r[2] or '-'} ({r[3] or '-'}) [{r[5]}]" for r in rows]
    await ctx.reply(clean_discord_text("\n".join(lines), 1900))


if __name__ == "__main__":
    bot.run(DISCORD_BOT_TOKEN)
