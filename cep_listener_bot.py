import io
import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
import discord
from google import genai
from google.genai import types

DISCORD_BOT_TOKEN = os.environ["DISCORD_BOT_TOKEN"].strip()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()

INBOX_CHANNEL_ID = int(os.environ.get("CEP_INBOX_CHANNEL_ID", "1586970844133982290"))
OUTPUT_CHANNEL_ID = int(os.environ.get("CEP_OUTPUT_CHANNEL_ID", "1587033994304946216"))
DB_PATH = os.environ.get("CEP_DB_PATH", "data/cep_archive.db")

TEXT_MODEL = os.environ.get("CEP_TEXT_MODEL", "gemini-3.5-flash-lite")
IMAGE_MODEL = os.environ.get("CEP_IMAGE_MODEL", "gemini-2.5-flash-image")

intents = discord.Intents.default()
intents.message_content = True
client = discord.Client(intents=intents)
genai_client = genai.Client(api_key=GEMINI_API_KEY)


@dataclass
class BatchQueue:
    texts: list[str] = field(default_factory=list)
    topic: str = "CEP Batch"
    nickname: str = ""
    role: str = ""
    processing: bool = False


queues: dict[int, BatchQueue] = {}


def get_queue(channel_id: int) -> BatchQueue:
    if channel_id not in queues:
        queues[channel_id] = BatchQueue()
    return queues[channel_id]


def build_speakers(q: BatchQueue) -> list[dict]:
    if q.nickname or q.role:
        return [{"nickname": q.nickname.strip(), "role": q.role.strip()}]
    return []


def init_db():
    db_dir = os.path.dirname(DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cep_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT NOT NULL,
            speakers_json TEXT NOT NULL,
            summary TEXT NOT NULL,
            hooks_json TEXT NOT NULL,
            slide_html TEXT NOT NULL,
            poster_png BLOB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    conn.close()


def save_record(topic, speakers, summary, hooks, slide_html, poster_png):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO cep_records (topic, speakers_json, summary, hooks_json, slide_html, poster_png)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            topic,
            json.dumps(speakers, ensure_ascii=False),
            summary,
            json.dumps(hooks, ensure_ascii=False),
            slide_html,
            poster_png,
        ),
    )
    conn.commit()
    conn.close()


def search_records(keyword: str):
    like = f"%{keyword.strip()}%"
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        """
        SELECT id, topic, speakers_json, summary, hooks_json, slide_html, poster_png, created_at
        FROM cep_records
        WHERE topic LIKE ? OR speakers_json LIKE ? OR summary LIKE ?
        ORDER BY id DESC
        LIMIT 5
        """,
        (like, like, like),
    ).fetchall()
    conn.close()
    return rows


def split_chunks(text: str, limit: int = 1900):
    return [text[i : i + limit] for i in range(0, len(text), limit)]


def format_speakers(speakers: list[dict]) -> str:
    items = [
        f"{s.get('nickname', '').strip()} ({s.get('role', '').strip()})".strip(" ()")
        for s in speakers
        if (s.get("nickname") or s.get("role"))
    ]
    return ", ".join(items) if items else "-"


def build_slides_html(title: str, speakers: list, summary: str, hooks: list) -> str:
    speaker_line = format_speakers(speakers)
    hooks_html = "".join(f"<li>{h}</li>" for h in hooks)
    safe_summary = (
        summary.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br>")
    )
    return f"""<!doctype html>
<html lang="th">
<head><meta charset="utf-8" /><title>{title}</title></head>
<body style="font-family:system-ui,sans-serif;background:#0f172a;color:#f8fafc;padding:32px;">
  <div style="max-width:900px;margin:0 auto;background:#1e293b;padding:28px;border-radius:16px;">
    <h1 style="color:#fbbf24;">{title}</h1>
    <p style="color:#94a3b8;">ชื่อเล่น / ตำแหน่ง: {speaker_line}</p>
    <div>{safe_summary}</div>
    <h3 style="color:#fbbf24;">ฮุค 3 ข้อ (Gen Z)</h3>
    <ul>{hooks_html}</ul>
  </div>
</body></html>"""


def generate_poster_bytes(topic: str, summary: str, hooks: list[str]) -> bytes:
    hook_line = hooks[0] if hooks else topic
    prompt = (
        f"Vertical editorial skincare poster (3:4) for {topic}, "
        f"dark charcoal and warm champagne gold lighting with subtle diamond shimmer and botanical leaf accents, "
        f"bold headline at top '{hook_line[:48]}', concise summary points from '{summary[:120]}', "
        f"flat front-facing layout, no call-to-action or promotional CTA text."
    )
    img_resp = genai_client.models.generate_content(
        model=IMAGE_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
    )
    for part in img_resp.candidates[0].content.parts:
        if getattr(part, "inline_data", None) and part.inline_data.data:
            return part.inline_data.data
    raise RuntimeError("ไม่พบข้อมูลภาพโปสเตอร์จาก Gemini")


async def extract_text_from_message(message: discord.Message, prefix_to_strip: str = "") -> str:
    parts = []
    body = message.content.strip()
    if prefix_to_strip and body.startswith(prefix_to_strip):
        body = body.removeprefix(prefix_to_strip).strip()
    if body:
        parts.append(body)

    for att in message.attachments:
        if att.filename.lower().endswith((".txt", ".md")):
            parts.append((await att.read()).decode("utf-8", errors="ignore"))

    if not parts and message.reference and message.reference.resolved:
        ref = message.reference.resolved
        if isinstance(ref, discord.Message) and ref.content:
            parts.append(ref.content)

    return "\n".join(p.strip() for p in parts if p.strip())


async def resolve_output_channel(source_channel: discord.abc.Messageable) -> discord.abc.Messageable:
    if OUTPUT_CHANNEL_ID:
        ch = client.get_channel(OUTPUT_CHANNEL_ID) or await client.fetch_channel(OUTPUT_CHANNEL_ID)
        if ch:
            return ch
    return source_channel


class ApproveBatchView(discord.ui.View):
    def __init__(self, channel_id: int, anchor_message: discord.Message):
        super().__init__(timeout=None)
        self.channel_id = channel_id
        self.anchor_message = anchor_message

    @discord.ui.button(label="Approve & ประมวลผลทั้งหมด", style=discord.ButtonStyle.success)
    async def approve(self, interaction: discord.Interaction, button: discord.ui.Button):
        q = get_queue(self.channel_id)
        if q.processing:
            await interaction.response.send_message("กำลังประมวลผลชุดก่อนหน้าอยู่ครับ", ephemeral=True)
            return
        if not q.texts:
            await interaction.response.send_message("ไม่มีเท็กซ์ในคิวครับ", ephemeral=True)
            return

        q.processing = True
        for child in self.children:
            child.disabled = True
        await interaction.response.edit_message(
            content=f"กำลังประมวลผล **{q.topic}** ({len(q.texts)} เท็กซ์) — ล็อกคิวรับชุดใหม่ชั่วคราว...",
            view=self,
        )

        output_ch = await resolve_output_channel(self.anchor_message.channel)

        try:
            combined_text = "\n\n---\n\n".join(
                f"[เท็กซ์ที่ {i + 1}]\n{t}" for i, t in enumerate(q.texts)
            )
            preset_speakers = build_speakers(q)
            prompt = f"""
แยกและสรุปข้อความ CEP ต่อไปนี้เป็น JSON เท่านั้น:
{{
  "topic": "หัวข้อกระชับ",
  "speakers": [{{"nickname": "ชื่อเล่น", "role": "ตำแหน่ง"}}],
  "summary": "เนื้อหาเรียบเรียงกระชับ อ่านจบง่าย",
  "hooks": ["ฮุค 1 โทน Gen Z", "ฮุค 2 โทน Gen Z", "ฮุค 3 โทน Gen Z"]
}}

หัวข้อตั้งต้น: {q.topic}
ผู้พูดตั้งต้น: {json.dumps(preset_speakers, ensure_ascii=False)}
ข้อความรวม:
{combined_text[:28000]}
"""
            resp = genai_client.models.generate_content(
                model=TEXT_MODEL,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
            data = json.loads(resp.text or "{}")
            topic = (data.get("topic") or q.topic).strip()
            summary = (data.get("summary") or "").strip()
            hooks = (data.get("hooks") or [])[:3]

            ai_speakers = data.get("speakers") or []
            ai_first = ai_speakers[0] if ai_speakers else {}
            speakers = build_speakers(q)
            if speakers:
                if not speakers[0]["nickname"] and ai_first.get("nickname"):
                    speakers[0]["nickname"] = str(ai_first["nickname"]).strip()
                if not speakers[0]["role"] and ai_first.get("role"):
                    speakers[0]["role"] = str(ai_first["role"]).strip()
            else:
                speakers = ai_speakers

            slide_html = build_slides_html(topic, speakers, summary, hooks)
            poster_png = generate_poster_bytes(topic, summary, hooks)
            save_record(topic, speakers, summary, hooks, slide_html, poster_png)

            sp_text = format_speakers(speakers)
            hook_text = "\n".join(f"{i + 1}. {h}" for i, h in enumerate(hooks))
            out_msg = (
                f"**หัวข้อ:** {topic}\n"
                f"**ชื่อเล่น / ตำแหน่ง:** {sp_text}\n\n"
                f"**เนื้อหาเรียบเรียงกระชับ:**\n{summary}\n\n"
                f"**ฮุค 3 ข้อ (Gen Z):**\n{hook_text}"
            )
            for chunk in split_chunks(out_msg):
                await output_ch.send(chunk)

            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", topic).strip("_") or "cep"
            await output_ch.send(
                files=[
                    discord.File(io.BytesIO(poster_png), filename=f"{slug}_poster.png"),
                    discord.File(io.BytesIO(slide_html.encode("utf-8")), filename=f"{slug}_slides.html"),
                ]
            )

            queues[self.channel_id] = BatchQueue()
            await interaction.followup.send(
                f"เสร็จสิ้นชุด **{topic}** แล้ว ส่งไปที่ห้องผลลัพธ์เรียบร้อย พร้อมรับเท็กซ์ชุดใหม่"
            )
        except Exception as e:
            q.processing = False
            for child in self.children:
                child.disabled = False
            await interaction.followup.send(f"ประมวลผลไม่สำเร็จ: `{e}`")

    @discord.ui.button(label="ล้างคิว", style=discord.ButtonStyle.danger)
    async def clear(self, interaction: discord.Interaction, button: discord.ui.Button):
        q = get_queue(self.channel_id)
        if q.processing:
            await interaction.response.send_message("กำลังประมวลผลอยู่ ล้างคิวไม่ได้ครับ", ephemeral=True)
            return
        queues[self.channel_id] = BatchQueue()
        for child in self.children:
            child.disabled = True
        await interaction.response.edit_message(content="ล้างคิวเรียบร้อยแล้ว พร้อมรับเท็กซ์ชุดใหม่", view=self)


@client.event
async def on_ready():
    init_db()
    print(f"Logged in as {client.user} | inbox={INBOX_CHANNEL_ID} | output={OUTPUT_CHANNEL_ID}")


@client.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return

    content = message.content.strip()

    if content.startswith("!find "):
        if OUTPUT_CHANNEL_ID and message.channel.id not in (OUTPUT_CHANNEL_ID, INBOX_CHANNEL_ID):
            return
        keyword = content.removeprefix("!find ").strip()
        rows = search_records(keyword)
        if not rows:
            await message.reply(f"ไม่พบข้อมูลที่ตรงกับ `{keyword}` ครับ")
            return
        output_ch = await resolve_output_channel(message.channel)
        for rec_id, topic, speakers_json, summary, hooks_json, slide_html, poster_png, created_at in rows:
            speakers = json.loads(speakers_json)
            hooks = json.loads(hooks_json)
            sp_text = format_speakers(speakers)
            hook_text = "\n".join(f"{i + 1}. {h}" for i, h in enumerate(hooks))
            body = (
                f"**#{rec_id} | {topic}** ({created_at})\n"
                f"**ชื่อเล่น / ตำแหน่ง:** {sp_text}\n\n"
                f"**เนื้อหาเรียบเรียงกระชับ:**\n{summary}\n\n"
                f"**ฮุค 3 ข้อ (Gen Z):**\n{hook_text}"
            )
            for chunk in split_chunks(body):
                await output_ch.send(chunk)

            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", topic).strip("_") or "cep"
            files = [discord.File(io.BytesIO(slide_html.encode("utf-8")), filename=f"{slug}_slides.html")]
            if poster_png:
                files.insert(0, discord.File(io.BytesIO(poster_png), filename=f"{slug}_poster.png"))
            await output_ch.send(files=files)
        return

    if INBOX_CHANNEL_ID and message.channel.id != INBOX_CHANNEL_ID:
        return

    q = get_queue(message.channel.id)

    if content.startswith("!add"):
        if q.processing:
            await message.reply("กำลังประมวลผลชุดก่อนหน้าอยู่ รอเสร็จก่อนค่อย `!add` ชุดใหม่ครับ")
            return
        text = await extract_text_from_message(message, prefix_to_strip="!add")
        if not text:
            await message.reply("ใส่ข้อความต่อท้าย `!add`, แนบ `.txt` หรือ Reply ข้อความเท็กซ์ครับ")
            return
        q.texts.append(text)
        await message.reply(f"รับเท็กซ์เข้าคิวแล้ว (รวม **{len(q.texts)}** ชุด | หัวข้อ: `{q.topic}`)")
        return

    if content.startswith("!topic"):
        if q.processing:
            await message.reply("กำลังประมวลผลชุดก่อนหน้าอยู่ครับ")
            return
        val = content.removeprefix("!topic").strip()
        if not val:
            await message.reply("ใส่หัวข้อต่อท้าย เช่น `!topic INSPIRE 2025.05.04`")
            return
        q.topic = val
        await message.reply(f"ตั้งหัวข้อเป็น: **{q.topic}**")
        return

    if content.startswith("!name"):
        if q.processing:
            await message.reply("กำลังประมวลผลชุดก่อนหน้าอยู่ครับ")
            return
        val = content.removeprefix("!name").strip()
        if not val:
            await message.reply("ใส่ชื่อเล่นต่อท้าย เช่น `!name ปาย`")
            return
        q.nickname = val
        await message.reply(f"ตั้งชื่อเล่นเป็น: **{q.nickname}**")
        return

    if content.startswith("!role"):
        if q.processing:
            await message.reply("กำลังประมวลผลชุดก่อนหน้าอยู่ครับ")
            return
        val = content.removeprefix("!role").strip()
        if not val:
            await message.reply("ใส่ตำแหน่งต่อท้าย เช่น `!role Founder Platinum`")
            return
        q.role = val
        await message.reply(f"ตั้งตำแหน่งเป็น: **{q.role}**")
        return

    if content.startswith("!approve"):
        if q.processing:
            await message.reply("กำลังประมวลผลชุดก่อนหน้าอยู่ครับ")
            return
        if not q.texts:
            await message.reply("ยังไม่มีเท็กซ์ในคิว ให้ส่ง `!add <เท็กซ์>` อย่างน้อย 1 ครั้งก่อนครับ")
            return

        speakers = build_speakers(q)
        view = ApproveBatchView(message.channel.id, message)
        await message.reply(
            f"พร้อมประมวลผล **{q.topic}** | ผู้พูด: **{format_speakers(speakers)}** "
            f"(จำนวน **{len(q.texts)}** เท็กซ์) กดปุ่มเพื่อยืนยัน:",
            view=view,
        )


client.run(DISCORD_BOT_TOKEN)
