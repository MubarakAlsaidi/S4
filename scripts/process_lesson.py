import os
import re
import json
import time
import glob
import subprocess
from google import genai
from google.genai import types
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

MODEL_NAME = "gemini-3.5-flash-lite"
CHUNK_SECONDS = 2400  # تقسيم الدروس التي تتجاوز 40 دقيقة (2400 ثانية)
STATE_FILE = "processed_lessons.json"
TRANSCRIPTS_DIR = "transcripts"
PROMPT_1_PATH = "تفريغ نصي.md"
PROMPT_2_PATH = "مفرغ لغة.md"
AUDIO_EXTS = (".m4a", ".mp3", ".wav", ".aac", ".ogg", ".flac", ".opus", ".wma", ".mp4")


def load_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def natural_sort_key(filename):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", filename)]


def get_drive_service():
    creds_info = json.loads(os.environ["GDRIVE_SERVICE_ACCOUNT_JSON"])
    creds = service_account.Credentials.from_service_account_info(
        creds_info, scopes=["https://www.googleapis.com/auth/drive.readonly"]
    )
    return build("drive", "v3", credentials=creds)


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return {"processed_ids": data, "lessons": []}
            return data
    return {"processed_ids": [], "lessons": []}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def format_hhmmss(seconds):
    total = int(round(seconds))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def get_audio_duration(file_path):
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", file_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def split_audio_with_offsets(file_path):
    duration = get_audio_duration(file_path)
    if duration <= CHUNK_SECONDS:
        return [(file_path, "00:00:00")]

    ext = os.path.splitext(file_path)[1]
    pattern = f"/tmp/chunk_%03d{ext}"
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", file_path,
            "-f", "segment", "-segment_time", str(CHUNK_SECONDS),
            "-c", "copy", pattern
        ],
        check=True,
    )
    chunk_files = sorted(glob.glob(f"/tmp/chunk_*{ext}"))
    chunks_with_offsets = []
    current_offset = 0.0
    for chunk in chunk_files:
        chunks_with_offsets.append((chunk, format_hhmmss(current_offset)))
        current_offset += get_audio_duration(chunk)
    return chunks_with_offsets


def transcribe_chunk(client, prompt_1, part_path, idx, total, offset_str):
    print(f"رفع الجزء {idx}/{total} (إزاحة البداية: {offset_str}) إلى Gemini...")
    uploaded = client.files.upload(file=part_path)
    while uploaded.state.name == "PROCESSING":
        time.sleep(10)
        uploaded = client.files.get(name=uploaded.name)

    if uploaded.state.name != "ACTIVE":
        raise RuntimeError(f"فشل تجهيز الملف الصوتي: {uploaded.state.name}")

    runtime_note = (
        f"\n\n---\nبيانات الجزء الحالي:\n"
        f"- رقم الجزء: {idx} من {total}\n"
        f"- توقيت بداية هذا الجزء في الدرس الأصلي (الإزاحة): [{offset_str}]\n"
        f"- تنبيه: أخرج النص المفرغ والتقرير مباشرة في استجابتك دون محاولة إنشاء ملف خارجي."
    )

    try:
        print(f"تفريغ الجزء {idx}/{total} حرفياً...")
        res = client.models.generate_content(
            model=MODEL_NAME,
            contents=[uploaded, prompt_1 + runtime_note],
            config=types.GenerateContentConfig(
                temperature=0.1,
                max_output_tokens=65536,
            ),
        )
        return res.text.strip()
    finally:
        client.files.delete(name=uploaded.name)


def strip_transcript_report(text):
    marker = "--- نهاية التفريغ ---"
    if marker in text:
        return text.split(marker)[0].strip()
    return text.strip()


def extract_clean_html(text):
    match = re.search(r"(<!DOCTYPE html>.*?</html>)", text, re.DOTALL | re.IGNORECASE)
    html = match.group(1) if match else text.strip()
    html = re.sub(r'href="\[([^\]]+)\]\([^)]+\)"', r'href="\1"', html)
    return html


def compute_word_ratio(raw_transcript, html_text):
    clean_src = re.sub(r"\[[^\]]+\]", " ", raw_transcript)
    src_words = [w for w in clean_src.split() if re.search(r"[\u0600-\u06FFa-zA-Z0-9]", w)]

    main_match = re.search(r"<main>(.*?)</main>", html_text, re.DOTALL | re.IGNORECASE)
    body_html = main_match.group(1) if main_match else html_text
    body_html = re.sub(
        r"<(script|style|nav|table|details|h2|h3)\b[^>]*>.*?</\1>",
        " ",
        body_html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    plain_out = re.sub(r"<[^>]+>", " ", body_html)
    out_words = [w for w in plain_out.split() if re.search(r"[\u0600-\u06FFa-zA-Z0-9]", w)]

    if not src_words:
        return 0.0
    return round((len(out_words) / len(src_words)) * 100, 1)


def update_previous_lesson_next_link(prev_slug, curr_slug):
    prev_file = f"{prev_slug}.html"
    if not os.path.exists(prev_file):
        return
    with open(prev_file, "r", encoding="utf-8") as f:
        content = f.read()

    next_link = f'<a href="{curr_slug}.html">الدرس التالي ({curr_slug}) ←</a>'
    if next_link in content:
        return

    updated = re.sub(
        r'(<nav class="lesson-nav[^"]*"[^>]*>.*?)(</nav>)',
        rf"\1    {next_link}\n        \2",
        content,
        count=1,
        flags=re.DOTALL,
    )
    if updated != content:
        with open(prev_file, "w", encoding="utf-8") as f:
            f.write(updated)
        print(f"تم تحديث رابط الدرس التالي داخل {prev_file}")


def main():
    drive = get_drive_service()
    folder_id = os.environ["GDRIVE_FOLDER_ID"]
    state = load_state()
    processed_ids = set(state["processed_ids"])

    query = f"'{folder_id}' in parents and trashed = false"
    results = drive.files().list(
        q=query, pageSize=1000, fields="files(id, name, mimeType)"
    ).execute()
    all_files = results.get("files", [])
    files = [
        f for f in all_files
        if f.get("mimeType", "").startswith("audio/") or f["name"].lower().endswith(AUDIO_EXTS)
    ]
    files.sort(key=lambda f: natural_sort_key(f["name"]))

    next_file = next((f for f in files if f["id"] not in processed_ids), None)
    if not next_file:
        print("لا توجد دروس جديدة للمعالجة.")
        return

    lesson_num = len(state["lessons"]) + 1
    curr_slug = f"{lesson_num:02d}"
    prev_slug = f"{lesson_num - 1:02d}" if lesson_num > 1 else None

    file_id = next_file["id"]
    file_name = next_file["name"]
    local_audio = f"/tmp/{file_name}"
    print(f"بدء معالجة الدرس {curr_slug}: {file_name}")

    # 1. تنزيل الملف الصوتي من Google Drive
    request = drive.files().get_media(fileId=file_id)
    with open(local_audio, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt_1 = load_text(PROMPT_1_PATH)
    prompt_2 = load_text(PROMPT_2_PATH)

    # 2. المرحلة الأولى: التفريغ النصي الحرفي مع حفظ إزاحة التوقيتات
    chunks = split_audio_with_offsets(local_audio)
    raw_parts = []
    clean_transcript_parts = []

    for idx, (chunk_path, offset_str) in enumerate(chunks, start=1):
        part_output = transcribe_chunk(
            client, prompt_1, chunk_path, idx, len(chunks), offset_str
        )
        raw_parts.append(part_output)
        clean_transcript_parts.append(strip_transcript_report(part_output))
        if idx < len(chunks):
            time.sleep(20)

    os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)
    transcript_file = os.path.join(TRANSCRIPTS_DIR, f"{curr_slug}.txt")
    with open(transcript_file, "w", encoding="utf-8") as tf:
        tf.write("\n\n".join(raw_parts))

    full_clean_transcript = "\n\n".join(clean_transcript_parts)
    time.sleep(20)

    # 3. المرحلة الثانية: التحرير العلمي والتنسيق إلى HTML
    prev_instruction = (
        f"الدرس السابق هو ({prev_slug}.html) بعنوان: → الدرس السابق ({prev_slug})"
        if prev_slug else "هذا هو الدرس الأول؛ احذف زر الدرس السابق."
    )
    stage2_prompt = (
        f"{prompt_2}\n\n"
        f"---\nبيانات هذا الدرس:\n"
        f"- اسم الكتاب والمؤلف: شرح التفتازني على تصريف العزي (للإمام سعد الدين التفتازاني)\n"
        f"- الفن والمحاضر: علم الصرف • شرح د. محمد ذنون\n"
        f"- رقم الدرس الحالي واسم ملفه: {curr_slug}.html (الدرس {curr_slug})\n"
        f"- اسم ملف المصدر الصوتي: {file_name}\n"
        f"- رابط الفهرس: index.html\n"
        f"- {prev_instruction}\n"
        f"- زر الدرس التالي: احذفه مؤقتاً لأن الدرس التالي لم يُنشر بعد.\n"
        f"- أخرج كود HTML الكامل مباشرة في استجابتك.\n\n"
        f"=== النص المفرغ الأصلي للدرس ===\n\n{full_clean_transcript}"
    )

    print("تشغيل المرحلة الثانية (التحرير العلمي والتنسيق إلى HTML)...")
    res_stage2 = client.models.generate_content(
        model=MODEL_NAME,
        contents=stage2_prompt,
        config=types.GenerateContentConfig(
            temperature=0.15,
            max_output_tokens=65536,
        ),
    )
    draft_html = extract_clean_html(res_stage2.text)
    ratio = compute_word_ratio(full_clean_transcript, draft_html)
    print(f"نسبة التغطية الأولية للكلمات: {ratio}%")
    time.sleep(20)

    # 4. المرحلة الثالثة: المراجعة الإلزامية والمقابلة في الاتجاهين
    stage3_prompt = (
        f"أنت المراجع العلمي والمدقق النهائي وفق قواعد المراجعة في التعليمات أدناه.\n"
        f"نسبة كلمات المتن المحرر إلى التفريغ الأصلي المحسوبة آلياً هي: {ratio}%.\n"
        f"المطلوب:\n"
        f"1. قابل (مسودة HTML) بـ (التفريغ الأصلي) وحدةً وحدةً في الاتجاهين، وافحص الثلث الأخير مستقلاً.\n"
        f"2. إذا وجدت أي مسألة أو قيد أو مثال أو شاهد أو سؤال سقط أو اختُصر (خاصة إذا كانت النسبة أقل من 75%) فأعد إدراجه بأسلوب الشرح المباشر دون تلخيص.\n"
        f"3. تحقق من صحة وسوم HTML، وروابط الفهرس (#tocPanel)، وشريط التنقل ({curr_slug}.html و index.html)، والوضع الليلي والطباعة.\n"
        f"4. أخرج كود HTML النهائي الكامل فقط من <!DOCTYPE html> إلى </html> دون أي نص خارجي.\n\n"
        f"=== تعليمات التنسيق والمراجعة المرجعية ===\n{prompt_2}\n\n"
        f"=== التفريغ الأصلي ===\n{full_clean_transcript}\n\n"
        f"=== مسودة HTML المطلوب مراجعتها وإصلاحها ===\n{draft_html}"
    )

    print("تشغيل المرحلة الثالثة (المراجعة والتدقيق النهائي)...")
    res_stage3 = client.models.generate_content(
        model=MODEL_NAME,
        contents=stage3_prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=65536,
        ),
    )
    final_html = extract_clean_html(res_stage3.text)
    final_ratio = compute_word_ratio(full_clean_transcript, final_html)
    print(f"نسبة التغطية النهائية بعد المراجعة: {final_ratio}%")

    # 5. حفظ ملف الدرس في المجلد الرئيسي وتحديث سجل الحالة
    output_html_path = f"{curr_slug}.html"
    with open(output_html_path, "w", encoding="utf-8") as out:
        out.write(final_html)

    if prev_slug:
        update_previous_lesson_next_link(prev_slug, curr_slug)

    state["processed_ids"].append(file_id)
    state["lessons"].append({
        "lesson": curr_slug,
        "drive_file_id": file_id,
        "drive_file_name": file_name,
        "word_coverage_percent": final_ratio,
    })
    save_state(state)
    print(f"اكتمل نشر {output_html_path} بنجاح!")


if __name__ == "__main__":
    main()
