"""SpeciLab: Flask web app for analyzing website fonts, color palettes,
design styles (Gemini / Amazon Bedrock / Groq / OpenAI with local fallback),
page content, and images, then exporting results to Markdown (.md).
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from datetime import datetime
from typing import Any

import boto3
import requests
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageDraw

from analyzer import (
    analyze_design_style_heuristic,
    build_markdown_document,
    extract_colors,
    extract_content_and_images,
    extract_fonts,
    fetch_webpage_bundle,
    sanitize_text,
    save_markdown_export,
)

load_dotenv()

DEFAULT_REGION = "us-east-1"
AWS_CLIENT_CONFIG = Config(connect_timeout=4, read_timeout=8, retries={"max_attempts": 1})
DEFAULT_GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-3.1-flash-lite",
    "gemini-4-argon",
)
DEFAULT_BEDROCK_MODELS = (
    "amazon.nova-pro-v1:0",
    "us.amazon.nova-pro-v1:0",
    "anthropic.claude-3-sonnet-20240229-v1:0",
)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPORT_DIR = os.path.join(BASE_DIR, "exports")

DESIGN_STYLE_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "archetype": {
            "type": "string",
            "description": "Nama kategori gaya desain yang spesifik dalam Bahasa Indonesia.",
        },
        "summary": {
            "type": "string",
            "description": "Ringkasan 2 kalimat dalam Bahasa Indonesia tentang karakter visual, hierarki tipografi, dan palet warna.",
        },
        "font_recommendations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "category": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["name", "category", "reason"],
            },
        },
    },
    "required": ["archetype", "summary", "font_recommendations"],
}

app = Flask(__name__)


def _has_real_key(env_name: str) -> bool:
    val = (os.getenv(env_name) or "").strip()
    return bool(val) and not val.startswith("your_")


def _configured_ai_providers() -> list[str]:
    providers: list[str] = []
    if _has_real_key("GEMINI_API_KEY") or _has_real_key("GOOGLE_API_KEY"):
        providers.append("gemini")
    if _has_real_key("AWS_ACCESS_KEY_ID") and _has_real_key("AWS_SECRET_ACCESS_KEY"):
        providers.append("bedrock")
    if _has_real_key("GROQ_API_KEY"):
        providers.append("groq")
    if _has_real_key("OPENAI_API_KEY"):
        providers.append("openai")
    return providers


def _aws_session() -> tuple[boto3.Session | None, str]:
    region = (os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or DEFAULT_REGION).strip() or DEFAULT_REGION
    access_key = (os.getenv("AWS_ACCESS_KEY_ID") or "").strip()
    secret_key = (os.getenv("AWS_SECRET_ACCESS_KEY") or "").strip()
    session_token = (os.getenv("AWS_SESSION_TOKEN") or "").strip()

    if access_key and secret_key and access_key != "your_access_key_id":
        kwargs: dict[str, str] = {
            "aws_access_key_id": access_key,
            "aws_secret_access_key": secret_key,
            "region_name": region,
        }
        if session_token:
            kwargs["aws_session_token"] = session_token
        return boto3.Session(**kwargs), region

    session = boto3.Session(region_name=region)
    if session.get_credentials() is not None:
        return session, region
    return None, region


def _detect_hero_ocr(session: boto3.Session | None, region: str, hero_bytes: bytes | None) -> dict[str, Any]:
    if not hero_bytes or session is None:
        return {"source": "skipped", "full_text": "", "items": []}

    try:
        client = session.client("rekognition", region_name=region, config=AWS_CLIENT_CONFIG)
        resp = client.detect_text(Image={"Bytes": hero_bytes})
        lines = [
            det.get("DetectedText", "").strip()
            for det in resp.get("TextDetections", [])
            if det.get("Type") == "LINE" and det.get("DetectedText")
        ]
        return {"source": "aws_rekognition", "full_text": "\n".join(lines), "items": lines}
    except (NoCredentialsError, ClientError, BotoCoreError, Exception):
        return {"source": "fallback", "full_text": "", "items": []}


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _build_design_prompt(
    heuristic_style: dict[str, Any],
    fonts_info: dict[str, Any],
    colors: list[dict[str, Any]],
    content_info: dict[str, Any],
) -> str:
    font_summary = ", ".join(f"{f['name']} ({f['role']})" for f in fonts_info["detected"][:5])
    color_summary = ", ".join(f"{c['hex']} ({c['role']}, {c['percentage']}%)" for c in colors[:6])
    heading_summary = " | ".join(f"{h['level']}: {h['text']}" for h in content_info["headings"][:6])

    return (
        "Anda adalah analis desain UI/UX dan tipografi. Analisis data website berikut dan simpulkan gaya desainnya.\n"
        f"Judul: {content_info['title']}\n"
        f"Font terdeteksi: {font_summary}\n"
        f"Palet warna: {color_summary}\n"
        f"Struktur tata letak CSS: {', '.join(heuristic_style['layout_signals'])}\n"
        f"Karakter sudut: {heuristic_style['radius_profile']}, Elevasi: {heuristic_style['elevation']}\n"
        f"Heading utama: {heading_summary}\n\n"
        "Berikan 3 rekomendasi font Google Fonts yang paling sesuai serta analisis ringkas dalam Bahasa Indonesia tanpa karakter em dash. "
        "Jawab HANYA dalam format JSON valid:\n"
        "{\n"
        '  "archetype": "Nama kategori gaya desain yang spesifik dalam Bahasa Indonesia",\n'
        '  "summary": "Penjelasan 2 kalimat dalam Bahasa Indonesia tentang karakter visual, hierarki tipografi, dan kombinasi warnanya.",\n'
        '  "font_recommendations": [\n'
        '    {"name": "Google Font 1", "category": "Kategori", "reason": "Alasan singkat kecocokan"},\n'
        '    {"name": "Google Font 2", "category": "Kategori", "reason": "Alasan singkat kecocokan"},\n'
        '    {"name": "Google Font 3", "category": "Kategori", "reason": "Alasan singkat kecocokan"}\n'
        "  ]\n"
        "}"
    )


def _apply_ai_result(
    heuristic_style: dict[str, Any],
    parsed: dict[str, Any],
    source: str,
    engine: str,
    note: str,
) -> dict[str, Any]:
    updated = dict(heuristic_style)
    updated["source"] = source
    updated["engine"] = engine
    updated["status_note"] = note
    updated["archetype"] = sanitize_text(str(parsed["archetype"]))
    updated["summary"] = sanitize_text(str(parsed["summary"]))

    recs = parsed.get("font_recommendations") or []
    normalized_recs = []
    for rec in recs[:3]:
        if isinstance(rec, dict) and rec.get("name"):
            normalized_recs.append(
                {
                    "name": sanitize_text(str(rec["name"])),
                    "category": sanitize_text(str(rec.get("category", "Google Fonts"))),
                    "reason": sanitize_text(str(rec.get("reason", ""))),
                }
            )
    if normalized_recs:
        updated["font_recommendations"] = normalized_recs
    return updated


def _call_gemini_ai(prompt: str, hero_bytes: bytes | None) -> tuple[dict[str, Any], str, str]:
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY belum diisi.")

    from google import genai

    configured_model = (os.getenv("GEMINI_MODEL") or "").strip()
    candidates: list[str] = []
    if configured_model:
        candidates.append(configured_model)
    for model_name in DEFAULT_GEMINI_MODELS:
        if model_name not in candidates:
            candidates.append(model_name)

    client = genai.Client(
        api_key=api_key,
        http_options={"timeout": 20000, "retry_options": {"attempts": 1}},
    )

    inputs: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if hero_bytes:
        inputs.append(
            {
                "type": "image",
                "data": base64.b64encode(hero_bytes).decode("ascii"),
                "mime_type": "image/jpeg",
            }
        )

    last_error = "Model Gemini tidak dapat diakses"
    for model_name in candidates:
        try:
            interaction = client.interactions.create(
                model=model_name,
                input=inputs,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": DESIGN_STYLE_JSON_SCHEMA,
                },
            )
            raw_text = interaction.output_text or ""
            parsed = _extract_json_object(raw_text)
            if parsed and parsed.get("archetype") and parsed.get("summary"):
                return parsed, f"Google Gemini ({model_name})", "gemini_api"
            last_error = f"Respons Gemini ({model_name}) tidak berbentuk JSON desain yang valid."
        except Exception as exc:
            last_error = str(exc)
            continue

    raise RuntimeError(last_error)


def _call_openai_compat_ai(prompt: str, provider_name: str) -> tuple[dict[str, Any], str, str]:
    if provider_name == "groq":
        api_key = (os.getenv("GROQ_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("GROQ_API_KEY belum diisi.")
        endpoint = "https://api.groq.com/openai/v1/chat/completions"
        model_name = (os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile"
        label = f"Groq ({model_name})"
        source = "groq_api"
    else:
        api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY belum diisi.")
        endpoint = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1/chat/completions").strip()
        model_name = (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip() or "gpt-4o-mini"
        label = f"OpenAI ({model_name})"
        source = "openai_api"

    resp = requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        },
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json()
    raw_text = payload["choices"][0]["message"]["content"]
    parsed = _extract_json_object(raw_text)
    if not parsed or not parsed.get("archetype") or not parsed.get("summary"):
        raise ValueError(f"Respons {label} tidak berbentuk JSON desain yang valid.")
    return parsed, label, source


def _call_bedrock_ai(
    session: boto3.Session | None,
    region: str,
    prompt: str,
    hero_bytes: bytes | None,
) -> tuple[dict[str, Any], str, str]:
    if session is None:
        raise RuntimeError("Kredensial AWS belum tersedia.")

    configured_model = (os.getenv("BEDROCK_MODEL_ID") or "").strip()
    candidates: list[str] = []
    if configured_model:
        candidates.append(configured_model)
    for model_id in DEFAULT_BEDROCK_MODELS:
        if model_id not in candidates:
            candidates.append(model_id)

    client = session.client("bedrock-runtime", region_name=region, config=AWS_CLIENT_CONFIG)
    content_blocks: list[dict[str, Any]] = []
    if hero_bytes:
        content_blocks.append({"image": {"format": "jpeg", "source": {"bytes": hero_bytes}}})
    content_blocks.append({"text": prompt})

    last_error = "Model Bedrock tidak dapat diakses"
    for model_id in candidates:
        try:
            response = client.converse(
                modelId=model_id,
                messages=[{"role": "user", "content": content_blocks}],
                inferenceConfig={"maxTokens": 500, "temperature": 0.2},
            )
            blocks = response.get("output", {}).get("message", {}).get("content", [])
            raw_reply = "\n".join(b.get("text", "") for b in blocks if "text" in b).strip()
            parsed = _extract_json_object(raw_reply)
            if parsed and parsed.get("archetype") and parsed.get("summary"):
                return parsed, f"Amazon Bedrock ({model_id})", "aws_bedrock"
            last_error = f"Respons {model_id} tidak berbentuk JSON valid."
        except (ClientError, BotoCoreError, Exception) as exc:
            last_error = str(exc)
            continue

    raise RuntimeError(last_error)


def _enhance_design_style_with_ai(
    session: boto3.Session | None,
    region: str,
    heuristic_style: dict[str, Any],
    fonts_info: dict[str, Any],
    colors: list[dict[str, Any]],
    content_info: dict[str, Any],
) -> dict[str, Any]:
    prompt = _build_design_prompt(heuristic_style, fonts_info, colors, content_info)
    hero_bytes = content_info.get("hero_image_bytes")
    preferred = (os.getenv("AI_PROVIDER") or "auto").strip().lower()

    if preferred in ("gemini", "bedrock", "groq", "openai"):
        order = [preferred]
    else:
        order = []
        if _has_real_key("GEMINI_API_KEY") or _has_real_key("GOOGLE_API_KEY"):
            order.append("gemini")
        if session is not None:
            order.append("bedrock")
        if _has_real_key("GROQ_API_KEY"):
            order.append("groq")
        if _has_real_key("OPENAI_API_KEY"):
            order.append("openai")

    if not order:
        return heuristic_style

    failures: list[str] = []
    for provider in order:
        try:
            if provider == "gemini":
                parsed, engine, source = _call_gemini_ai(prompt, hero_bytes)
            elif provider == "bedrock":
                parsed, engine, source = _call_bedrock_ai(session, region, prompt, hero_bytes)
            else:
                parsed, engine, source = _call_openai_compat_ai(prompt, provider)
            return _apply_ai_result(
                heuristic_style,
                parsed,
                source=source,
                engine=engine,
                note=f"Gaya desain dan rekomendasi tipografi dianalisis langsung oleh {engine}.",
            )
        except Exception as exc:
            failures.append(f"{provider}: {exc}")

    updated = dict(heuristic_style)
    updated["status_note"] = (
        f"Penyedia AI gagal diakses ({'; '.join(failures)[:180]}). Menampilkan analisis CSS & DOM lokal."
    )
    return updated


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "ai_providers_configured": _configured_ai_providers()})


@app.route("/favicon.ico", methods=["GET"])
def favicon():
    return Response(status=204)


@app.route("/sample-banner.png", methods=["GET"])
def sample_banner():
    img = Image.new("RGB", (960, 480), (244, 239, 230))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 920, 210], fill=(24, 34, 48))
    draw.rectangle([40, 236, 360, 440], fill=(180, 83, 9))
    draw.rectangle([386, 236, 920, 440], fill=(15, 118, 110))
    draw.rectangle([72, 74, 420, 102], fill=(253, 230, 138))
    draw.rectangle([72, 126, 610, 146], fill=(226, 232, 240))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(buf.getvalue(), mimetype="image/png")


@app.route("/sample-site", methods=["GET"])
def sample_site():
    html_page = """<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8">
  <title>Arsip Studio Nusantara: Pameran Tipografi &amp; Desain Cetak 2026</title>
  <meta name="description" content="Katalog pameran desain grafis, eksplorasi tipografi editorial, dan dokumentasi palet warna arsip cetak di Jakarta.">
  <meta name="theme-color" content="#B45309">
  <meta property="og:image" content="/sample-banner.png">
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Fraunces:wght@600;700&family=IBM+Plex+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600&display=swap">
  <style>
    :root {
      --bg-paper: #FAF7F2;
      --bg-card: #FFFFFF;
      --ink-primary: #182230;
      --ink-muted: #525866;
      --accent-amber: #B45309;
      --accent-teal: #0F766E;
      --border-soft: #E5DFD5;
    }
    body {
      margin: 0;
      font-family: "Plus Jakarta Sans", sans-serif;
      background-color: #FAF7F2;
      color: #182230;
    }
    h1, h2, h3 {
      font-family: "Fraunces", serif;
    }
    code, .mono {
      font-family: "IBM Plex Mono", monospace;
    }
    .hero {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 24px;
      padding: 36px;
      background-color: #FFFFFF;
      border-bottom: 1px solid #E5DFD5;
      border-radius: 6px;
    }
    .cta-btn {
      display: inline-flex;
      background-color: #B45309;
      color: #FFFFFF;
      padding: 12px 20px;
      border-radius: 6px;
      text-decoration: none;
    }
    @media (max-width: 768px) {
      .hero { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <nav>
      <a href="#tentang">Tentang Pameran</a>
      <a href="#koleksi">Koleksi Poster</a>
      <a href="#jadwal">Jadwal Lokakarya</a>
    </nav>
  </header>
  <main>
    <section class="hero">
      <div>
        <h1>Pameran Tipografi &amp; Arsip Warna Nusantara 2026</h1>
        <p>Eksplorasi sistem kisi editorial, komposisi warna cetak tradisional, dan perancangan huruf modern untuk poster budaya dan publikasi independen.</p>
        <a href="#jadwal" class="cta-btn">Daftar Sesi Kurasi</a>
      </div>
      <img src="/sample-banner.png" alt="Poster geometris pameran tipografi dengan blok warna biru tua, terakota, dan hijau toska">
    </section>
    <section id="tentang">
      <h2>Pendekatan Visual &amp; Struktur Kisi</h2>
      <p>Seluruh materi pameran disusun di atas permukaan kertas hangat agar warna tinta tampil akurat tanpa silau layar, memadukan tajuk serif ekspresif dengan teks penjelas geometris.</p>
      <h3>Kategori Karya yang Ditampilkan</h3>
      <p>Pengunjung dapat membandingkan spesimen huruf display lokal, studi kontras warna kemasan kopi, serta arsip buku tahunan kampus sejak tahun 1980.</p>
    </section>
  </main>
</body>
</html>"""
    return Response(html_page, mimetype="text/html")


@app.route("/api/analyze-url", methods=["POST"])
def analyze_url():
    payload = request.get_json(silent=True) or {}
    raw_url = payload.get("url") or request.form.get("url") or ""

    try:
        bundle = fetch_webpage_bundle(raw_url, local_app=app)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    fonts_info = extract_fonts(bundle)
    colors_info = extract_colors(bundle)
    content_info = extract_content_and_images(bundle)
    heuristic_style = analyze_design_style_heuristic(bundle, fonts_info, colors_info, content_info)

    session, region = _aws_session()
    hero_ocr = _detect_hero_ocr(session, region, content_info.get("hero_image_bytes"))
    design_style = _enhance_design_style_with_ai(
        session,
        region,
        heuristic_style,
        fonts_info,
        colors_info["palette"],
        content_info,
    )

    analyzed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    safe_content = {k: v for k, v in content_info.items() if k != "hero_image_bytes"}

    analysis_payload = {
        "meta": {
            "requested_url": bundle["requested_url"],
            "final_url": bundle["final_url"],
            "hostname": bundle["hostname"],
            "analyzed_at": analyzed_at,
            "stylesheet_count": len(bundle["external_css_blocks"]),
        },
        "design_style": design_style,
        "fonts": fonts_info,
        "colors": colors_info["palette"],
        "total_unique_colors": colors_info["total_unique"],
        "content": safe_content,
        "images": content_info["images"],
        "hero_ocr": hero_ocr,
    }

    markdown_text = build_markdown_document(analysis_payload)
    md_filename = save_markdown_export(markdown_text, bundle["hostname"], EXPORT_DIR)

    analysis_payload["markdown"] = markdown_text
    analysis_payload["md_filename"] = md_filename
    analysis_payload["md_download_url"] = f"/api/exports/{md_filename}"
    return jsonify(analysis_payload)


@app.route("/api/exports/<path:filename>", methods=["GET"])
def download_export(filename: str):
    if not re.fullmatch(r"[a-zA-Z0-9._-]+\.md", filename):
        return jsonify({"error": "Nama file export tidak valid."}), 400
    return send_from_directory(
        EXPORT_DIR,
        filename,
        as_attachment=True,
        download_name=filename,
        mimetype="text/markdown; charset=utf-8",
    )


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5000"))
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug_mode)
