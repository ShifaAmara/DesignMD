"""SpeciLab: Flask web app for analyzing website fonts, color palettes,
design styles, page content, and images, then exporting results to Markdown (.md).
"""

from __future__ import annotations

import io
import json
import os
import re
from datetime import datetime
from typing import Any

import boto3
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
DEFAULT_BEDROCK_MODELS = (
    "amazon.nova-pro-v1:0",
    "us.amazon.nova-pro-v1:0",
    "anthropic.claude-3-sonnet-20240229-v1:0",
)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPORT_DIR = os.path.join(BASE_DIR, "exports")

app = Flask(__name__)


def _aws_session() -> tuple[boto3.Session | None, str]:
    region = os.getenv("AWS_REGION", DEFAULT_REGION).strip() or DEFAULT_REGION
    access_key = os.getenv("AWS_ACCESS_KEY_ID", "").strip()
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY", "").strip()
    session_token = os.getenv("AWS_SESSION_TOKEN", "").strip()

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
        client = session.client("rekognition", region_name=region)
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


def _enhance_design_style_with_bedrock(
    session: boto3.Session | None,
    region: str,
    heuristic_style: dict[str, Any],
    fonts_info: dict[str, Any],
    colors: list[dict[str, Any]],
    content_info: dict[str, Any],
) -> dict[str, Any]:
    if session is None:
        return heuristic_style

    configured_model = os.getenv("BEDROCK_MODEL_ID", "").strip()
    candidates: list[str] = []
    if configured_model:
        candidates.append(configured_model)
    for model_id in DEFAULT_BEDROCK_MODELS:
        if model_id not in candidates:
            candidates.append(model_id)

    font_summary = ", ".join(f"{f['name']} ({f['role']})" for f in fonts_info["detected"][:5])
    color_summary = ", ".join(f"{c['hex']} ({c['role']}, {c['percentage']}%)" for c in colors[:6])
    heading_summary = " | ".join(f"{h['level']}: {h['text']}" for h in content_info["headings"][:6])

    prompt = (
        "Anda adalah analis desain UI/UX dan tipografi. Analisis data website berikut dan simpulkan gaya desainnya.\n"
        f"Judul: {content_info['title']}\n"
        f"Font terdeteksi: {font_summary}\n"
        f"Palet warna: {color_summary}\n"
        f"Struktur tata letak CSS: {', '.join(heuristic_style['layout_signals'])}\n"
        f"Karakter sudut: {heuristic_style['radius_profile']}, Elevasi: {heuristic_style['elevation']}\n"
        f"Heading utama: {heading_summary}\n\n"
        "Jawab HANYA dalam JSON valid tanpa markdown dan tanpa karakter em dash:\n"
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

    try:
        client = session.client("bedrock-runtime", region_name=region)
    except (NoCredentialsError, BotoCoreError, Exception):
        return heuristic_style

    content_blocks: list[dict[str, Any]] = []
    if content_info.get("hero_image_bytes"):
        content_blocks.append({"image": {"format": "jpeg", "source": {"bytes": content_info["hero_image_bytes"]}}})
    content_blocks.append({"text": prompt})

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
                updated = dict(heuristic_style)
                updated["source"] = "aws_bedrock"
                updated["engine"] = f"Amazon Bedrock ({model_id})"
                updated["status_note"] = f"Gaya desain dianalisis menggunakan Amazon Bedrock ({model_id})."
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
        except (ClientError, BotoCoreError, Exception):
            continue

    return heuristic_style


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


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
    design_style = _enhance_design_style_with_bedrock(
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
    port = int(os.getenv("PORT", "5000"))
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="127.0.0.1", port=port, debug=debug_mode)
