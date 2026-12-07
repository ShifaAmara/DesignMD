"""Web URL analyzer for fonts, colors, design style signals, content, images, and Markdown export."""

from __future__ import annotations

import colorsys
import io
import ipaddress
import os
import re
import socket
from collections import Counter
from datetime import datetime
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

import requests
from lxml import html as lxml_html
from PIL import Image, UnidentifiedImageError

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)
MAX_HTML_BYTES = 2_000_000
MAX_CSS_BYTES = 500_000
MAX_IMAGE_BYTES = 3_000_000
MAX_CSS_FILES = 6
GENERIC_FONT_KEYWORDS = {
    "sans-serif",
    "serif",
    "monospace",
    "cursive",
    "fantasy",
    "system-ui",
    "ui-sans-serif",
    "ui-serif",
    "ui-monospace",
    "ui-rounded",
    "-apple-system",
    "blinkmacsystemfont",
    "segoe ui",
    "inherit",
    "initial",
    "unset",
}
NAMED_CSS_COLORS = {
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "red": (255, 0, 0),
    "blue": (0, 0, 255),
    "green": (0, 128, 0),
    "gray": (128, 128, 128),
    "grey": (128, 128, 128),
    "navy": (0, 0, 128),
    "teal": (0, 128, 128),
    "amber": (245, 158, 11),
    "orange": (255, 165, 0),
    "yellow": (255, 255, 0),
    "purple": (128, 0, 128),
}


def sanitize_text(value: str) -> str:
    # Replace em dash with standard hyphen to preserve copywriting cleanliness.
    cleaned = value.replace("\u2014", " - ").replace("\u2013", "-")
    return re.sub(r"\s+", " ", cleaned).strip()


def relative_luminance(rgb: tuple[int, int, int]) -> float:
    channels = []
    for channel in rgb:
        srgb = channel / 255.0
        channels.append(srgb / 12.92 if srgb <= 0.03928 else ((srgb + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def contrast_text_color(rgb: tuple[int, int, int]) -> str:
    return "#18181B" if relative_luminance(rgb) > 0.32 else "#FFFFFF"


def _is_blocked_ip(ip_str: str) -> bool:
    ip_obj = ipaddress.ip_address(ip_str)
    if ip_obj.is_loopback:
        return False
    return (
        ip_obj.is_link_local
        or ip_obj.is_private
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
        or ip_obj.is_reserved
    )


def validate_and_normalize_url(raw_url: str) -> str:
    candidate = (raw_url or "").strip()
    if not candidate:
        raise ValueError("Masukkan link web (URL) terlebih dahulu.")

    if "://" not in candidate:
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Protokol URL harus http:// atau https://.")
    if not parsed.hostname:
        raise ValueError("Hostname URL tidak valid.")

    hostname = parsed.hostname.lower()
    if hostname not in ("localhost", "127.0.0.1", "::1"):
        try:
            addr_info = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        except socket.gaierror as exc:
            raise ValueError(f"Domain '{hostname}' tidak ditemukan atau gagal diresolusi.") from exc

        for entry in addr_info:
            ip_addr = entry[4][0].split("%")[0]
            if _is_blocked_ip(ip_addr):
                raise ValueError("Akses ke alamat jaringan internal atau metadata cloud diblokir demi keamanan.")
    return parsed.geturl()


def _read_limited_bytes(response: requests.Response, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_content(chunk_size=16384):
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            chunks.append(chunk[: max_bytes - (total - len(chunk))])
            break
        chunks.append(chunk)
    return b"".join(chunks)


def fetch_webpage_bundle(
    target_url: str,
    local_app: Any | None = None,
) -> dict[str, Any]:
    """Fetch HTML + external stylesheets from a URL (or local Flask test_client when loopback matches)."""
    normalized_url = validate_and_normalize_url(target_url)
    parsed = urlparse(normalized_url)

    def _get_url(url_to_fetch: str, max_bytes: int, timeout: int) -> tuple[str, bytes, str]:
        p = urlparse(url_to_fetch)
        # Allow in-process fetching when inspecting our own /sample-site in tests or local preview.
        if local_app is not None and p.hostname in ("127.0.0.1", "localhost") and p.path.startswith("/sample"):
            with local_app.test_client() as client:
                resp = client.get(p.path + (f"?{p.query}" if p.query else ""))
                if resp.status_code >= 400:
                    raise ValueError(f"Gagal memuat halaman contoh (status {resp.status_code}).")
                return url_to_fetch, resp.data[:max_bytes], resp.content_type or "text/html"

        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT, "Accept": "text/html,text/css,*/*;q=0.8"})
        with session.get(url_to_fetch, timeout=timeout, stream=True, allow_redirects=True) as resp:
            validate_and_normalize_url(resp.url)
            resp.raise_for_status()
            ctype = resp.headers.get("Content-Type", "")
            return resp.url, _read_limited_bytes(resp, max_bytes), ctype

    try:
        final_url, html_bytes, content_type = _get_url(normalized_url, MAX_HTML_BYTES, timeout=10)
    except requests.RequestException as exc:
        raise ValueError(f"Gagal mengakses URL ({exc}).") from exc

    if "html" not in content_type.lower() and b"<html" not in html_bytes[:500].lower() and b"<!doctype" not in html_bytes[:500].lower():
        raise ValueError("Link yang dimasukkan tidak mengembalikan dokumen HTML yang dapat dianalisis.")

    html_text = html_bytes.decode("utf-8", errors="replace")
    try:
        doc = lxml_html.fromstring(html_text)
    except Exception as exc:
        raise ValueError(f"Struktur HTML halaman gagal diparsing ({exc}).") from exc

    inline_css_blocks = [el.text_content() or "" for el in doc.xpath("//style")]
    inline_style_attrs = [attr for attr in doc.xpath("//@style") if attr]

    stylesheet_urls: list[str] = []
    for href in doc.xpath("//link[contains(translate(@rel, 'STYLESHEET', 'stylesheet'), 'stylesheet')]/@href"):
        abs_css = urljoin(final_url, href.strip())
        if abs_css not in stylesheet_urls:
            stylesheet_urls.append(abs_css)

    external_css_blocks: list[tuple[str, str]] = []
    fetched_count = 0
    for css_url in stylesheet_urls:
        if "fonts.googleapis.com" in css_url or "fonts.bunny.net" in css_url:
            continue
        if fetched_count >= MAX_CSS_FILES:
            break
        try:
            validate_and_normalize_url(css_url)
            _, css_bytes, _ = _get_url(css_url, MAX_CSS_BYTES, timeout=6)
            external_css_blocks.append((css_url, css_bytes.decode("utf-8", errors="replace")))
            fetched_count += 1
        except Exception:
            continue

    return {
        "requested_url": normalized_url,
        "final_url": final_url,
        "hostname": urlparse(final_url).hostname or parsed.hostname or "web",
        "doc": doc,
        "stylesheet_urls": stylesheet_urls,
        "inline_css_blocks": inline_css_blocks,
        "inline_style_attrs": inline_style_attrs,
        "external_css_blocks": external_css_blocks,
        "fetcher": _get_url,
    }


def _parse_google_font_urls(stylesheet_urls: list[str]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    for css_url in stylesheet_urls:
        if "fonts.googleapis.com" not in css_url and "fonts.bunny.net" not in css_url:
            continue
        qs = parse_qs(urlparse(css_url).query)
        for fam in qs.get("family", []):
            # Handle both CSS2 ("Inter:wght@400;700") and legacy ("Inter|Roboto:400,700") formats.
            for part in fam.split("|"):
                clean_name = part.split(":")[0].replace("+", " ").strip()
                key = clean_name.lower()
                if clean_name and key not in seen:
                    seen.add(key)
                    found.append(
                        {
                            "name": clean_name,
                            "role": "Web Font (Google/Bunny Fonts)",
                            "source": "Stylesheet CDN",
                        }
                    )
    return found


def _classify_selector_role(selector: str) -> str:
    sel = selector.lower()
    if any(tok in sel for tok in ("h1", "h2", "h3", "title", "heading", "display", "hero")):
        return "Heading / Tajuk"
    if any(tok in sel for tok in ("code", "pre", "kbd", "mono", "samp")):
        return "Monospace / Teknis"
    if any(tok in sel for tok in ("body", "html", "main", "article", "p")):
        return "Body / Teks Utama"
    return "UI / Komponen"


def _split_font_stack(raw_stack: str) -> list[str]:
    cleaned = re.sub(r"!important", "", raw_stack, flags=re.IGNORECASE)
    parts = []
    for item in cleaned.split(","):
        token = item.strip().strip("\"'").strip()
        if token:
            parts.append(token)
    return parts


def extract_fonts(bundle: dict[str, Any]) -> dict[str, Any]:
    doc = bundle["doc"]
    all_css = "\n".join(bundle["inline_css_blocks"] + [css for _, css in bundle["external_css_blocks"]])

    fonts_by_key: dict[str, dict[str, str]] = {}
    for gf in _parse_google_font_urls(bundle["stylesheet_urls"]):
        fonts_by_key[gf["name"].lower()] = gf

    # @font-face declarations
    for block in re.findall(r"@font-face\s*\{([^}]*)\}", all_css, flags=re.IGNORECASE | re.DOTALL):
        fam_match = re.search(r"font-family\s*:\s*([^;]+)", block, flags=re.IGNORECASE)
        if fam_match:
            for fam in _split_font_stack(fam_match.group(1)):
                key = fam.lower()
                if key not in GENERIC_FONT_KEYWORDS and key not in fonts_by_key:
                    fonts_by_key[key] = {"name": fam, "role": "Custom @font-face", "source": "CSS @font-face"}

    # CSS rules with font-family
    rule_pattern = re.compile(r"([^{}@]+)\{([^{}]*font-family\s*:[^}]+)\}", flags=re.IGNORECASE | re.DOTALL)
    for selector, decls in rule_pattern.findall(all_css):
        role = _classify_selector_role(selector)
        for fam_val in re.findall(r"font-family\s*:\s*([^;]+)", decls, flags=re.IGNORECASE):
            stack = _split_font_stack(fam_val)
            named = [f for f in stack if f.lower() not in GENERIC_FONT_KEYWORDS and not f.startswith("var(")]
            if named:
                primary = named[0]
                key = primary.lower()
                if key not in fonts_by_key:
                    fonts_by_key[key] = {"name": primary, "role": role, "source": f"CSS ({selector.strip()[:38]})"}
                elif fonts_by_key[key]["source"] == "Stylesheet CDN":
                    fonts_by_key[key]["role"] = f"{role} (Google Fonts)"

    # Inline style attributes on headings/body
    for inline_attr in bundle["inline_style_attrs"]:
        for fam_val in re.findall(r"font-family\s*:\s*([^;]+)", inline_attr, flags=re.IGNORECASE):
            stack = _split_font_stack(fam_val)
            named = [f for f in stack if f.lower() not in GENERIC_FONT_KEYWORDS]
            if named and named[0].lower() not in fonts_by_key:
                fonts_by_key[named[0].lower()] = {
                    "name": named[0],
                    "role": "Inline Style",
                    "source": "Atribut style",
                }

    # Check CSS custom properties like --font-sans / --font-heading
    for var_name, var_val in re.findall(r"(--[a-zA-Z0-9_-]*font[a-zA-Z0-9_-]*)\s*:\s*([^;]+)", all_css, flags=re.IGNORECASE):
        stack = _split_font_stack(var_val)
        named = [f for f in stack if f.lower() not in GENERIC_FONT_KEYWORDS]
        if named and named[0].lower() not in fonts_by_key:
            fonts_by_key[named[0].lower()] = {
                "name": named[0],
                "role": _classify_selector_role(var_name),
                "source": f"Variabel {var_name}",
            }

    detected_list = list(fonts_by_key.values())
    if not detected_list:
        detected_list.append(
            {
                "name": "System Sans-Serif (Default Browser)",
                "role": "Body / Umum",
                "source": "Fallback standar browser (tidak ada Google Fonts / custom font)",
            }
        )

    # Check if SVG/Google Fonts hints exist in DOM
    has_google_fonts = any("fonts.googleapis.com" in u or "fonts.bunny.net" in u for u in bundle["stylesheet_urls"])
    return {
        "detected": detected_list[:10],
        "has_web_fonts": has_google_fonts or any(item["source"] == "CSS @font-face" for item in detected_list),
        "font_count": len(detected_list),
    }


def _parse_single_color(token: str) -> tuple[int, int, int] | None:
    t = token.strip().lower()
    if t in NAMED_CSS_COLORS:
        return NAMED_CSS_COLORS[t]

    hex_match = re.fullmatch(r"#([0-9a-f]{3}|[0-9a-f]{4}|[0-9a-f]{6}|[0-9a-f]{8})", t)
    if hex_match:
        h = hex_match.group(1)
        if len(h) == 3:
            return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16))
        if len(h) == 4:
            if h[3] == "0":
                return None
            return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16))
        if len(h) == 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        if len(h) == 8:
            if int(h[6:8], 16) < 20:
                return None
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    rgb_match = re.fullmatch(
        r"rgba?\(\s*(\d{1,3})\s*[,\s]\s*(\d{1,3})\s*[,\s]\s*(\d{1,3})(?:\s*[,/]\s*([0-9.]+%?))?\s*\)",
        t,
    )
    if rgb_match:
        r, g, b = int(rgb_match.group(1)), int(rgb_match.group(2)), int(rgb_match.group(3))
        alpha_raw = rgb_match.group(4)
        if alpha_raw is not None:
            alpha = float(alpha_raw[:-1]) / 100.0 if alpha_raw.endswith("%") else float(alpha_raw)
            if alpha < 0.08:
                return None
        if 0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255:
            return (r, g, b)

    hsl_match = re.fullmatch(
        r"hsla?\(\s*(\d{1,3})(?:deg)?\s*[,\s]\s*(\d{1,3})%\s*[,\s]\s*(\d{1,3})%(?:\s*[,/]\s*([0-9.]+%?))?\s*\)",
        t,
    )
    if hsl_match:
        hue = (int(hsl_match.group(1)) % 360) / 360.0
        sat = max(0.0, min(1.0, int(hsl_match.group(2)) / 100.0))
        lit = max(0.0, min(1.0, int(hsl_match.group(3)) / 100.0))
        alpha_raw = hsl_match.group(4)
        if alpha_raw is not None:
            alpha = float(alpha_raw[:-1]) / 100.0 if alpha_raw.endswith("%") else float(alpha_raw)
            if alpha < 0.08:
                return None
        r_f, g_f, b_f = colorsys.hls_to_rgb(hue, lit, sat)
        return (round(r_f * 255), round(g_f * 255), round(b_f * 255))

    return None


def _color_role_from_prop(prop_name: str) -> str:
    p = prop_name.lower()
    if "bg" in p or "background" in p or "surface" in p:
        return "Latar / Permukaan"
    if "accent" in p or "primary" in p or "brand" in p or "cta" in p:
        return "Aksen / Utama"
    if "border" in p or "outline" in p or "ring" in p:
        return "Garis / Batas"
    if "color" in p or "text" in p or "ink" in p or "fg" in p:
        return "Teks / Konten"
    return "Token CSS"


def extract_colors(bundle: dict[str, Any], max_colors: int = 8) -> dict[str, Any]:
    doc = bundle["doc"]
    all_css = "\n".join(
        bundle["inline_css_blocks"]
        + [css for _, css in bundle["external_css_blocks"]]
        + bundle["inline_style_attrs"]
    )

    color_counts: Counter[tuple[int, int, int]] = Counter()
    color_roles: dict[tuple[int, int, int], str] = {}
    color_tokens: dict[tuple[int, int, int], str] = {}

    # 1. Meta theme-color
    for theme_val in doc.xpath("//meta[translate(@name, 'THEME-COLOR', 'theme-color')='theme-color']/@content"):
        rgb = _parse_single_color(theme_val)
        if rgb:
            color_counts[rgb] += 4
            color_roles[rgb] = "Meta Theme Color"

    # 2. CSS custom properties (--color-*, --bg-*, etc.)
    var_decl_re = re.compile(r"(--[a-zA-Z0-9_-]+)\s*:\s*([^;}{]+)")
    color_token_re = re.compile(r"#[0-9a-fA-F]{3,8}|rgba?\([^)]+\)|hsla?\([^)]+\)")
    for var_name, var_val in var_decl_re.findall(all_css):
        for tok in color_token_re.findall(var_val):
            rgb = _parse_single_color(tok)
            if rgb:
                color_counts[rgb] += 3
                color_roles.setdefault(rgb, _color_role_from_prop(var_name))
                color_tokens.setdefault(rgb, var_name)

    # 3. Standard CSS color properties
    prop_re = re.compile(
        r"(background-color|background|color|border-color|border|fill|stroke|outline-color)\s*:\s*([^;}{]+)",
        flags=re.IGNORECASE,
    )
    for prop_name, prop_val in prop_re.findall(all_css):
        tokens = color_token_re.findall(prop_val)
        if not tokens:
            for word in prop_val.split():
                if word.lower() in NAMED_CSS_COLORS:
                    tokens.append(word)
        for tok in tokens:
            rgb = _parse_single_color(tok)
            if rgb:
                weight = 2 if "background" in prop_name.lower() else 1
                color_counts[rgb] += weight
                color_roles.setdefault(rgb, _color_role_from_prop(prop_name))

    top_items = color_counts.most_common(max_colors)
    total_hits = sum(cnt for _, cnt in top_items) or 1
    raw_pcts = [round((cnt / total_hits) * 100.0, 1) for _, cnt in top_items]
    diff = round(100.0 - sum(raw_pcts), 1)
    if raw_pcts and diff != 0:
        raw_pcts[0] = round(max(0.0, raw_pcts[0] + diff), 1)

    swatches: list[dict[str, Any]] = []
    for idx, (rgb, cnt) in enumerate(top_items):
        r, g, b = rgb
        hex_code = f"#{r:02X}{g:02X}{b:02X}"
        swatches.append(
            {
                "hex": hex_code,
                "rgb": [r, g, b],
                "rgb_text": f"rgb({r}, {g}, {b})",
                "percentage": raw_pcts[idx],
                "count": cnt,
                "role": color_roles.get(rgb, "Warna CSS"),
                "token": color_tokens.get(rgb, ""),
                "text_color": contrast_text_color(rgb),
            }
        )

    return {
        "palette": swatches,
        "total_unique": len(color_counts),
        "all_css": all_css,
    }


def extract_content_and_images(bundle: dict[str, Any]) -> dict[str, Any]:
    doc = bundle["doc"]
    final_url = bundle["final_url"]

    title_list = doc.xpath("//title/text()")
    title = sanitize_text(title_list[0]) if title_list else bundle["hostname"]

    meta_desc = ""
    for desc in doc.xpath("//meta[translate(@name, 'DESCRIPTION', 'description')='description']/@content"):
        meta_desc = sanitize_text(desc)
        if meta_desc:
            break
    if not meta_desc:
        for og_desc in doc.xpath("//meta[@property='og:description']/@content"):
            meta_desc = sanitize_text(og_desc)
            if meta_desc:
                break

    lang_attr = doc.xpath("/html/@lang")
    lang = sanitize_text(lang_attr[0]) if lang_attr else "-"

    # Navigation links
    nav_links: list[dict[str, str]] = []
    seen_nav: set[str] = set()
    for a_el in doc.xpath("//header//a[@href] | //nav//a[@href]"):
        label = sanitize_text(a_el.text_content() or "")
        href = (a_el.get("href") or "").strip()
        if label and len(label) <= 45 and label.lower() not in seen_nav:
            seen_nav.add(label.lower())
            nav_links.append({"label": label, "href": urljoin(final_url, href)})
        if len(nav_links) >= 10:
            break

    # Headings H1-H3
    headings: list[dict[str, str]] = []
    for h_el in doc.xpath("//h1 | //h2 | //h3"):
        txt = sanitize_text(h_el.text_content() or "")
        if txt:
            headings.append({"level": h_el.tag.upper(), "text": txt[:180]})
        if len(headings) >= 24:
            break

    # Substantive paragraphs (skip nav/footer boilerplate)
    paragraphs: list[str] = []
    seen_p: set[str] = set()
    for p_el in doc.xpath("//main//p | //article//p | //section//p | //body//p"):
        if p_el.xpath("ancestor::footer | ancestor::nav"):
            continue
        txt = sanitize_text(p_el.text_content() or "")
        if len(txt) >= 30 and txt not in seen_p:
            seen_p.add(txt)
            paragraphs.append(txt[:420])
        if len(paragraphs) >= 8:
            break

    # CTA / action labels
    ctas: list[str] = []
    seen_cta: set[str] = set()
    for btn_el in doc.xpath("//main//button | //main//a[contains(@class, 'btn') or contains(@class, 'cta') or contains(@class, 'button')] | //button"):
        label = sanitize_text(btn_el.text_content() or "")
        if label and 2 <= len(label) <= 48 and label.lower() not in seen_cta:
            seen_cta.add(label.lower())
            ctas.append(label)
        if len(ctas) >= 8:
            break

    # Images: og:image + <img> tags
    images: list[dict[str, str]] = []
    seen_img: set[str] = set()
    for og_img in doc.xpath("//meta[@property='og:image']/@content"):
        abs_img = urljoin(final_url, og_img.strip())
        if abs_img not in seen_img and not abs_img.startswith("data:"):
            seen_img.add(abs_img)
            images.append({"url": abs_img, "alt": "Open Graph Preview (og:image)", "source": "og:image"})

    for img_el in doc.xpath("//img[@src] | //img[@data-src]"):
        raw_src = (img_el.get("src") or img_el.get("data-src") or "").strip()
        if not raw_src or raw_src.startswith("data:"):
            continue
        abs_img = urljoin(final_url, raw_src)
        if abs_img in seen_img:
            continue
        seen_img.add(abs_img)
        alt_text = sanitize_text(img_el.get("alt") or "") or "(Tanpa teks alt)"
        images.append({"url": abs_img, "alt": alt_text[:120], "source": "<img>"})
        if len(images) >= 12:
            break

    # Inspect the primary hero/OG raster image with Pillow (optional, never blocks analysis)
    hero_inspection: dict[str, Any] | None = None
    hero_image_bytes: bytes | None = None
    for img_info in images[:3]:
        img_url = img_info["url"]
        if img_url.lower().endswith(".svg"):
            continue
        try:
            validate_and_normalize_url(img_url)
            _, img_bytes, _ = bundle["fetcher"](img_url, MAX_IMAGE_BYTES, timeout=5)
            with Image.open(io.BytesIO(img_bytes)) as pil_img:
                rgb_img = pil_img.convert("RGB")
                hero_inspection = {
                    "url": img_url,
                    "width": pil_img.width,
                    "height": pil_img.height,
                    "format": pil_img.format or "IMAGE",
                }
                buf = io.BytesIO()
                rgb_img.save(buf, format="JPEG", quality=88)
                hero_image_bytes = buf.getvalue()
            break
        except (Exception, UnidentifiedImageError):
            continue

    return {
        "title": title,
        "meta_description": meta_desc,
        "lang": lang,
        "nav_links": nav_links,
        "headings": headings,
        "paragraphs": paragraphs,
        "ctas": ctas,
        "images": images,
        "hero_inspection": hero_inspection,
        "hero_image_bytes": hero_image_bytes,
    }


def analyze_design_style_heuristic(
    bundle: dict[str, Any],
    fonts_info: dict[str, Any],
    colors_info: dict[str, Any],
    content_info: dict[str, Any],
) -> dict[str, Any]:
    all_css = colors_info["all_css"].lower()
    palette = colors_info["palette"]

    layout_signals: list[str] = []
    if "display: grid" in all_css or "display:grid" in all_css or "grid-template" in all_css:
        layout_signals.append("CSS Grid")
    if "display: flex" in all_css or "display:flex" in all_css:
        layout_signals.append("Flexbox")
    if "position: sticky" in all_css or "position:sticky" in all_css:
        layout_signals.append("Sticky Positioning")
    media_queries = len(re.findall(r"@media\s*\(", all_css))
    if media_queries:
        layout_signals.append(f"Responsif ({media_queries} @media)")
    if not layout_signals:
        layout_signals.append("Aliran Dokumen Standar")

    radii = [int(m) for m in re.findall(r"border-radius\s*:\s*(\d{1,3})px", all_css)]
    avg_radius = (sum(radii) / len(radii)) if radii else 0.0
    if not radii or avg_radius <= 2:
        radius_profile = "Tajam / Geometris (0-2px)"
    elif avg_radius <= 10:
        radius_profile = f"Sudut Tegas (rata-rata {round(avg_radius)}px)"
    elif avg_radius <= 24:
        radius_profile = f"Sudut Membulat Modern (rata-rata {round(avg_radius)}px)"
    else:
        radius_profile = "Pill / Sangat Membulat"

    has_shadow = "box-shadow" in all_css
    has_blur = "backdrop-filter" in all_css
    elevation = "Flat / Bordered"
    if has_shadow and has_blur:
        elevation = "Layered Shadow + Glassmorphism"
    elif has_shadow:
        elevation = "Soft Elevation (Box Shadow)"
    elif has_blur:
        elevation = "Translucent Backdrop Blur"

    # Determine Light vs Dark polarity from top background colors
    bg_lums = [
        relative_luminance(tuple(c["rgb"]))
        for c in palette
        if "latar" in c["role"].lower() or "token" in c["role"].lower()
    ]
    if not bg_lums and palette:
        bg_lums = [relative_luminance(tuple(palette[0]["rgb"]))]
    avg_bg_lum = sum(bg_lums) / len(bg_lums) if bg_lums else 0.9
    supports_both = "data-theme" in all_css or "prefers-color-scheme" in all_css
    if supports_both:
        polarity = "Adaptif (Terang & Gelap)"
    elif avg_bg_lum < 0.25:
        polarity = "Gelap (Dark Theme)"
    else:
        polarity = "Terang (Light Theme)"

    # Classify archetype from fonts, colors, and structure
    font_names = " ".join(f["name"].lower() for f in fonts_info["detected"])
    has_serif = any(k in font_names for k in ("serif", "playfair", "fraunces", "merriweather", "lora", "georgia"))
    has_mono = any(k in font_names for k in ("mono", "code", "consolas", "courier"))

    if avg_bg_lum < 0.25 and has_mono:
        archetype = "Studio Gelap / Developer Technical"
    elif has_serif and not has_shadow:
        archetype = "Editorial Minimalis / Publikasi"
    elif "CSS Grid" in layout_signals and not has_blur and avg_radius <= 10:
        archetype = "Modern Clean / Swiss Functional"
    elif has_blur or avg_radius > 12:
        archetype = "Kontemporer / SaaS Interaktif"
    else:
        archetype = "Minimalis Konten-Pertama"

    summary = (
        f"Halaman {content_info['title']} memakai gaya {archetype} dengan polaritas {polarity.lower()}, "
        f"struktur {', '.join(layout_signals)}, profil {radius_profile.lower()}, serta elevasi {elevation.lower()}."
    )

    if has_serif:
        rec_fonts = [
            {"name": "Fraunces", "category": "Editorial Serif", "reason": "Cocok untuk tajuk berkarakter hangat dan kontras tinggi."},
            {"name": "Plus Jakarta Sans", "category": "Geometric Sans-Serif", "reason": "Mendampingi judul serif dengan teks antarmuka yang bersih."},
            {"name": "Lora", "category": "Contemporary Serif", "reason": "Menjaga keterbacaan paragraf panjang bergaya editorial."},
        ]
    elif avg_bg_lum < 0.25:
        rec_fonts = [
            {"name": "Space Grotesk", "category": "Technical Display Sans", "reason": "Proporsi geometris tegas untuk antarmuka bertema gelap."},
            {"name": "IBM Plex Sans", "category": "Neo-Grotesque Sans", "reason": "Netral dan presisi untuk label teknis serta data."},
            {"name": "JetBrains Mono", "category": "Monospace", "reason": "Optimal untuk nilai HEX, kode, atau indikator status."},
        ]
    else:
        rec_fonts = [
            {"name": "Plus Jakarta Sans", "category": "Geometric Sans-Serif", "reason": "Seimbang untuk judul maupun paragraf UI modern."},
            {"name": "Inter", "category": "Neo-Grotesque UI Sans", "reason": "Keterbacaan tinggi pada layar desktop maupun ponsel."},
            {"name": "DM Sans", "category": "Low-Contrast Geometric Sans", "reason": "Tampilan bersih tanpa ornamen berlebih."},
        ]

    return {
        "source": "heuristic_local",
        "engine": "Analisis CSS & DOM Lokal (Fallback)",
        "status_note": "Analisis gaya desain dihitung langsung dari stylesheet, variabel warna, dan struktur DOM halaman.",
        "archetype": archetype,
        "polarity": polarity,
        "layout_signals": layout_signals,
        "radius_profile": radius_profile,
        "elevation": elevation,
        "summary": sanitize_text(summary),
        "font_recommendations": rec_fonts,
    }


def build_markdown_document(analysis: dict[str, Any]) -> str:
    meta = analysis["meta"]
    style = analysis["design_style"]
    fonts = analysis["fonts"]
    colors = analysis["colors"]
    content = analysis["content"]
    images = analysis["images"]
    ocr = analysis.get("hero_ocr") or {}

    lines: list[str] = [
        f"# Laporan Analisis Desain & Konten Web: {content['title']}",
        "",
        f"- **URL Target**: {meta['final_url']}",
        f"- **Domain**: `{meta['hostname']}`",
        f"- **Bahasa Dokumen**: `{content['lang']}`",
        f"- **Waktu Analisis**: {meta['analyzed_at']}",
        f"- **Deskripsi Meta**: {content['meta_description'] or '(Tidak tersedia)'}",
        "",
        "## 1. Gaya Desain & Sistem Visual",
        "",
        f"- **Kategori Gaya**: {style['archetype']}",
        f"- **Tema Warna**: {style['polarity']}",
        f"- **Struktur Tata Letak**: {', '.join(style['layout_signals'])}",
        f"- **Karakter Sudut (Border Radius)**: {style['radius_profile']}",
        f"- **Elevasi / Kedalaman**: {style['elevation']}",
        f"- **Mesin Analisis**: {style['engine']}",
        "",
        style["summary"],
        "",
        "## 2. Analisis Font yang Dipakai",
        "",
        "| Nama Font | Peran | Sumber Deteksi |",
        "| --- | --- | --- |",
    ]

    for font in fonts["detected"]:
        lines.append(f"| {sanitize_text(font['name'])} | {sanitize_text(font['role'])} | {sanitize_text(font['source'])} |")

    lines.extend(["", "### Rekomendasi Font Serupa / Pelengkap", ""])
    for rec in style.get("font_recommendations", []):
        lines.append(f"- **{sanitize_text(rec['name'])}** ({sanitize_text(rec['category'])}): {sanitize_text(rec['reason'])}")

    lines.extend(
        [
            "",
            "## 3. Palet Warna yang Dipakai",
            "",
            "| HEX | RGB | Peran | Token / Variabel | Proporsi |",
            "| --- | --- | --- | --- | --- |",
        ]
    )

    if colors:
        for c in colors:
            token = f"`{c['token']}`" if c.get("token") else "-"
            lines.append(f"| `{c['hex']}` | `{c['rgb_text']}` | {sanitize_text(c['role'])} | {token} | {c['percentage']}% |")
    else:
        lines.append("| - | - | Tidak ada deklarasi warna eksplisit ditemukan | - | - |")

    lines.extend(["", "## 4. Isi Halaman (Konten & Struktur)", ""])

    if content["nav_links"]:
        lines.append("### Navigasi Utama")
        lines.append("")
        for nav in content["nav_links"]:
            lines.append(f"- [{nav['label']}]({nav['url'] if 'url' in nav else nav['href']})")
        lines.append("")

    if content["headings"]:
        lines.append("### Struktur Heading (H1 - H3)")
        lines.append("")
        for h in content["headings"]:
            lines.append(f"- **{h['level']}**: {h['text']}")
        lines.append("")

    if content["paragraphs"]:
        lines.append("### Ringkasan Isi Teks")
        lines.append("")
        for para in content["paragraphs"]:
            lines.append(f"> {para}")
            lines.append("")

    if content["ctas"]:
        lines.append("### Tombol / Aksi (CTA)")
        lines.append("")
        lines.append(", ".join(f"`{cta}`" for cta in content["ctas"]))
        lines.append("")

    lines.extend(["## 5. Daftar Gambar pada Halaman", ""])
    if images:
        lines.append("| No | Alt / Keterangan | Sumber | URL Gambar |")
        lines.append("| --- | --- | --- | --- |")
        for idx, img in enumerate(images, start=1):
            lines.append(f"| {idx} | {sanitize_text(img['alt'])} | `{img['source']}` | {img['url']} |")
    else:
        lines.append("Tidak ada elemen gambar (`<img>` atau `og:image`) yang terdeteksi di halaman.")

    if content.get("hero_inspection"):
        hero = content["hero_inspection"]
        lines.extend(
            [
                "",
                f"- **Dimensi Gambar Utama**: {hero['width']}x{hero['height']} px ({hero['format']})",
            ]
        )

    if ocr.get("full_text"):
        lines.extend(["", "### Teks OCR pada Gambar Utama (Amazon Rekognition)", "", "```text", sanitize_text(ocr["full_text"]), "```"])

    lines.append("")
    # Final guard ensuring zero em dashes in generated Markdown.
    return "\n".join(lines).replace("\u2014", " - ")


def save_markdown_export(markdown_text: str, hostname: str, export_dir: str) -> str:
    os.makedirs(export_dir, exist_ok=True)
    slug = re.sub(r"[^a-z0-9-]+", "-", hostname.lower()).strip("-") or "website"
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f"analisis-{slug}-{timestamp}.md"
    filepath = os.path.join(export_dir, filename)
    with open(filepath, "w", encoding="utf-8") as fh:
        fh.write(markdown_text)
    return filename
