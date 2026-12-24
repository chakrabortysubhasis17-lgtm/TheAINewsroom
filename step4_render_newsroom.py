import base64
import hashlib
import inspect
import io
import json
import math
import os
import re
import shutil
import subprocess
import time
from typing import List

from google import genai
from google.genai import types
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from pydantic import BaseModel, Field
import requests
from requests.adapters import HTTPAdapter
from visual_3d_overlays import (
    build_preset_3d_assets,
    classify_3d_situation,
    composite_3d_preset_on_frame,
    composite_slanted_arrow_on_frame,
    render_3d_slanted_arrow,
)

_FRAME_META_BY_PNG: dict[str, dict] = {}

_CF_HTTP = requests.Session()
_CF_HTTP.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=16))
_CF_HTTP.mount("http://", HTTPAdapter(pool_connections=16, pool_maxsize=16))

CREDENTIALS_PATH = r"D:\Projects\AINewsroom\api_credentials.json"
PACKAGE_JSON = "broadcast_package.json"
DOSSIER_JSON = os.path.join("build", "deep_research_dossier.json")
BG_ART_DIR = os.path.join("build", "cf_backgrounds")
OPENERS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "openers")
_EMOTICON_TOKS = {":P", ":D", ":)", ":/", "?!"}

TIMELINE_JSON = os.path.join("build", "timeline.json")
CARDS_DIR = os.path.join("build", "led_cards")
BEAT_CLIPS_DIR = os.path.join("build", "beat_3d_clips")
RAW_STUDIO_MP4 = os.path.join("build", "studio_3d_raw.mp4")

CANVAS_W = 1080
CANVAS_H = 1920
OUTPUT_FPS = 30

# Modern 2026 full-bleed color palettes (borderless flat color blocks + frosted glass)
THEMES = {
    "WEST_BENGAL": {"accent": (218, 34, 58), "hl_bg": (250, 198, 34), "hl_fg": (14, 20, 36), "surface": (12, 18, 34), "tint": (22, 12, 26), "sub": (255, 224, 102)},
    "INDIA": {"accent": (218, 34, 58), "hl_bg": (250, 198, 34), "hl_fg": (14, 20, 36), "surface": (12, 20, 38), "tint": (12, 20, 42), "sub": (255, 224, 102)},
    "WORLD": {"accent": (14, 138, 168), "hl_bg": (250, 198, 34), "hl_fg": (14, 20, 36), "surface": (10, 24, 38), "tint": (10, 26, 40), "sub": (125, 240, 255)},
    "ASTROLOGY": {"accent": (132, 62, 212), "hl_bg": (250, 198, 34), "hl_fg": (20, 12, 42), "surface": (20, 12, 46), "tint": (22, 12, 48), "sub": (255, 226, 110)},
    "WEATHER": {"accent": (18, 124, 198), "hl_bg": (250, 206, 56), "hl_fg": (12, 24, 48), "surface": (10, 26, 48), "tint": (12, 30, 54), "sub": (175, 238, 255)},
    "MARKETS": {"accent": (14, 138, 92), "hl_bg": (250, 206, 56), "hl_fg": (10, 28, 22), "surface": (10, 28, 24), "tint": (8, 30, 24), "sub": (155, 252, 205)},
    "BULLION": {"accent": (182, 112, 16), "hl_bg": (252, 212, 68), "hl_fg": (28, 16, 4), "surface": (26, 18, 8), "tint": (32, 20, 8), "sub": (255, 236, 130)},
    "CULINARY": {"accent": (204, 76, 36), "hl_bg": (252, 206, 72), "hl_fg": (32, 14, 10), "surface": (28, 14, 12), "tint": (34, 16, 12), "sub": (255, 226, 140)},
    "SPORTS_OTT": {"accent": (32, 92, 212), "hl_bg": (250, 202, 40), "hl_fg": (14, 20, 42), "surface": (12, 20, 46), "tint": (14, 24, 52), "sub": (255, 228, 95)},
    "WELLNESS": {"accent": (18, 138, 126), "hl_bg": (250, 210, 74), "hl_fg": (12, 30, 32), "surface": (10, 28, 32), "tint": (10, 30, 34), "sub": (175, 252, 235)},
    # Pink Bulletin (Editorial Blush, Rose-Berry & Champagne Gold)
    "PINK_BULLETIN": {"accent": (196, 42, 108), "hl_bg": (252, 224, 234), "hl_fg": (88, 16, 52), "surface": (44, 16, 34), "tint": (48, 18, 38), "sub": (255, 226, 168)},
    "BEAUTY_WEATHER": {"accent": (196, 48, 112), "hl_bg": (252, 232, 224), "hl_fg": (82, 18, 52), "surface": (42, 16, 36), "tint": (44, 18, 38), "sub": (255, 230, 175)},
    "BEAUTY_GLOBAL": {"accent": (186, 44, 98), "hl_bg": (252, 228, 236), "hl_fg": (78, 16, 48), "surface": (40, 16, 34), "tint": (46, 18, 36), "sub": (255, 228, 168)},
    "FASHION": {"accent": (168, 30, 76), "hl_bg": (252, 236, 208), "hl_fg": (72, 12, 36), "surface": (38, 14, 28), "tint": (42, 14, 30), "sub": (255, 226, 148)},
    "LADIES_GYM": {"accent": (212, 52, 92), "hl_bg": (252, 222, 142), "hl_fg": (56, 12, 34), "surface": (42, 14, 32), "tint": (46, 16, 36), "sub": (255, 228, 148)},
    "EATING_HABITS": {"accent": (28, 134, 88), "hl_bg": (228, 248, 232), "hl_fg": (14, 58, 38), "surface": (16, 36, 28), "tint": (18, 40, 30), "sub": (196, 252, 212)},
    "SELFIE": {"accent": (196, 86, 56), "hl_bg": (254, 234, 212), "hl_fg": (78, 26, 16), "surface": (42, 20, 18), "tint": (46, 22, 20), "sub": (255, 234, 168)},
    "WOMEN_WINS": {"accent": (176, 36, 118), "hl_bg": (254, 224, 118), "hl_fg": (62, 12, 48), "surface": (40, 14, 40), "tint": (44, 16, 44), "sub": (255, 234, 138)},
    # Owl's Box (Midnight Indigo, Warm Amber-Gold & Electric Lilac)
    "OWLS_BOX": {"accent": (168, 108, 252), "hl_bg": (252, 198, 38), "hl_fg": (18, 16, 52), "surface": (16, 14, 44), "tint": (18, 16, 48), "sub": (214, 178, 255)},
    "OTT": {"accent": (196, 46, 82), "hl_bg": (252, 198, 38), "hl_fg": (18, 16, 48), "surface": (20, 14, 38), "tint": (24, 14, 40), "sub": (255, 224, 110)},
    "ANIME": {"accent": (132, 76, 248), "hl_bg": (252, 198, 38), "hl_fg": (18, 16, 52), "surface": (18, 14, 48), "tint": (20, 14, 52), "sub": (152, 244, 255)},
    "TRAVEL": {"accent": (18, 142, 158), "hl_bg": (252, 204, 52), "hl_fg": (12, 28, 40), "surface": (12, 28, 42), "tint": (12, 32, 46), "sub": (160, 246, 255)},
    "REMEDY": {"accent": (36, 138, 78), "hl_bg": (252, 212, 86), "hl_fg": (14, 36, 22), "surface": (14, 32, 24), "tint": (14, 36, 26), "sub": (188, 252, 205)},
    "COMEBACK": {"accent": (214, 96, 28), "hl_bg": (252, 204, 52), "hl_fg": (32, 16, 8), "surface": (28, 16, 14), "tint": (32, 18, 14), "sub": (255, 230, 128)},
}

CF_MODEL_CANDIDATES = [
    ("@cf/black-forest-labs/flux-1-schnell", "steps"),
    ("@cf/bytedance/stable-diffusion-xl-lightning", "num_steps"),
]

SPECIAL_REGIONS_CARD = {
    "ASTROLOGY", "WEATHER", "MARKETS", "BULLION", "CULINARY", "SPORTS_OTT", "WELLNESS",
    "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM", "EATING_HABITS", "SELFIE",
    "OTT", "ANIME", "WOMEN_WINS", "TRAVEL", "COMEBACK", "REMEDY", "PINK_BULLETIN", "OWLS_BOX",
}

BRIGHT_NATURAL_REGIONS = {
    "WEATHER", "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM", "EATING_HABITS",
    "SELFIE", "MARKETS", "BULLION", "TRAVEL", "CULINARY", "REMEDY", "PINK_BULLETIN",
}

EDITION_STYLE_ROTATION = [
    "crisp photorealistic editorial photojournalism with rich atmospheric depth and natural color grading",
    "modern cinematic magazine photography with warm tungsten key lighting and clean shallow depth of field",
    "high-contrast contemporary documentary photography with deep cobalt shadows and golden highlights",
    "clean stylized editorial digital photography with luminous natural daylight and crisp textures",
]


_FONTS_CHECKED = False


def _ensure_pro_google_fonts(fonts_dir: str):
  """One-time automatic fetch of 2050 broadcast & casual handwritten Google Fonts into assets/fonts/."""
  global _FONTS_CHECKED
  if _FONTS_CHECKED:
    return
  _FONTS_CHECKED = True
  os.makedirs(fonts_dir, exist_ok=True)
  font_specs = [
      ("Manrope-ExtraBold.ttf", "https://fonts.googleapis.com/css2?family=Manrope:wght@800"),
      ("Manrope-Bold.ttf", "https://fonts.googleapis.com/css2?family=Manrope:wght@700"),
      ("DMSans-Bold.ttf", "https://fonts.googleapis.com/css2?family=DM+Sans:wght@700"),
      ("DMSans-Medium.ttf", "https://fonts.googleapis.com/css2?family=DM+Sans:wght@500"),
      ("ShantellSans-SemiBold.ttf", "https://fonts.googleapis.com/css2?family=Shantell+Sans:wght@600"),
      ("Outfit-SemiBold.ttf", "https://fonts.googleapis.com/css2?family=Outfit:wght@600"),
      ("Outfit-Medium.ttf", "https://fonts.googleapis.com/css2?family=Outfit:wght@500"),
      ("Kalam-Bold.ttf", "https://fonts.googleapis.com/css2?family=Kalam:wght@700"),
      ("Montserrat-ExtraBold.ttf", "https://fonts.googleapis.com/css2?family=Montserrat:wght@800"),
      ("Poppins-SemiBold.ttf", "https://fonts.googleapis.com/css2?family=Poppins:wght@600"),
      ("Caveat-SemiBold.ttf", "https://fonts.googleapis.com/css2?family=Caveat:wght@600"),
      ("PlayfairDisplay-BoldItalic.ttf", "https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@1,700"),
  ]
  for fname, css_url in font_specs:
    fpath = os.path.join(fonts_dir, fname)
    if os.path.isfile(fpath) and os.path.getsize(fpath) > 10000:
      continue
    try:
      r_css = _CF_HTTP.get(css_url, headers={"User-Agent": "Mozilla/4.0"}, timeout=(4, 6))
      if r_css.status_code != 200:
        continue
      m = re.search(r"url\((https://fonts\.gstatic\.com/[^)]+\.ttf)\)", r_css.text)
      if m:
        r_ttf = _CF_HTTP.get(m.group(1), timeout=(5, 10))
        ttf_bytes = r_ttf.content if r_ttf.status_code == 200 else b""
        if len(ttf_bytes) > 10000:
          with open(fpath, "wb") as out_f:
            out_f.write(ttf_bytes)
          print(f"[Step 4 | Pro Fonts] Downloaded {fname}", flush=True)
    except Exception:
      continue


_RUPEE_FONT_CACHE: dict[int, object] = {}


def _get_rupee_font(base_font):
  sz = max(12, int(getattr(base_font, "size", 28) or 28))
  if sz not in _RUPEE_FONT_CACHE:
    chosen = base_font
    for p in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\NirmalaB.ttf"):
      if os.path.isfile(p):
        chosen = ImageFont.truetype(p, sz)
        break
    _RUPEE_FONT_CACHE[sz] = chosen
  return _RUPEE_FONT_CACHE[sz]


def _draw_tracked_text(draw: ImageDraw.ImageDraw, pos: tuple[int, int], text: str, font, fill, tracking: float = 2.5):
  """Draws stylish letter-spaced uppercase typography with crisp ₹ fallback on casual fonts."""
  x, y = float(pos[0]), pos[1]
  has_rupee = "₹" in text
  r_font, r_dy = None, 0
  if has_rupee:
    r_font = _get_rupee_font(font)
    bb_ref = draw.textbbox((0, 0), "8", font=font)
    bb_r = draw.textbbox((0, 0), "₹", font=r_font)
    r_dy = bb_ref[3] - bb_r[3]
  for ch in text:
    if ch == "₹" and r_font is not None:
      draw.text((int(round(x)), y + r_dy), ch, font=r_font, fill=fill)
      x += draw.textlength(ch, font=r_font) + tracking
    else:
      draw.text((int(round(x)), y), ch, font=font, fill=fill)
      x += draw.textlength(ch, font=font) + tracking


def _tracked_text_width(draw: ImageDraw.ImageDraw, text: str, font, tracking: float = 2.5) -> int:
  if not text:
    return 0
  r_font = _get_rupee_font(font) if "₹" in text else None
  return int(round(
      sum(draw.textlength(ch, font=(r_font if (ch == "₹" and r_font) else font)) for ch in text)
      + tracking * max(0, len(text) - 1)
  ))


def _draw_centered_pill(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font,
    bg_fill,
    fg_fill,
    radius: int = 12,
    tracking: float = 2.2,
    align_left_pad: int | None = None,
):
  """Draws a rounded pill with exact vertical/horizontal ink centering (fixes PIL top-bearing sag)."""
  x1, y1, x2, y2 = box
  if bg_fill is not None:
    draw.rounded_rectangle([x1, y1, x2, y2], radius=radius, fill=bg_fill)
  bb = draw.textbbox((0, 0), text, font=font)
  glyph_h = bb[3] - bb[1]
  ty = y1 + (y2 - y1 - glyph_h) // 2 - bb[1]
  tw = _tracked_text_width(draw, text, font, tracking=tracking) if tracking > 0 else int(round(draw.textlength(text, font=font)))
  tx = (x1 + align_left_pad) if align_left_pad is not None else (x1 + max(0, (x2 - x1 - tw) // 2))
  if tracking > 0:
    _draw_tracked_text(draw, (tx, ty), text, font, fg_fill, tracking=tracking)
  else:
    draw.text((tx, ty), text, font=font, fill=fg_fill)


def load_font(size: int, bold: bool = True, style: str = "sans"):
  """Clean Editorial Font Stack: Manrope + DM Sans (Pro News) | Shantell Sans + Outfit (Casual Shows)."""
  fonts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
  _ensure_pro_google_fonts(fonts_dir)
  if style in ("news_display", "pro_display"):
    candidates = [
        os.path.join(fonts_dir, "Manrope-ExtraBold.ttf"),
        os.path.join(fonts_dir, "DMSans-Bold.ttf"),
        os.path.join(fonts_dir, "Montserrat-ExtraBold.ttf"),
        r"C:\Windows\Fonts\segoeuib.ttf",
    ]
  elif style == "pro_mono":
    # Clean wide-tracked editorial sans for pills, kickers & labels (zero coding-terminal monospace!)
    candidates = [
        os.path.join(fonts_dir, "Manrope-Bold.ttf"),
        os.path.join(fonts_dir, "DMSans-Bold.ttf"),
        os.path.join(fonts_dir, "Poppins-SemiBold.ttf"),
        r"C:\Windows\Fonts\segoeuib.ttf",
    ]
  elif style in ("casual_hand", "magazine_serif", "podcast_condensed"):
    candidates = [
        os.path.join(fonts_dir, "ShantellSans-SemiBold.ttf"),
        os.path.join(fonts_dir, "Kalam-Bold.ttf"),
        os.path.join(fonts_dir, "Outfit-SemiBold.ttf"),
        r"C:\Windows\Fonts\segoesc.ttf",
    ]
  elif style == "casual_body":
    candidates = [
        os.path.join(fonts_dir, "Outfit-SemiBold.ttf" if bold else "Outfit-Medium.ttf"),
        os.path.join(fonts_dir, "DMSans-Bold.ttf" if bold else "DMSans-Medium.ttf"),
        r"C:\Windows\Fonts\segoeui.ttf",
    ]
  elif style == "typewriter":
    candidates = [
        os.path.join(fonts_dir, "CourierPrime-Regular.ttf"),
        r"C:\Windows\Fonts\courbd.ttf",
        r"C:\Windows\Fonts\cour.ttf",
        r"C:\Windows\Fonts\georgiab.ttf",
    ]
  elif style == "italic_serif":
    candidates = [
        os.path.join(fonts_dir, "PlayfairDisplay-BoldItalic.ttf"),
        r"C:\Windows\Fonts\georgiaz.ttf",
        r"C:\Windows\Fonts\georgiai.ttf",
        os.path.join(fonts_dir, "Caveat-SemiBold.ttf"),
    ]
  elif style == "script":
    candidates = [
        os.path.join(fonts_dir, "Caveat-SemiBold.ttf"),
        r"C:\Windows\Fonts\segoesc.ttf",
    ]
  elif style == "body" or bold:
    candidates = [
        os.path.join(fonts_dir, "DMSans-Bold.ttf"),
        os.path.join(fonts_dir, "Manrope-Bold.ttf"),
        os.path.join(fonts_dir, "Poppins-SemiBold.ttf"),
        r"C:\Windows\Fonts\segoeuib.ttf",
    ]
  else:
    candidates = [
        os.path.join(fonts_dir, "DMSans-Medium.ttf"),
        os.path.join(fonts_dir, "Manrope-Bold.ttf"),
        os.path.join(fonts_dir, "Poppins-SemiBold.ttf"),
        r"C:\Windows\Fonts\segoeui.ttf",
    ]
  for path in candidates:
    if os.path.isfile(path):
      return ImageFont.truetype(path, size)
  return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int, tracking: float = 0.0) -> list[str]:
  words = str(text or "").split()
  lines, curr = [], []
  for w in words:
    test = " ".join(curr + [w])
    tw = _tracked_text_width(draw, test, font, tracking=tracking) if tracking > 0 else draw.textlength(test, font=font)
    if tw <= max_width:
      curr.append(w)
    else:
      if curr:
        lines.append(" ".join(curr))
      curr = [w]
  if curr:
    lines.append(" ".join(curr))
  return lines


def load_cloudflare_accounts() -> list[tuple[str, str]]:
  accounts: list[tuple[str, str]] = []
  seen: set[tuple[str, str]] = set()

  def _add(acc: str, tok: str):
    acc, tok = str(acc or "").strip(), str(tok or "").strip()
    if acc and tok and (acc, tok) not in seen:
      seen.add((acc, tok))
      accounts.append((acc, tok))

  for path in (CREDENTIALS_PATH, os.path.join(os.getcwd(), "api_credentials.json"), PACKAGE_JSON):
    if os.path.isfile(path):
      try:
        with open(path, "r", encoding="utf-8") as f:
          data = json.load(f)
        if isinstance(data.get("cloudflare_accounts"), list):
          for entry in data["cloudflare_accounts"]:
            if isinstance(entry, dict):
              _add(
                  entry.get("account_id") or entry.get("cloudflare_account_id") or entry.get("cf_account_id"),
                  entry.get("api_token") or entry.get("cloudflare_api_token") or entry.get("cf_token"),
              )
        _add(
            data.get("cloudflare_account_id") or data.get("cf_account_id"),
            data.get("cloudflare_api_token") or data.get("cf_token") or data.get("cloudflare_api_key"),
        )
        if accounts:
          break
      except Exception:
        continue

  _add(os.environ.get("CLOUDFLARE_ACCOUNT_ID", ""), os.environ.get("CLOUDFLARE_API_TOKEN", ""))
  return accounts


class SingleForensicSceneOutput(BaseModel):
  scene_type: str = Field(
      description="Strictly one of: PERSON (1-2 named individuals), SCENERY (environment/weather/city/food/still-life), EVENT (protest/rally/ceremony/match/disaster/happening), or PERSON_IN_EVENT (1-2 named individuals inside a live event)."
  )
  cloudflare_prompt: str = Field(
      description=(
          "Rich, high-craft 160-230 word AFFIRMATIVE-ONLY photorealistic Cloudflare Flux prompt in flowing Vogue/Reuters editorial prose "
          "covering EVERY applicable detail from the 37-point PERSON, 23-point SCENERY, or 40-point EVENT blueprint. "
          "Front-load shot size, hero face/expression, classy wardrobe, and upper-middle 20%-55% framing in the first 45 words, "
          "then layer tactile skin/fabric texture, natural resting hands, cinematic lighting, and clean unmarked surfaces. "
          "Describe ONLY what IS visible—NEVER write negative phrasing ('no X', 'zero Y', 'never Z', 'without W')."
      )
  )


def _pick_unique_edition_style(edition_id: str) -> str:
  eid_up = (edition_id or "").upper()
  if "PINK" in eid_up:
    return "luminous modern Indian lifestyle magazine photography, soft natural window glow, warm cream and rose tones, shallow depth of field, clean aesthetic"
  if "OWLS" in eid_up:
    return "cozy cinematic late-night photography, warm golden table lamps, soft midnight indigo bokeh, relaxed candid expressions, clean aesthetic"
  seed_int = int(hashlib.md5((edition_id or "daily").encode("utf-8")).hexdigest()[:8], 16)
  return EDITION_STYLE_ROTATION[seed_int % len(EDITION_STYLE_ROTATION)]


FORENSIC_BLUEPRINTS_BLOCK = """
### BLUEPRINT A — IF `PERSON` (1–2 NAMED INDIVIDUALS OR PORTRAIT — FIGURE OUT ALL APPLICABLE DETAILS):
1. Age (exact age or specific bracket) | 2. Ethnicity / Regional Origin | 3. Gender | 4. Height & Limb Proportions | 5. Shoulder Width & Collarbone Prominence | 6. Bust / Chest Proportions | 7. Waist Definition & Torso Length | 8. Hip Width & Pelvic Silhouette | 9. Leg Shape & Arm Tone | 10. Posture & Stance | 11. Face Shape & Forehead Width | 12. Cheekbone & Jawline Structure | 13. Chin Shape & Neck Length | 14. Skin Tone & Undertone | 15. Skin Texture & Pores | 16. Age Lines, Creases & Under-Eye Details | 17. Head Hair Color, Length & Texture | 18. Hair Parting, Volume & Styling (bun, braid, combed back, open waves) | 19. Facial Hair (explicitly state clean-shaven chin/cheeks, light stubble, mustache-only, or full beard for men so Flux NEVER drifts to a lookalike!) | 20. Eyebrow Thickness, Arch & Grooming | 21. Eye Shape, Depth & Eyelid Weight | 22. Eye Color & Eyelash Length | 23. Nose Bridge Width & Tip Shape | 24. Lip Fullness, Shape & Mouth Corners | 25. Facial Expression & Gaze Direction | 26. Makeup Details (kajal/eyeliner, lipstick shade, blush—if applicable) | 27. Eyewear Frame Shape & Rim Style (or explicitly no glasses) | 28. Cultural / Religious Marks (tilak, bindi, sindoor—if applicable) | 29. Jewelry & Accessories (earrings, watch, rings, bangles, sacred thread) | 30. Inner / Primary Garment Type, Fabric & Fit (kurta, saree drape, blouse cut, dress, suit, jersey) | 31. Outer Layer Garment & Color (Nehru jacket, shawl, dupatta, cardigan, blazer) | 32. Lower Garment (pajama, dhoti, skirt, trousers) | 33. Neck Drape / Scarf (uttariya, gamcha, dupatta, stole, tie) | 34. Footwear (sandals, heels, mojaris, formal shoes—when visible) | 35. Hand Gestures & Body Orientation | 36. Camera Framing & Lens Focal Length (e.g. medium close-up, 85mm lens, shallow depth of field) | 37. Lighting Direction & Background Setting.

### BLUEPRINT B — IF `SCENERY` (WEATHER, CITY, TRAVEL, DISHES, MARKETS, BULLION, ASTROLOGY, STILL-LIFE):
1. Setting Type & Environment Category | 2. Geographic Region & Cultural Context | 3. Time of Day | 4. Season & Weather Conditions | 5. Sky Color, Cloud Formations & Horizon Line | 6. Primary Light Source & Direction | 7. Shadow Length, Softness & Contrast | 8. Atmospheric Effects (fog, mist, haze, dust motes, smoke) | 9. Foreground Elements & Ground Texture | 10. Midground Focal Structures & Landmarks | 11. Background Terrain & Distant Horizon Elements | 12. Water Bodies, Reflections & Surface Ripples | 13. Vegetation, Trees & Foliage Density | 14. Architecture Style, Building Materials & Surface Wear | 15. Street Furniture, Vehicles & Man-Made Props | 16. Banners & Cultural Decorations (pure visual motifs, zero garbled text) | 17. Crowd Density & Background Human Activity | 18. Wildlife, Birds & Stray Animals | 19. Color Palette & Dominant Tones | 20. Motion & Dynamic Elements (wind in leaves, flowing water, trailing smoke) | 21. Camera Perspective & Vantage Point (eye-level, aerial, low-angle) | 22. Lens Focal Length & Depth of Field | 23. Photographic Medium & Visual Style.

### BLUEPRINT C — IF `EVENT` OR `PERSON_IN_EVENT` (PROTEST, RALLY, CRICKET/FOOTBALL MATCH, DISASTER, CEREMONY, SUMMIT):
1. Event Type & Exact Occasion | 2. Geographic Region, City & Neighborhood Context | 3. Indoor vs. Outdoor Venue Architecture & Boundaries | 4. Time of Day, Weather & Seasonal Atmosphere | 5. Ground / Flooring Surface & Texture (carpet, grass, mud, marble, asphalt) | 6. Central Focal Structure (stage, podium, mandap, altar, pitch, runway, barricade) | 7. Stage Height, Steps, Railings & Carpet Coverings | 8. Backdrop Artwork, Color Panels & Digital LED Screens (abstract/emblematic visuals, zero garbled text) | 9. Structural Framing (bamboo scaffolding, metal trusses, fabric canopies, shamiana) | 10. Floral Arrangements & Botanical Details (marigold garlands, lotus, petals—if applicable) | 11. Hanging Decorations (festoons, lanterns, chandeliers, bunting, streamers) | 12. Entrance Gates & Arches | 13. Sound & Media Rig (podium microphones, boom mics, speaker stacks, press cameras) | 14. Primary Lighting Setup (warm spotlights, stage beams, floodlights, fairy lights) | 15. Ambient Light Sources (diyas, candles, fire torches, neon signs, streetlamps) | 16. Shadow Contrast, Light Spill & Lens Flare Effects | 17. Primary Subject(s) & Exact Positioning | 18. Primary Subject's Action, Gesture & Facial Expression | 19. Primary Subject's Complete Real-World Anatomy, Facial Hair, Attire, Jewelry & Cultural Marks (apply Blueprint A precision!) | 20. Co-Hosts, Dignitaries, Priests, Players, or Performers | 21. Support Personnel (bodyguards, press photographers, rescue crew, volunteers) | 22. Event-Specific Objects (trophies, ribbons, documents, aircraft, fire hoses, bats/stumps) | 23. Food, Offerings & Refreshment Displays (if applicable) | 24. Crowd / Audience Size, Density & Spatial Layout | 25. Seating Arrangement (plastic chairs, VIP sofas, stands, barricades) | 26. Crowd Demographics | 27. Crowd Attire & Color Variations | 28. Crowd Body Language & Reactions (clapping, cheering, chanting, filming on phones) | 29. Handheld Crowd Props (flags, placards, sparklers, flowers, umbrellas) | 30. Security Barricades, Crowd Control Ropes & Walkways | 31. Foreground Framing Elements (blurred shoulders, raised hands, press lenses) | 32. Background Horizon & Surrounding Structures | 33. Airborne & Atmospheric Particles (confetti, incense smoke, dust, sparks, mist) | 34. Dynamic Motion & Blur (waving flags, running, flying spray) | 35. Dominant Color Palette & Contrast Mood | 36. Camera Angle & Elevation | 37. Camera Distance & Framing | 38. Lens Focal Length & Aperture Depth of Field | 39. Photographic Style & Realism Level | 40. Film Grain, Sharpness & Color Grading Tone.
"""


def generate_cartoon_prompts_with_gemini(story_items: list[dict], edition_id: str = "") -> tuple[dict[int, str], str]:
  """Runs 1 dedicated forensic Gemini Art Director call per segment (parallelized) for uncompromised 150-230w prompts."""
  from concurrent.futures import ThreadPoolExecutor, as_completed
  from step2_gemini_editor import call_gemini_structured, load_gemini_keys
  from prompt_examples_loader import format_section_examples

  keys = load_gemini_keys()
  art_style = _pick_unique_edition_style(edition_id)
  accent_hex = "#F59E0B"
  art_key = "ART_PINK_OWLS" if any(k in str(edition_id).upper() for k in ("PINK", "OWLS")) else "ART_NEWS"
  art_examples = format_section_examples(
      "step4_art_director",
      art_key,
      seed=f"{edition_id}:art",
      header_label=f"VISUAL COMPOSITION EXAMPLES ({art_key} — 2 RANDOMIZED)",
  )

  print(f"[Step 4 - Forensic Art Director] Generating {len(story_items)} dedicated 150-230w Flux prompts in parallel...", flush=True)

  def _build_one_scene(s_idx: int, item: dict) -> tuple[int, str]:
    rk = int(item["story_rank"])
    reg_r = str(item.get("region", "INDIA")).upper()
    locks = list(item.get("visual_locks") or [])
    rot_keys = keys[s_idx % len(keys) :] + keys[: s_idx % len(keys)]

    seg_prompt = f"""
You are the Vogue India / Conde Nast / Reuters Executive Photojournalistic Prompt Architect for **The AI Newsroom** ({edition_id}).
Focus 100% on THIS SINGLE SEGMENT (`art_id={rk}`, `{reg_r}` / `{item.get('category', 'NEWS')}`).
1. Classify `scene_type` (`PERSON`, `SCENERY`, `EVENT`, or `PERSON_IN_EVENT`).
2. **Use FULL forensic depth**—weave every applicable point of the matching blueprint below plus `visual_locks`, `gender_lock`, and `chief_visual_details` into ONE cohesive, classy, magnetic **160–230 word `cloudflare_prompt`**.

{FORENSIC_BLUEPRINTS_BLOCK}

### CLASSY EDITORIAL & FLUX MASTERY RULES (NON-NEGOTIABLE):
1. **FIRST 45 WORDS LOCK THE HERO:** Open immediately with exact shot size (`Medium close-up editorial portrait`, `Waist-up candid portrait`, `Cinematic documentary mid-shot`), exact subject(s) (age, ethnicity, refined facial structure, authentic gaze, classy wardrobe), and action positioned prominently in the **upper-middle band (20%–55% from top)** with clean headroom so vertical 9:16 overlays stay clear of faces.
2. **100% AFFIRMATIVE VISUAL PROSE (NEVER TRIGGER NEGATIVE NOUNS):** Flux renders any noun you mention—so NEVER write negative phrases like `"no text"`, `"zero weapons"`, `"never a soup bowl"`, `"no race bibs"`, `"no wall posters"`, or `"without logos"` inside `cloudflare_prompt`. State ONLY the clean positive reality: `"plain solid unmarked handloom fabric"`, `"natural relaxed empty hands"`, `"smooth matte cream-painted wall"`, `"clean unmarked ceramic plate holding the exact golden paratha roll"`, `"softly blurred atmospheric background"`.
3. **VOGUE / REUTERS TACTILE FINISH (ZERO PLASTIC AI GLOSS):** Describe authentic skin pores, fine hair strands, natural fabric weave (handloom cotton, raw silk, brushed linen, plush terry spa towel), directional golden-hour / warm tungsten / documentary daylight, shallow `85mm f/1.8` or `50mm f/2` full-frame optics, natural bokeh, and refined color harmony blending into: `{art_style}`.
4. **EXACT COUNTS & VISUAL HOOK:** Honor exact counts from facts (e.g., strictly two tankers if story says two). Choose one purposeful composition energy: **Anticipation** (split-second before outcome), **Editorial Contrast**, or **Cinematic Depth** (subtle foreground atmosphere toward lens).
5. **SITUATIONAL CASTING, NATIONALITY & PURPOSE-JUSTIFIED APPEAL (SILENT PHOTOGRAPHY):**
   - **FEMALE_ONLY OVERRIDE (Pink Bulletin & Women's Events):** When `gender_lock` is `FEMALE_ONLY` (including Pinkathon / `WOMEN_WINS`), depict exclusively Indian women achievers/participants in solid unmarked athletic tops or graceful sarees—even if a male founder/organizer is mentioned in text.
   - **FULL HUMAN PORTRAITS & CHARACTER ACTION:** When `visual_locks` specifies a woman/person (`EATING_HABITS`, `CULINARY`, `REMEDY`, `WEATHER`, `TRAVEL`, `BULLION`, `MARKETS`, `ASTROLOGY`), set `scene_type` to `PERSON` or `PERSON_IN_EVENT` and frame her full face, eyes, and upper torso prominently with natural hands. On `OTT`/`ANIME`, depict the lead character(s) mid-scene inside that exact story world.
   - **NAMED PERSON OVERRIDE (Hard News & Sports):** Any named real person (politician, celebrity, athlete, CEO, scientist, victim, scammer, accused, or leader) is depicted with their exact real-world age, gender, ethnicity, facial hair, and authentic setting.
   - **5-TIER SPORTS HIERARCHY & JUMPING FAN FRAMING:** (1) Named athlete/coach likeness & official kit -> (2) 2–3 recognizable current stars of the named club/squad in official kits -> (3) 1–2 stars per side for rival clashes -> (4) strict men's-only / women's-only players -> (5) 20–22-year-old women fans matching city/nationality. Whenever fans are rejoicing/cheering, frame a **wider hips-up / mid-thigh-up jumping mid-shot** with arms raised high so the torso and waist sit prominently in the upper-middle frame; dress her in a **plain solid unmarked team-color fitted athletic cropped jersey** whose lower hem naturally lifts slightly around the sides of her toned waist and beside the navel during the upward jump, with subtle team cheek paint.
   - **NATIONALITY, FAIREST-PER-ETHNICITY COMPLEXION & BRIGHT FRONTAL FILL:** Match ethnicity strictly to geography while ALWAYS casting the **fairest luminous complexion within that ethnicity** paired with bright, even diffused frontal beauty fill-light (never dark backlit shadow on faces):
     * *Sub-Saharan African (Kenyan, Nigerian, South African):* Light warm caramel, pale golden-honey, or soft light-brown luminous complexion with radiant even undertones.
     * *North African / Middle Eastern:* Fair warm ivory to light olive-peach complexion.
     * *South Asian (Indian / Bengali):* Fair warm ivory-wheatish complexion with healthy golden undertones.
     * *East / Southeast Asian:* Fair porcelain to light warm-beige complexion.
     * *European / Western / Oceania:* Fair neutral ivory with a soft rosy sheen.
   - **TRAGEDY / CRASH HUMAN FOREGROUND & UNNAMED DIASPORA OVERRIDE:**
     * *Bus Crashes, Road Accidents & Civic Tragedies (no named male leader):* Always center a **poised-yet-grieving local woman holding her young child** in **graceful, slightly disheveled, dust-streaked everyday cotton attire** in the upper-middle foreground, with the wrecked vehicle, yellow cordon tape, and rescue crew softly blurred behind.
     * *Diaspora, Diplomatic & Community Recognition Stories (no single named male leader):* Cast **poised, fair, stylish young Indian women** in the foreground (or a warm smiling group of Indian women professionals/graduates around the focal point) in tailored modern blazers or graceful sarees, with blurred Capitol/parliament architecture and subtle flags softly behind.
   - **SCULPTED TONED HOURGLASS CONTOURS & WAIST-UP EDITORIAL GLAMOUR (VOGUE / NYKAA / TANISHQ — GLAMOUR, LIFESTYLE, CORPORATE & FANS ONLY):**
     * **Silhouette & Lighting (Points 5–9):** Frame **waist-up or mid-torso** (never tight neck-only crops) on a **toned, sculpted hourglass figure**—slender athletic arms, softly full natural bust-to-waist taper, slim defined waist, prominent collarbones, and gentle hip curve (strictly steering away from waifish/thin and heavy/chubby builds). Pair bright frontal beauty fill with gentle **directional side-key contour modeling** along the collarbones, shoulder curve, and neckline dip.
     * *Lipstick shades, undertones & `COLOR + COLOR` fashion:* Rear close-up framed from nape of neck to upper shoulder blades, hair pinned high, 2–3 neat parallel matte cosmetic pigment swatch bars applied side-by-side on smooth bare upper back, warm golden rim light.
     * *Skincare / Hair / Body Oils / Bath / Remedy:* Toned, sculpted hourglass 20–22-year-old woman (fairest luminous tone for her culture) framed **mid-torso/waist-up** wrapped neatly in a plush white spa towel tucked straight across the upper bust contour with bare collarbones, shoulders, and dewy luminous skin (or satin evening camisole/robe beside steaming brass herbal bowl for bedtime remedy). *(Clinical UTI/period discharge uses serene folded white cotton-towel flat-lay.)*
     * *Two Sisters on Intimate/Private Pink Topics:* Two fair Indian sisters sitting close in a sunlit bedroom corner wrapped neatly in plush white spa towels tucked across the upper bust contour with bare shoulders in candid warm conversation.
     * *Owl's Box 4 Friends at Night:* Four stylish, fair, sculpted-hourglass 20–22-year-old Indian women friends lounging on plush floor cushions in fitted minimal nightwear (thin-strap satin sleep camisoles with contoured V-necklines, soft fitted cotton sleep tops and shorts, loose off-shoulder sleep tees) under warm amber bedside lamps against smooth matte-painted walls.
     * *Corporate / Tech / AI / Markets Portraits:* Vibrant, fair warm ivory-wheatish 22-year-old Indian woman framed **waist-up** with toned hourglass build, glossy styled open hair, healthy radiant look, and a confident relaxed half-smile, wearing **sleek modern fitted corporate wear** (a tailored wrap midi dress or contoured cropped blazer over a fitted sweetheart or deep V-neck silk blouse and minimal gold jewelry) inside a bright sunlit glass office.
     * *Rashi / Bullion / Fashion / Gym / Weather / Travel / Kitchen:* Ethereal sculpted woman in fitted sweetheart-neck midnight-indigo silk saree holding a glowing golden zodiac chakra (Rashi); 24K bridal gold & diamonds resting along luminous collarbones and sculpted scoop neckline (Bullion); fitted deep-U *dori* blouse or waist-hugging saree drape (Fashion); sleek contoured strappy activewear (Gym); chic fitted winter knit/shawl on sunlit misty Kolkata balcony or airy fitted sundress for heat/monsoon (Weather); fitted open-back linen resort wear (Beach/Travel); fitted off-shoulder lounge top presenting the exact featured dish on a clean plate (Kitchen).
6. **STRICT CLOUDFLARE SAFETY FIREWALL:** Describe ONLY concrete garments, towels, lighting, expressions, and lenses. Never write "nude", "nudity", "naked", "sexy", "lust", "seductive", "provocative", "lingerie", "cleavage", or "showing skin".

{art_examples}

SEGMENT TO ILLUSTRATE:
{json.dumps(item, ensure_ascii=False)}
"""
    def _val_one(d: dict) -> bool:
      cf_p = str(d.get("cloudflare_prompt") or "").strip()
      w_cnt = len(cf_p.split())
      if w_cnt < 135:
        print(f"     [Step 4 | Forensic Guard] art_id={rk} prompt too thin ({w_cnt}w < 135w); regenerating full forensic detail...", flush=True)
        return False
      return True

    res = call_gemini_structured(
        keys=rot_keys,
        prompt=seg_prompt,
        schema_cls=SingleForensicSceneOutput,
        validator_fn=_val_one,
        stage_label=f"Step 4 Classy Forensic Art Director (art_id={rk})",
        temperature=0.42,
    )
    vis = str(res.get("cloudflare_prompt") or "").strip()
    # Strip any accidental negative clauses so Flux never hallucinates forbidden objects
    vis = re.sub(r",?\s*\b(?:strictly\s+)?(?:zero|no|never|without)\s+[a-z0-9\s\-/]{2,36}(?=[,.]|$)", "", vis, flags=re.I)
    vis = re.sub(r"\s{2,}", " ", vis).strip(" ,.")
    tail = (
        "Shot on full-frame 85mm f/1.8 lens, upper-middle editorial framing, luminous natural daylight, authentic skin pores, clean unmarked fabrics and smooth serene backgrounds, 8k Vogue editorial photography."
        if reg_r in BRIGHT_NATURAL_REGIONS
        else "Shot on full-frame 50mm f/2 lens, upper-middle documentary framing, rich cinematic lighting, crisp authentic textures, clean unmarked fabrics and surfaces, 8k Reuters photojournalism."
    )
    return rk, f"{vis}. {tail}"

  final_prompts: dict[int, str] = {}
  with ThreadPoolExecutor(max_workers=4) as art_pool:
    futs = {art_pool.submit(_build_one_scene, i, it): int(it["story_rank"]) for i, it in enumerate(story_items)}
    for fut in as_completed(futs):
      rk_done, prompt_done = fut.result()
      final_prompts[rk_done] = prompt_done
      print(f"     [Step 4 | Forensic Ready] art_id={rk_done} ({len(prompt_done.split())} words)", flush=True)

  print(f"     [Art Style Locked] {art_style} | Accent: {accent_hex}", flush=True)
  return final_prompts, accent_hex


def _sanitize_cf_nsfw_terms(prompt: str) -> str:
  """Hard firewall guaranteeing zero explicit/NSFW trigger words ever reach Cloudflare Flux."""
  replacements = (
      (r"\b(nude|nudity|naked|topless|unclothed|undressed|explicit|erotic|nsfw)\b", "editorial"),
      (r"\b(sexy|seductive|sultry|provocative|sensual|lust|lustful)\b", "glamorous"),
      (r"\b(cleavage|lingerie|underwear|bra\s+straps?|skimpy|revealing|showing\s+skin)\b", "elegant attire"),
  )
  cleaned = str(prompt or "")
  for pat, rep in replacements:
    cleaned = re.sub(pat, rep, cleaned, flags=re.I)
  return re.sub(r"\s+", " ", cleaned).strip()


def _soften_cf_prompt(prompt: str) -> str:
  banned = (
      r"\b(blood|bloody|gun|guns|rifle|weapon|weapons|murder|kill|killing|killed|dead|corpse|"
      r"terror|terrorist|bomb|explosion|violence|violent|assault|mob|attack|syringes?|needle|"
      r"handcuffs?|arrested|police|bribe|bribery|scam|fraud)\b"
  )
  return _sanitize_cf_nsfw_terms(re.sub(banned, "dramatic news", prompt, flags=re.I))


def fetch_cloudflare_bg(
    beat: dict, cf_prompt: str, out_jpg: str, cf_state: dict, art_id: int = 0, flux_steps: int = 6
) -> str:
  """Generates crisp aspect-preserved artwork (1080px wide, zero stretching) across all Cloudflare accounts."""
  if os.path.isfile(out_jpg) and os.path.getsize(out_jpg) > 8000:
    return out_jpg
  accounts: list[tuple[str, str]] = cf_state.get("accounts") or []
  if not accounts or not cf_prompt:
    return ""

  safe_base_prompt = _sanitize_cf_nsfw_terms(cf_prompt)
  round_num = 0
  active_prompt = safe_base_prompt[:2200]

  while True:
    accounts = cf_state.get("accounts") or []
    if not accounts:
      raise RuntimeError("All Cloudflare accounts are permanently unauthorized (HTTP 401/403).")
    round_num += 1
    if round_num == 2:
      active_prompt = _soften_cf_prompt(cf_prompt)[:2200]
    elif round_num >= 3:
      reg = str(beat.get("region", "INDIA")).replace("_", " ").lower()
      cat = str(beat.get("category", "NEWS")).lower()
      active_prompt = f"Modern editorial photography representing {reg} {cat}, natural atmospheric lighting, clean uncluttered composition, zero text"

    dead_accounts: list[tuple[str, str]] = []
    start_cursor = cf_state.get("cursor", 0) % len(accounts)

    for model_id, steps_key in CF_MODEL_CANDIDATES:
      short_model = model_id.split("/")[-1]
      for offset in range(len(accounts)):
        acc_idx = (start_cursor + offset) % len(accounts)
        cf_acc, cf_tok = accounts[acc_idx]
        if (cf_acc, cf_tok) in dead_accounts:
          continue
        masked_acc = f"{cf_acc[:6]}...{cf_acc[-4:]}"
        url = f"https://api.cloudflare.com/client/v4/accounts/{cf_acc}/ai/run/{model_id}"
        headers = {"Authorization": f"Bearer {cf_tok}", "Content-Type": "application/json"}
        step_val = min(8, max(4, int(flux_steps))) if steps_key == "steps" else 4
        payload = {"prompt": active_prompt, steps_key: step_val}
        print(f"     [Cloudflare AI] art_id={art_id} | Round {round_num} | Acct {acc_idx + 1}/{len(accounts)} ({masked_acc}) | {short_model}...", flush=True)
        try:
          resp = _CF_HTTP.post(url, headers=headers, json=payload, timeout=(10, 50))
          if resp.status_code == 200:
            raw_bytes = None
            try:
              data = resp.json()
              if isinstance(data, dict) and isinstance(data.get("result"), dict) and "image" in data["result"]:
                raw_bytes = base64.b64decode(data["result"]["image"])
            except Exception:
              pass
            if not raw_bytes and len(resp.content) > 5000:
              raw_bytes = resp.content
            if raw_bytes:
              os.makedirs(os.path.dirname(out_jpg), exist_ok=True)
              img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
              iw, ih = img.size
              new_h = max(640, int(round(ih * (CANVAS_W / max(1, iw)))))
              img = img.resize((CANVAS_W, new_h), Image.Resampling.LANCZOS)
              img.save(out_jpg, "JPEG", quality=94)
              cf_state["cursor"] = acc_idx
              print(f"     [Cloudflare AI] OK -> {os.path.basename(out_jpg)} ({CANVAS_W}x{new_h}) via Acct {acc_idx + 1}", flush=True)
              return out_jpg
          else:
            print(f"     [Cloudflare AI] HTTP {resp.status_code} on Acct {acc_idx + 1}: {resp.text[:140]}", flush=True)
            if resp.status_code in (401, 403):
              dead_accounts.append((cf_acc, cf_tok))
        except Exception as exc:
          print(f"     [Cloudflare AI] Error on Acct {acc_idx + 1}: {str(exc)[:110]}", flush=True)

    for da in dead_accounts:
      if da in cf_state["accounts"]:
        cf_state["accounts"].remove(da)
    time.sleep(2.5)


def is_bbc_news_opener_beat(beat: dict) -> bool:
  bid = str(beat.get("beat_id", ""))
  rk = int(beat.get("story_rank", 0))
  reg = str(beat.get("region", "")).upper()
  return (1 <= rk <= 8) and bid.endswith("_1") and (reg not in SPECIAL_REGIONS_CARD)


def is_show_segment_opener_beat(beat: dict, edition_slot: str) -> bool:
  slot_u = (edition_slot or "").upper()
  bid = str(beat.get("beat_id", ""))
  rk = int(beat.get("story_rank", 0))
  max_seg = 8 if slot_u == "PINK_BULLETIN" else 6
  return (slot_u in ("PINK_BULLETIN", "OWLS_BOX")) and (1 <= rk <= max_seg) and bid.endswith("_1")


def _fit_cover(im: Image.Image, tw: int, th: int, v_bias: float = 0.25) -> Image.Image:
  iw, ih = im.size
  sc = max(tw / max(1, iw), th / max(1, ih))
  nw, nh = int(round(iw * sc)), int(round(ih * sc))
  resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
  left = max(0, (nw - tw) // 2)
  top = max(0, int((nh - th) * v_bias))
  return resized.crop((left, top, left + tw, top + th))


def _build_fullbleed_canvas(
    bg_image_path: str, theme: dict, slot_u: str, art_top_y: int = 0, is_detail_card: bool = False
) -> Image.Image:
  """2050s Spatial Full-Bleed Canvas: edge-to-edge art with dual cinema vignettes (zero opaque bottom boxes)."""
  surf = theme["surface"]
  if not bg_image_path or not os.path.isfile(bg_image_path):
    return Image.new("RGB", (CANVAS_W, CANVAS_H), surf)

  raw = Image.open(bg_image_path).convert("RGB")
  canvas_rgb = _fit_cover(raw, CANVAS_W, CANVAS_H, v_bias=0.22)
  canvas_rgb = ImageEnhance.Color(canvas_rgb).enhance(1.08)
  canvas_rgb = ImageEnhance.Contrast(canvas_rgb).enhance(1.04)
  canvas = canvas_rgb.convert("RGBA")

  scrim = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
  s_draw = ImageDraw.Draw(scrim)

  # Deepened top cinema scrim (y=0..560) keeps white headline ink crisp over bright skies, kitchens & windows
  top_h = 560
  max_top_a = 228 if is_detail_card else 232
  for ry in range(top_h):
    prog = 1.0 - (ry / max(1, top_h))
    s_draw.line([(0, ry), (CANVAS_W, ry)], fill=(*surf, int(max_top_a * (prog ** 1.12))))

  # Lower cinema scrim (y=920..1920) supports floating white-pill checklists & Zone-C captions cleanly
  scrim_start = 920 if is_detail_card else 1040
  max_bot_a = 212 if is_detail_card else 224
  for ry in range(scrim_start, CANVAS_H):
    prog = (ry - scrim_start) / max(1, CANVAS_H - scrim_start)
    s_draw.line([(0, ry), (CANVAS_W, ry)], fill=(*surf, int(min(max_bot_a, max_bot_a * (prog ** 1.12)))))
  return Image.alpha_composite(canvas, scrim).convert("RGB")


def _draw_frosted_glass_box(
    img: Image.Image,
    box: tuple[int, int, int, int],
    radius: int,
    fill_rgba: tuple[int, int, int, int],
    outline_rgba: tuple[int, int, int, int] | None = None,
    blur_radius: int = 18,
    gradient_bottom_boost: int = 0,
    glass_sheen: bool = False,
):
  x1, y1, x2, y2 = [max(0, int(v)) for v in box]
  x2, y2 = min(img.width, x2), min(img.height, y2)
  if x2 <= x1 + 4 or y2 <= y1 + 4:
    return
  bw, bh = x2 - x1, y2 - y1
  crop_blur = img.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(blur_radius)).convert("RGBA")
  if gradient_bottom_boost > 0:
    tint_layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    td = ImageDraw.Draw(tint_layer)
    r_f, g_f, b_f, a_f = fill_rgba
    for ry in range(bh):
      a_cur = min(230, int(a_f + gradient_bottom_boost * (ry / max(1, bh - 1))))
      td.line([(0, ry), (bw, ry)], fill=(r_f, g_f, b_f, a_cur))
  else:
    tint_layer = Image.new("RGBA", (bw, bh), fill_rgba)
  blended = Image.alpha_composite(crop_blur, tint_layer)
  if glass_sheen:
    # Subtle top-glass light reflection so the panel reads like real tinted glass
    sheen = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sheen)
    sheen_h = min(110, bh // 4)
    for ry in range(sheen_h):
      a_s = int(28 * (1.0 - ry / max(1, sheen_h)))
      sd.line([(0, ry), (bw, ry)], fill=(255, 255, 255, a_s))
    blended = Image.alpha_composite(blended, sheen)
  mask = Image.new("L", (bw, bh), 0)
  ImageDraw.Draw(mask).rounded_rectangle([0, 0, bw - 1, bh - 1], radius=radius, fill=255)
  img.paste(blended.convert("RGB"), (x1, y1), mask)
  if outline_rgba:
    ol = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ol)
    od.rounded_rectangle([x1, y1, x2, y2], radius=radius, outline=outline_rgba, width=2)
    if glass_sheen:
      od.line([(x1 + radius, y1 + 1), (x2 - radius, y1 + 1)], fill=(255, 255, 255, 95), width=2)
    img.paste(Image.alpha_composite(img.convert("RGBA"), ol).convert("RGB"))


def _draw_pink_botanical_accents(img: Image.Image):
  """Whisper-clean champagne edge sparkles — zero bulky corner flowers colliding with top pills."""
  ol = Image.new("RGBA", img.size, (0, 0, 0, 0))
  d = ImageDraw.Draw(ol)
  for sx, sy, sr in ((CANVAS_W - 72, 420, 11), (CANVAS_W - 52, 462, 7), (46, 620, 8)):
    pts = [(sx, sy - sr), (sx + sr // 4, sy - sr // 4), (sx + sr, sy), (sx + sr // 4, sy + sr // 4),
           (sx, sy + sr), (sx - sr // 4, sy + sr // 4), (sx - sr, sy), (sx - sr // 4, sy - sr // 4)]
    d.polygon(pts, fill=(255, 230, 155, 165))
  img.paste(Image.alpha_composite(img.convert("RGBA"), ol).convert("RGB"))


def _draw_owls_geometric_accents(img: Image.Image):
  ol = Image.new("RGBA", img.size, (0, 0, 0, 0))
  d = ImageDraw.Draw(ol)
  for t_off, col in ((0, (255, 255, 255, 165)), (62, (186, 132, 255, 185))):
    for row in range(5):
      for col_i in range(row + 1):
        dx, dy = 26 + col_i * 14, 250 + t_off + row * 13
        d.ellipse([dx - 3, dy - 3, dx + 3, dy + 3], fill=col)
  for row in range(6):
    for col_i in range(row + 1):
      dx, dy = CANVAS_W - 28 - col_i * 15, 1170 + row * 14
      d.ellipse([dx - 3, dy - 3, dx + 3, dy + 3], fill=(186, 132, 255, 175))
  for sx, sy, sr, col in (
      (192, 138, 16, (255, 238, 195, 200)), (168, 178, 9, (255, 238, 195, 150)),
      (CANVAS_W - 150, 182, 15, (186, 132, 255, 215)), (CANVAS_W - 190, 224, 8, (255, 255, 255, 160)),
  ):
    pts = [(sx, sy - sr), (sx + sr // 4, sy - sr // 4), (sx + sr, sy), (sx + sr // 4, sy + sr // 4),
           (sx, sy + sr), (sx - sr // 4, sy + sr // 4), (sx - sr, sy), (sx - sr // 4, sy - sr // 4)]
    d.polygon(pts, fill=col)
  img.paste(Image.alpha_composite(img.convert("RGBA"), ol).convert("RGB"))


def _draw_imaginary_artwork_tag(img: Image.Image, margin_x: int = 44):
  """Whisper-subtle handwritten 'Imaginary artwork' note cleanly above the subtitle zone."""
  overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
  o_draw = ImageDraw.Draw(overlay)
  f_art = load_font(16, bold=False, style="script")
  lbl = "Imaginary artwork"
  tw = int(o_draw.textlength(lbl, font=f_art))
  tx, ty = img.width - margin_x - tw, 1432
  o_draw.text((tx + 1, ty + 1), lbl, font=f_art, fill=(4, 6, 12, 95))
  o_draw.text((tx, ty), lbl, font=f_art, fill=(235, 240, 248, 125))
  img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"))


def build_intro_collage_image(bg_paths: list[str], out_jpg: str, edition_slot: str = "MORNING") -> str:
  """Clean full-width 6-photo editorial polaroid collage — ZERO right-side colour bar (WI-04)."""
  valid = [p for p in bg_paths if p and os.path.isfile(p)]
  if not valid:
    return ""
  cw, ch = 996, 860
  slot_u = (edition_slot or "MORNING").upper()
  if slot_u == "PINK_BULLETIN":
    bg_col, grid_col = (52, 20, 40), (88, 40, 70)
    pin_cols = [(244, 134, 178), (255, 224, 140), (252, 246, 240)]
  elif slot_u == "OWLS_BOX":
    bg_col, grid_col = (18, 15, 46), (44, 36, 92)
    pin_cols = [(252, 198, 38), (186, 132, 255), (110, 232, 255)]
  else:
    bg_col, grid_col = (14, 22, 38), (30, 46, 74)
    pin_cols = [(220, 38, 56), (250, 198, 34), (92, 214, 255)]

  canvas = Image.new("RGBA", (cw, ch), (*bg_col, 255))
  g_draw = ImageDraw.Draw(canvas)
  for gx in range(0, cw, 48):
    g_draw.line([(gx, 0), (gx, ch)], fill=(*grid_col, 95), width=1)
  for gy in range(0, ch, 48):
    g_draw.line([(0, gy), (cw, gy)], fill=(*grid_col, 95), width=1)

  if len(valid) >= 6:
    layout = [
        (36, 36, 296, 360, -2.8, 0), (652, 34, 296, 360, 2.6, 1),
        (46, 434, 286, 354, 2.2, 2), (658, 430, 286, 354, -2.4, 0),
        (344, 24, 306, 372, -1.2, 1), (338, 412, 316, 376, 1.5, 2),
    ]
  else:
    layout = [
        (44, 42, 430, 375, -2.4, 0), (510, 38, 430, 375, 2.2, 1),
        (58, 438, 420, 365, 2.0, 2), (506, 432, 426, 368, -1.8, 0),
    ]

  border_px = 10
  for idx, (lx, ly, tw, th, angle, p_idx) in enumerate(layout):
    if idx >= len(valid):
      break
    try:
      im = _fit_cover(Image.open(valid[idx]).convert("RGB"), tw, th, v_bias=0.22)
      fw, fh = tw + border_px * 2, th + border_px * 2
      card = Image.new("RGBA", (fw, fh), (252, 248, 244, 255))
      card.paste(im.convert("RGBA"), (border_px, border_px))
      pad = 28
      sh_layer = Image.new("RGBA", (fw + pad * 2, fh + pad * 2), (0, 0, 0, 0))
      ImageDraw.Draw(sh_layer).rectangle([pad + 6, pad + 10, pad + fw + 6, pad + fh + 10], fill=(4, 6, 14, 155))
      sh_rot = sh_layer.filter(ImageFilter.GaussianBlur(12)).rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

      card_layer = Image.new("RGBA", (fw + pad * 2, fh + pad * 2), (0, 0, 0, 0))
      card_layer.paste(card, (pad, pad), card)
      card_rot = card_layer.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

      px = lx - (card_rot.width - fw) // 2
      py = ly - (card_rot.height - fh) // 2
      canvas.alpha_composite(sh_rot, (px, py))
      canvas.alpha_composite(card_rot, (px, py))

      pin_x, pin_y = lx + fw // 2, ly + 4
      pcol = pin_cols[p_idx % len(pin_cols)]
      ImageDraw.Draw(canvas).ellipse([pin_x - 8, pin_y - 8, pin_x + 8, pin_y + 8], fill=(*pcol, 255), outline=(255, 255, 255, 220), width=2)
    except Exception:
      continue

  os.makedirs(os.path.dirname(out_jpg), exist_ok=True)
  canvas.convert("RGB").save(out_jpg, "JPEG", quality=94)
  return out_jpg


_SEMANTIC_RED_RE = re.compile(
    r"\b(scam|looted|war|blast|dead|killed|burns?|burning|murdered|fake|trap|avoid|"
    r"bleeds?|poison|danger|banned|fraud|heist|stop|fire|panic|wrong|riots?|crash|"
    r"loss|tax|hike|alert|warning|mistake|fail|arrested|trapped|clash|summoned|"
    r"shut|closed|demolition|friction|outage)\b",
    re.I,
)
_SEMANTIC_BLUE_RE = re.compile(
    r"\b(buy|save|savings|relief|win|won|fixed|free|safe|verify|clean|1930|100|"
    r"cure|glow|smart|freehand|hack|fix|check|verified|proof|benefit|bonus|help|target)\b",
    re.I,
)
_SEMANTIC_GOLD_RE = re.compile(
    r"(?::P|\?|!|\b(?:actually|gold|silver|platinum|diamond|rashi|2027|secret|twist|myth|unpopular|rating)\b)",
    re.I,
)
_SOLEMN_OBIT_RE = re.compile(
    r"\b(passes?\s+away|passed\s+away|dies?\s+at|died\s+at|obituary|mourns?|funeral|death\s+toll|tragedy)\b",
    re.I,
)


def _pick_semantic_pill_colors(
    text: str, default_bg: tuple, default_fg: tuple, slot_u: str = "MORNING", full_context: str = ""
) -> tuple[tuple, tuple]:
  """Maps text meaning to semantic colors (Pearl=Obituary, Red=Danger/Shutdown, Blue=Proof/Savings, Gold=Curiosity)."""
  t = str(text or "")
  ctx = f"{t} {full_context or ''}"
  if _SOLEMN_OBIT_RE.search(ctx):
    return (198, 214, 236), (14, 22, 38)
  if _SEMANTIC_RED_RE.search(t):
    if slot_u == "PINK_BULLETIN":
      return (214, 42, 98), (255, 255, 255)
    return (225, 29, 56), (255, 255, 255)
  if _SEMANTIC_BLUE_RE.search(t):
    return (26, 138, 224), (255, 255, 255)
  if _SEMANTIC_GOLD_RE.search(t):
    return (250, 198, 34), (16, 20, 34)
  if slot_u == "PINK_BULLETIN" and default_bg == (250, 198, 34):
    return (232, 68, 128), (255, 255, 255)
  if slot_u == "OWLS_BOX" and default_bg == (250, 198, 34):
    return (142, 82, 248), (255, 255, 255)
  return default_bg, default_fg


def _pick_situational_icon(beat: dict, slot_u: str = "MORNING") -> tuple[str, tuple[int, int, int], str]:
  """Returns (glyph, rgb, sfx_key) for animated floating Indian/2050s situational icons."""
  reg = str(beat.get("region") or "").upper()
  hl = str(beat.get("locked_title") or beat.get("screen_headline") or "")
  blob = f"{hl} {beat.get('hero_stat', '')} {beat.get('category', '')} {beat.get('narration', '')[:200]}"
  if _SOLEMN_OBIT_RE.search(blob):
    return "• • •", (214, 228, 248), ""
  if reg in ("BULLION", "MARKETS") or re.search(r"(?:₹|crore|lakh|gold|silver|platinum|nifty|sensex|scam|looted|budget|rupee)", blob, re.I):
    if reg == "MARKETS" and re.search(r"\b(rally|gain|up|surge|buy)\b", blob, re.I):
      return "↑ ↑ ↑", (74, 222, 128), "coin"
    if reg == "MARKETS" and re.search(r"\b(crash|fall|drop|down|avoid|bleeds)\b", blob, re.I):
      return "↓ ↓ ↓", (255, 84, 104), "alert"
    return "₹ ₹ ₹", (255, 212, 71), "coin"
  if re.search(r"\b(1930|cyber|apk|upi\s+scam|fraud|helpline)\b", blob, re.I):
    return "DIAL 1930", (92, 225, 255), "interface"
  if reg in ("OTT", "ANIME"):
    return "★ ★ ★", (255, 212, 71), "sparkle"
  if reg in ("CULINARY", "EATING_HABITS"):
    return ("20 MIN" if slot_u == "EVENING" else "5 MIN"), (255, 212, 71), "clock"
  if reg == "WEATHER":
    return "❄ °C", (116, 224, 255), "wind"
  if reg == "REMEDY" or (slot_u == "OWLS_BOX" and reg == "ASTROLOGY"):
    return "☾ ✦", (210, 178, 255), "chime"
  if reg in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "SELFIE", "ASTROLOGY"):
    return "✦ ✦ ✦", (255, 226, 152), "sparkle"
  if reg in ("LADIES_GYM", "WOMEN_WINS", "COMEBACK"):
    return "✔ ✔ ✔", (74, 222, 128), "achievement"
  if reg == "SPORTS_OTT" or re.search(r"\b(vs|clash|alliance|seat|derby|match|debate)\b", blob, re.I):
    return "VS", (255, 118, 96), "impact"
  if "?!" in hl:
    return "?!", (255, 188, 56), "gasp"
  if "?" in hl:
    return "? ? ?", (92, 225, 255), "clock"
  if _SEMANTIC_RED_RE.search(hl):
    return "! ! !", (255, 84, 104), "slam"
  return "", (255, 212, 71), ""


def _render_floating_icon_png(glyph: str, rgb: tuple[int, int, int], out_png: str) -> tuple[int, int]:
  """Renders a glowing translucent liquid-glass floating icon badge (₹ ₹ ₹ / ? ? ? / ! ! ! / ★ ★ ★ / ✦ ✦ ✦)."""
  w, h = 290, 108
  img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  ImageDraw.Draw(glow).rounded_rectangle([24, 18, w - 24, h - 18], radius=34, fill=(*rgb, 95))
  img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(14)))
  d = ImageDraw.Draw(img)
  d.rounded_rectangle([28, 22, w - 28, h - 22], radius=30, fill=(10, 16, 32, 168), outline=(*rgb, 215), width=2)
  d.line([(54, 23), (w - 54, 23)], fill=(255, 255, 255, 118), width=1)
  ic_sz = 44 if len(glyph) <= 5 else 34
  if any(ch in glyph for ch in "★✦❄☾✔↑↓•") and os.path.isfile(r"C:\Windows\Fonts\seguisym.ttf"):
    f_ic = ImageFont.truetype(r"C:\Windows\Fonts\seguisym.ttf", ic_sz)
  else:
    f_ic = _get_rupee_font(load_font(ic_sz, bold=True, style="pro_display"))
  bb = d.textbbox((0, 0), glyph, font=f_ic)
  tx = (w - (bb[2] - bb[0])) // 2 - bb[0]
  ty = (h - (bb[3] - bb[1])) // 2 - bb[1]
  d.text((tx + 2, ty + 3), glyph, font=f_ic, fill=(4, 6, 14, 210))
  d.text((tx, ty), glyph, font=f_ic, fill=(*rgb, 255))
  img.save(out_png)
  return w, h


def _draw_modern_headline_lines(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    hl_tokens: set[str],
    font,
    start_x: int,
    start_y: int,
    line_step: int,
    hl_bg: tuple,
    hl_fg: tuple,
    base_fg: tuple = (255, 255, 255),
    use_flat_block: bool = True,
    align_center: bool = False,
    box_w: int = 992,
    tracking: float = 2.2,
    slot_u: str = "MORNING",
    use_dual_font_accent: bool = False,
) -> int:
  """2050s Dual-Font + Semantic Pill Headline Renderer (Red=Danger, Blue=Proof, Gold/Italic-Serif=Curiosity)."""
  _strip_chars = ".,!?:;\"'…—–-"
  def _norm_hl_tok(tok_s: str) -> str:
    tu = tok_s.strip().upper()
    return tu if tu in _EMOTICON_TOKS else tu.strip(_strip_chars)

  base_sz = max(24, int(getattr(font, "size", 56) or 56))
  accent_font = load_font(int(base_sz * 1.06), bold=True, style="italic_serif") if use_dual_font_accent else font

  y = start_y
  max_bottom = start_y
  any_hl_match = any(_norm_hl_tok(w) in hl_tokens for ln in lines for w in ln.split())
  sp_w = draw.textlength(" ", font=font) + tracking * 1.4
  trans_pad = 12.0

  for li, line in enumerate(lines):
    words = line.split()
    if not words:
      y += line_step
      continue
    flags = [
        (True if (use_flat_block and not any_hl_match and li == 0) else (_norm_hl_tok(w) in hl_tokens))
        for w in words
    ]
    w_fonts = [(accent_font if (use_dual_font_accent and flags[wi]) else font) for wi in range(len(words))]
    w_tracks = [(0.6 if (use_dual_font_accent and flags[wi]) else tracking) for wi in range(len(words))]
    w_widths = [_tracked_text_width(draw, w, w_fonts[wi], tracking=w_tracks[wi]) for wi, w in enumerate(words)]

    total_w = 0.0
    for wi, ww in enumerate(w_widths):
      total_w += ww
      if wi < len(words) - 1:
        total_w += sp_w + (trans_pad if (use_flat_block and flags[wi] != flags[wi + 1]) else 0.0)

    x_start = start_x + max(0, (box_w - int(round(total_w))) // 2) if align_center else start_x
    bbox = draw.textbbox((x_start, y), line, font=font)

    x_spans: list[tuple[float, float]] = []
    cx = float(x_start)
    for wi, ww in enumerate(w_widths):
      x_spans.append((cx, cx + ww))
      if wi < len(words) - 1:
        cx += ww + sp_w + (trans_pad if (use_flat_block and flags[wi] != flags[wi + 1]) else 0.0)

    if use_flat_block and any(flags):
      run_fg_map: dict[int, tuple] = {}
      idx_w = 0
      while idx_w < len(words):
        if flags[idx_w]:
          run_end = idx_w
          while run_end + 1 < len(words) and flags[run_end + 1]:
            run_end += 1
          run_txt = " ".join(words[idx_w : run_end + 1])
          p_bg, p_fg = _pick_semantic_pill_colors(run_txt, hl_bg, hl_fg, slot_u=slot_u, full_context=" ".join(lines))
          rx1 = int(round(x_spans[idx_w][0])) - 12
          rx2 = int(round(x_spans[run_end][1])) + 12
          draw.rounded_rectangle([rx1, bbox[1] - 10, rx2, bbox[3] + 10], radius=12, fill=p_bg)
          for km in range(idx_w, run_end + 1):
            run_fg_map[km] = p_fg
          idx_w = run_end + 1
        else:
          idx_w += 1

      for wi, w in enumerate(words):
        wx = int(round(x_spans[wi][0]))
        if flags[wi]:
          _draw_tracked_text(draw, (wx, y), w, w_fonts[wi], run_fg_map.get(wi, hl_fg), tracking=w_tracks[wi])
        else:
          # Crisp 2px dark outline + shadow keeps white words razor-sharp even over bright skies/windows
          for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2), (3, 4)):
            _draw_tracked_text(draw, (wx + ox, y + oy), w, font, (6, 10, 18), tracking=tracking)
          _draw_tracked_text(draw, (wx, y), w, font, base_fg, tracking=tracking)
      max_bottom = max(max_bottom, bbox[3] + 14)
    else:
      for wi, w in enumerate(words):
        wx = int(round(x_spans[wi][0]))
        wf = w_fonts[wi]
        wt = w_tracks[wi]
        if flags[wi]:
          sem_bg, _ = _pick_semantic_pill_colors(w, hl_bg, hl_fg, slot_u=slot_u)
          # Brighten semantic ink for high-contrast floating text without a solid pill
          col = (255, 92, 108) if sem_bg == (225, 29, 56) else ((92, 198, 255) if sem_bg == (26, 138, 224) else hl_bg)
          wy = y - (2 if use_dual_font_accent else 0)
        else:
          col, wy = base_fg, y
        _draw_tracked_text(draw, (wx + 3, wy + 4), w, wf, (4, 6, 14), tracking=wt)
        _draw_tracked_text(draw, (wx + 1, wy + 2), w, wf, (6, 10, 18), tracking=wt)
        _draw_tracked_text(draw, (wx, wy), w, wf, col, tracking=wt)
      max_bottom = max(max_bottom, bbox[3] + 10)
    y += line_step
  return max(y, max_bottom)

def _find_custom_opener_asset(slot_u: str) -> str:
  """Finds your Google Flow branded opener image in assets/openers/ (or assets/) for the active show."""
  assets_root = os.path.dirname(OPENERS_DIR)
  stem_map = {
      "MORNING": ("opener_morning", "morning_opener", "morning_riser_opener", "morning_sun"),
      "PINK_BULLETIN": ("opener_pink", "pink_opener", "pink_bulletin_opener", "pink_girls"),
      "EVENING": ("opener_evening", "evening_opener", "evening_bites_opener", "evening_moon"),
      "OWLS_BOX": ("opener_owls", "owls_opener", "owls_box_opener", "owls_girls"),
  }
  stems = stem_map.get(slot_u, ("opener_morning",))
  for folder in (OPENERS_DIR, assets_root):
    if not os.path.isdir(folder):
      continue
    for stem in stems:
      for ext in (".png", ".jpg", ".jpeg", ".webp"):
        cand = os.path.join(folder, stem + ext)
        if os.path.isfile(cand) and os.path.getsize(cand) > 5000:
          return cand
  return ""


def _render_branded_opener_screen(slot_u: str, out_png: str):
  """Uses your saved Google Flow 9:16 opener directly; falls back to clean branded Pillow card if not saved yet."""
  custom_path = _find_custom_opener_asset(slot_u)
  if custom_path:
    raw_im = Image.open(custom_path).convert("RGB")
    fitted = _fit_cover(raw_im, CANVAS_W, CANVAS_H, v_bias=0.5)
    fitted.save(out_png)
    print(f"[Step 4 | Branded Opener] Loaded custom asset -> {os.path.basename(custom_path)}", flush=True)
    return

  # Built-in fallback if the Google Flow image hasn't been dropped into assets/openers/ yet
  is_pink = slot_u == "PINK_BULLETIN"
  is_owls = slot_u == "OWLS_BOX"
  is_evening = slot_u == "EVENING"

  img = Image.new("RGB", (CANVAS_W, CANVAS_H), (7, 10, 18))
  draw = ImageDraw.Draw(img)
  if is_pink:
    base_top, base_bot = (252, 224, 236), (232, 176, 202)
    face_rgb, rule_rgb, sub_rgb, sh_rgb = (88, 18, 52), (204, 58, 118), (112, 30, 68), (255, 244, 248)
    show_sub = "Pink Bulletin"
  elif is_owls:
    base_top, base_bot = (14, 11, 34), (7, 6, 18)
    face_rgb, rule_rgb, sub_rgb, sh_rgb = (248, 244, 255), (252, 198, 38), (214, 198, 246), (4, 3, 12)
    show_sub = "OWL'S BOX"
  elif is_evening:
    base_top, base_bot = (10, 16, 28), (6, 9, 16)
    face_rgb, rule_rgb, sub_rgb, sh_rgb = (244, 248, 255), (234, 96, 52), (196, 212, 234), (4, 6, 12)
    show_sub = "QUICK EVENING BITES"
  else:
    base_top, base_bot = (28, 108, 176), (16, 32, 58)
    face_rgb, rule_rgb, sub_rgb, sh_rgb = (255, 252, 246), (255, 214, 88), (224, 238, 252), (10, 20, 38)
    show_sub = "MORNING RISER"

  for ry in range(CANVAS_H):
    t = ry / max(1, CANVAS_H - 1)
    draw.line(
        [(0, ry), (CANVAS_W, ry)],
        fill=(
            int(base_top[0] + (base_bot[0] - base_top[0]) * t),
            int(base_top[1] + (base_bot[1] - base_top[1]) * t),
            int(base_top[2] + (base_bot[2] - base_top[2]) * t),
        ),
    )

  if is_pink:
    _draw_pink_botanical_accents(img)
  elif is_owls:
    _draw_owls_geometric_accents(img)
  draw = ImageDraw.Draw(img)

  disp_style = "casual_hand" if (is_pink or is_owls) else "pro_display"
  f_top = load_font(54, bold=True, style="casual_body" if (is_pink or is_owls) else "pro_mono")
  f_main = load_font(126, bold=True, style=disp_style)
  f_sub = load_font(30, bold=True, style="casual_hand" if (is_pink or is_owls) else "pro_mono")

  t1, t2 = "THE AI", "NEWSROOM"
  w1 = _tracked_text_width(draw, t1, f_top, tracking=16.0)
  bb2 = draw.textbbox((0, 0), t2, font=f_main)
  w2, h2 = bb2[2] - bb2[0], bb2[3] - bb2[1]

  mid_y = 880
  y1 = mid_y - 126
  y2 = mid_y - 36 - bb2[1]
  x1 = (CANVAS_W - w1) // 2
  x2 = (CANVAS_W - w2) // 2 - bb2[0]

  draw.rounded_rectangle([CANVAS_W // 2 - 220, y1 - 36, CANVAS_W // 2 + 220, y1 - 31], radius=3, fill=rule_rgb)
  _draw_tracked_text(draw, (x1 + 3, y1 + 4), t1, f_top, sh_rgb, tracking=16.0)
  _draw_tracked_text(draw, (x1, y1), t1, f_top, rule_rgb, tracking=16.0)
  draw.text((x2 + 4, y2 + 6), t2, font=f_main, fill=sh_rgb)
  draw.text((x2, y2), t2, font=f_main, fill=face_rgb)
  draw.rounded_rectangle([CANVAS_W // 2 - 220, mid_y + h2 + 24, CANVAS_W // 2 + 220, mid_y + h2 + 29], radius=3, fill=rule_rgb)

  ws = _tracked_text_width(draw, show_sub, f_sub, tracking=7.0)
  _draw_tracked_text(draw, ((CANVAS_W - ws) // 2, mid_y + h2 + 54), show_sub, f_sub, sub_rgb, tracking=7.0)
  img.save(out_png)


def render_fullbleed_frame(
    beat: dict,
    out_png: str,
    bg_image_path: str = "",
    edition_slot: str = "MORNING",
    force_bbc_opener: bool = False,
) -> tuple[int, int, int, int]:
  """Renders a modern full-bleed 1080x1920 frame and returns the lower scroll viewport (vx1, vy1, vw, vh)."""
  slot_u = (edition_slot or "MORNING").upper()
  is_pink = slot_u == "PINK_BULLETIN"
  is_owls = slot_u == "OWLS_BOX"
  is_evening = slot_u == "EVENING"
  is_news = not (is_pink or is_owls)

  bid = str(beat.get("beat_id", ""))
  is_intro = (bid in ("beat_00_cold_open", "beat_00_intro")) and not force_bbc_opener
  is_outro = (bid == "beat_99_outro") and not force_bbc_opener
  is_opener = force_bbc_opener or is_bbc_news_opener_beat(beat)

  # --- 1. BRANDED SHOW OPENER (beat_00_cold_open & beat_00_intro hold seamlessly on THE AI NEWSROOM) ---
  if is_intro:
    _render_branded_opener_screen(slot_u, out_png)
    return 72, 1480, CANVAS_W - 216, 60

  raw_reg = str(beat.get("region", "")).upper()
  region_key = raw_reg if raw_reg in THEMES else ("WEST_BENGAL" if "BENGAL" in raw_reg else ("WORLD" if "WORLD" in raw_reg else "INDIA"))
  theme = dict(THEMES[region_key])
  if is_evening and is_news and region_key in ("WEST_BENGAL", "INDIA", "WORLD"):
    theme["accent"] = (234, 88, 42)
    theme["surface"] = (14, 24, 30)
    theme["tint"] = (14, 28, 34)

  margin_x = 44
  right_safe_pad = 118  # Wider readable canvas while staying cleanly clear of Reels right icons
  safe_w = CANVAS_W - margin_x - right_safe_pad
  top_pill_y = 296      # Clears HUD pill + calm 3-stack top-right notifications (y=148..256) even at peak 1.055x zoom

  # --- 2. 2050s SPATIAL FULL-BLEED STORY / SEGMENT OPENER (ZERO HEAVY BOXES) ---
  if is_opener:
    img = _build_fullbleed_canvas(bg_image_path, theme, slot_u, art_top_y=0, is_detail_card=False)
    if is_pink:
      _draw_pink_botanical_accents(img)
    elif is_owls:
      _draw_owls_geometric_accents(img)
    bg_clean_png = out_png.replace(".png", "_bg.png")
    img.save(bg_clean_png)
    draw = ImageDraw.Draw(img)

    disp_style = "casual_hand" if (is_pink or is_owls) else "pro_display"
    pill_style = "casual_body" if (is_pink or is_owls) else "pro_mono"

    cat_tag = (beat.get("screen_tag") or beat.get("category") or "UPDATE").upper()
    f_cat = load_font(30, bold=True, style=pill_style)
    cat_tr = 1.8
    cw_tag = _tracked_text_width(draw, cat_tag, f_cat, tracking=cat_tr) + 48
    _draw_frosted_glass_box(img, (margin_x, top_pill_y, margin_x + cw_tag, top_pill_y + 56), 28, (*theme["accent"], 208), (255, 255, 255, 165), blur_radius=12, glass_sheen=True)
    draw = ImageDraw.Draw(img)
    _draw_centered_pill(
        draw, (margin_x, top_pill_y, margin_x + cw_tag, top_pill_y + 56),
        cat_tag, f_cat, None, (255, 255, 255), tracking=cat_tr,
    )

    # Zone A: Upper-Third Bold Floating Title Hook (y=302..470)
    raw_hl = str(beat.get("locked_title") or beat.get("screen_headline") or "LIVE UPDATE").strip()
    if is_pink:
      _keep_upper = {"OTT", "SPF", "DIY", "AC", "PCOS", "UV", "TV", "AI", "BMI", "EU", "US", "UK", "UPI", "G20", "IPL", "ISL", "IST"}
      def _pink_tc_tok(tok: str) -> str:
        return "-".join(p.upper() if p.strip(".,!?:;&").upper() in _keep_upper else p.capitalize() for p in tok.split("-"))
      hl_txt = " ".join(_pink_tc_tok(w) for w in raw_hl.split())
      hl_tr = 1.4
    else:
      hl_txt = raw_hl.upper()
      hl_tr = 2.2
    hl_tokens = {
        (tok.strip().upper() if tok.strip().upper() in _EMOTICON_TOKS else tok.strip(".,!?:;\"'…—–-").upper())
        for ph in (beat.get("locked_highlights") or beat.get("highlight_words") or [])
        for tok in str(ph).split()
        if (tok.strip().upper() in _EMOTICON_TOKS or len(tok.strip(".,!?:;\"'…—–-")) >= 2)
    }
    h_sz = 84 if not is_owls else 86
    f_hl = load_font(h_sz, bold=True, style=disp_style)
    hl_lines = wrap_text(draw, hl_txt, f_hl, safe_w, tracking=hl_tr)
    while len(hl_lines) > 2 and h_sz > 58:
      h_sz -= 4
      f_hl = load_font(h_sz, bold=True, style=disp_style)
      hl_lines = wrap_text(draw, hl_txt, f_hl, safe_w, tracking=hl_tr)

    line_step = int(h_sz * 1.22)
    _draw_modern_headline_lines(
        draw, hl_lines[:2], hl_tokens, f_hl, margin_x, top_pill_y + 72, line_step,
        theme["hl_bg"], theme["hl_fg"], use_flat_block=True, tracking=hl_tr, slot_u=slot_u,
    )

    # Floating Semantic Data Pills tucked cleanly above Zone-C captions (leaving y=380..1220 100% open!)
    hero_stat = (beat.get("hero_stat") or "").upper()
    raw_chips = [str(c).strip().upper() for c in (beat.get("screen_bullets") or []) if str(c).strip()]
    def _num_keys(s: str) -> set[str]:
      return {re.sub(r"[^0-9.]", "", m) for m in re.findall(r"(?:[₹$€£]\s*\d[\d,]*(?:\.\d+)?|\b\d{2,}[\d,]*(?:\.\d+)?)", s)}

    pills: list[str] = []
    used_nums: set[str] = set()
    for rc in ([hero_stat] if hero_stat else []) + raw_chips:
      if not rc:
        continue
      rc_nums = _num_keys(rc)
      if any(rc in ex or ex in rc for ex in pills) or (rc_nums and (rc_nums & used_nums)):
        continue
      pills.append(rc)
      used_nums |= rc_nums
      if len(pills) >= 2:
        break
    pills_y = 1272
    px = margin_x
    for p_txt in pills:
      avail_w = (CANVAS_W - margin_x) - px
      if avail_w < 190:
        break
      p_sz, pl_tr = 27, 1.4
      f_pl = load_font(p_sz, bold=True, style=pill_style)
      while p_sz > 20 and (_tracked_text_width(draw, p_txt, f_pl, tracking=pl_tr) + 44) > avail_w:
        p_sz -= 1
        pl_tr = max(0.6, pl_tr - 0.15)
        f_pl = load_font(p_sz, bold=True, style=pill_style)
      # Word-boundary trim ONLY if still wider than remaining row width (zero mid-word 'DISPL...' cutoffs!)
      if (_tracked_text_width(draw, p_txt, f_pl, tracking=pl_tr) + 44) > avail_w:
        p_words = p_txt.split()
        while len(p_words) > 2 and (_tracked_text_width(draw, " ".join(p_words), f_pl, tracking=pl_tr) + 44) > avail_w:
          p_words.pop()
        p_txt = " ".join(p_words).rstrip(",:-")
      pw = min(avail_w, _tracked_text_width(draw, p_txt, f_pl, tracking=pl_tr) + 44)
      p_bg_s, p_fg_s = _pick_semantic_pill_colors(p_txt, theme["surface"], (248, 251, 255), slot_u=slot_u, full_context=hl_txt)
      _draw_frosted_glass_box(
          img, (px, pills_y, px + pw, pills_y + 60), 30,
          (*p_bg_s, 198), (255, 255, 255, 165), blur_radius=12, glass_sheen=True,
      )
      draw = ImageDraw.Draw(img)
      _draw_centered_pill(draw, (px, pills_y, px + pw, pills_y + 60), p_txt, f_pl, None, p_fg_s, tracking=pl_tr)
      px += pw + 14

    if bg_image_path and os.path.isfile(bg_image_path):
      _draw_imaginary_artwork_tag(img, margin_x=right_safe_pad)
    img.save(out_png)
    hl_end_y = top_pill_y + 72 + len(hl_lines[:2]) * line_step + 14
    _FRAME_META_BY_PNG[out_png] = {
        "bg_clean_png": bg_clean_png,
        "is_opener": True,
        "top_text_box": (margin_x, top_pill_y, CANVAS_W - right_safe_pad, hl_end_y),
        "bottom_text_box": (margin_x, pills_y, min(CANVAS_W - margin_x, max(margin_x + 240, px)), pills_y + 62) if pills else None,
        "forbidden_boxes": [
            (margin_x - 10, top_pill_y - 12, CANVAS_W - right_safe_pad + 12, hl_end_y + 12),
            (margin_x - 10, pills_y - 12, CANVAS_W - margin_x, pills_y + 74),
        ],
    }
    return margin_x, 1290, safe_w, 60

  # --- 3. 2050s SPATIAL FLOATING-OVERLAY DETAIL FRAME (NO HEAVY BOTTOM GLASS SLAB!) ---
  img = _build_fullbleed_canvas(bg_image_path, theme, slot_u, art_top_y=0, is_detail_card=True)
  if is_pink:
    _draw_pink_botanical_accents(img)
  elif is_owls:
    _draw_owls_geometric_accents(img)
  bg_clean_png = out_png.replace(".png", "_bg.png")
  img.save(bg_clean_png)
  draw = ImageDraw.Draw(img)

  disp_style = "casual_hand" if (is_pink or is_owls) else "pro_display"
  pill_style = "casual_body" if (is_pink or is_owls) else "pro_mono"
  body_style = "casual_body" if (is_pink or is_owls) else "sans"

  cat_tag = (beat.get("screen_tag") or beat.get("category") or "DETAIL").upper()
  f_cat = load_font(29, bold=True, style=pill_style)
  cat_tr = 1.6
  cw_tag = _tracked_text_width(draw, cat_tag, f_cat, tracking=cat_tr) + 44
  _draw_frosted_glass_box(img, (margin_x, top_pill_y, margin_x + cw_tag, top_pill_y + 56), 28, (*theme["accent"], 208), (255, 255, 255, 165), blur_radius=12, glass_sheen=True)
  draw = ImageDraw.Draw(img)
  _draw_centered_pill(
      draw, (margin_x, top_pill_y, margin_x + cw_tag, top_pill_y + 56),
      cat_tag, f_cat, None, (255, 255, 255), tracking=cat_tr,
  )

  hero_stat = (beat.get("hero_stat") or "").upper()
  if hero_stat and not is_outro:
    hs_txt = hero_stat[:30].strip()
    max_hs_w = max(230, (CANVAS_W - margin_x) - (margin_x + cw_tag + 16))
    hs_sz, hs_tr = 29, 1.4
    f_hs = load_font(hs_sz, bold=True, style=pill_style)
    while hs_sz > 21 and (_tracked_text_width(draw, hs_txt, f_hs, tracking=hs_tr) + 42) > max_hs_w:
      hs_sz -= 1
      hs_tr = max(0.7, hs_tr - 0.15)
      f_hs = load_font(hs_sz, bold=True, style=pill_style)
    hs_w = min(max_hs_w, _tracked_text_width(draw, hs_txt, f_hs, tracking=hs_tr) + 42)
    hx1 = CANVAS_W - margin_x - hs_w
    hs_bg, hs_fg = _pick_semantic_pill_colors(hs_txt, theme["surface"], theme["sub"], slot_u=slot_u, full_context=str(beat.get("screen_headline") or ""))
    _draw_frosted_glass_box(
        img, (hx1, top_pill_y, CANVAS_W - margin_x, top_pill_y + 56), 28,
        (*hs_bg, 205), (255, 255, 255, 175) if hs_bg != theme["surface"] else (*theme["hl_bg"], 210),
        blur_radius=12, glass_sheen=True,
    )
    draw = ImageDraw.Draw(img)
    _draw_centered_pill(draw, (hx1, top_pill_y, CANVAS_W - margin_x, top_pill_y + 56), hs_txt, f_hs, None, hs_fg if hs_bg != theme["surface"] else theme["sub"], tracking=hs_tr)

  # Zone A: Big Consistent Bold Headline With Solid Semantic Highlight Pills (never shrinks or washes out at 00:02!)
  raw_hl_d = str(beat.get("locked_title") or beat.get("screen_headline") or "KEY DETAILS").strip()
  if is_pink:
    _keep_upper = {"OTT", "SPF", "DIY", "AC", "PCOS", "UV", "TV", "AI", "BMI", "EU", "US", "UK", "UPI", "G20", "IPL", "ISL", "IST"}
    def _pink_tc_tok_d(tok: str) -> str:
      return "-".join(p.upper() if p.strip(".,!?:;&").upper() in _keep_upper else p.capitalize() for p in tok.split("-"))
    hl_txt = " ".join(_pink_tc_tok_d(w) for w in raw_hl_d.split())
    hl_tr = 1.2
  else:
    hl_txt = raw_hl_d.upper()
    hl_tr = 2.0
  hl_tokens = {
      (tok.strip().upper() if tok.strip().upper() in _EMOTICON_TOKS else tok.strip(".,!?:;\"'…—–-").upper())
      for ph in (beat.get("locked_highlights") or beat.get("highlight_words") or [])
      for tok in str(ph).split()
      if (tok.strip().upper() in _EMOTICON_TOKS or len(tok.strip(".,!?:;\"'…—–-")) >= 2)
  }
  h_sz = 74 if is_pink else (78 if is_owls else 76)
  f_hl = load_font(h_sz, bold=True, style=disp_style)
  hl_lines = wrap_text(draw, hl_txt, f_hl, safe_w, tracking=hl_tr)
  while len(hl_lines) > 2 and h_sz > 54:
    h_sz -= 4
    f_hl = load_font(h_sz, bold=True, style=disp_style)
    hl_lines = wrap_text(draw, hl_txt, f_hl, safe_w, tracking=hl_tr)
  hl_line_step = int(h_sz * 1.22)
  y_after_hl = _draw_modern_headline_lines(
      draw, hl_lines[:2], hl_tokens, f_hl, margin_x, top_pill_y + 70, hl_line_step,
      theme["hl_bg"], theme["hl_fg"], use_flat_block=True, tracking=hl_tr,
      slot_u=slot_u, use_dual_font_accent=False,
  )

  swatch_rgb = {
      "BURGUNDY": (128, 0, 32), "MAROON": (128, 0, 24), "BLACK": (24, 24, 28), "CHARCOAL": (48, 52, 62),
      "IVORY": (248, 244, 232), "OFF-WHITE": (245, 240, 228), "WHITE": (252, 252, 252), "SAND": (218, 198, 168),
      "EMERALD": (16, 138, 86), "GREEN": (24, 132, 68), "FOREST GREEN": (22, 86, 52), "SAGE": (136, 168, 138),
      "GOLD": (235, 188, 52), "MUSTARD": (222, 168, 28), "OCHRE": (204, 146, 36), "YELLOW": (245, 206, 38),
      "INDIGO": (48, 46, 148), "NAVY": (24, 44, 108), "ROYAL BLUE": (32, 88, 204), "SKY BLUE": (110, 198, 248),
      "TERRACOTTA": (196, 86, 56), "RUST": (182, 68, 34), "BRONZE": (168, 112, 54), "ROSE": (232, 110, 148),
      "PINK": (244, 136, 178), "BLUSH": (246, 188, 204), "MAGENTA": (192, 28, 108), "TEAL": (22, 138, 142),
      "TURQUOISE": (42, 196, 196), "MINT": (146, 222, 196), "PEACH": (248, 178, 146), "BEIGE": (224, 202, 172),
      "CREAM": (246, 236, 210), "OLIVE": (108, 126, 52), "PURPLE": (124, 52, 168), "PLUM": (108, 28, 84),
      "WINE": (114, 22, 52), "RED": (205, 28, 42), "CRIMSON": (196, 24, 48), "CORAL": (244, 108, 92),
      "LAVENDER": (196, 168, 240), "SILVER": (202, 208, 218),
  }
  if region_key == "FASHION":
    chips = [str(c).strip().upper() for c in (beat.get("screen_bullets") or []) if str(c).strip()][:2]
    cx, cy = margin_x, y_after_hl + 8
    f_sw = load_font(21, bold=True, style=body_style)
    for ch_t in chips:
      sws = [swatch_rgb[k] for k in swatch_rgb if re.search(rf"\b{re.escape(k)}\b", ch_t)][:2]
      if not sws:
        continue
      pw = int(draw.textlength(ch_t, font=f_sw)) + 34 + len(sws) * 26
      if cx + pw > CANVAS_W - right_safe_pad:
        break
      draw.rounded_rectangle([cx, cy, cx + pw, cy + 38], radius=19, fill=(78, 28, 58), outline=(255, 224, 236), width=1)
      tx = cx + 12
      for sc in sws:
        draw.ellipse([tx, cy + 8, tx + 22, cy + 30], fill=sc, outline=(255, 255, 255), width=2)
        tx += 26
      draw.text((tx + 4, cy + 6), ch_t, font=f_sw, fill=(255, 246, 248))
      cx += pw + 12

  vw = (safe_w // 2) * 2
  probe_strip = out_png + "_probe.png"
  _, _, raw_content_h = render_scroll_text_strip(beat, vw, 180, probe_strip, edition_slot=slot_u, measure_only=True)

  zone_b_bottom = 1418  # Gives bigger 35-40px pills & 120px Bento tiles breathing room cleanly above Zone-C captions
  min_zone_b_top = 860  # Keeps hero face, eyes & chin completely unobstructed!
  vy1 = max(min_zone_b_top, zone_b_bottom - max(180, raw_content_h))
  vh = max(160, ((zone_b_bottom - vy1) // 2) * 2)

  if bg_image_path and os.path.isfile(bg_image_path) and not is_outro:
    ov_art = Image.new("RGBA", img.size, (0, 0, 0, 0))
    oa_d = ImageDraw.Draw(ov_art)
    f_art = load_font(15, bold=False, style="script")
    lbl = "Imaginary artwork"
    tw = int(oa_d.textlength(lbl, font=f_art))
    tx, ty = CANVAS_W - margin_x - tw, top_pill_y + 52
    oa_d.text((tx + 1, ty + 1), lbl, font=f_art, fill=(4, 6, 12, 110))
    oa_d.text((tx, ty), lbl, font=f_art, fill=(235, 240, 248, 130))
    img = Image.alpha_composite(img.convert("RGBA"), ov_art).convert("RGB")

  img.save(out_png)
  _FRAME_META_BY_PNG[out_png] = {
      "bg_clean_png": bg_clean_png,
      "is_opener": False,
      "top_text_box": (margin_x, top_pill_y, CANVAS_W - margin_x, y_after_hl + 12),
      "bottom_text_box": (margin_x, vy1, margin_x + vw, vy1 + vh) if raw_content_h > 40 else None,
      "forbidden_boxes": [
          (margin_x - 10, top_pill_y - 12, CANVAS_W - margin_x + 10, y_after_hl + 20),
          (margin_x - 10, vy1 - 14, margin_x + vw + 10, vy1 + vh + 14),
      ],
  }
  return margin_x, vy1, vw, vh


def enrich_timeline_with_briefings(timeline: dict):
  slot_up = str(timeline.get("edition_slot", "")).upper()
  is_dialogue_show = slot_up in ("PINK_BULLETIN", "OWLS_BOX")

  pkg_narration, pkg_takeaways, pkg_visual_stats, pkg_weather_grid, pkg_tips = {}, {}, {}, {}, {}
  if os.path.isfile(PACKAGE_JSON):
    try:
      with open(PACKAGE_JSON, "r", encoding="utf-8") as pf:
        pkg = json.load(pf)
      if pkg.get("intro_beat"):
        pkg_narration["beat_00_intro"] = pkg["intro_beat"].get("narration", "")
        if pkg["intro_beat"].get("card_takeaways"):
          pkg_takeaways["beat_00_intro"] = list(pkg["intro_beat"]["card_takeaways"])
      if pkg.get("outro_beat"):
        pkg_narration["beat_99_outro"] = pkg["outro_beat"].get("narration", "")
      for st in pkg.get("top_stories", []):
        rk = int(st.get("story_rank", 0))
        pkg_tips[rk] = (st.get("fact_safety_caveat", ""), st.get("civic_utility_tip", ""))
        for b_idx, b in enumerate(st.get("beats", [])):
          bid_k = f"beat_{rk:02d}_{b_idx + 1}"
          pkg_narration[bid_k] = b.get("narration", "")
          if b.get("card_takeaways"):
            pkg_takeaways[bid_k] = list(b["card_takeaways"])
          if b.get("visual_stats"):
            pkg_visual_stats[bid_k] = list(b["visual_stats"])
          if b.get("weather_grid"):
            pkg_weather_grid[bid_k] = list(b["weather_grid"])
    except Exception:
      pass

  micro_toc_map = {
      "BEAUTY_WEATHER": "BEAUTY", "FASHION": "FASHION", "BEAUTY_GLOBAL": "GLOBAL",
      "LADIES_GYM": "GYM", "EATING_HABITS": "EATING", "SELFIE": "SELFIE",
      "OTT": "OTT & ANIME", "ANIME": "OTT & ANIME", "WOMEN_WINS": "BONUS WIN",
      "SPORTS_OTT": "SPORTS ADDA", "TRAVEL": "TRAVEL", "WEATHER": "WEATHER",
      "COMEBACK": "COMEBACK", "REMEDY": "BONUS NIGHT",
  }
  max_show_rk = 8 if slot_up == "PINK_BULLETIN" else 6
  story_locked_title: dict[int, tuple[str, list[str]]] = {}
  micro_toc_pills: list[str] = []
  for b in timeline["beats"]:
    rk = int(b.get("story_rank", 0))
    reg = str(b.get("region", "")).upper()
    if is_dialogue_show:
      if 1 <= rk <= max_show_rk and rk not in story_locked_title:
        story_locked_title[rk] = (b.get("screen_headline", ""), b.get("highlight_words") or [])
        micro_toc_pills.append(f"{rk}. {micro_toc_map.get(reg, str(b.get('category', reg)).upper())}")
    elif 1 <= rk <= 8 and reg not in SPECIAL_REGIONS_CARD and rk not in story_locked_title:
      story_locked_title[rk] = (b.get("screen_headline", ""), b.get("highlight_words") or [])

  if slot_up == "EVENING":
    micro_toc_pills = ["BENGAL", "INDIA", "WORLD", "STOCKS & GOLD", "CHILL & DINNER", "WATCHLIST"]

  last_beat_by_rank: dict[int, str] = {}
  for _b_last in timeline["beats"]:
    _rk_last = int(_b_last.get("story_rank", 0))
    if _rk_last > 0:
      last_beat_by_rank[_rk_last] = _b_last["beat_id"]

  for b in timeline["beats"]:
    bid = b["beat_id"]
    rk = int(b.get("story_rank", 0))
    reg = str(b.get("region", "")).upper()
    if not b.get("narration"):
      b["narration"] = pkg_narration.get(bid, "")
    if not b.get("visual_stats") and pkg_visual_stats.get(bid):
      b["visual_stats"] = pkg_visual_stats[bid]
    if not b.get("weather_grid") and pkg_weather_grid.get(bid):
      b["weather_grid"] = pkg_weather_grid[bid]

    if rk in story_locked_title and reg not in SPECIAL_REGIONS_CARD:
      b["locked_title"], b["locked_highlights"] = story_locked_title[rk]
    else:
      b["locked_title"] = b.get("screen_headline", "")
      b["locked_highlights"] = b.get("highlight_words") or []

    _, tip = pkg_tips.get(rk, ("", ""))
    b["briefing_kicker"] = ""
    items: list[tuple[str, str]] = []

    if bid == "beat_00_intro":
      intro_tks = [str(x).strip() for x in (b.get("card_takeaways") or pkg_takeaways.get("beat_00_intro") or []) if str(x).strip()]
      b["intro_subline"] = intro_tks[0] if intro_tks else "Top stories, insights & local adda"
      b["intro_strip_text"] = (
          "  •  ".join(re.sub(r"^\d+\.\s*", "", p) for p in micro_toc_pills[:8])
          if micro_toc_pills
          else "BENGAL  •  INDIA  •  WORLD  •  RASHIFAL  •  WEATHER  •  GOLD & STOCKS"
      )
    elif bid == "beat_99_outro":
      b["briefing_kicker"] = "GOOD NIGHT & SPREAD LOVE" if slot_up == "OWLS_BOX" else "YOUR VOICE MATTERS"
      outro_tks = [str(x).strip() for x in (b.get("card_takeaways") or []) if str(x).strip()][:2]
      if outro_tks:
        for tk in outro_tks:
          items.append(("item", tk))
      elif b.get("dialogue_turns"):
        turns_out = [t for t in b["dialogue_turns"] if str(t.get("line", "")).strip()]
        q_turns = [t for t in turns_out if "?" in str(t.get("line", ""))]
        picked = q_turns[:1] + [t for t in turns_out if t not in q_turns[:1]][-1:]
        for t in (picked if len(turns_out) > 2 else turns_out):
          spk, ln = str(t.get("speaker", "")).upper(), str(t.get("line", "")).strip()
          items.append((f"spk:{spk}", f"{spk.title()}: {ln}"))
      else:
        items.append(("item", b.get("narration", "").strip()))
    elif ("ASTROLOGY" not in reg) and (b.get("card_takeaways") or pkg_takeaways.get(bid)):
      beat_hl = str(b.get("screen_headline", "")).strip()
      if beat_hl and beat_hl.upper() != str(b.get("locked_title", "")).strip().upper():
        b["briefing_kicker"] = beat_hl.upper()
      tk_list = [str(x).strip() for x in (b.get("card_takeaways") or pkg_takeaways.get(bid) or []) if str(x).strip()][:3]
      for tk in tk_list:
        items.append(("item", tk))
      vs_blob = " ".join(str(x) for x in (b.get("visual_stats") or pkg_visual_stats.get(bid) or []))
      if (
          1 <= rk <= 8 and reg not in SPECIAL_REGIONS_CARD and bid == last_beat_by_rank.get(rk) and tip
          and re.search(r"\b(1800[\s-]?\d+|1930|1933|1915|1070|112|100|108|\.gov\.in|\.nic\.in)\b", tip, re.I)
          and not re.search(r"\b(1800[\s-]?\d+|1930|1933|1915|1070|112|100|108|helpline|\.gov\.in|\.nic\.in)\b", " ".join(tk_list) + " " + vs_blob, re.I)
      ):
        items.append(("tip", tip.strip()))
    elif "ASTROLOGY" in reg:
      b["visual_stats"] = []
      narr_full = str(b.get("narration", "")).strip()
      rashi_split = (
          r"(?<=[.!?])\s+(?=(?:For\s+)?(?:Rahu\s+Kaal|Mesh|Brisha|Vrishabha|Mithun|Karkat|Singha|"
          r"Kanya|Tula|Vrishchik|Vrishchika|Dhanu|Makar|Makara|Kumbha|Meen|Meena|Which\s+Rashi)\b)"
      )
      for p in re.split(rashi_split, narr_full):
        if p.strip():
          items.append(("item", p.strip()))
    elif b.get("dialogue_turns"):
      for t in b["dialogue_turns"][:3]:
        spk, ln = str(t.get("speaker", "")).upper(), str(t.get("line", "")).strip()
        if ln:
          items.append((f"spk:{spk}", f"{spk.title()}: {ln}"))
    else:
      for p in re.split(r"(?<=[.!?])\s+", str(b.get("narration", "")).strip()):
        if p.strip():
          items.append(("item", p.strip()))

    b["briefing_items"] = items


def generate_all_frames(timeline: dict) -> tuple[dict[str, str], dict[str, tuple[int, int, int, int]], list[str], list[str]]:
  if os.path.isdir(CARDS_DIR):
    shutil.rmtree(CARDS_DIR, ignore_errors=True)
  os.makedirs(CARDS_DIR, exist_ok=True)
  os.makedirs(BG_ART_DIR, exist_ok=True)
  enrich_timeline_with_briefings(timeline)
  cf_accounts = load_cloudflare_accounts()
  cf_state = {"accounts": list(cf_accounts), "cursor": 0}
  print(f"[Step 4A] Loaded {len(cf_accounts)} Cloudflare account(s) for full-bleed 2026 artwork.", flush=True)

  beat_to_art_id: dict[str, int] = {}
  grouped_stories: dict[int, dict] = {}
  rep_beat_by_art: dict[int, dict] = {}
  news_rank_to_id: dict[int, int] = {}
  extra_key_to_id: dict[tuple, int] = {}
  next_news_id = 1

  for beat in timeline["beats"]:
    rank, reg_key = int(beat.get("story_rank", 0)), str(beat.get("region", "INDIA")).upper()
    if rank <= 0 or rank == 99 or reg_key in SPECIAL_REGIONS_CARD:
      continue
    if rank not in news_rank_to_id:
      news_rank_to_id[rank] = next_news_id
      next_news_id += 1
    beat_to_art_id[beat["beat_id"]] = news_rank_to_id[rank]

  next_extra_id = next_news_id
  for beat in timeline["beats"]:
    rank, reg_key = int(beat.get("story_rank", 0)), str(beat.get("region", "INDIA")).upper()
    if rank in (0, 99) or reg_key not in SPECIAL_REGIONS_CARD:
      continue
    # Cinema/Anime/OTT AND Fashion Beat 2 (color pairings / bare-back swatches) get their own dedicated artwork
    ekey = (rank, reg_key, beat["beat_id"]) if reg_key in ("OTT", "ANIME", "FASHION") else (rank, reg_key)
    if ekey not in extra_key_to_id:
      extra_key_to_id[ekey] = next_extra_id
      next_extra_id += 1
    beat_to_art_id[beat["beat_id"]] = extra_key_to_id[ekey]

  first_news_id = news_rank_to_id.get(1) or (min(beat_to_art_id.values()) if beat_to_art_id else 1)
  for beat in timeline["beats"]:
    rank = int(beat.get("story_rank", 0))
    if rank <= 0:
      beat_to_art_id[beat["beat_id"]] = first_news_id
    elif rank == 99:
      beat_to_art_id[beat["beat_id"]] = 99

  dossier_by_rank: dict[str, dict] = {}
  if os.path.isfile(DOSSIER_JSON):
    try:
      with open(DOSSIER_JSON, "r", encoding="utf-8") as df:
        dossier_by_rank = (json.load(df) or {}).get("stories") or {}
    except Exception:
      dossier_by_rank = {}

  chief_visual_specs: dict[int, dict] = {}
  handoff_path = os.path.join("build", "production_handoff_plan.json")
  if os.path.isfile(handoff_path):
    try:
      with open(handoff_path, "r", encoding="utf-8") as hf:
        for spec in (((json.load(hf) or {}).get("step4_visual_directives") or {}).get("story_visual_specs") or []):
          if isinstance(spec, dict) and spec.get("story_rank"):
            chief_visual_specs[int(spec["story_rank"])] = spec
    except Exception:
      chief_visual_specs = {}

  female_detect_re = re.compile(r"\b(women|woman|female|girl|girls|ind-w|sa-w|sune\s+luus|wolvaardt|mandhana|harmanpreet|actress|sister|brides?|saree|kurti)\b", re.I)
  male_detect_re = re.compile(r"\b(rohit|kohli|virat|bumrah|dhoni|shubman|messi|ronaldo|gukesh|men'?s\s+(?:cricket|hockey|football)|modi|trump|putin|adhikari|suvendu|zelensky|netanyahu|coal\s+miners?|workers?\s+trapped)\b", re.I)

  for beat in timeline["beats"]:
    rank = int(beat.get("story_rank", 0))
    if rank <= 0:
      continue
    aid = beat_to_art_id[beat["beat_id"]]
    reg_key = str(beat.get("region", "INDIA")).upper()
    if aid not in grouped_stories:
      rep_beat_by_art[aid] = beat
      # On multi-topic special segments (e.g. Cinema/LitRPG/OTT or Weather/Tech), only Beat 1 shares rank's primary dossier
      use_rank_dossier = (reg_key not in SPECIAL_REGIONS_CARD) or str(beat.get("beat_id", "")).endswith("_1")
      d_brief = ((dossier_by_rank.get(str(rank)) or {}).get("studied_research_brief") or {}) if use_rank_dossier else {}
      extra_scene_bits = " | ".join(
          p for p in (
              str(d_brief.get("exact_place_time_scale") or "").strip(),
              str(d_brief.get("micro_timeline_and_trigger") or "").strip(),
              str(d_brief.get("ground_human_impact") or "").strip(),
          )
          if p
      )
      grouped_stories[aid] = {
          "story_rank": aid, "region": reg_key, "category": beat.get("category", "NEWS"),
          "emotion": beat.get("emotion", "COZY_INTIMATE"), "headlines": [], "details": [],
          "visual_facts": str(d_brief.get("visual_facts_for_artwork") or d_brief.get("exact_place_time_scale") or ""),
          "scene_details": extra_scene_bits,
      }
    # Dynamically ignore ONLY the final bridge slide on multi-slide (2..5) news stories so next-story teasers never hijack artwork
    rank_beats_cnt = sum(1 for _tb in timeline["beats"] if int(_tb.get("story_rank", 0)) == rank)
    rank_last_bid = next((_tb["beat_id"] for _tb in reversed(timeline["beats"]) if int(_tb.get("story_rank", 0)) == rank), "")
    is_news_bridge_beat = (rank_beats_cnt >= 2 and beat["beat_id"] == rank_last_bid and reg_key not in SPECIAL_REGIONS_CARD)
    if not is_news_bridge_beat:
      if beat.get("screen_headline"):
        grouped_stories[aid]["headlines"].append(beat["screen_headline"])
      grouped_stories[aid]["details"].extend(beat.get("screen_bullets") or [])
    if beat.get("narration") and "story_context" not in grouped_stories[aid]:
      grouped_stories[aid]["story_context"] = str(beat["narration"]).strip()[:520]

  for aid, g_info in grouped_stories.items():
    blob = " ".join(g_info.get("headlines", []) + g_info.get("details", []) + [str(g_info.get("story_context", "")), str(g_info.get("visual_facts", ""))])
    blob_l = blob.lower()
    reg_g = g_info["region"]
    v_locks: list[str] = []

    flag_map = [
        (r"\b(trump|united\s+states|u\.s\.|miami|washington)\b", "United States Stars and Stripes flag"),
        (r"\b(eisenkot|israel|israeli|jerusalem|netanyahu)\b", "Israeli blue-and-white Star of David national flag"),
        (r"\b(modi|india|indian|new\s+delhi)\b", "Indian saffron-white-green Ashoka Chakra tricolor flag"),
        (r"\b(european\s+union|brussels|e\.u\.|india-eu)\b", "European Union blue flag with gold stars"),
        (r"\b(putin|russia|russian|moscow)\b", "Russian white-blue-red tricolor national flag"),
        (r"\b(zelensky|ukraine|ukrainian|kyiv)\b", "Ukrainian blue-and-yellow national flag"),
        (r"\b(british|u\.k\.|london|burnham|starmer)\b", "United Kingdom Union Jack national flag"),
        (r"\b(china|chinese|beijing|xi\s+jinping)\b", "Chinese red national flag"),
        (r"\b(japan|japanese|tokyo)\b", "Japanese white flag with red sun circle"),
        (r"\b(bangladesh|dhaka)\b", "Bangladeshi dark green flag with red circle"),
        (r"\b(canada|canadian|ottawa|carney)\b", "Canadian red-and-white Maple Leaf national flag"),
        (r"\b(sri\s+lanka|dissanayake|colombo)\b", "Sri Lankan lion national flag"),
    ]
    matched_flags = [fl for pat, fl in flag_map if re.search(pat, blob_l)]
    if len(matched_flags) >= 2 and re.search(r"\b(summit|talks|meet|pact|deal|visit|g20|bilateral)\b", blob_l):
      v_locks.append(f"with the {matched_flags[0]} and the {matched_flags[1]} standing side-by-side on poles in the background")

    if re.search(r"\b(indigo|flights?\s+cancelled|flight\s+disrupt|airline\s+outage)\b", blob_l):
      v_locks.append("crowded modern Indian airport departure hall with stranded travelers beside suitcases looking up at blank flight boards")
    if re.search(r"\b(oil\s+tankers?|strait\s+of\s+hormuz|naval\s+mines?)\b", blob_l):
      tanker_cnt = "two" if re.search(r"\b(two|2)\s+(?:oil\s+)?(?:tankers?|vessels?|ships?)\b", blob_l) else "giant"
      v_locks.append(f"{tanker_cnt} maritime oil tankers at dusk in the Strait of Hormuz with dramatic flames and dark smoke on open sea")

    is_true_sports = (reg_g == "SPORTS_OTT") or (
        reg_g not in SPECIAL_REGIONS_CARD
        and (
            "SPORTS" in str(g_info.get("category", "")).upper()
            or bool(re.search(r"\b(cricket\s+match|odi|test\s+match|t20|wicket|century|ipl|asia\s+cup|hockey|isl|mohun\s+bagan|east\s+bengal|barcelona|real\s+madrid|arsenal|liverpool|manchester)\b", blob_l))
        )
    )
    is_women_sport = bool(re.search(r"\b(women'?s|ind-w|sa-w|u-19\s+women|u-19\s+girls|wpl|femen[ií]|mandhana|harmanpreet|bhavika\s+ahire|sune\s+luus|wolvaardt|bonmati)\b", blob_l))
    is_fans_mentioned = bool(re.search(r"\b(fans?|supporters?|spectators?|stadium\s+crowd|home\s+crowd)\b", blob_l))
    is_fans_rejoicing = bool(re.search(
        r"\b(fans?|supporters?|crowd)\s+(?:are\s+)?(?:rejoic|celebrat|erupt|cheer|go(?:ing)?\s+wild|flood\s+the\s+streets|party)|"
        r"\b(rejoic|celebrat|wild\s+celebrations?)\w*\s+(?:by|among|of)\s+(?:the\s+)?(?:fans?|supporters?|crowd)\b",
        blob_l,
    ))
    has_named_athlete = bool(re.search(
        r"\b(kohli|virat|rohit\s+sharma|bumrah|dhoni|shubman|gill|hardik|pandya|suryakumar|pant|jadeja|ashwin|"
        r"mandhana|harmanpreet|bhavika\s+ahire|sune\s+luus|wolvaardt|gukesh|praggnanandhaa|neeraj\s+chopra|sindhu|"
        r"messi|ronaldo|mbappe|yamal|pedri|raphinha|arteta|travis\s+head|glenn\s+phillips|sunil\s+chhetri|shami|siraj)\b",
        blob_l,
    ))
    if is_true_sports:
      has_mb = bool(re.search(r"\bmohun\s+bagan\b", blob_l))
      has_eb = bool(re.search(r"\beast\s+bengal\b", blob_l))
      is_ind_team = bool(re.search(r"\b(india|indian|ind-w|ind\s+vs|rohit|kohli|virat|mandhana|harmanpreet|bumrah|u-19|under-19|bcci)\b", blob_l))

      if is_fans_rejoicing and not has_named_athlete:
        kit_desc = (
            "plain solid unmarked electric royal blue athletic cropped fan jerseys with saffron-orange accents"
            if is_ind_team
            else ("plain solid unmarked maroon-and-green athletic cropped fan jerseys" if has_mb else ("plain solid unmarked red-and-gold athletic cropped fan jerseys" if has_eb else "plain solid unmarked team-color athletic cropped fan jerseys"))
        )
        v_locks.append(
            f"wider hips-up mid-leap action shot of ecstatic, fair 20-to-22-year-old women fans with toned sculpted hourglass figures matching the team's city and nationality jumping with both arms raised high under golden stadium floodlights, wearing fitted {kit_desc} whose lower hem naturally lifts slightly around the sides of her toned waist beside the navel during the upward jump, subtle team cheek paint, waving flags in jubilant celebration, candid sports magazine photography"
        )
      elif is_fans_mentioned and not has_named_athlete:
        kit_desc = (
            "bright electric royal blue Indian national team jerseys"
            if is_ind_team
            else ("maroon-and-green Mohun Bagan jerseys" if has_mb else ("red-and-gold East Bengal jerseys" if has_eb else "authentic team jerseys"))
        )
        v_locks.append(
            f"enthusiastic 20-to-22-year-old women fans matching the team's city and nationality cheering passionately in packed stadium stands wearing {kit_desc}, vibrant floodlit sports photography"
        )
      else:
        if is_ind_team:
          v_locks.append("wearing bright electric royal blue Indian national team jersey with saffron-orange shoulder accents")
        if re.search(r"\b(cricket|odi|test\s+match|t20|wicket|century|asia\s+cup|rohit|kohli|virat|mandhana)\b", blob_l):
          v_locks.append("holding a wooden willow cricket bat with batting pads and helmet beside wooden cricket stumps on a green pitch")
        if has_mb and has_eb:
          v_locks.append("Kolkata football derby players in maroon-and-green striped jerseys competing against players in red-and-gold halved jerseys inside a packed floodlit stadium")
        elif has_mb:
          v_locks.append("wearing maroon and dark green vertical striped Mohun Bagan football jersey")
        elif has_eb:
          v_locks.append("wearing red and gold halved East Bengal football jersey")
        elif not has_named_athlete:
          v_locks.append("showcase 2 to 3 recognizable current star players from the exact named club or national squad in authentic match kits")

    is_clinical_intimate = bool(re.search(
        r"\b(period|menstrual|urinary|burning|vaginal|nipple|pelvic|uti|discharge|gynaecologist)\b",
        blob_l,
    ))
    is_sister_intimate = bool(re.search(
        r"\b(intimate|innerwear|hygiene|chafing|bra\s+fit|body\s+care|post[\s-]shower|skin\s+comfort)\b",
        blob_l,
    ))
    is_color_swatch_beat = bool(re.search(
        r"\b(lipstick|lip\s+shades?|undertone|color\s+pair|color\s+code|color\s+combo|shade\s+match|\+\s*(?:ivory|gold|indigo|rust|beige|cream|mint|silver|red|sand|white|maroon|ochre|charcoal|blush|pink))\b",
        blob_l,
    ))

    if reg_g == "WEATHER":
      if re.search(r"\b(kolkata|bengal|hooghly|howrah)\b", blob_l):
        v_locks.append(
            "poised, fair 21-year-old Bengali woman wrapped in a chic winter shawl holding a warm ceramic mug on a misty Kolkata balcony, Howrah Bridge and soft winter morning skyline blurred behind her, editorial lifestyle photography"
        )
      else:
        v_locks.append(
            "attractive, fair 21-year-old Indian woman in stylish winter layering standing against a misty Indian morning hills skyline in golden light, editorial lifestyle photography"
        )
    elif reg_g in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL") and is_clinical_intimate:
      v_locks.append(
          "serene sunlit pastel wellness flat-lay featuring neatly folded soft white organic cotton towels, a ceramic bowl of warm water, fresh chamomile flowers, and a warm herbal tea cup on a clean cream linen surface, pure editorial wellness still life, no people"
      )
    elif reg_g in ("BEAUTY_WEATHER", "FASHION", "BEAUTY_GLOBAL") and is_color_swatch_beat:
      v_locks.append(
          "close-up luxury beauty editorial shot from behind of a fair 21-year-old Bengali woman, dark hair swept up neatly in a loose high bun, framed strictly from the nape of the neck to the upper shoulder blades, featuring 2 to 3 neat smooth parallel matte cosmetic pigment swatch bars applied side-by-side across her smooth bare upper back in the exact featured shades, warm golden studio rim light, 85mm macro beauty photography, zero text"
      )
    elif reg_g == "BEAUTY_WEATHER" and is_sister_intimate:
      v_locks.append(
          "two fair Indian sisters sitting close together on a neat cushioned bedroom corner, wrapped neatly in plush white spa towels showing bare shoulders, hair loosely twisted up, leaning in warmly in candid post-shower conversation, soft sunlit afternoon Vogue India editorial photography"
      )
    elif reg_g == "BEAUTY_WEATHER":
      v_locks.append(
          "stunning, fair 21-year-old Bengali woman with luminous dewy glowing skin and dark hair loosely pinned up, wrapped neatly in a plush white spa towel showing bare shoulders and collarbones in a warm sunlit vanity bathroom, captivating natural gaze, luxury skincare magazine commercial photography, 85mm shallow depth of field"
      )
    elif reg_g == "BEAUTY_GLOBAL":
      v_locks.append(
          "mid-torso editorial portrait of a toned, sculpted hourglass 21-year-old woman matching the exact featured country and culture with the fairest luminous complexion for her ethnicity (light warm caramel-honey for Kenyan/Nigerian/African, fair warm ivory-olive for Moroccan/Middle Eastern, fair porcelain for Korean/Japanese, fair ivory-wheatish for Indian), bright even diffused frontal beauty fill-light with subtle collarbone contour modeling, wrapped neatly in a plush white spa towel tucked straight across the upper bust contour with bare shoulders and luminous dewy skin, luxury skincare magazine photography"
      )
    elif reg_g == "FASHION":
      v_locks.append(
          "glamorous, fair 21-year-old Bengali woman modeling the exact featured saree drape, deep-U dori blouse cut, waist pleats, or ethnic fusion silhouette with confident editorial posture, warm sunlit Kolkata aesthetic, Vogue India fashion photography"
      )
    elif reg_g == "SELFIE":
      v_locks.append(
          "radiant, fair 21-year-old Bengali woman captured in the exact featured flattering portrait angle with warm golden window light and soft bokeh, high-fashion editorial portrait photography"
      )
    elif reg_g == "LADIES_GYM":
      v_locks.append(
          "fit, attractive 21-year-old Indian woman with fair-wheatish complexion in a sleek fitted strappy athletic top and leggings in a bright sunlit studio or clean bedroom, holding light dumbbells with poised natural standing posture, commercial fitness editorial photography, realistic anatomy"
      )
    elif reg_g in ("EATING_HABITS", "CULINARY"):
      v_locks.append(
          "medium waist-up editorial portrait of a charming, fair 21-year-old Bengali woman in a relaxed off-shoulder lounge top at a sunlit Kolkata kitchen table presenting the exact freshly prepared featured dish on a clean ceramic plate, warm Vogue lifestyle photography"
      )
    elif reg_g == "WOMEN_WINS":
      v_locks.append(
          "exclusively Indian women achievers and women participants in plain solid unmarked pastel athletic tops or graceful handloom sarees, triumphant warm golden daylight photojournalism"
      )
    elif reg_g == "ASTROLOGY":
      v_locks.append(
          "ethereal, fair 21-year-old Bengali woman dressed in a flowing midnight-indigo and gold silk saree holding a softly glowing golden zodiac chakra wheel against a starry indigo cosmic backdrop, luxury editorial portrait"
      )
    elif reg_g == "BULLION":
      v_locks.append(
          "glamorous, fair 22-year-old Bengali woman wearing intricate 24K gold bridal necklaces resting on luminous bare collarbones and bare shoulders with diamond accents in warm golden boutique lighting, Tanishq campaign photography"
      )
    elif reg_g == "MARKETS":
      v_locks.append(
          "waist-up editorial portrait of a vibrant, fair warm ivory-wheatish 22-year-old Indian corporate woman with a toned sculpted hourglass build, glossy styled open hair, bright frontal beauty fill-light, and confident relaxed half-smile, wearing a sleek fitted tailored wrap dress or contoured cropped blazer over a fitted sweetheart-neck silk blouse and minimal gold jewelry inside a sunlit modern glass office with a softly blurred glowing emerald-and-ruby 3D candlestick chart behind her"
      )
    elif reg_g == "TRAVEL":
      v_locks.append(
          "stylish, fair 22-year-old Bengali woman in chic travel attire or breezy open-back linen resort wear gazing over the featured Bengal or Indian riverfront, heritage courtyard, beach, or misty hills in golden morning light, Conde Nast Traveller editorial"
      )
    elif reg_g == "REMEDY":
      v_locks.append(
          "radiant, fair 21-year-old Bengali woman wrapped neatly in a plush white spa towel showing bare shoulders or soft satin evening robe in warm lamp-lit Kolkata bedroom glow, beside a small brass bowl of golden herbal oil and fresh herbs on a wooden table against a smooth matte-painted wall, luxury wellness editorial"
      )
    elif reg_g in ("OTT", "ANIME"):
      v_locks.append(
          "cinematic high-drama mid-shot featuring the lead protagonist in action inside the exact featured film, anime, LitRPG fantasy, or series world, rich atmospheric cinema lighting, clean unmarked surfaces"
      )
    elif reg_g == "OWLS_BOX":
      v_locks.append(
          "four stylish, fair 20-to-22-year-old Indian women friends lounging naturally on plush floor cushions in minimal everyday nightwear — thin-strap satin sleep camisoles, soft cotton sleep tops with sleep shorts, and loose off-shoulder sleep tees — under warm amber bedside table lamps in a cozy Kolkata room with smooth matte-painted walls"
      )

    if re.search(r"\b(tomorrow\s+watch|tomorrow'?s\s+watchlist|3-point\s+watchlist)\b", blob_l) and reg_g not in ("ASTROLOGY", "MARKETS", "BULLION"):
      v_locks.append("poised, fair 22-year-old Bengali woman in smart casual evening wear by a window overlooking Kolkata's dusk skyline with a warm mug, atmospheric editorial lifestyle shot, zero text")

    female_editorial_regions = (
        "PINK_BULLETIN", "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM",
        "EATING_HABITS", "SELFIE", "WOMEN_WINS", "ASTROLOGY", "BULLION", "REMEDY",
        "WEATHER", "MARKETS", "CULINARY", "TRAVEL", "OWLS_BOX",
    )
    if is_true_sports:
      if is_women_sport or ((is_fans_mentioned or is_fans_rejoicing) and not has_named_athlete):
        g_info["gender_lock"] = "FEMALE_ONLY"
      else:
        g_info["gender_lock"] = "MALE_ONLY"
    elif reg_g in female_editorial_regions:
      g_info["gender_lock"] = "FEMALE_ONLY"
    elif male_detect_re.search(blob) and not re.search(r"\bmamata\b", blob_l):
      g_info["gender_lock"] = "MALE_ONLY"
      if re.search(r"\b(coal\s+miners?|miners?|colliery|workers?\s+trapped|rescue\s+workers?)\b", blob_l):
        v_locks.append("grieving working-class Bengali families including a poor mother clutching her young son in a worn faded dust-stained cheap cotton saree outside cordoned mine gates alongside male Indian NDRF rescue workers in plain unmarked orange-and-navy coveralls and yellow hard hats")
    elif female_detect_re.search(blob) or re.search(r"\bmamata\b", blob_l):
      g_info["gender_lock"] = "FEMALE_ONLY"
    elif reg_g not in SPECIAL_REGIONS_CARD and not male_detect_re.search(blob):
      # Unnamed bus crash / civic tragedy -> graceful disheveled local woman with child in foreground
      if re.search(r"\b(bus\s+crash|road\s+accident|pile[\s-]up|collision|stampede|building\s+collapse|fire\s+tragedy|lives\s+lost|dtc\s+bus)\b", blob_l):
        g_info["gender_lock"] = "FEMALE_ONLY"
        v_locks.append(
            "cinematic documentary mid-shot placing a poised-yet-grieving local Indian woman holding her young child in the upper-middle foreground, wearing graceful slightly disheveled dust-streaked everyday cotton attire, with the cordoned wrecked bus and rescue workers softly blurred behind in overcast daylight"
        )
      # Unnamed corporate / AI / tech / startup news -> vibrant polished modern corporate woman portrait
      elif re.search(r"\b(chatgpt|openai|ai\s+market|data\s+risk|corporate|tech\s+users|startup|it\s+sector|digital\s+fraud|software|office)\b", blob_l):
        g_info["gender_lock"] = "FEMALE_ONLY"
        v_locks.append(
            "waist-up editorial portrait of a vibrant, fair warm ivory-wheatish 22-year-old Indian corporate woman with a toned sculpted hourglass build, glossy styled open hair, bright diffused frontal fill-light, and confident relaxed half-smile, wearing a sleek fitted tailored wrap dress or contoured cropped blazer over a fitted sweetheart-neck silk blouse inside a bright sunlit modern glass tech office"
        )
      # Unnamed diaspora / parliament / diplomatic recognition -> poised stylish Indian women in foreground/background
      elif re.search(r"\b(diaspora|recogniz\w*\s+indian|indian[\s-]american|house\s+recogni|congress\s+honor|community\s+resolution|indian\s+origin)\b", blob_l):
        g_info["gender_lock"] = "FEMALE_ONLY"
        v_locks.append(
            "waist-up editorial portrait of poised, fair, stylish young Indian women professionals wearing tailored modern blazers and graceful handloom sarees with warm proud smiles in the foreground and softly blurred smiling Indian women community members behind them against grand sunlit Capitol or parliament pillars and subtle national flags"
        )
    c_spec = chief_visual_specs.get(int(rep_beat_by_art[aid].get("story_rank", 0))) if aid in rep_beat_by_art else None
    if c_spec and reg_g not in ("WEATHER", "ASTROLOGY", "MARKETS", "BULLION"):
      # Pass Chief Editor's visual details to Art Director (skip raw "no X" bans so Flux never draws banned gear)
      if c_spec.get("mandatory_visual_details"):
        g_info["chief_visual_details"] = str(c_spec["mandatory_visual_details"]).strip()[:240]
    if v_locks:
      g_info["visual_locks"] = v_locks

  manifest_path = os.path.join(BG_ART_DIR, "cf_manifest.json")
  fp_hash = hashlib.md5(
      json.dumps(
          {
              "edition_id": timeline.get("edition_id", ""),
              "stories": {
                  str(a): [i.get("headlines", [])[:2], str(i.get("story_context", ""))[:120]]
                  for a, i in sorted(grouped_stories.items())
              },
          },
          sort_keys=True,
      ).encode("utf-8")
  ).hexdigest()
  prev_hash = ""
  if os.path.isfile(manifest_path):
    try:
      with open(manifest_path, "r", encoding="utf-8") as mf:
        prev_hash = str(json.load(mf).get("fingerprint", ""))
    except Exception:
      prev_hash = ""

  prev_ed_id = ""
  if os.path.isfile(manifest_path):
    try:
      with open(manifest_path, "r", encoding="utf-8") as mf:
        prev_ed_id = str(json.load(mf).get("edition_id", ""))
    except Exception:
      prev_ed_id = ""
  keep_existing_cf = (
      os.environ.get("KEEP_CF_IMAGES", "").strip().lower() in ("1", "true", "yes")
      or (bool(prev_ed_id) and prev_ed_id == str(timeline.get("edition_id", "")))
  )
  if prev_hash != fp_hash and not keep_existing_cf:
    for fname in os.listdir(BG_ART_DIR):
      if fname.endswith(".jpg"):
        try:
          os.remove(os.path.join(BG_ART_DIR, fname))
        except OSError:
          pass
    with open(manifest_path, "w", encoding="utf-8") as mf:
      json.dump({"fingerprint": fp_hash, "edition_id": timeline.get("edition_id", "")}, mf, indent=2)
  elif keep_existing_cf:
    print(f"[Step 4A] Keeping existing Cloudflare images in {BG_ART_DIR} for {prev_ed_id or 'current run'}.", flush=True)

  missing_stories = [
      info for aid, info in sorted(grouped_stories.items())
      if not (os.path.isfile(os.path.join(BG_ART_DIR, f"story_bg_{aid:02d}.jpg")) and os.path.getsize(os.path.join(BG_ART_DIR, f"story_bg_{aid:02d}.jpg")) > 8000)
  ]
  cartoon_prompts: dict[int, str] = {}
  if missing_stories and cf_state["accounts"]:
    cartoon_prompts, _ = generate_cartoon_prompts_with_gemini(missing_stories, edition_id=timeline.get("edition_id", ""))

  story_bg_map: dict[int, str] = {}
  for aid, rep_beat in sorted(rep_beat_by_art.items()):
    bg_jpg = os.path.abspath(os.path.join(BG_ART_DIR, f"story_bg_{aid:02d}.jpg"))
    story_bg_map[aid] = fetch_cloudflare_bg(rep_beat, cartoon_prompts.get(aid, ""), bg_jpg, cf_state, art_id=aid, flux_steps=8)

  slot_raw = (timeline.get("edition_slot") or "MORNING").upper()
  ordered_intro_bgs: list[str] = []
  ordered_intro_labels: list[str] = []
  ordered_intro_headlines: list[str] = []
  ordered_intro_highlights: list[list[str]] = []
  seen_intro_ranks: set[int] = set()
  for beat in timeline["beats"]:
    rk_b = int(beat.get("story_rank", 0))
    if rk_b <= 0 or rk_b == 99:
      continue
    aid_b = beat_to_art_id.get(beat["beat_id"])
    bg_p = story_bg_map.get(aid_b, "") if aid_b is not None else ""
    if rk_b not in seen_intro_ranks and bg_p and os.path.isfile(bg_p):
      seen_intro_ranks.add(rk_b)
      ordered_intro_bgs.append(bg_p)
      _stamp_labels = {
          "BEAUTY_WEATHER": "Glow & Self-Care",
          "FASHION": "Style & Drape",
          "BEAUTY_GLOBAL": "Global Secret",
          "LADIES_GYM": "Gym & Fitness",
          "EATING_HABITS": "Smart Eating",
          "SELFIE": "Filming & Portraits",
          "OTT": "Cinema & OTT",
          "ANIME": "Anime Pick",
          "WOMEN_WINS": "Inspiring Story",
          "SPORTS_OTT": "Sports Adda",
          "TRAVEL": "Weekend Escape",
          "COMEBACK": "Comeback Hero",
          "REMEDY": "Didi's Remedy",
          "BULLION": "Gold & Silver",
          "CULINARY": "20-Min Dinner",
          "ASTROLOGY": "12-Rashi Check",
      }
      reg_k = str(beat.get("region") or "").upper()
      raw_reg_lbl = _stamp_labels.get(reg_k) or str(beat.get("region") or beat.get("category") or "TOP STORY").replace("_", " ").upper()
      ordered_intro_labels.append(raw_reg_lbl)
      ordered_intro_headlines.append(str(beat.get("locked_title") or beat.get("screen_headline") or raw_reg_lbl).strip())
      ordered_intro_highlights.append(list(beat.get("locked_highlights") or beat.get("highlight_words") or []))

  print(f"[Step 4A] Rendering {len(timeline['beats'])} modern full-bleed 1080x1920 frames...", flush=True)
  frame_map: dict[str, str] = {}
  viewport_map: dict[str, tuple[int, int, int, int]] = {}
  for beat in timeline["beats"]:
    aid = beat_to_art_id[beat["beat_id"]]
    bg_use = "__STACK_STAGE__" if (beat["beat_id"] == "beat_00_intro" and ordered_intro_bgs) else story_bg_map.get(aid, "")
    png_path = os.path.abspath(os.path.join(CARDS_DIR, f"{beat['beat_id']}.png"))
    frame_map[beat["beat_id"]] = png_path
    viewport_map[beat["beat_id"]] = render_fullbleed_frame(beat, png_path, bg_image_path=bg_use, edition_slot=slot_raw)

    if is_show_segment_opener_beat(beat, slot_raw):
      opener_png = os.path.abspath(os.path.join(CARDS_DIR, f"{beat['beat_id']}_opener.png"))
      render_fullbleed_frame(beat, opener_png, bg_image_path=story_bg_map.get(aid, ""), edition_slot=slot_raw, force_bbc_opener=True)

  return frame_map, viewport_map, ordered_intro_bgs, ordered_intro_labels, ordered_intro_headlines, ordered_intro_highlights


def render_scroll_text_strip(
    beat: dict,
    vw: int,
    vh: int,
    out_png: str,
    edition_slot: str = "MORNING",
    measure_only: bool = False,
    reveal_layers_prefix: str = "",
    out_layers: list[str] | None = None,
) -> tuple[int, int, int]:
  """2050s All-Glassy Spatial Checklist + 2x2 Glass Bento + 8-Station Weather (larger bold non-blending fonts)."""
  if is_bbc_news_opener_beat(beat) or beat.get("beat_id") in ("beat_00_intro", "beat_00_cold_open"):
    if not measure_only:
      Image.new("RGBA", (vw, vh + 4), (0, 0, 0, 0)).save(out_png)
    return vh, 0, 0

  slot_u = (edition_slot or "MORNING").upper()
  is_pink = slot_u == "PINK_BULLETIN"
  is_owls = slot_u == "OWLS_BOX"
  is_evening = slot_u == "EVENING"
  is_casual = is_pink or is_owls
  reg_up = str(beat.get("region", "")).upper()
  w_grid = beat.get("weather_grid") or []
  v_stats = [str(s).strip() for s in (beat.get("visual_stats") or []) if str(s).strip()][:4]

  ott_score_str = ""
  if reg_up in ("OTT", "ANIME") and beat.get("beat_id") != "beat_99_outro":
    hay = " ".join(v_stats + [str(beat.get("hero_stat", ""))] + [str(c) for c in (beat.get("screen_bullets") or [])] + [str(beat.get("narration", ""))])
    m_sc = re.search(r"(\d+(?:\.\d+)?)\s*(?:/\s*10|out\s+of\s+10)", hay, re.I)
    if m_sc:
      ott_score_str = m_sc.group(1)

  has_widget = beat.get("beat_id") != "beat_99_outro" and "ASTROLOGY" not in reg_up and bool(w_grid or ott_score_str or v_stats)
  dense_bento = bool((len(v_stats) >= 3) or w_grid or ott_score_str)

  kicker_style = "casual_hand" if is_casual else "pro_mono"
  body_style = "casual_body" if is_casual else "sans"
  kicker_tr = 1.8 if is_casual else 2.4
  body_tr = 0.6
  font_kicker = load_font(28 if has_widget else 33, bold=True, style=kicker_style)
  font_body = load_font(38 if dense_bento else (41 if has_widget else 44), bold=True, style=body_style)
  line_h = 46 if dense_bento else (50 if has_widget else 54)
  item_gap = 10 if dense_bento else 14
  pad_x, pad_top, pad_bot = 4, 6, 10
  max_w = vw - (pad_x * 2) - 94

  # 2050s Liquid Smoked-Glass Palette (translucent tinted glass + specular rim + bold non-blending ink)
  if is_pink:
    tile_bg = (58, 20, 44, 168)
    tile_border = (255, 212, 232, 165)
    hdr_pill_bg = (196, 48, 112, 220)
    lbl_col = (255, 226, 148, 255)
    bullet_col = (252, 184, 214, 255)
    num_badge_col = (212, 62, 128, 255)
  elif is_owls:
    tile_bg = (22, 18, 58, 172)
    tile_border = (202, 158, 255, 165)
    hdr_pill_bg = (124, 58, 237, 224)
    lbl_col = (255, 212, 71, 255)
    bullet_col = (196, 148, 255, 255)
    num_badge_col = (138, 86, 246, 255)
  elif is_evening:
    tile_bg = (14, 26, 36, 168)
    tile_border = (255, 198, 168, 155)
    hdr_pill_bg = (228, 86, 38, 224)
    lbl_col = (255, 212, 71, 255)
    bullet_col = (255, 212, 71, 255)
    num_badge_col = (44, 128, 204, 255)
  else:
    tile_bg = (14, 24, 48, 168)
    tile_border = (180, 214, 255, 155)
    hdr_pill_bg = (214, 38, 56, 224)
    lbl_col = (255, 212, 71, 255)
    bullet_col = (255, 212, 71, 255)
    num_badge_col = (44, 128, 204, 255)

  dummy = Image.new("RGBA", (10, 10))
  d_draw = ImageDraw.Draw(dummy)
  draw_ops: list[tuple[int, int, str, object, tuple, float]] = []
  bar_ops: list[tuple[int, int, int]] = []
  kicker_ops: list[tuple[int, int, str, object, tuple, float]] = []
  item_groups: list[tuple[list[tuple[int, int, str, object, tuple, float]], tuple[int, int, int, int, str]]] = []
  y = pad_top

  kicker = str(beat.get("briefing_kicker") or "").strip()
  kicker_box = None
  if kicker:
    k_lines = wrap_text(d_draw, kicker, font_kicker, max_w + 18, tracking=kicker_tr)
    if k_lines:
      k_y1 = y
      y += 9
      k_max_w = 0
      for kl in k_lines:
        k_max_w = max(k_max_w, _tracked_text_width(d_draw, kl, font_kicker, tracking=kicker_tr))
        op = (pad_x + 22, y, kl, font_kicker, lbl_col, kicker_tr)
        draw_ops.append(op)
        kicker_ops.append(op)
        y += 38 if has_widget else 44
      k_y2 = y + 8
      kicker_box = (pad_x, k_y1, min(vw - 4, pad_x + 44 + k_max_w), k_y2)
      y = k_y2 + 10

  # Cap to 2 crisp glassy pills whenever a 4-tile Bento or Weather grid appears so ZERO bullets ever clip!
  raw_items = list(beat.get("briefing_items") or [])
  if dense_bento and len(raw_items) > 2:
    raw_items = raw_items[:2]

  use_glass_pills = (reg_up != "ASTROLOGY")
  pill_meta_ops: list[tuple[int, int, int, int, str]] = []
  for it_i, (kind, txt) in enumerate(raw_items):
    wrapped = wrap_text(d_draw, txt, font_body, max_w, tracking=body_tr)
    if not wrapped:
      continue
    is_warn_it = bool(_SEMANTIC_RED_RE.search(txt)) and not bool(re.search(r"\b(reject|block|stop|prevent|protect|save|relief)\w*\b", txt, re.I))
    is_win_it = (kind == "tip") or bool(_SEMANTIC_BLUE_RE.search(txt))
    badge_kind = "WARN" if is_warn_it else ("CHECK" if is_win_it else f"NUM:{it_i + 1}")
    t_col = (
        (255, 224, 228, 255) if badge_kind == "WARN"
        else ((198, 246, 255, 255) if badge_kind == "CHECK" else (255, 255, 255, 255))
    )
    pill_y1 = y
    y += 10 if use_glass_pills else 0
    grp_ops = []
    max_line_w = 0
    for wl in wrapped:
      lw_px = _tracked_text_width(d_draw, wl, font_body, tracking=body_tr)
      max_line_w = max(max_line_w, lw_px)
      tx_in = (pad_x + 60) if use_glass_pills else (pad_x + 26)
      op = (tx_in, y, wl, font_body, t_col, body_tr)
      draw_ops.append(op)
      grp_ops.append(op)
      y += line_h
    pill_y2 = y + (8 if use_glass_pills else 0)
    pill_x2 = min(vw - 4, pad_x + 60 + max_line_w + 28) if use_glass_pills else (pad_x + 6)
    p_meta = (pad_x, pill_y1, pill_x2, pill_y2, badge_kind)
    pill_meta_ops.append(p_meta)
    bar_ops.append((pill_y1, pill_y2, 6))
    item_groups.append((grp_ops, p_meta))
    y = pill_y2 + item_gap

  poll_boxes: list[str] = []
  if beat.get("beat_id") == "beat_99_outro":
    ab_chips = [str(c).strip() for c in (beat.get("screen_bullets") or []) if str(c).strip()][:2]
    if len(ab_chips) == 2 and ab_chips[0].upper().startswith("A:") and ab_chips[1].upper().startswith("B:"):
      poll_boxes = ab_chips
      y += 126

  widget_kind, widget_h = "", 0
  if has_widget:
    if w_grid:
      widget_kind = "WEATHER_GRID"
      w_cnt = min(8, len(w_grid))
      w_rows_cnt = (w_cnt + 1) // 2
      widget_h = 52 + w_rows_cnt * 64 + 10
    elif ott_score_str:
      widget_kind = "OTT_RATING"
      widget_h = 280
    elif v_stats:
      widget_kind = "DATA_BENTO"
      bento_rows = (len(v_stats) + 1) // 2
      widget_h = 56 + bento_rows * 146 + 8

  content_h = max(y + pad_bot, (y + 18 + widget_h + 8) if widget_kind else 0)
  total_h = max(vh, content_h)
  if measure_only:
    return total_h, max(0, content_h - vh), content_h
  strip = Image.new("RGBA", (vw, total_h + 4), (0, 0, 0, 0))
  s_draw = ImageDraw.Draw(strip)

  def _draw_liquid_glass_panel(drw: ImageDraw.ImageDraw, rect: tuple[int, int, int, int], radius: int, fill_c: tuple, rim_c: tuple):
    x1, y1, x2, y2 = rect
    drw.rounded_rectangle([x1 + 2, y1 + 5, x2 + 2, y2 + 5], radius=radius, fill=(4, 8, 18, 125))
    drw.rounded_rectangle([x1, y1, x2, y2], radius=radius, fill=fill_c, outline=rim_c, width=2)
    drw.line([(x1 + radius, y1 + 2), (x2 - radius, y1 + 2)], fill=(255, 255, 255, 115), width=2)

  def _draw_pill_item_badge(drw: ImageDraw.ImageDraw, pm: tuple[int, int, int, int, str]):
    px1, py1, px2, py2, bkind = pm
    if use_glass_pills:
      if bkind == "WARN":
        g_fill, g_rim = (76, 14, 28, 178), (255, 102, 122, 185)
      elif bkind == "CHECK":
        g_fill, g_rim = (12, 42, 72, 178), (92, 225, 255, 185)
      else:
        g_fill, g_rim = tile_bg, tile_border
      _draw_liquid_glass_panel(drw, (px1, py1, px2, py2), 18, g_fill, g_rim)
      cx_b, cy_b, r_b = px1 + 30, (py1 + py2) // 2, 17
      if bkind == "WARN":
        drw.ellipse([cx_b - r_b, cy_b - r_b, cx_b + r_b, cy_b + r_b], fill=(225, 29, 56, 255))
        drw.line([(cx_b - 7, cy_b - 7), (cx_b + 7, cy_b + 7)], fill=(255, 255, 255, 255), width=3)
        drw.line([(cx_b + 7, cy_b - 7), (cx_b - 7, cy_b + 7)], fill=(255, 255, 255, 255), width=3)
      elif bkind == "CHECK":
        drw.ellipse([cx_b - r_b, cy_b - r_b, cx_b + r_b, cy_b + r_b], fill=(26, 152, 232, 255))
        drw.line([(cx_b - 8, cy_b), (cx_b - 2, cy_b + 6), (cx_b + 8, cy_b - 6)], fill=(255, 255, 255, 255), width=3)
      else:
        num_lbl = bkind.split(":", 1)[1] if ":" in bkind else "•"
        drw.ellipse([cx_b - r_b, cy_b - r_b, cx_b + r_b, cy_b + r_b], fill=num_badge_col)
        f_num = load_font(21, bold=True, style="pro_mono")
        _draw_centered_pill(drw, (cx_b - r_b, cy_b - r_b, cx_b + r_b, cy_b + r_b), num_lbl, f_num, None, (255, 255, 255, 255), tracking=0.0)
    else:
      drw.rounded_rectangle([px1, py1 + 6, px1 + 6, max(py1 + 26, py2 - 6)], radius=3, fill=bullet_col)

  def _draw_kicker_pill(drw: ImageDraw.ImageDraw):
    if kicker_box is not None:
      _draw_liquid_glass_panel(drw, kicker_box, 16, (*tile_bg[:3], 186), (*lbl_col[:3], 185))

  _draw_kicker_pill(s_draw)
  for pm in pill_meta_ops:
    _draw_pill_item_badge(s_draw, pm)

  for tx, ty, txt, fnt, col, tr_val in draw_ops:
    _draw_tracked_text(s_draw, (tx + 2, ty + 3), txt, fnt, (4, 8, 16, 235), tracking=tr_val)
    _draw_tracked_text(s_draw, (tx, ty), txt, fnt, col, tracking=tr_val)

  widget_y1 = 0
  if widget_kind:
    wx1, wx2 = 4, vw - 4
    slack = max(0, total_h - (y + widget_h + 14))
    wy1 = y + 18 + min(24, slack // 2)
    widget_y1 = wy1
    wy2 = wy1 + widget_h

    if widget_kind == "DATA_BENTO":
      hdr_map = {
          "SPORTS_OTT": "MATCH SCORECARD",
          "TRAVEL": "HOW TO REACH FROM KOLKATA",
          "MARKETS": "DALAL STREET LEVELS",
          "BULLION": "GOLD, SILVER, PLATINUM & GEMS",
          "LADIES_GYM": "GYM + FREEHAND HOME PLAN",
          "EATING_HABITS": "SMART BENGALI HOME EATING",
          "CULINARY": "MIDNIGHT KITCHEN HACK" if is_owls else "20-MIN DINNER",
          "WELLNESS": "MIDNIGHT WILDCARD" if is_owls else "TOMORROW'S WATCHLIST",
      }
      hdr_txt = hdr_map.get(reg_up, "QUICK HIGHLIGHTS")
      f_hdr = load_font(28, bold=True, style=kicker_style)
      hdr_tr = 2.2
      hw = min(wx2 - wx1, _tracked_text_width(s_draw, hdr_txt, f_hdr, tracking=hdr_tr) + 48)
      use_grad = reg_up in ("MARKETS", "SPORTS_OTT", "LADIES_GYM", "EATING_HABITS", "TRAVEL") or bool(_SEMANTIC_BLUE_RE.search(" ".join(v_stats)))
      if use_grad:
        g_bar = Image.new("RGBA", (hw, 48), (0, 0, 0, 0))
        gd = ImageDraw.Draw(g_bar)
        for gx in range(hw):
          t_g = gx / max(1, hw - 1)
          gd.line([(gx, 0), (gx, 48)], fill=(int(24 + 0 * t_g), int(126 + 58 * t_g), int(224 - 102 * t_g), 245))
        gm = Image.new("L", (hw, 48), 0)
        ImageDraw.Draw(gm).rounded_rectangle([0, 0, hw - 1, 47], radius=24, fill=255)
        g_bar.putalpha(gm)
        strip.alpha_composite(g_bar, (wx1, wy1))
        s_draw = ImageDraw.Draw(strip)
        _draw_centered_pill(s_draw, (wx1, wy1, wx1 + hw, wy1 + 48), hdr_txt, f_hdr, None, (255, 255, 255, 255), tracking=hdr_tr)
      else:
        _draw_centered_pill(
            s_draw, (wx1, wy1, wx1 + hw, wy1 + 48),
            hdr_txt, f_hdr, hdr_pill_bg, (255, 248, 250, 255), radius=24, tracking=hdr_tr,
        )

      col_gap, row_gap = 14, 12
      tile_w = (wx2 - wx1 - col_gap) // 2
      tile_h = 134
      f_lbl = load_font(25, bold=True, style=kicker_style)
      val_style = "casual_body" if is_casual else "pro_display"
      lbl_tr = 1.4

      for di, drow in enumerate(v_stats[:4]):
        r_i, c_i = divmod(di, 2)
        tx1 = wx1 + c_i * (tile_w + col_gap)
        ty1 = wy1 + 56 + r_i * (tile_h + row_gap)
        _draw_liquid_glass_panel(s_draw, (tx1, ty1, tx1 + tile_w, ty1 + tile_h), 18, tile_bg, tile_border)
        lbl, val = (drow.split(":", 1) if ":" in drow else ("DETAIL", drow))
        val_s = val.strip()
        _draw_tracked_text(s_draw, (tx1 + 18, ty1 + 12), lbl.strip().upper()[:22], f_lbl, lbl_col, tracking=lbl_tr)
        v_sz, val_tr = (29, 0.2) if (len(val_s) > 18 or "|" in val_s) else (38, 0.4)
        f_val = load_font(v_sz, bold=True, style=val_style)
        v_lines = wrap_text(s_draw, val_s, f_val, tile_w - 36, tracking=val_tr)
        while len(v_lines) > 2 and v_sz > 24:
          v_sz -= 2
          f_val = load_font(v_sz, bold=True, style=val_style)
          v_lines = wrap_text(s_draw, val_s, f_val, tile_w - 36, tracking=val_tr)
        vy = ty1 + 48
        v_step = int(v_sz * 1.12)
        for vl in v_lines[:2]:
          _draw_tracked_text(s_draw, (tx1 + 20, vy + 2), vl, f_val, (4, 8, 16, 220), tracking=val_tr)
          _draw_tracked_text(s_draw, (tx1 + 18, vy), vl, f_val, (255, 255, 255, 255), tracking=val_tr)
          vy += v_step

    elif widget_kind == "OTT_RATING":
      # Modern Harmonized Rating Bento (Score Tile Left + 3 Sleek Glass Info Tiles Right)
      left_w = 296
      s_draw.rounded_rectangle([wx1, wy1, wx1 + left_w, wy2], radius=22, fill=tile_bg, outline=tile_border, width=2)
      f_big, f_ten = load_font(84, bold=True, style=("casual_hand" if is_casual else "pro_display")), load_font(36, bold=True, style=body_style)
      w_big, w_ten = s_draw.textlength(ott_score_str, font=f_big), s_draw.textlength("/10", font=f_ten)
      sx_num = wx1 + max(12, int((left_w - (w_big + w_ten + 6)) / 2))
      s_draw.text((sx_num, wy1 + 42), ott_score_str, font=f_big, fill=lbl_col)
      s_draw.text((sx_num + int(w_big) + 6, wy1 + 82), "/10", font=f_ten, fill=(246, 240, 250, 255))

      score_5 = max(0.0, min(5.0, float(ott_score_str) / 2.0))
      st_x0 = wx1 + (left_w - 4 * 48) // 2
      for si in range(5):
        scx, scy = st_x0 + si * 48, wy1 + 196
        pts = [(scx + math.cos(math.radians(-90 + pi * 36)) * (19 if pi % 2 == 0 else 8),
                scy + math.sin(math.radians(-90 + pi * 36)) * (19 if pi % 2 == 0 else 8)) for pi in range(10)]
        s_draw.polygon(pts, fill=((255, 212, 64, 255) if (si + 0.5) <= score_5 else (130, 115, 138, 175)))

      rx1, rx2 = wx1 + left_w + 16, wx2
      detail_rows = [r for r in v_stats if not r.upper().startswith("RATING:")][:3] or [f"VERDICT: {beat.get('hero_stat', 'MUST WATCH')}"]
      r_gap = 12
      r_h = (widget_h - r_gap * (len(detail_rows) - 1)) // max(1, len(detail_rows))
      f_rlbl, f_rval = load_font(19, bold=True, style=kicker_style), load_font(28, bold=True, style=body_style)
      for di, drow in enumerate(detail_rows):
        ry1 = wy1 + di * (r_h + r_gap)
        s_draw.rounded_rectangle([rx1, ry1, rx2, ry1 + r_h], radius=18, fill=tile_bg, outline=tile_border, width=2)
        lbl, val = (drow.split(":", 1) if ":" in drow else ("INFO", drow))
        s_draw.text((rx1 + 20, ry1 + 12), lbl.strip().upper(), font=f_rlbl, fill=lbl_col)
        v_clean = val.strip()
        while len(v_clean) > 10 and s_draw.textlength(v_clean, font=f_rval) > (rx2 - rx1 - 40):
          v_clean = v_clean[:-1]
        _draw_tracked_text(s_draw, (rx1 + 20, ry1 + 40), v_clean, f_rval, (255, 252, 255, 255), tracking=0.0)

    elif widget_kind == "WEATHER_GRID":
      w_items = w_grid[:8]  # 8 highest-value stations (4 Kolkata zones + 4 Bengal/hill cities) for mobile legibility
      f_whdr = load_font(24, bold=True, style=kicker_style)
      f_wlbl = load_font(25, bold=True, style=body_style)
      f_wval = load_font(27, bold=True, style=body_style)
      _draw_centered_pill(
          s_draw, (wx1, wy1, wx2, wy1 + 46),
          "LIVE TEMPERATURES  •  MIN / MAX", f_whdr,
          hdr_pill_bg, (255, 248, 200, 255), radius=20, tracking=1.0, align_left_pad=20,
      )
      row_h_w, box_h_w = 64, 58
      col_w_w = (wx2 - wx1 - 14) // 2
      bb_l = s_draw.textbbox((0, 0), "KOLKATA", font=f_wlbl)
      bb_v = s_draw.textbbox((0, 0), "13.9° / 21.6°", font=f_wval)
      for wi, w_item in enumerate(w_items):
        r_i, c_i = divmod(wi, 2)
        cx1 = wx1 + c_i * (col_w_w + 14)
        cy1 = wy1 + 52 + r_i * row_h_w
        _draw_liquid_glass_panel(s_draw, (cx1, cy1, cx1 + col_w_w, cy1 + box_h_w), 14, tile_bg, tile_border)
        city_txt = str(w_item.get("city", "")).upper().replace("KOL: ", "")
        t_right = f"{w_item.get('min_c', '--')} / {w_item.get('max_c', '--')}"
        ty_l = cy1 + (box_h_w - (bb_l[3] - bb_l[1])) // 2 - bb_l[1]
        ty_v = cy1 + (box_h_w - (bb_v[3] - bb_v[1])) // 2 - bb_v[1]
        s_draw.text((cx1 + 14, ty_l), city_txt[:14], font=f_wlbl, fill=(255, 255, 255, 255))
        s_draw.text((cx1 + col_w_w - int(s_draw.textlength(t_right, font=f_wval)) - 14, ty_v), t_right, font=f_wval, fill=lbl_col)

  if poll_boxes:
    box_y1 = max(pad_top + 16, y - 104)
    box_y2 = box_y1 + 92
    half_w = (vw - 24) // 2
    font_poll = load_font(27, bold=True, style=("casual_hand" if is_casual else "pro_display"))
    styles = [((182, 34, 98, 232), (255, 238, 162, 255)), ((56, 42, 118, 232), (226, 244, 255, 255))]
    for p_idx, p_txt in enumerate(poll_boxes):
      bx1 = 6 + p_idx * (half_w + 12)
      bx2 = bx1 + half_w
      bg_c, fg_c = styles[p_idx]
      s_draw.rounded_rectangle([bx1, box_y1, bx2, box_y2], radius=18, fill=bg_c, outline=(255, 255, 255, 110), width=2)
      plines = wrap_text(s_draw, p_txt.upper(), font_poll, half_w - 24)[:2]
      py = box_y1 + (14 if len(plines) == 2 else 29)
      for pl in plines:
        s_draw.text((bx1 + max(10, int((half_w - s_draw.textlength(pl, font=font_poll)) / 2)), py), pl, font=font_poll, fill=fg_c)
        py += 34

  if not measure_only:
    strip.save(out_png)
    # Export individual progressive-reveal transparent layers when the card fits without scrolling
    if reveal_layers_prefix and out_layers is not None and content_h <= vh and len(item_groups) >= 2:
      out_layers.clear()
      for g_idx, (grp_ops, p_meta) in enumerate(item_groups):
        lyr = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lyr)
        if g_idx == 0 and kicker_ops:
          _draw_kicker_pill(ld)
          for tx, ty, txt, fnt, col, tr_val in kicker_ops:
            _draw_tracked_text(ld, (tx + 1, ty + 2), txt, fnt, (4, 8, 16, 210), tracking=tr_val)
            _draw_tracked_text(ld, (tx, ty), txt, fnt, col, tracking=tr_val)
        _draw_pill_item_badge(ld, p_meta)
        for tx, ty, txt, fnt, col, tr_val in grp_ops:
          _draw_tracked_text(ld, (tx + 2, ty + 3), txt, fnt, (4, 8, 16, 235), tracking=tr_val)
          _draw_tracked_text(ld, (tx, ty), txt, fnt, col, tracking=tr_val)
        lp = f"{reveal_layers_prefix}_lyr_{g_idx:02d}.png"
        lyr.save(lp)
        out_layers.append(lp)

      if widget_kind == "DATA_BENTO" and len(v_stats) >= 3 and widget_y1 > 0:
        # Split 2-row Bento into Row 1 (pill + top 2 tiles) and Row 2 (bottom 2 tiles) for per-3s interest
        w_top = max(0, widget_y1 - 4)
        split_y = min(vh, widget_y1 + 56 + 134 + 6)
        w_lyr1 = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
        w_crop1 = strip.crop((0, w_top, vw, min(split_y, strip.height)))
        w_lyr1.paste(w_crop1, (0, w_top), w_crop1)
        wp1 = f"{reveal_layers_prefix}_lyr_widget_r1.png"
        w_lyr1.save(wp1)
        out_layers.append(wp1)

        if split_y < min(vh, strip.height) - 4:
          w_lyr2 = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
          w_crop2 = strip.crop((0, split_y, vw, min(vh, strip.height)))
          w_lyr2.paste(w_crop2, (0, split_y), w_crop2)
          wp2 = f"{reveal_layers_prefix}_lyr_widget_r2.png"
          w_lyr2.save(wp2)
          out_layers.append(wp2)
      elif widget_kind or poll_boxes:
        # Extract widget / poll region cleanly from the already-rendered full strip
        w_top = max(0, y - (112 if poll_boxes else 0))
        w_lyr = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
        w_crop = strip.crop((0, w_top, vw, min(vh, strip.height)))
        w_lyr.paste(w_crop, (0, w_top), w_crop)
        wp = f"{reveal_layers_prefix}_lyr_widget.png"
        w_lyr.save(wp)
        out_layers.append(wp)
  return total_h, max(0, content_h - vh), content_h


def build_transition_frames(
    prev_still_png: str, curr_still_png: str, flip_dir: str, num_frames: int = 8, style: str = "DIP_DARK"
) -> list[str]:
  """Zero-ghosting dip transitions (DIP_DARK / DIP_BLUSH / DIP_INDIGO / SLIDE_PUSH) so text cards never bleed."""
  os.makedirs(flip_dir, exist_ok=True)
  im_prev = Image.open(prev_still_png).convert("RGB")
  im_curr = Image.open(curr_still_png).convert("RGB")
  frame_paths = []
  style_u = (style or "DIP_DARK").upper()

  dip_rgb = (44, 16, 34) if style_u == "DIP_BLUSH" else ((14, 12, 38) if style_u == "DIP_INDIGO" else (8, 12, 22))
  dip_plate = Image.new("RGB", (CANVAS_W, CANVAS_H), dip_rgb)

  for f_idx in range(num_frames):
    prog = (f_idx + 1) / num_frames
    if style_u == "SAME_STORY_DISSOLVE":
      # Seamless 0.20s cross-dissolve between slides sharing the exact same portrait (zero black flash!)
      canvas = Image.blend(im_prev, im_curr, prog)
    elif style_u == "SLIDE_PUSH":
      ease = 1.0 - (1.0 - prog) ** 3
      shift = int(round(CANVAS_W * ease))
      canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), dip_rgb)
      if shift < CANVAS_W:
        canvas.paste(im_prev.crop((shift, 0, CANVAS_W, CANVAS_H)), (0, 0))
      if shift > 0:
        canvas.paste(im_curr.crop((0, 0, shift, CANVAS_H)), (CANVAS_W - shift, 0))
    else:
      # Clean 2-phase dip-through-plate: zero double-text ghosting!
      if prog <= 0.5:
        a = prog * 2.0
        canvas = Image.blend(im_prev, dip_plate, a)
      else:
        a = (prog - 0.5) * 2.0
        canvas = Image.blend(dip_plate, im_curr, a)

    out_f = os.path.join(flip_dir, f"flip_{f_idx:03d}.png")
    canvas.save(out_f)
    frame_paths.append(out_f)
  return frame_paths


def animate_beat_clip_ffmpeg(
    still_png: str,
    beat: dict,
    viewport: tuple[int, int, int, int],
    duration_sec: float,
    out_mp4: str,
    edition_slot: str = "MORNING",
    prev_end_still_png: str = "",
    opener_still_png: str = "",
    transition_style: str = "ZOOM_DISSOLVE",
    motion_idx: int = 0,
) -> str:
  dur = max(0.5, float(duration_sec))
  vx1, vy1, vw, vh = viewport

  scroll_png = out_mp4 + "_scroll.png"
  reveal_layers: list[str] = []
  _, max_scroll, _ = render_scroll_text_strip(
      beat, vw, vh, scroll_png, edition_slot=edition_slot,
      reveal_layers_prefix=out_mp4, out_layers=reveal_layers,
  )

  mask_png = out_mp4 + "_mask.png"
  mask_im = Image.new("L", (vw, vh), 255)
  if max_scroll > 0:
    m_draw = ImageDraw.Draw(mask_im)
    for my in range(10):
      m_draw.line([(0, my), (vw, my)], fill=int(255 * (my / 10)))
    for my in range(16):
      m_draw.line([(0, vh - 1 - my), (vw, vh - 1 - my)], fill=int(255 * (my / 16)))
  mask_im.save(mask_png)

  im_base = Image.open(still_png).convert("RGB")
  im_scroll = Image.open(scroll_png).convert("RGBA")
  use_prog_reveal = (max_scroll == 0 and len(reveal_layers) >= 2 and dur >= 3.6 and beat.get("beat_id") != "beat_99_outro")

  start_still = out_mp4 + "_start.png"
  im_start = im_base.copy()
  if use_prog_reveal:
    first_lyr = Image.open(reveal_layers[0]).convert("RGBA")
    im_start.paste(first_lyr, (vx1, vy1), first_lyr)
  else:
    crop_top = im_scroll.crop((0, 0, vw, vh))
    if max_scroll > 0:
      crop_top.putalpha(ImageChops.multiply(crop_top.getchannel("A"), mask_im))
    im_start.paste(crop_top, (vx1, vy1), crop_top)
  im_start.save(start_still)

  end_still = out_mp4 + "_end.png"
  if max_scroll > 0:
    im_end = im_base.copy()
    crop_bot = im_scroll.crop((0, max_scroll, vw, max_scroll + vh))
    crop_bot.putalpha(ImageChops.multiply(crop_bot.getchannel("A"), mask_im))
    im_end.paste(crop_bot, (vx1, vy1), crop_bot)
    im_end.save(end_still)
  elif use_prog_reveal:
    im_end = im_base.copy()
    full_top = im_scroll.crop((0, 0, vw, vh))
    im_end.paste(full_top, (vx1, vy1), full_top)
    im_end.save(end_still)
  else:
    end_still = start_still

  use_seg_opener = bool(opener_still_png and os.path.isfile(opener_still_png) and dur > 5.0)
  first_target = opener_still_png if use_seg_opener else start_still

  flip_dur, flip_mp4 = 0.0, ""
  if prev_end_still_png and os.path.isfile(prev_end_still_png) and dur > 1.2:
    flip_frames = 6 if str(transition_style).upper() == "SAME_STORY_DISSOLVE" else 9
    flip_dur = flip_frames / OUTPUT_FPS
    flip_dir = out_mp4 + "_flip_frames"
    build_transition_frames(prev_end_still_png, first_target, flip_dir, num_frames=flip_frames, style=transition_style)
    flip_mp4 = out_mp4 + "_flip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", str(OUTPUT_FPS), "-i", os.path.join(flip_dir, "flip_%03d.png"),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", flip_mp4],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

  opener_mp4, mid_flip_mp4 = "", ""
  opener_dur, mid_flip_dur = 0.0, 0.0
  if use_seg_opener:
    opener_dur = min(3.2, max(1.8, (dur - flip_dur) * 0.22))
    opener_mp4 = out_mp4 + "_opener.mp4"
    op_fx = (
        f"scale=w='trunc({CANVAS_W}*(1+0.014*t/{opener_dur:.3f})/2)*2':"
        f"h='trunc({CANVAS_H}*(1+0.014*t/{opener_dur:.3f})/2)*2':eval=frame,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})/2:(ih-{CANVAS_H})/2"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{opener_dur:.3f}",
         "-i", opener_still_png, "-vf", op_fx, "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
         "-pix_fmt", "yuv420p", opener_mp4],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    mid_frames = 8
    mid_flip_dur = mid_frames / OUTPUT_FPS
    mid_dir = out_mp4 + "_midflip_frames"
    build_transition_frames(opener_still_png, start_still, mid_dir, num_frames=mid_frames, style="SAME_STORY_DISSOLVE")
    mid_flip_mp4 = out_mp4 + "_midflip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", str(OUTPUT_FPS), "-i", os.path.join(mid_dir, "flip_%03d.png"),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", mid_flip_mp4],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

  hold_dur = max(0.4, dur - flip_dur - opener_dur - mid_flip_dur)
  m_mode = 1 if beat.get("beat_id") == "beat_00_cold_open" else (motion_idx % 4)
  if m_mode == 0:
    post_fx = (
        f"scale=w='trunc({CANVAS_W}*(if(lt(t\\,0.35)\\,1.055-0.055*(t/0.35)\\,1.0+0.028*min(1\\,(t-0.35)/{max(0.5, hold_dur - 0.35):.3f})))/2)*2':"
        f"h='trunc({CANVAS_H}*(if(lt(t\\,0.35)\\,1.055-0.055*(t/0.35)\\,1.0+0.028*min(1\\,(t-0.35)/{max(0.5, hold_dur - 0.35):.3f})))/2)*2':eval=frame,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})/2:(ih-{CANVAS_H})/2"
    )
  elif m_mode == 1:
    post_fx = (
        f"scale=w='trunc({CANVAS_W}*(1.032-0.026*min(1\\,t/{hold_dur:.3f}))/2)*2':"
        f"h='trunc({CANVAS_H}*(1.032-0.026*min(1\\,t/{hold_dur:.3f}))/2)*2':eval=frame,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})/2:(ih-{CANVAS_H})/2"
    )
  elif m_mode == 2:
    post_fx = f"scale=1112:1976,crop={CANVAS_W}:{CANVAS_H}:x='(iw-{CANVAS_W})*min(1\\,t/{hold_dur:.3f})':y='(ih-{CANVAS_H})/2'"
  else:
    post_fx = f"scale=1112:1976,crop={CANVAS_W}:{CANVAS_H}:x='(iw-{CANVAS_W})*(1-min(1\\,t/{hold_dur:.3f}))':y='(ih-{CANVAS_H})/2'"

  has_prefix = bool(flip_mp4 or opener_mp4)
  hold_mp4 = out_mp4 + "_hold.mp4" if has_prefix else out_mp4
  if max_scroll > 0:
    t0 = min(1.4, hold_dur * 0.22)
    t1 = max(t0 + 0.4, hold_dur - min(1.1, hold_dur * 0.18))
    span = max(0.25, t1 - t0)
    y_expr = f"if(lt(t\\,{t0:.3f})\\,0\\,if(gt(t\\,{t1:.3f})\\,{max_scroll}\\,{max_scroll}*(t-{t0:.3f})/{span:.3f}))"
    fc = (
        f"[1:v]format=rgba,crop=w={vw}:h={vh}:x=0:y='{y_expr}',split[tw_rgb][tw_a];"
        f"[tw_a]alphaextract,format=gray[a_src];"
        f"[2:v]format=gray[a_mask];"
        f"[a_src][a_mask]blend=all_mode=multiply[a_fade];"
        f"[tw_rgb][a_fade]alphamerge[txt_win];"
        f"[0:v][txt_win]overlay=x={vx1}:y={vy1}:shortest=1[v_txt];"
        f"[v_txt]{post_fx}[v_out]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", still_png,
            "-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", scroll_png,
            "-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", mask_png,
            "-filter_complex", fc, "-map", "[v_out]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", hold_mp4,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
  elif use_prog_reveal and hold_dur >= 2.8:
    # Progressive speech-paced bullet & Bento widget reveal so viewers stay locked as each point appears
    extra_layers = reveal_layers[1:]
    n_ext = len(extra_layers)
    step_sec = min(2.7, max(1.2, (hold_dur * 0.62) / max(1, n_ext)))
    first_t = min(2.4, step_sec)
    last_t = min(max(first_t + 0.4, hold_dur - 1.2), first_t + step_sec * max(0, n_ext - 1))
    cmd_prog = [
        "ffmpeg", "-y",
        "-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", start_still,
    ]
    for lp in extra_layers:
      cmd_prog.extend(["-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", lp])

    fc_parts = []
    cur_v = "[0:v]"
    for l_i in range(n_ext):
      t_in = first_t if n_ext == 1 else first_t + (last_t - first_t) * (l_i / (n_ext - 1))
      inp_idx = l_i + 1
      nxt_v = f"[vr{inp_idx}]"
      fc_parts.append(
          f"[{inp_idx}:v]format=rgba,fade=t=in:st={t_in:.3f}:d=0.26:alpha=1[rl{inp_idx}];"
          f"{cur_v}[rl{inp_idx}]overlay=x={vx1}:y={vy1}:shortest=1{nxt_v};"
      )
      cur_v = nxt_v
    fc_parts.append(f"{cur_v}{post_fx}[v_out]")

    cmd_prog.extend([
        "-filter_complex", "".join(fc_parts),
        "-map", "[v_out]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", hold_mp4,
    ])
    subprocess.run(cmd_prog, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
  else:
    subprocess.run(
        [
            "ffmpeg", "-y", "-loop", "1", "-framerate", str(OUTPUT_FPS),
            "-t", f"{hold_dur:.3f}", "-i", start_still, "-vf", post_fx,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", hold_mp4,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

  if has_prefix:
    pair_list = out_mp4 + "_pair.txt"
    with open(pair_list, "w", encoding="utf-8") as pf:
      for part_mp4 in (flip_mp4, opener_mp4, mid_flip_mp4, hold_mp4):
        if part_mp4 and os.path.isfile(part_mp4):
          pf.write(f"file '{os.path.abspath(part_mp4).replace(chr(92), '/')}'\n")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", pair_list, "-c", "copy", out_mp4],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

  # Solid container-free 3D situational icons (behind text) + spoken-synced slanted 3D arrow callout pointers
  meta_ui = _FRAME_META_BY_PNG.get(still_png) or {}
  bg_clean_p = meta_ui.get("bg_clean_png", "")
  bid_cur = str(beat.get("beat_id") or "")
  prefix_dur = flip_dur + opener_dur + mid_flip_dur
  if (
      bid_cur not in ("beat_00_cold_open", "beat_00_intro", "beat_99_outro")
      and bg_clean_p
      and os.path.isfile(bg_clean_p)
      and (dur - prefix_dur) >= 2.4
      and os.path.isfile(out_mp4)
  ):
    slot_u = str(edition_slot).upper()
    reg_u = str(beat.get("region", "")).upper()
    hl_s = str(beat.get("locked_title") or beat.get("screen_headline") or "")
    narr_s = str(beat.get("narration") or "")
    preset_key, _ = classify_3d_situation(hl_s, str(beat.get("category", "")), narr_s, reg_u, slot_u=slot_u)
    want_3d_icon = bool(
        is_bbc_news_opener_beat(beat)
        or reg_u in SPECIAL_REGIONS_CARD
        or preset_key in ("ANGER_QUESTIONS", "PROFIT", "LOSS", "MONEY_IDEA", "TRAGEDY_HAZARD", "SPORTS_CRICKET", "TECH_AI")
    )

    # Determine spoken-synced slanted 3D arrow callout window (top text -> up arrow below; bottom text -> down arrow above)
    arrow_target_box = None
    arrow_point_up = True
    arrow_start_s, arrow_end_s = 0.0, 0.0
    turns_b = beat.get("dialogue_turns") or []

    def _find_turn_window(keywords_text: str, fallback_idx: int) -> tuple[float, float]:
      kw_nums = set(re.findall(r"\d+(?:\.\d+)?", keywords_text))
      kw_words = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", keywords_text)}
      best_i = fallback_idx
      best_sc = -1
      for ti, tr in enumerate(turns_b):
        ln_t = str(tr.get("line") or "")
        sc = 3 * len(kw_nums & set(re.findall(r"\d+(?:\.\d+)?", ln_t))) + len(kw_words & {w.lower() for w in re.findall(r"[A-Za-z]{4,}", ln_t)})
        if sc > best_sc:
          best_sc = sc
          best_i = ti
      if turns_b and 0 <= best_i < len(turns_b) and "start_sec_in_beat" in turns_b[best_i]:
        t0 = float(turns_b[best_i]["start_sec_in_beat"])
        t1 = float(turns_b[best_i + 1]["start_sec_in_beat"]) if (best_i + 1 < len(turns_b) and "start_sec_in_beat" in turns_b[best_i + 1]) else (dur - 0.35)
        s0 = max(prefix_dur + 0.25, t0)
        s1 = min(dur - 0.25, max(s0 + 1.3, t1))
        return s0, s1
      s0 = prefix_dur + 0.45
      return s0, min(dur - 0.35, s0 + 2.8)

    if not meta_ui.get("is_opener") and meta_ui.get("bottom_text_box") and (beat.get("visual_stats") or beat.get("weather_grid") or beat.get("card_takeaways")):
      arrow_target_box = meta_ui["bottom_text_box"]
      arrow_point_up = False
      bot_blob = " ".join(str(x) for x in ((beat.get("visual_stats") or []) + (beat.get("card_takeaways") or [])))
      arrow_start_s, arrow_end_s = _find_turn_window(bot_blob, fallback_idx=max(0, len(turns_b) - 1))
    elif meta_ui.get("top_text_box") and (beat.get("hero_stat") or hl_s):
      arrow_target_box = meta_ui["top_text_box"]
      arrow_point_up = True
      arrow_start_s, arrow_end_s = _find_turn_window(f"{beat.get('hero_stat', '')} {hl_s}", fallback_idx=0)

    ic_start_s = min(dur - 1.2, max(0.45, prefix_dur + 0.35))
    ic_end_s = min(dur - 0.30, ic_start_s + 3.6)

    active_windows = []
    if want_3d_icon and ic_end_s > ic_start_s + 0.6:
      active_windows.append((ic_start_s, ic_end_s))
    else:
      want_3d_icon = False
    if arrow_target_box and arrow_end_s > arrow_start_s + 0.6:
      active_windows.append((arrow_start_s, arrow_end_s))
    else:
      arrow_target_box = None

    if active_windows:
      win_start = min(w[0] for w in active_windows)
      win_end = max(w[1] for w in active_windows)
      bg_clean_rgb = Image.open(bg_clean_p).convert("RGB")
      still_rgb = Image.open(still_png).convert("RGB")
      # Mathematical behind-text shield: any pixel altered by text/pills/cards zeroes out 3D icon alpha!
      diff_arr = np.max(np.abs(np.asarray(still_rgb, dtype=np.int16) - np.asarray(bg_clean_rgb, dtype=np.int16)), axis=2)
      ui_mask_im = Image.fromarray((diff_arr > 12).astype(np.uint8) * 255, mode="L").filter(ImageFilter.MaxFilter(9))
      if max_scroll > 0:
        ImageDraw.Draw(ui_mask_im).rectangle([vx1, vy1, vx1 + vw, vy1 + vh], fill=255)
      elif os.path.isfile(scroll_png):
        sc_a = Image.open(scroll_png).convert("RGBA").crop((0, 0, vw, vh)).getchannel("A")
        sc_bin = sc_a.point(lambda p: 255 if p > 24 else 0)
        ui_mask_im.paste(sc_bin, (vx1, vy1), sc_bin)
      keep_alpha_arr = (np.asarray(ui_mask_im, dtype=np.uint8) == 0)

      seed_3d = int(hashlib.md5(f"{bid_cur}:{hl_s}".encode("utf-8")).hexdigest()[:8], 16)
      assets_3d = build_preset_3d_assets(preset_key, bg_clean_rgb, meta_ui.get("forbidden_boxes") or [], seed=seed_3d) if want_3d_icon else None
      arrow_img = render_3d_slanted_arrow(point_up=arrow_point_up, size=116) if arrow_target_box else None

      ov_mov = out_mp4 + "_3dov.mov"
      ov_fps = 15
      n_ov_frames = max(2, int(round((win_end - win_start) * ov_fps)))
      p_ov = subprocess.Popen(
          [
              "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
              "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{CANVAS_W}x{CANVAS_H}",
              "-pix_fmt", "rgba", "-r", str(ov_fps), "-i", "-",
              "-c:v", "png", "-pix_fmt", "rgba", ov_mov,
          ],
          stdin=subprocess.PIPE,
          stderr=subprocess.DEVNULL,
      )
      try:
        for fi in range(n_ov_frames):
          cur_t = win_start + (fi / float(ov_fps))
          ov_fr = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
          if assets_3d and ic_start_s <= cur_t <= ic_end_s:
            it_n = (cur_t - ic_start_s) / max(0.1, ic_end_s - ic_start_s)
            a_ic = min(1.0, (cur_t - ic_start_s) / 0.25, (ic_end_s - cur_t) / 0.30)
            composite_3d_preset_on_frame(ov_fr, assets_3d, it_n, alpha_01=max(0.0, a_ic))
          if arrow_img and arrow_target_box and arrow_start_s <= cur_t <= arrow_end_s:
            at_n = (cur_t - arrow_start_s) / max(0.1, arrow_end_s - arrow_start_s)
            a_ar = min(1.0, (cur_t - arrow_start_s) / 0.22, (arrow_end_s - cur_t) / 0.28)
            composite_slanted_arrow_on_frame(ov_fr, arrow_img, arrow_target_box, arrow_point_up, at_n, alpha_01=max(0.0, a_ar))
          # Enforce behind-text masking so zero icon pixels ever obscure text
          fr_np = np.asarray(ov_fr, dtype=np.uint8).copy()
          fr_np[:, :, 3] = np.where(keep_alpha_arr, fr_np[:, :, 3], 0)
          p_ov.stdin.write(fr_np.tobytes())
      finally:
        p_ov.stdin.close()
        p_ov.wait()

      if os.path.isfile(ov_mov) and os.path.getsize(ov_mov) > 500:
        tmp_ic_mp4 = out_mp4 + "_with_icon.mp4"
        ic_fc = (
            f"[1:v]fps={OUTPUT_FPS},setpts=PTS+{win_start:.3f}/TB,format=rgba[ov_a];"
            f"[0:v][ov_a]overlay=x=0:y=0:eof_action=pass:enable='between(t,{win_start:.3f},{win_end:.3f})'[v_ic]"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", out_mp4, "-i", ov_mov,
                "-filter_complex", ic_fc, "-map", "[v_ic]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", tmp_ic_mp4,
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        os.replace(tmp_ic_mp4, out_mp4)
        try:
          os.remove(ov_mov)
        except OSError:
          pass
  return end_still


def run_newsroom_render():
  if not os.path.isfile(TIMELINE_JSON):
    raise FileNotFoundError(f"Missing {TIMELINE_JSON}. Run step3_generate_audio.py first.")

  with open(TIMELINE_JSON, "r", encoding="utf-8") as f:
    timeline = json.load(f)

  slot_raw = (timeline.get("edition_slot") or "MORNING").upper()
  print(f"Step 4A: Generating modern full-bleed 1080x1920 frames for {slot_raw}...", flush=True)
  frame_map, viewport_map, ordered_intro_bgs, ordered_intro_labels, ordered_intro_headlines, ordered_intro_highlights = generate_all_frames(timeline)

  clips_dir = os.path.abspath(BEAT_CLIPS_DIR)
  if os.path.isdir(clips_dir):
    shutil.rmtree(clips_dir)
  os.makedirs(clips_dir, exist_ok=True)

  dip_default = "DIP_BLUSH" if slot_raw == "PINK_BULLETIN" else ("DIP_INDIGO" if slot_raw == "OWLS_BOX" else "DIP_DARK")
  transition_cycle = (dip_default, "SLIDE_PUSH", dip_default, dip_default)
  beats_list = timeline["beats"]
  print(f"Step 4B: Animating {len(beats_list)} full-bleed 30fps clips directly (no 1980s Blender box)...", flush=True)

  clip_paths = []
  prev_end_still = ""
  prev_story_rk = None
  floating_icon_sfx_log: list[dict] = []
  for idx, b in enumerate(beats_list):
    t_clip = time.perf_counter()
    bid = b["beat_id"]
    still_png = frame_map[bid]
    opener_png = os.path.join(CARDS_DIR, f"{bid}_opener.png")
    clip_mp4 = os.path.join(clips_dir, f"{bid}.mp4")

    if bid == "beat_00_intro" and ordered_intro_bgs:
      from pathlib import Path
      from intro_stack_animator import render_stacked_intro_clip

      # Target Story #1's exact opening frame (idx + 1, NOT hardcoded [1] which breaks when beat_00_cold_open is [0]!)
      s1_preview = ""
      if idx + 1 < len(beats_list):
        b1_id = beats_list[idx + 1]["beat_id"]
        b1_op = os.path.join(CARDS_DIR, f"{b1_id}_opener.png")
        s1_preview = b1_op if os.path.isfile(b1_op) else frame_map.get(b1_id, "")

      stage_cy = 845 if slot_raw in ("PINK_BULLETIN", "OWLS_BOX") else 865
      c_w, c_h = 1040, 1460
      intro_audio_p = os.path.join("build", "audio_beats", "beat_00_intro.mp3")

      # Exact forward turn-synced drop times (Card 01 at 0:00.0, each subsequent card locked to start_sec_in_beat)
      intro_turns = b.get("dialogue_turns") or []
      turn_drop_times = [
          float(t.get("start_sec_in_beat", t.get("sfx_pocket_sec_in_beat", 0.0)))
          for t in intro_turns
          if ("start_sec_in_beat" in t or "sfx_pocket_sec_in_beat" in t)
      ]
      if turn_drop_times:
        turn_drop_times[0] = 0.0
      stack_kwargs = dict(
          base_bg_png=Path(still_png),
          ordered_story_images=[Path(p) for p in ordered_intro_bgs],
          duration_sec=float(b["duration_sec"]),
          out_mp4=Path(clip_mp4),
          section_labels=ordered_intro_labels,
          intro_narration=str(b.get("narration", "")),
          intro_audio_path=(Path(intro_audio_p) if os.path.isfile(intro_audio_p) else None),
          word_timings=timeline.get("intro_word_timings") or None,
          story1_detail_preview_png=(Path(s1_preview) if s1_preview else None),
          edition_slot=slot_raw,
          stage_center_y=stage_cy,
          card_w=c_w,
          card_h=c_h,
          reverse_stack=False,
          seed=int(hashlib.md5(str(timeline.get("edition_id", "daily")).encode("utf-8")).hexdigest()[:8], 16),
          fps=OUTPUT_FPS,
      )
      sig_params = inspect.signature(render_stacked_intro_clip).parameters
      if "headline_titles" in sig_params:
        stack_kwargs["headline_titles"] = ordered_intro_headlines
      if "headline_highlights" in sig_params:
        stack_kwargs["headline_highlights"] = ordered_intro_highlights
      if "explicit_drop_times" in sig_params and turn_drop_times:
        stack_kwargs["explicit_drop_times"] = turn_drop_times
      if "show_red_headlines_banner" in sig_params:
        stack_kwargs["show_red_headlines_banner"] = True

      print(
          f"[Step 4B | Clip {idx + 1}/{len(beats_list)}] Animating 1:30 Headlines Mini-Reel intro "
          f"({len(ordered_intro_bgs)} forward slabs, {b['duration_sec']:.2f}s)...",
          flush=True,
      )
      _, drop_times = render_stacked_intro_clip(**stack_kwargs)
      with open(os.path.join("build", "intro_drop_times.json"), "w", encoding="utf-8") as dtf:
        json.dump(drop_times, dtf)
      prev_end_still = ""  # Intro already expanded seamlessly into Story #1 — skip duplicate transition on Beat #1
      print(
          f"[Step 4B | Clip {idx + 1}/{len(beats_list)}] OK: {bid} stacked intro ({len(drop_times)} drops) "
          f"rendered in {time.perf_counter() - t_clip:.1f}s",
          flush=True,
      )
      clip_paths.append(clip_mp4)
      continue

    vp = viewport_map.get(bid, (56, 820, 968, 560))
    cur_rk = int(b.get("story_rank", -99))
    same_story_slide = (prev_story_rk is not None and cur_rk == prev_story_rk and cur_rk > 0)
    t_style = "SAME_STORY_DISSOLVE" if same_story_slide else transition_cycle[idx % len(transition_cycle)]
    prev_story_rk = cur_rk
    ic_preset, ic_sfx = classify_3d_situation(
        str(b.get("locked_title") or b.get("screen_headline") or ""),
        str(b.get("category", "")),
        str(b.get("narration", "")),
        str(b.get("region", "")),
        slot_u=slot_raw,
    )
    if ic_sfx and float(b.get("duration_sec", 0)) >= 3.8 and (
        is_bbc_news_opener_beat(b)
        or str(b.get("region", "")).upper() in SPECIAL_REGIONS_CARD
        or ic_preset in ("ANGER_QUESTIONS", "PROFIT", "LOSS", "MONEY_IDEA", "TRAGEDY_HAZARD", "SPORTS_CRICKET", "TECH_AI")
    ):
      floating_icon_sfx_log.append({"at_sec": round(float(b.get("start_sec", 0.0)) + 0.65, 3), "sfx_key": ic_sfx, "beat_id": bid})
    print(f"[Step 4B | Clip {idx + 1}/{len(beats_list)}] Animating {bid} ({b['duration_sec']:.2f}s, fx={t_style})...", flush=True)
    prev_end_still = animate_beat_clip_ffmpeg(
        still_png,
        b,
        vp,
        b["duration_sec"],
        clip_mp4,
        edition_slot=slot_raw,
        prev_end_still_png=prev_end_still,
        opener_still_png=(opener_png if os.path.isfile(opener_png) else ""),
        transition_style=t_style,
        motion_idx=idx,
    )
    print(f"[Step 4B | Clip {idx + 1}/{len(beats_list)}] OK: {bid} rendered in {time.perf_counter() - t_clip:.1f}s", flush=True)
    clip_paths.append(clip_mp4)

  with open(os.path.join("build", "floating_icon_sfx.json"), "w", encoding="utf-8") as isf:
    json.dump(floating_icon_sfx_log, isf, indent=2)
  print(f"[Step 4C] Stitching {len(clip_paths)} full-bleed clips -> {RAW_STUDIO_MP4}...", flush=True)
  concat_list = os.path.join("build", "concat_studio.txt")
  with open(concat_list, "w", encoding="utf-8") as cf:
    for clip_mp4 in clip_paths:
      cf.write(f"file '{clip_mp4.replace(chr(92), '/')}'\n")

  subprocess.run(
      ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list, "-c", "copy", os.path.abspath(RAW_STUDIO_MP4)],
      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
  )
  print(f"\nModern full-bleed raw render saved to: {RAW_STUDIO_MP4}", flush=True)


if __name__ == "__main__":
  run_newsroom_render()