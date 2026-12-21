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
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from pydantic import BaseModel, Field
import requests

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
  ]
  for fname, css_url in font_specs:
    fpath = os.path.join(fonts_dir, fname)
    if os.path.isfile(fpath) and os.path.getsize(fpath) > 10000:
      continue
    try:
      css = requests.get(css_url, headers={"User-Agent": "Mozilla/4.0"}, timeout=6).text
      m = re.search(r"url\((https://fonts\.gstatic\.com/[^)]+\.ttf)\)", css)
      if m:
        ttf_bytes = requests.get(m.group(1), timeout=10).content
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
          "Complete, cohesive 150-230 word photorealistic Cloudflare Flux prompt dynamically authored by Gemini covering "
          "EVERY applicable attribute from the matching forensic checklist (37-point PERSON, 23-point SCENERY, or 40-point EVENT). "
          "Natural continuous photojournalistic prose, upper-middle framing (18%-55% from top), sharp focus, 8k realism, zero overlaid text."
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
You are the Executive Photojournalistic Prompt Architect for **The AI Newsroom** ({edition_id}).
Focus 100% on THIS SINGLE SEGMENT ONLY (`art_id={rk}`, `{reg_r}` / `{item.get('category', 'NEWS')}`).
1. Classify `scene_type` (`PERSON`, `SCENERY`, `EVENT`, or `PERSON_IN_EVENT`).
2. **Figure out EVERY real-world visual detail yourself** from your world knowledge + the story facts below, and write ONE cohesive, hyper-detailed **150–230 word `cloudflare_prompt`** covering EVERY applicable point of the matching blueprint below!

{FORENSIC_BLUEPRINTS_BLOCK}

### MANDATORY FLUX COMPOSITION GUARDRAILS:
1. **EDITION STYLE:** Blend seamlessly into: `{art_style}`.
2. **UPPER-MIDDLE HERO FRAMING:** Place the hero face, landmark, or focal action prominently across the **upper-middle band (18%–55% from top)** with a slim 12% top headroom margin (never cut off heads, never leave a blank sky or empty wall void).
3. **ACCURACY & GENDER LOCK:** Obey `gender_lock` and `visual_locks` 100%. Never draw a smiling TV anchor at a desk—illustrate the real person, event, or place. Bilateral summits show both nations' flags side-by-side. Indian national sports teams wear BRIGHT ELECTRIC ROYAL BLUE jerseys with saffron-orange accents.
4. **ZERO GARBLED TEXT:** Describe banners, screens, and signs purely by color, light, and visual motif—explicitly end with clean unmarked surfaces and zero readable text/watermarks. ONLY `MARKETS` draws a glowing emerald-green/ruby-red 3D candlestick chart.

{art_examples}

SEGMENT TO ILLUSTRATE:
{json.dumps(item, ensure_ascii=False)}
"""
    def _val_one(d: dict) -> bool:
      cf_p = str(d.get("cloudflare_prompt") or "").strip()
      w_cnt = len(cf_p.split())
      if w_cnt < 110:
        print(f"     [Step 4 | Forensic Guard] art_id={rk} prompt too thin ({w_cnt}w < 110w); regenerating full detail...", flush=True)
        return False
      return True

    res = call_gemini_structured(
        keys=rot_keys,
        prompt=seg_prompt,
        schema_cls=SingleForensicSceneOutput,
        validator_fn=_val_one,
        stage_label=f"Step 4 Forensic Art Director (art_id={rk})",
        temperature=0.45,
    )
    vis = str(res.get("cloudflare_prompt") or "").strip()
    lock_prefix = ", ".join(locks)
    core_vis = f"{lock_prefix}. {vis}" if lock_prefix else vis
    tail = (
        "upper-middle editorial framing filling the upper half cleanly, luminous natural light, 8k photojournalistic realism, plain solid unmarked clothing, blank abstract screens, zero readable text, zero labeled maps, zero numbers"
        if reg_r in BRIGHT_NATURAL_REGIONS
        else "upper-middle editorial framing filling the upper half cleanly, crisp cinematic documentary lighting, 8k photojournalistic realism, plain solid unmarked clothing, blank abstract screens, zero readable text, zero labeled maps, zero numbers"
    )
    return rk, f"{core_vis}. {tail}"

  final_prompts: dict[int, str] = {}
  with ThreadPoolExecutor(max_workers=4) as art_pool:
    futs = {art_pool.submit(_build_one_scene, i, it): int(it["story_rank"]) for i, it in enumerate(story_items)}
    for fut in as_completed(futs):
      rk_done, prompt_done = fut.result()
      final_prompts[rk_done] = prompt_done
      print(f"     [Step 4 | Forensic Ready] art_id={rk_done} ({len(prompt_done.split())} words)", flush=True)

  print(f"     [Art Style Locked] {art_style} | Accent: {accent_hex}", flush=True)
  return final_prompts, accent_hex


def _soften_cf_prompt(prompt: str) -> str:
  banned = (
      r"\b(blood|bloody|gun|guns|rifle|weapon|weapons|murder|kill|killing|killed|dead|corpse|"
      r"terror|terrorist|bomb|explosion|violence|violent|assault|mob|attack|syringes?|needle|"
      r"handcuffs?|arrested|police|bribe|bribery|scam|fraud)\b"
  )
  return re.sub(r"\s+", " ", re.sub(banned, "dramatic news", prompt, flags=re.I)).strip()


def fetch_cloudflare_bg(
    beat: dict, cf_prompt: str, out_jpg: str, cf_state: dict, art_id: int = 0, flux_steps: int = 6
) -> str:
  """Generates crisp aspect-preserved artwork (1080px wide, zero stretching) across all Cloudflare accounts."""
  if os.path.isfile(out_jpg) and os.path.getsize(out_jpg) > 8000:
    return out_jpg
  accounts: list[tuple[str, str]] = cf_state.get("accounts") or []
  if not accounts or not cf_prompt:
    return ""

  round_num = 0
  active_prompt = cf_prompt[:2200]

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
          resp = requests.post(url, headers=headers, json=payload, timeout=50)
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
  """Composites aspect-preserved sharp artwork seamlessly into a full-bleed 1080x1920 atmospheric canvas."""
  surf = theme["surface"]
  if not bg_image_path or not os.path.isfile(bg_image_path):
    return Image.new("RGB", (CANVAS_W, CANVAS_H), surf)

  raw = Image.open(bg_image_path).convert("RGB")
  base_blur = _fit_cover(raw, CANVAS_W, CANVAS_H, v_bias=0.35).filter(
      ImageFilter.GaussianBlur(22 if is_detail_card else 34)
  )
  base_blur = ImageEnhance.Brightness(base_blur).enhance(
      0.66 if slot_u == "PINK_BULLETIN" else (0.58 if is_detail_card else 0.50)
  )
  canvas = Image.alpha_composite(
      base_blur.convert("RGBA"),
      Image.new("RGBA", (CANVAS_W, CANVAS_H), (*theme["tint"], 108 if is_detail_card else 135)),
  )

  sharp = ImageEnhance.Color(raw).enhance(1.08)
  sw, sh = sharp.size
  if sw != CANVAS_W:
    sh = int(round(sh * (CANVAS_W / max(1, sw))))
    sharp = sharp.resize((CANVAS_W, sh), Image.Resampling.LANCZOS)
  max_sh = 1280 if is_detail_card else (1180 if slot_u in ("PINK_BULLETIN", "OWLS_BOX") else 1120)
  if sh > max_sh:
    sharp = sharp.crop((0, 0, CANVAS_W, max_sh))
    sh = max_sh

  alpha_mask = Image.new("L", (CANVAS_W, sh), 255)
  m_draw = ImageDraw.Draw(alpha_mask)
  top_fade = 68 if art_top_y > 20 else 0
  bot_fade = 130 if is_detail_card else 220
  for ry in range(top_fade):
    m_draw.line([(0, ry), (CANVAS_W, ry)], fill=int(255 * (ry / max(1, top_fade))))
  for ry in range(bot_fade):
    yy = sh - 1 - ry
    if yy >= 0:
      m_draw.line([(0, yy), (CANVAS_W, yy)], fill=int(255 * (ry / max(1, bot_fade))))

  sharp_rgba = sharp.convert("RGBA")
  sharp_rgba.putalpha(alpha_mask)
  canvas.alpha_composite(sharp_rgba, (0, art_top_y))

  scrim = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
  s_draw = ImageDraw.Draw(scrim)
  if is_detail_card:
    # Keep scrim below the sharp photo edge so the glass card itself controls transparency cleanly
    scrim_start = 1280
    max_scrim_a = 155
  else:
    scrim_start = 820 if slot_u in ("PINK_BULLETIN", "OWLS_BOX") else 880
    max_scrim_a = 244
  for ry in range(scrim_start, CANVAS_H):
    prog = (ry - scrim_start) / max(1, CANVAS_H - scrim_start)
    s_draw.line([(0, ry), (CANVAS_W, ry)], fill=(*surf, int(min(max_scrim_a, max_scrim_a * (prog ** 1.08)))))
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
  ol = Image.new("RGBA", img.size, (0, 0, 0, 0))
  d = ImageDraw.Draw(ol)
  for cx, cy, flip in ((64, 118, 1), (CANVAS_W - 64, 118, -1)):
    for ang_deg in range(0, 360, 60):
      rad = math.radians(ang_deg)
      px, py = cx + int(math.cos(rad) * 26), cy + int(math.sin(rad) * 26)
      d.ellipse([px - 17, py - 17, px + 17, py + 17], fill=(248, 174, 204, 130))
    d.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], fill=(255, 226, 148, 170))
    d.polygon([(cx + flip * 36, cy + 18), (cx + flip * 62, cy + 8), (cx + flip * 52, cy + 32)], fill=(146, 206, 168, 115))
    d.polygon([(cx + flip * 16, cy + 40), (cx + flip * 34, cy + 62), (cx + flip * 8, cy + 56)], fill=(146, 206, 168, 115))
  for sx, sy, sr in ((175, 138, 12), (CANVAS_W - 180, 144, 11), (112, 232, 8), (CANVAS_W - 112, 240, 8)):
    pts = [(sx, sy - sr), (sx + sr // 4, sy - sr // 4), (sx + sr, sy), (sx + sr // 4, sy + sr // 4),
           (sx, sy + sr), (sx - sr // 4, sy + sr // 4), (sx - sr, sy), (sx - sr // 4, sy - sr // 4)]
    d.polygon(pts, fill=(255, 230, 150, 195))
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
) -> int:
  """Draws airy editorial headlines with word-span yellow highlight blocks on matched tension words."""
  _strip_chars = ".,!?:;\"'…—–-"
  def _norm_hl_tok(tok_s: str) -> str:
    tu = tok_s.strip().upper()
    return tu if tu in _EMOTICON_TOKS else tu.strip(_strip_chars)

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
    w_widths = [_tracked_text_width(draw, w, font, tracking=tracking) for w in words]

    # Measure total line width including subtle breathing gap at highlight-block transitions
    total_w = 0.0
    for wi, ww in enumerate(w_widths):
      total_w += ww
      if wi < len(words) - 1:
        total_w += sp_w + (trans_pad if (use_flat_block and flags[wi] != flags[wi + 1]) else 0.0)

    x_start = start_x + max(0, (box_w - int(round(total_w))) // 2) if align_center else start_x
    bbox = draw.textbbox((x_start, y), line, font=font)

    # Pre-compute each word's exact x span
    x_spans: list[tuple[float, float]] = []
    cx = float(x_start)
    for wi, ww in enumerate(w_widths):
      x_spans.append((cx, cx + ww))
      if wi < len(words) - 1:
        cx += ww + sp_w + (trans_pad if (use_flat_block and flags[wi] != flags[wi + 1]) else 0.0)

    if use_flat_block and any(flags):
      # Draw one unified rounded yellow block per contiguous run of highlighted words
      idx_w = 0
      while idx_w < len(words):
        if flags[idx_w]:
          run_end = idx_w
          while run_end + 1 < len(words) and flags[run_end + 1]:
            run_end += 1
          rx1 = int(round(x_spans[idx_w][0])) - 12
          rx2 = int(round(x_spans[run_end][1])) + 12
          draw.rounded_rectangle([rx1, bbox[1] - 10, rx2, bbox[3] + 10], radius=10, fill=hl_bg)
          idx_w = run_end + 1
        else:
          idx_w += 1

      for wi, w in enumerate(words):
        wx = int(round(x_spans[wi][0]))
        if flags[wi]:
          _draw_tracked_text(draw, (wx, y), w, font, hl_fg, tracking=tracking)
        else:
          _draw_tracked_text(draw, (wx + 2, y + 3), w, font, (6, 10, 18), tracking=tracking)
          _draw_tracked_text(draw, (wx, y), w, font, base_fg, tracking=tracking)
      max_bottom = max(max_bottom, bbox[3] + 14)
    else:
      for wi, w in enumerate(words):
        wx = int(round(x_spans[wi][0]))
        col = hl_bg if (not use_flat_block and flags[wi]) else base_fg
        _draw_tracked_text(draw, (wx + 3, y + 4), w, font, (4, 6, 14), tracking=tracking)
        _draw_tracked_text(draw, (wx + 1, y + 2), w, font, (6, 10, 18), tracking=tracking)
        _draw_tracked_text(draw, (wx, y), w, font, col, tracking=tracking)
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
  content_w = CANVAS_W - margin_x * 2
  top_safe_y = 86 if (is_pink or is_owls) else 238

  # --- 2. FULL-BLEED STORY / SEGMENT OPENER ---
  if is_opener:
    art_y = 0 if (is_pink or is_owls) else 216
    img = _build_fullbleed_canvas(bg_image_path, theme, slot_u, art_top_y=art_y)
    if is_pink:
      _draw_pink_botanical_accents(img)
    elif is_owls:
      _draw_owls_geometric_accents(img)
    draw = ImageDraw.Draw(img)

    disp_style = "casual_hand" if (is_pink or is_owls) else "pro_display"
    pill_style = "casual_body" if (is_pink or is_owls) else "pro_mono"

    if is_pink or is_owls:
      show_lbl = "PINK BULLETIN  •  THE AI NEWSROOM" if is_pink else "OWL'S BOX  •  THE AI NEWSROOM"
      f_sh = load_font(22, bold=True, style=pill_style)
      sw = int(draw.textlength(show_lbl, font=f_sh)) + 36
      _draw_frosted_glass_box(img, (margin_x, top_safe_y, margin_x + sw, top_safe_y + 44), 22, (*theme["surface"], 185), (255, 255, 255, 70))
      draw = ImageDraw.Draw(img)
      draw.text((margin_x + 18, top_safe_y + 9), show_lbl, font=f_sh, fill=(252, 246, 250))

    cat_tag = (beat.get("screen_tag") or beat.get("category") or "UPDATE").upper()
    f_cat = load_font(26, bold=True, style=pill_style)
    cat_tr = 2.4
    cw_tag = _tracked_text_width(draw, cat_tag, f_cat, tracking=cat_tr) + 42

    raw_hl = str(beat.get("locked_title") or beat.get("screen_headline") or "LIVE UPDATE").strip()
    if is_pink:
      _keep_upper = {"OTT", "SPF", "DIY", "AC", "PCOS", "UV", "TV", "AI", "BMI", "EU", "US", "UK", "UPI", "G20", "IPL", "ISL", "IST"}
      def _pink_tc_tok(tok: str) -> str:
        return "-".join(p.upper() if p.strip(".,!?:;&").upper() in _keep_upper else p.capitalize() for p in tok.split("-"))
      hl_txt = " ".join(_pink_tc_tok(w) for w in raw_hl.split())
      hl_tr = 1.4
    else:
      hl_txt = raw_hl.upper()
      hl_tr = 2.6
    hl_tokens = {
        (tok.strip().upper() if tok.strip().upper() in _EMOTICON_TOKS else tok.strip(".,!?:;\"'…—–-").upper())
        for ph in (beat.get("locked_highlights") or beat.get("highlight_words") or [])
        for tok in str(ph).split()
        if (tok.strip().upper() in _EMOTICON_TOKS or len(tok.strip(".,!?:;\"'…—–-")) >= 2)
    }
    hl_safe_w = content_w - 116  # Keeps right edge cleanly clear of Reels/FB Like-button rail
    h_sz = 78 if not is_owls else 82
    f_hl = load_font(h_sz, bold=True, style=disp_style)
    hl_lines = wrap_text(draw, hl_txt, f_hl, hl_safe_w, tracking=hl_tr)
    while len(hl_lines) > 3 and h_sz > 54:
      h_sz -= 4
      f_hl = load_font(h_sz, bold=True, style=disp_style)
      hl_lines = wrap_text(draw, hl_txt, f_hl, hl_safe_w, tracking=hl_tr)

    line_step = int(h_sz * 1.24)
    pills_y = 1344
    hl_start_y = max(860, pills_y - 34 - len(hl_lines[:3]) * line_step)
    cat_y = hl_start_y - 76

    _draw_centered_pill(
        draw, (margin_x, cat_y, margin_x + cw_tag, cat_y + 50),
        cat_tag, f_cat, theme["accent"], (255, 255, 255), radius=12, tracking=cat_tr,
    )

    _draw_modern_headline_lines(
        draw, hl_lines[:3], hl_tokens, f_hl, margin_x, hl_start_y, line_step,
        theme["hl_bg"], theme["hl_fg"], use_flat_block=True, tracking=hl_tr,
    )

    # Deduplicate overlapping pills (e.g. '₹500 CRORE' vs '₹500 CRORE DEAL')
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
    f_pl = load_font(25, bold=True, style=pill_style)
    pl_tr = 2.0
    px = margin_x
    for p_txt in pills:
      if len(p_txt) > 28:
        p_txt = p_txt[:25].rstrip() + "..."
      pw = _tracked_text_width(draw, p_txt, f_pl, tracking=pl_tr) + 44
      if px + pw > CANVAS_W - 144:
        break
      pill_bg = (68, 22, 50, 212) if is_pink else ((28, 22, 64, 210) if is_owls else (18, 28, 52, 205))
      pill_edge = (255, 204, 228, 130) if is_pink else ((196, 152, 255, 115) if is_owls else (255, 255, 255, 92))
      _draw_frosted_glass_box(img, (px, pills_y, px + pw, pills_y + 56), 28, pill_bg, pill_edge)
      draw = ImageDraw.Draw(img)
      _draw_centered_pill(draw, (px, pills_y, px + pw, pills_y + 56), p_txt, f_pl, None, (248, 251, 255), tracking=pl_tr)
      px += pw + 16

    if bg_image_path and os.path.isfile(bg_image_path):
      _draw_imaginary_artwork_tag(img, margin_x=136)
    img.save(out_png)
    return 72, 1480, CANVAS_W - 216, 60

  # --- 3. MODERN DYNAMIC-HEIGHT FROSTED GLASS CARD + INTEGRATED SUBTITLE DOCK ---
  art_y = 0 if (is_pink or is_owls) else 216
  img = _build_fullbleed_canvas(bg_image_path, theme, slot_u, art_top_y=art_y, is_detail_card=True)
  if is_pink:
    _draw_pink_botanical_accents(img)
  elif is_owls:
    _draw_owls_geometric_accents(img)
  draw = ImageDraw.Draw(img)

  disp_style = "casual_hand" if (is_pink or is_owls) else "pro_display"
  pill_style = "casual_body" if (is_pink or is_owls) else "pro_mono"
  body_style = "casual_body" if (is_pink or is_owls) else "sans"

  card_x1 = 32  # Flush with frosted glass card edges (x=32 .. CANVAS_W-32)
  cat_tag = (beat.get("screen_tag") or beat.get("category") or "DETAIL").upper()
  f_cat = load_font(25, bold=True, style=pill_style)
  cat_tr = 2.2
  cw_tag = _tracked_text_width(draw, cat_tag, f_cat, tracking=cat_tr) + 40
  _draw_centered_pill(
      draw, (card_x1, top_safe_y, card_x1 + cw_tag, top_safe_y + 50),
      cat_tag, f_cat, theme["accent"], (255, 255, 255), radius=12, tracking=cat_tr,
  )

  hero_stat = (beat.get("hero_stat") or "").upper()
  if hero_stat and not is_outro:
    hs_txt = hero_stat[:32].strip()
    max_hs_w = max(240, CANVAS_W - (card_x1 + cw_tag + 20) - card_x1)
    hs_sz = 25
    hs_tr = 2.0
    f_hs = load_font(hs_sz, bold=True, style=pill_style)
    while hs_sz > 18 and (_tracked_text_width(draw, hs_txt, f_hs, tracking=hs_tr) + 38) > max_hs_w:
      hs_sz -= 1
      hs_tr = max(1.0, hs_tr - 0.15)
      f_hs = load_font(hs_sz, bold=True, style=pill_style)
    hs_w = min(max_hs_w, _tracked_text_width(draw, hs_txt, f_hs, tracking=hs_tr) + 38)
    hx1 = CANVAS_W - card_x1 - hs_w
    _draw_frosted_glass_box(img, (hx1, top_safe_y, CANVAS_W - card_x1, top_safe_y + 50), 12, (*theme["surface"], 210), (*theme["hl_bg"], 165))
    draw = ImageDraw.Draw(img)
    _draw_centered_pill(draw, (hx1, top_safe_y, CANVAS_W - card_x1, top_safe_y + 50), hs_txt, f_hs, None, theme["sub"], tracking=hs_tr)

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
  h_sz = 56 if is_pink else (60 if is_owls else 58)
  f_hl = load_font(h_sz, bold=True, style=disp_style)
  hl_lines = wrap_text(draw, hl_txt, f_hl, CANVAS_W - 124, tracking=hl_tr)
  while len(hl_lines) > 2 and h_sz > 42:
    h_sz -= 4
    f_hl = load_font(h_sz, bold=True, style=disp_style)
    hl_lines = wrap_text(draw, hl_txt, f_hl, CANVAS_W - 124, tracking=hl_tr)
  hl_line_step = int(h_sz * 1.24)
  hl_block_h = len(hl_lines[:2]) * hl_line_step

  has_fashion_swatches = (region_key == "FASHION" and bool(beat.get("screen_bullets")))
  swatch_h = 54 if has_fashion_swatches else 0

  # Pre-measure exact bullet/widget content height so the card hugs its content & frees image space above!
  vw = ((CANVAS_W - 112) // 2) * 2
  probe_strip = out_png + "_probe.png"
  _, _, raw_content_h = render_scroll_text_strip(beat, vw, 180, probe_strip, edition_slot=slot_u, measure_only=True)

  # Anchor card bottom at y=1608 (wrapping right around the fixed subtitle band at MarginV=348)
  dock_h = 128
  panel_y2 = 1608
  min_panel_y1 = 580 if (is_pink or is_owls) else 616
  ideal_card_h = 52 + hl_block_h + swatch_h + 16 + raw_content_h + 14 + dock_h
  panel_y1 = max(min_panel_y1, panel_y2 - ideal_card_h)

  panel_fill = (52, 20, 42, 122) if is_pink else ((18, 16, 48, 126) if is_owls else (*theme["surface"], 120))
  panel_outline = (255, 224, 236, 135) if is_pink else ((186, 132, 255, 140) if is_owls else (200, 224, 255, 125))
  _draw_frosted_glass_box(
      img, (32, panel_y1, CANVAS_W - 32, panel_y2), 26,
      panel_fill, panel_outline, blur_radius=5, gradient_bottom_boost=44, glass_sheen=True,
  )
  draw = ImageDraw.Draw(img)

  draw.rounded_rectangle([60, panel_y1 + 24, 152, panel_y1 + 32], radius=4, fill=theme["hl_bg"])
  y_after_hl = _draw_modern_headline_lines(
      draw, hl_lines[:2], hl_tokens, f_hl, 60, panel_y1 + 46, hl_line_step,
      theme["hl_bg"], theme["hl_fg"], use_flat_block=False, tracking=hl_tr,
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
    cx, cy = 60, y_after_hl + 4
    f_sw = load_font(22, bold=True, style=body_style)
    drew_any = False
    for ch_t in chips:
      sws = [swatch_rgb[k] for k in swatch_rgb if re.search(rf"\b{re.escape(k)}\b", ch_t)][:2]
      if not sws:
        continue
      drew_any = True
      pw = int(draw.textlength(ch_t, font=f_sw)) + 34 + len(sws) * 28
      if cx + pw > CANVAS_W - 60:
        break
      draw.rounded_rectangle([cx, cy, cx + pw, cy + 40], radius=20, fill=(78, 28, 58), outline=(255, 224, 236), width=1)
      tx = cx + 14
      for sc in sws:
        draw.ellipse([tx, cy + 9, tx + 22, cy + 31], fill=sc, outline=(255, 255, 255), width=2)
        tx += 28
      draw.text((tx + 4, cy + 7), ch_t, font=f_sw, fill=(255, 246, 248))
      cx += pw + 14
    if drew_any:
      y_after_hl += 52

  # Subtle 2050 Live Transcript Dock inside the bottom of the card directly behind the borderless subtitles
  dock_y1 = panel_y2 - dock_h
  dock_ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
  dd = ImageDraw.Draw(dock_ov)
  dock_tint = (32, 8, 24, 132) if is_pink else ((10, 8, 30, 128) if is_owls else (4, 8, 18, 124))
  dd.rounded_rectangle([34, dock_y1, CANVAS_W - 34, panel_y2 - 2], radius=22, fill=dock_tint)
  dd.line([(60, dock_y1 + 2), (CANVAS_W - 60, dock_y1 + 2)], fill=(255, 255, 255, 34), width=1)
  # Minimal 3-bar audio waveform indicator aligned on the left rail
  for bi, bh_bar in enumerate((12, 22, 15)):
    bx = 56 + bi * 6
    by_mid = dock_y1 + 62
    dd.rounded_rectangle([bx, by_mid - bh_bar // 2, bx + 3, by_mid + bh_bar // 2], radius=2, fill=(*theme["hl_bg"], 210))
  img = Image.alpha_composite(img.convert("RGBA"), dock_ov).convert("RGB")

  if bg_image_path and os.path.isfile(bg_image_path) and not is_outro:
    # Place Imaginary artwork tag neatly right above the card's top-right edge (never colliding with Facebook icons)
    ov_art = Image.new("RGBA", img.size, (0, 0, 0, 0))
    oa_d = ImageDraw.Draw(ov_art)
    f_art = load_font(16, bold=False, style="script")
    lbl = "Imaginary artwork"
    tw = int(oa_d.textlength(lbl, font=f_art))
    tx, ty = CANVAS_W - 44 - tw, max(top_safe_y + 52, panel_y1 - 24)
    oa_d.text((tx + 1, ty + 1), lbl, font=f_art, fill=(4, 6, 12, 110))
    oa_d.text((tx, ty), lbl, font=f_art, fill=(235, 240, 248, 140))
    img = Image.alpha_composite(img.convert("RGBA"), ov_art).convert("RGB")

  img.save(out_png)

  vx1 = 56
  vy1 = min(y_after_hl + 14, dock_y1 - 140)
  vh = max(140, ((dock_y1 - 12 - vy1) // 2) * 2)
  return vx1, vy1, vw, vh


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
      if (
          1 <= rk <= 8 and reg not in SPECIAL_REGIONS_CARD and bid.endswith("_3") and tip
          and re.search(r"\b(1800[\s-]?\d+|1930|1933|1915|1070|112|100|108|\.gov\.in|\.nic\.in)\b", tip, re.I)
          and not re.search(r"\b(1800[\s-]?\d+|1930|1933|1915|1070|112|100|108|helpline|\.gov\.in|\.nic\.in)\b", " ".join(tk_list), re.I)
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
    # Cinema, Anime/LitRPG & OTT beats in Segment #1 cover distinct titles -> each beat gets its own dedicated artwork
    ekey = (rank, reg_key, beat["beat_id"]) if reg_key in ("OTT", "ANIME") else (rank, reg_key)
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
    # Ignore Beat 3 bridge lines on multi-beat news stories so next-story teasers never hijack this story's artwork
    is_news_bridge_beat = (str(beat.get("beat_id", "")).endswith("_3") and reg_key not in SPECIAL_REGIONS_CARD)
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
      v_locks.append("three giant maritime oil tankers at dusk in the Strait of Hormuz with dramatic flames and dark smoke on open sea")

    is_true_sports = (reg_g == "SPORTS_OTT") or (
        reg_g not in SPECIAL_REGIONS_CARD
        and (
            "SPORTS" in str(g_info.get("category", "")).upper()
            or bool(re.search(r"\b(cricket\s+match|odi|test\s+match|t20|wicket|century|ipl|asia\s+cup|hockey|isl|mohun\s+bagan|east\s+bengal)\b", blob_l))
        )
    )
    if is_true_sports:
      if re.search(r"\b(india|indian|ind-w|ind\s+vs|rohit|kohli|virat|mandhana|harmanpreet|bumrah|u-19|under-19)\b", blob_l):
        v_locks.append("wearing bright electric royal blue Indian national team jersey with saffron-orange shoulder accents")
      if re.search(r"\b(cricket|odi|test\s+match|t20|wicket|century|asia\s+cup|rohit|kohli|virat|mandhana)\b", blob_l):
        v_locks.append("holding a wooden willow cricket bat with batting pads and helmet beside wooden cricket stumps on a green pitch")
      has_mb = bool(re.search(r"\bmohun\s+bagan\b", blob_l))
      has_eb = bool(re.search(r"\beast\s+bengal\b", blob_l))
      if has_mb and has_eb:
        v_locks.append("Kolkata football derby players in maroon-and-green striped jerseys competing against players in red-and-gold halved jerseys inside a packed floodlit stadium")
      elif has_mb:
        v_locks.append("wearing maroon and dark green vertical striped Mohun Bagan football jersey")
      elif has_eb:
        v_locks.append("wearing red and gold halved East Bengal football jersey")

    if reg_g == "WEATHER":
      if re.search(r"\b(kolkata|bengal|hooghly|howrah)\b", blob_l):
        v_locks.append("pure outdoor scenic Kolkata Howrah Bridge, yellow taxis, misty winter morning skyline")
      else:
        v_locks.append("pure outdoor scenic misty Indian winter morning skyline and hills, luminous natural atmosphere, no people")
    elif reg_g in ("BEAUTY_WEATHER", "FASHION", "LADIES_GYM", "EATING_HABITS", "BEAUTY_GLOBAL") and re.search(
        r"\b(intimate|period|menstrual|innerwear|hygiene|chafing|urinary|burning|vaginal|breast|nipple|bra\s+fit|pelvic|cotton\s+towel)\b",
        blob_l,
    ):
      v_locks.append(
          "serene sunlit pastel wellness flat-lay featuring neatly folded soft white organic cotton towels, a ceramic bowl of warm water, fresh chamomile flowers, and a warm herbal tea cup on a clean cream linen surface, pure editorial wellness still life, no people"
      )
    elif reg_g == "LADIES_GYM":
      v_locks.append(
          "26-year-old Indian woman standing upright and smiling warmly in a bright sunlit home or clean studio wearing a modest athletic t-shirt and leggings, holding a pair of small light dumbbells relaxed at waist level with natural straight standing posture, realistic natural anatomy, no bending or awkward poses"
      )
    elif reg_g == "EATING_HABITS":
      v_locks.append("bright sunlit Kolkata home kitchen table with a wholesome freshly prepared Bengali balanced plate and warm home atmosphere")
    elif reg_g == "ASTROLOGY":
      v_locks.append("serene celestial midnight indigo sky filled with glowing golden zodiac constellations, luminous crescent moon, and soft cosmic dust, pure atmospheric sky artwork, no charts, no graphs, no people, no text")
    elif reg_g == "REMEDY":
      v_locks.append("warm lamp-lit Kolkata home bedtime wellness still life with a small brass bowl of golden mustard oil, fresh herbs, and a folded white cotton towel on a wooden table against a plain smooth wall, strictly no wall posters, no framed art, no text")
    elif reg_g in ("OTT", "ANIME"):
      v_locks.append("cinematic high-drama visual depicting the exact featured film, anime, LitRPG fantasy, or series world itself, clean unmarked surfaces, strictly zero wall posters, zero framed pictures, zero text or logos")
    elif reg_g == "OWLS_BOX":
      v_locks.append("four tired-but-relaxed young Indian women friends unwinding on floor cushions after work in a warm lamp-lit Kolkata living room at night with plain smooth painted walls, strictly zero wall posters, zero framed pictures, zero text")

    if re.search(r"\b(tomorrow\s+watch|tomorrow'?s\s+watchlist|3-point\s+watchlist)\b", blob_l) and reg_g not in ("ASTROLOGY", "MARKETS", "BULLION"):
      v_locks.append("atmospheric misty Kolkata morning dawn skyline with golden sunrise rays over Howrah Bridge and a neat wooden desk with a steaming mug, pure scenic editorial shot, no blank portrait, no text")

    is_women_sport = bool(re.search(r"\b(women'?s|ind-w|sa-w|mandhana|harmanpreet|sune\s+luus|wolvaardt)\b", blob_l))
    if reg_g in ("PINK_BULLETIN", "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM", "EATING_HABITS", "SELFIE", "WOMEN_WINS") or is_women_sport:
      g_info["gender_lock"] = "FEMALE_ONLY"
    elif male_detect_re.search(blob) and not re.search(r"\bmamata\b", blob_l):
      g_info["gender_lock"] = "MALE_ONLY"
      if re.search(r"\b(coal\s+miners?|miners?|colliery|workers?\s+trapped|rescue\s+workers?)\b", blob_l):
        v_locks.append("male Indian NDRF disaster rescue workers wearing plain solid orange-and-navy unmarked coveralls and yellow hard hats")
    elif female_detect_re.search(blob) or re.search(r"\bmamata\b", blob_l):
      g_info["gender_lock"] = "FEMALE_ONLY"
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

  if prev_hash != fp_hash:
    for fname in os.listdir(BG_ART_DIR):
      if fname.endswith(".jpg"):
        try:
          os.remove(os.path.join(BG_ART_DIR, fname))
        except OSError:
          pass
    with open(manifest_path, "w", encoding="utf-8") as mf:
      json.dump({"fingerprint": fp_hash, "edition_id": timeline.get("edition_id", "")}, mf, indent=2)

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
    story_bg_map[aid] = fetch_cloudflare_bg(rep_beat, cartoon_prompts.get(aid, ""), bg_jpg, cf_state, art_id=aid, flux_steps=(8 if aid == first_news_id else 6))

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
  """Renders unified-font bullets + 2x2 Bento tiles and returns (total_h, max_scroll, raw_content_h)."""
  if is_bbc_news_opener_beat(beat) or beat.get("beat_id") in ("beat_00_intro", "beat_00_cold_open"):
    if not measure_only:
      Image.new("RGBA", (vw, vh + 4), (0, 0, 0, 0)).save(out_png)
    return vh, 0, 0

  slot_u = (edition_slot or "MORNING").upper()
  is_pink = slot_u == "PINK_BULLETIN"
  is_owls = slot_u == "OWLS_BOX"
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

  kicker_style = "casual_hand" if is_casual else "pro_mono"
  body_style = "casual_body" if is_casual else "sans"
  kicker_tr = 2.0 if is_casual else 3.0
  body_tr = 0.8
  font_kicker = load_font(25 if has_widget else 32, bold=True, style=kicker_style)
  font_body = load_font(33 if has_widget else 42, bold=True, style=body_style)
  line_h = 43 if has_widget else 54
  item_gap = 11 if has_widget else 20
  pad_x, pad_top, pad_bot = 4, 10, 12  # Aligns kicker, bullet bars, red pill & Bento tiles on exact x=60 rail
  max_w = vw - (pad_x * 2) - 36

  # Harmonized translucent tile palette (lets subtle photo color glow through while keeping numbers 100% sharp)
  if is_pink:
    tile_bg = (74, 26, 56, 186)
    tile_border = (255, 216, 234, 130)
    hdr_pill_bg = (196, 48, 112, 238)
    lbl_col = (255, 226, 158, 255)
    bullet_col = (252, 184, 214, 255)
  elif is_owls:
    tile_bg = (28, 22, 68, 188)
    tile_border = (194, 146, 255, 135)
    hdr_pill_bg = (124, 58, 237, 238)
    lbl_col = (252, 206, 56, 255)
    bullet_col = (196, 148, 255, 255)
  else:
    tile_bg = (18, 30, 56, 186)
    tile_border = (172, 208, 252, 125)
    hdr_pill_bg = (214, 38, 56, 238)
    lbl_col = (250, 206, 52, 255)
    bullet_col = (250, 198, 34, 255)

  dummy = Image.new("RGBA", (10, 10))
  d_draw = ImageDraw.Draw(dummy)
  draw_ops: list[tuple[int, int, str, object, tuple]] = []
  bar_ops: list[tuple[int, int, int]] = []
  kicker_ops: list[tuple[int, int, str, object, tuple]] = []
  item_groups: list[tuple[list[tuple[int, int, str, object, tuple]], tuple[int, int, int]]] = []
  y = pad_top

  kicker = str(beat.get("briefing_kicker") or "").strip()
  if kicker:
    for kl in wrap_text(d_draw, kicker, font_kicker, max_w + 24, tracking=kicker_tr):
      op = (pad_x, y, kl, font_kicker, lbl_col, kicker_tr)
      draw_ops.append(op)
      kicker_ops.append(op)
      y += 42 if has_widget else 48
    y += 12

  for kind, txt in (beat.get("briefing_items") or []):
    wrapped = wrap_text(d_draw, txt, font_body, max_w, tracking=body_tr)
    if not wrapped:
      continue
    t_col = (165, 245, 255, 255) if kind == "tip" else (252, 250, 255, 255)
    item_y0 = y + 8
    grp_ops = []
    for wl in wrapped:
      op = (pad_x + 26, y, wl, font_body, t_col, body_tr)
      draw_ops.append(op)
      grp_ops.append(op)
      y += line_h
    b_op = (item_y0, y - 10, 6)
    bar_ops.append(b_op)
    item_groups.append((grp_ops, b_op))
    y += item_gap

  poll_boxes: list[str] = []
  if beat.get("beat_id") == "beat_99_outro":
    ab_chips = [str(c).strip() for c in (beat.get("screen_bullets") or []) if str(c).strip()][:2]
    if len(ab_chips) == 2 and ab_chips[0].upper().startswith("A:") and ab_chips[1].upper().startswith("B:"):
      poll_boxes = ab_chips
      y += 120

  widget_kind, widget_h = "", 0
  if has_widget:
    if w_grid:
      widget_kind = "WEATHER_GRID"
      w_cnt = min(10, len(w_grid))
      w_rows_cnt = (w_cnt + 1) // 2
      row_h_calc = 62 if w_rows_cnt <= 3 else (50 if w_rows_cnt <= 5 else 40)
      widget_h = 48 + w_rows_cnt * row_h_calc + 10
    elif ott_score_str:
      widget_kind = "OTT_RATING"
      widget_h = 274
    elif v_stats:
      widget_kind = "DATA_BENTO"
      bento_rows = (len(v_stats) + 1) // 2
      widget_h = 48 + bento_rows * 116 + 8

  content_h = max(y + pad_bot, (y + 20 + widget_h + 8) if widget_kind else 0)
  total_h = max(vh, content_h)
  if measure_only:
    return total_h, max(0, content_h - vh), content_h
  strip = Image.new("RGBA", (vw, total_h + 4), (0, 0, 0, 0))
  s_draw = ImageDraw.Draw(strip)

  # Sleek modern vertical accent bars beside each bullet
  for by0, by1, bw_bar in bar_ops:
    s_draw.rounded_rectangle([pad_x, by0, pad_x + bw_bar, max(by0 + 22, by1)], radius=3, fill=bullet_col)

  for tx, ty, txt, fnt, col, tr_val in draw_ops:
    _draw_tracked_text(s_draw, (tx + 2, ty + 3), txt, fnt, (4, 8, 16, 230), tracking=tr_val)
    _draw_tracked_text(s_draw, (tx, ty + 1), txt, fnt, (4, 8, 16, 145), tracking=tr_val)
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
          "CULINARY": "MIDNIGHT KITCHEN HACK",
          "WELLNESS": "MIDNIGHT WILDCARD",
      }
      hdr_txt = hdr_map.get(reg_up, "QUICK HIGHLIGHTS")
      f_hdr = load_font(24, bold=True, style=kicker_style)
      hdr_tr = 2.6
      hw = _tracked_text_width(s_draw, hdr_txt, f_hdr, tracking=hdr_tr) + 40
      _draw_centered_pill(
          s_draw, (wx1, wy1, wx1 + hw, wy1 + 42),
          hdr_txt, f_hdr, hdr_pill_bg, (255, 248, 250, 255), radius=21, tracking=hdr_tr,
      )

      col_gap, row_gap = 14, 12
      tile_w = (wx2 - wx1 - col_gap) // 2
      tile_h = 104
      f_lbl = load_font(20, bold=True, style=kicker_style)
      f_val = load_font(30, bold=True, style=("casual_body" if is_casual else "pro_display"))
      lbl_tr, val_tr = 2.0, 0.8

      for di, drow in enumerate(v_stats[:4]):
        r_i, c_i = divmod(di, 2)
        tx1 = wx1 + c_i * (tile_w + col_gap)
        ty1 = wy1 + 48 + r_i * (tile_h + row_gap)
        s_draw.rounded_rectangle([tx1, ty1, tx1 + tile_w, ty1 + tile_h], radius=16, fill=tile_bg, outline=tile_border, width=2)
        lbl, val = (drow.split(":", 1) if ":" in drow else ("DETAIL", drow))
        _draw_tracked_text(s_draw, (tx1 + 18, ty1 + 12), lbl.strip().upper()[:22], f_lbl, lbl_col, tracking=lbl_tr)
        v_lines = wrap_text(s_draw, val.strip(), f_val, tile_w - 36, tracking=val_tr)[:2]
        vy = ty1 + 40
        for vl in v_lines:
          _draw_tracked_text(s_draw, (tx1 + 18, vy), vl, f_val, (255, 252, 255, 255), tracking=val_tr)
          vy += 32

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
      w_items = w_grid[:10]
      w_rows_cnt = (len(w_items) + 1) // 2
      compact_w = len(w_items) > 8
      ultra_w = w_rows_cnt > 5
      f_whdr = load_font(20 if ultra_w else 21, bold=True, style=kicker_style)
      f_wlbl = load_font(18 if ultra_w else (20 if compact_w else 23), bold=True, style=body_style)
      f_wval = load_font(20 if ultra_w else (22 if compact_w else 25), bold=True, style=body_style)
      _draw_centered_pill(
          s_draw, (wx1, wy1, wx2, wy1 + 40),
          "LIVE TEMPERATURES  •  MIN (NIGHT) / MAX (DAY)", f_whdr,
          hdr_pill_bg, (255, 244, 178, 255), radius=16, tracking=0.0, align_left_pad=18,
      )
      row_h_w = 62 if w_rows_cnt <= 3 else (50 if w_rows_cnt <= 5 else 40)
      box_h_w = row_h_w - 5
      col_w_w = (wx2 - wx1 - 14) // 2
      bb_l = s_draw.textbbox((0, 0), "KOLKATA", font=f_wlbl)
      bb_v = s_draw.textbbox((0, 0), "13.9° / 21.6°", font=f_wval)
      for wi, w_item in enumerate(w_items):
        r_i, c_i = divmod(wi, 2)
        cx1 = wx1 + c_i * (col_w_w + 14)
        cy1 = wy1 + 46 + r_i * row_h_w
        s_draw.rounded_rectangle([cx1, cy1, cx1 + col_w_w, cy1 + box_h_w], radius=10, fill=tile_bg, outline=tile_border, width=1)
        city_txt = str(w_item.get("city", "")).upper()
        t_right = f"{w_item.get('min_c', '--')} / {w_item.get('max_c', '--')}"
        ty_l = cy1 + (box_h_w - (bb_l[3] - bb_l[1])) // 2 - bb_l[1]
        ty_v = cy1 + (box_h_w - (bb_v[3] - bb_v[1])) // 2 - bb_v[1]
        s_draw.text((cx1 + 14, ty_l), city_txt, font=f_wlbl, fill=(252, 250, 255, 255))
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
      for g_idx, (grp_ops, (by0, by1, bw_bar)) in enumerate(item_groups):
        lyr = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lyr)
        if g_idx == 0 and kicker_ops:
          for tx, ty, txt, fnt, col, tr_val in kicker_ops:
            _draw_tracked_text(ld, (tx + 2, ty + 3), txt, fnt, (4, 8, 16, 230), tracking=tr_val)
            _draw_tracked_text(ld, (tx, ty + 1), txt, fnt, (4, 8, 16, 145), tracking=tr_val)
            _draw_tracked_text(ld, (tx, ty), txt, fnt, col, tracking=tr_val)
        ld.rounded_rectangle([pad_x, by0, pad_x + bw_bar, max(by0 + 22, by1)], radius=3, fill=bullet_col)
        for tx, ty, txt, fnt, col, tr_val in grp_ops:
          _draw_tracked_text(ld, (tx + 2, ty + 3), txt, fnt, (4, 8, 16, 230), tracking=tr_val)
          _draw_tracked_text(ld, (tx, ty + 1), txt, fnt, (4, 8, 16, 145), tracking=tr_val)
          _draw_tracked_text(ld, (tx, ty), txt, fnt, col, tracking=tr_val)
        lp = f"{reveal_layers_prefix}_lyr_{g_idx:02d}.png"
        lyr.save(lp)
        out_layers.append(lp)

      if widget_kind == "DATA_BENTO" and len(v_stats) >= 3 and widget_y1 > 0:
        # Split 2-row Bento into Row 1 (red pill + top 2 tiles) and Row 2 (bottom 2 tiles) for per-3s interest
        w_top = max(0, widget_y1 - 4)
        split_y = min(vh, widget_y1 + 48 + 104 + 6)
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
    if style_u == "SLIDE_PUSH":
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
    flip_frames = 10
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
    build_transition_frames(opener_still_png, start_still, mid_dir, num_frames=mid_frames, style="ZOOM_DISSOLVE")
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
        f"scale=w='trunc({CANVAS_W}*(1+0.014*t/{hold_dur:.3f})/2)*2':"
        f"h='trunc({CANVAS_H}*(1+0.014*t/{hold_dur:.3f})/2)*2':eval=frame,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})/2:(ih-{CANVAS_H})/2"
    )
  elif m_mode == 1:
    post_fx = (
        f"scale=w='trunc({CANVAS_W}*(1.014-0.014*t/{hold_dur:.3f})/2)*2':"
        f"h='trunc({CANVAS_H}*(1.014-0.014*t/{hold_dur:.3f})/2)*2':eval=frame,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})/2:(ih-{CANVAS_H})/2"
    )
  elif m_mode == 2:
    post_fx = f"scale=1098:1952,crop={CANVAS_W}:{CANVAS_H}:x='(iw-{CANVAS_W})*min(1\\,t/{hold_dur:.3f})':y='(ih-{CANVAS_H})/2'"
  else:
    post_fx = f"scale=1098:1952,crop={CANVAS_W}:{CANVAS_H}:x='(iw-{CANVAS_W})*(1-min(1\\,t/{hold_dur:.3f}))':y='(ih-{CANVAS_H})/2'"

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
    t_style = transition_cycle[idx % len(transition_cycle)]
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