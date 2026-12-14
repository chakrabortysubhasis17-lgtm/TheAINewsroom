import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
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
LOGO_PATH = r"D:\Projects\AINewsroom\logo.png"
PACKAGE_JSON = "broadcast_package.json"
DOSSIER_JSON = os.path.join("build", "deep_research_dossier.json")
BG_ART_DIR = os.path.join("build", "cf_backgrounds")

TIMELINE_JSON = os.path.join("build", "timeline.json")
CARDS_DIR = os.path.join("build", "led_cards")
BEAT_RENDERS_DIR = os.path.join("build", "beat_3d_stills")
BEAT_CLIPS_DIR = os.path.join("build", "beat_3d_clips")
RAW_STUDIO_MP4 = os.path.join("build", "studio_3d_raw.mp4")

CANVAS_W = 1080
CANVAS_H = 1920
OUTPUT_FPS = 30

# Expanded full-height LED card (1032x1152) — utilizes the +24px freed by the slimmer ticker for a taller news image
CARD_W = 1032
CARD_H = 1152
VIEW_X1 = 28
VIEW_Y1 = 322
VIEW_X2 = 1004
VIEW_Y2 = 1038

# High-saturation broadcast TV color themes
THEMES = {
    "WEST_BENGAL": {
        "bg": (118, 12, 34),           # Bold TV Crimson
        "accent": (255, 214, 10),      # Electric Yellow
        "pill_bg": (15, 23, 42),
        "panel": (22, 14, 34),
        "highlight": (255, 230, 40),
    },
    "INDIA": {
        "bg": (16, 42, 112),           # Vivid Broadcast Cobalt
        "accent": (255, 196, 12),      # Bright Gold
        "pill_bg": (210, 22, 42),
        "panel": (12, 24, 58),
        "highlight": (255, 226, 55),
    },
    "WORLD": {
        "bg": (12, 74, 96),            # Deep TV Cyan-Teal
        "accent": (255, 214, 10),
        "pill_bg": (15, 23, 42),
        "panel": (10, 34, 52),
        "highlight": (125, 249, 255),
    },
    "ASTROLOGY": {
        "bg": (68, 20, 128),           # Royal Mystic Purple
        "accent": (255, 214, 10),
        "pill_bg": (24, 12, 54),
        "panel": (32, 12, 66),
        "highlight": (255, 228, 85),
    },
    "WEATHER": {
        "bg": (14, 88, 148),           # Crisp Sky Blue
        "accent": (255, 220, 40),
        "pill_bg": (12, 34, 68),
        "panel": (10, 42, 78),
        "highlight": (186, 242, 255),
    },
    "MARKETS": {
        "bg": (10, 92, 64),            # Trading Floor Emerald
        "accent": (255, 220, 40),
        "pill_bg": (10, 32, 26),
        "panel": (8, 42, 32),
        "highlight": (167, 255, 215),
    },
    "BULLION": {
        "bg": (128, 72, 8),            # Rich Bullion Amber
        "accent": (255, 236, 90),
        "pill_bg": (28, 18, 6),
        "panel": (44, 28, 8),
        "highlight": (255, 244, 130),
    },
    "CULINARY": {
        "bg": (148, 44, 14),           # Michelin Terracotta-Red
        "accent": (255, 220, 60),
        "pill_bg": (34, 14, 12),
        "panel": (48, 18, 16),
        "highlight": (255, 232, 150),
    },
    "SPORTS_OTT": {
        "bg": (22, 56, 142),           # Stadium Floodlight Blue
        "accent": (255, 214, 10),
        "pill_bg": (200, 24, 44),
        "panel": (14, 28, 68),
        "highlight": (255, 232, 75),
    },
    "WELLNESS": {
        "bg": (14, 94, 88),            # Calm Wellness Teal
        "accent": (255, 224, 90),
        "pill_bg": (12, 36, 38),
        "panel": (10, 44, 44),
        "highlight": (175, 255, 238),
    },
    "PINK_BULLETIN": {
        "bg": (158, 22, 86),           # Luxe Rose-Magenta
        "accent": (255, 218, 95),
        "pill_bg": (44, 12, 34),
        "panel": (38, 10, 28),
        "highlight": (255, 234, 150),
    },
    "BEAUTY_WEATHER": {
        "bg": (132, 34, 92),           # Dewy Berry-Plum
        "accent": (255, 224, 110),
        "pill_bg": (34, 16, 44),
        "panel": (32, 14, 40),
        "highlight": (255, 236, 165),
    },
    "BEAUTY_GLOBAL": {
        "bg": (156, 30, 82),           # Rose Apothecary
        "accent": (255, 220, 105),
        "pill_bg": (42, 12, 30),
        "panel": (38, 10, 26),
        "highlight": (255, 234, 150),
    },
    "FASHION": {
        "bg": (122, 16, 52),           # Couture Burgundy
        "accent": (255, 214, 80),
        "pill_bg": (28, 10, 22),
        "panel": (32, 10, 20),
        "highlight": (255, 232, 130),
    },
    "LADIES_GYM": {
        "bg": (152, 24, 68),           # Energetic Berry-Coral
        "accent": (255, 218, 80),
        "pill_bg": (40, 12, 32),
        "panel": (36, 10, 28),
        "highlight": (255, 236, 130),
    },
    "EATING_HABITS": {
        "bg": (22, 104, 72),           # Fresh Kitchen Emerald
        "accent": (255, 226, 90),
        "pill_bg": (14, 38, 30),
        "panel": (12, 42, 34),
        "highlight": (195, 255, 210),
    },
    "SELFIE": {
        "bg": (148, 56, 36),           # Golden-Hour Terracotta
        "accent": (255, 226, 95),
        "pill_bg": (38, 18, 18),
        "panel": (40, 18, 16),
        "highlight": (255, 240, 155),
    },
    "WOMEN_WINS": {
        "bg": (140, 24, 104),          # Triumph Royal Magenta
        "accent": (255, 224, 55),
        "pill_bg": (36, 12, 46),
        "panel": (34, 10, 42),
        "highlight": (255, 238, 110),
    },
    "OWLS_BOX": {
        "bg": (48, 28, 118),           # Midnight Owl Indigo
        "accent": (255, 198, 28),
        "pill_bg": (18, 14, 46),
        "panel": (16, 12, 42),
        "highlight": (255, 228, 95),
    },
    "OTT": {
        "bg": (136, 18, 42),           # Cinema Velvet Crimson
        "accent": (255, 214, 10),
        "pill_bg": (22, 12, 24),
        "panel": (26, 10, 22),
        "highlight": (255, 232, 85),
    },
    "ANIME": {
        "bg": (64, 24, 142),           # Tokyo Neon Violet
        "accent": (0, 235, 255),
        "pill_bg": (20, 12, 48),
        "panel": (18, 10, 46),
        "highlight": (150, 248, 255),
    },
    "TRAVEL": {
        "bg": (12, 88, 104),           # Himalayan Horizon Teal
        "accent": (255, 216, 40),
        "pill_bg": (10, 34, 44),
        "panel": (8, 36, 48),
        "highlight": (150, 248, 255),
    },
    "REMEDY": {
        "bg": (24, 94, 48),            # Ayurvedic Herbal Emerald
        "accent": (255, 222, 70),
        "pill_bg": (12, 36, 20),
        "panel": (10, 40, 22),
        "highlight": (180, 255, 195),
    },
    "COMEBACK": {
        "bg": (146, 58, 12),           # Phoenix Triumph Amber
        "accent": (255, 224, 50),
        "pill_bg": (34, 16, 8),
        "panel": (42, 18, 8),
        "highlight": (255, 238, 110),
    },
}


def load_font(size: int, bold: bool = True, style: str = "sans"):
  """Role-based typography (display, serif, editorial_italic, body, sans) using Windows native + optional assets/fonts."""
  fonts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
  if style == "display":
    candidates = [
        os.path.join(fonts_dir, "Montserrat-Black.ttf"),
        r"C:\Windows\Fonts\seguibl.ttf",
        r"C:\Windows\Fonts\ariblk.ttf",
        r"C:\Windows\Fonts\impact.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
  elif style == "serif":
    candidates = [
        os.path.join(fonts_dir, "PlayfairDisplay-Bold.ttf"),
        r"C:\Windows\Fonts\georgiab.ttf",
        r"C:\Windows\Fonts\timesbd.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    ]
  elif style == "editorial_italic":
    candidates = [
        os.path.join(fonts_dir, "PlayfairDisplay-BoldItalic.ttf"),
        r"C:\Windows\Fonts\georgiaz.ttf",
        r"C:\Windows\Fonts\georgiab.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
    ]
  elif style == "body" or bold:
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
  else:
    candidates = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
  for path in candidates:
    if os.path.isfile(path):
      return ImageFont.truetype(path, size)
  return ImageFont.load_default()


def load_circular_logo_badge(size: int = 80) -> Image.Image | None:
  """Auto-crops the golden circular AI emblem from logo.png with a crisp anti-aliased circular mask."""
  logo_file = LOGO_PATH if os.path.isfile(LOGO_PATH) else os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")
  if not os.path.isfile(logo_file):
    return None
  try:
    raw = Image.open(logo_file).convert("RGBA")
    rw, rh = raw.size
    px = raw.load()
    min_x, min_y, max_x, max_y = rw, rh, 0, 0
    step = max(1, rw // 256)
    for yy in range(0, int(rh * 0.78), step):
      for xx in range(0, rw, step):
        r, g, b, a = px[xx, yy]
        if a > 120 and r > 180 and g > 115 and b < 95:
          if xx < min_x: min_x = xx
          if xx > max_x: max_x = xx
          if yy < min_y: min_y = yy
          if yy > max_y: max_y = yy
    if max_x > min_x + 40 and max_y > min_y + 40:
      pad = max(6, int((max_x - min_x) * 0.04))
      cx, cy = (min_x + max_x) // 2, (min_y + max_y) // 2
      half = max(max_x - min_x, max_y - min_y) // 2 + pad
      crop_box = (max(0, cx - half), max(0, cy - half), min(rw, cx + half), min(rh, cy + half))
    else:
      crop_box = (int(rw * 0.22), int(rh * 0.16), int(rw * 0.78), int(rh * 0.72))
    badge = raw.crop(crop_box).resize((size, size), Image.Resampling.LANCZOS)
    mask_hi = Image.new("L", (size * 4, size * 4), 0)
    ImageDraw.Draw(mask_hi).ellipse([2, 2, size * 4 - 3, size * 4 - 3], fill=255)
    mask = mask_hi.resize((size, size), Image.Resampling.LANCZOS)
    badge.putalpha(ImageChops.multiply(badge.getchannel("A"), mask))
    return badge
  except Exception:
    return None


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
  words = text.split()
  lines = []
  curr = []
  for w in words:
    test = " ".join(curr + [w])
    if draw.textlength(test, font=font) <= max_width:
      curr.append(w)
    else:
      if curr:
        lines.append(" ".join(curr))
      curr = [w]
  if curr:
    lines.append(" ".join(curr))
  return lines


def draw_highlighted_headline(
    draw: ImageDraw.ImageDraw,
    headline: str,
    highlight_words: list[str],
    font,
    start_x: int,
    start_y: int,
    max_width: int,
    highlight_color: tuple,
    line_height: int = 84,
) -> int:
  """Draws headline with key trigger words highlighted in gold/cyan."""
  hl_set = {w.strip(".,!?:;\"'").lower() for w in highlight_words if w}
  lines = wrap_text(draw, headline, font, max_width)[:3]
  y = start_y

  for line in lines:
    x = start_x
    for word in line.split():
      clean_w = word.strip(".,!?:;\"'").lower()
      color = highlight_color if clean_w in hl_set else (255, 255, 255)
      draw.text((x, y), word, font=font, fill=color)
      x += int(draw.textlength(word + " ", font=font))
    y += line_height
  return y


def draw_thematic_icon(
    draw: ImageDraw.ImageDraw, topic_hint: str, cx: int, cy: int, radius: int, color: tuple, width: int = 6
):
  """Draws crisp vector broadcast icons representing the story or special segment topic."""
  t = topic_hint.upper()
  if "ASTROLOGY" in t or "RASHIFAL" in t:
    # 12-spoke Zodiac Constellation Wheel & Sun
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=color, width=width)
    draw.ellipse([cx - radius // 2, cy - radius // 2, cx + radius // 2, cy + radius // 2], outline=color, width=max(2, width - 2))
    for deg in range(0, 360, 30):
      rad = math.radians(deg)
      draw.line(
          [(cx + int(math.cos(rad) * (radius // 2)), cy + int(math.sin(rad) * (radius // 2))),
           (cx + int(math.cos(rad) * radius), cy + int(math.sin(rad) * radius))],
          fill=color, width=max(2, width - 2),
      )
  elif "WEATHER" in t:
    # Sun + Cloud + Breeze Waves
    draw.ellipse([cx - radius // 2, cy - radius, cx + radius // 2, cy], fill=color)
    draw.rounded_rectangle([cx - radius, cy - radius // 4, cx + radius, cy + radius // 2], radius=radius // 3, fill=color)
    draw.line([(cx - int(radius * 0.8), cy + int(radius * 0.8)), (cx + int(radius * 0.8), cy + int(radius * 0.8))], fill=color, width=width)
  elif "MARKETS" in t or "NSE" in t or "BULLION" in t or "GOLD" in t:
    # Rising Financial Chart & Bullion Bar
    pts = [
        (cx - radius, cy + radius // 2),
        (cx - radius // 3, cy + radius // 6),
        (cx + radius // 6, cy + radius // 3),
        (cx + radius, cy - int(radius * 0.7)),
    ]
    draw.line(pts, fill=color, width=width + 2)
    draw.polygon([(cx + radius, cy - int(radius * 0.7)), (cx + radius - 26, cy - int(radius * 0.7)), (cx + radius, cy - int(radius * 0.7) + 26)], fill=color)
  elif "CULINARY" in t or "CHEF" in t:
    # Michelin Chef Cloche Dome
    draw.pieslice([cx - radius, cy - int(radius * 0.7), cx + radius, cy + int(radius * 0.9)], start=180, end=360, fill=color)
    draw.ellipse([cx - 12, cy - int(radius * 0.88), cx + 12, cy - int(radius * 0.64)], fill=color)
    draw.rectangle([cx - int(radius * 1.1), cy + int(radius * 0.12), cx + int(radius * 1.1), cy + int(radius * 0.28)], fill=color)
  elif "HEALTH" in t or "WELLNESS" in t:
    # Medical Cross / Heartbeat Pulse
    arm = int(radius * 0.32)
    draw.rectangle([cx - arm, cy - radius, cx + arm, cy + radius], fill=color)
    draw.rectangle([cx - radius, cy - arm, cx + radius, cy + arm], fill=color)
  elif "CRIME" in t or "SCANDAL" in t:
    # Justice Gavel & Alert Badge
    draw.rectangle([cx - int(radius * 0.75), cy - int(radius * 0.55), cx + int(radius * 0.25), cy - int(radius * 0.1)], fill=color)
    draw.line([(cx - int(radius * 0.25), cy - int(radius * 0.1)), (cx + int(radius * 0.75), cy + int(radius * 0.75))], fill=color, width=width + 3)
    draw.rectangle([cx - int(radius * 0.8), cy + int(radius * 0.55), cx + int(radius * 0.1), cy + int(radius * 0.8)], fill=color)
  elif "SPORTS" in t:
    # Championship Trophy
    draw.pieslice([cx - int(radius * 0.7), cy - radius, cx + int(radius * 0.7), cy + int(radius * 0.35)], start=0, end=180, fill=color)
    draw.rectangle([cx - 12, cy + int(radius * 0.15), cx + 12, cy + int(radius * 0.65)], fill=color)
    draw.rectangle([cx - int(radius * 0.55), cy + int(radius * 0.65), cx + int(radius * 0.55), cy + int(radius * 0.88)], fill=color)
  elif "SELFIE" in t:
    # Camera Frame & Lens
    draw.rounded_rectangle([cx - radius, cy - int(radius * 0.65), cx + radius, cy + int(radius * 0.75)], radius=6, outline=color, width=width)
    draw.ellipse([cx - int(radius * 0.42), cy - int(radius * 0.35), cx + int(radius * 0.42), cy + int(radius * 0.48)], outline=color, width=width)
  elif "BEAUTY" in t or "REMEDY" in t:
    # Sparkle / Botanical Star
    draw.polygon([(cx, cy - radius), (cx + radius // 3, cy - radius // 3), (cx + radius, cy), (cx + radius // 3, cy + radius // 3), (cx, cy + radius), (cx - radius // 3, cy + radius // 3), (cx - radius, cy), (cx - radius // 3, cy - radius // 3)], fill=color)
  elif "GYM" in t or "FITNESS" in t:
    # Dumbbell Emblem
    draw.line([(cx - int(radius * 0.72), cy), (cx + int(radius * 0.72), cy)], fill=color, width=width + 1)
    draw.rounded_rectangle([cx - radius, cy - int(radius * 0.55), cx - int(radius * 0.52), cy + int(radius * 0.55)], radius=4, fill=color)
    draw.rounded_rectangle([cx + int(radius * 0.52), cy - int(radius * 0.55), cx + radius, cy + int(radius * 0.55)], radius=4, fill=color)
  elif "EATING" in t or "NUTRITION" in t:
    # Healthy Bowl & Leaf Emblem
    draw.pieslice([cx - radius, cy - int(radius * 0.35), cx + radius, cy + int(radius * 0.85)], start=0, end=180, fill=color)
    draw.ellipse([cx - int(radius * 0.25), cy - int(radius * 0.85), cx + int(radius * 0.45), cy - int(radius * 0.25)], fill=color)
  elif "FASHION" in t:
    # Diamond Couture Emblem
    draw.polygon([(cx, cy - radius), (cx + int(radius * 0.85), cy), (cx, cy + radius), (cx - int(radius * 0.85), cy)], outline=color, width=width)
  elif "OTT" in t or "ANIME" in t or "FILM" in t:
    # Cinema Play Badge
    draw.rounded_rectangle([cx - radius, cy - int(radius * 0.7), cx + radius, cy + int(radius * 0.7)], radius=6, outline=color, width=width)
    draw.polygon([(cx - radius // 3, cy - radius // 2), (cx + radius // 2, cy), (cx - radius // 3, cy + radius // 2)], fill=color)
  elif "TRAVEL" in t:
    # Mountain Peak & Sun
    draw.polygon([(cx - radius, cy + radius // 2), (cx - radius // 4, cy - radius // 2), (cx + radius // 3, cy + radius // 2)], fill=color)
    draw.polygon([(cx - radius // 6, cy + radius // 2), (cx + radius // 2, cy - int(radius * 0.75)), (cx + radius, cy + radius // 2)], fill=color)
  elif "COMEBACK" in t or "WOMEN" in t:
    # Rising Crown / Triumph Star
    draw.polygon([(cx - radius, cy + radius // 2), (cx - radius, cy - radius // 2), (cx - radius // 3, cy), (cx, cy - radius), (cx + radius // 3, cy), (cx + radius, cy - radius // 2), (cx + radius, cy + radius // 2)], fill=color)
  elif "AVIATION" in t or "FLIGHT" in t or "AIRLINE" in t:
    # Crisp Airplane Silhouette
    draw.line([(cx - radius, cy), (cx + radius, cy)], fill=color, width=width + 2)
    draw.polygon([(cx + int(radius * 0.25), cy), (cx - int(radius * 0.25), cy - int(radius * 0.85)), (cx - int(radius * 0.05), cy)], fill=color)
    draw.polygon([(cx + int(radius * 0.25), cy), (cx - int(radius * 0.25), cy + int(radius * 0.85)), (cx - int(radius * 0.05), cy)], fill=color)
    draw.polygon([(cx - int(radius * 0.65), cy), (cx - radius, cy - int(radius * 0.45)), (cx - int(radius * 0.82), cy)], fill=color)
  elif "DISASTER" in t or "EARTHQUAKE" in t or "BLAST" in t or "MINE" in t or "FIRE" in t:
    # Emergency Warning Triangle + Exclamation
    draw.polygon([(cx, cy - radius), (cx + radius, cy + int(radius * 0.82)), (cx - radius, cy + int(radius * 0.82))], outline=color, width=width)
    draw.line([(cx, cy - int(radius * 0.35)), (cx, cy + int(radius * 0.25))], fill=color, width=width)
    draw.ellipse([cx - 3, cy + int(radius * 0.44), cx + 3, cy + int(radius * 0.56)], fill=color)
  elif "ECONOMY" in t or "TRADE" in t:
    # Rising Financial Bar Chart
    for bx, bh in ((-int(radius * 0.6), int(radius * 0.5)), (0, int(radius * 0.9)), (int(radius * 0.6), int(radius * 1.3))):
      draw.rectangle([cx + bx - 6, cy + int(radius * 0.75) - bh, cx + bx + 6, cy + int(radius * 0.75)], fill=color)
  elif "WORLD" in t or "WAR" in t or "GEOPOLITICS" in t or "DEFENSE" in t:
    # Global Meridian Sphere
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=color, width=width)
    draw.ellipse([cx - radius // 2, cy - radius, cx + radius // 2, cy + radius], outline=color, width=max(2, width - 2))
    draw.line([(cx - radius, cy), (cx + radius, cy)], fill=color, width=max(2, width - 2))
  else:
    # Politics / Civic Dome & Pillars
    draw.pieslice([cx - int(radius * 0.85), cy - radius, cx + int(radius * 0.85), cy + int(radius * 0.2)], start=180, end=360, fill=color)
    for px in (-int(radius * 0.55), 0, int(radius * 0.55)):
      draw.rectangle([cx + px - 10, cy - int(radius * 0.35), cx + px + 10, cy + int(radius * 0.65)], fill=color)
    draw.rectangle([cx - int(radius * 0.95), cy + int(radius * 0.65), cx + int(radius * 0.95), cy + int(radius * 0.85)], fill=color)


CF_MODEL_CANDIDATES = [
    ("@cf/black-forest-labs/flux-1-schnell", "steps"),
    ("@cf/bytedance/stable-diffusion-xl-lightning", "num_steps"),
]


def load_cloudflare_accounts() -> list[tuple[str, str]]:
  """Loads all Cloudflare (account_id, api_token) pairs from cloudflare_accounts + root/env fallbacks."""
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


class CartoonScenePrompt(BaseModel):
  story_rank: int
  subject_age_sex_ethnicity: str = Field(
      description=(
          "EXACT character/subject demographics whenever people appear (e.g. '58-year-old Sri Lankan man with short grey-streaked hair', "
          "'Two 28-year-old Bengali Indian women standing side-by-side', '26-year-old Maharashtrian Indian woman classical Lavani dancer', "
          "or 'No people — pure landscape/object/chart'). NEVER guess wrong gender or age!"
      )
  )
  subject_attire_and_features: str = Field(
      description=(
          "Exact clothing, facial expression, hairstyle, and iconic physical features of the person or landmark "
          "(e.g. 'vibrant nine-yard crimson nauvari silk saree, golden temple jewelry, ghungroo anklets, expressive smile' or "
          "'crisp dark charcoal formal blazer over white collared shirt, calm dignified expression, standing before New Delhi Kartavya Path arches')."
      )
  )
  visual_scene: str = Field(
      description=(
          "HYPER-DETAILED, subject-first 65-95 word visual scene for Flux Schnell combining foreground action, authentic "
          "Indian/Kolkata or world landmark setting, tactile props, medium-wide framing with generous top headroom so heads "
          "sit cleanly in the center-middle safe zone, true time-of-day lighting, and color palette. Positive visual descriptions only."
      )
  )


class CartoonSceneSlate(BaseModel):
  edition_art_style: str = Field(
      description=(
          "One distinct dark-mode illustration style chosen uniquely for this edition to keep every Reel visually fresh "
          "(e.g. 'bold graphic-novel ink and rich teal-amber gouache', 'cinematic painted neo-noir editorial illustration', "
          "'high-contrast stylized cel-shaded broadcast concept art', or 'textured dramatic digital brushwork with warm rim lighting')."
      )
  )
  studio_accent_hex: str = Field(
      description="Vibrant 6-digit hex color for this edition's 3D studio rim lighting (e.g. '#F59E0B', '#06B6D4', '#EF4444', '#A855F7', '#10B981')."
  )
  scenes: List[CartoonScenePrompt]


EDITION_STYLE_ROTATION = [
    "bold graphic-novel ink linework with rich moody teal and burnt-amber gouache",
    "cinematic neo-noir editorial digital painting with dramatic chiaroscuro rim lighting",
    "high-contrast stylized cel-shaded concept art with deep midnight cobalt and gold highlights",
    "textured painterly broadcast editorial illustration with atmospheric crimson and slate shadows",
    "modern screenprint-inspired dark editorial art with vivid emerald and warm tungsten glow",
    "expressive storybook-noir digital brushwork with deep indigo and copper rim light",
    "dramatic comic-noir editorial illustration with crisp shadows and warm streetlamp glow",
    "sleek stylized semi-realistic digital artwork with atmospheric violet-navy twilight tones",
]


def _pick_unique_edition_style(edition_id: str) -> str:
  eid_up = (edition_id or "").upper()
  if "PINK" in eid_up:
    return "luxe modern fashion-magazine editorial illustration with warm rose-gold, champagne highlights, soft window-light glow, and rich plum-burgundy shadows"
  if "OWLS" in eid_up:
    return "cozy late-night neo-noir graphic illustration with warm lantern amber, midnight indigo shadows, and vibrant cyan highlights"
  seed_int = int(hashlib.md5((edition_id or "daily").encode("utf-8")).hexdigest()[:8], 16)
  return EDITION_STYLE_ROTATION[seed_int % len(EDITION_STYLE_ROTATION)]


BRIGHT_NATURAL_REGIONS = {
    "WEATHER", "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM", "EATING_HABITS", "SELFIE",
    "MARKETS", "BULLION", "TRAVEL", "CULINARY", "REMEDY", "PINK_BULLETIN",
}


def generate_cartoon_prompts_with_gemini(story_items: list[dict], edition_id: str = "") -> tuple[dict[int, str], str]:
  """Calls Gemini to craft crisp, subject-first, <140-token Flux Schnell prompts matched to exact story facts & lighting."""
  from step2_gemini_editor import MODEL_CANDIDATES, SAFETY_SETTINGS, clean_and_parse_json, load_gemini_keys

  keys = load_gemini_keys()
  expected_ranks = {int(s["story_rank"]) for s in story_items}
  region_by_rank = {int(s["story_rank"]): str(s.get("region", "INDIA")).upper() for s in story_items}
  locks_by_rank = {int(s["story_rank"]): list(s.get("visual_locks") or []) for s in story_items}
  suggested_style = _pick_unique_edition_style(edition_id)

  prompt = f"""
You are the Executive Visual Director for **The AI Newsroom** ({edition_id}).
1. Pick one cohesive editorial illustration style (`edition_art_style`, e.g. "{suggested_style}") and vibrant `studio_accent_hex`.
2. For EACH segment below, fill **`subject_age_sex_ethnicity`**, **`subject_attire_and_features`**, and a **VERY DETAILED, SUBJECT-FIRST, 60 to 85 word `visual_scene`** (total prompt cleanly under 225 tokens) so the single clear image matches the real person, jersey, sport, and place accurately!

### MANDATORY ACCURACY & CLOUDFLARE FLUX SCHNELL RULES:
1. **OBEY `visual_locks` & `gender_lock` 100% (ZERO EXCEPTIONS):**
   - If `gender_lock` is `"MALE_ONLY"` (Rohit Sharma, Virat Kohli, men's cricket/hockey/football, male coal miners, male world leaders), depict **men exclusively**—NEVER draw women!
   - If `gender_lock` is `"FEMALE_ONLY"` (women's cricket, Mamata Banerjee, female achievers, *Pink Bulletin*), depict **women exclusively**.
   - **PUBLIC FIGURE ATTIRE LOCKS:**
     - **PM Narendra Modi:** 76-year-old Indian man, neatly trimmed white beard, rimless glasses, wearing a **traditional crisp white/pastel Indian kurta with a sleeveless textured Modi jacket (bandhgala vest)**—NEVER a Western collared dress shirt, suit, or necktie!
     - **Mamata Banerjee:** 71-year-old Bengali Indian woman, hair tied in a neat bun, wearing a **plain white cotton Tant saree with a narrow blue border**—NEVER a man!
     - **Suvendu Adhikari:** 55-year-old Bengali Indian man with glasses and tilak wearing a crisp white kurta and yellow/saffron scarf.
   - **SPORTS JERSEY & EQUIPMENT LOCKS (CRITICAL!):**
     - **Indian National Teams (Cricket / Hockey / Football):** **BRIGHT ELECTRIC ROYAL BLUE jersey with saffron-orange shoulder accents**—NEVER green, dark teal, or Pakistan-green colors!
     - **Sri Lanka:** Deep royal navy & golden-yellow jersey | **Australia:** Bright canary yellow | **Pakistan:** Emerald dark green | **South Africa:** Forest green & yellow | **Mohun Bagan:** Maroon & dark green stripes | **East Bengal:** Red & gold halves.
     - **CRICKET PROPS ONLY:** Wooden willow cricket bat, leather cricket ball, wooden stumps, batting pads & helmet on a green stadium pitch—**NEVER put a football/soccer ball in a cricket scene!**
2. **FACTUAL GROUND-SCENE RULE (ZERO FAKE ANCHOR DESKS & ZERO WRONG FLAGS!):**
   - **NEVER draw a smiling TV news anchor sitting in a broadcast studio**—always illustrate the REAL ground event (e.g. for flight cancellations/IndiGo outages: frustrated passengers stranded with luggage inside a crowded Indian airport terminal, NOT an anchor desk!).
   - **ZERO WRONG NATIONAL FLAGS OR UNIFORMS:** Indian coal-mine/disaster rescue workers MUST wear **plain orange-and-navy Indian rescue coveralls with clean unmarked sleeves and yellow hard hats**—NEVER US/American/European flag patches!
   - **BILATERAL / FOREIGN SUMMITS:** Always show **both countries' national flags standing side-by-side** behind the leaders, and lock exact national identity/attire (e.g. Israeli PM **Gadi Eisenkot** = 66-year-old clean-shaven Israeli man with short grey-white hair in a dark Western business suit and tie—NEVER an Arab headscarf!).
3. **PURE OUTDOOR LANDMARKS FOR `WEATHER` & `TRAVEL`:** For `WEATHER`, always illustrate iconic outdoor Kolkata Howrah Bridge, yellow taxis, misty riverfront, or Himalayan peaks (ZERO random indoor portraits!).
4. **Safe-Zone Composition (No Cropped Heads!):** Always frame people in a **medium-wide shot centered in the middle of the frame with generous open headroom above** so headlines never slice off faces or hair.
4. **Authentic Local/Global Setting & Lighting:** Ground every frame in real architecture from `visual_facts` & `story_context`. Use bright natural daylight/studio glow for `WEATHER`, `TRAVEL`, `BEAUTY_*`, `FASHION`, `SELFIE`, `MARKETS`, `CULINARY`; crisp high-contrast cinematic lighting for breaking news, crime, disaster, `ASTROLOGY`, `OWLS_BOX`.
5. **Positive Visual Language Only:** Describe clean smooth surfaces and physical objects directly. For `MARKETS`, render a glowing emerald-green and ruby-red 3D candlestick financial chart over a crisp dark grid (zero crowds).

Return one entry for EVERY `story_rank` in `{sorted(expected_ranks)}`.

SEGMENTS TO ILLUSTRATE:
{json.dumps(story_items, ensure_ascii=False)}
"""

  active_keys = list(keys)
  round_num = 0

  while True:
    if not active_keys:
      raise RuntimeError("All Gemini API keys are permanently suspended or invalid.")

    round_num += 1
    if round_num > 1:
      print(f"\n[Step 4 - Gemini Art Director] Starting Retry Round #{round_num} immediately...", flush=True)

    dead_keys: list[str] = []
    for idx, api_key in enumerate(active_keys, start=1):
      masked = f"{api_key[:10]}...{api_key[-4:]}" if len(api_key) > 14 else "***"
      client = genai.Client(api_key=api_key)
      key_permanently_dead = False

      for model_name in MODEL_CANDIDATES:
        print(
            f"[Step 4 - Gemini Art Director] Round {round_num} | Key {idx}/{len(active_keys)} ({masked}) | Model: {model_name}...",
            flush=True,
        )
        try:
          response = client.models.generate_content(
              model=model_name,
              contents=prompt,
              config=types.GenerateContentConfig(
                  response_mime_type="application/json",
                  response_schema=CartoonSceneSlate,
                  temperature=0.60,
                  safety_settings=SAFETY_SETTINGS,
              ),
          )
          raw_text = response.text if response else ""
          if not raw_text and response and response.candidates:
            for part in response.candidates[0].content.parts:
              if getattr(part, "text", None):
                raw_text = part.text
                break
          parsed = clean_and_parse_json(raw_text)
          scenes = parsed.get("scenes", []) if isinstance(parsed, dict) else []
          art_style = str(parsed.get("edition_art_style", "crisp stylized broadcast editorial illustration")).strip()
          accent_hex = str(parsed.get("studio_accent_hex", "#06B6D4")).strip()
          scene_map: dict[int, str] = {}
          for item in scenes:
            if not isinstance(item, dict) or not item.get("visual_scene"):
              continue
            rk_i = int(item["story_rank"])
            demo = str(item.get("subject_age_sex_ethnicity") or "").strip()
            attire = str(item.get("subject_attire_and_features") or "").strip()
            vis = str(item["visual_scene"]).strip()
            parts_p = []
            if demo and not demo.lower().startswith("no people"):
              parts_p.append(demo)
            if attire:
              parts_p.append(attire)
            parts_p.append(vis)
            scene_map[rk_i] = ", ".join(parts_p)
          if expected_ranks.issubset(scene_map.keys()):
            print(f"     [Art Style Locked] {art_style} | Studio Accent: {accent_hex}", flush=True)
            final_prompts = {}
            for r, vis in scene_map.items():
              reg_r = region_by_rank.get(r, "INDIA")
              lock_prefix = ", ".join(locks_by_rank.get(r) or [])
              core_vis = f"{lock_prefix}, {vis}" if lock_prefix else vis
              if reg_r in BRIGHT_NATURAL_REGIONS:
                light_tail = "medium-wide framing with generous top headroom, bright luminous natural lighting, vivid true-to-life colors, clean unmarked surfaces"
              else:
                light_tail = "medium-wide framing with generous top headroom, crisp high-contrast cinematic broadcast editorial lighting, clean unmarked surfaces"
              final_prompts[r] = f"{core_vis}, {art_style}, {light_tail}"
            return final_prompts, accent_hex
          print(
              f"[Step 4 - Gemini Art Director] Key {idx} ({model_name}) returned incomplete scenes; rotating immediately...",
              flush=True,
          )
        except Exception as exc:
          err_msg = str(exc)
          print(
              f"[Step 4 - Gemini Art Director] Key {idx} ({model_name}) failed ({err_msg[:120]}); rotating immediately...",
              flush=True,
          )
          if "CONSUMER_SUSPENDED" in err_msg or "API_KEY_INVALID" in err_msg:
            print(f"[Step 4 - Gemini Art Director] Permanently removing invalid/suspended key {masked}.", flush=True)
            dead_keys.append(api_key)
            key_permanently_dead = True
            break

      if key_permanently_dead:
        continue

    for dk in dead_keys:
      if dk in active_keys:
        active_keys.remove(dk)


def _soften_cf_prompt(prompt: str) -> str:
  """Removes trigger words that occasionally trip Cloudflare Workers AI 400 safety filters."""
  banned = (
      r"\b(blood|bloody|gun|guns|rifle|weapon|weapons|murder|kill|killing|killed|dead|corpse|"
      r"terror|terrorist|bomb|explosion|violence|violent|assault|mob|attack|syringes?|needle|"
      r"handcuffs?|arrested|police|bribe|bribery|scam|fraud)\b"
  )
  cleaned = re.sub(banned, "dramatic news", prompt, flags=re.I)
  return re.sub(r"\s+", " ", cleaned).strip()


def fetch_cloudflare_bg(
    beat: dict, cf_prompt: str, out_jpg: str, cf_state: dict, art_id: int = 0, flux_steps: int = 6
) -> str:
  """Rotates across all Cloudflare accounts & models continuously until an image is saved (Gemini-style)."""
  if os.path.isfile(out_jpg) and os.path.getsize(out_jpg) > 8000:
    return out_jpg
  accounts: list[tuple[str, str]] = cf_state.get("accounts") or []
  if not accounts or not cf_prompt:
    return ""

  round_num = 0
  active_prompt = cf_prompt[:950]

  while True:
    accounts = cf_state.get("accounts") or []
    if not accounts:
      raise RuntimeError("All Cloudflare accounts are permanently unauthorized (HTTP 401/403).")

    round_num += 1
    if round_num == 2:
      active_prompt = _soften_cf_prompt(cf_prompt)[:950]
      print(f"     [Cloudflare AI] Round 2: Softening prompt for art_id={art_id} in case of safety filter...", flush=True)
    elif round_num >= 3:
      reg = str(beat.get("region", "INDIA")).replace("_", " ").lower()
      cat = str(beat.get("category", "NEWS")).lower()
      active_prompt = (
          f"Full-bleed dark-mode stylized editorial illustration representing {reg} {cat} broadcast news, "
          f"dramatic midnight blue and warm amber rim lighting, atmospheric silhouettes, clean digital art, zero text"
      )
      print(f"     [Cloudflare AI] Round {round_num}: Retrying art_id={art_id} with safe editorial fallback...", flush=True)

    dead_accounts: list[tuple[str, str]] = []
    start_cursor = cf_state.get("cursor", 0) % len(accounts)

    # Try flux-1-schnell across ALL active accounts first, then fallback model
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

        print(
            f"     [Cloudflare AI] art_id={art_id} | Round {round_num} | Acct {acc_idx + 1}/{len(accounts)} ({masked_acc}) | {short_model}...",
            flush=True,
        )
        try:
          resp = requests.post(url, headers=headers, json=payload, timeout=50)
          if resp.status_code == 200:
            raw_bytes = None
            try:
              data = resp.json()
              if isinstance(data, dict) and "result" in data and isinstance(data["result"], dict) and "image" in data["result"]:
                raw_bytes = base64.b64decode(data["result"]["image"])
            except Exception:
              pass
            if not raw_bytes and len(resp.content) > 5000:
              raw_bytes = resp.content
            if raw_bytes:
              os.makedirs(os.path.dirname(out_jpg), exist_ok=True)
              img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
              img = img.resize((CARD_W, CARD_H), Image.Resampling.LANCZOS)
              img.save(out_jpg, "JPEG", quality=94)
              cf_state["cursor"] = acc_idx  # Keep using the working account for the next story
              print(f"     [Cloudflare AI] OK -> saved {os.path.basename(out_jpg)} via Acct {acc_idx + 1} ({short_model})", flush=True)
              return out_jpg
            print(f"     [Cloudflare AI] HTTP 200 but empty image payload on Acct {acc_idx + 1}; rotating...", flush=True)
          else:
            err_snip = resp.text[:160].replace("\n", " ")
            print(f"     [Cloudflare AI] HTTP {resp.status_code} on Acct {acc_idx + 1} ({short_model}): {err_snip}", flush=True)
            if resp.status_code in (401, 403):
              print(f"     [Cloudflare AI] Permanently removing unauthorized account {masked_acc}.", flush=True)
              dead_accounts.append((cf_acc, cf_tok))
        except Exception as exc:
          print(f"     [Cloudflare AI] Request error on Acct {acc_idx + 1} ({short_model}): {str(exc)[:120]}; rotating...", flush=True)

    for da in dead_accounts:
      if da in cf_state["accounts"]:
        cf_state["accounts"].remove(da)

    # Brief pause between full rounds so Cloudflare rate limits can recover cleanly
    time.sleep(2.5)


SPECIAL_REGIONS_CARD = {
    "ASTROLOGY", "WEATHER", "MARKETS", "BULLION", "CULINARY", "SPORTS_OTT", "WELLNESS",
    "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM", "EATING_HABITS", "SELFIE",
    "OTT", "ANIME", "WOMEN_WINS", "TRAVEL", "COMEBACK", "REMEDY", "PINK_BULLETIN", "OWLS_BOX",
}


def is_bbc_news_opener_beat(beat: dict) -> bool:
  """Slide 1 of every Top-5 (Evening) or Top-8 (Morning) News story renders as a clear BBC News Opener Card."""
  bid = str(beat.get("beat_id", ""))
  rk = int(beat.get("story_rank", 0))
  reg = str(beat.get("region", "")).upper()
  return (1 <= rk <= 8) and bid.endswith("_1") and (reg not in SPECIAL_REGIONS_CARD)


def is_show_segment_opener_beat(beat: dict, edition_slot: str) -> bool:
  """Beat 1 of every segment (1-6) on Pink Bulletin & Owl's Box gets a 3.0s BBC Segment Opener before flipping to details."""
  slot_u = (edition_slot or "").upper()
  bid = str(beat.get("beat_id", ""))
  rk = int(beat.get("story_rank", 0))
  max_seg = 8 if slot_u == "PINK_BULLETIN" else 6
  return (slot_u in ("PINK_BULLETIN", "OWLS_BOX")) and (1 <= rk <= max_seg) and bid.endswith("_1")


def build_intro_collage_image(bg_paths: list[str], out_jpg: str, edition_slot: str = "MORNING") -> str:
  """Builds a modern layered editorial moodboard collage (overlapping framed photos, grid backdrop, pin dots & swatch bar)."""
  valid = [p for p in bg_paths if p and os.path.isfile(p)]
  if not valid:
    return ""
  cw, ch = 948, 788
  slot_u = (edition_slot or "MORNING").upper()
  if slot_u == "PINK_BULLETIN":
    bg_col, grid_col = (34, 14, 28), (62, 28, 52)
    swatches = [(190, 24, 93), (244, 114, 182), (245, 196, 85), (78, 22, 58)]
    pin_cols = [(244, 114, 182), (255, 214, 70), (245, 240, 232)]
  elif slot_u == "OWLS_BOX":
    bg_col, grid_col = (18, 14, 42), (40, 32, 82)
    swatches = [(109, 40, 217), (168, 85, 247), (251, 191, 36), (34, 211, 238)]
    pin_cols = [(251, 191, 36), (34, 211, 238), (192, 132, 252)]
  else:
    bg_col, grid_col = (14, 22, 38), (30, 46, 74)
    swatches = [(205, 24, 42), (245, 196, 40), (30, 96, 178), (16, 138, 128)]
    pin_cols = [(220, 30, 48), (245, 196, 40), (56, 189, 248)]

  canvas = Image.new("RGBA", (cw, ch), (*bg_col, 255))
  g_draw = ImageDraw.Draw(canvas)
  for gx in range(0, cw, 44):
    g_draw.line([(gx, 0), (gx, ch)], fill=(*grid_col, 135), width=1)
  for gy in range(0, ch, 44):
    g_draw.line([(0, gy), (cw, gy)], fill=(*grid_col, 135), width=1)

  # Editorial overlapping card layout: (x, y, width, height, tilt_deg, pin_color_idx)
  # Z-ordered back-to-front so hero stories sit crisply on top with zero dead gaps
  if len(valid) >= 6:
    layout = [
        (36, 36, 268, 286, -3.2, 0),
        (560, 24, 280, 294, 2.8, 1),
        (60, 344, 250, 262, 2.4, 2),
        (604, 340, 246, 258, -2.5, 0),
        (292, 28, 288, 306, -1.4, 1),
        (280, 314, 316, 302, 1.8, 2),
    ]
  else:
    layout = [
        (46, 42, 355, 345, -3.0, 0),
        (492, 34, 345, 330, 2.6, 1),
        (98, 342, 330, 300, 2.2, 2),
        (456, 318, 360, 326, -2.0, 0),
    ]

  border_px = 9
  for idx, (lx, ly, tw, th, angle, p_idx) in enumerate(layout):
    if idx >= len(valid):
      break
    try:
      im = Image.open(valid[idx]).convert("RGB")
      iw, ih = im.size
      scale = max(tw / iw, th / ih)
      nw, nh = int(iw * scale), int(ih * scale)
      im = im.resize((nw, nh), Image.Resampling.LANCZOS)
      # Upper-center crop keeps faces crisp inside every overlapping frame
      left = max(0, (nw - tw) // 2)
      top = max(0, int((nh - th) * 0.22))
      im = im.crop((left, top, left + tw, top + th))

      fw, fh = tw + border_px * 2, th + border_px * 2
      card = Image.new("RGBA", (fw, fh), (246, 243, 236, 255))
      card.paste(im.convert("RGBA"), (border_px, border_px))
      ImageDraw.Draw(card).rectangle([0, 0, fw - 1, fh - 1], outline=(210, 204, 194, 255), width=2)

      # Soft editorial drop shadow
      pad = 28
      sh_layer = Image.new("RGBA", (fw + pad * 2, fh + pad * 2), (0, 0, 0, 0))
      ImageDraw.Draw(sh_layer).rectangle([pad + 6, pad + 10, pad + fw + 6, pad + fh + 10], fill=(3, 6, 14, 165))
      sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(11))
      sh_rot = sh_layer.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

      card_layer = Image.new("RGBA", (fw + pad * 2, fh + pad * 2), (0, 0, 0, 0))
      card_layer.paste(card, (pad, pad), card)
      card_rot = card_layer.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

      px = lx - (card_rot.width - fw) // 2
      py = ly - (card_rot.height - fh) // 2
      canvas.alpha_composite(sh_rot, (px, py))
      canvas.alpha_composite(card_rot, (px, py))

      # Minimalist editorial pin dot centered at top edge of each card
      pin_x = lx + fw // 2
      pin_y = ly + 4
      pcol = pin_cols[p_idx % len(pin_cols)]
      p_draw = ImageDraw.Draw(canvas)
      p_draw.ellipse([pin_x - 10, pin_y - 8, pin_x + 10, pin_y + 12], fill=(4, 6, 12, 160))
      p_draw.ellipse([pin_x - 9, pin_y - 9, pin_x + 9, pin_y + 9], fill=(*pcol, 255), outline=(255, 255, 255, 230), width=2)
    except Exception:
      continue

  # Sleek right-side editorial color-palette strip (inspired by modern moodboards)
  sx1, sy1, sx2, sy2 = cw - 66, 128, cw - 18, 468
  s_draw = ImageDraw.Draw(canvas)
  s_draw.rounded_rectangle([sx1 + 4, sy1 + 6, sx2 + 4, sy2 + 6], radius=6, fill=(4, 6, 14, 150))
  s_draw.rounded_rectangle([sx1, sy1, sx2, sy2], radius=6, fill=(246, 243, 236, 255))
  sw_h = (sy2 - sy1 - 28) // len(swatches)
  for si, sc in enumerate(swatches):
    by1 = sy1 + 8 + si * (sw_h + 4)
    s_draw.rectangle([sx1 + 6, by1, sx2 - 6, by1 + sw_h], fill=(*sc, 255))

  os.makedirs(os.path.dirname(out_jpg), exist_ok=True)
  canvas.convert("RGB").save(out_jpg, "JPEG", quality=94)
  return out_jpg


def _resolve_headline_word_colors(
    lines: list[str], hl_tokens: set[str], region_key: str
) -> list[list[tuple[str, tuple[int, int, int], bool]]]:
  """
  Returns per-line [(word, rgb_color, is_primary_hl)].
  Whenever a headline expresses opposition (VS, AGAINST, SLAMS, BEATS, CLASHES, SUES, etc.), uses 3 colors:
    - Opponent A: Vivid Gold (255, 228, 45)
    - Neutral / Connector / Action: Crisp White (255, 255, 255)
    - Opponent B: Electric Cyan (92, 240, 255) — or Coral Pink (255, 118, 168) on cyan/teal WORLD cards
  """
  flat_words: list[tuple[int, str, str]] = []
  for li, ln in enumerate(lines):
    for w in ln.split():
      flat_words.append((li, w, w.strip(".,!?:;\"'").upper()))

  gold_col = (255, 228, 45)
  white_col = (255, 255, 255)
  opp_b_col = (255, 120, 172) if region_key in ("WORLD", "TRAVEL", "WEATHER") else (92, 240, 255)

  vs_exact = {"VS", "VERSUS"}
  opp_verbs = {"AGAINST", "SLAMS", "BEATS", "DEFEATS", "SUES", "ACCUSES", "CONFRONTS", "CHALLENGES", "BATTLES", "FIGHTS", "CLASH", "CLASHES"}
  neutral_stops = {"THE", "A", "AN", "IN", "ON", "AT", "TO", "FOR", "OF", "WITH", "OVER", "BY", "AFTER", "AS"}

  conn_idx = -1
  conn_type = ""
  for idx, (_, _, cw) in enumerate(flat_words):
    if 0 < idx < len(flat_words) - 1:
      if cw in vs_exact:
        conn_idx, conn_type = idx, "VS"
        break
      if cw in opp_verbs and conn_idx == -1:
        conn_idx, conn_type = idx, "OPP"

  per_line: list[list[tuple[str, tuple[int, int, int], bool]]] = [[] for _ in lines]

  if conn_idx != -1:
    # Determine Opponent A indices (before connector) and Opponent B indices (after connector)
    opp_a_indices: set[int] = set()
    opp_b_indices: set[int] = set()
    if conn_type == "VS":
      # Up to 2 content words immediately before VS
      cnt = 0
      for i in range(conn_idx - 1, -1, -1):
        if flat_words[i][2] not in neutral_stops:
          opp_a_indices.add(i)
          cnt += 1
          if cnt >= 2:
            break
    else:
      # Leading subject words at start of headline (e.g. 'HIGH COURT', 'SUPREME COURT', 'INDIA')
      cnt = 0
      for i in range(0, conn_idx):
        if flat_words[i][2] in neutral_stops:
          if cnt > 0:
            break
          continue
        opp_a_indices.add(i)
        cnt += 1
        if cnt >= 2:
          break

    # Up to 2 content words immediately after connector (Opponent B)
    cnt_b = 0
    for i in range(conn_idx + 1, len(flat_words)):
      if flat_words[i][2] in neutral_stops:
        if cnt_b > 0:
          break
        continue
      opp_b_indices.add(i)
      cnt_b += 1
      if cnt_b >= 2:
        break

    for idx, (li, raw_w, _) in enumerate(flat_words):
      if idx in opp_a_indices:
        per_line[li].append((raw_w, gold_col, True))
      elif idx in opp_b_indices:
        per_line[li].append((raw_w, opp_b_col, False))
      else:
        per_line[li].append((raw_w, white_col, False))
    return per_line

  # Standard non-opposition headline highlighting (Gold + Crisp White)
  for li, raw_w, cw in flat_words:
    is_hot = (cw in hl_tokens) or (not hl_tokens and li == 1)
    per_line[li].append((raw_w, gold_col if is_hot else white_col, is_hot))
  return per_line


def _draw_channel_wordmark(draw: ImageDraw.ImageDraw, x_right: int, y_top: int, accent_bg: tuple):
  """Draws crisp BBC-style 'THE AI NEWSROOM' text badge (no logo graphic)."""
  f_wm = load_font(22, bold=True, style="display")
  txt = "THE AI NEWSROOM"
  tw = int(draw.textlength(txt, font=f_wm)) + 26
  x1 = x_right - tw
  draw.rounded_rectangle([x1, y_top, x_right, y_top + 48], radius=8, fill=accent_bg, outline=(255, 214, 10), width=2)
  draw.text((x1 + 13, y_top + 11), txt, font=f_wm, fill=(255, 255, 255))


def _draw_imaginary_artwork_tag(img: Image.Image, margin_x: int = 32):
  """Whisper-subtle, non-bold handwritten 'Imaginary artwork' note in the bottom-right corner (no box)."""
  w, h = img.size
  overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  o_draw = ImageDraw.Draw(overlay)

  fonts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
  f_art = None
  for fpath, fsize in (
      (os.path.join(fonts_dir, "Caveat-Regular.ttf"), 17),
      (r"C:\Windows\Fonts\inkfree.ttf", 15),
      (r"C:\Windows\Fonts\segoesc.ttf", 13),
      (r"C:\Windows\Fonts\segoepr.ttf", 13),
      (r"C:\Windows\Fonts\georgiai.ttf", 13),
      (r"C:\Windows\Fonts\ariali.ttf", 13),
  ):
    if os.path.isfile(fpath):
      f_art = ImageFont.truetype(fpath, fsize)
      break
  if f_art is None:
    f_art = load_font(13, bold=False, style="sans")

  lbl = "Imaginary artwork"
  tw = int(o_draw.textlength(lbl, font=f_art))
  tx = w - margin_x - tw - 4
  ty = h - 108  # Quiet strip cleanly between viewport/chips and footer bar

  # Subtle 1px drop shadow + low-opacity ink (blends softly over both light & dark art)
  o_draw.text((tx + 1, ty + 1), lbl, font=f_art, fill=(4, 6, 12, 95))
  o_draw.text((tx, ty), lbl, font=f_art, fill=(235, 240, 248, 128))

  comp = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
  img.paste(comp)


def render_led_wall_card(
    beat: dict,
    out_png: str,
    bg_image_path: str = "",
    edition_footer_label: str = "THE AI NEWSROOM",
    force_bbc_opener: bool = False,
):
  """Full-Height Broadcast Card (1032x1128): Wireframe Show Opener -> BBC Segment/News Opener -> Deep Detail Cards."""
  w, h = CARD_W, CARD_H
  bid = str(beat.get("beat_id", ""))
  is_intro = (bid == "beat_00_intro") and not force_bbc_opener
  is_outro = (bid == "beat_99_outro") and not force_bbc_opener
  is_news_opener = force_bbc_opener or is_bbc_news_opener_beat(beat)
  raw_reg = str(beat.get("region", "")).upper()
  if raw_reg in THEMES:
    region_key = raw_reg
  elif "BENGAL" in raw_reg:
    region_key = "WEST_BENGAL"
  elif "WORLD" in raw_reg:
    region_key = "WORLD"
  else:
    region_key = "INDIA"
  theme = THEMES[region_key]
  topic_hint = f"{region_key} {beat.get('category', '')} {beat.get('screen_tag', '')}"
  font_badge = load_font(28, bold=True, style="body")
  font_chip = load_font(27, bold=True, style="body")
  margin_x = 32
  content_w = w - (margin_x * 2)

  # --- 1. SHOW OPENER SCREEN (beat_00_intro) — EXACT WIREFRAME POSITIONING + BBC FONTS ---
  if is_intro:
    img = Image.new("RGB", (w, h), (10, 16, 30))
    draw = ImageDraw.Draw(img)
    frame_col = (218, 22, 42) if region_key not in ("PINK_BULLETIN", "OWLS_BOX") else theme["accent"]
    draw.rectangle([0, 0, w - 1, h - 1], outline=frame_col, width=10)

    # Top-Left: Channel Name ("THE AI NEWSROOM") — BBC bold sans typography (no logo image!)
    f_chan = load_font(54, bold=True, style="display")
    draw.text((44, 24), "THE AI NEWSROOM", font=f_chan, fill=(255, 255, 255))
    chan_w = int(draw.textlength("THE AI NEWSROOM", font=f_chan))
    draw.rectangle([44, 88, min(w - 44, 44 + chan_w), 94], fill=frame_col)

    # Stepped Below & Shifted Right: Show Name (MORNING RISER / PINK BULLETIN / QUICK EVENING BITES / OWL'S BOX)
    show_title = (beat.get("screen_tag") or beat.get("category") or "MORNING RISER").upper()
    show_style = "editorial_italic" if region_key == "PINK_BULLETIN" else "display"
    s_sz = 62
    f_show = load_font(s_sz, bold=True, style=show_style)
    while s_sz > 42 and draw.textlength(show_title, font=f_show) > (w - 280):
      s_sz -= 3
      f_show = load_font(s_sz, bold=True, style=show_style)
    sw_txt = int(draw.textlength(show_title, font=f_show))
    show_x = max(230, w - 46 - sw_txt)
    draw.text((show_x + 3, 106), show_title, font=f_show, fill=(4, 6, 12))
    draw.text((show_x, 103), show_title, font=f_show, fill=theme["highlight"])

    # Main Framed Clear Image Box (expands +24px taller to fill freed ticker space)
    bx1, by1, bx2, by2 = 42, 192, w - 42, h - 172
    bw, bh = bx2 - bx1, by2 - by1
    if bg_image_path and os.path.isfile(bg_image_path):
      hero_art = Image.open(bg_image_path).convert("RGBA").resize((bw, bh), Image.Resampling.LANCZOS)
      hero_art = ImageEnhance.Color(hero_art).enhance(1.12)
      hero_art = ImageEnhance.Brightness(hero_art).enhance(1.02)
      # Crystal-clear upper 62% of image; soft bottom gradient strictly behind BBC lead headline
      b_tint = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
      bt_draw = ImageDraw.Draw(b_tint)
      grad_start = int(bh * 0.56)
      for ry in range(grad_start, bh):
        prog = (ry - grad_start) / max(1, bh - grad_start)
        bt_draw.line([(0, ry), (bw, ry)], fill=(6, 10, 20, int(230 * (prog ** 1.1))))
      hero_comp = Image.alpha_composite(hero_art, b_tint).convert("RGB")
      img.paste(hero_comp, (bx1, by1))
    else:
      draw.rectangle([bx1, by1, bx2, by2], fill=theme["panel"])

    draw = ImageDraw.Draw(img)
    draw.rectangle([bx1, by1, bx2, by2], outline=theme["accent"], width=7)

    # Giant BBC-Style Lead Title + 1 crisp Class-6 sub-line inside bottom of the framed hero box
    headline_txt = (beat.get("locked_title") or beat.get("screen_headline") or "LIVE UPDATE").upper()
    hl_tokens = {
        tok.strip(".,!?:;\"'").upper()
        for phrase in (beat.get("locked_highlights") or beat.get("highlight_words") or [])
        for tok in str(phrase).split()
        if len(tok) > 2
    }
    hero_sz = 96
    font_hero = load_font(hero_sz, bold=True, style=show_style)
    hero_lines = wrap_text(draw, headline_txt, font_hero, bw - 44)
    while len(hero_lines) > 2 and hero_sz > 58:
      hero_sz -= 6
      font_hero = load_font(hero_sz, bold=True, style=show_style)
      hero_lines = wrap_text(draw, headline_txt, font_hero, bw - 44)

    step_y = int(hero_sz * 1.08)
    sub_txt = str(beat.get("intro_subline") or "").strip()
    font_sub = load_font(34, bold=True, style="body")
    sub_lines = wrap_text(draw, sub_txt, font_sub, bw - 48)[:2] if sub_txt else []
    sub_h = len(sub_lines) * 44 + (10 if sub_lines else 0)
    y_hero = max(by1 + int(bh * 0.52), by2 - 22 - (len(hero_lines[:2]) * step_y + sub_h))

    for l_idx, line in enumerate(hero_lines[:2]):
      lw = int(draw.textlength(line, font=font_hero))
      x_word = bx1 + max(20, (bw - lw) // 2)
      for word in line.split():
        clean_w = word.strip(".,!?:;\"'")
        is_hot = (clean_w in hl_tokens) or (not hl_tokens and l_idx == 1)
        word_col = (255, 228, 45) if is_hot else (255, 255, 255)
        draw.text((x_word + 4, y_hero + 4), word, font=font_hero, fill=(4, 6, 12), stroke_width=5, stroke_fill=(4, 6, 12))
        draw.text((x_word, y_hero), word, font=font_hero, fill=word_col, stroke_width=2, stroke_fill=(6, 10, 18))
        x_word += int(draw.textlength(word + " ", font=font_hero))
      y_hero += step_y

    if sub_lines:
      y_hero += 6
      for sl in sub_lines:
        sw = int(draw.textlength(sl, font=font_sub))
        sx = bx1 + max(22, (bw - sw) // 2)
        draw.text((sx + 2, y_hero + 2), sl, font=font_sub, fill=(4, 6, 14), stroke_width=4, stroke_fill=(4, 6, 14))
        draw.text((sx, y_hero), sl, font=font_sub, fill=(244, 248, 255))
        y_hero += 44

    bar_y = h - 86
    hero_stat = (beat.get("hero_stat") or "LIVE EDITION").upper()
    stat_w = min(480, int(draw.textlength(hero_stat, font=font_badge)) + 34)
    draw.rounded_rectangle([margin_x, bar_y, margin_x + stat_w, h - 22], radius=10, fill=theme["bg"], outline=theme["accent"], width=2)
    draw.text((margin_x + 17, bar_y + 16), hero_stat, font=font_badge, fill=theme["highlight"])
    meta_x = margin_x + stat_w + 14
    meta_txt = edition_footer_label.upper()
    draw.rounded_rectangle([meta_x, bar_y, w - margin_x, h - 22], radius=10, fill=theme["pill_bg"])
    mw = draw.textlength(meta_txt, font=font_badge)
    draw.text((meta_x + max(14, int(((w - margin_x - meta_x) - mw) / 2)), bar_y + 16), meta_txt, font=font_badge, fill=(235, 242, 255))
    img.save(out_png)
    return

  # --- 2. BBC-STYLE NEWS OPENER SCREEN (Slide 1 of Stories #1-#5: 1 Clear Image + Giant BBC Title) ---
  if is_news_opener:
    if bg_image_path and os.path.isfile(bg_image_path):
      bg_art = Image.open(bg_image_path).convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
      bg_art = ImageEnhance.Color(bg_art).enhance(1.12)
      bg_art = ImageEnhance.Brightness(bg_art).enhance(1.02)
      tint = Image.new("RGBA", (w, h), (0, 0, 0, 0))
      t_draw = ImageDraw.Draw(tint)
      clear_band_end = h - 588  # Gives the full +24px directly to the unobstructed upper news image
      for row_y in range(h):
        if row_y < 110:
          alpha = int(165 * (1.0 - row_y / 110.0))
        elif row_y < clear_band_end:
          alpha = 0
        else:
          prog = (row_y - clear_band_end) / max(1, h - clear_band_end)
          alpha = int(min(234, 234 * (prog ** 1.15)))
        if alpha > 0:
          t_draw.line([(0, row_y), (w, row_y)], fill=(6, 10, 22, alpha))
      img = Image.alpha_composite(bg_art, tint).convert("RGB")
    else:
      img = Image.new("RGB", (w, h), theme["panel"])

    draw = ImageDraw.Draw(img)
    op_border = theme["accent"] if region_key in SPECIAL_REGIONS_CARD else (220, 24, 42)
    draw.rectangle([0, 0, w - 1, h - 1], outline=op_border, width=10)

    tag_text = (beat.get("screen_tag") or "BREAKING").upper()
    tag_w = int(draw.textlength(tag_text, font=font_badge)) + 32
    draw.rounded_rectangle([margin_x, 24, margin_x + tag_w, 76], radius=10, fill=theme["bg"], outline=theme["accent"], width=3)
    draw.text((margin_x + 16, 34), tag_text, font=font_badge, fill=(255, 255, 255))
    _draw_channel_wordmark(draw, w - margin_x, 24, theme["bg"] if region_key in SPECIAL_REGIONS_CARD else (186, 18, 36))

    headline_txt = (beat.get("locked_title") or beat.get("screen_headline") or "LIVE UPDATE").upper()
    hl_tokens = {
        tok.strip(".,!?:;\"'").upper()
        for phrase in (beat.get("locked_highlights") or beat.get("highlight_words") or [])
        for tok in str(phrase).split()
        if len(tok) > 2
    }
    op_style = (
        "editorial_italic"
        if region_key in ("PINK_BULLETIN", "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "SELFIE")
        else ("serif" if region_key in ("MARKETS", "BULLION") else "display")
    )
    op_sz = 94 if op_style == "display" else 88
    font_op = load_font(op_sz, bold=True, style=op_style)
    op_lines = wrap_text(draw, headline_txt, font_op, content_w)
    while len(op_lines) > 2 and op_sz > 58:
      op_sz -= 6
      font_op = load_font(op_sz, bold=True, style="display")
      op_lines = wrap_text(draw, headline_txt, font_op, content_w)

    step_op = int(op_sz * 1.10)
    y_op = max(630, (h - 196) - len(op_lines[:3]) * step_op)
    colored_op = _resolve_headline_word_colors(op_lines[:3], hl_tokens, region_key)
    for line_items in colored_op:
      x_word = margin_x
      for word, word_col, _ in line_items:
        draw.text((x_word + 4, y_op + 4), word, font=font_op, fill=(4, 6, 12), stroke_width=5, stroke_fill=(4, 6, 12))
        draw.text((x_word, y_op), word, font=font_op, fill=word_col, stroke_width=2, stroke_fill=(6, 10, 18))
        x_word += int(draw.textlength(word + " ", font=font_op))
      y_op += step_op

    hero_stat = (beat.get("hero_stat") or "KEY UPDATE").upper()
    priority_stat_re = re.compile(r"(₹|/10|°C|%|BUY|AVOID|1930|TRAPPED|KILLED|DEAD|CANCELLED|CRORE|LAKH|BILLION|MILLION)", re.I)

    # Compact verified chips cleanly tucked above footer (keeps priority stats if emphasized; drops lazy verbatim dupes)
    raw_chips_op = [str(c).strip().upper() for c in (beat.get("screen_bullets") or []) if str(c).strip()]
    chips_op: list[str] = []
    for c_txt in raw_chips_op:
      if c_txt in chips_op:
        continue
      if c_txt == hero_stat and not priority_stat_re.search(c_txt):
        continue
      chips_op.append(c_txt)
      if len(chips_op) >= 2:
        break

    chip_op_y1, chip_op_y2 = h - 170, h - 122
    cx_op = margin_x
    for ci, c_txt in enumerate(chips_op):
      if len(c_txt) > 32:
        c_txt = c_txt[:29].rstrip() + "..."
      cw = int(draw.textlength(c_txt, font=font_chip)) + 30
      if cx_op + cw > w - margin_x:
        if ci > 0:
          break
        cw = w - margin_x - cx_op
      draw.rounded_rectangle([cx_op, chip_op_y1, cx_op + cw, chip_op_y2], radius=10, fill=theme["bg"] if ci == 0 else theme["pill_bg"], outline=theme["accent"], width=2)
      draw.text((cx_op + 15, chip_op_y1 + 9), c_txt, font=font_chip, fill=(255, 238, 100) if ci == 0 else (165, 248, 255))
      cx_op += cw + 14

    bar_y = h - 86
    stat_w = min(500, int(draw.textlength(hero_stat, font=font_badge)) + 34)
    draw.rounded_rectangle([margin_x, bar_y, margin_x + stat_w, h - 22], radius=10, fill=theme["bg"], outline=theme["accent"], width=2)
    draw.text((margin_x + 17, bar_y + 16), hero_stat, font=font_badge, fill=theme["highlight"])
    meta_x = margin_x + stat_w + 14
    meta_txt = edition_footer_label.upper()
    draw.rounded_rectangle([meta_x, bar_y, w - margin_x, h - 22], radius=10, fill=theme["pill_bg"])
    mw = draw.textlength(meta_txt, font=font_badge)
    draw.text((meta_x + max(14, int(((w - margin_x - meta_x) - mw) / 2)), bar_y + 16), meta_txt, font=font_badge, fill=(235, 242, 255))
    if bg_image_path and os.path.isfile(bg_image_path):
      _draw_imaginary_artwork_tag(img, margin_x=margin_x)
    img.save(out_png)
    return

  # --- 3. DEEP DETAIL STORY CARDS (Slides 2 & 3 of News, Utility, Pink, Owls & Outro) ---
  if bg_image_path and os.path.isfile(bg_image_path):
    bg_art = Image.open(bg_image_path).convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
    bg_art = ImageEnhance.Color(bg_art).enhance(1.10)
    bg_art = ImageEnhance.Brightness(bg_art).enhance(0.96)
    tint = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    t_draw = ImageDraw.Draw(tint)
    for row_y in range(h):
      if row_y < VIEW_Y1:
        alpha = int(208 - 54 * (row_y / max(1, VIEW_Y1)))
      elif row_y < VIEW_Y2:
        alpha = int(96 - 58 * ((row_y - VIEW_Y1) / max(1, VIEW_Y2 - VIEW_Y1)))
      else:
        alpha = int(84 + 92 * ((row_y - VIEW_Y2) / max(1, h - VIEW_Y2)))
      t_draw.line([(0, row_y), (w, row_y)], fill=(*theme["panel"], alpha))
    img = Image.alpha_composite(bg_art, tint).convert("RGB")
  else:
    img = Image.new("RGB", (w, h), theme["panel"])

  draw = ImageDraw.Draw(img)
  draw.rectangle([0, 0, w - 1, h - 1], outline=theme["accent"], width=7)

  tag_text = (beat.get("screen_tag") or "BREAKING").upper()
  tag_w = int(draw.textlength(tag_text, font=font_badge)) + 30
  draw.rounded_rectangle([margin_x, 20, margin_x + tag_w, 74], radius=10, fill=theme["bg"], outline=theme["accent"], width=3)
  draw.text((margin_x + 15, 30), tag_text, font=font_badge, fill=(255, 255, 255))

  cat_text = (beat.get("category") or "").upper()
  cat_x = margin_x + tag_w + 12
  tag_prefix = tag_text.split("•")[0].strip()
  shared_words = set(re.findall(r"[A-Z]{4,}", tag_prefix)) & set(re.findall(r"[A-Z]{4,}", cat_text))
  if cat_text and cat_text not in tag_text and tag_text not in cat_text and not shared_words:
    cat_w = int(draw.textlength(cat_text, font=font_badge)) + 30
    if cat_x + cat_w < w - 260:
      draw.rounded_rectangle([cat_x, 20, cat_x + cat_w, 74], radius=10, fill=theme["pill_bg"], outline=theme["accent"], width=2)
      draw.text((cat_x + 15, 30), cat_text, font=font_badge, fill=(255, 234, 40))

  if is_outro:
    _draw_channel_wordmark(draw, w - margin_x, 22, theme["bg"])
  else:
    draw.rounded_rectangle([w - margin_x - 64, 18, w - margin_x, 80], radius=12, fill=theme["bg"], outline=theme["accent"], width=3)
    draw_thematic_icon(draw, topic_hint, w - margin_x - 32, 49, 20, (255, 234, 40), width=4)

  headline_txt = (beat.get("locked_title") or beat.get("screen_headline") or "LIVE UPDATE").upper()
  hl_tokens = {
      tok.strip(".,!?:;\"'").upper()
      for phrase in (beat.get("locked_highlights") or beat.get("highlight_words") or [])
      for tok in str(phrase).split()
      if len(tok) > 2
  }
  if region_key in ("MARKETS", "BULLION"):
    title_style = "serif"
  elif region_key in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "SELFIE", "PINK_BULLETIN"):
    title_style = "editorial_italic"
  else:
    title_style = "display"

  use_doac_bar = is_outro or region_key in ("ASTROLOGY", "OWLS_BOX", "COMEBACK")
  chosen_size = 70 if title_style == "display" else 66
  font_title = load_font(chosen_size, bold=True, style=title_style)
  title_lines = wrap_text(draw, headline_txt, font_title, content_w)
  while len(title_lines) > 2 and chosen_size > 46:
    chosen_size -= 4
    font_title = load_font(chosen_size, bold=True, style=title_style)
    title_lines = wrap_text(draw, headline_txt, font_title, content_w)

  line_step = int(chosen_size * 1.14)
  block_h = len(title_lines[:3]) * line_step
  y_cur = 86 + max(0, (162 - block_h) // 2)
  doac_pill_drawn = False
  colored_title = _resolve_headline_word_colors(title_lines[:3], hl_tokens, region_key)
  for line_items in colored_title:
    x_word = margin_x
    for word, word_col, is_hot in line_items:
      ww = int(draw.textlength(word, font=font_title))
      if use_doac_bar and is_hot and not doac_pill_drawn:
        doac_col = (212, 24, 46) if region_key != "ASTROLOGY" else (196, 22, 118)
        draw.rounded_rectangle([x_word - 8, y_cur + 2, x_word + ww + 8, y_cur + chosen_size + 6], radius=8, fill=doac_col)
        draw.text((x_word, y_cur), word, font=font_title, fill=(255, 255, 255))
        doac_pill_drawn = True
      else:
        draw.text((x_word + 3, y_cur + 3), word, font=font_title, fill=(5, 8, 16))
        draw.text((x_word, y_cur), word, font=font_title, fill=word_col)
      x_word += int(draw.textlength(word + " ", font=font_title))
    y_cur += line_step

  # --- FIXED 2 COMPACT DATA CHIPS (y=258..310) + COLOR SWATCHES ON FASHION CARDS ---
  swatch_rgb = {
      "BURGUNDY": (128, 0, 32), "MAROON": (128, 0, 24), "BLACK": (18, 18, 22),
      "IVORY": (248, 244, 232), "OFF-WHITE": (245, 240, 228), "WHITE": (252, 252, 252),
      "EMERALD": (16, 138, 86), "GREEN": (24, 132, 68), "GOLD": (235, 188, 52),
      "MUSTARD": (222, 168, 28), "YELLOW": (245, 206, 38), "INDIGO": (48, 46, 148),
      "NAVY": (24, 44, 108), "BLUE": (36, 112, 212), "SKY": (110, 198, 248),
      "TERRACOTTA": (196, 86, 56), "RUST": (182, 68, 34), "ROSE": (232, 110, 148),
      "PINK": (244, 136, 178), "MAGENTA": (192, 28, 108), "TEAL": (22, 138, 142),
      "PEACH": (248, 178, 146), "BEIGE": (224, 202, 172), "CREAM": (246, 236, 210),
      "OLIVE": (108, 126, 52), "PURPLE": (124, 52, 168), "PLUM": (108, 28, 84),
      "RED": (205, 28, 42), "CORAL": (244, 108, 92), "LAVENDER": (196, 168, 240),
  }
  hero_stat_pre = (beat.get("hero_stat") or "KEY UPDATE").upper()
  priority_stat_re = re.compile(r"(₹|/10|°C|%|BUY|AVOID|1930|TRAPPED|KILLED|DEAD|CANCELLED|CRORE|LAKH|BILLION|MILLION)", re.I)
  raw_chips = [str(b).strip().upper() for b in (beat.get("screen_bullets") or []) if str(b).strip()]
  chips: list[str] = []
  for rc in raw_chips:
    if rc in chips:
      continue
    if rc == hero_stat_pre and not priority_stat_re.search(rc):
      continue
    chips.append(rc)
    if len(chips) >= 2:
      break
  if (
      beat.get("beat_id") == "beat_99_outro"
      and len(chips) == 2
      and chips[0].startswith("A:")
      and chips[1].startswith("B:")
  ):
    chips = ["YOUR VOICE MATTERS", "OPTION A OR B?"]
  chip_x = margin_x
  chip_y = 258
  for c_idx, chip_txt in enumerate(chips):
    if len(chip_txt) > 34:
      chip_txt = chip_txt[:31].rstrip() + "..."
    matched_swatches = (
        [swatch_rgb[k] for k in swatch_rgb if re.search(rf"\b{re.escape(k)}\b", chip_txt)][:2]
        if region_key == "FASHION"
        else []
    )
    sw_extra = (len(matched_swatches) * 28 + 8) if matched_swatches else 0
    cw = int(draw.textlength(chip_txt, font=font_chip)) + 30 + sw_extra
    if chip_x + cw > w - margin_x:
      if c_idx > 0:
        break
      cw = w - margin_x - chip_x
    fill_c = theme["bg"] if c_idx == 0 else theme["pill_bg"]
    txt_c = (255, 238, 100) if c_idx == 0 else (165, 248, 255)
    draw.rounded_rectangle([chip_x, chip_y, chip_x + cw, chip_y + 48], radius=10, fill=fill_c, outline=theme["accent"], width=2)
    tx_cursor = chip_x + 15
    for sc in matched_swatches:
      draw.rounded_rectangle([tx_cursor, chip_y + 12, tx_cursor + 22, chip_y + 34], radius=5, fill=sc, outline=(255, 255, 255), width=2)
      tx_cursor += 28
    if matched_swatches:
      tx_cursor += 6
    draw.text((tx_cursor, chip_y + 9), chip_txt, font=font_chip, fill=txt_c)
    chip_x += cw + 14

  # --- CLEAN BOTTOM BAR (y=1042..1106) + NON-OVERLAPPING GOLDEN STARS FOR /10 RATINGS ---
  hero_stat = (beat.get("hero_stat") or "KEY UPDATE").upper()
  bar_y = h - 86
  m_rate10 = re.search(r"(\d+(?:\.\d+)?)\s*/\s*10", hero_stat)
  stars_extra = 132 if m_rate10 else 0
  stat_font_sz = 28
  font_stat = font_badge
  max_stat_box = 560
  while stat_font_sz > 20 and (int(draw.textlength(hero_stat, font=font_stat)) + 34 + stars_extra) > max_stat_box:
    stat_font_sz -= 2
    font_stat = load_font(stat_font_sz, bold=True, style="body")
  stat_txt_w = int(draw.textlength(hero_stat, font=font_stat))
  stat_w = min(max_stat_box, stat_txt_w + 34 + stars_extra)
  draw.rounded_rectangle([margin_x, bar_y, margin_x + stat_w, h - 22], radius=10, fill=theme["bg"], outline=theme["accent"], width=2)
  draw.text((margin_x + 17, bar_y + 16 + (28 - stat_font_sz) // 2), hero_stat, font=font_stat, fill=theme["highlight"])
  if m_rate10 and (margin_x + stat_txt_w + 132) <= (margin_x + stat_w):
    score_5 = max(0.0, min(5.0, float(m_rate10.group(1)) / 2.0))
    sx0 = margin_x + stat_txt_w + 30
    sy0 = bar_y + 32
    for st_i in range(5):
      cx = sx0 + st_i * 22
      pts = []
      for p_i in range(10):
        ang = math.radians(-90 + p_i * 36)
        rr = 9 if p_i % 2 == 0 else 4
        pts.append((cx + math.cos(ang) * rr, sy0 + math.sin(ang) * rr))
      st_col = (255, 218, 40) if (st_i + 0.5) <= score_5 else (110, 110, 125)
      draw.polygon(pts, fill=st_col)

  meta_x = margin_x + stat_w + 14
  meta_txt = edition_footer_label.upper()
  draw.rounded_rectangle([meta_x, bar_y, w - margin_x, h - 22], radius=10, fill=theme["pill_bg"])
  mw = draw.textlength(meta_txt, font=font_badge)
  draw.text((meta_x + max(14, int(((w - margin_x - meta_x) - mw) / 2)), bar_y + 16), meta_txt, font=font_badge, fill=(235, 242, 255))

  if bg_image_path and os.path.isfile(bg_image_path) and not is_outro:
    _draw_imaginary_artwork_tag(img, margin_x=margin_x)
  img.save(out_png)


def enrich_timeline_with_briefings(timeline: dict):
  """Locks main story titles across Beats 1-3 and formats single-anchor or multi-voice speaker lines for scrolling."""
  special_regions = {
      "ASTROLOGY", "WEATHER", "MARKETS", "BULLION", "CULINARY", "SPORTS_OTT", "WELLNESS",
      "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM", "EATING_HABITS", "SELFIE",
      "OTT", "ANIME", "WOMEN_WINS", "TRAVEL", "COMEBACK", "REMEDY",
  }
  slot_up = str(timeline.get("edition_slot", "")).upper()
  is_dialogue_show = slot_up in ("PINK_BULLETIN", "OWLS_BOX")

  # Fallback load from broadcast_package.json so --start-step 4 works immediately even on older timeline.json
  pkg_narration: dict[str, str] = {}
  pkg_takeaways: dict[str, list[str]] = {}
  pkg_visual_stats: dict[str, list[str]] = {}
  pkg_weather_grid: dict[str, list[dict]] = {}
  pkg_tips: dict[int, tuple[str, str]] = {}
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
      "BEAUTY_WEATHER": "BEAUTY",
      "FASHION": "FASHION",
      "BEAUTY_GLOBAL": "GLOBAL",
      "LADIES_GYM": "GYM",
      "EATING_HABITS": "EATING",
      "SELFIE": "SELFIE",
      "OTT": "OTT & ANIME",
      "ANIME": "OTT & ANIME",
      "WOMEN_WINS": "BONUS WIN",
      "SPORTS_OTT": "SPORTS ADDA",
      "TRAVEL": "INDIAN TRAVEL",
      "WEATHER": "WEATHER ADDA",
      "COMEBACK": "COMEBACK",
      "REMEDY": "BONUS NIGHT",
  }
  max_show_rk = 8 if slot_up == "PINK_BULLETIN" else 6
  story_locked_title: dict[int, tuple[str, list[str]]] = {}
  intro_lineup: list[str] = []
  micro_toc_pills: list[str] = []
  for b in timeline["beats"]:
    rk = int(b.get("story_rank", 0))
    reg = str(b.get("region", "")).upper()
    if is_dialogue_show:
      if 1 <= rk <= max_show_rk and rk not in story_locked_title:
        story_locked_title[rk] = (b.get("screen_headline", ""), b.get("highlight_words") or [])
        short_lbl = micro_toc_map.get(reg, str(b.get("category", reg)).upper())
        if rk == max_show_rk and "BONUS" not in short_lbl:
          short_lbl = "BONUS WIN" if slot_up == "PINK_BULLETIN" else "BONUS NIGHT"
        micro_toc_pills.append(f"{rk}. {short_lbl}")
    else:
      if 1 <= rk <= 8 and reg not in special_regions and rk not in story_locked_title:
        story_locked_title[rk] = (b.get("screen_headline", ""), b.get("highlight_words") or [])
        intro_lineup.append(f"{rk}. {b.get('screen_headline', '').strip()}")

  if slot_up == "EVENING":
    micro_toc_pills = [
        "1. BENGAL DESK", "2. INDIA WATCH", "3. WORLD IMPACT",
        "4. STOCKS & GOLD", "5. CHILL & DINNER", "6. TOMORROW WATCH",
    ]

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

    # Lock main title at the exact same position across all beats of each regular news story
    if rk in story_locked_title and reg not in special_regions:
      b["locked_title"], b["locked_highlights"] = story_locked_title[rk]
    else:
      b["locked_title"] = b.get("screen_headline", "")
      b["locked_highlights"] = b.get("highlight_words") or []

    caveat, tip = pkg_tips.get(rk, ("", ""))
    b["briefing_kicker"] = ""
    items: list[tuple[str, str]] = []  # (kind: 'kicker'|'item'|'tip', text)

    if bid == "beat_00_intro":
      intro_tks = [str(x).strip() for x in (b.get("card_takeaways") or pkg_takeaways.get("beat_00_intro") or []) if str(x).strip()]
      if intro_tks:
        b["intro_subline"] = intro_tks[0]
      else:
        first_s = re.split(r"(?<=[.!?])\s+", str(b.get("narration", "")).strip())[0]
        b["intro_subline"] = first_s[:76].rstrip(",; ")
      if micro_toc_pills:
        b["intro_strip_text"] = "  •  ".join(re.sub(r"^\d+\.\s*", "", p) for p in micro_toc_pills[:8])
      else:
        b["intro_strip_text"] = "BENGAL  •  INDIA  •  WORLD  •  RASHIFAL  •  WEATHER  •  GOLD & STOCKS"
    elif bid == "beat_99_outro":
      b["briefing_kicker"] = "GOOD NIGHT & SPREAD LOVE" if slot_up == "OWLS_BOX" else "YOUR VOICE MATTERS"
      if b.get("dialogue_turns"):
        for t in b["dialogue_turns"]:
          spk = str(t.get("speaker", "")).upper()
          ln = str(t.get("line", "")).strip()
          if ln:
            items.append((f"spk:{spk}", f"{spk.title()}: {ln}"))
      else:
        items.append(("item", b.get("narration", "").strip()))
    elif ("ASTROLOGY" not in reg) and (b.get("card_takeaways") or pkg_takeaways.get(bid)):
      # Visual-First Card: render only 2-3 crisp scannable takeaways so Cloudflare artwork breathes!
      beat_hl = str(b.get("screen_headline", "")).strip()
      if beat_hl and beat_hl.upper() != str(b.get("locked_title", "")).strip().upper():
        b["briefing_kicker"] = beat_hl.upper()
      tk_list = [str(x).strip() for x in (b.get("card_takeaways") or pkg_takeaways.get(bid) or []) if str(x).strip()][:3]
      for tk in tk_list:
        items.append(("item", tk))
      if (
          1 <= rk <= 8
          and reg not in special_regions
          and bid.endswith("_3")
          and tip
          and re.search(r"\b(1800[\s-]?\d+|1930|1933|1915|1070|112|100|108|\.gov\.in|\.nic\.in)\b", tip, re.I)
          and not re.search(r"\b(1800[\s-]?\d+|1930|1933|1915|1070|112|100|108|helpline|\.gov\.in|\.nic\.in)\b", " ".join(tk_list), re.I)
      ):
        items.append(("tip", tip.strip()))
    elif "ASTROLOGY" in reg:
      b["visual_stats"] = []
      beat_hl = str(b.get("screen_headline", "")).strip()
      if beat_hl and beat_hl.upper() != str(b.get("locked_title", "")).strip().upper():
        b["briefing_kicker"] = beat_hl.upper()
      narr_full = str(b.get("narration", "")).strip()
      rashi_split = (
          r"(?<=[.!?])\s+(?=(?:For\s+)?(?:Rahu\s+Kaal|Mesh|Brisha|Vrishabha|Mithun|Karkat|Singha|"
          r"Kanya|Tula|Vrishchik|Vrishchika|Dhanu|Makar|Makara|Kumbha|Meen|Meena|Which\s+Rashi)\b)"
      )
      rashi_keep_re = re.compile(
          r"\b(rahu\s+kaal|mesh|aries|brisha|vrishabha|taurus|mithun|gemini|karkat|cancer|singha|leo|"
          r"kanya|virgo|tula|libra|vrishchik|scorpio|dhanu|sagittarius|makar|capricorn|kumbha|aquarius|meen|pisces)\b",
          re.I,
      )
      parts = [p.strip() for p in re.split(rashi_split, narr_full) if p.strip()]
      sign_parts = [p for p in parts if rashi_keep_re.search(p)]
      for p in (sign_parts or parts):
        items.append(("item", p))
    elif b.get("dialogue_turns"):
      beat_hl = str(b.get("screen_headline", "")).strip()
      if beat_hl and beat_hl.upper() != str(b.get("locked_title", "")).strip().upper():
        b["briefing_kicker"] = beat_hl.upper()
      for t in b["dialogue_turns"][:3]:
        spk = str(t.get("speaker", "")).upper()
        ln = str(t.get("line", "")).strip()
        if ln:
          items.append((f"spk:{spk}", f"{spk.title()}: {ln}"))
    else:
      beat_hl = str(b.get("screen_headline", "")).strip()
      if beat_hl and beat_hl.upper() != str(b.get("locked_title", "")).strip().upper():
        b["briefing_kicker"] = beat_hl.upper()
      narr = str(b.get("narration", "")).strip()
      # Split Rashifal cleanly per zodiac sign (with or without English parentheses) or regular news per sentence
      if "ASTROLOGY" in reg:
        rashi_re = (
            r"(?<=[.!?])\s+(?=(?:For\s+)?(?:Mesh|Brisha|Vrishabha|Mithun|Karkat|Singha|"
            r"Kanya|Tula|Vrishchik|Vrishchika|Dhanu|Makar|Makara|Kumbha|Meen|Meena|Which\s+Rashi)\b)"
        )
        parts = re.split(rashi_re, narr)
      else:
        parts = re.split(r"(?<=[.!?])\s+", narr)
      for p in parts:
        p = p.strip()
        if p:
          items.append(("item", p))
      # Only append a civic helpline tip on regular news Beat 3 when Beat 3 hasn't already spoken a helpline/URL
      if (
          1 <= rk <= 8
          and reg not in special_regions
          and bid.endswith("_3")
          and tip
          and re.search(r"\b(1800[\s-]?\d+|1930|1933|1915|1070|112|100|108|\.gov\.in|\.nic\.in)\b", tip, re.I)
          and not re.search(r"\b(1800[\s-]?\d+|1930|1933|1915|1070|112|100|108|helpline|\.gov\.in|\.nic\.in)\b", narr, re.I)
      ):
        items.append(("tip", tip.strip()))

    b["briefing_items"] = items


def generate_all_led_cards(timeline: dict) -> dict[str, str]:
  # Wipe previous run's LED cards (including stale *_opener.png from Pink/Owls) so zero cross-show leaks occur
  if os.path.isdir(CARDS_DIR):
    shutil.rmtree(CARDS_DIR, ignore_errors=True)
  os.makedirs(CARDS_DIR, exist_ok=True)
  os.makedirs(BG_ART_DIR, exist_ok=True)
  enrich_timeline_with_briefings(timeline)
  cf_accounts = load_cloudflare_accounts()
  cf_state = {"accounts": list(cf_accounts), "cursor": 0}
  print(f"[Step 4A] Loaded {len(cf_accounts)} Cloudflare account(s) for image rotation.", flush=True)

  # Exact Image Allocation:
  # - Main News (1..N): strictly 1 image per story_rank (Intro rank 0 reuses Main News #1 -> 0 extra images)
  # - Extra Segments: strictly 1 image per distinct special segment/topic, numbered sequentially (N+1, N+2, ...)
  # - Outro (rank 99): strictly 1 image (story_bg_99.jpg)
  special_regions = {
      "ASTROLOGY", "WEATHER", "MARKETS", "BULLION", "CULINARY", "SPORTS_OTT", "WELLNESS",
      "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM", "EATING_HABITS", "SELFIE",
      "OTT", "ANIME", "WOMEN_WINS", "TRAVEL", "COMEBACK", "REMEDY",
  }

  beat_to_art_id: dict[str, int] = {}
  grouped_stories: dict[int, dict] = {}
  rep_beat_by_art: dict[int, dict] = {}

  news_rank_to_id: dict[int, int] = {}
  extra_key_to_id: dict[tuple[int, str], int] = {}
  next_news_id = 1

  # Pass 1: Lock 1 image per Main News story (ignoring beat-level region variations)
  for beat in timeline["beats"]:
    rank = int(beat.get("story_rank", 0))
    reg_key = str(beat.get("region", "INDIA")).upper()
    if rank in (0, 99) or reg_key in special_regions:
      continue
    if rank not in news_rank_to_id:
      news_rank_to_id[rank] = next_news_id
      next_news_id += 1
    aid = news_rank_to_id[rank]
    beat_to_art_id[beat["beat_id"]] = aid

  # Pass 2: Lock 1 image per distinct Extra Segment topic (sequential IDs right after Main News)
  next_extra_id = next_news_id
  for beat in timeline["beats"]:
    rank = int(beat.get("story_rank", 0))
    reg_key = str(beat.get("region", "INDIA")).upper()
    if rank in (0, 99) or reg_key not in special_regions:
      continue
    ekey = (rank, reg_key)
    if ekey not in extra_key_to_id:
      extra_key_to_id[ekey] = next_extra_id
      next_extra_id += 1
    beat_to_art_id[beat["beat_id"]] = extra_key_to_id[ekey]

  # Pass 3: Outro = 99 (1 image); Intro = reuses Segment #1 (0 new images)
  first_news_id = news_rank_to_id.get(1) or (min(beat_to_art_id.values()) if beat_to_art_id else 1)
  has_outro = False
  for beat in timeline["beats"]:
    rank = int(beat.get("story_rank", 0))
    if rank == 0:
      beat_to_art_id[beat["beat_id"]] = first_news_id
    elif rank == 99:
      beat_to_art_id[beat["beat_id"]] = 99
      has_outro = True

  dossier_by_rank: dict[str, dict] = {}
  if os.path.isfile(DOSSIER_JSON):
    try:
      with open(DOSSIER_JSON, "r", encoding="utf-8") as df:
        dossier_by_rank = (json.load(df) or {}).get("stories") or {}
    except Exception:
      dossier_by_rank = {}

  female_detect_re = re.compile(
      r"\b(women|woman|female|girl|girls|ind-w|sa-w|eng-w|aus-w|sune\s+luus|wolvaardt|mandhana|harmanpreet|"
      r"sheetal\s+devi|actress|sister|sisters|brides?|saree|kurti|dupatta|lehenga)\b",
      re.I,
  )

  # Build exact metadata payload for Gemini (skipping Intro so it never alters Segment #1's prompt)
  for beat in timeline["beats"]:
    rank = int(beat.get("story_rank", 0))
    if rank == 0:
      continue
    aid = beat_to_art_id[beat["beat_id"]]
    reg_key = str(beat.get("region", "INDIA")).upper()
    if aid not in grouped_stories:
      rep_beat_by_art[aid] = beat
      d_brief = (dossier_by_rank.get(str(rank)) or {}).get("studied_research_brief") or {}
      grouped_stories[aid] = {
          "story_rank": aid,
          "region": reg_key,
          "category": beat.get("category", "NEWS"),
          "emotion": beat.get("emotion", "COZY_INTIMATE"),
          "headlines": [],
          "details": [],
          "visual_facts": str(d_brief.get("visual_facts_for_artwork") or d_brief.get("exact_place_time_scale") or "")[:360],
      }
    if beat.get("screen_headline"):
      grouped_stories[aid]["headlines"].append(beat["screen_headline"])
    grouped_stories[aid]["details"].extend(beat.get("screen_bullets") or [])
    narr_snip = str(beat.get("narration") or "").strip()
    if narr_snip and "story_context" not in grouped_stories[aid]:
      grouped_stories[aid]["story_context"] = narr_snip[:520]

  male_detect_re = re.compile(
      r"\b(rohit|kohli|virat|bumrah|dhoni|shubman|gill|pandya|jadeja|suryakumar|messi|ronaldo|gukesh|"
      r"praggnanandhaa|men'?s\s+(?:cricket|hockey|football|odi|test|t20|team)|dissanayake|modi|trump|putin|adhikari|"
      r"suvendu|zelensky|macron|netanyahu|mark\s+carney|paul\s+martin|male\s+athlete|firefighter|coal\s+miners?|"
      r"miners?\s+trapped|workers?\s+trapped|colliery)\b",
      re.I,
  )
  for aid, g_info in grouped_stories.items():
    blob = " ".join(
        g_info.get("headlines", []) + g_info.get("details", [])
        + [str(g_info.get("story_context", "")), str(g_info.get("visual_facts", ""))]
    )
    blob_l = blob.lower()
    reg_g = g_info["region"]
    v_locks: list[str] = []

    # 1. Public-figure attire & identity locks (NEVER Modi in suit/tie; NEVER Mamata as a man)
    if re.search(r"\b(narendra\s+modi|pm\s+modi|modi)\b", blob_l):
      v_locks.append(
          "76-year-old Indian man PM Narendra Modi with neatly trimmed white beard and rimless glasses wearing a traditional crisp white Indian kurta and sleeveless textured Modi jacket bandhgala vest"
      )
    if re.search(r"\bmamata\b", blob_l):
      v_locks.append(
          "71-year-old Bengali Indian woman Mamata Banerjee with hair in a neat bun wearing a plain white cotton Tant saree with a narrow blue border"
      )
    if re.search(r"\b(suvendu|adhikari)\b", blob_l):
      v_locks.append("55-year-old Bengali Indian man wearing a crisp white kurta and yellow scarf")
    if re.search(r"\beisenkot\b", blob_l):
      v_locks.append(
          "66-year-old Israeli man Prime Minister Gadi Eisenkot with short cropped grey-white hair and clean-shaven face wearing a dark navy Western formal business suit, white dress shirt and tie"
      )
    if re.search(r"\btrump\b", blob_l):
      v_locks.append(
          "80-year-old American man President Donald Trump with swept blonde hair wearing a dark navy formal suit and red necktie"
      )

    # 1B. Bilateral Summit Dual-Flag Lock (e.g. US + Israel, India + US, India + Canada)
    flag_map = [
        (r"\b(trump|united\s+states|u\.s\.|miami|mar-a-lago|washington|florida)\b", "United States Stars and Stripes flag"),
        (r"\b(eisenkot|israel|israeli|knesset|jerusalem|netanyahu)\b", "Israeli blue-and-white Star of David national flag"),
        (r"\b(modi|india|indian|new\s+delhi)\b", "Indian saffron-white-green Ashoka Chakra tricolor flag"),
        (r"\b(canada|canadian|ottawa|carney)\b", "Canadian red-and-white Maple Leaf national flag"),
        (r"\b(sri\s+lanka|dissanayake|colombo)\b", "Sri Lankan lion national flag"),
    ]
    matched_flags = [fl for pat, fl in flag_map if re.search(pat, blob_l)]
    if len(matched_flags) >= 2 and re.search(r"\b(summit|talks|meet|pact|deal|visit|g20|bilateral|guest)\b", blob_l):
      v_locks.append(f"with the {matched_flags[0]} and the {matched_flags[1]} standing side-by-side on poles in the background")

    # 1C. Aviation / Flight Disruption & Maritime Tanker Visual Locks
    if re.search(r"\b(indigo|flights?\s+cancelled|flight\s+disrupt|airline\s+outage|stranded\s+passengers)\b", blob_l):
      v_locks.append(
          "crowded modern Indian airport departure terminal hall filled with frustrated Indian travelers seated beside suitcases and luggage trolleys looking up at blank flight boards, with grounded blue-and-white passenger jets visible outside tall terminal windows"
      )
    if re.search(r"\b(oil\s+tankers?|strait\s+of\s+hormuz|naval\s+mines?)\b", blob_l):
      v_locks.append(
          "three giant maritime oil tankers at dusk in the Strait of Hormuz with dramatic bright orange flames and thick dark black smoke erupting from damaged hulls on open sea"
      )

    # 2. Sports jersey color & equipment locks (India = bright royal blue; Cricket = bat/stumps ONLY, never soccer balls)
    is_sports_story = (reg_g == "SPORTS_OTT") or ("SPORTS" in str(g_info.get("category", "")).upper()) or bool(
        re.search(r"\b(cricket|odi|test\s+match|t20|wicket|century|innings|ipl|hockey|isl|mohun\s+bagan|east\s+bengal|football)\b", blob_l)
    )
    if is_sports_story:
      if re.search(r"\b(india|indian|ind-w|ind\s+vs|rohit|kohli|virat|mandhana|harmanpreet|bumrah|u-?19\s+india)\b", blob_l):
        v_locks.append("wearing bright electric royal blue Indian national team jersey with saffron-orange shoulder accents")
      if re.search(r"\b(cricket|odi|test\s+match|t20|wicket|century|innings|rohit|kohli|virat|mandhana|batsman|bowler)\b", blob_l):
        v_locks.append("holding a wooden willow cricket bat with batting pads and helmet beside wooden cricket stumps on a green stadium cricket pitch")
      if re.search(r"\bmohun\s+bagan\b", blob_l):
        v_locks.append("wearing maroon and dark green vertical striped Mohun Bagan football jersey")
      if re.search(r"\beast\s+bengal\b", blob_l):
        v_locks.append("wearing red and gold halved East Bengal football jersey")
      if re.search(r"\bsri\s+lanka\b", blob_l):
        v_locks.append("opposing player in royal navy blue and golden-yellow Sri Lanka cricket jersey")

    # 3. Weather, Ladies Gym & Eating Habits scene locks
    if reg_g == "WEATHER":
      v_locks.append("pure outdoor scenic Kolkata Howrah Bridge, yellow taxis, misty winter morning skyline and distant Himalayan peaks")
    elif reg_g == "LADIES_GYM":
      v_locks.append(
          "26-year-old Indian woman in modest breathable athletic t-shirt and leggings demonstrating proper light-dumbbell or posture form inside a bright clean women's fitness studio"
      )
    elif reg_g == "EATING_HABITS":
      v_locks.append(
          "bright sunlit Kolkata home kitchen table with a wholesome freshly prepared Bengali balanced plate featuring dal, seasonal greens, chhena, fruit, water glass and warm home atmosphere"
      )
    elif reg_g in ("OTT", "ANIME"):
      v_locks.append(
          "cozy South Kolkata living room with soft warm fairy lights and clean smooth unadorned walls behind the subjects, zero posters or signs"
      )

    # 4. Strict two-way gender lock (prioritize explicit men's cricket/male heroes before generic words)
    is_women_sport = bool(re.search(r"\b(women'?s|ind-w|sa-w|u-?19\s+women|mandhana|harmanpreet|sune\s+luus|wolvaardt|girls?)\b", blob_l))
    if reg_g in ("PINK_BULLETIN", "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM", "EATING_HABITS", "SELFIE", "WOMEN_WINS") or is_women_sport:
      g_info["gender_lock"] = "FEMALE_ONLY"
    elif male_detect_re.search(blob) and not re.search(r"\bmamata\b", blob_l):
      g_info["gender_lock"] = "MALE_ONLY"
      if re.search(r"\b(coal\s+miners?|miners?|colliery|workers?\s+trapped|rescue\s+workers?|stranded\s+vehicles)\b", blob_l):
        v_locks.append(
            "male Indian NDRF disaster rescue workers wearing plain solid orange-and-navy Indian rescue coveralls with clean blank unmarked sleeves and yellow safety hard hats"
        )
    elif female_detect_re.search(blob) or re.search(r"\bmamata\b", blob_l):
      g_info["gender_lock"] = "FEMALE_ONLY"

    if v_locks:
      g_info["visual_locks"] = v_locks

  news_cnt = len(news_rank_to_id)
  extra_cnt = len(extra_key_to_id)
  outro_cnt = 1 if has_outro else 0
  print(
      f"[Step 4A] Exact Image Plan -> {news_cnt} News + {extra_cnt} Extra + {outro_cnt} Outro "
      f"= {len(grouped_stories)} images total (Intro reuses News #{first_news_id}).",
      flush=True,
  )

  # Auto-purge stale images on edition/headline change AND delete any stray/orphan .jpg files
  manifest_path = os.path.join(BG_ART_DIR, "cf_manifest.json")
  fingerprint_payload = {
      "edition_id": timeline.get("edition_id", ""),
      "stories": {str(aid): info.get("headlines", [])[:2] for aid, info in sorted(grouped_stories.items())},
  }
  fingerprint_hash = hashlib.md5(json.dumps(fingerprint_payload, sort_keys=True).encode("utf-8")).hexdigest()
  prev_hash = ""
  if os.path.isfile(manifest_path):
    try:
      with open(manifest_path, "r", encoding="utf-8") as mf:
        prev_hash = str(json.load(mf).get("fingerprint", ""))
    except Exception:
      prev_hash = ""

  expected_jpgs = {f"story_bg_{aid:02d}.jpg" for aid in grouped_stories}
  if prev_hash != fingerprint_hash:
    print("[Step 4A] New edition/stories detected — purging previous Cloudflare artwork.", flush=True)
    for fname in os.listdir(BG_ART_DIR):
      fpath = os.path.join(BG_ART_DIR, fname)
      if os.path.isfile(fpath) and fname.endswith(".jpg"):
        try:
          os.remove(fpath)
        except OSError:
          pass
    with open(manifest_path, "w", encoding="utf-8") as mf:
      json.dump({"fingerprint": fingerprint_hash, "edition_id": timeline.get("edition_id", "")}, mf, indent=2)
  else:
    for fname in os.listdir(BG_ART_DIR):
      if fname.endswith(".jpg") and fname not in expected_jpgs:
        try:
          os.remove(os.path.join(BG_ART_DIR, fname))
        except OSError:
          pass

  missing_stories = [
      info for aid, info in sorted(grouped_stories.items())
      if not (
          os.path.isfile(os.path.join(BG_ART_DIR, f"story_bg_{aid:02d}.jpg"))
          and os.path.getsize(os.path.join(BG_ART_DIR, f"story_bg_{aid:02d}.jpg")) > 8000
      )
  ]

  cartoon_prompts: dict[int, str] = {}
  studio_accent_hex = "#06B6D4"
  slot_for_theme = (timeline.get("edition_slot") or "").upper()
  if missing_stories and cf_state["accounts"]:
    cartoon_prompts, studio_accent_hex = generate_cartoon_prompts_with_gemini(
        missing_stories, edition_id=timeline.get("edition_id", "")
    )
  if slot_for_theme == "PINK_BULLETIN":
    studio_accent_hex = "#F472B6"
  elif slot_for_theme == "OWLS_BOX":
    studio_accent_hex = "#A855F7"
  os.makedirs("build", exist_ok=True)
  with open(os.path.join("build", "studio_theme.json"), "w", encoding="utf-8") as tf:
    json.dump({"studio_accent_hex": studio_accent_hex}, tf)

  story_bg_map: dict[int, str] = {}
  for aid, rep_beat in sorted(rep_beat_by_art.items()):
    bg_jpg = os.path.abspath(os.path.join(BG_ART_DIR, f"story_bg_{aid:02d}.jpg"))
    target_steps = 8 if aid == first_news_id else 6
    story_bg_map[aid] = fetch_cloudflare_bg(
        rep_beat, cartoon_prompts.get(aid, ""), bg_jpg, cf_state, art_id=aid, flux_steps=target_steps
    )

  date_disp = timeline.get("edition_date_display") or timeline.get("edition_id", "").split("_")[0]
  slot_raw = (timeline.get("edition_slot") or "DAILY").upper()
  slot_disp = {
      "MORNING": "MORNING RISER",
      "PINK_BULLETIN": "PINK BULLETIN",
      "EVENING": "QUICK EVENING BITES",
      "OWLS_BOX": "OWL'S BOX",
  }.get(slot_raw, slot_raw)
  footer_label = f"{date_disp} • {slot_disp}"

  # Build multi-story visual collage for the Show Opener (beat_00_intro) using today's segment images
  collage_sources = [story_bg_map[aid] for aid in sorted(story_bg_map) if aid != 99 and story_bg_map.get(aid)]
  intro_collage_jpg = build_intro_collage_image(
      collage_sources,
      os.path.abspath(os.path.join(BG_ART_DIR, "intro_collage.jpg")),
      edition_slot=slot_raw,
  )

  print(f"[Step 4A] Rendering {len(timeline['beats'])} full-height LED wall card PNGs...", flush=True)
  card_map = {}
  for c_idx, beat in enumerate(timeline["beats"], start=1):
    aid = beat_to_art_id[beat["beat_id"]]
    bg_use = intro_collage_jpg if (beat["beat_id"] == "beat_00_intro" and intro_collage_jpg) else story_bg_map.get(aid, "")
    png_path = os.path.abspath(os.path.join(CARDS_DIR, f"{beat['beat_id']}.png"))
    render_led_wall_card(
        beat,
        png_path,
        bg_image_path=bg_use,
        edition_footer_label=footer_label,
    )
    card_map[beat["beat_id"]] = png_path
    # Also render a dedicated BBC-style Segment Opener card for Beat 1 of every Pink Bulletin / Owl's Box segment!
    if is_show_segment_opener_beat(beat, slot_raw):
      opener_png = os.path.abspath(os.path.join(CARDS_DIR, f"{beat['beat_id']}_opener.png"))
      render_led_wall_card(
          beat,
          opener_png,
          bg_image_path=story_bg_map.get(aid, ""),
          edition_footer_label=footer_label,
          force_bbc_opener=True,
      )
  print(f"[Step 4A] All {len(card_map)} LED cards saved to {CARDS_DIR}.", flush=True)
  return card_map


BLENDER_KEYFRAME_WORKER = r"""
import json
import math
import os
import sys
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
timeline_path = os.path.abspath(argv[0])
cards_dir = os.path.abspath(argv[1])
stills_dir = os.path.abspath(argv[2])

os.makedirs(stills_dir, exist_ok=True)

with open(timeline_path, "r", encoding="utf-8") as f:
    timeline = json.load(f)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.resolution_x = 1080
scene.render.resolution_y = 1920
scene.render.resolution_percentage = 100

force_cycles = (len(argv) > 3 and argv[3] == "CYCLES")
available_engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
if force_cycles:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 2
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 1
else:
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in available_engines else "BLENDER_EEVEE"
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 24

scene.render.image_settings.file_format = "PNG"

world = bpy.data.worlds.new("NewsroomWorld")
scene.world = world
bg_node = world.node_tree.nodes.get("Background")
if bg_node:
    bg_node.inputs[0].default_value = (0.012, 0.020, 0.042, 1.0)
    bg_node.inputs[1].default_value = 0.75

def make_principled_mat(name, color, metallic=0.0, roughness=0.4, emission_color=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name=name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission_color and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat

mat_floor = make_principled_mat("StudioFloor", (0.018, 0.028, 0.055, 1.0), metallic=0.45, roughness=0.18)
mat_wall = make_principled_mat("StudioBackWall", (0.015, 0.025, 0.050, 1.0), metallic=0.2, roughness=0.55)
mat_frame = make_principled_mat("ScreenFrame", (0.07, 0.11, 0.20, 1.0), metallic=0.85, roughness=0.2)
mat_desk_dark = make_principled_mat("DeskBody", (0.03, 0.05, 0.09, 1.0), metallic=0.75, roughness=0.20)
accent_rgb = (0.15, 0.85, 1.0)
theme_json = os.path.join(os.path.dirname(timeline_path), "studio_theme.json")
if os.path.isfile(theme_json):
    try:
        with open(theme_json, "r", encoding="utf-8") as _tf:
            _hx = str(json.load(_tf).get("studio_accent_hex", "")).lstrip("#")
        if len(_hx) == 6:
            accent_rgb = tuple(int(_hx[i:i+2], 16) / 255.0 for i in (0, 2, 4))
    except Exception:
        pass

mat_desk_neon = make_principled_mat("DeskNeon", (0.90, 0.08, 0.14, 1.0), emission_color=(0.95, 0.1, 0.16, 1.0), emission_strength=4.2)
mat_eq_cyan = make_principled_mat("EqCyan", (*accent_rgb, 1.0), emission_color=(*accent_rgb, 1.0), emission_strength=4.6)

bpy.ops.mesh.primitive_plane_add(size=24, location=(0, 0, 0))
bpy.context.active_object.data.materials.append(mat_floor)

bpy.ops.mesh.primitive_plane_add(size=24, location=(0, 3.2, 4.0), rotation=(math.radians(90), 0, 0))
bpy.context.active_object.data.materials.append(mat_wall)

for side_x in (-1.26, 1.26):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(side_x, 2.30, 2.20))
    strip = bpy.context.active_object
    strip.scale = (0.016, 0.03, 2.80)
    strip.data.materials.append(mat_eq_cyan)

bpy.ops.mesh.primitive_cube_add(size=1, location=(0, -0.55, 0.36))
desk = bpy.context.active_object
desk.scale = (3.2, 0.75, 0.72)
desk.data.materials.append(mat_desk_dark)

bpy.ops.mesh.primitive_cube_add(size=1, location=(0, -0.93, 0.70))
desk_neon = bpy.context.active_object
desk_neon.scale = (3.22, 0.03, 0.035)
desk_neon.data.materials.append(mat_desk_neon)

# Expanded LED card projecting to x=[24..1056] and y=[252..1404] (+24px taller utilizing slimmer ticker space)
screen_loc = (0.0, 2.35, 2.20)
screen_scale = (2.47, 2.76, 1.0)

bpy.ops.mesh.primitive_cube_add(size=1, location=(screen_loc[0], screen_loc[1] + 0.04, screen_loc[2]))
bezel = bpy.context.active_object
bezel.scale = (screen_scale[0] + 0.04, 0.06, screen_scale[1] + 0.04)
bezel.data.materials.append(mat_frame)

bpy.ops.mesh.primitive_plane_add(size=1, location=screen_loc, rotation=(math.radians(90), 0, 0))
led_screen = bpy.context.active_object
led_screen.scale = screen_scale

led_mat = bpy.data.materials.new(name="LEDWallMat")
nodes = led_mat.node_tree.nodes
links = led_mat.node_tree.links
nodes.clear()

out_node = nodes.new("ShaderNodeOutputMaterial")
emit_node = nodes.new("ShaderNodeEmission")
emit_node.inputs["Strength"].default_value = 1.18
tex_node = nodes.new("ShaderNodeTexImage")
links.new(tex_node.outputs["Color"], emit_node.inputs["Color"])
links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])
led_screen.data.materials.append(led_mat)

def add_area_light(name, loc, rot_deg, energy, color, size=2.5):
    bpy.ops.object.light_add(type="AREA", location=loc, rotation=tuple(math.radians(a) for a in rot_deg))
    lgt = bpy.context.active_object
    lgt.name = name
    lgt.data.energy = energy
    lgt.data.color = color
    lgt.data.size = size
    return lgt

add_area_light("OverheadKey", (0.0, -1.8, 3.4), (48, 0, 0), 340, (0.85, 0.92, 1.0), size=3.0)
add_area_light("DeskAccent", (0.0, -2.2, 1.2), (75, 0, 0), 190, accent_rgb, size=2.4)

bpy.ops.object.camera_add(location=(0.0, -2.06, 1.90), rotation=(math.radians(89.8), 0, 0))
cam = bpy.context.active_object
scene.camera = cam

CAMERA_PRESETS = {
    "WIDE_STUDIO":          (( 0.00, -2.06, 1.90), (89.8, 0.0,  0.0), 34.5),
    "OVER_SHOULDER_SCREEN": ((-0.02, -2.03, 1.91), (89.8, 0.0, -0.4), 34.7),
    "DESK_MEDIUM":          (( 0.02, -2.03, 1.91), (89.8, 0.0,  0.4), 34.7),
}

from bpy_extras.object_utils import world_to_camera_view

card_rects = {}
beats = timeline["beats"]
for idx, b in enumerate(beats, start=1):
    angle = b.get("camera_angle", "WIDE_STUDIO")
    loc, rot_deg, lens = CAMERA_PRESETS.get(angle, CAMERA_PRESETS["WIDE_STUDIO"])
    cam.location = loc
    cam.rotation_euler = tuple(math.radians(r) for r in rot_deg)
    cam.data.lens = lens
    bpy.context.view_layer.update()

    mat_w = led_screen.matrix_world
    xs, ys = [], []
    for v in led_screen.data.vertices:
        co_2d = world_to_camera_view(scene, cam, mat_w @ v.co)
        xs.append(co_2d.x * scene.render.resolution_x)
        ys.append((1.0 - co_2d.y) * scene.render.resolution_y)
    card_rects[b["beat_id"]] = [
        int(round(min(xs))),
        int(round(min(ys))),
        int(round(max(xs))),
        int(round(max(ys))),
    ]

    card_path = os.path.join(cards_dir, f"{b['beat_id']}.png")
    img = bpy.data.images.load(card_path, check_existing=True)
    tex_node.image = img

    out_png = os.path.join(stills_dir, f"{b['beat_id']}.png")
    scene.render.filepath = out_png
    print(f"[Blender Keyframe {idx}/{len(beats)}] Rendering {b['beat_id']} ({b.get('card_style')})...", flush=True)
    bpy.ops.render.render(write_still=True)

    opener_card = os.path.join(cards_dir, f"{b['beat_id']}_opener.png")
    if os.path.isfile(opener_card):
        tex_node.image = bpy.data.images.load(opener_card, check_existing=True)
        scene.render.filepath = os.path.join(stills_dir, f"{b['beat_id']}_opener.png")
        print(f"[Blender Keyframe {idx}/{len(beats)}] Rendering {b['beat_id']}_opener (BBC Segment Opener)...", flush=True)
        bpy.ops.render.render(write_still=True)

rects_path = os.path.join(os.path.dirname(timeline_path), "beat_rects.json")
with open(rects_path, "w", encoding="utf-8") as rf:
    json.dump(card_rects, rf, indent=2)
"""


def find_blender_executable() -> str:
  env_exe = os.environ.get("BLENDER_EXE", "").strip()
  if env_exe and os.path.isfile(env_exe):
    return env_exe
  exe = shutil.which("blender")
  if exe:
    return exe
  program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
  bf_dir = os.path.join(program_files, "Blender Foundation")
  if os.path.isdir(bf_dir):
    for folder in sorted(os.listdir(bf_dir), reverse=True):
      candidate = os.path.join(bf_dir, folder, "blender.exe")
      if os.path.isfile(candidate):
        return candidate
  raise FileNotFoundError("Blender executable not found.")


def build_transition_frames(
    prev_still_png: str,
    curr_still_png: str,
    flip_dir: str,
    num_frames: int = 12,
    style: str = "3D_FLIP",
) -> list[str]:
  """Generates varied 0.40s broadcast transitions: 3D_FLIP, SLIDE_PUSH, ZOOM_DISSOLVE, or CURTAIN_WIPE."""
  os.makedirs(flip_dir, exist_ok=True)
  im_prev = Image.open(prev_still_png).convert("RGB")
  im_curr = Image.open(curr_still_png).convert("RGB")
  frame_paths = []
  style_u = (style or "3D_FLIP").upper()

  backdrop = Image.new("RGB", (CANVAS_W, CANVAS_H), (10, 18, 36))
  half = max(1, num_frames // 2)

  for f_idx in range(num_frames):
    prog = (f_idx + 1) / num_frames

    if style_u == "SLIDE_PUSH":
      ease = 1.0 - (1.0 - prog) ** 3
      shift = int(round(CANVAS_W * ease))
      canvas = backdrop.copy()
      if shift < CANVAS_W:
        canvas.paste(im_prev.crop((shift, 0, CANVAS_W, CANVAS_H)), (0, 0))
      if shift > 0:
        canvas.paste(im_curr.crop((0, 0, shift, CANVAS_H)), (CANVAS_W - shift, 0))
      seam_x = CANVAS_W - shift
      if 4 < seam_x < CANVAS_W - 4:
        ImageDraw.Draw(canvas).rectangle([seam_x - 3, 252, seam_x + 3, 1404], fill=(245, 180, 35))

    elif style_u == "ZOOM_DISSOLVE":
      ease = 0.5 - 0.5 * math.cos(math.pi * prog)
      sc = 1.0 + 0.024 * ease
      zw, zh = int(CANVAS_W * sc), int(CANVAS_H * sc)
      p_z = im_prev.resize((zw, zh), Image.Resampling.BILINEAR)
      lx, ty = (zw - CANVAS_W) // 2, (zh - CANVAS_H) // 2
      p_crop = p_z.crop((lx, ty, lx + CANVAS_W, ty + CANVAS_H))
      canvas = Image.blend(p_crop, im_curr, ease)

    elif style_u == "CURTAIN_WIPE":
      ease = 1.0 - (1.0 - prog) ** 2.4
      canvas = Image.blend(im_prev, im_curr, ease * 0.35)
      cut_x = 24 + int(round((1056 - 24) * ease))
      if cut_x > 24:
        canvas.paste(im_curr.crop((24, 252, cut_x, 1404)), (24, 252))
      if 28 < cut_x < 1052:
        ImageDraw.Draw(canvas).rectangle([cut_x - 4, 252, cut_x + 3, 1404], fill=(245, 196, 40))

    else:
      # Classic 3D horizontal Y-axis card flip
      if f_idx < half:
        p_half = (f_idx + 1) / half
        angle = p_half * (math.pi * 0.47)
        src = im_prev
      else:
        p_half = (f_idx - half + 1) / max(1, num_frames - half)
        angle = (1.0 - p_half) * (math.pi * 0.47)
        src = im_curr
      shade = max(0.35, math.cos(angle))
      scale_w = max(0.06, math.cos(angle))
      new_w = max(20, int(CANVAS_W * scale_w))
      new_h = max(400, int(CANVAS_H * (1.0 - 0.05 * math.sin(angle))))
      warped = ImageEnhance.Brightness(src.resize((new_w, new_h), Image.Resampling.BILINEAR)).enhance(shade)
      canvas = backdrop.copy()
      paste_x = (CANVAS_W - new_w) // 2
      paste_y = max(0, 828 - (new_h // 2))
      canvas.paste(warped, (paste_x, paste_y))
      ImageDraw.Draw(canvas).rectangle([paste_x, 252, paste_x + new_w, 1404], outline=(245, 180, 35), width=4)

    out_f = os.path.join(flip_dir, f"flip_{f_idx:03d}.png")
    canvas.save(out_f)
    frame_paths.append(out_f)

  return frame_paths


def build_3d_card_flip_frames(
    prev_still_png: str, curr_still_png: str, flip_dir: str, num_frames: int = 12
) -> list[str]:
  return build_transition_frames(prev_still_png, curr_still_png, flip_dir, num_frames=num_frames, style="3D_FLIP")


def render_scroll_text_strip(beat: dict, vw: int, vh: int, out_png: str) -> tuple[int, int]:
  """Renders visual-first 2-3 takeaways (or slim bottom topic strip ONLY on BBC Hero intro)."""
  if is_bbc_news_opener_beat(beat):
    # Slide 1 BBC News Opener stays 100% unobstructed (clear 1-image hero; Slides 2 & 3 dive into details!)
    Image.new("RGBA", (vw, vh + 4), (0, 0, 0, 0)).save(out_png)
    return vh, 0

  is_intro = beat.get("beat_id") == "beat_00_intro"
  if is_intro:
    strip = Image.new("RGBA", (vw, vh + 4), (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(strip)
    intro_strip = str(beat.get("intro_strip_text") or "").strip()
    if intro_strip:
      bar_h = 40
      by1 = vh - bar_h - 6
      s_draw.rounded_rectangle([14, by1, vw - 14, by1 + bar_h], radius=10, fill=(10, 16, 32, 200), outline=(255, 214, 10, 170), width=2)
      f_sz = 21
      f_strip = load_font(f_sz, bold=True, style="body")
      while f_sz > 15 and s_draw.textlength(intro_strip, font=f_strip) > (vw - 52):
        f_sz -= 1
        f_strip = load_font(f_sz, bold=True, style="body")
      sw = s_draw.textlength(intro_strip, font=f_strip)
      s_draw.text((max(24, int((vw - sw) / 2)), by1 + (bar_h - f_sz) // 2 - 1), intro_strip, font=f_strip, fill=(255, 232, 120, 255))
    strip.save(out_png)
    return vh, 0

  _reg_pre = str(beat.get("region", "")).upper()
  _has_widget = (
      beat.get("beat_id") not in ("beat_00_intro", "beat_99_outro")
      and "ASTROLOGY" not in _reg_pre
      and bool(beat.get("weather_grid") or beat.get("visual_stats") or _reg_pre in ("OTT", "ANIME"))
  )
  font_kicker = load_font(32 if _has_widget else 38, bold=True, style="display")
  font_body = load_font(36 if _has_widget else 44, bold=True, style="body")
  line_h = 44 if _has_widget else 56
  item_gap = 7 if _has_widget else 14
  pad_x = 16
  pad_top = 16
  pad_bot = 26
  max_w = vw - (pad_x * 2) - 36

  dummy = Image.new("RGBA", (10, 10))
  d_draw = ImageDraw.Draw(dummy)

  draw_ops: list[tuple[int, int, str, object, tuple]] = []
  y = pad_top

  kicker = str(beat.get("briefing_kicker") or "").strip()
  if kicker:
    for kl in wrap_text(d_draw, kicker, font_kicker, max_w + 26):
      draw_ops.append((pad_x, y, kl, font_kicker, (255, 232, 40, 255)))
      y += 38 if _has_widget else 48
    y += 6 if _has_widget else 12

  for kind, txt in (beat.get("briefing_items") or []):
    wrapped = wrap_text(d_draw, txt, font_body, max_w)
    if not wrapped:
      continue
    spk_palette = {
        "spk:ANANYA": (255, 230, 120, 255),
        "spk:MEERA": (165, 245, 255, 255),
        "spk:NANDINI": (255, 224, 175, 255),
        "spk:SOHINI": (175, 242, 255, 255),
        "spk:SHREYA": (255, 232, 140, 255),
        "spk:KOEL": (165, 245, 255, 255),
        "spk:MOHUA": (245, 205, 255, 255),
        "spk:DIDI": (180, 255, 205, 255),
    }
    if kind in spk_palette:
      col = spk_palette[kind]
      bullet_col = spk_palette[kind]
    else:
      col = (140, 248, 255, 255) if kind == "tip" else (250, 252, 255, 255)
      bullet_col = (255, 214, 10, 255)
    # Standard Arial bullet (•) — zero missing-glyph boxes
    draw_ops.append((pad_x, y, "•", font_body, bullet_col))
    for wl in wrapped:
      draw_ops.append((pad_x + 34, y, wl, font_body, col))
      y += line_h
    y += item_gap

  poll_boxes: list[str] = []
  if beat.get("beat_id") == "beat_99_outro":
    ab_chips = [str(c).strip() for c in (beat.get("screen_bullets") or []) if str(c).strip()][:2]
    if len(ab_chips) == 2 and ab_chips[0].upper().startswith("A:") and ab_chips[1].upper().startswith("B:"):
      poll_boxes = ab_chips
      y += 120

  # Determine lower-half frosted-glass infographic widget (eliminates dead lower-card space!)
  reg_up = str(beat.get("region", "")).upper()
  w_grid = beat.get("weather_grid") or []
  v_stats = [str(s).strip() for s in (beat.get("visual_stats") or []) if str(s).strip()][:4]

  ott_score_str = ""
  if reg_up in ("OTT", "ANIME") and beat.get("beat_id") not in ("beat_00_intro", "beat_99_outro"):
    score_haystack = " ".join(
        v_stats + [str(beat.get("hero_stat", ""))]
        + [str(c) for c in (beat.get("screen_bullets") or [])]
        + [str(beat.get("narration", ""))]
    )
    m_sc = re.search(r"(\d+(?:\.\d+)?)\s*(?:/\s*10|out\s+of\s+10)", score_haystack, re.I)
    if m_sc:
      ott_score_str = m_sc.group(1)

  widget_kind = ""
  widget_h = 0
  if beat.get("beat_id") not in ("beat_00_intro", "beat_99_outro") and "ASTROLOGY" not in reg_up:
    if w_grid:
      widget_kind = "WEATHER_GRID"
      w_rows_cnt = (len(w_grid) + 1) // 2
      row_h_w = 64 if w_rows_cnt <= 3 else 54
      widget_h = 56 + w_rows_cnt * row_h_w + 18
    elif ott_score_str:
      widget_kind = "OTT_RATING"
      widget_h = 264
    elif v_stats:
      widget_kind = "DATA_CARD"
      widget_h = 56 + len(v_stats) * 54 + 18

  content_h = y + pad_bot
  if widget_kind:
    content_h = max(content_h, y + 18 + widget_h + 14)
  total_h = max(vh, content_h)
  strip = Image.new("RGBA", (vw, total_h + 4), (0, 0, 0, 0))
  s_draw = ImageDraw.Draw(strip)
  for tx, ty, txt, fnt, col in draw_ops:
    s_draw.text((tx + 3, ty + 3), txt, font=fnt, fill=(4, 8, 16, 215), stroke_width=4, stroke_fill=(4, 8, 16, 215))
    s_draw.text((tx, ty), txt, font=fnt, fill=col, stroke_width=3, stroke_fill=(5, 9, 18, 255))

  if widget_kind:
    wx1, wx2 = 16, vw - 16
    wy1 = max(y + 14, total_h - widget_h - 14)
    wy2 = wy1 + widget_h
    panel_fill = (10, 16, 32, 214)
    border_col = (255, 214, 10, 235)
    s_draw.rounded_rectangle([wx1, wy1, wx2, wy2], radius=16, fill=panel_fill, outline=border_col, width=3)

    font_whdr = load_font(26, bold=True)
    font_wlbl = load_font(25, bold=True)
    font_wval = load_font(27, bold=True)

    if widget_kind == "WEATHER_GRID":
      s_draw.rounded_rectangle([wx1 + 3, wy1 + 3, wx2 - 3, wy1 + 48], radius=13, fill=(14, 72, 128, 235))
      s_draw.text((wx1 + 20, wy1 + 11), "LIVE TEMPERATURES  •  MIN (NIGHT) / MAX (DAY)", font=font_whdr, fill=(255, 232, 95, 255))
      w_rows_cnt = (len(w_grid) + 1) // 2
      row_h_w = 64 if w_rows_cnt <= 3 else 54
      col_w_w = (wx2 - wx1 - 36) // 2
      for wi, w_item in enumerate(w_grid[:8]):
        r_i, c_i = divmod(wi, 2)
        cx1 = wx1 + 12 + c_i * (col_w_w + 12)
        cy1 = wy1 + 58 + r_i * row_h_w
        cy2 = cy1 + row_h_w - 8
        s_draw.rounded_rectangle([cx1, cy1, cx1 + col_w_w, cy2], radius=10, fill=(18, 30, 56, 225), outline=(90, 185, 255, 160), width=2)
        city_txt = str(w_item.get("city", "")).upper()
        min_txt = str(w_item.get("min_c", "--"))
        max_txt = str(w_item.get("max_c", "--"))
        ty_c = cy1 + max(6, (row_h_w - 36) // 2)
        s_draw.text((cx1 + 14, ty_c), city_txt, font=font_wlbl, fill=(248, 250, 255, 255))
        temp_right = f"{min_txt} / {max_txt}"
        tw_r = s_draw.textlength(temp_right, font=font_wval)
        s_draw.text((cx1 + col_w_w - int(tw_r) - 14, ty_c - 1), min_txt, font=font_wval, fill=(135, 240, 255, 255))
        mw_min = s_draw.textlength(min_txt + " ", font=font_wval)
        s_draw.text((cx1 + col_w_w - int(tw_r) - 14 + int(mw_min), ty_c - 1), f"/ {max_txt}", font=font_wval, fill=(255, 218, 90, 255))

    elif widget_kind == "OTT_RATING":
      # Left: Giant Rating Score + 5 Gleaming Golden Stars
      left_w = 308
      s_draw.rounded_rectangle([wx1 + 14, wy1 + 14, wx1 + 14 + left_w, wy2 - 14], radius=14, fill=(44, 14, 58, 235), outline=(255, 214, 10, 220), width=2)
      f_big = load_font(86, bold=True)
      f_ten = load_font(38, bold=True)
      w_big = s_draw.textlength(ott_score_str, font=f_big)
      w_ten = s_draw.textlength("/10", font=f_ten)
      sx_num = wx1 + 14 + max(12, int((left_w - (w_big + w_ten + 4)) / 2))
      s_draw.text((sx_num, wy1 + 36), ott_score_str, font=f_big, fill=(255, 226, 55, 255))
      s_draw.text((sx_num + int(w_big) + 4, wy1 + 78), "/10", font=f_ten, fill=(225, 235, 250, 255))

      score_5 = max(0.0, min(5.0, float(ott_score_str) / 2.0))
      st_y = wy1 + 178
      st_x0 = wx1 + 14 + (left_w - 4 * 50) // 2
      for si in range(5):
        scx = st_x0 + si * 50
        pts = []
        for pi in range(10):
          ang = math.radians(-90 + pi * 36)
          rr = 20 if pi % 2 == 0 else 9
          pts.append((scx + math.cos(ang) * rr, st_y + math.sin(ang) * rr))
        st_fill = (255, 218, 40, 255) if (si + 0.5) <= score_5 else (95, 100, 120, 220)
        s_draw.polygon(pts, fill=st_fill)

      # Right: Platform, Audio & Verdict rows
      rx1 = wx1 + 14 + left_w + 16
      rx2 = wx2 - 14
      detail_rows = [r for r in v_stats if not r.upper().startswith("RATING:")][:3]
      if not detail_rows:
        chips_fb = [str(c).strip() for c in (beat.get("screen_bullets") or []) if str(c).strip() and "/10" not in str(c)]
        detail_rows = [
            f"PLATFORM: {chips_fb[0] if chips_fb else 'OTT STREAMING'}",
            f"CATEGORY: {str(beat.get('category', 'REVIEW')).upper()}",
            f"VERDICT: {str(beat.get('hero_stat', 'WORTH A WATCH')).upper()}",
        ]
      row_step = (widget_h - 32) // max(1, len(detail_rows))
      for di, drow in enumerate(detail_rows):
        ry1 = wy1 + 16 + di * row_step
        ry2 = ry1 + row_step - 10
        s_draw.rounded_rectangle([rx1, ry1, rx2, ry2], radius=10, fill=(20, 26, 52, 225), outline=(140, 175, 240, 140), width=2)
        if ":" in drow:
          lbl, val = drow.split(":", 1)
          lbl, val = lbl.strip().upper(), val.strip()
        else:
          lbl, val = "INFO", drow.strip()
        s_draw.text((rx1 + 14, ry1 + 10), lbl, font=load_font(20, bold=True), fill=(255, 224, 90, 255))
        max_rw = rx2 - rx1 - 28
        rv_sz = 27
        rv_font = font_wval
        while rv_sz > 19 and s_draw.textlength(val, font=rv_font) > max_rw:
          rv_sz -= 1
          rv_font = load_font(rv_sz, bold=True)
        if s_draw.textlength(val, font=rv_font) > max_rw:
          while len(val) > 8 and s_draw.textlength(val + "...", font=rv_font) > max_rw:
            val = val[:-1]
          val = val.rstrip() + "..."
        s_draw.text((rx1 + 14, ry1 + 34), val, font=rv_font, fill=(250, 252, 255, 255))

    elif widget_kind == "DATA_CARD":
      hdr_map = {
          "SPORTS_OTT": ("MATCH SCORECARD & KEY STATS", (22, 62, 148, 235)),
          "TRAVEL": ("HOW TO REACH FROM KOLKATA", (12, 92, 108, 235)),
          "MARKETS": ("DALAL STREET KEY LEVELS", (12, 96, 64, 235)),
          "BULLION": ("KOLKATA GOLD & SILVER DESK", (132, 74, 12, 235)),
          "LADIES_GYM": ("LADIES GYM FORM & PLAN", (152, 24, 68, 235)),
          "EATING_HABITS": ("SMART BENGALI HOME EATING", (22, 104, 72, 235)),
      }
      hdr_txt, hdr_bg = hdr_map.get(reg_up, ("KEY DETAILS AT A GLANCE", (32, 46, 86, 235)))
      s_draw.rounded_rectangle([wx1 + 3, wy1 + 3, wx2 - 3, wy1 + 48], radius=13, fill=hdr_bg)
      s_draw.text((wx1 + 20, wy1 + 11), hdr_txt, font=font_whdr, fill=(255, 234, 95, 255))
      for di, drow in enumerate(v_stats[:4]):
        ry1 = wy1 + 58 + di * 54
        ry2 = ry1 + 46
        s_draw.rounded_rectangle([wx1 + 14, ry1, wx2 - 14, ry2], radius=10, fill=(18, 28, 52, 225), outline=(120, 175, 235, 140), width=2)
        if ":" in drow:
          lbl, val = drow.split(":", 1)
          lbl, val = lbl.strip().upper(), val.strip()
        else:
          lbl, val = "DETAIL", drow.strip()
        lbl_sz = 25
        lbl_font = font_wlbl
        while lbl_sz > 18 and s_draw.textlength(lbl, font=lbl_font) > 261:
          lbl_sz -= 1
          lbl_font = load_font(lbl_sz, bold=True)
        lbl_w = max(210, min(285, int(s_draw.textlength(lbl, font=lbl_font)) + 28))
        s_draw.rounded_rectangle([wx1 + 16, ry1 + 2, wx1 + 16 + lbl_w, ry2 - 2], radius=8, fill=(32, 46, 84, 240))
        s_draw.text((wx1 + 28, ry1 + (46 - lbl_sz) // 2 - 1), lbl, font=lbl_font, fill=(255, 224, 90, 255))
        vx = wx1 + 16 + lbl_w + 16
        max_vw = (wx2 - 26) - vx
        val_font = font_wval
        v_sz = 27
        while v_sz > 20 and s_draw.textlength(val, font=val_font) > max_vw:
          v_sz -= 1
          val_font = load_font(v_sz, bold=True)
        if s_draw.textlength(val, font=val_font) > max_vw:
          while len(val) > 10 and s_draw.textlength(val + "...", font=val_font) > max_vw:
            val = val[:-1]
          val = val.rstrip() + "..."
        s_draw.text((vx, ry1 + (46 - v_sz) // 2 - 1), val, font=val_font, fill=(250, 252, 255, 255))

  if poll_boxes:
    box_y1 = max(pad_top + 20, y - 108)
    box_y2 = box_y1 + 92
    half_w = (vw - 44) // 2
    font_poll = load_font(30, bold=True)
    styles = [
        ((158, 22, 86, 235), (255, 224, 110, 255)),
        ((24, 52, 118, 235), (165, 248, 255, 255)),
    ]
    for p_idx, p_txt in enumerate(poll_boxes):
      bx1 = 16 + p_idx * (half_w + 12)
      bx2 = bx1 + half_w
      bg_c, fg_c = styles[p_idx]
      s_draw.rounded_rectangle([bx1, box_y1, bx2, box_y2], radius=14, fill=bg_c, outline=(255, 218, 95, 255), width=3)
      plines = wrap_text(s_draw, p_txt.upper(), font_poll, half_w - 24)[:2]
      py = box_y1 + (14 if len(plines) == 2 else 28)
      for pl in plines:
        pw = s_draw.textlength(pl, font=font_poll)
        s_draw.text((bx1 + max(10, int((half_w - pw) / 2)), py), pl, font=font_poll, fill=fg_c)
        py += 34

  intro_strip = str(beat.get("intro_strip_text") or "").strip()
  if is_intro and intro_strip:
    bar_h = 42
    by1 = max(content_h + 6, vh - bar_h - 10)
    if by1 + bar_h <= total_h:
      s_draw.rounded_rectangle([14, by1, vw - 14, by1 + bar_h], radius=10, fill=(10, 16, 32, 205), outline=(255, 214, 10, 160), width=2)
      f_sz = 22
      f_strip = load_font(f_sz, bold=True)
      while f_sz > 15 and s_draw.textlength(intro_strip, font=f_strip) > (vw - 52):
        f_sz -= 1
        f_strip = load_font(f_sz, bold=True)
      sw = s_draw.textlength(intro_strip, font=f_strip)
      s_draw.text((max(24, int((vw - sw) / 2)), by1 + (bar_h - f_sz) // 2 - 1), intro_strip, font=f_strip, fill=(255, 232, 120, 255))

  strip.save(out_png)
  max_scroll = max(0, content_h - vh)
  return total_h, max_scroll


def compute_viewport_rect(card_rect: list[int]) -> tuple[int, int, int, int]:
  cx1, cy1, cx2, cy2 = card_rect
  cw = max(200, cx2 - cx1)
  ch = max(200, cy2 - cy1)
  vx1 = max(20, cx1 + int(cw * ((VIEW_X1 + 10) / CARD_W)))
  vy1 = max(20, cy1 + int(ch * ((VIEW_Y1 + 8) / CARD_H)))
  vx2 = min(CANVAS_W - 20, cx1 + int(cw * ((VIEW_X2 - 8) / CARD_W)))
  vy2 = min(CANVAS_H - 20, cy1 + int(ch * ((VIEW_Y2 - 8) / CARD_H)))
  vw = max(100, ((vx2 - vx1) // 2) * 2)
  vh = max(80, ((vy2 - vy1) // 2) * 2)
  return vx1, vy1, vw, vh


def animate_beat_clip_ffmpeg(
    still_png: str,
    beat: dict,
    card_rect: list[int],
    duration_sec: float,
    out_mp4: str,
    zoom_direction: int = 1,
    prev_end_still_png: str = "",
    opener_still_png: str = "",
    transition_style: str = "3D_FLIP",
    motion_idx: int = 0,
) -> str:
  dur = max(0.5, float(duration_sec))
  vx1, vy1, vw, vh = compute_viewport_rect(card_rect)

  scroll_png = out_mp4 + "_scroll.png"
  _, max_scroll = render_scroll_text_strip(beat, vw, vh, scroll_png)

  # Build a soft vertical edge-fade mask so scrolling lines glide smoothly instead of clipping mid-letter
  mask_png = out_mp4 + "_mask.png"
  mask_im = Image.new("L", (vw, vh), 255)
  if max_scroll > 0:
    m_draw = ImageDraw.Draw(mask_im)
    fade_top, fade_bot = 18, 24
    for my in range(fade_top):
      m_draw.line([(0, my), (vw, my)], fill=int(255 * (my / max(1, fade_top))))
    for my in range(fade_bot):
      m_draw.line([(0, vh - 1 - my), (vw, vh - 1 - my)], fill=int(255 * (my / max(1, fade_bot))))
  mask_im.save(mask_png)

  # Bake initial (y=0) and final (y=max_scroll) stills so 3D card flips show text seamlessly with zero pop-in
  im_base = Image.open(still_png).convert("RGB")
  im_scroll = Image.open(scroll_png).convert("RGBA")

  start_still = out_mp4 + "_start.png"
  im_start = im_base.copy()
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
  else:
    end_still = start_still

  use_seg_opener = bool(opener_still_png and os.path.isfile(opener_still_png) and dur > 5.0)
  first_target_still = opener_still_png if use_seg_opener else start_still

  flip_dur = 0.0
  flip_mp4 = ""
  if prev_end_still_png and os.path.isfile(prev_end_still_png) and dur > 1.2:
    flip_frames_cnt = 12  # 0.40s @ 30fps
    flip_dur = flip_frames_cnt / OUTPUT_FPS
    flip_dir = out_mp4 + "_flip_frames"
    build_transition_frames(
        prev_end_still_png, first_target_still, flip_dir, num_frames=flip_frames_cnt, style=transition_style
    )
    flip_mp4 = out_mp4 + "_flip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(OUTPUT_FPS),
            "-i", os.path.join(flip_dir, "flip_%03d.png"),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p", flip_mp4,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

  opener_mp4 = ""
  mid_flip_mp4 = ""
  opener_dur = 0.0
  mid_flip_dur = 0.0
  if use_seg_opener:
    opener_dur = min(3.0, max(1.8, (dur - flip_dur) * 0.22))
    opener_mp4 = out_mp4 + "_opener.mp4"
    op_fx = (
        f"scale=w='trunc({CANVAS_W}*(1+0.012*t/{opener_dur:.3f})/2)*2':"
        f"h='trunc({CANVAS_H}*(1+0.012*t/{opener_dur:.3f})/2)*2':eval=frame,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})/2:(ih-{CANVAS_H})/2"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loop", "1", "-framerate", str(OUTPUT_FPS),
            "-t", f"{opener_dur:.3f}", "-i", opener_still_png, "-vf", op_fx,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p", opener_mp4,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    mid_frames = 10  # 0.33s snappy 3D flip into detail/widget card
    mid_flip_dur = mid_frames / OUTPUT_FPS
    mid_dir = out_mp4 + "_midflip_frames"
    build_3d_card_flip_frames(opener_still_png, start_still, mid_dir, num_frames=mid_frames)
    mid_flip_mp4 = out_mp4 + "_midflip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(OUTPUT_FPS),
            "-i", os.path.join(mid_dir, "flip_%03d.png"),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p", mid_flip_mp4,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

  hold_dur = max(0.4, dur - flip_dur - opener_dur - mid_flip_dur)
  # 4 varied subtle broadcast camera motions (zoom-in, zoom-out, pan-right, pan-left) keeping all 4 frame borders visible
  m_mode = motion_idx % 4
  if m_mode == 0:
    scale_expr = f"1+0.014*t/{hold_dur:.3f}"
    post_fx = (
        f"scale=w='trunc({CANVAS_W}*({scale_expr})/2)*2':"
        f"h='trunc({CANVAS_H}*({scale_expr})/2)*2':eval=frame,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})/2:(ih-{CANVAS_H})/2"
    )
  elif m_mode == 1:
    scale_expr = f"1.014-0.014*t/{hold_dur:.3f}"
    post_fx = (
        f"scale=w='trunc({CANVAS_W}*({scale_expr})/2)*2':"
        f"h='trunc({CANVAS_H}*({scale_expr})/2)*2':eval=frame,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})/2:(ih-{CANVAS_H})/2"
    )
  elif m_mode == 2:
    post_fx = (
        f"scale=1098:1952,"
        f"crop={CANVAS_W}:{CANVAS_H}:x='(iw-{CANVAS_W})*min(1\\,t/{hold_dur:.3f})':y='(ih-{CANVAS_H})/2'"
    )
  else:
    post_fx = (
        f"scale=1098:1952,"
        f"crop={CANVAS_W}:{CANVAS_H}:x='(iw-{CANVAS_W})*(1-min(1\\,t/{hold_dur:.3f}))':y='(ih-{CANVAS_H})/2'"
    )

  has_prefix_parts = bool(flip_mp4 or opener_mp4)
  hold_mp4 = out_mp4 + "_hold.mp4" if has_prefix_parts else out_mp4
  if max_scroll > 0:
    # Fit screen first (~1.4s hold), then smoothly scroll up with feathered edges, then pause at bottom (~1.1s)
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
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p", hold_mp4,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
  else:
    subprocess.run(
        [
            "ffmpeg", "-y", "-loop", "1", "-framerate", str(OUTPUT_FPS),
            "-t", f"{hold_dur:.3f}", "-i", start_still, "-vf", post_fx,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p", hold_mp4,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

  if has_prefix_parts:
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

  print("Step 4A: Generating 3-style mobile LED cards...")
  generate_all_led_cards(timeline)

  stills_dir = os.path.abspath(BEAT_RENDERS_DIR)
  clips_dir = os.path.abspath(BEAT_CLIPS_DIR)
  for d in (stills_dir, clips_dir):
    if os.path.isdir(d):
      shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)

  worker_py = os.path.abspath(os.path.join("build", "_blender_keyframe_worker.py"))
  with open(worker_py, "w", encoding="utf-8") as f:
    f.write(BLENDER_KEYFRAME_WORKER)

  blender_exe = find_blender_executable()
  print(f"Step 4B: Rendering {len(timeline['beats'])} 3D keyframes in Blender (OpenGL backend)...")
  base_args = [
      "--background", "--python", worker_py, "--",
      os.path.abspath(TIMELINE_JSON), os.path.abspath(CARDS_DIR), stills_dir,
  ]
  try:
    subprocess.run([blender_exe, "--gpu-backend", "opengl", *base_args], check=True)
  except subprocess.CalledProcessError:
    print("[Step 4B] OpenGL/EEVEE failed on this GPU; retrying with GPU-free Cycles CPU...", flush=True)
    subprocess.run([blender_exe, *base_args, "CYCLES"], check=True)

  rects_path = os.path.join("build", "beat_rects.json")
  beat_rects = {}
  if os.path.isfile(rects_path):
    with open(rects_path, "r", encoding="utf-8") as rf:
      beat_rects = json.load(rf)
  default_rect = [24, 252, 1056, 1404]
  transition_cycle = ("3D_FLIP", "SLIDE_PUSH", "ZOOM_DISSOLVE", "CURTAIN_WIPE")

  beats_list = timeline["beats"]
  print(f"Step 4C: Generating {len(beats_list)} 30fps studio motion clips with varied transitions & motion...", flush=True)
  clip_paths = []
  prev_end_still = ""
  for idx, b in enumerate(beats_list):
    t_clip = time.perf_counter()
    still_png = os.path.join(stills_dir, f"{b['beat_id']}.png")
    opener_still = os.path.join(stills_dir, f"{b['beat_id']}_opener.png")
    clip_mp4 = os.path.join(clips_dir, f"{b['beat_id']}.mp4")
    rect = beat_rects.get(b["beat_id"], default_rect)
    t_style = transition_cycle[idx % len(transition_cycle)]
    print(
        f"[Step 4C | Clip {idx + 1}/{len(beats_list)}] Animating {b['beat_id']} ({b['duration_sec']:.2f}s, fx={t_style})...",
        flush=True,
    )
    prev_end_still = animate_beat_clip_ffmpeg(
        still_png,
        b,
        rect,
        b["duration_sec"],
        clip_mp4,
        zoom_direction=(1 if idx % 2 == 0 else -1),
        prev_end_still_png=prev_end_still,
        opener_still_png=(opener_still if os.path.isfile(opener_still) else ""),
        transition_style=t_style,
        motion_idx=idx,
    )
    print(
        f"[Step 4C | Clip {idx + 1}/{len(beats_list)}] OK: {b['beat_id']} rendered in {time.perf_counter() - t_clip:.1f}s",
        flush=True,
    )
    clip_paths.append(clip_mp4)

  print(f"[Step 4C] Stitching {len(clip_paths)} clips into {RAW_STUDIO_MP4}...", flush=True)
  concat_list = os.path.join("build", "concat_studio.txt")
  with open(concat_list, "w", encoding="utf-8") as cf:
    for clip_mp4 in clip_paths:
      cf.write(f"file '{clip_mp4.replace(chr(92), '/')}'\n")

  subprocess.run(
      [
          "ffmpeg", "-y", "-f", "concat", "-safe", "0",
          "-i", concat_list, "-c", "copy", os.path.abspath(RAW_STUDIO_MP4),
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=True,
  )
  print(f"\n3D Newsroom raw render saved to: {RAW_STUDIO_MP4}", flush=True)


if __name__ == "__main__":
  run_newsroom_render()