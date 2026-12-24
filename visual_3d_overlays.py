from datetime import datetime, timedelta, timezone
import hashlib
import math
import os
import random
import re
from typing import Optional
from urllib.parse import quote

_IST = timezone(timedelta(hours=5, minutes=30))

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import requests

try:
  import cv2
  CV2_AVAILABLE = True
except Exception:
  cv2 = None
  CV2_AVAILABLE = False

CANVAS_W = 1080
CANVAS_H = 1920

ICONS_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icons_3d")
_ICON_MEM_CACHE: dict[tuple[str, int], Image.Image] = {}
_FACE_CASCADES: list = []
_HTTP = requests.Session()

# Verified Microsoft Fluent 3D Emoji paths: key -> (Folder Name, file_slug, has_default_skin_subdir)
FLUENT_3D_CATALOG: dict[str, tuple[str, str, bool]] = {
    # Expressive 3D Faces
    "face_grimace": ("Grimacing face", "grimacing_face", False),
    "face_money": ("Money-mouth face", "money-mouth_face", False),
    "face_cool": ("Smiling face with sunglasses", "smiling_face_with_sunglasses", False),
    "face_star": ("Star-struck", "star-struck", False),
    "face_angry": ("Enraged face", "enraged_face", False),
    "face_thinking": ("Thinking face", "thinking_face", False),
    "face_tense": ("Angry face", "angry_face", False),
    "face_shocked": ("Face with open mouth", "face_with_open_mouth", False),
    "face_scream": ("Face screaming in fear", "face_screaming_in_fear", False),
    "face_weary": ("Weary face", "weary_face", False),
    "face_anxious": ("Anxious face with sweat", "anxious_face_with_sweat", False),
    "face_party": ("Partying face", "partying_face", False),
    "face_mindblown": ("Exploding head", "exploding_head", False),
    "face_cold": ("Cold face", "cold_face", False),
    "face_hot": ("Hot face", "hot_face", False),
    "face_love": ("Smiling face with hearts", "smiling_face_with_hearts", False),
    "face_yummy": ("Face savoring food", "face_savoring_food", False),
    "face_winking_tongue": ("Winking face with tongue", "winking_face_with_tongue", False),
    "face_smirk": ("Smirking face", "smirking_face", False),
    # Expressive 3D Objects & Symbols
    "chart_down": ("Chart decreasing", "chart_decreasing", False),
    "chart_up": ("Chart increasing", "chart_increasing", False),
    "bulb": ("Light bulb", "light_bulb", False),
    "gem": ("Gem stone", "gem_stone", False),
    "excl_red": ("Red exclamation mark", "red_exclamation_mark", False),
    "quest_red": ("Red question mark", "red_question_mark", False),
    "siren": ("Police car light", "police_car_light", False),
    "shield": ("Shield", "shield", False),
    "scales": ("Balance scale", "balance_scale", False),
    "prohibited": ("Prohibited", "prohibited", False),
    "plane": ("Airplane", "airplane", False),
    "train": ("High-speed train", "high-speed_train", False),
    "ship": ("Ship", "ship", False),
    "sos": ("SOS button", "sos_button", False),
    "cricket": ("Cricket game", "cricket_game", False),
    "trophy": ("Trophy", "trophy", False),
    "fire": ("Fire", "fire", False),
    "robot": ("Robot", "robot", False),
    "bolt": ("High voltage", "high_voltage", False),
    "snowflake": ("Snowflake", "snowflake", False),
    "cloud_rain": ("Cloud with rain", "cloud_with_rain", False),
    "sun": ("Sun", "sun", False),
    "candle": ("Candle", "candle", False),
    "folded_hands": ("Folded hands", "folded_hands", True),
    "sparkles": ("Sparkles", "sparkles", False),
    "popcorn": ("Popcorn", "popcorn", False),
    "star": ("Star", "star", False),
    "pot_food": ("Pot of food", "pot_of_food", False),
    "warning": ("Warning", "warning", False),
    # Indian & Global Festival 3D Objects
    "fest_santa": ("Santa Claus", "santa_claus", True),
    "fest_xmas_tree": ("Christmas tree", "christmas_tree", False),
    "fest_gift": ("Wrapped gift", "wrapped_gift", False),
    "fest_bell": ("Bell", "bell", False),
    "fest_popper": ("Party popper", "party_popper", False),
    "fest_fireworks": ("Fireworks", "fireworks", False),
    "fest_diya": ("Diya lamp", "diya_lamp", False),
    "fest_hibiscus": ("Hibiscus", "hibiscus", False),
    "fest_lotus": ("Lotus", "lotus", False),
    "fest_crescent": ("Crescent moon", "crescent_moon", False),
    "fest_lantern": ("Red paper lantern", "red_paper_lantern", False),
    "fest_kite": ("Kite", "kite", False),
    "fest_palette": ("Artist palette", "artist_palette", False),
    "fest_books": ("Books", "books", False),
    "fest_ribbon": ("Ribbon", "ribbon", False),
}

VALID_PRESETS = {
    "MONEY_IDEA", "PROFIT", "LOSS", "BULLION_GOLD", "BORDER_MILITARY", "COURT_BAN_LEGAL",
    "TRAVEL_DISRUPT", "MARITIME_CRISIS", "SPORTS_COLLAPSE", "SPORTS_WIN", "TECH_AI",
    "WEATHER_COLD", "WEATHER_RAIN", "WEATHER_HOT", "TRAGEDY_SOLEMN", "ANGER_QUESTIONS",
    "CHEEKY_SNUB", "FOOD_CULINARY", "OTT_CINEMA", "BEAUTY_GLOW", "URGENT_ALERT",
}

VALID_ARROW_STYLES = {
    "LOOP_SWOOP", "ARC_EDITORIAL", "ELBOW_HUD", "DOTTED_ROUTE", "DOUBLE_CHEVRON", "SKETCH_MARKER",
}


# =============================================================================
# 1. OPENCV FACE DETECTION & NEGATIVE-SPACE SALIENCY ENGINE
# =============================================================================
def _get_face_cascades() -> list:
  global _FACE_CASCADES
  if _FACE_CASCADES or not CV2_AVAILABLE:
    return _FACE_CASCADES
  base = getattr(cv2.data, "haarcascades", "")
  for fn in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
    fp = os.path.join(base, fn)
    if os.path.isfile(fp):
      cc = cv2.CascadeClassifier(fp)
      if not cc.empty():
        _FACE_CASCADES.append(cc)
  return _FACE_CASCADES


def detect_face_and_saliency_boxes(img_rgb: Image.Image) -> list[tuple[int, int, int, int]]:
  """Detects faces/heads on a 1080x1920 RGB image via OpenCV Haar cascades (expanded slightly for hair & chin)."""
  iw, ih = img_rgb.size
  boxes: list[tuple[int, int, int, int]] = []
  cascades = _get_face_cascades()
  if cascades and CV2_AVAILABLE:
    tw = 360
    sc = iw / float(tw)
    th = max(1, int(round(ih / sc)))
    small = img_rgb.convert("L").resize((tw, th), Image.Resampling.BILINEAR)
    gray_np = np.asarray(small, dtype=np.uint8)
    for cc in cascades:
      dets = cc.detectMultiScale(gray_np, scaleFactor=1.12, minNeighbors=4, minSize=(36, 36))
      if len(dets) > 0:
        for (fx, fy, fw, fh) in dets:
          # Pad upward for forehead/hair and downward for mouth/chin clearance
          x1 = max(0, int((fx - fw * 0.14) * sc))
          y1 = max(0, int((fy - fh * 0.24) * sc))
          x2 = min(iw, int((fx + fw * 1.14) * sc))
          y2 = min(ih, int((fy + fh * 1.18) * sc))
          boxes.append((x1, y1, x2, y2))
        break
  return boxes


def _edge_complexity_map(img_rgb: Image.Image, sw: int = 135, sh: int = 240) -> np.ndarray:
  gray = img_rgb.convert("L").resize((sw, sh), Image.Resampling.BILINEAR)
  return np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=np.float32)


def _rect_overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 10) -> bool:
  return not (a[2] + pad <= b[0] or a[0] - pad >= b[2] or a[3] + pad <= b[1] or a[1] - pad >= b[3])


def _overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
  ox = max(0, min(a[2], b[2]) - max(a[0], b[0]))
  oy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
  return ox * oy


def pick_best_headline_zone(
    bg_rgb: Image.Image,
    face_boxes: list[tuple[int, int, int, int]],
    preferred_zone: str = "TOP_WIDE",
    has_lower_content: bool = True,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> tuple[str, int, int, int]:
  """
  Picks the cleanest non-face headline slot: returns (zone_name, start_x, start_y, max_w).
  Honors Gemini's `preferred_zone` whenever it doesn't collide with a detected face; otherwise auto-shifts!
  """
  sw, sh = 135, 240
  sx, sy = canvas_w / float(sw), canvas_h / float(sh)
  edge_arr = _edge_complexity_map(bg_rgb, sw, sh)

  # Candidate slots: (zone_key, x, y, max_w, approx_h) — NEVER right-aligned!
  slot_defs = [
      ("TOP_WIDE", 44, 296, canvas_w - 44 - 118, 225),
      ("TOP_LEFT", 44, 296, 560, 235),
      ("MID_LEFT", 44, 620, 520, 230),
      ("CHIN_SHOULDER_BAND", 44, 710, canvas_w - 44 - 122, 210),
  ]
  if not has_lower_content:
    slot_defs.append(("LOWER_OPEN", 44, 980, canvas_w - 44 - 122, 220))

  pref_u = str(preferred_zone or "TOP_WIDE").upper()
  best_choice = ("TOP_WIDE", 44, 296, canvas_w - 44 - 118)
  best_cost = 1e12

  for z_key, x, y, mw, ah in slot_defs:
    rect = (x, y, x + mw, y + ah)
    gx1, gy1 = max(0, int(x / sx)), max(0, int(y / sy))
    gx2, gy2 = min(sw, max(gx1 + 1, int((x + mw) / sx))), min(sh, max(gy1 + 1, int((y + ah) / sy)))
    edge_cost = float(np.mean(edge_arr[gy1:gy2, gx1:gx2]))
    # Massive penalty if headline touches detected eyes/face!
    face_pen = 0.0
    for fb in face_boxes:
      ov = _overlap_area(rect, fb)
      if ov > 0:
        fb_area = max(1, (fb[2] - fb[0]) * (fb[3] - fb[1]))
        face_pen += 500.0 * (ov / float(fb_area)) + 140.0
    pref_bonus = -14.0 if z_key == pref_u else 0.0
    top_natural_bias = -6.0 if z_key == "TOP_WIDE" else 0.0
    cost = edge_cost + face_pen + pref_bonus + top_natural_bias
    if cost < best_cost:
      best_cost = cost
      best_choice = (z_key, x, y, mw)

  return best_choice


def pick_best_slab_rect(
    bg_rgb: Image.Image,
    face_boxes: list[tuple[int, int, int, int]],
    forbidden_boxes: list[tuple[int, int, int, int]],
    slab_w: int,
    slab_h: int,
    preferred_band: str = "AUTO",
    stage_idx: int = 0,
    seed: int = 0,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> tuple[int, int]:
  """
  Finds the cleanest blank-space (x, y) for a detail takeaway slab or widget:
  - Hard ceiling at y + slab_h <= 1315 (65px+ clean air above 2-line ASS subtitles!)
  - Strictly avoids headline, top HUD/3-stack notifications, right Reels rail & detected faces!
  - Varies placement organically across calm pockets (upper sky, mid-open, lower-safe).
  """
  sw, sh = 135, 240
  sx, sy = canvas_w / float(sw), canvas_h / float(sh)
  edge_arr = _edge_complexity_map(bg_rgb, sw, sh)

  min_y = 310
  max_y = max(min_y, 1315 - slab_h)
  max_x = max(44, (canvas_w - 118) - slab_w)
  pref_u = str(preferred_band or "AUTO").upper()

  rng = random.Random(seed + stage_idx * 97)
  best_pt = (44, max_y)
  best_cost = 1e12

  step_y = 38
  x_cands = [44] if max_x <= 64 else [44, min(max_x, 44 + (max_x - 44) // 2), max_x]
  for y in range(min_y, max_y + 1, step_y):
    for x in x_cands:
      rect = (x, y, x + slab_w, y + slab_h)
      if any(_rect_overlaps(rect, fb, pad=14) for fb in forbidden_boxes):
        continue
      gx1, gy1 = max(0, int(x / sx)), max(0, int(y / sy))
      gx2, gy2 = min(sw, max(gx1 + 1, int((x + slab_w) / sx))), min(sh, max(gy1 + 1, int((y + slab_h) / sy)))
      cost = float(np.mean(edge_arr[gy1:gy2, gx1:gx2]))

      for fbox in face_boxes:
        ov = _overlap_area(rect, fbox)
        if ov > 0:
          f_area = max(1, (fbox[2] - fbox[0]) * (fbox[3] - fbox[1]))
          cost += 420.0 * (ov / float(f_area)) + 120.0

      # Honor Gemini's preferred band gently (while allowing stage-to-stage variety)
      if pref_u == "UPPER_SKY" and y < 740:
        cost -= 12.0
      elif pref_u == "LOWER_SAFE" and y >= 920:
        cost -= 10.0
      elif pref_u == "MID_LEFT" and 540 <= y <= 940 and x <= 60:
        cost -= 12.0
      elif pref_u == "ALTERNATE_ZONES":
        want_upper = (stage_idx % 2 == 0)
        if (want_upper and y < 780) or (not want_upper and y >= 860):
          cost -= 10.0

      cost += rng.uniform(0.0, 6.0)
      if cost < best_cost:
        best_cost = cost
        best_pt = (x, y)

  return best_pt


def can_place_left_headline(img_rgb: Image.Image) -> bool:
  """Permits LEFT intro title ONLY when left side has zero detected faces AND calm open space."""
  faces = detect_face_and_saliency_boxes(img_rgb)
  left_rect = (40, 520, 490, 1080)
  if any(_rect_overlaps(left_rect, fb, pad=16) for fb in faces):
    return False
  small = img_rgb.convert("L").resize((180, 320), Image.Resampling.BILINEAR)
  arr = np.asarray(small.filter(ImageFilter.FIND_EDGES), dtype=np.float32)
  left_energy = float(np.mean(arr[95:210, 8:76]))
  right_energy = float(np.mean(arr[70:225, 96:172]))
  return (left_energy < 22.0) and (right_energy > left_energy * 1.38)


def is_image_right_heavy(img_rgb: Image.Image) -> bool:
  return can_place_left_headline(img_rgb)


# =============================================================================
# 2. GLOSSY FLUENT 3D ICON & METALLIC RUPEE COIN ENGINE
# =============================================================================
def _add_soft_drop_shadow(rgba_img: Image.Image, offset: tuple[int, int] = (6, 12), blur: int = 12, alpha: int = 135) -> Image.Image:
  w, h = rgba_img.size
  pad = blur * 2 + max(abs(offset[0]), abs(offset[1]))
  out = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
  sh = Image.new("RGBA", out.size, (0, 0, 0, 0))
  a_ch = rgba_img.getchannel("A")
  sh_fill = Image.new("RGBA", (w, h), (4, 8, 18, alpha))
  sh_mask = a_ch.point(lambda p: int(p * (alpha / 255.0)))
  sh.paste(sh_fill, (pad + offset[0], pad + offset[1]), sh_mask)
  out = Image.alpha_composite(out, sh.filter(ImageFilter.GaussianBlur(blur)))
  out.alpha_composite(rgba_img, (pad, pad))
  return out


def _load_bold_font(size: int):
  fonts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
  for p in (
      r"C:\Windows\Fonts\segoeuib.ttf",
      os.path.join(fonts_dir, "Manrope-ExtraBold.ttf"),
      os.path.join(fonts_dir, "Montserrat-ExtraBold.ttf"),
      r"C:\Windows\Fonts\arialbd.ttf",
  ):
    if os.path.isfile(p):
      return ImageFont.truetype(p, size)
  return ImageFont.load_default()


def _render_glossy_sphere_fallback(size: int, top_rgb: tuple[int, int, int], bot_rgb: tuple[int, int, int], glyph: str = "!") -> Image.Image:
  ss = size * 2
  yy, xx = np.mgrid[0:ss, 0:ss].astype(np.float32)
  cx, cy, rad = ss * 0.5, ss * 0.5, ss * 0.44
  dx, dy = (xx - cx) / rad, (yy - cy) / rad
  r2 = dx * dx + dy * dy
  inside = r2 <= 1.0
  nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
  ndotl = np.clip(-0.38 * dx - 0.45 * dy + 0.81 * nz, 0.0, 1.0)
  spec = np.power(np.clip(-0.22 * dx - 0.34 * dy + 0.91 * nz, 0.0, 1.0), 18.0) * 150.0
  rim = np.power(np.clip(1.0 - nz, 0.0, 1.0), 3.0) * 45.0
  arr = np.zeros((ss, ss, 4), dtype=np.uint8)
  for ci in range(3):
    base = bot_rgb[ci] + (top_rgb[ci] - bot_rgb[ci]) * (0.28 + 0.72 * ndotl)
    arr[:, :, ci] = np.clip(base + spec + rim, 0, 255).astype(np.uint8)
  edge_aa = np.clip((1.0 - np.sqrt(r2)) * 28.0, 0.0, 1.0)
  arr[:, :, 3] = np.where(inside, (edge_aa * 255.0).astype(np.uint8), 0)
  orb = Image.fromarray(arr, mode="RGBA")
  if glyph:
    d = ImageDraw.Draw(orb)
    fnt = _load_bold_font(int(ss * 0.52))
    bb = d.textbbox((0, 0), glyph, font=fnt)
    tx, ty = (ss - (bb[2] - bb[0])) // 2 - bb[0], (ss - (bb[3] - bb[1])) // 2 - bb[1]
    d.text((tx + 3, ty + 6), glyph, font=fnt, fill=(8, 12, 24, 130))
    d.text((tx, ty), glyph, font=fnt, fill=(255, 252, 244, 255))
  return _add_soft_drop_shadow(orb.resize((size, size), Image.Resampling.LANCZOS))


def fetch_fluent_3d_icon(key: str, size: int = 200) -> Image.Image:
  cache_k = (key, size)
  if cache_k in _ICON_MEM_CACHE:
    return _ICON_MEM_CACHE[cache_k]

  os.makedirs(ICONS_CACHE_DIR, exist_ok=True)
  local_png = os.path.join(ICONS_CACHE_DIR, f"{key}.png")

  if not (os.path.isfile(local_png) and os.path.getsize(local_png) > 1500):
    spec = FLUENT_3D_CATALOG.get(key)
    if spec:
      folder, slug, has_def = spec
      enc_folder = quote(folder)
      rel_paths = (
          [f"{enc_folder}/Default/3D/{slug}_3d_default.png", f"{enc_folder}/3D/{slug}_3d.png"]
          if has_def
          else [f"{enc_folder}/3D/{slug}_3d.png", f"{enc_folder}/Default/3D/{slug}_3d_default.png"]
      )
      bases = (
          "https://raw.githubusercontent.com/microsoft/fluentui-emoji/main/assets/",
          "https://cdn.jsdelivr.net/gh/microsoft/fluentui-emoji@main/assets/",
      )
      for base_u in bases:
        saved = False
        for rp in rel_paths:
          try:
            r = _HTTP.get(base_u + rp, timeout=(4, 8))
            if r.status_code == 200 and len(r.content) > 1500 and r.content[:4] == b"\x89PNG":
              with open(local_png, "wb") as f:
                f.write(r.content)
              saved = True
              break
          except Exception:
            continue
        if saved:
          break

  if os.path.isfile(local_png) and os.path.getsize(local_png) > 1500:
    try:
      raw = Image.open(local_png).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
      final_im = _add_soft_drop_shadow(raw, offset=(5, 10), blur=11, alpha=130)
      _ICON_MEM_CACHE[cache_k] = final_im
      return final_im
    except Exception:
      pass

  fb = _render_glossy_sphere_fallback(size, (255, 228, 120), (228, 158, 28), glyph="★")
  _ICON_MEM_CACHE[cache_k] = fb
  return fb


def render_glossy_rupee_coin(palette: str = "GOLD", size: int = 136) -> Image.Image:
  cache_k = (f"coin_{palette}", size)
  if cache_k in _ICON_MEM_CACHE:
    return _ICON_MEM_CACHE[cache_k]

  pal_map = {
      "GOLD": ((255, 244, 168), (224, 152, 18), (146, 88, 8), (255, 252, 225)),
      "GREEN": ((156, 255, 198), (16, 174, 86), (8, 92, 46), (235, 255, 242)),
      "RED": ((255, 150, 162), (214, 24, 48), (118, 12, 26), (255, 238, 242)),
  }
  top_c, bot_c, rim_c, ink_c = pal_map.get(palette.upper(), pal_map["GOLD"])

  ss = size * 2
  yy, xx = np.mgrid[0:ss, 0:ss].astype(np.float32)
  cx, cy, rad = ss * 0.5, ss * 0.5, ss * 0.45
  dx, dy = (xx - cx) / rad, (yy - cy) / rad
  r = np.sqrt(dx * dx + dy * dy)
  inside = r <= 1.0
  nz = np.sqrt(np.clip(1.0 - r * r, 0.0, 1.0))

  diag_sheen = np.exp(-((dx + dy + 0.35) / 0.48) ** 2) * 58.0
  spec_spot = np.power(np.clip(-0.35 * dx - 0.45 * dy + 0.82 * nz, 0.0, 1.0), 14.0) * 115.0
  ring_groove = (r > 0.78) & (r < 0.88)

  arr = np.zeros((ss, ss, 4), dtype=np.uint8)
  for ci in range(3):
    ch = bot_c[ci] + (top_c[ci] - bot_c[ci]) * (0.25 + 0.75 * nz) + diag_sheen + spec_spot
    ch = np.where(ring_groove, ch * 0.82 + rim_c[ci] * 0.18, ch)
    ch = np.where(r >= 0.88, ch * 0.72 + top_c[ci] * 0.28, ch)
    arr[:, :, ci] = np.clip(ch, 0, 255).astype(np.uint8)
  aa = np.clip((1.0 - r) * 32.0, 0.0, 1.0)
  arr[:, :, 3] = np.where(inside, (aa * 255.0).astype(np.uint8), 0)

  coin = Image.fromarray(arr, mode="RGBA")
  d = ImageDraw.Draw(coin)
  fnt = _load_bold_font(int(ss * 0.52))
  bb = d.textbbox((0, 0), "₹", font=fnt)
  tx, ty = (ss - (bb[2] - bb[0])) // 2 - bb[0], (ss - (bb[3] - bb[1])) // 2 - bb[1] - 4
  d.text((tx + 4, ty + 6), "₹", font=fnt, fill=(*rim_c, 185))
  d.text((tx, ty), "₹", font=fnt, fill=(*ink_c, 255))

  out = _add_soft_drop_shadow(coin.resize((size, size), Image.Resampling.LANCZOS), offset=(4, 9), blur=10, alpha=135)
  _ICON_MEM_CACHE[cache_k] = out
  return out


def parse_hex_rgb(hex_str: str, fallback: tuple[int, int, int] = (255, 214, 78)) -> tuple[int, int, int]:
  s = str(hex_str or "").strip().lstrip("#")
  if len(s) == 6 and all(c in "0123456789abcdefABCDEF" for c in s):
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
  return fallback


# =============================================================================
# 3. 6 MODERN PROGRESSIVE DRAW-ON VECTOR ARROW STYLES (NO STUBBY BLOCK ARROWS!)
# =============================================================================
def _sample_cubic_bezier(p0, p1, p2, p3, n: int = 36) -> list[tuple[float, float]]:
  pts = []
  for i in range(n + 1):
    t = i / float(n)
    mt = 1.0 - t
    x = (mt ** 3) * p0[0] + 3 * (mt ** 2) * t * p1[0] + 3 * mt * (t ** 2) * p2[0] + (t ** 3) * p3[0]
    y = (mt ** 3) * p0[1] + 3 * (mt ** 2) * t * p1[1] + 3 * mt * (t ** 2) * p2[1] + (t ** 3) * p3[1]
    pts.append((x, y))
  return pts


def _sample_quad_bezier(p0, p1, p2, n: int = 32) -> list[tuple[float, float]]:
  pts = []
  for i in range(n + 1):
    t = i / float(n)
    mt = 1.0 - t
    x = (mt ** 2) * p0[0] + 2 * mt * t * p1[0] + (t ** 2) * p2[0]
    y = (mt ** 2) * p0[1] + 2 * mt * t * p1[1] + (t ** 2) * p2[1]
    pts.append((x, y))
  return pts


def pick_arrow_style_for_situation(preset_key: str, slot_u: str = "MORNING", seed: int = 0) -> str:
  k = str(preset_key or "").upper()
  if slot_u in ("PINK_BULLETIN", "OWLS_BOX"):
    return "SKETCH_MARKER" if (seed % 2 == 0) else "LOOP_SWOOP"
  if k in ("LOSS", "PROFIT", "MONEY_IDEA", "BULLION_GOLD", "TECH_AI", "COURT_BAN_LEGAL"):
    return "ELBOW_HUD" if (seed % 2 == 0) else "DOUBLE_CHEVRON"
  if k in ("TRAVEL_DISRUPT", "WEATHER_COLD", "WEATHER_RAIN", "WEATHER_HOT", "MARITIME_CRISIS"):
    return "DOTTED_ROUTE"
  if k in ("BORDER_MILITARY", "SPORTS_WIN", "SPORTS_COLLAPSE"):
    return "LOOP_SWOOP" if (seed % 2 == 0) else "ARC_EDITORIAL"
  return ["LOOP_SWOOP", "ARC_EDITORIAL", "ELBOW_HUD", "DOUBLE_CHEVRON"][seed % 4]


def build_arrow_geometry(
    target_box: tuple[int, int, int, int],
    point_up: bool,
    face_boxes: list[tuple[int, int, int, int]],
    style: str = "LOOP_SWOOP",
    color_rgb: tuple[int, int, int] = (255, 214, 78),
) -> dict:
  """Plans tail -> tip Bezier path cleanly outside every detected face box."""
  tx1, ty1, tx2, ty2 = target_box
  st = str(style or "LOOP_SWOOP").upper()
  if st not in VALID_ARROW_STYLES:
    st = "LOOP_SWOOP"

  # Pick side (left vs right) furthest from any detected face
  tip_y = (ty2 + 16) if point_up else (ty1 - 16)
  left_tip_x = max(72, min(420, tx1 + int((tx2 - tx1) * 0.24)))
  right_tip_x = max(460, min(840, tx1 + int((tx2 - tx1) * 0.72)))

  def _face_dist(px: float, py: float) -> float:
    if not face_boxes:
      return 999.0
    return min(math.hypot(px - (fb[0] + fb[2]) * 0.5, py - (fb[1] + fb[3]) * 0.5) for fb in face_boxes)

  use_left = _face_dist(left_tip_x, tip_y + (120 if point_up else -120)) >= _face_dist(right_tip_x, tip_y + (120 if point_up else -120))
  tip_x = left_tip_x if use_left else right_tip_x
  side_dir = -1.0 if use_left else 1.0

  if point_up:
    tail_y = min(1210, tip_y + 215)
    tail_x = max(76, min(860, tip_x + int(side_dir * 95)))
  else:
    tail_y = max(295, tip_y - 205)
    tail_x = max(76, min(860, tip_x + int(side_dir * 95)))

  # Build polyline path per style
  if st == "LOOP_SWOOP":
    # Swooping loop-de-loop curve matching user's sketched modern editorial arrow!
    mid_x = tail_x - side_dir * 26
    mid_y = (tail_y + tip_y) * 0.52
    loop_r = 34.0
    p_tail = (float(tail_x), float(tail_y))
    p_entry = (mid_x + side_dir * loop_r * 0.4, mid_y + (26 if point_up else -26))
    p_top_l = (mid_x - side_dir * loop_r * 1.15, mid_y - (18 if point_up else -18))
    p_cross = (mid_x + side_dir * loop_r * 0.85, mid_y - (4 if point_up else -4))
    p_tip = (float(tip_x), float(tip_y))
    pts = (
        _sample_quad_bezier(p_tail, (tail_x - side_dir * 55, (tail_y + mid_y) * 0.5), p_entry, 14)
        + _sample_cubic_bezier(p_entry, (mid_x + side_dir * 56, mid_y - (44 if point_up else -44)), p_top_l, p_cross, 20)[1:]
        + _sample_quad_bezier(p_cross, (tip_x - side_dir * 42, (mid_y + tip_y) * 0.5), p_tip, 14)[1:]
    )
  elif st == "ELBOW_HUD":
    elbow_x = tail_x
    elbow_y = tip_y + (58 if point_up else -58)
    pts = []
    for k in range(18):
      t = k / 17.0
      pts.append((tail_x + (elbow_x - tail_x) * t, tail_y + (elbow_y - tail_y) * t))
    for k in range(1, 18):
      t = k / 17.0
      pts.append((elbow_x + (tip_x - elbow_x) * t, elbow_y + (tip_y - elbow_y) * t))
  else:
    # Smooth expressive Bezier arc for ARC_EDITORIAL, DOTTED_ROUTE, DOUBLE_CHEVRON, SKETCH_MARKER
    ctrl_x = (tail_x + tip_x) * 0.5 - side_dir * 96
    ctrl_y = (tail_y + tip_y) * 0.5
    pts = _sample_quad_bezier((float(tail_x), float(tail_y)), (ctrl_x, ctrl_y), (float(tip_x), float(tip_y)), 36)

  return {
      "style": st,
      "pts": pts,
      "color": color_rgb,
      "point_up": point_up,
  }


def draw_animated_vector_arrow(
    frame_rgba: Image.Image,
    geom: dict,
    t_norm: float,
    alpha_01: float = 1.0,
) -> None:
  """Draws a crisp anti-aliased modern vector arrow progressively from tail to tip with subtle pulse."""
  if not geom or alpha_01 <= 0.02:
    return
  pts = geom.get("pts") or []
  if len(pts) < 4:
    return
  st = geom.get("style", "LOOP_SWOOP")
  col = geom.get("color", (255, 214, 78))

  # Draw-on over first 22% of visible window; gentle breathing nudge while held
  draw_p = min(1.0, max(0.06, t_norm / 0.22))
  n_vis = max(2, int(round(len(pts) * draw_p)))
  vis_pts = pts[:n_vis]

  pulse = math.sin(t_norm * 5.0 * math.pi)
  nudge_y = int(6 * pulse) if draw_p >= 0.99 else 0
  shifted = [(p[0], p[1] + nudge_y) for p in vis_pts]

  ov = Image.new("RGBA", frame_rgba.size, (0, 0, 0, 0))
  d = ImageDraw.Draw(ov)

  sh_a = int(130 * alpha_01)
  glow_a = int(95 * alpha_01)
  main_a = int(248 * alpha_01)
  core_a = int(215 * alpha_01)

  if st == "DOUBLE_CHEVRON":
    # Sleek glowing double chevron pointers pulsing smoothly along the arc
    tip = shifted[-1]
    prev = shifted[-min(len(shifted), 4)]
    ang = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
    for ci, back in enumerate((0.0, 28.0)):
      cx = tip[0] - math.cos(ang) * (back - 7.0 * pulse)
      cy = tip[1] - math.sin(ang) * (back - 7.0 * pulse)
      ca = int(main_a * (1.0 if ci == 0 else 0.72))
      for side in (-1.0, 1.0):
        wa = ang + math.pi + side * 0.62
        p_w = (cx + math.cos(wa) * 34, cy + math.sin(wa) * 34)
        d.line([(cx + 3, cy + 5), (p_w[0] + 3, p_w[1] + 5)], fill=(4, 8, 18, int(ca * 0.55)), width=12, joint="curve")
        d.line([(cx, cy), p_w], fill=(*col, ca), width=9, joint="curve")
        d.line([(cx, cy), p_w], fill=(255, 252, 236, int(ca * 0.85)), width=3, joint="curve")
    frame_rgba.alpha_composite(ov)
    return

  if st == "DOTTED_ROUTE":
    # Animated marching dots along the curve + crisp arrowhead
    phase_off = int(t_norm * 18) % 3
    for pi, (px, py) in enumerate(shifted[:-2]):
      if (pi + phase_off) % 3 == 0:
        d.ellipse([px - 6, py - 4, px + 8, py + 10], fill=(4, 8, 18, sh_a))
        d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(*col, main_a))
  else:
    # Dark cast shadow + luminous glow + smooth white-hot core stroke
    sh_pts = [(x + 4, y + 6) for x, y in shifted]
    d.line(sh_pts, fill=(4, 8, 18, sh_a), width=14, joint="curve")
    d.line(shifted, fill=(*col, glow_a), width=16, joint="curve")
    d.line(shifted, fill=(*col, main_a), width=8, joint="curve")
    d.line(shifted, fill=(255, 252, 238, core_a), width=3, joint="curve")
    if st == "SKETCH_MARKER":
      off_pts = [(x + 3, y - 3) for x, y in shifted]
      d.line(off_pts, fill=(*col, int(main_a * 0.55)), width=4, joint="curve")
    if st == "ELBOW_HUD":
      ox, oy = shifted[0]
      pr = int(12 + 5 * abs(pulse))
      d.ellipse([ox - pr, oy - pr, ox + pr, oy + pr], outline=(*col, int(main_a * 0.6)), width=3)
      d.ellipse([ox - 7, oy - 7, ox + 7, oy + 7], fill=(255, 252, 238, main_a))

  # Crisp open V-chevron arrowhead aligned cleanly to the curve's tangent
  if len(shifted) >= 2:
    tip = shifted[-1]
    prev = shifted[-min(len(shifted), 4)]
    ang = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
    head_len = 30.0
    wings = []
    for side in (-1.0, 1.0):
      wa = ang + math.pi + side * 0.56
      wings.append((tip[0] + math.cos(wa) * head_len, tip[1] + math.sin(wa) * head_len))
    for w_pt in wings:
      d.line([(tip[0] + 4, tip[1] + 6), (w_pt[0] + 4, w_pt[1] + 6)], fill=(4, 8, 18, sh_a), width=12, joint="curve")
      d.line([tip, w_pt], fill=(*col, main_a), width=8, joint="curve")
      d.line([tip, w_pt], fill=(255, 252, 238, core_a), width=3, joint="curve")

  frame_rgba.alpha_composite(ov)


# Backward-compatible wrappers (so legacy callers never break)
def render_3d_slanted_arrow(point_up: bool = True, size: int = 148) -> dict:
  return {"point_up": point_up, "size": size, "style": "LOOP_SWOOP"}


def composite_slanted_arrow_on_frame(
    frame_rgba: Image.Image,
    arrow_img,
    target_box: tuple[int, int, int, int],
    point_up: bool,
    t_norm: float,
    alpha_01: float = 1.0,
    face_boxes: Optional[list[tuple[int, int, int, int]]] = None,
    color_rgb: tuple[int, int, int] = (255, 214, 78),
) -> None:
  st = arrow_img.get("style", "LOOP_SWOOP") if isinstance(arrow_img, dict) else "LOOP_SWOOP"
  geom = build_arrow_geometry(target_box, point_up, face_boxes or [], style=st, color_rgb=color_rgb)
  draw_animated_vector_arrow(frame_rgba, geom, t_norm, alpha_01=alpha_01)


# =============================================================================
# 4. 16-SCENARIO CLASSIFIER + 10x KINETIC 3D EMOTICONS WITH MICRO-PARTICLES
# =============================================================================
def classify_3d_situation(
    title_txt: str,
    section_label: str = "",
    narration: str = "",
    region: str = "",
    slot_u: str = "MORNING",
    override_preset: str = "",
) -> tuple[str, str]:
  """Honors Gemini's `override_preset` when valid; falls back to accurate 16-scenario classifier."""
  sfx_by_preset = {
      "CHEEKY_SNUB": "disappointed", "SPORTS_COLLAPSE": "disappointed", "SPORTS_WIN": "cheer",
      "BULLION_GOLD": "coin", "LOSS": "alert", "PROFIT": "coin", "MONEY_IDEA": "coin",
      "TRAGEDY_SOLEMN": "heartbeat", "TRAVEL_DISRUPT": "screech", "MARITIME_CRISIS": "heartbeat",
      "BORDER_MILITARY": "wardrum", "COURT_BAN_LEGAL": "slam", "ANGER_QUESTIONS": "gasp",
      "TECH_AI": "interface", "WEATHER_RAIN": "rain", "WEATHER_HOT": "wind", "WEATHER_COLD": "wind",
      "FOOD_CULINARY": "cooking", "OTT_CINEMA": "sparkle", "BEAUTY_GLOW": "sparkle", "URGENT_ALERT": "slam",
  }
  ov_u = str(override_preset or "").strip().upper()
  if ov_u in VALID_PRESETS:
    return ov_u, sfx_by_preset.get(ov_u, "slam")

  reg = str(region or "").upper()
  hl = str(title_txt or "")
  sec_clean = str(section_label or "")
  narr_clean = re.sub(r"\b(?:follow\s+)?the\s+ai\s+newsroom\b", "", str(narration or "")[:320], flags=re.I)
  blob = f"{hl} {sec_clean} {narr_clean}"

  if ":P" in hl.upper() or re.search(r"\b(snub|snubs|snubbed|troll|trolled|roast)\b", hl, re.I):
    return "CHEEKY_SNUB", "disappointed"

  is_sports = (
      reg == "SPORTS_OTT"
      or bool(re.search(r"\b(cricket|ipl|wpl|kkr|rcb|csk|bcci|icc|odi|t20|test\s+match|wicket|century|innings|cuttack|barabati|eden\s+gardens|stokes|kohli|rohit|bumrah|gill|mandhana|mohun\s+bagan|east\s+bengal|isl|derby|football|chess|gukesh)\b", blob, re.I))
  )
  if is_sports:
    if re.search(r"\b(collapse|collapsed|all\s+out|defeat|lost|thrashing|shock|crash\s+out|slump|bowled\s+out|duck|disappoint)\b", blob, re.I):
      return "SPORTS_COLLAPSE", "disappointed"
    return "SPORTS_WIN", "cheer"

  if reg == "BULLION" or re.search(r"\b(gold\s+rate|gold,\s*silver|silver\s+rate|platinum|diamond|bullion|jewellery|24k|22k|gold\s+window|gold\s+surges)\b", blob, re.I):
    return "BULLION_GOLD", "coin"

  is_money = (
      reg == "MARKETS"
      or bool(re.search(r"\b(dalal\s+street|nifty|sensex|markets?|share\s+market|stock\s+market|stocks?|rupee|crore|lakh|sip|mutual\s+fund|budget|salary|income|profit|loss|fine|penalty|scam|looted|fraud|tax|bill|fare|price)\b|₹", blob, re.I))
  )
  if is_money:
    if re.search(r"\b(lower|closes?\s+lower|down|slip|slips|slipped|red|fall|falls|fell|drop|drops|crash|bleeds?|loss|losses|deficit|penalty|fine|scam|looted|fraud|tax\s+hike|avoid|dip)\b", blob, re.I):
      return "LOSS", "alert"
    if re.search(r"\b(higher|closes?\s+higher|rally|surge|jump|gain|gainers|bull|record\s+high|profit|profits|buy\s+on\s+dips|up\s+\d|green)\b", blob, re.I):
      return "PROFIT", "coin"
    return "MONEY_IDEA", "coin"

  if re.search(r"\b(bus\s+crash|lives\s+lost|death\s+toll|passes?\s+away|passed\s+away|died\s+at|obituary|funeral|mourns?|fatal|tragedy|miners?\s+trapped|bodies\s+recovered)\b", blob, re.I):
    return "TRAGEDY_SOLEMN", "heartbeat"

  if re.search(r"\b(flights?\s+cancel|cancelled|airport|fog\s+grounds|indigo|air\s+india|dgca|runway|metro\s+halt|train\s+cancel|freight\s+suspended|stranded)\b", blob, re.I):
    return "TRAVEL_DISRUPT", "screech"

  if re.search(r"\b(tanker|tankers|oil\s+ship|vessel|strait\s+of\s+hormuz|missing\s+at\s+sea|maritime|naval|cargo\s+ship)\b", blob, re.I):
    return "MARITIME_CRISIS", "heartbeat"

  if re.search(r"\b(bunkers?|benapole|border|bsf|bgb|troops|army|military|airstrike|missile|war|invasion|shelling|ceasefire|security\s+alert)\b", blob, re.I):
    return "BORDER_MILITARY", "wardrum"

  if re.search(r"\b(banned|ban\b|supreme\s+court|high\s+court|verdict|jailed|prison|jail\s+term|law\b|bill\s+passed|arrested|summoned|legal|probe|court\s+order)\b", blob, re.I):
    return "COURT_BAN_LEGAL", "slam"

  if (
      "?!" in hl
      or re.search(r"\b(no\s+answers?|who\s+is\s+to\s+blame|outrage|fury|protest|burning|scandal|accountability|murdered|justice\?|actually\?)\b", blob, re.I)
      or ("?" in hl and re.search(r"\b(fail|wrong|trap|poison|burns|shut|crisis|why)\b", blob, re.I))
  ):
    return "ANGER_QUESTIONS", "gasp"

  if re.search(r"\b(chatgpt|openai|nvidia|meta\s+glasses|smart\s+glasses|artificial\s+intelligence|\bai\b|cyber|apk|upi\s+scam|chip|tech|isro|spacex|rocket|software|data\s+risk)\b", blob, re.I):
    return "TECH_AI", "interface"

  if reg == "WEATHER" or re.search(r"\b(weather|chill|cold\s+wave|fog|mist|rain|monsoon|cyclone|heatwave|temperature|°c)\b", blob, re.I):
    if re.search(r"\b(rain|storm|cyclone|monsoon|shower|flood)\b", blob, re.I):
      return "WEATHER_RAIN", "rain"
    if re.search(r"\b(heatwave|scorching|hot|summer\s+heat)\b", blob, re.I):
      return "WEATHER_HOT", "wind"
    return "WEATHER_COLD", "wind"

  if reg in ("CULINARY", "EATING_HABITS") or re.search(r"\b(dinner|kitchen|recipe|roll|khichuri|pulao|soup|food|eating|nutrition|snack)\b", blob, re.I):
    return "FOOD_CULINARY", "cooking"

  if reg in ("OTT", "ANIME") or re.search(r"\b(ott|cinema|anime|film|movie|web\s+series|netflix|hoichoi|prime\s+video|rating|/10)\b", blob, re.I):
    return "OTT_CINEMA", "sparkle"

  if reg in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "SELFIE", "ASTROLOGY", "WOMEN_WINS", "REMEDY", "LADIES_GYM") or slot_u in ("PINK_BULLETIN", "OWLS_BOX"):
    return "BEAUTY_GLOW", "sparkle"

  return "URGENT_ALERT", "slam"


def find_safe_icon_spots(
    bg_rgb: Image.Image,
    forbidden_boxes: list[tuple[int, int, int, int]],
    icon_w: int,
    icon_h: int,
    count: int = 1,
    seed: int = 0,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
    face_boxes: Optional[list[tuple[int, int, int, int]]] = None,
) -> list[tuple[int, int]]:
  """Finds calm blank-space coordinates strictly avoiding HUD, text, subtitles, Reels buttons & OpenCV faces."""
  sw, sh = 135, 240
  sx, sy = canvas_w / float(sw), canvas_h / float(sh)
  edge_arr = _edge_complexity_map(bg_rgb, sw, sh)
  detected_faces = list(face_boxes) if face_boxes is not None else detect_face_and_saliency_boxes(bg_rgb)

  hard_blocks = list(forbidden_boxes) + detected_faces + [
      (0, 0, canvas_w, 252),
      (0, 1275, canvas_w, canvas_h),
      (210, 1140, 870, 1300),
      (928, 0, canvas_w, canvas_h),
      (0, 0, 24, canvas_h),
  ]
  soft_center_face = (320, 410, 760, 890)

  rng = random.Random(seed)
  candidates: list[tuple[float, int, int]] = []
  max_x = max(32, 924 - icon_w)
  max_y = max(258, 1270 - icon_h)

  for y in range(256, max_y + 1, 48):
    for x in range(28, max_x + 1, 44):
      cand_box = (x, y, x + icon_w, y + icon_h)
      if any(_rect_overlaps(cand_box, fb, pad=10) for fb in hard_blocks):
        continue
      gx1, gy1 = max(0, int(x / sx)), max(0, int(y / sy))
      gx2, gy2 = min(sw, max(gx1 + 1, int((x + icon_w) / sx))), min(sh, max(gy1 + 1, int((y + icon_h) / sy)))
      score = float(np.mean(edge_arr[gy1:gy2, gx1:gx2]))
      if not detected_faces and _rect_overlaps(cand_box, soft_center_face, pad=0):
        score += 80.0
      candidates.append((score + rng.uniform(0.0, 12.0), x, y))

  candidates.sort(key=lambda item: item[0])
  picked: list[tuple[int, int]] = []
  picked_boxes: list[tuple[int, int, int, int]] = []

  for score, cx, cy in candidates:
    if count > 1 and len(picked) >= 4 and score > 90.0:
      break
    cbox = (cx, cy, cx + icon_w, cy + icon_h)
    if any(_rect_overlaps(cbox, pb, pad=18) for pb in picked_boxes):
      continue
    picked.append((cx, cy))
    picked_boxes.append(cbox)
    if len(picked) >= count:
      break

  return picked


def build_preset_3d_assets(
    preset_key: str,
    bg_rgb: Image.Image,
    forbidden_boxes: list[tuple[int, int, int, int]],
    seed: int = 0,
    face_boxes: Optional[list[tuple[int, int, int, int]]] = None,
    kinetic_level: str = "MAX_10X",
) -> dict:
  rng = random.Random(seed)
  key = str(preset_key or "URGENT_ALERT").upper()
  kin = str(kinetic_level or "MAX_10X").upper()

  if key == "ANGER_QUESTIONS":
    ex_lg = fetch_fluent_3d_icon("excl_red", 168)
    qu_lg = fetch_fluent_3d_icon("quest_red", 168)
    f_ang = fetch_fluent_3d_icon("face_angry", 162)
    f_thk = fetch_fluent_3d_icon("face_thinking", 162)
    spots = find_safe_icon_spots(bg_rgb, forbidden_boxes, icon_w=178, icon_h=178, count=7, seed=seed, face_boxes=face_boxes)
    items = []
    for idx, (sx, sy) in enumerate(spots):
      if idx == 0:
        sp, knd = f_ang, "EXCL"
      elif idx == 1:
        sp, knd = f_thk, "QUES"
      elif idx % 2 == 0:
        sp, knd = ex_lg, "EXCL"
      else:
        sp, knd = qu_lg, "QUES"
      rot = rng.uniform(-16.0, 16.0)
      items.append({
          "kind": knd,
          "img": sp.rotate(rot, resample=Image.Resampling.BICUBIC, expand=True),
          "x": sx, "y": sy, "delay": round(idx * 0.055, 3),
      })
    return {"preset": key, "kinetic": kin, "scatter_items": items}

  if key == "MONEY_IDEA":
    coin = render_glossy_rupee_coin("GOLD", 126)
    sprites = [coin, coin, coin, fetch_fluent_3d_icon("face_cool", 142), fetch_fluent_3d_icon("bulb", 130)]
    cw, ch = 316, 230
  elif key == "PROFIT":
    coin = render_glossy_rupee_coin("GREEN", 126)
    sprites = [coin, coin, coin, fetch_fluent_3d_icon("face_money", 146), fetch_fluent_3d_icon("chart_up", 132)]
    cw, ch = 316, 240
  elif key == "LOSS":
    coin = render_glossy_rupee_coin("RED", 126)
    sprites = [coin, coin, coin, fetch_fluent_3d_icon("face_grimace", 146), fetch_fluent_3d_icon("chart_down", 132)]
    cw, ch = 316, 240
  elif key == "BULLION_GOLD":
    sprites = [render_glossy_rupee_coin("GOLD", 134), fetch_fluent_3d_icon("gem", 164), fetch_fluent_3d_icon("face_star", 148)]
    cw, ch = 296, 228
  elif key == "BORDER_MILITARY":
    sprites = [fetch_fluent_3d_icon("siren", 180), fetch_fluent_3d_icon("shield", 162), fetch_fluent_3d_icon("face_tense", 146)]
    cw, ch = 300, 228
  elif key == "COURT_BAN_LEGAL":
    sprites = [fetch_fluent_3d_icon("scales", 180), fetch_fluent_3d_icon("prohibited", 160), fetch_fluent_3d_icon("face_shocked", 146)]
    cw, ch = 300, 228
  elif key == "TRAVEL_DISRUPT":
    sprites = [fetch_fluent_3d_icon("plane", 178), fetch_fluent_3d_icon("prohibited", 150), fetch_fluent_3d_icon("face_weary", 150)]
    cw, ch = 300, 228
  elif key == "MARITIME_CRISIS":
    sprites = [fetch_fluent_3d_icon("ship", 180), fetch_fluent_3d_icon("sos", 150), fetch_fluent_3d_icon("face_anxious", 150)]
    cw, ch = 300, 228
  elif key == "SPORTS_COLLAPSE":
    sprites = [fetch_fluent_3d_icon("cricket", 184), fetch_fluent_3d_icon("face_scream", 164)]
    cw, ch = 282, 224
  elif key == "SPORTS_WIN":
    sprites = [fetch_fluent_3d_icon("trophy", 184), fetch_fluent_3d_icon("fire", 148), fetch_fluent_3d_icon("face_party", 152)]
    cw, ch = 300, 228
  elif key == "TECH_AI":
    sprites = [fetch_fluent_3d_icon("robot", 178), fetch_fluent_3d_icon("bolt", 150), fetch_fluent_3d_icon("face_mindblown", 152)]
    cw, ch = 300, 228
  elif key == "WEATHER_COLD":
    sprites = [fetch_fluent_3d_icon("face_cold", 180), fetch_fluent_3d_icon("snowflake", 162), fetch_fluent_3d_icon("snowflake", 64)]
    cw, ch = 280, 224
  elif key == "WEATHER_RAIN":
    sprites = [fetch_fluent_3d_icon("cloud_rain", 188), fetch_fluent_3d_icon("face_weary", 152)]
    cw, ch = 278, 224
  elif key == "WEATHER_HOT":
    sprites = [fetch_fluent_3d_icon("face_hot", 180), fetch_fluent_3d_icon("sun", 162)]
    cw, ch = 278, 224
  elif key == "TRAGEDY_SOLEMN":
    sprites = [fetch_fluent_3d_icon("candle", 180), fetch_fluent_3d_icon("folded_hands", 160)]
    cw, ch = 268, 222
    kin = "SERENE"
  elif key == "CHEEKY_SNUB":
    sprites = [fetch_fluent_3d_icon("face_winking_tongue", 182), fetch_fluent_3d_icon("face_smirk", 152)]
    cw, ch = 274, 218
  elif key == "FOOD_CULINARY":
    sprites = [fetch_fluent_3d_icon("pot_food", 182), fetch_fluent_3d_icon("face_yummy", 158)]
    cw, ch = 278, 222
  elif key == "OTT_CINEMA":
    sprites = [fetch_fluent_3d_icon("popcorn", 178), fetch_fluent_3d_icon("star", 146), fetch_fluent_3d_icon("face_star", 154)]
    cw, ch = 300, 224
  elif key == "BEAUTY_GLOW":
    sprites = [fetch_fluent_3d_icon("sparkles", 184), fetch_fluent_3d_icon("face_love", 158)]
    cw, ch = 278, 222
  else:
    sprites = [fetch_fluent_3d_icon("warning", 180), fetch_fluent_3d_icon("excl_red", 160), fetch_fluent_3d_icon("face_shocked", 150)]
    cw, ch = 296, 224

  spots = find_safe_icon_spots(bg_rgb, forbidden_boxes, icon_w=cw, icon_h=ch, count=1, seed=seed, face_boxes=face_boxes)
  anchor = spots[0] if spots else None
  return {"preset": key, "kinetic": kin, "sprites": sprites, "anchor": anchor, "w": cw, "h": ch}


def _paste_with_alpha(canvas: Image.Image, sprite: Image.Image, x: int, y: int, alpha_scale: float = 1.0) -> None:
  if alpha_scale <= 0.02:
    return
  cw, ch = canvas.size
  ow, oh = sprite.size
  sx1, sy1 = max(0, -x), max(0, -y)
  sx2, sy2 = min(ow, cw - x), min(oh, ch - y)
  if sx2 <= sx1 or sy2 <= sy1:
    return
  crop = sprite.crop((sx1, sy1, sx2, sy2))
  if alpha_scale < 0.99:
    r, g, b, a = crop.split()
    a = a.point(lambda p: int(p * alpha_scale))
    crop = Image.merge("RGBA", (r, g, b, a))
  canvas.alpha_composite(crop, (max(0, x), max(0, y)))


def _spring_squash_scale(t_norm: float) -> tuple[float, float]:
  """Elastic Pixar-style pop-in (0 -> 1.24 -> 0.92 -> 1.0) & snap-out squash-and-stretch."""
  if t_norm < 0.14:
    p = t_norm / 0.14
    if p < 0.55:
      k = p / 0.55
      s = 0.25 + 0.99 * (1.0 - (1.0 - k) ** 3)
      return s * 1.08, s * 0.92
    k = (p - 0.55) / 0.45
    s = 1.24 - 0.24 * math.sin(k * math.pi * 0.5)
    return s * 0.96, s * 1.04
  if t_norm > 0.90:
    p = (1.0 - t_norm) / 0.10
    s = max(0.15, p)
    return s * 1.06, s * 0.94
  return 1.0, 1.0


def _transform_sprite(sp: Image.Image, sx: float, sy: float, angle: float = 0.0) -> Image.Image:
  nw = max(8, int(round(sp.width * sx)))
  nh = max(8, int(round(sp.height * sy)))
  out = sp.resize((nw, nh), Image.Resampling.BILINEAR)
  if abs(angle) > 0.6:
    out = out.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True)
  return out


def _draw_ring_burst(frame_rgba: Image.Image, cx: int, cy: int, prog: float, rgb: tuple[int, int, int], max_r: int = 120, alpha_01: float = 1.0):
  p = prog % 1.0
  r = max(8, int(22 + (max_r - 22) * p))
  a = int(165 * (1.0 - p) * alpha_01)
  if a <= 4:
    return
  ov = Image.new("RGBA", frame_rgba.size, (0, 0, 0, 0))
  ImageDraw.Draw(ov).ellipse([cx - r, cy - r, cx + r, cy + r], outline=(*rgb, a), width=max(2, int(6 * (1.0 - p))))
  frame_rgba.alpha_composite(ov)


def _draw_sparkle_particles(frame_rgba: Image.Image, cx: int, cy: int, t_c: float, rgb: tuple[int, int, int], count: int = 7, alpha_01: float = 1.0):
  ov = Image.new("RGBA", frame_rgba.size, (0, 0, 0, 0))
  d = ImageDraw.Draw(ov)
  for pi in range(count):
    ang = (pi / float(count)) * 2.0 * math.pi + t_c * 2.4
    p_loc = (t_c * 2.6 + pi * 0.19) % 1.0
    dist = 34 + 108 * p_loc
    px = int(cx + math.cos(ang) * dist)
    py = int(cy + math.sin(ang) * dist - 28 * p_loc)
    rad = max(2, int(11 * math.sin(math.pi * p_loc)))
    pa = int(230 * math.sin(math.pi * p_loc) * alpha_01)
    if pa > 8:
      star = [(px, py - rad), (px + rad // 3, py - rad // 3), (px + rad, py), (px + rad // 3, py + rad // 3),
              (px, py + rad), (px - rad // 3, py + rad // 3), (px - rad, py), (px - rad // 3, py - rad // 3)]
      d.polygon(star, fill=(*rgb, pa))
  frame_rgba.alpha_composite(ov)


def composite_3d_preset_on_frame(
    frame_rgba: Image.Image,
    assets: dict,
    t_norm: float,
    alpha_01: float = 1.0,
) -> None:
  """10x Kinetic 3D Emoticon Choreography (elastic squash/stretch, particles, beacon flares, shockwaves)."""
  if not assets or alpha_01 <= 0.02:
    return
  t_c = max(0.0, min(1.0, float(t_norm)))
  key = assets.get("preset", "")
  kin = assets.get("kinetic", "MAX_10X")
  amp = 0.45 if kin == "SERENE" else (0.75 if kin == "DYNAMIC" else 1.0)

  if key == "ANGER_QUESTIONS":
    for idx, it in enumerate(assets.get("scatter_items") or []):
      loc = (t_c - it["delay"]) / max(0.25, 1.0 - it["delay"])
      if loc <= 0.0:
        continue
      sx_e, sy_e = _spring_squash_scale(loc)
      sp = it["img"]
      if it["kind"] == "EXCL":
        dx = int(11 * amp * math.sin(loc * 56.0 + idx))
        dy = int(5 * amp * math.cos(loc * 44.0))
        ang = 9.0 * amp * math.sin(loc * 40.0 + idx)
        if idx == 0:
          _draw_ring_burst(frame_rgba, it["x"] + sp.width // 2, it["y"] + sp.height // 2, loc * 3.0, (255, 62, 78), 115, alpha_01)
      else:
        ang = 18.0 * amp * math.sin(loc * 18.0 + idx)
        dx = int(8 * amp * math.cos(loc * 14.0 + idx))
        dy = int(12 * amp * math.sin(loc * 14.0 + idx))
      sp_use = _transform_sprite(sp, sx_e, sy_e, ang)
      _paste_with_alpha(
          frame_rgba, sp_use,
          it["x"] + (sp.width - sp_use.width) // 2 + dx,
          it["y"] + (sp.height - sp_use.height) // 2 + dy,
          alpha_scale=alpha_01 * min(1.0, loc / 0.08),
      )
    return

  anchor = assets.get("anchor")
  sprites = assets.get("sprites") or []
  if not anchor or not sprites:
    return
  ax, ay = anchor
  beat_phase = t_c * 3.0
  sx_e, sy_e = _spring_squash_scale(t_c)

  if key == "MONEY_IDEA":
    c0, c1, c2, face, bulb = sprites[:5]
    bump = max(0.0, math.sin(beat_phase * math.pi)) ** 2
    # Radial bulb flash burst + clinking golden ₹ coins + glint stars
    _draw_ring_burst(frame_rgba, ax + 210, ay + 45, beat_phase, (255, 224, 96), 110, alpha_01 * 0.85)
    _draw_sparkle_particles(frame_rgba, ax + 145, ay + 105, t_c, (255, 232, 120), 6, alpha_01)
    b_sp = _transform_sprite(bulb, sx_e * (1.0 + 0.18 * bump), sy_e * (1.0 + 0.18 * bump), 12.0 * math.sin(beat_phase * 2 * math.pi))
    f_sp = _transform_sprite(face, sx_e * (1.0 + 0.08 * bump), sy_e * (1.0 - 0.06 * bump), 7.0 * math.sin(beat_phase * 2 * math.pi))
    _paste_with_alpha(frame_rgba, b_sp, ax + 144, ay - 20 - int(18 * bump), alpha_01)
    _paste_with_alpha(frame_rgba, f_sp, ax + 18, ay - 14 + int(10 * math.sin(beat_phase * 2 * math.pi)), alpha_01)
    xs = [ax - 12 + int(24 * bump), ax + 76, ax + 164 - int(24 * bump)]
    ys = [ay + 84 - int(12 * bump), ay + 72 - int(26 * bump), ay + 84 - int(12 * bump)]
    for i, sp in enumerate((c0, c1, c2)):
      sc = 1.0 + (0.16 if i == 1 else 0.08) * bump
      sp_s = _transform_sprite(sp, sx_e * sc, sy_e * sc, (14.0 if i == 0 else (-14.0 if i == 2 else 0.0)) * bump)
      _paste_with_alpha(frame_rgba, sp_s, xs[i], ys[i], alpha_01)

  elif key == "PROFIT":
    c0, c1, c2, face, chart = sprites[:5]
    pop = abs(math.sin(beat_phase * math.pi))
    _draw_sparkle_particles(frame_rgba, ax + 150, ay + 90, t_c, (118, 255, 168), 8, alpha_01)
    ch_sp = _transform_sprite(chart, sx_e * (1.0 + 0.14 * pop), sy_e * (1.0 + 0.14 * pop), 8.0 * pop)
    f_sp = _transform_sprite(face, sx_e * (1.0 + 0.12 * pop), sy_e * (1.0 - 0.08 * pop), 10.0 * math.sin(beat_phase * 2 * math.pi))
    _paste_with_alpha(frame_rgba, ch_sp, ax + 148, ay - 18 - int(26 * pop), alpha_01)
    _paste_with_alpha(frame_rgba, f_sp, ax + 20, ay - 16 - int(22 * pop), alpha_01)
    for i, sp in enumerate((c0, c1, c2)):
      loc_p = (beat_phase - i * 0.18) % 1.0
      hop = math.sin(math.pi * max(0.0, min(1.0, loc_p * 1.25))) if loc_p < 0.8 else 0.0
      dy = int(116 - 96 * hop)
      sp_t = _transform_sprite(sp, sx_e * (1.0 - 0.10 * hop), sy_e * (1.0 + 0.16 * hop), 18.0 * math.sin(loc_p * 2 * math.pi))
      _paste_with_alpha(frame_rgba, sp_t, ax - 8 + i * 82, ay + dy, alpha_01)

  elif key == "LOSS":
    c0, c1, c2, face, chart = sprites[:5]
    dip_g = abs(math.sin(beat_phase * math.pi))
    wince = int(8 * math.sin(t_c * 48.0) * dip_g)
    ch_sp = _transform_sprite(chart, sx_e, sy_e, -14.0 * dip_g)
    f_sp = _transform_sprite(face, sx_e * (1.0 + 0.08 * dip_g), sy_e * (1.0 - 0.08 * dip_g), -8.0 * math.sin(beat_phase * 2 * math.pi))
    _paste_with_alpha(frame_rgba, ch_sp, ax + 148, ay - 14 + int(26 * dip_g), alpha_01)
    _paste_with_alpha(frame_rgba, f_sp, ax + 20 + wince, ay - 10 + int(16 * dip_g), alpha_01)
    for i, sp in enumerate((c0, c1, c2)):
      loc_p = (beat_phase - i * 0.18) % 1.0
      dip = math.sin(math.pi * max(0.0, min(1.0, loc_p * 1.25))) if loc_p < 0.8 else 0.0
      dy = int(28 + 88 * dip)
      sp_r = _transform_sprite(sp, sx_e * (1.0 + 0.12 * dip), sy_e * (1.0 - 0.10 * dip), -24.0 * dip)
      _paste_with_alpha(frame_rgba, sp_r, ax - 8 + i * 82, ay + dy, alpha_01)

  elif key == "BORDER_MILITARY":
    siren, shield, face = sprites[:3]
    pulse = abs(math.sin(beat_phase * math.pi))
    # Alternating red & blue police/military strobe beacon flare behind siren!
    strobe_col = (255, 48, 68) if (int(t_c * 14) % 2 == 0) else (48, 138, 255)
    _draw_ring_burst(frame_rgba, ax + 90, ay + 90, t_c * 4.5, strobe_col, 135, alpha_01)
    shudder = int(9 * math.sin(t_c * 58.0) * pulse)
    h_s = _transform_sprite(siren, sx_e * (0.94 + 0.20 * pulse), sy_e * (0.94 + 0.20 * pulse), 12.0 * math.sin(t_c * 32.0))
    sh_s = _transform_sprite(shield, sx_e * (1.0 + 0.14 * pulse), sy_e * (1.0 + 0.14 * pulse), -8.0 * pulse)
    f_s = _transform_sprite(face, sx_e, sy_e, 8.0 * math.sin(t_c * 36.0))
    _paste_with_alpha(frame_rgba, h_s, ax + shudder, ay - int(12 * pulse), alpha_01)
    _paste_with_alpha(frame_rgba, sh_s, ax + 114, ay + 12 + int(10 * pulse), alpha_01)
    _paste_with_alpha(frame_rgba, f_s, ax + 68 + shudder // 2, ay + 78 - int(10 * pulse), alpha_01)

  elif key == "COURT_BAN_LEGAL":
    scales, prohib, face = sprites[:3]
    # Heavy stamp-slam on '🚫' from 1.55x -> 1.0x with crimson shockwave ring!
    slam_p = (beat_phase % 1.0)
    slam_sc = 1.55 - 0.55 * min(1.0, slam_p / 0.28) if slam_p < 0.35 else (0.92 + 0.08 * min(1.0, (slam_p - 0.35) / 0.2))
    if slam_p >= 0.26:
      _draw_ring_burst(frame_rgba, ax + 190, ay + 95, (slam_p - 0.26) / 0.74, (238, 46, 68), 125, alpha_01)
    sc_s = _transform_sprite(scales, sx_e, sy_e, 14.0 * math.sin(beat_phase * 2 * math.pi))
    pr_s = _transform_sprite(prohib, sx_e * slam_sc, sy_e * slam_sc, -10.0 * (slam_sc - 1.0))
    f_jump = int(-20 * max(0.0, math.sin(slam_p * math.pi)))
    f_s = _transform_sprite(face, sx_e, sy_e, 0.0)
    _paste_with_alpha(frame_rgba, sc_s, ax, ay + 10, alpha_01)
    _paste_with_alpha(frame_rgba, pr_s, ax + 112 - int((pr_s.width - prohib.width) * 0.5), ay + 12 - int((pr_s.height - prohib.height) * 0.5), alpha_01)
    _paste_with_alpha(frame_rgba, f_s, ax + 68, ay + 82 + f_jump, alpha_01)

  elif key == "TRAVEL_DISRUPT":
    plane, prohib, face = sprites[:3]
    # Plane flies in & recoils off '🚫' with jittery stall
    cyc = beat_phase % 1.0
    fly_x = int(-42 + 64 * math.sin(min(1.0, cyc * 1.4) * math.pi))
    stall_ang = -18.0 * math.sin(cyc * math.pi)
    pl_s = _transform_sprite(plane, sx_e, sy_e, stall_ang)
    pr_s = _transform_sprite(prohib, sx_e * (1.0 + 0.16 * abs(math.sin(cyc * math.pi))), sy_e * (1.0 + 0.16 * abs(math.sin(cyc * math.pi))), 0.0)
    f_s = _transform_sprite(face, sx_e, sy_e, -10.0 * math.sin(cyc * math.pi))
    _paste_with_alpha(frame_rgba, pl_s, ax + fly_x, ay + int(14 * math.sin(cyc * 2 * math.pi)), alpha_01)
    _paste_with_alpha(frame_rgba, pr_s, ax + 122, ay + 4, alpha_01)
    _paste_with_alpha(frame_rgba, f_s, ax + 72, ay + 82 + int(14 * math.sin(cyc * math.pi)), alpha_01)

  elif key == "MARITIME_CRISIS":
    ship, sos, face = sprites[:3]
    rock = 16.0 * math.sin(beat_phase * 2.0 * math.pi)
    _draw_ring_burst(frame_rgba, ax + 195, ay + 65, t_c * 3.5, (255, 76, 88), 130, alpha_01)
    s_rot = _transform_sprite(ship, sx_e, sy_e, rock)
    sos_sc = 0.92 + 0.22 * abs(math.sin(beat_phase * math.pi))
    sos_s = _transform_sprite(sos, sx_e * sos_sc, sy_e * sos_sc, 0.0)
    f_s = _transform_sprite(face, sx_e, sy_e, -rock * 0.45)
    _paste_with_alpha(frame_rgba, s_rot, ax, ay + int(16 * math.sin(beat_phase * 2 * math.pi)), alpha_01)
    _paste_with_alpha(frame_rgba, sos_s, ax + 128, ay - 8, alpha_01)
    _paste_with_alpha(frame_rgba, f_s, ax + 102, ay + 78, alpha_01)

  elif key == "WEATHER_COLD":
    face, flake, sm_flake = sprites[:3]
    # Rapid teeth-chattering shiver on 🥶 + 4 falling spinning snowflakes!
    shiv_x = int(9 * math.sin(t_c * 72.0))
    shiv_y = int(4 * math.cos(t_c * 64.0))
    f_s = _transform_sprite(face, sx_e * 1.04, sy_e * 0.96, 6.0 * math.sin(t_c * 44.0))
    fl_s = _transform_sprite(flake, sx_e, sy_e, t_c * 240.0)
    _paste_with_alpha(frame_rgba, f_s, ax + shiv_x, ay + 14 + shiv_y, alpha_01)
    _paste_with_alpha(frame_rgba, fl_s, ax + 108, ay + 24 + int(18 * math.sin(beat_phase * 2 * math.pi)), alpha_01)
    for fi in range(4):
      fp = (t_c * 1.8 + fi * 0.27) % 1.0
      fx = ax + 20 + fi * 68 + int(18 * math.sin(fp * 6.0 + fi))
      fy = ay - 30 + int(230 * fp)
      sf = _transform_sprite(sm_flake, 0.75, 0.75, fp * 360.0)
      _paste_with_alpha(frame_rgba, sf, fx, fy, alpha_01 * math.sin(math.pi * fp))

  elif key == "SPORTS_COLLAPSE":
    cric, face = sprites[:2]
    drop = abs(math.sin(beat_phase * math.pi))
    _draw_ring_burst(frame_rgba, ax + 140, ay + 105, beat_phase, (255, 112, 82), 120, alpha_01 * 0.75)
    c_r = _transform_sprite(cric, sx_e, sy_e, -28.0 * drop)
    f_s = _transform_sprite(face, sx_e * (0.94 + 0.20 * drop), sy_e * (0.94 + 0.20 * drop), 10.0 * math.sin(t_c * 40.0))
    _paste_with_alpha(frame_rgba, c_r, ax, ay + int(26 * drop), alpha_01)
    _paste_with_alpha(frame_rgba, f_s, ax + 98, ay + 28 - int(18 * drop), alpha_01)

  elif key in ("SPORTS_WIN", "BULLION_GOLD", "TECH_AI", "OTT_CINEMA"):
    p0, p1, p2 = sprites[:3]
    hop = abs(math.sin(beat_phase * math.pi))
    p_col = (96, 226, 255) if key == "TECH_AI" else (255, 224, 96)
    _draw_sparkle_particles(frame_rgba, ax + 145, ay + 100, t_c, p_col, 8, alpha_01)
    p0_s = _transform_sprite(p0, sx_e * (0.95 + 0.18 * hop), sy_e * (0.95 + 0.18 * hop), 10.0 * math.sin(beat_phase * 2 * math.pi))
    p1_s = _transform_sprite(p1, sx_e * (1.0 + 0.14 * hop), sy_e * (1.0 + 0.14 * hop), 22.0 * math.sin(beat_phase * 2 * math.pi))
    p2_s = _transform_sprite(p2, sx_e, sy_e, -10.0 * math.sin(beat_phase * 2 * math.pi))
    _paste_with_alpha(frame_rgba, p0_s, ax, ay + 12 - int(28 * hop), alpha_01)
    _paste_with_alpha(frame_rgba, p1_s, ax + 124, ay - 6 - int(16 * hop), alpha_01)
    _paste_with_alpha(frame_rgba, p2_s, ax + 94, ay + 74 - int(14 * hop), alpha_01)

  elif key == "TRAGEDY_SOLEMN":
    candle, hands = sprites[:2]
    flicker = 0.96 + 0.06 * math.sin(t_c * 14.0)
    # Warm gentle candle glow halo (serene, respectful)
    ov = Image.new("RGBA", frame_rgba.size, (0, 0, 0, 0))
    hr = int(68 * flicker)
    ImageDraw.Draw(ov).ellipse([ax + 90 - hr, ay + 55 - hr, ax + 90 + hr, ay + 55 + hr], fill=(255, 206, 118, int(52 * alpha_01)))
    frame_rgba.alpha_composite(ov.filter(ImageFilter.GaussianBlur(18)))
    _paste_with_alpha(frame_rgba, _transform_sprite(candle, flicker, flicker, 0.0), ax + 6, ay + 10, alpha_01)
    _paste_with_alpha(frame_rgba, hands, ax + 102, ay + 36, alpha_01)

  elif key == "URGENT_ALERT":
    warn, excl, face = sprites[:3]
    pulse = abs(math.sin(beat_phase * math.pi))
    shudder = int(10 * math.sin(t_c * 58.0) * pulse)
    _draw_ring_burst(frame_rgba, ax + 145, ay + 100, beat_phase, (255, 76, 82), 130, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(warn, sx_e * (1.0 + 0.16 * pulse), sy_e * (1.0 + 0.16 * pulse), 8.0 * math.sin(t_c * 32.0)), ax + shudder, ay - int(10 * pulse), alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(excl, sx_e, sy_e, -14.0 * pulse), ax + 118, ay + 12, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(face, sx_e, sy_e, 0.0), ax + 72, ay + 80 - int(10 * pulse), alpha_01)

  else:
    # 2-sprite expressive pair (Beauty, Food, Cheeky Snub, Rain/Hot Weather)
    s0, s1 = sprites[0], sprites[1]
    hop = math.sin(beat_phase * 2.0 * math.pi)
    if key in ("BEAUTY_GLOW", "FOOD_CULINARY", "CHEEKY_SNUB"):
      _draw_sparkle_particles(frame_rgba, ax + 135, ay + 105, t_c, (255, 224, 152), 6, alpha_01 * 0.85)
    s0_r = _transform_sprite(s0, sx_e * (1.0 + 0.10 * abs(hop)), sy_e * (1.0 - 0.06 * abs(hop)), 14.0 * hop)
    s1_r = _transform_sprite(s1, sx_e * (1.0 - 0.06 * abs(hop)), sy_e * (1.0 + 0.12 * abs(hop)), -18.0 * hop)
    _paste_with_alpha(frame_rgba, s0_r, ax, ay + int(22 * hop), alpha_01)
    _paste_with_alpha(frame_rgba, s1_r, ax + 104, ay + 32 - int(16 * hop), alpha_01)


# =============================================================================
# 5. BUILT-IN INDIAN FESTIVAL CALENDAR & LARGE MULTI-OBJECT 3D FESTIVAL ENGINE
# =============================================================================
SOLEMN_FESTIVAL_MUTE_RE = re.compile(
    r"\b(death\s+toll|dead|killed|lives\s+lost|passes?\s+away|passed\s+away|died\s+at|"
    r"obituary|funeral|mourns?|fatal|tragedy|bus\s+crash|miners?\s+trapped|bodies\s+recovered|"
    r"bunkers?|war\b|airstrike|missile|shelling|terror|blast|murder|rape|suicide)\b",
    re.I,
)


def detect_active_indian_festival(now_ist: Optional[datetime] = None) -> tuple[str, str]:
  """Returns (festival_key, festival_name) for today's IST date or FORCE_FESTIVAL env var, else ('', '')."""
  forced = os.environ.get("FORCE_FESTIVAL", "").strip().upper()
  if forced in ("NONE", "OFF", "0", "FALSE"):
    return "", ""
  if forced:
    return forced, forced.replace("_", " ").title()
  dt = now_ist or datetime.now(_IST)
  md = (dt.month, dt.day)
  ymd = dt.strftime("%Y-%m-%d")
  fixed_map = {
      (12, 24): ("CHRISTMAS", "Christmas Eve"),
      (12, 25): ("CHRISTMAS", "Christmas"),
      (12, 31): ("NEW_YEAR", "New Year's Eve"),
      (1, 1): ("NEW_YEAR", "New Year"),
      (1, 14): ("MAKAR_SANKRANTI", "Makar Sankranti"),
      (1, 15): ("MAKAR_SANKRANTI", "Poush Sankranti"),
      (1, 26): ("REPUBLIC_DAY", "Republic Day"),
      (4, 14): ("POHELA_BOISHAKH", "Pohela Boishakh"),
      (4, 15): ("POHELA_BOISHAKH", "Pohela Boishakh"),
      (8, 15): ("INDEPENDENCE_DAY", "Independence Day"),
      (10, 2): ("GANDHI_JAYANTI", "Gandhi Jayanti"),
  }
  lunar_map = {
      "2026-01-23": ("SARASWATI_PUJA", "Saraswati Puja"),
      "2026-03-03": ("HOLI", "Dol Jatra"),
      "2026-03-04": ("HOLI", "Holi"),
      "2026-03-20": ("EID", "Eid-ul-Fitr"),
      "2026-03-21": ("EID", "Eid-ul-Fitr"),
      "2026-05-27": ("EID", "Eid-ul-Adha"),
      "2026-08-28": ("RAKSHA_BANDHAN", "Raksha Bandhan"),
      "2026-09-04": ("JANMASHTAMI", "Janmashtami"),
      "2026-09-14": ("GANESH_CHATURTHI", "Ganesh Chaturthi"),
      "2026-10-17": ("DURGA_PUJA", "Durga Puja"),
      "2026-10-18": ("DURGA_PUJA", "Durga Puja"),
      "2026-10-19": ("DURGA_PUJA", "Durga Puja"),
      "2026-10-20": ("DURGA_PUJA", "Durga Puja"),
      "2026-10-21": ("DURGA_PUJA", "Bijoya Dashami"),
      "2026-11-08": ("DIWALI", "Kali Puja & Diwali"),
      "2026-11-09": ("DIWALI", "Diwali"),
      "2026-11-15": ("CHHATH_PUJA", "Chhath Puja"),
      "2027-02-11": ("SARASWATI_PUJA", "Saraswati Puja"),
      "2027-03-22": ("HOLI", "Holi"),
      "2027-10-06": ("DURGA_PUJA", "Durga Puja"),
      "2027-10-07": ("DURGA_PUJA", "Durga Puja"),
      "2027-10-08": ("DURGA_PUJA", "Durga Puja"),
      "2027-10-09": ("DURGA_PUJA", "Durga Puja"),
      "2027-10-10": ("DURGA_PUJA", "Bijoya Dashami"),
      "2027-10-29": ("DIWALI", "Diwali"),
  }
  return lunar_map.get(ymd) or fixed_map.get(md) or ("", "")


def is_festival_muted_for_beat(title_txt: str, narration: str = "", preset_key: str = "") -> bool:
  """Silences festive props on fatal, tragic, obituary, or military hard-news beats."""
  if str(preset_key or "").upper() in ("TRAGEDY_SOLEMN", "BORDER_MILITARY", "MARITIME_CRISIS"):
    return True
  return bool(SOLEMN_FESTIVAL_MUTE_RE.search(f"{title_txt} {narration[:300]}"))


def render_waving_indian_flag_3d(size: int = 230) -> Image.Image:
  """Supersampled glossy waving 3D Indian Tricolor Flag with Ashoka Chakra (Republic & Independence Day)."""
  cache_k = ("fest_india_flag", size)
  if cache_k in _ICON_MEM_CACHE:
    return _ICON_MEM_CACHE[cache_k]

  w, h = size * 2, int(size * 1.44)
  pad = 36
  img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
  arr = np.zeros((h + pad * 2, w + pad * 2, 4), dtype=np.uint8)
  stripes = [(255, 153, 51), (252, 252, 252), (19, 136, 8)]
  band_h = h / 3.0

  for x in range(w):
    u = x / float(max(1, w - 1))
    wave_y = int(round(14.0 * math.sin(u * 2.0 * math.pi)))
    shade = 0.88 + 0.16 * math.cos(u * 2.0 * math.pi - 0.5)
    for y in range(h):
      si = min(2, int(y / band_h))
      base = stripes[si]
      yy = pad + y + wave_y
      xx = pad + x
      if 0 <= yy < arr.shape[0] and 0 <= xx < arr.shape[1]:
        arr[yy, xx, 0] = int(min(255, base[0] * shade))
        arr[yy, xx, 1] = int(min(255, base[1] * shade))
        arr[yy, xx, 2] = int(min(255, base[2] * shade))
        arr[yy, xx, 3] = 255

  img = Image.fromarray(arr, mode="RGBA")
  d = ImageDraw.Draw(img)
  # Crisp Ashoka Chakra in center white band
  cx = pad + w // 2
  cy = pad + h // 2 + int(round(14.0 * math.sin(math.pi)))
  cr = int(band_h * 0.36)
  navy = (12, 34, 138, 255)
  d.ellipse([cx - cr, cy - cr, cx + cr, cy + cr], outline=navy, width=5)
  d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=navy)
  for sp_i in range(24):
    ang = math.radians(sp_i * 15)
    d.line([(cx, cy), (cx + math.cos(ang) * cr, cy + math.sin(ang) * cr)], fill=navy, width=2)

  # Sleek golden flagpole along left edge
  d.rounded_rectangle([pad - 10, pad - 18, pad + 2, pad + h + 32], radius=6, fill=(238, 188, 56, 255), outline=(142, 92, 16, 255), width=2)
  d.ellipse([pad - 14, pad - 28, pad + 6, pad - 8], fill=(255, 224, 96, 255))

  out = _add_soft_drop_shadow(img.resize((size, int(size * 0.78)), Image.Resampling.LANCZOS), offset=(5, 10), blur=10, alpha=130)
  _ICON_MEM_CACHE[cache_k] = out
  return out


def build_festival_3d_scene(
    festival_key: str,
    bg_rgb: Image.Image,
    forbidden_boxes: list[tuple[int, int, int, int]],
    face_boxes: Optional[list[tuple[int, int, int, int]]] = None,
    seed: int = 0,
    max_objects: int = 3,
) -> dict:
  """Builds 2-3 large (215-248px) animated 3D festival objects placed across distinct calm open pockets."""
  fkey = str(festival_key or "").upper()
  if not fkey:
    return {}

  if fkey == "CHRISTMAS":
    specs = [
        ("fest_santa", 232, "BOUNCE"),
        ("fest_xmas_tree", 242, "SWAY"),
        ("fest_bell", 210, "RING"),
        ("fest_gift", 216, "HOP"),
    ]
    particles = ("SNOW_GOLD", (255, 232, 148))
  elif fkey == "NEW_YEAR":
    specs = [
        ("fest_popper", 232, "POP_BURST"),
        ("fest_fireworks", 244, "PULSE_SPIN"),
        ("sparkles", 212, "SWAY"),
    ]
    particles = ("CONFETTI", (255, 218, 86))
  elif fkey in ("REPUBLIC_DAY", "INDEPENDENCE_DAY", "GANDHI_JAYANTI"):
    specs = [
        ("INDIA_FLAG", 246, "WAVE"),
        ("sparkles", 206, "SWAY"),
        ("fest_fireworks", 224, "PULSE_SPIN"),
    ]
    particles = ("TRICOLOR", (255, 153, 51))
  elif fkey == "DURGA_PUJA":
    specs = [
        ("fest_diya", 236, "GLOW_BOB"),
        ("fest_hibiscus", 224, "SWAY"),
        ("fest_bell", 216, "RING"),
    ]
    particles = ("EMBERS", (255, 198, 88))
  elif fkey == "DIWALI":
    specs = [
        ("fest_diya", 238, "GLOW_BOB"),
        ("fest_fireworks", 244, "PULSE_SPIN"),
        ("sparkles", 214, "SWAY"),
    ]
    particles = ("EMBERS", (255, 214, 92))
  elif fkey == "HOLI":
    specs = [
        ("fest_palette", 230, "SWAY"),
        ("face_party", 226, "BOUNCE"),
        ("fest_popper", 222, "POP_BURST"),
    ]
    particles = ("HOLI_RINGS", (248, 72, 168))
  elif fkey == "EID":
    specs = [
        ("fest_crescent", 232, "SWAY"),
        ("fest_lantern", 234, "GLOW_BOB"),
        ("sparkles", 210, "PULSE_SPIN"),
    ]
    particles = ("EMBERS", (255, 226, 134))
  elif fkey == "SARASWATI_PUJA":
    specs = [
        ("fest_lotus", 232, "SWAY"),
        ("fest_books", 224, "BOUNCE"),
        ("fest_diya", 220, "GLOW_BOB"),
    ]
    particles = ("EMBERS", (255, 224, 96))
  elif fkey == "MAKAR_SANKRANTI":
    specs = [
        ("fest_kite", 238, "WAVE"),
        ("sun", 222, "PULSE_SPIN"),
        ("sparkles", 206, "SWAY"),
    ]
    particles = ("CONFETTI", (255, 206, 86))
  else:
    specs = [
        ("fest_diya", 232, "GLOW_BOB"),
        ("fest_lotus", 224, "SWAY"),
        ("sparkles", 210, "PULSE_SPIN"),
    ]
    particles = ("EMBERS", (255, 218, 108))

  rng = random.Random(seed + 709)
  pool_specs = list(specs)
  rng.shuffle(pool_specs)
  chosen_specs = pool_specs[:max(1, min(3, max_objects))]
  spots = find_safe_icon_spots(
      bg_rgb, forbidden_boxes, icon_w=236, icon_h=236,
      count=len(chosen_specs), seed=seed + 911, face_boxes=face_boxes,
  )
  objects = []
  for idx, (sx, sy) in enumerate(spots):
    ik, isz, motion = chosen_specs[idx]
    im = render_waving_indian_flag_3d(isz) if ik == "INDIA_FLAG" else fetch_fluent_3d_icon(ik, isz)
    objects.append({"img": im, "x": sx, "y": sy, "motion": motion, "phase": idx * 0.27})

  sm_snow = fetch_fluent_3d_icon("snowflake", 56) if particles[0] == "SNOW_GOLD" else None
  return {
      "festival_key": fkey,
      "objects": objects,
      "particle_kind": particles[0],
      "particle_rgb": particles[1],
      "snow_sprite": sm_snow,
  }


def composite_festival_3d_on_frame(
    frame_rgba: Image.Image,
    fest_scene: dict,
    t_norm: float,
    alpha_01: float = 1.0,
) -> None:
  """Composites multiple large 3D festival objects & ambient particles (always behind text, face-safe)."""
  if not fest_scene or alpha_01 <= 0.02:
    return
  t_c = max(0.0, min(1.0, float(t_norm)))
  sx_e, sy_e = _spring_squash_scale(t_c)
  p_kind = fest_scene.get("particle_kind", "EMBERS")
  p_rgb = fest_scene.get("particle_rgb", (255, 224, 112))

  # 1. Ambient festival particles across calm upper/edge pockets
  if p_kind == "SNOW_GOLD":
    sm_fl = fest_scene.get("snow_sprite")
    ov = Image.new("RGBA", frame_rgba.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for bi in range(8):
      bx = 70 + (bi * 124) % 860
      by = 250 + ((bi * 173 + int(t_c * 140)) % 960)
      ba = int(95 * (0.45 + 0.55 * abs(math.sin(t_c * 9.0 + bi))) * alpha_01)
      od.ellipse([bx - 10, by - 10, bx + 10, by + 10], fill=(255, 226, 134, ba))
    frame_rgba.alpha_composite(ov.filter(ImageFilter.GaussianBlur(4)))
    if sm_fl is not None:
      for si in range(6):
        fp = (t_c * 1.35 + si * 0.19) % 1.0
        fx = 60 + ((si * 165) % 820) + int(28 * math.sin(fp * 5.0 + si))
        fy = 210 + int(980 * fp)
        fl_r = _transform_sprite(sm_fl, 0.72, 0.72, fp * 300.0 + si * 40)
        _paste_with_alpha(frame_rgba, fl_r, fx, fy, alpha_01 * 0.85 * math.sin(math.pi * fp))
  elif p_kind == "TRICOLOR":
    tri_cols = [(255, 153, 51), (255, 255, 255), (19, 136, 8)]
    ov = Image.new("RGBA", frame_rgba.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for ci in range(12):
      fp = (t_c * 1.4 + ci * 0.11) % 1.0
      fx = 55 + ((ci * 83) % 860) + int(22 * math.sin(fp * 7.0 + ci))
      fy = 230 + int(960 * fp)
      ca = int(200 * math.sin(math.pi * fp) * alpha_01)
      od.rounded_rectangle([fx, fy, fx + 14, fy + 7], radius=3, fill=(*tri_cols[ci % 3], ca))
    frame_rgba.alpha_composite(ov)
  elif p_kind == "HOLI_RINGS":
    holi_cols = [(248, 62, 164), (255, 212, 46), (42, 214, 248), (64, 226, 122)]
    for hi, obj in enumerate(fest_scene.get("objects") or []):
      _draw_ring_burst(
          frame_rgba,
          obj["x"] + obj["img"].width // 2,
          obj["y"] + obj["img"].height // 2,
          t_c * 2.5 + hi * 0.31,
          holi_cols[hi % len(holi_cols)],
          145,
          alpha_01 * 0.85,
      )
  elif p_kind in ("CONFETTI", "EMBERS"):
    for oi, obj in enumerate(fest_scene.get("objects") or []):
      _draw_sparkle_particles(
          frame_rgba,
          obj["x"] + obj["img"].width // 2,
          obj["y"] + obj["img"].height // 2,
          t_c + oi * 0.25,
          p_rgb,
          count=6,
          alpha_01=alpha_01 * 0.85,
      )

  # 2. Large animated 3D festival objects in their calm pockets
  for obj in (fest_scene.get("objects") or []):
    sp = obj["img"]
    ph = t_c * 3.0 + obj["phase"]
    mot = obj["motion"]
    dx, dy, ang, sc_x, sc_y = 0, 0, 0.0, sx_e, sy_e
    if mot == "BOUNCE":
      hop = abs(math.sin(ph * math.pi))
      dy = int(-28 * hop)
      sc_x, sc_y = sx_e * (1.0 - 0.07 * hop), sy_e * (1.0 + 0.11 * hop)
      ang = 8.0 * math.sin(ph * 2.0 * math.pi)
    elif mot == "RING":
      ang = 24.0 * math.sin(ph * 2.0 * math.pi)
      dy = int(-8 * abs(math.sin(ph * math.pi)))
    elif mot == "SWAY":
      ang = 12.0 * math.sin(ph * 2.0 * math.pi)
      dy = int(12 * math.sin(ph * math.pi))
    elif mot == "HOP":
      hop = abs(math.sin(ph * math.pi))
      dy = int(-34 * hop)
      ang = 14.0 * math.sin(ph * math.pi)
    elif mot == "WAVE":
      ang = 10.0 * math.sin(ph * 2.0 * math.pi)
      dx = int(10 * math.cos(ph * 2.0 * math.pi))
      dy = int(10 * math.sin(ph * 2.0 * math.pi))
    elif mot == "POP_BURST":
      pop = abs(math.sin(ph * math.pi))
      sc_x, sc_y = sx_e * (0.94 + 0.18 * pop), sy_e * (0.94 + 0.18 * pop)
      ang = -14.0 * math.sin(ph * math.pi)
    elif mot == "PULSE_SPIN":
      pop = abs(math.sin(ph * math.pi))
      sc_x, sc_y = sx_e * (0.92 + 0.18 * pop), sy_e * (0.92 + 0.18 * pop)
      ang = 18.0 * math.sin(ph * 2.0 * math.pi)
    elif mot == "GLOW_BOB":
      dy = int(14 * math.sin(ph * 2.0 * math.pi))
      sc_x = sx_e * (0.97 + 0.07 * math.sin(t_c * 14.0))
      sc_y = sy_e * (0.97 + 0.07 * math.sin(t_c * 14.0))

    sp_t = _transform_sprite(sp, sc_x, sc_y, ang)
    _paste_with_alpha(
        frame_rgba, sp_t,
        obj["x"] + (sp.width - sp_t.width) // 2 + dx,
        obj["y"] + (sp.height - sp_t.height) // 2 + dy,
        alpha_01,
    )


# =============================================================================
# 6. RANDOMIZED 2050 KINETIC TEXT ENTRANCES & MODERN 2050 SCREEN TRANSITIONS
# =============================================================================
KINETIC_2050_TEXT_STYLES = (
    "MASK_WIPE_UP",
    "BLUR_FOCUS_SNAP",
    "LIQUID_HIGHLIGHT_SWEEP",
    "TRACKING_CINEMA_SETTLE",
    "GLASS_SPRING_SHIMMER",
)


def pick_2050_text_anim_style(seed: int) -> str:
  return KINETIC_2050_TEXT_STYLES[abs(int(seed)) % len(KINETIC_2050_TEXT_STYLES)]


def render_2050_kinetic_fg_frame(
    fg_rgba: Image.Image,
    prog: float,
    style: str = "MASK_WIPE_UP",
) -> Image.Image:
  """Renders 1 frame (prog in 0..1) of a 2050 kinetic typography entrance for a transparent RGBA UI layer."""
  p = max(0.0, min(1.0, float(prog)))
  if p >= 0.995:
    return fg_rgba.copy()
  ease = 1.0 - (1.0 - p) ** 3
  w, h = fg_rgba.size
  bb = fg_rgba.getbbox()
  if not bb:
    return Image.new("RGBA", (w, h), (0, 0, 0, 0))
  bx1, by1, bx2, by2 = bb
  bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
  sub = fg_rgba.crop(bb)
  out = Image.new("RGBA", (w, h), (0, 0, 0, 0))

  st = str(style or "MASK_WIPE_UP").upper()
  if st == "MASK_WIPE_UP":
    # Smooth Apple/Vogue vertical clip-mask rise from invisible baseline
    dy = int(round((1.0 - ease) * min(92, max(44, bh * 0.45))))
    vis_h = max(1, int(round(bh * ease)))
    cropped = sub.crop((0, 0, bw, min(bh, vis_h)))
    r, g, b, a = cropped.split()
    a = a.point(lambda v: int(v * min(1.0, p * 1.8)))
    out.alpha_composite(Image.merge("RGBA", (r, g, b, a)), (bx1, by1 + dy))
    return out

  if st == "BLUR_FOCUS_SNAP":
    # VisionOS optical rack-focus from 1.09x blurred into razor-sharp lock
    sc = 1.09 - 0.09 * ease
    blur_r = max(0.0, 11.0 * (1.0 - ease))
    nw, nh = max(2, int(round(bw * sc))), max(2, int(round(bh * sc)))
    s_im = sub.resize((nw, nh), Image.Resampling.BILINEAR)
    if blur_r >= 0.6:
      s_im = s_im.filter(ImageFilter.GaussianBlur(blur_r))
    r, g, b, a = s_im.split()
    a = a.point(lambda v: int(v * min(1.0, p * 1.5)))
    px = bx1 + (bw - nw) // 2
    py = by1 + (bh - nh) // 2
    _paste_with_alpha(out, Image.merge("RGBA", (r, g, b, a)), px, py, 1.0)
    return out

  if st == "LIQUID_HIGHLIGHT_SWEEP":
    # Left-to-right liquid reveal + luminous white glare bar sweeping across the headline
    vis_w = max(2, int(round(bw * ease)))
    cropped = sub.crop((0, 0, vis_w, bh))
    out.alpha_composite(cropped, (bx1, by1))
    gl_x = bx1 + vis_w - 28
    gl = Image.new("RGBA", (64, bh), (0, 0, 0, 0))
    gd = ImageDraw.Draw(gl)
    for gx in range(64):
      ga = int(145 * math.sin(math.pi * gx / 63.0) ** 2 * (1.0 - p * 0.4))
      gd.line([(gx, 0), (gx, bh)], fill=(255, 250, 224, ga))
    _paste_with_alpha(out, gl, gl_x, by1, 1.0)
    return out

  if st == "TRACKING_CINEMA_SETTLE":
    # Horizontal cinematic tracking settle (1.13x wide -> 1.0x crisp lock)
    sc_x = 1.13 - 0.13 * ease
    nw = max(2, int(round(bw * sc_x)))
    s_im = sub.resize((nw, bh), Image.Resampling.BILINEAR)
    r, g, b, a = s_im.split()
    a = a.point(lambda v: int(v * min(1.0, p * 1.7)))
    _paste_with_alpha(out, Image.merge("RGBA", (r, g, b, a)), bx1, by1, 1.0)
    return out

  # GLASS_SPRING_SHIMMER: Elastic micro-overshoot (0.91 -> 1.025 -> 1.0) + diagonal glare sweep
  if p < 0.65:
    k = p / 0.65
    sc = 0.91 + 0.115 * (1.0 - (1.0 - k) ** 3)
  else:
    k = (p - 0.65) / 0.35
    sc = 1.025 - 0.025 * k
  nw, nh = max(2, int(round(bw * sc))), max(2, int(round(bh * sc)))
  s_im = sub.resize((nw, nh), Image.Resampling.BILINEAR)
  r, g, b, a = s_im.split()
  a = a.point(lambda v: int(v * min(1.0, p * 2.0)))
  s_a = Image.merge("RGBA", (r, g, b, a))
  px = bx1 + (bw - nw) // 2
  py = by1 + (bh - nh) // 2
  _paste_with_alpha(out, s_a, px, py, 1.0)
  # Diagonal glass glare sweep across non-transparent foreground pixels
  sheen = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  sd = ImageDraw.Draw(sheen)
  sx_c = bx1 - 60 + int((bw + 120) * ease)
  sd.polygon([(sx_c - 34, by1), (sx_c + 12, by1), (sx_c - 38, by2), (sx_c - 84, by2)], fill=(255, 255, 255, int(110 * math.sin(math.pi * p))))
  sheen_masked = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  sheen_masked.paste(sheen, (0, 0), out.getchannel("A"))
  return Image.alpha_composite(out, sheen_masked)


def render_2050_transition_frame(
    im_prev: Image.Image,
    im_curr: Image.Image,
    prog: float,
    style: str,
    dip_rgb: tuple[int, int, int] = (8, 12, 22),
) -> Image.Image:
  """4 Modern 2050 Optical Screen Transitions (WHIP_ZOOM_BLUR, DIAGONAL_GLASS_BLADE, FOCUS_DEFOCUS_MORPH, DEPTH_CROSS_SLIDE)."""
  w, h = im_prev.size
  st = str(style or "WHIP_ZOOM_BLUR").upper()
  p = max(0.0, min(1.0, float(prog)))
  ease = p * p * (3.0 - 2.0 * p)

  if st == "SAME_STORY_DISSOLVE":
    return Image.blend(im_prev, im_curr, ease)

  if st == "WHIP_ZOOM_BLUR":
    # Optical push-zoom out of previous clip -> snap zoom into incoming clip
    if p <= 0.5:
      k = p * 2.0
      z = 1.0 + 0.16 * (k ** 2)
      nw, nh = int(w * z), int(h * z)
      crop = im_prev.resize((nw, nh), Image.Resampling.BILINEAR).crop(((nw - w) // 2, (nh - h) // 2, (nw + w) // 2, (nh + h) // 2))
      blur_r = 14.0 * k
      out = crop.filter(ImageFilter.GaussianBlur(blur_r)) if blur_r >= 1.0 else crop
      return Image.blend(out, Image.new("RGB", (w, h), dip_rgb), 0.35 * k)
    k = (p - 0.5) * 2.0
    z = 1.14 - 0.14 * (1.0 - (1.0 - k) ** 3)
    nw, nh = int(w * z), int(h * z)
    crop = im_curr.resize((nw, nh), Image.Resampling.BILINEAR).crop(((nw - w) // 2, (nh - h) // 2, (nw + w) // 2, (nh + h) // 2))
    blur_r = 14.0 * (1.0 - k)
    out = crop.filter(ImageFilter.GaussianBlur(blur_r)) if blur_r >= 1.0 else crop
    return Image.blend(Image.new("RGB", (w, h), dip_rgb), out, 0.65 + 0.35 * k)

  if st == "DIAGONAL_GLASS_BLADE":
    # Sleek angled 16-degree frosted luminous blade sweeping cleanly across the frame
    skew = 260
    cut_x = int(round((w + skew) * (1.0 - ease)))
    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    md.polygon([(cut_x, 0), (w + skew, 0), (w + skew, h), (cut_x - skew, h)], fill=255)
    comp = Image.composite(im_curr, im_prev, mask).convert("RGBA")
    blade = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(blade)
    bd.polygon(
        [(cut_x - 28, 0), (cut_x + 28, 0), (cut_x - skew + 28, h), (cut_x - skew - 28, h)],
        fill=(235, 246, 255, int(145 * math.sin(math.pi * p))),
    )
    return Image.alpha_composite(comp, blade.filter(ImageFilter.GaussianBlur(10))).convert("RGB")

  if st == "FOCUS_DEFOCUS_MORPH":
    # Cinematic camera rack-focus blur handoff (zero hard black flash!)
    if p <= 0.5:
      k = p * 2.0
      return im_prev.filter(ImageFilter.GaussianBlur(max(0.5, 18.0 * k)))
    k = (p - 0.5) * 2.0
    b_prev = im_prev.filter(ImageFilter.GaussianBlur(18.0))
    b_curr = im_curr.filter(ImageFilter.GaussianBlur(max(0.5, 18.0 * (1.0 - k))))
    return Image.blend(b_prev, b_curr, min(1.0, k * 1.35))

  # DEPTH_CROSS_SLIDE: Modern staggered depth slide with subtle luminous divider
  shift = int(round(w * (1.0 - (1.0 - p) ** 3)))
  canvas = Image.new("RGBA", (w, h), (*dip_rgb, 255))
  if shift < w:
    prev_part = im_prev.crop((int(shift * 0.55), 0, w, h)).resize((w - shift, h), Image.Resampling.BILINEAR)
    canvas.paste(prev_part.convert("RGBA"), (0, 0))
  if shift > 0:
    canvas.paste(im_curr.crop((0, 0, shift, h)).convert("RGBA"), (w - shift, 0))
  div_x = w - shift
  if 4 < div_x < w - 4:
    ImageDraw.Draw(canvas).rectangle([div_x - 3, 0, div_x + 3, h], fill=(255, 252, 240, int(165 * math.sin(math.pi * p))))
  return canvas.convert("RGB")