import hashlib
import math
import os
import random
import re
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CANVAS_W = 1080
CANVAS_H = 1920


def _load_3d_font(size: int, symbol_mode: bool = False):
  fonts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
  if symbol_mode:
    cands = [
        r"C:\Windows\Fonts\seguisym.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
    ]
  else:
    cands = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        os.path.join(fonts_dir, "Manrope-ExtraBold.ttf"),
        os.path.join(fonts_dir, "Montserrat-ExtraBold.ttf"),
        r"C:\Windows\Fonts\arialbd.ttf",
    ]
  for p in cands:
    if os.path.isfile(p):
      return ImageFont.truetype(p, size)
  return ImageFont.load_default()


def _extrude_mask_to_3d(
    mask_l: Image.Image,
    face_top_rgb: tuple[int, int, int],
    face_bot_rgb: tuple[int, int, int],
    side_rgb: tuple[int, int, int],
    depth: int = 12,
    shadow_alpha: int = 148,
    rim_alpha: int = 175,
) -> Image.Image:
  """Turns any crisp L-mode silhouette mask into a solid, container-free 3D icon with bevel, gloss & cast shadow."""
  mw, mh = mask_l.size
  pad = depth + 26
  w, h = mw + pad * 2, mh + pad * 2
  out = Image.new("RGBA", (w, h), (0, 0, 0, 0))

  # 1. Soft directional cast drop shadow
  sh_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  sh_fill = Image.new("RGBA", (mw, mh), (4, 8, 18, shadow_alpha))
  sh_layer.paste(sh_fill, (pad + depth + 7, pad + depth + 13), mask_l)
  out = Image.alpha_composite(out, sh_layer.filter(ImageFilter.GaussianBlur(11)))

  # 2. Chunky stacked 3D depth extrusion walls
  for d in range(depth, 0, -1):
    t = 1.0 - (d / float(max(1, depth)))
    sr = int(side_rgb[0] * (0.52 + 0.42 * t))
    sg = int(side_rgb[1] * (0.52 + 0.42 * t))
    sb = int(side_rgb[2] * (0.52 + 0.42 * t))
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fill = Image.new("RGBA", (mw, mh), (sr, sg, sb, 255))
    layer.paste(fill, (pad + d, pad + d), mask_l)
    out = Image.alpha_composite(out, layer)

  # 3. Metallic / glossy vertical gradient front face
  arr = np.zeros((mh, mw, 4), dtype=np.uint8)
  ys = np.linspace(0.0, 1.0, mh, dtype=np.float32)[:, None]
  for ci in range(3):
    ch = face_top_rgb[ci] * (1.0 - ys) + face_bot_rgb[ci] * ys
    # Subtle glossy specular band across upper third
    gloss = np.exp(-((ys - 0.24) / 0.14) ** 2) * 34.0
    arr[:, :, ci] = np.clip(ch + gloss, 0, 255).astype(np.uint8)
  arr[:, :, 3] = np.array(mask_l, dtype=np.uint8)
  face_rgba = Image.fromarray(arr, mode="RGBA")
  out.alpha_composite(face_rgba, (pad, pad))

  # 4. Crisp top-left bevel specular rim (mask minus shifted mask)
  m_np = np.array(mask_l, dtype=np.int16)
  shifted = np.zeros_like(m_np)
  shifted[2:, 2:] = m_np[:-2, :-2]
  bevel = np.clip(m_np - shifted, 0, 255).astype(np.uint8)
  bev_a = (bevel.astype(np.float32) * (rim_alpha / 255.0)).astype(np.uint8)
  bev_rgba = np.zeros((mh, mw, 4), dtype=np.uint8)
  bev_rgba[:, :, :3] = 255
  bev_rgba[:, :, 3] = bev_a
  out.alpha_composite(Image.fromarray(bev_rgba, mode="RGBA"), (pad, pad))
  return out


def render_3d_glyph(
    glyph: str,
    face_top_rgb: tuple[int, int, int],
    face_bot_rgb: tuple[int, int, int],
    side_rgb: tuple[int, int, int],
    font_size: int = 128,
    depth: int = 11,
    symbol_mode: bool = False,
) -> Image.Image:
  """Renders a single large, solid 3D bevelled glyph (e.g. '₹', '!', '?', '★') with zero background container."""
  fnt = _load_3d_font(font_size, symbol_mode=symbol_mode)
  dummy = ImageDraw.Draw(Image.new("L", (10, 10), 0))
  bb = dummy.textbbox((0, 0), glyph, font=fnt)
  gw = max(24, (bb[2] - bb[0]) + 18)
  gh = max(24, (bb[3] - bb[1]) + 18)
  mask = Image.new("L", (gw, gh), 0)
  d = ImageDraw.Draw(mask)
  # Slight boldening stroke so thin symbols extrude chunky and legible on mobile
  tx, ty = 9 - bb[0], 9 - bb[1]
  for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)):
    d.text((tx + ox, ty + oy), glyph, font=fnt, fill=255)
  return _extrude_mask_to_3d(mask, face_top_rgb, face_bot_rgb, side_rgb, depth=depth)


def _render_3d_star4(size: int, top_rgb, bot_rgb, side_rgb, depth: int = 10) -> Image.Image:
  mask = Image.new("L", (size, size), 0)
  d = ImageDraw.Draw(mask)
  c = size / 2.0
  r_out = size * 0.45
  r_in = size * 0.16
  pts = []
  for i in range(8):
    ang = math.radians(-90 + i * 45)
    rr = r_out if i % 2 == 0 else r_in
    pts.append((c + math.cos(ang) * rr, c + math.sin(ang) * rr))
  d.polygon(pts, fill=255)
  return _extrude_mask_to_3d(mask, top_rgb, bot_rgb, side_rgb, depth=depth)


def _render_3d_hazard_triangle(size: int = 152) -> Image.Image:
  mask = Image.new("L", (size, size), 0)
  d = ImageDraw.Draw(mask)
  pts = [(size // 2, 12), (size - 14, size - 16), (14, size - 16)]
  d.polygon(pts, fill=255)
  d.line([pts[0], pts[1], pts[2], pts[0]], fill=255, width=10, joint="curve")
  tri = _extrude_mask_to_3d(mask, (244, 152, 44), (206, 46, 52), (112, 22, 28), depth=12)
  # Stamp crisp 3D inner '!' core
  excl = render_3d_glyph("!", (255, 250, 236), (255, 226, 178), (92, 18, 22), font_size=int(size * 0.52), depth=4)
  tri.alpha_composite(excl, ((tri.width - excl.width) // 2 - 4, (tri.height - excl.height) // 2 + 8))
  return tri


def _render_3d_bullion_bar(w: int = 132, h: int = 70) -> Image.Image:
  mask = Image.new("L", (w, h), 0)
  d = ImageDraw.Draw(mask)
  pts = [(22, 8), (w - 22, 8), (w - 6, h - 8), (6, h - 8)]
  d.polygon(pts, fill=255)
  bar = _extrude_mask_to_3d(mask, (255, 236, 124), (222, 162, 24), (128, 84, 10), depth=12)
  bd = ImageDraw.Draw(bar)
  bd.line([(44, 34), (bar.width - 54, 34)], fill=(255, 248, 200, 170), width=3)
  return bar


def _render_3d_trophy_and_ball() -> tuple[Image.Image, Image.Image]:
  # Golden 3D Trophy Cup
  tw, th = 128, 136
  m_t = Image.new("L", (tw, th), 0)
  d = ImageDraw.Draw(m_t)
  d.pieslice([22, 10, tw - 22, 88], 0, 180, fill=255)
  d.rectangle([22, 14, tw - 22, 48], fill=255)
  d.arc([8, 18, 36, 58], 90, 270, fill=255, width=9)
  d.arc([tw - 36, 18, tw - 8, 58], 270, 90, fill=255, width=9)
  d.rectangle([tw // 2 - 9, 78, tw // 2 + 9, 108], fill=255)
  d.rounded_rectangle([30, 104, tw - 30, 124], radius=6, fill=255)
  trophy = _extrude_mask_to_3d(m_t, (255, 234, 118), (226, 158, 22), (128, 80, 10), depth=11)

  # Crimson 3D Cricket Ball with white stitched seam
  bs = 76
  m_b = Image.new("L", (bs, bs), 0)
  ImageDraw.Draw(m_b).ellipse([6, 6, bs - 6, bs - 6], fill=255)
  ball = _extrude_mask_to_3d(m_b, (242, 64, 78), (162, 18, 34), (88, 10, 20), depth=8)
  bd = ImageDraw.Draw(ball)
  cx, cy = ball.width // 2 - 4, ball.height // 2 - 4
  bd.arc([cx - 24, cy - 28, cx + 24, cy + 28], 210, 330, fill=(255, 246, 232, 235), width=3)
  bd.arc([cx - 24, cy - 22, cx + 24, cy + 34], 210, 330, fill=(255, 246, 232, 195), width=2)
  return trophy, ball


def _render_3d_cyber_bolt(size: int = 128) -> Image.Image:
  m = Image.new("L", (size, size), 0)
  d = ImageDraw.Draw(m)
  pts = [
      (size * 0.58, size * 0.06),
      (size * 0.22, size * 0.54),
      (size * 0.49, size * 0.54),
      (size * 0.38, size * 0.94),
      (size * 0.78, size * 0.44),
      (size * 0.51, size * 0.44),
  ]
  d.polygon(pts, fill=255)
  return _extrude_mask_to_3d(m, (132, 242, 255), (26, 132, 244), (14, 52, 132), depth=11)


def _render_3d_weather_cloud(is_cold: bool = True) -> Image.Image:
  w, h = 166, 118
  m = Image.new("L", (w, h), 0)
  d = ImageDraw.Draw(m)
  d.ellipse([20, 44, 78, 102], fill=255)
  d.ellipse([50, 20, 122, 94], fill=255)
  d.ellipse([96, 40, 150, 102], fill=255)
  d.rectangle([48, 60, 124, 102], fill=255)
  top_c = (232, 248, 255) if is_cold else (255, 248, 232)
  bot_c = (138, 212, 252) if is_cold else (252, 198, 92)
  side_c = (54, 118, 174) if is_cold else (152, 92, 26)
  cloud = _extrude_mask_to_3d(m, top_c, bot_c, side_c, depth=10)
  if is_cold:
    flk = render_3d_glyph("❄", (210, 248, 255), (96, 208, 255), (34, 96, 152), font_size=56, depth=5, symbol_mode=True)
    cloud.alpha_composite(flk, (cloud.width - flk.width - 14, cloud.height - flk.height - 4))
  return cloud


def render_3d_slanted_arrow(
    point_up: bool = True,
    face_top_rgb: tuple[int, int, int] = (255, 232, 118),
    face_bot_rgb: tuple[int, int, int] = (242, 174, 28),
    side_rgb: tuple[int, int, int] = (128, 78, 10),
    size: int = 128,
) -> Image.Image:
  """Solid 3D slanted arrow icon (zero background container). point_up=True points up-left/up-right toward top text."""
  m = Image.new("L", (size, size), 0)
  d = ImageDraw.Draw(m)
  # Build crisp upright arrow then rotate by slant angle
  cx = size // 2
  pts = [
      (cx, int(size * 0.10)),
      (int(size * 0.84), int(size * 0.46)),
      (int(size * 0.63), int(size * 0.46)),
      (int(size * 0.63), int(size * 0.90)),
      (int(size * 0.37), int(size * 0.90)),
      (int(size * 0.37), int(size * 0.46)),
      (int(size * 0.16), int(size * 0.46)),
  ]
  d.polygon(pts, fill=255)
  angle = -32 if point_up else 148  # Up-right slant for top text; down-left slant for bottom text
  m_rot = m.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
  return _extrude_mask_to_3d(m_rot, face_top_rgb, face_bot_rgb, side_rgb, depth=9)


def classify_3d_situation(
    title_txt: str,
    section_label: str = "",
    narration: str = "",
    region: str = "",
    slot_u: str = "MORNING",
) -> tuple[str, str]:
  """Maps story/beat meaning to (preset_key, sfx_key) across our full situation-specific 3D taxonomy."""
  reg = str(region or "").upper()
  hl = str(title_txt or "")
  blob = f"{hl} {section_label} {narration[:280]}"

  # 1. Tragedy / Accident / Obituary (sober hazard triangle)
  if re.search(r"\b(bus\s+crash|crash|accident|tragedy|dead|killed|lives\s+lost|passes?\s+away|passed\s+away|died\s+at|obituary|trapped|collapse|blast|fire\s+safety)\b", blob, re.I):
    return "TRAGEDY_HAZARD", "heartbeat"

  # 2. Anger / Outrage / Unanswered Questions -> multi-icon '!' & '?' screen-fill scatter
  if (
      "?!" in hl
      or re.search(r"\b(no\s+answers?|who\s+is\s+to\s+blame|why\s+did\s+nobody|outrage|fury|furious|protest|burning\s+in\s+protest|scandal|silence|accountability|murdered|justice\?|actually\?)\b", blob, re.I)
      or ("?" in hl and re.search(r"\b(scam|looted|fail|wrong|trap|bleeds|poison|war|burns|shut|banned|fraud|jail)\b", blob, re.I))
  ):
    return "ANGER_QUESTIONS", "gasp"

  # 3. Money: Loss / Penalty / Scam vs Profit / Rally vs Idea to Make Money / Bullion
  if reg == "BULLION" or re.search(r"\b(gold|silver|platinum|diamond|bullion|jewellery|24k|22k)\b", blob, re.I):
    return "BULLION_GOLD", "coin"
  if re.search(r"\b(loss|losses|deficit|penalty|fine|crash|fall|drop|bleeds?|scam|looted|fraud|tax\s+hike|cost|avoid|down\s+\d)\b", blob, re.I) and re.search(r"(?:₹|rupee|crore|lakh|stock|nifty|sensex|money|fine|penalty|market|sip|fee|bill|bank)", blob, re.I):
    return "LOSS", "alert"
  if re.search(r"\b(profit|profits|surge|rally|jump|gain|gainers|bull|record\s+high|dividend|returns|buy\s+on\s+dips|up\s+\d)\b", blob, re.I) and re.search(r"(?:₹|rupee|crore|lakh|stock|nifty|sensex|market|profit|gain|buy|invest)", blob, re.I):
    return "PROFIT", "coin"
  if reg == "MARKETS" or re.search(r"\b(make\s+money|earn|income|side\s+hustle|freelanc|budget|save|savings|wealth|sip|invest|startup|fund|salary|rupee|crore|lakh|₹)\b", blob, re.I):
    return "MONEY_IDEA", "coin"

  # 4. Sports / Cricket / Football
  if reg == "SPORTS_OTT" or re.search(r"\b(kkr|ipl|wpl|cricket|captain|stokes|kohli|rohit|bumrah|mohun\s+bagan|east\s+bengal|isl|derby|trophy|match|wicket|century)\b", blob, re.I):
    return "SPORTS_CRICKET", "cheer"

  # 5. Tech / AI / Cyber / Space
  if re.search(r"\b(chatgpt|openai|nvidia|ai\b|artificial\s+intelligence|cyber|apk|upi\s+scam|chip|tech|isro|spacex|rocket|app|phone|laptop|data\s+risk)\b", blob, re.I):
    return "TECH_AI", "interface"

  # 6. Weather
  if reg == "WEATHER" or re.search(r"\b(weather|chill|cold|rain|monsoon|fog|mist|heatwave|temperature|°c)\b", blob, re.I):
    return "WEATHER", "wind"

  # 7. Beauty / Glow / Lifestyle / Fashion / Cinema / OTT / Anime / Rashi
  if reg in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "SELFIE", "OTT", "ANIME", "ASTROLOGY", "WOMEN_WINS", "REMEDY") or slot_u in ("PINK_BULLETIN", "OWLS_BOX"):
    return "BEAUTY_GLOW", "sparkle"

  # 8. Default urgent breaking alert
  return "URGENT_ALERT", "slam"


def is_image_right_heavy(img_rgb: Image.Image) -> bool:
  """Detects whether the primary visual detail/subject sits heavier on the right side (justifies LEFT headline)."""
  small = img_rgb.convert("L").resize((180, 320), Image.Resampling.BILINEAR)
  edges = small.filter(ImageFilter.FIND_EDGES)
  arr = np.asarray(edges, dtype=np.float32)
  # Focus on the portrait/subject mid-band (y=18%..72%)
  band = arr[58:230, :]
  left_energy = float(np.mean(band[:, 8:82]))
  right_energy = float(np.mean(band[:, 98:172]))
  return right_energy > left_energy * 1.14


def find_safe_icon_spots(
    bg_rgb: Image.Image,
    forbidden_boxes: list[tuple[int, int, int, int]],
    icon_w: int,
    icon_h: int,
    count: int = 1,
    seed: int = 0,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> list[tuple[int, int]]:
  """
  Finds randomized low-complexity negative-space coordinates (x, y top-left) strictly avoiding:
  - Upper HUD / notifications (y < 235)
  - Bottom-middle subtitles & lower UI (y > 1280, plus bottom-center guard)
  - Right-hand Reels action buttons (x + icon_w > 928)
  - Active headline/text/card boxes (`forbidden_boxes`)
  - Hero portrait face/focus zone (soft heavy penalty, using edge density map)
  """
  small_w, small_h = 135, 240
  sx = canvas_w / float(small_w)
  sy = canvas_h / float(small_h)

  gray = bg_rgb.convert("L").resize((small_w, small_h), Image.Resampling.BILINEAR)
  edge_arr = np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=np.float32)

  # Build global forbidden list (hard no-go bounds)
  hard_blocks = list(forbidden_boxes) + [
      (0, 0, canvas_w, 238),             # Upper HUD & subtle notifications
      (0, 1285, canvas_w, canvas_h),     # Lower subtitles, lower banner & FB chrome
      (210, 1140, 870, 1300),            # Bottom-middle protection
      (924, 0, canvas_w, canvas_h),      # Right-hand Reels buttons
      (0, 0, 34, canvas_h),              # Left edge bleed margin
  ]
  # Hero face/center focus zone (prefer avoiding unless scatter needs extra corners)
  hero_face_box = (310, 380, 770, 900)

  def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 16) -> bool:
    return not (a[2] + pad <= b[0] or a[0] - pad >= b[2] or a[3] + pad <= b[1] or a[1] - pad >= b[3])

  rng = random.Random(seed)
  candidates: list[tuple[float, int, int]] = []
  step_x, step_y = 48, 56
  max_x = max(44, 922 - icon_w)
  max_y = max(248, 1278 - icon_h)

  for y in range(246, max_y + 1, step_y):
    for x in range(42, max_x + 1, step_x):
      cand_box = (x, y, x + icon_w, y + icon_h)
      if any(_overlaps(cand_box, fb, pad=14) for fb in hard_blocks):
        continue
      # Compute mean edge complexity inside candidate pocket
      gx1, gy1 = max(0, int(x / sx)), max(0, int(y / sy))
      gx2, gy2 = min(small_w, max(gx1 + 1, int((x + icon_w) / sx))), min(small_h, max(gy1 + 1, int((y + icon_h) / sy)))
      edge_score = float(np.mean(edge_arr[gy1:gy2, gx1:gx2]))
      # Strongly penalize sitting over the center face/focal zone
      if _overlaps(cand_box, hero_face_box, pad=0):
        edge_score += 95.0
      # Slight seeded jitter so consecutive slides feel genuinely randomized across calm spots
      jitter = rng.uniform(0.0, 12.0)
      candidates.append((edge_score + jitter, x, y))

  candidates.sort(key=lambda item: item[0])
  picked: list[tuple[int, int]] = []
  picked_boxes: list[tuple[int, int, int, int]] = []

  for score, cx, cy in candidates:
    # For scatter (count > 1), never force icons onto high-detail faces if calm pockets run out
    if count > 1 and len(picked) >= 4 and score > 95.0:
      break
    cbox = (cx, cy, cx + icon_w, cy + icon_h)
    if any(_overlaps(cbox, pb, pad=22) for pb in picked_boxes):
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
) -> dict:
  """Pre-renders all solid 3D icon sprites & picks safe negative-space spots once per card/beat."""
  rng = random.Random(seed)
  key = str(preset_key or "URGENT_ALERT").upper()

  if key == "ANGER_QUESTIONS":
    # Multi-icon screen-fill scatter of 6 to 9 solid 3D crimson '!' and amber '?' icons
    ex_lg = render_3d_glyph("!", (255, 118, 128), (220, 24, 46), (112, 12, 24), font_size=126, depth=11)
    ex_md = render_3d_glyph("!", (255, 118, 128), (220, 24, 46), (112, 12, 24), font_size=96, depth=9)
    qu_lg = render_3d_glyph("?", (255, 236, 134), (242, 168, 28), (124, 76, 12), font_size=126, depth=11)
    qu_md = render_3d_glyph("?", (255, 236, 134), (242, 168, 28), (124, 76, 12), font_size=96, depth=9)
    spots = find_safe_icon_spots(bg_rgb, forbidden_boxes, icon_w=122, icon_h=142, count=8, seed=seed)
    items = []
    for idx, (sx, sy) in enumerate(spots):
      is_excl = (idx % 2 == 0)
      sprite = (ex_lg if idx % 3 == 0 else ex_md) if is_excl else (qu_lg if idx % 3 == 1 else qu_md)
      base_rot = rng.uniform(-16.0, 16.0)
      items.append({
          "kind": "EXCL" if is_excl else "QUES",
          "img": sprite.rotate(base_rot, resample=Image.Resampling.BICUBIC, expand=True),
          "x": sx,
          "y": sy,
          "delay": round(idx * 0.055, 3),
      })
    return {"preset": key, "scatter_items": items}

  if key == "MONEY_IDEA":
    sp = render_3d_glyph("₹", (255, 238, 130), (232, 168, 24), (126, 82, 10), font_size=118, depth=11)
    sprites = [sp, sp, sp]
    cluster_w, cluster_h = 276, 164
  elif key == "PROFIT":
    sp = render_3d_glyph("₹", (134, 255, 178), (22, 186, 92), (10, 88, 42), font_size=118, depth=11)
    sprites = [sp, sp, sp]
    cluster_w, cluster_h = 276, 198
  elif key == "LOSS":
    sp = render_3d_glyph("₹", (255, 124, 136), (218, 28, 48), (108, 12, 24), font_size=118, depth=11)
    sprites = [sp, sp, sp]
    cluster_w, cluster_h = 276, 198
  elif key == "URGENT_ALERT":
    sp1 = render_3d_glyph("!", (255, 124, 118), (226, 30, 48), (112, 12, 22), font_size=122, depth=11)
    sp2 = render_3d_glyph("!", (255, 226, 112), (242, 142, 24), (124, 64, 10), font_size=122, depth=11)
    sprites = [sp1, sp2, sp1]
    cluster_w, cluster_h = 236, 168
  elif key == "BEAUTY_GLOW":
    st1 = _render_3d_star4(104, (255, 238, 198), (242, 174, 138), (138, 72, 82), depth=9)
    st2 = _render_3d_star4(122, (255, 244, 172), (244, 192, 86), (138, 92, 22), depth=10)
    sprites = [st1, st2, st1]
    cluster_w, cluster_h = 286, 168
  elif key == "SPORTS_CRICKET":
    trophy, ball = _render_3d_trophy_and_ball()
    sprites = [trophy, ball]
    cluster_w, cluster_h = 216, 200
  elif key == "TRAGEDY_HAZARD":
    sprites = [_render_3d_hazard_triangle(148)]
    cluster_w, cluster_h = 200, 196
  elif key == "TECH_AI":
    b1 = _render_3d_cyber_bolt(126)
    b2 = _render_3d_cyber_bolt(86)
    sprites = [b2, b1, b2]
    cluster_w, cluster_h = 266, 176
  elif key == "BULLION_GOLD":
    bar = _render_3d_bullion_bar(134, 68)
    sprites = [bar, bar, bar]
    cluster_w, cluster_h = 248, 176
  elif key == "WEATHER":
    sprites = [_render_3d_weather_cloud(is_cold=True)]
    cluster_w, cluster_h = 218, 174
  else:
    sp = render_3d_glyph("!", (255, 124, 118), (226, 30, 48), (112, 12, 22), font_size=122, depth=11)
    sprites = [sp, sp, sp]
    cluster_w, cluster_h = 236, 168

  spots = find_safe_icon_spots(bg_rgb, forbidden_boxes, icon_w=cluster_w, icon_h=cluster_h, count=1, seed=seed)
  anchor = spots[0] if spots else None
  return {"preset": key, "sprites": sprites, "anchor": anchor, "w": cluster_w, "h": cluster_h}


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


def composite_3d_preset_on_frame(
    frame_rgba: Image.Image,
    assets: dict,
    t_norm: float,
    alpha_01: float = 1.0,
) -> None:
  """Composites the animated solid 3D icons onto `frame_rgba` (call BEFORE text overlays so text is never blocked)."""
  if not assets or alpha_01 <= 0.02:
    return
  t_c = max(0.0, min(1.0, float(t_norm)))
  key = assets.get("preset", "")

  # Screen-fill '!' & '?' scatter for anger / unanswered questions
  if key == "ANGER_QUESTIONS":
    for idx, it in enumerate(assets.get("scatter_items") or []):
      loc = (t_c - it["delay"]) / max(0.25, 1.0 - it["delay"])
      if loc <= 0.0:
        continue
      pop_in = min(1.0, loc / 0.14)
      sc = 0.55 + 0.50 * pop_in if pop_in < 0.7 else 1.05 - 0.05 * ((pop_in - 0.7) / 0.3)
      sp = it["img"]
      if it["kind"] == "EXCL":
        # Rapid angry vibration in place
        dx = int(6 * math.sin(loc * 42.0 + idx))
        dy = int(2 * math.cos(loc * 34.0))
        sp_use = sp.resize((max(8, int(sp.width * sc)), max(8, int(sp.height * sc))), Image.Resampling.BILINEAR)
      else:
        # Restless pulsing tilt on '?'
        ang = 11.0 * math.sin(loc * 16.0 + idx)
        sp_r = sp.rotate(ang, resample=Image.Resampling.BILINEAR, expand=True)
        sp_use = sp_r.resize((max(8, int(sp_r.width * sc)), max(8, int(sp_r.height * sc))), Image.Resampling.BILINEAR)
        dx, dy = 0, int(6 * math.sin(loc * 12.0 + idx))
      _paste_with_alpha(
          frame_rgba,
          sp_use,
          it["x"] + (sp.width - sp_use.width) // 2 + dx,
          it["y"] + (sp.height - sp_use.height) // 2 + dy,
          alpha_scale=alpha_01 * min(1.0, pop_in * 1.4),
      )
    return

  anchor = assets.get("anchor")
  sprites = assets.get("sprites") or []
  if not anchor or not sprites:
    return
  ax, ay = anchor
  beat_phase = t_c * 3.0  # Exact 3-beat loop over visible duration

  if key == "MONEY_IDEA":
    # 3 golden ₹ bumping playfully against each other 3 times
    bump = max(0.0, math.sin(beat_phase * math.pi)) ** 2
    base_xs = [ax - 8, ax + 68, ax + 144]
    dxs = [int(16 * bump), 0, int(-16 * bump)]
    dys = [int(-6 * bump), int(-14 * bump), int(-6 * bump)]
    for i, sp in enumerate(sprites[:3]):
      sc = 1.0 + (0.10 if i == 1 else 0.05) * bump
      sp_s = sp.resize((int(sp.width * sc), int(sp.height * sc)), Image.Resampling.BILINEAR)
      _paste_with_alpha(frame_rgba, sp_s, base_xs[i] + dxs[i], ay + 12 + dys[i], alpha_01)

  elif key == "PROFIT":
    # 3 green ₹ jumping from bottom to top 3 times in a stair-step hop
    base_xs = [ax - 8, ax + 68, ax + 144]
    for i, sp in enumerate(sprites[:3]):
      loc_p = (beat_phase - i * 0.16) % 1.0
      hop = math.sin(math.pi * max(0.0, min(1.0, loc_p * 1.25))) if loc_p < 0.8 else 0.0
      dy = int(34 - 72 * hop)
      sc = 1.0 + 0.08 * hop
      sp_s = sp.resize((int(sp.width * sc), int(sp.height * sc)), Image.Resampling.BILINEAR)
      _paste_with_alpha(frame_rgba, sp_s, base_xs[i], ay + dy, alpha_01)

  elif key == "LOSS":
    # 3 red ₹ dipping from top to bottom 3 times with heavy downward gravity tilt
    base_xs = [ax - 8, ax + 68, ax + 144]
    for i, sp in enumerate(sprites[:3]):
      loc_p = (beat_phase - i * 0.16) % 1.0
      dip = math.sin(math.pi * max(0.0, min(1.0, loc_p * 1.25))) if loc_p < 0.8 else 0.0
      dy = int(-14 + 68 * dip)
      ang = -10.0 * dip
      sp_r = sp.rotate(ang, resample=Image.Resampling.BILINEAR, expand=True)
      _paste_with_alpha(frame_rgba, sp_r, base_xs[i], ay + dy, alpha_01)

  elif key == "URGENT_ALERT":
    # 3 chunky red/amber '!' vibrating in place 3 times
    pulse = abs(math.sin(beat_phase * math.pi))
    shudder = int(6 * math.sin(t_c * 58.0) * pulse)
    base_xs = [ax, ax + 56, ax + 112]
    for i, sp in enumerate(sprites[:3]):
      sc = 1.0 + 0.09 * pulse
      sp_s = sp.resize((int(sp.width * sc), int(sp.height * sc)), Image.Resampling.BILINEAR)
      _paste_with_alpha(frame_rgba, sp_s, base_xs[i] + shudder, ay + int(-8 * pulse), alpha_01)

  elif key == "BEAUTY_GLOW":
    # 3 chunky rose-gold/champagne 4-point stars twinkling in an alternating wave 3 times
    base_xs = [ax - 6, ax + 68, ax + 150]
    base_ys = [ay + 22, ay + 2, ay + 26]
    for i, sp in enumerate(sprites[:3]):
      tw = 0.84 + 0.24 * abs(math.sin((beat_phase + i * 0.33) * math.pi))
      ang = 18.0 * math.sin((beat_phase + i * 0.33) * math.pi)
      sp_r = sp.rotate(ang, resample=Image.Resampling.BILINEAR, expand=True)
      sp_s = sp_r.resize((max(8, int(sp_r.width * tw)), max(8, int(sp_r.height * tw))), Image.Resampling.BILINEAR)
      _paste_with_alpha(frame_rgba, sp_s, base_xs[i] + (sp.width - sp_s.width) // 2, base_ys[i] + (sp.height - sp_s.height) // 2, alpha_01)

  elif key == "SPORTS_CRICKET":
    trophy, ball = sprites[0], sprites[1]
    _paste_with_alpha(frame_rgba, trophy, ax + 14, ay + 28, alpha_01)
    hop = abs(math.sin(beat_phase * math.pi))
    bx = ax + 88 + int(18 * math.cos(beat_phase * math.pi))
    by = ay + 48 - int(62 * hop)
    b_rot = ball.rotate(t_c * 540.0, resample=Image.Resampling.BILINEAR, expand=True)
    _paste_with_alpha(frame_rgba, b_rot, bx, by, alpha_01)

  elif key == "TRAGEDY_HAZARD":
    # Slow, cautious heavy breathing pulse 3 times
    sp = sprites[0]
    sc = 0.96 + 0.08 * (0.5 - 0.5 * math.cos(beat_phase * 2.0 * math.pi))
    sp_s = sp.resize((int(sp.width * sc), int(sp.height * sc)), Image.Resampling.BILINEAR)
    _paste_with_alpha(frame_rgba, sp_s, ax + (sp.width - sp_s.width) // 2, ay + (sp.height - sp_s.height) // 2, alpha_01)

  elif key == "TECH_AI":
    # Cyber sparks surging outward 3 times
    surge = abs(math.sin(beat_phase * math.pi))
    b_sm, b_lg = sprites[0], sprites[1]
    _paste_with_alpha(frame_rgba, b_sm, ax - int(14 * surge), ay + 24 - int(10 * surge), alpha_01 * (0.65 + 0.35 * surge))
    sc = 1.0 + 0.11 * surge
    lg_s = b_lg.resize((int(b_lg.width * sc), int(b_lg.height * sc)), Image.Resampling.BILINEAR)
    _paste_with_alpha(frame_rgba, lg_s, ax + 56 + (b_lg.width - lg_s.width) // 2, ay + (b_lg.height - lg_s.height) // 2, alpha_01)
    _paste_with_alpha(frame_rgba, b_sm, ax + 132 + int(14 * surge), ay + 24 + int(10 * surge), alpha_01 * (0.65 + 0.35 * surge))

  elif key == "BULLION_GOLD":
    # 3 stacked 3D gold bars clinking & tilting 3 times
    tilt = 6.0 * math.sin(beat_phase * 2.0 * math.pi)
    bar = sprites[0]
    offs = [(ax, ay + 54), (ax + 44, ay + 54), (ax + 22, ay + 12)]
    for bi, (bx, by) in enumerate(offs):
      dy = int(-6 * abs(math.sin(beat_phase * math.pi))) if bi == 2 else 0
      b_use = bar.rotate(tilt if bi == 2 else tilt * 0.35, resample=Image.Resampling.BILINEAR, expand=True)
      _paste_with_alpha(frame_rgba, b_use, bx, by + dy, alpha_01)

  elif key == "WEATHER":
    # Smooth thermal breeze float & bob 3 times
    sp = sprites[0]
    dy = int(18 * math.sin(beat_phase * 2.0 * math.pi))
    dx = int(10 * math.cos(beat_phase * math.pi))
    _paste_with_alpha(frame_rgba, sp, ax + dx, ay + dy, alpha_01)


def composite_slanted_arrow_on_frame(
    frame_rgba: Image.Image,
    arrow_img: Image.Image,
    target_box: tuple[int, int, int, int],
    point_up: bool,
    t_norm: float,
    alpha_01: float = 1.0,
) -> None:
  """Draws a solid 3D slanted arrow below top-screen text or above bottom-screen text with a gentle pointing nudge."""
  if arrow_img is None or alpha_01 <= 0.02:
    return
  tx1, ty1, tx2, ty2 = target_box
  nudge = int(12 * math.sin(t_norm * 4.0 * math.pi))
  if point_up:
    # Sits below top-screen text, slanted upward toward it
    px = max(44, min(860 - arrow_img.width, tx1 + int((tx2 - tx1) * 0.25) - arrow_img.width // 2))
    py = min(1240 - arrow_img.height, ty2 + 10)
    dx, dy = int(-nudge * 0.45), int(nudge * 0.85)
  else:
    # Sits above bottom-screen text, slanted downward toward it
    px = max(44, min(860 - arrow_img.width, tx1 + int((tx2 - tx1) * 0.55) - arrow_img.width // 2))
    py = max(248, ty1 - arrow_img.height - 10)
    dx, dy = int(nudge * 0.45), int(-nudge * 0.85)
  _paste_with_alpha(frame_rgba, arrow_img, px + dx, py + dy, alpha_scale=alpha_01)