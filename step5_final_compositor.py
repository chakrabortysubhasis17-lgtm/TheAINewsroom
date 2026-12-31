import json
import os
import re
import subprocess
import time
import wave
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

TIMELINE_JSON = os.path.join("build", "timeline.json")
RAW_STUDIO_MP4 = os.path.join("build", "studio_3d_raw.mp4")
MASTER_AUDIO_MP3 = os.path.join("build", "master_voiceover.mp3")
SUBTITLES_ASS = os.path.join("build", "broadcast_subtitles.ass")

BGM_SEGMENTS_DIR = os.path.join("build", "bgm_segments")
MASTER_BGM_WAV = os.path.join("build", "master_bgm.wav")
MASTER_SFX_WAV = os.path.join("build", "master_sfx.wav")
SFX_DIR = r"D:\Projects\AINewsroom\sfx"
LOGO_PATH = r"D:\Projects\AINewsroom\logo.png"

TICKER_PNG = os.path.join("build", "ticker_strip.png")
TICKER_BADGE_PNG = os.path.join("build", "ticker_badge.png")
TOP_HEADER_PNG = os.path.join("build", "top_header.png")
TWINKLE_DOT_PNG = os.path.join("build", "live_twinkle_dot.png")
TWINKLE_DOT_MOV = os.path.join("build", "live_twinkle_dot.mov")
CHAPTER_FILL_PNG = os.path.join("build", "chapter_fill.png")
CHAPTER_GRID_PNG = os.path.join("build", "chapter_grid.png")
NOTIF_TOASTS_MOV = os.path.join("build", "notif_toasts.mov")

OUTPUT_DIR = "output"

CANVAS_W = 1080
CANVAS_H = 1920

HEADER_Y = 74
HEADER_H = 74
TICKER_Y = 152
TICKER_H = 52
TICKER_SPEED_PX_SEC = 160

BGM_FILES = {
    "BREAKING_TENSION": "breaking_tension.mp3",
    "DARK_INVESTIGATIVE": "dark_investigative.mp3",
    "TRIUMPH_SPORTS": "triumph_sports.mp3",
    "CULINARY_LIFESTYLE": "culinary_lifestyle.mp3",
    "AMBIENT_NIGHT": "ambient_night.mp3",
}


def load_font(size: int, bold: bool = True, mono: bool = False):
  fonts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
  candidates = (
      [
          os.path.join(fonts_dir, "Manrope-ExtraBold.ttf" if not mono else "Manrope-Bold.ttf"),
          os.path.join(fonts_dir, "DMSans-Bold.ttf"),
          os.path.join(fonts_dir, "Poppins-SemiBold.ttf"),
          r"C:\Windows\Fonts\segoeuib.ttf",
      ]
      if bold
      else [
          os.path.join(fonts_dir, "DMSans-Medium.ttf"),
          os.path.join(fonts_dir, "Poppins-Regular.ttf"),
          r"C:\Windows\Fonts\segoeui.ttf",
      ]
  )
  for path in candidates:
    if os.path.isfile(path):
      return ImageFont.truetype(path, size)
  return ImageFont.load_default()


def load_header_logo_badge(size: int = 64) -> Image.Image | None:
  """Auto-crops the golden circular AI emblem from logo.png with an anti-aliased circular mask."""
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


def _draw_centered_in_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font,
    fill: tuple[int, int, int, int],
):
  """Draws text dead-center both horizontally and vertically using true glyph bounding-box metrics."""
  x1, y1, x2, y2 = box
  bb = draw.textbbox((0, 0), text, font=font)
  tw, th = bb[2] - bb[0], bb[3] - bb[1]
  tx = x1 + ((x2 - x1) - tw) // 2 - bb[0]
  ty = y1 + ((y2 - y1) - th) // 2 - bb[1]
  draw.text((tx, ty), text, font=font, fill=fill)


def build_top_header_png(bulletin_title: str, edition_slot: str, out_png: str) -> int:
  """2050s Floating Spatial HUD Pill (ultra-slim translucent island — zero 1980s full-width cable header!)."""
  hud_h = 48
  img = Image.new("RGBA", (CANVAS_W, hud_h), (0, 0, 0, 0))
  draw = ImageDraw.Draw(img)
  slot_u = (edition_slot or "MORNING").upper()
  if slot_u == "PINK_BULLETIN":
    bg_rgba, edge_rgba, accent_rgba = (52, 18, 38, 198), (255, 206, 228, 120), (236, 72, 138, 255)
    label_txt = "THE AI NEWSROOM  •  PINK BULLETIN"
  elif slot_u == "OWLS_BOX":
    bg_rgba, edge_rgba, accent_rgba = (18, 14, 46, 202), (196, 152, 255, 120), (252, 198, 38, 255)
    label_txt = "THE AI NEWSROOM  •  OWL'S BOX"
  elif slot_u == "EVENING":
    bg_rgba, edge_rgba, accent_rgba = (12, 24, 34, 198), (255, 196, 168, 110), (234, 88, 42, 255)
    label_txt = "THE AI NEWSROOM  •  QUICK BITES"
  else:
    bg_rgba, edge_rgba, accent_rgba = (10, 20, 42, 198), (186, 214, 255, 110), (225, 29, 56, 255)
    label_txt = "THE AI NEWSROOM  •  MORNING RISER"

  f_hud = load_font(19, bold=True)
  bb = draw.textbbox((0, 0), label_txt, font=f_hud)
  tw = bb[2] - bb[0]
  pill_w = min(478, tw + 68)  # Leaves clean open air beside rightmost notification toast
  px1 = 44
  px2 = px1 + pill_w

  draw.rounded_rectangle([px1, 2, px2, hud_h - 2], radius=22, fill=bg_rgba, outline=edge_rgba, width=1)
  draw.rounded_rectangle([px1 + 2, 4, px2 - 2, hud_h - 4], radius=20, outline=(255, 255, 255, 34), width=1)
  draw.line([(px1 + 24, 3), (px2 - 24, 3)], fill=(255, 255, 255, 118), width=1)

  dot_x = px1 + 14
  draw.ellipse([dot_x + 1, (hud_h - 20) // 2, dot_x + 21, (hud_h + 20) // 2], fill=(accent_rgba[0], accent_rgba[1], accent_rgba[2], 78))
  draw.ellipse([dot_x + 4, (hud_h - 14) // 2, dot_x + 18, (hud_h + 14) // 2], fill=accent_rgba)
  _draw_centered_in_box(draw, (px1 + 38, 2, px2 - 14, hud_h - 2), label_txt, f_hud, (246, 250, 255, 248))

  img.save(out_png)
  return dot_x


def build_twinkle_dot_mov(out_mov: str):
  """Pre-renders 75 frames (2.50s = exact 2 cycles at 0.8Hz) of the pulsing live dot in <0.05s, eliminating FFmpeg geq."""
  import math
  size = 26
  base = Image.new("RGBA", (size, size), (0, 0, 0, 0))
  draw = ImageDraw.Draw(base)
  draw.ellipse([2, 2, size - 2, size - 2], fill=(255, 215, 190, 120))
  draw.ellipse([7, 7, size - 7, size - 7], fill=(255, 255, 255, 255))
  r_ch, g_ch, b_ch, a_ch = base.split()
  proc = subprocess.Popen(
      [
          "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
          "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{size}x{size}",
          "-pix_fmt", "rgba", "-r", "30", "-i", "-",
          "-c:v", "qtrle", "-pix_fmt", "argb", os.path.abspath(out_mov),
      ],
      stdin=subprocess.PIPE,
      stderr=subprocess.DEVNULL,
  )
  try:
    for fi in range(75):
      scale = 0.55 + 0.45 * math.sin(2.0 * math.pi * 0.8 * (fi / 30.0))
      fr = Image.merge("RGBA", (r_ch, g_ch, b_ch, a_ch.point(lambda p: int(p * scale))))
      proc.stdin.write(fr.tobytes())
  finally:
    proc.stdin.close()
    proc.wait()


def build_ticker_badge_png(out_png: str, label: str = "HIGHLIGHTS", edition_slot: str = ""):
  badge_w = 224
  slot_u = (edition_slot or "").upper()
  bg_col = (224, 78, 36, 255) if slot_u == "EVENING" else (210, 24, 42, 255)
  img = Image.new("RGBA", (badge_w, TICKER_H), bg_col)
  draw = ImageDraw.Draw(img)
  font_badge = load_font(22, bold=True)
  _draw_centered_in_box(draw, (0, 0, badge_w, TICKER_H), label, font_badge, (255, 255, 255, 255))
  img.save(out_png)


def build_chapter_progress_pngs(timeline: dict, edition_slot: str, fill_png: str, grid_png: str):
  """Generates a sleek 6px Instagram-Stories segmented chapter progress bar."""
  slot_u = (edition_slot or "").upper()
  fill_col = (248, 168, 204, 235) if slot_u == "PINK_BULLETIN" else ((252, 198, 38, 235) if slot_u == "OWLS_BOX" else (250, 198, 34, 245))
  Image.new("RGBA", (CANVAS_W, 6), fill_col).save(fill_png)

  grid = Image.new("RGBA", (CANVAS_W, 6), (0, 0, 0, 0))
  g_draw = ImageDraw.Draw(grid)
  total_d = max(1.0, float(timeline.get("total_duration_sec", 1.0)))
  seen_ranks = set()
  for b in timeline.get("beats", []):
    rk = b.get("story_rank", 0)
    if rk not in seen_ranks:
      seen_ranks.add(rk)
      sx = int((float(b.get("start_sec", 0.0)) / total_d) * CANVAS_W)
      if 6 < sx < CANVAS_W - 6:
        g_draw.rectangle([sx - 2, 0, sx + 2, 6], fill=(8, 12, 22, 255))
  grid.save(grid_png)


def build_synced_sfx_track(timeline: dict, edition_slot: str, out_wav: str) -> bool:
  """Newsroom SFX Engine: exact D:\\Projects\\AINewsroom\\sfx library, per-turn 1-min Headlines SFX, anti-metaphor guard & variant rotation."""
  sfx_root = SFX_DIR if os.path.isdir(SFX_DIR) else os.path.join(os.path.dirname(os.path.abspath(__file__)), "sfx")
  if not os.path.isdir(sfx_root):
    return False

  sr = 48000
  total_dur = max(1.0, float(timeline.get("total_duration_sec", 1.0)))
  total_samples = int(total_dur * sr) + sr
  mix = np.zeros((total_samples, 2), dtype=np.float32)
  pcm_cache: dict[str, np.ndarray] = {}
  slot_u = (edition_slot or "").upper()
  is_news_show = slot_u in ("MORNING", "EVENING")

  # Respect Chief Editor sfx_restraint_beats (solemn/tragic beats never play bright/upbeat cues)
  restraint_beats: set[str] = set()
  handoff_p = os.path.join("build", "production_handoff_plan.json")
  if os.path.isfile(handoff_p):
    try:
      with open(handoff_p, "r", encoding="utf-8") as hf:
        restraint_beats = set((((json.load(hf) or {}).get("step5_mix_directives") or {}).get("sfx_restraint_beats") or []))
    except Exception:
      restraint_beats = set()

  # Exact family map locked to files in D:\Projects\AINewsroom\sfx (auto-rotates variants!)
  SFX_FAMILIES: dict[str, list[str]] = {
      "alarm": ["alarm.mp3", "clock.mp3", "bells.mp3", "alert.mp3"],
      "alert": ["alert.mp3", "clock.mp3"],
      "explosion": ["explosion.mp3", "rumble.mp3", "impact.mp3"],
      "gunshot": ["gunshot.mp3", "impact.mp3"],
      "heartbeat": ["heartbeat.mp3", "rumble.mp3"],
      "slam": ["slam.mp3", "thud.mp3", "impact.mp3"],
      "impact": ["impact.mp3", "thud.mp3", "slam.mp3"],
      "thud": ["thud.mp3", "impact.mp3"],
      "glass_break": ["glass_break.mp3", "impact.mp3"],
      "screech": ["screech.mp3", "impact.mp3"],
      "wardrum": ["wardrum.mp3", "rumble.mp3"],
      "rumble": ["rumble.mp3", "thunder.mp3"],
      "clock": ["clock.mp3", "chime.mp3"],
      "loot": ["loot.mp3", "coin.mp3"],
      "coin": ["coin.mp3", "loot.mp3"],
      "steam_engine": ["steam_engine.mp3", "whoosh1.mp3"],
      "car": ["car1.mp3", "car2.mp3", "car.mp3"],
      "crowd_murmur": ["crowd_murmur.mp3", "market.mp3"],
      "market": ["market.mp3", "crowd_murmur.mp3"],
      "rain": ["rain.mp3", "heavyrain.mp3"],
      "heavyrain": ["heavyrain.mp3", "rain.mp3"],
      "thunder": ["thunder.mp3", "rumble.mp3"],
      "wind": ["wind1.mp3", "wind2.mp3", "wind3.mp3", "wind.mp3"],
      "ocean": ["ocean.mp3", "wind1.mp3"],
      "forest": ["forest.mp3", "wind1.mp3"],
      "crickets": ["crickets.mp3", "wind1.mp3"],
      "cooking": ["cooking1.mp3", "cooking2.mp3", "cooking3.mp3", "cooking.mp3"],
      "dishes": ["dishes.mp3", "cooking1.mp3"],
      "eating": ["eating.mp3", "dishes.mp3"],
      "cheer": ["cheer1.mp3", "cheer2.mp3", "cheer3.mp3", "cheer.mp3"],
      "disappointed": ["disappointed.mp3", "sigh.mp3"],
      "gasp": ["gasp.mp3", "short_breath_female.mp3"],
      "sigh": ["sigh.mp3", "short_breath_female.mp3"],
      "heartwarm": ["heartwarm.mp3", "chime.mp3"],
      "intimate": ["intimate.mp3", "heartwarm.mp3"],
      "sparkle": ["sparkle.mp3", "chime.mp3"],
      "chime": ["chime.mp3", "sparkle.mp3"],
      "interface": ["interface.mp3", "chime.mp3"],
      "gong": ["gong.mp3", "bells.mp3"],
      "bells": ["bells.mp3", "chime.mp3"],
      "achievement": ["achievement.mp3", "levelup.mp3"],
      "levelup": ["levelup.mp3", "achievement.mp3"],
      "intro": ["intro.mp3", "whoosh1.mp3"],
      "paper": ["paper1.mp3", "paper2.mp3", "paper3.mp3", "paper4.mp3", "paper.mp3"],
      "whoosh": ["whoosh1.mp3", "whoosh2.mp3", "whoosh3.mp3", "whoosh4.mp3", "whoosh.mp3"],
      "swish": ["swish.mp3", "whoosh1.mp3"],
      "footsteps": ["footsteps1.mp3", "footsteps2.mp3", "footsteps3.mp3", "footsteps.mp3"],
      "haunt": ["haunt.mp3", "heartbeat.mp3"],
  }
  SOLEMN_ALLOWED_KEYS = {"heartbeat", "rumble", "clock", "sigh", "rain", "wind", "bells", "paper"}
  family_cursor: dict[str, int] = {}

  def load_sfx(fname: str) -> np.ndarray | None:
    if fname in pcm_cache:
      return pcm_cache[fname]
    fpath = os.path.join(sfx_root, fname)
    if not os.path.isfile(fpath):
      return None
    try:
      raw = subprocess.check_output(
          [
              "ffmpeg", "-v", "error", "-i", fpath, "-t", "2.4",
              "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(sr), "-ac", "2", "pipe:1",
          ]
      )
      arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()
      # Peak-normalize every SFX clip to -2.5 dBFS so quiet MP3 files hit just as boldly as loud ones
      peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
      if peak > 1e-4:
        arr *= (0.75 / peak)
      if len(arr) > 2400:
        fi_n = min(len(arr) // 8, int(0.015 * sr))
        fo_n = min(len(arr) // 3, int(0.18 * sr))
        if fi_n > 1:
          arr[:fi_n] *= np.linspace(0.0, 1.0, fi_n, dtype=np.float32)[:, None]
        arr[-fo_n:] *= np.linspace(1.0, 0.0, fo_n, dtype=np.float32)[:, None]
      pcm_cache[fname] = arr
      return arr
    except Exception:
      return None

  def resolve_key_to_file(raw_key: str) -> tuple[str, str]:
    k = re.sub(r"\.mp3$", "", str(raw_key or "").strip().lower())
    if not k:
      return "", ""
    # Normalize numbered filenames (e.g. 'whoosh2' -> 'whoosh')
    base_k = re.sub(r"[1-5]$", "", k) if k not in SFX_FAMILIES else k
    cands = SFX_FAMILIES.get(k) or SFX_FAMILIES.get(base_k) or ([f"{k}.mp3"] if os.path.isfile(os.path.join(sfx_root, f"{k}.mp3")) else [])
    avail = [fn for fn in cands if os.path.isfile(os.path.join(sfx_root, fn))]
    if not avail:
      return "", ""
    idx_c = family_cursor.get(base_k, 0) % len(avail)
    family_cursor[base_k] = idx_c + 1
    return base_k, avail[idx_c]

  def is_metaphorical_or_unsafe(key: str, text_low: str, reg_up: str, is_restraint: bool) -> bool:
    if is_restraint and key not in SOLEMN_ALLOWED_KEYS:
      return True
    if not is_news_show and key in ("gunshot", "explosion", "wardrum", "screech", "alarm"):
      return True
    if slot_u == "PINK_BULLETIN" and key in ("cheer", "slam", "impact", "thud", "glass_break"):
      return True
    if key in ("cheer", "levelup", "achievement", "impact", "slam") and re.search(
        r"\b(meditat|breath|silence|calm|cortisol|mindful|sleep|insomnia|remedy|quiet|relax)\b",
        text_low,
    ):
      return True
    if key == "steam_engine" and not re.search(r"\b(train|rail|railway|metro|locomotive|station|howrah|sealdah|vande\s+bharat|express)\b", text_low):
      return True
    if key in ("car", "screech") and not re.search(r"\b(car|crash|road|highway|traffic|accident|skid|brake|drive|cab|taxi|runway|landing)\b", text_low):
      return True
    if key in ("cooking", "dishes", "eating") and reg_up not in ("CULINARY", "EATING_HABITS") and not re.search(r"\b(cook|bake|kitchen|cookie|dinner|food|dish|recipe|snack|pantry|broth|rice|curry|tea|meal)\b", text_low):
      return True
    if key in ("rain", "heavyrain", "thunder") and not re.search(r"\b(rain|storm|cyclone|thunder|monsoon|shower|downpour|flood)\b", text_low):
      return True
    if key == "explosion" and (
        re.search(r"\b(political\s+explosion|exploded\s+with\s+(?:anger|rage|laughter)|anger\s+exploded)\b", text_low)
        or not re.search(r"\b(blast|explosion|bomb|detonat|missile|airstrike|methane|earthquake)\b", text_low)
    ):
      return True
    if key == "gunshot" and not re.search(r"\b(gun|shot|shots|fired|firing|bullet|shootout|assassin|sniper)\b", text_low):
      return True
    if key == "loot" and not re.search(r"\b(loot|scam|fraud|cyber|hack|stolen|siphon|theft|rob|money|crore|bank)\b", text_low):
      return True
    if key == "alarm" and not re.search(r"\b(morning|wake|alarm|emergency|alert|scare|warning)\b", text_low):
      return True
    if key in ("cheer", "chime", "sparkle") and re.search(r"\b(dead|died|passes?\s+away|killed|murder|tragedy|hospital|amputat|trapped|blast|fire|shut\s+down|closed)\b", text_low):
      return True
    if reg_up in ("FASHION", "SELFIE", "BEAUTY_WEATHER") and key in ("gunshot", "wardrum", "explosion"):
      return True
    return False

  def infer_literal_sfx(text_low: str, reg_up: str, is_intro_turn: bool = False) -> tuple[str, float]:
    """Bold literal-event SFX matcher (normalized clips; mini-reel gets extra punch!)."""
    boost = 1.28 if is_intro_turn else 1.0
    if is_news_show or is_intro_turn:
      if re.search(r"\b(gunfire|gunshot|shots?\s+fired|shootout|firing|bullet)\b", text_low):
        return "gunshot", min(0.76, 0.56 * boost)
      if re.search(r"\b(blast|explosion|bomb|detonat|missile|airstrike|methane|mine\s+blast|earthquake)\b", text_low):
        return "explosion", min(0.78, 0.58 * boost)
      if re.search(r"\b(trapped|miners?|borehole|camera\s+into|hospital|baby\s+lost|icu|critical|scare|trolley\s+bag|heart|murder|chargesheet|aborted|diverted|mid-air)\b", text_low):
        return "heartbeat", min(0.76, 0.56 * boost)
      if re.search(r"\b(metro|blue\s+line|train|rail|howrah|sealdah|vande\s+bharat)\b", text_low):
        return "steam_engine", min(0.68, 0.50 * boost)
      if re.search(r"\b(crash|collis|skid|accident|braked|highway|car\s+hit|emergency\s+landing)\b", text_low):
        return "screech", min(0.70, 0.52 * boost)
      if re.search(r"\b(looted|hackers?|scam|fraud|cyber|welfare\s+money|crore\s+gone|stolen|siphoned|bank)\b", text_low):
        return "loot", min(0.72, 0.54 * boost)
      if re.search(r"\b(high\s+court|supreme\s+court|verdict|sentence|jailed|arrested|remand|banned|rejected\s+his\s+plea)\b", text_low):
        return "slam", min(0.72, 0.54 * boost)
      if re.search(r"\b(war|troops|paramilitary|machete|riot|clash|burns|burning|protest|border|invasion|strike)\b", text_low):
        return "wardrum", min(0.68, 0.50 * boost)
      if re.search(r"\b(snub|snubbed|refused|wrong\s+people|rejected|boycott|disappoint)\b", text_low):
        return "disappointed", min(0.68, 0.50 * boost)
      if re.search(r"\b(trophy|champion|victory|won\s+the|asia\s+cup|world\s+record|century|silenced)\b", text_low):
        return "cheer", min(0.68, 0.50 * boost)
      if re.search(r"\b(sip|mutual\s+fund|nifty|sensex|stock|rate\s+hike|gold|silver|rupee|bill)\b", text_low):
        return "coin", min(0.66, 0.48 * boost)
    if re.search(r"\b(heavy\s+rain|cyclone|thunder|storm|monsoon)\b", text_low):
      return "thunder", min(0.66, 0.48 * boost)
    if re.search(r"\b(dinner|broth|kitchen|recipe|rice|cook|bake|cookie|sizzle|food)\b", text_low):
      return "cooking", min(0.62, 0.46 * boost)
    if re.search(r"\b(cinema|movie|film|trailer|box\s+office|actor|star|ott|series|thriller|espionage|anime|litrpg|dare\s+devil)\b", text_low):
      return "impact", min(0.62, 0.48 * boost)
    if reg_up == "MARKETS":
      return "market", 0.46
    if reg_up == "BULLION":
      return "coin", 0.48
    if reg_up in ("CULINARY", "EATING_HABITS"):
      return "cooking", 0.46
    if reg_up == "ASTROLOGY":
      return "bells", 0.44
    if reg_up == "WEATHER":
      return "wind", 0.24
    if reg_up == "TRAVEL":
      return ("ocean" if any(w in text_low for w in ("river", "sea", "beach", "hooghly")) else "forest"), 0.44
    if reg_up == "LADIES_GYM":
      if re.search(r"\b(meditat|breath|silence|calm|cortisol|mindful|sleep|rest|journal)\b", text_low):
        return "heartwarm", 0.30
      return "levelup", 0.36
    if reg_up in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "SELFIE"):
      return "sparkle", 0.46
    if reg_up in ("OTT", "ANIME"):
      return "interface", 0.46
    if reg_up == "REMEDY":
      return "heartwarm", 0.44
    if reg_up in ("WOMEN_WINS", "COMEBACK"):
      return "achievement", 0.48
    if reg_up == "WELLNESS":
      return "clock", 0.42
    return ("whoosh" if is_intro_turn else ""), (0.46 if is_intro_turn else 0.0)

  placed = 0
  recent_keys: list[str] = []
  last_sfx_sec = -20.0
  last_react_sec = -30.0
  react_used_ranks: set = set()
  react_map = {
      "WARM_SIGH": ["sigh.mp3", "short_breath_female.mp3"],
      "SURPRISE_GASP": ["gasp.mp3", "short_breath_female.mp3"],
      "SOFT_CHUCKLE": ["short_breath_female1.mp3", "short_breath_female2.mp3"],
  }

  def place_cue(raw_key: str, at_sec: float, vol: float, min_gap: float, text_low: str, reg_up: str, is_restraint: bool, allow_repeat: bool = False) -> bool:
    nonlocal placed, last_sfx_sec
    if not raw_key or (at_sec - last_sfx_sec) < min_gap:
      return False
    base_k, fname = resolve_key_to_file(raw_key)
    if not fname or is_metaphorical_or_unsafe(base_k, text_low, reg_up, is_restraint):
      return False
    if not allow_repeat and base_k in recent_keys[-2:]:
      return False
    arr = load_sfx(fname)
    if arr is None or len(arr) == 0:
      return False
    eff_vol = min(vol, 0.44) if is_restraint else vol
    if slot_u in ("PINK_BULLETIN", "OWLS_BOX") and base_k in ("slam", "screech", "alert", "impact", "thud", "glass_break"):
      eff_vol = min(eff_vol, 0.32)
    pos = max(0, int(at_sec * sr))
    end = min(total_samples, pos + len(arr))
    if end <= pos:
      return False
    mix[pos:end] += arr[: end - pos] * eff_vol
    last_sfx_sec = at_sec
    recent_keys.append(base_k)
    placed += 1
    return True

  prev_rk = None
  prev_reg = None

  for b in timeline.get("beats", []):
    bid = str(b.get("beat_id", ""))
    rk = b.get("story_rank")
    reg_up = str(b.get("region", "")).upper()
    b_start = float(b.get("start_sec", 0.0))
    b_dur = float(b.get("duration_sec", 4.0))
    is_restraint = bid in restraint_beats
    is_new_seg = (rk != prev_rk) or (reg_up != prev_reg and reg_up in ("MARKETS", "BULLION", "CULINARY", "WEATHER", "WELLNESS", "ANIME", "ASTROLOGY"))
    prev_rk, prev_reg = rk, reg_up
    turns_b = b.get("dialogue_turns") or []
    beat_txt_low = f"{b.get('screen_headline', '')} {b.get('category', '')} {b.get('narration', '')}".lower()

    if bid == "beat_00_cold_open":
      place_cue("chime", b_start, 0.48, 0.0, beat_txt_low, reg_up, False, allow_repeat=True)
      continue

    if bid == "beat_99_outro":
      place_cue("heartwarm", b_start, 0.46, 0.0, beat_txt_low, reg_up, False, allow_repeat=True)
      continue

    # 1. 1:30 HEADLINES MINI-REEL: Bold open-air SFX firing inside every 0.44s sonic pocket!
    if bid == "beat_00_intro" and turns_b:
      total_w = sum(max(1, len(str(t.get("line", "")).split())) for t in turns_b)
      cum_w = 0
      for ti, t in enumerate(turns_b):
        t_line_low = str(t.get("line") or "").lower()
        if "sfx_pocket_sec_in_beat" in t:
          t_offset = float(t["sfx_pocket_sec_in_beat"])
        elif "start_sec_in_beat" in t:
          t_offset = max(0.0, float(t["start_sec_in_beat"]) - 0.12)
        else:
          t_offset = (cum_w / max(1, total_w)) * max(0.5, b_dur - 0.3)
        t_sec = b_start + t_offset
        if ti == 0:
          wake_key = "alarm" if slot_u == "MORNING" else ("sigh" if slot_u == "EVENING" else ("crickets" if slot_u == "OWLS_BOX" else "chime"))
          place_cue(str(t.get("sfx_cue") or wake_key), t_sec, 0.72, 0.0, t_line_low, reg_up, False, allow_repeat=True)
        else:
          req_k = str(t.get("sfx_cue") or "").strip()
          inf_k, inf_v = infer_literal_sfx(t_line_low, reg_up, is_intro_turn=True)
          use_k = req_k if req_k else inf_k
          intro_gap_s = 2.8 if not is_news_show else 1.5
          use_v = (0.34 if not is_news_show else 0.68) if req_k else (min(0.34, inf_v) if not is_news_show else max(0.58, inf_v))
          if not place_cue(use_k, t_sec, use_v, intro_gap_s, t_line_low, reg_up, False):
            if not (inf_k and inf_k != use_k and place_cue(inf_k, t_sec, (min(0.32, inf_v) if not is_news_show else max(0.54, inf_v)), intro_gap_s, t_line_low, reg_up, False)):
              place_cue("whoosh" if is_news_show else "chime", t_sec, (0.28 if not is_news_show else 0.48), intro_gap_s, t_line_low, reg_up, False, allow_repeat=True)
        cum_w += max(1, len(str(t.get("line", "")).split()))
      # Crisp studio sting on the 0.85s post-headlines branded bumper breather
      if b_dur >= 8.0:
        bumper_at = b_start + max(0.5, b_dur - 0.85)
        place_cue("whoosh" if is_news_show else "chime", bumper_at, 0.52, 0.0, beat_txt_low, reg_up, False, allow_repeat=True)
      continue

    # 2. STORY & UTILITY BEATS: Bold segment opener SFX + up to 1 mid-beat dramatic pocket SFX
    if is_new_seg and not (reg_up == "ASTROLOGY" and not bid.endswith("_1")):
      req_beat_k = str(b.get("sfx_cue") or "").strip()
      inf_beat_k, inf_beat_v = infer_literal_sfx(beat_txt_low, reg_up, is_intro_turn=False)
      use_bk = req_beat_k if req_beat_k else (inf_beat_k or ("interface" if reg_up == "WORLD" else "whoosh"))
      use_bv = 0.54 if req_beat_k else (inf_beat_v if inf_beat_k else 0.40)
      place_cue(use_bk, b_start, use_bv, 3.8, beat_txt_low, reg_up, is_restraint)

    # Check turns for explicit high-impact literal cues (firing inside their carved 0.34s pocket!)
    if turns_b:
      total_w = sum(max(1, len(str(t.get("line", "")).split())) for t in turns_b)
      cum_w = 0
      mid_placed = False
      for ti, t in enumerate(turns_b):
        t_line_low = str(t.get("line") or "").lower()
        if "sfx_pocket_sec_in_beat" in t:
          t_offset = float(t["sfx_pocket_sec_in_beat"])
        elif "start_sec_in_beat" in t:
          t_offset = float(t["start_sec_in_beat"])
        else:
          t_offset = (cum_w / max(1, total_w)) * max(0.5, b_dur - 0.3)
        t_sec = b_start + t_offset
        t_sfx = str(t.get("sfx_cue") or "").strip()
        if not mid_placed and t_sfx and (ti > 0 or not is_new_seg):
          if place_cue(t_sfx, t_sec, 0.56, 3.8, t_line_low, reg_up, is_restraint):
            mid_placed = True
        # Controlled female micro-reactions on Pink Bulletin / Owl's Box
        if slot_u in ("PINK_BULLETIN", "OWLS_BOX") and rk not in react_used_ranks and (t_sec - last_react_sec) >= 25.0:
          vr = str(t.get("vocal_react") or "").strip().upper()
          if vr in react_map:
            r_file = next((fn for fn in react_map[vr] if os.path.isfile(os.path.join(sfx_root, fn))), "")
            r_arr = load_sfx(r_file) if r_file else None
            if r_arr is not None and len(r_arr) > 0:
              pos = max(0, int(t_sec * sr))
              end = min(total_samples, pos + len(r_arr))
              if end > pos:
                mix[pos:end] += r_arr[: end - pos] * 0.30
                last_react_sec = t_sec
                react_used_ranks.add(rk)
                placed += 1
        cum_w += max(1, len(str(t.get("line", "")).split()))

  # Crisp tactile paper-flick layered on each falling Headlines card
  intro_start_offset = next(
      (float(b.get("start_sec", 0.0)) for b in timeline.get("beats", []) if b.get("beat_id") == "beat_00_intro"),
      0.0,
  )
  drop_times_json = os.path.join("build", "intro_drop_times.json")
  if os.path.isfile(drop_times_json):
    try:
      with open(drop_times_json, "r", encoding="utf-8") as dtf:
        drop_secs = json.load(dtf) or []
      for d_i, d_sec in enumerate(drop_secs):
        _, p_file = resolve_key_to_file("paper")
        arr = load_sfx(p_file) if p_file else None
        if arr is not None and len(arr) > 0:
          pos = max(0, int((intro_start_offset + float(d_sec)) * sr))
          end = min(total_samples, pos + len(arr))
          if end > pos:
            mix[pos:end] += arr[: end - pos] * 0.26
            placed += 1
    except Exception:
      pass

  # Mix action-synced micro-SFX exported by Step 4 (coin step hops, cliff thud, reindeer bells, rocket pops, smashes)
  icon_sfx_json = os.path.join("build", "floating_icon_sfx.json")
  if os.path.isfile(icon_sfx_json):
    try:
      with open(icon_sfx_json, "r", encoding="utf-8") as isf:
        last_ic_sec = -10.0
        for ev in sorted((json.load(isf) or []), key=lambda x: float(x.get("at_sec", 0.0))):
          ev_sec = float(ev.get("at_sec", 0.0))
          if (ev_sec - last_ic_sec) < 0.22:
            continue
          raw_ic_k = str(ev.get("sfx_key") or "").strip().lower()
          if slot_u == "PINK_BULLETIN" and raw_ic_k in ("cheer", "explosion", "slam", "thud", "impact", "screech", "rumble", "wardrum", "gunshot"):
            raw_ic_k = "sparkle" if raw_ic_k in ("cheer", "explosion") else "chime"
          _, ic_fn = resolve_key_to_file(raw_ic_k)
          arr = load_sfx(ic_fn) if ic_fn else None
          if arr is not None and len(arr) > 0:
            max_ic_v = 0.18 if slot_u == "PINK_BULLETIN" else (0.24 if slot_u == "OWLS_BOX" else 0.40)
            ev_vol = min(max_ic_v, max(0.12, float(ev.get("vol", 0.30))))
            pos = max(0, int(ev_sec * sr))
            end = min(total_samples, pos + len(arr))
            if end > pos:
              mix[pos:end] += arr[: end - pos] * ev_vol
              last_ic_sec = ev_sec
              placed += 1
    except Exception:
      pass

  if placed == 0:
    return False

  # Soft tanh saturation keeps stacked bold SFX clean and punchy with zero harsh digital clipping
  soft_mix = np.tanh(mix[: int(total_dur * sr)] * 1.15) * 0.94
  pcm16 = (np.clip(soft_mix, -0.96, 0.96) * 32767.0).astype(np.int16)
  with wave.open(out_wav, "wb") as wf:
    wf.setnchannels(2)
    wf.setsampwidth(2)
    wf.setframerate(sr)
    wf.writeframes(pcm16.tobytes())
  print(f"[Step 5B | SFX] Placed {placed} bold normalized newsroom SFX cues from {sfx_root} -> {out_wav}", flush=True)
  return os.path.isfile(out_wav) and os.path.getsize(out_wav) > 1000


def build_ticker_strip(headlines: list[str], out_png: str) -> int:
  cleaned = []
  for h in headlines:
    if not h:
      continue
    # Strip emojis & unsupported non-Latin glyphs so Arial Bold never renders '□□□' boxes
    safe_h = re.sub(r"[^\x20-\x7E₹°%–—’‘“”]", "", str(h))
    safe_h = re.sub(r"\s+", " ", safe_h).strip().upper()
    if len(safe_h) >= 12:
      cleaned.append(safe_h)
  if not cleaned:
    cleaned = ["STAY TUNED FOR BREAKING NATIONAL AND INTERNATIONAL UPDATES"]

  # Clean Arial bullet separator (zero missing-glyph boxes)
  ticker_text = "    •    ".join(cleaned) + "    •    "
  font = load_font(25, bold=True)

  dummy = Image.new("RGBA", (10, 10))
  single_width = max(CANVAS_W, int(ImageDraw.Draw(dummy).textlength(ticker_text, font=font)))

  # Tile ticker_text twice so scrolling loops seamlessly with ZERO empty gaps
  strip = Image.new("RGBA", (single_width + CANVAS_W, TICKER_H), (0, 0, 0, 0))
  draw = ImageDraw.Draw(strip)
  t_bb = draw.textbbox((0, 0), "HIGHLIGHTS 09", font=font)
  ty_mid = (TICKER_H - (t_bb[3] - t_bb[1])) // 2 - t_bb[1]
  draw.text((0, ty_mid), ticker_text, font=font, fill=(244, 248, 255, 255))
  draw.text((single_width, ty_mid), ticker_text, font=font, fill=(244, 248, 255, 255))
  strip.save(out_png)
  return single_width


def _smart_toast_case(raw_hl: str) -> str:
  """Converts ALL-CAPS wire headlines to clean Title Case while preserving Indian/global acronyms."""
  if not raw_hl.isupper():
    return raw_hl
  keep_caps = {
      "PM", "CM", "MP", "MLA", "US", "UK", "UN", "EU", "UP", "WB", "AI", "ED", "CBI", "RBI",
      "SEBI", "NSE", "BSE", "IMD", "ISRO", "IRCTC", "OTT", "BJP", "TMC", "DMK", "AAP", "KMC",
      "CESC", "UPI", "GST", "FIR", "FIRS", "IPL", "ISL", "WPL", "BCCI", "ICC", "IIT", "IIM",
      "AIIMS", "NDRF", "NIA", "DGCA", "LPG", "GDP", "SIP", "IPO", "SPF", "PCOS",
      "BSF", "BGB", "CISF", "CRPF", "IAF", "DRDO", "DA", "MEMU", "EMU", "SC", "HC", "LOC",
      "LAC", "EV", "SUV", "CCTV", "OTP", "KYC", "EMI", "FD", "IMF", "WHO", "WTO", "NASA",
      "T20I", "ODI", "NCERT", "CBSE", "ICSE", "UGC", "NEET", "JEE", "IT", "F1",
  }
  small_words = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "over", "the", "to", "with"}
  special_case = {"SPACEX": "SpaceX", "YOUTUBE": "YouTube", "IPHONE": "iPhone", "LITRPG": "LitRPG"}
  out_toks = []
  for idx_w, tok in enumerate(raw_hl.split()):
    core = tok.strip(".,!?:;\"'()–—-")
    cu = core.upper()
    if cu in special_case:
      out_toks.append(tok.replace(core, special_case[cu]))
    elif cu in keep_caps:
      out_toks.append(tok)
    elif idx_w > 0 and core.lower() in small_words:
      out_toks.append(tok.lower())
    else:
      out_toks.append(tok.capitalize())
  return " ".join(out_toks)


def build_notification_ticker_mov(headlines: list[str], edition_slot: str, out_mov: str) -> bool:
  """
  Non-distracting, low-contrast peripheral notification stack:
  - Stacks up to 3 slim muted items vertically at top-right (zero scroll/drop-down, zero bright white box).
  - Gently fades in place (0.7s), holds calmly, then slowly vanishes one-by-one (0.9s).
  """
  slot_u = (edition_slot or "").upper()
  # Remove top-right extra news notifications on Pink Bulletin & Owl's Box (clean uncluttered upper frame)
  if slot_u in ("PINK_BULLETIN", "OWLS_BOX"):
    return False

  cleaned = []
  for h in (headlines or []):
    safe_h = re.sub(r"[^\x20-\x7E₹°%–—’‘“”]", "", str(h or ""))
    safe_h = re.sub(r"\bBardwan\s+Memo\b", "Bardhaman MEMU", safe_h, flags=re.I)
    safe_h = re.sub(r"\s+", " ", safe_h).strip()
    if len(safe_h) >= 12:
      cleaned.append(_smart_toast_case(safe_h))
  if not cleaned:
    return False

  stack_w = 532
  slot_h = 54
  slot_gap = 6
  stack_h = slot_h * 2 + slot_gap  # 114px total (bigger 20px wrapped text, zero '...' truncation!)
  work_dir = os.path.join("build", "notif_toasts")
  os.makedirs(work_dir, exist_ok=True)

  # Crisp, distinct smoked-glass breaking-wire styling for Morning & Evening News
  if slot_u == "EVENING":
    bg_rgb, rim_rgb, rail_rgb, dot_rgb = (10, 22, 34), (255, 192, 148), (242, 108, 48), (255, 212, 72)
  else:
    bg_rgb, rim_rgb, rail_rgb, dot_rgb = (8, 16, 32), (164, 208, 255), (232, 38, 66), (255, 212, 72)

  f_txt = load_font(20, bold=True)

  def _render_single_row(txt: str) -> Image.Image:
    row = Image.new("RGBA", (stack_w, slot_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(row)
    d.rounded_rectangle([1, 1, stack_w - 2, slot_h - 2], radius=14, fill=(*bg_rgb, 208), outline=(*rim_rgb, 145), width=1)
    d.line([(16, 2), (stack_w - 16, 2)], fill=(255, 255, 255, 92), width=1)
    d.rounded_rectangle([7, 9, 12, slot_h - 9], radius=3, fill=(*rail_rgb, 255))
    d.ellipse([18, (slot_h - 8) // 2, 26, (slot_h + 8) // 2], fill=(*dot_rgb, 255))
    max_tw = stack_w - 48
    lines_w, cur_w = [], []
    for w_tk in txt.split():
      test_l = " ".join(cur_w + [w_tk])
      if d.textlength(test_l, font=f_txt) <= max_tw or not cur_w:
        cur_w.append(w_tk)
      else:
        lines_w.append(" ".join(cur_w))
        cur_w = [w_tk]
    if cur_w:
      lines_w.append(" ".join(cur_w))
    if len(lines_w) > 2:
      rem = " ".join(lines_w[1:]).split()
      while len(rem) > 2 and d.textlength(" ".join(rem) + "…", font=f_txt) > max_tw:
        rem.pop()
      lines_w = [lines_w[0], " ".join(rem).rstrip(",;:-") + "…"]
    if len(lines_w) == 1:
      bb = d.textbbox((0, 0), lines_w[0], font=f_txt)
      ty = (slot_h - (bb[3] - bb[1])) // 2 - bb[1]
      d.text((35, ty + 1), lines_w[0], font=f_txt, fill=(4, 8, 16, 220))
      d.text((34, ty), lines_w[0], font=f_txt, fill=(246, 250, 255, 252))
    else:
      ty = 5
      for ln_r in lines_w[:2]:
        d.text((35, ty + 1), ln_r, font=f_txt, fill=(4, 8, 16, 220))
        d.text((34, ty), ln_r, font=f_txt, fill=(246, 250, 255, 252))
        ty += 22
    return row

  def _compose_stack(slot_imgs: list[Image.Image | None], alphas: list[float]) -> Image.Image:
    canvas = Image.new("RGBA", (stack_w, stack_h), (0, 0, 0, 0))
    for si in range(2):
      im_s = slot_imgs[si]
      a_s = alphas[si]
      if im_s is None or a_s <= 0.02:
        continue
      if a_s < 0.99:
        r, g, b, a = im_s.split()
        a = a.point(lambda p: int(p * a_s))
        im_use = Image.merge("RGBA", (r, g, b, a))
      else:
        im_use = im_s
      canvas.alpha_composite(im_use, (0, si * (slot_h + slot_gap)))
    return canvas

  blank_bytes = Image.new("RGBA", (stack_w, stack_h), (0, 0, 0, 0)).tobytes()
  proc = subprocess.Popen(
      [
          "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
          "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{stack_w}x{stack_h}",
          "-pix_fmt", "rgba", "-r", "30", "-i", "-",
          "-c:v", "qtrle", "-pix_fmt", "argb", os.path.abspath(out_mov),
      ],
      stdin=subprocess.PIPE,
      stderr=subprocess.DEVNULL,
  )

  def _pipe_hold(img_bytes: bytes, sec: float):
    for _ in range(max(1, int(round(sec * 30)))):
      proc.stdin.write(img_bytes)

  def _pipe_fade(slot_imgs: list[Image.Image | None], a_from: list[float], a_to: list[float], n_frames: int):
    for fi in range(n_frames):
      t = (fi + 1) / float(n_frames)
      ease = t * t * (3.0 - 2.0 * t)
      cur_a = [a_from[k] + (a_to[k] - a_from[k]) * ease for k in range(2)]
      proc.stdin.write(_compose_stack(slot_imgs, cur_a).tobytes())

  items_use = cleaned[:12]
  try:
    _pipe_hold(blank_bytes, 3.0)
    for w_idx in range(0, len(items_use), 2):
      grp = items_use[w_idx : w_idx + 2]
      rows: list[Image.Image | None] = [_render_single_row(t) for t in grp] + [None] * (2 - len(grp))
      _pipe_fade(rows, [0.0, 0.0], [0.96, 0.0], 18)
      _pipe_hold(_compose_stack(rows, [0.96, 0.0]).tobytes(), 3.2)
      if rows[1] is not None:
        _pipe_fade(rows, [0.96, 0.0], [0.82, 0.96], 18)
        _pipe_hold(_compose_stack(rows, [0.82, 0.96]).tobytes(), 4.2)
        _pipe_fade(rows, [0.82, 0.96], [0.0, 0.96], 24)
        _pipe_hold(_compose_stack(rows, [0.0, 0.96]).tobytes(), 1.8)
        _pipe_fade(rows, [0.0, 0.96], [0.0, 0.0], 24)
      else:
        _pipe_fade(rows, [0.96, 0.0], [0.0, 0.0], 24)
      _pipe_hold(blank_bytes, 3.0)
  finally:
    proc.stdin.close()
    proc.wait()
  print(f"[Step 5A | Subtle 3-Stack Notifications] Built {len(items_use)} low-contrast fade items -> {out_mov}", flush=True)
  return os.path.isfile(out_mov) and os.path.getsize(out_mov) > 1000


def build_half_red_ticker_assets(
    headlines: list[str],
    edition_slot: str,
    shell_png: str,
    strip_png: str,
    cap_png: str,
) -> tuple[bool, int, int, int, int]:
  """
  Modern thin half-width crimson-red rolling ticker (504x44) for MORNING & EVENING News.
  Sits level beside the left brand pill (x=532, y=154) with smooth infinite FFmpeg scroll & feathered caps.
  Returns (ok, single_w, cap_w, view_w, bar_h).
  """
  slot_u = (edition_slot or "").upper()
  if slot_u in ("PINK_BULLETIN", "OWLS_BOX"):
    return False, 0, 0, 0, 0

  cleaned: list[str] = []
  for h in (headlines or []):
    safe_h = re.sub(r"[^\x20-\x7E₹°%–—’‘“”]", "", str(h or ""))
    safe_h = re.sub(r"\bBardwan\s+Memo\b", "Bardhaman MEMU", safe_h, flags=re.I)
    safe_h = re.sub(r"\s+", " ", safe_h).strip()
    if len(safe_h) >= 12:
      cleaned.append(_smart_toast_case(safe_h))
  if not cleaned:
    return False, 0, 0, 0, 0

  bar_w, bar_h = 504, 44
  cap_w = 88
  right_pad = 16
  view_w = bar_w - cap_w - right_pad  # 400px crisp rolling viewport

  red_bg = (204, 34, 44, 232) if slot_u == "EVENING" else (196, 18, 42, 234)
  cap_bg = (146, 10, 28, 248) if slot_u == "MORNING" else (156, 24, 28, 248)
  rim_col = (255, 166, 178, 172)

  # 1. Rounded modern red capsule shell (504x44)
  shell = Image.new("RGBA", (bar_w, bar_h), (0, 0, 0, 0))
  sd = ImageDraw.Draw(shell)
  sd.rounded_rectangle([1, 1, bar_w - 2, bar_h - 2], radius=21, fill=red_bg, outline=rim_col, width=1)
  sd.line([(22, 2), (bar_w - 22, 2)], fill=(255, 224, 228, 125), width=1)
  shell.save(shell_png)

  # 2. Seamless double-tiled white rolling text strip
  f_tk = load_font(19, bold=True)
  sep = "   •   "
  ticker_txt = sep.join(cleaned[:14]) + sep
  dummy = Image.new("RGBA", (10, 10))
  single_w = max(view_w + 40, int(ImageDraw.Draw(dummy).textlength(ticker_txt, font=f_tk)))

  strip = Image.new("RGBA", (single_w + view_w, bar_h), (0, 0, 0, 0))
  td = ImageDraw.Draw(strip)
  bb = td.textbbox((0, 0), "Breaking News 09", font=f_tk)
  ty_mid = (bar_h - (bb[3] - bb[1])) // 2 - bb[1]
  for x_off in (0, single_w):
    td.text((x_off + 1, ty_mid + 1), ticker_txt, font=f_tk, fill=(64, 4, 12, 185))
    td.text((x_off, ty_mid), ticker_txt, font=f_tk, fill=(255, 252, 248, 255))
  strip.save(strip_png)

  # 3. Left 'NEWS' cap + soft left/right inner fades clipped strictly to the capsule silhouette
  cap = Image.new("RGBA", (bar_w, bar_h), (0, 0, 0, 0))
  cd = ImageDraw.Draw(cap)
  cd.rounded_rectangle([1, 1, cap_w, bar_h - 2], radius=21, fill=cap_bg)
  cd.rectangle([cap_w - 20, 1, cap_w, bar_h - 2], fill=cap_bg)
  # Smooth 16px fade after left cap + 20px fade at right tip so letters enter/exit cleanly
  for dx in range(16):
    a_f = int(234 * (1.0 - dx / 15.0))
    cd.line([(cap_w + dx, 2), (cap_w + dx, bar_h - 3)], fill=(red_bg[0], red_bg[1], red_bg[2], a_f))
  for dx in range(22):
    a_f = int(238 * (dx / 21.0))
    rx = bar_w - 23 + dx
    cd.line([(rx, 2), (rx, bar_h - 3)], fill=(red_bg[0], red_bg[1], red_bg[2], a_f))
  # Crisp gold dot + 'LIVE' micro-tag inside left cap
  cd.ellipse([14, (bar_h - 8) // 2, 22, (bar_h + 8) // 2], fill=(255, 214, 72, 255))
  f_lbl = load_font(15, bold=True)
  _draw_centered_in_box(cd, (24, 2, cap_w - 4, bar_h - 2), "NEWS", f_lbl, (255, 255, 255, 255))
  cd.rounded_rectangle([1, 1, bar_w - 2, bar_h - 2], radius=21, outline=rim_col, width=1)
  cap_mask = Image.new("L", (bar_w, bar_h), 0)
  ImageDraw.Draw(cap_mask).rounded_rectangle([1, 1, bar_w - 2, bar_h - 2], radius=21, fill=255)
  cap.putalpha(ImageChops.multiply(cap.getchannel("A"), cap_mask))
  cap.save(cap_png)

  print(f"[Step 5A | Modern Half-Width Red Ticker] Built {len(cleaned[:14])} rolling wire headlines ({single_w}px).", flush=True)
  return True, single_w, cap_w, view_w, bar_h


def build_situational_bgm_track(timeline: dict, out_wav: str) -> bool:
  """Assembles a beat-synced multi-mood BGM bed from root MP3 stems."""
  os.makedirs(BGM_SEGMENTS_DIR, exist_ok=True)
  beats = timeline.get("beats", [])
  if not beats:
    return False

  spans = []
  for b in beats:
    is_intro_span = (b.get("beat_id") == "beat_00_intro")
    mood = str(b.get("bgm_mood", "BREAKING_TENSION")).upper()
    if mood not in BGM_FILES:
      mood = "BREAKING_TENSION"
    dur = float(b.get("duration_sec", 5.0))
    if spans and spans[-1]["mood"] == mood and spans[-1]["is_intro"] == is_intro_span:
      spans[-1]["duration"] += dur
    else:
      spans.append({"mood": mood, "duration": dur, "is_intro": is_intro_span})

  from concurrent.futures import ThreadPoolExecutor

  def _render_bgm_span(pair: tuple[int, dict]) -> str:
    idx, sp = pair
    src_mp3 = BGM_FILES[sp["mood"]]
    if not os.path.isfile(src_mp3):
      src_mp3 = BGM_FILES["BREAKING_TENSION"]
    if not os.path.isfile(src_mp3):
      return ""
    dur = max(0.5, sp["duration"])
    span_boost = "1.20" if sp["is_intro"] else "1.00"
    print(f"[Step 5B | BGM {idx + 1}/{len(spans)}] Rendering {sp['mood']} ({dur:.1f}s, gain={span_boost}x)...", flush=True)
    fade_out_start = max(0.0, dur - 0.45)
    seg_wav = os.path.abspath(os.path.join(BGM_SEGMENTS_DIR, f"bgm_span_{idx:02d}.wav"))
    af = (
        f"dynaudnorm=f=150:g=15,"
        f"volume={span_boost},"
        f"afade=t=in:st=0:d=0.30,"
        f"afade=t=out:st={fade_out_start:.3f}:d=0.45"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-stream_loop", "-1",
            "-i", os.path.abspath(src_mp3),
            "-t", f"{dur:.3f}",
            "-af", af,
            "-ar", "48000", "-ac", "2",
            seg_wav,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    return seg_wav

  with ThreadPoolExecutor(max_workers=min(4, len(spans))) as bgm_pool:
    seg_files = list(bgm_pool.map(_render_bgm_span, enumerate(spans)))
  if any(not s for s in seg_files):
    return False

  concat_txt = os.path.join("build", "concat_bgm.txt")
  with open(concat_txt, "w", encoding="utf-8") as cf:
    for sf in seg_files:
      cf.write(f"file '{sf.replace(chr(92), '/')}'\n")

  print(f"[Step 5B] Concatenating {len(seg_files)} BGM spans -> {out_wav}...", flush=True)
  subprocess.run(
      ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", os.path.abspath(out_wav)],
      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
  )
  return os.path.isfile(out_wav) and os.path.getsize(out_wav) > 1000


def apply_spectral_vocal_ducking(
    bgm_wav: str,
    voice_mp3: str,
    out_wav: str,
    bgm_vol: float = 0.24,
) -> bool:
  """
  Frequency-selective spectral ducking via scipy.signal: carves -8.5 dB ONLY from the 280Hz-3.2kHz vocal clash band
  during speech while keeping sub-bass warmth and airy highs rich (-1.8 dB). Falls back cleanly if scipy absent.
  """
  try:
    from scipy.signal import butter, sosfiltfilt
  except Exception:
    return False
  try:
    sr = 48000
    raw_bgm = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", os.path.abspath(bgm_wav), "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(sr), "-ac", "2", "pipe:1"]
    )
    raw_vox = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", os.path.abspath(voice_mp3), "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(sr), "-ac", "1", "pipe:1"]
    )
    bgm = np.frombuffer(raw_bgm, dtype=np.float32).reshape(-1, 2)
    vox = np.frombuffer(raw_vox, dtype=np.float32)
    n = min(len(bgm), len(vox))
    if n < sr:
      return False
    bgm = bgm[:n].copy()
    vox = vox[:n].copy()
    del raw_bgm, raw_vox

    # Zero-phase vocal-pocket isolation (in-place subtraction keeps peak RAM lean on 10-min reels)
    sos_mid = butter(4, [280.0, 3200.0], btype="bandpass", fs=sr, output="sos")
    bgm_mid = np.column_stack([sosfiltfilt(sos_mid, bgm[:, 0]), sosfiltfilt(sos_mid, bgm[:, 1])]).astype(np.float32)
    bgm -= bgm_mid
    bgm_rest = bgm

    # Fast 10ms RMS voice activity envelope smoothed with 120ms release
    hop = 480  # 10ms at 48kHz
    n_f = n // hop
    v_rms = np.sqrt(np.mean(vox[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-10)
    vad = np.clip((v_rms - 0.014) / 0.045, 0.0, 1.0)
    # Asymmetric attack/release smoothing
    env = np.empty_like(vad)
    cur = 0.0
    for i in range(len(vad)):
      target = float(vad[i])
      cur = cur + (target - cur) * (0.45 if target > cur else 0.085)
      env[i] = cur
    env_full = np.interp(np.arange(n, dtype=np.float32), np.arange(n_f, dtype=np.float32) * hop, env).astype(np.float32)

    mid_gain = (1.0 - 0.62 * env_full)[:, None]   # -8.4 dB in vocal pocket when speaking
    rest_gain = (1.0 - 0.19 * env_full)[:, None]  # -1.8 dB gentle tuck on bass & highs
    ducked = (bgm_rest * rest_gain + bgm_mid * mid_gain) * float(bgm_vol)
    del bgm_rest, bgm_mid, vox, env_full
    pcm16 = (np.clip(ducked, -0.96, 0.96) * 32767.0).astype(np.int16)
    del ducked
    with wave.open(out_wav, "wb") as wf:
      wf.setnchannels(2)
      wf.setsampwidth(2)
      wf.setframerate(sr)
      wf.writeframes(pcm16.tobytes())
    print(f"[Step 5B | Spectral Ducking] Carved 280Hz-3.2kHz vocal pocket cleanly -> {out_wav}", flush=True)
    return os.path.isfile(out_wav) and os.path.getsize(out_wav) > 1000
  except Exception as exc:
    print(f"[Step 5B | Spectral Ducking Fallback] Using FFmpeg sidechain ({str(exc)[:80]})", flush=True)
    return False


def render_final_broadcast():
  for required in (TIMELINE_JSON, RAW_STUDIO_MP4, MASTER_AUDIO_MP3, SUBTITLES_ASS):
    if not os.path.isfile(required):
      raise FileNotFoundError(f"Missing required artifact: {required}")

  os.makedirs(OUTPUT_DIR, exist_ok=True)
  with open(TIMELINE_JSON, "r", encoding="utf-8") as f:
    timeline = json.load(f)

  total_duration = float(timeline["total_duration_sec"])
  edition_id = timeline.get("edition_id") or "final_news"
  edition_slot = timeline.get("edition_slot") or "DAILY"
  bulletin_title = timeline.get("bulletin_title", "INDIA & WORLD NEWS")
  ticker_headlines = timeline.get("ticker_headlines", [])

  final_reel_mp4 = os.path.join(OUTPUT_DIR, f"{edition_id}_reel.mp4")

  slot_u = edition_slot.upper()
  build_chapter_progress_pngs(timeline, edition_slot, CHAPTER_FILL_PNG, CHAPTER_GRID_PNG)

  print("Step 5B: Assembling timeline-synced situational BGM & micro-SFX tracks...")
  has_bgm = build_situational_bgm_track(timeline, MASTER_BGM_WAV)
  has_sfx = build_synced_sfx_track(timeline, edition_slot, MASTER_SFX_WAV)

  ass_rel = SUBTITLES_ASS.replace("\\", "/")
  fonts_rel = "assets/fonts"
  sub_filter = f"subtitles='{ass_rel}':fontsdir='{fonts_rel}'"
  dur_str = f"{total_duration:.3f}"
  intro_beats = [b for b in timeline.get("beats", []) if b.get("beat_id") == "beat_00_intro"]
  intro_end_sec = float(intro_beats[0].get("end_sec", 0.0)) if intro_beats else 0.0
  intro_end_str = f"{intro_end_sec:.3f}"
  after_intro = f"gte(t\\,{intro_end_str})"

  print(f"Step 5A: 2050s Spatial Full-Bleed HUD + Modern Half-Width Red Ticker for {edition_slot}...", flush=True)
  dot_x = build_top_header_png(bulletin_title, edition_slot, TOP_HEADER_PNG)
  build_twinkle_dot_mov(TWINKLE_DOT_MOV)
  tk_shell_png = os.path.join("build", "half_ticker_shell.png")
  tk_strip_png = os.path.join("build", "half_ticker_strip.png")
  tk_cap_png = os.path.join("build", "half_ticker_cap.png")
  has_red_ticker, tk_single_w, tk_cap_w, tk_view_w, tk_bar_h = build_half_red_ticker_assets(
      ticker_headlines, edition_slot, tk_shell_png, tk_strip_png, tk_cap_png
  )
  hud_y = 152
  bar_y = 138

  # Inputs: 0=raw_mp4, 1=voice, 2=hud_pill (0.55s fade -> repeat), 3=twinkle_dot.mov (no geq!), 4=chap_fill, 5=chap_grid
  cmd = [
      "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-stats",
      "-i", os.path.abspath(RAW_STUDIO_MP4),
      "-i", os.path.abspath(MASTER_AUDIO_MP3),
      "-loop", "1", "-framerate", "30", "-t", "0.55", "-i", os.path.abspath(TOP_HEADER_PNG),
      "-stream_loop", "-1", "-t", dur_str, "-i", os.path.abspath(TWINKLE_DOT_MOV),
      "-loop", "1", "-framerate", "30", "-t", "0.55", "-i", os.path.abspath(CHAPTER_FILL_PNG),
      "-loop", "1", "-framerate", "30", "-t", "0.55", "-i", os.path.abspath(CHAPTER_GRID_PNG),
  ]
  voice_idx = 1
  next_idx = 6
  tk_shell_idx = tk_strip_idx = tk_cap_idx = None
  if has_red_ticker:
    tk_shell_idx = next_idx
    tk_strip_idx = next_idx + 1
    tk_cap_idx = next_idx + 2
    cmd.extend([
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(tk_shell_png),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(tk_strip_png),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(tk_cap_png),
    ])
    next_idx += 3

  # Show breaking red rolling ticker ONLY during hard-news stories (clean over Rashifal, Weather, Bullion, Markets & Outro)
  _special_regs_s5 = {"ASTROLOGY", "WEATHER", "MARKETS", "BULLION", "CULINARY", "WELLNESS", "REMEDY", "JOIN THE DEBATE"}
  news_only_end_sec = intro_end_sec
  for _bs5 in timeline.get("beats", []):
    _bid5 = str(_bs5.get("beat_id", ""))
    _reg5 = str(_bs5.get("region", "")).upper()
    if _bid5 in ("beat_00_cold_open", "beat_00_intro"):
      continue
    if _bid5 == "beat_99_outro" or _reg5 in _special_regs_s5:
      break
    news_only_end_sec = max(news_only_end_sec, float(_bs5.get("end_sec", news_only_end_sec)))
  notif_enable = (
      f"between(t\\,{intro_end_str}\\,{news_only_end_sec:.3f})"
      if news_only_end_sec > intro_end_sec + 1.0
      else "0"
  )
  last_v_tag = "[v_bar_done]" if has_red_ticker else "[v_out]"
  notif_chain = (
      f"[{tk_shell_idx}:v]format=rgba[tk_shell];"
      f"[{tk_strip_idx}:v]format=rgba,crop=w={tk_view_w}:h={tk_bar_h}:x='mod(t*105\\,{tk_single_w})':y=0[tk_roll];"
      f"[{tk_cap_idx}:v]format=rgba[tk_cap];"
      f"[tk_shell][tk_roll]overlay=x={tk_cap_w}:y=0:shortest=1[tk_mid];"
      f"[tk_mid][tk_cap]overlay=x=0:y=0:shortest=1[tk_bar];"
      f"[v_bar_done][tk_bar]overlay=x=532:y={hud_y + 2}:shortest=1:enable='{notif_enable}'[v_out];"
      if has_red_ticker
      else ""
  )
  video_chain = (
      f"[{voice_idx}:a]aformat=channel_layouts=stereo,asplit=2[vox_main][vox_sc];"
      f"[0:v]{sub_filter},drawbox=x=0:y={bar_y}:w=1080:h=6:color=#0F172A@0.55:t=fill:enable='{after_intro}'[v_sub];"
      f"[2:v]format=rgba,fade=t=in:st=0:d=0.45:alpha=1,setpts=PTS+{intro_end_str}/TB[hud_fade];"
      f"[v_sub][hud_fade]overlay=x=0:y={hud_y}:eof_action=repeat:enable='{after_intro}'[v_hud];"
      f"[3:v]format=rgba,fade=t=in:st={intro_end_str}:d=0.45:alpha=1[dot_pulse];"
      f"[v_hud][dot_pulse]overlay=x={dot_x - 2}:y={hud_y + 11}:shortest=1:enable='{after_intro}'[v_dot];"
      f"[4:v]format=rgba,fade=t=in:st=0:d=0.45:alpha=1,setpts=PTS+{intro_end_str}/TB[cf_fade];"
      f"[v_dot][cf_fade]overlay=x='-1080+1080*t/{dur_str}':y={bar_y}:eof_action=repeat:enable='{after_intro}'[v_b2];"
      f"[5:v]format=rgba,fade=t=in:st=0:d=0.45:alpha=1,setpts=PTS+{intro_end_str}/TB[cg_fade];"
      f"[v_b2][cg_fade]overlay=x=0:y={bar_y}:eof_action=repeat:enable='{after_intro}'{last_v_tag};"
      f"{notif_chain}"
  )

  bgm_idx = None
  sfx_idx = None
  bgm_vol_f = 0.15 if slot_u == "OWLS_BOX" else (0.13 if slot_u == "PINK_BULLETIN" else 0.24)
  spectral_bgm_wav = os.path.join("build", "master_bgm_spectral.wav")
  used_spectral_duck = bool(
      has_bgm and apply_spectral_vocal_ducking(MASTER_BGM_WAV, MASTER_AUDIO_MP3, spectral_bgm_wav, bgm_vol=bgm_vol_f)
  )
  if has_bgm:
    bgm_idx = next_idx
    cmd.extend(["-i", os.path.abspath(spectral_bgm_wav if used_spectral_duck else MASTER_BGM_WAV)])
    next_idx += 1
  if has_sfx:
    sfx_idx = next_idx
    cmd.extend(["-i", os.path.abspath(MASTER_SFX_WAV)])
    next_idx += 1

  mix_inputs = ["[vox_main]"]
  audio_parts = []
  if bgm_idx is not None:
    if used_spectral_duck:
      audio_parts.append(f"[vox_sc]anullsink;[{bgm_idx}:a]aformat=channel_layouts=stereo[bgm_ducked];")
    else:
      audio_parts.append(
          f"[{bgm_idx}:a]aformat=channel_layouts=stereo,volume={bgm_vol_f:.2f}[bgm_base];"
          f"[bgm_base][vox_sc]sidechaincompress=threshold=0.04:ratio=3.0:attack=14:release=110:makeup=1.05[bgm_ducked];"
      )
    mix_inputs.append("[bgm_ducked]")
  else:
    audio_parts.append("[vox_sc]anullsink;")

  if sfx_idx is not None:
    audio_parts.append(f"[{sfx_idx}:a]aformat=channel_layouts=stereo[sfx_st];")
    mix_inputs.append("[sfx_st]")

  if len(mix_inputs) == 1:
    audio_parts.append("[vox_main]anull[a_out]")
  else:
    audio_parts.append(
        f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=0:normalize=0,"
        f"alimiter=limit=0.96:attack=5:release=50:level=disabled[a_out]"
    )

  audio_chain = "".join(audio_parts)
  cmd.extend([
      "-filter_complex", video_chain + audio_chain,
      "-map", "[v_out]", "-map", "[a_out]",
      "-t", dur_str,
      "-c:v", "libx264", "-preset", "veryfast", "-b:v", "4800k", "-maxrate", "6000k", "-bufsize", "10000k", "-pix_fmt", "yuv420p",
      "-c:a", "aac", "-b:a", "192k",
      os.path.abspath(final_reel_mp4),
  ])

  t_comp = time.perf_counter()
  print(
      f"Step 5C: Compositing final 1080x1920 broadcast reel ({total_duration:.1f}s, bgm={has_bgm}) via FFmpeg...",
      flush=True,
  )
  subprocess.run(cmd, check=True)
  print(f"[Step 5C] Final FFmpeg composite finished in {time.perf_counter() - t_comp:.1f}s.", flush=True)

  print("\n" + "=" * 70)
  print(f"FINAL EDITION REEL READY: {final_reel_mp4} ({total_duration:.2f}s)")
  print(f"Edition: {edition_id}")
  print(f"Title:   {timeline.get('bulletin_title')}")
  print(f"Caption: {timeline.get('social_caption')}")


if __name__ == "__main__":
  render_final_broadcast()