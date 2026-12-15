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
CHAPTER_FILL_PNG = os.path.join("build", "chapter_fill.png")
CHAPTER_GRID_PNG = os.path.join("build", "chapter_grid.png")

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


def load_font(size: int, bold: bool = True):
  fonts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
  candidates = (
      [
          os.path.join(fonts_dir, "Poppins-SemiBold.ttf"),
          r"C:\Windows\Fonts\trebucbd.ttf",
          r"C:\Windows\Fonts\segoeuib.ttf",
          r"C:\Windows\Fonts\arialbd.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
      ]
      if bold
      else [
          os.path.join(fonts_dir, "Poppins-Regular.ttf"),
          r"C:\Windows\Fonts\trebuc.ttf",
          r"C:\Windows\Fonts\segoeui.ttf",
          r"C:\Windows\Fonts\arial.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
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
  """Modern 2026 borderless translucent header with pixel-perfect visual centering across all pills."""
  img = Image.new("RGBA", (CANVAS_W, HEADER_H), (0, 0, 0, 0))
  draw = ImageDraw.Draw(img)
  slot_u = (edition_slot or "").upper()
  is_evening = slot_u == "EVENING"

  hdr_fill = (12, 26, 34, 232) if is_evening else (10, 22, 46, 232)
  pill_fill = (224, 78, 36, 255) if is_evening else (214, 26, 44, 255)
  draw.rectangle([0, 0, CANVAS_W, HEADER_H], fill=hdr_fill)
  draw.rectangle([0, HEADER_H - 2, CANVAS_W, HEADER_H], fill=(255, 255, 255, 36))

  pill_y1, pill_y2 = 13, HEADER_H - 13
  edge_pad = 28

  # Left: Sleek dark pill wordmark ("THE AI NEWSROOM")
  font_brand = load_font(21, bold=True)
  brand_txt = "THE AI NEWSROOM"
  b_bb = draw.textbbox((0, 0), brand_txt, font=font_brand)
  brand_w = (b_bb[2] - b_bb[0]) + 36
  draw.rounded_rectangle(
      [edge_pad, pill_y1, edge_pad + brand_w, pill_y2],
      radius=24, fill=(22, 38, 68, 238), outline=(145, 180, 230, 95), width=2,
  )
  _draw_centered_in_box(draw, (edge_pad, pill_y1, edge_pad + brand_w, pill_y2), brand_txt, font_brand, (255, 255, 255, 255))

  # Center-Left: Balanced DAILY pill with properly spaced pulsing dot (size=26)
  live_x1 = edge_pad + brand_w + 12
  font_daily = load_font(21, bold=True)
  d_bb = draw.textbbox((0, 0), "DAILY", font=font_daily)
  daily_tw = d_bb[2] - d_bb[0]
  dot_x = live_x1 + 12
  live_x2 = live_x1 + 42 + daily_tw + 18
  draw.rounded_rectangle([live_x1, pill_y1, live_x2, pill_y2], radius=24, fill=pill_fill)
  _draw_centered_in_box(draw, (live_x1 + 40, pill_y1, live_x2 - 12, pill_y2), "DAILY", font_daily, (255, 255, 255, 255))

  # Right: Translucent frosted Show Name pill (symmetrical edge padding & dead-center text)
  slot_txt = "QUICK EVENING BITES" if is_evening else "MORNING RISER"
  font_slot = load_font(19 if len(slot_txt) > 15 else 21, bold=True)
  s_bb = draw.textbbox((0, 0), slot_txt, font=font_slot)
  slot_w = (s_bb[2] - s_bb[0]) + 38
  slot_x2 = CANVAS_W - edge_pad
  slot_x1 = slot_x2 - slot_w
  draw.rounded_rectangle(
      [slot_x1, pill_y1, slot_x2, pill_y2],
      radius=24, fill=(255, 255, 255, 36), outline=(255, 255, 255, 80), width=1,
  )
  _draw_centered_in_box(draw, (slot_x1, pill_y1, slot_x2, pill_y2), slot_txt, font_slot, (246, 250, 255, 255))

  # Center: Bulletin topic title dead-centered between DAILY and Show Name pills
  gap_x1 = live_x2 + 16
  gap_x2 = slot_x1 - 16
  max_title_w = gap_x2 - gap_x1
  clean_title = re.sub(
      r"^(?:MORNING|EVENING|NIGHTLY|AFTERNOON)\s+(?:BRIEFING|EDITION|NEWS|BULLETIN|RISER)\s*[:|\-–—]\s*",
      "",
      bulletin_title.upper(),
  ).strip()
  if max_title_w > 130 and clean_title:
    t_size = 20
    font_title = load_font(t_size, bold=True)
    while t_size > 16 and draw.textlength(clean_title, font=font_title) > max_title_w:
      t_size -= 1
      font_title = load_font(t_size, bold=True)
    if draw.textlength(clean_title, font=font_title) > max_title_w:
      words = clean_title.split()
      while len(words) > 2 and draw.textlength(" ".join(words) + "...", font=font_title) > max_title_w:
        words.pop()
      clean_title = " ".join(words).rstrip(",:-") + "..."
    _draw_centered_in_box(draw, (gap_x1, pill_y1, gap_x2, pill_y2), clean_title, font_title, (226, 238, 252, 238))

  img.save(out_png)
  return dot_x


def build_twinkle_dot_png(out_png: str):
  size = 26
  img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
  draw = ImageDraw.Draw(img)
  draw.ellipse([2, 2, size - 2, size - 2], fill=(255, 215, 190, 120))
  draw.ellipse([7, 7, size - 7, size - 7], fill=(255, 255, 255, 255))
  img.save(out_png)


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
  """Mixes subtle, beat-synced cues from D:\\Projects\\AINewsroom\\sfx via NumPy (zero extra packages)."""
  sfx_root = SFX_DIR if os.path.isdir(SFX_DIR) else os.path.join(os.path.dirname(os.path.abspath(__file__)), "sfx")
  if not os.path.isdir(sfx_root):
    return False

  sr = 48000
  total_dur = max(1.0, float(timeline.get("total_duration_sec", 1.0)))
  total_samples = int(total_dur * sr) + sr
  mix = np.zeros((total_samples, 2), dtype=np.float32)
  pcm_cache: dict[str, np.ndarray] = {}
  slot_u = (edition_slot or "").upper()

  def load_sfx(fname: str) -> np.ndarray | None:
    if fname in pcm_cache:
      return pcm_cache[fname]
    fpath = os.path.join(sfx_root, fname)
    if not os.path.isfile(fpath):
      return None
    try:
      raw = subprocess.check_output(
          [
              "ffmpeg", "-v", "error", "-i", fpath, "-t", "2.0",
              "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(sr), "-ac", "2", "pipe:1",
          ]
      )
      arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()
      if len(arr) > 4800:
        fade_n = min(len(arr) // 3, int(0.14 * sr))
        arr[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
      pcm_cache[fname] = arr
      return arr
    except Exception:
      return None

  def _pick_existing(candidates: list[str], fallback: str = "whoosh1.mp3") -> str:
    for fn in candidates:
      if fn and os.path.isfile(os.path.join(sfx_root, fn)):
        return fn
    return fallback

  def pick_beat_sfx_plan(b: dict, is_new_segment: bool, b_idx: int) -> list[tuple[str, float, float]]:
    """Returns [(filename, volume, offset_ratio)] — situational entry cue + optional subtle mid-beat accent."""
    bid = str(b.get("beat_id", ""))
    reg = str(b.get("region", "")).upper()
    emo = str(b.get("emotion", "")).upper()
    dur = float(b.get("duration_sec", 5.0))
    txt = f"{b.get('screen_headline', '')} {b.get('category', '')} {b.get('narration', '')}".lower()
    cue_hint = os.path.basename(str(b.get("sfx_cue") or "").strip())

    if bid == "beat_00_intro":
      if slot_u == "PINK_BULLETIN":
        return [(_pick_existing(["intimate.mp3", "sparkle.mp3"]), 0.25, 0.0)]
      if slot_u == "OWLS_BOX":
        return [(_pick_existing(["crickets.mp3", "intro.mp3"]), 0.22, 0.0)]
      return [(_pick_existing(["intro.mp3", "alert.mp3"]), 0.24, 0.0)]
    if bid == "beat_99_outro":
      return [(_pick_existing(["heartwarm.mp3", "chime.mp3"]), 0.24, 0.0)]

    # 1. Explicit Gemini situational cue if verified on disk
    entry_file = ""
    entry_vol = 0.20
    if cue_hint.endswith(".mp3") and os.path.isfile(os.path.join(sfx_root, cue_hint)):
      entry_file = cue_hint
      entry_vol = 0.21 if is_new_segment else 0.15

    # 2. Content-aware semantic mapping across your full SFX folder
    bonus_rank = 8 if slot_u == "PINK_BULLETIN" else 6
    if not entry_file:
      if slot_u in ("PINK_BULLETIN", "OWLS_BOX") and int(b.get("story_rank", 0)) == bonus_rank and is_new_segment:
        entry_file, entry_vol = _pick_existing(["heartwarm.mp3", "chime.mp3"]), 0.24
      elif reg == "LADIES_GYM":
        entry_file, entry_vol = _pick_existing(["levelup.mp3", "cheer1.mp3", "sparkle.mp3"]), 0.19
      elif reg == "EATING_HABITS":
        entry_file, entry_vol = _pick_existing(["cooking1.mp3", "dishes.mp3", "sparkle.mp3"]), 0.18
      elif re.search(r"\b(blast|explosion|detonat|bomb|fire|missile|strike)\b", txt):
        entry_file, entry_vol = _pick_existing(["explosion.mp3", "rumble.mp3", "impact.mp3"]), 0.19
      elif re.search(r"\b(brick|shatter|smash|window|glass|crash|accident|collis)\b", txt):
        entry_file, entry_vol = _pick_existing(["glass_break.mp3", "impact.mp3", "thud.mp3"]), 0.19
      elif re.search(r"\b(gunshot|shoot|firing|encounter|bullet)\b", txt):
        entry_file, entry_vol = _pick_existing(["impact.mp3", "alert.mp3"]), 0.19
      elif re.search(r"\b(protest|clash|mob|rally|convoy|march|crowd|standoff)\b", txt):
        entry_file, entry_vol = _pick_existing(["crowd_murmur.mp3", "wardrum.mp3", "alert.mp3"]), 0.18
      elif re.search(r"\b(court|judge|verdict|bill|law|assembly|parliament|summon|arrest|ban)\b", txt):
        entry_file, entry_vol = _pick_existing(["slam.mp3", f"paper{(b_idx % 4) + 1}.mp3", "gong.mp3"]), 0.20
      elif re.search(r"\b(war|army|defence|defense|border|ceasefire|troops|military)\b", txt):
        entry_file, entry_vol = _pick_existing(["wardrum.mp3", "rumble.mp3", "alert.mp3"]), 0.18
      elif re.search(r"\b(heavy\s+rain|cyclone|thunder|storm|lightning)\b", txt):
        entry_file, entry_vol = _pick_existing(["thunder.mp3", "heavyrain.mp3", "rain.mp3"]), 0.18
      elif re.search(r"\b(rain|drizzle|monsoon|wet|umbrella)\b", txt):
        entry_file, entry_vol = _pick_existing(["rain.mp3", "drip.mp3", "wind1.mp3"]), 0.17
      elif re.search(r"\b(beach|coast|sea|digha|mandarmani|ocean|wave|boat|river)\b", txt):
        entry_file, entry_vol = _pick_existing(["ocean.mp3", "splash.mp3", "wind2.mp3"]), 0.18
      elif re.search(r"\b(hill|mountain|darjeeling|shimla|manali|forest|valley|trek|sittong|ziro)\b", txt):
        entry_file, entry_vol = _pick_existing(["forest.mp3", f"wind{(b_idx % 3) + 1}.mp3"]), 0.18
      elif re.search(r"\b(train|metro|railway|sealdah|howrah|express)\b", txt):
        entry_file, entry_vol = _pick_existing(["steam_engine.mp3", "car1.mp3"]), 0.16
      elif re.search(r"\b(drive|traffic|highway|commute|taxi|car|road\s+trip)\b", txt):
        entry_file, entry_vol = _pick_existing([f"car{(b_idx % 2) + 1}.mp3", "wind1.mp3"]), 0.16
      elif reg == "MARKETS" or re.search(r"\b(nifty|sensex|stock|dalal\s+street|shares|market)\b", txt):
        entry_file, entry_vol = _pick_existing(["market.mp3", "coin.mp3", "interface.mp3"]), 0.19
      elif reg == "BULLION" or re.search(r"\b(gold|silver|jewell|bullion|24k|22k)\b", txt):
        entry_file, entry_vol = _pick_existing(["coin.mp3", "sparkle.mp3", "chime.mp3"]), 0.21
      elif reg == "CULINARY" or re.search(r"\b(dinner|cook|recipe|kitchen|fry|spice|dish|khichdi|biryani|snack)\b", txt):
        entry_file, entry_vol = _pick_existing([f"cooking{(b_idx % 3) + 1}.mp3", "cooking.mp3", "dishes.mp3"]), 0.18
      elif reg == "SPORTS_OTT" or re.search(r"\b(cricket|football|goal|match|wicket|test|century|medal|trophy|won)\b", txt):
        entry_file, entry_vol = _pick_existing([f"cheer{(b_idx % 3) + 1}.mp3", "cheer.mp3", "achievement.mp3"]), 0.17
      elif reg in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION"):
        entry_file, entry_vol = _pick_existing(["sparkle.mp3", "swish.mp3"]), 0.21
      elif reg == "SELFIE":
        entry_file, entry_vol = _pick_existing(["interface.mp3", "sparkle.mp3", "chime.mp3"]), 0.20
      elif reg == "ASTROLOGY":
        entry_file, entry_vol = _pick_existing(["chime.mp3", "bells.mp3", "sparkle.mp3"]), 0.19
      elif reg == "REMEDY":
        entry_file, entry_vol = _pick_existing(["heartwarm.mp3", "crackle.mp3", "chime.mp3"]), 0.19
      elif reg in ("WOMEN_WINS", "COMEBACK"):
        entry_file, entry_vol = _pick_existing(["achievement.mp3" if emo == "PROUD_TRIUMPHANT" else "heartwarm.mp3", "bells.mp3"]), 0.21
      elif reg in ("OTT", "ANIME"):
        entry_file, entry_vol = _pick_existing(["interface.mp3", "levelup.mp3", "teleport.mp3"]), 0.19
      elif reg in ("WEATHER", "TRAVEL"):
        entry_file, entry_vol = _pick_existing([f"wind{(b_idx % 3) + 1}.mp3", "wind.mp3"]), 0.16
      elif reg == "WELLNESS" or re.search(r"\b(tomorrow|watchlist|deadline|morning|schedule)\b", txt):
        entry_file, entry_vol = _pick_existing(["clock.mp3", "chime.mp3"]), 0.18
      elif is_new_segment and b.get("story_rank") == 1:
        entry_file, entry_vol = _pick_existing(["alert.mp3", "impact.mp3"]), 0.20
      elif not is_new_segment:
        entry_file, entry_vol = _pick_existing(["swish.mp3" if slot_u == "PINK_BULLETIN" else f"whoosh{(b_idx % 4) + 1}.mp3"]), 0.15
      else:
        entry_file, entry_vol = _pick_existing([f"whoosh{(b_idx % 4) + 1}.mp3", "whoosh.mp3"]), 0.18

    cues: list[tuple[str, float, float]] = [(entry_file, entry_vol, 0.0)]

    # 3. Subtle mid-beat accent cue on longer beats (>= 9.5s)
    if dur >= 9.5:
      mid_file, mid_vol = "", 0.13
      if emo == "PROUD_TRIUMPHANT" and reg in ("WOMEN_WINS", "COMEBACK", "SPORTS_OTT"):
        mid_file, mid_vol = _pick_existing(["reward.mp3", "bells.mp3"]), 0.15
      elif emo == "TENSE_URGENT" and reg in ("WEST_BENGAL", "INDIA", "WORLD"):
        mid_file, mid_vol = _pick_existing(["heartbeat.mp3", f"paper{(b_idx % 4) + 1}.mp3"]), 0.13
      elif emo == "PLAYFUL_TEASING" and slot_u in ("PINK_BULLETIN", "OWLS_BOX"):
        mid_file, mid_vol = _pick_existing(["gasp.mp3" if b_idx % 2 == 0 else "sparkle.mp3"]), 0.13
      elif reg == "CULINARY":
        mid_file, mid_vol = _pick_existing(["dishes.mp3", "crackle.mp3"]), 0.13
      elif reg == "WEATHER" and slot_u == "OWLS_BOX":
        mid_file, mid_vol = _pick_existing(["crickets.mp3", "wind2.mp3"]), 0.12
      if mid_file and mid_file != entry_file:
        cues.append((mid_file, mid_vol, 0.42))
    return cues

  placed = 0
  prev_rk = None
  for idx, b in enumerate(timeline.get("beats", [])):
    rk = b.get("story_rank")
    is_new_seg = rk != prev_rk
    prev_rk = rk
    b_start = float(b.get("start_sec", 0.0))
    b_dur = float(b.get("duration_sec", 4.0))
    for fname, vol, off_ratio in pick_beat_sfx_plan(b, is_new_seg, idx):
      arr = load_sfx(fname)
      if arr is None or len(arr) == 0:
        continue
      pos = max(0, int((b_start + b_dur * off_ratio) * sr))
      end = min(total_samples, pos + len(arr))
      if end > pos:
        mix[pos:end] += arr[: end - pos] * vol
        placed += 1

  # Layer soft tactile paper-flick SFX onto each falling portrait card during the stacked intro
  drop_times_json = os.path.join("build", "intro_drop_times.json")
  if os.path.isfile(drop_times_json):
    try:
      with open(drop_times_json, "r", encoding="utf-8") as dtf:
        drop_secs = json.load(dtf) or []
      for d_i, d_sec in enumerate(drop_secs):
        p_file = _pick_existing([f"paper{(d_i % 4) + 1}.mp3", "swish.mp3", "whoosh1.mp3"], fallback="")
        arr = load_sfx(p_file) if p_file else None
        if arr is not None and len(arr) > 0:
          pos = max(0, int(float(d_sec) * sr))
          end = min(total_samples, pos + len(arr))
          if end > pos:
            mix[pos:end] += arr[: end - pos] * 0.14
            placed += 1
    except Exception:
      pass

  if placed == 0:
    return False

  pcm16 = (np.clip(mix[: int(total_dur * sr)], -0.95, 0.95) * 32767.0).astype(np.int16)
  with wave.open(out_wav, "wb") as wf:
    wf.setnchannels(2)
    wf.setsampwidth(2)
    wf.setframerate(sr)
    wf.writeframes(pcm16.tobytes())
  print(f"[Step 5B | SFX] Placed {placed} subtle SFX cues from {sfx_root} -> {out_wav}", flush=True)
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


def build_situational_bgm_track(timeline: dict, out_wav: str) -> bool:
  """Assembles a beat-synced multi-mood BGM bed from root MP3 stems."""
  os.makedirs(BGM_SEGMENTS_DIR, exist_ok=True)
  beats = timeline.get("beats", [])
  if not beats:
    return False

  spans = []
  for b in beats:
    mood = str(b.get("bgm_mood", "BREAKING_TENSION")).upper()
    if mood not in BGM_FILES:
      mood = "BREAKING_TENSION"
    dur = float(b.get("duration_sec", 5.0))
    if spans and spans[-1]["mood"] == mood:
      spans[-1]["duration"] += dur
    else:
      spans.append({"mood": mood, "duration": dur})

  seg_files = []
  for idx, sp in enumerate(spans):
    src_mp3 = BGM_FILES[sp["mood"]]
    if not os.path.isfile(src_mp3):
      src_mp3 = BGM_FILES["BREAKING_TENSION"]
    if not os.path.isfile(src_mp3):
      return False

    dur = max(0.5, sp["duration"])
    print(f"[Step 5B | BGM {idx + 1}/{len(spans)}] Rendering {sp['mood']} ({dur:.1f}s)...", flush=True)
    fade_out_start = max(0.0, dur - 0.45)
    seg_wav = os.path.abspath(os.path.join(BGM_SEGMENTS_DIR, f"bgm_span_{idx:02d}.wav"))

    af = (
        f"dynaudnorm=f=150:g=15,"
        f"afade=t=in:st=0:d=0.40,"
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
    seg_files.append(seg_wav)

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
  is_tickerless = slot_u in ("PINK_BULLETIN", "OWLS_BOX")
  build_chapter_progress_pngs(timeline, edition_slot, CHAPTER_FILL_PNG, CHAPTER_GRID_PNG)

  print("Step 5B: Assembling timeline-synced situational BGM & micro-SFX tracks...")
  has_bgm = build_situational_bgm_track(timeline, MASTER_BGM_WAV)
  has_sfx = build_synced_sfx_track(timeline, edition_slot, MASTER_SFX_WAV)

  ass_rel = SUBTITLES_ASS.replace("\\", "/")
  dur_str = f"{total_duration:.3f}"

  if is_tickerless:
    print(f"Step 5A: {edition_slot} full-height tickerless mode (chapter bar + clean subtitles only)...", flush=True)
    # Inputs: 0=raw_mp4, 1=voice, 2=chap_fill, 3=chap_grid, [4=bgm], [4/5=sfx]
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-stats",
        "-i", os.path.abspath(RAW_STUDIO_MP4),
        "-i", os.path.abspath(MASTER_AUDIO_MP3),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(CHAPTER_FILL_PNG),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(CHAPTER_GRID_PNG),
    ]
    voice_idx = 1
    next_idx = 4
    video_chain = (
        f"[{voice_idx}:a]aformat=channel_layouts=stereo,asplit=2[vox_main][vox_sc];"
        f"[0:v]subtitles='{ass_rel}',drawbox=x=0:y=64:w=1080:h=6:color=#0F172A@0.55:t=fill[v_sub];"
        f"[v_sub][2:v]overlay=x='-1080+1080*t/{dur_str}':y=64:shortest=1[v_b2];"
        f"[v_b2][3:v]overlay=x=0:y=64:shortest=1[v_out];"
    )
  else:
    print(f"Step 5A: Building modern borderless {edition_slot} header, slim HIGHLIGHTS ticker & chapter bar...", flush=True)
    dot_x = build_top_header_png(bulletin_title, edition_slot, TOP_HEADER_PNG)
    build_twinkle_dot_png(TWINKLE_DOT_PNG)
    build_ticker_badge_png(TICKER_BADGE_PNG, label="HIGHLIGHTS", edition_slot=edition_slot)
    strip_width = build_ticker_strip(ticker_headlines, TICKER_PNG)
    intro_beats = [b for b in timeline.get("beats", []) if b.get("beat_id") == "beat_00_intro"]
    intro_end_sec = float(intro_beats[0].get("end_sec", 0.0)) if intro_beats else 0.0
    intro_end_str = f"{intro_end_sec:.3f}"
    after_intro = f"gte(t\\,{intro_end_str})"
    x_expr = f"-mod(max(0\\,t-{intro_end_str})*{TICKER_SPEED_PX_SEC}\\, {strip_width})"
    ticker_hex = "#0C222C@0.92" if slot_u == "EVENING" else "#0E1C36@0.92"

    # Inputs: 0=raw_mp4, 1=hdr, 2=dot, 3=ticker, 4=badge, 5=voice, 6=chap_fill, 7=chap_grid, [8=bgm], [8/9=sfx]
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-stats",
        "-i", os.path.abspath(RAW_STUDIO_MP4),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(TOP_HEADER_PNG),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(TWINKLE_DOT_PNG),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(TICKER_PNG),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(TICKER_BADGE_PNG),
        "-i", os.path.abspath(MASTER_AUDIO_MP3),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(CHAPTER_FILL_PNG),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(CHAPTER_GRID_PNG),
    ]
    voice_idx = 5
    next_idx = 8
    video_chain = (
        f"[{voice_idx}:a]aformat=channel_layouts=stereo,asplit=2[vox_main][vox_sc];"
        f"[0:v]subtitles='{ass_rel}'[v_sub];"
        f"[v_sub][1:v]overlay=x=0:y={HEADER_Y}:shortest=1[v_hdr];"
        f"[2:v]format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='alpha(X,Y)*(0.58+0.42*sin(2*PI*0.8*T))'[dot_pulse];"
        f"[v_hdr][dot_pulse]overlay=x={dot_x}:y={HEADER_Y + (HEADER_H - 26) // 2}:shortest=1[v_dot];"
        f"[v_dot]drawbox=x=0:y={TICKER_Y}:w=1080:h={TICKER_H}:color={ticker_hex}:t=fill:enable='{after_intro}',"
        f"drawbox=x=0:y=206:w=1080:h=6:color=#0F172A@0.80:t=fill:enable='{after_intro}'[v_bar];"
        f"[3:v]crop=w={strip_width + 856}:h={TICKER_H}:x=0:y=0[tk_trim];"
        f"[v_bar][tk_trim]overlay=x='224{x_expr}':y={TICKER_Y}:shortest=1:enable='{after_intro}'[v_scroll];"
        f"[v_scroll][4:v]overlay=x=0:y={TICKER_Y}:shortest=1:enable='{after_intro}'[v_b1];"
        f"[v_b1][6:v]overlay=x='-1080+1080*t/{dur_str}':y=206:shortest=1:enable='{after_intro}'[v_b2];"
        f"[v_b2][7:v]overlay=x=0:y=206:shortest=1:enable='{after_intro}'[v_out];"
    )

  bgm_idx = None
  sfx_idx = None
  if has_bgm:
    bgm_idx = next_idx
    cmd.extend(["-i", os.path.abspath(MASTER_BGM_WAV)])
    next_idx += 1
  if has_sfx:
    sfx_idx = next_idx
    cmd.extend(["-i", os.path.abspath(MASTER_SFX_WAV)])
    next_idx += 1

  mix_inputs = ["[vox_main]"]
  audio_parts = []
  if bgm_idx is not None:
    bgm_vol = "0.15" if slot_u == "PINK_BULLETIN" else ("0.17" if slot_u == "OWLS_BOX" else "0.24")
    audio_parts.append(
        f"[{bgm_idx}:a]aformat=channel_layouts=stereo,volume={bgm_vol}[bgm_base];"
        f"[bgm_base][vox_sc]sidechaincompress=threshold=0.03:ratio=4.0:attack=15:release=220[bgm_ducked];"
    )
    mix_inputs.append("[bgm_ducked]")
  else:
    audio_parts.append(f"[vox_sc]anullsink;")

  if sfx_idx is not None:
    audio_parts.append(f"[{sfx_idx}:a]aformat=channel_layouts=stereo[sfx_st];")
    mix_inputs.append("[sfx_st]")

  if len(mix_inputs) == 1:
    audio_parts.append("[vox_main]anull[a_out]")
  else:
    audio_parts.append(
        f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=0:normalize=0[a_out]"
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