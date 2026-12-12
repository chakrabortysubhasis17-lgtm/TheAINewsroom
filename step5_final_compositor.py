import json
import os
import subprocess
import time
import wave
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TIMELINE_JSON = os.path.join("build", "timeline.json")
RAW_STUDIO_MP4 = os.path.join("build", "studio_3d_raw.mp4")
MASTER_AUDIO_MP3 = os.path.join("build", "master_voiceover.mp3")
SUBTITLES_ASS = os.path.join("build", "broadcast_subtitles.ass")

BGM_SEGMENTS_DIR = os.path.join("build", "bgm_segments")
MASTER_BGM_WAV = os.path.join("build", "master_bgm.wav")
MASTER_SFX_WAV = os.path.join("build", "master_sfx.wav")
SFX_DIR = r"D:\Projects\AINewsroom\sfx"

TICKER_PNG = os.path.join("build", "ticker_strip.png")
TICKER_BADGE_PNG = os.path.join("build", "ticker_badge.png")
TOP_HEADER_PNG = os.path.join("build", "top_header.png")
TWINKLE_DOT_PNG = os.path.join("build", "live_twinkle_dot.png")
CHAPTER_FILL_PNG = os.path.join("build", "chapter_fill.png")
CHAPTER_GRID_PNG = os.path.join("build", "chapter_grid.png")

OUTPUT_DIR = "output"

CANVAS_W = 1080
CANVAS_H = 1920

HEADER_Y = 82
HEADER_H = 86
TICKER_Y = 174
TICKER_H = 84
TICKER_SPEED_PX_SEC = 230

BGM_FILES = {
    "BREAKING_TENSION": "breaking_tension.mp3",
    "DARK_INVESTIGATIVE": "dark_investigative.mp3",
    "TRIUMPH_SPORTS": "triumph_sports.mp3",
    "CULINARY_LIFESTYLE": "culinary_lifestyle.mp3",
    "AMBIENT_NIGHT": "ambient_night.mp3",
}


def load_font(size: int, bold: bool = True):
  candidates = (
      [
          r"C:\Windows\Fonts\arialbd.ttf",
          r"C:\Windows\Fonts\segoeui.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
      ]
      if bold
      else [
          r"C:\Windows\Fonts\arial.ttf",
          r"C:\Windows\Fonts\segoeui.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
      ]
  )
  for path in candidates:
    if os.path.isfile(path):
      return ImageFont.truetype(path, size)
  return ImageFont.load_default()


def build_top_header_png(bulletin_title: str, edition_slot: str, out_png: str):
  img = Image.new("RGBA", (CANVAS_W, HEADER_H), (0, 0, 0, 0))
  draw = ImageDraw.Draw(img)
  slot_u = (edition_slot or "").upper()

  if slot_u == "PINK_BULLETIN":
    hdr_fill, hdr_out, pill_fill = (48, 12, 34, 242), (244, 114, 182, 255), (190, 24, 93, 255)
  elif slot_u == "OWLS_BOX":
    hdr_fill, hdr_out, pill_fill = (24, 14, 56, 242), (168, 85, 247, 255), (109, 40, 217, 255)
  else:
    hdr_fill, hdr_out, pill_fill = (10, 18, 36, 238), (65, 125, 215, 255), (215, 24, 40, 255)

  draw.rounded_rectangle(
      [24, 4, CANVAS_W - 24, HEADER_H - 4],
      radius=14,
      fill=hdr_fill,
      outline=hdr_out,
      width=2,
  )

  # LIVE pill
  draw.rounded_rectangle([38, 14, 178, HEADER_H - 14], radius=10, fill=pill_fill)
  font_live = load_font(33, bold=True)
  draw.text((84, 26), "LIVE", font=font_live, fill=(255, 255, 255, 255))

  # Gold Edition Pill (MORNING / PINK BULLETIN / EVENING / OWL'S BOX)
  slot_map = {"PINK_BULLETIN": "PINK BULLETIN", "OWLS_BOX": "OWL'S BOX"}
  slot_txt = slot_map.get((edition_slot or "").upper(), (edition_slot or "DAILY").upper())
  font_slot = load_font(25, bold=True)
  slot_w = int(draw.textlength(slot_txt, font=font_slot)) + 28
  slot_x2 = CANVAS_W - 38
  slot_x1 = slot_x2 - slot_w
  draw.rounded_rectangle([slot_x1, 18, slot_x2, HEADER_H - 18], radius=8, fill=(245, 180, 35, 255))
  draw.text((slot_x1 + 14, 30), slot_txt, font=font_slot, fill=(15, 23, 42, 255))

  # Center Bulletin Title (shrink font gently from 31px to 24px before truncating)
  clean_title = bulletin_title.upper()
  max_title_w = slot_x1 - 208
  t_size = 31
  font_title = load_font(t_size, bold=True)
  while t_size > 24 and draw.textlength(clean_title, font=font_title) > max_title_w:
    t_size -= 1
    font_title = load_font(t_size, bold=True)
  if draw.textlength(clean_title, font=font_title) > max_title_w:
    words = clean_title.split()
    while len(words) > 2 and draw.textlength(" ".join(words) + "...", font=font_title) > max_title_w:
      words.pop()
    clean_title = " ".join(words).rstrip(",:-") + "..."
  draw.text((196, 27 + (31 - t_size) // 2), clean_title, font=font_title, fill=(242, 248, 255, 255))

  img.save(out_png)


def build_twinkle_dot_png(out_png: str):
  size = 34
  img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
  draw = ImageDraw.Draw(img)
  draw.ellipse([2, 2, size - 2, size - 2], fill=(255, 235, 150, 120))
  draw.ellipse([7, 7, size - 7, size - 7], fill=(255, 255, 255, 255))
  img.save(out_png)


def build_ticker_badge_png(out_png: str, label: str = "TOP WIRES", edition_slot: str = ""):
  badge_w = 236
  slot_u = (edition_slot or "").upper()
  bg_col = (112, 14, 62, 255) if slot_u == "PINK_BULLETIN" else ((46, 16, 101, 255) if slot_u == "OWLS_BOX" else (122, 6, 20, 255))
  img = Image.new("RGBA", (badge_w, TICKER_H), bg_col)
  draw = ImageDraw.Draw(img)
  draw.rectangle([badge_w - 5, 0, badge_w, TICKER_H], fill=(245, 180, 35, 255))
  font_badge = load_font(30, bold=True)
  draw.text((18, 27), label, font=font_badge, fill=(255, 255, 255, 255))
  img.save(out_png)


def build_chapter_progress_pngs(timeline: dict, edition_slot: str, fill_png: str, grid_png: str):
  """Generates a sleek 8px Instagram-Stories segmented chapter progress bar."""
  slot_u = (edition_slot or "").upper()
  fill_col = (244, 114, 182, 255) if slot_u == "PINK_BULLETIN" else ((251, 191, 36, 255) if slot_u == "OWLS_BOX" else (245, 180, 35, 255))
  Image.new("RGBA", (CANVAS_W, 8), fill_col).save(fill_png)

  grid = Image.new("RGBA", (CANVAS_W, 8), (0, 0, 0, 0))
  g_draw = ImageDraw.Draw(grid)
  total_d = max(1.0, float(timeline.get("total_duration_sec", 1.0)))
  seen_ranks = set()
  for b in timeline.get("beats", []):
    rk = b.get("story_rank", 0)
    if rk not in seen_ranks:
      seen_ranks.add(rk)
      sx = int((float(b.get("start_sec", 0.0)) / total_d) * CANVAS_W)
      if 6 < sx < CANVAS_W - 6:
        g_draw.rectangle([sx - 2, 0, sx + 2, 8], fill=(8, 12, 22, 255))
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

  def pick_beat_sfx(b: dict, is_new_segment: bool, b_idx: int) -> tuple[str, float]:
    bid = str(b.get("beat_id", ""))
    reg = str(b.get("region", "")).upper()
    emo = str(b.get("emotion", "")).upper()
    if bid == "beat_00_intro":
      return ("intimate.mp3", 0.24) if slot_u == "PINK_BULLETIN" else ("intro.mp3", 0.20)
    if bid == "beat_99_outro":
      return ("heartwarm.mp3", 0.22) if slot_u in ("PINK_BULLETIN", "OWLS_BOX") else ("chime.mp3", 0.18)
    if not is_new_segment:
      if reg in ("WOMEN_WINS", "COMEBACK") and emo == "PROUD_TRIUMPHANT":
        return ("achievement.mp3", 0.18)
      if slot_u == "PINK_BULLETIN":
        return ("swish.mp3", 0.13)
      return (f"whoosh{(b_idx % 3) + 1}.mp3", 0.14)
    if slot_u in ("PINK_BULLETIN", "OWLS_BOX") and int(b.get("story_rank", 0)) == 6:
      return ("heartwarm.mp3", 0.22)
    if reg in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION"):
      return ("sparkle.mp3", 0.20)
    if reg in ("SELFIE", "ASTROLOGY", "REMEDY"):
      return ("chime.mp3", 0.18)
    if reg in ("WOMEN_WINS", "COMEBACK"):
      return ("heartwarm.mp3", 0.20)
    if reg in ("OTT", "ANIME"):
      return ("interface.mp3", 0.18)
    if reg in ("BULLION", "MARKETS"):
      return ("coin.mp3", 0.18)
    if reg == "SPORTS_OTT":
      return ("cheer.mp3", 0.14)
    if reg == "CULINARY":
      return ("cooking.mp3", 0.14)
    if reg in ("WEATHER", "TRAVEL"):
      return ("wind.mp3", 0.13)
    if b.get("story_rank") == 1:
      return ("alert.mp3", 0.16)
    return (f"whoosh{(b_idx % 3) + 1}.mp3", 0.16)

  placed = 0
  prev_rk = None
  for idx, b in enumerate(timeline.get("beats", [])):
    rk = b.get("story_rank")
    is_new_seg = rk != prev_rk
    prev_rk = rk
    fname, vol = pick_beat_sfx(b, is_new_seg, idx)
    arr = load_sfx(fname)
    if arr is None or len(arr) == 0:
      continue
    pos = max(0, int(float(b.get("start_sec", 0.0)) * sr))
    end = min(total_samples, pos + len(arr))
    if end > pos:
      mix[pos:end] += arr[: end - pos] * vol
      placed += 1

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
  cleaned = [h.strip().upper() for h in headlines if h and h.strip()]
  if not cleaned:
    cleaned = ["STAY TUNED FOR BREAKING NATIONAL AND INTERNATIONAL UPDATES"]

  # Clean Arial bullet separator (zero missing-glyph boxes)
  ticker_text = "    •    ".join(cleaned) + "    •    "
  font = load_font(38, bold=True)

  dummy = Image.new("RGBA", (10, 10))
  single_width = max(CANVAS_W, int(ImageDraw.Draw(dummy).textlength(ticker_text, font=font)))

  # Tile ticker_text twice so scrolling loops seamlessly with ZERO empty red-bar gaps
  strip = Image.new("RGBA", (single_width + CANVAS_W, TICKER_H), (0, 0, 0, 0))
  draw = ImageDraw.Draw(strip)
  draw.text((0, 22), ticker_text, font=font, fill=(255, 255, 255, 255))
  draw.text((single_width, 22), ticker_text, font=font, fill=(255, 255, 255, 255))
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
  print(f"Step 5A: Building {edition_slot} LIVE header, twinkling dot, ticker & chapter bar...")
  build_top_header_png(bulletin_title, edition_slot, TOP_HEADER_PNG)
  build_twinkle_dot_png(TWINKLE_DOT_PNG)
  badge_lbl = "HIGHLIGHTS" if slot_u in ("PINK_BULLETIN", "OWLS_BOX") else "TOP WIRES"
  build_ticker_badge_png(TICKER_BADGE_PNG, label=badge_lbl, edition_slot=edition_slot)
  strip_width = build_ticker_strip(ticker_headlines, TICKER_PNG)
  build_chapter_progress_pngs(timeline, edition_slot, CHAPTER_FILL_PNG, CHAPTER_GRID_PNG)

  print("Step 5B: Assembling timeline-synced situational BGM & micro-SFX tracks...")
  has_bgm = build_situational_bgm_track(timeline, MASTER_BGM_WAV)
  has_sfx = build_synced_sfx_track(timeline, edition_slot, MASTER_SFX_WAV)

  ass_rel = SUBTITLES_ASS.replace("\\", "/")
  x_expr = f"-mod(t*{TICKER_SPEED_PX_SEC}\\, {strip_width})"
  dur_str = f"{total_duration:.3f}"

  ticker_hex = "#9D174D@0.96" if slot_u == "PINK_BULLETIN" else ("#3B0764@0.96" if slot_u == "OWLS_BOX" else "#B80D24@0.96")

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
  next_idx = 8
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

  video_chain = (
      f"[5:a]aformat=channel_layouts=stereo,asplit=2[vox_main][vox_sc];"
      f"[0:v]subtitles='{ass_rel}'[v_sub];"
      f"[v_sub][1:v]overlay=x=0:y={HEADER_Y}:shortest=1[v_hdr];"
      f"[2:v]format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='alpha(X,Y)*(0.58+0.42*sin(2*PI*0.8*T))'[dot_pulse];"
      f"[v_hdr][dot_pulse]overlay=x=46:y={HEADER_Y + 28}:shortest=1[v_dot];"
      f"[v_dot]drawbox=x=0:y={TICKER_Y}:w=1080:h={TICKER_H}:color={ticker_hex}:t=fill,"
      f"drawbox=x=0:y={TICKER_Y + TICKER_H}:w=1080:h=4:color=#F5B423:t=fill,"
      f"drawbox=x=0:y=264:w=1080:h=8:color=#0F172A@0.85:t=fill[v_bar];"
      f"[3:v]crop=w={strip_width + 844}:h={TICKER_H}:x=0:y=0[tk_trim];"
      f"[v_bar][tk_trim]overlay=x='236{x_expr}':y={TICKER_Y}:shortest=1[v_scroll];"
      f"[v_scroll][4:v]overlay=x=0:y={TICKER_Y}:shortest=1[v_b1];"
      f"[v_b1][6:v]overlay=x='-1080+1080*t/{dur_str}':y=264:shortest=1[v_b2];"
      f"[v_b2][7:v]overlay=x=0:y=264:shortest=1[v_out];"
  )

  mix_inputs = ["[vox_main]"]
  audio_parts = []
  if bgm_idx is not None:
    bgm_vol = "0.16" if slot_u == "PINK_BULLETIN" else ("0.18" if slot_u == "OWLS_BOX" else "0.26")
    audio_parts.append(
        f"[{bgm_idx}:a]aformat=channel_layouts=stereo,volume={bgm_vol}[bgm_base];"
        f"[bgm_base][vox_sc]sidechaincompress=threshold=0.05:ratio=3.5:attack=20:release=150[bgm_ducked];"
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
      "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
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