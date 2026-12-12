import json
import os
import subprocess
import time
from PIL import Image, ImageDraw, ImageFont

TIMELINE_JSON = os.path.join("build", "timeline.json")
RAW_STUDIO_MP4 = os.path.join("build", "studio_3d_raw.mp4")
MASTER_AUDIO_MP3 = os.path.join("build", "master_voiceover.mp3")
SUBTITLES_ASS = os.path.join("build", "broadcast_subtitles.ass")

BGM_SEGMENTS_DIR = os.path.join("build", "bgm_segments")
MASTER_BGM_WAV = os.path.join("build", "master_bgm.wav")

TICKER_PNG = os.path.join("build", "ticker_strip.png")
TICKER_BADGE_PNG = os.path.join("build", "ticker_badge.png")
TOP_HEADER_PNG = os.path.join("build", "top_header.png")
TWINKLE_DOT_PNG = os.path.join("build", "live_twinkle_dot.png")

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

  draw.rounded_rectangle(
      [24, 4, CANVAS_W - 24, HEADER_H - 4],
      radius=14,
      fill=(10, 18, 36, 238),
      outline=(65, 125, 215, 255),
      width=2,
  )

  # Red LIVE pill
  draw.rounded_rectangle([38, 14, 178, HEADER_H - 14], radius=10, fill=(215, 24, 40, 255))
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

  # Center Bulletin Title (clean whole-word truncation, never mid-word 'TEACHER C...')
  font_title = load_font(31, bold=True)
  clean_title = bulletin_title.upper()
  max_title_w = slot_x1 - 208
  if draw.textlength(clean_title, font=font_title) > max_title_w:
    words = clean_title.split()
    while len(words) > 2 and draw.textlength(" ".join(words) + "...", font=font_title) > max_title_w:
      words.pop()
    clean_title = " ".join(words).rstrip(",:-") + "..."
  draw.text((196, 27), clean_title, font=font_title, fill=(242, 248, 255, 255))

  img.save(out_png)


def build_twinkle_dot_png(out_png: str):
  size = 34
  img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
  draw = ImageDraw.Draw(img)
  draw.ellipse([2, 2, size - 2, size - 2], fill=(255, 235, 150, 120))
  draw.ellipse([7, 7, size - 7, size - 7], fill=(255, 255, 255, 255))
  img.save(out_png)


def build_ticker_badge_png(out_png: str, label: str = "TOP WIRES"):
  badge_w = 236
  img = Image.new("RGBA", (badge_w, TICKER_H), (122, 6, 20, 255))
  draw = ImageDraw.Draw(img)
  draw.rectangle([badge_w - 5, 0, badge_w, TICKER_H], fill=(245, 180, 35, 255))
  font_badge = load_font(30, bold=True)
  draw.text((18, 27), label, font=font_badge, fill=(255, 255, 255, 255))
  img.save(out_png)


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

  print(f"Step 5A: Building {edition_slot} LIVE header, twinkling dot & ticker...")
  build_top_header_png(bulletin_title, edition_slot, TOP_HEADER_PNG)
  build_twinkle_dot_png(TWINKLE_DOT_PNG)
  badge_lbl = "HIGHLIGHTS" if edition_slot.upper() in ("PINK_BULLETIN", "OWLS_BOX") else "TOP WIRES"
  build_ticker_badge_png(TICKER_BADGE_PNG, label=badge_lbl)
  strip_width = build_ticker_strip(ticker_headlines, TICKER_PNG)

  print("Step 5B: Assembling timeline-synced situational BGM track...")
  has_bgm = build_situational_bgm_track(timeline, MASTER_BGM_WAV)

  ass_rel = SUBTITLES_ASS.replace("\\", "/")
  x_expr = f"-mod(t*{TICKER_SPEED_PX_SEC}\\, {strip_width})"

  dur_str = f"{total_duration:.3f}"
  video_chain = (
      f"[0:v]subtitles='{ass_rel}'[v_sub];"
      f"[v_sub][1:v]overlay=x=0:y={HEADER_Y}:shortest=1[v_hdr];"
      f"[2:v]format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='alpha(X,Y)*(0.58+0.42*sin(2*PI*0.8*T))'[dot_pulse];"
      f"[v_hdr][dot_pulse]overlay=x=46:y={HEADER_Y + 28}:shortest=1[v_dot];"
      f"[v_dot]drawbox=x=0:y={TICKER_Y}:w=1080:h={TICKER_H}:color=#B80D24@0.96:t=fill,"
      f"drawbox=x=0:y={TICKER_Y + TICKER_H}:w=1080:h=4:color=#F5B423:t=fill[v_bar];"
      f"[3:v]crop=w={strip_width + 844}:h={TICKER_H}:x=0:y=0[tk_trim];"
      f"[v_bar][tk_trim]overlay=x='236{x_expr}':y={TICKER_Y}:shortest=1[v_scroll];"
      f"[v_scroll][4:v]overlay=x=0:y={TICKER_Y}:shortest=1[v_out];"
  )

  if has_bgm:
    # '=' preserves full +6 dB voice loudness while sidechain ducks BGM cleanly for noisy metro playback
    bgm_vol = "0.22" if edition_slot.upper() == "PINK_BULLETIN" else "0.30"
    audio_chain = (
        f"[5:a]aformat=channel_layouts=stereo,asplit=2[vox_main][vox_sc];"
        f"[6:a]aformat=channel_layouts=stereo,volume={bgm_vol}[bgm_base];"
        f"[bgm_base][vox_sc]sidechaincompress=threshold=0.05:ratio=3.5:attack=20:release=150[bgm_ducked];"
        f"[vox_main][bgm_ducked]amerge=inputs=2,pan=stereo|c0=c0+c2|c1=c1+c3[a_out]"
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-stats",
        "-i", os.path.abspath(RAW_STUDIO_MP4),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(TOP_HEADER_PNG),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(TWINKLE_DOT_PNG),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(TICKER_PNG),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(TICKER_BADGE_PNG),
        "-i", os.path.abspath(MASTER_AUDIO_MP3),
        "-i", os.path.abspath(MASTER_BGM_WAV),
        "-filter_complex", video_chain + audio_chain,
        "-map", "[v_out]", "-map", "[a_out]",
        "-t", dur_str,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        os.path.abspath(final_reel_mp4),
    ]
  else:
    audio_chain = (
        f"aevalsrc='0.012*sin(2*PI*110*t)*exp(-4*mod(t\\,0.5)) + 0.006*sin(2*PI*220*t)*exp(-8*mod(t\\,0.25))':"
        f"s=48000:d={dur_str}[bed];"
        f"[5:a]aformat=channel_layouts=stereo[vox_st];"
        f"[bed]aformat=channel_layouts=stereo,volume=0.30[bed_st];"
        f"[vox_st][bed_st]amerge=inputs=2,pan=stereo|c0=c0+c2|c1=c1+c3[a_out]"
    )
    cmd = [
        "ffmpeg", "-y",
        "-i", os.path.abspath(RAW_STUDIO_MP4),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(TOP_HEADER_PNG),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(TWINKLE_DOT_PNG),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(TICKER_PNG),
        "-loop", "1", "-framerate", "30", "-t", dur_str, "-i", os.path.abspath(TICKER_BADGE_PNG),
        "-i", os.path.abspath(MASTER_AUDIO_MP3),
        "-filter_complex", video_chain + audio_chain,
        "-map", "[v_out]", "-map", "[a_out]",
        "-t", dur_str,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        os.path.abspath(final_reel_mp4),
    ]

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