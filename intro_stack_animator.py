import array
import math
import os
import random
import re
import subprocess
import wave
from pathlib import Path
from typing import Optional
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


def _load_intro_font(size: int, kind: str = "pro_display"):
  fonts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
  if kind == "casual_hand":
    cands = [
        os.path.join(fonts_dir, "ShantellSans-SemiBold.ttf"),
        os.path.join(fonts_dir, "Kalam-Bold.ttf"),
        os.path.join(fonts_dir, "Outfit-SemiBold.ttf"),
        r"C:\Windows\Fonts\segoesc.ttf",
    ]
  elif kind == "pro_mono":
    cands = [
        os.path.join(fonts_dir, "Manrope-Bold.ttf"),
        os.path.join(fonts_dir, "DMSans-Bold.ttf"),
        os.path.join(fonts_dir, "PlusJakartaSans-SemiBold.ttf"),
        r"C:\Windows\Fonts\segoeuib.ttf",
    ]
  else:
    cands = [
        os.path.join(fonts_dir, "Manrope-ExtraBold.ttf"),
        os.path.join(fonts_dir, "DMSans-Bold.ttf"),
        os.path.join(fonts_dir, "Montserrat-ExtraBold.ttf"),
        r"C:\Windows\Fonts\segoeuib.ttf",
    ]
  for p in cands:
    if os.path.isfile(p):
      return ImageFont.truetype(p, size)
  return ImageFont.load_default()


def _draw_spaced_text(draw: ImageDraw.ImageDraw, pos: tuple[int, int], text: str, font, fill, tracking: float = 2.0):
  x, y = float(pos[0]), pos[1]
  for ch in text:
    draw.text((int(round(x)), y), ch, font=font, fill=fill)
    x += draw.textlength(ch, font=font) + tracking


def _detect_speech_window(audio_path: Optional[Path], duration_sec: float) -> tuple[float, float]:
  default_start = min(0.20, duration_sec * 0.05)
  default_end = max(default_start + 0.7, duration_sec - 0.65)
  if not audio_path or not Path(audio_path).exists():
    return default_start, default_end

  try:
    p = Path(audio_path)
    if p.suffix.lower() == ".wav":
      with wave.open(str(p), "rb") as wf:
        rate, n_ch, samp_w = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    else:
      raw = subprocess.check_output(
          ["ffmpeg", "-v", "error", "-i", str(p), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
      )
      rate, n_ch, samp_w = 16000, 1, 2

    if samp_w != 2 or not raw:
      return default_start, default_end

    samples = array.array("h")
    samples.frombytes(raw)
    if n_ch > 1:
      samples = samples[::n_ch]

    win = max(1, int(rate * 0.04))
    energies = [
        (sum(s * s for s in samples[i : i + win]) / len(samples[i : i + win])) ** 0.5
        for i in range(0, len(samples), win)
        if samples[i : i + win]
    ]
    if not energies:
      return default_start, default_end

    thresh = max(180.0, max(energies) * 0.12)
    active = [idx for idx, e in enumerate(energies) if e >= thresh]
    if not active:
      return default_start, default_end

    sp_start = max(0.18, active[0] * 0.04)
    sp_end = min(duration_sec - 0.58, max(sp_start + 0.7, active[-1] * 0.04))
    return sp_start, sp_end
  except Exception:
    return default_start, default_end


def extract_intro_section_drop_times(
    intro_narration: str,
    num_sections: int,
    duration_sec: float,
    intro_audio_path: Optional[Path] = None,
    word_timings: Optional[list[dict]] = None,
    min_start_sec: float = 0.28,
) -> list[float]:
  """Distributes slab drops briskly across the intro speech so the final card lands ~0.55s before exit."""
  if num_sections <= 0:
    return []

  sp_start, sp_end = _detect_speech_window(intro_audio_path, duration_sec)
  floor_start = min(min_start_sec, max(0.12, duration_sec * 0.08))
  latest_drop = max(floor_start + 0.30, duration_sec - 0.62)
  start_t = max(floor_start, sp_start)
  span = max(0.35, latest_drop - start_t)

  if num_sections == 1:
    return [round(start_t, 3)]

  step = span / (num_sections - 1)
  return [round(min(latest_drop, start_t + i * step), 3) for i in range(num_sections)]


def _fit_cover(src: Image.Image, target_w: int, target_h: int, center_y_ratio: float = 0.42) -> Image.Image:
  sw, sh = src.size
  target_ratio = target_w / max(1, target_h)
  if sw / max(1, sh) > target_ratio:
    nw = int(sh * target_ratio)
    left = max(0, (sw - nw) // 2)
    cropped = src.crop((left, 0, left + nw, sh))
  else:
    nh = int(sw / target_ratio)
    cy = int(sh * center_y_ratio)
    top = max(0, min(sh - nh, cy - nh // 2))
    cropped = src.crop((0, top, sw, top + nh))
  return cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _prepare_glass_slab(
    src_img: Image.Image,
    slab_w: int,
    slab_h: int,
    rim_rgb: tuple[int, int, int] = (230, 240, 255),
    center_y_ratio: float = 0.42,
) -> Image.Image:
  """Builds an oversized 2050 spatial glass slab with a razor-thin 2px luminous rim & deep ambient shadow."""
  photo = _fit_cover(src_img.convert("RGB"), slab_w, slab_h, center_y_ratio=center_y_ratio)
  photo = ImageEnhance.Color(photo).enhance(1.08)

  pad = 48
  card = Image.new("RGBA", (slab_w + pad * 2, slab_h + pad * 2), (0, 0, 0, 0))

  # Deep ambient elevation shadow
  shadow = Image.new("RGBA", card.size, (0, 0, 0, 0))
  ImageDraw.Draw(shadow).rounded_rectangle(
      [pad + 4, pad + 14, pad + slab_w + 4, pad + slab_h + 14],
      radius=18,
      fill=(0, 0, 0, 195),
  )
  shadow = shadow.filter(ImageFilter.GaussianBlur(18))
  card = Image.alpha_composite(card, shadow)

  # Rounded photo mask + razor-thin 2px luminous glass edge
  mask = Image.new("L", (slab_w, slab_h), 0)
  ImageDraw.Draw(mask).rounded_rectangle([0, 0, slab_w - 1, slab_h - 1], radius=16, fill=255)
  photo_rgba = photo.convert("RGBA")
  photo_rgba.putalpha(mask)
  card.alpha_composite(photo_rgba, (pad, pad))

  rim = Image.new("RGBA", card.size, (0, 0, 0, 0))
  ImageDraw.Draw(rim).rounded_rectangle(
      [pad, pad, pad + slab_w - 1, pad + slab_h - 1],
      radius=16,
      outline=(*rim_rgb, 150),
      width=2,
  )
  return Image.alpha_composite(card, rim)


def _dim_slab(rgba_img: Image.Image, factor: float = 0.58) -> Image.Image:
  """Dims underlying slabs when a new slab lands so corner edges peek clearly without muddy ghosting."""
  r, g, b, a = rgba_img.split()
  r = r.point(lambda p: int(p * factor))
  g = g.point(lambda p: int(p * factor))
  b = b.point(lambda p: int(p * factor))
  return Image.merge("RGBA", (r, g, b, a))


_INTRO_EMOTICON_TOKS = {":P", ":D", ":)", ":/", "?!"}


def _spaced_text_width(draw: ImageDraw.ImageDraw, text: str, font, tracking: float = 2.0) -> int:
  if not text:
    return 0
  return int(round(sum(draw.textlength(ch, font=font) for ch in text) + tracking * max(0, len(text) - 1)))


def _wrap_intro_headline(draw: ImageDraw.ImageDraw, text: str, font, max_w: int, tracking: float = 2.0) -> list[str]:
  words = str(text or "").split()
  lines, curr = [], []
  for w in words:
    test = " ".join(curr + [w])
    if _spaced_text_width(draw, test, font, tracking=tracking) <= max_w:
      curr.append(w)
    else:
      if curr:
        lines.append(" ".join(curr))
      curr = [w]
  if curr:
    lines.append(" ".join(curr))
  return lines


def _build_red_headlines_banner(canvas_w: int, canvas_h: int, edition_slot: str = "MORNING") -> Image.Image:
  """Sleek modern translucent crimson-glass HEADLINES ribbon anchored at the bottom rail, blending into the image."""
  ov = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
  d = ImageDraw.Draw(ov)
  slot_u = (edition_slot or "MORNING").upper()
  if slot_u == "PINK_BULLETIN":
    banner_txt, sub_txt = "TODAY'S PICKS", "PINK BULLETIN"
    glow_rgba, pill_rgba, hi_rgba, rule_rgb = (212, 48, 118, 85), (196, 42, 108, 214), (255, 224, 236, 150), (244, 134, 178)
  elif slot_u == "OWLS_BOX":
    banner_txt, sub_txt = "TONIGHT'S LINEUP", "OWL'S BOX"
    glow_rgba, pill_rgba, hi_rgba, rule_rgb = (132, 76, 248, 85), (112, 56, 224, 214), (226, 206, 255, 150), (252, 198, 38)
  else:
    banner_txt = "HEADLINES"
    sub_txt = "QUICK BITES" if slot_u == "EVENING" else "MORNING RISER"
    glow_rgba, pill_rgba, hi_rgba, rule_rgb = (215, 20, 48, 85), (208, 22, 46, 212), (255, 190, 200, 140), (235, 52, 76)

  f_ban = _load_intro_font(26 if len(banner_txt) > 10 else 28, kind="pro_display")
  f_sub = _load_intro_font(22, kind="pro_mono")
  tr_ban = 4.2 if len(banner_txt) > 10 else 6.0
  tr_sub = 3.2

  x1 = 52
  y1 = 1546
  pill_h = 50
  tw_ban = _spaced_text_width(d, banner_txt, f_ban, tracking=tr_ban)
  tw_sub = _spaced_text_width(d, sub_txt, f_sub, tracking=tr_sub)
  bb_ban = d.textbbox((0, 0), banner_txt, font=f_ban)
  bb_sub = d.textbbox((0, 0), sub_txt, font=f_sub)

  red_w = tw_ban + 68
  x2 = x1 + red_w
  y2 = y1 + pill_h

  glow = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
  ImageDraw.Draw(glow).rounded_rectangle([x1 - 4, y1 - 2, x2 + 4, y2 + 6], radius=14, fill=glow_rgba)
  ov = Image.alpha_composite(ov, glow.filter(ImageFilter.GaussianBlur(10)))
  d = ImageDraw.Draw(ov)

  d.rounded_rectangle([x1, y1, x2, y2], radius=12, fill=pill_rgba)
  d.line([(x1 + 12, y1 + 1), (x2 - 12, y1 + 1)], fill=hi_rgba, width=1)

  # Minimal glowing live dot
  dot_cx, dot_cy = x1 + 24, (y1 + y2) // 2
  d.ellipse([dot_cx - 7, dot_cy - 7, dot_cx + 7, dot_cy + 7], fill=(255, 220, 225, 110))
  d.ellipse([dot_cx - 4, dot_cy - 4, dot_cx + 4, dot_cy + 4], fill=(255, 255, 255, 255))

  ty_ban = y1 + (pill_h - (bb_ban[3] - bb_ban[1])) // 2 - bb_ban[1]
  _draw_spaced_text(d, (x1 + 44, ty_ban), banner_txt, f_ban, (255, 255, 255, 252), tracking=tr_ban)

  # Sleek frosted show-name whisper to the right of HEADLINES
  sx1 = x2 + 16
  ty_sub = y1 + (pill_h - (bb_sub[3] - bb_sub[1])) // 2 - bb_sub[1]
  _draw_spaced_text(d, (sx1 + 1, ty_sub + 2), sub_txt, f_sub, (4, 6, 14, 180), tracking=tr_sub)
  _draw_spaced_text(d, (sx1, ty_sub), sub_txt, f_sub, (226, 234, 248, 215), tracking=tr_sub)

  # Fading crimson-to-transparent sleek hairline rule extending across the bottom rail
  line_x1 = sx1 + tw_sub + 22
  line_x2 = canvas_w - 136
  line_y = (y1 + y2) // 2
  if line_x2 > line_x1 + 20:
    span = line_x2 - line_x1
    for lx in range(line_x1, line_x2):
      fade = 1.0 - ((lx - line_x1) / span)
      d.point((lx, line_y), fill=(*rule_rgb, int(190 * fade)))
      d.point((lx, line_y + 1), fill=(*rule_rgb, int(110 * fade)))

  return ov


def _build_section_stamp_overlay(
    canvas_w: int,
    canvas_h: int,
    index_num: int,
    total_num: int,
    section_label: str,
    accent_rgb: tuple[int, int, int],
    is_casual: bool = False,
    scrim_rgb: tuple[int, int, int] = (6, 10, 18),
    keep_case: bool = False,
    headline_title: str = "",
    highlight_words: Optional[list[str]] = None,
) -> Image.Image:
  """Renders the story's ACTUAL giant highlighted blade headline cleanly above the subtitle zone."""
  ov = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
  d = ImageDraw.Draw(ov)

  # Seamless cinematic lower gradient scrim blending smoothly past the bottom HEADLINES ribbon
  scrim_y1, scrim_y2 = 1040, 1740
  for ry in range(scrim_y1, scrim_y2):
    prog = (ry - scrim_y1) / max(1, scrim_y2 - scrim_y1)
    alpha = int(min(238, 238 * (prog ** 1.15)))
    d.line([(0, ry), (canvas_w, ry)], fill=(*scrim_rgb, alpha))
  d.rectangle([0, scrim_y2, canvas_w, canvas_h], fill=(*scrim_rgb, 238))

  margin_x = 64
  max_hl_w = canvas_w - margin_x - 128  # Safely clear of Facebook/Reels right-hand icon rail
  raw_sec = re.sub(r"\s+", " ", str(section_label or "TOP STORY")).strip()
  sec_txt = raw_sec if keep_case else raw_sec.upper()

  raw_hl = re.sub(r"\s+", " ", str(headline_title or sec_txt)).strip()
  hl_disp = raw_hl if keep_case else raw_hl.upper()
  hl_tr = 1.6 if keep_case else (2.2 if is_casual else 2.6)
  f_sz = 72
  f_hl = _load_intro_font(f_sz, kind="casual_hand" if is_casual else "pro_display")
  hl_lines = _wrap_intro_headline(d, hl_disp, f_hl, max_hl_w, tracking=hl_tr)
  while len(hl_lines) > 3 and f_sz > 48:
    f_sz -= 4
    f_hl = _load_intro_font(f_sz, kind="casual_hand" if is_casual else "pro_display")
    hl_lines = _wrap_intro_headline(d, hl_disp, f_hl, max_hl_w, tracking=hl_tr)

  hl_lines = hl_lines[:3]
  line_step = int(f_sz * 1.22)
  bottom_anchor = 1340  # Stays cleanly above Zone-C ASS subtitles (MarginV=450)
  hl_start_y = max(990, bottom_anchor - len(hl_lines) * line_step)
  kicker_y = hl_start_y - 56

  # Red/Accent pill + index kicker ('01 / 07  •  WEST BENGAL')
  f_idx = _load_intro_font(25, kind="casual_hand" if is_casual else "pro_mono")
  idx_txt = f"{index_num:02d} / {total_num:02d}  •  {sec_txt}"
  idx_tr = 2.2 if keep_case else 2.8
  pw = min(max_hl_w, _spaced_text_width(d, idx_txt, f_idx, tracking=idx_tr) + 38)
  d.rounded_rectangle([margin_x, kicker_y, margin_x + pw, kicker_y + 44], radius=10, fill=(*accent_rgb, 245))
  ibb = d.textbbox((0, 0), idx_txt, font=f_idx)
  iy = kicker_y + (44 - (ibb[3] - ibb[1])) // 2 - ibb[1]
  _draw_spaced_text(d, (margin_x + 19, iy), idx_txt, f_idx, (255, 255, 255, 255), tracking=idx_tr)

  # Build normalized highlight token set (preserving ':P', '?!', etc.)
  _strip_c = ".,!?:;\"'…—–-"
  def _norm_tok(tok_s: str) -> str:
    tu = tok_s.strip().upper()
    return tu if tu in _INTRO_EMOTICON_TOKS else tu.strip(_strip_c)

  hl_toks = {_norm_tok(tok) for ph in (highlight_words or []) for tok in str(ph).split() if _norm_tok(tok)}
  hl_bg = (250, 198, 34, 255)
  hl_fg = (14, 20, 36, 255)
  sp_w = d.textlength(" ", font=f_hl) + hl_tr * 1.4
  trans_pad = 10.0

  cy = hl_start_y
  for ln in hl_lines:
    words = ln.split()
    if not words:
      cy += line_step
      continue
    flags = [_norm_tok(w) in hl_toks for w in words]
    w_ws = [_spaced_text_width(d, w, f_hl, tracking=hl_tr) for w in words]
    bbox = d.textbbox((margin_x, cy), ln, font=f_hl)

    x_spans: list[tuple[float, float]] = []
    cx = float(margin_x)
    for wi, ww in enumerate(w_ws):
      x_spans.append((cx, cx + ww))
      if wi < len(words) - 1:
        cx += ww + sp_w + (trans_pad if flags[wi] != flags[wi + 1] else 0.0)

    run_inks: dict[int, tuple] = {}
    if any(flags):
      i_w = 0
      while i_w < len(words):
        if flags[i_w]:
          r_end = i_w
          while r_end + 1 < len(words) and flags[r_end + 1]:
            r_end += 1
          run_txt = " ".join(words[i_w : r_end + 1])
          if re.search(r"\b(scam|looted|war|blast|dead|burns|burning|murdered|fake|trap|avoid|bleeds|poison|danger|stop|banned|fire|crash|fraud)\b", run_txt, re.I):
            p_fill, p_ink = (225, 29, 56, 255), (255, 255, 255, 255)
          elif re.search(r"\b(buy|save|savings|relief|win|won|fixed|free|safe|verify|1930|cure|glow|smart)\b", run_txt, re.I):
            p_fill, p_ink = (26, 138, 224, 255), (255, 255, 255, 255)
          else:
            p_fill, p_ink = hl_bg, hl_fg
          d.rounded_rectangle(
              [int(round(x_spans[i_w][0])) - 12, bbox[1] - 8, int(round(x_spans[r_end][1])) + 12, bbox[3] + 8],
              radius=12,
              fill=p_fill,
          )
          for k_m in range(i_w, r_end + 1):
            run_inks[k_m] = p_ink
          i_w = r_end + 1
        else:
          i_w += 1

    for wi, w in enumerate(words):
      wx = int(round(x_spans[wi][0]))
      if flags[wi]:
        _draw_spaced_text(d, (wx, cy), w, f_hl, run_inks.get(wi, hl_fg), tracking=hl_tr)
      else:
        _draw_spaced_text(d, (wx + 3, cy + 4), w, f_hl, (4, 6, 14, 230), tracking=hl_tr)
        _draw_spaced_text(d, (wx, cy), w, f_hl, (255, 255, 255, 255), tracking=hl_tr)
    cy += line_step

  return ov


def _safe_alpha_paste(canvas: Image.Image, overlay: Image.Image, x: int, y: int) -> None:
  cw, ch = canvas.size
  ow, oh = overlay.size
  sx1, sy1 = max(0, -x), max(0, -y)
  sx2, sy2 = min(ow, cw - x), min(oh, ch - y)
  if sx2 <= sx1 or sy2 <= sy1:
    return
  canvas.alpha_composite(overlay.crop((sx1, sy1, sx2, sy2)), (max(0, x), max(0, y)))


def render_stacked_intro_clip(
    base_bg_png: Path,
    ordered_story_images: list[Path],
    duration_sec: float,
    out_mp4: Path,
    section_labels: Optional[list[str]] = None,
    intro_narration: str = "",
    intro_audio_path: Optional[Path] = None,
    word_timings: Optional[list[dict]] = None,
    story1_detail_preview_png: Optional[Path] = None,
    edition_slot: str = "MORNING",
    stage_center_y: int = 865,
    card_w: int = 1040,
    card_h: int = 1460,
    reverse_stack: bool = False,
    seed: Optional[int] = None,
    fps: int = 30,
    canvas_w: int = 1080,
    canvas_h: int = 1920,
    headline_titles: Optional[list[str]] = None,
    headline_highlights: Optional[list[list[str]]] = None,
    explicit_drop_times: Optional[list[float]] = None,
    show_red_headlines_banner: bool = True,
) -> tuple[Path, list[float]]:
  """
  1:30 Headlines Mini-Reel Animator:
  - Pins a bold RED-highlighted HEADLINES banner across the top of the entire intro.
  - Drops each story's exact image + giant highlighted blade headline in FORWARD 1:1 sync with spoken turns.
  - Caches settled stack layers so 90-second (2,700-frame) renders complete cleanly in ~15 seconds.
  - Smoothly dissolves the final visible frame into Story #1's opener over the final 0.45s.
  """
  valid_entries: list[tuple[Path, str, str, list[str]]] = []
  labels_in = section_labels or []
  titles_in = headline_titles or []
  hls_in = headline_highlights or []
  for idx, p in enumerate(ordered_story_images):
    if p and Path(p).exists():
      lbl = labels_in[idx] if idx < len(labels_in) and labels_in[idx] else f"SECTION {idx + 1}"
      ttl = titles_in[idx] if idx < len(titles_in) and titles_in[idx] else lbl
      hlw = list(hls_in[idx]) if idx < len(hls_in) and hls_in[idx] else []
      valid_entries.append((Path(p), lbl, ttl, hlw))

  if not valid_entries:
    raise ValueError("No valid story images provided for stacked intro.")

  slot_u = (edition_slot or "MORNING").upper()
  is_casual = slot_u in ("PINK_BULLETIN", "OWLS_BOX")
  if slot_u == "PINK_BULLETIN":
    rim_rgb, accent_rgb = (255, 198, 224), (236, 72, 138)
  elif slot_u == "OWLS_BOX":
    rim_rgb, accent_rgb = (210, 178, 255), (252, 198, 38)
  elif slot_u == "EVENING":
    rim_rgb, accent_rgb = (255, 206, 184), (234, 88, 42)
  else:
    rim_rgb, accent_rgb = (196, 224, 255), (218, 34, 58)

  stack_sequence = list(reversed(valid_entries)) if reverse_stack else list(valid_entries)
  total_slabs = len(stack_sequence)

  rng = random.Random(seed)
  bg_base = Image.open(base_bg_png).convert("RGB").resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)

  # Reserve final 1.80s of beat_00_intro for the Post-Headlines Branded Bumper breather (zero logo hold at 0:00!)
  bumper_sec = 1.80 if duration_sec >= 8.0 else 0.0
  headlines_end_sec = max(1.0, duration_sec - bumper_sec)
  latest_drop = max(0.60, headlines_end_sec - 0.80)
  if explicit_drop_times and len(explicit_drop_times) >= 2:
    clean_ts = [round(max(0.0, min(latest_drop, float(t))), 3) for t in explicit_drop_times]
    clean_ts[0] = 0.0  # Frame 1 = Card 01 immediately at 0:00.0!
    if len(clean_ts) >= total_slabs:
      drop_times_sec = clean_ts[:total_slabs]
    else:
      drop_times_sec = list(clean_ts)
      rem = total_slabs - len(drop_times_sec)
      tail_start = drop_times_sec[-1]
      tail_span = max(0.5, latest_drop - tail_start)
      for r_i in range(1, rem + 1):
        drop_times_sec.append(round(min(latest_drop, tail_start + tail_span * (r_i / (rem + 1))), 3))
  else:
    drop_times_sec = extract_intro_section_drop_times(
        intro_narration=intro_narration,
        num_sections=total_slabs,
        duration_sec=headlines_end_sec,
        intro_audio_path=intro_audio_path,
        word_timings=word_timings,
        min_start_sec=0.0,
    )
    if drop_times_sec:
      drop_times_sec[0] = 0.0

  red_banner_ov = _build_red_headlines_banner(canvas_w, canvas_h, edition_slot=slot_u) if show_red_headlines_banner else None

  sign = rng.choice([-1.0, 1.0])
  cards_meta = []
  for idx, (img_p, sec_lbl, hl_ttl, hl_w) in enumerate(stack_sequence):
    if idx > 0:
      sign = -sign if rng.random() < 0.85 else sign
    is_last_slab = (idx == total_slabs - 1)
    sw_use, sh_use = card_w, card_h
    if is_last_slab:
      rest_angle = round(sign * rng.uniform(0.8, 1.8), 2)
      twist_delta = sign * rng.uniform(1.6, 2.6)
      dx, dy = 0, 0
    else:
      rest_angle = round(sign * rng.uniform(2.6, 5.2), 2)
      twist_delta = rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 3.6)
      dx = rng.randint(-14, 14)
      dy = rng.randint(-12, 12)

    src_rgb = Image.open(img_p).convert("RGB")
    raw_slab = _prepare_glass_slab(src_rgb, slab_w=sw_use, slab_h=sh_use, rim_rgb=rim_rgb)
    settled_slab = raw_slab.rotate(rest_angle, resample=Image.Resampling.BICUBIC, expand=True)
    dimmed_slab = _dim_slab(settled_slab, factor=0.52)

    spoken_num = (total_slabs - idx) if reverse_stack else (idx + 1)
    scrim_c = (40, 10, 28) if slot_u == "PINK_BULLETIN" else ((16, 10, 38) if slot_u == "OWLS_BOX" else (6, 10, 18))
    stamp_ov = _build_section_stamp_overlay(
        canvas_w, canvas_h, spoken_num, total_slabs, sec_lbl,
        accent_rgb=accent_rgb, is_casual=is_casual, scrim_rgb=scrim_c,
        keep_case=(slot_u == "PINK_BULLETIN"),
        headline_title=hl_ttl, highlight_words=hl_w,
    )

    cards_meta.append({
        "raw": raw_slab,
        "settled": settled_slab,
        "dimmed": dimmed_slab,
        "stamp": stamp_ov,
        "slab_w": sw_use,
        "slab_h": sh_use,
        "rest_angle": rest_angle,
        "start_angle": rest_angle + twist_delta,
        "dx": dx,
        "dy": dy,
        "drop_sec": drop_times_sec[idx],
    })

  detail_target = (
      Image.open(story1_detail_preview_png).convert("RGB").resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)
      if story1_detail_preview_png and Path(story1_detail_preview_png).exists()
      else Image.open(valid_entries[0][0]).convert("RGB").resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)
  )

  total_frames = max(1, int(round(duration_sec * fps)))
  bumper_frames = int(round(bumper_sec * fps)) if bumper_sec > 0.0 else 0
  handoff_frames = min(int(0.40 * fps), max(8, total_frames // 10))
  bumper_start_frame = max(1, total_frames - bumper_frames) if bumper_frames > 0 else max(1, total_frames - handoff_frames)
  handoff_start_frame = max(1, total_frames - handoff_frames)
  drop_anim_frames = max(5, int(0.18 * fps))
  cx, cy = canvas_w // 2, stage_center_y

  bg_dimmed = ImageEnhance.Brightness(bg_base).enhance(0.45).convert("RGBA")
  dim_stack_before: list[Image.Image] = []
  settled_frame_by_idx: list[Image.Image] = []
  running_dim = bg_dimmed.copy()
  for idx, meta in enumerate(cards_meta):
    dim_stack_before.append(running_dim.copy())
    tx, ty = cx + meta["dx"], cy + meta["dy"]
    active_comp = running_dim.copy()
    _safe_alpha_paste(active_comp, meta["settled"], tx - meta["settled"].width // 2, ty - meta["settled"].height // 2)
    active_comp = Image.alpha_composite(active_comp, meta["stamp"])
    settled_frame_by_idx.append(active_comp.convert("RGB"))
    _safe_alpha_paste(running_dim, meta["dimmed"], tx - meta["dimmed"].width // 2, ty - meta["dimmed"].height // 2)

  cmd = [
      "ffmpeg", "-y",
      "-f", "rawvideo", "-vcodec", "rawvideo",
      "-s", f"{canvas_w}x{canvas_h}", "-pix_fmt", "rgb24", "-r", str(fps),
      "-i", "-",
      "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
      str(out_mp4),
  ]
  proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

  last_intro_rgb = settled_frame_by_idx[-1] if settled_frame_by_idx else bg_base

  try:
    for f in range(total_frames):
      # Post-Headlines Branded Bumper (1.8s breather between Headlines and Story #1)
      if bumper_frames > 0 and f >= bumper_start_frame:
        bf = f - bumper_start_frame
        b_prog = min(1.0, bf / max(1, bumper_frames - 1))
        bz = 1.0 + 0.025 * b_prog
        zw, zh = int(canvas_w * bz), int(canvas_h * bz)
        b_scaled = bg_base.resize((zw, zh), Image.Resampling.BILINEAR)
        bx, by = (zw - canvas_w) // 2, (zh - canvas_h) // 2
        bumper_rgb = b_scaled.crop((bx, by, bx + canvas_w, by + canvas_h))
        fade_in_f = min(8, bumper_frames // 4)
        if bf < fade_in_f:
          a_in = (bf + 1) / max(1, fade_in_f)
          out_rgb = Image.blend(last_intro_rgb, bumper_rgb, a_in)
        elif f >= handoff_start_frame:
          z_prog = min(1.0, (f - handoff_start_frame + 1) / handoff_frames)
          z_ease = z_prog * z_prog * (3.0 - 2.0 * z_prog)
          out_rgb = Image.blend(bumper_rgb, detail_target, z_ease)
        else:
          out_rgb = bumper_rgb
        proc.stdin.write(out_rgb.tobytes())
        continue

      if bumper_frames == 0 and f >= handoff_start_frame:
        z_prog = min(1.0, (f - handoff_start_frame + 1) / handoff_frames)
        z_ease = z_prog * z_prog * (3.0 - 2.0 * z_prog)
        proc.stdin.write(Image.blend(last_intro_rgb, detail_target, z_ease).tobytes())
        continue

      top_active_idx = 0
      for idx, meta in enumerate(cards_meta):
        if f >= meta["drop_sec"] * fps:
          top_active_idx = idx

      meta = cards_meta[top_active_idx]
      start_f = meta["drop_sec"] * fps
      prog = 1.0 if (top_active_idx == 0 and f == 0) else min(1.0, (f - start_f) / drop_anim_frames)
      if prog < 0.999:
        ease = 1.0 - (1.0 - prog) ** 4
        y_fall = int(-38 * (1.0 - ease))
        tx, ty = cx + meta["dx"], cy + meta["dy"] + y_fall
        cur_angle = meta["start_angle"] + (meta["rest_angle"] - meta["start_angle"]) * ease
        scale = 1.12 - 0.12 * ease
        rot = meta["raw"].rotate(cur_angle, resample=Image.Resampling.BICUBIC, expand=True)
        sw, sh = max(2, int(rot.width * scale)), max(2, int(rot.height * scale))
        card_img = rot.resize((sw, sh), Image.Resampling.BILINEAR)
        frame = dim_stack_before[top_active_idx].copy()
        _safe_alpha_paste(frame, card_img, tx - card_img.width // 2, ty - card_img.height // 2)
        frame = Image.alpha_composite(frame, meta["stamp"])
      else:
        next_f = (cards_meta[top_active_idx + 1]["drop_sec"] * fps) if (top_active_idx + 1 < total_slabs) else float(bumper_start_frame)
        hold_p = min(1.0, max(0.0, (f - (start_f + drop_anim_frames)) / max(1.0, next_f - (start_f + drop_anim_frames))))
        hz = 1.0 + 0.016 * hold_p
        zw, zh = int(canvas_w * hz), int(canvas_h * hz)
        base_s = settled_frame_by_idx[top_active_idx].resize((zw, zh), Image.Resampling.BILINEAR)
        lx, ly = (zw - canvas_w) // 2, (zh - canvas_h) // 2
        frame = base_s.crop((lx, ly, lx + canvas_w, ly + canvas_h)).convert("RGBA")

      if red_banner_ov is not None:
        frame = Image.alpha_composite(frame, red_banner_ov)

      rgb_out = frame.convert("RGB")
      if f == bumper_start_frame - 1:
        last_intro_rgb = rgb_out
      proc.stdin.write(rgb_out.tobytes())
  finally:
    proc.stdin.close()
    proc.wait()

  return out_mp4, drop_times_sec
  bg_dimmed = ImageEnhance.Brightness(bg_base).enhance(0.45).convert("RGBA")
  dim_stack_before: list[Image.Image] = []
  settled_frame_by_idx: list[Image.Image] = []
  running_dim = bg_dimmed.copy()
  for idx, meta in enumerate(cards_meta):
    dim_stack_before.append(running_dim.copy())
    tx, ty = cx + meta["dx"], cy + meta["dy"]
    active_comp = running_dim.copy()
    _safe_alpha_paste(active_comp, meta["settled"], tx - meta["settled"].width // 2, ty - meta["settled"].height // 2)
    active_comp = Image.alpha_composite(active_comp, meta["stamp"])
    settled_frame_by_idx.append(active_comp.convert("RGB"))
    _safe_alpha_paste(running_dim, meta["dimmed"], tx - meta["dimmed"].width // 2, ty - meta["dimmed"].height // 2)

  cmd = [
      "ffmpeg", "-y",
      "-f", "rawvideo", "-vcodec", "rawvideo",
      "-s", f"{canvas_w}x{canvas_h}", "-pix_fmt", "rgb24", "-r", str(fps),
      "-i", "-",
      "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
      str(out_mp4),
  ]
  proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

  last_intro_rgb = settled_frame_by_idx[-1] if settled_frame_by_idx else bg_base

  try:
    for f in range(total_frames):
      top_active_idx = -1
      for idx, meta in enumerate(cards_meta):
        if f >= meta["drop_sec"] * fps:
          top_active_idx = idx

      if f >= handoff_start_frame:
        # Smooth 0.45s dissolve from final Headlines frame cleanly into Story #1's opener
        z_prog = min(1.0, (f - handoff_start_frame + 1) / handoff_frames)
        z_ease = z_prog * z_prog * (3.0 - 2.0 * z_prog)
        blended = Image.blend(last_intro_rgb, detail_target, z_ease)
        proc.stdin.write(blended.tobytes())
        continue

      if top_active_idx < 0:
        # Turn 0 opener screen before Headline #1 drops: subtle breathing zoom + bold RED HEADLINES banner
        first_f = max(1.0, cards_meta[0]["drop_sec"] * fps)
        bg_zoom = 1.0 + 0.024 * min(1.0, f / first_f)
        zw, zh = int(canvas_w * bg_zoom), int(canvas_h * bg_zoom)
        bg_scaled = bg_base.resize((zw, zh), Image.Resampling.BILINEAR)
        bx, by = (zw - canvas_w) // 2, (zh - canvas_h) // 2
        frame = bg_scaled.crop((bx, by, bx + canvas_w, by + canvas_h)).convert("RGBA")
      else:
        meta = cards_meta[top_active_idx]
        start_f = meta["drop_sec"] * fps
        prog = min(1.0, (f - start_f) / drop_anim_frames)
        if prog < 0.999:
          ease = 1.0 - (1.0 - prog) ** 4
          y_fall = int(-38 * (1.0 - ease))
          tx, ty = cx + meta["dx"], cy + meta["dy"] + y_fall
          cur_angle = meta["start_angle"] + (meta["rest_angle"] - meta["start_angle"]) * ease
          scale = 1.12 - 0.12 * ease
          rot = meta["raw"].rotate(cur_angle, resample=Image.Resampling.BICUBIC, expand=True)
          sw, sh = max(2, int(rot.width * scale)), max(2, int(rot.height * scale))
          card_img = rot.resize((sw, sh), Image.Resampling.BILINEAR)
          frame = dim_stack_before[top_active_idx].copy()
          _safe_alpha_paste(frame, card_img, tx - card_img.width // 2, ty - card_img.height // 2)
          frame = Image.alpha_composite(frame, meta["stamp"])
        else:
          # Gentle alive Ken-Burns micro-motion while each headline is being read
          next_f = (cards_meta[top_active_idx + 1]["drop_sec"] * fps) if (top_active_idx + 1 < total_slabs) else float(handoff_start_frame)
          hold_p = min(1.0, max(0.0, (f - (start_f + drop_anim_frames)) / max(1.0, next_f - (start_f + drop_anim_frames))))
          hz = 1.0 + 0.016 * hold_p
          zw, zh = int(canvas_w * hz), int(canvas_h * hz)
          base_s = settled_frame_by_idx[top_active_idx].resize((zw, zh), Image.Resampling.BILINEAR)
          lx, ly = (zw - canvas_w) // 2, (zh - canvas_h) // 2
          frame = base_s.crop((lx, ly, lx + canvas_w, ly + canvas_h)).convert("RGBA")

      if red_banner_ov is not None:
        frame = Image.alpha_composite(frame, red_banner_ov)

      rgb_out = frame.convert("RGB")
      if f == handoff_start_frame - 1:
        last_intro_rgb = rgb_out
      proc.stdin.write(rgb_out.tobytes())
  finally:
    proc.stdin.close()
    proc.wait()

  return out_mp4, drop_times_sec
  """
  2050 Edge-Bleeding Spatial Intro:
  1. Opens full-bleed on the obsidian embossed THE AI NEWSROOM stage (zero boxes/halftones).
  2. Snaps oversized (1040x1460) luminous-rim glass slabs onto the stage so tilted corners slice
     clean off the viewport edges, dimming underlying slabs by 42% so the active photo stays vivid.
  3. Displays a kinetic bottom section stamp (WEST BENGAL / INDIA / WORLD / etc.) synced to each drop.
  4. Lands Story #1 last on top already near full-screen (~1060x1520, ~0.8 deg) and dissolves into
     Story #1's full-bleed opener over the final 0.45s with almost zero camera jump.
  """
  valid_pairs: list[tuple[Path, str]] = []
  labels_in = section_labels or []
  for idx, p in enumerate(ordered_story_images):
    if p and Path(p).exists():
      lbl = labels_in[idx] if idx < len(labels_in) and labels_in[idx] else f"SECTION {idx + 1}"
      valid_pairs.append((Path(p), lbl))

  if not valid_pairs:
    raise ValueError("No valid story images provided for stacked intro.")

  slot_u = (edition_slot or "MORNING").upper()
  is_casual = slot_u in ("PINK_BULLETIN", "OWLS_BOX")
  if slot_u == "PINK_BULLETIN":
    rim_rgb, accent_rgb = (255, 198, 224), (236, 72, 138)
  elif slot_u == "OWLS_BOX":
    rim_rgb, accent_rgb = (210, 178, 255), (252, 198, 38)
  elif slot_u == "EVENING":
    rim_rgb, accent_rgb = (255, 206, 184), (234, 88, 42)
  else:
    rim_rgb, accent_rgb = (196, 224, 255), (218, 34, 58)

  story1_img_path = valid_pairs[0][0]
  stack_sequence = list(reversed(valid_pairs)) if reverse_stack else list(valid_pairs)
  story1_idx = len(stack_sequence) - 1 if reverse_stack else 0
  total_slabs = len(stack_sequence)

  rng = random.Random(seed)
  bg_base = Image.open(base_bg_png).convert("RGB").resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)

  drop_times_sec = extract_intro_section_drop_times(
      intro_narration=intro_narration,
      num_sections=total_slabs,
      duration_sec=duration_sec,
      intro_audio_path=intro_audio_path,
      word_timings=word_timings,
      min_start_sec=0.28,
  )

  sign = rng.choice([-1.0, 1.0])
  cards_meta = []
  for idx, (img_p, sec_lbl) in enumerate(stack_sequence):
    if idx > 0:
      sign = -sign if rng.random() < 0.85 else sign
    is_s1 = (idx == story1_idx)

    # Final Story #1 card lands almost full-bleed with minimal tilt so transition into Story #1 has almost zero movement
    if is_s1:
      sw_use, sh_use = 1064, 1520
      rest_angle = round(sign * rng.uniform(0.5, 1.4), 2)
      twist_delta = sign * rng.uniform(1.4, 2.4)
      dx, dy = 0, 0
    else:
      sw_use, sh_use = card_w, card_h
      rest_angle = round(sign * rng.uniform(3.8, 7.2), 2)
      twist_delta = rng.choice([-1.0, 1.0]) * rng.uniform(2.2, 4.0)
      dx = rng.randint(-18, 18)
      dy = rng.randint(-16, 16)

    src_rgb = Image.open(img_p).convert("RGB")
    raw_slab = _prepare_glass_slab(src_rgb, slab_w=sw_use, slab_h=sh_use, rim_rgb=rim_rgb)
    settled_slab = raw_slab.rotate(rest_angle, resample=Image.Resampling.BICUBIC, expand=True)
    dimmed_slab = _dim_slab(settled_slab, factor=0.56)

    # Display order number in spoken sequence (Story #1 = 01)
    spoken_num = (total_slabs - idx) if reverse_stack else (idx + 1)
    scrim_c = (40, 10, 28) if slot_u == "PINK_BULLETIN" else ((16, 10, 38) if slot_u == "OWLS_BOX" else (6, 10, 18))
    stamp_ov = _build_section_stamp_overlay(
        canvas_w, canvas_h, spoken_num, total_slabs, sec_lbl,
        accent_rgb=accent_rgb, is_casual=is_casual, scrim_rgb=scrim_c, keep_case=(slot_u == "PINK_BULLETIN"),
    )

    cards_meta.append({
        "raw": raw_slab,
        "settled": settled_slab,
        "dimmed": dimmed_slab,
        "stamp": stamp_ov,
        "slab_w": sw_use,
        "slab_h": sh_use,
        "rest_angle": rest_angle,
        "start_angle": rest_angle + twist_delta,
        "dx": dx,
        "dy": dy,
        "drop_sec": drop_times_sec[idx],
    })

  story1_full = _fit_cover(Image.open(story1_img_path).convert("RGB"), canvas_w, canvas_h, center_y_ratio=0.42)
  detail_target = (
      Image.open(story1_detail_preview_png).convert("RGB").resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)
      if story1_detail_preview_png and Path(story1_detail_preview_png).exists()
      else None
  )

  total_frames = max(1, int(round(duration_sec * fps)))
  handoff_frames = min(int(0.45 * fps), max(8, total_frames // 6))
  handoff_start_frame = max(1, total_frames - handoff_frames)
  drop_anim_frames = max(5, int(0.18 * fps))  # crisp 0.18s whip-slam
  cx, cy = canvas_w // 2, stage_center_y

  cmd = [
      "ffmpeg", "-y",
      "-f", "rawvideo", "-vcodec", "rawvideo",
      "-s", f"{canvas_w}x{canvas_h}", "-pix_fmt", "rgb24", "-r", str(fps),
      "-i", "-",
      "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
      str(out_mp4),
  ]
  proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

  try:
    for f in range(total_frames):
      # Subtle obsidian stage motion
      bg_zoom = 1.0 + 0.025 * (f / max(1, total_frames - 1))
      zw, zh = int(canvas_w * bg_zoom), int(canvas_h * bg_zoom)
      bg_scaled = bg_base.resize((zw, zh), Image.Resampling.BILINEAR)
      bx, by = (zw - canvas_w) // 2, (zh - canvas_h) // 2
      bg_crop = bg_scaled.crop((bx, by, bx + canvas_w, by + canvas_h))

      # Recede obsidian brand backdrop once first slab lands
      first_drop_f = cards_meta[0]["drop_sec"] * fps
      if f > first_drop_f:
        dim_p = min(1.0, (f - first_drop_f) / max(1, drop_anim_frames))
        bg_crop = ImageEnhance.Brightness(bg_crop).enhance(1.0 - 0.55 * dim_p)

      frame = bg_crop.convert("RGBA")

      # Find highest active slab index at frame f
      top_active_idx = -1
      for idx, meta in enumerate(cards_meta):
        if f >= meta["drop_sec"] * fps:
          top_active_idx = idx

      # Draw stacked viewport-bleeding slabs (dimming slabs beneath the newest one)
      for idx, meta in enumerate(cards_meta):
        if idx > top_active_idx:
          continue
        if idx == story1_idx and f >= handoff_start_frame:
          continue

        start_f = meta["drop_sec"] * fps
        prog = min(1.0, (f - start_f) / drop_anim_frames)
        ease = 1.0 - (1.0 - prog) ** 4  # crisp whip ease_out_quart
        y_fall = int(-34 * (1.0 - ease))
        tx = cx + meta["dx"]
        ty = cy + meta["dy"] + y_fall

        if prog >= 0.999:
          card_img = meta["settled"] if idx == top_active_idx else meta["dimmed"]
        else:
          cur_angle = meta["start_angle"] + (meta["rest_angle"] - meta["start_angle"]) * ease
          scale = 1.12 - 0.12 * ease
          rot = meta["raw"].rotate(cur_angle, resample=Image.Resampling.BICUBIC, expand=True)
          sw, sh = max(2, int(rot.width * scale)), max(2, int(rot.height * scale))
          card_img = rot.resize((sw, sh), Image.Resampling.BILINEAR)

        _safe_alpha_paste(frame, card_img, tx - card_img.width // 2, ty - card_img.height // 2)

      # Kinetic bottom section stamp for whichever slab is currently on top
      if 0 <= top_active_idx < len(cards_meta) and f < handoff_start_frame:
        frame = Image.alpha_composite(frame, cards_meta[top_active_idx]["stamp"])

      # Final 0.45s: Story #1 is already near full-screen — gently straighten & dissolve into Beat #1
      if f >= handoff_start_frame:
        z_prog = min(1.0, (f - handoff_start_frame + 1) / handoff_frames)
        z_ease = z_prog * z_prog * (3.0 - 2.0 * z_prog)

        m0 = cards_meta[story1_idx]
        cur_w = int(m0["slab_w"] + (canvas_w - m0["slab_w"]) * z_ease)
        cur_h = int(m0["slab_h"] + (canvas_h - m0["slab_h"]) * z_ease)
        cur_cx = int(cx + (canvas_w // 2 - cx) * z_ease)
        cur_cy = int(cy + (canvas_h // 2 - cy) * z_ease)
        cur_ang = m0["rest_angle"] * (1.0 - z_ease)

        photo_scaled = story1_full.resize((cur_w, cur_h), Image.Resampling.BILINEAR)
        if detail_target is not None:
          detail_scaled = detail_target.resize((cur_w, cur_h), Image.Resampling.BILINEAR)
          photo_scaled = Image.blend(photo_scaled, detail_scaled, z_ease)

        if abs(cur_ang) > 0.12:
          card_rgba = photo_scaled.convert("RGBA").rotate(cur_ang, resample=Image.Resampling.BICUBIC, expand=True)
          _safe_alpha_paste(frame, card_rgba, cur_cx - card_rgba.width // 2, cur_cy - card_rgba.height // 2)
        else:
          frame.paste(photo_scaled, (cur_cx - cur_w // 2, cur_cy - cur_h // 2))

      proc.stdin.write(frame.convert("RGB").tobytes())
  finally:
    proc.stdin.close()
    proc.wait()

  return out_mp4, drop_times_sec