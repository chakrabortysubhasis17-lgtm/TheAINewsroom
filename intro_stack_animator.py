import array
import math
import os
import random
import re
import subprocess
import wave
from pathlib import Path
from typing import Optional
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

try:
  import cv2
except Exception:
  cv2 = None


def _crop_rgba_bbox(im: Image.Image) -> tuple[Image.Image, int, int] | None:
  bb = im.getbbox()
  if not bb:
    return None
  return im.crop(bb), bb[0], bb[1]


def _split_scrim_strips(scrim_ov: Image.Image, title_place: str) -> list[tuple[Image.Image, int, int]]:
  """Splits full-canvas scrim into active bands so empty middle pixels aren't composited 995 times."""
  w, h = scrim_ov.size
  strips: list[tuple[Image.Image, int, int]] = []
  top_h = 560 if title_place == "TOP" else 300
  bands = [(0, 0, w, top_h), (0, 1220, w, h)]
  if title_place == "LEFT":
    bands.append((0, 460, min(w, 620), 1220))
  for (x1, y1, x2, y2) in bands:
    sub = scrim_ov.crop((x1, y1, x2, y2))
    bb = sub.getbbox()
    if bb:
      strips.append((sub.crop(bb), x1 + bb[0], y1 + bb[1]))
  return strips

from visual_3d_overlays import (
    apply_screen_fx_on_frame,
    build_festival_3d_scene,
    build_preset_3d_assets,
    can_place_left_headline,
    classify_3d_situation,
    classify_screen_fx,
    composite_3d_preset_on_frame,
    composite_festival_3d_on_frame,
    detect_active_indian_festival,
    detect_face_and_saliency_boxes,
    get_protected_boxes,
    is_festival_muted_for_beat,
    organic_noise_1d,
    pick_2050_text_anim_style,
    pick_best_headline_zone,
    render_2050_kinetic_fg_frame,
    render_2050_transition_frame,
)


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
  rd = ImageDraw.Draw(rim)
  rd.rounded_rectangle(
      [pad, pad, pad + slab_w - 1, pad + slab_h - 1],
      radius=16,
      outline=(*rim_rgb, 156),
      width=2,
  )
  rd.line([(pad + 22, pad + 2), (pad + slab_w - 22, pad + 2)], fill=(255, 255, 255, 138), width=2)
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
    banner_txt, sub_txt = "GETTING READY", "PINK BULLETIN"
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
    title_placement: str = "TOP",
    title_y_jitter: int = 0,
) -> tuple[Image.Image, Image.Image, list[tuple[int, int, int, int]]]:
  """
  Returns (scrim_ov, text_stamp_ov, forbidden_text_boxes) cleanly separated so 2050 kinetic typography
  animates ONLY the text & badge without flashing the dark gradient scrims!
  """
  scrim_ov = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
  sd = ImageDraw.Draw(scrim_ov)

  top_scrim_h = 560 if title_placement == "TOP" else 300
  for ry in range(top_scrim_h):
    prog = 1.0 - (ry / max(1, top_scrim_h))
    alpha = int((218 if title_placement == "TOP" else 148) * (prog ** 1.18))
    sd.line([(0, ry), (canvas_w, ry)], fill=(*scrim_rgb, alpha))

  if title_placement == "LEFT":
    for rx in range(620):
      prog = 1.0 - (rx / 620.0)
      alpha = int(175 * (prog ** 1.25))
      sd.line([(rx, 460), (rx, 1280)], fill=(*scrim_rgb, alpha))

  scrim_y1, scrim_y2 = 1220, 1740
  for ry in range(scrim_y1, scrim_y2):
    prog = (ry - scrim_y1) / max(1, scrim_y2 - scrim_y1)
    alpha = int(min(238, 238 * (prog ** 1.15)))
    sd.line([(0, ry), (canvas_w, ry)], fill=(*scrim_rgb, alpha))
  sd.rectangle([0, scrim_y2, canvas_w, canvas_h], fill=(*scrim_rgb, 238))

  ov = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
  d = ImageDraw.Draw(ov)

  margin_x = 56
  max_hl_w = (430 if title_placement == "LEFT" else (canvas_w - margin_x - 118))
  raw_sec = re.sub(r"\s+", " ", str(section_label or "TOP STORY")).strip()
  sec_txt = raw_sec if keep_case else raw_sec.upper()

  raw_hl = re.sub(r"\s+", " ", str(headline_title or sec_txt)).strip()
  hl_disp = raw_hl if keep_case else raw_hl.upper()
  hl_tr = 1.4 if keep_case else (2.0 if is_casual else 2.2)
  f_sz = 68 if title_placement == "LEFT" else 80
  f_hl = _load_intro_font(f_sz, kind="casual_hand" if is_casual else "pro_display")
  hl_lines = _wrap_intro_headline(d, hl_disp, f_hl, max_hl_w, tracking=hl_tr)
  max_lines = 3 if title_placement == "LEFT" else 2
  while len(hl_lines) > max_lines and f_sz > 50:
    f_sz -= 4
    f_hl = _load_intro_font(f_sz, kind="casual_hand" if is_casual else "pro_display")
    hl_lines = _wrap_intro_headline(d, hl_disp, f_hl, max_hl_w, tracking=hl_tr)

  hl_lines = hl_lines[:max_lines]
  line_step = int(f_sz * 1.22)
  if title_placement == "LEFT":
    hl_start_y = max(560, min(920, 690 + title_y_jitter))
  elif title_placement == "CHIN_SHOULDER_BAND":
    hl_start_y = max(690, min(840, 740 + title_y_jitter))
  else:
    # Top headline sits cleanly below the quiet top notification band (y=218..430)
    hl_start_y = max(218, min(300, 238 + title_y_jitter))

  # Lowered '01 / XX • Category' badge sitting cleanly with 50px air above 2-line IntroCap subtitles
  kicker_y = 1310
  f_idx = _load_intro_font(28, kind="casual_hand" if is_casual else "pro_mono")
  idx_txt = f"{index_num:02d} / {total_num:02d}  •  {sec_txt}"
  idx_tr = 2.0 if keep_case else 2.4
  pw = min(canvas_w - margin_x - 120, _spaced_text_width(d, idx_txt, f_idx, tracking=idx_tr) + 44)
  d.rounded_rectangle([margin_x, kicker_y, margin_x + pw, kicker_y + 50], radius=25, fill=(*accent_rgb, 214), outline=(255, 255, 255, 165), width=2)
  d.line([(margin_x + 24, kicker_y + 2), (margin_x + pw - 24, kicker_y + 2)], fill=(255, 255, 255, 130), width=1)
  ibb = d.textbbox((0, 0), idx_txt, font=f_idx)
  iy = kicker_y + (50 - (ibb[3] - ibb[1])) // 2 - ibb[1]
  _draw_spaced_text(d, (margin_x + 22, iy), idx_txt, f_idx, (255, 255, 255, 255), tracking=idx_tr)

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
  max_hl_x2 = margin_x + 200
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
      max_hl_x2 = max(max_hl_x2, int(round(cx + ww)) + 20)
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
          if re.search(r"\b(passes?\s+away|passed\s+away|dies?\s+at|died\s+at|obituary|mourns?|funeral|tragedy)\b", hl_disp, re.I):
            p_fill, p_ink = (198, 214, 236, 235), (14, 22, 38, 255)
          elif re.search(r"\b(scam|looted|war|blast|dead|burns|burning|murdered|fake|trap|avoid|bleeds|poison|danger|stop|banned|fire|crash|fraud|summoned|shut|closed)\b", run_txt, re.I):
            p_fill, p_ink = (225, 29, 56, 240), (255, 255, 255, 255)
          elif re.search(r"\b(buy|save|savings|relief|win|won|fixed|free|safe|verify|1930|cure|glow|smart)\b", run_txt, re.I):
            p_fill, p_ink = (26, 138, 224, 240), (255, 255, 255, 255)
          else:
            p_fill, p_ink = hl_bg, hl_fg
          d.rounded_rectangle(
              [int(round(x_spans[i_w][0])) - 12, bbox[1] - 8, int(round(x_spans[r_end][1])) + 12, bbox[3] + 8],
              radius=14,
              fill=p_fill,
              outline=(255, 255, 255, 130),
              width=1,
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
        for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2), (3, 4)):
          _draw_spaced_text(d, (wx + ox, cy + oy), w, f_hl, (4, 6, 14, 235), tracking=hl_tr)
        _draw_spaced_text(d, (wx, cy), w, f_hl, (255, 255, 255, 255), tracking=hl_tr)
    cy += line_step

  forbidden_boxes = [
      (margin_x - 16, hl_start_y - 16, min(canvas_w, max_hl_x2 + 16), cy + 16),
      (margin_x - 10, kicker_y - 12, margin_x + pw + 16, kicker_y + 62),
  ]
  return scrim_ov, ov, forbidden_boxes


def _safe_alpha_paste(canvas: Image.Image, overlay: Image.Image, x: int, y: int) -> None:
  cw, ch = canvas.size
  ow, oh = overlay.size
  sx1, sy1 = max(0, -x), max(0, -y)
  sx2, sy2 = min(ow, cw - x), min(oh, ch - y)
  if sx2 <= sx1 or sy2 <= sy1:
    return
  canvas.alpha_composite(overlay.crop((sx1, sy1, sx2, sy2)), (max(0, x), max(0, y)))


def _extract_frame_rms_envelope(audio_path: Optional[Path], total_frames: int, fps: int) -> list[float]:
  """Extracts normalized 0..1 voice amplitude per frame for live pulsing equalizer bars."""
  if not audio_path or not Path(audio_path).exists():
    return [0.35 + 0.35 * abs(math.sin(i * 0.25)) for i in range(total_frames)]
  try:
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(audio_path), "-ac", "1", "-ar", "12000", "-f", "s16le", "-"]
    )
    samples = array.array("h")
    samples.frombytes(raw)
    spf = max(1, 12000 // max(1, fps))
    vals = []
    for f_i in range(total_frames):
      chunk = samples[f_i * spf : (f_i + 1) * spf]
      vals.append(((sum(s * s for s in chunk) / len(chunk)) ** 0.5) if chunk else 0.1)
    peak = max(vals) if vals else 1.0
    return [min(1.0, v / max(400.0, peak * 0.72)) for v in vals]
  except Exception:
    return [0.35 + 0.35 * abs(math.sin(i * 0.25)) for i in range(total_frames)]


def _load_subtle_notif_font(size: int):
  fonts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
  for p in (
      os.path.join(fonts_dir, "DMSans-Medium.ttf"),
      os.path.join(fonts_dir, "Outfit-Medium.ttf"),
      r"C:\Windows\Fonts\segoeui.ttf",
  ):
    if os.path.isfile(p):
      return ImageFont.truetype(p, size)
  return ImageFont.load_default()


def _draw_subtle_intro_next_whisper(
    frame_rgba: Image.Image,
    next_label: str,
    alpha_01: float,
    canvas_w: int = 1080,
) -> None:
  """Low-contrast, eye-friendly top peripheral whisper (no bright white box, never clips right edge)."""
  if not next_label or alpha_01 <= 0.03:
    return
  clean_next = re.sub(r"\s+", " ", str(next_label)).strip()
  if len(clean_next) > 28:
    clean_next = clean_next[:27].rsplit(" ", 1)[0] + "…"
  txt = f"Up next  ·  {clean_next}"
  f_n = _load_subtle_notif_font(18)
  ov = Image.new("RGBA", frame_rgba.size, (0, 0, 0, 0))
  d = ImageDraw.Draw(ov)
  tw = int(round(d.textlength(txt, font=f_n)))
  pw = min(460, tw + 34)
  px2 = canvas_w - 44
  px1 = px2 - pw
  py1, py2 = 148, 180
  bg_a = int(128 * alpha_01)
  rim_a = int(76 * alpha_01)
  txt_a = int(220 * alpha_01)
  d.rounded_rectangle([px1, py1, px2, py2], radius=16, fill=(14, 20, 34, bg_a), outline=(210, 224, 245, rim_a), width=1)
  bb = d.textbbox((0, 0), txt, font=f_n)
  ty = py1 + ((py2 - py1) - (bb[3] - bb[1])) // 2 - bb[1]
  d.text((px1 + 17, ty), txt, font=f_n, fill=(214, 224, 240, txt_a))
  frame_rgba.alpha_composite(ov)


def _build_glare_streak(canvas_w: int, canvas_h: int) -> Image.Image:
  g = Image.new("RGBA", (220, canvas_h), (0, 0, 0, 0))
  gd = ImageDraw.Draw(g)
  for x in range(220):
    a = int(68 * math.sin(math.pi * (x / 219.0)) ** 2)
    gd.line([(x, 0), (x, canvas_h)], fill=(255, 255, 255, a))
  return g.rotate(-16, resample=Image.Resampling.BILINEAR, expand=True)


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
    section_regions: Optional[list[str]] = None,
    scene_designs: Optional[list[dict]] = None,
) -> tuple[Path, list[float]]:
  """2050s Hyper-Kinetic Headlines Mini-Reel: glare sweep, live EQ, progress bar, story dots, mid-card icon & NEXT UP peek."""
  valid_entries: list[tuple[Path, str, str, list[str], str, dict]] = []
  labels_in = section_labels or []
  titles_in = headline_titles or []
  hls_in = headline_highlights or []
  regs_in = section_regions or []
  des_in = scene_designs or []
  for idx, p in enumerate(ordered_story_images):
    if p and Path(p).exists():
      lbl = labels_in[idx] if idx < len(labels_in) and labels_in[idx] else f"SECTION {idx + 1}"
      ttl = titles_in[idx] if idx < len(titles_in) and titles_in[idx] else lbl
      hlw = list(hls_in[idx]) if idx < len(hls_in) and hls_in[idx] else []
      reg_s = str(regs_in[idx]) if idx < len(regs_in) and regs_in[idx] else ""
      des_d = dict(des_in[idx]) if idx < len(des_in) and isinstance(des_in[idx], dict) else {}
      valid_entries.append((Path(p), lbl, ttl, hlw, reg_s, des_d))

  if not valid_entries:
    raise ValueError("No valid story images provided for stacked intro.")

  slot_u = (edition_slot or "MORNING").upper()
  is_casual = slot_u in ("PINK_BULLETIN", "OWLS_BOX")
  if slot_u == "PINK_BULLETIN":
    rim_rgb, accent_rgb, mote_rgb = (255, 198, 224), (236, 72, 138), (255, 224, 168)
  elif slot_u == "OWLS_BOX":
    rim_rgb, accent_rgb, mote_rgb = (210, 178, 255), (252, 198, 38), (196, 152, 255)
  elif slot_u == "EVENING":
    rim_rgb, accent_rgb, mote_rgb = (255, 206, 184), (234, 88, 42), (255, 208, 112)
  else:
    rim_rgb, accent_rgb, mote_rgb = (196, 224, 255), (218, 34, 58), (255, 212, 71)

  stack_sequence = list(reversed(valid_entries)) if reverse_stack else list(valid_entries)
  total_slabs = len(stack_sequence)

  rng = random.Random(seed)
  bg_base = Image.open(base_bg_png).convert("RGB").resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)

  bumper_sec = 0.85 if duration_sec >= 8.0 else 0.0
  headlines_end_sec = max(1.0, duration_sec - bumper_sec)
  latest_drop = max(0.60, headlines_end_sec - 0.80)
  if explicit_drop_times and len(explicit_drop_times) >= 2:
    clean_ts = [round(max(0.0, min(latest_drop, float(t))), 3) for t in explicit_drop_times]
    clean_ts[0] = 0.0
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
  red_banner_crop = _crop_rgba_bbox(red_banner_ov) if red_banner_ov is not None else None
  glare_img = _build_glare_streak(canvas_w, canvas_h)
  fest_key_intro, _ = detect_active_indian_festival()

  sign = rng.choice([-1.0, 1.0])
  cards_meta = []
  for idx, (img_p, sec_lbl, hl_ttl, hl_w, sec_reg, c_des) in enumerate(stack_sequence):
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

    print(f"     [Intro Stack | Prep {idx + 1}/{total_slabs}] '{hl_ttl[:36]}' ({sec_reg or sec_lbl})...", flush=True)
    # Vision + OpenCV face-safe intro headline placement honoring Gemini's design cues
    v_layout_i = c_des.get("vision_layout") if isinstance(c_des.get("vision_layout"), dict) else {}
    bg_fit_for_spots = _fit_cover(src_rgb, canvas_w, canvas_h, center_y_ratio=0.42)
    face_boxes_intro, focal_objs_intro = get_protected_boxes(bg_fit_for_spots, v_layout_i, include_focal_objects=True)
    print(f"       -> detected {len(face_boxes_intro)} face(s), {len(focal_objs_intro)} prop(s)", flush=True)
    pref_hz = str(c_des.get("headline_zone") or ("MID_LEFT" if (can_place_left_headline(bg_fit_for_spots, vision_layout=v_layout_i) and idx > 0 and rng.random() < 0.50) else "TOP_WIDE"))
    best_hz, _, _, _ = pick_best_headline_zone(
        bg_fit_for_spots, face_boxes_intro, preferred_zone=pref_hz,
        has_lower_content=True, vision_layout=v_layout_i,
    )
    title_place = "LEFT" if best_hz == "MID_LEFT" else ("CHIN_SHOULDER_BAND" if best_hz == "CHIN_SHOULDER_BAND" else "TOP")
    y_jit = rng.randint(-16, 22)

    spoken_num = (total_slabs - idx) if reverse_stack else (idx + 1)
    scrim_c = (40, 10, 28) if slot_u == "PINK_BULLETIN" else ((16, 10, 38) if slot_u == "OWLS_BOX" else (6, 10, 18))
    scrim_ov, stamp_ov, forbidden_boxes = _build_section_stamp_overlay(
        canvas_w, canvas_h, spoken_num, total_slabs, sec_lbl,
        accent_rgb=accent_rgb, is_casual=is_casual, scrim_rgb=scrim_c,
        keep_case=(slot_u == "PINK_BULLETIN"),
        headline_title=hl_ttl, highlight_words=hl_w,
        title_placement=title_place, title_y_jitter=y_jit,
    )
    _fest_ov_p = str(c_des.get("emoticon_preset") or "")
    if fest_key_intro and not is_festival_muted_for_beat(hl_ttl, sec_lbl, preset_key=_fest_ov_p):
      _fest_p_map_i = {
          "NEW_YEAR": ("HERO_TRIUMPH", "MEDIA_VIRAL_BUZZ"),
          "CHRISTMAS": ("HERO_TRIUMPH", "WEATHER_COLD"),
          "DIWALI": ("HERO_TRIUMPH", "ASTROLOGY_RASHI"),
          "DURGA_PUJA": ("HERO_TRIUMPH", "FASHION_STYLE"),
          "HOLI": ("BEAUTY_GLOW", "HERO_TRIUMPH"),
          "EID": ("ASTROLOGY_RASHI", "HERO_TRIUMPH"),
          "SARASWATI_PUJA": ("ASTROLOGY_RASHI", "BEAUTY_GLOW"),
          "MAKAR_SANKRANTI": ("TRAVEL_ESCAPE", "HERO_TRIUMPH"),
          "REPUBLIC_DAY": ("GLOBAL_BROADCAST", "HERO_TRIUMPH"),
          "INDEPENDENCE_DAY": ("GLOBAL_BROADCAST", "HERO_TRIUMPH"),
          "GANDHI_JAYANTI": ("GLOBAL_BROADCAST", "HERBAL_REMEDY"),
      }
      _pair_i = _fest_p_map_i.get(fest_key_intro, ("HERO_TRIUMPH", "MEDIA_VIRAL_BUZZ"))
      _fest_ov_p = _pair_i[idx % 2]
    preset_key, _ = classify_3d_situation(
        hl_ttl, sec_lbl, "", sec_reg,
        slot_u=slot_u, override_preset=_fest_ov_p,
    )
    _fest_ov_fx = ""
    if fest_key_intro and not is_festival_muted_for_beat(hl_ttl, sec_lbl, preset_key=preset_key):
      _fest_fx_rings_i = {
          "NEW_YEAR": (
              "NY_MIDNIGHT_FIREWORKS_BARRAGE",
              "NY_CHAMPAGNE_CORK_SHOWER",
              "NY_2027_COUNTDOWN_DROP",
              "NY_DISCO_LASER_SWEEP",
              "NY_GOLDEN_SPARKLER_CURTAIN",
              "NY_MIDNIGHT_STARBURST_FLASH",
          ),
          "CHRISTMAS": ("CHAMPION_CONFETTI_CANNON", "COLD_WAVE_FROST", "FAIRY_LIGHT_TWINKLE"),
          "DIWALI": ("DIWALI_SPARKLER_SHOWER", "SCREEN_ON_FIRE", "GOLDEN_HOUR_SUNBEAM"),
          "DURGA_PUJA": ("ALTA_FESTIVE_GLOW", "SILK_RIBBON_DRAPE", "CHAMPION_CONFETTI_CANNON"),
          "HOLI": ("HOLI_COLOR_BURST", "SPRING_BREEZE_PETALS", "CHAMPION_CONFETTI_CANNON"),
          "EID": ("MIDNIGHT_STARGAZE_DRIFT", "FAIRY_LIGHT_TWINKLE", "GOLDEN_HOUR_SUNBEAM"),
          "SARASWATI_PUJA": ("GOLDEN_HOUR_SUNBEAM", "ALTA_FESTIVE_GLOW", "SPARKLE_GLOW"),
          "MAKAR_SANKRANTI": ("SPRING_BREEZE_PETALS", "GOLDEN_HOUR_SUNBEAM", "COASTAL_BREEZE_SPRAY"),
          "REPUBLIC_DAY": ("SUMMIT_FLAG_RIBBON", "CHAMPION_CONFETTI_CANNON", "PARLIAMENT_SPOTLIGHT"),
          "INDEPENDENCE_DAY": ("SUMMIT_FLAG_RIBBON", "CHAMPION_CONFETTI_CANNON", "HERO_PHOENIX_RISE"),
          "GANDHI_JAYANTI": ("SUMMIT_FLAG_RIBBON", "HERBAL_CALM_BREATHE", "GOLDEN_HOUR_SUNBEAM"),
      }
      _ring_i = _fest_fx_rings_i.get(fest_key_intro, ("CHAMPION_CONFETTI_CANNON", "FAIRY_LIGHT_TWINKLE"))
      _fest_ov_fx = _ring_i[idx % len(_ring_i)]
    screen_fx_key = classify_screen_fx(
        hl_ttl, sec_lbl, "", sec_reg, slot_u=slot_u, preset_key=preset_key, override_fx=_fest_ov_fx,
    )
    intro_forb = list(forbidden_boxes) + list(focal_objs_intro) + [
        (0, 0, canvas_w, 224),
        (0, 1296, canvas_w, canvas_h),
        (924, 960, canvas_w, canvas_h),
    ]
    icon_3d_assets = build_preset_3d_assets(
        preset_key, bg_fit_for_spots, intro_forb,
        seed=(seed or 42) + idx * 131,
        face_boxes=face_boxes_intro,
        kinetic_level=str(c_des.get("kinetic_level") or "MAX_10X"),
        vision_layout=v_layout_i,
        motion_override=str(c_des.get("motion_choreography") or "AUTO"),
    )
    fest_intro_scene = None
    if fest_key_intro and not is_festival_muted_for_beat(hl_ttl, sec_lbl, preset_key=preset_key):
      ff_boxes = list(intro_forb)
      if icon_3d_assets.get("anchor"):
        ax_i, ay_i = icon_3d_assets["anchor"]
        ff_boxes.append((ax_i - 18, ay_i - 18, ax_i + icon_3d_assets.get("w", 280) + 18, ay_i + icon_3d_assets.get("h", 220) + 18))
      fest_intro_scene = build_festival_3d_scene(
          fest_key_intro, bg_fit_for_spots, ff_boxes,
          face_boxes=face_boxes_intro, seed=(seed or 42) + idx * 211, max_objects=2,
          vision_layout=v_layout_i,
      )
    next_label_txt = stack_sequence[idx + 1][2] if (idx + 1 < total_slabs) else ""

    cards_meta.append({
        "raw": raw_slab,
        "settled": settled_slab,
        "dimmed": dimmed_slab,
        "scrim": scrim_ov,
        "scrim_strips": _split_scrim_strips(scrim_ov, title_place),
        "stamp": stamp_ov,
        "stamp_crop": _crop_rgba_bbox(stamp_ov),
        "stamp_anim": pick_2050_text_anim_style((seed or 42) + idx * 19),
        "icon_3d": icon_3d_assets,
        "fest_3d": fest_intro_scene,
        "screen_fx": screen_fx_key,
        "next_label": next_label_txt,
        "is_shock": bool(not is_casual and re.search(r"\b(blast|war|dead|shut|summoned|looted|scam|burns|fire|crash)\b", hl_ttl, re.I)),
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
  eq_env = _extract_frame_rms_envelope(intro_audio_path, total_frames, fps)
  bumper_frames = int(round(bumper_sec * fps)) if bumper_sec > 0.0 else 0
  handoff_frames = min(int(0.40 * fps), max(8, total_frames // 10))
  bumper_start_frame = max(1, total_frames - bumper_frames) if bumper_frames > 0 else max(1, total_frames - handoff_frames)
  handoff_start_frame = max(1, total_frames - handoff_frames)
  drop_anim_frames = max(5, int(0.18 * fps))
  cx, cy = canvas_w // 2, stage_center_y

  bg_dimmed = ImageEnhance.Brightness(bg_base).enhance(0.45).convert("RGBA")
  dim_stack_before: list[Image.Image] = []
  settled_photo_by_idx: list[Image.Image] = []  # Photo slab ONLY (stamp composites AFTER 3D icons so text is never blocked!)
  running_dim = bg_dimmed.copy()
  for idx, meta in enumerate(cards_meta):
    dim_stack_before.append(running_dim.copy())
    tx, ty = cx + meta["dx"], cy + meta["dy"]
    active_comp = running_dim.copy()
    _safe_alpha_paste(active_comp, meta["settled"], tx - meta["settled"].width // 2, ty - meta["settled"].height // 2)
    settled_photo_by_idx.append(active_comp.convert("RGB"))
    _safe_alpha_paste(running_dim, meta["dimmed"], tx - meta["dimmed"].width // 2, ty - meta["dimmed"].height // 2)

  settled_photo_np = [np.asarray(im, dtype=np.uint8) for im in settled_photo_by_idx] if cv2 is not None else []
  motes = [(rng.randint(30, canvas_w - 30), rng.randint(180, 1480), rng.randint(3, 7), rng.uniform(0.6, 1.8)) for _ in range(12)]
  white_flash = Image.new("RGB", (canvas_w, canvas_h), (242, 248, 255))

  cmd = [
      "ffmpeg", "-y",
      "-f", "rawvideo", "-vcodec", "rawvideo",
      "-s", f"{canvas_w}x{canvas_h}", "-pix_fmt", "rgb24", "-r", str(fps),
      "-i", "-",
      "-r", str(fps), "-video_track_timescale", "30000",
      "-c:v", "libx264", "-preset", "superfast", "-crf", "18", "-bf", "0", "-pix_fmt", "yuv420p",
      str(out_mp4),
  ]
  proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
  last_intro_rgb = settled_photo_by_idx[-1] if settled_photo_by_idx else bg_base

  try:
    for f in range(total_frames):
      # Post-Headlines Branded Bumper (1.8s breather with luminous glass-flash handoff)
      if bumper_frames > 0 and f >= bumper_start_frame:
        bf = f - bumper_start_frame
        b_prog = min(1.0, bf / max(1, bumper_frames - 1))
        bz = 1.0 + 0.025 * b_prog
        zw, zh = int(canvas_w * bz), int(canvas_h * bz)
        b_scaled = bg_base.resize((zw, zh), Image.Resampling.BILINEAR)
        bx, by = (zw - canvas_w) // 2, (zh - canvas_h) // 2
        bumper_rgb = b_scaled.crop((bx, by, bx + canvas_w, by + canvas_h))
        if bf < 4:
          out_rgb = Image.blend(last_intro_rgb, white_flash, 0.35 * (bf + 1) / 4.0)
        elif bf < 10:
          out_rgb = Image.blend(white_flash, bumper_rgb, (bf - 3) / 6.0)
        elif f >= handoff_start_frame:
          z_prog = min(1.0, (f - handoff_start_frame + 1) / handoff_frames)
          tr_style = "OPTICAL_CLARITY_SWEEP" if slot_u == "PINK_BULLETIN" else ("VOLUMETRIC_INK_BLOOM" if slot_u == "OWLS_BOX" else "DIAGONAL_KINETIC_SLICE")
          out_rgb = render_2050_transition_frame(bumper_rgb, detail_target, z_prog, style=tr_style)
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
      next_f = (cards_meta[top_active_idx + 1]["drop_sec"] * fps) if (top_active_idx + 1 < total_slabs) else float(bumper_start_frame)
      card_span_f = max(12.0, next_f - start_f)
      rel_f = f - start_f
      eff_drop_f = 0 if top_active_idx == 0 else drop_anim_frames
      prog = 1.0 if top_active_idx == 0 else min(1.0, rel_f / drop_anim_frames)

      if prog < 0.999:
        ease = 1.0 - (1.0 - prog) ** 4
        y_fall = int(-42 * (1.0 - ease))
        tx, ty = cx + meta["dx"], cy + meta["dy"] + y_fall
        cur_angle = meta["start_angle"] + (meta["rest_angle"] - meta["start_angle"]) * ease
        scale = 1.13 - 0.13 * ease
        rot = meta["raw"].rotate(cur_angle, resample=Image.Resampling.BICUBIC, expand=True)
        sw, sh = max(2, int(rot.width * scale)), max(2, int(rot.height * scale))
        card_img = rot.resize((sw, sh), Image.Resampling.BILINEAR)
        frame = dim_stack_before[top_active_idx].copy()
        _safe_alpha_paste(frame, card_img, tx - card_img.width // 2, ty - card_img.height // 2)
        frame = Image.alpha_composite(frame, meta["scrim"])
      else:
        hold_p = min(1.0, max(0.0, (rel_f - eff_drop_f) / max(1.0, card_span_f - eff_drop_f)))
        # Dynamic 2-stage push-in + subtle horizontal pan + 3-frame breaking-shock micro-shake
        hz = 1.0 + (0.022 * hold_p if hold_p < 0.45 else 0.010 + 0.042 * (hold_p - 0.45))
        pan_dir = 1 if (top_active_idx % 2 == 0) else -1
        shk_f = int(rel_f - eff_drop_f)
        shk_amp = 18.0 if meta["is_shock"] else 12.0
        shake_x = int(shk_amp * math.sin(shk_f * 2.4) * (1.0 - shk_f / 9.0)) if (0 <= shk_f < 9) else 0
        shake_y = int((shk_amp * 0.72) * math.cos(shk_f * 2.9) * (1.0 - shk_f / 9.0)) if (0 <= shk_f < 9) else 0
        if cv2 is not None and settled_photo_np:
          src_np = settled_photo_np[top_active_idx]
          cw_c = max(2, int(round(canvas_w / hz)))
          ch_c = max(2, int(round(canvas_h / hz)))
          pan_max = max(0, canvas_w - cw_c)
          drift_x = int(5 * organic_noise_1d((seed or 42) + top_active_idx * 17, f * 0.035))
          drift_y = int(5 * organic_noise_1d((seed or 42) + top_active_idx * 31, f * 0.030))
          cx_o = max(0, min(pan_max, pan_max // 2 + int(pan_dir * pan_max * 0.35 * hold_p) + int(round(shake_x / hz)) + drift_x))
          cy_o = max(0, min(canvas_h - ch_c, (canvas_h - ch_c) // 2 + int(round(shake_y / hz)) + drift_y))
          frame = Image.fromarray(
              cv2.resize(src_np[cy_o : cy_o + ch_c, cx_o : cx_o + cw_c], (canvas_w, canvas_h), interpolation=cv2.INTER_CUBIC)
          ).convert("RGBA")
        else:
          zw, zh = int(canvas_w * hz), int(canvas_h * hz)
          base_s = settled_photo_by_idx[top_active_idx].resize((zw, zh), Image.Resampling.BILINEAR)
          pan_x = int(pan_dir * (zw - canvas_w) * 0.35 * hold_p)
          lx = max(0, min(zw - canvas_w, (zw - canvas_w) // 2 + pan_x + shake_x))
          ly = max(0, min(zh - canvas_h, (zh - canvas_h) // 2))
          frame = base_s.crop((lx, ly, lx + canvas_w, ly + canvas_h)).convert("RGBA")

        # 0. Initial/extended screen-wide FX (earthquake shake, tsunami splash, flames, crown spotlight, etc.) BEFORE text scrims!
        amp_cur = eq_env[f] if f < len(eq_env) else 0.35
        if meta.get("screen_fx") and 0.0 <= hold_p <= 0.88:
          sf_t = hold_p / 0.88
          a_sf = min(1.0, sf_t / 0.12, (1.0 - sf_t) / 0.18)
          apply_screen_fx_on_frame(
              frame, meta["screen_fx"], sf_t,
              alpha_01=max(0.0, a_sf), voice_energy=amp_cur,
              seed=(seed or 42) + top_active_idx * 97, apply_pixel_warp=True,
          )

        # 1. Steady scrim strips + diagonal glass light-sweep right after card lands
        for s_im, sx_p, sy_p in meta["scrim_strips"]:
          frame.alpha_composite(s_im, (sx_p, sy_p))
        if 0 <= (rel_f - eff_drop_f) < 11:
          gl_p = (rel_f - eff_drop_f) / 10.0
          gx = int(-320 + (canvas_w + 460) * gl_p)
          _safe_alpha_paste(frame, glare_img, gx, -120)

        # 2. Audio-Reactive Festival & 3D Emoticons FIRST (collision-gated around faces/text AND strictly behind headline!)
        post_drop_f = int(rel_f) - eff_drop_f
        amp_cur = eq_env[f] if f < len(eq_env) else 0.35
        if meta.get("fest_3d") and 0.04 <= hold_p <= 0.96:
          ft_i = (hold_p - 0.04) / 0.92
          a_fi = min(1.0, ft_i / 0.12, (1.0 - ft_i) / 0.12)
          composite_festival_3d_on_frame(frame, meta["fest_3d"], ft_i, alpha_01=max(0.0, a_fi), voice_energy=amp_cur)
        if 0.10 <= hold_p <= 0.95:
          ic_t = (hold_p - 0.10) / 0.85
          fade_in_ic = min(1.0, ic_t / 0.10)
          fade_out_ic = min(1.0, (1.0 - ic_t) / 0.14)
          composite_3d_preset_on_frame(frame, meta["icon_3d"], ic_t, alpha_01=min(fade_in_ic, fade_out_ic), voice_energy=amp_cur)

        # 3. Crisp 2050 kinetic entrance on headline + lowered 01/XX badge ON TOP so text is never obscured
        if top_active_idx > 0 and 0 <= post_drop_f < 9:
          k_stamp = render_2050_kinetic_fg_frame(meta["stamp"], (post_drop_f + 1) / 9.0, style=meta.get("stamp_anim", "MASK_WIPE_UP"))
          frame = Image.alpha_composite(frame, k_stamp)
        elif meta.get("stamp_crop"):
          st_im, st_x, st_y = meta["stamp_crop"]
          frame.alpha_composite(st_im, (st_x, st_y))
        if post_drop_f == 0 or (post_drop_f > 0 and post_drop_f % 45 == 0):
          print(
              f"     [Intro Stack | Render] Slab {top_active_idx + 1}/{len(cards_meta)} "
              f"({int(100 * hold_p)}%) | Total {f + 1}/{total_frames}...",
              flush=True,
          )

        # 4. Subtle top-right "Up next" whisper on News editions only (kept off Pink Bulletin & Owl's Box)
        rem_sec = (next_f - f) / float(fps)
        if slot_u not in ("PINK_BULLETIN", "OWLS_BOX") and meta["next_label"] and 0.05 < rem_sec <= 1.25:
          a_in = min(1.0, (1.25 - rem_sec) / 0.30)
          a_out = min(1.0, (rem_sec - 0.05) / 0.30)
          _draw_subtle_intro_next_whisper(frame, meta["next_label"], alpha_01=min(a_in, a_out), canvas_w=canvas_w)

      # Live peripheral HUD: properly alpha-composited translucent bokeh motes + glassy banner + live EQ + progress bar + dots
      if red_banner_crop is not None:
        rb_im, rb_x, rb_y = red_banner_crop
        frame.alpha_composite(rb_im, (rb_x, rb_y))
      hud_ov = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
      hud_d = ImageDraw.Draw(hud_ov)

      for mi_m, (mx0, my0, mr, mspd) in enumerate(motes):
        my_cur = int((my0 - f * mspd) % 1420) + 120
        mx_cur = int(mx0 + 18 * organic_noise_1d((seed or 42) + mi_m * 19, f * 0.025 + mr))
        hud_d.ellipse([mx_cur - mr, my_cur - mr, mx_cur + mr, my_cur + mr], fill=(*mote_rgb, 56))

      amp = eq_env[f] if f < len(eq_env) else 0.4
      eq_x0, eq_mid_y = canvas_w - 118, 1571
      for bi in range(4):
        bh = int(8 + 26 * min(1.0, amp * (0.75 + 0.45 * abs(math.sin(f * 0.35 + bi * 1.3)))))
        bx = eq_x0 + bi * 11
        hud_d.rounded_rectangle([bx, eq_mid_y - bh // 2, bx + 6, eq_mid_y + bh // 2], radius=3, fill=(*accent_rgb, 238))

      prog_ratio = min(1.0, f / max(1.0, float(bumper_start_frame)))
      bar_x1, bar_x2, bar_y = 52, canvas_w - 52, 1608
      hud_d.rounded_rectangle([bar_x1, bar_y, bar_x2, bar_y + 6], radius=3, fill=(255, 255, 255, 68))
      fill_x2 = bar_x1 + max(10, int((bar_x2 - bar_x1) * prog_ratio))
      hud_d.rounded_rectangle([bar_x1, bar_y, fill_x2, bar_y + 6], radius=3, fill=(*accent_rgb, 245))
      dot_y, dot_gap, dot_x0 = 1626, 22, 52
      for di in range(total_slabs):
        dx_c = dot_x0 + di * dot_gap
        is_cur = (di == top_active_idx)
        is_done = (di < top_active_idx)
        dr = 6 if is_cur else 4
        d_col = (*accent_rgb, 255) if is_cur else ((255, 255, 255, 215) if is_done else (255, 255, 255, 86))
        hud_d.ellipse([dx_c - dr, dot_y - dr, dx_c + dr, dot_y + dr], fill=d_col)
      frame.alpha_composite(hud_ov)

      rgb_out = frame.convert("RGB")
      if f == bumper_start_frame - 1:
        last_intro_rgb = rgb_out
      proc.stdin.write(rgb_out.tobytes())
  finally:
    proc.stdin.close()
    proc.wait()

  return out_mp4, drop_times_sec
