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
) -> Image.Image:
  """Renders a bold, airy lower-third section stamp that stays razor-sharp over bright photos."""
  ov = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
  d = ImageDraw.Draw(ov)

  # Deeper show-tinted bottom gradient scrim so white text stays crisp over bright photos
  scrim_y1, scrim_y2 = 1140, 1640
  for ry in range(scrim_y1, scrim_y2):
    prog = (ry - scrim_y1) / max(1, scrim_y2 - scrim_y1)
    alpha = int(min(236, 236 * (prog ** 1.05)))
    d.line([(0, ry), (canvas_w, ry)], fill=(*scrim_rgb, alpha))

  margin_x = 68
  bar_y = 1288
  d.rounded_rectangle([margin_x, bar_y, margin_x + 68, bar_y + 7], radius=4, fill=(*accent_rgb, 255))

  f_idx = _load_intro_font(26, kind="casual_hand" if is_casual else "pro_mono")
  idx_txt = f"{index_num:02d} / {total_num:02d}  •  {'Coming Up' if keep_case else 'COMING UP'}"
  _draw_spaced_text(d, (margin_x + 86 + 1, bar_y - 11 + 2), idx_txt, f_idx, (4, 6, 14, 190), tracking=2.6 if keep_case else 3.4)
  _draw_spaced_text(d, (margin_x + 86, bar_y - 11), idx_txt, f_idx, (255, 236, 246, 248) if keep_case else (234, 242, 255, 245), tracking=2.6 if keep_case else 3.4)

  raw_lbl = re.sub(r"\s+", " ", str(section_label or "Top Story")).strip()
  lbl = raw_lbl if keep_case else raw_lbl.upper()
  f_sz = 86 if len(lbl) <= 13 else (70 if len(lbl) <= 20 else 56)
  f_lbl = _load_intro_font(f_sz, kind="casual_hand" if is_casual else "pro_display")
  ty = bar_y + 24
  tr = 2.0 if keep_case else (3.5 if is_casual else 4.5)
  _draw_spaced_text(d, (margin_x + 3, ty + 4), lbl, f_lbl, (4, 6, 14, 210), tracking=tr)
  _draw_spaced_text(d, (margin_x, ty), lbl, f_lbl, (255, 252, 254, 255), tracking=tr)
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
    reverse_stack: bool = True,
    seed: Optional[int] = None,
    fps: int = 30,
    canvas_w: int = 1080,
    canvas_h: int = 1920,
) -> tuple[Path, list[float]]:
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