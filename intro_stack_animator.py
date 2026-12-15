import array
import math
import random
import re
import subprocess
import wave
from pathlib import Path
from typing import Optional
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def _detect_speech_window(audio_path: Optional[Path], duration_sec: float) -> tuple[float, float]:
  """Finds active speech start/end inside beat_00_intro.mp3 so photo drops align with spoken words."""
  default_start = min(0.22, duration_sec * 0.05)
  default_end = max(default_start + 0.8, duration_sec - 0.82)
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

    sp_start = max(0.08, active[0] * 0.04)
    sp_end = min(duration_sec - 0.78, max(sp_start + 0.8, active[-1] * 0.04))
    return sp_start, sp_end
  except Exception:
    return default_start, default_end


def extract_intro_section_drop_times(
    intro_narration: str,
    num_sections: int,
    duration_sec: float,
    intro_audio_path: Optional[Path] = None,
    word_timings: Optional[list[dict]] = None,
    min_start_sec: float = 0.46,
) -> list[float]:
  """Synchronizes each section's portrait photo drop to when the host speaks that section."""
  if num_sections <= 0:
    return []

  sp_start, sp_end = _detect_speech_window(intro_audio_path, duration_sec)
  floor_start = min(min_start_sec, max(0.12, duration_sec * 0.12))
  latest_drop = max(floor_start + 0.25, duration_sec - 0.88)
  sp_start = max(sp_start, floor_start)
  sp_end = min(max(sp_start + 0.35, sp_end), latest_drop)

  text = re.sub(r"\s+", " ", str(intro_narration or "")).strip()
  lead_offset_ratio = 0.12
  body = text
  if ":" in text:
    prefix, rest = text.split(":", 1)
    if len(rest.strip()) >= 10:
      lead_offset_ratio = min(0.28, max(0.05, len(prefix) / max(1, len(text))))
      body = rest.strip()

  clauses = [
      c.strip(" .!?,;—-")
      for c in re.split(r",|;|\band\b|\bplus\b|\bfollowed by\b", body, flags=re.I)
      if c.strip(" .!?,;—-")
  ]

  # Tier 1: Exact word-level timing lock from step3_generate_audio.py
  if word_timings and len(clauses) >= max(2, num_sections - 1):
    matched: list[float] = []
    w_idx = 0
    for sec_i in range(num_sections):
      clause = clauses[min(sec_i, len(clauses) - 1)]
      first_word = re.sub(r"[^a-z0-9]", "", clause.split()[0].lower()) if clause.split() else ""
      found_t = None
      for j in range(w_idx, len(word_timings)):
        wt = re.sub(r"[^a-z0-9]", "", str(word_timings[j].get("word", "")).lower())
        if first_word and wt.startswith(first_word[:4]):
          found_t = float(word_timings[j].get("start", sp_start))
          w_idx = j + 1
          break
      if found_t is not None:
        matched.append(round(min(latest_drop, max(floor_start, found_t - 0.05)), 3))
    if len(matched) == num_sections:
      return matched

  # Tier 2: Clause-weighted spread across active speech window
  list_start = max(floor_start, sp_start + (sp_end - sp_start) * lead_offset_ratio)
  avail_span = max(0.35, latest_drop - list_start)
  if len(clauses) >= num_sections:
    weights = [max(4, len(c)) for c in clauses[:num_sections]]
    total_w = sum(weights)
    cum = 0.0
    times = []
    for w in weights:
      times.append(round(min(latest_drop, max(floor_start, list_start + (cum / total_w) * avail_span)), 3))
      cum += w
    return times

  step = avail_span / max(1, num_sections)
  return [round(min(latest_drop, list_start + i * step), 3) for i in range(num_sections)]


def _fit_cover(src: Image.Image, target_w: int, target_h: int, center_y_ratio: float = 0.5) -> Image.Image:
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


def _build_halftone_overlay(canvas_w: int, canvas_h: int) -> Image.Image:
  """Subtle corner/edge halftone dot texture matching editorial print stack templates."""
  ov = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
  d = ImageDraw.Draw(ov)
  step = 26
  hotspots = [
      (canvas_w * 0.78, canvas_h * 0.14, 340.0),
      (canvas_w * 0.18, canvas_h * 0.24, 270.0),
      (canvas_w * 0.22, canvas_h * 0.84, 360.0),
      (canvas_w * 0.84, canvas_h * 0.76, 300.0),
  ]
  for y in range(14, canvas_h, step):
    for x in range(14, canvas_w, step):
      best = 0.0
      for hx, hy, hr in hotspots:
        dist = math.hypot(x - hx, y - hy)
        if dist < hr:
          best = max(best, 1.0 - dist / hr)
      if best > 0.08:
        rad = 1.6 + 5.6 * (best ** 1.35)
        alpha = int(min(92, 18 + 78 * best))
        d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=(235, 240, 248, alpha))
  return ov


def _make_blurred_backdrop(
    src_img: Image.Image,
    canvas_w: int,
    canvas_h: int,
    halftone_rgba: Image.Image,
    brightness: float = 0.34,
) -> Image.Image:
  """Creates a darkened, blurred full-bleed backdrop overlaid with halftone dots."""
  cover = _fit_cover(src_img.convert("RGB"), canvas_w, canvas_h, center_y_ratio=0.45)
  blurred = cover.filter(ImageFilter.GaussianBlur(26))
  blurred = ImageEnhance.Color(blurred).enhance(0.68)
  blurred = ImageEnhance.Brightness(blurred).enhance(brightness)
  comp = Image.alpha_composite(blurred.convert("RGBA"), halftone_rgba)
  return comp.convert("RGB")


def _prepare_square_matte_card(
    src_img: Image.Image,
    card_w: int = 700,
    card_h: int = 940,
    border: int = 24,
    center_y_ratio: float = 0.5,
) -> Image.Image:
  """Builds a sharp 90-degree physical photo print with thick matte off-white border + deep shadow."""
  photo = _fit_cover(src_img.convert("RGB"), card_w, card_h, center_y_ratio=center_y_ratio)

  fw, fh = card_w + border * 2, card_h + border * 2
  pad = 44
  card = Image.new("RGBA", (fw + pad * 2, fh + pad * 2), (0, 0, 0, 0))

  # Soft deep drop shadow for stacked-print separation
  shadow = Image.new("RGBA", card.size, (0, 0, 0, 0))
  ImageDraw.Draw(shadow).rectangle(
      [pad + 6, pad + 14, pad + fw + 6, pad + fh + 14],
      fill=(0, 0, 0, 175),
  )
  shadow = shadow.filter(ImageFilter.GaussianBlur(16))
  card = Image.alpha_composite(card, shadow)

  # Crisp 90-degree matte print frame + subtle inner bevel hairline
  fdraw = ImageDraw.Draw(card)
  fdraw.rectangle([pad, pad, pad + fw, pad + fh], fill=(234, 231, 224, 255))
  fdraw.rectangle([pad, pad, pad + fw, pad + fh], outline=(255, 255, 255, 120), width=2)
  card.paste(photo, (pad + border, pad + border))
  fdraw.rectangle(
      [pad + border, pad + border, pad + border + card_w - 1, pad + border + card_h - 1],
      outline=(20, 22, 28, 70),
      width=1,
  )
  return card


def _build_light_sheen_layer(w: int, h: int) -> Image.Image:
  """Soft diagonal specular light-leak band that glides across a print right after landing."""
  sheen = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  d = ImageDraw.Draw(sheen)
  d.polygon(
      [(int(w * -0.15), int(h * 0.28)), (int(w * 0.45), int(h * -0.05)),
       (int(w * 0.72), int(h * 0.12)), (int(w * 0.08), int(h * 0.52))],
      fill=(255, 250, 240, 82),
  )
  d.polygon(
      [(int(w * 0.32), int(h * 0.65)), (int(w * 1.05), int(h * 0.22)),
       (int(w * 1.15), int(h * 0.42)), (int(w * 0.46), int(h * 0.85))],
      fill=(255, 246, 230, 52),
  )
  return sheen.filter(ImageFilter.GaussianBlur(34))


def _apply_opacity(rgba_img: Image.Image, opacity: float) -> Image.Image:
  if opacity >= 0.995:
    return rgba_img
  out = rgba_img.copy()
  alpha = out.getchannel("A").point(lambda p: int(p * opacity))
  out.putalpha(alpha)
  return out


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
    intro_narration: str = "",
    intro_audio_path: Optional[Path] = None,
    word_timings: Optional[list[dict]] = None,
    story1_detail_preview_png: Optional[Path] = None,
    stage_center_y: int = 818,
    card_w: int = 700,
    card_h: int = 940,
    reverse_stack: bool = False,
    pullback_from_brand: bool = True,
    seed: Optional[int] = None,
    fps: int = 30,
    canvas_w: int = 1080,
    canvas_h: int = 1920,
) -> tuple[Path, list[float]]:
  """
  Template-style dynamic stacked-print intro:
  1. 0:00 Pull-Back Reveal: Starts full-screen on the embossed THE AI NEWSROOM card (or Photo #1
     if pullback_from_brand=False) and pulls back into a 0-deg straight matte print, revealing
     the darkened blurred + halftone backdrop behind it.
  2. Voice-Synced Ghost-Slam Drops: Each section's 90-deg matte-bordered print drops in with
     translucent opacity ramp (18% -> 100%), alternating left/right tilt (6-11.5 deg), and a
     subtle diagonal light sheen while the blurred halftone backdrop crossfades to that photo.
  3. Final 0.65s Push: Story #1 lifts cleanly to top, straightens to 0 deg, and expands full-screen
     directly into Story #1's opener/detail frame.
  """
  valid_imgs = [Path(p) for p in ordered_story_images if p and Path(p).exists()]
  if not valid_imgs:
    raise ValueError("No valid story images provided for stacked intro.")

  story1_img_path = valid_imgs[0]
  stack_sequence = list(reversed(valid_imgs)) if reverse_stack else list(valid_imgs)
  story1_idx = len(stack_sequence) - 1 if reverse_stack else 0

  rng = random.Random(seed)
  border_px = 24
  halftone_rgba = _build_halftone_overlay(canvas_w, canvas_h)

  # Card 0 (0:00 Pull-Back Opener): embossed THE AI NEWSROOM frame (default) or Photo #1
  brand_full = Image.open(base_bg_png).convert("RGB").resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)
  opener_full = brand_full if pullback_from_brand else _fit_cover(Image.open(stack_sequence[0]).convert("RGB"), canvas_w, canvas_h)
  opener_cy_ratio = (stage_center_y / canvas_h) if pullback_from_brand else 0.5
  card0_settled = _prepare_square_matte_card(
      opener_full, card_w=card_w, card_h=card_h, border=border_px, center_y_ratio=opener_cy_ratio
  )
  bg0_blur = _make_blurred_backdrop(opener_full, canvas_w, canvas_h, halftone_rgba, brightness=0.42)

  # If pullback_from_brand=False, stack_sequence[0] IS Card 0, so only drop remaining cards
  drop_imgs = stack_sequence if pullback_from_brand else stack_sequence[1:]
  drop_story1_idx = story1_idx if pullback_from_brand else (story1_idx - 1)

  pullback_frames = max(8, min(int(0.42 * fps), int(duration_sec * fps * 0.16)))
  min_first_drop_sec = (pullback_frames + 2) / fps

  drop_times_sec = extract_intro_section_drop_times(
      intro_narration=intro_narration,
      num_sections=len(drop_imgs),
      duration_sec=duration_sec,
      intro_audio_path=intro_audio_path,
      word_timings=word_timings,
      min_start_sec=min_first_drop_sec,
  )

  # Pre-build crisp square matte prints, alternating randomized tilts, and dynamic blurred backdrops
  sheen_base = _build_light_sheen_layer(card_w, card_h)
  sign = rng.choice([-1.0, 1.0])
  cards_meta = []
  for idx, img_p in enumerate(drop_imgs):
    if idx > 0:
      sign = -sign if rng.random() < 0.84 else sign
    is_s1 = (idx == drop_story1_idx)
    mag = rng.uniform(5.8, 9.2) if is_s1 else rng.uniform(6.5, 11.8)
    rest_angle = round(sign * mag, 2)
    twist_delta = rng.choice([-1.0, 1.0]) * rng.uniform(3.2, 6.2)
    dx = rng.randint(-14, 14) if is_s1 else rng.randint(-28, 28)
    dy = rng.randint(-12, 12) if is_s1 else rng.randint(-22, 22)

    src_rgb = Image.open(img_p).convert("RGB")
    raw_card = _prepare_square_matte_card(src_rgb, card_w=card_w, card_h=card_h, border=border_px)
    settled_card = raw_card.rotate(rest_angle, resample=Image.Resampling.BICUBIC, expand=True)

    # Pre-bake subtle light-sheen variant for brief flash right as the print lands
    raw_sheen = raw_card.copy()
    _safe_alpha_paste(raw_sheen, sheen_base, 44 + border_px, 44 + border_px)
    settled_sheen = raw_sheen.rotate(rest_angle, resample=Image.Resampling.BICUBIC, expand=True)

    bg_blur = _make_blurred_backdrop(src_rgb, canvas_w, canvas_h, halftone_rgba, brightness=0.32)
    cards_meta.append({
        "raw": raw_card,
        "settled": settled_card,
        "settled_sheen": settled_sheen,
        "bg_blur": bg_blur,
        "rest_angle": rest_angle,
        "start_angle": rest_angle + twist_delta,
        "dx": dx,
        "dy": dy,
        "drop_sec": drop_times_sec[idx],
    })

  story1_full = _fit_cover(Image.open(story1_img_path).convert("RGB"), canvas_w, canvas_h)
  detail_target = (
      Image.open(story1_detail_preview_png).convert("RGB").resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)
      if story1_detail_preview_png and Path(story1_detail_preview_png).exists()
      else None
  )

  total_frames = max(1, int(round(duration_sec * fps)))
  expand_frames = min(int(0.65 * fps), max(10, total_frames // 5))
  expand_start_frame = max(pullback_frames + 4, total_frames - expand_frames)
  drop_anim_frames = max(6, int(0.26 * fps))
  sheen_frames = max(6, int(0.32 * fps))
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
      # 1. Dynamic blurred + halftone backdrop smoothly crossfading to the newest dropped photo
      active_bg = bg0_blur
      for idx, meta in enumerate(cards_meta):
        start_f = meta["drop_sec"] * fps
        if f >= start_f:
          bg_prog = min(1.0, (f - start_f) / drop_anim_frames)
          if bg_prog >= 0.999:
            active_bg = meta["bg_blur"]
          else:
            prev_bg = bg0_blur if idx == 0 else cards_meta[idx - 1]["bg_blur"]
            active_bg = Image.blend(prev_bg, meta["bg_blur"], bg_prog)

      frame = active_bg.convert("RGBA")

      # 2. Card 0: 0:00 Full-Screen Pull-Back Reveal -> rests straight at 0 deg as base print
      if f < pullback_frames:
        p_prog = f / max(1, pullback_frames - 1)
        p_ease = 1.0 - (1.0 - p_prog) ** 3  # ease_out_cubic
        cur_w = int(canvas_w + (card_w - canvas_w) * p_ease)
        cur_h = int(canvas_h + (card_h - canvas_h) * p_ease)
        cur_cx = int((canvas_w // 2) + (cx - canvas_w // 2) * p_ease)
        cur_cy = int((canvas_h // 2) + (cy - canvas_h // 2) * p_ease)
        cur_border = int(border_px * p_ease)

        photo_s = opener_full.resize((max(2, cur_w), max(2, cur_h)), Image.Resampling.BILINEAR)
        if cur_border > 0:
          fw, fh = cur_w + cur_border * 2, cur_h + cur_border * 2
          card_p = Image.new("RGBA", (fw, fh), (234, 231, 224, 255))
          card_p.paste(photo_s, (cur_border, cur_border))
          _safe_alpha_paste(frame, card_p, cur_cx - fw // 2, cur_cy - fh // 2)
        else:
          frame.paste(photo_s, (cur_cx - cur_w // 2, cur_cy - cur_h // 2))
      else:
        if not (not pullback_from_brand and drop_story1_idx < 0 and f >= expand_start_frame):
          _safe_alpha_paste(frame, card0_settled, cx - card0_settled.width // 2, cy - card0_settled.height // 2)

      # 3. Voice-Synced Ghost-Slam Drops (translucent 18% -> 100% scale-down + light sheen)
      for idx, meta in enumerate(cards_meta):
        if idx == drop_story1_idx and f >= expand_start_frame:
          continue
        start_f = meta["drop_sec"] * fps
        if f < start_f:
          continue

        elapsed = f - start_f
        prog = min(1.0, elapsed / drop_anim_frames)
        ease = 1.0 - (1.0 - prog) ** 3
        y_fall = int(-42 * (1.0 - ease))
        tx = cx + meta["dx"]
        ty = cy + meta["dy"] + y_fall

        if prog >= 0.999:
          sheen_elapsed = elapsed - drop_anim_frames
          if 0 <= sheen_elapsed < sheen_frames:
            # Brief subtle light-leak sweep right as the photo settles
            sh_alpha = math.sin(math.pi * (sheen_elapsed / sheen_frames))
            card_img = Image.blend(meta["settled"], meta["settled_sheen"], sh_alpha * 0.85)
          else:
            card_img = meta["settled"]
        else:
          cur_angle = meta["start_angle"] + (meta["rest_angle"] - meta["start_angle"]) * ease
          scale = 1.28 - 0.28 * ease
          opacity = 0.18 + 0.82 * ease  # template double-exposure translucent slam
          rot = meta["raw"].rotate(cur_angle, resample=Image.Resampling.BICUBIC, expand=True)
          sw, sh = max(2, int(rot.width * scale)), max(2, int(rot.height * scale))
          card_img = _apply_opacity(rot.resize((sw, sh), Image.Resampling.BILINEAR), opacity)

        _safe_alpha_paste(frame, card_img, tx - card_img.width // 2, ty - card_img.height // 2)

      # 4. Final 0.65s: Pull Story #1 forward, straighten tilt -> 0 deg, expand full-screen into Beat #1
      if f >= expand_start_frame:
        z_prog = min(1.0, (f - expand_start_frame + 1) / expand_frames)
        z_ease = z_prog * z_prog * (3.0 - 2.0 * z_prog)

        if 0 <= drop_story1_idx < len(cards_meta):
          m0 = cards_meta[drop_story1_idx]
          start_cx, start_cy = cx + m0["dx"], cy + m0["dy"]
          start_ang = m0["rest_angle"]
        else:
          start_cx, start_cy, start_ang = cx, cy, 0.0

        cur_w = int(card_w + (canvas_w - card_w) * z_ease)
        cur_h = int(card_h + (canvas_h - card_h) * z_ease)
        cur_cx = int(start_cx + (canvas_w // 2 - start_cx) * z_ease)
        cur_cy = int(start_cy + (canvas_h // 2 - start_cy) * z_ease)
        cur_ang = start_ang * (1.0 - z_ease)

        cur_border = max(0, int(border_px * (1.0 - z_ease)))
        photo_scaled = story1_full.resize((cur_w, cur_h), Image.Resampling.BILINEAR)
        if detail_target is not None and z_prog > 0.36:
          blend_alpha = min(1.0, (z_prog - 0.36) / 0.64)
          detail_scaled = detail_target.resize((cur_w, cur_h), Image.Resampling.BILINEAR)
          photo_scaled = Image.blend(photo_scaled, detail_scaled, blend_alpha)

        if cur_border > 0 or abs(cur_ang) > 0.15:
          fw, fh = cur_w + cur_border * 2, cur_h + cur_border * 2
          card_rgba = Image.new("RGBA", (fw, fh), (234, 231, 224, 255))
          card_rgba.paste(photo_scaled, (cur_border, cur_border))
          if abs(cur_ang) > 0.15:
            card_rgba = card_rgba.rotate(cur_ang, resample=Image.Resampling.BICUBIC, expand=True)
          _safe_alpha_paste(frame, card_rgba, cur_cx - card_rgba.width // 2, cur_cy - card_rgba.height // 2)
        else:
          frame.paste(photo_scaled, (0, 0))

      proc.stdin.write(frame.convert("RGB").tobytes())
  finally:
    proc.stdin.close()
    proc.wait()

  return out_mp4, drop_times_sec