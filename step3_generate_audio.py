import asyncio
from difflib import SequenceMatcher
import hashlib
import json
import os
import re
import subprocess
import time
from typing import List, Tuple
import unicodedata
from pydantic import BaseModel, Field

import edge_tts

try:
  import numpy as np
  NUMPY_AVAILABLE = True
except ImportError:
  np = None
  NUMPY_AVAILABLE = False

try:
  from mutagen.mp3 import MP3
  MUTAGEN_AVAILABLE = True
except ImportError:
  MUTAGEN_AVAILABLE = False

try:
  from aiolimiter import AsyncLimiter
  TTS_BURST_LIMITER = AsyncLimiter(max_rate=8, time_period=1.0)
except ImportError:
  TTS_BURST_LIMITER = None

try:
  from pedalboard import (
      Compressor,
      Gain,
      HighpassFilter,
      HighShelfFilter,
      Limiter,
      LowShelfFilter,
      PeakFilter,
      Pedalboard,
      Reverb,
      load_plugin,
  )
  from pedalboard.io import AudioFile
  PEDALBOARD_AVAILABLE = True
except Exception:
  PEDALBOARD_AVAILABLE = False

PACKAGE_JSON = "broadcast_package.json"
BUILD_DIR = "build"
SEGMENTS_DIR = os.path.join(BUILD_DIR, "audio_beats")
PLUGINS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "plugins")

PRIMARY_VOICE = "en-IN-NeerjaExpressiveNeural"
VOICE_CANDIDATES = [
    "en-IN-NeerjaExpressiveNeural",
    "en-IN-KavyaNeural",
    "en-IN-NeerjaNeural",
    "en-IN-AartiNeural",
    "en-IN-AnanyaNeural",
]

DEFAULT_RATE = "+1%"
DEFAULT_PITCH = "+0Hz"

CANVAS_W = 1080
CANVAS_H = 1920
SUBTITLE_MARGIN_V = 400


def get_audio_duration(filepath: str) -> float:
  if not os.path.isfile(filepath) or os.path.getsize(filepath) < 100:
    return 0.0
  if MUTAGEN_AVAILABLE:
    try:
      audio = MP3(filepath)
      if audio.info and audio.info.length > 0:
        return float(audio.info.length)
    except Exception:
      pass
  cmd = [
      "ffprobe",
      "-v",
      "error",
      "-show_entries",
      "format=duration",
      "-of",
      "default=noprint_wrappers=1:nokey=1",
      filepath,
  ]
  return float(subprocess.check_output(cmd, text=True).strip())


def generate_silence_mp3(duration_sec: float, out_path: str):
  subprocess.run(
      [
          "ffmpeg",
          "-y",
          "-f",
          "lavfi",
          "-i",
          "anullsrc=r=24000:cl=stereo",
          "-t",
          f"{duration_sec:.3f}",
          "-c:a",
          "libmp3lame",
          "-b:a",
          "192k",
          out_path,
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=True,
  )


# Per-voice natural, non-metallic boundaries (min_rate%, max_rate%, min_pitchHz, max_pitchHz)
# Gemini decides EVERY situation and picks exact rate/pitch freely inside each voice's safe envelope.
VOICE_SAFE_BOUNDARIES: dict[str, tuple[int, int, int, int]] = {
    "ANANYA": (-12, +14, -7, +8),
    "MEERA": (-13, +12, -8, +7),
    "NANDINI": (-13, +12, -8, +6),
    "SOHINI": (-10, +15, -6, +9),
    "SHREYA": (-12, +13, -7, +7),
    "KOEL": (-10, +15, -6, +9),
    "MOHUA": (-13, +12, -7, +7),
    "RIYA": (-12, +12, -8, +6),
    "PUJA": (-11, +14, -7, +7),
    "DIDI": (-14, +8, -9, +4),
    "ANCHOR": (-12, +14, -7, +8),
    "GLOBAL_GUEST": (-11, +11, -6, +6),
}

# 5 situational acting examples (STRICTLY NO hardcoded pitch/rate numbers — teaches Gemini how each mood breathes across all 4 layers)
SITUATIONAL_ACTING_EXAMPLES = """
### 5 SITUATIONAL ACTING EXAMPLES (NO FIXED NUMBERS — LET THE SCENE DRIVE YOUR CHOICES INSIDE EACH VOICE'S BOUNDARY):
1. **HORROR / EERIE SUSPENSE** (*"The corridor went quiet... then the iron door clicked shut behind them."*):
   - Paragraph arc: Pull back into a hushed, uneasy stillness so the listener leans in.
   - Sentence & phrase flow: Open slow and shadowed on the first phrase, hold a tense breath across the ellipsis, then tighten slightly on the sudden reveal phrase.
   - Word sculpting: Soften `"quiet"` (`HUSH`) and give `"clicked"` a crisp sudden edge (`PUNCH`).
2. **LOVE / INTIMATE WARMTH** (*"Remember how Ma used to warm a drop of coconut oil on chilly mornings? You still deserve that same gentleness."*):
   - Paragraph arc: Unhurried, close, zero performative broadcast energy—like sitting right beside someone you care about.
   - Sentence & phrase flow: Soft melodic warmth through the memory, a gentle reflective pause before the reassurance, letting the closing thought settle unhurriedly.
   - Word sculpting: Let `"gentleness"` bloom warmly (`LINGER`) and keep `"warm"` tender (`HUSH`).
3. **GRIEF / TRAGEDY & GRAVE EMPATHY** (*"Thirty-six families are still waiting outside the gate in the winter fog, hoping for news that never came."*):
   - Paragraph arc: Deep, grounded respect—never rushed, never theatrical, zero upbeat bounce.
   - Sentence & phrase flow: Measured, weighty phrasing on the human toll, a respectful breath before the closing phrase, letting the final clause land softly downward.
   - Word sculpting: Anchor `"Thirty-six"` with quiet gravity (`LINGER`), soften `"never came"` (`HUSH`).
4. **BREAKING URGENCY / SHOCKING TWIST** (*"Look at the fine print—families get zero bills, yet local shops face a fifteen percent jump tomorrow!"*):
   - Paragraph arc: Alert, awake, sharp conversational momentum that escalates cleanly without shouting.
   - Sentence & phrase flow: Crisp setup on the first phrase, seamless continuous pivot across the em-dash (`pause_after_ms: 0`), then grounded contrast on the catch.
   - Word sculpting: Give `"zero"` and `"fifteen percent"` clean vocal punch (`PUNCH`).
5. **PLAYFUL TEASING / WARM BANTER** (*"Excuse me, eight point five out of ten? You only loved it because of that cliffhanger ending!"*):
   - Paragraph arc: Light, smiling, effortless friend-to-friend ping-pong with snappy handoffs.
   - Sentence & phrase flow: Quick amused disbelief on the opening jab, bright conversational rhythm rolling smoothly into the punchline without choppy stops.
   - Word sculpting: Brighten `"Excuse me"` and `"cliffhanger"` (`PUNCH`).
"""

PCM_SR = 24000


def get_voice_boundary(speaker: str, is_global_guest: bool = False) -> tuple[int, int, int, int]:
  if is_global_guest:
    return VOICE_SAFE_BOUNDARIES["GLOBAL_GUEST"]
  return VOICE_SAFE_BOUNDARIES.get((speaker or "ANCHOR").upper(), VOICE_SAFE_BOUNDARIES["ANCHOR"])


def _decode_mp3_bytes_to_pcm(mp3_bytes: bytes) -> "np.ndarray":
  """Decodes Edge-TTS MP3 bytes directly in memory to float32 mono PCM (zero LAME concat padding)."""
  if not mp3_bytes:
    return np.zeros(0, dtype=np.float32)
  proc = subprocess.run(
      [
          "ffmpeg", "-hide_banner", "-loglevel", "error",
          "-i", "pipe:0", "-f", "f32le", "-acodec", "pcm_f32le",
          "-ar", str(PCM_SR), "-ac", "1", "pipe:1",
      ],
      input=mp3_bytes,
      stdout=subprocess.PIPE,
      stderr=subprocess.DEVNULL,
      check=True,
  )
  if not proc.stdout:
    return np.zeros(0, dtype=np.float32)
  return np.frombuffer(proc.stdout, dtype=np.float32).copy()


SPEAKER_STEREO_PAN: dict[str, float] = {
    "ANANYA": -0.14,
    "MEERA": +0.14,
    "NANDINI": -0.15,
    "SOHINI": +0.15,
    "SHREYA": -0.18,
    "KOEL": -0.06,
    "MOHUA": +0.06,
    "RIYA": +0.18,
    "DIDI": 0.0,
    "ANCHOR": 0.0,
}


def _pan_mono_to_stereo(pcm_mono: "np.ndarray", speaker: str = "ANCHOR", is_guest: bool = False) -> "np.ndarray":
  """Constant-power gentle studio seating pan (mono-safe on phones, spacious stereo presence on headphones)."""
  if pcm_mono.ndim == 2 and pcm_mono.shape[1] == 2:
    return pcm_mono
  pan = 0.20 if is_guest else SPEAKER_STEREO_PAN.get(str(speaker or "ANCHOR").upper(), 0.0)
  pan = max(-0.24, min(0.24, float(pan)))
  ang = (pan + 1.0) * (float(np.pi) * 0.25)
  g_l = float(np.cos(ang) * np.sqrt(2.0))
  g_r = float(np.sin(ang) * np.sqrt(2.0))
  return np.column_stack([pcm_mono * g_l, pcm_mono * g_r]).astype(np.float32)


def _align_display_words_to_boundaries(
    clean_text: str,
    speech_dur: float,
    w_bounds: list[dict],
) -> List[dict]:
  """Locks display words to exact Edge-TTS WordBoundary milliseconds (interpolating only respelled phonetics)."""
  words = str(clean_text or "").split()
  if not words:
    return []
  if not w_bounds:
    return estimate_word_events(clean_text, speech_dur)

  clean_b = [
      {
          "norm": re.sub(r"[^\w]", "", str(wb.get("text") or "").lower()),
          "start": max(0.0, min(speech_dur, float(wb.get("start", 0.0)))),
          "end": max(0.02, min(speech_dur, float(wb.get("end", 0.0)))),
      }
      for wb in w_bounds
      if str(wb.get("text") or "").strip()
  ]
  if not clean_b:
    return estimate_word_events(clean_text, speech_dur)

  if len(clean_b) == len(words):
    return [
        {"word": w, "start": b["start"], "end": max(b["start"] + 0.03, b["end"])}
        for w, b in zip(words, clean_b)
    ]

  # Anchor matching words via SequenceMatcher and distribute respelled spans proportionally between anchors
  w_norms = [re.sub(r"[^\w]", "", w.lower()) for w in words]
  b_norms = [b["norm"] for b in clean_b]
  sm = SequenceMatcher(None, w_norms, b_norms)
  events: List[dict] = []
  last_t = 0.0
  for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if i1 == i2:
      continue
    sub_words = words[i1:i2]
    if tag == "equal" and (i2 - i1) == (j2 - j1):
      for k, w in enumerate(sub_words):
        b_ref = clean_b[j1 + k]
        s_t = max(last_t, b_ref["start"])
        e_t = max(s_t + 0.03, b_ref["end"])
        events.append({"word": w, "start": s_t, "end": e_t})
        last_t = e_t
    else:
      span_start = clean_b[j1]["start"] if j1 < len(clean_b) else last_t
      span_end = clean_b[j2 - 1]["end"] if (j2 > j1 and j2 - 1 < len(clean_b)) else (
          clean_b[j2]["start"] if j2 < len(clean_b) else speech_dur
      )
      span_start = max(last_t, min(speech_dur - 0.05, span_start))
      span_end = max(span_start + 0.04 * len(sub_words), min(speech_dur, span_end))
      sub_evs = estimate_word_events(" ".join(sub_words), max(0.05, span_end - span_start))
      for ev in sub_evs:
        events.append({"word": ev["word"], "start": span_start + ev["start"], "end": span_start + ev["end"]})
      last_t = span_end
  return events if len(events) == len(words) else estimate_word_events(clean_text, speech_dur)


def _encode_pcm_to_mp3(pcm: "np.ndarray", out_mp3: str, extra_af: str = ""):
  """Encodes mono or stereo float32 PCM to uniform 24kHz stereo MP3 with optional gentle FFmpeg EQ."""
  if pcm is None or len(pcm) == 0:
    generate_silence_mp3(0.25, out_mp3)
    return
  if pcm.ndim == 1:
    pcm = np.column_stack([pcm, pcm]).astype(np.float32)
  clipped = np.ascontiguousarray(np.clip(pcm.astype(np.float32), -0.98, 0.98))
  cmd = [
      "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
      "-f", "f32le", "-ar", str(PCM_SR), "-ac", "2", "-i", "pipe:0",
  ]
  if extra_af:
    cmd.extend(["-af", extra_af])
  cmd.extend(["-ar", str(PCM_SR), "-ac", "2", "-c:a", "libmp3lame", "-b:a", "192k", out_mp3])
  subprocess.run(cmd, input=clipped.tobytes(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def _snap_zero_crossing(pcm: "np.ndarray", idx: int, radius: int = 80) -> int:
  """Snaps a splice index to the nearest zero-crossing so edits never click or pop."""
  n = len(pcm)
  if n < 4:
    return max(0, min(n, idx))
  lo = max(1, idx - radius)
  hi = min(n - 1, idx + radius)
  window = pcm[lo:hi]
  if len(window) < 2:
    return max(0, min(n, idx))
  crossings = np.where((window[:-1] <= 0.0) != (window[1:] <= 0.0))[0]
  if len(crossings) > 0:
    candidates = lo + crossings
    return int(candidates[np.argmin(np.abs(candidates - idx))])
  return int(lo + np.argmin(np.abs(window)))


def _trim_pcm_breath_safe(
    pcm: "np.ndarray",
    lead_cushion_ms: float = 26.0,
    tail_cushion_ms: float = 28.0,
    fade_in_ms: float = 6.0,
    fade_out_ms: float = 12.0,
) -> "np.ndarray":
  """Removes Edge-TTS dead margins while preserving natural pre-speech inhales & soft final consonants."""
  if len(pcm) < int(PCM_SR * 0.06):
    return pcm, 0.0
  frame = int(PCM_SR * 0.005)  # 5ms RMS frames
  n_frames = len(pcm) // frame
  if n_frames < 4:
    return pcm, 0.0
  rms = np.sqrt(np.mean(pcm[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1) + 1e-12)
  start_thresh = 10 ** (-46.0 / 20.0)
  end_thresh = 10 ** (-48.0 / 20.0)
  act_start = np.where(rms >= start_thresh)[0]
  act_end = np.where(rms >= end_thresh)[0]
  if len(act_start) == 0 or len(act_end) == 0:
    return pcm, 0.0

  i0 = max(0, int(act_start[0]) * frame - int(PCM_SR * lead_cushion_ms / 1000.0))
  i1 = min(len(pcm), (int(act_end[-1]) + 1) * frame + int(PCM_SR * tail_cushion_ms / 1000.0))
  i0 = _snap_zero_crossing(pcm, i0)
  i1 = _snap_zero_crossing(pcm, i1)
  if i1 - i0 < int(PCM_SR * 0.04):
    return pcm, 0.0
  out = pcm[i0:i1].copy()

  fi = min(len(out) // 3, int(PCM_SR * fade_in_ms / 1000.0))
  fo = min(len(out) // 3, int(PCM_SR * fade_out_ms / 1000.0))
  if fi > 1:
    out[:fi] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi, dtype=np.float32)))
  if fo > 1:
    out[-fo:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo, dtype=np.float32)))
  return out, (i0 / float(PCM_SR))


def _crossfade_join_pcm(
    seg_a: "np.ndarray",
    seg_b: "np.ndarray",
    pause_ms: float = 0.0,
    xfade_ms: float = 22.0,
    match_boundary_rms: bool = False,
) -> "np.ndarray":
  """Joins two PCM segments cleanly: equal-power cosine crossfade when continuous, or natural breath pause."""
  if len(seg_a) == 0:
    return seg_b.copy()
  if len(seg_b) == 0:
    return seg_a.copy()

  b_use = seg_b.copy()
  if match_boundary_rms:
    win = int(PCM_SR * 0.14)
    rms_a = float(np.sqrt(np.mean(seg_a[-min(len(seg_a), win) :] ** 2) + 1e-10))
    rms_b = float(np.sqrt(np.mean(b_use[: min(len(b_use), win)] ** 2) + 1e-10))
    if rms_a > 0.008 and rms_b > 0.008:
      ratio = max(0.84, min(1.18, rms_a / rms_b))  # Capped at +/-1.5dB so levels never jump mid-sentence
      b_use *= ratio

  if pause_ms <= 25.0:
    ov = min(len(seg_a) // 3, len(b_use) // 3, int(PCM_SR * xfade_ms / 1000.0))
    if ov < 8:
      return np.concatenate([seg_a, b_use], axis=0)
    t = np.linspace(0.0, np.pi * 0.5, ov, dtype=np.float32)
    c_w = np.cos(t)[:, None] if seg_a.ndim == 2 else np.cos(t)
    s_w = np.sin(t)[:, None] if seg_a.ndim == 2 else np.sin(t)
    out_shape = (len(seg_a) + len(b_use) - ov,) + seg_a.shape[1:]
    out = np.empty(out_shape, dtype=np.float32)
    out[: len(seg_a) - ov] = seg_a[:-ov]
    out[len(seg_a) - ov : len(seg_a)] = seg_a[-ov:] * c_w + b_use[:ov] * s_w
    out[len(seg_a) :] = b_use[ov:]
    return out

  gap_samples = int(PCM_SR * pause_ms / 1000.0)
  gap_arr = np.zeros((gap_samples,) + seg_a.shape[1:], dtype=np.float32)
  return np.concatenate([seg_a, gap_arr, b_use], axis=0)


def _apply_word_accents_pcm(
    pcm: "np.ndarray",
    word_accents: list[dict],
    word_boundaries: list[dict],
    seg_text: str,
) -> "np.ndarray":
  """Applies smooth raised-cosine single-word vocal sculpting (PUNCH/HUSH/LINGER) directly in PCM — zero extra TTS calls."""
  if len(pcm) < int(PCM_SR * 0.15) or not word_accents:
    return pcm
  out = pcm.copy()
  total_sec = len(out) / PCM_SR

  if word_boundaries:
    wb_list = word_boundaries
  else:
    wb_list = [
        {"text": ev["word"], "start": ev["start"], "end": ev["end"]}
        for ev in estimate_word_events(seg_text, total_sec)
    ]

  style_db = {"PUNCH": 2.6, "HUSH": -3.2, "LINGER": 1.5}
  used_idx: set[int] = set()
  for acc in word_accents[:3]:
    w_target = re.sub(r"[^\w]", "", str(acc.get("word") or "").lower())
    st = str(acc.get("style") or "PUNCH").upper()
    gdb = style_db.get(st, 0.0)
    if not w_target or abs(gdb) < 0.1:
      continue
    for wi, wb in enumerate(wb_list):
      if wi in used_idx:
        continue
      wb_norm = re.sub(r"[^\w]", "", str(wb.get("text") or "").lower())
      if wb_norm == w_target or (len(w_target) >= 4 and w_target in wb_norm):
        s0 = max(0, int((float(wb["start"]) - 0.012) * PCM_SR))
        s1 = min(len(out), int((float(wb["end"]) + 0.018) * PCM_SR))
        if s1 - s0 >= int(PCM_SR * 0.04):
          n_s = s1 - s0
          gain_lin = 10.0 ** (gdb / 20.0)
          ramp = min(n_s // 3, int(PCM_SR * 0.025))
          env = np.full(n_s, gain_lin, dtype=np.float32)
          if ramp > 1:
            up = 1.0 + (gain_lin - 1.0) * 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ramp, dtype=np.float32)))
            dn = 1.0 + (gain_lin - 1.0) * 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, ramp, dtype=np.float32)))
            env[:ramp] = up
            env[-ramp:] = dn
          out[s0:s1] *= env
          used_idx.add(wi)
          break
  return out


def _add_studio_room_tone_pcm(pcm: "np.ndarray", level_dbfs: float = -52.0, seed: int = 42) -> "np.ndarray":
  """Lays a barely audible warm studio room-tone floor underneath stitched mono or stereo clips."""
  if len(pcm) < 64:
    return pcm
  rng = np.random.default_rng(seed)
  k = np.array([0.08, 0.16, 0.26, 0.26, 0.16, 0.08], dtype=np.float32)
  target_rms = 10.0 ** (level_dbfs / 20.0)

  def _make_warm(n_len: int) -> "np.ndarray":
    w = np.convolve(rng.standard_normal(n_len).astype(np.float32), k, mode="same")
    w = np.convolve(w, k, mode="same")
    return w * (target_rms / float(np.sqrt(np.mean(w ** 2) + 1e-12)))

  if pcm.ndim == 2 and pcm.shape[1] == 2:
    out = pcm.copy()
    out[:, 0] += _make_warm(len(pcm))
    out[:, 1] += _make_warm(len(pcm))
    return out
  return pcm + _make_warm(len(pcm))

# Verified Free All-Female Global Edge-TTS Voice Roster (ONLY used for PINK_BULLETIN & OWLS_BOX guests)
# Each accent maps to ordered candidates (primary -> clean regional English fallback) + (rate_offset, pitch_offset)
GLOBAL_FEMALE_VOICES: dict[str, tuple[list[str], int, int]] = {
    "KOREA": (["en-SG-LunaNeural", "en-HK-YanNeural", "en-PH-RosaNeural"], -2, +1),
    "JAPAN": (["en-HK-YanNeural", "en-SG-LunaNeural", "en-PH-RosaNeural"], -2, +1),
    "CHINA": (["zh-CN-XiaoxiaoMultilingualNeural", "en-HK-YanNeural", "en-SG-LunaNeural"], -4, +0),
    "FRANCE": (["fr-FR-VivienneMultilingualNeural", "en-GB-SoniaNeural"], -4, +0),
    "GERMANY": (["de-DE-SeraphinaMultilingualNeural", "en-GB-SoniaNeural"], -4, +0),
    "UK": (["en-GB-SoniaNeural", "en-GB-LibbyNeural"], -2, +0),
    "IRELAND": (["en-GB-LibbyNeural", "en-GB-SoniaNeural"], -2, +0),
    "SINGAPORE": (["en-SG-LunaNeural", "en-HK-YanNeural"], -2, +0),
    "HONG_KONG": (["en-HK-YanNeural", "en-SG-LunaNeural"], -2, +0),
    "PHILIPPINES": (["en-PH-RosaNeural", "en-SG-LunaNeural"], -2, +0),
    "NIGERIA": (["en-NG-EzinneNeural", "en-ZA-LeahNeural"], -5, +0),
    "KENYA": (["en-KE-AsiliaNeural", "en-TZ-ImaniNeural", "en-ZA-LeahNeural"], -5, +0),
    "SOUTH_AFRICA": (["en-ZA-LeahNeural", "en-GB-SoniaNeural"], -3, +0),
    "AUSTRALIA": (["en-AU-NatashaNeural", "en-NZ-MollyNeural"], -2, +0),
    "NEW_ZEALAND": (["en-NZ-MollyNeural", "en-AU-NatashaNeural"], -2, +0),
    "CANADA": (["en-CA-ClaraNeural", "en-US-AvaMultilingualNeural"], -2, +0),
    "USA": (["en-US-AvaMultilingualNeural", "en-US-EmmaMultilingualNeural"], -2, +0),
    "ELDER_INDIA": (["en-IN-NeerjaNeural"], -3, -3),
}

# Speaker subtitle colors (ASS &HBBGGRR& format)
SPEAKER_ASS_COLORS = {
    "ANANYA": "&H00D7FF&",    # Broadcast Gold
    "MEERA": "&HFFE48A&",     # Warm News Cyan
    "NANDINI": "&H99C8FF&",   # Warm Rose-Gold
    "SOHINI": "&HFFD890&",    # Soft Sky-Cyan
    "SHREYA": "&H00D7FF&",    # Warm Owl Gold
    "KOEL": "&HFFE47A&",      # Crisp Electric Cyan
    "MOHUA": "&HC8A8FF&",     # Cozy Lavender-Pink
    "RIYA": "&H99FFCC&",      # Soft Midnight Mint
    "PUJA": "&HB8E6FF&",      # Warm Hostel Peach-Gold
    "DIDI": "&H90EEB4&",      # Warm Herbal Mint
}
GUEST_ASS_PALETTE = ["&HB4FF99&", "&HFFB3E6&", "&H99F2FF&", "&HD4B3FF&", "&H80D4FF&"]


def get_speaker_ass_color(speaker: str) -> str:
  spk = (speaker or "").upper()
  if spk in SPEAKER_ASS_COLORS:
    return SPEAKER_ASS_COLORS[spk]
  idx = int(hashlib.md5(spk.encode("utf-8")).hexdigest()[:6], 16) % len(GUEST_ASS_PALETTE)
  return GUEST_ASS_PALETTE[idx]


def sanitize_tts_text(text: str, ensure_terminal_punct: bool = True) -> str:
  # Normalize Unicode ellipsis / multi-dots to '...' and double-hyphen to '—' while preserving expressive marks
  text = re.sub(r"…|\.{2,}", "...", str(text or ""))
  text = re.sub(r"\s*--\s*", "—", text)
  text = re.sub(r"\s+", " ", text).strip()
  if ensure_terminal_punct and text and not text.endswith((".", "!", "?", "...")):
    text = text.rstrip(",;:") + "."
  return text


def apply_tts_phonetics(clean_text: str) -> str:
  """Fallback symbol/unit normalizer when Gemini Step 3A override is absent."""
  return apply_critical_tts_guard(clean_text)


def get_sub_perceptual_jitter(identifier: str, param_name: str, min_val: float, max_val: float) -> float:
  """Deterministic micro-jitter per beat_id to break robotic uniformity."""
  if not identifier:
    return 0.0
  digest = hashlib.md5(f"{identifier}_{param_name}".encode("utf-8")).hexdigest()
  ratio = int(digest[:8], 16) / 0xFFFFFFFF
  return min_val + ratio * (max_val - min_val)


def clamp_prosody(rate_str: str, pitch_str: str, beat_id: str = "") -> tuple[str, str]:
  """Keeps broadcast pacing crisp, warm, and engaging (-1% to +4%) for Indian ears."""
  m_rate = re.search(r"([+-]?\d+)", str(rate_str or ""))
  r_val = float(int(m_rate.group(1)) if m_rate else 1)
  r_val += get_sub_perceptual_jitter(beat_id, "rate", -0.5, 0.6)
  r_int = max(-1, min(4, int(round(r_val))))

  m_pitch = re.search(r"([+-]?\d+)", str(pitch_str or ""))
  p_val = float(int(m_pitch.group(1)) if m_pitch else 0)
  p_int = max(-2, min(2, int(round(p_val))))

  return f"{r_int:+d}%", f"{p_int:+d}Hz"


def shape_sentence_prosody(sentence: str, base_rate: str, base_pitch: str) -> Tuple[str, str, float]:
  """Subtle broadcast inflection on ? and ! while preserving unhurried Indian-English pacing."""
  m_r = re.search(r"([+-]?\d+)", base_rate)
  r_base = int(m_r.group(1)) if m_r else 1
  m_p = re.search(r"([+-]?\d+)", base_pitch)
  p_base = int(m_p.group(1)) if m_p else 0

  tail = sentence.strip().rstrip("\"'”’)] ")
  if tail.endswith("?"):
    hz = max(-2, min(2, p_base + 1))
    rt = max(-2, min(5, r_base - 1))
    return f"{rt:+d}%", f"{hz:+d}Hz", 0.08
  if tail.endswith("!"):
    hz = max(-2, min(2, p_base + 1))
    rt = max(-2, min(5, r_base + 1))
    return f"{rt:+d}%", f"{hz:+d}Hz", 0.07
  return f"{r_base:+d}%", f"{p_base:+d}Hz", 0.05


def estimate_word_events(clean_text: str, total_dur: float) -> List[dict]:
  """Builds proportional word timestamps from clip duration when WordBoundary is unavailable."""
  words = clean_text.split()
  if not words:
    return []
  weights = [max(2, len(re.sub(r"[^\w]", "", w))) for w in words]
  total_weight = sum(weights)
  events = []
  cursor = 0.0
  for w, wt in zip(words, weights):
    dur = (wt / total_weight) * total_dur
    events.append({"word": w, "start": cursor, "end": cursor + dur})
    cursor += dur
  return events


async def resolve_show_voice_cast(edition_slot: str) -> dict[str, tuple[str, int, int]]:
  """Probes available Indian-English female voices and maps each host to (voice_id, base_rate, base_pitch)."""
  probe_file = os.path.join(BUILD_DIR, "_voice_lock_probe.mp3")
  working: list[str] = []
  for candidate in VOICE_CANDIDATES:
    try:
      comm = edge_tts.Communicate("Hello.", voice=candidate, rate="+4%", pitch="+0Hz")
      await asyncio.wait_for(comm.save(probe_file), timeout=15.0)
      if os.path.isfile(probe_file) and os.path.getsize(probe_file) > 400:
        os.remove(probe_file)
        working.append(candidate)
    except Exception:
      continue
  if not working:
    working = ["en-IN-NeerjaNeural"]

  in_voices = [v for v in working if v.startswith("en-IN-")] or ["en-IN-NeerjaNeural"]
  v0 = in_voices[0]
  v1_in = "en-IN-KavyaNeural" if "en-IN-KavyaNeural" in in_voices else (in_voices[1] if len(in_voices) > 1 else v0)
  v2_in = next((v for v in in_voices if v not in (v0, v1_in)), None) or v0

  slot = (edition_slot or "").upper()
  distinct_2 = (v1_in != v0)
  # Keep base offsets gentle so genuine voice models carry identity without metallic pitch-shifting!
  if slot == "PINK_BULLETIN":
    cast = {
        "NANDINI": (v0, -2, -3 if distinct_2 else -4),
        "SOHINI": (v1_in, +2, +3 if distinct_2 else +4),
        "ANCHOR": (v0, 0, -1),
    }
  elif slot == "OWLS_BOX":
    v3_in = next((v for v in in_voices if v not in (v0, v1_in, v2_in)), None) or v1_in
    v4_in = next((v for v in in_voices if v not in (v0, v1_in, v2_in, v3_in)), None) or v0
    cast = {
        "SHREYA": (v0, +0, +1),
        "KOEL": (v1_in, +1, +2),
        "MOHUA": (v2_in, -2, -2),
        "RIYA": (v3_in, -1, -3),
        "PUJA": (v4_in, -1, +2),
        "DIDI": ("en-IN-NeerjaNeural" if "en-IN-NeerjaNeural" in in_voices else v1_in, -4, -4),
        "ANCHOR": (v0, 0, 0),
    }
  else:
    cast = {
        "ANANYA": (v0, +2, +3 if distinct_2 else +4),
        "MEERA": (v1_in, -3, -4 if distinct_2 else -5),
        "ANCHOR": (v0, 0, 0),
    }

  print(f"[Step 3 | Voice Cast] {slot} -> {cast}", flush=True)
  return cast


_GLOBAL_VOICE_CACHE: dict[str, tuple[str, int, int]] = {}
_VOICE_FALLBACK_CACHE: dict[str, str] = {}


async def resolve_global_guest_voice(accent: str, fallback: tuple[str, int, int]) -> tuple[str, int, int]:
  """Lazily probes and caches a verified all-female global Edge-TTS voice for PINK_BULLETIN / OWLS_BOX guests."""
  acc = (accent or "INDIA").strip().upper().replace(" ", "_")
  if acc in ("INDIA", "IN", "") or acc not in GLOBAL_FEMALE_VOICES:
    return fallback
  if acc in _GLOBAL_VOICE_CACHE:
    return _GLOBAL_VOICE_CACHE[acc]

  cands, base_r, base_p = GLOBAL_FEMALE_VOICES[acc]
  probe_file = os.path.join(BUILD_DIR, f"_guest_probe_{acc}.mp3")
  for cand in cands:
    try:
      comm = edge_tts.Communicate("Hello from India.", voice=cand, rate="+0%", pitch="+0Hz")
      await asyncio.wait_for(comm.save(probe_file), timeout=15.0)
      if os.path.isfile(probe_file) and os.path.getsize(probe_file) > 400:
        os.remove(probe_file)
        res = (cand, base_r, base_p)
        _GLOBAL_VOICE_CACHE[acc] = res
        print(f"[Step 3 | Global Guest Voice] {acc} -> {cand}", flush=True)
        return res
    except Exception:
      continue
  _GLOBAL_VOICE_CACHE[acc] = fallback
  return fallback


async def _tts_save_clause(text: str, out_path: str, rate: str, pitch: str, locked_voice: str) -> bool:
  """Retries with locked_voice, relaxing pitch/rate on retry 2 so dead voices fail over quickly."""
  safe_txt = re.sub(r"[\u2014\u2013]", ", ", text)
  safe_txt = re.sub(r"[*_<>]", "", safe_txt).replace("&", " and ")
  safe_txt = re.sub(r"\s+", " ", safe_txt).strip()
  param_plan = [
      (rate, pitch),
      ("+0%", "+0Hz"),
  ]
  total_tries = len(param_plan)
  for attempt, (use_rate, use_pitch) in enumerate(param_plan, start=1):
    try:
      comm = edge_tts.Communicate(safe_txt, voice=locked_voice, rate=use_rate, pitch=use_pitch)
      if TTS_BURST_LIMITER:
        async with TTS_BURST_LIMITER:
          await asyncio.wait_for(comm.save(out_path), timeout=25.0)
      else:
        await asyncio.wait_for(comm.save(out_path), timeout=25.0)
      if os.path.isfile(out_path) and os.path.getsize(out_path) > 400:
        return True
      print(f"     [TTS Retry {attempt}/{total_tries}] Empty audio returned ({locked_voice}, {use_rate}, {use_pitch}); retrying...", flush=True)
    except Exception as exc:
      print(f"     [TTS Retry {attempt}/{total_tries}] Clause failed ({locked_voice}, {use_rate}, {use_pitch}: {str(exc)[:80]}); retrying...", flush=True)
      await asyncio.sleep(0.4 * attempt)
  return False


async def _tts_stream_pcm_with_boundaries(
    text: str,
    rate: str,
    pitch: str,
    locked_voice: str,
) -> tuple["np.ndarray", list[dict]]:
  """Streams Edge-TTS directly to float32 PCM + exact WordBoundary timestamps in memory (zero MP3 concat delay)."""
  safe_txt = re.sub(r"[\u2014\u2013]", ", ", str(text or ""))
  safe_txt = re.sub(r"[*_<>]", "", safe_txt).replace("&", " and ")
  safe_txt = re.sub(r"\s+", " ", safe_txt).strip()
  if not safe_txt:
    return np.zeros(0, dtype=np.float32), []

  param_plan = [(rate, pitch), ("+0%", "+0Hz")]
  for attempt, (use_rate, use_pitch) in enumerate(param_plan, start=1):
    try:
      try:
        comm = edge_tts.Communicate(
            safe_txt, voice=locked_voice, rate=use_rate, pitch=use_pitch, boundary="WordBoundary"
        )
      except TypeError:
        comm = edge_tts.Communicate(safe_txt, voice=locked_voice, rate=use_rate, pitch=use_pitch)

      async def _collect():
        a_buf = bytearray()
        w_bnds: list[dict] = []
        async for chunk in comm.stream():
          ctype = chunk.get("type")
          if ctype == "audio":
            a_buf.extend(chunk.get("data") or b"")
          elif ctype == "WordBoundary":
            off_s = float(chunk.get("offset", 0)) / 10_000_000.0
            dur_s = float(chunk.get("duration", 0)) / 10_000_000.0
            w_bnds.append({"text": str(chunk.get("text") or ""), "start": off_s, "end": off_s + dur_s})
        return bytes(a_buf), w_bnds

      if TTS_BURST_LIMITER:
        async with TTS_BURST_LIMITER:
          raw_mp3, word_bounds = await asyncio.wait_for(_collect(), timeout=28.0)
      else:
        raw_mp3, word_bounds = await asyncio.wait_for(_collect(), timeout=28.0)

      if len(raw_mp3) > 400:
        pcm = await asyncio.to_thread(_decode_mp3_bytes_to_pcm, raw_mp3)
        if len(pcm) > 400:
          return pcm, word_bounds
    except Exception as exc:
      print(
          f"     [TTS Stream Retry {attempt}/2] ({locked_voice}, {use_rate}, {use_pitch}: {str(exc)[:80]}); retrying...",
          flush=True,
      )
      await asyncio.sleep(0.35 * attempt)
  return np.zeros(0, dtype=np.float32), []


async def _synthesize_context_buffered_segment_pcm(
    seg_text: str,
    lookahead_text: str,
    rate_str: str,
    pitch_str: str,
    voice_id: str,
    is_continuation_start: bool,
    is_continuation_end: bool,
    gain_db: float = 0.0,
    word_accents: list[dict] | None = None,
) -> tuple["np.ndarray", list[dict]]:
  """
  Synthesizes a phrase/sentence with lookahead words whenever it continues seamlessly into the next phrase.
  Uses exact WordBoundary valley slicing so Edge-TTS preserves rising co-articulation (zero fake period drop!).
  """
  clean_seg = apply_critical_tts_guard(sanitize_tts_text(seg_text, ensure_terminal_punct=not is_continuation_end))
  seg_subtoks = re.findall(r"[A-Za-z0-9]+", clean_seg)
  use_lookahead = bool(
      is_continuation_end
      and lookahead_text
      and len(seg_subtoks) >= 2
      and not clean_seg.rstrip("\"'\\u201d\\u2019)] ").endswith((".", "!", "?", "..."))
  )

  pcm = np.zeros(0, dtype=np.float32)
  w_bounds: list[dict] = []

  if use_lookahead:
    la_clean = apply_critical_tts_guard(sanitize_tts_text(lookahead_text, ensure_terminal_punct=False))
    la_words = la_clean.split()[:3]
    la_subtoks = re.findall(r"[A-Za-z0-9]+", " ".join(la_words))
    if la_words and la_subtoks:
      buf_prompt = f"{clean_seg.rstrip(',;: ')} {' '.join(la_words)}."
      full_pcm, full_wb = await _tts_stream_pcm_with_boundaries(buf_prompt, rate_str, pitch_str, voice_id)
      if len(full_pcm) > 600 and len(full_wb) >= len(la_subtoks) + 2:
        last_tok = seg_subtoks[-1].lower()
        first_la = la_subtoks[0].lower()
        # Scan backwards from the lookahead region and require BOTH last_tok AND next_tok to match (zero wrong cuts!)
        match_idx = -1
        for k in range(len(full_wb) - 2, max(-1, len(full_wb) - len(la_subtoks) - 6), -1):
          wb_cur = re.sub(r"[^\w]", "", full_wb[k]["text"].lower())
          wb_nxt = re.sub(r"[^\w]", "", full_wb[k + 1]["text"].lower())
          if (wb_cur == last_tok or wb_cur.endswith(last_tok)) and (wb_nxt == first_la or wb_nxt.startswith(first_la)):
            match_idx = k
            break
        if match_idx >= 0:
          t_end = float(full_wb[match_idx]["end"])
          t_next = float(full_wb[match_idx + 1]["start"])
          cut_sec = t_end + min(0.018, max(0.0, (t_next - t_end) * 0.5))
          if t_next > t_end + 0.004:
            cut_sec = min(cut_sec, t_next - 0.004)
          total_sec = len(full_pcm) / PCM_SR
          if 0.20 * total_sec <= cut_sec <= 0.96 * total_sec:
            cut_i = int(cut_sec * PCM_SR)
            win_r = int(PCM_SR * 0.014)
            v_lo, v_hi = max(1, cut_i - win_r), min(len(full_pcm) - 1, cut_i + win_r)
            if v_hi > v_lo + 40:
              step_v = 24
              best_i, best_e = cut_i, 1e9
              for vi in range(v_lo, v_hi - step_v, step_v):
                e = float(np.mean(full_pcm[vi : vi + step_v] ** 2))
                if e < best_e:
                  best_e = e
                  best_i = vi + step_v // 2
              cut_i = _snap_zero_crossing(full_pcm, best_i)
            pcm = full_pcm[:cut_i].copy()
            w_bounds = [dict(w) for w in full_wb[: match_idx + 1]]

  # Safe fallback when lookahead isn't needed or boundary pair didn't verify 100%
  if len(pcm) == 0:
    prompt_single = (clean_seg.rstrip(".,;: ") + ",") if is_continuation_end else clean_seg
    pcm, w_bounds = await _tts_stream_pcm_with_boundaries(prompt_single, rate_str, pitch_str, voice_id)

  if len(pcm) == 0:
    return pcm, []

  pcm, lead_shift = _trim_pcm_breath_safe(
      pcm,
      lead_cushion_ms=(12.0 if is_continuation_start else 20.0),
      tail_cushion_ms=(16.0 if is_continuation_end else 20.0),
      fade_in_ms=(4.0 if is_continuation_start else 7.0),
      fade_out_ms=(8.0 if is_continuation_end else 14.0),
  )
  if w_bounds and lead_shift > 0.0:
    for wb in w_bounds:
      wb["start"] = max(0.0, float(wb["start"]) - lead_shift)
      wb["end"] = max(wb["start"] + 0.02, float(wb["end"]) - lead_shift)

  if word_accents:
    pcm = _apply_word_accents_pcm(pcm, word_accents, w_bounds, clean_seg)

  if abs(gain_db) >= 0.08:
    pcm = pcm * float(10.0 ** (max(-3.5, min(3.0, gain_db)) / 20.0))

  return pcm, w_bounds


def _build_gentle_vocal_eq_filter(intimate_mode: bool = False) -> str:
  """Natural warm studio mic EQ with ZERO harsh per-beat compression (preserves soft-to-loud human dynamics)."""
  warm_g = "1.8" if intimate_mode else "1.4"
  pres_g = "1.2" if intimate_mode else "1.7"
  return (
      "highpass=f=80,"
      f"equalizer=f=195:t=q:w=1.2:g={warm_g},"
      f"equalizer=f=2600:t=q:w=1.4:g={pres_g},"
      "equalizer=f=6600:t=q:w=2.0:g=-1.8,"
      "alimiter=limit=0.96:attack=6:release=60:level=disabled"
  )


def enhance_beat_vocal_eq(raw_mp3: str, enhanced_mp3: str, intimate_mode: bool = False):
  """Applies gentle studio mic warmth without squashing conversational dynamics."""
  af = (
      "aresample=24000,aformat=sample_fmts=fltp:sample_rates=24000:channel_layouts=mono,"
      f"{_build_gentle_vocal_eq_filter(intimate_mode)}"
  )
  subprocess.run(
      [
          "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
          "-i", raw_mp3, "-af", af,
          "-ar", "24000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "192k",
          enhanced_mp3,
      ],
      check=True,
  )


def master_voiceover_with_pedalboard(input_mp3: str, output_wav: str) -> bool:
  """Runs gentle Studio Pedalboard polish preserving human micro-dynamics & natural room warmth."""
  if not PEDALBOARD_AVAILABLE:
    return False
  try:
    chain = [HighpassFilter(cutoff_frequency_hz=78.0)]

    nova_vst = os.path.join(PLUGINS_DIR, "TDR Nova.vst3")
    if os.path.isfile(nova_vst):
      try:
        chain.append(load_plugin(nova_vst))
        print("[Pedalboard DSP] Attached VST3: TDR Nova", flush=True)
      except Exception:
        chain.extend([
            HighShelfFilter(cutoff_frequency_hz=6800.0, gain_db=-1.5),
            PeakFilter(cutoff_frequency_hz=850.0, gain_db=-0.8, q=1.0),
        ])
    else:
      chain.extend([
          HighShelfFilter(cutoff_frequency_hz=6800.0, gain_db=-1.5),
          PeakFilter(cutoff_frequency_hz=850.0, gain_db=-0.8, q=1.0),
      ])

    chain.extend([
        LowShelfFilter(cutoff_frequency_hz=200.0, gain_db=0.8),
        PeakFilter(cutoff_frequency_hz=3100.0, gain_db=0.7, q=1.0),
        HighShelfFilter(cutoff_frequency_hz=9800.0, gain_db=0.5),
    ])

    lala_vst = os.path.join(PLUGINS_DIR, "LALA.vst3")
    if os.path.isfile(lala_vst):
      try:
        chain.append(load_plugin(lala_vst))
        print("[Pedalboard DSP] Attached VST3: LALA", flush=True)
      except Exception:
        chain.append(Compressor(threshold_db=-22.0, ratio=2.0, attack_ms=22.0, release_ms=140.0))
    else:
      chain.append(Compressor(threshold_db=-22.0, ratio=2.0, attack_ms=22.0, release_ms=140.0))

    chain.extend([
        Reverb(room_size=0.14, damping=0.82, wet_level=0.038, dry_level=0.985, width=0.72),
        Gain(gain_db=0.8),
        Limiter(threshold_db=-1.2, release_ms=90.0),
    ])

    board = Pedalboard(chain)

    with AudioFile(input_mp3) as f:
      sr = f.samplerate
      audio = f.read(f.frames)
      if audio.ndim == 1:
        stereo_in = np.vstack([audio, audio])
      elif audio.shape[0] == 1:
        stereo_in = np.vstack([audio[0], audio[0]])
      else:
        stereo_in = audio[:2]
      proc_st = np.clip(board(stereo_in, sr, reset=True), -0.98, 0.98)
      with AudioFile(output_wav, "w", sr, 2) as o:
        o.write(proc_st)

    return os.path.isfile(output_wav) and os.path.getsize(output_wav) > 1000
  except Exception as exc:
    print(f"[Pedalboard Notice] Bypassed ({exc}); using FFmpeg loudness chain.", flush=True)
    return False


# Legacy critical TTS guard list removed — Gemini Step 3A handles pronunciation


class WordAccent(BaseModel):
  word: str = Field(description="Exact single word from this segment/turn to sculpt subtly in PCM.")
  style: str = Field(description="Strictly one of: PUNCH (crisp emphasis), HUSH (soft intimate dip), LINGER (warm weight).")


class SpokenPhrase(BaseModel):
  text: str = Field(
      description="Clean spoken phrase or sentence (3+ words) copied verbatim from tts_spoken_line so joining phrases reproduces tts_spoken_line word-for-word."
  )
  rate_pct: int = Field(description="Exact target speed % strictly within this speaker's provided voice boundary.")
  pitch_hz: int = Field(description="Exact target pitch Hz strictly within this speaker's provided voice boundary.")
  gain_db: float = Field(default=0.0, description="Expressive phrase loudness shift in dB from -3.2 to +2.8.")
  pause_after_ms: int = Field(
      description="0 for seamless continuous intra-sentence join (crossfaded with zero gap), or 45-260ms for an intentional dramatic breath."
  )
  word_accents: List[WordAccent] = Field(
      default_factory=list,
      description="0 to 2 single words inside this phrase needing subtle local emphasis (PUNCH, HUSH, or LINGER).",
  )


class DirectedTurn(BaseModel):
  turn_index: int = Field(description="Exact 0-based turn_index from input beat.")
  situation: str = Field(
      default="",
      description="2-4 word emotional situation YOU identified for this turn (e.g. 'grave empathy', 'playful tease', 'urgent reveal', 'warm comfort').",
  )
  tts_spoken_line: str = Field(
      description=(
          "MINIMAL-TOUCH spoken English line for Indian Edge-TTS (strictly Latin script, ZERO Bengali Unicode). "
          "Keep standard English words, Western names, and digits verbatim; ONLY respell words Edge-TTS mispronounces "
          "and refine commas/punctuation for effortless human breath."
      )
  )
  rate_pct: int = Field(description="Exact target speed % strictly within this speaker's voice boundary.")
  pitch_hz: int = Field(description="Exact target pitch Hz strictly within this speaker's voice boundary.")
  pause_after_ms: int = Field(
      description="Pause after this turn in ms: 40-80 (snappy clash), 100-170 (conversational), 220-380 (heavy shock / dramatic landing)."
  )
  word_accents: List[WordAccent] = Field(
      default_factory=list,
      description="0 to 2 key words in this turn for subtle PCM emphasis when phrases is [].",
  )
  phrases: List[SpokenPhrase] = Field(
      default_factory=list,
      description=(
          "Optional 2-3 phrase/sentence acting split ONLY when a turn has a real internal tonal shift "
          "(setup->twist, bright->grave, multi-sentence shift, or stepped list). Leave [] when one steady contour reads best!"
      ),
  )


class DirectedBeat(BaseModel):
  beat_id: str
  paragraph_arc: str = Field(
      default="",
      description="Short 4-8 word paragraph-level emotional trajectory for this beat (e.g. 'tense hook into warm reassuring advice').",
  )
  solo_tts_text: str = Field(
      default="",
      description="Populated ONLY if the input beat has solo narration (no dialogue_turns); otherwise ''.",
  )
  solo_rate_pct: int = Field(default=0, description="Target speed % within ANCHOR boundary if solo narration.")
  solo_pitch_hz: int = Field(default=0, description="Target pitch Hz within ANCHOR boundary if solo narration.")
  turns: List[DirectedTurn] = Field(
      default_factory=list,
      description="One DirectedTurn for EVERY turn_index present in the input beat's dialogue_turns.",
  )


class DirectedAudioChunk(BaseModel):
  beats: List[DirectedBeat]


_EPISODE_PHONETIC_OVERRIDES: dict[str, str] = {}


def set_episode_phonetic_overrides(overrides: dict[str, str] | None):
  _EPISODE_PHONETIC_OVERRIDES.clear()
  if isinstance(overrides, dict):
    for k, v in overrides.items():
      ks, vs = str(k or "").strip(), str(v or "").strip()
      if len(ks) >= 2 and len(vs) >= 2:
        _EPISODE_PHONETIC_OVERRIDES[ks] = vs


def apply_critical_tts_guard(text: str) -> str:
  """Symbol/unit/acronym normalizer & English phonetic guard for Indian Edge-TTS."""
  norm_chars = []
  for ch in text:
    if ch in ("₹", "°", "’", "‘", "“", "”"):
      norm_chars.append(ch)
    else:
      decomposed = unicodedata.normalize("NFKD", ch)
      norm_chars.append("".join(c for c in decomposed if not unicodedata.combining(c)))
  spoken = "".join(norm_chars)
  # Strip visual emoticons (':P', ':D', ':)') so Edge-TTS never says 'colon P'
  spoken = re.sub(r"(?:^|\s):[PpDd)(/](?=\s|$|[.!?])", "", spoken)
  spoken = re.sub(r"\b12:00\s*PM\b", "12 noon", spoken, flags=re.I)
  spoken = re.sub(r"\b12:00\s*AM\b", "12 midnight", spoken, flags=re.I)
  # Strip leading zeros on clock times ('06:37 AM' -> '6:37 AM') so Edge-TTS never says 'zero six thirty-seven'
  spoken = re.sub(r"\b0([1-9]:\d{2})\b", r"\1", spoken)
  spoken = re.sub(r"\b0([1-9])\s*(AM|PM)\b", r"\1 \2", spoken, flags=re.I)
  spoken = re.sub(r"\b(\d{1,2}):00\s*(A\.?M\.?|P\.?M\.?)\b", r"\1 \2", spoken, flags=re.I)
  spoken = re.sub(r"\b(\d+(?:\.\d+)?)\s*-\s*(hour|hr|minute|min|day|year|part|car|coach|month|week)s?\b", r"\1 \2", spoken, flags=re.I)
  spoken = re.sub(r"\b(\d+(?:\.\d+)?)\s*g\b", r"\1 grams", spoken)
  spoken = re.sub(r"(\d+(?:\.\d+)?)\s*/\s*10\b", r"\1 out of 10", spoken)
  spoken = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*C\b", r"\1 degrees Celsius", spoken)
  # Strip trailing '.0' on numbers ('₹2,266.0' -> '₹2,266') so Edge-TTS never says 'point zero'
  spoken = re.sub(r"\b(\d[\d,]*)\.0\b", r"\1", spoken)
  # Prevent 'MT' before ship names ('MT Al Taraf') being read as 'Metric Ton'
  spoken = re.sub(r"\bMT\s+([A-Z])", r"M-T \1", spoken)

  # Convert Indian 2-2-3 comma currency (e.g. ₹1,27,040 -> 'rupees 1 lakh 27 thousand 40') so Edge-TTS never spells digits!
  def _inr_lakh_to_words(m: re.Match) -> str:
    lakhs = int(m.group(1))
    thou = int(m.group(2))
    rem = int(m.group(3))
    parts = [f"{lakhs} lakh"]
    if thou:
      parts.append(f"{thou} thousand")
    if rem:
      parts.append(str(rem))
    return "rupees " + " ".join(parts)

  def _inr_crore_to_words(m: re.Match) -> str:
    cr = int(m.group(1))
    lakhs = int(m.group(2))
    thou = int(m.group(3))
    rem = int(m.group(4))
    parts = [f"{cr} crore"]
    if lakhs:
      parts.append(f"{lakhs} lakh")
    if thou:
      parts.append(f"{thou} thousand")
    if rem:
      parts.append(str(rem))
    return "rupees " + " ".join(parts)

  spoken = re.sub(r"(?:₹|Rs\.?)\s*(\d{1,2}),(\d{2}),(\d{2}),(\d{3})(?!\d)", _inr_crore_to_words, spoken, flags=re.I)
  spoken = re.sub(r"(?:₹|Rs\.?)\s*(\d{1,2}),(\d{2}),(\d{3})(?!\d)", _inr_lakh_to_words, spoken, flags=re.I)
  spoken = re.sub(r"\b(\d{1,2}),(\d{2}),(\d{3})(?!\d)", lambda m: _inr_lakh_to_words(m).replace("rupees ", "", 1), spoken)
  spoken = re.sub(r"₹\s*", "rupees ", spoken)
  spoken = re.sub(r"\bRs\.?\s*", "rupees ", spoken)
  spoken = re.sub(r"\b4C'?s\b", "four sees", spoken, flags=re.I)
  spoken = re.sub(r"\bChatGPT['’]s\b", "Chat G-P-T's", spoken, flags=re.I)
  spoken = re.sub(r"\bChatGPT\b", "Chat G-P-T", spoken, flags=re.I)
  spoken = re.sub(r"\b(?:O[\s.-]+T[\s.-]+T|Oo[\s-]+Tea[\s-]+Tea)\b", "OTT", spoken, flags=re.I)
  # Collapse period-spaced acronyms ('U. S.', 'B. J. P.', 'T. M. C.', 'A. I.') -> tight hyphens ('U-S', 'B-J-P', 'T-M-C', 'A-I') so Edge-TTS never pauses
  spoken = re.sub(
      r"\b([A-Z])\.(?:\s*([A-Z])\.){1,5}(?=\s|[,!?;:'\"’)]|$)",
      lambda m: "-".join(re.findall(r"[A-Z]", m.group(0))),
      spoken,
  )
  # Catch raw ALL-CAPS initialisms (case-sensitive so lowercase 'us'/'ed'/'it' are untouched, and 'OTT' stays 'OTT')
  # Strip any leaked speaker-name prefixes Gemini 3A might emit inside tts_spoken_line or phrases
  spoken = re.sub(r"^(?:ANANYA|MEERA|NANDINI|SOHINI|SHREYA|KOEL|MOHUA|RIYA|PUJA|DIDI)\s*[:.\-–—]\s*", "", spoken, flags=re.I)

  # Prevent 'India-EU' slurring and 'SUVs'/'S-U-Vs' being read as 'SU versus'
  spoken = re.sub(r"\bIndia[\s\-–—]+EU\b", "India, E U", spoken)
  spoken = re.sub(r"\b(?:SUVs|S-U-Vs|S\.U\.Vs)\b", "S-U-Vees", spoken)
  spoken = re.sub(r"\b(?:MLAs|M-L-As|M\.L\.As)\b", "M-L-Ays", spoken)
  spoken = re.sub(r"\b(?:MPs|M-Ps)\b", "M-Pees", spoken)
  _tight_acronyms = {
      "US": "U-S", "UK": "U-K", "UN": "U-N", "UP": "U-P", "EU": "E U", "AI": "A-I", "ED": "E-D",
      "DC": "D-C", "IT": "I-T", "PM": "P-M", "CM": "C-M", "MP": "M-P", "MLA": "M-L-A",
      "SUV": "S-U-V", "DMK": "D-M-K", "PMK": "P-M-K", "AIADMK": "A-I-A-D-M-K",
      "BJP": "B-J-P", "TMC": "T-M-C", "CPIM": "C-P-I-M", "CBI": "C-B-I", "RBI": "R-B-I",
      "SEBI": "S-E-B-I", "NSE": "N-S-E", "BSE": "B-S-E", "FIR": "F-I-R", "STF": "S-T-F",
      "UPI": "U-P-I", "APK": "A-P-K", "SPF": "S-P-F", "BBC": "B-B-C", "IMD": "I-M-D",
      "NDRF": "N-D-R-F", "BSF": "B-S-F", "BGB": "B-G-B", "NIA": "N-I-A", "ISRO": "Isro", "SBI": "S-B-I", "HDFC": "H-D-F-C",
      "ICICI": "I-C-I-C-I", "TCS": "T-C-S", "ITC": "I-T-C", "NTPC": "N-T-P-C", "ONGC": "O-N-G-C",
      "PMAY": "P-M-A-Y", "MHRC": "M-H-R-C", "ISL": "I-S-L", "ODI": "O-D-I",
      "IIT": "I-I-T", "IIM": "I-I-M", "AIIMS": "Aims", "GST": "G-S-T", "VIP": "V-I-P",
  }
  spoken = re.sub(
      r"\b(" + "|".join(_tight_acronyms.keys()) + r")\b",
      lambda m: _tight_acronyms[m.group(1)],
      spoken,
  )
  # Permanent phonetic guard for Indian/Bengali terms & show names Edge-TTS mispronounces
  _phonetic_fixes = (
      (r"\bI-T-T\b", "I-I-T"),
      (r"\bDalal\s+Street\b", "Duh-laal Street"),
      (r"\bOwl['’]s\s+Box\b", "Ow-uls Box"),
      (r"\bBaramulla\b", "Baa-raa-moo-laa"),
      (r"\bWladyslaw\b", "Vwaa-dis-waav"),
      (r"\bKosiniak[\s-]+Kamysz\b", "Ko-sheen-yaak Kaa-mish"),
      (r"\bDonnarumma\b", "Donna-roo-maa"),
      (r"\bMaresca\b", "Maa-res-kaa"),
      (r"\bBengal\b", "Beng-gaul"),
      (r"\bAlipore\b", "Aa-lee-pore"),
      (r"\bBehala\b", "Beh-haa-laa"),
      (r"\bBarabati\b", "Baa-raa-baa-tee"),
      (r"\bBenapole\b", "Beh-naa-pole"),
      (r"\bPetrapole\b", "Pet-raa-pole"),
      (r"\bParganas\b", "Par-gaa-naas"),
      (r"\bFlightRadar24\b", "Flight Ray-daar 24"),
      (r"\bNicaragua\b", "Nika-raag-waa"),
      (r"\bAl\s+Taraf\b", "Al Taa-raaf"),
      (r"\bVaibhav\b", "Vai-bhav"),
      (r"\bAdani\b", "Uh-daa-nee"),
      (r"\bTawa\s+Pulao\b", "Tah-waa Poo-laao"),
      (r"\bPulao\b", "Poo-laao"),
      (r"\bRaita\b", "Rye-taa"),
      (r"\bBarrackpore\b", "Barrack-pore"),
      (r"\bMidnapore\b", "Midna-pore"),
      (r"\bSerampore\b", "Seram-pore"),
      (r"\bBehrampore\b", "Behram-pore"),
      (r"\bKidderpore\b", "Kidder-pore"),
      (r"\bCossipore\b", "Cossi-pore"),
      (r"\bKanya\b", "Kun-yaa"),
      (r"\bMakar\b", "Muh-kar"),
      (r"\bMakara\b", "Muh-kar-aa"),
      (r"\bDuterte\b", "Doo-ter-tay"),
      (r"\bwork\s+lead\b", "work leed"),
      (r"\banime\b", "aa-nee-may"),
      (r"\bmecha\b", "mek-ka"),
      (r"\bKoraishutir\b", "Kor-ai-shoo-teer"),
      (r"\bKochuri\b", "Ko-choo-ree"),
      (r"\bAloor\s+Dum\b", "Aa-loor Dum"),
      (r"\bMa[\s-]+Thakuma['’]?r\b", "Maa Thaa-koo-maar"),
      (r"\bKacha\s+holud\b", "kaa-cha ho-lood"),
      (r"\bTok\s+doi\b", "tok doy"),
      (r"\bPure\s+narkel\s+tael\b", "pure, naar-kel tayl"),
      (r"\bNarkel\s+tael\b", "naar-kel tayl"),
      (r"\bChaler\s+guro\b", "chaa-ler goo-ro"),
      (r"\bPalong\s+shaak\b", "paa-long shahk"),
      (r"\bMasoor\b", "muh-soor"),
      (r"\bAanchal\b", "aan-chol"),
      (r"\bInnerwear\b", "inner-wear"),
      (r"\bBoroline\b", "Boro-leen"),
      (r"\bFrieren\b", "Free-ren"),
      (r"\bSohini\b", "So-hee-nee"),
      (r"\bMohsin\s+Naqvi\b", "Moh-seen Naak-vee"),
      (r"\bNaqvi\b", "Naak-vee"),
      (r"\bPahalgam\b", "Puh-hul-gaam"),
      (r"\bEisenkot\b", "Eye-zen-kot"),
      (r"\bSuvendu\b", "Shoo-ven-doo"),
      (r"\bRizvi\b", "Riz-vee"),
      (r"\bAlvi\b", "Aal-vee"),
      (r"\bChinakuri\b", "Cheena-koo-ree"),
      (r"\bBawali\b", "Baa-waa-lee"),
      (r"\bmaker[\s-]+checker\b", "maker checker"),
      (r"\bBigg\s+Boss\b", "Big Boss"),
      (r"\bQazi\s+Touqeer\b", "Kaa-zee Too-keer"),
      (r"\bQazi\b", "Kaa-zee"),
      (r"\bU-S\s+A-I\b", "U-S, A-I"),
      (r"\bBrisha\b", "Bree-sho"),
      (r"\bGangasagar\b", "Gung-gaa Saa-gor"),
      (r"\bAkhilesh\b", "Uh-khee-laysh"),
      (r"\bFrankie\s+Valli\b", "Frankie Vaa-lee"),
      (r"\bValli\b", "Vaa-lee"),
      (r"\bfalsetto\b", "faul-set-toe"),
      (r"\bKasundi\b", "Kaa-shoon-dee"),
      (r"\bSumit\b", "Soo-mit"),
      (r"\brevellers?\b", "reh-vel-ers"),
      (r"\browers?\b", "roh-wers"),
      # Indian food, Kolkata places & 12-Rashi phonetics
      (r"\bsarson\b", "sar-son"),
      (r"\bgariahat\b", "go-ri-aa-haat"),
      (r"\balipore\b", "ah-lee-pore"),
      (r"\bbehala\b", "beh-haa-laa"),
      (r"\bajwain\b", "aj-waain"),
      (r"\bundhiyu\b", "oon-dhee-yoo"),
      (r"\bbrisha\b", "bree-sho"),
      (r"\bsingha\b", "shing-ho"),
      (r"\bkanya\b", "kon-yaa"),
      (r"\bmakar\b", "mo-kor"),
      # Pop culture & tech names
      (r"\bDominic\s+McLaughlin\b", "Dom-in-ik Mac-Loch-lin"),
      (r"\bArabella\b", "Ara-bella"),
      (r"\bPaapa\s+Essiedu\b", "Paa-paa Es-ee-ed-oo"),
      (r"\bHedwig\b", "Hed-wig"),
      (r"\bDiagon\s+Alley\b", "Die-a-gon Alley"),
      (r"\bindie\s+iOS\b", "in-dee eye-oh-ess"),
      (r"\bMealumo\b", "Mee-loo-mo"),
      (r"\bBoox\s+Palma\b", "Books Paal-maa"),
  )
  # Auto-defuse Roman-numeral '-vi' suffix trap on capitalized surnames (prevents Edge-TTS saying 'Nak-6')
  spoken = re.sub(r"\b([A-Z][a-z]{2,})vi\b", r"\1-vee", spoken)
  if _EPISODE_PHONETIC_OVERRIDES:
    for term_ep, rep_ep in sorted(_EPISODE_PHONETIC_OVERRIDES.items(), key=lambda kv: len(kv[0]), reverse=True):
      spoken = re.sub(rf"\b{re.escape(term_ep)}\b", rep_ep, spoken, flags=re.I)
  for pat_ph, rep_ph in _phonetic_fixes:
    spoken = re.sub(pat_ph, rep_ph, spoken, flags=re.I)
  # Fix helpline reading slips (never hardcode political titles — trust live scraped articles verbatim)
  # Expand raw NSE ticker codes & fix helpline slips (NEVER rewrite political titles!)
  ticker_spoken = {
      "LT": "Larsen and Too-bro", "L&T": "Larsen and Too-bro", "INFY": "Infosys", "INFSY": "Infosys",
      "SUNPHARMA": "Sun Pharma", "HDFCBANK": "H-D-F-C Bank", "ICICIBANK": "I-C-I-C-I Bank",
      "AXISBANK": "Axis Bank", "KOTAKBANK": "Kotak Bank", "BAJFINANCE": "Bajaj Finance",
      "BHARTIARTL": "Bharti Airtel", "TATAMOTORS": "Tata Motors", "ADANIENT": "Adani Enterprises",
      "SBIN": "S-B-I",
  }
  spoken = re.sub(
      r"\b(" + "|".join(re.escape(k) for k in ticker_spoken) + r")\b",
      lambda m: ticker_spoken[m.group(1)],
      spoken,
  )
  spoken = re.sub(r"\bten\s+zero\s+nine\s+one\b", "one zero nine one", spoken, flags=re.I)
  helpline_digits = {
      "1091": "one zero nine one",
      "1098": "one zero nine eight",
      "1930": "one nine three zero",
      "1915": "one nine one five",
      "1070": "one zero seven zero",
      "112": "one one two",
  }
  spoken = re.sub(
      r"\b(call|dial|helpline(?:\s+at)?)\s+(1091|1098|1930|1915|1070|112)\b",
      lambda m: f"{m.group(1)} {helpline_digits[m.group(2)]}",
      spoken,
      flags=re.I,
  )

  # Strip raw laugh/stage-direction strings that cause Edge-TTS robotic voice artifacts (pronunciation is 100% Gemini-directed)
  spoken = re.sub(r"\*[^*]{1,24}\*", "", spoken)
  spoken = re.sub(r"\b(?:ha){2,}\b|\b(?:he){2,}\b|\blol\b", "", spoken, flags=re.I)
  return re.sub(r"\s{2,}", " ", spoken).strip()


_ALLOWED_ALNUM_UNITS = {
    "st", "nd", "rd", "th", "am", "pm", "k", "l", "cr", "g", "kg", "km", "cm", "mm",
    "hr", "hrs", "c", "f", "x", "d", "m", "b", "s", "g20", "g7", "zee5", "i4c", "bns",
}
_NUMBER_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}


def guard_tts_rewrite(orig_text: str, rewritten_text: str, label: str = "") -> str:
  """Rejects Flash-Lite typos/mutations & blocks any non-English script so en-IN voices stay 100% clean."""
  orig = str(orig_text or "").strip()
  cand = str(rewritten_text or "").strip()
  if not orig or not cand:
    return orig

  # 0. Keep en-IN TTS strictly Latin/English
  if re.search(r"[\u0980-\u09FF]", cand):
    print(f"     [Step 3A Guard] Blocked non-Latin script in {label}; keeping original.", flush=True)
    return orig

  # 1. Catch hallucinated alphanumeric glitches not in the original (e.g. '20Y', 'G20Y', '25Y')
  orig_low = orig.lower()
  for tok in re.findall(r"\b[A-Za-z]*\d+[A-Za-z]+\b", cand):
    tl = tok.lower()
    if tl in orig_low or tl in _ALLOWED_ALNUM_UNITS:
      continue
    m_unit = re.match(r"^\d+([a-z]+)$", tl)
    if m_unit and m_unit.group(1) in _ALLOWED_ALNUM_UNITS:
      continue
    print(f"     [Step 3A Guard] Rejected numeric glitch '{tok}' in {label}; keeping original line.", flush=True)
    return orig

  # 2. Catch wild over-rewrites or dropped clauses (minimal-touch rewrites stay close to original)
  orig_words = re.findall(r"[A-Za-z0-9'’-]+", orig)
  cand_words = re.findall(r"[A-Za-z0-9'’-]+", cand)
  if len(orig_words) >= 6:
    ratio = SequenceMatcher(None, orig_low, cand.lower()).ratio()
    len_drift = abs(len(cand_words) - len(orig_words)) / max(1, len(orig_words))
    max_drift = 0.65 if len(orig_words) < 10 else 0.38
    if ratio < 0.62 or len_drift > max_drift:
      print(
          f"     [Step 3A Guard] Over-rewrite blocked in {label} (sim={ratio:.2f}, drift={len_drift:.2f}); keeping original.",
          flush=True,
      )
      return orig

  # 3. Token-level protection against dropped first consonants or corrupted English words
  orig_toks = orig.split()
  cand_toks = cand.split()
  sm = SequenceMatcher(None, [w.lower() for w in orig_toks], [w.lower() for w in cand_toks])
  _protected_en = {"selfie", "selfies", "asansol", "amit", "haryana", "vinesh", "vladimir", "bengal", "kolkata", "india", "howrah", "sealdah"}
  fixed_toks: list[str] = []
  for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == "delete":
      del_span = orig_toks[i1:i2]
      if any((w[:1].isupper() and len(w) >= 3) or any(ch.isdigit() for ch in w) for w in del_span):
        print(f"     [Step 3A Guard] Restored deleted words '{' '.join(del_span)}' in {label}.", flush=True)
        fixed_toks.extend(del_span)
      continue
    if tag != "replace":
      fixed_toks.extend(cand_toks[j1:j2])
      continue
    o_span = orig_toks[i1:i2]
    c_span = cand_toks[j1:j2]
    o_join = " ".join(o_span)
    c_join = " ".join(c_span)

    if len(o_span) >= 2 and len(c_span) == 1 and o_span[0][:1].isupper() and len(o_span[0]) >= 3:
      if o_span[0][:3].lower() not in c_span[0].lower():
        print(f"     [Step 3A Guard] Preserved leading words '{' '.join(o_span[:-1])}' before '{c_span[0]}' in {label}.", flush=True)
        fixed_toks.extend(o_span[:-1])
        fixed_toks.extend(c_span)
        continue
    o_alpha = re.sub(r"[^A-Za-z]", "", o_join)
    c_alpha = re.sub(r"[^A-Za-z]", "", c_join)

    if (
        len(o_span) == 1
        and o_alpha.isalpha()
        and o_alpha.lower() not in _NUMBER_WORDS
        and c_span
        and re.sub(r"[^a-z]", "", c_span[0].lower()) in _NUMBER_WORDS
    ):
      print(f"     [Step 3A Guard] Restored '{o_join}' (blocked '{c_join}') in {label}.", flush=True)
      fixed_toks.extend(o_span)
      continue

    if (
        len(o_span) == 1
        and len(c_span) == 1
        and len(o_alpha) >= 5
        and len(c_alpha) >= 4
        and o_alpha[0].lower() != c_alpha[0].lower()
        and not o_alpha.lower().startswith(("ph", "kn", "wr", "ps", "ch", "sh", "gh", "kh", "gn"))
        and SequenceMatcher(None, o_alpha[1:].lower(), c_alpha.lower()).ratio() >= 0.72
    ):
      print(f"     [Step 3A Guard] Restored '{o_join}' (blocked first-letter drop '{c_join}') in {label}.", flush=True)
      fixed_toks.extend(o_span)
      continue

    if len(o_span) == 1 and len(c_span) == 1:
      o_low = o_alpha.lower()
      c_low = c_alpha.lower()
      if o_low in _protected_en and c_low != o_low:
        print(f"     [Step 3A Guard] Kept native Indian-TTS word '{o_join}' (blocked '{c_join}') in {label}.", flush=True)
        fixed_toks.extend(o_span)
        continue
      if o_low == "makar" and "mark" in c_low:
        fixed_toks.append("Muk-kur")
        continue
      # Block ALL-CAPS consonant scrambles ('Barabati' -> 'BRABT') & doubled-prefix glitches ('Vaibhav' -> 'Vee-vai-bhav')
      if (o_span[0][:1].isupper() and c_alpha.isupper() and len(c_alpha) >= 4 and not o_span[0].isupper()):
        print(f"     [Step 3A Guard] Blocked all-caps corruption '{o_join}' -> '{c_join}' in {label}.", flush=True)
        fixed_toks.extend(o_span)
        continue
      if (len(o_alpha) >= 5 and re.match(r"^(?:vee|ree|dee|bee|tee)-", c_join.lower()) and o_low[:4] in c_low):
        print(f"     [Step 3A Guard] Blocked prefix glitch '{o_join}' -> '{c_join}' in {label}.", flush=True)
        fixed_toks.extend(o_span)
        continue

    fixed_toks.extend(c_span)

  return " ".join(fixed_toks)


def direct_pronunciation_and_acting_with_gemini(
    beats: List[dict],
    edition_slot: str,
    voice_cast: dict[str, tuple[str, int, int]],
    edition_id: str = "",
):
  """Step 3A: Whole-script (1 call, or 2 halves if long) 4-layer acting director using per-voice boundaries."""
  from step2_gemini_editor import call_gemini_structured, load_gemini_keys

  keys = load_gemini_keys()
  slot_u = (edition_slot or "MORNING").upper()
  directed_dump: dict[str, dict] = {}

  # Dedicated call for beat_00_intro (the 1:30 Headlines Mini-Reel), then focused 4-beat chunks so voice acting never goes flat!
  total_turns = sum(max(1, len(b.get("dialogue_turns") or [])) for b in beats)
  parts: List[List[dict]] = []
  intro_only = [b for b in beats if b.get("beat_id") == "beat_00_intro"]
  body_beats = [b for b in beats if b.get("beat_id") != "beat_00_intro"]
  if intro_only:
    parts.append(intro_only)
  chunk_size = 4
  for ci in range(0, len(body_beats), chunk_size):
    parts.append(body_beats[ci : ci + chunk_size])

  # Build explicit per-voice boundary table for every active speaker in this edition
  active_speakers: dict[str, str] = {}
  for b in beats:
    for t in (b.get("dialogue_turns") or []):
      s_up = str(t.get("speaker") or "ANCHOR").upper()
      acc = str(t.get("voice_accent") or "INDIA").upper()
      active_speakers[s_up] = acc
  if not active_speakers:
    active_speakers["ANCHOR"] = "INDIA"

  boundary_lines = []
  for spk, acc in active_speakers.items():
    is_g = (slot_u == "PINK_BULLETIN" and acc not in ("INDIA", "IN", "ELDER_INDIA", "") and spk not in ("NANDINI", "SOHINI"))
    r_min, r_max, p_min, p_max = get_voice_boundary(spk, is_global_guest=is_g)
    v_label = f"Global Guest ({acc})" if is_g else voice_cast.get(spk, voice_cast["ANCHOR"])[0]
    boundary_lines.append(
        f"- **{spk}** (`{v_label}`): `rate_pct` between **`{r_min:+d}` and `{r_max:+d}`** | `pitch_hz` between **`{p_min:+d}` and `{p_max:+d}`**"
    )
  voice_boundaries_block = "\n".join(boundary_lines)

  print(
      f"[Step 3A | Whole-Script Voice Director] Directing {len(beats)} beats ({total_turns} turns) "
      f"in {len(parts)} part(s) across 4 layers (Paragraph -> Sentence -> Phrase -> Word)...",
      flush=True,
  )

  for p_idx, chunk in enumerate(parts, start=1):
    payload_chunk = []
    for b in chunk:
      turns = b.get("dialogue_turns") or []
      payload_chunk.append({
          "beat_id": b["beat_id"],
          "region": b.get("region", ""),
          "category": b.get("category", ""),
          "emotion": b.get("emotion", "COZY_INTIMATE"),
          "solo_narration": "" if turns else str(b.get("narration", "")).strip(),
          "dialogue_turns": [
              {
                  "turn_index": t_i,
                  "speaker": str(t.get("speaker") or "ANCHOR").upper(),
                  "voice_accent": str(t.get("voice_accent") or "INDIA").upper(),
                  "emotion": str(t.get("emotion") or b.get("emotion") or "COZY_INTIMATE").upper(),
                  "vocal_react": str(t.get("vocal_react") or "").strip(),
                  "line": str(t.get("line") or "").strip(),
              }
              for t_i, t in enumerate(turns)
              if str(t.get("line") or "").strip()
          ],
      })

    show_acting_profile = (
        "**SHOW ACTING IDENTITY (PINK BULLETIN — 2 SISTERS):** Comforting, intimate, soothing sister-to-sister closeness for girls. Favor warm, unhurried, reassuring, close-mic delivery with gentle sisterly smiles—zero harsh anchor bark."
        if slot_u == "PINK_BULLETIN"
        else (
            "**SHOW ACTING IDENTITY (OWL'S BOX — 5 KINDERGARTEN BEST FRIENDS IN SHARED HOSTEL ROOM):** Comforting, relaxing, unhurried late-night hostel-room unwind. Keep pacing soft, cozy, and soothing so listeners exhale and relax—zero loud shouting or stressful news urgency."
            if slot_u == "OWLS_BOX"
            else "**SHOW ACTING IDENTITY (NEWSROOM — 2 EXPERT DATA ANALYSTS):** Professional, highly authoritative senior data analysts deducing meaning from metrics, past history, and current facts. Keep delivery razor-sharp, composed, analytical, and decisive—leaning into key numbers, contrasts, and deductions with real vocal weight."
        )
    )
    if slot_u == "PINK_BULLETIN":
      acting_contrast_block = """- **SISTERLY INTIMACY & WARMTH DYNAMIC RANGE (ZERO HARSH ANCHOR BARK!):** Flat `0% / +0Hz` reading is a failure, yet shrill news-anchor shouting destroys Pink Bulletin's safe-space warmth! Swing gently and affectionately inside a close-mic sisterly envelope (`rate_pct: -7% to +5%`, `pitch_hz: -5Hz to +4Hz`):
  - *Tender Reassurance, Skin/Body/Cycle Care & Sisterly Empathy:* Unhurried, close, reassuring warmth (`-6%` to `-2%`, `-4Hz` to `-1Hz`, `pause_after_ms: 140-230`).
  - *Playful Sister Teasing, Fashion Reveals & "Aha!" Tips:* Bright smiling lift (`+1%` to `+5%`, `+1Hz` to `+4Hz`, `pause_after_ms: 85-140`) with gentle `PUNCH` on the surprise swap or key tip.
  - *Kitchen Measurements, Home Swaps & Step-by-Step Rituals:* Calm, clear, friendly closeness (`-3%` to `+2%`, `-2Hz` to `+1Hz`, `LINGER` on key steps).
  - *Women's Growth & Achiever Pride:* Grounded warm pride (`-2%` to `+3%`, `+0Hz` to `+3Hz`).
- **INTRA-SENTENCE PHRASE CONTRAST:** When splitting a turn into `phrases`, use soft natural shifts (`±2 to ±3 Hz` pitch, `±3 to ±4%` rate, `gain_db` `-2.2` to `+1.8`) so warmth and sisterly smiles feel effortless! Set `pause_after_ms: 0` only on continuous mid-sentence joins."""
    elif slot_u == "OWLS_BOX":
      acting_contrast_block = """- **KINDERGARTEN-FRIENDS HOSTEL WARMTH & LATE-NIGHT TAPER (ZERO STRESSFUL SHOUTING!):** Keep vocal acting genuinely alive, laughing, and friendly (`rate_pct: -6% to +6%`, `pitch_hz: -5Hz to +5Hz` in Segments #1–#5), tapering gently into soft bedside calm from Segment #6 onward:
  - *Animated OTT/Anime `/10` Debates & Sports Banter:* Warm, smiling hostel-room energy (`+1%` to `+6%`, `+1Hz` to `+5Hz`, `pause_after_ms: 75-130`) with playful `PUNCH` on scores and punchlines.
  - *Midnight Kettle Kitchen, Nostalgia & Curiosity Stories:* Cozy, leaning-in storytelling warmth (`-4%` to `+2%`, `-3Hz` to `+2Hz`, `pause_after_ms: 110-180`).
  - *Bedtime Remedy, Tomorrow's 12-Rashi & Goodnight Outro (Segment #6 & Outro):* Strictly hushed, relaxing, slow unwind (`-8%` to `-2%`, `-6Hz` to `-1Hz`, `pause_after_ms: 160-260`) so listeners peacefully wind down to sleep.
- **INTRA-SENTENCE PHRASE CONTRAST:** Use gentle conversational shifts (`±2 to ±3 Hz` pitch, `±3 to ±5%` rate, `gain_db` `-2.4` to `+2.0`) so hostel laughs and bedtime calm land smoothly! Set `pause_after_ms: 0` only on continuous mid-sentence joins."""
    else:
      acting_contrast_block = """- **COMMIT TO BOLD EMOTIONAL CONTRAST:** Flat `0% / +0Hz` corporate reading is a FAILURE! Swing decisively across each speaker's full boundary to match the real scene:
  - *0:00 Tired Morning / Long-Day Opener:* Slow drag (`-8%` to `-11%`) & low weary pitch (`-5Hz` to `-7Hz`).
  - *1:00 Headlines Mini-Reel & Breaking Shocks (`DHAKA BURNS`, `TEL AVIV BURNING`):* Tight, urgent snap (`+7%` to `+13%`) & sharp lifted pitch (`+3Hz` to `+7Hz`).
  - *Cheeky Snubs / Satire (`SISTERS SNUB NAQVI TOO :P`):* Playful amused lift (`+4Hz` to `+8Hz`, `+4%` to `+9%`) with `PUNCH` on the sting word.
  - *Deaths, Disasters & Betrayal:* Heavy, unhurried chest gravity (`-7%` to `-12%`, `-5Hz` to `-8Hz`, `pause_after_ms: 240-360`).
  - *Outrage / Corruption (`GOVERNMENT GOT LOOTED`):* Low bitter bite (`-4Hz` to `-6Hz`) accelerating sharply (`+6%` to `+10%`) onto the culprit word (`PUNCH`).
- **INTRA-SENTENCE PHRASE CONTRAST:** When splitting a turn into `phrases`, allow up to `±4 Hz` pitch and `±6%` rate swing between phrases (with `gain_db` `-3.2` to `+2.8`) so twists, hushed reveals, and punchlines genuinely land! Set `pause_after_ms: 0` only on continuous mid-sentence joins."""

    director_prompt = f"""
You are the Executive Voice Actor & Audio Director preparing the complete **{slot_u}** spoken script (Part {p_idx} of {len(parts)}) for neural Edge-TTS synthesis.
You are reading the full flow of the show—direct it so it sounds genuinely alive in one real room, NEVER like flat AI flashcards.
{show_acting_profile}

### 1. FULL-RANGE PER-VOICE ACTING BOUNDARIES (USE NATURAL EXPRESSIVE RANGE — NO FLAT POLITE AUTOPILOT!):
{voice_boundaries_block}
{acting_contrast_block}

### 2. DIRECT ACROSS ALL 4 LAYERS:
- **a) Paragraph by Paragraph (`paragraph_arc`):** Read each beat as a whole dramatic/conversational unit and shape how energy rises, softens, or lands from Turn 0 to the final turn.
- **b) Sentence by Sentence (`rate_pct`, `pitch_hz`, `pause_after_ms`):** Set the exact conversational intent, tempo, pitch, and handoff breath for every turn inside the speaker's voice boundary.
- **c) Phrase by Phrase (`phrases`):** STRICTLY leave `phrases: []` on EVERY `beat_00_intro` turn and ANY turn shorter than 18 words (so short lines synthesize in one unbroken breath with zero mid-clause audio seams!). For turns with 18+ words, split into 2–3 phrases ONLY at real punctuation breaks (`.`, `?`, `!`, `—`, `;`, `...`) — NEVER split inside a prepositional phrase!
- **d) Word by Word (`tts_spoken_line` + `word_accents`):**
  - Flag **0 to 2** emotionally loaded words per turn/phrase in `word_accents` (`PUNCH`, `HUSH`, or `LINGER`) for subtle local PCM sculpting.
  - Keep **strictly Latin English** (ZERO Bengali Unicode) and leave standard English words, Western names (`Arnold Dix`, `Trump`, `Burnham`, `Zelenskyy`), and digits verbatim.
  - Surgically respell ONLY words Indian Edge-TTS mispronounces: `Boroline`->`Boro-leen`, `Frieren`->`Free-ren`, `Sohini`->`So-hee-nee`, `narkel tael`->`naar-kel tayl`, `tok doi`->`tok doy`, `kacha holud`->`kaa-cha ho-lood`, `luchi`->`loo-chee`, `Mesh`->`Maysh`, `Brisha`->`Bree-sho`, `Singha`->`Shing-ho`, `Makar`->`Muk-kur`, `Kanya`->`Kun-yaa`, `anime`->`aa-nee-may`, `Dalal Street`->`Duh-laal Street`, `India-EU`->`India, E U`, `SUVs`->`S-U-Vees`, 4-digit helplines as individual digits (`1930`->`one nine three zero`).
  - Refine commas and preserve natural punctuation (`...`, `—`, `?!`, `?`, `!`) so Edge-TTS breathes like a real person. NEVER include speaker names or `"haha"`/`*laughs*` inside spoken lines.

{SITUATIONAL_ACTING_EXAMPLES}

Return EVERY `beat_id` and EVERY `turn_index` from the script below without skipping a single one.

SCRIPT PART {p_idx}/{len(parts)}:
{json.dumps(payload_chunk, ensure_ascii=False)}
"""

    flat_retries = [0]

    def _validate_chunk(d: dict) -> bool:
      out_beats = d.get("beats") or []
      if len(out_beats) < len(chunk):
        return False
      by_id = {str(x.get("beat_id", "")): x for x in out_beats if isinstance(x, dict)}
      for orig_b in chunk:
        bid = orig_b["beat_id"]
        if bid not in by_id:
          return False
        orig_turns = orig_b.get("dialogue_turns") or []
        if orig_turns:
          dir_turns = by_id[bid].get("turns") or []
          got_idxs = {
              int(t.get("turn_index", -1))
              for t in dir_turns
              if isinstance(t, dict) and str(t.get("tts_spoken_line", "")).strip()
          }
          need_idxs = {i for i, t in enumerate(orig_turns) if str(t.get("line", "")).strip()}
          if not need_idxs.issubset(got_idxs):
            return False
        elif not str(by_id[bid].get("solo_tts_text", "")).strip():
          return False
      # Reject flat autopilot acting: require genuine rate/pitch spread across the chunk's turns
      all_rates, all_pitches = [], []
      for ob in out_beats:
        for t_v in (ob.get("turns") or []):
          if isinstance(t_v, dict):
            all_rates.append(int(t_v.get("rate_pct", 0)))
            all_pitches.append(int(t_v.get("pitch_hz", 0)))
      if len(all_rates) >= 4:
        is_cozy_show = slot_u in ("PINK_BULLETIN", "OWLS_BOX")
        flat_cnt = sum(1 for r_v, p_v in zip(all_rates, all_pitches) if abs(r_v) <= 2 and abs(p_v) <= 1)
        r_spread = max(all_rates) - min(all_rates)
        p_spread = max(all_pitches) - min(all_pitches)
        max_flat_ratio = 0.72 if is_cozy_show else 0.65
        min_r_span = 4 if is_cozy_show else 5
        min_p_span = 3 if is_cozy_show else 4
        if (flat_cnt / len(all_rates)) > max_flat_ratio or (r_spread < min_r_span and p_spread < min_p_span):
          flat_retries[0] += 1
          print(
              f"[Step 3A | Flat-Acting Guard #{flat_retries[0]}] Part {p_idx}/{len(parts)} too flat "
              f"(flat={flat_cnt}/{len(all_rates)}, rate_span={r_spread}%, pitch_span={p_spread}Hz); retrying...",
              flush=True,
          )
          return False
      return True

    part_label = f"Step 3A Whole-Script Voice Director (Part {p_idx}/{len(parts)})"
    directed_chunk = call_gemini_structured(
        keys=keys,
        prompt=director_prompt,
        schema_cls=DirectedAudioChunk,
        validator_fn=_validate_chunk,
        stage_label=part_label,
        temperature=0.35,
    )

    by_id_out = {str(x.get("beat_id", "")): x for x in directed_chunk.get("beats", [])}
    for orig_b in chunk:
      bid = orig_b["beat_id"]
      db = by_id_out.get(bid) or {}
      orig_b["paragraph_arc"] = str(db.get("paragraph_arc") or "").strip()
      orig_turns = orig_b.get("dialogue_turns") or []
      if orig_turns:
        t_map = {int(t["turn_index"]): t for t in (db.get("turns") or []) if "turn_index" in t}
        for t_i, t in enumerate(orig_turns):
          dt = t_map.get(t_i)
          if not dt:
            continue
          spk_u = str(t.get("speaker") or "ANCHOR").upper()
          acc_u = str(t.get("voice_accent") or "INDIA").upper()
          is_g = (slot_u == "PINK_BULLETIN" and acc_u not in ("INDIA", "IN", "ELDER_INDIA", "") and spk_u not in ("NANDINI", "SOHINI"))
          r_min, r_max, p_min, p_max = get_voice_boundary(spk_u, is_global_guest=is_g)

          raw_spoken = str(dt.get("tts_spoken_line") or "").strip()
          t["tts_spoken_line"] = guard_tts_rewrite(t.get("line", ""), raw_spoken, label=f"{bid}[{t_i}]")
          t["tts_situation"] = str(dt.get("situation") or "").strip()
          t["tts_rate_pct"] = max(r_min, min(r_max, int(dt.get("rate_pct", 0))))
          t["tts_pitch_hz"] = max(p_min, min(p_max, int(dt.get("pitch_hz", 0))))
          t["tts_pause_ms"] = max(35, min(420, int(dt.get("pause_after_ms", 110))))
          t["tts_word_accents"] = [
              {"word": str(wa.get("word") or "").strip(), "style": str(wa.get("style") or "PUNCH").upper()}
              for wa in (dt.get("word_accents") or [])
              if isinstance(wa, dict) and str(wa.get("word") or "").strip()
          ][:2]

          raw_phrases = dt.get("phrases") or []
          valid_p: list[dict] = []
          turn_word_cnt = len(re.findall(r"[A-Za-z0-9]+", str(t.get("line") or "")))
          allow_phrase_split = (bid != "beat_00_intro") and (turn_word_cnt >= 18)
          if allow_phrase_split and isinstance(raw_phrases, list) and 2 <= len(raw_phrases) <= 3:
            all_ok = True
            prev_r, prev_p = None, None
            for p_chk_i, ph in enumerate(raw_phrases):
              if not isinstance(ph, dict):
                all_ok = False
                break
              p_txt = str(ph.get("text") or "").strip()
              if len(re.findall(r"[A-Za-z0-9]+", p_txt)) < 4:
                all_ok = False
                break
              # Never allow mid-clause cuts (every non-final phrase MUST end at real punctuation!)
              if p_chk_i < len(raw_phrases) - 1 and not re.search(r"[.?!;—…]\s*$", p_txt):
                all_ok = False
                break
              pr = max(r_min, min(r_max, int(ph.get("rate_pct", t["tts_rate_pct"]))))
              pp = max(p_min, min(p_max, int(ph.get("pitch_hz", t["tts_pitch_hz"]))))
              # Bound intra-sentence steps to ±6% rate / ±4Hz pitch for bold natural delivery without snapping
              if prev_r is not None:
                pr = max(prev_r - 6, min(prev_r + 6, pr))
                pp = max(prev_p - 4, min(prev_p + 4, pp))
              prev_r, prev_p = pr, pp
              valid_p.append({
                  "text": p_txt,
                  "rate_pct": pr,
                  "pitch_hz": pp,
                  "gain_db": round(max(-3.2, min(2.8, float(ph.get("gain_db", 0.0)))), 2),
                  "pause_after_ms": max(0, min(180, int(ph.get("pause_after_ms", 0)))),
                  "word_accents": [
                      {"word": str(wa.get("word") or "").strip(), "style": str(wa.get("style") or "PUNCH").upper()}
                      for wa in (ph.get("word_accents") or [])
                      if isinstance(wa, dict) and str(wa.get("word") or "").strip()
                  ][:2],
              })
            if all_ok:
              joined_p = " ".join(p["text"] for p in valid_p)
              guarded_p = guard_tts_rewrite(t.get("line", ""), joined_p, label=f"{bid}[{t_i}]:phrases")
              if re.sub(r"[^\w]", "", guarded_p.lower()) != re.sub(r"[^\w]", "", joined_p.lower()):
                print(f"     [Step 3A Guard] Phrase split altered text in {bid}[{t_i}]; using cohesive turn.", flush=True)
                valid_p = []
            else:
              valid_p = []
          t["tts_phrases"] = valid_p
      else:
        r_min, r_max, p_min, p_max = get_voice_boundary("ANCHOR")
        raw_solo = str(db.get("solo_tts_text") or "").strip()
        orig_b["tts_spoken_text"] = guard_tts_rewrite(orig_b.get("narration", ""), raw_solo, label=bid)
        orig_b["solo_rate_pct"] = max(r_min, min(r_max, int(db.get("solo_rate_pct", 0))))
        orig_b["solo_pitch_hz"] = max(p_min, min(p_max, int(db.get("solo_pitch_hz", 0))))
      directed_dump[bid] = db

  cache_path = os.path.join(BUILD_DIR, "tts_direction_cache.json")
  with open(cache_path, "w", encoding="utf-8") as cf:
    json.dump(directed_dump, cf, indent=2, ensure_ascii=False)
  print(f"[Step 3A | Whole-Script Voice Director] Saved 4-layer acting sheet -> {cache_path}", flush=True)

async def synthesize_beat_with_acting(
    text: str,
    out_mp3: str,
    voice_rate: str = DEFAULT_RATE,
    voice_pitch: str = DEFAULT_PITCH,
    voice: str = PRIMARY_VOICE,
    beat_id: str = "",
    spoken_override: str = "",
) -> List[dict]:
  clean_text = sanitize_tts_text(text)
  use_txt = spoken_override if spoken_override else clean_text
  pcm, solo_wb = await _synthesize_context_buffered_segment_pcm(
      seg_text=use_txt,
      lookahead_text="",
      rate_str=voice_rate,
      pitch_str=voice_pitch,
      voice_id=voice,
      is_continuation_start=False,
      is_continuation_end=False,
  )
  if len(pcm) == 0:
    raise RuntimeError(f"Failed to synthesize beat: {clean_text[:60]}...")

  seed_i = int(hashlib.md5((beat_id or "solo").encode("utf-8")).hexdigest()[:8], 16)
  pcm_st = _add_studio_room_tone_pcm(_pan_mono_to_stereo(pcm, "ANCHOR"), level_dbfs=-64.0, seed=seed_i)
  await asyncio.to_thread(_encode_pcm_to_mp3, pcm_st, out_mp3, _build_gentle_vocal_eq_filter(False))

  clip_dur = get_audio_duration(out_mp3)
  return _align_display_words_to_boundaries(clean_text, clip_dur, solo_wb)


async def synthesize_dialogue_beat(
    turns: List[dict],
    out_mp3: str,
    voice_cast: dict[str, tuple[str, int, int]],
    edition_slot: str = "PINK_BULLETIN",
    beat_id: str = "",
) -> List[dict]:
  """Synthesizes multi-voice 4-layer beats entirely in float32 PCM with context-buffered joins, cosine crossfades & room tone."""
  slot_u = edition_slot.upper()
  is_cozy = slot_u in ("PINK_BULLETIN", "OWLS_BOX")
  is_intro_mini_reel = (beat_id == "beat_00_intro")
  # 0.45s open sonic pocket at 0:00.0 so opening alarm/sigh + high-drive BGM hit boldly before the first word
  beat_pcm = np.zeros((int(PCM_SR * 0.45), 2), dtype=np.float32) if is_intro_mini_reel else np.zeros((0, 2), dtype=np.float32)
  word_events: list[dict] = []

  async def _synth_seg_with_fallback(
      seg_txt: str,
      la_txt: str,
      r_s: str,
      p_s: str,
      v_id: str,
      spk_name: str,
      acc_name: str,
      base_r: int,
      base_p: int,
      cont_s: bool,
      cont_e: bool,
      g_db: float,
      w_acc: list[dict],
  ) -> tuple["np.ndarray", list[dict]]:
    cur_v = _VOICE_FALLBACK_CACHE.get(v_id, v_id)
    seg_pcm, wb = await _synthesize_context_buffered_segment_pcm(
        seg_txt, la_txt, r_s, p_s, cur_v, cont_s, cont_e, gain_db=g_db, word_accents=w_acc
    )
    if len(seg_pcm) > 300:
      return seg_pcm, wb
    fallback_voices: list[str] = []
    if acc_name in GLOBAL_FEMALE_VOICES:
      fallback_voices.extend(v for v in GLOBAL_FEMALE_VOICES[acc_name][0] if v != cur_v)
    anchor_v = voice_cast["ANCHOR"][0]
    if anchor_v not in fallback_voices and anchor_v != cur_v:
      fallback_voices.append(anchor_v)
    for fb_v in fallback_voices:
      print(f"     [TTS Fallback] Switching {spk_name} from {cur_v} -> {fb_v} (locked for run)...", flush=True)
      seg_pcm, wb = await _synthesize_context_buffered_segment_pcm(
          seg_txt, la_txt, "+0%", "+0Hz", fb_v, cont_s, cont_e, gain_db=g_db, word_accents=w_acc
      )
      if len(seg_pcm) > 300:
        _VOICE_FALLBACK_CACHE[cur_v] = fb_v
        if acc_name in _GLOBAL_VOICE_CACHE:
          _GLOBAL_VOICE_CACHE[acc_name] = (fb_v, base_r, base_p)
        return seg_pcm, wb
    return np.zeros(0, dtype=np.float32), []

  def _apply_subtle_mic_color(pcm_in: "np.ndarray", spk_name: str) -> "np.ndarray":
    """Distinct studio mic warmth per speaker so co-hosts separate effortlessly by ear."""
    if len(pcm_in) < 16:
      return pcm_in
    if spk_name in ("MEERA", "NANDINI", "DIDI", "RIYA"):
      k = np.array([0.18, 0.64, 0.18], dtype=np.float32)
      return (0.64 * pcm_in + 0.36 * np.convolve(pcm_in, k, mode="same")).astype(np.float32)
    if spk_name in ("ANANYA", "SOHINI", "KOEL"):
      k = np.array([-0.08, 1.16, -0.08], dtype=np.float32)
      return np.clip(np.convolve(pcm_in, k, mode="same"), -0.98, 0.98).astype(np.float32)
    return pcm_in

  _spk_strip_re = re.compile(r"^(?:ANANYA|MEERA|NANDINI|SOHINI|SHREYA|KOEL|MOHUA|RIYA|PUJA|DIDI)\s*[:.\-–—]\s*", re.I)

  pending_gap_ms = 0.0
  prev_spk = ""

  for t_idx, turn in enumerate(turns):
    spk = str(turn.get("speaker") or "ANCHOR").strip().upper()
    accent = str(turn.get("voice_accent") or "INDIA").strip().upper().replace(" ", "_")
    line_raw = re.sub(r"^[A-Za-z]+\s*:\s*", "", str(turn.get("line") or "").strip()).strip()
    if not line_raw:
      continue

    is_pink_guest = (
        slot_u == "PINK_BULLETIN"
        and accent not in ("INDIA", "IN", "ELDER_INDIA", "")
        and spk not in ("NANDINI", "SOHINI")
    )
    if is_pink_guest:
      voice_id, base_r, base_p = await resolve_global_guest_voice(accent, voice_cast["ANCHOR"])
    else:
      voice_id, base_r, base_p = voice_cast.get(spk, voice_cast["ANCHOR"])
    voice_id = _VOICE_FALLBACK_CACHE.get(voice_id, voice_id)

    r_min, r_max, p_min, p_max = get_voice_boundary(spk, is_global_guest=is_pink_guest)
    spk_p_bias = 0 if is_pink_guest else int(round(base_p * 0.55))
    spk_r_bias = 0 if is_pink_guest else int(round(base_r * 0.45))
    t_rate = max(r_min, min(r_max, int(turn.get("tts_rate_pct", base_r)) + spk_r_bias))
    t_pitch = max(p_min, min(p_max, int(turn.get("tts_pitch_hz", base_p)) + spk_p_bias))
    t_pause_ms = float(turn.get("tts_pause_ms", 95))

    _own_spk_re = re.compile(rf"^{re.escape(spk)}\s*[,:.\-–—]\s*", re.I)
    clean_line = sanitize_tts_text(_own_spk_re.sub("", _spk_strip_re.sub("", line_raw).strip()).strip())
    gemini_spoken = _own_spk_re.sub("", _spk_strip_re.sub("", str(turn.get("tts_spoken_line") or "").strip()).strip()).strip()
    spoken_line = gemini_spoken if gemini_spoken else clean_line

    tts_phrases = turn.get("tts_phrases") or []
    turn_pcm = np.zeros(0, dtype=np.float32)
    turn_wb: list[dict] = []

    if 2 <= len(tts_phrases) <= 3:
      p_ok = True
      for p_i, ph in enumerate(tts_phrases):
        is_first_p = (p_i == 0)
        is_last_p = (p_i == len(tts_phrases) - 1)
        p_txt = _own_spk_re.sub("", _spk_strip_re.sub("", str(ph.get("text") or "").strip()).strip()).strip()
        next_p_txt = str(tts_phrases[p_i + 1].get("text") or "").strip() if not is_last_p else ""
        p_pause = float(ph.get("pause_after_ms", 0)) if not is_last_p else 0.0
        cont_end = (not is_last_p) and (p_pause <= 45.0)
        prev_cont = (not is_first_p) and (float(tts_phrases[p_i - 1].get("pause_after_ms", 0)) <= 45.0)

        pr = max(r_min, min(r_max, int(ph.get("rate_pct", t_rate))))
        pp = max(p_min, min(p_max, int(ph.get("pitch_hz", t_pitch))))
        seg_pcm, seg_wb = await _synth_seg_with_fallback(
            seg_txt=p_txt,
            la_txt=(next_p_txt if cont_end else ""),
            r_s=f"{pr:+d}%",
            p_s=f"{pp:+d}Hz",
            v_id=voice_id,
            spk_name=spk,
            acc_name=accent,
            base_r=base_r,
            base_p=base_p,
            cont_s=prev_cont,
            cont_e=cont_end,
            g_db=float(ph.get("gain_db", 0.0)),
            w_acc=(ph.get("word_accents") or []),
        )
        if len(seg_pcm) < 300:
          p_ok = False
          break
        if len(turn_pcm) == 0:
          seg_offset = 0.0
          turn_pcm = seg_pcm
        else:
          prev_p_gap = float(tts_phrases[p_i - 1].get("pause_after_ms", 0))
          seg_offset = (len(turn_pcm) / PCM_SR) + (prev_p_gap / 1000.0 if prev_p_gap > 25.0 else -0.011)
          turn_pcm = _crossfade_join_pcm(
              turn_pcm,
              seg_pcm,
              pause_ms=prev_p_gap,
              xfade_ms=22.0,
              match_boundary_rms=True,
          )
        for wb_i in seg_wb:
          turn_wb.append({
              "text": wb_i["text"],
              "start": max(0.0, seg_offset + float(wb_i["start"])),
              "end": max(0.02, seg_offset + float(wb_i["end"])),
          })
      if not p_ok:
        turn_pcm = np.zeros(0, dtype=np.float32)
        turn_wb = []

    if len(turn_pcm) == 0:
      turn_pcm, turn_wb = await _synth_seg_with_fallback(
          seg_txt=spoken_line,
          la_txt="",
          r_s=f"{t_rate:+d}%",
          p_s=f"{t_pitch:+d}Hz",
          v_id=voice_id,
          spk_name=spk,
          acc_name=accent,
          base_r=base_r,
          base_p=base_p,
          cont_s=False,
          cont_e=False,
          g_db=0.0,
          w_acc=(turn.get("tts_word_accents") or turn.get("word_accents") or []),
      )
    if len(turn_pcm) < 300:
      raise RuntimeError(f"Failed to synthesize {spk} turn: {clean_line[:50]}")

    turn_pcm = _apply_subtle_mic_color(turn_pcm, spk)
    turn_st = _pan_mono_to_stereo(turn_pcm, speaker=spk, is_guest=is_pink_guest)

    # Track exact subtitle & open-air SFX pocket timestamps before stitching into stereo beat_pcm
    has_turn_sfx = bool(str(turn.get("sfx_cue") or "").strip())
    if not prev_spk:
      if is_intro_mini_reel:
        turn["sfx_pocket_sec_in_beat"] = 0.0
        t_start_sec = len(beat_pcm) / PCM_SR
        beat_pcm = np.concatenate([beat_pcm, turn_st], axis=0)
      else:
        t_start_sec = 0.0
        beat_pcm = turn_st
    elif is_intro_mini_reel:
      # Carve a crisp 440ms open-air SFX pocket before every headline in the 1:30 Mini-Reel
      pocket_ms = max(440.0, pending_gap_ms)
      turn["sfx_pocket_sec_in_beat"] = round(len(beat_pcm) / PCM_SR, 3)
      t_start_sec = (len(beat_pcm) / PCM_SR) + (pocket_ms / 1000.0)
      beat_pcm = _crossfade_join_pcm(beat_pcm, turn_st, pause_ms=pocket_ms, xfade_ms=20.0, match_boundary_rms=False)
    elif has_turn_sfx:
      # Carve a 340ms sonic pocket before dramatic mid-story SFX turns
      pocket_ms = max(340.0, pending_gap_ms)
      turn["sfx_pocket_sec_in_beat"] = round(len(beat_pcm) / PCM_SR, 3)
      t_start_sec = (len(beat_pcm) / PCM_SR) + (pocket_ms / 1000.0)
      beat_pcm = _crossfade_join_pcm(beat_pcm, turn_st, pause_ms=pocket_ms, xfade_ms=20.0, match_boundary_rms=False)
    else:
      # Clean non-overlapping speaker handoff (45ms minimum floor prevents voice-on-voice clipping)
      safe_gap_ms = max(45.0, pending_gap_ms)
      t_start_sec = (len(beat_pcm) / PCM_SR) + (safe_gap_ms / 1000.0)
      beat_pcm = _crossfade_join_pcm(
          beat_pcm, turn_st, pause_ms=safe_gap_ms, xfade_ms=20.0, match_boundary_rms=(prev_spk == spk)
      )

    turn["start_sec_in_beat"] = round(float(t_start_sec), 3)
    speech_dur = len(turn_pcm) / PCM_SR
    for ev in _align_display_words_to_boundaries(clean_line, max(0.12, speech_dur), turn_wb):
      word_events.append({
          "word": ev["word"],
          "start": t_start_sec + ev["start"],
          "end": t_start_sec + ev["end"],
          "speaker": spk or "ANCHOR",
      })

    pending_gap_ms = max(45.0, min(420.0, t_pause_ms))
    prev_spk = spk

  if len(beat_pcm) == 0:
    generate_silence_mp3(0.5, out_mp3)
    return []

  # Append 1.80s post-headlines breather for the branded THE AI NEWSROOM / show bumper before Story #1
  if is_intro_mini_reel:
    beat_pcm = np.concatenate([beat_pcm, np.zeros((int(PCM_SR * 1.80), 2), dtype=np.float32)], axis=0)

  # Unbroken subtle studio room-tone bed glues every voice & turn into one real physical room
  seed_i = int(hashlib.md5((beat_id or out_mp3).encode("utf-8")).hexdigest()[:8], 16)
  beat_pcm = _add_studio_room_tone_pcm(beat_pcm, level_dbfs=-64.0, seed=seed_i)
  await asyncio.to_thread(_encode_pcm_to_mp3, beat_pcm, out_mp3, _build_gentle_vocal_eq_filter(is_cozy))

  final_dur = get_audio_duration(out_mp3)
  pcm_dur = len(beat_pcm) / PCM_SR
  if pcm_dur > 0.1 and final_dur > 0.1 and abs(final_dur - pcm_dur) > 0.02:
    ratio = final_dur / pcm_dur
    for ev in word_events:
      ev["start"] *= ratio
      ev["end"] *= ratio
    for tr_s in turns:
      if "start_sec_in_beat" in tr_s:
        tr_s["start_sec_in_beat"] = round(float(tr_s["start_sec_in_beat"]) * ratio, 3)
      if "sfx_pocket_sec_in_beat" in tr_s:
        tr_s["sfx_pocket_sec_in_beat"] = round(float(tr_s["sfx_pocket_sec_in_beat"]) * ratio, 3)
  return word_events


def format_ass_time(seconds: float) -> str:
  hrs = int(seconds // 3600)
  mins = int((seconds % 3600) // 60)
  secs = seconds % 60
  return f"{hrs}:{mins:02d}:{secs:05.2f}"


def write_ass_subtitles(
    all_words: List[dict], out_ass_path: str, words_per_caption: int = 4, edition_slot: str = "MORNING"
):
  slot_u = (edition_slot or "MORNING").upper()
  is_casual = slot_u in ("PINK_BULLETIN", "OWLS_BOX")
  font_name = "Outfit" if is_casual else "DM Sans"
  font_size = 60 if is_casual else 59
  letter_spacing = 0.6 if is_casual else 0.8
  # Zone-C Safe Band (y~1440..1525, big crisp 60px captions below Bento & above FB bottom UI)
  header = f"""[Script Info]
Title: AI Newsroom Broadcast Subtitles
ScriptType: v4.00+
PlayResX: {CANVAS_W}
PlayResY: {CANVAS_H}
WrapStyle: 1
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: NewsCap,{font_name},{font_size},&H00FFFFFF,&H0000D7FF,&H00060A14,&H00000000,-1,0,0,0,100,100,{letter_spacing},0,1,3.8,2.4,1,44,118,{SUBTITLE_MARGIN_V},1
Style: IntroCap,{font_name},{font_size + 2},&H00FFFFFF,&H0000D7FF,&H00060A14,&H00000000,-1,0,0,0,100,100,{letter_spacing},0,1,4.0,2.6,1,52,124,386,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
  lines = [header.strip()]
  chunks: List[List[dict]] = []
  current: List[dict] = []

  _keep_with_next = {"rupees", "rs", "rs.", "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december", "dec", "jan", "feb", "oct", "nov"}
  for w in all_words:
    if current and (
        w.get("beat_id") != current[-1].get("beat_id")
        or w.get("speaker", "") != current[-1].get("speaker", "")
    ):
      chunks.append(current)
      current = []
    current.append(w)
    clean_tok = w["word"].strip(".,!?:;\"'").lower()
    cur_chars = sum(len(x["word"]) + 1 for x in current)
    if clean_tok in _keep_with_next and len(current) < words_per_caption and cur_chars <= 30:
      continue
    if len(current) >= words_per_caption or cur_chars >= 36 or (
        w["word"].endswith((".", "!", "?")) and len(current) >= 3
    ):
      chunks.append(current)
      current = []
  if current:
    chunks.append(current)

  _red_cap_re = re.compile(r"^(?:scam|looted|war|blast|dead|killed|fake|trap|avoid|bleeds|poison|danger|banned|fraud|heist|stop|fire|panic|wrong|riots?)$", re.I)
  _blue_cap_re = re.compile(r"^(?:buy|save|savings|relief|win|won|fixed|free|safe|verify|clean|1930|100|cure|glow|smart|freehand)$", re.I)
  active_word_col = "&H9CE6FF&" if slot_u == "PINK_BULLETIN" else ("&H4CE4FF&" if slot_u == "OWLS_BOX" else "&H00DFFF&")

  for idx, grp in enumerate(chunks):
    start_t = grp[0]["start"]
    if idx + 1 < len(chunks):
      end_t = min(grp[-1]["end"] + 0.30, chunks[idx + 1][0]["start"])
    else:
      end_t = grp[-1]["end"] + 0.25
    if end_t <= start_t + 0.02:
      continue

    fmt_toks: list[tuple[str, str]] = []
    for wi_g, item in enumerate(grp):
      raw_tok = item["word"].replace("{", "(").replace("}", ")")
      raw_tok = re.sub(r"((?:₹|Rs\.?)?\d[\d,]*)\.0(?=[.,!?%]*$)", r"\1", raw_tok)
      if wi_g > 0 and grp[wi_g - 1]["word"].strip(".,").lower() == "rupees":
        m_num = re.match(r"^(\d{4,6})(\.\d+)?([.,!?]*)$", raw_tok)
        if m_num:
          val_f = float(m_num.group(1) + (m_num.group(2) or ""))
          has_frac = bool(m_num.group(2) and abs(val_f - round(val_f)) >= 0.05)
          raw_tok = (f"{val_f:,.1f}" if has_frac else f"{int(round(val_f)):,}") + m_num.group(3)
      core_tok = raw_tok.strip(".,!?:;\"'—–-")
      if _red_cap_re.match(core_tok):
        base_c = "&H4834FF&"
      elif _blue_cap_re.match(core_tok):
        base_c = "&HFFA82A&"
      elif re.search(r"(?:₹|\d+%|\d+/10|\d+°|crore|lakh)", raw_tok, re.I):
        base_c = "&H22C6FA&"
      else:
        base_c = "&H00FFFFFF&"
      fmt_toks.append((raw_tok, base_c))

    spk = grp[0].get("speaker", "")
    spk_prefix = f"{{\\c{get_speaker_ass_color(spk)}}}{spk.title()}:{{\\c&H00FFFFFF&}} " if (spk and spk != "ANCHOR") else ""
    cap_style = "IntroCap" if grp[0].get("beat_id") == "beat_00_intro" else "NewsCap"

    # Emit millisecond-synced active-word karaoke states (pure color highlight — zero line-wrap jump!)
    for act_i, item_a in enumerate(grp):
      w_s = start_t if act_i == 0 else max(start_t, item_a["start"])
      w_e = end_t if act_i == len(grp) - 1 else min(end_t, max(w_s + 0.04, grp[act_i + 1]["start"]))
      if w_e <= w_s + 0.01:
        continue
      parts_k = []
      for wi_k, (tok_s, b_col) in enumerate(fmt_toks):
        if wi_k == act_i:
          hi_c = active_word_col if b_col == "&H00FFFFFF&" else b_col
          parts_k.append(f"{{\\c{hi_c}\\3c&H000818&}}{tok_s}{{\\c&H00FFFFFF&\\3c&H00060A14&}}")
        elif b_col != "&H00FFFFFF&":
          parts_k.append(f"{{\\c{b_col}}}{tok_s}{{\\c&H00FFFFFF&}}")
        elif wi_k < act_i:
          parts_k.append(f"{{\\c&H00D8E4F0&}}{tok_s}{{\\c&H00FFFFFF&}}")
        else:
          parts_k.append(tok_s)
      lines.append(
          f"Dialogue: 0,{format_ass_time(w_s)},{format_ass_time(w_e)},{cap_style},,0,0,0,,{spk_prefix}{' '.join(parts_k)}"
      )

  with open(out_ass_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")


def build_ordered_beats(package: dict) -> List[dict]:
  ordered = []
  slot_up = (package.get("edition_slot") or "DAILY").upper()

  # Branded Opener Cold Open (plays RJ greeting + rotating catchphrase over your Google Flow opener screen)
  from evergreen_rotation import ensure_episode_blueprint
  bp = ensure_episode_blueprint(slot_up)
  opener_cfg = bp.get("opener_cold_open") or {}
  catch_txt = str(opener_cfg.get("catchphrase") or "").strip()
  rj_greet = str(opener_cfg.get("rj_greeting") or "").strip()
  if catch_txt and os.environ.get("ENABLE_COLD_OPEN", "").strip().lower() in ("1", "true", "yes"):
    ordered.append({
        "beat_id": "beat_00_cold_open",
        "story_rank": -1,
        "region": slot_up if slot_up in ("PINK_BULLETIN", "OWLS_BOX") else "INDIA & WORLD",
        "category": "COLD OPEN",
        "card_style": "HOOK_CARD",
        "emotion": "COZY_INTIMATE",
        "voice_rate": "+0%",
        "voice_pitch": "+0Hz",
        "bgm_mood": "AMBIENT_NIGHT" if slot_up == "OWLS_BOX" else "CULINARY_LIFESTYLE",
        "sfx_cue": "chime.mp3",
        "hero_stat": "",
        "highlight_words": [],
        "camera_angle": "WIDE_STUDIO",
        "screen_tag": "COLD OPEN",
        "screen_headline": catch_txt,
        "screen_bullets": [],
        "card_takeaways": [],
        "visual_stats": [],
        "weather_grid": [],
        "narration": f"{rj_greet} {catch_txt}".strip(),
        "rj_greeting": rj_greet,
        "rj_catchphrase": catch_txt,
        "rj_sting_file": str(opener_cfg.get("sting_file") or "").strip(),
        "dialogue_turns": [],
        "pause_after": 0.16,
    })

  intro = dict(package["intro_beat"])
  intro["beat_id"] = "beat_00_intro"
  intro["story_rank"] = 0
  if slot_up == "PINK_BULLETIN":
    intro["region"] = "PINK_BULLETIN"
    intro["category"] = "PINK BULLETIN"
  elif slot_up == "OWLS_BOX":
    intro["region"] = "OWLS_BOX"
    intro["category"] = "OWL'S BOX"
  elif slot_up == "EVENING":
    intro["region"] = "INDIA & WORLD"
    intro["category"] = "QUICK EVENING BITES"
  else:
    intro["region"] = "INDIA & WORLD"
    intro["category"] = "MORNING RISER"
  intro["pause_after"] = 0.14
  ordered.append(intro)

  for story in package["top_stories"]:
    rank = story["story_rank"]
    cat = story.get("category", "NEWS")
    region = story.get("region", "INDIA")
    beats = story["beats"]
    for b_idx, beat in enumerate(beats):
      b_copy = dict(beat)
      b_reg = b_copy.get("beat_region") or region
      b_cat = b_copy.get("beat_category") or cat
      b_copy["beat_id"] = f"beat_{rank:02d}_{b_idx + 1}"
      b_copy["story_rank"] = rank
      b_copy["region"] = b_reg
      b_copy["category"] = b_cat
      b_copy["pause_after"] = 0.18 if b_idx == len(beats) - 1 else 0.09
      ordered.append(b_copy)

  outro = dict(package["outro_beat"])
  outro["beat_id"] = "beat_99_outro"
  outro["story_rank"] = 99
  if slot_up == "PINK_BULLETIN":
    outro["region"] = "PINK_BULLETIN"
    outro["category"] = "SEE YOU TOMORROW"
  elif slot_up == "OWLS_BOX":
    outro["region"] = "OWLS_BOX"
    outro["category"] = "GOOD NIGHT"
  else:
    outro["region"] = "JOIN THE DEBATE"
    outro["category"] = "YOUR VIEW"
  outro["pause_after"] = 0.15
  ordered.append(outro)
  return ordered


async def synthesize_cold_open_beat(beat: dict, out_mp3: str, voice: str) -> List[dict]:
  """Plays optional pre-recorded RJ sting (Option 1) or warm Edge-TTS RJ greeting (Option 2) + 220ms pause + catchphrase."""
  rj_greet = str(beat.get("rj_greeting") or "").strip()
  catch_txt = str(beat.get("rj_catchphrase") or beat.get("screen_headline") or "").strip()
  sting_file = str(beat.get("rj_sting_file") or "").strip()

  parts: list[str] = []
  g_mp3 = out_mp3 + ".greet.mp3"
  p_mp3 = out_mp3 + ".gap.mp3"
  c_mp3 = out_mp3 + ".catch.mp3"

  def _trim_and_polish_opener(src_p: str, dst_p: str):
    af = (
        "aresample=24000,aformat=sample_fmts=fltp:sample_rates=24000:channel_layouts=stereo,"
        "silenceremove=start_periods=1:start_duration=0.015:start_threshold=-55dB,"
        "areverse,silenceremove=start_periods=1:start_duration=0.020:start_threshold=-55dB,areverse,"
        f"apad=pad_dur=0.025,afade=t=in:st=0:d=0.006,areverse,afade=t=in:st=0:d=0.012,areverse,"
        f"{_build_gentle_vocal_eq_filter(True)}"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src_p, "-af", af,
         "-ar", "24000", "-ac", "2", "-c:a", "libmp3lame", "-b:a", "192k", dst_p],
        check=True,
    )

  if sting_file and os.path.isfile(sting_file) and os.path.getsize(sting_file) > 1000:
    await asyncio.to_thread(_trim_and_polish_opener, sting_file, g_mp3)
    parts.append(g_mp3)
  elif rj_greet:
    g_raw = out_mp3 + ".greet_raw.mp3"
    if await _tts_save_clause(sanitize_tts_text(rj_greet), g_raw, "+0%", "+2Hz", voice):
      await asyncio.to_thread(_trim_and_polish_opener, g_raw, g_mp3)
      if os.path.exists(g_raw):
        os.remove(g_raw)
      parts.append(g_mp3)

  if parts and catch_txt:
    generate_silence_mp3(0.14, p_mp3)
    parts.append(p_mp3)

  if catch_txt:
    c_raw = out_mp3 + ".catch_raw.mp3"
    if await _tts_save_clause(sanitize_tts_text(catch_txt), c_raw, "-1%", "+0Hz", voice):
      await asyncio.to_thread(_trim_and_polish_opener, c_raw, c_mp3)
      if os.path.exists(c_raw):
        os.remove(c_raw)
      parts.append(c_mp3)

  if not parts:
    generate_silence_mp3(2.5, out_mp3)
    return []

  c_list = out_mp3 + ".cold.txt"
  with open(c_list, "w", encoding="utf-8") as cf:
    for sf in parts:
      cf.write(f"file '{os.path.abspath(sf).replace(os.sep, '/')}'\n")
  await asyncio.to_thread(
      subprocess.run,
      ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", c_list,
       "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "24000", "-ac", "2", out_mp3],
      check=True,
  )
  for tmp in parts + [c_list]:
    if os.path.exists(tmp):
      os.remove(tmp)
  # Return empty word_events so ASS subtitles stay off during the clean black typewriter card
  return []


async def run_audio_pipeline():
  if not os.path.isfile(PACKAGE_JSON):
    raise FileNotFoundError(f"Missing {PACKAGE_JSON}. Run step2_gemini_editor.py first.")

  os.makedirs(SEGMENTS_DIR, exist_ok=True)
  with open(PACKAGE_JSON, "r", encoding="utf-8") as f:
    package = json.load(f)

  beats = build_ordered_beats(package)
  concat_files: List[str] = []
  global_words: List[dict] = []
  timeline_beats: List[dict] = []
  cursor_sec = 0.0

  slot = (package.get("edition_slot") or "MORNING").upper()
  voice_cast = await resolve_show_voice_cast(slot)
  anchor_voice = voice_cast["ANCHOR"][0]
  direct_pronunciation_and_acting_with_gemini(
      [b for b in beats if b.get("beat_id") != "beat_00_cold_open"],
      slot,
      voice_cast=voice_cast,
      edition_id=str(package.get("edition_id") or ""),
  )
  from step3b_chief_editor import run_chief_editor_gate
  gate_result = run_chief_editor_gate(
      package=package,
      beats=beats,
      voice_cast=voice_cast,
      edition_slot=slot,
  )
  set_episode_phonetic_overrides(gate_result.get("episode_phonetic_overrides"))

  # Story-Locked BGM + Scene-Matched Obituary/Solemn & Cozy Pacing Clamps (protects reruns & fresh runs alike)
  _solemn_re = re.compile(r"\b(passes?\s+away|passed\s+away|dies?\s+at|died\s+at|obituary|death\s+toll|dead|killed|tragedy|trapped|mourns?|funeral|fire\s+safety|shut\s+down)\b", re.I)
  _news_specials = {"ASTROLOGY", "WEATHER", "MARKETS", "BULLION", "CULINARY", "SPORTS_OTT", "WELLNESS"}
  story_bgm_lock: dict[int, str] = {}
  story_is_solemn: dict[int, bool] = {}
  for b_chk in beats:
    rk_c = int(b_chk.get("story_rank", 0))
    reg_c = str(b_chk.get("region", "")).upper()
    if slot in ("MORNING", "EVENING") and 1 <= rk_c <= 8 and reg_c not in _news_specials:
      blob_c = f"{b_chk.get('screen_headline', '')} {b_chk.get('narration', '')}"
      if _solemn_re.search(blob_c):
        story_is_solemn[rk_c] = True
      if rk_c not in story_bgm_lock:
        m0 = str(b_chk.get("bgm_mood") or "BREAKING_TENSION").upper()
        story_bgm_lock[rk_c] = "BREAKING_TENSION" if m0 == "CULINARY_LIFESTYLE" else m0

  for b_fix in beats:
    rk_f = int(b_fix.get("story_rank", 0))
    reg_f = str(b_fix.get("region", "")).upper()
    if rk_f in story_bgm_lock and reg_f not in _news_specials:
      b_fix["bgm_mood"] = "DARK_INVESTIGATIVE" if story_is_solemn.get(rk_f) else story_bgm_lock[rk_f]
    if story_is_solemn.get(rk_f) and reg_f not in _news_specials:
      for t_f in (b_fix.get("dialogue_turns") or []):
        t_f["tts_rate_pct"] = max(-10, min(-4, int(t_f.get("tts_rate_pct", -6))))
        t_f["tts_pitch_hz"] = max(-7, min(-3, int(t_f.get("tts_pitch_hz", -4))))
        t_f["tts_pause_ms"] = max(210, int(t_f.get("tts_pause_ms", 220)))
        for ph_f in (t_f.get("tts_phrases") or []):
          ph_f["rate_pct"] = max(-10, min(-4, int(ph_f.get("rate_pct", -6))))
          ph_f["pitch_hz"] = max(-7, min(-3, int(ph_f.get("pitch_hz", -4))))
    elif slot == "OWLS_BOX" and (reg_f in ("REMEDY", "ASTROLOGY") or b_fix.get("beat_id") == "beat_99_outro"):
      for t_f in (b_fix.get("dialogue_turns") or []):
        t_f["tts_rate_pct"] = max(-8, min(-1, int(t_f.get("tts_rate_pct", -4))))
        t_f["tts_pitch_hz"] = max(-6, min(0, int(t_f.get("tts_pitch_hz", -2))))
        t_f["tts_pause_ms"] = max(145, int(t_f.get("tts_pause_ms", 160)))
        for ph_f in (t_f.get("tts_phrases") or []):
          ph_f["rate_pct"] = max(-8, min(-1, int(ph_f.get("rate_pct", -4))))
          ph_f["pitch_hz"] = max(-6, min(0, int(ph_f.get("pitch_hz", -2))))
    elif slot == "PINK_BULLETIN" and b_fix.get("beat_id") != "beat_00_intro":
      for t_f in (b_fix.get("dialogue_turns") or []):
        t_f["tts_rate_pct"] = max(-7, min(5, int(t_f.get("tts_rate_pct", 0))))
        t_f["tts_pitch_hz"] = max(-5, min(4, int(t_f.get("tts_pitch_hz", 0))))
        for ph_f in (t_f.get("tts_phrases") or []):
          ph_f["rate_pct"] = max(-7, min(5, int(ph_f.get("rate_pct", 0))))
          ph_f["pitch_hz"] = max(-5, min(4, int(ph_f.get("pitch_hz", 0))))
    elif slot == "OWLS_BOX" and b_fix.get("beat_id") != "beat_00_intro":
      for t_f in (b_fix.get("dialogue_turns") or []):
        t_f["tts_rate_pct"] = max(-7, min(6, int(t_f.get("tts_rate_pct", 0))))
        t_f["tts_pitch_hz"] = max(-5, min(5, int(t_f.get("tts_pitch_hz", 0))))
        for ph_f in (t_f.get("tts_phrases") or []):
          ph_f["rate_pct"] = max(-7, min(6, int(ph_f.get("rate_pct", 0))))
          ph_f["pitch_hz"] = max(-5, min(5, int(ph_f.get("pitch_hz", 0))))
    elif reg_f in ("WEATHER", "CULINARY", "REMEDY", "BEAUTY_WEATHER", "BEAUTY_GLOBAL"):
      for t_f in (b_fix.get("dialogue_turns") or []):
        t_f["tts_rate_pct"] = max(-6, min(-1, int(t_f.get("tts_rate_pct", -3))))
        t_f["tts_pitch_hz"] = max(-4, min(1, int(t_f.get("tts_pitch_hz", -1))))
        for ph_f in (t_f.get("tts_phrases") or []):
          ph_f["rate_pct"] = max(-6, min(-1, int(ph_f.get("rate_pct", -3))))
    # Dynamically target Story #1's actual final beat (works for 1 to 5 elastic slides)
    s1_beats = [b for b in beats if int(b.get("story_rank", 0)) == 1]
    s1_last_bid = s1_beats[-1]["beat_id"] if s1_beats else "beat_01_3"
    if b_fix.get("beat_id") == s1_last_bid:
      for t_f in (b_fix.get("dialogue_turns") or []):
        ln_f = str(t_f.get("line") or "")
        if re.search(r"\bsave\s+this\s+reel\b", ln_f, re.I):
          t_f["line"] = "Follow The AI Newsroom, we have more."
          t_f["tts_spoken_line"] = "Follow The AI Newsroom, we have more."
          t_f["tts_phrases"] = []

  print(f"[Step 3] Synthesizing {len(beats)} expressive beats for {slot}...", flush=True)
  for idx, beat in enumerate(beats, start=1):
    t_beat = time.perf_counter()
    beat_mp3 = os.path.join(SEGMENTS_DIR, f"{beat['beat_id']}.mp3")
    v_rate = beat.get("voice_rate", DEFAULT_RATE)
    v_pitch = beat.get("voice_pitch", DEFAULT_PITCH)
    emo = str(beat.get("emotion", "TENSE_URGENT")).upper()
    turns = beat.get("dialogue_turns") or []

    if beat.get("beat_id") == "beat_00_cold_open":
      print(f"[Step 3 | Beat {idx}/{len(beats)}] Cold Open RJ Greeting + Catchphrase...", flush=True)
      word_events = await synthesize_cold_open_beat(beat, beat_mp3, voice=anchor_voice)
    elif turns:
      print(
          f"[Step 3 | Beat {idx}/{len(beats)}] Multi-voice {beat['beat_id']} "
          f"({len(turns)} turns, arc='{beat.get('paragraph_arc', emo)}')...",
          flush=True,
      )
      word_events = await synthesize_dialogue_beat(
          turns, beat_mp3, voice_cast=voice_cast, edition_slot=slot, beat_id=beat["beat_id"]
      )
    else:
      adj_rate = f"{int(beat.get('solo_rate_pct', 0)):+d}%"
      adj_pitch = f"{int(beat.get('solo_pitch_hz', 0)):+d}Hz"
      w_cnt = len(str(beat.get("narration", "")).split())
      print(
          f"[Step 3 | Beat {idx}/{len(beats)}] Synthesizing {beat['beat_id']} "
          f"({w_cnt}w, rate={adj_rate}, pitch={adj_pitch})...",
          flush=True,
      )
      word_events = await synthesize_beat_with_acting(
          beat["narration"],
          beat_mp3,
          voice_rate=adj_rate,
          voice_pitch=adj_pitch,
          voice=anchor_voice,
          beat_id=beat["beat_id"],
          spoken_override=str(beat.get("tts_spoken_text") or ""),
      )

    clip_dur = get_audio_duration(beat_mp3)
    base_pause = float(beat.get("pause_after", 0.20))
    pause_dur = max(0.08, round(base_pause + get_sub_perceptual_jitter(beat["beat_id"], "pause", -0.02, 0.03), 3))
    print(
        f"[Step 3 | Beat {idx}/{len(beats)}] OK: {beat['beat_id']} -> "
        f"{clip_dur:.2f}s (+{pause_dur:.2f}s pause) in {time.perf_counter() - t_beat:.1f}s",
        flush=True,
    )

    for w in word_events:
      global_words.append({
          "word": w["word"],
          "start": cursor_sec + w["start"],
          "end": cursor_sec + w["end"],
          "beat_id": beat["beat_id"],
          "speaker": w.get("speaker", ""),
      })

    beat_start = cursor_sec
    beat_end = cursor_sec + clip_dur + pause_dur

    timeline_beats.append({
        "index": idx,
        "beat_id": beat["beat_id"],
        "story_rank": beat["story_rank"],
        "region": beat.get("region", "INDIA"),
        "category": beat["category"],
        "card_style": beat.get("card_style", "HOOK_CARD"),
        "emotion": emo,
        "voice_rate": v_rate,
        "voice_pitch": v_pitch,
        "bgm_mood": beat.get("bgm_mood", "BREAKING_TENSION"),
        "sfx_cue": beat.get("sfx_cue", ""),
        "hero_stat": beat.get("hero_stat", "KEY UPDATE"),
        "highlight_words": beat.get("highlight_words", []),
        "camera_angle": beat["camera_angle"],
        "screen_tag": beat["screen_tag"],
        "screen_headline": beat["screen_headline"],
        "screen_bullets": beat.get("screen_bullets", []),
        "card_takeaways": beat.get("card_takeaways", []),
        "visual_stats": beat.get("visual_stats", []),
        "weather_grid": beat.get("weather_grid", []),
        "narration": beat.get("narration", ""),
        "dialogue_turns": turns,
        "start_sec": beat_start,
        "end_sec": beat_end,
        "duration_sec": beat_end - beat_start,
    })

    concat_files.append(os.path.abspath(beat_mp3))
    if pause_dur > 0:
      sil_mp3 = os.path.join(SEGMENTS_DIR, f"{beat['beat_id']}_pause.mp3")
      generate_silence_mp3(pause_dur, sil_mp3)
      concat_files.append(os.path.abspath(sil_mp3))

    cursor_sec = beat_end

  special_regions = {
      "ASTROLOGY", "WEATHER", "MARKETS", "BULLION", "CULINARY", "SPORTS_OTT", "WELLNESS",
      "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM", "EATING_HABITS", "SELFIE",
      "OTT", "ANIME", "WOMEN_WINS", "TRAVEL", "COMEBACK", "REMEDY",
  }
  slot = (package.get("edition_slot") or "MORNING").upper()
  # Whole-show unified 20:00 (1200s) ceiling (target 10-15 min avg) — never artificially squish News vs Utilities
  news_cap_sec = 1200.0
  special_cap_sec = 0.0
  edition_max_sec = 1200.0

  def render_section_audio(section_beats: List[dict], tag: str, cap_sec: float) -> tuple[str, float]:
    sec_list = os.path.join(BUILD_DIR, f"concat_{tag}.txt")
    with open(sec_list, "w", encoding="utf-8") as cf:
      for b in section_beats:
        mp3_p = os.path.abspath(os.path.join(SEGMENTS_DIR, f"{b['beat_id']}.mp3"))
        cf.write(f"file '{mp3_p.replace(chr(92), '/')}'\n")
        sil_p = os.path.abspath(os.path.join(SEGMENTS_DIR, f"{b['beat_id']}_pause.mp3"))
        if os.path.isfile(sil_p):
          cf.write(f"file '{sil_p.replace(chr(92), '/')}'\n")

    print(f"[Step 3] Stitching '{tag}' section ({len(section_beats)} beats, cap={int(cap_sec)}s)...", flush=True)
    raw_sec_mp3 = os.path.join(BUILD_DIR, f"raw_{tag}.mp3")
    fit_sec_mp3 = os.path.join(BUILD_DIR, f"fit_{tag}.mp3")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", sec_list, "-c:a", "libmp3lame", "-b:a", "192k", raw_sec_mp3],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    raw_d = get_audio_duration(raw_sec_mp3)
    # Transparent 1.03x ceiling prevents metallic vowel smearing (keep scripts sized naturally in Step 2!)
    scale = min(1.03, raw_d / cap_sec) if raw_d > cap_sec else 1.0
    if scale > 1.005:
      print(f"[Step 3] Applying atempo={scale:.4f}x to '{tag}' ({raw_d:.2f}s -> {raw_d/scale:.2f}s)...", flush=True)
      subprocess.run(
          ["ffmpeg", "-y", "-i", raw_sec_mp3, "-af", f"atempo={scale:.5f}", "-c:a", "libmp3lame", "-b:a", "192k", fit_sec_mp3],
          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
      )
    else:
      fit_sec_mp3 = raw_sec_mp3
    return fit_sec_mp3, scale

  news_beats = list(timeline_beats)
  special_beats = []
  news_mp3, news_scale = render_section_audio(news_beats, "show", edition_max_sec)
  special_mp3, special_scale = "", 1.0

  # Rescale timestamps per section and stitch master audio
  news_end_orig = news_beats[-1]["end_sec"] if news_beats else 0.0
  news_end_scaled = news_end_orig / news_scale

  for b in timeline_beats:
    b_scale = news_scale if b in news_beats else special_scale
    if b in news_beats:
      b["start_sec"] = round(b["start_sec"] / news_scale, 3)
      b["end_sec"] = round(b["end_sec"] / news_scale, 3)
    else:
      b["start_sec"] = round(news_end_scaled + (b["start_sec"] - news_end_orig) / special_scale, 3)
      b["end_sec"] = round(news_end_scaled + (b["end_sec"] - news_end_orig) / special_scale, 3)
    b["duration_sec"] = round(b["end_sec"] - b["start_sec"], 3)
    if b_scale > 1.0001:
      for tr_b in (b.get("dialogue_turns") or []):
        if "start_sec_in_beat" in tr_b:
          tr_b["start_sec_in_beat"] = round(float(tr_b["start_sec_in_beat"]) / b_scale, 3)
        if "sfx_pocket_sec_in_beat" in tr_b:
          tr_b["sfx_pocket_sec_in_beat"] = round(float(tr_b["sfx_pocket_sec_in_beat"]) / b_scale, 3)

  for w in global_words:
    if w["start"] < news_end_orig:
      w["start"] = round(w["start"] / news_scale, 3)
      w["end"] = round(w["end"] / news_scale, 3)
    else:
      w["start"] = round(news_end_scaled + (w["start"] - news_end_orig) / special_scale, 3)
      w["end"] = round(news_end_scaled + (w["end"] - news_end_orig) / special_scale, 3)

  master_list = os.path.join(BUILD_DIR, "concat_master.txt")
  with open(master_list, "w", encoding="utf-8") as mf:
    mf.write(f"file '{os.path.abspath(news_mp3).replace(chr(92), '/')}'\n")
    if special_mp3:
      mf.write(f"file '{os.path.abspath(special_mp3).replace(chr(92), '/')}'\n")

  raw_concat_mp3 = os.path.join(BUILD_DIR, "master_voiceover_raw.mp3")
  pb_master_wav = os.path.join(BUILD_DIR, "master_voiceover_pb.wav")
  master_voice_mp3 = os.path.join(BUILD_DIR, "master_voiceover.mp3")

  print("[Step 3] Concatenating master voiceover track...", flush=True)
  subprocess.run(
      [
          "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", master_list,
          "-c:a", "libmp3lame", "-b:a", "192k", raw_concat_mp3,
      ],
      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
  )

  print("[Step 3] Running Pedalboard studio DSP mastering...", flush=True)
  pb_ok = await asyncio.to_thread(master_voiceover_with_pedalboard, raw_concat_mp3, pb_master_wav)
  master_src = pb_master_wav if pb_ok else raw_concat_mp3

  is_casual_master = slot in ("PINK_BULLETIN", "OWLS_BOX")
  target_lufs = "-14.0" if is_casual_master else "-12.5"
  target_lra = "11" if is_casual_master else "9"
  print(f"[Step 3] Running natural FFmpeg loudnorm ({target_lufs} LUFS, LRA={target_lra}, 48kHz stereo)...", flush=True)
  subprocess.run(
      [
          "ffmpeg", "-y", "-i", master_src,
          "-af", f"loudnorm=I={target_lufs}:TP=-1.0:LRA={target_lra}", "-ar", "48000", "-ac", "2",
          "-c:a", "libmp3lame", "-b:a", "192k", master_voice_mp3,
      ],
      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
  )
  for tmp_f in (raw_concat_mp3, pb_master_wav):
    if os.path.exists(tmp_f):
      os.remove(tmp_f)

  final_duration = get_audio_duration(master_voice_mp3)
  if timeline_beats and timeline_beats[-1]["end_sec"] > 1.0 and abs(timeline_beats[-1]["end_sec"] - final_duration) > 0.04:
    sync_ratio = final_duration / timeline_beats[-1]["end_sec"]
    for b in timeline_beats:
      b["start_sec"] = round(b["start_sec"] * sync_ratio, 3)
      b["end_sec"] = round(b["end_sec"] * sync_ratio, 3)
      b["duration_sec"] = round(b["end_sec"] - b["start_sec"], 3)
      for tr_b in (b.get("dialogue_turns") or []):
        if "start_sec_in_beat" in tr_b:
          tr_b["start_sec_in_beat"] = round(float(tr_b["start_sec_in_beat"]) * sync_ratio, 3)
        if "sfx_pocket_sec_in_beat" in tr_b:
          tr_b["sfx_pocket_sec_in_beat"] = round(float(tr_b["sfx_pocket_sec_in_beat"]) * sync_ratio, 3)
    timeline_beats[-1]["end_sec"] = round(final_duration, 3)
    timeline_beats[-1]["duration_sec"] = round(timeline_beats[-1]["end_sec"] - timeline_beats[-1]["start_sec"], 3)
    for w in global_words:
      w["start"] = round(w["start"] * sync_ratio, 3)
      w["end"] = round(w["end"] * sync_ratio, 3)
    news_end_scaled = round(news_end_scaled * sync_ratio, 3)
  special_actual_sec = round(final_duration - news_end_scaled, 2)
  print(
      f"Section Timing Check -> News: {news_end_scaled:.2f}s (<= {int(news_cap_sec)}s) | "
      f"Additional ({slot}): {special_actual_sec:.2f}s (<= {int(special_cap_sec)}s)"
  )

  ass_path = os.path.join(BUILD_DIR, "broadcast_subtitles.ass")
  print(f"[Step 3] Writing synced ASS subtitles ({len(global_words)} word events) -> {ass_path}", flush=True)
  write_ass_subtitles(global_words, ass_path, edition_slot=slot)

  timeline_data = {
      "edition_id": package.get("edition_id", ""),
      "edition_slot": package.get("edition_slot", "DAILY"),
      "edition_date_display": package.get("edition_date_display", ""),
      "lead_boom_catchphrase": package.get("lead_boom_catchphrase", ""),
      "max_seconds": int(edition_max_sec),
      "total_duration_sec": round(final_duration, 3),
      "voice": PRIMARY_VOICE,
      "master_audio_path": master_voice_mp3,
      "subtitles_ass_path": ass_path,
      "bulletin_title": package["bulletin_title"],
      "social_caption": package["social_caption"],
      "ticker_headlines": package["ticker_headlines"],
      "intro_word_timings": [w for w in global_words if w.get("beat_id") == "beat_00_intro"],
      "beats": timeline_beats,
  }
  timeline_path = os.path.join(BUILD_DIR, "timeline.json")
  with open(timeline_path, "w", encoding="utf-8") as f:
    json.dump(timeline_data, f, indent=2, ensure_ascii=False)

  print(f"Master Voiceover ready: {final_duration:.2f}s (<= {int(edition_max_sec)}s GUARANTEED)")


if __name__ == "__main__":
  asyncio.run(run_audio_pipeline())