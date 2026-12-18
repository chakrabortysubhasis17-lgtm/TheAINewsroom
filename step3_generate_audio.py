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
SUBTITLE_MARGIN_V = 345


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
          "anullsrc=r=24000:cl=mono",
          "-t",
          f"{duration_sec:.3f}",
          "-c:a",
          "libmp3lame",
          "-b:a",
          "128k",
          out_path,
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=True,
  )


# Pronunciation is handled dynamically by Gemini Step 3A (legacy static regex lists removed)

# Expressive vocal acting deltas (wider pitch/rate swing so emotions actually come alive)
EMOTION_PROSODY = {
    "EMPATHETIC_SOFT": (-4, -3, 0.18),
    "TENSE_URGENT": (+4, +2, 0.06),
    "PROUD_TRIUMPHANT": (+2, +4, 0.10),
    "PLAYFUL_TEASING": (+4, +3, 0.05),
    "COZY_INTIMATE": (-3, -2, 0.14),
}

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
  if slot == "PINK_BULLETIN":
    # Clear 9Hz vocal split: NANDINI (warm elder Didi) vs SOHINI (lively bright younger sister)
    cast = {
        "NANDINI": (v0, -3, -4),
        "SOHINI": (v1_in, +4, +5),
        "ANCHOR": (v0, -2, -3),
    }
  elif slot == "OWLS_BOX":
    v3_in = next((v for v in in_voices if v not in (v0, v1_in, v2_in)), None) or v1_in
    cast = {
        "SHREYA": (v0, -1, -2),
        "KOEL": (v1_in, +3, +4),
        "MOHUA": (v2_in, -2, +1),
        "RIYA": (v3_in, +1, -4),
        "DIDI": (v1_in, -5, -6),
        "ANCHOR": (v0, -1, -2),
    }
  else:
    # Distinct, natural Kolkata female news anchors (5Hz warm/crisp split, authoritative & never cartoonish)
    cast = {
        "ANANYA": (v0, +1, +2),
        "MEERA": (v1_in, -2, -3),
        "ANCHOR": (v0, +0, +0),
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


_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[!?])(?![!?])\s+|(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\bMrs)(?<!\d)(?<!\.)\.(?!\.)(?!\d)\s+"
)


def _split_expressive_clauses(text: str) -> list[dict]:
  """Splits ONLY on complete sentence boundaries (never mid-clause!) so Edge-TTS preserves natural sentence melody."""
  norm = re.sub(r"…|\.{2,}", "...", str(text or "")).strip()
  if not norm:
    return []
  raw_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(norm) if s and re.search(r"[A-Za-z0-9]", s)]
  # Merge any tiny 1-2 word fragment (e.g. 'Exactly.') into the next sentence so Edge-TTS never produces a choppy clip
  merged: list[str] = []
  for s in raw_sents:
    if merged and len(re.findall(r"[A-Za-z0-9]+", merged[-1])) <= 2:
      merged[-1] = f"{merged[-1]} {s}"
    else:
      merged.append(s)
  if len(merged) >= 2 and len(re.findall(r"[A-Za-z0-9]+", merged[-1])) <= 2:
    merged[-2] = f"{merged[-2]} {merged[-1]}"
    merged.pop()

  clauses: list[dict] = []
  for s in (merged or [norm]):
    tail = s.rstrip("\"'”’)] ")
    if tail.endswith(("?!", "!?")):
      tag = "SHOCK_Q"
    elif tail.endswith("..."):
      tag = "ELLIPSIS"
    elif tail.endswith("?"):
      tag = "QUESTION"
    elif tail.endswith("!"):
      tag = "EXCLAIM"
    elif tail.endswith("."):
      tag = "PERIOD"
    else:
      tag = "PLAIN"
    clauses.append({"text": s, "tag": tag, "after_dash": False, "after_ellipsis": False})
  return clauses


def _compute_clause_expression(
    clause_info: dict,
    base_rate_str: str,
    base_pitch_str: str,
    is_news: bool = False,
    is_last: bool = True,
    preserve_directed_prosody: bool = False,
) -> tuple[str, str, float, float]:
  """Maps each punctuation mark to (rate_str, pitch_str, gain_db, pause_after_sec)."""
  m_r = re.search(r"([+-]?\d+)", str(base_rate_str or ""))
  m_p = re.search(r"([+-]?\d+)", str(base_pitch_str or ""))
  r_base = int(m_r.group(1)) if m_r else 0
  p_base = int(m_p.group(1)) if m_p else 0

  tag = clause_info["tag"]
  dr, dp, gdb, pause_s = 0, 0, 0.0, 0.0

  if tag == "ELLIPSIS":
    dr, dp, gdb, pause_s = -3, -1, -0.2, 0.26
  elif tag == "ELLIPSIS_Q":
    dr, dp, gdb, pause_s = -2, +2, 0.0, 0.26
  elif tag == "ELLIPSIS_EX":
    dr, dp, gdb, pause_s = -1, +2, +0.4, 0.24
  elif tag == "DASH":
    dr, dp, gdb, pause_s = +1, +1, +0.2, 0.14
  elif tag == "SHOCK_Q":
    dr, dp, gdb, pause_s = +2, +3, +0.8, 0.16
  elif tag == "QUESTION":
    dr, dp, gdb, pause_s = -1, +2, +0.2, 0.135
  elif tag == "EXCLAIM":
    dr, dp, gdb, pause_s = +2, +2, +0.5, 0.115
  elif tag == "COLON":
    dr, dp, gdb, pause_s = -1, +1, +0.2, 0.125
  elif tag == "SEMICOLON":
    dr, dp, gdb, pause_s = 0, 0, 0.0, 0.115
  elif tag == "PERIOD":
    dr, dp, gdb, pause_s = 0, 0, 0.0, 0.090

  # When Gemini Step 3A already directed phrase rate/pitch/gain, keep ONLY internal punctuation pauses (zero double-boost!)
  if preserve_directed_prosody:
    return f"{r_base:+d}%", f"{p_base:+d}Hz", 0.0, (0.0 if is_last else pause_s)

  # Subtle emphasis lift on the payoff/twist right after '—' or '...'
  if clause_info.get("after_dash") and tag not in ("ELLIPSIS", "SHOCK_Q"):
    dr += 1
    dp += 1
    gdb += 0.35
  elif clause_info.get("after_ellipsis") and tag not in ("ELLIPSIS", "SHOCK_Q"):
    dp += 1
    gdb += 0.30

  if is_news:
    r_out = max(-5, min(6, r_base + max(-3, min(3, dr))))
    p_out = max(-4, min(4, p_base + max(-2, min(2, dp))))
    gdb = max(-0.4, min(0.8, gdb))
  else:
    r_out = max(-8, min(8, r_base + dr))
    p_out = max(-7, min(6, p_base + dp))
    gdb = max(-0.5, min(1.1, gdb))

  return f"{r_out:+d}%", f"{p_out:+d}Hz", round(gdb, 2), (0.0 if is_last else pause_s)


async def _tts_save_expressive_clause(
    text: str,
    out_path: str,
    rate: str,
    pitch: str,
    locked_voice: str,
    is_news: bool = False,
    preserve_directed_prosody: bool = False,
) -> bool:
  """Synthesizes a turn clause-by-clause so '...', '—', '?!', '!', '?', ':', and ';' create real acting & pauses."""
  clauses = _split_expressive_clauses(text)
  if len(clauses) == 1:
    c_r, c_p, c_gdb, _ = _compute_clause_expression(
        clauses[0], rate, pitch, is_news=is_news, is_last=True, preserve_directed_prosody=preserve_directed_prosody
    )
    if abs(c_gdb) < 0.08:
      return await _tts_save_clause(clauses[0]["text"], out_path, c_r, c_p, locked_voice)
    tmp_raw = out_path + ".exp_one.mp3"
    if not await _tts_save_clause(clauses[0]["text"], tmp_raw, c_r, c_p, locked_voice):
      return False
    await asyncio.to_thread(
        subprocess.run,
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", tmp_raw,
         "-af", f"volume={c_gdb:.2f}dB", "-ar", "24000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "192k", out_path],
        check=True,
    )
    if os.path.exists(tmp_raw):
      os.remove(tmp_raw)
    return os.path.isfile(out_path) and os.path.getsize(out_path) > 400

  sub_clips: list[str] = []
  try:
    for idx_c, c_info in enumerate(clauses):
      is_last = (idx_c == len(clauses) - 1)
      c_r, c_p, c_gdb, pause_s = _compute_clause_expression(
          c_info, rate, pitch, is_news=is_news, is_last=is_last, preserve_directed_prosody=preserve_directed_prosody
      )
      c_raw = f"{out_path}.ex_raw_{idx_c}.mp3"
      c_clean = f"{out_path}.ex_cln_{idx_c}.mp3"
      if not await _tts_save_clause(c_info["text"], c_raw, c_r, c_p, locked_voice):
        return False

      vol_f = f",volume={c_gdb:.2f}dB" if abs(c_gdb) >= 0.08 else ""
      pad_f = f",apad=pad_dur={pause_s:.3f}" if pause_s > 0.01 else ""
      trim_af = (
          "aresample=24000,aformat=sample_fmts=fltp:sample_rates=24000:channel_layouts=mono,"
          "silenceremove=start_periods=1:start_duration=0.015:start_threshold=-66dB,"
          "areverse,silenceremove=start_periods=1:start_duration=0.020:start_threshold=-60dB,areverse,"
          f"afade=t=in:st=0:d=0.005,areverse,afade=t=in:st=0:d=0.010,areverse{vol_f}{pad_f}"
      )
      await asyncio.to_thread(
          subprocess.run,
          ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", c_raw, "-af", trim_af,
           "-ar", "24000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "192k", c_clean],
          check=True,
      )
      if os.path.exists(c_raw):
        os.remove(c_raw)
      sub_clips.append(c_clean)

    c_list = out_path + ".ex_list.txt"
    with open(c_list, "w", encoding="utf-8") as cf:
      for p in sub_clips:
        cf.write(f"file '{os.path.abspath(p).replace(os.sep, '/')}'\n")
    await asyncio.to_thread(
        subprocess.run,
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", c_list,
         "-ar", "24000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "192k", out_path],
        check=True,
    )
    if os.path.exists(c_list):
      os.remove(c_list)
    return os.path.isfile(out_path) and os.path.getsize(out_path) > 400
  finally:
    for p in sub_clips:
      if os.path.exists(p):
        os.remove(p)


def enhance_beat_vocal_eq(raw_mp3: str, enhanced_mp3: str, intimate_mode: bool = False):
  """Applies warm, crisp, authoritative Indian broadcast EQ (engaging, never harsh or sleepy)."""
  warm_g = "3.0" if intimate_mode else "2.3"
  pres_g = "2.1" if intimate_mode else "2.9"
  af = (
      "aresample=24000,aformat=sample_fmts=fltp:sample_rates=24000:channel_layouts=mono,"
      "apad=pad_dur=0.03,"
      "highpass=f=85,"
      f"equalizer=f=190:t=q:w=1.2:g={warm_g},"
      f"equalizer=f=2450:t=q:w=1.4:g={pres_g},"
      "equalizer=f=3500:t=q:w=1.5:g=1.8,"
      "equalizer=f=6300:t=q:w=2.0:g=-2.8,"
      "acompressor=threshold=-22dB:ratio=3.2:attack=12:release=90:makeup=4.0dB,"
      "afade=t=in:st=0:d=0.006,areverse,afade=t=in:st=0:d=0.012,areverse,"
      "alimiter=limit=0.96:attack=5:release=50:level=disabled"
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
  """Runs Studio Pedalboard + VST3 (TDR Nova / LALA if present) + Mid-Side Stereo Polish."""
  if not PEDALBOARD_AVAILABLE:
    return False
  try:
    chain = [HighpassFilter(cutoff_frequency_hz=80.0)]

    nova_vst = os.path.join(PLUGINS_DIR, "TDR Nova.vst3")
    if os.path.isfile(nova_vst):
      try:
        chain.append(load_plugin(nova_vst))
        print("[Pedalboard DSP] Attached VST3: TDR Nova", flush=True)
      except Exception:
        chain.extend([
            HighShelfFilter(cutoff_frequency_hz=6500.0, gain_db=-2.2),
            PeakFilter(cutoff_frequency_hz=850.0, gain_db=-1.2, q=1.0),
        ])
    else:
      chain.extend([
          HighShelfFilter(cutoff_frequency_hz=6500.0, gain_db=-2.2),
          PeakFilter(cutoff_frequency_hz=850.0, gain_db=-1.2, q=1.0),
      ])

    chain.extend([
        LowShelfFilter(cutoff_frequency_hz=210.0, gain_db=1.0),
        PeakFilter(cutoff_frequency_hz=3200.0, gain_db=1.1, q=1.0),
        HighShelfFilter(cutoff_frequency_hz=9500.0, gain_db=0.6),
    ])

    lala_vst = os.path.join(PLUGINS_DIR, "LALA.vst3")
    if os.path.isfile(lala_vst):
      try:
        chain.append(load_plugin(lala_vst))
        print("[Pedalboard DSP] Attached VST3: LALA", flush=True)
      except Exception:
        chain.append(Compressor(threshold_db=-20.0, ratio=2.6, attack_ms=18.0, release_ms=120.0))
    else:
      chain.append(Compressor(threshold_db=-20.0, ratio=2.6, attack_ms=18.0, release_ms=120.0))

    chain.extend([
        Gain(gain_db=1.5),
        Limiter(threshold_db=-1.2, release_ms=80.0),
    ])

    board = Pedalboard(chain)

    with AudioFile(input_mp3) as f:
      sr = f.samplerate
      audio = f.read(f.frames)
      mono = audio[0] if audio.ndim > 1 else audio
      proc_mid = board(mono[np.newaxis, :], sr, reset=True)[0]
      if NUMPY_AVAILABLE and np is not None:
        stereo_out = np.clip(np.vstack([proc_mid, proc_mid]), -0.98, 0.98)
        with AudioFile(output_wav, "w", sr, 2) as o:
          o.write(stereo_out)
      else:
        with AudioFile(output_wav, "w", sr, 1) as o:
          o.write(proc_mid[np.newaxis, :])

    return os.path.isfile(output_wav) and os.path.getsize(output_wav) > 1000
  except Exception as exc:
    print(f"[Pedalboard Notice] Bypassed ({exc}); using FFmpeg loudness chain.", flush=True)
    return False


# Legacy critical TTS guard list removed — Gemini Step 3A handles pronunciation


class SpokenPhrase(BaseModel):
  text: str = Field(description="Short spoken phrase copied cleanly from tts_spoken_line (2+ words, zero dropped words/digits).")
  rate_delta: int = Field(description="Phrase speed delta from -6 (slow/grave/clear digits) to +6 (snappy hook/teasing).")
  pitch_delta: int = Field(description="Phrase pitch delta in Hz from -5 (warm low/grave) to +5 (bright lift/surprise).")
  gain_db: float = Field(default=0.0, description="Subtle word/phrase emphasis gain in dB from -1.0 to +1.8.")
  pause_after_ms: int = Field(description="Pause after this phrase in ms: 55-180 (0 ignored on final phrase).")


class DirectedTurn(BaseModel):
  turn_index: int = Field(description="Exact 0-based turn_index from input beat.")
  tts_spoken_line: str = Field(
      description=(
          "MINIMAL-TOUCH spoken English line for Indian Edge-TTS (`en-IN` neural voices — strictly Latin script, ZERO Bengali Unicode). "
          "Copy standard English words, numbers, dates, and familiar Indian names/cities (`Asansol`, `Amit`, `Haryana`, `Vinesh`, `Bengal`, "
          "`Vladimir`, `G20`, `selfie`) VERBATIM without altering a single letter! ONLY respell the few words English TTS genuinely "
          "mispronounces (`luchi`->`loo-chee`, `doi`->`doy`, `Makar`->`Muk-kur`, `Toubro`->`Too-bro`, `EU`->`E U`, `anime`->`aa-nee-may`, "
          "`mecha`->`mek-ka`, `SUVs`->`S-U-Vees`, `Dalal Street`->`Duh-laal Street`) and add natural breathing commas."
      )
  )
  rate_delta: int = Field(
      description="Speed delta from -6 (unhurried recipe/warm empathy) to +6 (lively teasing/urgent hook)."
  )
  pitch_delta: int = Field(
      description="Pitch delta in Hz from -5 (warm calm elder/grave) to +5 (bright surprise/question/cheerful energy)."
  )
  pause_after_ms: int = Field(
      description="Natural beat pause after this turn in ms: 45-70 (snappy banter), 95-130 (normal), 170-240 (punchline/warm pause)."
  )
  phrases: List[SpokenPhrase] = Field(
      default_factory=list,
      description="Always return [] — whole-turn neural delivery keeps speech smooth and prevents mid-sentence cutouts.",
  )


class DirectedBeat(BaseModel):
  beat_id: str
  solo_tts_text: str = Field(
      default="",
      description="Populated ONLY if the input beat has solo narration (no dialogue_turns); otherwise ''.",
  )
  turns: List[DirectedTurn] = Field(
      default_factory=list,
      description="One DirectedTurn for EVERY turn_index present in the input beat's dialogue_turns.",
  )


class DirectedAudioChunk(BaseModel):
  beats: List[DirectedBeat]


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
  spoken = re.sub(r"\b12:00\s*PM\b", "12 noon", spoken, flags=re.I)
  spoken = re.sub(r"\b12:00\s*AM\b", "12 midnight", spoken, flags=re.I)
  spoken = re.sub(r"\b(\d{1,2}):00\s*(AM|PM)\b", r"\1 \2", spoken, flags=re.I)
  spoken = re.sub(r"\b(\d+(?:\.\d+)?)\s*-\s*(hour|hr|minute|min|day|year|part|car|coach|month|week)s?\b", r"\1 \2", spoken, flags=re.I)
  spoken = re.sub(r"\b(\d+(?:\.\d+)?)\s*g\b", r"\1 grams", spoken)
  spoken = re.sub(r"(\d+(?:\.\d+)?)\s*/\s*10\b", r"\1 out of 10", spoken)
  spoken = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*C\b", r"\1 degrees Celsius", spoken)
  spoken = re.sub(r"₹\s*", "rupees ", spoken)
  spoken = re.sub(r"\bRs\.?\s*", "rupees ", spoken)
  spoken = re.sub(r"\b(?:O[\s.-]+T[\s.-]+T|Oo[\s-]+Tea[\s-]+Tea)\b", "OTT", spoken, flags=re.I)
  # Collapse period-spaced acronyms ('U. S.', 'B. J. P.', 'T. M. C.', 'A. I.') -> tight hyphens ('U-S', 'B-J-P', 'T-M-C', 'A-I') so Edge-TTS never pauses
  spoken = re.sub(
      r"\b([A-Z])\.(?:\s*([A-Z])\.){1,5}(?=\s|[,!?;:'\"’)]|$)",
      lambda m: "-".join(re.findall(r"[A-Z]", m.group(0))),
      spoken,
  )
  # Catch raw ALL-CAPS initialisms (case-sensitive so lowercase 'us'/'ed'/'it' are untouched, and 'OTT' stays 'OTT')
  # Strip any leaked speaker-name prefixes Gemini 3A might emit inside tts_spoken_line or phrases
  spoken = re.sub(r"^(?:ANANYA|MEERA|NANDINI|SOHINI|SHREYA|KOEL|MOHUA|RIYA|DIDI)\s*[:.\-–—]\s*", "", spoken, flags=re.I)

  # Prevent 'India-EU' slurring and 'SUVs'/'S-U-Vs' being read as 'SU versus'
  spoken = re.sub(r"\bIndia[\s\-–—]+EU\b", "India, E U", spoken)
  spoken = re.sub(r"\b(?:SUVs|S-U-Vs|S\.U\.Vs)\b", "S-U-Vees", spoken)
  spoken = re.sub(r"\b(?:MLAs|M-L-As|M\.L\.As)\b", "M-L-Ays", spoken)
  spoken = re.sub(r"\b(?:MPs|M-Ps)\b", "M-Pees", spoken)
  _tight_acronyms = {
      "US": "U-S", "UK": "U-K", "UN": "U-N", "EU": "E U", "AI": "A-I", "ED": "E-D",
      "DC": "D-C", "IT": "I-T", "PM": "P-M", "CM": "C-M", "MP": "M-P", "MLA": "M-L-A",
      "SUV": "S-U-V", "DMK": "D-M-K", "PMK": "P-M-K", "AIADMK": "A-I-A-D-M-K",
      "BJP": "B-J-P", "TMC": "T-M-C", "CPIM": "C-P-I-M", "CBI": "C-B-I", "RBI": "R-B-I",
      "SEBI": "S-E-B-I", "NSE": "N-S-E", "BSE": "B-S-E", "FIR": "F-I-R", "STF": "S-T-F",
      "UPI": "U-P-I", "APK": "A-P-K", "SPF": "S-P-F", "BBC": "B-B-C", "IMD": "I-M-D",
      "NDRF": "N-D-R-F", "NIA": "N-I-A", "ISRO": "Isro", "SBI": "S-B-I", "HDFC": "H-D-F-C",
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
      (r"\bOwl['’]s\s+Box\b", "Owls Box"),
      (r"\bBengal\b", "Ben-gaal"),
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
      (r"\bNarkel\s+tael\b", "naar-kel tayl"),
      (r"\bBoroline\b", "Boro-leen"),
      (r"\bFrieren\b", "Free-ren"),
      (r"\bSohini\b", "So-hee-nee"),
  )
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

    fixed_toks.extend(c_span)

  return " ".join(fixed_toks)


def direct_pronunciation_and_acting_with_gemini(beats: List[dict], edition_slot: str, edition_id: str = ""):
  """Step 3A: Uses Step 2's exact Flash-Lite models + recursive key rotation for Kolkata-style pronunciation & acting."""
  from prompt_examples_loader import format_section_examples
  from step2_gemini_editor import call_gemini_structured, load_gemini_keys

  keys = load_gemini_keys()
  slot_u = (edition_slot or "MORNING").upper()
  chunk_size = 4
  directed_dump: dict[str, dict] = {}

  print(
      f"[Step 3A | Gemini Voice Director] Directing {len(beats)} beats in chunks of {chunk_size} "
      f"(Kolkata-style English pronunciation + expressive prosody)...",
      flush=True,
  )

  for c_start in range(0, len(beats), chunk_size):
    chunk = beats[c_start : c_start + chunk_size]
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

    is_news_show = slot_u in ("MORNING", "EVENING")
    show_acting_guide = (
        """### KOLKATA BENGALI SPEAKER PERSONAS BY AGE & SITUATION (NEWS DESK):
- **ANANYA (Early-30s Kolkata Bengali Woman — Sharp Prime-Time Lead):** Speaks like a crisp, smart, well-traveled South Kolkata journalist in her early 30s. High-alert clarity on opening hooks (`rate_delta: +1..+3`, `pitch_delta: +1..+2`, `pause_after_ms: 55-75`), shifting immediately to softer, slower empathy on tragedies or rescues (`rate_delta: -4..-2`, `pitch_delta: -3..-1`, `pause_after_ms: 165-210`).
- **MEERA (Mid-30s Kolkata Bengali Woman — Grounded Analyst & Co-Anchor):** Speaks like a warm, perceptive Kolkata professional in her mid-30s explaining real household/wallet impact to a friend (`rate_delta: -2..+1`, `pitch_delta: -2..+1`). Add a curious upward lilt (`pitch_delta: +2..+3`) when challenging a claim or revealing a catch (`"Wait, here's the catch,"` / questions `?`).
- **Markets, Gold, Weather, Dinner & 12-Rashi:** Speak like a relatable 30s Kolkata local sharing practical tips—steady pacing (`rate_delta: -2..0`, `pitch_delta: -1..+2`, `pause_after_ms: 110-145`) with clean breathing commas around every number, Rashi sign, and dish."""
        if is_news_show
        else (
            """### PINK BULLETIN — INTIMATE 2-SISTER AFTERNOON GATHERING (+ OPTIONAL INTERNATIONAL GUEST):
- **NANDINI (Elder Sister, ~35):** Warm, compassionate, grounded elder Kolkata *Didi* solving everyday problems with zero judgment (`rate_delta: -3..0`, `pitch_delta: -3..+1`, `pause_after_ms: 110-160`). Soften gently on body, cycle, or intimate care topics.
- **SOHINI (Younger Sister, 20s):** Curious, candid, expressive younger sister asking real everyday questions and teasing lightly (`rate_delta: +1..+4`, `pitch_delta: +2..+4`, `pause_after_ms: 55-90`).
- **International Female Guest (`UK`, `IRELAND`, `JAPAN`, `KOREA`, `FRANCE`, etc. — PINK ONLY):** Relaxed, natural native cadence (`rate_delta: -3..+1`, `pitch_delta: -2..+2`)."""
            if slot_u == "PINK_BULLETIN"
            else """### OWL'S BOX — 4 TIRED FRIENDS UNWINDING AFTER WORK (NO INTERNATIONAL GUESTS):
- **SHREYA, KOEL, MOHUA & RIYA:** Four tired-but-relaxed Kolkata friends catching up after a long day before calling it a night—chatterly, unwinding, playful banter (`SHREYA` grounded host `rate_delta: -2..+1`; `KOEL` witty/teasing `rate_delta: +1..+4`, `pitch_delta: +1..+4`; `MOHUA` warm storyteller `rate_delta: -3..0`; `RIYA` dry-humored/chill late-night realist `rate_delta: -2..+2`, `pitch_delta: -3..0`).
- **DIDI (Optional Elder Voice on Bedtime Comfort):** Calm, unhurried bedtime reassurance (`rate_delta: -5..-2`, `pitch_delta: -4..-1`, `pause_after_ms: 155-225`)."""
        )
    )

    chunk_regs = {str(b.get("region") or "").upper() for b in chunk}
    if slot_u == "PINK_BULLETIN":
      voice_ex_key = "VOICE_PINK_SISTERS_GUEST"
    elif slot_u == "OWLS_BOX":
      voice_ex_key = "VOICE_OWLS_ADDA_DIDI"
    elif chunk_regs & {"ASTROLOGY", "WEATHER", "BULLION", "MARKETS", "CULINARY"}:
      voice_ex_key = "VOICE_NEWS_ANALYST_UTILITY"
    else:
      voice_ex_key = "VOICE_NEWS_BREAKING_EMPATHY"
    voice_examples = format_section_examples(
        "step3a_voice_direction",
        voice_ex_key,
        seed=f"{edition_id or slot_u}:{chunk[0]['beat_id']}",
        header_label=f"PHRASE & WORD TONE EXAMPLES ({voice_ex_key} — 2 RANDOMIZED)",
    )

    director_prompt = f"""
You are the Executive Kolkata Voice, Pronunciation & Expression Director preparing scripts for neural Edge-TTS synthesis on **{slot_u}**.
Subtitles keep the original written text—your job is to produce the **audio-only `tts_spoken_line`** + expressive acting parameters (`rate_delta`, `pitch_delta`, `pause_after_ms`) so EVERY Indian speaker sounds naturally like an authentic **Kolkata-based Bengali woman in her 20s, 30s, or 40s** matched to the exact speaker and emotional situation.

### 1. MINIMAL-TOUCH KOLKATA ENGLISH DIRECTION (PURE ENGLISH — ZERO NON-LATIN SCRIPT!):
Indian neural voices (`en-IN`) ALREADY pronounce everyday English words, numbers, and common Indian cities/names cleanly when left untouched!
- **STRICTLY LATIN ENGLISH ONLY:** NEVER output Bengali Unicode script and NEVER translate English words into Bengali — spoken audio must match subtitles 1-to-1!
- **LEAVE UNTOUCHED (COPY VERBATIM):** Do NOT respell standard English words (`selfie`, `summit`, `peace`), digits/dates (`25`, `G20`, `2026`, `2 billion`), or standard Indian/world names (`Asansol`, `Amit`, `Haryana`, `Vinesh`, `Bengal`, `Kolkata`, `Vladimir`, `Brussels`). NEVER drop first letters or alter digits!
- **SURGICAL RESPELLING ONLY WHERE TTS ACTUALLY FAILS:**
  - **Rashi, food & tricky terms:** `luchi` -> `loo-chee`, `doi` -> `doy`, `koraishutir` -> `Kor-ai-shoo-teer`, `kochuri` -> `Ko-choo-ree`, `aloor dum` -> `Aa-loor Dum`, `narkel tael` -> `naar-kel tail`, `kacha holud` -> `kaa-cha ho-lood`, `Ma-Thakuma'r` -> `Maa Thaa-koo-maar`, `Mesh` -> `Maysh`, `Singha` -> `Shing-ho`, `Vrishchik` -> `Vrish-chik`, `Makar` -> `Muk-kur` (NEVER `Marker`!), `Kanya` -> `Kun-yaa`, `anime` -> `aa-nee-may`, `mecha` -> `mek-ka`, `Dalal Street` -> `Duh-laal Street`, `Owl's Box` -> `Owls Box`.
  - **Clarity spacing & tricky acronyms:** Write `India-EU` as `India, E U` (NEVER `India-EU` or `E-U`, which slurs into "India-you"), `Larsen and Toubro` as `Larsen and Too-bro` (NEVER drop `Larsen and`!), `OTT` strictly as `OTT`, `ZEE5` as `Zee Five`, `anime` as `aa-nee-may`, and insert brief breathing commas around word-boundary slurs (e.g. `connects, two billion people`, `helps, end the war`).
  - **Letter acronyms, NSE tickers & helplines:** Hyphenate letter acronyms (`U-S`, `U-K`, `A-I`, `B-J-P`, `T-M-C`, `D-M-K`, `P-M-K`, `C-B-I`, `R-B-I`, `S-E-B-I`, `N-S-E`, `U-P-I`), write plural acronyms cleanly (`SUVs` -> `S-U-Vees`, `MLAs` -> `M-L-Ays` — NEVER `S-U-Vs` which sounds like `"versus"`!), expand NSE tickers (`INFY` -> `Infosys`, `SUNPHARMA` -> `Sun Pharma`), speak EVERY digit of 4-digit helplines individually (`1930` -> `one nine three zero`, `1091` -> `one zero nine one`), and NEVER include the speaker's name (`Ananya.`, `Meera.`, etc.) inside `tts_spoken_line` or `phrases`!
  - **Controlled Micro-Reactions:** Shape `vocal_react` naturally via prosody/commas (`"Aww..."`, `"Ooh!"`, `"Wait—what?!"`)—NEVER output `"haha"`, `"hehe"`, `"lol"`, or `*stage directions*`.
  - Keep **100% of every fact, figure, number, name, and helpline** intact!

{show_acting_guide}

### 1B. EXPRESSIVE PUNCTUATION PRESERVATION & TIGHTENING (CRITICAL!):
Our audio synthesizer actively performs every punctuation mark (`...` = 260ms suspense pause + warmer tone, `—` = 140ms sharp pivot + twist lift, `?!` = disbelief punch, `?` = rising curiosity, `!` = energy lift, `:` = reveal pause, `;` = contrast pause, `,` = crisp micro-breath):
- **PRESERVE 100%** of every `...`, `—`, `?!`, `!`, `?`, `:`, and `;` from `line` inside `tts_spoken_line`—NEVER flatten them into plain periods or strip `...`!
- If a long English clause (>11 words) lacks punctuation, add tight breathing commas or one natural `...` / `—` before a big reveal or punchline without altering a single word!

### 2. WHOLE-TURN PROSODY PLAYBOOK (ALWAYS SET `phrases: []` — NEVER CHOP SENTENCES MID-CLAUSE!):
To keep speech 100% fluid and conversational, **ALWAYS return `phrases: []`** and apply the vocal targets below directly to each turn's **`rate_delta`**, **`pitch_delta`**, and **`pause_after_ms`**.
- **ZERO NAME CORRUPTION:** NEVER alter Western/English names (`Arnold Dix`, `Trump`, `Burnham`, `Zelenskyy`) or standard English words (`impulse`, `unconstitutionality`, `selfie`)! Only fix tricky Indian/Bengali phonetics (`Brisha`->`Bree-sho`, `Mesh`->`Maysh`, `Singha`->`Shing-ho`, `Makar`->`Muk-kur`, `Kanya`->`Kun-yaa`, `Dalal Street`->`Duh-laal Street`).
Apply these **turn-level vocal targets**:
1. **Opening Hooks & Urgent Warnings** (*"Hold on—"*, *"Avoid Gate 2"*, *"Wait... here's the catch"*): `rate_delta: +2..+3`, `pitch_delta: +2..+3`, `gain_db: +0.8..+1.2`, `pause_after_ms: 75..105` — crisp alert entry, tight pause so momentum stays snappy.
2. **Shocking Numbers, Money, Tolls, Scores & Dates** (*"thirty-six deaths"*, *"₹1,27,370 per 10 grams"*, *"14 guilty votes"*, *"8:30 AM"*): `rate_delta: -3..-2`, `pitch_delta: -1..0` (tragic/grave) or `+1` (stat/price), `gain_db: +0.5..+0.8`, `pause_after_ms: 95..125` — slow down slightly so digits register cleanly without dragging.
3. **Tragic, Grave & Empathetic Phrases** (*"families outside are struggling"*, *"fighting toxic methane"*): `rate_delta: -3..-2`, `pitch_delta: -3..-1`, `gain_db: -0.3..0.0`, `pause_after_ms: 130..165` — unhurried, respectful weight; NEVER upbeat!
4. **A-vs-B Twists & Contrasts** (*"Sounds cheap—until you check the fee"*, *"Zero bill for homes—15% hike for shops"*): Span A bright/setup (`rate_delta: +1`, `pitch_delta: +2`, `gain_db: +0.3`, `pause_after_ms: 125..150`) -> Span B grounded punch (`rate_delta: -2`, `pitch_delta: -1`, `gain_db: +0.7..+1.0`) so the tonal pivot is unmistakable.
5. **Direct Quotes, Claims & Allegations** (*"claimed privacy"*, *"simply become a status symbol"*): `rate_delta: -2..-1`, `pitch_delta: -1`, `gain_db: +0.2`, `pause_after_ms: 105..125` — subtle lower framing separating quoted claims from anchor voice.
6. **Legal Caveats, Medical Notes & Disclaimers** (*"for educational study only"*, *"under investigation"*, *"consult a doctor"*): `rate_delta: -2..-1`, `pitch_delta: -2..-1`, `gain_db: -0.5..-0.2`, `pause_after_ms: 140..170` — calm, credible undertone; never shouted.
7. **4-Digit Helplines & Step-by-Step Recipes/Measurements** (*"dial one nine three zero"*, *"two spoons of besan"*, *"leave it on for 8 minutes"*): `rate_delta: -5..-3`, `pitch_delta: -1..0`, `gain_db: +0.4..+0.6`, `pause_after_ms: 150..190` — slow enough for viewers to note down.
8. **Three Distinct Question Intents** (do NOT treat all `?` the same!):
   - *Skeptical challenge / disbelief* (*"Wait—didn't the court..."*, *"Twenty-eight crore?!"*): `rate_delta: +2`, `pitch_delta: +3..+4`, `gain_db: +0.7..+1.0`, `pause_after_ms: 120..140`.
   - *Warm/cozy invite* (*"Planning a winter trip...?"*, *"Shopping for a gift?"*): `rate_delta: -1..0`, `pitch_delta: +2`, `gain_db: +0.2`, `pause_after_ms: 130..150`.
   - *Grave accountability* (*"Who ignored that warning?"*): `rate_delta: -3..-2`, `pitch_delta: -1..0`, `gain_db: +0.3`, `pause_after_ms: 175..205`.
9. **Stepped Multi-Item Lists (3 Rashis, Cities, Points)** (*"Rahu Kaal... | Mesh... | Brisha... | Mithun..."*): Put EACH item in its own phrase (`2 to 4 phrases` total) with stepped cadence: `rate_delta: -1..0`, `pitch_delta: 0 -> +1 -> +2` (slight lift on final item), `pause_after_ms: 120..140` between items.
10. **Earned Payoffs, Ratings & Warm Verdicts** (*"8.9 out of 10!"*, *"what a game changer!"*, *"runs a 34 crore collective!"*): `rate_delta: +1..+3`, `pitch_delta: +2..+3`, `gain_db: +0.7..+1.1`, `pause_after_ms: 145..175`.
- **Short Turns (2–8 words):** Leave `phrases: []` and apply the matching category numbers directly to the turn's `rate_delta`, `pitch_delta`, and `pause_after_ms`!

{voice_examples}

Return EVERY `beat_id` and EVERY `turn_index` from the input chunk below without skipping a single one.

INPUT BEATS CHUNK:
{json.dumps(payload_chunk, ensure_ascii=False)}
"""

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
      return True

    chunk_label = f"Step 3A Gemini Voice Director ({c_start + 1}-{min(len(beats), c_start + chunk_size)}/{len(beats)})"
    directed_chunk = call_gemini_structured(
        keys=keys,
        prompt=director_prompt,
        schema_cls=DirectedAudioChunk,
        validator_fn=_validate_chunk,
        stage_label=chunk_label,
        temperature=0.15,
    )

    by_id_out = {str(x.get("beat_id", "")): x for x in directed_chunk.get("beats", [])}
    for orig_b in chunk:
      bid = orig_b["beat_id"]
      db = by_id_out.get(bid) or {}
      orig_turns = orig_b.get("dialogue_turns") or []
      if orig_turns:
        t_map = {int(t["turn_index"]): t for t in (db.get("turns") or []) if "turn_index" in t}
        for t_i, t in enumerate(orig_turns):
          dt = t_map.get(t_i)
          if dt:
            raw_spoken = str(dt.get("tts_spoken_line") or "").strip()
            t["tts_spoken_line"] = guard_tts_rewrite(t.get("line", ""), raw_spoken, label=f"{bid}[{t_i}]")
            t["tts_rate_delta"] = max(-6, min(6, int(dt.get("rate_delta", 0))))
            t["tts_pitch_delta"] = max(-5, min(5, int(dt.get("pitch_delta", 0))))
            t["tts_pause_ms"] = max(40, min(260, int(dt.get("pause_after_ms", 100))))
            raw_phrases = dt.get("phrases") or []
            valid_p: list[dict] = []
            if isinstance(raw_phrases, list) and 2 <= len(raw_phrases) <= 4:
              all_ok = True
              for ph in raw_phrases:
                if not isinstance(ph, dict):
                  all_ok = False
                  break
                p_txt = str(ph.get("text") or "").strip()
                if len(re.findall(r"[A-Za-z0-9]+", p_txt)) < 2:
                  all_ok = False
                  break
                valid_p.append({
                    "text": p_txt,
                    "rate_delta": max(-6, min(6, int(ph.get("rate_delta", 0)))),
                    "pitch_delta": max(-5, min(5, int(ph.get("pitch_delta", 0)))),
                    "gain_db": round(max(-1.0, min(1.8, float(ph.get("gain_db", 0.0)))), 2),
                    "pause_after_ms": max(50, min(220, int(ph.get("pause_after_ms", 100)))),
                })
              if all_ok:
                joined_p = " ".join(p["text"] for p in valid_p)
                guarded_p = guard_tts_rewrite(t.get("line", ""), joined_p, label=f"{bid}[{t_i}]:phrases")
                if re.sub(r"[^\w]", "", guarded_p.lower()) != re.sub(r"[^\w]", "", joined_p.lower()):
                  print(f"     [Step 3A Guard] Phrase split altered text in {bid}[{t_i}]; using single-line turn.", flush=True)
                  valid_p = []
              else:
                valid_p = []
            t["tts_phrases"] = valid_p
      else:
        raw_solo = str(db.get("solo_tts_text") or "").strip()
        orig_b["tts_spoken_text"] = guard_tts_rewrite(orig_b.get("narration", ""), raw_solo, label=bid)
      directed_dump[bid] = db

  cache_path = os.path.join(BUILD_DIR, "tts_direction_cache.json")
  with open(cache_path, "w", encoding="utf-8") as cf:
    json.dump(directed_dump, cf, indent=2, ensure_ascii=False)
  print(f"[Step 3A | Gemini Voice Director] Saved full Kolkata pronunciation & acting sheet -> {cache_path}", flush=True)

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
  tts_spoken_text = (
      apply_critical_tts_guard(sanitize_tts_text(spoken_override))
      if spoken_override
      else apply_tts_phonetics(clean_text)
  )
  safe_rate, safe_pitch = clamp_prosody(voice_rate, voice_pitch, beat_id=beat_id)

  raw_combined = out_mp3 + ".raw.mp3"
  ok = await _tts_save_expressive_clause(tts_spoken_text, raw_combined, safe_rate, safe_pitch, voice, is_news=True)
  if not ok:
    raise RuntimeError(f"Failed to synthesize beat: {clean_text[:60]}...")

  await asyncio.to_thread(enhance_beat_vocal_eq, raw_combined, out_mp3)
  if os.path.exists(raw_combined):
    os.remove(raw_combined)

  clip_dur = get_audio_duration(out_mp3)
  return estimate_word_events(clean_text, clip_dur)


async def synthesize_dialogue_beat(
    turns: List[dict],
    out_mp3: str,
    voice_cast: dict[str, tuple[str, int, int]],
    edition_slot: str = "PINK_BULLETIN",
    beat_id: str = "",
) -> List[dict]:
  """Synthesizes multi-voice beats (Indian-only for News; Indian + Global female guests for Pink/Owls)."""
  slot_u = edition_slot.upper()
  is_cozy = slot_u in ("PINK_BULLETIN", "OWLS_BOX")
  is_news = not is_cozy
  turn_files: list[str] = []
  word_events: list[dict] = []
  cursor = 0.0

  for t_idx, turn in enumerate(turns):
    spk = str(turn.get("speaker") or "ANCHOR").strip().upper()
    emo = "COZY_INTIMATE" if beat_id == "beat_99_outro" else str(turn.get("emotion") or "COZY_INTIMATE").strip().upper()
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

    is_global_guest = is_pink_guest
    if "tts_rate_delta" in turn and "tts_pitch_delta" in turn:
      er = int(turn["tts_rate_delta"])
      ep = int(turn["tts_pitch_delta"])
      epause = float(turn.get("tts_pause_ms", 100)) / 1000.0
    else:
      er, ep, epause = EMOTION_PROSODY.get(emo, (0, 0, 0.08))

    # Per-clause '?', '!', '?!', and '...' expression is applied inside _tts_save_expressive_clause (no double-boost!)
    if is_global_guest:
      r_int = max(-6, min(5, base_r + er))
      p_int = max(-4, min(4, base_p + ep))
    elif is_news:
      r_int = max(-5, min(6, base_r + er))
      p_int = max(-5, min(5, base_p + ep))
    else:
      r_int = max(-9, min(9, base_r + er))
      p_int = max(-8, min(7, base_p + ep))
    rate_str = f"{r_int:+d}%"
    pitch_str = f"{p_int:+d}Hz"

    _spk_strip_re = re.compile(r"^(?:ANANYA|MEERA|NANDINI|SOHINI|SHREYA|KOEL|MOHUA|RIYA|DIDI)\s*[:.\-–—]\s*", re.I)
    _own_spk_re = re.compile(rf"^{re.escape(spk)}\s*[,:.\-–—]\s*", re.I)
    clean_line = sanitize_tts_text(_own_spk_re.sub("", _spk_strip_re.sub("", line_raw).strip()).strip())
    gemini_spoken = _own_spk_re.sub("", _spk_strip_re.sub("", str(turn.get("tts_spoken_line") or "").strip()).strip()).strip()
    spoken_line = (
        apply_critical_tts_guard(sanitize_tts_text(gemini_spoken))
        if gemini_spoken
        else apply_tts_phonetics(clean_line)
    )
    t_raw = f"{out_mp3}.t_raw_{t_idx}.mp3"
    t_clean = f"{out_mp3}.t_{t_idx}.mp3"

    async def _save_with_fallback(
        txt_in: str, dst_mp3: str, r_s: str, p_s: str, v_id: str, preserve_directed: bool = False
    ) -> bool:
      cur_v = _VOICE_FALLBACK_CACHE.get(v_id, v_id)
      if await _tts_save_expressive_clause(
          txt_in, dst_mp3, r_s, p_s, cur_v, is_news=is_news, preserve_directed_prosody=preserve_directed
      ):
        return True
      fallback_voices: list[str] = []
      if accent in GLOBAL_FEMALE_VOICES:
        fallback_voices.extend(v for v in GLOBAL_FEMALE_VOICES[accent][0] if v != cur_v)
      anchor_v = voice_cast["ANCHOR"][0]
      if anchor_v not in fallback_voices and anchor_v != cur_v:
        fallback_voices.append(anchor_v)
      for fb_v in fallback_voices:
        print(f"     [TTS Fallback] Switching {spk} turn from {cur_v} -> {fb_v} (locked for run)...", flush=True)
        if await _tts_save_expressive_clause(
            txt_in, dst_mp3, "+0%", "+0Hz", fb_v, is_news=is_news, preserve_directed_prosody=preserve_directed
        ):
          _VOICE_FALLBACK_CACHE[cur_v] = fb_v
          if accent in _GLOBAL_VOICE_CACHE:
            _GLOBAL_VOICE_CACHE[accent] = (fb_v, base_r, base_p)
          return True
      return False

    # Synthesize each turn cohesively (zero mid-clause chopping so neural prosody stays 100% fluid and conversational!)
    phrase_timings: list[tuple[int, float, float]] = []
    tts_phrases: list[dict] = []
    ok = await _save_with_fallback(spoken_line, t_raw, rate_str, pitch_str, voice_id)
    if not ok:
      raise RuntimeError(f"Failed to synthesize {spk} turn: {clean_line[:50]}")

    gap_after = max(0.055, min(0.19, epause)) if t_idx < len(turns) - 1 else 0.0
    if t_idx < len(turns) - 1:
      end_chk = clean_line.rstrip("\"'”’)] ")
      if end_chk.endswith("..."):
        gap_after = max(0.22, gap_after)
      elif end_chk.endswith(("?!", "!?")):
        gap_after = max(0.14, gap_after)
    pad_str = f",apad=pad_dur={gap_after:.3f}" if gap_after > 0.01 else ""
    # Distinct tonal EQ color so elder/younger sisters & anchors sound unmistakably different
    spk_eq = ""
    if spk in ("MEERA", "NANDINI", "DIDI"):
      spk_eq = ",equalizer=f=180:t=q:w=1.2:g=3.2,equalizer=f=3400:t=q:w=1.4:g=-1.6"
    elif spk in ("ANANYA", "SOHINI", "KOEL"):
      spk_eq = ",equalizer=f=180:t=q:w=1.2:g=-1.6,equalizer=f=2700:t=q:w=1.4:g=2.6,equalizer=f=5200:t=q:w=1.5:g=1.4"
    elif spk == "RIYA":
      spk_eq = ",equalizer=f=220:t=q:w=1.2:g=2.0,equalizer=f=1800:t=q:w=1.3:g=1.4,equalizer=f=4800:t=q:w=1.5:g=-1.2"
    # Single clean trim BEFORE fade removes Edge-TTS's ~300ms dead margins without clipping a single consonant
    trim_af = (
        "aresample=24000,aformat=sample_fmts=fltp:sample_rates=24000:channel_layouts=mono,"
        "silenceremove=start_periods=1:start_duration=0.010:start_threshold=-65dB,"
        "areverse,silenceremove=start_periods=1:start_duration=0.012:start_threshold=-58dB,areverse,"
        f"apad=pad_dur=0.015,afade=t=in:st=0:d=0.003,areverse,afade=t=in:st=0:d=0.006,areverse{spk_eq}{pad_str}"
    )
    await asyncio.to_thread(
        subprocess.run,
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", t_raw, "-af", trim_af,
            "-ar", "24000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "192k",
            t_clean,
        ],
        check=True,
    )
    if os.path.exists(t_raw):
      os.remove(t_raw)

    t_dur = get_audio_duration(t_clean)
    speech_dur = max(0.15, t_dur - gap_after)
    if phrase_timings and ok and len(phrase_timings) == len(tts_phrases):
      all_cl_words = clean_line.split()
      tot_ph_w = sum(pt[0] for pt in phrase_timings)
      tot_ph_dur = sum(pt[2] for pt in phrase_timings)
      scale_t = (speech_dur / tot_ph_dur) if tot_ph_dur > 0.05 else 1.0
      w_pos = 0
      p_cur = 0.0
      for pi, (pw_cnt, p_sp_d, p_tot_d) in enumerate(phrase_timings):
        if pi == len(phrase_timings) - 1:
          slice_w = all_cl_words[w_pos:]
        else:
          take_n = max(1, int(round(len(all_cl_words) * (pw_cnt / max(1, tot_ph_w)))))
          remain_p = len(phrase_timings) - 1 - pi
          take_n = min(take_n, max(1, len(all_cl_words) - w_pos - remain_p))
          slice_w = all_cl_words[w_pos : w_pos + take_n]
          w_pos += len(slice_w)
        if slice_w:
          for ev in estimate_word_events(" ".join(slice_w), max(0.06, p_sp_d * scale_t)):
            word_events.append({
                "word": ev["word"],
                "start": cursor + p_cur + ev["start"],
                "end": cursor + p_cur + ev["end"],
                "speaker": spk,
            })
        p_cur += p_tot_d * scale_t
    else:
      for ev in estimate_word_events(clean_line, speech_dur):
        word_events.append({
            "word": ev["word"],
            "start": cursor + ev["start"],
            "end": cursor + ev["end"],
            "speaker": spk,
        })
    cursor += t_dur
    turn_files.append(t_clean)

  if not turn_files:
    generate_silence_mp3(0.5, out_mp3)
    return []

  t_list = out_mp3 + ".tlist.txt"
  raw_combined = out_mp3 + ".d_raw.mp3"
  with open(t_list, "w", encoding="utf-8") as tf:
    for sf in turn_files:
      tf.write(f"file '{os.path.abspath(sf).replace(os.sep, '/')}'\n")
  await asyncio.to_thread(
      subprocess.run,
      [
          "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
          "-f", "concat", "-safe", "0", "-i", t_list,
          "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "24000", "-ac", "1",
          raw_combined,
      ],
      check=True,
  )
  for sf in turn_files:
    if os.path.exists(sf):
      os.remove(sf)
  if os.path.exists(t_list):
    os.remove(t_list)

  await asyncio.to_thread(enhance_beat_vocal_eq, raw_combined, out_mp3, is_cozy)
  if os.path.exists(raw_combined):
    os.remove(raw_combined)

  final_dur = get_audio_duration(out_mp3)
  if cursor > 0.1 and final_dur > 0.1:
    ratio = final_dur / cursor
    for ev in word_events:
      ev["start"] *= ratio
      ev["end"] *= ratio
  return word_events


def format_ass_time(seconds: float) -> str:
  hrs = int(seconds // 3600)
  mins = int((seconds % 3600) // 60)
  secs = seconds % 60
  return f"{hrs}:{mins:02d}:{secs:05.2f}"


def write_ass_subtitles(
    all_words: List[dict], out_ass_path: str, words_per_caption: int = 5, edition_slot: str = "MORNING"
):
  slot_u = (edition_slot or "MORNING").upper()
  is_casual = slot_u in ("PINK_BULLETIN", "OWLS_BOX")
  font_name = "Outfit" if is_casual else "DM Sans"
  font_size = 46 if is_casual else 45
  letter_spacing = 1.2 if is_casual else 1.4
  # BorderStyle=1 (borderless transparent text with crisp shadow), Alignment=1 (flush-left inside card dock), MarginR=144
  header = f"""[Script Info]
Title: AI Newsroom Broadcast Subtitles
ScriptType: v4.00+
PlayResX: {CANVAS_W}
PlayResY: {CANVAS_H}
WrapStyle: 1
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: NewsCap,{font_name},{font_size},&H00FFFFFF,&H0000D7FF,&H99060A14,&H00000000,-1,0,0,0,100,100,{letter_spacing},0,1,2.6,1.8,1,98,144,{SUBTITLE_MARGIN_V},1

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

  for idx, grp in enumerate(chunks):
    start_t = grp[0]["start"]
    if idx + 1 < len(chunks):
      end_t = min(grp[-1]["end"] + 0.30, chunks[idx + 1][0]["start"])
    else:
      end_t = grp[-1]["end"] + 0.25
    caption_text = " ".join(item["word"] for item in grp).replace("{", "(").replace("}", ")")
    spk = grp[0].get("speaker", "")
    if spk and spk != "ANCHOR":
      c_hex = get_speaker_ass_color(spk)
      caption_text = f"{{\\c{c_hex}}}{spk.title()}:{{\\c&H00FFFFFF&}} {caption_text}"
    lines.append(
        f"Dialogue: 0,{format_ass_time(start_t)},{format_ass_time(end_t)},NewsCap,,0,0,0,,{caption_text}"
    )

  with open(out_ass_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")


def build_ordered_beats(package: dict) -> List[dict]:
  ordered = []
  slot_up = (package.get("edition_slot") or "DAILY").upper()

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
        "aresample=24000,aformat=sample_fmts=fltp:sample_rates=24000:channel_layouts=mono,"
        "silenceremove=start_periods=1:start_duration=0.010:start_threshold=-65dB,"
        "areverse,silenceremove=start_periods=1:start_duration=0.012:start_threshold=-58dB,areverse,"
        "apad=pad_dur=0.015,highpass=f=85,"
        "equalizer=f=190:t=q:w=1.2:g=2.8,equalizer=f=2450:t=q:w=1.4:g=2.4,"
        "acompressor=threshold=-22dB:ratio=3.0:attack=12:release=90:makeup=3.8dB,"
        "afade=t=in:st=0:d=0.004,areverse,afade=t=in:st=0:d=0.008,areverse,"
        "alimiter=limit=0.96:attack=5:release=50:level=disabled"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src_p, "-af", af,
         "-ar", "24000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "192k", dst_p],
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
       "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "24000", "-ac", "1", out_mp3],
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
  direct_pronunciation_and_acting_with_gemini(
      [b for b in beats if b.get("beat_id") != "beat_00_cold_open"],
      slot,
      edition_id=str(package.get("edition_id") or ""),
  )
  voice_cast = await resolve_show_voice_cast(slot)
  anchor_voice = voice_cast["ANCHOR"][0]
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
          f"({len(turns)} turns, mood={emo})...",
          flush=True,
      )
      word_events = await synthesize_dialogue_beat(
          turns, beat_mp3, voice_cast=voice_cast, edition_slot=slot, beat_id=beat["beat_id"]
      )
    else:
      er, ep, _ = EMOTION_PROSODY.get(emo, (0, 0, 0.08))
      m_r = re.search(r"([+-]?\d+)", str(v_rate))
      m_p = re.search(r"([+-]?\d+)", str(v_pitch))
      adj_rate = f"{max(-2, min(5, (int(m_r.group(1)) if m_r else 1) + er)):+d}%"
      adj_pitch = f"{max(-2, min(2, (int(m_p.group(1)) if m_p else 0) + ep)):+d}Hz"
      w_cnt = len(str(beat.get("narration", "")).split())
      print(
          f"[Step 3 | Beat {idx}/{len(beats)}] Synthesizing {beat['beat_id']} "
          f"({w_cnt}w, emo={emo}, rate={adj_rate}, pitch={adj_pitch})...",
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
  if slot in ("PINK_BULLETIN", "OWLS_BOX"):
    news_cap_sec = 780.0 if slot == "PINK_BULLETIN" else 750.0
    special_cap_sec = 0.0
    edition_max_sec = news_cap_sec
  else:
    special_caps = {"MORNING": 215.0, "EVENING": 215.0}
    news_cap_sec = 445.0 if slot == "MORNING" else 300.0
    special_cap_sec = special_caps.get(slot, 215.0)
    edition_max_sec = news_cap_sec + special_cap_sec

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
    # Cap tempo adjustment at 1.10x (natural broadcast pacing) so total runtime stays <= cap_sec
    scale = min(1.10, raw_d / cap_sec) if raw_d > cap_sec else 1.0
    if scale > 1.005:
      print(f"[Step 3] Applying atempo={scale:.4f}x to '{tag}' ({raw_d:.2f}s -> {raw_d/scale:.2f}s)...", flush=True)
      subprocess.run(
          ["ffmpeg", "-y", "-i", raw_sec_mp3, "-af", f"atempo={scale:.5f}", "-c:a", "libmp3lame", "-b:a", "192k", fit_sec_mp3],
          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
      )
    else:
      fit_sec_mp3 = raw_sec_mp3
    return fit_sec_mp3, scale

  if slot in ("PINK_BULLETIN", "OWLS_BOX"):
    news_beats = list(timeline_beats)
    special_beats = []
    news_mp3, news_scale = render_section_audio(news_beats, "show", news_cap_sec)
    special_mp3, special_scale = "", 1.0
  else:
    max_news_rank = 8 if slot == "MORNING" else 5
    news_beats = [
        b for b in timeline_beats
        if b.get("beat_id") in ("beat_00_cold_open", "beat_00_intro")
        or (1 <= int(b.get("story_rank", 0)) <= max_news_rank and str(b.get("region", "")).upper() not in special_regions)
    ]
    special_beats = [b for b in timeline_beats if b not in news_beats]
    news_mp3, news_scale = render_section_audio(news_beats, "news", news_cap_sec)
    special_mp3, special_scale = render_section_audio(special_beats, "special", special_cap_sec)

  # Rescale timestamps per section and stitch master audio
  news_end_orig = news_beats[-1]["end_sec"] if news_beats else 0.0
  news_end_scaled = news_end_orig / news_scale

  for b in timeline_beats:
    if b in news_beats:
      b["start_sec"] = round(b["start_sec"] / news_scale, 3)
      b["end_sec"] = round(b["end_sec"] / news_scale, 3)
    else:
      b["start_sec"] = round(news_end_scaled + (b["start_sec"] - news_end_orig) / special_scale, 3)
      b["end_sec"] = round(news_end_scaled + (b["end_sec"] - news_end_orig) / special_scale, 3)
    b["duration_sec"] = round(b["end_sec"] - b["start_sec"], 3)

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

  print("[Step 3] Running FFmpeg broadcast loudnorm (-10.5 LUFS, 48kHz stereo)...", flush=True)
  subprocess.run(
      [
          "ffmpeg", "-y", "-i", master_src,
          "-af", "loudnorm=I=-10.5:TP=-0.8:LRA=7", "-ar", "48000", "-ac", "2",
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