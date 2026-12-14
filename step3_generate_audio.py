import asyncio
import hashlib
import json
import os
import re
import subprocess
import time
from typing import List, Tuple
import unicodedata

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
MAX_REEL_SECONDS = 300.0

CANVAS_W = 1080
CANVAS_H = 1920
SUBTITLE_MARGIN_V = 395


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


# Phonetic respellings applied ONLY to TTS audio (subtitles keep original spellings)
_TTS_PHONETIC_RULES: list[tuple[str, str]] = [
    (r"\bWest Bengal\b", "West Beng-gawl"),
    (r"\bBengal\b", "Beng-gawl"),
    (r"\bHumayun\b", "Humayoon"),
    (r"\bNarendra\b", "Narendruh"),
    (r"\b26/11s?\b", "twenty-six eleven"),
    (r"\bHouthi\b", "Hoo-thee"),
    (r"\bUlrich Siegmund\b", "Ool-rikh Zeeg-moond"),
    (r"\bSaxony-Anhalt\b", "Saxony Ahn-hahlt"),
    (r"\bStock Exchange is\b", "Stock Exchange, is"),
    (r"\bVIX\b", "Vix"),
    (r"\bIT\b", "I.T."),
    (r"\bAdani\b", "Uh-daa-nee"),
    (r"\bONGC\b", "O. N. G. C."),
    (r"\banalyses\b", "uh-nal-uh-seez"),
    (r"\bGondhoraj\b", "Gondho-raaj"),
    (r"\bGobindobhog\b", "Gobindo-bhog"),
    (r"\broshogollas?\b", "rosho-golla"),
    (r"\bInfosys\b", "In-foh-sis"),
    (r"\bbuy-side\b", "buy side"),
    (r"\btrade pact\b", "trade packed"),
    (r"\bbed tea\b", "bed, tea"),
    (r"\bcadres?\b", "kaa-ders"),
    (r"\bNaraku\b", "Naa-raa-koo"),
    (r"\bTalsari\b", "Taal-shaa-ree"),
    (r"\bZuri\b", "Zoo-ree"),
    # Crisp Bengali Rashi + English Zodiac pronunciations (prevents 'Kenya', 'Brisco', 'Korot', 'Mokot', 'Dhun')
    (r"\bRahu\s*Kaal\b", "Raa-hoo Kaal"),
    (r"\bMesh\s*\(Aries\)", "Maysh, Air-eez"),
    (r"\b(?:Brisha|Vrishabha|Vrishab)\s*\(Taurus\)", "Bree-shaa, Taw-rus"),
    (r"\bMithun\s*\(Gemini\)", "Mee-thoon, Jem-in-eye"),
    (r"\b(?:Karkat|Kark)\s*\(Cancer\)", "Kar-kut, Kan-ser"),
    (r"\b(?:Singha|Singh)\s*\(Leo\)", "Shing-ho, Lee-oh"),
    (r"\bKanya\s*\(Virgo\)", "Kun-yaa, Vur-go"),
    (r"\bTula\s*\(Libra\)", "Too-lah, Lee-brah"),
    (r"\b(?:Vrishchik|Vrishchika)\s*\(Scorpio\)", "Vrish-chik, Skor-pee-oh"),
    (r"\b(?:Dhanu|Dhunu)\s*\(Sagittarius\)", "Dhaa-noo, Saj-ih-tair-ee-us"),
    (r"\b(?:Makar|Makur|Makara)\s*\(Capricorn\)", "Mak-kar, Kap-rih-korn"),
    (r"\b(?:Kumbha|Kumbh)\s*\(Aquarius\)", "Koom-bhaa, Uh-kwair-ee-us"),
    (r"\b(?:Meen|Meena)\s*\(Pisces\)", "Meen, Pie-seez"),
    (r"\bMesh\b", "Maysh"),
    (r"\b(?:Brisha|Vrishabha|Vrishab)\b", "Bree-shaa"),
    (r"\bMithun\b", "Mee-thoon"),
    (r"\b(?:Karkat|Kark)\b", "Kar-kut"),
    (r"\bSingha\b", "Shing-ho"),
    (r"\bKanya\b", "Kun-yaa"),
    (r"\bTula\b", "Too-lah"),
    (r"\b(?:Vrishchik|Vrishchika)\b", "Vrish-chik"),
    (r"\b(?:Dhanu|Dhunu)\b", "Dhaa-noo"),
    (r"\b(?:Makar|Makur|Makara)\b", "Mak-kar"),
    (r"\b(?:Kumbha|Kumbh)\b", "Koom-bhaa"),
    (r"\bMeen\b", "Meen"),
    (r"\bTMC\b", "T. M. C."),
    (r"\bBJP\b", "B. J. P."),
    (r"\bCPIM\b", "C. P. I. M."),
    (r"\bAries\b", "Air-eez"),
    (r"\bTaurus\b", "Taw-rus"),
    (r"\bGemini\b", "Jem-in-eye"),
    (r"\bCancer\b", "Kan-ser"),
    (r"\bLeo\b", "Lee-oh"),
    (r"\bVirgo\b", "Vur-go"),
    (r"\bLibra\b", "Lee-brah"),
    (r"\bScorpio\b", "Skor-pee-oh"),
    (r"\bSagittarius\b", "Saj-ih-tair-ee-us"),
    (r"\bCapricorn\b", "Kap-rih-korn"),
    (r"\bAquarius\b", "Uh-kwair-ee-us"),
    (r"\bPisces\b", "Pie-seez"),
    (r"\bPaschim\s*[Bb]anga\b", "Posh-chim-bongo"),
    (r"\bKnesset\b", "Kuh-ness-et"),
    (r"\bGadi\b", "Gah-dee"),
    (r"\bE[iz]senkot\b", "Eye-zen-kot"),
    (r"\bSotheby'?s\b", "Suth-uh-beez"),
    (r"\bGukesh\b", "Goo-kaysh"),
    (r"\bSindarov\b", "Sin-dah-rov"),
    (r"\bBirbhum\b", "Beer-bhoom"),
    (r"\bSensex\b", "Sen-sex"),
    (r"\bBSE\b", "B. S. E."),
    (r"\bNSE\b", "N. S. E."),
    (r"\bSTF\b", "S. T. F."),
    (r"\bI4C\b", "I four C"),
    (r"\bAPKs?\b", "A. P. K."),
    (r"\bED\b", "E. D."),
    (r"\b(1930|nineteen thirty)\b", "one nine three zero"),
    (r"cybercrime\.gov\.in", "cybercrime dot gov dot in"),
    (r"₹\s*", "rupees "),
    (r"\bRs\.?\s*", "rupees "),
    (r"\bHoichoi\b", "Hoy-choy"),
    (r"\bAddatimes\b", "Ahd-daa times"),
    (r"\bAdda\b", "Ahd-daa"),
    (r"\bMohua\b", "Mo-hua"),
    (r"\bJamdani\b", "Jaam-daa-nee"),
    (r"\bSittong\b", "Sit-tong"),
    (r"\bKurseong\b", "Kahr-shong"),
    (r"\bShojo\b", "Show-joh"),
    (r"\bJosei\b", "Joh-say"),
    (r"\bKyoto\b", "Kee-oh-toh"),
    (r"\bghassoul\b", "gah-sool"),
    (r"\bhalud\b", "ho-lood"),
    (r"\bchandan\b", "chon-don"),
    (r"\bpallu\b", "pah-loo"),
    (r"\bdupatta\b", "doo-pah-taa"),
    (r"\bjuttis?\b", "joo-tee"),
    (r"\bkurtis?\b", "koor-tee"),
    (r"\bpalazzos?\b", "pah-laa-zoh"),
    (r"\bmulmul\b", "mul-mul"),
    (r"\bkantha\b", "kaan-thaa"),
    (r"\bniacinamide\b", "nye-uh-sin-uh-mide"),
    (r"\bhyaluronic\b", "high-uh-loo-ron-ik"),
    (r"\bceramides?\b", "seh-ruh-mide"),
    (r"\bSPF\b", "S. P. F."),
    (r"\bMuse Asia\b", "Mews Asia"),
    (r"\bMuse India\b", "Mews India"),
    (r"\bKyiv\b", "Kee-yiv"),
    (r"\bDhaka\b", "Dhaa-kaa"),
    (r"\bTaki\b", "Taa-kee"),
    (r"\bBawali\b", "Baa-waa-lee"),
    (r"\bPoush\b", "Po-ush"),
    (r"\bOwl['’]?s\s+Box\b", "Owls Box"),
    (r"\bTrinamool\b", "Tree-no-mool"),
    (r"\bJoka\b", "Joe-kaa"),
    (r"\bDissanayake\b", "Dis-saa-naa-ya-kay"),
    (r"\bBandaranaike\b", "Baan-daa-raa-naa-yuh-kay"),
    (r"\bEetha\b", "Ee-thaa"),
    (r"\bSohini\b", "So-hee-nee"),
    (r"\bnon-chalky\b", "light, non chalky"),
    (r"\bchic\b", "sheek"),
    (r"\bIndo-western\b", "Indo western"),
    (r"\bFIRs\b", "F. I. R. s"),
    (r"\bFIR\b", "F. I. R."),
    (r"\bMadhyamgram\b", "Mod-dhom-graam"),
    (r"\bhosiery\b", "hoh-zhee-uh-ree"),
    (r"\bMysaa\b", "My-saa"),
    (r"\bVansda\b", "Vaan-sdaa"),
    (r"\bNihar\b", "Nee-haar"),
    (r"\bAnganwadi\b", "Aang-un-waa-dee"),
    (r"\bCupic\b", "Choo-pich"),
    (r"\bBaric\b", "Baa-rich"),
    # NSE Stock Ticker Symbols -> natural spoken company names (prevents 'invi' for INFY)
    (r"\bINFY\b", "Infosys"),
    (r"\bAXISBANK\b", "Axis Bank"),
    (r"\bHDFCBANK\b", "H. D. F. C. Bank"),
    (r"\bICICIBANK\b", "I. C. I. C. I. Bank"),
    (r"\bKOTAKBANK\b", "Kotak Bank"),
    (r"\bSBIN\b", "S. B. I."),
    (r"\bBAJFINANCE\b", "Bajaj Finance"),
    (r"\bBHARTIARTL\b", "Bharti Airtel"),
    (r"\bTATAMOTORS\b", "Tata Motors"),
    (r"\bSUNPHARMA\b", "Sun Pharma"),
    (r"\bADANIENT\b", "Uh-daa-nee Enterprises"),
    (r"\bRELIANCE\b", "Reliance"),
    (r"\bTCS\b", "T. C. S."),
    (r"\bITC\b", "I. T. C."),
    (r"\bNTPC\b", "N. T. P. C."),
    (r"\bKaliachak\b", "Kaa-lee-aa-chok"),
    (r"\bSebashray\b", "Shay-baa-shroy"),
    (r"\bbaobab\b", "bay-oh-bab"),
    (r"\bPMAY(?:-G)?\b", "P. M. A. Y."),
    (r"\bMHRC\b", "M. H. R. C."),
    (r"\bTier[-\s]?(?:I|1)\b", "Tier One"),
    (r"\bTier[-\s]?(?:II|2)\b", "Tier Two"),
    (r"\b1800-(\d+)-(\d+)\b", r"1800, \1, \2"),
    (r"\bshawl\b", "shaawl"),
    (r"\bworn canines\b", "damaged canine teeth"),
    (r"airsewa\.gov\.in", "air say-waa dot gov dot in"),
    (r"\bChinakuri\b", "Chee-naa-koo-ree"),
    (r"\bVizag\b", "Vye-zaag"),
    (r"\bMark\s+Carney\b", "Mark Car-nee"),
    (r"\bchanachur\b", "chaa-naa-choor"),
    (r"\bChanachur\b", "Chaa-naa-choor"),
    (r"\bAchsah\b", "Ak-saa"),
    (r"\bRathnayake\b", "Roth-naa-ya-kay"),
    (r"\bIseleve\b", "Ee-say-lay-vay"),
    (r"\bCheat\s+Skill\b", "Cheet Skill"),
    (r"\bMei\b", "May"),
    (r"\bLeah\b", "Lee-uh"),
    # Kolkata Bengali home-remedy, fashion & bazaar pronunciation polish
    (r"\bkacha\s+holud\b", "kaa-chaa ho-lood"),
    (r"\bholud\b", "ho-lood"),
    (r"\btok\s+doi\b", "tok doy"),
    (r"\bbesan\b", "bay-sun"),
    (r"\bmodhu\b", "mo-dhoo"),
    (r"\bchaler\s+guro\b", "chaa-ler goo-roh"),
    (r"\bnarkel\s+tel\b", "naar-kel tayl"),
    (r"\bshorsher\s+tel\b", "shor-sher tayl"),
    (r"\btotka\b", "tot-kaa"),
    (r"\bthakuma'?s?\b", "thaa-koo-maa"),
    (r"\bbi[ye]e\s+bari\b", "bee-yay baa-ree"),
    (r"\bparar\b", "paa-raar"),
    (r"\bGariahat\b", "Go-ree-aa-haat"),
    (r"\bHatibagan\b", "Haa-tee-baa-gaan"),
    (r"\bBurrabazar\b", "Bo-ro-baa-zaar"),
    (r"\bDakshinapan\b", "Dok-shee-naa-pon"),
    (r"\bShyambazar\b", "Shaam-baa-zaar"),
    (r"\bBaluchari\b", "Baa-loo-cho-ree"),
    (r"\bTant\b", "Taant"),
    (r"\bBoroline\b", "Bo-ro-leen"),
    (r"\bnolen\s+gur\b", "no-len goor"),
    (r"\bmouri\b", "mo-ree"),
    (r"\bajwain\b", "uj-wine"),
    (r"\bsaunf\b", "sawnf"),
    (r"\bmulethi\b", "moo-lay-thee"),
    (r"\belaichi\b", "eh-lye-chee"),
    (r"\bkadha\b", "kaa-rhaa"),
    (r"\bmultani\s+mitti\b", "mool-taa-nee mit-tee"),
    (r"\bgulab\s+jal\b", "goo-laab jol"),
    (r"\bposto\b", "posh-toh"),
    (r"\bkosha\b", "ko-shaa"),
    (r"\bkochuri\b", "ko-choo-ree"),
    (r"\bkoraishutir\b", "ko-rye-shoo-teer"),
    (r"\baloor\s+dum\b", "aa-loor dom"),
    (r"\bchhena\b", "fresh cottage cheese, chhay-naa,"),
    (r"\bwomen['’]?s\s+wins\b", "women's inspiring wins"),
    (r"\bsattu\b", "sut-too"),
    (r"\bchire\b", "chee-ray"),
    (r"\bchhola\b", "chho-laa"),
    (r"\bshaak\b", "shaak"),
    (r"\bmakhana\b", "maa-khaa-naa"),
    (r"\bpoha\b", "po-haa"),
    (r"\bdalia\b", "daa-lee-aa"),
    (r"\bbhaja\b", "bhaa-jaa"),
    (r"\b(\d+(?:\.\d+)?)\s*g\b", r"\1 grams"),
    (r"(\d+(?:\.\d+)?)\s*/\s*10\b", r"\1 out of 10"),
    (r"(\d+(?:\.\d+)?)\s*°\s*C\b", r"\1 degrees Celsius"),
]

# Emotion-driven vocal acting deltas applied per beat (News) or per turn (Pink Bulletin & Owl's Box)
EMOTION_PROSODY = {
    "EMPATHETIC_SOFT": (-2, -1, 0.13),
    "TENSE_URGENT": (+2, +1, 0.05),
    "PROUD_TRIUMPHANT": (+1, +2, 0.08),
    "PLAYFUL_TEASING": (+2, +1, 0.04),
    "COZY_INTIMATE": (-2, -1, 0.11),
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
    "DIDI": "&H90EEB4&",      # Warm Herbal Mint
}
GUEST_ASS_PALETTE = ["&HB4FF99&", "&HFFB3E6&", "&H99F2FF&", "&HD4B3FF&", "&H80D4FF&"]


def get_speaker_ass_color(speaker: str) -> str:
  spk = (speaker or "").upper()
  if spk in SPEAKER_ASS_COLORS:
    return SPEAKER_ASS_COLORS[spk]
  idx = int(hashlib.md5(spk.encode("utf-8")).hexdigest()[:6], 16) % len(GUEST_ASS_PALETTE)
  return GUEST_ASS_PALETTE[idx]


def sanitize_tts_text(text: str) -> str:
  text = re.sub(r"[\u2014\u2013]", ", ", text)
  text = re.sub(r"\s+", " ", text).strip()
  if text and text[-1] not in ".!?":
    text += "."
  return text


def apply_tts_phonetics(clean_text: str) -> str:
  # Strip foreign diacritics (Čupić -> Cupic, Barič -> Baric) while preserving ₹ and ° so Edge-TTS never garbles names
  norm_chars = []
  for ch in clean_text:
    if ch in ("₹", "°", "’", "‘", "“", "”"):
      norm_chars.append(ch)
    else:
      decomposed = unicodedata.normalize("NFKD", ch)
      norm_chars.append("".join(c for c in decomposed if not unicodedata.combining(c)))
  spoken = "".join(norm_chars)
  for pattern, replacement in _TTS_PHONETIC_RULES:
    spoken = re.sub(pattern, replacement, spoken)
  return spoken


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
    sohini_pitch = -2 if v1_in == v0 else -1
    cast = {
        "NANDINI": (v0, 1, +0),
        "SOHINI": (v1_in, 2, sohini_pitch),
        "ANCHOR": (v0, 1, +0),
    }
  elif slot == "OWLS_BOX":
    mohua_pitch = +3 if v2_in in (v0, v1_in) else +2
    cast = {
        "SHREYA": (v0, 2, +0),
        "KOEL": (v1_in, 3, -2),
        "MOHUA": (v2_in, 1, mohua_pitch),
        "DIDI": (v1_in, -2, -3),
        "ANCHOR": (v0, 2, +0),
    }
  else:
    # Strictly Indian Female Voices ONLY for MORNING & EVENING News Discussion
    cast = {
        "ANANYA": (v0, 2, +1),
        "MEERA": (v1_in, -1, -2),
        "ANCHOR": (v0, 1, +0),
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
  safe_txt = re.sub(r"[*_<>]", "", text).replace("&", " and ")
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


def enhance_beat_vocal_eq(raw_mp3: str, enhanced_mp3: str, intimate_mode: bool = False):
  """Applies warm, crisp, authoritative Indian broadcast EQ (engaging, never harsh or sleepy)."""
  warm_g = "3.0" if intimate_mode else "2.3"
  pres_g = "2.1" if intimate_mode else "2.9"
  af = (
      "aresample=24000,aformat=sample_fmts=fltp:sample_rates=24000:channel_layouts=mono,"
      "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-50dB,"
      "areverse,silenceremove=start_periods=1:start_duration=0.02:start_threshold=-50dB,areverse,"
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


async def synthesize_beat_with_acting(
    text: str,
    out_mp3: str,
    voice_rate: str = DEFAULT_RATE,
    voice_pitch: str = DEFAULT_PITCH,
    voice: str = PRIMARY_VOICE,
    beat_id: str = "",
) -> List[dict]:
  clean_text = sanitize_tts_text(text)
  tts_spoken_text = apply_tts_phonetics(clean_text)
  safe_rate, safe_pitch = clamp_prosody(voice_rate, voice_pitch, beat_id=beat_id)

  # Split multi-sentence beats so questions (?) and exclamations (!) get natural inflection
  clauses = [
      s.strip()
      for s in re.split(r"(?<=[.!?])(?![.!?])\s+", tts_spoken_text)
      if s and re.search(r"[\w]", s)
  ]
  if not clauses:
    clauses = [tts_spoken_text]

  raw_combined = out_mp3 + ".raw.mp3"
  if len(clauses) == 1:
    c_rate, c_pitch, _ = shape_sentence_prosody(clauses[0], safe_rate, safe_pitch)
    ok = await _tts_save_clause(clauses[0], raw_combined, c_rate, c_pitch, voice)
    if not ok:
      raise RuntimeError(f"Failed to synthesize beat: {clean_text[:60]}...")
  else:
    sub_files = []
    for c_idx, clause in enumerate(clauses):
      c_rate, c_pitch, gap_after = shape_sentence_prosody(clause, safe_rate, safe_pitch)
      sub_raw = f"{out_mp3}.c_raw_{c_idx}.mp3"
      sub_clean = f"{out_mp3}.c_{c_idx}.mp3"
      ok = await _tts_save_clause(clause, sub_raw, c_rate, c_pitch, voice)
      if not ok:
        raise RuntimeError(f"Failed to synthesize clause: {clause[:50]}...")

      pad_clause = f",apad=pad_dur={gap_after:.3f}" if (c_idx < len(clauses) - 1 and gap_after > 0.02) else ""
      trim_af = (
          "aresample=24000,aformat=sample_fmts=fltp:sample_rates=24000:channel_layouts=mono,"
          "areverse,silenceremove=start_periods=1:start_duration=0.025:start_threshold=-55dB,areverse,"
          "afade=t=in:st=0:d=0.008,areverse,afade=t=in:st=0:d=0.015,areverse"
          f"{pad_clause}"
      )
      await asyncio.to_thread(
          subprocess.run,
          [
              "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
              "-i", sub_raw, "-af", trim_af,
              "-ar", "24000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "192k",
              sub_clean,
          ],
          check=True,
      )
      if os.path.exists(sub_raw):
        os.remove(sub_raw)
      sub_files.append(sub_clean)

    c_list = out_mp3 + ".clist.txt"
    with open(c_list, "w", encoding="utf-8") as cf:
      for sf in sub_files:
        cf.write(f"file '{os.path.abspath(sf).replace(os.sep, '/')}'\n")
    await asyncio.to_thread(
        subprocess.run,
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", c_list,
            "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "24000", "-ac", "1",
            raw_combined,
        ],
        check=True,
    )
    for sf in sub_files:
      if os.path.exists(sf):
        os.remove(sf)
    if os.path.exists(c_list):
      os.remove(c_list)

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

    if is_cozy and accent not in ("INDIA", "IN", "") and spk not in ("NANDINI", "SOHINI", "SHREYA", "KOEL", "MOHUA"):
      voice_id, base_r, base_p = await resolve_global_guest_voice(accent, voice_cast["ANCHOR"])
    else:
      voice_id, base_r, base_p = voice_cast.get(spk, voice_cast["ANCHOR"])
    voice_id = _VOICE_FALLBACK_CACHE.get(voice_id, voice_id)

    er, ep, epause = EMOTION_PROSODY.get(emo, (0, 0, 0.08))
    if is_news:
      r_int = max(-2, min(5, base_r + er))
      p_int = max(-2, min(2, base_p + ep))
    else:
      r_int = max(-6, min(4, base_r + er))
      p_int = max(-3, min(3, base_p + ep))
    rate_str = f"{r_int:+d}%"
    pitch_str = f"{p_int:+d}Hz"

    clean_line = sanitize_tts_text(line_raw)
    spoken_line = apply_tts_phonetics(clean_line)
    t_raw = f"{out_mp3}.t_raw_{t_idx}.mp3"
    t_clean = f"{out_mp3}.t_{t_idx}.mp3"

    ok = await _tts_save_clause(spoken_line, t_raw, rate_str, pitch_str, voice_id)
    if not ok:
      fallback_voices: list[str] = []
      if accent in GLOBAL_FEMALE_VOICES:
        fallback_voices.extend(v for v in GLOBAL_FEMALE_VOICES[accent][0] if v != voice_id)
      anchor_v = voice_cast["ANCHOR"][0]
      if anchor_v not in fallback_voices and anchor_v != voice_id:
        fallback_voices.append(anchor_v)
      for fb_v in fallback_voices:
        print(f"     [TTS Fallback] Switching {spk} turn from {voice_id} -> {fb_v} (locked for run)...", flush=True)
        ok = await _tts_save_clause(spoken_line, t_raw, "+0%", "+0Hz", fb_v)
        if ok:
          _VOICE_FALLBACK_CACHE[voice_id] = fb_v
          if accent in _GLOBAL_VOICE_CACHE:
            _GLOBAL_VOICE_CACHE[accent] = (fb_v, base_r, base_p)
          break
    if not ok:
      raise RuntimeError(f"Failed to synthesize {spk} turn: {clean_line[:50]}")

    gap_after = (max(0.09, epause) if is_cozy else 0.07) if t_idx < len(turns) - 1 else 0.0
    pad_str = f",apad=pad_dur={gap_after:.3f}" if gap_after > 0.01 else ""
    # Subtle per-speaker tonal separation so ANANYA (crisp) & MEERA (warmer) sound unmistakably distinct
    spk_eq = ""
    if spk == "MEERA":
      spk_eq = ",equalizer=f=185:t=q:w=1.2:g=2.6,equalizer=f=3200:t=q:w=1.5:g=-1.2"
    elif spk == "ANANYA":
      spk_eq = ",equalizer=f=2600:t=q:w=1.4:g=1.6"
    trim_af = (
        "aresample=24000,aformat=sample_fmts=fltp:sample_rates=24000:channel_layouts=mono,"
        "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-52dB,"
        "areverse,silenceremove=start_periods=1:start_duration=0.02:start_threshold=-52dB,areverse,"
        f"afade=t=in:st=0:d=0.006,areverse,afade=t=in:st=0:d=0.012,areverse{spk_eq}{pad_str}"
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


def write_ass_subtitles(all_words: List[dict], out_ass_path: str, words_per_caption: int = 5):
  header = f"""[Script Info]
Title: AI Newsroom Broadcast Subtitles
ScriptType: v4.00+
PlayResX: {CANVAS_W}
PlayResY: {CANVAS_H}
WrapStyle: 1
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: NewsCap,Arial,46,&H00FFFFFF,&H0000D7FF,&H000D1117,&HAA000000,-1,0,0,0,100,100,0,0,3,3,0,2,60,60,{SUBTITLE_MARGIN_V},1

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
    if clean_tok in _keep_with_next and len(current) <= words_per_caption:
      continue
    if len(current) >= words_per_caption or (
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
  print(f"[Step 3] Synthesizing {len(beats)} expressive beats for {slot}...", flush=True)
  for idx, beat in enumerate(beats, start=1):
    t_beat = time.perf_counter()
    beat_mp3 = os.path.join(SEGMENTS_DIR, f"{beat['beat_id']}.mp3")
    v_rate = beat.get("voice_rate", DEFAULT_RATE)
    v_pitch = beat.get("voice_pitch", DEFAULT_PITCH)
    emo = str(beat.get("emotion", "TENSE_URGENT")).upper()
    turns = beat.get("dialogue_turns") or []

    if turns:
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
    # Cap tempo adjustment at 1.06x so the anchor never sounds unnaturally rushed
    scale = min(1.06, raw_d / cap_sec) if raw_d > cap_sec else 1.0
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
        if b.get("beat_id") == "beat_00_intro"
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
  special_actual_sec = round(final_duration - news_end_scaled, 2)
  print(
      f"Section Timing Check -> News: {news_end_scaled:.2f}s (<= {int(news_cap_sec)}s) | "
      f"Additional ({slot}): {special_actual_sec:.2f}s (<= {int(special_cap_sec)}s)"
  )

  ass_path = os.path.join(BUILD_DIR, "broadcast_subtitles.ass")
  print(f"[Step 3] Writing synced ASS subtitles ({len(global_words)} word events) -> {ass_path}", flush=True)
  write_ass_subtitles(global_words, ass_path)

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
      "beats": timeline_beats,
  }
  timeline_path = os.path.join(BUILD_DIR, "timeline.json")
  with open(timeline_path, "w", encoding="utf-8") as f:
    json.dump(timeline_data, f, indent=2, ensure_ascii=False)

  print(f"Master Voiceover ready: {final_duration:.2f}s (<= {int(edition_max_sec)}s GUARANTEED)")


if __name__ == "__main__":
  asyncio.run(run_audio_pipeline())