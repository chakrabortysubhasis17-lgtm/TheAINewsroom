import copy
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
import hashlib
import html
import json
import os
import re
import sqlite3
import sys
import time
from typing import Any, List, Optional
import unicodedata
from urllib.parse import quote_plus, urlparse

import warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
import feedparser

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
import requests
from requests.adapters import HTTPAdapter

_ED_HTTP = requests.Session()
_ED_HTTP.mount("https://", HTTPAdapter(pool_connections=24, pool_maxsize=24))
_ED_HTTP.mount("http://", HTTPAdapter(pool_connections=24, pool_maxsize=24))

from evergreen_rotation import (
    build_rotation_and_ban_prompt,
    ensure_episode_blueprint,
    filter_scraped_entertainment,
    find_evergreen_repeats,
    record_blueprint_categories,
    record_evergreen_history,
)
from prompt_examples_loader import (
    format_global_guardrails,
    format_news_examples,
    format_section_examples,
    new_episode_state,
    resolve_pink_beauty_subtopic,
)

DB_PATH = "news_pipeline.db"
OUTPUT_JSON = "broadcast_package.json"
DOSSIER_JSON = os.path.join("build", "deep_research_dossier.json")
SHOW_PLAN_JSON = os.path.join("build", "master_show_plan.json")
INTERROGATION_JSON = os.path.join("build", "interrogation_briefs.json")
CREDENTIALS_PATH = r"D:\Projects\AINewsroom\api_credentials.json"

_HTML_TAG_SAFE_RE = re.compile(
    r"</?(?:p|div|span|strong|b|i|em|u|a|br|hr|img|ul|ol|li|h[1-6]|table|tbody|tr|td|th|"
    r"blockquote|iframe|script|style|figure|figcaption|font|section|article|header|footer|nav|pre|code)\b[^>]*>",
    re.I,
)
_PROMPT_URL_RE = re.compile(
    r'https?://(?:[ \t]*(?:www\.[ \t]*)?[A-Za-z0-9.-]+\.[A-Za-z]{2,}[^\s"\'<>\\}\]]*(?:[ \t]+[^\s"\'<>\\}\]]*(?:utm_|/)[^\s"\'<>\\}\]]*)?)?',
    re.I,
)
_SAFE_HTML_ENTITIES = (
    (" ", " "),
    ("&", "&"),
    ("'", "'"),
    ("'", "'"),
    ("’", "'"),
    ("‘", "'"),
    ("—", "—"),
    ("–", "-"),
    ("…", "..."),
)
_KEEP_PROMPT_SYMBOLS = {"°", "+", "=", "<", ">", "|", "~", "`", "^", "±", "×"}
_DROP_INVISIBLE = {"\u200b", "\ufeff", "\u2060", "\u200e", "\u200f", "\u00ad"}


def _strip_useless_unicode(text: str, keep_newlines: bool = True) -> str:
  """Removes emojis, pictographs, skin-tone modifiers & zero-width junk while keeping ALL language scripts & Indic matras."""
  out: list[str] = []
  n = len(text)
  for i, ch in enumerate(text):
    if ch in ("\n", "\r", "\t"):
      out.append(ch if keep_newlines else " ")
      continue
    cp = ord(ch)
    if (0xFE00 <= cp <= 0xFE0F) or (0xE0100 <= cp <= 0xE01EF) or (0x1F3FB <= cp <= 0x1F3FF) or ch in _DROP_INVISIBLE:
      continue
    # Preserve ZWJ (U+200D) ONLY inside Indic conjuncts (e.g. Bengali র‍্যা), drop around emojis/spaces
    if ch == "\u200d":
      prev_ok = i > 0 and ord(text[i - 1]) >= 0x0900 and unicodedata.category(text[i - 1])[0] in ("L", "M")
      next_ok = i + 1 < n and ord(text[i + 1]) >= 0x0900 and unicodedata.category(text[i + 1])[0] in ("L", "M")
      if prev_ok and next_ok:
        out.append(ch)
      continue
    cat = unicodedata.category(ch)
    if cat[0] in ("L", "M", "N", "P", "Z") or cat == "Sc" or ch in _KEEP_PROMPT_SYMBOLS:
      out.append(ch)
  return "".join(out)


def sanitize_scraped_text(text: str) -> str:
  """Cleans scraped titles/summaries BEFORE slicing or json.dumps() while keeping English & all non-English text intact."""
  if not text:
    return ""
  s = html.unescape(str(text))
  s = _HTML_TAG_SAFE_RE.sub(" ", s)
  s = _PROMPT_URL_RE.sub(" ", s)
  s = re.sub(r"(?:^|\s)#\s*(?=\w)", " ", s)
  s = s.replace("::", " - ").replace("‒", "-")
  s = _strip_useless_unicode(s, keep_newlines=False)
  s = re.sub(r"([?!])\1+", r"\1", s)
  return re.sub(r"\s{2,}", " ", s).strip()


def sanitize_outbound_prompt(prompt: str) -> str:
  """Universal safety net inside call_gemini_structured(): strips HTML, URLs & emojis while preserving Markdown, JSON & all scripts."""
  if not prompt:
    return ""
  s = str(prompt)
  for ent, rep in _SAFE_HTML_ENTITIES:
    if ent in s:
      s = s.replace(ent, rep)
  s = _HTML_TAG_SAFE_RE.sub(" ", s)
  s = _PROMPT_URL_RE.sub("", s)
  s = _strip_useless_unicode(s, keep_newlines=True)
  s = re.sub(r"[ \t]{2,}", " ", s)
  return s


def load_master_show_plan(expected_edition_id: str = "", plan_path: str = SHOW_PLAN_JSON) -> dict[str, Any]:
  """Reads the saved build/master_show_plan.json from disk as the single source of truth for Step 2 downstream prompts."""
  if not os.path.isfile(plan_path):
    raise FileNotFoundError(f"Missing saved Master Show Plan at '{plan_path}'.")
  with open(plan_path, "r", encoding="utf-8") as pf:
    plan = json.load(pf)
  plan_eid = str((plan.get("meta") or {}).get("edition_id") or "").strip()
  if expected_edition_id and plan_eid and plan_eid != expected_edition_id:
    raise RuntimeError(f"Master Show Plan edition mismatch: file has '{plan_eid}', expected '{expected_edition_id}'.")
  return plan


def inject_plan_vars_into_instructions(instructions_text: str, show_plan: dict[str, Any]) -> str:
  """Replaces <<...>> budget tokens in edition instructions with exact values loaded from build/master_show_plan.json."""
  meta = show_plan.get("meta") or {}
  intro = show_plan.get("intro") or {}
  outro = show_plan.get("outro") or {}
  util = show_plan.get("utilities") or {}
  segs = show_plan.get("segments") or {}

  def _fmt_beats(beat_list: list[dict]) -> str:
    return "; ".join(
        f"Beat {b['beat']} ({b['label']}): {b['target_words']}w ({b['min_words']}–{b['max_words']}w, {b['turns']} turns @ {b['words_per_turn']}w/turn)"
        for b in (beat_list or [])
    )

  pillar_lines = "; ".join(
      f"Seg #{int(k)}: {v['planned_slides']} slides / {v['target_words']}w (min {v['min_words']}w, max {v['max_words']}w)"
      for k, v in sorted(segs.items(), key=lambda kv: int(kv[0]))
  )

  repl: dict[str, str] = {
      "<<PLAN_TOTAL_MIN>>": str(meta.get("planned_total_minutes", "")),
      "<<PLAN_TOTAL_W>>": str(meta.get("target_total_words", "")),
      "<<INTRO_TARGET_W>>": str(intro.get("target_words", "")),
      "<<INTRO_MIN_W>>": str(intro.get("min_words", "")),
      "<<INTRO_MAX_W>>": str(intro.get("max_words", "")),
      "<<INTRO_TARGET_SEC>>": str(intro.get("target_seconds", "")),
      "<<INTRO_TURNS>>": str(intro.get("expected_turns", "")),
      "<<INTRO_CARD_MIN_W>>": str(intro.get("per_card_min_words", "")),
      "<<INTRO_CARD_MAX_W>>": str(intro.get("per_card_max_words", "")),
      "<<OUTRO_TARGET_W>>": str(outro.get("target_words", "")),
      "<<OUTRO_MIN_W>>": str(outro.get("min_words", "")),
      "<<OUTRO_MAX_W>>": str(outro.get("max_words", "")),
      "<<OUTRO_TURNS>>": str(outro.get("target_turns", "")),
      "<<OUTRO_WPT>>": str(outro.get("words_per_turn", "")),
      "<<PILLAR_SUMMARY>>": pillar_lines,
  }

  if util:
    u_segs = util.get("segments") or []
    u_sec = float(util.get("target_seconds") or 0.0)
    repl.update({
        "<<UTIL_TOTAL_MIN>>": f"{u_sec / 60.0:.1f}",
        "<<UTIL_TOTAL_W>>": str(util.get("total_target_words", "")),
        "<<UTIL_MIN_W>>": str(util.get("min_total_words", "")),
        "<<UTIL_MAX_W>>": str(util.get("max_total_words", "")),
    })
    for u_i, us in enumerate(u_segs[:2]):
      repl.update({
          f"<<U{u_i}_TARGET_W>>": str(us.get("target_words", "")),
          f"<<U{u_i}_MIN_W>>": str(us.get("min_words", "")),
          f"<<U{u_i}_MAX_W>>": str(us.get("max_words", "")),
          f"<<U{u_i}_TARGET_SEC>>": str(us.get("target_seconds", "")),
          f"<<U{u_i}_BEAT_BUDGETS>>": _fmt_beats(us.get("beat_budgets") or []),
      })

  out = instructions_text
  for tok, val in repl.items():
    out = out.replace(tok, val)
  return out

MODEL_CANDIDATES = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
IST = timezone(timedelta(hours=5, minutes=30))

# --- SINGLE-SOURCE SHOW RUNTIME INPUTS (EDIT ONLY THESE 3 — WPM & WORD COUNTS DECIDED BY MASTER PLANNER) ---
SHOW_MIN_MINUTES = 8.0            # Hard floor (never shorter than this)
SHOW_AVG_MAX_MINUTES = 12.0       # Sweet-spot average upper bound
SHOW_MAX_MINUTES = 20.0           # Hard ceiling (never longer than this)

# Derived automatically from MIN & AVG_MAX (35% into the average band)
SHOW_AVG_MIN_MINUTES = round(
    SHOW_MIN_MINUTES + 0.35 * max(0.0, SHOW_AVG_MAX_MINUTES - SHOW_MIN_MINUTES), 1
)
SHOW_MIN_SECONDS = int(round(SHOW_MIN_MINUTES * 60))
SHOW_MAX_SECONDS = int(round(SHOW_MAX_MINUTES * 60))

# Edition atmosphere briefs handed ONLY to the Senior Master Planner so IT chooses WPM & pacing freely
EDITION_PACING_MOOD_BRIEF = {
    "MORNING": (
        "Brisk, alert morning newsroom energy for commuters and households starting the day — sharp analytical cadence on breaking news, "
        "slowing deliberately on dense market/bullion numbers, solemn tragedies, and calm 12-Rashi guidance."
    ),
    "PINK_BULLETIN": (
        "Intimate and sisterly afternoon closeness — relaxed, warm, unhurried sister-to-sister safe space; never rushed, breathing generously through skincare/V-care/Areolar-care/Femcare/kitchen steps, "
        "drape details, and private personal stories with tender, affectionate pauses."
    ),
    "EVENING": (
        "Steady, composed 7 PM commuter unwind — crisp investigative clarity on top hard news, easing into an unhurried, "
        "relatable pace on closing markets, bullion math, weather, and 20-minute comfort dinner."
    ),
    "OWLS_BOX": (
        "Intimate and friendly late-night hostel-room unwind among lifelong best friends — close-mic, unguarded, laughing, unhurried midnight banter on cinema/anime/sports/snacks, "
        "tapering steadily into slow, soothing, sleepy closeness across bedtime remedies, 12-Rashi, and goodnight outro."
    ),
}


def build_planner_runtime_law(edition_slot: str) -> str:
  mood_brief = EDITION_PACING_MOOD_BRIEF.get(
      str(edition_slot or "").strip().upper(),
      "Balanced conversational broadcast cadence adapted to audience attention and topic weight.",
  )
  return (
      f"- **EVENT & SCHEDULE CONSTRAINTS ({SHOW_MIN_MINUTES:g}–{SHOW_AVG_MAX_MINUTES:g} MIN AVERAGE | UP TO {SHOW_MAX_MINUTES:g}:00 MAX):** "
      f"Target **{SHOW_AVG_MIN_MINUTES:.1f} to {SHOW_AVG_MAX_MINUTES:.1f} minutes** total broadcast runtime "
      f"(strictly NEVER under **{SHOW_MIN_MINUTES:.1f} minutes**, hard ceiling **{SHOW_MAX_MINUTES:.1f} minutes**).\n"
      f"- **YOU SET THE WPM (ZERO HARDCODED SPEED):** As the Senior Master Showrunner, YOU decide `planned_show_wpm`, `intro_planned_wpm`, "
      f"`utility_planned_wpm`, and each segment's individual `planned_wpm` from the show mood and the 7 sizing dimensions below — then compute every `target_words` "
      f"consistently from your chosen WPM so total runtime lands cleanly inside **{SHOW_AVG_MIN_MINUTES:.1f}–{SHOW_AVG_MAX_MINUTES:.1f} minutes**.\n"
      f"- **EDITION DELIVERY MOOD (`{edition_slot}`):** {mood_brief}"
  )

SAFETY_SETTINGS = [
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
]

STOPWORDS = {
    "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "with",
    "is", "are", "was", "were", "as", "by", "from", "after", "over", "says",
    "new", "amid", "into", "up", "out", "that", "this", "it", "be", "has",
}

HELD_ACHIEVEMENT_PATH = os.path.join("assets", "pink_held_achievement.json")

# Only true standalone breaking events ("news news") may bypass anti-repeat on an already-aired topic.
MAJOR_BREAK_RE = re.compile(
    r"(?:\b(?:"
    r"(?:new|another|second|fresh)\s+(?:[a-z]+\s+)?(?:"
    r"mine\s+(?:disaster|collapse|blast|explosion|cave-?in)|"
    r"disaster|blast|explosion|collapse|crash|quake"
    r")s?|"
    r"encounter|police\s+firing|shot\s+dead|gunned\s+down|snatch\w*\s+(?:gun|weapon|pistol|revolver)|"
    r"revenge|avenge\w*|lynch\w*|ransack\w*|torched|arson|"
    r"set\s+(?:it\s+|offices?\s+|houses?\s+|vehicles?\s+)?(?:on\s+fire|ablaze)|"
    r"(?:mob|crowd|villagers?|families?|workers?)\s+(?:[a-z]+\s+)?(?:attack\w*|thrash\w*|torch\w*|storm\w*|ransack\w*)|"
    r"stormed\s+(?:the\s+)?(?:office|house|plant|hq|station|police|site|mine)|"
    r"escaped?\s+from\s+(?:jail|custody)|"
    r"war\s+(?:breaks?\s+out|declared)|assassina\w*|"
    r"(?:air|military|missile|precision|drone)\s*strikes?|launched\s+(?:military\s+)?strikes?|dropped\s+\d+\s+[\w\s-]{0,20}bombs?|"
    r"cyber\s*(?:attack|incident|breach)|suspends?\s+digital\s+(?:banking\s+)?services?|"
    r"100%\s+tariff|tariff\s+war|extortion\s+threat|"
    r"(?:hasina|ex[- ]pm|former\s+pm)\s+(?:return\w*|comeback|extradit\w*)|returning\s+to\s+(?:bangladesh|country|dhaka)|"
    r"(?:cm|pm|chief\s+minister|prime\s+minister|minister|owner|ceo|chairman)\s+resigns?|"
    r"death\s+penalty|life\s+sentence"
    r")\b|এনকাউন্টার|পুলিশের\s+গুলি|অস্ত্র\s+ছিনিয়ে|দেশে\s+ফিরছি)",
    re.I,
)

ROUTINE_FOLLOWUP_RE = re.compile(
    r"\b(bodies?\s+recovered|more\s+bodies|death\s+toll|toll\s+(?:hits|reaches|rises|climbs|crosses)|"
    r"after\s+\d+\s+days|rescue\s+(?:ends|continues|called\s+off|ops)|search\s+continues|"
    r"suspects?\s+(?:held|arrested|detained)|remand|custody|bail|chargesheet|probe\s+panel|inquiry\s+panel|"
    r"troops\s+deployed|clashes?\s+continue|tension\s+persists)\b",
    re.I,
)

# 12-Hr Hard News (MORNING & EVENING) + 24-Hr Flagship All-Female Shows (PINK_BULLETIN & OWLS_BOX)
EDITION_CONFIG = {
    "MORNING": {
        "show_name": "MORNING RISER",
        "mode": "NEWS",
        "min_seconds": SHOW_MIN_SECONDS,
        "max_seconds": SHOW_MAX_SECONDS,
        "news_count": 8,
        "bonus_label": "~1-Min (~60s) Headlines Mini-Reel + 2 Expert Data Analysts (Ananya & Meera) Deducing Top 8 Mini-Reel Stories from Metrics, History & Ground Reality + Expanded 12-Rashi, Weather/Travel, Bullion & Dalal Street",
    },
    "PINK_BULLETIN": {
        "show_name": "PINK BULLETIN",
        "mode": "PINK_F2F",
        "min_seconds": SHOW_MIN_SECONDS,
        "max_seconds": SHOW_MAX_SECONDS,
        "news_count": 8,
        "bonus_label": "~1-Min (~60s) Highlights Mini-Reel + Comforting, Intimate 2-Sister Safe Space for Girls (Nandini & Sohini + Optional Global Guest) across 8 Full Mini-Reel Pillars",
    },
    "EVENING": {
        "show_name": "QUICK EVENING BITES",
        "mode": "NEWS",
        "min_seconds": SHOW_MIN_SECONDS,
        "max_seconds": SHOW_MAX_SECONDS,
        "news_count": 5,
        "bonus_label": "~1-Min (~60s) Headlines Mini-Reel + 2 Expert Data Analysts (Ananya & Meera) Deducing Top 5 Mini-Reel Stories from Metrics, History & Current Reality + Expanded Markets, Bullion, Weather/Travel, Dinner & Watchlist",
    },
    "OWLS_BOX": {
        "show_name": "OWL'S BOX",
        "mode": "OWLS_ADDA",
        "min_seconds": SHOW_MIN_SECONDS,
        "max_seconds": SHOW_MAX_SECONDS,
        "news_count": 6,
        "bonus_label": "~1-Min (~60s) Highlights Mini-Reel + Comforting, Relaxing Shared Hostel-Room Unwind of 5 Kindergarten Best Friends (Shreya, Koel, Mohua, Riya & Puja) across 6 Full Mini-Reel Pillars",
    },
}


def get_current_edition(override: str = "") -> tuple[str, str]:
  now_ist = datetime.now(IST)
  date_str = now_ist.strftime("%Y-%m-%d")
  raw = (override or "").strip().upper()
  if raw == "MORNING":
    slot = "MORNING"
  elif raw == "EVENING":
    slot = "EVENING"
  elif raw in ("AFTERNOON", "PINK", "PINK_BULLETIN"):
    slot = "PINK_BULLETIN"
  elif raw in ("NIGHTLY", "OWLS", "OWLS_BOX"):
    slot = "OWLS_BOX"
  else:
    hr = now_ist.hour
    if 5 <= hr < 12:
      slot = "MORNING"
    elif 12 <= hr < 17:
      slot = "PINK_BULLETIN"
    elif 17 <= hr < 21:
      slot = "EVENING"
    else:
      slot = "OWLS_BOX"
  return f"{date_str}_{slot}", slot


def load_gemini_keys(cred_path: str = CREDENTIALS_PATH) -> List[str]:
  keys: List[str] = []
  for path in [cred_path, os.path.join(os.getcwd(), "api_credentials.json")]:
    if os.path.isfile(path):
      with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
      if isinstance(data.get("gemini_api_keys"), list):
        keys.extend(
            [k.strip() for k in data["gemini_api_keys"] if isinstance(k, str) and k.strip()]
        )
      single = data.get("gemini_api_key")
      if isinstance(single, str) and single.strip() and single.strip() not in keys:
        keys.append(single.strip())
      break
  env_key = os.environ.get("GEMINI_API_KEY", "").strip()
  if env_key and env_key not in keys:
    keys.append(env_key)
  if not keys:
    raise RuntimeError(f"No Gemini API keys found in '{cred_path}'.")
  # Prioritize the most recently added key first
  keys.reverse()
  return keys


# --- Live Grounding Data Fetchers (Weather, NSE Gainers/Losers, Gold & Silver) ---
def fetch_live_india_weather() -> dict:
  from concurrent.futures import ThreadPoolExecutor, as_completed

  cities = {
      "Kolkata - Alipore": (22.5319, 88.3324),
      "Kolkata - Dum Dum": (22.6352, 88.4143),
      "Kolkata - Salt Lake": (22.5833, 88.4167),
      "Kolkata - Behala": (22.4955, 88.3106),
      "Puri (Odisha Coast)": (19.8135, 85.8312),
      "Darjeeling (WB Hills)": (27.0410, 88.2663),
      "Shimla (Himachal Hills)": (31.1048, 77.1734),
      "Shantiniketan (Bolpur)": (23.6708, 87.6823),
      "Siliguri (North Bengal)": (26.7271, 88.3953),
      "Durgapur (West Bengal)": (23.5158, 87.3080),
      "Malda (North Bengal)": (25.0119, 88.1433),
      "New Delhi": (28.6139, 77.2090),
      "Mumbai": (19.0760, 72.8777),
      "Bengaluru": (12.9716, 77.5946),
      "Chennai": (13.0827, 80.2707),
      "Hyderabad": (17.3850, 78.4867),
      "Varanasi": (25.3176, 82.9739),
  }
  print(f"[Step 2 | Weather] Fetching live 2-day Open-Meteo forecast for {len(cities)} stations (4 Kolkata zones + 13 cities)...", flush=True)

  def _parse_om(r: dict) -> dict:
    cur = r.get("current", {})
    daily = r.get("daily", {})
    return {
        "humidity_pct": cur.get("relative_humidity_2m"),
        "wind_kmh": cur.get("wind_speed_10m"),
        "last_night_or_tonight_chill_min_c": (daily.get("temperature_2m_min") or [None])[0],
        "today_afternoon_warm_max_c": (daily.get("temperature_2m_max") or [None])[0],
        "today_rain_prob_pct": (daily.get("precipitation_probability_max") or [None])[0],
        "tomorrow_morning_chill_min_c": (daily.get("temperature_2m_min") or [None, None])[1],
        "tomorrow_afternoon_warm_max_c": (daily.get("temperature_2m_max") or [None, None])[1],
        "tomorrow_rain_prob_pct": (daily.get("precipitation_probability_max") or [None, None])[1],
    }

  raw_map: dict[str, dict] = {}
  city_items = list(cities.items())
  # 1. Single batched Open-Meteo call fetches all 17 stations at once (avoids free-API 429 concurrency limits)
  try:
    lats = ",".join(str(lat) for _, (lat, _) in city_items)
    lons = ",".join(str(lon) for _, (_, lon) in city_items)
    batch_url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lats}&longitude={lons}"
        f"&current=temperature_2m,relative_humidity_2m,wind_speed_10m"
        f"&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max"
        f"&timezone=Asia%2FKolkata&forecast_days=2"
    )
    resp_b = requests.get(batch_url, timeout=12)
    if resp_b.status_code == 200:
      data_b = resp_b.json()
      if isinstance(data_b, list) and len(data_b) == len(city_items):
        for (c_name, _), item_b in zip(city_items, data_b):
          if isinstance(item_b, dict) and item_b.get("daily"):
            raw_map[c_name] = _parse_om(item_b)
  except Exception:
    pass

  # 2. Gentle sequential retry fallback ONLY for any station still missing
  missing_cities = [(c, coords) for c, coords in city_items if c not in raw_map]
  for city, (lat, lon) in missing_cities:
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,relative_humidity_2m,wind_speed_10m"
        f"&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max"
        f"&timezone=Asia%2FKolkata&forecast_days=2"
    )
    for attempt in range(2):
      try:
        r = requests.get(url, timeout=8)
        if r.status_code == 200:
          j = r.json()
          if isinstance(j, dict) and j.get("daily"):
            raw_map[city] = _parse_om(j)
            break
      except Exception:
        pass
      time.sleep(0.5 * (attempt + 1))

  # Preserve clean Kolkata-first order
  results = {city: raw_map[city] for city in cities if city in raw_map}
  print(f"[Step 2 | Weather] Captured {len(results)}/{len(cities)} stations.", flush=True)
  return results


def fetch_topic_headlines(keywords: List[str], db_path: str = DB_PATH, limit: int = 10) -> List[str]:
  if not os.path.isfile(db_path):
    return []
  conn = sqlite3.connect(db_path)
  where_clause = " OR ".join(["title LIKE ?" for _ in keywords])
  params = [f"%{kw}%" for kw in keywords]
  rows = conn.execute(
      f"SELECT source, title, summary, published_at FROM articles WHERE {where_clause} ORDER BY fetched_at DESC LIMIT ?",
      [*params, limit],
  ).fetchall()
  conn.close()
  out: List[str] = []
  for src, title, summary, pub in rows:
    t_clean = sanitize_scraped_text(title or "")[:160]
    s_clean = sanitize_scraped_text(summary or "")[:200]
    if not t_clean:
      continue
    dt_pfx = f"[{str(pub or '')[:10]}] " if str(pub or "").strip() else ""
    src_pfx = f"({src}) " if src else ""
    line = f"{dt_pfx}{src_pfx}{t_clean}"
    if s_clean and s_clean.lower() not in t_clean.lower():
      line = f"{line} — {s_clean}"
    out.append(line)
  return out


def fetch_live_utility_candidates(
    bucket: str,
    keys: Optional[List[str]] = None,
    limit: int = 8,
    db_path: str = DB_PATH,
) -> List[dict]:
  """Gathers UNUSED non-news Food/Travel/Astrology items (NO age cap), transliterates bn/hi->en, and deduplicates against last 31 days."""
  if not os.path.isfile(db_path):
    return []
  conn = sqlite3.connect(db_path)
  conn.row_factory = sqlite3.Row
  ensure_aired_history_table(conn)
  rows = conn.execute(
      """
      SELECT article_id, source, region, lang, bucket, title, summary, url, published_at, canonical_en, event_fingerprint
      FROM articles
      WHERE processed = 0 AND bucket = ?
      ORDER BY
        CASE WHEN region = 'WEST_BENGAL' THEN 0 WHEN region = 'INDIA' THEN 1 ELSE 2 END,
        CASE WHEN source LIKE 'YT %' THEN 0 ELSE 1 END,
        fetched_at DESC
      LIMIT ?
      """,
      (bucket, limit * 5),
  ).fetchall()
  conn.close()
  if not rows:
    return []

  raw_items = []
  for r in rows:
    d = dict(r)
    d["all_sources"] = [d["source"]]
    d["buzz_count"] = 1
    d["related_ids"] = []
    raw_items.append(d)

  if keys:
    raw_items = canonicalize_and_fingerprint_candidates(raw_items, keys, edition_slot="UTILITY", db_path=db_path)
  aired_31d = fetch_recently_aired_stories(db_path=db_path, hours=744, limit=250, show_mode="ALL")
  clean_items = deduplicate_and_cluster_candidates(raw_items, aired_31d, edition_slot="UTILITY")

  picked: List[dict] = []
  src_cnt: dict[str, int] = {}
  for c in clean_items:
    src = str(c.get("source") or "")
    if src_cnt.get(src, 0) >= 2:
      continue
    src_cnt[src] = src_cnt.get(src, 0) + 1
    picked.append({
        "article_id": c["article_id"],
        "source": src,
        "region": c["region"],
        "title_en": sanitize_scraped_text(c.get("canonical_en") or c.get("title") or "")[:180],
        "event_fingerprint": sanitize_scraped_text(c.get("event_fingerprint") or "")[:140],
        "research_notes": sanitize_scraped_text(c.get("summary") or "")[:380],
    })
    if len(picked) >= limit:
      break
  return picked


def fetch_yahoo_quote(symbol: str) -> dict:
  try:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range=2d"
    r = _ED_HTTP.get(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        timeout=(4, 7),
    )
    if r.status_code != 200:
      return {}
    resp = r.json()
    meta = resp["chart"]["result"][0]["meta"]
    price = float(meta.get("regularMarketPrice", 0))
    prev = float(meta.get("chartPreviousClose", price) or price)
    chg_pct = round(((price - prev) / prev) * 100, 2) if prev else 0.0
    return {
        "symbol": symbol.replace(".NS", ""),
        "price": round(price, 2),
        "prev_close": round(prev, 2),
        "change_pct": chg_pct,
        "day_high": meta.get("regularMarketDayHigh"),
        "day_low": meta.get("regularMarketDayLow"),
    }
  except Exception:
    return {}


def fetch_live_nse_movers() -> dict:
  """Fetches Nifty/BankNifty + scans 20 Nifty 50 stocks in parallel to extract today's top gainers & losers."""
  from concurrent.futures import ThreadPoolExecutor

  print("[Step 2 | Markets] Fetching live Nifty 50, Sensex, Bank Nifty, India VIX & 20 stocks in parallel...", flush=True)
  idx_syms = [
      ("NIFTY_50", "%5ENSEI"),
      ("SENSEX", "%5EBSESN"),
      ("BANK_NIFTY", "%5ENSEBANK"),
      ("INDIA_VIX", "%5EINDIAVIX"),
  ]
  basket = [
      "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
      "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "LT.NS", "AXISBANK.NS",
      "KOTAKBANK.NS", "SUNPHARMA.NS", "MARUTI.NS", "TATAMOTORS.NS", "NTPC.NS",
      "ONGC.NS", "TITAN.NS", "BAJFINANCE.NS", "WIPRO.NS", "ADANIENT.NS",
  ]
  with ThreadPoolExecutor(max_workers=6) as m_pool:
    idx_res = list(m_pool.map(lambda pair: (pair[0], fetch_yahoo_quote(pair[1])), idx_syms))
    stock_res = list(m_pool.map(fetch_yahoo_quote, basket))
  indices = dict(idx_res)
  quotes = [q for q in stock_res if q and q.get("price")]
  print(f"[Step 2 | Markets] Priced {len(quotes)}/{len(basket)} Nifty 50 stocks cleanly.", flush=True)
  quotes.sort(key=lambda x: x.get("change_pct", 0), reverse=True)
  top_gainers = quotes[:4]
  top_losers = list(reversed(quotes[-4:])) if len(quotes) >= 4 else []

  buy_setups = []
  for q in top_gainers[:2]:
    p = float(q["price"])
    dl = float(q.get("day_low") or p * 0.985)
    dh = float(q.get("day_high") or p * 1.01)
    dip_entry = round(dl + (p - dl) * 0.45, 1) if p > dl else round(p * 0.992, 1)
    target = round(max(p, dh) * 1.022, 1)
    buy_setups.append({
        "symbol": q["symbol"],
        "action": "BUY ON DIPS",
        "current_price_inr": p,
        "change_pct": q["change_pct"],
        "buy_zone_inr": dip_entry,
        "near_term_target_inr": target,
    })

  sell_avoid_setups = []
  for q in top_losers[:2]:
    p = float(q["price"])
    dh = float(q.get("day_high") or p * 1.015)
    sell_avoid_setups.append({
        "symbol": q["symbol"],
        "action": "SELL / AVOID FRESH BUYING",
        "current_price_inr": p,
        "change_pct": q["change_pct"],
        "resistance_inr": round(max(p, dh), 1),
    })

  return {
      "indices": indices,
      "top_gainers": top_gainers,
      "top_losers": top_losers,
      "buy_recommendations": buy_setups,
      "sell_avoid_recommendations": sell_avoid_setups,
  }


def _parse_inr_int(raw: str) -> int:
  s = re.sub(r"\.\d+", "", str(raw or ""))
  digits = re.sub(r"[^\d]", "", s)
  return int(digits) if digits else 0


def _scrape_kolkata_bullion_live() -> dict:
  """Fetches exact live Kolkata 24K/22K Gold (10g) & Silver (1kg) from neutral financial benchmarks (Groww -> Goodreturns -> IBJA)."""
  hdrs = {
      "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
      "Accept-Language": "en-IN,en;q=0.9",
  }
  found: dict = {}

  # Tier 1: Groww Kolkata Gold & Silver (neutral financial rate benchmark)
  try:
    r_gg = requests.get("https://groww.in/gold-rates/gold-rate-today-in-kolkata", headers=hdrs, timeout=7)
    if r_gg.status_code == 200:
      soup = BeautifulSoup(r_gg.text, "html.parser")
      for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        if len(cells) >= 3 and re.match(r"^\s*10\s*gram", cells[0], re.I):
          m24 = re.search(r"₹?\s*([\d,]{5,8}(?:\.\d+)?)", cells[1])
          m22 = re.search(r"₹?\s*([\d,]{5,8}(?:\.\d+)?)", cells[2])
          v24 = _parse_inr_int(m24.group(1)) if m24 else 0
          v22 = _parse_inr_int(m22.group(1)) if m22 else 0
          if 50000 <= v24 <= 350000:
            found["gold_24k_10g_inr_est"] = v24
            found["rate_source"] = "GROWW_KOLKATA"
          if 45000 <= v22 <= 330000:
            found["gold_22k_10g_inr_est"] = v22
          if found.get("gold_24k_10g_inr_est"):
            break
  except Exception:
    pass

  try:
    r_gs = requests.get("https://groww.in/silver-rates/silver-rates-in-kolkata", headers=hdrs, timeout=7)
    if r_gs.status_code == 200:
      soup = BeautifulSoup(r_gs.text, "html.parser")
      for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        if len(cells) >= 2 and re.match(r"^\s*(?:1\s*kg|1000\s*gram)", cells[0], re.I):
          m_px = re.search(r"₹?\s*([\d,]{5,8}(?:\.\d+)?)", cells[1])
          val = _parse_inr_int(m_px.group(1)) if m_px else 0
          if 50000 <= val <= 450000:
            found["silver_1kg_inr_est"] = val
            break
  except Exception:
    pass

  # Tier 2: Goodreturns Kolkata (fills any missing 24K / 22K / Silver)
  if not found.get("gold_24k_10g_inr_est"):
    try:
      r_g = requests.get("https://www.goodreturns.in/gold-rates/kolkata.html", headers=hdrs, timeout=7)
      if r_g.status_code == 200:
        soup = BeautifulSoup(r_g.text, "html.parser")
        for tbl in soup.find_all("table"):
          t_txt = tbl.get_text(" ", strip=True)
          is_24 = bool(re.search(r"24\s*(?:Carat|Karat|K)\b", t_txt, re.I))
          is_22 = bool(re.search(r"22\s*(?:Carat|Karat|K)\b", t_txt, re.I))
          if not (is_24 ^ is_22):
            prev_h = tbl.find_previous(["h1", "h2", "h3", "h4", "div", "p"])
            h_txt = prev_h.get_text(" ", strip=True) if prev_h else ""
            is_24 = bool(re.search(r"24\s*(?:Carat|Karat|K)\b", h_txt, re.I))
            is_22 = bool(re.search(r"22\s*(?:Carat|Karat|K)\b", h_txt, re.I))
          if not (is_24 ^ is_22):
            continue
          for tr in tbl.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            if len(cells) >= 2 and re.match(r"^\s*10\s*gram", cells[0], re.I):
              m_px = re.search(r"₹?\s*([\d,]{5,8})", cells[1])
              val = _parse_inr_int(m_px.group(1)) if m_px else 0
              if 50000 <= val <= 350000:
                found["gold_24k_10g_inr_est" if is_24 else "gold_22k_10g_inr_est"] = val
                found.setdefault("rate_source", "GOODRETURNS_KOLKATA")
                break
    except Exception:
      pass

  if not found.get("silver_1kg_inr_est"):
    try:
      r_s = requests.get("https://www.goodreturns.in/silver-rates/kolkata.html", headers=hdrs, timeout=7)
      if r_s.status_code == 200:
        soup = BeautifulSoup(r_s.text, "html.parser")
        for tr in soup.find_all("tr"):
          cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
          if len(cells) >= 2 and re.match(r"^\s*(?:1\s*kg|1000\s*gram)", cells[0], re.I):
            m_px = re.search(r"₹?\s*([\d,]{5,8})", cells[1])
            val = _parse_inr_int(m_px.group(1)) if m_px else 0
            if 50000 <= val <= 450000:
              found["silver_1kg_inr_est"] = val
              break
    except Exception:
      pass

  # Tier 3: IBJA official India bullion association benchmark
  if not (found.get("gold_24k_10g_inr_est") and found.get("silver_1kg_inr_est")):
    try:
      r_ib = requests.get("https://ibjarates.com/", headers=hdrs, timeout=7)
      if r_ib.status_code == 200:
        plain = re.sub(r"\s+", " ", BeautifulSoup(r_ib.text, "html.parser").get_text(" ", strip=True))
        m999 = re.search(r"Fine\s*Gold\s*\(?999\)?[^\d]{1,25}([\d,]{5,7})", plain, re.I)
        m916 = re.search(r"22K\s*\(?916\)?[^\d]{1,25}([\d,]{5,7})", plain, re.I)
        msil = re.search(r"Silver\s*\(?999\)?[^\d]{1,25}([\d,]{5,7})", plain, re.I)
        if m999 and not found.get("gold_24k_10g_inr_est"):
          v = _parse_inr_int(m999.group(1))
          if 50000 <= v <= 350000:
            found["gold_24k_10g_inr_est"] = v
            found["rate_source"] = "IBJA_INDIA"
        if m916 and not found.get("gold_22k_10g_inr_est"):
          v = _parse_inr_int(m916.group(1))
          if 45000 <= v <= 330000:
            found["gold_22k_10g_inr_est"] = v
        if msil and not found.get("silver_1kg_inr_est"):
          v = _parse_inr_int(msil.group(1))
          if 50000 <= v <= 450000:
            found["silver_1kg_inr_est"] = v
    except Exception:
      pass

  # Platinum (Kolkata): Goodreturns Kolkata -> BankBazaar Kolkata
  try:
    r_pt = requests.get("https://www.goodreturns.in/platinum-rate-in-kolkata.html", headers=hdrs, timeout=7)
    if r_pt.status_code == 200:
      soup = BeautifulSoup(r_pt.text, "html.parser")
      for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        if len(cells) >= 2 and re.match(r"^\s*10(?:\s*gram(?:s)?)?\s*$", cells[0], re.I):
          m_px = re.search(r"₹?\s*([\d,]{4,7})", cells[1])
          val = _parse_inr_int(m_px.group(1)) if m_px else 0
          if 20000 <= val <= 150000:
            found["platinum_10g_inr_est"] = val
            found["platinum_1g_inr_est"] = round(val / 10)
            found["platinum_source"] = "GOODRETURNS_KOLKATA"
            break
  except Exception:
    pass

  if not found.get("platinum_10g_inr_est"):
    try:
      r_pb = requests.get("https://www.bankbazaar.com/platinum-price-kolkata.html", headers=hdrs, timeout=7)
      if r_pb.status_code == 200:
        plain = re.sub(r"\s+", " ", BeautifulSoup(r_pb.text, "html.parser").get_text(" ", strip=True))
        m_pt10 = re.search(r"10\s*Grams?\)?\s*[:\-]?\s*₹\s*([\d,]{4,7})", plain, re.I)
        val = _parse_inr_int(m_pt10.group(1)) if m_pt10 else 0
        if 20000 <= val <= 150000:
          found["platinum_10g_inr_est"] = val
          found["platinum_1g_inr_est"] = round(val / 10)
          found["platinum_source"] = "BANKBAZAAR_KOLKATA"
    except Exception:
      pass

  # Diamond (Kolkata): Daily 1-carat studded/melee benchmark + verified 4Cs solitaire ranges
  try:
    r_dm = requests.get("https://www.gold-rate.co.in/diamond-rates/kolkata-diamond-rate-today/", headers=hdrs, timeout=7)
    if r_dm.status_code == 200:
      soup = BeautifulSoup(r_dm.text, "html.parser")
      for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        if len(cells) >= 2 and re.match(r"^\s*1\s*Carat\s*$", cells[0], re.I):
          m_px = re.search(r"(?:Rs\.?|₹)\s*([\d,]{5,8}(?:\.\d+)?)", cells[1], re.I)
          val = _parse_inr_int(m_px.group(1)) if m_px else 0
          if 25000 <= val <= 250000:
            found["diamond_1ct_base_inr"] = val
            found["diamond_source"] = "KOLKATA_DIAMOND_BENCHMARK"
            break
  except Exception:
    pass

  # Sanity check 22K vs 24K ratio (must be ~91.6%)
  if found.get("gold_24k_10g_inr_est"):
    g24 = found["gold_24k_10g_inr_est"]
    g22 = found.get("gold_22k_10g_inr_est", 0)
    if not (0.89 * g24 <= g22 <= 0.94 * g24):
      found["gold_22k_10g_inr_est"] = round(g24 * 0.916)
  return found


def fetch_live_bullion_inr() -> dict:
  print("[Step 2 | Bullion] Fetching live Kolkata Gold, Silver, Platinum & Diamond + USD/INR cues...", flush=True)
  live_kol = _scrape_kolkata_bullion_live()
  gold_usd = fetch_yahoo_quote("GC=F")
  silver_usd = fetch_yahoo_quote("SI=F")
  plat_usd = fetch_yahoo_quote("PL=F")
  usdinr = fetch_yahoo_quote("INR=X")
  fx = usdinr.get("price", 84.5)
  out = {
      "usd_inr": fx,
      "rate_source": live_kol.get("rate_source", "COMEX_KOLKATA_CALIBRATED"),
  }

  if live_kol.get("gold_24k_10g_inr_est"):
    out["gold_24k_10g_inr_est"] = live_kol["gold_24k_10g_inr_est"]
    out["gold_22k_10g_inr_est"] = live_kol["gold_22k_10g_inr_est"]
  elif gold_usd.get("price"):
    inr_per_10g_24k = round((gold_usd["price"] * fx / 31.1035) * 10 * 1.168)
    out["gold_24k_10g_inr_est"] = inr_per_10g_24k
    out["gold_22k_10g_inr_est"] = round(inr_per_10g_24k * 0.916)
  if gold_usd.get("price"):
    out["gold_global_change_pct"] = gold_usd.get("change_pct")

  if live_kol.get("silver_1kg_inr_est"):
    out["silver_1kg_inr_est"] = live_kol["silver_1kg_inr_est"]
  elif silver_usd.get("price"):
    out["silver_1kg_inr_est"] = round((silver_usd["price"] * fx / 31.1035) * 1000 * 1.245)
  if silver_usd.get("price"):
    out["silver_global_change_pct"] = silver_usd.get("change_pct")

  if live_kol.get("platinum_10g_inr_est"):
    out["platinum_10g_inr_est"] = live_kol["platinum_10g_inr_est"]
    out["platinum_1g_inr_est"] = live_kol["platinum_1g_inr_est"]
  elif plat_usd.get("price"):
    pt_10g = round((plat_usd["price"] * fx / 31.1035) * 10 * 1.005)
    out["platinum_10g_inr_est"] = pt_10g
    out["platinum_1g_inr_est"] = round(pt_10g / 10)
  if plat_usd.get("price"):
    out["platinum_global_change_pct"] = plat_usd.get("change_pct")

  # Diamond (1 Carat): Kolkata studded/melee base + transparent 4Cs Natural & Lab-Grown solitaire ranges
  out["diamond_1ct_base_inr"] = live_kol.get("diamond_1ct_base_inr", 65000)
  out["diamond_1ct_natural_solitaire_inr"] = "₹2.6L - ₹3.8L (G-I, SI-VS)"
  out["diamond_1ct_lab_grown_inr"] = "₹35,000 - ₹55,000 (IGI)"
  out["diamond_pricing_note"] = "Diamond rates vary by 4Cs (Cut, Color, Clarity, Carat); 3% GST & making charges extra."

  def _fmt_px(v):
    return f"{v:,}" if isinstance(v, (int, float)) else "--"

  print(
      f"[Step 2 | Bullion] Source={out['rate_source']} | "
      f"24K=₹{_fmt_px(out.get('gold_24k_10g_inr_est'))} | "
      f"22K=₹{_fmt_px(out.get('gold_22k_10g_inr_est'))} | "
      f"Silver=₹{_fmt_px(out.get('silver_1kg_inr_est'))}/kg | "
      f"Platinum=₹{_fmt_px(out.get('platinum_10g_inr_est'))}/10g | "
      f"Diamond 1ct Base=₹{_fmt_px(out.get('diamond_1ct_base_inr'))}",
      flush=True,
  )
  return out


def normalize_tokens(text: str) -> set[str]:
  words = re.findall(r"[\w]{3,}", text.lower())
  return {w for w in words if w not in STOPWORDS}


def _fast_headlines_match(
    low_a: str, tok_a: set[str], low_b: str, tok_b: set[str], threshold: float = 0.56
) -> bool:
  if not tok_a or not tok_b:
    return False
  overlap = len(tok_a & tok_b)
  if overlap == 0:
    return False
  min_len = min(len(tok_a), len(tok_b))
  jaccard = overlap / min_len
  if jaccard >= threshold:
    return True
  if jaccard < 0.25 and min_len > 3:
    return False
  return SequenceMatcher(None, low_a, low_b).ratio() >= 0.68


def headlines_match(title_a: str, title_b: str, threshold: float = 0.56) -> bool:
  return _fast_headlines_match(
      title_a.lower(), normalize_tokens(title_a), title_b.lower(), normalize_tokens(title_b), threshold
  )


def fetch_article_lead(url: str) -> str:
  if not url or "#" in url or not url.startswith("http") or "trends.google.com/trending/rss" in url:
    return ""
  try:
    resp = _ED_HTTP.get(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0"},
        timeout=(4, 7),
    )
    if resp.status_code != 200:
      return ""
    ctype = str(resp.headers.get("content-type") or "").lower()
    if "xml" in ctype or resp.text.lstrip()[:20].lower().startswith(("<?xml", "<rss")):
      return ""
    soup = BeautifulSoup(resp.text, "html.parser")
    container = soup.find("article") or soup.find("main") or soup
    paras = []
    for p in container.find_all("p"):
      txt = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
      if len(txt) > 55 and not txt.lower().startswith(("also read", "read more", "copyright")):
        paras.append(txt)
      if len(paras) >= 3:
        break
    return " ".join(paras)[:650]
  except Exception:
    return ""


def _extract_full_paragraphs(html: str) -> str:
  soup = BeautifulSoup(html, "html.parser")
  for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript"]):
    tag.decompose()
  container = soup.find("article") or soup.find("main") or soup
  skip_prefixes = (
      "also read", "read more", "read also", "copyright", "subscribe",
      "follow us", "click here", "download the", "watch:", "disclaimer",
  )
  paras: List[str] = []
  seen: set[str] = set()
  for p in container.find_all("p"):
    txt = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
    low = txt.lower()
    if len(txt) < 35 or low.startswith(skip_prefixes) or txt in seen:
      continue
    seen.add(txt)
    paras.append(txt)
  return "\n".join(paras)


def _build_story_search_query(st: dict, primary_title: str) -> str:
  raw = f"{st.get('category_slug', '')} {primary_title or st.get('flashpoint_summary', '')}"
  words = [w for w in re.findall(r"[A-Za-z0-9]{3,}", raw) if w.lower() not in STOPWORDS]
  unique_w = list(dict.fromkeys(words))[:8]
  return " ".join(unique_w)


def _discover_external_story_sources(
    st: dict,
    primary_title: str,
    seen_domains: set[str],
    max_extra: int = 4,
    custom_query: str = "",
    when_window: str = "2d",
) -> List[dict]:
  """Fans out across Google News RSS (IN English + Bengali for WB) & Bing News RSS for outlet-neutral depth."""
  query = custom_query.strip() if custom_query.strip() else _build_story_search_query(st, primary_title)
  if len(query) < 6 or max_extra <= 0:
    return []

  q_enc = quote_plus(query)
  win_clause = f"+when:{when_window}" if when_window else ""
  feed_urls = [
      ("Google News IN", f"https://news.google.com/rss/search?q={q_enc}{win_clause}&hl=en-IN&gl=IN&ceid=IN:en"),
      ("Bing News", f"https://www.bing.com/news/search?q={q_enc}&format=rss"),
  ]
  if str(st.get("region", "")).upper() == "WEST_BENGAL":
    feed_urls.insert(1, ("Google News BN", f"https://news.google.com/rss/search?q={q_enc}{win_clause}&hl=bn&gl=IN&ceid=IN:bn"))

  hdrs = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0"}
  ref_txt = (
      custom_query
      if custom_query.strip()
      else f"{primary_title} {st.get('flashpoint_summary', '')} {st.get('category_slug', '')}"
  )
  ref_low = ref_txt.lower()
  ref_tok = normalize_tokens(ref_txt)

  discovered: List[dict] = []
  for feed_lbl, furl in feed_urls:
    if len(discovered) >= max_extra:
      break
    try:
      resp = _ED_HTTP.get(furl, headers=hdrs, timeout=(4, 8))
      if resp.status_code != 200:
        continue
      parsed = feedparser.parse(resp.content)
      for entry in parsed.entries[:8]:
        if len(discovered) >= max_extra:
          break
        e_title = re.sub(r"\s+", " ", str(entry.get("title") or "")).strip()
        e_url = str(entry.get("link") or "").strip()
        if not e_title or not e_url.startswith("http"):
          continue
        e_tok = normalize_tokens(e_title)
        if not (e_tok & ref_tok) and not _fast_headlines_match(e_title.lower(), e_tok, ref_low, ref_tok, threshold=0.25):
          continue
        src_obj = entry.get("source")
        src_name = (src_obj.get("title") if isinstance(src_obj, dict) else getattr(src_obj, "title", "")) or feed_lbl
        dom = urlparse(e_url).netloc.replace("www.", "").lower()
        key_dom = src_name.lower() if "google.com" in dom or "bing.com" in dom else dom
        if key_dom in seen_domains:
          continue
        seen_domains.add(key_dom)
        raw_sum = BeautifulSoup(str(entry.get("summary") or ""), "html.parser").get_text(" ", strip=True)
        discovered.append({
            "source": str(src_name).strip(),
            "title": e_title,
            "summary": raw_sum[:500],
            "url": e_url,
        })
    except Exception:
      continue
  return discovered


def enrich_winners_with_full_articles(
    stories: List[dict],
    db_path: str = DB_PATH,
    expand_external: bool = True,
    edition_slot: str = "MORNING",
):
  """Deep-dives BOTH the main news AND every attached related news item across DB + multi-outlet RSS, scraping full bodies."""
  from concurrent.futures import ThreadPoolExecutor, as_completed

  if not os.path.isfile(db_path):
    return
  all_ids: List[str] = []
  for st in stories:
    if st.get("source_article_id"):
      all_ids.append(st["source_article_id"])
    all_ids.extend(st.get("related_article_ids") or [])
    for rel in (st.get("related_news_items") or []):
      if isinstance(rel, dict) and rel.get("article_id"):
        all_ids.append(str(rel["article_id"]).strip())
  unique_ids = list(dict.fromkeys(aid for aid in all_ids if aid and not aid.startswith("SPECIAL_")))

  conn = sqlite3.connect(db_path)
  conn.row_factory = sqlite3.Row
  by_id: dict[str, dict] = {}
  if unique_ids:
    ph = ",".join("?" for _ in unique_ids)
    rows = conn.execute(
        f"SELECT article_id, source, title, canonical_en, summary, url FROM articles WHERE article_id IN ({ph})",
        unique_ids,
    ).fetchall()
    by_id = {r["article_id"]: dict(r) for r in rows}

  slot_u_enr = str(edition_slot or "MORNING").upper()
  is_evergreen_batch = slot_u_enr in ("PINK_BULLETIN", "OWLS_BOX")
  _show_rank_slot_map = (
      {1: "BEAUTY_WEATHER", 2: "FASHION", 3: "BEAUTY_GLOBAL", 4: "LADIES_GYM", 5: "EATING_HABITS", 6: "SELFIE", 7: "OTT", 8: "WOMEN_WINS"}
      if slot_u_enr == "PINK_BULLETIN"
      else ({1: "OTT", 2: "SPORTS_OTT", 3: "CULINARY", 4: "WELLNESS", 5: "WELLNESS", 6: "REMEDY"} if slot_u_enr == "OWLS_BOX" else {})
  )
  db_lookback_hrs = 24 * 60 if is_evergreen_batch else 48
  ext_when = "30d" if is_evergreen_batch else "2d"
  cutoff_db = (datetime.now(timezone.utc) - timedelta(hours=db_lookback_hrs)).isoformat()
  recent_db_rows = [
      dict(r)
      for r in conn.execute(
          "SELECT article_id, source, title, canonical_en, summary, url FROM articles WHERE fetched_at >= ? ORDER BY fetched_at DESC LIMIT 700",
          (cutoff_db,),
      ).fetchall()
  ]
  conn.close()

  _trends_pfx_re = re.compile(r"^\s*trending\s+in\s*\([^)]*\)\s*:\s*", re.I)

  def _clean_match_title(raw_t: str) -> str:
    return _trends_pfx_re.sub("", str(raw_t or "")).strip()

  recent_indexed = [
      (
          r,
          _clean_match_title(r.get("canonical_en") or r.get("title") or "").lower(),
          normalize_tokens(_clean_match_title(r.get("canonical_en") or r.get("title") or "")),
      )
      for r in recent_db_rows
  ]

  story_sources: dict[int, List[dict]] = {}
  urls_to_fetch: dict[str, str] = {}
  url_owner_key: dict[str, tuple[int, str]] = {}

  for s_idx, st in enumerate(stories):
    rk = int(st.get("rank", s_idx + 1))
    items: List[dict] = []
    seen_urls: set[str] = set()
    main_domains: set[str] = set()

    def _append_source(rec_or_ext: dict, angle_tag: str, angle_domains: set[str]) -> bool:
      u_clean = str(rec_or_ext.get("url") or "").strip()
      if u_clean and u_clean in seen_urls:
        return False
      dom = urlparse(u_clean).netloc.replace("www.", "").lower() if u_clean else ""
      if dom and "google.com" not in dom and "bing.com" not in dom:
        if dom in angle_domains:
          return False
        angle_domains.add(dom)
      if u_clean:
        seen_urls.add(u_clean)
      items.append({
          "angle": angle_tag,
          "source": rec_or_ext.get("source", ""),
          "title": rec_or_ext.get("title", ""),
          "summary": rec_or_ext.get("summary", ""),
          "url": u_clean,
      })
      return True

    # Build explicit list of related news items (prefer structured related_news_items; fallback to bundled_sub_angles)
    rel_items: List[dict] = [
        r for r in (st.get("related_news_items") or [])
        if isinstance(r, dict) and str(r.get("headline") or "").strip()
    ][:3]
    if not rel_items:
      for sub_a in (st.get("bundled_sub_angles") or [])[:3]:
        s_txt = str(sub_a).strip()
        if s_txt:
          rel_items.append({"article_id": "", "headline": s_txt, "relationship": "RELATED_ANGLE", "search_query": s_txt})

    rel_aid_set = {str(r.get("article_id") or "").strip() for r in rel_items if str(r.get("article_id") or "").strip()}
    src_aid = str(st.get("source_article_id") or "").strip()
    primary_title = str((by_id.get(src_aid) or {}).get("title") or "")

    # 1. MAIN NEWS SOURCES (primary article + same-story related_article_ids + DB cross-matches + external RSS)
    main_aids = [src_aid] + [
        aid for aid in (st.get("related_article_ids") or [])
        if aid and aid != src_aid and aid not in rel_aid_set
    ]
    main_added = 0
    for aid in dict.fromkeys(x for x in main_aids if x in by_id):
      if _append_source(by_id[aid], "MAIN_NEWS", main_domains):
        main_added += 1

    primary_en_title = _clean_match_title((by_id.get(src_aid) or {}).get("canonical_en") or primary_title)
    main_ref = primary_en_title or str(st.get("flashpoint_summary") or "")
    m_low, m_tok = main_ref.lower(), normalize_tokens(main_ref)
    if m_tok:
      for cand, c_low, c_tok in recent_indexed:
        if main_added >= 5:
          break
        if _fast_headlines_match(c_low, c_tok, m_low, m_tok, threshold=0.45):
          if _append_source(cand, "MAIN_NEWS", main_domains):
            main_added += 1

    if expand_external and main_added < 4:
      for ext_it in _discover_external_story_sources(
          st, primary_title, set(main_domains), max_extra=4 - main_added, when_window=ext_when
      ):
        if _append_source(ext_it, "MAIN_NEWS", main_domains):
          main_added += 1

    # 2. RELATED NEWS DEEP DIVE (each related item gets its OWN domain tracker so e.g. TOI can cover both MB & EB!)
    rel_summary_map: List[dict] = []
    for r_i, rel in enumerate(rel_items, start=1):
      r_hl = str(rel.get("headline") or "").strip()
      r_type = str(rel.get("relationship") or "RELATED").strip().upper()
      r_aid = str(rel.get("article_id") or "").strip()
      r_query_raw = str(rel.get("search_query") or r_hl).strip()
      angle_tag = f"RELATED_NEWS_{r_i} ({r_type}): {r_hl}"
      rel_domains: set[str] = set()
      rel_added = 0

      if r_aid and r_aid in by_id:
        if _append_source(by_id[r_aid], angle_tag, rel_domains):
          rel_added += 1

      # Internal DB cross-match specifically for this related news item
      rl_low, rl_tok = r_hl.lower(), normalize_tokens(r_hl)
      if rl_tok:
        for cand, c_low, c_tok in recent_indexed:
          if rel_added >= 3:
            break
          if _fast_headlines_match(c_low, c_tok, rl_low, rl_tok, threshold=0.42):
            if _append_source(cand, angle_tag, rel_domains):
              rel_added += 1

      # External multi-outlet RSS deep dive specifically for this related news item
      if expand_external and rel_added < 3:
        clean_rq = " ".join([w for w in re.findall(r"[A-Za-z0-9]{2,}", r_query_raw) if w.lower() not in STOPWORDS][:8])
        if len(clean_rq) >= 6:
          for ext_r in _discover_external_story_sources(
              st, r_hl, set(rel_domains), max_extra=3 - rel_added, custom_query=clean_rq, when_window=ext_when
          ):
            if _append_source(ext_r, angle_tag, rel_domains):
              rel_added += 1

      rel_summary_map.append({"related_index": r_i, "relationship": r_type, "headline": r_hl, "sources_found": rel_added})

    st["total_news_map"] = {
        "main_headline": primary_title or str(st.get("flashpoint_summary") or ""),
        "main_sources_found": main_added,
        "related_news_dig": rel_summary_map,
    }

    target_cap = min(14, 5 + 3 * len(rel_items))
    story_sources[rk] = items[:target_cap]
    for it in story_sources[rk]:
      u = it["url"]
      if u.startswith("http") and "#" not in u and u not in urls_to_fetch:
        urls_to_fetch[u] = it.get("summary", "")
        url_owner_key[u] = (rk, it["angle"])

  print(
      f"[Step 2 | Total News Deep Fetch] Scraping {len(urls_to_fetch)} distinct URL(s) in parallel across "
      f"{len(stories)} winning stories (main + related news)...",
      flush=True,
  )
  fetched_body: dict[str, str] = {}
  hdrs = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0"}

  def _fetch_one_body(url: str) -> tuple[str, str]:
    if "news.google.com/" in url or "trends.google.com/trending/rss" in url:
      return url, ""
    try:
      resp = _ED_HTTP.get(url, headers=hdrs, timeout=(4, 9), allow_redirects=True)
      if resp.status_code == 200:
        ctype = str(resp.headers.get("content-type") or "").lower()
        if "xml" in ctype or resp.text.lstrip()[:20].lower().startswith(("<?xml", "<rss")):
          return url, ""
        return url, _extract_full_paragraphs(resp.text)
    except Exception:
      pass
    return url, ""

  thin_urls: List[str] = []
  with ThreadPoolExecutor(max_workers=10) as body_pool:
    futs = {body_pool.submit(_fetch_one_body, u): u for u in urls_to_fetch}
    for fut in as_completed(futs):
      u, body = fut.result()
      if len(body) >= 420:
        fetched_body[u] = body
      else:
        fetched_body[u] = body or urls_to_fetch.get(u, "")
        thin_urls.append(u)

  # Fair Playwright fallback budget (max 18 URLs total, ensuring 1 per angle gets priority before any angle gets a 2nd)
  playwright_needed: List[str] = []
  pw_per_angle: dict[tuple[int, str], int] = {}
  for u in thin_urls:
    if len(playwright_needed) >= 18:
      break
    akey = url_owner_key.get(u, (0, "MAIN_NEWS"))
    if pw_per_angle.get(akey, 0) < 1:
      playwright_needed.append(u)
      pw_per_angle[akey] = 1

  if playwright_needed:
    print(f"[Step 2 | Total News Deep Fetch] Headless browser fallback for {len(playwright_needed)} JS/redirect URL(s)...", flush=True)
    try:
      from playwright.sync_api import sync_playwright
      with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--disable-blink-features=AutomationControlled"])
        page = browser.new_page(user_agent=hdrs["User-Agent"])
        for url in playwright_needed:
          try:
            page.goto(url, wait_until="domcontentloaded", timeout=14000)
            page.wait_for_timeout(1100)
            body = _extract_full_paragraphs(page.content())
            if len(body) > len(fetched_body.get(url, "")):
              fetched_body[url] = body
          except Exception:
            pass
        browser.close()
    except Exception:
      pass

  for s_idx, st in enumerate(stories):
    rk = int(st.get("rank", s_idx + 1))
    dossier = []
    seen_leads: List[tuple[str, set[str]]] = []
    for it in story_sources.get(rk, []):
      full_txt = (fetched_body.get(it["url"]) or it.get("summary") or "").strip()
      if not full_txt:
        continue
      lead_snip = full_txt[:320].lower()
      lead_tok = normalize_tokens(lead_snip)
      if any(_fast_headlines_match(lead_snip, lead_tok, sl, st_t, threshold=0.78) for sl, st_t in seen_leads):
        continue
      seen_leads.append((lead_snip, lead_tok))
      dossier.append({
          "angle": it.get("angle", "MAIN_NEWS"),
          "source": it.get("source", ""),
          "headline": it.get("title", ""),
          "full_article_text": full_txt,
      })
    total_chars = sum(len(d["full_article_text"]) for d in dossier)
    seen_bf_doms = {
        urlparse(str(it.get("url") or "")).netloc.replace("www.", "").lower()
        for it in story_sources.get(rk, []) if it.get("url")
    }
    bf_core = " ".join(list(dict.fromkeys(
        w for w in re.findall(r"[A-Za-z0-9]{3,}", f"{st.get('category_slug', '')} {st.get('flashpoint_summary', '')}")
        if w.lower() not in STOPWORDS
    ))[:6])

    # 1. Cross-field companion research for ALL segments (News + Non-News)
    if expand_external and len(bf_core) >= 5:
      reg_u = _show_rank_slot_map.get(rk, str(st.get("region") or "").upper())
      cat_u = str(st.get("category") or "").upper()
      comp_suffix = ""
      comp_tag = "CROSS_FIELD_RESEARCH"
      comp_win = "30d" if is_evergreen_batch else "7d"

      if reg_u == "TRAVEL" or "TRAVEL" in cat_u:
        comp_suffix = "weather local food culture crowd budget safety route"
        comp_tag = "CROSS_FIELD_TRAVEL_WEATHER_FOOD_CULTURE"
      elif reg_u in ("CULINARY", "EATING_HABITS") or "KITCHEN" in cat_u or "NUTRITION" in cat_u:
        comp_suffix = "recipe pairing nutrition digestion side effects who should avoid"
        comp_tag = "CROSS_FIELD_FOOD_NUTRITION_CAUTIONS"
      elif reg_u in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL", "REMEDY") or any(k in cat_u for k in ("BEAUTY", "SKIN", "CARE", "REMEDY", "WIND-DOWN")):
        comp_suffix = "dermatologist doctor advice humidity skin type side effects precautions"
        comp_tag = "CROSS_FIELD_DERM_MEDICAL_CLIMATE"
      elif reg_u == "FASHION" or "FASHION" in cat_u or "STYLING" in cat_u:
        comp_suffix = "fabric climate comfort tailoring care budget styling"
        comp_tag = "CROSS_FIELD_FASHION_CLIMATE_COMFORT"
      elif reg_u == "LADIES_GYM" or "FITNESS" in cat_u or "MOVEMENT" in cat_u:
        comp_suffix = "physiotherapist form injury precaution recovery home alternative"
        comp_tag = "CROSS_FIELD_PHYSIO_RECOVERY_SAFETY"
      elif reg_u == "SELFIE" or "PORTRAIT" in cat_u or "FILMING" in cat_u:
        comp_suffix = "lighting angle lens framing privacy tips"
        comp_tag = "CROSS_FIELD_OPTICS_FRAMING_PRIVACY"
      elif reg_u in ("OTT", "ANIME"):
        comp_suffix = "review audience debate social impact dubbing worth watching"
        comp_tag = "CROSS_FIELD_CINEMA_CULTURE_VALUE"
      elif reg_u == "SPORTS_OTT" or cat_u == "SPORTS":
        comp_suffix = "pitch weather injury workload tactics history debate"
        comp_tag = "CROSS_FIELD_SPORTS_CONDITIONS_TACTICS"
      elif reg_u == "WOMEN_WINS" or "GROWTH" in cat_u:
        comp_suffix = "career finance legal rights tax workplace impact"
        comp_tag = "CROSS_FIELD_CAREER_FINANCE_RIGHTS"
      elif reg_u == "WELLNESS" or "TECH" in cat_u or "CURIOSITY" in cat_u:
        comp_suffix = "privacy security cost psychology science practical impact"
        comp_tag = "CROSS_FIELD_TECH_SCIENCE_ECONOMICS"
      elif cat_u in ("ECONOMY", "AVIATION") or reg_u in ("MARKETS", "BULLION"):
        comp_suffix = "inflation consumers rupee markets jobs policy impact India"
        comp_tag = "CROSS_FIELD_MACRO_WALLET_IMPACT"
      elif cat_u in ("WORLD AFFAIRS", "DEFENSE"):
        comp_suffix = "India oil trade flights diaspora border security economic impact"
        comp_tag = "CROSS_FIELD_GEOPOLITICS_INDIA_RIPPLE"
      elif cat_u in ("POLITICS", "CRIME"):
        comp_suffix = "legal precedent public impact budget accountability history"
        comp_tag = "CROSS_FIELD_LAW_CIVIC_ECONOMICS"
      elif cat_u in ("DISASTER", "HEALTH"):
        comp_suffix = "safety audit weather climate medical expert public cost prevention"
        comp_tag = "CROSS_FIELD_SAFETY_HEALTH_INFRA"
      elif cat_u == "SCIENCE & TECH":
        comp_suffix = "regulation privacy jobs consumer cost safety impact India"
        comp_tag = "CROSS_FIELD_TECH_POLICY_SOCIETY"
      else:
        comp_suffix = "economic social legal expert impact India"
        comp_tag = "CROSS_FIELD_GENERAL_IMPACT"

      if comp_suffix:
        comp_docs = _discover_external_story_sources(
            st, bf_core, seen_bf_doms, max_extra=2, custom_query=f"{bf_core} {comp_suffix}", when_window=comp_win
        )
        for ex_d in comp_docs:
          u_ex = str(ex_d.get("url") or "").strip()
          _, ex_body = _fetch_one_body(u_ex) if (u_ex.startswith("http") and "news.google.com/" not in u_ex) else (u_ex, "")
          ex_txt = (ex_body or ex_d.get("summary") or "").strip()
          if len(ex_txt) >= 100:
            dossier.append({
                "angle": comp_tag,
                "source": ex_d.get("source", ""),
                "headline": ex_d.get("title", ""),
                "full_article_text": ex_txt,
            })
        total_chars = sum(len(d["full_article_text"]) for d in dossier)

    # 2. Broader research backfill whenever any winning segment still has thin scraped info (<1200 chars)
    if expand_external and total_chars < 1200:
      bf_raw = " ".join([
          str(st.get("category_slug") or ""),
          str(st.get("flashpoint_summary") or ""),
          str(st.get("untold_backstory_and_debate") or "")[:140],
          " ".join(str(x) for x in (st.get("key_metrics_or_facts") or [])[:3]),
      ])
      bf_query = " ".join(dict.fromkeys(
          w for w in re.findall(r"[A-Za-z0-9]{3,}", bf_raw) if w.lower() not in STOPWORDS
      ))[:95]
      if len(bf_query) >= 8:
        extra_docs = _discover_external_story_sources(
            st, str(st.get("flashpoint_summary") or ""), seen_bf_doms, max_extra=3, custom_query=bf_query, when_window=ext_when
        )
        for ex_d in extra_docs:
          u_ex = str(ex_d.get("url") or "").strip()
          _, ex_body = _fetch_one_body(u_ex) if (u_ex.startswith("http") and "news.google.com/" not in u_ex) else (u_ex, "")
          ex_txt = (ex_body or ex_d.get("summary") or "").strip()
          if len(ex_txt) >= 120:
            dossier.append({
                "angle": "RESEARCH_BACKFILL",
                "source": ex_d.get("source", ""),
                "headline": ex_d.get("title", ""),
                "full_article_text": ex_txt,
            })
        total_chars = sum(len(d["full_article_text"]) for d in dossier)

    st["full_articles_dossier"] = dossier
    rel_cnt = len((st.get("total_news_map") or {}).get("related_news_dig") or [])
    print(
        f"[Step 2 | Total News Deep Fetch] Rank #{rk} ({st.get('category_slug', '')}): "
        f"{len(dossier)} source(s) across Main + {rel_cnt} related item(s), {total_chars} chars loaded.",
        flush=True,
    )


def attach_official_metrics_to_stories(stories: List[dict], db_path: str = DB_PATH) -> List[dict]:
  """Matches official government/central-bank releases in DB to each winning story & returns top macro indicators."""
  if not os.path.isfile(db_path):
    return []
  conn = sqlite3.connect(db_path)
  conn.row_factory = sqlite3.Row
  cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=14)).isoformat()
  off_rows = [
      dict(r)
      for r in conn.execute(
          """
          SELECT source, region, title, summary, published_at
          FROM articles
          WHERE bucket = 'OFFICIAL_METRICS' AND fetched_at >= ?
          ORDER BY fetched_at DESC
          LIMIT 600
          """,
          (cutoff_iso,),
      ).fetchall()
  ]
  conn.close()
  if not off_rows:
    return []

  indexed_off = [
      (r, normalize_tokens(f"{r.get('source', '')} {r.get('title', '')} {r.get('summary', '')}"))
      for r in off_rows
  ]
  for st in stories:
    rel_hls = [
        str(r.get("headline") or "")
        for r in (st.get("related_news_items") or [])
        if isinstance(r, dict)
    ]
    ref_blob = " ".join([
        str(st.get("category_slug", "")),
        str(st.get("category", "")),
        str(st.get("flashpoint_summary", "")),
        " ".join(rel_hls),
        " ".join(st.get("key_metrics_or_facts") or []),
    ])
    st_tok = normalize_tokens(ref_blob)
    st_reg = str(st.get("region", "INDIA")).upper()
    scored = []
    for r, o_tok in indexed_off:
      overlap = len(st_tok & o_tok)
      if overlap >= 2:
        reg_bonus = 1 if (st_reg in ("INDIA", "WEST_BENGAL") and r.get("region") == "INDIA") else 0
        scored.append((overlap + reg_bonus, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    matched = [
        {
            "official_agency": r["source"],
            "title": r["title"],
            "summary": (r.get("summary") or "")[:320],
            "published_at": str(r.get("published_at") or "")[:10],
        }
        for _, r in scored[:4]
    ]
    if matched:
      st["official_metrics_reference"] = matched
      print(f"[Step 2 | Official Metrics] Rank #{st.get('rank')} matched {len(matched)} official gov/central-bank release(s).", flush=True)

  # Top India & Global macro indicators for Markets/Economy segments
  macro_agencies = ("India RBI", "India PIB", "India SEBI", "India MoSPI", "US Federal Reserve", "US BLS", "IMF", "Eurozone ECB", "WTO")
  macro_picks = [
      {"agency": r["source"], "title": r["title"], "summary": (r.get("summary") or "")[:200]}
      for r in off_rows
      if any(r["source"].startswith(ag) for ag in macro_agencies)
  ][:10]
  return macro_picks


def clean_and_parse_json(raw_text: str) -> Any:
  clean = raw_text.strip()
  if clean.startswith("```"):
    clean = re.sub(r"^```[a-zA-Z]*\n", "", clean)
    clean = re.sub(r"\n```$", "", clean).strip()
  try:
    return json.loads(clean)
  except json.JSONDecodeError:
    if clean.startswith("{") and not clean.endswith("}"):
      last_brace = clean.rfind("}")
      if last_brace != -1:
        return json.loads(clean[: last_brace + 1] + "}")
    raise


# --- STAGE 1 SCHEMA: Gemini Call 1 (Prioritization & Deep Analytical Reasoning) ---
class RelatedNewsItem(BaseModel):
  article_id: str = Field(
      default="",
      description="Exact article_id from CANDIDATE STORIES if this related news appears in the candidate feed, else ''.",
  )
  headline: str = Field(
      description=(
          "Crisp factual headline of the related news item (e.g. 'PM Modi signed a trade deal with UK', "
          "'Farmers will get more benefit from the UK deal', or 'East Bengal made a draw against Bengaluru FC')."
      )
  )
  relationship: str = Field(
      description="Strictly one of: PARALLEL_EVENT, IMPACT_DETAIL, FOLLOW_ON, or COUNTER_REACTION."
  )
  search_query: str = Field(
      description="5 to 8 focused English keywords to deep-dive this specific related news item across outlets."
  )


class PrioritizedStoryBrief(BaseModel):
  rank: int
  source_article_id: str
  related_article_ids: List[str]
  source_name: str
  region: str = Field(description="WEST_BENGAL, INDIA, or WORLD")
  source_lang: str
  front_page_tier: str = Field(
      description="POLITICAL_FLASHPOINT, HOUSEHOLD_HEALTH_CLIMATE, SCANDAL_CRIME_FRAUD, BORDER_GEOPOLITICS_CYBER, or CULTURE_SPORTS_VIRAL"
  )
  category: str = Field(
      description="Exact matching category: POLITICS, DISASTER, AVIATION, ECONOMY, CRIME, HEALTH, WORLD AFFAIRS, SPORTS, ENTERTAINMENT, SCIENCE & TECH, or DEFENSE"
  )
  base_virality_score: int
  region_weight: int
  archetype_weight: int
  buzz_weight: int
  trp_score: int
  assigned_persona: str = Field(
      description="Exact anchor persona for Call 2 (e.g., 'Investigative Medical Correspondent', 'Courtroom Crime Investigator', 'Strategic Defense Analyst', 'Championship Sports Storyteller', 'Prime-Time Debate Moderator')"
  )
  flashpoint_summary: str = Field(
      description="Active-verb, named-entity factual summary of what happened right now"
  )
  untold_backstory_and_debate: str = Field(
      description=(
          "Deep analytical brief: for Health -> what didn't happen in the past vs now; "
          "for Scandal/Crime -> exact actions taken & how criminals are punished; "
          "for War -> history of the 2 rival parties & their allies; "
          "for Sports -> hardships/struggle making the winner a hero + tactical insights; "
          "for Politics -> the right vs wrong ideological clash."
      )
  )
  category_slug: str = Field(
      description="Short 1-3 word uppercase slug naming the story subject (e.g. 'NADIMUL HAQUE', 'MALDA DOUBLE MURDER', 'CYBER FRAUD', 'ISRAEL')"
  )
  fact_safety_caveat: str = Field(
      description=(
          "Explicit accuracy/legal guardrail when needed (e.g. 'West Bengal has NOT been officially renamed yet', "
          "'The allegations remain under investigation', or empty string '' if not needed)."
      )
  )
  civic_utility_tip: str = Field(
      description=(
          "Practical public-safety or consumer helpline tip if relevant (e.g. 'Never install APKs from unknown links. "
          "Report cyber fraud at 1930 or cybercrime.gov.in.'), or empty string '' if none."
      )
  )
  verdict_and_debate_question: str = Field(
      description=(
          "Real-world stakes + ONE genuine either/or civic dilemma (ZERO engagement bait like 'comment/like/share', "
          "NEVER stiff academic wording, NEVER use 'over chai')."
      )
  )
  is_major_update_to_aired: bool = Field(
      default=False,
      description=(
          "Set True ONLY if this covers an already-aired event AND a STANDALONE MAJOR BREAK happened ('news news' strong "
          "enough to run on its own with zero context — e.g. a NEW mine disaster, enraged locals taking revenge/attacking "
          "officials, mob violence, prison escape, or a top-level fall). Routine arrests, remands, bail, court orders, "
          "rescue tactics (borehole/camera/pumping), toll updates, or probes are strictly FALSE."
      ),
  )
  major_update_delta: str = Field(
      default="",
      description=(
          "If is_major_update_to_aired is True, state in 8-18 concrete words ONLY the brand-new standalone break "
          "(e.g. 'Another blast collapsed the second shaft' or 'Angry villagers stormed the mine office in revenge'). "
          "Leave '' for brand-new stories."
      ),
  )
  related_news_items: List[RelatedNewsItem] = Field(
      default_factory=list,
      description=(
          "0 to 3 genuinely related news items found in CANDIDATE STORIES (or directly linked follow-on/sibling angles) "
          "that belong inside this story's Total News deep dive — e.g. parallel deals ('PM Modi signed UK trade deal'), "
          "impact stories ('Farmers will get more benefit from the UK deal'), or sibling matches ('East Bengal drew against BFC' "
          "paired with 'Mohun Bagan drew against MCFC'). Leave [] if strictly standalone; NEVER attach unrelated news."
      ),
  )
  bundled_sub_angles: List[str] = Field(
      default_factory=list,
      description=(
          "Short list mirroring the headlines in related_news_items (kept for compatibility). Leave [] if standalone."
      ),
  )
  key_metrics_or_facts: List[str]


class TickerItem(BaseModel):
  article_id: str
  headline: str = Field(description="8-11 word uppercase ENGLISH wire flash")


class PrioritizedSlate(BaseModel):
  top_5_stories: List[PrioritizedStoryBrief] = Field(
      description="Ranked stories/briefs: return 8 for MORNING, 8 for PINK_BULLETIN, 5 for EVENING, or 6 for OWLS_BOX."
  )
  ticker_items: List[TickerItem]


class MasterSegmentPlan(BaseModel):
  story_rank: int
  importance_tier: str = Field(
      default="STANDARD",
      description="Strictly one of: FLAGSHIP (lead/must-watch centerpiece), HIGH (major impact), STANDARD (solid mini-reel), or COMPACT (tight sharp hit).",
  )
  purpose_and_format: str = Field(
      default="investigative mini-reel",
      description="Criterion 1 — Exact editorial purpose & delivery format (e.g. 'breaking investigative pitch', 'step-by-step home workshop', 'playful critics debate', 'policy breakdown', 'cozy bedtime unwind').",
  )
  complexity_depth: str = Field(
      default="BALANCED",
      description="Criterion 2 — Strictly one of: OVERVIEW (crisp top-level), BALANCED (dual-lens + stakes), or DEEP_TECHNICAL (multi-angle data, history, numbers, or end-to-end steps).",
  )
  visual_density: str = Field(
      default="MODERATE_CARDS",
      description="Criterion 5 — Strictly one of: SIMPLE_VISUAL (clean light cards), MODERATE_CARDS (2-3 bullets + 2 stats), or DATA_HEAVY_CHARTS (dense numbers/tables/step lists needing breathing room).",
  )
  interactivity_cue: str = Field(
      default="",
      description="Criterion 4 — Concrete interactivity/Q&A design for this segment (e.g. 'co-host skeptical Q&A pushback', 'live-test phone check', 'either/or viewer dilemma', 'sisterly reality-check banter').",
  )
  planned_wpm: int = Field(
      description="Criterion 6 — Exact spoken words-per-minute YOU assign to this specific segment based on its mood, complexity, pauses, and storytelling (typically 105-155 WPM; slower for dense numbers, solemn tragedies, relaxed Pink, or tired-enjoyful Owl's Box)."
  )
  delivery_pacing_note: str = Field(
      default="",
      description="Criterion 6 — Concise 8-18 word acting & storytelling pacing instruction (speed feel, pause rhythm, anecdote/rehook breath) shared with both Step 2 writers and Step 3 voice director.",
  )
  planned_slides: int = Field(
      description="Criterion 5 — Dynamic slide count (1 to 5 on News, 2 to 5 on Pink/Owl's) sized strictly by story importance, complexity, and visual density; NEVER divide equally."
  )
  target_words: int = Field(
      description="Tailored spoken word budget matching this segment's importance, planned_slides, and planned_wpm (consistent with whole-show time budget)."
  )
  transition_style: str = Field(
      description="Strictly one of: BATON_CUT (smooth 6-10 word curiosity bridge into next mini-reel), ROOM_CALLBACK (1-line warm sister/hostel link), or VISUAL_SFX_SNAP (crisp contrast pivot)."
  )
  editorial_rationale: str = Field(
      description="Concise 8-16 word senior-showrunner rationale citing why this segment earned its exact size, slides, and WPM."
  )


class MasterShowPlan(BaseModel):
  planned_total_minutes: float = Field(
      description=(
          f"Whole-show planned runtime in minutes: target average {SHOW_AVG_MIN_MINUTES:g} to {SHOW_AVG_MAX_MINUTES:g} minutes, "
          f"floor >= {SHOW_MIN_MINUTES:g} minutes, hard ceiling <= {SHOW_MAX_MINUTES:g} minutes."
      )
  )
  planned_show_wpm: int = Field(
      description=(
          "Overall baseline spoken WPM YOU choose for this edition based on show identity, time of day, and audience energy "
          "(e.g. brisk/alert for Morning News, steady for Evening unwind, relaxed/unhurried for Pink Bulletin, tired-and-enjoyful cozy pace for Owl's Box)."
      )
  )
  show_pacing_philosophy: str = Field(
      default="",
      description="1-2 sentence executive pacing & storytelling directive governing the entire panel (Step 2 writers & Step 3 voice director).",
  )
  intro_planned_wpm: int = Field(
      description="Spoken WPM YOU assign to the ~1-minute intro mini-reel (accounting for per-card SFX pockets and mood)."
  )
  intro_target_words: int = Field(
      description="~1-minute (~55-60s including SFX pockets) headlines/highlights mini-reel word budget derived from your intro_planned_wpm."
  )
  utility_planned_wpm: int = Field(
      default=0,
      description="For MORNING and EVENING ONLY: spoken WPM YOU assign to the data-heavy utility segments (Markets/Bullion/Weather/Rashifal); set 0 for PINK_BULLETIN and OWLS_BOX.",
  )
  utility_target_words: int = Field(
      default=0,
      description="For MORNING and EVENING ONLY: total planned words across the 2 utility segments sized to your utility_planned_wpm and show schedule; set 0 for PINK_BULLETIN and OWLS_BOX.",
  )
  outro_target_words: int = Field(
      default=44,
      description="Planned spoken word budget for outro_beat suited to this edition's tone and turn count.",
  )
  segments: List[MasterSegmentPlan] = Field(
      description="One senior-showrunner allocation for EVERY segment in the episode (sized strictly by importance and the 7 criteria — never equal)."
  )


# --- STAGE 2 SCHEMA: Gemini Call 2 (Articulation, Multi-Voice Dialogue, Emotion & BGM Direction) ---
class DialogueTurn(BaseModel):
  speaker: str = Field(
      description=(
          "Speaker uppercase first name: 'ANANYA' or 'MEERA' (Morning/Evening News — 2 expert data analysts); "
          "'NANDINI', 'SOHINI', or today's international female guest name (Pink Bulletin — 2 sisters); "
          "'SHREYA', 'KOEL', 'MOHUA', 'RIYA', 'PUJA', or 'DIDI' (Owl's Box — 4-5 kindergarten best friends living in the same hostel room, NO international guests)."
      )
  )
  voice_accent: str = Field(
      default="INDIA",
      description=(
          "Strictly 'INDIA' (or 'ELDER_INDIA' for DIDI) for MORNING, EVENING, and OWLS_BOX (ZERO international guests on Owl's Box!). "
          "For international female guests in PINK_BULLETIN ONLY, pick the matching accent code: KOREA, JAPAN, FRANCE, GERMANY, UK, "
          "IRELAND, SINGAPORE, HONG_KONG, PHILIPPINES, NIGERIA, KENYA, SOUTH_AFRICA, AUSTRALIA, NEW_ZEALAND, CANADA, or USA."
      ),
  )
  emotion: str = Field(
      description="Strictly one of: EMPATHETIC_SOFT, TENSE_URGENT, PROUD_TRIUMPHANT, PLAYFUL_TEASING, COZY_INTIMATE"
  )
  vocal_react: str = Field(
      default="",
      description=(
          "Optional micro-reaction tag for PINK_BULLETIN / OWLS_BOX ONLY (max 1 per beat, strictly '' on MORNING/EVENING): "
          "'', 'SOFT_CHUCKLE', 'WARM_SIGH', or 'SURPRISE_GASP'. NEVER write 'haha', 'hehe', or '*laughs*' in line."
      ),
  )
  sfx_cue: str = Field(
      default="",
      description=(
          "Optional literal studio SFX key for this exact turn (REQUIRED on beat_00_intro headline turns, optional on dramatic deep-dive turns): "
          "alarm, sigh, heartbeat, explosion, gunshot, slam, impact, glass_break, screech, wardrum, alert, clock, loot, coin, "
          "steam_engine, car, crowd_murmur, market, rain, heavyrain, thunder, wind, ocean, forest, crickets, cooking, dishes, "
          "cheer, disappointed, gasp, heartwarm, sparkle, chime, gong, bells, achievement, paper, whoosh. "
          "LITERAL EVENTS ONLY — never tag metaphors ('political explosion', 'tears running'). Leave '' if none."
      ),
  )
  line: str = Field(
      description=(
          "Tightly punctuated, expressive Kolkata Indian English using natural contractions ('let's', 'that's', 'it's', 'don't', 'you'll'). "
          "Actively use our full punctuation toolkit for real voice acting: '...' for suspense/thinking space, '—' for sharp pivots, "
          "'?!' for disbelief, '?' for hooks, '!' for punch, ':' before reveals, ';' for sharp contrasts, and tight ',' beats every 4-8 words. "
          "NEVER spam 'Wait...' or 'Hold on—' across turns—vary naturally using today's randomized pivot cues or clean direct speech! "
          "Write numbers/ratings/temps as CRISP DIGITS (e.g. '8.5/10', '25.1°C', '68%'). NEVER start a turn with the speaker's own name."
      )
  )


class VisualBeat(BaseModel):
  beat_number: int = Field(description="Sequential beat index starting at 1")
  beat_region: str = Field(
      default="",
      description=(
          "Optional beat-level sub-region override when a multi-topic segment switches domain "
          "(e.g. 'ASTROLOGY' for 12-Rashi beats inside Owl's Box Seg #6, 'ANIME' for anime/LitRPG slides inside Seg #1, "
          "'WELLNESS' for wildcard beats after Weather, 'BULLION' or 'MARKETS' inside News utilities). Leave '' to inherit parent segment region."
      ),
  )
  beat_category: str = Field(
      default="",
      description=(
          "Optional beat-level category badge when a multi-topic segment switches domain "
          "(e.g. '12 RASHI SNEAK PEEK', 'ANIME & LITRPG', 'GOLD, PLATINUM & GEMS', 'MARKET OPEN'). Leave '' to inherit parent segment category."
      ),
  )
  primary_subject: str = Field(
      default="",
      description=(
          "For non-news evergreen beats (OTT/Anime/Beauty/Fashion/Gym/Nutrition/Selfie/Achiever/Dinner/Travel/Remedy): "
          "exact short named subject(s) featured, separated by ' | ' if multiple "
          "(e.g. 'Chhaava | Paatal Lok S2 | Frieren', 'Palong Masoor Dal Soup', 'Moroccan Rhassoul Clay')."
      ),
  )
  card_style: str = Field(
      description="Strictly one of: HOOK_CARD (Beat 1), STAT_CALLOUT (Beat 2), IMPACT_CARD (Beat 3/4)"
  )
  emotion: str = Field(
      default="TENSE_URGENT",
      description="Primary emotional mood of this beat: EMPATHETIC_SOFT, TENSE_URGENT, PROUD_TRIUMPHANT, PLAYFUL_TEASING, or COZY_INTIMATE",
  )
  voice_rate: str = Field(
      description="Edge-TTS prosody rate for voice acting, e.g. '+8%' (urgent), '+2%' (grave/intimate), '+5%' (analytical), '+7%' (adda/sports)"
  )
  voice_pitch: str = Field(
      description="Edge-TTS prosody pitch for voice acting, e.g. '+2Hz' (urgent/proud), '-2Hz' (empathetic/grave), '+0Hz' (markets), '-1Hz' (cozy)"
  )
  bgm_mood: str = Field(
      description="Strictly one of: BREAKING_TENSION, DARK_INVESTIGATIVE, TRIUMPH_SPORTS, CULINARY_LIFESTYLE, AMBIENT_NIGHT"
  )
  sfx_cue: str = Field(
      default="",
      description=(
          "Optional situational SFX filename from studio library matching this beat's exact action/mood "
          "(e.g. 'explosion.mp3', 'glass_break.mp3', 'crowd_murmur.mp3', 'slam.mp3', 'wardrum.mp3', 'rain.mp3', "
          "'thunder.mp3', 'ocean.mp3', 'forest.mp3', 'wind1.mp3', 'car1.mp3', 'steam_engine.mp3', 'market.mp3', "
          "'coin.mp3', 'cooking1.mp3', 'cheer1.mp3', 'sparkle.mp3', 'chime.mp3', 'clock.mp3', 'paper1.mp3', "
          "'crickets.mp3', 'gasp.mp3', 'heartwarm.mp3', 'achievement.mp3', 'alert.mp3'). Leave '' if unsure."
      ),
  )
  dialogue_turns: List[DialogueTurn] = Field(
      description=(
          "STRICTLY REQUIRED NON-EMPTY LIST ON EVERY BEAT (NEVER []): for MORNING/EVENING News, Slide 1 is co-presented smoothly TOGETHER by ANANYA and MEERA "
          "(2-3 complementary turns) and Slides 2+ are analytical back-and-forth (3-4 turns). For PINK_BULLETIN & OWLS_BOX, emit "
          "4 to 6 natural turns per beat matching `slide_budgets` (never dump dialogue only into `narration` with empty `dialogue_turns`)."
      ),
  )
  hero_stat: str = Field(
      description=(
          "Bold 2-4 word uppercase metric/callout using CRISP DIGITS & SYMBOLS (e.g. 'NIFTY 25,620', '₹2.2 CRORE', "
          "'49 ARRESTED', 'AGE 21', '7.5-5.5 WIN'). NEVER spell numbers as words, NEVER invent cryptic acronyms."
      )
  )
  highlight_words: List[str] = Field(
      description=(
          "1-2 exact tokens COPIED VERBATIM from screen_headline where the SHARPEST ACTION, SHOCK, VERDICT, OR CHEEKY STING sits "
          "(e.g. ['BURNING'] in 'TEL AVIV BURNING IN PROTEST', ['LOOTED'] in 'GOVERNMENT GOT LOOTED', [':P'] in 'SISTERS SNUB NAQVI TOO :P', "
          "['BURNS'] in 'DHAKA BURNS AGAIN'). STRICTLY NEVER highlight flat city/actor/helper words ('TEL', 'AVIV', 'DHAKA', 'US', 'GOT', 'BENGAL')!"
      )
  )
  camera_angle: str = Field(
      description="One of: WIDE_STUDIO, OVER_SHOULDER_SCREEN, DESK_MEDIUM"
  )
  screen_tag: str = Field(
      description="Short English pill badge, e.g. 'WEST BENGAL • 1 OF 5', 'MORNING BRIEFING', 'ASTROLOGY', 'WEATHER'"
  )
  screen_headline: str = Field(
      description=(
          "RAZOR-SHARP 2 to 5 word (max 38 chars) COMPLETE BLADE TITLE — pen mightier than sword! Cut straight to the sting with ZERO diluting tails "
          "('DHAKA BURNS AGAIN' — NEVER add ': 9 DEAD'; 'TEL AVIV BURNING IN PROTEST' — continuous live action; 'GOVERNMENT GOT LOOTED'; "
          "'SISTERS SNUB NAQVI TOO :P' — cheeky ':P' allowed on snubs/satire!). NEVER end on a dangling preposition/article ('IN', 'OF', 'TO', 'FOR', 'WITH', 'THE') "
          "and NEVER write bloated melodrama ('MID-AIR TERROR? CHARTERED FLIGHT...')."
      )
  )
  screen_bullets: List[str] = Field(
      description=(
          "STRICTLY 2 distinct, non-repeating 2-4 word data chips with CRISP DIGITS (NEVER repeat the same number or word across both chips!)."
      )
  )
  card_takeaways: List[str] = Field(
      default_factory=list,
      description=(
          "STRICTLY 2 to 3 TELEGRAPHIC FORENSIC EVIDENCE FRAGMENTS (3-6 words each — raw numbers, culprits, dates, contradictions ONLY, "
          "e.g. '₹92 Cr siphoned via fake portals', '2nd charter glitch in 6 months'). NEVER write full prose sentences or AI summary slop "
          "('Official claim cites...', 'Global attention shifts...', 'Mirrored national standards') and NEVER duplicate spoken lines verbatim!"
      ),
  )
  visual_stats: List[str] = Field(
      default_factory=list,
      description=(
          "STRICTLY 0, 2, or 4 structured 'LABEL: VALUE' rows (NEVER 1 or 3 — odd counts leave an ugly blank grid hole!). "
          "Every number/fact MUST be spoken aloud in dialogue_turns and NEVER duplicate hero_stat. "
          "STRICTLY BANNED filler tiles: 'STATUS: ONGOING', 'ACTION: Compare...', 'STATUS: Body with...', 'NEXT MILESTONE: ...'. "
          "Leave [] on WEATHER & ASTROLOGY."
      ),
  )
  narration: str = Field(
      description=(
          "Natural, deeply reasoned Indian-English broadcast speech synced verbatim with dialogue_turns—NEVER shallow headline recitation, empty 'Exactly.'/'True, and...' openers, or mid-video greetings. "
          "Keep exact helplines, URLs, and scores readable for subtitles (e.g. '1930', 'cybercrime.gov.in', '7.5 to 5.5', never trailing '.0' like '₹2,266.0') "
          "—Step 3 converts them for voice automatically. Strictly follow the exact per-slide target_words, min_words, and max_words assigned in MASTER_SHOW_PLAN."
      )
  )


class MainStoryPackage(BaseModel):
  story_rank: int
  region: str = Field(
      description=(
          "WEST_BENGAL, INDIA, WORLD, ASTROLOGY, WEATHER, MARKETS, BULLION, CULINARY, SPORTS_OTT, WELLNESS, "
          "BEAUTY_WEATHER, BEAUTY_GLOBAL, FASHION, LADIES_GYM, EATING_HABITS, SELFIE, OTT, ANIME, WOMEN_WINS, TRAVEL, COMEBACK, or REMEDY"
      )
  )
  source_lang: str
  front_page_tier: str
  source_article_id: str
  related_article_ids: List[str]
  source_name: str
  category: str
  base_virality_score: int
  region_weight: int
  archetype_weight: int
  buzz_weight: int
  trp_score: int
  psychological_triggers: List[str]
  story_traits: List[str]
  category_slug: str = Field(
      description="Short 1-3 word uppercase category slug for description bullets (e.g. 'NADIMUL HAQUE', 'CYBER FRAUD', 'ISRAEL', 'MARKETS', 'KOLKATA GOLD & SILVER')"
  )
  fact_safety_caveat: str = Field(
      description="Explicit factual/legal disclaimer if applicable (e.g. 'The allegations remain under investigation'), else ''"
  )
  civic_utility_tip: str = Field(
      description="Actionable helpline/consumer survival tip if applicable (e.g. 'Report cyber fraud at 1930 or cybercrime.gov.in.'), else ''"
  )
  trp_reason: str
  beats: List[VisualBeat]


class BroadcastPackage(BaseModel):
  bulletin_title: str = Field(
      description="Punchy 5-7 word uppercase hook naming top 2-3 specific subjects (NEVER generic labels like 'Afternoon News')"
  )
  lead_boom_catchphrase: str = Field(
      description="Tight 3-6 word (under 42 chars) ALL-CAPS high-impact breaking catchphrase strictly about today's Story #1."
  )
  lead_teaser_summary: str = Field(
      description=(
          "3 crisp factual sentences explaining today's Story #1 with exact official/legal status, any required "
          "fact_safety_caveat, and ending with one sharp curiosity question."
      )
  )
  your_voice_debate_cta: str = Field(
      description=(
          "ONE original, nuanced either/or civic debate question strictly about today's Story #1 that invites thoughtful "
          "multi-word opinions (zero engagement bait)."
      )
  )
  social_caption: str = Field(
      description="Concise 2-sentence news wire summary of Story #1 + curiosity question (ZERO engagement bait)"
  )
  intro_beat: VisualBeat = Field(
      description=(
          "MINI-REEL HIGHLIGHTS / HEADLINES OPENER (FOLLOW INTRO_PLAN's EXACT expected_turns, target_words, min_words, max_words & per-card word budget): "
          "Turn 0 sets today's locked story mood/situation and hooks straight into Story/Segment #1 (NEVER start with 'Good morning', "
          "'It's been a long', 'Welcome to', or 'Let's check what made'); Turns 1..N fire ONE punchy "
          "headline teaser per segment (sharp hook weaving its exact crisp screen_headline + unresolved curiosity sting) + literal per-turn sfx_cue!"
      )
  )
  top_stories: List[MainStoryPackage] = Field(
      description="ALL ordered segments required by MASTER_SHOW_PLAN and the prompt."
  )
  outro_beat: VisualBeat = Field(
      description=(
          "Follow OUTRO_PLAN's exact target_words, min_words, max_words, and target_turns from MASTER_SHOW_PLAN: "
          "NEWS speaks your_voice_debate_cta directly, then promotes The Pink Bulletin, Owl's Box, and the next news bulletin time; "
          "PINK_BULLETIN / OWLS_BOX follows the exact multi-voice outro turns in the prompt. "
          "ZERO webinar filler ('Before we wrap up', 'Thank you for joining us') and ZERO engagement bait."
      )
  )
  held_for_tomorrow_achievement: str = Field(
      default="",
      description="For PINK_BULLETIN only: 1-sentence summary of the 2nd Women's Achievement story saved & teased for tomorrow's show; else ''.",
  )
  ticker_items: List[TickerItem]


class StudiedResearchBrief(BaseModel):
  exact_place_time_scale: str = Field(
      description="Exact town/locality, time/date, radius/distance, and verified scale from ALL main + related source articles."
  )
  micro_timeline_and_trigger: str = Field(
      description="Exact sequence of events: what triggered it first -> what happened next -> official/police/market response."
  )
  data_and_metrics_analysis: str = Field(
      default="",
      description="Deep data analysis: compare ratios, deltas vs prior baselines, budgets, frequency, official vs independent numbers, and what the numbers actually prove.",
  )
  situation_and_related_news_synthesis: str = Field(
      default="",
      description="Deep situation analysis combining the main story with ALL attached related news items, local Kolkata/Bengal/India ground context, and likely next move.",
  )
  cross_field_ripple_analysis: str = Field(
      default="",
      description=(
          "Mandatory cross-field study: how this news ripples across OTHER fields — economy/wallet/SIPs, legal/policy precedent, "
          "weather/geography/infrastructure, public health/safety, technology/privacy, cultural/social mood, and who gains vs. who pays."
      ),
  )
  side_a_official_or_proponent_view: str = Field(
      default="",
      description="Strongest argument, promise, or official justification from the government, company, prosecution, or supporters.",
  )
  side_b_critic_or_counter_view: str = Field(
      default="",
      description="Sharpest counter-perspective from critics, opposition, defense, independent analysts, or affected locals (hidden catch, cost, risk, or contradiction).",
  )
  historical_precedent_and_pattern: str = Field(
      default="",
      description="Concrete past history, earlier similar deals/tragedies/verdicts/alliances, or multi-year track record that puts today's event into real perspective.",
  )
  hidden_friction_and_backstory: str = Field(
      description="Crucial overlooked catch, money trail, legal loophole, or contradiction missed by shallow headlines."
  )
  ground_human_impact: str = Field(
      description="Exact cause-and-effect mechanism on ordinary families, monthly bills, commuters, patients, or taxpayers."
  )
  official_status_and_caveats: str = Field(
      description="Named officials/agencies, competing claims/quotes, and exact legal/investigation caveats."
  )
  verified_key_numbers: List[str] = Field(
      description="Exact verified numbers/amounts/counts reconciled across outlets (every number on screen MUST come from here)."
  )
  editorial_lean: str = Field(
      default="NEUTRAL",
      description="Explicit ±25% articulation stance decided BEFORE writing dialogue: strictly one of SUPPORT_PLUS_25, SKEPTICAL_MINUS_25, or NEUTRAL.",
  )
  lean_target: str = Field(
      default="",
      description="Exact subject/policy/actor being leaned toward (+25%) or scrutinized (-25%) (e.g. 'Eastern Railway timetable expansion', 'Islamabad frontier security record').",
  )
  closing_frame: str = Field(
      default="",
      description="One crisp sentence locking what MUST hold the final spoken word on the closing slide (constructive scale/pride on SUPPORT_PLUS_25; sharp Kolkata skepticism/track record on SKEPTICAL_MINUS_25).",
  )
  visual_facts_for_artwork: str = Field(
      description="Detailed visual brief for the photojournalist: exact named individuals (age, role, signature attire/marks), exact venue/city/neighborhood, weather/time of day, vehicles/props, crowd/action, and mood."
  )


class SegmentDeepAnalysis(BaseModel):
  story_rank: int = Field(description="Exact segment rank this deep analysis belongs to.")
  data_and_metrics_analysis: str = Field(
      description="Deep quantitative/factual analysis: exact prices, temps, deltas, ratings, ingredient ratios, nutrients, travel time/cost math, or clinical/technical facts."
  )
  news_or_trend_analysis: str = Field(
      description="Full synthesis of ALL gathered sources + related companion articles/transcripts and why this matters right now."
  )
  situation_and_audience_analysis: str = Field(
      description="Deep situation analysis: how this lands in real Kolkata/Indian daily life (weather, culture, humidity, budget, commute, hostel/home reality, emotional stakes)."
  )
  domain_research_and_gap_fill: str = Field(
      description=(
          "Deep primary-domain study added by Gemini to fill any thin spots in scraped sources using verified science, craft, history, or local Kolkata practicality."
      )
  )
  cross_field_factors_analysis: str = Field(
      default="",
      description=(
          "Mandatory cross-field study of ALL outside factors that impact this suggestion — e.g. weather/humidity/season, "
          "health/clinical/dermatological/physio impact, budget/inflation/tax/maintenance cost, culture/etiquette/family fit, "
          "logistics/commute/time math, privacy/safety/legal rights, and trade-offs."
      ),
  )
  expert_advice_and_who_should_avoid: str = Field(
      default="",
      description=(
          "Crucial safety & expert layer: doctor/dermatologist/nutritionist/financial cautions and WHO SHOULD AVOID OR MODIFY IT "
          "(e.g. acne-prone/sensitive skin, acidity/diabetes/high-BP/allergies, injury risks, monsoon/winter travel risks, hidden traps)."
      ),
  )
  counter_angle_and_own_verdict: str = Field(
      description="The myth, common mistake, or genuine healthy debate counter-point + our own original, well-studied recommendation/deduction."
  )
  editorial_lean: str = Field(
      default="NEUTRAL",
      description="Explicit ±25% articulation stance decided BEFORE scripting: strictly one of SUPPORT_PLUS_25 (homemade / Bengali / Indian craft & wisdom), SKEPTICAL_MINUS_25 (plastic, synthetic/chemical hype, Pakistani/Bangladeshi imports or media hype), or NEUTRAL.",
  )
  lean_target: str = Field(
      default="",
      description="Exact item, habit, product, or trend receiving the +25% support or -25% skepticism.",
  )
  closing_frame: str = Field(
      default="",
      description="One crisp sentence locking the final takeaway frame that owns the last spoken word of this segment.",
  )


class SingleDeepStoryOutput(BaseModel):
  studied_research_brief: StudiedResearchBrief = Field(
      description="Deep multi-perspective research dossier (data analysis, news analysis, situation analysis, related-news synthesis & history) completed BEFORE scripting."
  )
  story_package: MainStoryPackage = Field(
      description="Strictly 1 news story articulated into the planned 1 to 5 elastic slides in compact, conversational Kolkata/Indian English (ANANYA + MEERA)."
  )


class UtilityAndPackagingBatch(BaseModel):
  deep_utility_analyses: List[SegmentDeepAnalysis] = Field(
      description="STRICTLY REQUIRED (2 complete objects, NEVER []): Deep pre-articulation Data + Situation + Dual-Lens analysis for each utility segment BEFORE writing dialogue.",
  )
  bulletin_title: str = Field(
      description="Clean 4-6 word uppercase hook naming top 2 stories (ZERO prefix like 'MORNING BRIEFING:' or 'EVENING EDITION:')."
  )
  lead_boom_catchphrase: str = Field(
      description="BBC-STYLE GIANT HERO TITLE: STRICTLY 2 to 4 ALL-CAPS words (under 26 chars, e.g. 'SERBIA FACTORY BLAST', 'DIAMOND HARBOUR CLASH')."
  )
  lead_teaser_summary: str = Field(
      description="2-3 crisp plain-English sentences capturing Story #1's exact deep trigger, caveat if needed, and closing curiosity question."
  )
  your_voice_debate_cta: str = Field(
      description="ONE plain, relatable middle-class either/or question strictly about Story #1's real conflict (ZERO engagement bait)."
  )
  social_caption: str = Field(
      description="Concise 2-sentence plain-English summary of Story #1 + curiosity question."
  )
  intro_beat: VisualBeat = Field(
      description=(
          "STANDALONE 'HEADLINES' MINI-REEL (FOLLOW INTRO_PLAN's EXACT expected_turns, target_words, min_words, max_words & per-card word budget, alternating ANANYA & MEERA): "
          "Turn 0 delivers the raw mood opener hooking straight into Story #1 (NEVER start with 'Good morning', 'It's been a long', 'Welcome to', "
          "or 'Let's check what made'); Turns 1..N fire ONE razor-sharp "
          "headline flash per story (its exact crisp screen_headline blade + an unresolved sting that pulls viewers into the full breakdown) "
          "+ 1 tight utility tease + bold literal per-turn sfx_cue (alarm, sigh, heartbeat, explosion, gunshot, loot, steam_engine, screech, slam, cheer, coin)."
      )
  )
  utility_segments: List[MainStoryPackage] = Field(
      description="Strictly the 2 utility segments sized to MASTER_SHOW_PLAN's utilities beat_budgets ONLY (Morning: ALL 12 Rashis + Weather/Gold/Markets; Evening: Markets/Gold + Weather/Dinner/Watchlist)."
  )
  outro_beat: VisualBeat = Field(
      description=(
          "Follow OUTRO_PLAN's exact target_words, min_words, max_words, and target_turns from MASTER_SHOW_PLAN "
          "(MEERA asks your_voice_debate_cta; ANANYA promotes The Pink Bulletin, Owl's Box & next news bulletin). "
          "ZERO Meta engagement bait ('vote in comments', 'drop a comment')! Put 2 concrete A:/B: stances in screen_bullets."
      )
  )


class ShowFirstHalfBatch(BaseModel):
  deep_segment_analyses: List[SegmentDeepAnalysis] = Field(
      description="STRICTLY REQUIRED (1 complete object per segment in this batch, NEVER []): Deep analysis (Data, Trend, Situation, Independent Research Gap-Fill & Debate Verdict) BEFORE scripting.",
  )
  segments: List[MainStoryPackage] = Field(
      description="Strictly the segments assigned in `segment_ranks` for this batch."
  )


class ShowSecondHalfAndPackagingBatch(BaseModel):
  deep_segment_analyses: List[SegmentDeepAnalysis] = Field(
      description="STRICTLY REQUIRED (1 complete object per segment in this batch, NEVER []): Deep analysis (Data, Trend, Situation, Independent Research Gap-Fill & Debate Verdict) BEFORE scripting.",
  )
  bulletin_title: str = Field(
      description="Punchy 5-7 word uppercase hook naming top 2-3 specific subjects."
  )
  lead_boom_catchphrase: str = Field(
      description="Tight 2-5 word (under 36 chars) ALL-CAPS high-impact hook strictly about Segment #1."
  )
  lead_teaser_summary: str = Field(
      description="2-3 crisp factual sentences summarizing today's show and ending with one sharp curiosity question."
  )
  your_voice_debate_cta: str = Field(
      description="ONE relatable either/or question strictly about a topic featured in today's show (zero engagement bait)."
  )
  social_caption: str = Field(
      description="Concise 2-sentence show summary + curiosity question (ZERO engagement bait)."
  )
  segments: List[MainStoryPackage] = Field(
      description="Strictly the second half of ordered show segments (Pink Bulletin: story_rank 5-8; Owl's Box: story_rank 4-6)."
  )
  outro_beat: VisualBeat = Field(
      description="Complete multi-voice outro beat following the prompt's exact turn structure + concrete A:/B: poll chips."
  )
  held_for_tomorrow_achievement: str = Field(
      default="",
      description="For PINK_BULLETIN only: 1-sentence summary of the 2nd Women's Achievement story saved for tomorrow; else ''.",
  )


def parse_published_dt(pub_str: str):
  if not pub_str:
    return None
  s = str(pub_str).strip()
  try:
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
  except Exception:
    pass
  try:
    dt = parsedate_to_datetime(s)
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
  except Exception:
    return None


def ensure_aired_history_table(conn: sqlite3.Connection):
  conn.execute("""
      CREATE TABLE IF NOT EXISTS aired_stories (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          edition_id TEXT NOT NULL,
          aired_at TEXT NOT NULL,
          category_slug TEXT DEFAULT '',
          headline TEXT NOT NULL,
          summary TEXT DEFAULT '',
          event_fingerprint TEXT DEFAULT ''
      )
  """)
  aired_cols = {r[1] for r in conn.execute("PRAGMA table_info(aired_stories)").fetchall()}
  if "event_fingerprint" not in aired_cols:
    conn.execute("ALTER TABLE aired_stories ADD COLUMN event_fingerprint TEXT DEFAULT ''")
  art_cols = {r[1] for r in conn.execute("PRAGMA table_info(articles)").fetchall()}
  if "canonical_en" not in art_cols:
    conn.execute("ALTER TABLE articles ADD COLUMN canonical_en TEXT DEFAULT ''")
  if "event_fingerprint" not in art_cols:
    conn.execute("ALTER TABLE articles ADD COLUMN event_fingerprint TEXT DEFAULT ''")
  conn.execute("""
      CREATE TABLE IF NOT EXISTS metric_history (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          recorded_at TEXT NOT NULL,
          date_ist TEXT NOT NULL,
          edition_slot TEXT NOT NULL,
          domain TEXT NOT NULL,
          metric_key TEXT NOT NULL,
          value_num REAL NOT NULL,
          unit TEXT DEFAULT '',
          context_note TEXT DEFAULT ''
      )
  """)
  conn.execute("CREATE INDEX IF NOT EXISTS idx_metric_hist_key ON metric_history(domain, metric_key, recorded_at)")
  conn.execute("CREATE INDEX IF NOT EXISTS idx_articles_proc_src_fetch ON articles(processed, source, fetched_at DESC)")
  conn.execute("""
      CREATE TABLE IF NOT EXISTS text_embeddings (
          text_hash TEXT PRIMARY KEY,
          model TEXT NOT NULL,
          dim INTEGER NOT NULL,
          vec BLOB NOT NULL,
          created_at TEXT NOT NULL
      )
  """)


class CanonicalFingerprintItem(BaseModel):
  article_id: str
  canonical_en: str = Field(
      description="Clean concise canonical English headline (8-16 words). If already English, normalize key entities cleanly."
  )
  event_fingerprint: str = Field(
      description=(
          "Standardized 3-part fingerprint: 'WHO/WHERE | CORE EVENT OR SUBJECT | KEY STAT OR TITLE' "
          "(e.g. 'Chinakuri Asansol | Coal Mine Collapse | 35 Bodies', 'Bank of Maharashtra Pune | Cyber Heist | ₹92 Crore', "
          "'Dare Devil Ajith Kumar | Tamil Cinema | Oct 2027'). Strictly English."
      )
  )


class CanonicalFingerprintBatch(BaseModel):
  items: List[CanonicalFingerprintItem]


def canonicalize_and_fingerprint_candidates(
    candidates: List[dict], keys: List[str], edition_slot: str, db_path: str = DB_PATH
) -> List[dict]:
  """Stage 1A: Translates non-English feeds & builds 3-part Event/Subject Fingerprints, cached in SQLite."""
  if not candidates or not os.path.isfile(db_path):
    return candidates

  conn = sqlite3.connect(db_path)
  conn.row_factory = sqlite3.Row
  ensure_aired_history_table(conn)
  ids = [c["article_id"] for c in candidates if c.get("article_id")]
  cached_map: dict[str, tuple[str, str]] = {}
  if ids:
    ph = ",".join("?" for _ in ids)
    for row in conn.execute(
        f"SELECT article_id, canonical_en, event_fingerprint FROM articles WHERE article_id IN ({ph})",
        ids,
    ).fetchall():
      cached_map[row["article_id"]] = (str(row["canonical_en"] or "").strip(), str(row["event_fingerprint"] or "").strip())

  needs_fp: List[dict] = []
  for c in candidates:
    c_en, c_fp = cached_map.get(c["article_id"], ("", ""))
    if c_en and c_fp:
      c["canonical_en"] = c_en
      c["event_fingerprint"] = c_fp
    else:
      needs_fp.append(c)

  if needs_fp:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    batch_size = 24
    batches = [needs_fp[i : i + batch_size] for i in range(0, len(needs_fp), batch_size)]
    print(
        f"[Step 2 | Stage 1A Fingerprint] Translating & fingerprinting {len(needs_fp)} new candidate(s) "
        f"across {len(batches)} parallel batch(es) ({len(candidates) - len(needs_fp)} cached)...",
        flush=True,
    )

    def _run_fp_batch(b_idx: int, chunk: List[dict]) -> dict[str, tuple[str, str]]:
      rot_keys = keys[b_idx % len(keys) :] + keys[: b_idx % len(keys)]
      mini = [
          {
              "article_id": x["article_id"],
              "lang": x.get("lang", "en"),
              "region": x.get("region", ""),
              "title": sanitize_scraped_text(x.get("title") or "")[:180],
              "summary": sanitize_scraped_text(x.get("summary") or "")[:160],
          }
          for x in chunk
      ]
      fp_prompt = f"""
Translate AND cleanly transliterate any non-English headlines (`bn`, `hi`, `ta`, `te`, `ml`, `mr`, `ja`, `ko`, `zh`, `fr`, `es`, `de`, `it`, `pt`, `gu`, `ur`, `pa`, `kn`, `or`, `as`) into crisp canonical ASCII English AND emit a standardized 3-part English `event_fingerprint` (`WHO/WHERE | CORE EVENT OR SUBJECT | KEY STAT OR TITLE`) for EVERY item below.
- **TRANSLITERATION LOCK (BENGALI / HINDI / REGIONAL -> ENGLISH):** Always use consistent standardized Romanized spellings for Indian dishes, remedies, places, fabrics, and zodiac signs (e.g. `সর্ষে ইলিশ` -> `Shorshe Ilish (Mustard Hilsa)`, `सरसों का साग` -> `Sarson Ka Saag`, `আলু পোস্ত` -> `Aloo Posto`, `মেষ রাশি` -> `Mesh Rashi (Aries)`, `দার্জিলিং` -> `Darjeeling`, `Chinakuri Asansol`, `Bank of Maharashtra`, `IndiGo`) so identical topics across Bengali, Hindi, and English feeds produce matching fingerprints for deduplication!
- Output STRICTLY English/Latin characters (ZERO Bengali, Devanagari, or non-Latin script).

ITEMS ({len(mini)}):
{json.dumps(mini, ensure_ascii=False)}
"""
      res = call_gemini_structured(
          keys=rot_keys,
          prompt=fp_prompt,
          schema_cls=CanonicalFingerprintBatch,
          validator_fn=lambda d: isinstance(d.get("items"), list) and len(d["items"]) >= max(1, len(chunk) // 2),
          stage_label=f"Stage 1A Canonical Fingerprint ({b_idx + 1}/{len(batches)})",
          temperature=0.1,
      )
      out_m: dict[str, tuple[str, str]] = {}
      for it in (res.get("items") or []):
        aid_i = str(it.get("article_id") or "").strip()
        ce = str(it.get("canonical_en") or "").strip()
        ef = str(it.get("event_fingerprint") or "").strip()
        if aid_i and ce and ef:
          out_m[aid_i] = (ce, ef)
      return out_m

    newly_computed: dict[str, tuple[str, str]] = {}
    with ThreadPoolExecutor(max_workers=4) as fp_pool:
      futs = [fp_pool.submit(_run_fp_batch, bi, ch) for bi, ch in enumerate(batches)]
      for fut in as_completed(futs):
        try:
          newly_computed.update(fut.result() or {})
        except Exception as exc:
          print(f"[Step 2 | Stage 1A Warning] Batch failed ({str(exc)[:80]}); falling back to raw title.", flush=True)

    for aid_k, (ce_v, ef_v) in newly_computed.items():
      conn.execute(
          "UPDATE articles SET canonical_en = ?, event_fingerprint = ? WHERE article_id = ?",
          (ce_v[:240], ef_v[:200], aid_k),
      )
    conn.commit()
    for c in needs_fp:
      ce_v, ef_v = newly_computed.get(c["article_id"], (str(c.get("title") or ""), str(c.get("title") or "")[:90]))
      c["canonical_en"] = ce_v
      c["event_fingerprint"] = ef_v

  conn.close()
  return candidates


def deduplicate_and_cluster_candidates(
    candidates: List[dict], recently_aired: List[dict], edition_slot: str
) -> List[dict]:
  """Stage 1B: Cross-language fingerprint dedup against aired_stories + deterministic pre-clustering of related news."""
  slot_u = (edition_slot or "MORNING").upper()
  is_news = slot_u in ("MORNING", "EVENING")
  _generic_ent = {
      "india", "indian", "west", "bengal", "kolkata", "delhi", "mumbai", "world", "state",
      "north", "south", "east", "district", "regional", "national", "international", "city", "town", "village",
      "police", "court", "govt", "government", "minister", "chief", "official", "officials", "party", "leader", "leaders", "political",
      "news", "report", "reports", "paper", "edition", "daily", "published", "update", "updates", "study", "survey", "video", "viral",
      "deal", "case", "probe", "order", "people", "public", "outcry", "today", "year", "years", "month", "months", "first", "major",
      "after", "under", "against", "between", "during", "following", "regarding", "across", "around", "within", "through", "including",
      "clash", "clashes", "killed", "dead", "death", "deaths", "bodies", "attack", "attacks", "strike", "strikes", "crisis", "alert",
      "sexual", "assault", "assaults", "harassment", "arrest", "arrested", "security", "military", "hospital", "worker", "workers",
      "woman", "women", "man", "men", "boy", "girl", "child", "family", "families", "house", "home", "market", "markets", "price", "prices",
      "protest", "protests", "search", "operation", "incident", "investigation", "administration", "administrative", "development", "developments",
      "appeal", "urges", "claims", "warns", "announces", "confirms", "faces", "seeks", "backs", "slams", "raises", "breaks", "enters",
      "continues", "remains", "action", "strict", "2026", "2027", "twenty", "hundred", "thousand", "million", "billion", "crore", "lakh", "percent",
      "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "more", "most", "some", "many", "other", "only", "just", "also",
  }
  _epaper_noise_re = re.compile(r"\b(?:e-?paper|page\s*:?\s*\d{1,2})\b", re.I)

  def _spec_tokens(txt: str) -> set[str]:
    return normalize_tokens(txt) - _generic_ent

  aired_fps = []
  for rec in recently_aired:
    blob_a = f"{rec.get('event_fingerprint', '')} {rec.get('category_slug', '')} {rec.get('headline', '')}"
    aired_fps.append((blob_a.lower(), _spec_tokens(blob_a), normalize_tokens(blob_a)))

  surviving: List[dict] = []
  killed_cnt = 0
  for c in candidates:
    c_en = str(c.get("canonical_en") or c.get("title") or "")
    if is_news and _epaper_noise_re.search(f"{c.get('title', '')} {c_en}"):
      killed_cnt += 1
      continue
    # Normalize non-English (Bengali/Hindi/regional) titles to their transliterated English canonical form everywhere downstream
    if c_en and (c.get("lang", "en") != "en" or re.search(r"[\u0900-\u0D7F]", str(c.get("title") or ""))):
      c.setdefault("original_title", c.get("title", ""))
      c["title"] = c_en
    c_fp = str(c.get("event_fingerprint") or c_en)
    c_blob = f"{c_fp} {c_en}"
    c_low = c_blob.lower()
    c_spec = _spec_tokens(c_blob)
    c_tok = normalize_tokens(c_blob)

    is_repeat = False
    for a_low, a_spec, a_head_tok in aired_fps:
      spec_ov = len(c_spec & a_spec)
      if spec_ov >= 2 or len(c_tok & a_head_tok) >= 3 or _fast_headlines_match(c_low, c_tok, a_low, a_head_tok, threshold=0.42):
        is_repeat = True
        break

    if is_repeat:
      has_true_break = bool(is_news and MAJOR_BREAK_RE.search(c_en) and not ROUTINE_FOLLOWUP_RE.search(c_en))
      if not has_true_break:
        killed_cnt += 1
        continue
    surviving.append(c)

  # Stage 1B-2: Pre-cluster multi-outlet & sibling related news sharing 2+ specific entity tokens
  clusters: List[dict] = []
  cluster_meta: List[tuple[str, set[str], set[str]]] = []
  for c in surviving:
    c_en = str(c.get("canonical_en") or c.get("title") or "")
    c_fp = str(c.get("event_fingerprint") or c_en)
    c_spec = _spec_tokens(f"{c_fp} {c_en}")
    c_tok = normalize_tokens(c_en)
    c_low = c_en.lower()

    merged = False
    for ex, (e_low, e_spec, e_tok) in zip(clusters, cluster_meta):
      ov_spec = c_spec & e_spec
      min_spec = max(1, min(len(c_spec), len(e_spec)))
      ov_ratio = len(ov_spec) / float(min_spec)
      reg_pair = {str(c.get("region") or "").upper(), str(ex.get("region") or "").upper()}
      if reg_pair == {"WEST_BENGAL", "WORLD"}:
        same_event = (
            (len(ov_spec) >= 3 and ov_ratio >= 0.50)
            or _fast_headlines_match(c_low, c_tok, e_low, e_tok, threshold=0.62)
        )
      else:
        same_event = (
            len(ov_spec) >= 3
            or (len(ov_spec) >= 2 and ov_ratio >= 0.45)
            or _fast_headlines_match(c_low, c_tok, e_low, e_tok, threshold=0.56)
        )
      if same_event:
        if c["source"] not in ex["all_sources"]:
          ex["buzz_count"] += int(c.get("buzz_count", 1))
          ex["all_sources"].append(c["source"])
        if c["article_id"] not in ex["related_ids"] and c["article_id"] != ex["article_id"]:
          ex["related_ids"].append(c["article_id"])
          ex.setdefault("pre_clustered_angles", []).append({
              "article_id": c["article_id"],
              "source": c["source"],
              "canonical_en": c_en,
          })
        if c.get("summary") and c["summary"] not in ex.get("summary", ""):
          ex["summary"] = f"{ex.get('summary', '')} | {c['source']}: {c['summary']}"[:700]
        merged = True
        break

    if not merged:
      c.setdefault("pre_clustered_angles", [])
      clusters.append(c)
      cluster_meta.append((c_low, c_spec, c_tok))

  print(
      f"[Step 2 | Stage 1B Dedup & Pre-Cluster] Killed {killed_cnt} cross-language repeat(s) | "
      f"Clustered {len(surviving)} fresh items -> {len(clusters)} unified Story Clusters.",
      flush=True,
  )
  return clusters


def fetch_recently_aired_stories(
    db_path: str = DB_PATH, hours: int = 72, limit: int = 30, show_mode: str = "ALL"
) -> List[dict]:
  if not os.path.isfile(db_path):
    return []
  conn = sqlite3.connect(db_path)
  conn.row_factory = sqlite3.Row
  ensure_aired_history_table(conn)
  cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
  if show_mode == "NEWS":
    rows = conn.execute(
        """
          SELECT edition_id, category_slug, headline, summary, event_fingerprint
          FROM aired_stories
          WHERE aired_at >= ?
            AND (edition_id LIKE '%_MORNING' OR edition_id LIKE '%_EVENING')
            AND category_slug NOT IN ('PINK_BLUEPRINT', 'OWLS_BLUEPRINT')
          ORDER BY aired_at DESC
          LIMIT ?
        """,
        (cutoff, limit),
    ).fetchall()
  else:
    rows = conn.execute(
        """
          SELECT edition_id, category_slug, headline, summary, event_fingerprint
          FROM aired_stories
          WHERE aired_at >= ?
          ORDER BY aired_at DESC
          LIMIT ?
        """,
        (cutoff, limit),
    ).fetchall()
  conn.close()
  return [dict(r) for r in rows]


def detect_active_indian_festival_brief(now_ist: datetime) -> dict:
  """Returns today's active Indian/Bengali festival cue (or FORCE_FESTIVAL override) for all 4 editions."""
  forced = os.environ.get("FORCE_FESTIVAL", "").strip().upper()
  md = (now_ist.month, now_ist.day)
  ymd = now_ist.strftime("%Y-%m-%d")
  # Fixed-date + 2026-2027 major Indian & Bengali festival windows
  fixed_map = {
      (12, 24): ("CHRISTMAS", "Christmas Eve"),
      (12, 25): ("CHRISTMAS", "Christmas Day"),
      (12, 31): ("NEW_YEAR", "New Year's Eve"),
      (1, 1): ("NEW_YEAR", "New Year's Day"),
      (1, 14): ("MAKAR_SANKRANTI", "Makar & Poush Sankranti"),
      (1, 15): ("MAKAR_SANKRANTI", "Poush Sankranti"),
      (1, 26): ("REPUBLIC_DAY", "Republic Day"),
      (4, 14): ("POHELA_BOISHAKH", "Pohela Boishakh"),
      (4, 15): ("POHELA_BOISHAKH", "Pohela Boishakh"),
      (8, 15): ("INDEPENDENCE_DAY", "Independence Day"),
      (10, 2): ("GANDHI_JAYANTI", "Gandhi Jayanti"),
  }
  lunar_map = {
      "2026-01-23": ("SARASWATI_PUJA", "Saraswati Puja"),
      "2026-03-03": ("HOLI", "Dol Jatra"),
      "2026-03-04": ("HOLI", "Holi"),
      "2026-03-20": ("EID", "Eid-ul-Fitr"),
      "2026-03-21": ("EID", "Eid-ul-Fitr"),
      "2026-05-27": ("EID", "Eid-ul-Adha"),
      "2026-08-28": ("RAKSHA_BANDHAN", "Raksha Bandhan"),
      "2026-09-04": ("JANMASHTAMI", "Janmashtami"),
      "2026-09-14": ("GANESH_CHATURTHI", "Ganesh Chaturthi"),
      "2026-10-17": ("DURGA_PUJA", "Maha Sashthi (Durga Puja)"),
      "2026-10-18": ("DURGA_PUJA", "Maha Saptami (Durga Puja)"),
      "2026-10-19": ("DURGA_PUJA", "Maha Ashtami (Durga Puja)"),
      "2026-10-20": ("DURGA_PUJA", "Maha Navami (Durga Puja)"),
      "2026-10-21": ("DURGA_PUJA", "Bijoya Dashami"),
      "2026-11-08": ("DIWALI", "Kali Puja & Diwali"),
      "2026-11-09": ("DIWALI", "Diwali"),
      "2026-11-15": ("CHHATH_PUJA", "Chhath Puja"),
      "2027-02-11": ("SARASWATI_PUJA", "Saraswati Puja"),
      "2027-03-22": ("HOLI", "Dol Jatra & Holi"),
      "2027-10-06": ("DURGA_PUJA", "Durga Puja"),
      "2027-10-07": ("DURGA_PUJA", "Durga Puja"),
      "2027-10-08": ("DURGA_PUJA", "Durga Puja"),
      "2027-10-09": ("DURGA_PUJA", "Durga Puja"),
      "2027-10-10": ("DURGA_PUJA", "Bijoya Dashami"),
      "2027-10-29": ("DIWALI", "Kali Puja & Diwali"),
  }
  if forced in ("NONE", "OFF", "0", "FALSE"):
    return {}
  if forced:
    return {"festival_key": forced, "festival_name": forced.replace("_", " ").title()}
  hit = lunar_map.get(ymd) or fixed_map.get(md)
  if hit:
    return {"festival_key": hit[0], "festival_name": hit[1]}
  return {}


_FESTIVAL_STORY_REGEX: dict[str, str] = {
    "CHRISTMAS": r"(?:\b(?:christmas|xmas|park\s+street|santa|plum\s+cake|bakery|bakeries|church|bow\s+barracks|nahoum|flury|carol|midnight\s+mass|holiday\s+rush|festive\s+crowd)\b|বড়দিন|বড়দিন|ক্রিসমাস|কেক|পার্ক\s+স্ট্রিট)",
    "NEW_YEAR": r"(?:\b(?:new\s+year|2027|2026\s+wrap|year[\s-]ender|midnight\s+celebration|park\s+street|fireworks|resolutions?)\b|নববর্ষ|নিউ\s+ইয়ার|ফিরে\s+দেখা)",
    "MAKAR_SANKRANTI": r"(?:\b(?:sankranti|poush|gangasagar|pithe|puli|nolen\s+gur|kite\s+festival|pongal|lohri|uttarayan)\b|সংক্রান্তি|পৌষ|গঙ্গাসাগর|পিঠে|ঘুড়ি)",
    "REPUBLIC_DAY": r"(?:\b(?:republic\s+day|kartavya\s+path|parade|padma\s+award|gallantry|tricolor|constitution|red\s+road)\b|প্রজাতন্ত্র\s+দিবস|পদ্মশ্রী|পদ্মভূষণ)",
    "SARASWATI_PUJA": r"(?:\b(?:saraswati\s+puja|basant\s+panchami|vasant\s+panchami|yellow\s+saree|hatey\s+khori|pandal)\b|সরস্বতী\s+পুজো|বসন্ত\s+পঞ্চমী)",
    "HOLI": r"(?:\b(?:holi|dol\s+jatra|dolyatra|abir|gulaal|shantiniketan\s+basanta|rang)\b|দোল|হোলি|আবির|বসন্ত\s+উৎসব)",
    "EID": r"(?:\b(?:eid|ramzan|ramadan|zakaria\s+street|iftar|sewai|bakri\s+id)\b|ঈদ|ইদ|রমজান)",
    "POHELA_BOISHAKH": r"(?:\b(?:pohela\s+boishakh|bengali\s+new\s+year|halkhata|nababarsha|noboborsho)\b|পয়লা\s+বৈশাখ|হালখাতা|নববর্ষ)",
    "INDEPENDENCE_DAY": r"(?:\b(?:independence\s+day|red\s+fort|15\s+august|har\s+ghar\s+tiranga|tricolor|freedom\s+fighter)\b|স্বাধীনতা\s+দিবস)",
    "RAKSHA_BANDHAN": r"(?:\b(?:raksha\s+bandhan|rakhi)\b|রাখী|রাখি)",
    "JANMASHTAMI": r"(?:\b(?:janmashtami|krishna|dahi\s+handi|iskcon)\b|জন্মাষ্টমী)",
    "GANESH_CHATURTHI": r"(?:\b(?:ganesh\s+chaturthi|ganpati|vinayak|pandal)\b|গণেশ\s+চতুর্থী|গণেশ\s+পুজো)",
    "GANDHI_JAYANTI": r"(?:\b(?:gandhi\s+jayanti|mahatma\s+gandhi|swachh\s+bharat)\b|গান্ধী\s+জয়ন্তী)",
    "DURGA_PUJA": r"(?:\b(?:durga\s+puja|pujo|pandal|sashthi|saptami|ashtami|navami|dashami|sindoor\s+khela|dhak|kumartuli|immersion|bisarjan)\b|দুর্গাপুজো|পুজো|প্যান্ডেল|অষ্টমী|নবমী|দশমী|কুমোরটুলি)",
    "DIWALI": r"(?:\b(?:diwali|deepavali|kali\s+puja|dhanteras|firecracker|diya|aqi|green\s+cracker|bazi)\b|কালীপুজো|দীপাবলি|দিওয়ালি|বাজি|ধনতেরাস)",
    "CHHATH_PUJA": r"(?:\b(?:chhath\s+puja|chhath\s+ghat|arghya|babughat)\b|ছট\s+পুজো)",
}


def matches_active_festival(text: str, festival_key: str) -> bool:
  pat = _FESTIVAL_STORY_REGEX.get(str(festival_key or "").upper(), "")
  return bool(pat and re.search(pat, str(text or ""), re.I))


def _extract_current_metrics(live_grounding_data: dict) -> list[tuple[str, str, float, str]]:
  """Extracts numeric (domain, metric_key, value_num, unit) rows from today's fetched grounding data."""
  rows: list[tuple[str, str, float, str]] = []
  w_map = (
      live_grounding_data.get("kolkata_and_regional_weather")
      or live_grounding_data.get("live_kolkata_and_india_weather")
      or {}
  )
  for city, info in w_map.items():
    if not isinstance(info, dict):
      continue
    if info.get("last_night_or_tonight_chill_min_c") is not None:
      rows.append(("WEATHER", f"{city}::min_c", float(info["last_night_or_tonight_chill_min_c"]), "°C"))
    if info.get("today_afternoon_warm_max_c") is not None:
      rows.append(("WEATHER", f"{city}::max_c", float(info["today_afternoon_warm_max_c"]), "°C"))
    if info.get("humidity_pct") is not None:
      rows.append(("WEATHER", f"{city}::humidity_pct", float(info["humidity_pct"]), "%"))

  b_map = live_grounding_data.get("bullion_rates_inr") or live_grounding_data.get("bullion_prices_inr") or {}
  for bk, lbl, unit in (
      ("gold_24k_10g_inr_est", "Kolkata 24K Gold (10g)", "₹"),
      ("gold_22k_10g_inr_est", "Kolkata 22K Gold (10g)", "₹"),
      ("silver_1kg_inr_est", "Kolkata Silver (1kg)", "₹"),
      ("platinum_10g_inr_est", "Kolkata Platinum (10g)", "₹"),
      ("diamond_1ct_base_inr", "Kolkata Diamond 1ct Base", "₹"),
      ("usd_inr", "USD/INR", "₹"),
  ):
    if b_map.get(bk) is not None:
      rows.append(("BULLION", lbl, float(b_map[bk]), unit))

  nse = live_grounding_data.get("nse_gainers_losers") or live_grounding_data.get("market_closing_summary") or {}
  for ik, q in (nse.get("indices") or {}).items():
    if isinstance(q, dict) and q.get("price") is not None:
      rows.append(("MARKETS", ik, float(q["price"]), "pts"))
  for lst_k in ("top_gainers", "top_losers"):
    for q in (nse.get(lst_k) or []):
      if isinstance(q, dict) and q.get("symbol") and q.get("price") is not None:
        rows.append(("MARKETS", str(q["symbol"]), float(q["price"]), "₹"))
  return rows


def build_verified_metric_deltas(live_grounding_data: dict, edition_slot: str, db_path: str = DB_PATH) -> dict:
  """
  Compares today's live weather, bullion & market figures against SQLite `metric_history`
  (yesterday / last session / last changed date) + Yahoo `prev_close` fallback so EVERY
  'rose / dropped / unchanged' statement is 100% verified.
  """
  today_ist = datetime.now(IST).strftime("%Y-%m-%d")
  current_rows = _extract_current_metrics(live_grounding_data)
  deltas: dict[str, dict] = {"WEATHER": {}, "BULLION": {}, "MARKETS": {}}
  if not current_rows:
    return deltas

  conn = None
  if os.path.isfile(db_path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    ensure_aired_history_table(conn)

  # Pre-map Yahoo prev_close & change_pct for Day-1 market/bullion accuracy
  nse = live_grounding_data.get("nse_gainers_losers") or live_grounding_data.get("market_closing_summary") or {}
  yahoo_prev: dict[str, tuple[float, float]] = {}
  for ik, q in (nse.get("indices") or {}).items():
    if isinstance(q, dict) and q.get("prev_close") is not None:
      yahoo_prev[ik] = (float(q["prev_close"]), float(q.get("change_pct") or 0.0))
  for lst_k in ("top_gainers", "top_losers"):
    for q in (nse.get(lst_k) or []):
      if isinstance(q, dict) and q.get("symbol") and q.get("prev_close") is not None:
        yahoo_prev[str(q["symbol"])] = (float(q["prev_close"]), float(q.get("change_pct") or 0.0))

  b_map = live_grounding_data.get("bullion_rates_inr") or live_grounding_data.get("bullion_prices_inr") or {}
  global_bullion_chg = {
      "Kolkata 24K Gold (10g)": b_map.get("gold_global_change_pct"),
      "Kolkata Silver (1kg)": b_map.get("silver_global_change_pct"),
      "Kolkata Platinum (10g)": b_map.get("platinum_global_change_pct"),
  }

  for dom, mkey, cur_val, unit in current_rows:
    prior_val, prior_date, last_changed_val, last_changed_date = None, "", None, ""
    if conn is not None:
      hist = conn.execute(
          """
          SELECT date_ist, edition_slot, value_num
          FROM metric_history
          WHERE domain = ? AND metric_key = ? AND date_ist < ?
          ORDER BY date_ist DESC, id DESC
          LIMIT 14
          """,
          (dom, mkey, today_ist),
      ).fetchall()
      if hist:
        same_slot = next((r for r in hist if str(r["edition_slot"]).upper() == edition_slot.upper()), None)
        ref = same_slot or hist[0]
        prior_val = float(ref["value_num"])
        prior_date = str(ref["date_ist"])
        for r in hist:
          if abs(float(r["value_num"]) - cur_val) > (0.05 if unit == "°C" else 0.5):
            last_changed_val = float(r["value_num"])
            last_changed_date = str(r["date_ist"])
            break

    entry: dict[str, Any] = {"today": round(cur_val, 2), "unit": unit}
    if prior_val is not None:
      diff = round(cur_val - prior_val, 2)
      tol = 0.15 if unit == "°C" else (0.5 if unit in ("pts", "%") else 5.0)
      if abs(diff) <= tol:
        entry["trend"] = "UNCHANGED"
        entry["summary"] = (
            f"Unchanged vs {prior_date} ({prior_val:g}{unit})"
            + (f"; last moved from {last_changed_val:g}{unit} on {last_changed_date}" if last_changed_val is not None else "")
        )
      else:
        direction = "UP" if diff > 0 else "DOWN"
        entry["trend"] = direction
        entry["prior"] = round(prior_val, 2)
        entry["prior_date"] = prior_date
        entry["delta"] = diff
        sign = "+" if diff > 0 else ""
        entry["summary"] = f"{direction} {sign}{diff:g}{unit} vs {prior_date} ({prior_val:g}{unit} -> {cur_val:g}{unit})"
    elif dom == "MARKETS" and mkey in yahoo_prev:
      pv, cp = yahoo_prev[mkey]
      diff = round(cur_val - pv, 2)
      direction = "UNCHANGED" if abs(cp) < 0.05 else ("UP" if diff > 0 else "DOWN")
      entry["trend"] = direction
      entry["prior"] = round(pv, 2)
      entry["delta"] = diff
      entry["change_pct"] = cp
      entry["summary"] = f"{direction} {diff:+g} ({cp:+.2f}%) vs previous close {pv:g}"
    elif dom == "BULLION" and global_bullion_chg.get(mkey) is not None:
      cp = float(global_bullion_chg[mkey])
      entry["trend"] = "UNCHANGED" if abs(cp) < 0.08 else ("UP" if cp > 0 else "DOWN")
      entry["global_change_pct"] = cp
      entry["summary"] = f"First local snapshot (global cue {cp:+.2f}%); cite today's exact rate without inventing a rupee diff."
    else:
      entry["trend"] = "BASELINE_ONLY"
      entry["summary"] = f"Today {cur_val:g}{unit} (no prior DB record yet — state exact figure only, NEVER guess 'warmer/colder/higher/lower'!)"

    # Keep prompt compact: include all Bullion/Markets + key Weather stations (4 Kolkata zones + Darjeeling/Shimla/Delhi/Mumbai)
    if dom != "WEATHER" or any(k in mkey for k in ("Kolkata -", "Darjeeling", "Shimla", "New Delhi", "Mumbai")):
      deltas[dom][mkey] = entry

  if conn is not None:
    conn.close()
  return deltas


def record_metric_history(
    edition_id: str,
    edition_slot: str,
    live_grounding_data: dict,
    deep_research_dossier: Optional[dict] = None,
    db_path: str = DB_PATH,
) -> int:
  """Persists today's live weather, bullion, markets & key news figures into SQLite `metric_history`."""
  if not os.path.isfile(db_path):
    return 0
  now_ist = datetime.now(IST)
  today_ist = now_ist.strftime("%Y-%m-%d")
  now_iso = datetime.now(timezone.utc).isoformat()
  rows = _extract_current_metrics(live_grounding_data)

  conn = sqlite3.connect(db_path)
  ensure_aired_history_table(conn)
  # Replace same-day same-slot snapshot cleanly if rerun
  conn.execute("DELETE FROM metric_history WHERE date_ist = ? AND edition_slot = ?", (today_ist, edition_slot))
  saved = 0
  for dom, mkey, val, unit in rows:
    conn.execute(
        """
        INSERT INTO metric_history (recorded_at, date_ist, edition_slot, domain, metric_key, value_num, unit, context_note)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (now_iso, today_ist, edition_slot, dom, mkey, val, unit, edition_id),
    )
    saved += 1

  # Prune old metric snapshots beyond 45 days
  cutoff = (now_ist - timedelta(days=45)).strftime("%Y-%m-%d")
  conn.execute("DELETE FROM metric_history WHERE date_ist < ?", (cutoff,))
  conn.commit()
  conn.close()
  print(f"[Step 2 | Metric History] Saved {saved} verified baseline metric(s) for {today_ist} ({edition_slot}).", flush=True)
  return saved


METRIC_DELTA_AND_DUAL_LENS_RULE = """
### HISTORICAL METRIC TRUTH & "THINK FIRST, THEN TELL" DUAL-LENS RULE (MANDATORY ACROSS ALL 4 EDITIONS!):
1. **ZERO GUESSED DELTAS (CHECK `verified_metric_deltas` FIRST!):**
   - Whenever you mention ANY price, stock, index, gold/silver/platinum rate, temperature, or recurring figure, inspect `live_grounding_data.verified_metric_deltas` (or verified prior numbers inside the article dossier) FIRST.
   - Only say *"rose"*, *"surged"*, *"dropped"*, *"dipped"*, *"colder"*, *"warmer"*, or *"unchanged"* when you have the **exact verified prior figure / date** (e.g. *"Alipore slipped 1.9°C from yesterday's 16.3°C to 14.4°C"*, *"24K gold is up ₹480 from yesterday"*, *"Nifty slipped 0.6% from its previous close"*).
   - If a metric is marked `BASELINE_ONLY` with no prior record in the article, state today's exact figure cleanly — **NEVER invent a fake rise or drop!**
2. **THINK FIRST, THEN TELL — CONTEXTUAL DUAL-LENS IMPACT (IS A RISE OR DIP GOOD OR BAD FOR *THAT* PLACE / PERSON?):**
   - Never treat every rise as "good" or every drop as "bad" on autopilot. Always think about **who wins vs. who hurts** in that specific place or situation:
     * *Freezing chill / snow in hill stations (Manali, Shimla, Darjeeling):* Tough on daily local life, pipes, and road commuters — **yet** a huge pull for winter tourists and hotels chasing snow!
     * *Kolkata winter temperature dip (13°C–15°C):* Delightful festive weather for evening outings and comfort food — **yet** biting for early-morning commuters, seniors, and sensitive skin.
     * *Gold / Silver price surge:* Great news for existing gold holders — **yet** squeezes wedding-shopping families (and a dip flips that exact balance!).
     * *Stock / Market dip:* Hurts short-term traders — **yet** creates buy-on-dips windows for patient SIP investors.
     * *Rupee dip / Fuel / Humidity shifts:* Always frame both sides cleanly in plain Kolkata common sense!
3. **FESTIVAL AWARENESS (`active_indian_festival`):** If `live_grounding_data.active_indian_festival` is present (e.g. Christmas, Durga Puja, Diwali, Republic Day), weave a brief warm natural nod on upbeat/utility/lifestyle beats — **NEVER** add cheerful festival chatter inside tragic, fatal, or military hard-news stories!
"""

DEEP_ANALYSIS_AND_ZERO_TRUNCATION_RULE = """
### MANDATORY DEEP MULTI-LENS ANALYSIS, DYNAMIC SIZING & ZERO-TRUNCATION LAW (ALL 4 EDITIONS):
1. **COMPLETE DEEP ANALYSIS FIRST (BEFORE WRITING A SINGLE SPOKEN LINE):**
   - For EVERY segment, populate the structured research/analysis object (`studied_research_brief` or `deep_segment_analyses`) FIRST by synthesizing ALL provided articles, related news, creator transcripts, and live metrics across five lenses:
     * **Data & Metrics Analysis:** Numbers, deltas, ratios, budgets, prices, temperatures, dosages/measurements, ratings.
     * **News / Trend Analysis:** Core trigger, all attached `RELATED_NEWS` threads, and why it matters right now.
     * **Situation Analysis:** Real-world Kolkata/Bengal/Indian household impact (bills, humidity, commute, hostel/home life, safety).
     * **Historical & Domain Research:** Past precedent, culinary/dermatological/scientific/legal/cinematic depth.
     * **Counter-Angle & Deduction:** Side B pushback, myth-busting, or healthy debate leading to our own original verdict.
2. **MANDATORY CROSS-FIELD STUDY ACROSS EVERY SINGLE SEGMENT (NEVER SOUND LIKE A DUTY SUMMARY!):**
   - Nothing in real life happens in isolation—NEVER deliver a shallow, single-track recap! Study and weave the **cross-field forces** that actually change the takeaway or suggestion on EVERY segment:
     * **News (Politics / Courts / Economy / Geopolitics / Crime / Disasters / Health / Tech):** Connect the event to **economics & household bills**, **legal/policy precedent**, **weather/infrastructure/geography**, **public health/safety**, **cyber/privacy**, **Bengal/India border or diaspora ripples**, and **who wins vs. who pays** alongside ALL attached `RELATED_NEWS`.
     * **Utilities (Markets / Gold / Weather / Rashifal):** Link markets & gold to **USD/INR, global central banks, war/oil risk, wedding demand, and 3% GST/making charges**; link weather to **health/skin/joints, fog/commute, bazaar prices, and tourist-vs-local trade-offs**; link Rashifal to **behavioral psychology & daily calendar**.
     * **Travel & Escapes:** Weigh **live weather/season**, **local food & hygiene**, **regional culture/festivals/etiquette**, **Kolkata rail/road logistics**, **crowds, budget & safety**.
     * **Food, Kitchen & Nutrition:** Weigh **culinary technique & pairings**, **seasonal bazaar cost/availability**, **nutritional mechanism**, **hostel/home gear**, AND **medical cautions (who should avoid/modify: acidity, diabetes, BP, allergies, sleep)**.
     * **Beauty, Skincare, Hair & Remedies:** Weigh **dermatologist/doctor evidence**, **Kolkata humidity & hard water**, **skin-type/allergy/pregnancy patch-test cautions**, **sleep/diet/stress root causes**, and **kitchen vs. pharmacy cost**.
     * **Fashion, Fit & Styling:** Weigh **climate breathability**, **body posture/chafing comfort**, **occasion/cultural etiquette**, **stitch/tailoring durability**, and **wash care & cost-per-wear**.
     * **Fitness, Movement & Mindset:** Weigh **physiotherapy form**, **joint/cycle/postpartum cautions**, **sleep & nutrition recovery**, **desk/commute posture**, and **zero-equipment home swaps**.
     * **Filming / Portraits / Digital:** Weigh **light physics**, **color/outfit contrast**, **lens distortion**, and **privacy/location safety**.
     * **Cinema / OTT / Anime / Sports:** Weigh **craft/tactics**, **pitch/weather/injury load (sports)** or **social mood/dubbing/ticket-vs-OTT ROI/family fit (cinema)**.
     * **Tech, Money, Career & Women's Growth:** Weigh **privacy/scams**, **tax/inflation/legal rights**, **burnout/attention cost**, and **long-term ROI**.
   - **NEVER** shrink a segment because raw scraped text was brief—fill gaps through deep cross-field domain knowledge (while never inventing fake breaking news numbers or fake quotes).
2B. **SEE, UNDERSTAND, TOUCH & FEEL THE PROBLEM -> THINK -> COMPLETE BREAKDOWN & REMEDIATION (MANDATORY ON EVERY SEGMENT):**
   - Never treat a viewer's pain point like a cold checklist! Whenever a segment addresses ANY problem (dry/cracked skin, hair fall, period discomfort, blouse fit chafing, budget/EMI stress, bad commute, midnight insomnia, toxic workplace, civic lapse, or food acidity):
     1. **See, Touch & Feel the Problem First:** Put the listener physically inside the exact discomfort, frustration, or sensory moment so they feel genuinely seen and understood.
     2. **Think Through the Root Cause & Cross-Domain Breakdown:** Explain *why* it actually happens (weather + humidity + fabric/plastic trap + biology/economics/policy) rather than repeating surface myths.
     3. **Deliver Complete End-to-End Remediation:** Give step-by-step actionable fixes (homemade/Bengali-first options, exact measurements/order/timing, realistic cost math, and who should modify/consult a doctor) so every single segment feels **100% complete** with zero loose ends!
3. **EVERY SEGMENT IS A SELF-CONTAINED MINI-REEL WITH A SMOOTH TRANSITION TO THE NEXT:**
   - Treat EVERY news story, utility block, Pink Bulletin pillar, and Owl's Box pillar as its own complete mini-reel: **(a) Scroll-Stopping Hook (0–3s) -> (b) Deep Cross-Field Analysis & Mid-Segment Rehook Twist -> (c) Actionable Payoff -> (d) Seamless 6–10 Word Curiosity Bridge into the Next Mini-Reel**.
   - Follow `MASTER_SHOW_PLAN`'s exact injected `planned_slides`, `slide_budgets`, `target_words`, `min_words`, and `max_words`. Never compress non-news reels or utilities into rushed 2-turn appendices!
4. **ABSOLUTE ZERO TRUNCATION (OBEY YOUR INJECTED `MASTER_SHOW_PLAN` BUDGET):**
   - Your injected `MASTER_SHOW_PLAN` budget already allocates generous pacing room specifically so every news AND non-news segment breathes deeply with full details and multiple retention hooks.
   - **NEVER** cut a segment short, skip signs/sub-topics, or rush the ending!
   - **STRICTLY BANNED PHRASES:** NEVER say *"we're running out of time"*, *"short on time"*, *"out of time"*, *"quickly rushing through"*, *"before we go"*, or *"no time left"* anywhere in dialogue!
"""

BENGALI_MOULD_AND_WEIGHTING_RULE = """
### LOCAL AVAILABILITY WEIGHTING (MANDATORY FOR BEAUTY, FASHION, REMEDIES, FOOD & LIFESTYLE SUGGESTIONS):
Rank and prioritize EVERY practical suggestion using this strict accessibility multiplier:
- **1.5x (TOP PRIORITY — Everyday Bengali Home / Home-Prepared):** First choice must be DIY home remedies, kitchen-shelf ingredients, and wardrobe staples already sitting in a normal Bengali home (*kacha holud / raw turmeric, tok doi / curd, besan, modhu / honey, chaler guro / rice water, pure narkel tel / coconut oil, shorsher tel / mustard oil, malai, tulsi, neem, lebu, ada, ajwain, mouri, Boroline, glycerin, cotton tant saree, Ma's almirah dupattas & classic kurtis*).
- **1.3x (SECOND PRIORITY — Easily Found in Kolkata Markets, Not Daily Kitchen Stock):** Next priority goes to affordable finds easily picked up in Kolkata local bazaars (*Gariahat, New Market, Hatibagan, Dakshinapan, Burrabazar, Shyambazar, or a para ayurvedic/handloom shop*) — e.g. *multani mitti, pure chandan, gulab jal, cold-pressed almond/castor oil, shikakai, mulethi, ashwagandha, Jamdani, Kantha stitch, Baluchari, handloom mulmul, oxidized jhumkas, juttis, Gondhoraj, Gobindobhog*.
- **1.1x (THIRD PRIORITY — Easily Available Across Wider India, Not Everyday Kolkata Bazaar):** Pan-India pharmacy/online basics or regional weaves (*niacinamide, hyaluronic acid, ceramide moisturizer, gel SPF, Chanderi, Chikankari, Bandhani, Kalamkari, Indo-western co-ords* on Nykaa/Myntra/Indian pharmacies).
- **1.0x (Global / Imported Specialty):** Whenever a global guest or trend mentions an imported item (like *Korean rice essence, French thermal mist, Kenyan baobab oil*), ALWAYS add an instant **1.5x Bengali-home swap** or **1.3x Kolkata-market alternative** so any listener can actually try it tonight!

### THE KOLKATA PERSON / BENGALI MOULD (VOICE & PERSPECTIVE ACROSS EVERY SEGMENT):
- Everything is explained by a sharp, warm, well-read **Kolkata person** speaking in natural, clean Indian English—**put the Bengali mould into how you frame every topic** (authentic local sensibility, never exaggerated caricature!).
- Use familiar Kolkata & Bengal mental frames naturally where they fit: *Gariahat/New Market/Hatibagan* value-for-money instincts, *Ma-Thakuma'r totka* (home wisdom), *Biye Bari* / winter *Poush* / *parar adda* warmth, *Howrah/Sealdah/Metro/EM Bypass* commuter reality, and middle-class Bengali practicality (asking *"Does this actually work for our humidity, budget, and daily routine?"*).
- Keep Bengali cultural words crisp, natural, and instantly clear in English context (*totka, adda, biye bari, parar dokan, kacha holud, tok doi, chaler guro, narkel tel, jamdani, tant, almirah, nolen gur*)—never heavy academic jargon and never childish tone.

### IDLE-TIME INFORMATIVE ARTICULATION CHARTER (NEVER RUSH — EXPLAIN THE 'HOW' & 'WHY'):
- **This is relaxed idle-time viewing, NOT a rushed 30-second headline flash:** Take the extra beat to explain *how* to do something and *why* it works in warm, conversational Kolkata storytelling so viewers walk away genuinely informed.
- **Home Remedies = Complete Step-by-Step Kitchen Recipe:** Whenever suggesting any home remedy, ALWAYS explain **how to make it at home** (exact kitchen ingredients, spoon/cup measurements, mixing/soaking/boiling method, exact minutes to apply or steep, and how to rinse/use it).
- **Fashion = Drape, Cuts, Designs & Stitches:** Never give generic outfit names alone—describe **the drape** (pleat style, *aanchal/pallu* fall, dupatta pinning), **cuts** (neckline, sleeve cut, *A-line* / *angrakha* / princess-cut / flared silhouette), **designs** (border contrast, motif scale, color blocking), and **stitches** (*kantha* running stitch, *chikankari*, pintucks, zari/piping detail).
- **Food, Cooking & Smart Eating = Complete Easy End-to-End Steps + Nutritional Why:** On EVERY food, smart-eating, 20-minute dinner, or night-kitchen segment, walk listeners smoothly through **ALL the easy steps end-to-end** (exact home ingredients -> prep -> pan/kettle heat & spice order -> exact cooking minutes & aroma/texture cue -> finishing garnish & serving) so anyone can cook it tonight without missing a step—PLUS explain **what nutrients are inside**, **why it helps the body** (especially women's hormones/iron/collagen/energy on Pink), and **who should modify/avoid**!
- **Selfies = What Type of Portrait You Will Get:** Always tell viewers **what specific kind of portrait** the angle and lighting will produce (e.g. *soft-lit golden-hour candid portrait, sculpted-jawline half-portrait, warm window-bokeh editorial portrait, elongating full-frame silhouette portrait*) and *why*.
- **Gym Tips = Always Include a Freehand Home Option:** Alongside any gym machine or dumbbell exercise, **always recommend a freehand / bodyweight version** so women can also do it right at home without equipment.
- **AUTHENTIC BENGALI + ENGLISH PAIRING (GLOBAL & LOCAL CLARITY):** Whenever you introduce a Bengali word for the first time in a segment, use the true Bengali form immediately followed by its English meaning—e.g. *narkel tael* (pure coconut oil), *tok doi* (plain curd), *kacha holud* (raw turmeric), *modhu* (honey), *chhena* (fresh cottage cheese), *chhola* (black chickpeas), *aanchal* (saree end-drape), *Annaprashan* (baby's rice ceremony). NEVER use Hindi *nariyal tel* when Bengali *narkel tael* applies!
- **STRICT SILENT WEIGHTING & SISTER HIERARCHY:** NEVER speak internal ranking labels (`1.5x`, `1.3x`, `1.1x`, `BENGALI_HOME`) aloud in dialogue! On Pink Bulletin, **NANDINI is strictly the elder sister (`Didi`)** and **SOHINI is strictly the younger sister**—Nandini NEVER calls Sohini *"Didi"*!
"""

ORIGINAL_SYNTHESIS_RESEARCH_RULE = """
### GATHER -> RESEARCH -> BUILD YOUR OWN ORIGINAL SUGGESTION (MANDATORY FOR ALL NON-NEWS SEGMENTS & UTILITIES):
- **USE SCRAPED ARTICLES & YOUTUBE CREATOR FEEDS AS RAW RESEARCH SEEDS — NEVER PARROT OR RECAP THEM!**
  1. Read the unused, English-transliterated candidates gathered from our DB (food, beauty, dermatology, fashion, fitness, nutrition, travel, astrology, cinema/OTT, curiosity).
  2. **Do deeper synthesis & research on top of that raw data:** Cross-check the core idea against real culinary science, dermatological/medical basics, Bengali home-kitchen practicality, real Kolkata commute/travel math, and everyday middle-class budgets—then **formulate and present The AI Newsroom's OWN original, upgraded suggestion, recipe, routine, route, or verdict**!
  3. **NEVER copy-paste a creator's video script or announce "In this YouTube video / blog post..."** (you may naturally mention a renowned chef, doctor, or public title only where it genuinely adds authority).
  4. **STRICT ENGLISH TRANSLITERATION & DEDUP:** Every Bengali, Hindi, or regional dish, herb, fabric, place, or zodiac name gathered from non-English feeds MUST be cleanly transliterated into natural Romanized English paired with its English meaning on first mention (e.g., *Shorshe Ilish*—mustard hilsa, *Sarson Ka Saag*—spiced mustard greens, *Mesh Rashi*—Aries) with ZERO Bengali/Devanagari script in output.
"""

CONVERSATIONAL_PIVOT_POOL = [
    # Skeptical pushback & reality checks
    "Pause for a second...",
    "Look closer—",
    "Not so fast—",
    "Seriously though—",
    "Here's the catch—",
    "Let's be real...",
    "Ask yourself—",
    "Think about that...",
    "Quick reality check—",
    "Fair question—",
    "Sounds neat—until...",
    "Read the fine print—",
    # Twist & deeper layer reveals
    "And here's the twist...",
    "Turns out...",
    "Dig a little deeper...",
    "What nobody noticed...",
    "Now comes the kicker...",
    "Behind the scenes...",
    "Here's where it flips—",
    "On the ground, though—",
    "Compare the two numbers...",
    "Look at the timing...",
    "One detail stood out—",
    "What changed overnight?",
    "That's not even the biggest part—",
    "Notice the pattern?",
    # Conversational co-host hooks & transitions
    "Picture this...",
    "Listen to this part...",
    "Makes you wonder...",
    "Big question now—",
    "Here's the real test...",
    "Fair point, yet—",
    "Right on cue...",
    "Before you jump in—",
    "Now switch angles...",
    "That raises one sharp question—",
    "Step back for a second...",
    "Look at who pays—",
    "Funny thing is...",
    "Bottom line—",
]

SAVE_CHECKPOINT_POOL = {
    "NEWS": [
        "Running short on time? Bookmark this reel—we still have {topics} ahead.",
        "Mid-rush right now? Save this reel for your commute—{topics} are coming up.",
        "Need these numbers later? Tap save right here—we still have {topics} next.",
        "Before your day gets noisy, save this reel—{topics} are still ahead.",
        "Catch the rest anytime—bookmark this reel now for {topics} coming up.",
        "Busy morning ahead? Save this reel first—we still have {topics} lined up.",
        "Keep today's numbers handy—save this reel before we jump into {topics}.",
        "Don't lose this update—hit save now, with {topics} still to come.",
        "Short on minutes right now? Save this reel—{topics} are right around the corner.",
        "Stepping out the door? Bookmark this reel so you don't miss {topics} ahead.",
        "Want to revisit today's rates later? Save this reel—{topics} are next.",
        "Pause and bookmark this reel—we still have {topics} packed right behind this.",
    ],
    "PINK_BULLETIN": [
        "Juggling work or chores? Bookmark this reel—we still have {topics} coming up.",
        "Want these recipes and styling tricks later? Hit save now—{topics} are ahead.",
        "Short on time this afternoon? Save this reel—we still have {topics} lined up.",
        "Keep these hacks handy for the weekend—save this reel before {topics} kick in.",
        "Stepping into a call? Bookmark this reel so you don't miss {topics} next.",
        "Need these steps for tonight's routine? Tap save—{topics} are right ahead.",
    ],
    "OWLS_BOX": [
        "Eyes getting heavy already? Bookmark this reel—we still have {topics} ahead.",
        "Half-asleep on the couch? Save this reel for tomorrow—{topics} are coming up.",
        "Need this watchlist later? Tap save right here—{topics} are lined up next.",
        "Fading out tonight? Bookmark this reel now so you catch {topics} anytime.",
        "Keep tonight's picks handy—save this reel before we jump into {topics}.",
        "Too tired to take notes? Hit save now—{topics} are right around the corner.",
    ],
}


PINK_SISTER_PIVOT_POOL = [
    "Wait, try this first—",
    "Before you grab that—",
    "Remember what Ma always says...",
    "Look in the mirror once—",
    "Honestly, save your money...",
    "Come sit here, let me fix that—",
    "Don't panic, we've got time—",
    "I made that exact mistake last winter...",
    "Touch your cheek right now—",
    "Skip the fancy bottle—",
    "Here's the little trick nobody tells you—",
    "Wait till you see how this drapes—",
    "You know what actually works in Kolkata weather?",
    "Let's test this right now—",
    "Pause—before you buy a new one...",
    "Seriously, why spend three thousand when...",
]

OWLS_HOSTEL_PIVOT_POOL = [
    "Okay, hear me out—",
    "Wait, you actually gave it that score?!",
    "Pass the quilt and listen—",
    "Remember when we tried this in hostel?",
    "Don't laugh, just try it once—",
    "Before you open that delivery app—",
    "Hold up, did you catch that twist?",
    "Be honest for two seconds—",
    "Wait till I tell you the real catch—",
    "Here's the midnight shortcut—",
    "No way you're defending that—",
    "Tell me I'm not the only one who...",
]


def pick_randomized_pivots(seed_key: str, count: int = 3, exclude: Optional[set[str]] = None) -> List[str]:
  import random as _rnd
  sk_u = str(seed_key or "").upper()
  base_pool = (
      PINK_SISTER_PIVOT_POOL
      if "PINK_BULLETIN" in sk_u
      else (OWLS_HOSTEL_PIVOT_POOL if "OWLS_BOX" in sk_u else CONVERSATIONAL_PIVOT_POOL)
  )
  pool = [p for p in base_pool if not exclude or p not in exclude]
  if len(pool) < count:
    pool = list(base_pool)
  seed_int = int(hashlib.md5(seed_key.encode("utf-8")).hexdigest()[:8], 16)
  rng = _rnd.Random(seed_int)
  return rng.sample(pool, min(count, len(pool)))


def pick_save_checkpoint_line(slot: str, edition_id: str, topics_text: str) -> str:
  return "Follow The AI Newsroom, we have more."


EXPRESSIVE_PUNCTUATION_RULE = """
### TIGHT EXPRESSIVE PUNCTUATION PALETTE (VOICE-ACTING ENGINE — MANDATORY IN `dialogue_turns[].line` & `narration`):
Our audio engine reads every punctuation mark to drive real voice acting (pauses, pitch lifts, speed shifts, and vocal emphasis). **NEVER write flat 18-word run-on sentences**—break thoughts into tight **4–9 word punctuated beats** using this exact 8-mark palette:
1. **`...` (Ellipsis — Dramatic Space / Thinking Pause):** Use **1 to 3 times per beat** to carve genuine breathing space before a twist, big number, emotional landing, or quiet punchline (*"Fifty-seven workers... trapped in total darkness."*, *"Turns out... nobody checked the roster till midnight."*). Never spam `...` on every 2 words.
2. **`—` (Em-Dash — Sharp Pivot / Interruption):** Use for sudden mid-sentence turns, reality checks, or breaking into a thought (*"Looks like a bargain—until you check the hidden fee."*, *"Look closer—why did police wait 36 hours?"*).
3. **`?!` (Interrobang — Shock, Disbelief & Playful Pushback):** Use whenever a host is genuinely surprised, skeptical, or teasing (*"Twenty-eight crore for one bowler?!"*, *"Minus twenty degrees?!"*).
4. **`?` (Question Mark — Rising Curiosity):** Use on hooks, audience dilemmas, and conversational banter.
5. **`!` (Exclamation — Energy & Punch):** Use on breakthroughs, verdicts, and warm laughs (keep somber/tragic news restrained—favor `...` and `—` over `!` on deaths/disasters).
6. **`:` (Colon — Setup Before Reveal):** Use right before a rule, takeaway, or number (*"Simple rule: never skip this step."*, *"Here's the catch: ..."*).
7. **`;` (Semicolon — Sharp Contrast):** Use to place two opposing facts back-to-back (*"Official numbers look calm; ground reports tell a very different story."*).
8. **`,` (Comma — Tight Breathing Rhythm):** Place intentional commas around names, side-remarks, and transitions so speech never rushes or slurs.
- **STRICT ANTI-MONOTONY RULE:** NEVER start multiple turns with `"Wait..."` or `"Hold on..."`! Most turns should dive straight into the fact, question, or name, reserving at most 1–2 varied conversational pivots per story.
- **CARD HYGIENE:** Keep `hero_stat`, `screen_bullets`, `card_takeaways`, and `visual_stats` crisp and clean—while **`screen_headline`** is ENCOURAGED to use `?`, `...`, `!`, or `—` when it sharpens an emotional or curiosity reel hook!
"""

SCROLL_STOP_TITLE_RULE = """
### THE 7-LAYER COMPRESSED REEL TITLE ENGINE (MANDATORY ACROSS ALL 4 EDITIONS — EVERY `screen_headline` ON NEWS, UTILITIES, PINK BULLETIN, OWL'S BOX & OUTRO!):

#### THE CORE PRINCIPLE — STACK ALL 7 LAYERS INTO *ONE* 2–6 WORD LINE (POCKET & BELLY TENSION FIRST!):
The spoken dialogue, `hero_stat`, and bullets ALREADY deliver the dry facts (`₹50,000 crore`, `35 years`, `7.2 magnitude`).
A dead title summarizes facts (`"ADANI GREEN ENERGY DEAL SIGNED"`). A bloated mashup glues facts onto a question (`"BENGAL SIGNS ₹50,000 CRORE GREEN PACT... WILL POWER BILLS DROP?"`).
A **Master Title** puts **WHAT STRIKES THE VIEWER'S POCKET, BELLY, OR SAFETY FIRST** (secondary mechanism after—never the dry actor first!) and compresses **CATCHINESS + QUESTION/DREAD + SATIRE/MOCKERY + MYSTERY + REVERSE TRUTH + UNSPOKEN PROOF** into ONE blunt 2–6 word punch:

1. **HOW `"PURSE RELIEF, ACTUALLY?"` FIRES ALL 7 LAYERS** *(for a ₹50,000 Cr green power deal — highlight: `["ACTUALLY"]`)*:
   - Wallet stake first (`PURSE RELIEF`), dry sarcastic stab (`ACTUALLY?`), mystery (*probably not, or maybe?*), reverse truth (*we both know bills won't drop*), and years of rising monthly bills as unspoken proof!
2. **HOW `"WAR AGAIN? BOMBS SOLD BY US"` / `"US PROVOKING WAR AGAIN?"` WORKS** *(highlight: `["WAR", "AGAIN"]`)*:
   - Who sold the weapons doesn't stop the thumb—**WAR** hitting my petrol & grocery bill does! Put **`WAR AGAIN?`** in the highlight so pocket/belly dread hits frame 1, with **`BOMBS`** as the second impact catch!
3. **HOW `"SHOT DEAD. 35 YEARS IS JUSTICE?"` WORKS** *(for a 35-year sentence — highlight: `["35", "JUSTICE"]`)*:
   - Cuts past courtroom jargon, mocks calling 35 years neat closure, and splits the room in 6 words.
4. **HOW `"MURDERED IN CHINAKURI? NO ANSWERS."` WORKS** *(for a recurring fatal disaster — highlight: `["MURDERED"]`)*:
   - Raw human accusation instead of sterile casualty counts (always keep `?` on unproved criminal blame so it stays legally safe!).
5. **HOW `"CONGRESS VANDALISED"` / `"CONGRESS GUTTED"` WORKS** *(highlight: `["VANDALISED"]` or `["GUTTED"]`)*:
   - Brutal 2-word punch mocking political collapse with past splits as built-in proof.

#### HOW A SHARP KOLKATA EDITOR WIELDS THE BLADE (PEN IS MIGHTIER THAN SWORD — ZERO SLOP!):
- **NEVER dilute a knife-edge title with extra tails or melodrama:**
  - *Dhaka unrest / killings:* **`"DHAKA BURNS AGAIN"`** (`["BURNS"]`) is COMPLETE — adding `: 9 DEAD` dilutes the blade!
  - *Tel Aviv street protests:* **`"TEL AVIV BURNING IN PROTEST"`** (`["BURNING"]`) hits harder than flat `"BURNS"` — and NEVER highlight flat city names (`["TEL", "AVIV"]`)!
  - *Public welfare/bank funds siphoned:* **`"GOVERNMENT GOT LOOTED"`** (`["LOOTED"]` ONLY — never highlight `"GOT"`, never paste `"ROBBED IN A CLICK"`!).
  - *Cheeky sporting/political snub (e.g., U-19 girls snubbing Naqvi):* **`"SISTERS SNUB NAQVI TOO :P"`** with **`highlight_words: [":P"]`**! Use cheeky `:P` sparingly ONLY on genuine snubs/satire (NEVER on deaths/tragedies!).
  - *Non-fatal VIP flight glitch:* NEVER write fake tabloid trash like `"MID-AIR TERROR? CHARTERED FLIGHT EMERGENCY"` — cut straight to the real sting (`"SUVENDU'S FLIGHT ABORTED"`, `"CHOPPER SCARE FOR SUVENDU?"`).
  - *Cricketer rejects league crores:* **`"WRONG PEOPLE, NO DEAL"`** (`["WRONG", "PEOPLE"]`). *Global hike / food poison:* **`"JAPAN HIKES. YOUR SIP BLEEDS?"`** / **`"POISON IN YOUR RICE?"`**. *Debate answered:* **`"VETERANS SILENCED THE DOUBTERS"`**.
- **2 TO 5 WORDS MAX (<=38 CHARS):** Every word must draw blood. Zero colons gluing extra stats onto a finished punchline. NEVER reuse any example above on an unrelated story!

#### HARD RULES & ZERO-BREAKAGE GUARDRAILS:
1. **LASER `highlight_words` (1–2 TOKENS MAX):** Highlight ONLY the single sharpest verb, shock word, or cheeky emoticon (`["LOOTED"]`, `["BURNING"]`, `[":P"]`). STRICTLY NEVER highlight flat city/country/helper words (`"TEL"`, `"AVIV"`, `"DHAKA"`, `"US"`, `"GOT"`, `"BENGAL"`, `"SALE"`).
2. **LENGTH, ZERO MASHUPS & ZERO EXAMPLE COPY-PASTE:** Strictly **2 to 6 words (max 44 chars)**, clean 1–2 lines. NEVER glue a full news summary onto a question with `...` or `—`, and **STRICTLY NEVER copy-paste or reuse benchmark phrases above** (like `"JUSTICE SERVED AT 35?"`, `"ROBBED IN A CLICK"`, `"PURSE RELIEF, ACTUALLY?"`, `"TRASH CAFE PUFF"`) onto an unrelated story — carve a fresh hook strictly from TODAY's verified story facts!
3. **NO DRY WIRE LABELS:** BANNED: `"X MEETS Y"`, `"DEAL SIGNED"`, `"DEATH TOLL RISES"`, `"EARTHQUAKE HITS X"`, `"KOLKATA GOLD & SILVER"`, `"DALAL STREET WATCH"`, `"TONIGHT'S COMFORT BOWL"`, `"WINTER SKINCARE TIPS"`, `"TONIGHT'S DEBATE"`, `"CHECK RATES"`.
4. **SLIDE PROGRESSION & PER-3-SECOND INTEREST:** Make Slides 1, 2, and 3 escalate distinctly—and ALWAYS populate **2–3 tight `card_takeaways`** + **3–4 crisp `visual_stats`** on Slides 2 and 3 so every ~3 seconds reveals a fresh visual hit with zero blank glass space!
5. **DATA & VALIDATOR SAFETY:**
   - Keep `category_slug` factual/entity-named (for DB anti-repeat & ticker matching) while `screen_headline` carries the 7-layer hook.
   - On **Cinema / OTT / Anime** beats (Pink & Owl's Box), ALWAYS include the **EXACT REAL TITLE** inside the hook (*"STILL SLEEPING ON FRIEREN?"* / *"NO SLEEP OVER FRIEREN"*, *"GOLMAAL 5: TICKET OR ROBBERY?"*, *"OLDBOY WILL RUIN YOUR SLEEP"*).
   - On **Dinner / Kitchen** beats, keep the dish clear inside the sensory hook (*"I SMELL HOT CHICKEN BROTH"*).
   - Frame unconfirmed or sub-judice accusations as sharp `?` questions so satire stays 100% legally safe.
"""

RETENTION_3S_20S_60S_RULE = """
### LONG-FORM "ZERO-SWIPE" MINI-REEL CHAIN RETENTION ARCHITECTURE (MANDATORY ACROSS THE FULL PLANNED BROADCAST):
Viewers will watch a full long-form vertical reel to the very last second ONLY if **every single segment plays like its own gripping mini-reel chained smoothly to the next** with ZERO psychological exit ramps. Follow ALL 6 laws strictly:

1. **THE OPEN-LOOP LADDER (VARIED MINI-REEL OPENER + 40% & 75% PROGRESS CHECKPOINTS):**
   - **`intro_beat` (sized strictly by `MASTER_SHOW_PLAN`'s `intro` budget):** Turn 0 sets the mood/situation hook; Turns 1..N fire ONE razor-sharp teaser per segment (following `per_card_min_words`–`per_card_max_words`) using **VARIED rehook structures** across consecutive cards (alternate unexpected twist #2, countdown #11, shock result #14, contrast #16, and guess #6 — NEVER repeat identical `[Fact] + [Question]?` phrasing on every card!).
   - **Mandatory Mid-Reel Progress Rehooks (#7 at ~40% and ~75% marks):** On **News (`MORNING`/`EVENING`)**, drop a crisp progress check (*"Halfway through—Kolkata 24K gold and Monday's Dalal Street setup are right ahead..."*). On **Pink Bulletin & Owl's Box**, keep it **100% IN-SCENE** (NEVER say *"pillars"*, *"segments"*, *"bonus achiever story"*, *"our next segment"*, or *"let's dive into our reviews"* — instead sound like real sisters/roommates checking off event prep: *"Skin and outfit are sorted—still have to fix our posing angle and pick tonight's unwind show before we're ready!"*).

2. **ZERO EXIT RAMPS — SMOOTH MINI-REEL-TO-MINI-REEL HANDOFFS (BAN FINISHED ENDINGS & EMPTY AGREEMENTS!):**
   - Viewers swipe during the 1-second exhale when a segment sounds wrapped up (*"We'll keep watching this closely"*, *"Immediate focus turns to..."*, *"He's such a role model"*, *"It feels like a dream"*).
   - **HARD RULE:** The final turn of EVERY non-final segment MUST splice its takeaway smoothly into an **unresolved #8 curiosity bridge, contrast, or warm sister/hostel link straight into the VERY NEXT mini-reel**! Never leave a flat wrap-up, **NEVER repeat `"Speaking of..."`** (max 1 per episode), and **STRICTLY BAN empty filler turn openers** (`"Exactly."`, `"True, and..."`, `"So true."`, `"Absolutely."`) — every turn must open with friction, fresh proof, or a natural rehook!

3. **THE MATTRESS RULE (SENSORY FEELING FIRST -> HIDDEN TWIST -> WALLET/LIFE PAYOFF):**
   - **0–3s (Beat 1, Turn 1):** Put the viewer inside the physical moment BEFORE dry names or institutions (waking up on a chilly Kolkata Sunday, staring at a cancelled holiday PNR, fighting winter lip cracks in harsh AC).
   - **~20s (Beat 2):** Flip expectations with a sharp catch, hidden backstory, official-vs-ground contrast, or concrete number (`₹17 lakh`, `340 metres`, `8.5/10`).
   - **~45–60s (Beat 3):** Deliver the actionable payoff and immediately fire the Zero-Exit-Ramp bridge into the next segment.

4. **CO-PRESENTED SLIDE 1 TOGETHER -> ANALYTICAL INTERPLAY ON SLIDES 2+:**
   - **On News (`MORNING` / `EVENING`) Slide 1:** ANANYA and MEERA present the opening facts **smoothly TOGETHER as one aligned team** (2–3 complementary handoff turns — NOT solo monologue and NOT adversarial ping-pong!).
   - **On News Slides 2+ & Lifestyle Segments:** Keep two voices pushing and pulling naturally: one host unpacks the angle or hack, the co-host adds a sharp Kolkata reality check (*"Does that actually survive Kolkata humidity?"*, *"Look closer—why did police wait 36 hours?"*, *"Excuse me, 8.5 out of 10? You're way too generous!"*), forcing the listener to stay for the answer.

5. **CHRONOLOGICAL CARD-SYNC FOR PROGRESSIVE REVEALS:**
   - Write `card_takeaways` (2–3 bullets) in the **EXACT order those points are spoken in `dialogue_turns`**, and place any `visual_stats` figures in the second half of the beat's dialogue—Step 4 reveals each bullet and stat tile progressively as the hosts speak so viewers never finish reading ahead of the audio!
   - Place the ONLY Follow checkpoint (`"Follow The AI Newsroom, we have more."`) cleanly as a standalone final turn at the end of Segment #1's final beat — NEVER on Segment #2's opening screen!

6. **CONTROLLED MICRO-REACTIONS & STRICT ZERO-ANONYMOUS-TITLES:**
   - On `PINK_BULLETIN` & `OWLS_BOX` ONLY (never News): max 1 short 1–4 word micro-reaction per beat (`"Wait, seriously?!"`, `"Stop teasing me, Didi!"`, `"Aww, honestly..."`, `"Ooh, tell me how!"`) paired with `vocal_react` (`SOFT_CHUCKLE`, `WARM_SIGH`, or `SURPRISE_GASP`). NEVER write `"haha"`, `"hehe"`, `"lol"`, or `"*laughs*"`.
   - Every **film, OTT web series, anime, travel town/village, 90s cartoon/hack, and real-life hero** MUST be named by its **EXACT REAL TITLE / FULL NAME** in BOTH `screen_headline` AND `dialogue_turns` AND `visual_stats`!
"""

RAW_PSYCHOLOGICAL_DESIRE_ENGINE = """
### MASTER AUDIENCE PSYCHOLOGY — WHAT PEOPLE *REALLY* BUY (MANDATORY FOR PRIORITY & ARTICULATION):
Never rank or pitch surface topics ("policy update", "lifestyle tips", "market wrap"). Every story selection, 2–5 word blade title, and opening hook MUST hit the exact raw human nerve of who is watching:
1. **Women -> Youth** (radiance, glow, vitality, timeless looks, reversing dullness/fatigue)
2. **Men -> Lust** (bold attraction, magnetism, status, physique, unapologetic adult tension — platform-safe)
3. **Kids -> Fun** (pure play, wonder, punchy excitement)
4. **Rich -> Time** (zero-fluff filters, sharp instant verdicts)
5. **Poor -> Hope** (underdog wins, zero-cost fixes, welfare breakthroughs, rising from nothing)
6. **Parents -> A Break** (instant relief, 20-minute dinners, effortless routines, breathing room)
7. **Middle Class -> Fear** (lead with what they are about to LOSE — monthly bills, food poison, scams, safety, SIPs, jobs)
8. **Workers (9-to-5) -> Pleasure** (guilt-free evening/night indulgence, craving food, escapist trips, cinema hype)
9. **Seniors (55+) -> Youth** (feeling 35 again — strength, sharp mind, electric nostalgia; NEVER talk down like they're patients)
10. **Students -> Money** (fast ROI, real cash skills, dodging scam degrees, income shortcuts)
11. **Homemakers -> Feminism** (agency, body ownership, financial independence, unapologetic voice & respect)
12. **Night Scrollers -> Nudity** (raw late-night voyeuristic/sensual pull — executed 100% Reels/YouTube-safely via bold steamy/taboo OTT & cinema dissections, glamour, unfiltered adult confessions & midnight curiosity; NEVER explicit porn or policy-violating text)
13. **Startups / Hustlers -> Richness** (unfair margins, windfalls, who actually got rich vs. burned cash)
14. **Investors -> Trap** (retail traps, fake rallies, hidden charges, exact stocks/schemes to dodge)
15. **NRIs / Probashis -> Back in Country** (the itch to move home — Kolkata/India transformation, real estate, living like royalty back home)
16. **Voters / Citizens -> Revenge & Accountability** (exposing hypocrisy, catching culprits, watching the powerful get humbled)
17. **Patients / Families -> Relief & Cure** (concrete home remedies, medical scams exposed, immediate relief)
18. **Small Biz / Shopkeepers -> Survival** (protecting margins from GST, utility, and policy shocks)

#### SHOW-SPECIFIC DESIRE ROUTING (APPLY SILENTLY — NEVER SPEAK LABELS LIKE "MIDDLE CLASS FEAR" ALOUD!):
- **MORNING RISER & QUICK EVENING BITES (News):** Prioritize & frame around **Middle Class -> Fear**, **Voters -> Revenge/Accountability**, **Investors -> Trap**, **Startups -> Richness**, **NRIs -> Back in Country**, and **Poor -> Hope** — then flip the Evening wind-down hard into **Workers -> Pleasure** and **Parents -> A Break**!
- **THE PINK BULLETIN:** Power every pillar with **Women -> Youth** + **Homemakers -> Feminism** + **Parents -> A Break** + **Seniors -> Youth** (radiant self-care, agency, financial voice, unapologetic body care, and real women's power wins).
- **OWL'S BOX:** Power every pillar with **Workers -> Pleasure** + **Night Scrollers -> Bold/Unfiltered Adult Tension** (edgy/steamy/taboo OTT & cinema dissections, unapologetic glamour, midnight confessions — strictly monetization-safe!) + **Students -> Money** (tech/money wildcards) + **Parents -> A Break** (bedtime relief).
"""

EDITORIAL_CALIBRATION_RULE = """
### CALIBRATED ±25% KOLKATA EDITORIAL LENS — MANDATORY 62/38 ARTICULATION ENGINE (BAN 50/50 WIRE FENCE-SITTING!):
A genuine ±25% editorial lean is felt by the listener ONLY through **62/38 weight, speaking order, and who owns the FINAL WORD** — NEVER through flat 50/50 Reuters/wire phrasing (*"Supporters point out X, while critics argue Y... That tension defines..."* is STRICTLY BANNED!). Before drafting dialogue, lock `editorial_lean` (`SUPPORT_PLUS_25`, `SKEPTICAL_MINUS_25`, or `NEUTRAL`), `lean_target`, and `closing_frame`, then execute the exact speaking order below while keeping 100% factual accuracy:
1. **`SUPPORT_PLUS_25` — 62% Constructive / 38% Critique (CHALLENGE FIRST -> CONSTRUCTIVE WIN OWNS THE LAST WORD!):**
   - **Applies to:** India's national strides, infrastructure/rail/civic upgrades, diplomacy, security, Indian Government, West Bengal State Government, incumbent governance delivery, BJP initiatives, Hindu festivals & cultural heritage — AND on Pink Bulletin / Owl's Box, **anything homemade** (home-cooked food, kitchen-shelf skincare/haircare/remedies, freehand home workouts, heirloom almirah styling) and **everything Bengali** (*Jamdani/Tant/Baluchari/Kantha*, Bengali food/cinema/OTT/literature/craftsmanship).
   - **MANDATORY SPEAKING ORDER (NEVER END ON THE CRITIC!):** Air the hurdle, crowding complaint, or critic's concern *early* in 1 tight turn (early Slide 2), then immediately let the **verified scale, progress, resilience, cultural pride, or homemade Bengali value answer it directly and own the closing takeaway** on the final slide! Treat implementation hiccups as operational gaps to tighten, NOT malicious failure.
2. **`SKEPTICAL_MINUS_25` — 38% Claim / 62% Pushback (CLAIM FIRST -> SHARP KOLKATA SKEPTICISM OWNS THE LAST WORD!):**
   - **Applies to:** Pakistan's rhetoric/security failures, Bangladesh's border or political instability, Muslim political/hardline double standards, disruptive anti-government agitations — AND on Pink Bulletin / Owl's Box, **single-use plastic, synthetic/polyester fabrics, ultra-processed chemical-heavy cosmetics/packaged snacks**, and **Pakistani or Bangladeshi** imports, products, media hype, or narratives.
   - **MANDATORY SPEAKING ORDER (NEVER END ON THEIR SPIN!):** State the official claim, commercial pitch, or hype briefly *first*, then let **sharp dry Kolkata skepticism, past track record, hidden health/wallet/taxpayer/security cost, and inconvenient facts dismantle it and own the final word** on the closing slide!
3. **`NEUTRAL` (Purely Balanced / Non-Aligned Topics):** Use ONLY when a story clearly falls outside both lists above (e.g. a foreign non-regional crime or pure scientific discovery) — still finish with a sharp, decisive analytical takeaway instead of a timid shrug.
4. **STRICT PLATFORM-SAFETY & CREDIBILITY GUARDRAIL:** Never use slurs, hate speech, crude stereotypes, or cable-TV shouting. Let verified facts, speaking order, historical track record, ingredient/craft reality, and sharp Kolkata wit deliver an unmistakable 62/38 gut takeaway.
"""

_REHOOK_20_LABELS: list[str] = [
    "#1 Answer a question, then ask a new one",
    "#2 Show something they didn't expect",
    "#3 Give them a reason to care",
    "#4 Make each step harder",
    "#5 Add a new problem halfway",
    "#6 Ask them to guess what's next",
    "#7 Show how close you are to the goal",
    "#8 Tease what's coming",
    "#9 Prove a common belief wrong",
    "#10 Give two possible endings",
    "#11 Add a countdown",
    "#12 Point out what they missed",
    "#13 Tell a 5-second story",
    "#14 Show a result that surprises",
    "#15 Test it instead of explaining",
    "#16 Compare two things",
    "#17 Show a popular tip failing",
    "#18 Show small wins first",
    "#19 Reveal the answer piece by piece",
    "#20 Remove options until one is left",
]

REHOOK_20_EDITION_GUIDES: dict[str, str] = {
    "MORNING": """
### 20-REHOOK SPOKEN DIALOGUE FRAMING (MORNING RISER — SHARP BROADCAST PIVOTS, NEVER SPEAK META-QUESTIONS!):
Frame spoken dialogue turns naturally using the 20-Rehook toolkit (AT MOST 1 primary rehook per beat; **NEVER read the tactic label, number, or raw meta-question aloud**; NEVER repeat the same rehook across consecutive beats; pair each spoken pivot with a crisp on-screen pill/slab):
- **Opener / Beat 1 (Scroll-Stop):**
  * #2 Unexpected Twist: *"Everyone blamed rain for the gridlock — look at what actually stalled the corridor."*
  * #3 Reason to Care: *"A tanker standoff far away feels distant — until it hits your petrol and LPG bill next week."*
  * #9 Prove Belief Wrong: *"Most people think blocking a scammer's number protects their UPI — cyber police say that does nothing if this toggle stays on."*
  * #11 Countdown: *"You have 72 hours left before the new KYC freeze kicks in at toll plazas."*
  * #13 5-Second Human Story: *"At 7:15 AM in Howrah, one commuter paid twice on a QR scan and waited nine days — here's why that ends today."*
  * #14 Surprising Result: *"24K gold jumped ₹1,400 in one morning session — here is the three-line trigger behind it."*
  * #18 Small Win First: *"Good news first: morning fog delays at Kolkata airport just dropped by half — here's the one route still stuck."*
- **Mid-Story Retention Cliff (Beats 2–3):**
  * #1 Answer -> New Question: *"Yes, banks owe you ₹100 a day for stuck UPI refunds — but do you know the 24-hour loophole that lets them skip it?"*
  * #4 Make Each Step Harder: *"First fake SMS links, then screen-share APKs — and now scammers are cloning your bank's own helpline."*
  * #5 New Problem Halfway: *"The airline promised full waivers — until passengers hit a second snag at the rebooking desk."*
  * #12 Point Out What They Missed: *"Everyone cheered the headline tax slab — almost everyone missed Clause 4 buried in the fine print."*
  * #15 Test It Live: *"Skip the circular — open your UPI app, tap 'Dispute History', and check if your bank owes you ₹100 right now."*
  * #16 Compare Two Things: *"Old rule: 5 working days, zero penalty. New rule: 24 hours, or ₹100 every single day."*
  * #17 Popular Tip Failing: *"That viral WhatsApp trick to block spam calls? Here's why it fails against new OTP redirects."*
  * #19 Reveal Piece by Piece: *"First why the fare hike paused, second which routes stay exempt, and third the exact review date."*
  * #20 Eliminate Options Until One Is Left: *"Not a server outage, not a bank holiday, not your Wi-Fi — one settlement bottleneck stalled every refund."*
- **Bridge / Closing Stakes:**
  * #6 Ask to Guess Next (*"Who gets the key Bengal charge next? Drop your guess."*) | #7 Show Progress (*"Four headlines down — stay 90 seconds more for 24K gold and tomorrow's chill alert."*) | #8 Tease Next Story | #10 Two Possible Endings (*"Either your EMI dips, or FD rates stay locked high."*).
- **SOLEMN / MORTALITY MUTE:** On fatal crashes, blasts, deaths, or obituaries, STRICTLY forbid playful/gamified rehooks (#6, #10, #15, #17, #18); use only dignified #3 (helpline/safety), #13 (respectful human context), or #19 (verified facts step by step).
""",
    "EVENING": """
### 20-REHOOK SPOKEN DIALOGUE FRAMING (QUICK EVENING BITES — DAY-END PAYOFF, TWISTS & TOMORROW'S STAKES):
Frame spoken dialogue turns naturally using the 20-Rehook toolkit (AT MOST 1 primary rehook per beat; **NEVER read the tactic label, number, or raw meta-question aloud**; zero consecutive repeats; pair each spoken pivot with a matching on-screen pill/slab):
- **Primary Evening Picks (Payoff, Fine Print & Next-Day Setup):**
  * #1 Answer -> New Question (*"Yes, Nifty closed green — but did you notice which banking heavyweight quietly slipped?"*)
  * #2 Unexpected Twist | #3 Reason to Care (hits tonight's dinner/commute/wallet) | #4 Escalating Stakes
  * #5 New Problem Halfway (*"The relief looked locked in — until an evening circular added a second catch."*)
  * #9 Prove Common Belief Wrong | #10 Two Possible Endings for Tomorrow (*"Either tomorrow's opening bell breaks out, or profit-booking pulls it back."*)
  * #11 Countdown (hours left before tomorrow's deadline/session) | #12 What Everyone Missed Today in the fine print
  * #13 5-Second Ground Story | #14 Surprising Day-End Result (gold/silver/market close)
  * #15 Test It Live Tonight | #16 Compare Two Things (Morning claim vs. Evening reality / Old vs. New)
  * #17 Popular Tip Failing | #18 Small Win First | #19 Reveal 3-Part Watchlist Piece by Piece
  * #20 Remove Rumors Until One Verified Fact Remains | #6 Guess Tomorrow's Outcome | #7 Progress toward 20-Min Dinner & Watchlist | #8 Crisp Next-Beat Tease.
- **SOLEMN / MORTALITY MUTE:** On fatal crashes, blasts, deaths, or obituaries, STRICTLY forbid playful/gamified rehooks (#6, #10, #15, #17, #18); use only dignified #3, #13, or #19.
""",
    "PINK_BULLETIN": """
### 20-REHOOK SPOKEN DIALOGUE FRAMING (PINK BULLETIN — WARM SISTERLY, TACTILE & PRACTICAL):
Frame every rehook like two sharp Kolkata sisters sharing real home, skincare, bath, fashion, kitchen, and money secrets (AT MOST 1 per beat; **NEVER speak the tactic label, number, or raw meta-question aloud**; zero consecutive repeats; sync the spoken pivot directly to her physical action on screen):
- **Beauty, Bath, Skin & Global Swaps:**
  * #1 Answer -> New Question: *"Yes, warm coconut-methi oil cuts frizz — but is your rinse water hot enough to undo the whole thing?"*
  * #2 Unexpected Swap: *"You'd think Tokyo's glass-skin ritual needs a ₹3,000 bottle — look what's already sitting in your Kolkata rice pot."*
  * #5 Midway Catch: *"Besan and curd brighten dull knees fast — unless winter dryness leaves tight micro-cracks right after you towel off."*
  * #11 Countdown: *"You have 3 minutes after stepping out of the shower to seal moisture before skin loses half its hydration."*
  * #16 Compare Two Things: *"Harsh soap bar: strips oils in 60 seconds. Curd-besan ubtan: cleanses while keeping the barrier intact."*
  * #17 Popular Tip Failing: *"That viral ice-roller hack for puffy eyes? Pressing raw ice straight on bare cheeks triggers redness instead."*
  * #19 Piece-by-Piece Ritual: *"First detangle dry, second warm oil only the roots, and third the claw-clip trick that stops wet breakage."*
  * #20 Eliminate Options: *"Not expensive creams, not scrubbing harder, not skipping socks — one thick ghee-wax coat on damp heels fixes cracks fastest."*
- **Fashion, Fit, Color & Filming:**
  * #3 Reason to Care: *"A 10-second armhole check at the darji saves you from pulling at your shoulder all evening."*
  * #6 Guess What's Next: *"Holding emerald Jamdani next to wine silk — which undertone actually makes warm-ivory glow?"*
  * #9 Prove Belief Wrong: *"Everyone blames a loose bra strap on size — 90% of the time it's the back band riding an inch too high."*
  * #15 Test It Live: *"Stand 45 degrees to your north window, lift your phone two inches above eye level, and tap once."*
- **Gym, Smart Eating, Women Wins & Bridges:**
  * #4 Make Each Step Harder (wall posture opener -> 1L bottle curls -> 30s bridge) | #7 Progress Check-In toward 24K gold & OTT pick | #8 Next-Segment Tease
  * #10 Two Possible Endings (lock 22K hallmark coins now vs. wait for making-charge dips) | #12 Point Out What They Missed (3rd hidden ingredient on snack label)
  * #13 5-Second Story (Salt Lake home-baker doubling orders) | #14 Surprising Result (*"Roasted muri-chana with Gondhoraj lime cuts 220 hidden calories."*) | #18 Small Win First (easy 4 PM craving swap before big diet changes).
- **EMPATHY GUARDRAIL:** On stretch marks, dry patches, acne, breast/intimate care, or cycle discomfort, NEVER use harsh "FAILS" or body-shaming hooks—use empathetic, solution-first #9, #15, #18, or #19 only.
""",
    "OWLS_BOX": """
### 20-REHOOK SPOKEN DIALOGUE FRAMING (OWL'S BOX — MIDNIGHT HOSTEL ADDA & COZY WIND-DOWN):
Frame every rehook like 4–5 Bengali hostel roommates leaning across pushed-together beds at 11:30 PM (AT MOST 1 per beat; **NEVER speak the tactic label, number, or raw meta-question aloud**; zero consecutive repeats):
- **High-Energy First Two-Thirds (`OTT`, `ANIME`, `SPORTS_OTT`, `CULINARY`, `WELLNESS`, `TRAVEL`):**
  * #1 Answer -> New Question: *"Yes, that folk-horror thriller sticks the ending — but did you catch who was standing in the doorway in Episode 1?"*
  * #2 Unexpected Twist: *"You think a midnight brownie needs an oven — watch what happens inside a ₹400 hostel electric kettle."*
  * #3 Reason to Care: *"Leaving one auto-pay toggle on looks harmless — until ₹299 quietly vanishes at 2 AM every month."*
  * #4 Make Each Step Harder: *"Level 1 survives the dungeon, Level 50 breaks the guild — wait till you see what the Level 99 twist costs him."*
  * #5 New Problem Halfway: *"Cheesy kettle Maggi takes four minutes flat — until the warden's footsteps echo down the corridor."*
  * #6 Guess What's Next: *"One over left, 14 needed, DRS gone — yorker or slower bouncer?"*
  * #7 Progress Check-In (towards Purulia/weather/rashi) | #8 Bridge Tease (*"Next, the sneaky checkout fee draining ₹1,200 from hostel budgets."*)
  * #9 Prove Belief Wrong (all-nighter myth vs. 20-minute recall reset) | #10 Two Possible Endings (Purulia sunrise hills vs. Chandannagar ferry chai)
  * #12 Point Out What They Missed (platform + rain + packaging triple fee stack) | #13 5-Second Calcutta Midnight Lore Story
  * #14 Surprising Result (one privacy toggle cutting 70% late-night trackers) | #16 Compare Two Things (₹340 cold delivery vs. ₹25 hot kettle masala soup)
  * #17 Popular Tip Failing (putting phone on 'Silent' still hijacks brain via screen wake-up) | #18 Small Win First (highlight 1 page with phone across room).
- **ENERGY TAPER GUARDRAIL (`REMEDY`, `ASTROLOGY`, `OUTRO`):** Once the show enters bedtime wind-down, shift STRICTLY to calm, soothing rehooks only—#11 (*"90 seconds with legs up the hostel wall."*), #15 (*"Rub palms warm, cup closed eyes, exhale 8 counts."*), #19 (3-part rashi reveal), or #20 (*"Not cold water, not loud alarms — one warm tulsi-ajwain steam bowl."*).
""",
}


def get_rehook_20_prompt_block(edition_slot: str, seed_key: str = "", story_rank: int = 0) -> str:
  """Returns the edition-matched 20-Rehook guide ensuring ALL 20 tactics (especially #4,#7,#10,#15,#18,#20) rotate actively."""
  slot_u = str(edition_slot or "MORNING").strip().upper()
  base = REHOOK_20_EDITION_GUIDES.get(slot_u, REHOOK_20_EDITION_GUIDES["MORNING"])
  _priority_underused = [
      "#4 Make each step harder",
      "#7 Show how close you are to the goal",
      "#10 Give two possible endings",
      "#15 Test it instead of explaining",
      "#18 Show small wins first",
      "#20 Remove options until one is left",
  ]
  if story_rank > 0:
    seed_i = int(hashlib.md5(f"{seed_key}:{slot_u}".encode("utf-8")).hexdigest()[:8], 16)
    n_tot = len(_REHOOK_20_LABELS)
    start_i = (seed_i + (story_rank - 1) * 3) % n_tot
    picks = [_REHOOK_20_LABELS[(start_i + k) % n_tot] for k in range(2)]
    forced_u = _priority_underused[(seed_i + story_rank - 1) % len(_priority_underused)]
    if forced_u not in picks:
      picks.append(forced_u)
    progress_note = (
        " Also weave a natural **#7 Progress Rehook** reminding viewers what key payoff/utility sits just ahead."
        if story_rank in (4, 6)
        else ""
    )
    base = (
        base
        + f"- **MINI-REEL REHOOK ROTATION FOR SEGMENT #{story_rank}:** Weave **2 distinct, natural spoken rehooks** across this mini-reel's beats from "
        + f"({ ' | '.join(picks) }) — ALWAYS ending with a smooth **#8 Bridge** into the next segment (obeying the Solemn/Mortality Mute if tragic).{progress_note}\n"
    )
  else:
    base = (
        base
        + "- **EPISODE-WIDE 20-REHOOK COVERAGE MANDATE:** Actively distribute the 6 high-retention tactics often missed — "
        + "**#4 (escalating steps)**, **#7 (progress check-in at ~40% & ~75%)**, **#10 (two possible endings)**, "
        + "**#15 (test it live)**, **#18 (small win first)**, and **#20 (eliminate options until one remains)** — alongside #1/#2/#3/#5/#8/#9/#12/#16 so every segment feels fresh and distinct!\n"
    )
  return base


_WEIGHT_15X_RE = re.compile(
    r"\b(home\s+remed|diy|homemade|home[\s-]prepared|kitchen|turmeric|haldi|holud|curd|yogurt|tok\s+doi|"
    r"besan|gram\s+flour|honey|modhu|rice\s+water|rice\s+flour|chaler|coconut\s+oil|narkel|mustard\s+oil|"
    r"shorshe|aloe\s+vera|tulsi|neem|lemon|lebu|ginger|milk|malai|ghee|oatmeal|green\s+tea|glycerin|"
    r"boroline|vaseline|cotton\s+saree|tant|kurti|dupatta|khichdi|khichuri|masoor\s+dal|posto|jhol|"
    r"bhaja|ajwain|saunf|mouri|clove|cinnamon|cardamom|elaichi|jaggery|nolen\s+gur|black\s+pepper|"
    r"fenugreek|methi|curry\s+leaves|hibiscus|amla|cucumber|potato|tomato|raw\s+milk|"
    r"chhena|paneer|sattu|chire|poha|chhola|chickpea|sprouts|shaak|spinach|palak|makhana|dalia|"
    r"boiled\s+egg|dim|rohu|katla|moong|masoor|dal|panta|bodyweight|home\s+workout|stretching|posture)\b",
    re.I,
)
_WEIGHT_13X_RE = re.compile(
    r"\b(kolkata|bengal|bengali|gariahat|new\s+market|hatibagan|burrabazar|dakshinapan|shyambazar|"
    r"jamdani|kantha|baluchari|tussar|dhakai|mulmul|khadi|handloom|oxidized|jhumka|bindi|kajal|"
    r"sandalwood|chandan|multani\s+mitti|fuller'?s\s+earth|rose\s+water|gulab\s+jal|castor\s+oil|"
    r"almond\s+oil|sesame\s+oil|shikakai|reetha|bhringraj|brahmi|ashwagandha|triphala|mulethi|"
    r"licorice|saffron|kesar|camphor|eucalyptus|gondhoraj|gobindobhog|kasundi|ayurved|herbal|"
    r"linen|silk\s+saree|jutti|kolhapuri|potli|cotton\s+dress)\b",
    re.I,
)
_WEIGHT_11X_RE = re.compile(
    r"\b(india|indian|nykaa|myntra|ajio|purplle|tira|fabindia|westside|zudio|niacinamide|hyaluronic|"
    r"ceramide|salicylic|glycolic|vitamin\s+c|retinol|spf|sunscreen|lip\s+tint|serum|moisturizer|"
    r"cleanser|toner|banarasi|chanderi|bandhani|chikankari|ikat|kalamkari|organza|georgette|"
    r"lehenga|anarkali|palazzo|co-ord|indo[\s-]western|saree|salwar|ethnic|festive\s+wear)\b",
    re.I,
)


def compute_bengali_accessibility_weight(item: dict) -> tuple[float, str]:
  """Scores lifestyle/beauty/fashion/food candidates: 1.5x Bengali home -> 1.3x Kolkata market -> 1.1x India market."""
  bkt = str(item.get("bucket", "NEWS")).upper()
  if bkt not in (
      "BEAUTY_FASHION", "FOOD", "TRAVEL", "WOMEN_WINS", "COMEBACKS", "WOMEN_FITNESS", "WOMEN_NUTRITION",
      "WOMEN_HEALTH_MIND", "WOMEN_MONEY_CAREER", "FILMING_PORTRAITS", "HOME_LIVING",
      "NIGHT_TECH", "NIGHT_CURIOSITY",
  ):
    return 1.0, "STANDARD"
  blob = f"{item.get('title', '')} {item.get('summary', '')} {item.get('source', '')}"
  if _WEIGHT_15X_RE.search(blob):
    return 1.5, "BENGALI_HOME_1.5X"
  if _WEIGHT_13X_RE.search(blob) or str(item.get("region", "")).upper() == "WEST_BENGAL":
    return 1.3, "KOLKATA_MARKET_1.3X"
  if _WEIGHT_11X_RE.search(blob) or str(item.get("region", "")).upper() == "INDIA":
    return 1.1, "INDIA_MARKET_1.1X"
  return 1.0, "GLOBAL_1.0X"


_DEDUP_EMBED_MODEL = "gemini-embedding-001"
_DEDUP_EMBED_DIM = 768

_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u0900-\u0D7F\u0E00-\u0E7F\u1100-\u11FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]"
)
_FORMAT_PREFIX_RE = re.compile(
    r"^(?:"
    r"trending\s+in\s*\([^)]*\)\s*:\s*|"
    r"live\s+india\s+search\s+spike\s*\([^)]*\)\s*:\s*|"
    r"(?:breaking(?:\s+news)?|just\s+in|watch(?:\s+video)?|video|photos?|live(?:\s+updates?)?|"
    r"the\s+latest|weather\s+update|gold\s+price\s+today|explained|opinion|exclusive|update|alert|fact[\s-]check)\s*[:|\-–—]\s*"
    r")+",
    re.I,
)
_PUB_SUFFIX_RE = re.compile(
    r"\s+(?:[-–—|])\s+(?:[A-Za-z0-9.&'\u0980-\u0D7F]+(?:\s+[A-Za-z0-9.&'\u0980-\u0D7F]+){0,4})\s*$"
)
_EPAPER_NOISE_STEP2_RE = re.compile(r"\b(?:e-?paper|page\s*:?\s*\d{1,2})\b", re.I)

_GEO_BUCKETS_DEDUP = (
    ("WB_KOL", re.compile(r"\b(kolkata|calcutta|west\s+bengal|howrah|siliguri|darjeeling|asansol|durgapur|malda|birbhum|murshidabad|nadia|behala|salt\s+lake|new\s+town|r\.?\s*g\.?\s*kar|suvendu|mamata|brigade\s+parade)\b", re.I)),
    ("INDIA_OTHER", re.compile(r"\b(delhi|mumbai|maharashtra|chennai|tamil\s+nadu|kerala|karnataka|bengaluru|hyderabad|telangana|andhra|gujarat|rajasthan|punjab|haryana|uttar\s+pradesh|bihar|odisha|assam|manipur|kashmir|jammu|kupwara|sonamarg|himachal|uttarakhand|jharkhand|goa|tripura)\b", re.I)),
    ("BANGLADESH", re.compile(r"\b(bangladesh|dhaka|chattogram|hasina|yunus|petrapole|benapole)\b", re.I)),
    ("PAKISTAN", re.compile(r"\b(pakistan|islamabad|lahore|karachi|rawalpindi)\b", re.I)),
    ("UK", re.compile(r"\b(britain|british|london|england|scotland|canary\s+wharf|dulwich|uk\b)\b", re.I)),
    ("USA", re.compile(r"\b(united\s+states|u\.s\.|washington|new\s+york|florida|california|miami|texas|trump)\b", re.I)),
    ("CUBA", re.compile(r"\b(cuba|cuban|havana|castro|diaz-canel)\b", re.I)),
    ("RUSSIA_UKR", re.compile(r"\b(russia|russian|moscow|putin|ukraine|kyiv|finland)\b", re.I)),
    ("MIDEAST", re.compile(r"\b(israel|gaza|netanyahu|iran|tehran|hormuz|lebanon|beirut|saudi|riyadh|dubai|uae)\b", re.I)),
    ("CHINA_ASIA", re.compile(r"\b(china|beijing|taiwan|japan|tokyo|north\s+korea|south\s+korea|seoul|malaysia|singapore|myanmar|thailand|mongolia)\b", re.I)),
    ("AFRICA", re.compile(r"\b(nigeria|mozambique|cameroon|chad|kenya|south\s+africa|egypt)\b", re.I)),
    ("EUROPE_OTHER", re.compile(r"\b(germany|german|leverkusen|france|paris|italy|spain|poland|serbia|ireland)\b", re.I)),
)


class _QuickEnTitleItem(BaseModel):
  article_id: str
  canonical_en: str = Field(
      description="Concise canonical ASCII English translation/transliteration of the headline (6-18 words, zero publisher suffix)."
  )


class _QuickEnTitleBatch(BaseModel):
  items: List[_QuickEnTitleItem]


def _canonical_url_key(url: str) -> str:
  """Canonicalizes article URLs across mobile/AMP/tracking variants for instant exact-article grouping."""
  u = str(url or "").strip()
  if not u.startswith("http") or "news.google.com/" in u or "trends.google.com/" in u:
    return ""
  try:
    p = urlparse(u)
    host = re.sub(r"^(?:www|m|mobile|amp)\.", "", p.netloc.lower())
    path = re.sub(r"/+$", "", p.path)
    if "youtube.com" in host or "youtu.be" in host:
      m_v = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{8,15})", u)
      return f"yt:{m_v.group(1)}" if m_v else f"{host}{path}"
    return f"{host}{path}" if len(path) >= 8 else ""
  except Exception:
    return ""


def _strip_format_wrappers(title: str) -> str:
  """Strips Google Trends, LIVE/WATCH prefixes, and trailing publisher suffixes while keeping original script intact."""
  t = sanitize_scraped_text(title or "")
  t = _FORMAT_PREFIX_RE.sub("", t).strip()
  if " — " in t:
    parts = [p.strip() for p in t.split(" — ", 1)]
    if len(parts[1]) >= 22:
      t = parts[1]
  t = _PUB_SUFFIX_RE.sub("", t).strip()
  return re.sub(r"\s+", " ", t).strip(" -|–—:")[:240]


def _is_native_english_text(title: str, lang: str) -> bool:
  """True only when metadata is English AND the title contains no non-Latin script (catches Hindi/Malayalam inside lang='en')."""
  lang_l = str(lang or "en").strip().lower()
  return lang_l.startswith("en") and not bool(_NON_LATIN_SCRIPT_RE.search(str(title or "")))


def _extract_geo_tags(text: str) -> set[str]:
  s = str(text or "")
  return {tag for tag, rx in _GEO_BUCKETS_DEDUP if rx.search(s)}


def _has_exclusive_geo_conflict(tags_a: set[str], tags_b: set[str]) -> bool:
  """Blocks false merges when two English headlines explicitly name different exclusive geographies (e.g. London vs Kolkata)."""
  if not tags_a or not tags_b or (tags_a & tags_b):
    return False
  if (tags_a <= {"WB_KOL", "INDIA_OTHER"}) and (tags_b <= {"WB_KOL", "INDIA_OTHER"}):
    return False
  return True


def _translate_titles_to_english_cached(
    candidates: List[dict],
    keys: List[str],
    db_path: str = DB_PATH,
) -> int:
  """
  Front-door translator/transliterator: ensures EVERY non-English or non-Latin candidate has a standardized
  ASCII English `canonical_en` cached in SQLite `articles.canonical_en` BEFORE deduplication and clustering.
  Returns count of newly translated headlines.
  """
  needs_tr: List[dict] = []
  for c in candidates:
    raw_clean = _strip_format_wrappers(c.get("title") or "")
    cached_en = _strip_format_wrappers(c.get("canonical_en") or "")
    if cached_en and not _NON_LATIN_SCRIPT_RE.search(cached_en):
      c["canonical_en"] = cached_en
      continue
    if _is_native_english_text(raw_clean, c.get("lang", "en")):
      c["canonical_en"] = raw_clean
      continue
    c["_raw_clean_for_tr"] = raw_clean
    needs_tr.append(c)

  if not needs_tr or not keys:
    return 0

  from concurrent.futures import ThreadPoolExecutor, as_completed

  batch_size = 55
  batches = [needs_tr[i : i + batch_size] for i in range(0, len(needs_tr), batch_size)]
  print(
      f"[Step 2 | Front-Door EN Transliteration] Translating {len(needs_tr)} non-English headline(s) "
      f"across {len(batches)} parallel batch(es) ({len(candidates) - len(needs_tr)} already English/cached)...",
      flush=True,
  )

  def _run_tr_batch(b_idx: int, chunk: List[dict]) -> dict[str, str]:
    rot_keys = keys[b_idx % len(keys) :] + keys[: b_idx % len(keys)]
    mini = [
        {
            "article_id": x["article_id"],
            "lang": x.get("lang", ""),
            "title": str(x.get("_raw_clean_for_tr") or x.get("title") or "")[:180],
        }
        for x in chunk
    ]
    tr_prompt = f"""
Translate AND cleanly transliterate EVERY headline below (from any world/Indian language) into crisp, literal canonical ASCII English (`canonical_en`) for cross-language news deduplication.
- Use consistent standardized Romanized English names for Indian people, places, dishes, weaves, and zodiac signs (e.g. `Suvendu Adhikari`, `Mamata Banerjee`, `RG Kar Medical College`, `Rubel Sheikh`, `Chinakuri Asansol`, `Kupwara`, `Darjeeling`, `Shorshe Ilish`, `Aloo Posto`, `Mesh Rashi`, `Nifty`).
- Strip outlet/publisher suffixes, `Breaking:`, `Watch:`, and `Trending IN` wrappers.
- Output STRICTLY ASCII/Latin English characters (ZERO Bengali, Devanagari, Tamil, Malayalam, Urdu, Arabic, CJK, or Cyrillic script).

ITEMS ({len(mini)}):
{json.dumps(mini, ensure_ascii=False)}
"""
    res = call_gemini_structured(
        keys=rot_keys,
        prompt=tr_prompt,
        schema_cls=_QuickEnTitleBatch,
        validator_fn=lambda d: isinstance(d.get("items"), list) and len(d["items"]) >= max(1, int(len(chunk) * 0.6)),
        stage_label=f"Front-Door EN Transliteration ({b_idx + 1}/{len(batches)})",
        temperature=0.05,
        max_504_rounds=2,
    )
    out_m: dict[str, str] = {}
    for it in (res.get("items") or []):
      aid_i = str(it.get("article_id") or "").strip()
      ce = _strip_format_wrappers(str(it.get("canonical_en") or ""))
      if aid_i and ce and not _NON_LATIN_SCRIPT_RE.search(ce):
        out_m[aid_i] = ce[:240]
    return out_m

  newly_translated: dict[str, str] = {}
  workers = max(1, min(4, len(keys), len(batches)))
  with ThreadPoolExecutor(max_workers=workers) as tr_pool:
    futs = [tr_pool.submit(_run_tr_batch, bi, ch) for bi, ch in enumerate(batches)]
    for fut in as_completed(futs):
      try:
        newly_translated.update(fut.result() or {})
      except Exception as exc:
        print(f"[Step 2 | Front-Door EN Warning] Batch skipped ({str(exc)[:80]}).", flush=True)

  if newly_translated and os.path.isfile(db_path):
    conn = sqlite3.connect(db_path)
    ensure_aired_history_table(conn)
    conn.executemany(
        "UPDATE articles SET canonical_en = ? WHERE article_id = ?",
        [(ce_v, aid_k) for aid_k, ce_v in newly_translated.items()],
    )
    conn.commit()
    conn.close()

  for c in needs_tr:
    c.pop("_raw_clean_for_tr", None)
    ce_v = newly_translated.get(c["article_id"], "")
    c["canonical_en"] = ce_v if ce_v else _strip_format_wrappers(c.get("title") or "")

  return len(newly_translated)


def _embed_hash_for(text: str, model_name: str = _DEDUP_EMBED_MODEL, dim: int = _DEDUP_EMBED_DIM) -> str:
  clean_t = re.sub(r"\s+", " ", str(text or "")).strip()[:280]
  return hashlib.md5(f"{model_name}:{dim}:{clean_t}".encode("utf-8")).hexdigest()


def _embed_texts_cached(
    texts: List[str],
    keys: List[str],
    db_path: str = DB_PATH,
    model_name: str = _DEDUP_EMBED_MODEL,
    dim: int = _DEDUP_EMBED_DIM,
) -> dict[str, Any]:
  """
  Computes L2-normalized 768-dim semantic embeddings via `gemini-embedding-001` with persistent SQLite caching
  (`text_embeddings`), parallel batching (100/call), and dead-key protection.
  """
  try:
    import numpy as np
  except ImportError:
    return {}

  unique_by_hash: dict[str, str] = {}
  for raw_t in texts:
    clean_t = re.sub(r"\s+", " ", str(raw_t or "")).strip()[:280]
    if len(clean_t) < 6:
      continue
    h = hashlib.md5(f"{model_name}:{dim}:{clean_t}".encode("utf-8")).hexdigest()
    unique_by_hash.setdefault(h, clean_t)

  if not unique_by_hash:
    return {}

  vectors: dict[str, Any] = {}
  all_hashes = list(unique_by_hash.keys())

  if os.path.isfile(db_path):
    conn = sqlite3.connect(db_path)
    ensure_aired_history_table(conn)
    for i in range(0, len(all_hashes), 400):
      chunk_h = all_hashes[i : i + 400]
      ph = ",".join("?" for _ in chunk_h)
      for h_row, blob in conn.execute(
          f"SELECT text_hash, vec FROM text_embeddings WHERE model = ? AND dim = ? AND text_hash IN ({ph})",
          [model_name, dim, *chunk_h],
      ).fetchall():
        arr = np.frombuffer(blob, dtype=np.float32)
        if arr.size == dim:
          vectors[h_row] = arr.copy()
    conn.close()

  missing_pairs = [(h, unique_by_hash[h]) for h in all_hashes if h not in vectors]
  active_keys = [k for k in (keys or []) if k not in _DEAD_GEMINI_KEYS]
  if not missing_pairs or not active_keys:
    return vectors

  from concurrent.futures import ThreadPoolExecutor, as_completed

  batch_sz = 100
  batches = [missing_pairs[i : i + batch_sz] for i in range(0, len(missing_pairs), batch_sz)]
  print(
      f"[Step 2 | Semantic Embed] Embedding {len(missing_pairs)} English headline(s) across {len(batches)} batch(es) "
      f"({len(vectors)} cached) via {model_name}...",
      flush=True,
  )

  def _embed_batch(b_idx: int, pairs: List[tuple[str, str]]) -> dict[str, Any]:
    rot_k = active_keys[b_idx % len(active_keys) :] + active_keys[: b_idx % len(active_keys)]
    payload_texts = [p[1] for p in pairs]
    for api_key in rot_k:
      if api_key in _DEAD_GEMINI_KEYS:
        continue
      try:
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=45_000))
        res = client.models.embed_content(
            model=model_name,
            contents=payload_texts,
            config=types.EmbedContentConfig(
                task_type="SEMANTIC_SIMILARITY",
                output_dimensionality=dim,
            ),
        )
        embs = list(getattr(res, "embeddings", None) or [])
        if len(embs) != len(pairs):
          continue
        out_b: dict[str, Any] = {}
        for (h_k, _), emb_obj in zip(pairs, embs):
          v = np.asarray(emb_obj.values, dtype=np.float32)
          if v.size == dim:
            norm = float(np.linalg.norm(v))
            if norm > 1e-8:
              out_b[h_k] = (v / norm).astype(np.float32)
        if out_b:
          return out_b
      except Exception as exc:
        err_s = str(exc)
        if any(tok in err_s for tok in ("CONSUMER_SUSPENDED", "API_KEY_INVALID", "free tier is not available", "PERMISSION_DENIED")):
          with _PROMPT_LOG_LOCK:
            _DEAD_GEMINI_KEYS.add(api_key)
        continue
    return {}

  newly_embedded: dict[str, Any] = {}
  workers = max(1, min(4, len(active_keys), len(batches)))
  with ThreadPoolExecutor(max_workers=workers) as emb_pool:
    futs = [emb_pool.submit(_embed_batch, bi, bt) for bi, bt in enumerate(batches)]
    for fut in as_completed(futs):
      try:
        newly_embedded.update(fut.result() or {})
      except Exception:
        pass

  if newly_embedded:
    vectors.update(newly_embedded)
    if os.path.isfile(db_path):
      now_iso = datetime.now(timezone.utc).isoformat()
      prune_iso = (datetime.now(timezone.utc) - timedelta(days=35)).isoformat()
      conn = sqlite3.connect(db_path)
      ensure_aired_history_table(conn)
      conn.executemany(
          "INSERT OR REPLACE INTO text_embeddings (text_hash, model, dim, vec, created_at) VALUES (?, ?, ?, ?, ?)",
          [(h_k, model_name, dim, v_arr.tobytes(), now_iso) for h_k, v_arr in newly_embedded.items()],
      )
      conn.execute("DELETE FROM text_embeddings WHERE created_at < ?", (prune_iso,))
      conn.commit()
      conn.close()

  return vectors


def fetch_fresh_candidates(edition_slot: str = "MORNING", db_path: str = DB_PATH) -> List[dict]:
  conn = sqlite3.connect(db_path)
  conn.row_factory = sqlite3.Row
  ensure_aired_history_table(conn)
  cur = conn.cursor()

  existing_cols = {r[1] for r in cur.execute("PRAGMA table_info(articles)").fetchall()}
  has_bucket = "bucket" in existing_cols
  bucket_sel = "bucket" if has_bucket else "'NEWS' AS bucket"

  now_utc = datetime.now(timezone.utc)
  cutoff_hours = 744 if edition_slot in ("PINK_BULLETIN", "OWLS_BOX") else 72  # >=31 days (1+ month) no-repeat for non-news
  cutoff_iso = (now_utc - timedelta(hours=cutoff_hours)).isoformat()
  aired_rows = cur.execute(
      "SELECT title, canonical_en, event_fingerprint, used_as FROM articles WHERE processed = 1 AND COALESCE(used_as, '') != 'TICKER' AND aired_at >= ?",
      (cutoff_iso,),
  ).fetchall()
  recently_aired_titles = []
  for r in aired_rows:
    for val in (r["title"], r["canonical_en"], r["event_fingerprint"]):
      if val and str(val).strip():
        recently_aired_titles.append(str(val).strip())

  aired_eng = cur.execute(
      "SELECT headline, category_slug, event_fingerprint FROM aired_stories WHERE aired_at >= ?",
      (cutoff_iso,),
  ).fetchall()
  for row in aired_eng:
    for val in (row["headline"], row["event_fingerprint"]):
      if val and str(val).strip():
        recently_aired_titles.append(str(val).strip())

  rows = cur.execute(
      f"""
          SELECT article_id, source, region, lang, bucket, title, summary, url, published_at, canonical_en, event_fingerprint
          FROM (
              SELECT article_id, source, region, lang, {bucket_sel}, title, summary, url, published_at, canonical_en, event_fingerprint,
                     ROW_NUMBER() OVER (PARTITION BY source ORDER BY fetched_at DESC, rowid ASC) AS rn
              FROM articles
              WHERE processed = 0
          )
          WHERE rn <= 25
      """
  ).fetchall()
  raw_candidates = [dict(r) for r in rows]
  for _rc in raw_candidates:
    _rc["title"] = sanitize_scraped_text(_rc.get("title") or "")
    _rc["summary"] = sanitize_scraped_text(_rc.get("summary") or "")

  conn.close()

  allowed_buckets = {
      "MORNING": {"NEWS"},
      "EVENING": {"NEWS"},
      "PINK_BULLETIN": {
          "WOMEN_WINS", "BEAUTY_FASHION", "OTT_ANIME", "WOMEN_FITNESS", "WOMEN_NUTRITION",
          "WOMEN_HEALTH_MIND", "WOMEN_MONEY_CAREER", "FILMING_PORTRAITS", "HOME_LIVING",
      },
      "OWLS_BOX": {
          "OTT_ANIME", "LITRPG_SFF", "SPORTS", "TRAVEL", "WOMEN_WINS",
          "COMEBACKS", "FOOD", "NIGHT_TECH", "NIGHT_CURIOSITY",
      },
  }.get(edition_slot, {"NEWS"})
  # Hard NEWS stays strictly <=24h; evergreen non-news has NO age time cap (unused items accumulate safely)
  max_age_hr = None if edition_slot in ("PINK_BULLETIN", "OWLS_BOX") else 24.0

  print(
      f"[Step 2] Front-door English transliteration & umbrella deduplication across {len(raw_candidates)} candidates "
      f"(vs {len(recently_aired_titles)} recently aired titles)...",
      flush=True,
  )
  _pink_mens_sports_re = re.compile(
      r"\b(ipl\b|bcci|kohli|virat|rohit\s+sharma|bumrah|dhoni|shubman|gill|suryakumar|hardik|ranji|test\s+match|odi\s+series|t20\s+world\s+cup|mohun\s+bagan|east\s+bengal|isl\b|ronaldo|messi|premier\s+league)\b",
      re.I,
  )
  _wb_kw_re = re.compile(
      r"\b(kolkata|west\s+bengal|bengal|howrah|siliguri|darjeeling|asansol|durgapur|malda|mamata|suvendu|"
      r"strand\s+road|r\.?\s*g\.?\s*kar|new\s+town|salt\s+lake|behala|birbhum|murshidabad|nadia|purulia|"
      r"bankura|midnapore|barrackpore|brigade\s+parade|kmc|esplanade|tollygunge|jadavpur|sealdah)\b",
      re.I,
  )
  _in_kw_re = re.compile(
      r"\b(india|indian|modi|delhi|mumbai|chennai|bengaluru|hyderabad|tamil\s+nadu|kerala|maharashtra|gujarat|"
      r"up\b|bihar|rbi|sebi|nifty|sensex|isro|lok\s+sabha|rajya\s+sabha|bjp|congress|dmk|tmc|supreme\s+court\s+of\s+india)\b",
      re.I,
  )

  def _merge_under_umbrella(umbrella: dict, cand: dict):
    """Folds any language/format variant cleanly under the English umbrella cluster."""
    aid_c = cand["article_id"]
    if aid_c != umbrella["article_id"] and aid_c not in umbrella["related_ids"]:
      umbrella["related_ids"].append(aid_c)
    for rel_sub in (cand.get("related_ids") or []):
      if rel_sub != umbrella["article_id"] and rel_sub not in umbrella["related_ids"]:
        umbrella["related_ids"].append(rel_sub)
    for c_lang in (cand.get("cluster_langs") or [str(cand.get("lang") or "en").lower()]):
      if c_lang not in umbrella["cluster_langs"]:
        umbrella["cluster_langs"].append(c_lang)
    for c_src in (cand.get("all_sources") or [cand["source"]]):
      if c_src not in umbrella["all_sources"]:
        umbrella["buzz_count"] += 1
        umbrella["all_sources"].append(c_src)
    merged_en_blob = f"{umbrella.get('canonical_en') or umbrella.get('title', '')} {cand.get('canonical_en') or cand.get('title', '')}"
    if cand["region"] == "WEST_BENGAL" and _wb_kw_re.search(merged_en_blob):
      umbrella["region"] = "WEST_BENGAL"
    elif cand["region"] == "INDIA" and umbrella["region"] == "WORLD" and _in_kw_re.search(merged_en_blob):
      umbrella["region"] = "INDIA"
    if cand.get("summary") and cand["summary"] not in umbrella.get("summary", "") and len(umbrella.get("summary", "")) < 900:
      umbrella["summary"] = f"{umbrella.get('summary', '')} | {cand['source']}: {cand['summary']}"[:950]

  # Pass 0: Filter by bucket, age, e-paper noise & collapse exact canonical URL / exact raw-title duplicates first (0 API calls)
  eligible_seeds: List[dict] = []
  by_raw_exact: dict[str, dict] = {}
  exact_raw_collapsed = 0
  for cand in raw_candidates:
    if cand.get("bucket", "NEWS") not in allowed_buckets:
      continue
    if edition_slot in ("MORNING", "EVENING") and _EPAPER_NOISE_STEP2_RE.search(str(cand.get("title") or "")):
      continue
    pdt = parse_published_dt(cand.get("published_at", ""))
    if pdt is not None:
      age_hrs = round((now_utc - pdt).total_seconds() / 3600.0, 1)
      eff_cap = 168.0 if cand.get("bucket") == "SPORTS" else max_age_hr
      if eff_cap is not None and age_hrs > eff_cap:
        continue
      cand["age_hours"] = max(0.0, age_hrs)
    else:
      cand["age_hours"] = None

    raw_clean = _strip_format_wrappers(cand.get("title") or "")
    if len(raw_clean) < 6:
      continue
    is_nat_en = _is_native_english_text(raw_clean, cand.get("lang", "en"))
    url_k = _canonical_url_key(cand.get("url", ""))
    raw_k = f"r:{re.sub(r'[^0-9a-zA-Z\u0400-\u0D7F\u3040-\u9FFF]+', '', raw_clean.lower())[:96]}"
    hit_ex = (by_raw_exact.get(url_k) if url_k else None) or by_raw_exact.get(raw_k)
    if hit_ex is not None:
      cand["buzz_count"] = 1
      cand["all_sources"] = [cand["source"]]
      cand["related_ids"] = []
      cand["cluster_langs"] = [str(cand.get("lang") or "en").lower()]
      _merge_under_umbrella(hit_ex, cand)
      exact_raw_collapsed += 1
      continue

    cand["_is_native_en"] = is_nat_en
    cand["buzz_count"] = 1
    cand["all_sources"] = [cand["source"]]
    cand["related_ids"] = []
    cand["cluster_langs"] = [str(cand.get("lang") or "en").lower()]
    if url_k:
      by_raw_exact[url_k] = cand
    by_raw_exact[raw_k] = cand
    eligible_seeds.append(cand)

  # Pass 1: Translate & transliterate ALL non-English / non-Latin titles into canonical English FIRST (cached in SQLite)
  try:
    dedup_keys = load_gemini_keys()
  except Exception:
    dedup_keys = []
  newly_tr_cnt = _translate_titles_to_english_cached(eligible_seeds, keys=dedup_keys, db_path=db_path)

  # Promote every candidate's working title to its clean English umbrella form (preserving raw headline in `original_title`)
  en_ready_seeds: List[dict] = []
  for cand in eligible_seeds:
    en_title = _strip_format_wrappers(cand.get("canonical_en") or cand.get("title") or "")
    if len(en_title) < 6:
      continue
    if edition_slot in ("MORNING", "EVENING") and _EPAPER_NOISE_STEP2_RE.search(en_title):
      continue
    if edition_slot == "PINK_BULLETIN" and cand.get("bucket") == "NEWS":
      t_chk = f"{en_title} {cand.get('summary', '')}"
      if _pink_mens_sports_re.search(t_chk) and not re.search(r"\b(women|woman|wpl|ind-w|mandhana|harmanpreet|female|girl)\b", t_chk, re.I):
        continue
    if not cand.get("_is_native_en"):
      cand.setdefault("original_title", cand.get("title", ""))
    cand["canonical_en"] = en_title
    cand["title"] = en_title
    cand["_geo_tags"] = _extract_geo_tags(f"{en_title} {cand.get('summary', '')[:160]}")
    # Upgrade region cleanly when translated Bengali/regional story names Kolkata/WB landmarks
    if cand["region"] == "WORLD" and _wb_kw_re.search(en_title):
      cand["region"] = "WEST_BENGAL"
    en_ready_seeds.append(cand)

  # Pass 2: Embed all English umbrella titles + recently aired English titles (cached in SQLite `text_embeddings`)
  aired_en_texts = list(dict.fromkeys(
      nt for nt in (_strip_format_wrappers(t) for t in recently_aired_titles if t)
      if len(nt) >= 6 and not _NON_LATIN_SCRIPT_RE.search(nt)
  ))
  embed_map: dict[str, Any] = {}
  if dedup_keys and en_ready_seeds:
    embed_map = _embed_texts_cached(
        [c["canonical_en"] for c in en_ready_seeds] + aired_en_texts,
        keys=dedup_keys,
        db_path=db_path,
    )

  aired_indexed = [(t.lower(), normalize_tokens(t)) for t in aired_en_texts]
  aired_mat = None
  try:
    import numpy as np
    aired_vecs = [embed_map[_embed_hash_for(t)] for t in aired_en_texts if _embed_hash_for(t) in embed_map]
    if aired_vecs:
      aired_mat = np.vstack(aired_vecs).astype(np.float32)
  except Exception:
    np = None  # type: ignore[assignment]
    aired_mat = None

  # Filter against recently aired stories (English lexical + English semantic; blocks routine follow-ups cleanly)
  fresh_en: List[dict] = []
  aired_killed = 0
  dup_thresh = 0.60 if edition_slot in ("MORNING", "EVENING") else 0.45
  aired_sem_thresh = 0.84 if edition_slot in ("MORNING", "EVENING") else 0.80

  for cand in en_ready_seeds:
    c_en = cand["canonical_en"]
    c_low = c_en.lower()
    c_tok = normalize_tokens(c_en)
    is_major_break_update = (
        edition_slot in ("MORNING", "EVENING")
        and bool(MAJOR_BREAK_RE.search(c_low))
        and not bool(ROUTINE_FOLLOWUP_RE.search(c_low))
    )
    if not is_major_break_update:
      lex_dup = any(_fast_headlines_match(c_low, c_tok, a_low, a_tok, threshold=dup_thresh) for a_low, a_tok in aired_indexed)
      sem_dup = False
      if (not lex_dup) and (aired_mat is not None):
        c_vec = embed_map.get(_embed_hash_for(c_en))
        if c_vec is not None and float(np.max(aired_mat @ c_vec)) >= aired_sem_thresh:
          sem_dup = True
      if lex_dup or sem_dup:
        aired_killed += 1
        continue
    fresh_en.append(cand)

  # Pass 3: Group ALL same-story articles under the ENGLISH NEWS UMBRELLA
  # Native English articles ALWAYS seed clusters first so every multi-language story wears the cleanest English umbrella!
  fresh_en.sort(
      key=lambda x: (
          1 if x.get("_is_native_en") else 0,
          int(x.get("buzz_count", 1)),
          len(str(x.get("summary") or "")),
          -(float(x["age_hours"]) if x.get("age_hours") is not None else 12.0),
      ),
      reverse=True,
  )

  _generic_cluster_toks = {
      "india", "indian", "west", "bengal", "kolkata", "delhi", "mumbai", "world", "state",
      "north", "south", "east", "news", "report", "reports", "today", "police", "court",
      "govt", "government", "minister", "chief", "official", "officials", "party", "leader",
      "killed", "dead", "death", "attack", "strike", "strikes", "arrested", "case", "probe",
      "protest", "video", "viral", "update", "2026", "2027",
  }

  deduped: List[dict] = []
  deduped_meta: List[tuple[str, set[str], set[str]]] = []  # (en_low, en_tok, geo_tags)
  by_en_exact: dict[str, int] = {}
  medoid_vecs: List[Any] = []
  medoid_indices: List[int] = []
  medoid_mat = None
  medoid_dirty = False
  en_exact_merged = 0
  sem_merged_cnt = 0
  lex_merged_cnt = 0

  for cand in fresh_en:
    c_en = cand["canonical_en"]
    c_low = c_en.lower()
    c_tok = normalize_tokens(c_en)
    c_geo = cand["_geo_tags"]
    c_vec = embed_map.get(_embed_hash_for(c_en))
    en_key = re.sub(r"[^0-9a-z]+", "", c_low)[:96]

    matched_idx = -1
    matched_via = ""

    # 3A. Instant exact English title match (catches identical translations & syndicated copies)
    if en_key and en_key in by_en_exact:
      matched_idx, matched_via = by_en_exact[en_key], "en_exact"

    # 3B. Vectorized English semantic medoid similarity (catches paraphrased headlines across all languages/formats)
    if matched_idx < 0 and c_vec is not None and np is not None and medoid_vecs:
      if medoid_dirty or medoid_mat is None:
        medoid_mat = np.vstack(medoid_vecs).astype(np.float32)
        medoid_dirty = False
      sims = medoid_mat @ c_vec
      best_row = int(np.argmax(sims))
      best_sim = float(sims[best_row])
      if best_sim >= 0.80:
        cand_ci = medoid_indices[best_row]
        e_low, e_tok, e_geo = deduped_meta[cand_ci]
        geo_conflict = _has_exclusive_geo_conflict(c_geo, e_geo)
        if geo_conflict:
          if best_sim >= 0.92:
            matched_idx, matched_via = cand_ci, "sem"
        else:
          shared_spec = len((c_tok & e_tok) - _generic_cluster_toks)
          if best_sim >= 0.86 or (best_sim >= 0.80 and (shared_spec >= 2 or (c_geo and (c_geo & e_geo)))):
            matched_idx, matched_via = cand_ci, "sem"

    # 3C. English lexical token & sequence match fallback (geo-conflict protected)
    if matched_idx < 0:
      for ex_i, (e_low, e_tok, e_geo) in enumerate(deduped_meta):
        if _has_exclusive_geo_conflict(c_geo, e_geo):
          continue
        if _fast_headlines_match(c_low, c_tok, e_low, e_tok, threshold=0.54):
          matched_idx, matched_via = ex_i, "lex"
          break

    if matched_idx >= 0:
      _merge_under_umbrella(deduped[matched_idx], cand)
      deduped_meta[matched_idx] = (
          deduped_meta[matched_idx][0],
          deduped_meta[matched_idx][1],
          deduped_meta[matched_idx][2] | c_geo,
      )
      if matched_via == "en_exact":
        en_exact_merged += 1
      elif matched_via == "sem":
        sem_merged_cnt += 1
      else:
        lex_merged_cnt += 1
    else:
      new_i = len(deduped)
      deduped.append(cand)
      deduped_meta.append((c_low, c_tok, set(c_geo)))
      if en_key:
        by_en_exact[en_key] = new_i
      if c_vec is not None:
        medoid_vecs.append(c_vec)
        medoid_indices.append(new_i)
        medoid_dirty = True

  for d_it in deduped:
    d_it.pop("_is_native_en", None)
    d_it.pop("_geo_tags", None)

  multi_lang_clusters = sum(1 for d_it in deduped if len(d_it.get("cluster_langs") or []) >= 2)
  print(
      f"[Step 2 | English Umbrella Dedup] {len(eligible_seeds)} eligible (raw exact -{exact_raw_collapsed}, "
      f"translated {newly_tr_cnt} -> EN) | Killed {aired_killed} aired repeats | "
      f"Grouped under EN umbrellas: {en_exact_merged} exact + {sem_merged_cnt} semantic + {lex_merged_cnt} lexical -> "
      f"{len(deduped)} unified English clusters ({multi_lang_clusters} multi-language).",
      flush=True,
  )

  for cand_item in deduped:
    lw, ltier = compute_bengali_accessibility_weight(cand_item)
    cand_item["local_weight"] = lw
    cand_item["local_tier"] = ltier

  # Prioritize multi-paper buzz & 1.5x/1.3x/1.1x Bengali/Kolkata/India accessibility on lifestyle buckets, then freshness
  deduped.sort(
      key=lambda x: (
          1 if x.get("bucket", "NEWS") != "NEWS" else 0,
          round(int(x.get("buzz_count", 1)) * float(x.get("local_weight", 1.0)), 2),
          float(x.get("local_weight", 1.0)),
          -(float(x["age_hours"]) if x.get("age_hours") is not None else 12.0),
      ),
      reverse=True,
  )

  def _pick_diverse_pool(items: List[dict], limit: int, max_per_source: int = 3) -> List[dict]:
    """Keeps all multi-outlet viral stories first, then spreads remaining slots across distinct newspapers."""
    picked: List[dict] = []
    seen_ids: set[str] = set()
    src_counts: dict[str, int] = {}

    # Pass 1: Keep all multi-source viral stories (buzz_count >= 2)
    for it in items:
      if len(picked) >= limit:
        break
      if int(it.get("buzz_count", 1)) >= 2:
        picked.append(it)
        seen_ids.add(it["article_id"])
        sk = it.get("source", "")
        src_counts[sk] = src_counts.get(sk, 0) + 1

    # Pass 2: Fill remaining slots with strict per-source diversity cap (prevents 1 feed flooding the slate)
    for it in items:
      if len(picked) >= limit:
        break
      if it["article_id"] in seen_ids:
        continue
      sk = it.get("source", "")
      cap = 6 if sk == "Anandabazar Front Page" else ((max_per_source + 1) if sk.startswith("GNews ") else max_per_source)
      if src_counts.get(sk, 0) < cap:
        picked.append(it)
        seen_ids.add(it["article_id"])
        src_counts[sk] = src_counts.get(sk, 0) + 1
    return picked

  if edition_slot in ("PINK_BULLETIN", "OWLS_BOX"):
    active_topic_buckets = (
        (
            "WOMEN_WINS", "BEAUTY_FASHION", "OTT_ANIME", "WOMEN_FITNESS", "WOMEN_NUTRITION",
            "WOMEN_HEALTH_MIND", "WOMEN_MONEY_CAREER", "FILMING_PORTRAITS", "HOME_LIVING",
        )
        if edition_slot == "PINK_BULLETIN"
        else (
            "OTT_ANIME", "LITRPG_SFF", "SPORTS", "TRAVEL", "COMEBACKS",
            "WOMEN_WINS", "FOOD", "NIGHT_TECH", "NIGHT_CURIOSITY",
        )
    )
    per_bkt_limit = 20
    topic_pool: List[dict] = []
    for bkt in active_topic_buckets:
      bkt_items = [c for c in deduped if c.get("bucket") == bkt]
      topic_pool.extend(_pick_diverse_pool(bkt_items, limit=per_bkt_limit, max_per_source=2))
    _show_hardnews_ban_re = re.compile(
        r"\b(high\s+court|supreme\s+court|divorce\s+decree|termination\s+petition|domestic\s+cruelty|"
        r"acquisition\s+deal|stock\s+buyback|murder|rape|arrested|fir\b|chargesheet|bjp|tmc|parliament|"
        r"ipl\b|bcci|kohli|virat|rohit\s+sharma|bumrah|encounter|airstrike|tariff\s+war)\b",
        re.I,
    )
    topic_pool = [c for c in topic_pool if not _show_hardnews_ban_re.search(f"{c.get('title', '')} {c.get('summary', '')}")]
    if edition_slot == "PINK_BULLETIN":
      _pink_male_or_offtheme_re = re.compile(
          r"\b((?:a\s+|this\s+|young\s+|old\s+|elderly\s+)?(?:man|guy|boy|father|dad|husband|brother|grandfather|uncle)\s+"
          r"(?:who\s+)?(?:rescues?|rescued|saves?|saved|adopts?|adopted|feeds?|fed|builds?|built|walks?|walked|helps?|helped|wins?|won|finds?|found|carries?|carried)|"
          r"(?:stray\s+)?(?:dog|puppy|cat|kitten|animal|pet)\s+rescue|rescues?\s+(?:a\s+)?(?:stray\s+)?(?:dog|puppy|cat|kitten|animal)|"
          r"rescued\s+(?:a\s+)?(?:stray\s+)?(?:dog|puppy|cat|kitten|animal)|man\s+and\s+his\b)\b",
          re.I,
      )
      _pink_woman_in_title_re = re.compile(r"\b(woman|women|girl|girls|mother|mom|sister|female|bride|wife|daughter|actress|ladies|lady)\b", re.I)
      topic_pool = [
          c for c in topic_pool
          if not (
              _pink_male_or_offtheme_re.search(f"{c.get('title', '')} {c.get('summary', '')}")
              and not _pink_woman_in_title_re.search(str(c.get("title") or ""))
          )
      ]
    wb_pool, india_pool, world_pool = [], [], []
    selected_pool = topic_pool
    enrich_list = [c for c in selected_pool if "news.google.com/" not in str(c.get("url", ""))][:24]
  else:
    wb_pool = _pick_diverse_pool([c for c in deduped if c["region"] == "WEST_BENGAL"], limit=35, max_per_source=3)
    india_pool = _pick_diverse_pool([c for c in deduped if c["region"] == "INDIA"], limit=55, max_per_source=2)
    world_pool = _pick_diverse_pool([c for c in deduped if c["region"] == "WORLD"], limit=40, max_per_source=2)
    selected_pool = wb_pool + india_pool + world_pool
    # Enrich evenly across ALL 3 regions (skipping Google News JS redirect URLs that return blank to requests)
    def _is_enrichable(c_it: dict) -> bool:
      u = str(c_it.get("url", ""))
      return "news.google.com/" not in u and "trends.google.com/trending/rss" not in u

    enrich_list = (
        [c for c in wb_pool if _is_enrichable(c)][:8]
        + [c for c in india_pool if _is_enrichable(c)][:10]
        + [c for c in world_pool if _is_enrichable(c)][:8]
    )

  distinct_srcs = len({c.get("source", "") for c in selected_pool})
  print(
      f"[Step 2] Balanced Slate Ready: {len(selected_pool)} candidates across {distinct_srcs} distinct newspapers "
      f"({len(wb_pool)} WB, {len(india_pool)} India, {len(world_pool)} World). Enriching {len(enrich_list)} leads in parallel...",
      flush=True,
  )
  from concurrent.futures import ThreadPoolExecutor, as_completed
  with ThreadPoolExecutor(max_workers=8) as ctx_pool:
    futs = {ctx_pool.submit(fetch_article_lead, item.get("url", "")): item for item in enrich_list}
    done_e = 0
    for fut in as_completed(futs):
      done_e += 1
      item = futs[fut]
      lead = fut.result()
      if lead:
        item["full_context"] = lead
      print(
          f"[Step 2 | Context {done_e}/{len(enrich_list)}] [{item.get('region')}] {item.get('source', 'web')} ({len(lead)} chars)",
          flush=True,
      )

  return selected_pool


def mark_edition_usage(
    edition_id: str,
    main_ids: List[str],
    ticker_ids: List[str],
    aired_story_records: Optional[List[dict]] = None,
    db_path: str = DB_PATH,
):
  conn = sqlite3.connect(db_path)
  ensure_aired_history_table(conn)
  now_iso = datetime.now(timezone.utc).isoformat()

  real_main_ids = [mid for mid in main_ids if not mid.startswith("SPECIAL_")]
  if real_main_ids:
    ph = ",".join("?" for _ in real_main_ids)
    conn.execute(
        f"""
            UPDATE articles
            SET processed = 1, edition_id = ?, used_as = 'MAIN', aired_at = ?
            WHERE article_id IN ({ph})
        """,
        [edition_id, now_iso, *real_main_ids],
    )

  if ticker_ids:
    ph = ",".join("?" for _ in ticker_ids)
    conn.execute(
        f"""
            UPDATE articles
            SET processed = 1, edition_id = ?, used_as = 'TICKER', aired_at = ?
            WHERE article_id IN ({ph}) AND processed = 0
        """,
        [edition_id, now_iso, *ticker_ids],
    )

  if aired_story_records:
    for rec in aired_story_records:
      conn.execute(
          """
              INSERT INTO aired_stories (edition_id, aired_at, category_slug, headline, summary, event_fingerprint)
              VALUES (?, ?, ?, ?, ?, ?)
          """,
          (
              edition_id,
              now_iso,
              str(rec.get("category_slug", ""))[:80],
              str(rec.get("headline", ""))[:180],
              str(rec.get("summary", ""))[:480],
              str(rec.get("event_fingerprint", ""))[:220],
          ),
      )

  conn.commit()
  conn.close()
  print(
      f"[Step 2 | DB] Recorded edition {edition_id}: {len(real_main_ids)} main IDs, "
      f"{len(ticker_ids)} ticker IDs, {len(aired_story_records or [])} aired stories.",
      flush=True,
  )


import io as _io_val
import threading as _threading_val

REALTIME_PROMPTS_LOG_JSON = os.path.join("build", "realtime_prompts_log.json")
_PROMPT_LOG_LOCK = _threading_val.Lock()
_STDOUT_CAPTURE_LOCK = _threading_val.Lock()
_LOGGED_PROMPT_HASHES: set[str] = set()
_DEAD_GEMINI_KEYS: set[str] = set()
_PROMPT_LOG_LOADED = False


def _log_realtime_prompt(
    stage_label: str,
    prompt_text: str,
    model_name: str = "",
    temperature: float = 0.4,
    round_num: int = 1,
):
  """Logs unique real-time prompts to build/realtime_prompts_log.json (skips identical retry prompts)."""
  global _PROMPT_LOG_LOADED
  clean_p = str(prompt_text or "").strip()
  if not clean_p:
    return
  p_hash = hashlib.md5(clean_p.encode("utf-8")).hexdigest()

  with _PROMPT_LOG_LOCK:
    entries: List[dict] = []
    if os.path.isfile(REALTIME_PROMPTS_LOG_JSON):
      try:
        with open(REALTIME_PROMPTS_LOG_JSON, "r", encoding="utf-8") as rf:
          loaded = json.load(rf)
          if isinstance(loaded, list):
            entries = loaded
      except Exception:
        entries = []
    if not _PROMPT_LOG_LOADED:
      for e in entries:
        if isinstance(e, dict) and e.get("prompt_hash"):
          _LOGGED_PROMPT_HASHES.add(str(e["prompt_hash"]))
      _PROMPT_LOG_LOADED = True

    if p_hash in _LOGGED_PROMPT_HASHES:
      return

    _LOGGED_PROMPT_HASHES.add(p_hash)
    entries.append({
        "timestamp_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "stage_label": stage_label,
        "model": model_name,
        "temperature": round(float(temperature), 2),
        "round": int(round_num),
        "prompt_hash": p_hash,
        "char_len": len(clean_p),
        "word_len": len(clean_p.split()),
        "prompt": clean_p,
    })
    os.makedirs(os.path.dirname(REALTIME_PROMPTS_LOG_JSON), exist_ok=True)
    tmp_p = REALTIME_PROMPTS_LOG_JSON + ".tmp"
    with open(tmp_p, "w", encoding="utf-8") as wf:
      json.dump(entries, wf, indent=2, ensure_ascii=False)
    try:
      os.replace(tmp_p, REALTIME_PROMPTS_LOG_JSON)
    except PermissionError:
      with open(REALTIME_PROMPTS_LOG_JSON, "w", encoding="utf-8") as wf:
        json.dump(entries, wf, indent=2, ensure_ascii=False)


class _TeeStdout:
  """Forwards validator prints live to terminal AND captures them so Gemini receives exact self-correction feedback."""
  def __init__(self, orig):
    self._orig = orig
    self._buf = _io_val.StringIO()

  def write(self, data):
    self._orig.write(data)
    self._buf.write(data)
    return len(data)

  def flush(self):
    self._orig.flush()

  def getvalue(self) -> str:
    return self._buf.getvalue().strip()


class AuditReport:
  """Pillar A: Non-short-circuiting quality audit carrying ALL defects, passing sections, and objective fitness score."""

  def __init__(self):
    self.defects: List[dict] = []
    self.passing_sections: List[str] = []
    self.segment_defect_ranks: set[int] = set()

  def add_defect(
      self,
      gate: str,
      exact_path: str,
      offending_value: str,
      why_it_failed: str,
      how_to_fix: str,
      severity: int = 15,
      category: str = "STRUCTURAL",
      story_rank: Optional[int] = None,
  ):
    self.defects.append({
        "gate": str(gate).upper(),
        "exact_path": str(exact_path),
        "offending_value": str(offending_value or "").strip()[:260],
        "why_it_failed": str(why_it_failed).strip(),
        "how_to_fix": str(how_to_fix).strip(),
        "severity": int(severity),
        "category": str(category).upper(),
        "story_rank": story_rank,
    })
    if story_rank is not None:
      self.segment_defect_ranks.add(int(story_rank))

  @property
  def passed(self) -> bool:
    return len(self.defects) == 0

  @property
  def total_penalty(self) -> int:
    return sum(int(d.get("severity", 15)) for d in self.defects)

  @property
  def fitness_score(self) -> int:
    if not self.defects:
      return 100
    # Smooth 1..99 score so 46-gate audits never flatline at 0/100
    return max(1, min(99, int(round(100.0 / (1.0 + (self.total_penalty / 110.0))))))

  @property
  def rank_key(self) -> tuple[int, int, int]:
    return (self.fitness_score, -self.total_penalty, -len(self.defects))


def _extract_segment_ranks_from_draft(parsed: dict) -> List[int]:
  segs = parsed.get("segments") or parsed.get("top_stories") or []
  ranks: List[int] = []
  if isinstance(segs, list):
    for s in segs:
      if isinstance(s, dict) and s.get("story_rank") is not None:
        try:
          ranks.append(int(s["story_rank"]))
        except (TypeError, ValueError):
          pass
  return ranks


def _normalize_validator_result(
    v_res: Any,
    parsed: dict,
    captured_stdout: str,
    schema_cls: Any = None,
) -> AuditReport:
  """Converts either a full AuditReport OR a legacy boolean validator return into a scored, structured AuditReport."""
  if isinstance(v_res, AuditReport):
    return v_res
  if isinstance(v_res, dict) and "defects" in v_res:
    rep = AuditReport()
    for d in (v_res.get("defects") or []):
      if isinstance(d, dict):
        rep.add_defect(
            gate=d.get("gate", "QUALITY_GATE"),
            exact_path=d.get("exact_path", "output"),
            offending_value=d.get("offending_value", ""),
            why_it_failed=d.get("why_it_failed", ""),
            how_to_fix=d.get("how_to_fix", ""),
            severity=int(d.get("severity", 15)),
            category=d.get("category", "STRUCTURAL"),
            story_rank=d.get("story_rank"),
        )
    rep.passing_sections = list(v_res.get("passing_sections") or [])
    return rep

  rep = AuditReport()
  if bool(v_res):
    return rep

  raw_lines = [ln.strip() for ln in str(captured_stdout or "").splitlines() if ln.strip()]
  joined_low = " ".join(raw_lines).lower()
  draft_ranks = _extract_segment_ranks_from_draft(parsed)

  def _find_title_path(bad_title: str) -> tuple[str, Optional[int]]:
    bt_u = bad_title.strip().upper()
    segs = parsed.get("segments") or parsed.get("top_stories") or []
    for s_i, s in enumerate(segs):
      if not isinstance(s, dict):
        continue
      rk = int(s.get("story_rank", 0) or 0) or None
      for b_i, b in enumerate(s.get("beats") or []):
        if isinstance(b, dict) and str(b.get("screen_headline") or "").strip().upper() == bt_u:
          return f"segments[{s_i}].beats[{b_i}].screen_headline", rk
    outro_b = parsed.get("outro_beat")
    if isinstance(outro_b, dict) and str(outro_b.get("screen_headline") or "").strip().upper() == bt_u:
      return "outro_beat.screen_headline", None
    return "segments[].beats[].screen_headline", None

  for ln in raw_lines:
    ll = ln.lower()
    if "deep study guard" in ll or "deep_segment_analyses" in ll or "deep_utility_analyses" in ll:
      rep.add_defect(
          gate="DEEP_STUDY",
          exact_path="deep_segment_analyses",
          offending_value=ln,
          why_it_failed="Mandatory `deep_segment_analyses` list was empty or had fewer objects than the segments in this batch.",
          how_to_fix=(
              f"Populate `deep_segment_analyses` with one COMPLETE object for EVERY story_rank ({draft_ranks or 'in this batch'}) "
              "filling all 7 analysis fields from Turn 1's source dossiers. NEVER return `[]`."
          ),
          severity=35,
          category="STRUCTURAL",
      )
    elif "rashifal" in ll or "12-rashi" in ll or "astrology_beat_missing" in ll:
      m_ms = re.search(r"(\[[^\]]+\])", ln)
      off_v = m_ms.group(1) if m_ms else ln
      last_rk = draft_ranks[-1] if draft_ranks else None
      rep.add_defect(
          gate="RASHIFAL_12",
          exact_path="segments[-1].beats (ASTROLOGY)",
          offending_value=off_v,
          why_it_failed=f"Missing/incomplete 12-Rashi Astrology beat(s): {off_v}.",
          how_to_fix=(
              "Inside the final segment's `beats`, ensure dedicated 12-Rashi beat(s) have `beat_region: 'ASTROLOGY'`, "
              "`beat_category: '12 RASHI SNEAK PEEK'`, `visual_stats: []`, and 3-4 calm spoken lines for EVERY single sign "
              "(Mesh, Brisha, Mithun, Karkat, Singha, Kanya, Tula, Vrishchik, Dhanu, Makar, Kumbha, Meen) — never bare lists."
          ),
          severity=28,
          category="STRUCTURAL",
          story_rank=last_rk,
      )
    elif "weather check" in ll or "missing kolkata zones" in ll:
      m_z = re.search(r"(\[[^\]]+\])", ln)
      off_v = m_z.group(1) if m_z else ln
      rep.add_defect(
          gate="WEATHER_ZONES",
          exact_path="segments[].beats[0] (WEATHER)",
          offending_value=off_v,
          why_it_failed=f"Weather beat omitted mandatory Kolkata zone(s): {off_v}.",
          how_to_fix=(
              "Speak ALL 4 Kolkata zones explicitly by name (Alipore, Dum Dum, Salt Lake, Behala) with their exact live °C "
              "min/max numbers from Turn 1's `LIVE GROUNDING DATA` inside the weather slide's `dialogue_turns` and `narration`."
          ),
          severity=25,
          category="STRUCTURAL",
      )
    elif "title hook guard" in ll or "blocked dry title" in ll:
      m_t = re.search(r"\[([^\]]+)\]", ln)
      raw_t = m_t.group(1) if m_t else ln
      titles = re.findall(r"['\"]([^'\"]+)['\"]", raw_t) or [raw_t]
      for bt in titles:
        t_path, t_rk = _find_title_path(bt)
        rep.add_defect(
            gate="TITLE_HOOK",
            exact_path=t_path,
            offending_value=bt,
            why_it_failed=(
                f"Headline `{bt}` was rejected as dry, cliché, or copying words from `bone_categories` without sharp hook punctuation (`?`, `!`, or `:`)."
            ),
            how_to_fix=(
                f"Rewrite ONLY `{t_path}` into a fresh, blunt 2-5 word curiosity question (`?`) or punchy hook (`!`) "
                "using ZERO words copied from the `bone_categories` label and ZERO previously rejected headlines."
            ),
            severity=12,
            category="CREATIVE",
            story_rank=t_rk,
        )
    elif "anti-repeat" in ll or "repeated evergreen" in ll:
      m_ar = re.search(r"(\[.*\])", ln)
      off_v = m_ar.group(1) if m_ar else ln
      rep.add_defect(
          gate="ANTI_REPEAT",
          exact_path="segments[].beats[]",
          offending_value=off_v,
          why_it_failed=f"Output reused banned/recently aired evergreen item(s): {off_v}.",
          how_to_fix=(
              f"Remove every blocked phrase/item in {off_v} from `primary_subject`, `screen_headline`, `screen_bullets`, "
              "`card_takeaways`, `visual_stats`, `dialogue_turns`, and `narration`, replacing with a completely fresh unbanned alternative."
          ),
          severity=16,
          category="CREATIVE",
      )
    elif "too short" in ll or "runtime check" in ll:
      m_w = re.search(r"(\d+)\s*w\s*<\s*(\d+)\s*w", ll)
      if m_w:
        act_w, min_w = int(m_w.group(1)), int(m_w.group(2))
        gap_w = max(1, min_w - act_w)
        sev_w = min(22, max(4, gap_w // 5 + 3))
        why_w = f"Total spoken word count is {act_w}w, which is {gap_w}w below the mandatory {min_w}w floor."
        fix_w = (
            f"Keep all passing facts/hooks intact and expand dialogue naturally by at least +{gap_w + 25} spoken words "
            "across the shortest slides using concrete details from Turn 1's source dossier (no empty filler, sync `narration` with `dialogue_turns`)."
        )
      else:
        sev_w = 14
        why_w = f"Batch spoken word count fell below the mandatory floor ({ln})."
        fix_w = "Expand the shortest slides with 1-2 extra concrete dialogue turns grounded in Turn 1's source dossier and sync `narration`."
      rep.add_defect(
          gate="WORD_FLOOR",
          exact_path="segments[].beats[].dialogue_turns",
          offending_value=ln,
          why_it_failed=why_w,
          how_to_fix=fix_w,
          severity=sev_w,
          category="CREATIVE",
      )
    elif "empty agreement" in ll or "filler opener" in ll:
      rep.add_defect(
          gate="FILLER_OPENER",
          exact_path="segments[].beats[].dialogue_turns[].line",
          offending_value=ln,
          why_it_failed=f"Turn started with a banned empty-agreement filler ({ln}).",
          how_to_fix="Edit ONLY the offending turn opener(s) so zero turns start with 'Exactly', 'True', 'So true', 'Absolutely', 'Indeed', 'Agreed', or 'Totally'.",
          severity=10,
          category="CREATIVE",
      )
    elif "dialogue depth" in ll or "turn" in ll and "slide" in ll:
      rep.add_defect(
          gate="DIALOGUE_DEPTH",
          exact_path="segments[].beats[].dialogue_turns",
          offending_value=ln,
          why_it_failed=f"Insufficient slide or turn density ({ln}).",
          how_to_fix="Ensure every segment matches its planned slide count from Turn 1 and has 4-6 alternating turns per slide.",
          severity=18,
          category="STRUCTURAL",
      )
    elif "forensic guard" in ll:
      m_fg = re.search(
          r"primary=(\d+)w\s*\(target\s*(\d+)-(\d+)w\),\s*anchors=(\d+),\s*fallbacks=(\d+)/(\d+),\s*sit=(\d+)c,\s*emo=(\d+)c",
          ln,
          re.I,
      )
      if m_fg:
        p_w, p_lo, p_hi = int(m_fg.group(1)), int(m_fg.group(2)), int(m_fg.group(3))
        anc_n = int(m_fg.group(4))
        fb_ok, fb_need = int(m_fg.group(5)), int(m_fg.group(6))
        sit_c, emo_c = int(m_fg.group(7)), int(m_fg.group(8))
        prim_key = next(
            (k for k, v in parsed.items() if isinstance(v, str) and "fallback" not in k.lower() and any(tok in k.lower() for tok in ("primary", "flux", "prompt"))),
            "primary_prompt",
        )
        fb_key = next(
            (k for k, v in parsed.items() if isinstance(v, list) and "fallback" in k.lower()),
            "fallback_prompts",
        )
        added_fg = False

        if p_w < p_lo or p_w > p_hi:
          added_fg = True
          dir_p = f"expand by +{p_lo - p_w + 10} words" if p_w < p_lo else f"trim by -{p_w - p_hi + 8} words"
          rep.add_defect(
              gate="FORENSIC_PRIMARY_LEN",
              exact_path=prim_key,
              offending_value=f"{p_w}w (target {p_lo}-{p_hi}w)",
              why_it_failed=f"`{prim_key}` is {p_w} words, outside the required {p_lo}-{p_hi} word range.",
              how_to_fix=f"Edit `{prim_key}` in place to {dir_p} so it lands strictly inside {p_lo}-{p_hi} words while preserving all 4 zones and visual anchors.",
              severity=18,
              category="CREATIVE",
          )
        else:
          rep.passing_sections.append(f"{prim_key} ({p_w}w)")

        if anc_n < 3:
          added_fg = True
          rep.add_defect(
              gate="FORENSIC_ANCHORS",
              exact_path="story_visual_anchors",
              offending_value=f"{anc_n} anchor(s) (need 3-5)",
              why_it_failed=f"`story_visual_anchors` has only {anc_n} item(s) (need 3-5 concrete physical nouns + live action).",
              how_to_fix="Add concrete camera-visible nouns/props to `story_visual_anchors` (3-5 items total).",
              severity=16,
              category="STRUCTURAL",
          )
        else:
          rep.passing_sections.append(f"story_visual_anchors ({anc_n})")

        if fb_ok < fb_need:
          added_fg = True
          fb_list = parsed.get(fb_key) if isinstance(parsed.get(fb_key), list) else []
          fb_lens = [f"[{fi}]: {len(str(fp).split())}w" for fi, fp in enumerate(fb_list)]
          fb_summary = f"valid={fb_ok}/{fb_need}, list_len={len(fb_list)} ({', '.join(fb_lens) if fb_lens else 'EMPTY'})"
          fb_cat = "STRUCTURAL" if len(fb_list) < fb_need else "CREATIVE"
          rep.add_defect(
              gate="FORENSIC_FALLBACKS",
              exact_path=fb_key,
              offending_value=fb_summary,
              why_it_failed=(
                  f"Only {fb_ok}/{fb_need} prompt(s) inside `{fb_key}` met Step 4's fallback length & quality check ({fb_summary}). "
                  "Every fallback prompt must be a full, standalone 145-175 word label-free 4-zone paragraph (not a short summary and not duplicating another prompt)."
              ),
              how_to_fix=(
                  f"Keep `{prim_key}` and any passing 145-175w fallback prompt(s) VERBATIM. "
                  f"Add/expand the missing or out-of-range item(s) in `{fb_key}` so there are EXACTLY {fb_need} distinct, complete 4-zone fallback prompts, "
                  "EACH strictly between 145 and 175 words long with zero markdown/zone labels and zero banned words."
              ),
              severity=15 * max(1, fb_need - fb_ok),
              category=fb_cat,
          )
        else:
          rep.passing_sections.append(f"{fb_key} ({fb_ok}/{fb_need})")

        if sit_c < 80:
          added_fg = True
          rep.add_defect(
              gate="FORENSIC_SITUATION",
              exact_path="situation_and_cast_plan",
              offending_value=f"{sit_c} chars",
              why_it_failed=f"`situation_and_cast_plan` is too brief ({sit_c} chars; need 25-45 words).",
              how_to_fix="Expand `situation_and_cast_plan` to 25-45 concrete words describing setting, exact person count, and cast role.",
              severity=14,
              category="CREATIVE",
          )
        else:
          rep.passing_sections.append("situation_and_cast_plan")

        if emo_c < 40:
          added_fg = True
          rep.add_defect(
              gate="FORENSIC_EMOTION",
              exact_path="dominant_emotion_and_expression",
              offending_value=f"{emo_c} chars",
              why_it_failed=f"`dominant_emotion_and_expression` is too brief ({emo_c} chars).",
              how_to_fix="Expand `dominant_emotion_and_expression` with exact news emotion plus visible facial/posture cues.",
              severity=12,
              category="CREATIVE",
          )
        else:
          rep.passing_sections.append("dominant_emotion_and_expression")

        if not added_fg:
          rep.add_defect(
              gate="FORENSIC_SCENE",
              exact_path="output",
              offending_value=re.sub(r"#\s*\d+", "#N", ln),
              why_it_failed=f"Step 4 Forensic Guard rejected this scene ({ln}).",
              how_to_fix="Verify every prompt in `primary_prompt` and all 3 `fallback_prompts` obeys word count, named-person likeness, zero text/labels, and story anchor rules.",
              severity=15,
              category="CREATIVE",
          )
      else:
        rep.add_defect(
            gate="FORENSIC_SCENE",
            exact_path="output",
            offending_value=re.sub(r"#\s*\d+", "#N", ln),
            why_it_failed=ln,
            how_to_fix="Fix the exact Step 4 Forensic Guard issue above while preserving all passing fields verbatim.",
            severity=15,
            category="CREATIVE",
        )
    elif "flat-acting guard" in ll:
      rep.add_defect(
          gate="FLAT_ACTING",
          exact_path="beats[].turns[]",
          offending_value=re.sub(r"#\s*\d+", "#N", ln),
          why_it_failed=f"Voice direction lacked rate/pitch contrast ({ln}).",
          how_to_fix="Keep all accurate text/respellings intact, and widen `rate_pct` and `pitch_hz` swings strictly inside each speaker's safe boundary.",
          severity=14,
          category="CREATIVE",
      )
    else:
      rep.add_defect(
          gate="QUALITY_GATE",
          exact_path="output",
          offending_value=ln,
          why_it_failed=ln,
          how_to_fix="Fix this exact gate violation cleanly while keeping all passing fields verbatim.",
          severity=15,
          category="STRUCTURAL",
      )

  # Passive structural check: catch empty deep_segment_analyses even if another gate short-circuited first
  if (
      schema_cls is not None
      and "deep_segment_analyses" in getattr(schema_cls, "model_fields", {})
      and "deep_segment_analyses" not in joined_low
  ):
    dsa = parsed.get("deep_segment_analyses")
    need_n = max(1, len(draft_ranks))
    if not isinstance(dsa, list) or len(dsa) < need_n:
      rep.add_defect(
          gate="DEEP_STUDY",
          exact_path="deep_segment_analyses",
          offending_value=f"{len(dsa) if isinstance(dsa, list) else 0}/{need_n}",
          why_it_failed=f"`deep_segment_analyses` has {len(dsa) if isinstance(dsa, list) else 0}/{need_n} entries.",
          how_to_fix=f"Populate `deep_segment_analyses` with {need_n} complete objects matching story_ranks {draft_ranks}.",
          severity=35,
          category="STRUCTURAL",
      )

  if not rep.defects:
    rep.add_defect(
        gate="QUALITY_GATE",
        exact_path="output",
        offending_value="Validator returned False",
        why_it_failed="Draft failed quality validation.",
        how_to_fix="Verify every Hard Validation Gate in Turn 1 (schema completeness, word counts, headlines, anti-repeat, and required beats).",
        severity=15,
        category="STRUCTURAL",
    )

  # Build passing_sections map for segments with 0 flagged defects
  for rk in draft_ranks:
    if rk not in rep.segment_defect_ranks:
      rep.passing_sections.append(f"Segment story_rank={rk}")
  return rep


def _compute_defect_aware_temp(
    base_temp: float,
    audit: Optional[AuditReport],
    creative_streak: int = 0,
    stagnation_streak: int = 0,
) -> float:
  """Pillar E: Lowers temp for structural precision, keeps creative warmth for lexical fixes, and gently unsticks stagnation."""
  bt = float(base_temp)
  if audit is None or not audit.defects:
    return bt
  cats = {str(d.get("category") or "STRUCTURAL").upper() for d in audit.defects}
  has_struct = "STRUCTURAL" in cats
  has_creative = "CREATIVE" in cats
  stag_bump = 0.08 * min(3, max(0, stagnation_streak - 1))
  if has_struct and not has_creative:
    return round(min(0.52, max(0.18, min(0.28, bt - 0.18)) + stag_bump), 2)
  if has_struct and has_creative:
    return round(min(0.58, max(0.28, min(0.40, bt - 0.08)) + stag_bump), 2)
  return round(min(0.70, max(0.50, bt + 0.05 * min(3, creative_streak) + stag_bump * 0.5)), 2)


def _extract_path_snippet(draft: Optional[dict], exact_path: str, max_chars: int = 440) -> str:
  """Extracts the exact current value from `draft` at `exact_path` so Turn 3 shows Gemini what is currently broken."""
  if not isinstance(draft, dict) or not exact_path:
    return ""
  first_path = re.split(r"\s*(?:/|,)\s*", str(exact_path).strip())[0].strip()
  norm_p = re.sub(r"\s*\(story_rank=(\d+)\)", r"[@rank=\1]", first_path)
  norm_p = re.sub(r"\s*\([^)]*\)\s*$", "", norm_p).strip()
  if not norm_p or "[]" in norm_p or ":]" in norm_p:
    return ""

  cur: Any = draft
  for seg in norm_p.split("."):
    seg = seg.strip()
    if not seg:
      continue
    m_rk = re.fullmatch(r"([A-Za-z_]\w*)\[@rank=(\d+)\]", seg)
    m_ix = re.fullmatch(r"([A-Za-z_]\w*)\[(-?\d+)\]", seg)
    if m_rk:
      key_s, want_rk = m_rk.group(1), int(m_rk.group(2))
      if not isinstance(cur, dict) or not isinstance(cur.get(key_s), list):
        return ""
      found = next((x for x in cur[key_s] if isinstance(x, dict) and int(x.get("story_rank", -1) or -1) == want_rk), None)
      if found is None:
        return ""
      cur = found
    elif m_ix:
      key_s, idx_i = m_ix.group(1), int(m_ix.group(2))
      if not isinstance(cur, dict) or not isinstance(cur.get(key_s), list):
        return ""
      lst = cur[key_s]
      if idx_i >= len(lst) or idx_i < -len(lst):
        return ""
      cur = lst[idx_i]
    else:
      if not isinstance(cur, dict) or seg not in cur:
        return ""
      cur = cur[seg]

  if isinstance(cur, str):
    txt = re.sub(r"\s+", " ", cur).strip()
    return (txt[:max_chars] + "...") if len(txt) > max_chars else txt
  if isinstance(cur, dict) and ("dialogue_turns" in cur or "screen_headline" in cur):
    turns_s = " | ".join(
        f"{t.get('speaker', '?')}: {str(t.get('line') or '').strip()}"
        for t in (cur.get("dialogue_turns") or [])
        if isinstance(t, dict)
    )
    summary = f"headline={cur.get('screen_headline', '')!r} | region={cur.get('beat_region', '')!r} | turns=[{turns_s}]"
    return (summary[:max_chars] + "...") if len(summary) > max_chars else summary
  raw_s = json.dumps(cur, ensure_ascii=False)
  return (raw_s[:max_chars] + "...") if len(raw_s) > max_chars else raw_s


def _build_chief_editor_redline_sheet(
    audit: AuditReport,
    rejected_ledger: dict[tuple[str, str], List[str]],
    attempt_num: int,
    regression_warning: str = "",
    best_draft: Optional[dict] = None,
    last_attempt_feedback: str = "",
) -> str:
  """Pillar B & D: Turn-3 Monotonic In-Place Correct & Add-On Redline Sheet locked onto Turn 2's best_draft."""
  lines: List[str] = [
      f"### CHIEF EDITOR MONOTONIC REVISION & ENHANCEMENT (ITERATION #{attempt_num} — CURRENT BEST SCORE: {audit.fitness_score}/100 | DEFECTS TO FIX: {len(audit.defects)})",
      "The assistant message immediately above is our **LOCKED BEST DRAFT** (highest-scoring version so far). The first message has the full original brief, voice rules, and source dossiers.",
      "**MANDATORY ENHANCE-ONLY RULES (NEVER DEGRADE QUALITY OR REWRITE FROM SCRATCH!):**",
      "1. **PRESERVE EVERY PASSING PART VERBATIM:** Copy every passing segment, beat, headline, stat, takeaway, analysis entry, prompt, and dialogue turn from the best draft above **word-for-word** — do NOT shorten, weaken, or regenerate passing sections!",
      "2. **FIX ONLY THE FLAGGED PATHS IN PLACE:** Inspect each defect's current snippet below, fix ONLY what failed, and keep all good surrounding details intact.",
      "3. **ADD ONTO THE BEST DRAFT FOR MISSING CONTENT:** Where content, numbers, zones, stocks, metals, turns, words, or anchors are missing, **KEEP** all existing good content in that field/beat and **ADD/ENHANCE** the missing details directly onto it from Turn 1's source dossiers.",
      "4. Resolve **ALL** listed defects below so the new output scores strictly higher than the current best draft.",
      "",
      "#### EXACT DEFECTS TO FIX & ENHANCE ON TOP OF THE BEST DRAFT:",
  ]
  for di, d in enumerate(audit.defects, start=1):
    cur_snip = _extract_path_snippet(best_draft, d["exact_path"])
    snip_line = f"   - **Exact current content in best draft at `{d['exact_path']}`:** `{cur_snip}`\n" if cur_snip else ""
    lines.append(
        f"{di}. **[{d['gate']}] at `{d['exact_path']}`**\n"
        f"{snip_line}"
        f"   - **Flagged defect:** `{d['offending_value']}`\n"
        f"   - **Why it failed:** {d['why_it_failed']}\n"
        f"   - **Exact fix & add-on to enhance this field:** {d['how_to_fix']}"
    )

  if audit.passing_sections:
    lines.append("")
    lines.append(
        f"#### LOCKED PASSING SECTIONS (COPY VERBATIM FROM BEST DRAFT — DO NOT DEGRADE OR REWRITE): {', '.join(audit.passing_sections)}"
    )

  if rejected_ledger:
    lines.append("")
    lines.append("#### CUMULATIVE REJECTED-ATTEMPT LEDGER (STRICTLY DO NOT REUSE OR REPHRASE THESE):")
    for (g_k, p_k), vals in list(rejected_ledger.items())[:10]:
      if vals:
        shown = ", ".join(f"`{v}`" for v in vals[-10:])
        lines.append(f"- **[{g_k}] `{p_k}`:** {shown}")

  if last_attempt_feedback:
    lines.append("")
    lines.append(f"#### WHY THE PREVIOUS ATTEMPT WAS REJECTED (DO NOT REPEAT THIS MISS): {last_attempt_feedback}")

  if regression_warning:
    lines.append("")
    lines.append(f"#### CRITICAL EDITOR ALERT: {regression_warning}")

  lines.append("")
  lines.append(
      "Output the complete enhanced JSON built **directly on top of the best draft above** — every passing section preserved verbatim, and every listed defect explicitly fixed and enhanced."
  )
  return "\n".join(lines)


def _try_protected_segment_merge(
    best_draft: dict,
    best_audit: AuditReport,
    cur_draft: dict,
    cur_audit: AuditReport,
) -> Optional[dict]:
  """
  Pillar C: If `cur_draft` fixed a broken segment while causing collateral damage to a segment that already passed
  in `best_draft`, combines the 0-defect segment(s) from `best_draft` with the newly fixed segment(s) from `cur_draft`
  so the caller can re-run the FULL end-to-end validator on the combined batch.
  """
  seg_key = next(
      (k for k in ("segments", "utility_segments", "top_stories") if k in best_draft and k in cur_draft),
      "",
  )
  if not seg_key:
    return None
  b_segs = best_draft.get(seg_key)
  c_segs = cur_draft.get(seg_key)
  if not isinstance(b_segs, list) or not isinstance(c_segs, list) or len(b_segs) != len(c_segs) or len(b_segs) < 2:
    return None

  b_by_rk = {int(s["story_rank"]): s for s in b_segs if isinstance(s, dict) and s.get("story_rank") is not None}
  c_by_rk = {int(s["story_rank"]): s for s in c_segs if isinstance(s, dict) and s.get("story_rank") is not None}
  if set(b_by_rk.keys()) != set(c_by_rk.keys()):
    return None

  _outro_gates = {"OUTRO_MISSING", "OUTRO_QUALITY", "OUTRO_GROUNDING"}
  best_outro_ok = ("outro_beat" in best_draft) and not any(d["gate"] in _outro_gates for d in best_audit.defects)
  cur_outro_bad = any(d["gate"] in _outro_gates for d in cur_audit.defects)
  outro_regressed = bool(best_outro_ok and cur_outro_bad)

  # Merge whenever cur_draft fixed >=1 defective rank (or deep study) AND caused collateral damage to a passing rank or outro_beat
  fixed_rks = {rk for rk in best_audit.segment_defect_ranks if rk not in cur_audit.segment_defect_ranks}
  regressed_rks = {rk for rk in cur_audit.segment_defect_ranks if rk not in best_audit.segment_defect_ranks}
  best_had_deep = any(d["gate"] == "DEEP_STUDY" for d in best_audit.defects)
  cur_fixed_deep = best_had_deep and not any(d["gate"] == "DEEP_STUDY" for d in cur_audit.defects)
  if not (fixed_rks or cur_fixed_deep) or not (regressed_rks or outro_regressed):
    return None

  merged = copy.deepcopy(cur_draft)
  new_segs = []
  for s in merged[seg_key]:
    rk = int(s["story_rank"])
    new_segs.append(copy.deepcopy(b_by_rk[rk]) if rk in regressed_rks else s)
  merged[seg_key] = new_segs
  if outro_regressed and best_draft.get("outro_beat"):
    merged["outro_beat"] = copy.deepcopy(best_draft["outro_beat"])

  # Preserve deep_segment_analyses / deep_utility_analyses entries from best_draft if cur_draft dropped them
  for dsa_key in ("deep_segment_analyses", "deep_utility_analyses"):
    if dsa_key in best_draft and isinstance(best_draft.get(dsa_key), list):
      b_dsa = {int(x["story_rank"]): x for x in best_draft[dsa_key] if isinstance(x, dict) and x.get("story_rank") is not None}
      c_dsa = {int(x["story_rank"]): x for x in (merged.get(dsa_key) or []) if isinstance(x, dict) and x.get("story_rank") is not None}
      if b_dsa and len(c_dsa) < len(b_dsa):
        for rk_d, obj_d in b_dsa.items():
          if rk_d not in c_dsa or rk_d in regressed_rks:
            c_dsa[rk_d] = copy.deepcopy(obj_d)
        merged[dsa_key] = [c_dsa[k] for k in sorted(c_dsa.keys())]
  return merged


def call_gemini_structured(
    keys: List[str],
    prompt: str,
    schema_cls: Any,
    validator_fn: Any,
    stage_label: str,
    temperature: float = 0.4,
    max_504_rounds: Optional[int] = None,
) -> dict:
  prompt = sanitize_outbound_prompt(prompt)
  base_prompt_hash = hashlib.md5(prompt.encode("utf-8")).hexdigest()[:10]
  active_keys = [k for k in keys if k not in _DEAD_GEMINI_KEYS] or list(keys)
  round_num = 0
  timeout_only_rounds = 0

  # Pillars A–E state: monotonic best-draft ratchet (never reset/degrade), rejected ledger & exact last-miss feedback
  best_draft: Optional[dict] = None
  best_audit: Optional[AuditReport] = None
  rejected_ledger: dict[tuple[str, str], List[str]] = {}
  regression_warning = ""
  last_attempt_feedback = ""
  val_retry_count = 0
  creative_only_streak = 0
  stagnation_streak = 0
  last_defect_sig: tuple = ()

  _LEXICAL_LEDGER_GATES = {
      "TITLE_HOOK", "ANTI_REPEAT", "FILLER_OPENER", "HOOK_OPENER", "META_CLICHE",
      "AI_SLOP", "CARD_PARROT", "NAMED_TITLE", "OUTRO_GROUNDING", "EARLY_SIGNOFF",
      "INTRO_TURN0", "INTRO_DUPLICATE", "REMEDY_ISOLATION", "CLICHE_OPENER",
  }

  def _run_full_audit(candidate_dict: dict) -> AuditReport:
    if validator_fn is None:
      return AuditReport()
    with _STDOUT_CAPTURE_LOCK:
      tee = _TeeStdout(sys.stdout)
      old_out = sys.stdout
      sys.stdout = tee
      try:
        v_res = validator_fn(candidate_dict)
      finally:
        sys.stdout = old_out
      captured_out = tee.getvalue()
    return _normalize_validator_result(v_res, candidate_dict, captured_out, schema_cls=schema_cls)

  def _record_rejected_ledger(audit: AuditReport):
    for d in audit.defects:
      ov = str(d.get("offending_value") or "").strip()
      if not ov or d["gate"] not in _LEXICAL_LEDGER_GATES:
        continue
      lkey = (d["gate"], d["exact_path"])
      bucket = rejected_ledger.setdefault(lkey, [])
      if ov not in bucket:
        bucket.append(ov)
        if len(bucket) > 12:
          del bucket[:-12]

  while True:
    if not active_keys:
      raise RuntimeError("All Gemini API keys are permanently suspended or invalid.")

    round_num += 1
    if round_num > 1:
      print(f"\n[{stage_label}] Starting Retry Round #{round_num} immediately...", flush=True)
    round_had_success_or_val_fail = False
    round_had_deadline = False

    dead_keys: List[str] = []
    for idx, api_key in enumerate(active_keys, start=1):
      if api_key in _DEAD_GEMINI_KEYS:
        dead_keys.append(api_key)
        continue
      masked = f"{api_key[:10]}...{api_key[-4:]}" if len(api_key) > 14 else "***"
      client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=75_000))
      key_permanently_dead = False

      for model_name in MODEL_CANDIDATES:
        active_temp = _compute_defect_aware_temp(
            temperature, best_audit, creative_streak=creative_only_streak, stagnation_streak=stagnation_streak
        )
        mode_tag = f"REVISE score={best_audit.fitness_score}/100" if (best_draft is not None and best_audit is not None) else "DRAFT"
        print(
            f"[{stage_label}] Round {round_num} | Key {idx}/{len(active_keys)} ({masked}) | Model: {model_name} | {mode_tag} | temp={active_temp}...",
            flush=True,
        )
        t_req = time.perf_counter()

        # Pillar B: ALWAYS keep Turn 1 = full original prompt, Turn 2 = best_draft JSON, Turn 3 = In-Place Correct & Add-On Redline
        if best_draft is not None and best_audit is not None:
          draft_json_str = json.dumps(best_draft, ensure_ascii=False)
          active_warn = regression_warning
          if stagnation_streak >= 2:
            stuck_paths = ", ".join(f"{d['gate']}@{d['exact_path']}" for d in best_audit.defects[:4])
            active_warn = (
                f"STUBBORN DEFECT ESCALATION ({stagnation_streak + 1}x at {best_audit.fitness_score}/100): "
                f"Keep EVERY passing section of Turn 2 verbatim, and DO NOT echo the broken field(s) unchanged — "
                f"you MUST directly modify/add onto [{stuck_paths}] right now!"
            )
          redline_sheet = sanitize_outbound_prompt(
              _build_chief_editor_redline_sheet(
                  best_audit,
                  rejected_ledger=rejected_ledger,
                  attempt_num=val_retry_count + 1,
                  regression_warning=active_warn,
                  best_draft=best_draft,
                  last_attempt_feedback=last_attempt_feedback,
              )
          )
          contents_payload: Any = [
              types.Content(role="user", parts=[types.Part(text=prompt)]),
              types.Content(role="model", parts=[types.Part(text=draft_json_str)]),
              types.Content(role="user", parts=[types.Part(text=redline_sheet)]),
          ]
          _log_realtime_prompt(
              f"{stage_label} [Redline #{val_retry_count + 1}]",
              f"[3-TURN IN-PLACE ADD-ON of prompt:{base_prompt_hash} | prev_score={best_audit.fitness_score}/100]\n{redline_sheet}",
              model_name=model_name,
              temperature=active_temp,
              round_num=round_num,
          )
        else:
          contents_payload = prompt
          _log_realtime_prompt(stage_label, prompt, model_name=model_name, temperature=active_temp, round_num=round_num)

        try:
          response = client.models.generate_content(
              model=model_name,
              contents=contents_payload,
              config=types.GenerateContentConfig(
                  response_mime_type="application/json",
                  response_schema=schema_cls,
                  temperature=active_temp,
                  max_output_tokens=32768,
                  safety_settings=SAFETY_SETTINGS,
              ),
          )
          raw_text = response.text if response else ""
          if not raw_text and response and response.candidates:
            for part in response.candidates[0].content.parts:
              if getattr(part, "text", None):
                raw_text = part.text
                break
          fin_reason = (
              str(getattr(response.candidates[0], "finish_reason", ""))
              if (response and response.candidates)
              else ""
          )
          if "MAX_TOKENS" in fin_reason.upper():
            regression_warning = (
                f"Previous attempt hit MAX_TOKENS ({len(raw_text)} chars) from overly verbose or repetitive JSON. "
                "Keep every analysis field crisp (1-2 tight sentences) and NEVER repeat keys or lines."
            )
            raise RuntimeError(f"Output truncated at MAX_TOKENS ({len(raw_text)} chars)")
          parsed = clean_and_parse_json(raw_text)
          if isinstance(parsed, dict):
            round_had_success_or_val_fail = True
            cur_audit = _run_full_audit(parsed)
            if cur_audit.passed:
              print(
                  f"[{stage_label}] OK via Key {idx} ({model_name}) in {time.perf_counter() - t_req:.1f}s "
                  f"(after {val_retry_count} revision(s)).",
                  flush=True,
              )
              return parsed

            val_retry_count += 1
            _record_rejected_ledger(cur_audit)

            # Pillar C: Protected-Segment Merge check if collateral damage occurred on an already-passing segment
            if best_draft is not None and best_audit is not None:
              merged_cand = _try_protected_segment_merge(best_draft, best_audit, parsed, cur_audit)
              if merged_cand is not None:
                merged_audit = _run_full_audit(merged_cand)
                if merged_audit.passed:
                  print(
                      f"[{stage_label}] OK via Protected-Segment Merge (Key {idx} {model_name}) in "
                      f"{time.perf_counter() - t_req:.1f}s (0 defects across full batch).",
                      flush=True,
                  )
                  return merged_cand
                if merged_audit.rank_key > max(best_audit.rank_key, cur_audit.rank_key):
                  parsed, cur_audit = merged_cand, merged_audit

            def _norm_sig_val(val: str) -> str:
              return re.sub(r"(?:#\s*\d+|(?:retry|attempt)\s*#?\s*\d+)", "#N", str(val or ""), flags=re.I)[:80]

            cur_sig = tuple((d["gate"], d["exact_path"], _norm_sig_val(d["offending_value"])) for d in cur_audit.defects)
            if cur_sig == last_defect_sig:
              stagnation_streak += 1
            else:
              stagnation_streak = 0
              last_defect_sig = cur_sig

            # Pillar C Ratchet: strictly monotonic by (fitness_score, -total_penalty, -defect_count) — NEVER regresses at 0/100!
            if best_draft is None or best_audit is None or cur_audit.rank_key > best_audit.rank_key:
              prev_s = best_audit.fitness_score if best_audit is not None else 0
              prev_n = len(best_audit.defects) if best_audit is not None else 0
              best_draft = parsed
              best_audit = cur_audit
              stagnation_streak = 0
              regression_warning = ""
              last_attempt_feedback = ""
              _u_gates = len({d["gate"] for d in cur_audit.defects})
              print(
                  f"[{stage_label}] Ratchet updated best_draft ({prev_s} -> {cur_audit.fitness_score}/100 | "
                  f"{_u_gates} active gate(s) failed, {prev_n} -> {len(cur_audit.defects)} slot defect(s)).",
                  flush=True,
              )
            elif cur_audit.rank_key == best_audit.rank_key:
              if stagnation_streak == 0:
                best_draft = parsed
                best_audit = cur_audit
                regression_warning = ""
                last_attempt_feedback = ""
                _u_gates = len({d["gate"] for d in cur_audit.defects})
                print(
                    f"[{stage_label}] Ratchet refreshed best_draft ({cur_audit.fitness_score}/100 | "
                    f"{_u_gates} active gate(s) failed).",
                    flush=True,
                )
              else:
                stubborn = ", ".join(f"{d['gate']} ({d['offending_value'][:70]})" for d in best_audit.defects)
                prev_snips = "; ".join(
                    f"{d['exact_path']} still had {_extract_path_snippet(parsed, d['exact_path'], max_chars=160) or d['offending_value'][:100]}"
                    for d in cur_audit.defects[:3]
                )
                last_attempt_feedback = (
                    f"Your previous revision scored {cur_audit.fitness_score}/100 because it left the flagged path(s) unfixed: {prev_snips}. "
                    f"Directly edit/add onto those exact path(s) inside the best draft above while keeping every passing section verbatim."
                )
                _STRICT_NO_BYPASS_GATES = {
                    "DEEP_STUDY", "RASHIFAL_12", "WEATHER_ZONES", "ANTI_REPEAT", "WORD_FLOOR",
                    "FORENSIC_FALLBACK_COUNT", "UNNAMED_MALE_LEAK", "UNNAMED_UNGENDERED_PEOPLE",
                    "UNNAMED_EXPLICIT_22YO_GIRLS", "UNNAMED_EXPLICIT_22YO_ONLY",
                    "UNNAMED_BALANCED_FIT_CURVY_BUILD", "UNNAMED_SKINNY_OR_FAT_WORD_BAN",
                    "UNNAMED_MISSING_SKIN_EXPOSURE", "UNNAMED_BULKY_OUTERWEAR_LEAK",
                    "SPATIAL_ANTI_TIGHT_CROP", "SPATIAL_ANTI_OVERZOOM_CHEST_VISIBLE",
                    "NAMED_ZONE1_PRESENCE", "NAMED_OVERRIDE", "FEMALE_ONLY_NO_NAMED",
                }
                if (
                    best_audit.fitness_score >= 82
                    and len(best_audit.defects) == 1
                    and best_audit.defects[0]["category"] == "CREATIVE"
                    and best_audit.defects[0]["gate"] not in _STRICT_NO_BYPASS_GATES
                    and (stagnation_streak >= 6 or val_retry_count >= 14)
                ):
                  print(
                      f"[{stage_label}] Accepting locked best_draft at {best_audit.fitness_score}/100 after "
                      f"{val_retry_count} revision(s) (1 minor creative gate stagnant: {stubborn}).",
                      flush=True,
                  )
                  return best_draft
                regression_warning = (
                    f"STAGNATION ALERT ({stagnation_streak + 1} identical failures at {best_audit.fitness_score}/100): "
                    f"Your previous edit did NOT fix {stubborn}. Make the exact structural/content edit required in the defect list now!"
                )
                print(
                    f"[{stage_label}] Stagnant at {best_audit.fitness_score}/100 (streak={stagnation_streak + 1} | {stubborn}); escalating redline.",
                    flush=True,
                )
            else:
              dropped_details = "; ".join(
                  f"{d['gate']}@{d['exact_path']} ({d['offending_value'][:80]})"
                  for d in cur_audit.defects[:4]
              )
              last_attempt_feedback = (
                  f"Your previous revision degraded quality from {best_audit.fitness_score}/100 down to {cur_audit.fitness_score}/100 "
                  f"by introducing/keeping: {dropped_details}. Keep ALL passing fields from the locked {best_audit.fitness_score}/100 draft above intact and ONLY enhance the listed defects."
              )
              dropped_gates = ", ".join(sorted({d["gate"] for d in cur_audit.defects}))
              regression_warning = (
                  f"A previous attempt regressed to {cur_audit.fitness_score}/100 (failed: {dropped_gates}). "
                  f"Keep ALL passing fields from the {best_audit.fitness_score}/100 draft above intact — do NOT drop them!"
              )
              print(
                  f"[{stage_label}] Ignored regressed draft ({cur_audit.fitness_score}/100 < best {best_audit.fitness_score}/100); "
                  f"keeping best_draft anchored.",
                  flush=True,
              )

            # Update creative-only streak for defect-aware temperature (Pillar E)
            cur_cats = {d["category"] for d in best_audit.defects}
            creative_only_streak = (creative_only_streak + 1) if (cur_cats == {"CREATIVE"}) else 0
          print(
              f"[{stage_label}] Key {idx} ({model_name}) failed quality validator; rotating immediately...",
              flush=True,
          )
        except Exception as exc:
          err_msg = str(exc)
          if "504" in err_msg or "DEADLINE_EXCEEDED" in err_msg or "503" in err_msg or "UNAVAILABLE" in err_msg:
            round_had_deadline = True
          print(
              f"[{stage_label}] Key {idx} ({model_name}) failed ({err_msg[:120]}); rotating immediately...",
              flush=True,
          )
          if any(tok in err_msg for tok in ("CONSUMER_SUSPENDED", "API_KEY_INVALID", "free tier is not available", "PERMISSION_DENIED")):
            print(f"[{stage_label}] Permanently removing invalid/suspended/ineligible key {masked}.", flush=True)
            with _PROMPT_LOG_LOCK:
              _DEAD_GEMINI_KEYS.add(api_key)
            dead_keys.append(api_key)
            try:
              keys.remove(api_key)
            except ValueError:
              pass
            key_permanently_dead = True
            break

      if key_permanently_dead:
        continue

    for dk in dead_keys:
      if dk in active_keys:
        active_keys.remove(dk)
    if max_504_rounds is not None and not round_had_success_or_val_fail and round_had_deadline:
      timeout_only_rounds += 1
      if timeout_only_rounds >= max_504_rounds:
        raise RuntimeError(f"504/503 timeout persisted across {timeout_only_rounds} round(s) on {stage_label}")
    else:
      timeout_only_rounds = 0


def load_held_achievement() -> str:
  if os.path.isfile(HELD_ACHIEVEMENT_PATH):
    try:
      with open(HELD_ACHIEVEMENT_PATH, "r", encoding="utf-8") as hf:
        return str(json.load(hf).get("achievement_teaser", "")).strip()
    except Exception:
      return ""
  return ""


def get_upcoming_gold_occasion(now_ist: datetime) -> str:
  m, d = now_ist.month, now_ist.day
  if m in (11, 12) or (m == 1 and d <= 20):
    return "Peak Winter Wedding (Biye) Season & Poush Sankranti family gifting"
  if (m == 1 and d > 20) or m == 2:
    return "Saraswati Puja & Spring Wedding Season"
  if m in (3, 4):
    return "Pohela Boishakh (Bengali New Year) & Akshaya Tritiya auspicious buying"
  if m in (5, 6, 7):
    return "Mid-year wedding bookings & systematic gold SIP accumulation"
  if m in (8, 9):
    return "Pre-Durga Puja & Navratri jewellery pre-booking window"
  return "Durga Puja, Dhanteras & Diwali peak festive gold-buying season"


def get_1hr_weekend_tour_picks(now_ist: datetime) -> dict:
  """Rotates popular 1 to 1.5-hour day-trip escapes near Kolkata matched to day-of-week & season."""
  spots = [
      {"name": "Raichak (Hooghly Riverside)", "drive": "~1.2 hrs via Diamond Harbour Rd", "vibe": "Riverside breeze, Dutch fort heritage & winter day-out lunches"},
      {"name": "Deulti (Rupnarayan Bank)", "drive": "~1.3 hrs via NH16 / local train", "vibe": "Sarat Chandra Chattopadhyay's heritage home, quiet village paths & winter picnics"},
      {"name": "Gadiara (Three-River Confluence)", "drive": "~1.5 hrs via Howrah-Uluberia", "vibe": "Sunset boat rides, crisp river wind & fresh fried fish"},
      {"name": "Taki (Ichamati Riverfront)", "drive": "~1.5 hrs via Basanti/Hasnabad route", "vibe": "Golpata mini-Sundarbans forest walk & peaceful winter river boating"},
      {"name": "Chandannagar & Bandel", "drive": "~1 hr via GT Road / Howrah local", "vibe": "French Strand morning walk, heritage church & winter bakery treats"},
      {"name": "Bawali & Diamond Harbour Loop", "drive": "~1 hr from South Kolkata", "vibe": "Restored heritage Rajbari brunch & breezy winter riverfront drive"},
      {"name": "Banabithi / Ghatakpukur Eco-Retreat", "drive": "~1 hr via Basanti Highway", "vibe": "Green village resort day-outing without overnight hotel costs"},
      {"name": "Serampore (Danish Tavern & Strand)", "drive": "~55 mins via Howrah local / GT Rd", "vibe": "Restored Danish riverside heritage, quiet morning coffee & Hooghly ferry views"},
      {"name": "Barrackpore Gandhi Ghat & Mangal Pandey Park", "drive": "~50 mins via BT Road / Sealdah local", "vibe": "Historic cantonment trees, riverfront promenade & Dada Boudi lunch stop"},
      {"name": "Itachuna Rajbari (Khanyan)", "drive": "~1.5 hrs via Durgapur Expy", "vibe": "Classic Bengali zamindar mansion courtyards, traditional thali & lush lawns"},
      {"name": "Chintamoni Kar Bird Sanctuary (Narendrapur)", "drive": "~45 mins from South Kolkata", "vibe": "Quiet shaded orchard trails, winter migratory birds & zero-traffic nature walk"},
      {"name": "Bhangar / East Kolkata Wetlands Walk", "drive": "~40 mins via EM Bypass", "vibe": "Early morning misty bheri lakes, birdwatching & peaceful countryside air"},
      {"name": "Falta Riverfront & Bose Garden", "drive": "~1.2 hrs via Diamond Harbour Rd", "vibe": "Wide breezy Hooghly bend, quiet picnic spots & sunset river views"},
      {"name": "Chinsurah & Hooghly Imambara", "drive": "~1.1 hrs via Howrah local / Delhi Rd", "vibe": "Clocktower river views, historic Dutch cemetery & serene ghat stairs"},
      {"name": "Piyali Island (Sundarbans Edge)", "drive": "~1.5 hrs via Baruipur-Canning Rd", "vibe": "Calm mangrove creek, wooden bridge & rustic mud-cottage day escape"},
      {"name": "Machranga Dwip (Taki River Island)", "drive": "~1.6 hrs via Basanti Hwy + boat", "vibe": "Short boat hop onto a quiet green island on the Ichamati river"},
      {"name": "Parmadan / Bibhutibhushan Deer Sanctuary", "drive": "~1.8 hrs via NH12 / Bongaon route", "vibe": "Spotted deer forest trail beside the Ichamati river with picnic meadows"},
      {"name": "Bagnan & Kolaghat Riverside Drive", "drive": "~1.3 hrs via Kona Expy / NH16", "vibe": "Smooth highway drive, Rupnarayan riverside breeze & famous Sher-e-Punjab dhaba lunch"},
      {"name": "Andul Rajbari & Santragachi Jheel", "drive": "~45 mins via Vidyasagar Setu", "vibe": "Winter migratory whistling ducks at the lake plus historic crumbling Rajbari"},
      {"name": "Dhanyakuria Heritage Castles", "drive": "~1.5 hrs via Barasat-Basirhat Rd", "vibe": "European-style rural zamindar mansions & quiet Bengal village lanes"},
      {"name": "Naihati & Halisahar Heritage Trail", "drive": "~1.1 hrs via Sealdah main line", "vibe": "Bankim Chandra's ancestral museum, Ramprasad Bhita & peaceful Ganga ghats"},
      {"name": "Baruipur Guava Orchards & Rajbari", "drive": "~55 mins from South Kolkata", "vibe": "Green village orchards, fresh winter fruit & historic South 24 Parganas courtyards"},
      {"name": "Tribeni & Bansberia Hanseswari Temple", "drive": "~1.4 hrs via Bandel-Kalyani route", "vibe": "Rare 13-spire lotus terracotta temple & quiet three-river ghat confluence"},
      {"name": "Kalyani Picnic Garden & Lake Park", "drive": "~1.2 hrs via Kalyani Expy", "vibe": "Wide tree-lined avenues, calm lakefront walks & easy family brunch drive"},
      {"name": "Guptipara Terracotta Temples & Gupo Sandesh", "drive": "~1.8 hrs via Bandel-Katwa line", "vibe": "17th-century Bengal terracotta temples & Bengal's original birthplace of Gupo Sandesh"},
      {"name": "Shantipur & Phulia Handloom Village", "drive": "~1.9 hrs via NH12 / Sealdah local", "vibe": "Live tant-saree weaver looms, factory-rate Jamdani shopping & quiet town charm"},
      {"name": "Diamond Harbour Lighthouse & Chingrikhali Fort", "drive": "~1.4 hrs via DH Road", "vibe": "Old riverfront fort ruins, fresh Hilsa/bhetki lunch & cool estuary wind"},
      {"name": "Babur Haat Fishery & Country Retreat", "drive": "~1.3 hrs via Basanti Highway", "vibe": "Fresh bheri fish fry, tranquil pondside gazebos & unhurried afternoon naps"},
      {"name": "Belur Math & Dakshineswar Ferry Loop", "drive": "~45 mins via Hooghly river ferry", "vibe": "Serene river crossing between iconic heritage ghats with breezy winter views"},
      {"name": "Budge Budge Komagata Maru Memorial & Riverfront", "drive": "~55 mins from Behala/South Kolkata", "vibe": "Quiet riverside park, historic memorial & golden-hour Hooghly breeze"},
      # --- Detailed Expanded List (31 to 105) ---
      {"name": "Bishnupur Terracotta & Baluchari Trail", "drive": "~3.2 hrs via Arambagh / Howrah-Rupasi Bangla train", "vibe": "Ancient Malla-era Rasmancha terracotta temples, classical Dhrupad heritage & live Baluchari silk weaver lanes"},
      {"name": "Antpur Radha Govindjiu Temple & Ramakrishna Math", "drive": "~1.4 hrs via Durgapur Expy / Jangipara Rd", "vibe": "Intricate 18th-century epic-scene terracotta carvings, monastic courtyard serenity & quiet rural Bengal fields"},
      {"name": "Amta & Melia Rajbari (Damodar Riverbank)", "drive": "~1.3 hrs via Kona Expy / Howrah-Amta local", "vibe": "Sleepy Damodar riverside embankments, crumbling zamindar ruins & fresh winter date-palm jaggery"},
      {"name": "Mahishadal Rajbari & Geonkhali Confluence", "drive": "~2.1 hrs via NH16 / Mecheda-Tamluk route", "vibe": "Grand colonial-era palace museum with antique cannons & quiet triple-river sunset view across Hooghly-Rupnarayan"},
      {"name": "Noorpur & Burul Hooghly River Bend", "drive": "~1.3 hrs from Behala via Bakrahat-Budge Budge Rd", "vibe": "Unspoiled wide Hooghly river curve, quiet country ferry crossings & peaceful grassy picnic lawns"},
      {"name": "Pujali & Achipur (India's Oldest Chinese Temple)", "drive": "~1 hr from South Kolkata via Budge Budge Trunk Rd", "vibe": "18th-century vermilion Chinese temple, Tong Achew's historic tomb, sugar mill ruins & tranquil riverside walk"},
      {"name": "Khardaha Shyamsundar Temple & Rashmancha Ghats", "drive": "~55 mins via BT Road / Sealdah main line", "vibe": "Historic 16th-century Vaishnava temple complex, stepped Ganga bathing ghats & traditional rabri-sweet shops"},
      {"name": "Panihati Chida-Dahi Ghat & Girish Bhavan", "drive": "~45 mins via BT Road / Sodepur route", "vibe": "Historic Sri Chaitanya Mahaprabhu festival ghat, peeling riverside colonial mansions & cool evening breeze"},
      {"name": "Tamluk Bargabhima Temple & Rupnarayan Ghat", "drive": "~1.8 hrs via NH16 / Kolaghat-Mecheda Rd", "vibe": "Ancient terracotta-style Shakti Peetha heritage, peaceful Rupnarayan riverbank & quiet historic town walk"},
      {"name": "Dhamakhali & Sandeshkhali Mangrove Gateway", "drive": "~1.8 hrs via Basanti Highway / Malancha", "vibe": "Bustling gateway to Sundarbans creeks, fresh river mud-crabs & misty winter country-boat rides"},
      {"name": "Jharkhali Tiger Rescue & Mangrove Canopy Park", "drive": "~2.4 hrs via Baruipur-Canning-Basanti Rd", "vibe": "Elevated wooden mangrove boardwalk, crocodile & rescue tiger enclosures & wide Herobhanga river breeze"},
      {"name": "Kaikhali Island (Matla Estuary Retreat)", "drive": "~2.1 hrs via Baruipur-Jaynagar-Kultali route", "vibe": "Isolated ashram island retreat, wide windswept Matla estuary views & zero-crowd winter silence"},
      {"name": "Jaynagar Moa Trail & Baharu Zamindar Heritage", "drive": "~1.2 hrs via Baruipur / Sealdah South local", "vibe": "Authentic winter Kanakchur Khoi & Nolen Gur Moa tasting paired with crumbling 19th-century zamindar mansions"},
      {"name": "Gobardanga Rajbari & Jamuna Riverfront", "drive": "~1.6 hrs via Jessore Rd / Sealdah-Bongaon line", "vibe": "Terracotta-adorned ancestral palace, quiet tree-lined Jamuna riverbanks & unhurried rural Bengal charm"},
      {"name": "Chandraketugarh Archaeological Ruins (Berachampa)", "drive": "~1.3 hrs via Barasat-Basirhat Rd", "vibe": "2,000-year-old Mauryan-Gupta excavated mounds, local terracotta artifact museum & lush green village lanes"},
      {"name": "Tarakeswar Temple & Champadanga Winter Fields", "drive": "~1.4 hrs via Durgapur Expy / Howrah-Tarakeswar local", "vibe": "Sacred heritage Shiva shrine, vast golden mustard & potato fields & fresh farm-gate winter vegetables"},
      {"name": "Kamarpukur & Jayrambati Spiritual Village Loop", "drive": "~2.3 hrs via Arambagh-Goghat route", "vibe": "Serene mud-thatched birthplaces of Sri Ramakrishna & Sarada Devi, sacred Haldarpukur pond & simple bhog lunch"},
      {"name": "Purbasthali (Chupi Char Oxbow Bird Sanctuary)", "drive": "~2.5 hrs via Bandel-Katwa line / STKK Rd", "vibe": "Quiet wooden boat rides amidst thousands of winter migratory birds, blooming lotus beds & mango orchards"},
      {"name": "Ambika Kalna (108 Shiva Temples & Rajbari)", "drive": "~2.1 hrs via Bandel-Katwa line / STKK Rd", "vibe": "Geometric concentric white-and-black Shiva shrines, intricate Pratapeswar terracotta temple & quiet town streets"},
      {"name": "Mayapur & Nabadwip Heritage Ferry Crossing", "drive": "~2.5 hrs via NH12 / Krishnanagar-Swarupganj", "vibe": "Grand temple architecture, Bhagirathi-Jalangi river confluence boat rides & soulful evening sandhya aarti"},
      {"name": "Bethuadahari Wildlife Sanctuary & Deer Forest", "drive": "~2.6 hrs via NH12 (Krishnanagar-Bethuadahari)", "vibe": "Dense shaded sal and teak forest trails, free-roaming spotted deer herds & peaceful winter picnic groves"},
      {"name": "Krishnanagar Rajbari & Ghurni Clay Doll Studios", "drive": "~2.2 hrs via NH12 / Sealdah-Krishnanagar local", "vibe": "Royal Durga courtyard, world-famous lifelike clay artisan workshops & authentic Sarpuria-Sarbhaja sweets"},
      {"name": "Garchumuk Deer Park & 58 Gate Barrage", "drive": "~1.4 hrs via NH16 / Uluberia-Shyampur Rd", "vibe": "Scenic Damodar-Hooghly 58-lock canal barrage, shaded riverside deer park & breezy family picnic lawns"},
      {"name": "Subhasgram & Harinavi Heritage Village Walk", "drive": "~50 mins from South Kolkata via Baruipur-Sonarpur", "vibe": "Netaji Subhas Chandra Bose's ancestral Kodalia home museum, centuries-old terracotta temples & quiet lotus ponds"},
      {"name": "Boral & Rajpur Ancient Temple Trail", "drive": "~40 mins via Garia / Kamalgazi Bypass", "vibe": "Ancient Tripurasundari terracotta temple, mossy zamindar lanes & green peri-urban Bengal outskirts"},
      {"name": "Dankuni & Chanditala Country Orchards", "drive": "~50 mins via Nivedita Setu / Durgapur Expy", "vibe": "Quiet bamboo groves, rustic pondside garden cafés & a zero-fatigue afternoon countryside drive"},
      {"name": "Uluberia & Shyamnagar Hooghly River Ghats", "drive": "~1 hr via Kona Expy / Howrah-Kharagpur local", "vibe": "Breezy Hooghly ferry crossings, historic Mullick Bagh palace ruins & quiet sunset river walks"},
      {"name": "Konnagar Abanindranath Tagore Garden House", "drive": "~45 mins via GT Road / Howrah main line", "vibe": "Peaceful riverside heritage garden retreat where Tagore painted & tranquil Hooghly boat views"},
      {"name": "Uttarpara Joykrishna Public Library & Ghat", "drive": "~40 mins via Bally Bridge / GT Road", "vibe": "19th-century neo-classical riverfront library, old terracotta temples & calm morning Ganga breeze"},
      {"name": "Joka & Bakrahat Country Farm Stays", "drive": "~35 mins from Behala via Diamond Harbour Rd", "vibe": "Lush green plant nurseries, rustic pondside farm lunches & a zero-traffic Sunday family escape"},
      {"name": "Bakkhali & Fraserganj Windmill Sea Beach", "drive": "~3.2 hrs via Diamond Harbour-Namkhana bridge", "vibe": "Wide firm driveable sandy beach, scuttling red crabs, Dutch windmill ruins & Casuarina forest walk"},
      {"name": "Henry Island Mangrove & Watchtower Beach", "drive": "~3.3 hrs via Namkhana-Bakkhali coastal route", "vibe": "Quiet secluded coastal stretch, brackish fishery ponds & panoramic mangrove canopy watchtower views"},
      {"name": "Mousuni Island Coastal Tent & Mud Camp", "drive": "~3 hrs via Namkhana + country boat ferry", "vibe": "Rustic eco-cottages right on the Bay of Bengal estuary with crisp sea breeze and sunset bonfires"},
      {"name": "Gangasagar (Sagar Island Ocean Confluence)", "drive": "~3.2 hrs via Kakdwip Harwood Point vessel ferry", "vibe": "Sacred Ganga-Bay of Bengal confluence, Kapil Muni ashram & wide uncrowded winter coastal sands"},
      {"name": "Mandarmani Coastal Drive & Beach Shacks", "drive": "~3.5 hrs via NH16 / Kolaghat-Contai-Chawlkhola", "vibe": "Long flat golden coastline, breezy seaside cafés & relaxing oceanfront pomfret-and-crab lunch"},
      {"name": "Tajpur & Shankarpur Red Crab Coastline", "drive": "~3.6 hrs via NH16 / Contai-Digha highway", "vibe": "Casuarina-fringed quiet beaches, active wooden trawler fishing harbor & fresh coastal seafood platters"},
      {"name": "Digha & Udaipur Border Casuarina Beach", "drive": "~3.8 hrs via NH16 / Howrah-Digha Tamralipta Express", "vibe": "Classic tiled sea promenade, marine aquarium & breezy winter morning walks along the Odisha border"},
      {"name": "Shantiniketan & Sonajhuri Khoai Forest Haat", "drive": "~3.2 hrs via Durgapur Expy / Bolpur train", "vibe": "Tagore's open-air Visva-Bharati campus, Baul folk songs under red-soil sal trees & Saturday handicraft haat"},
      {"name": "Garh Panchkot & Panchet Dam Foothills", "drive": "~4.2 hrs via Durgapur Expy / Asansol-Barakar", "vibe": "Crumbling stone palace ruins at the base of Panchkot Hill & panoramic reservoir sunset views"},
      {"name": "Baranti Lake & Muradi Hill Sunset Point", "drive": "~4.3 hrs via Asansol / Santaldih-Raghunathpur", "vibe": "Tranquil red-earth reservoir framed by low hills, clear starry night skies & quiet Santhal village walks"},
      {"name": "Susunia Hill & Dhara Natural Spring Trail", "drive": "~3.8 hrs via Durgapur-Bankura-Chhatna route", "vibe": "Gentle rocky hill climb, 4th-century King Chandravarman rock inscriptions & natural mineral spring water"},
      {"name": "Mukutmanipur Dam & Bonpukuria Deer Park", "drive": "~4.3 hrs via Bankura-Khatra highway", "vibe": "Massive earthen dam across Kangsabati-Kumari rivers, boat rides to deer park island & hillock views"},
      {"name": "Durgapur Barrage & Deul Forest Park", "drive": "~3 hrs via NH19 (Durgapur Expy) / Kanksa", "vibe": "Ancient Ichai Ghosh brick temple hidden inside dense sal forest beside the wide sandy Ajay river"},
      {"name": "Bardhaman Curzon Gate & Golapbag Gardens", "drive": "~1.8 hrs via NH19 / Howrah-Bardhaman fast local", "vibe": "Grand royal Vijay Toran arch, botanical university gardens & authentic Sitabhog-Mihidana sweet tasting"},
      {"name": "Bardhaman 108 Shiva Temples (Nababhat)", "drive": "~1.9 hrs via NH19 / Bardhaman-Suri Rd", "vibe": "Peaceful twin symmetrical rows of 18th-century white Shiva shrines beside serene lotus-filled ponds"},
      {"name": "Guskara & Ausgram Red-Soil Forest Edge", "drive": "~2.4 hrs via Bardhaman-Bolpur highway", "vibe": "Red laterite sal forest drives, quiet tribal hamlets & rustic winter outdoor family picnics"},
      {"name": "Ilambazar & Joydeb Kenduli (Ajay Riverbank)", "drive": "~3 hrs via Panagarh-Moregram Hwy", "vibe": "Intricate terracotta Radha-Binod temple, Baul ashram heritage & wide golden sandy Ajay riverbed"},
      {"name": "Tarapith & Nalhati Basalt Hill Temple", "drive": "~4 hrs via Rampurhat train / Panagarh-Moregram Hwy", "vibe": "Sacred Shakti Peetha shrines, hilltop volcanic basalt rock views & rural Birbhum temple charm"},
      {"name": "Bakreshwar Hot Springs & Nil Nirjan Dam", "drive": "~3.8 hrs via Panagarh-Dubrajpur route", "vibe": "Natural geothermal sulfur hot springs, ancient temple tanks & nearby tranquil reservoir dam"},
      {"name": "Massanjore Dam & Tilpara Barrage", "drive": "~4.2 hrs via Suri-Dumka border highway", "vibe": "Hill-ringed Mayurakshi reservoir, speed-boat rides & scenic Jharkhand-Bengal border hills"},
      {"name": "Hazarduari & Murshidabad Nawab Heritage Loop", "drive": "~4.2 hrs via NH12 / Sealdah-Lalgola train", "vibe": "Thousand-door Nawab palace museum, Katra Masjid, tonga horse-cart rides & Bhagirathi river breeze"},
      {"name": "Azimganj & Jiaganj Sheherwali Jain Temples", "drive": "~4.3 hrs via NH12 / Murshidabad river ferry", "vibe": "Ornate marble-and-terracotta merchant mansions, silver-altar Jain temples & peaceful riverfront ghats"},
      {"name": "Plassey (Palashi) Battlefield & Mango Groves", "drive": "~3.1 hrs via NH12 (Krishnanagar-Baharampur)", "vibe": "Historic 1757 obelisk monument, vast green mango orchards & quiet rural Nadia countryside"},
      {"name": "Ballavpur Wildlife Sanctuary (Shantiniketan Deer Park)", "drive": "~3.3 hrs via Bolpur-Prantik route", "vibe": "Shaded red-soil forest trails with blackbucks, spotted deer herds & winter migratory waterbirds"},
      {"name": "Kankalitala & Kopai River Winding Bend", "drive": "~3.3 hrs via Bolpur-Labpur road", "vibe": "Quiet riverside Shakti Peetha shrine, winding Kopai stream & peaceful afternoon countryside walks"},
      {"name": "Hetampur Rajbari & Dubrajpur Mama-Bhagne Hills", "drive": "~3.6 hrs via Panagarh-Illambazar-Dubrajpur", "vibe": "European-style dome palace courtyard & giant natural balancing granite boulders"},
      {"name": "Maithon Dam & Kalyaneshwari Border Temple", "drive": "~4 hrs via NH19 / Asansol-Barakar", "vibe": "Island-dotted Barakar lake boating, dramatic sunset dam views & historic border shrine"},
      {"name": "Joypur Forest & Bishnupur Eco-Corridor", "drive": "~3.1 hrs via Arambagh-Kotulpur-Bishnupur Rd", "vibe": "Dense towering sal forest highway corridor, wooden watchtowers & spotted deer sightings from the car"},
      {"name": "Sabang Mat-Weaving Villages & Moyna Garh", "drive": "~2.2 hrs via NH16 / Balichak-Sabang Rd", "vibe": "Traditional Madurkathi grass-mat artisans at work & ancient double-moat surrounded island fort"},
      {"name": "Pingla Patachitra Scroll-Art Village (Naya)", "drive": "~2 hrs via NH16 / Debra-Balichak exit", "vibe": "Colorful traditional scroll-painting artists singing folk stories in vibrant mural-painted courtyards"},
      {"name": "Ghatal & Daspur Terracotta Village Loop", "drive": "~2.1 hrs via NH16 / Panskura-Ghatal Rd", "vibe": "Hidden countryside terracotta temples, Rupnarayan-Shilabati tributaries & quiet rural Bengal life"},
      {"name": "Jhargram Raj Palace & Chilkigarh Kanak Durga", "drive": "~3.2 hrs via NH16 / Kharagpur-Lodhasuli", "vibe": "Forest-fringed royal heritage palace, ancient sacred grove & medicinal plant trail beside Dulung river"},
      {"name": "Kharagpur IIT Campus & Hijli Eco-Park", "drive": "~2.2 hrs via NH16 (Kona Expy-Kolaghat)", "vibe": "Historic Hijli detention museum, lush tree-lined campus avenues & peaceful deer-and-nature park"},
      {"name": "Gopegarh Heritage Park (Medinipur)", "drive": "~2.4 hrs via NH16 / Medinipur town", "vibe": "Ancient fort ruins overlooking the Kangsabati river valley & shaded hilltop winter picnic spots"},
      {"name": "Pathra 34 Terracotta Temples (Kangsabati Bank)", "drive": "~2.4 hrs via NH16 / Medinipur-Pathra Rd", "vibe": "Cluster of 34 restored riverfront brick temples saved by local heritage conservationists"},
      {"name": "Chandrakona & Ramjibanpur Heritage Towns", "drive": "~2.5 hrs via Arambagh / Garhbeta Rd", "vibe": "Forgotten medieval fort gates, traditional brass-and-bell-metal workshops & quiet temple ponds"},
      {"name": "Gongoni (Grand Canyon of Bengal, Garhbeta)", "drive": "~3 hrs via NH16 / Salboni-Garhbeta route", "vibe": "Dramatic red-laterite canyon cliffs carved by the Shilabati river glowing crimson at sunset"},
      {"name": "Belpahari Foothills & Gadrasini Forest Trail", "drive": "~3.8 hrs via Jhargram-Binpur-Belpahari", "vibe": "Forest-clad rocky hills, tribal stone-carving villages & crisp winter mountain air"},
      {"name": "Khandarani Lake & Jhilli Pakhiralay", "drive": "~3.7 hrs via Jhargram-Jamboni-Chilkigarh", "vibe": "Secluded forest-rimmed lake, winter migratory whistling ducks & peaceful Sal-forest trails"},
      {"name": "Canning Matla Riverfront & Port Canning Ruins", "drive": "~1.3 hrs via Baruipur-Canning local / Basanti Rd", "vibe": "Wide tidal Matla river promenade, 19th-century British port remnants & fresh Sundarbans fish market"},
      {"name": "Gosaba Hamilton Bungalow & Beacon Bungalow", "drive": "~2.4 hrs via Basanti-Gadkhali motorized ferry", "vibe": "Historic wooden colonial bungalows, Rabindranath Tagore's rural cooperative model & quiet island walk"},
      {"name": "Bishnupur (South 24 Parganas) & Amtala Country Drive", "drive": "~45 mins from Behala via Diamond Harbour Rd", "vibe": "Quick green countryside loop, sprawling ornamental plant nurseries & quiet pondside tea stops"},
      {"name": "Maheshtala & Batanagar Riverside Promenade", "drive": "~35 mins from Behala via Budge Budge Trunk Rd", "vibe": "Modern landscaped Hooghly riverwalk, cool sunset breeze & a zero-travel family evening outing"},
      {"name": "Rajarhat Eco Park & Swapno Bhor", "drive": "~55 mins via EM Bypass / New Town Major Arterial Rd", "vibe": "Seven Wonders replicas, lakeside shikara boating, cycling tracks & sprawling winter picnic lawns"},
      {"name": "Alipore Zoological Gardens & National Library Heritage", "drive": "~25 mins from Behala via Diamond Harbour Rd", "vibe": "Classic winter family zoo walk, historic Belvedere colonial grounds & iconic South Kolkata street treats"},
  ]

  idx = now_ist.timetuple().tm_yday % len(spots)
  wd = now_ist.strftime("%A")
  is_near_weekend = now_ist.weekday() in (3, 4, 5, 6)  # Thu–Sun
  return {
      "today_weekday": wd,
      "weekend_mood": "Almost/on the weekend — ideal 1-hour getaway once early morning mist clears around 8:30 AM" if is_near_weekend else "Great 1-hour escape to bookmark for this coming weekend",
      "trending_1hr_destinations": [spots[idx], spots[(idx + 2) % len(spots)]],
  }


def get_daily_comfort_dinner(now_ist: datetime) -> dict:
  """14-day rotating 20-min Bengali & Indian comfort dinners so khichdi never repeats back-to-back."""
  dishes = [
      {"dish": "Dim Kosha & Tawa Phulka", "highlight": "Soft-boiled eggs simmered in spiced onion-ginger gravy with flaky hot rotis in 20 minutes"},
      {"dish": "Koraishutir Kochuri & Aloor Dum (Quick Shortcut)", "highlight": "Green-pea stuffed pooris with cumin-spiced baby potatoes for a winter Bengal night"},
      {"dish": "Bengali Chicken Stew & Toasted Butter Bread", "highlight": "Light peppery Kolkata-style winter stew with carrots, papaya, whole garam masala and crisp toast"},
      {"dish": "Paneer Bhurji & Jeera Paratha", "highlight": "Crumbled spiced paneer tossed with capsicum, green chilli and kasuri methi alongside crisp parathas"},
      {"dish": "Moong Dal Khichuri & Begun Bhaja", "highlight": "Roasted yellow moong-gobindobhog khichuri topped with ghee and crispy golden brinjal fries"},
      {"dish": "Kolkata Street-Style Egg Chicken Roll (Home Version)", "highlight": "Flaky pan-tossed paratha wrapped with juicy pepper chicken, sliced red onion, lime and kasundi"},
      {"dish": "Palak Paneer & Garlic Lachha Paratha", "highlight": "Velvety blanched winter spinach gravy with soft paneer cubes and toasted garlic butter"},
      {"dish": "Aloo Posto & Masoor Dal with Steamed Rice", "highlight": "Comforting poppy-seed sautéed potatoes with light red-lentil soup, lime and green chilli"},
      {"dish": "Tawa Pulao & Cucumber Mint Raita", "highlight": "Fragrant leftover-rice skillet pulao with butter, pav bhaji spice, peas and roasted cashews"},
      {"dish": "Macher Jhol (Quick Rohu Light Curry) & Hot Rice", "highlight": "Home-style kalonji-turmeric light fish stew with potato wedges ready in 20 minutes"},
      {"dish": "Masala Dalia (Broken Wheat Vegetable Bowl)", "highlight": "Wholesome one-pot pressure-cooked dalia with winter beans, carrots, ginger and ghee tadka"},
      {"dish": "Chilli Garlic Mushroom & Veg Fried Rice", "highlight": "Kolkata Tangra-style wok-tossed mushrooms with spring onions and smoky soy-pepper rice"},
      {"dish": "Rajma Masala (Pressure-Cooker Express) & Jeera Rice", "highlight": "Rich North Indian kidney-bean curry with ginger juliennes and steaming cumin rice"},
      {"dish": "Doi Begun & Soft Luchi / Roti", "highlight": "Pan-seared eggplant folded into spiced mustard-yogurt gravy with roasted cumin finish"},
      {"dish": "Dhaba-Style Dimer Torka & Warm Roti", "highlight": "Smoky green-moong torka folded with scrambled egg, butter, garlic and kasuri methi"},
      {"dish": "Palong-Masoor Dal Soup & Garlic Toast", "highlight": "Silky red-lentil and winter spinach soup tempered with ghee-garlic and crisp toasted bread"},
      {"dish": "Cholar Dal & Flaky Tawa Paratha", "highlight": "Sweet-spiced Bengali Bengal-gram dal with fried coconut bits and warm soft parathas"},
      {"dish": "Soya Keema Matar & Soft Phulka", "highlight": "High-protein minced soya chunks simmered with green peas and garam masala in 18 minutes"},
      {"dish": "Begun Pora (Smoky Roasted Brinjal) & Hot Rice-Dal", "highlight": "Char-roasted eggplant mashed with raw mustard oil, chopped onion, green chilli and coriander"},
      {"dish": "Quick Tangra Egg Hakka Noodles", "highlight": "High-flame wok noodles tossed with shredded cabbage, spring onion, pepper and fluffy egg strips"},
      {"dish": "Doi Maach (Express Curd Fish) & Steamed Rice", "highlight": "Light whisked-yogurt and ginger-bayleaf fish curry simmered cleanly in under 20 minutes"},
      {"dish": "Besan-Palak Cheela & Mint-Curd Dip", "highlight": "Crisp savory gram-flour and spinach crepes cooked in 10 minutes with cooling green chutney"},
      {"dish": "Phulkopi-Aloo Dalna & Ghee Rice", "highlight": "Golden pan-seared winter cauliflower and potato curry finished with roasted cumin-garam masala"},
      {"dish": "Peyajkoli Posto & Masoor Dal", "highlight": "Sweet winter onion-stalks and crisp potatoes tossed with creamy poppy-seed paste"},
      {"dish": "Lemon-Pepper Pan Chicken & Sautéed Veggies", "highlight": "Juicy Gondhoraj-lime and black-pepper skillet chicken with buttered beans and carrots"},
      {"dish": "Moong Dal & Oats Chilla with Tomato Chutney", "highlight": "Protein-packed golden lentil-oat pancakes paired with sweet-tangy roasted tomato chutney"},
      {"dish": "Quick Shorshe Paneer (Mustard-Gravy Paneer) & Rice", "highlight": "Soft paneer simmered in gentle yellow-mustard, poppy-seed and green-chilli Bengali gravy"},
      {"dish": "Lau-Bori Ghonto & Soft Rotis", "highlight": "Light comforting bottle-gourd stew topped with crunchy fried lentil dumplings and cumin tadka"},
      {"dish": "Aloo-Matar Pulao & Boondi Raita", "highlight": "One-pot fragrant basmati rice pressure-cooked with baby potatoes, sweet peas and whole spices"},
      {"dish": "Butter Garlic Prawns (Chingri) & Herbed Rice", "highlight": "Quick 12-minute pan-seared prawns tossed in garlic butter, chilli flakes and lime over warm rice"},
      # --- Detailed Expanded List (31 to 205) ---
      {"dish": "Shorshe Ilish & Steamed Gobindobhog Rice", "highlight": "Fresh monsoon hilsa steaks simmered in pungent yellow-and-black mustard paste, slit green chillies and raw mustard oil over fragrant short-grain rice"},
      {"dish": "Chingri Malai Curry & Basanti Pulao", "highlight": "Jumbo tiger prawns gently poached in sweet coconut-milk, ginger and whole-garam-masala gravy alongside saffron-tinted cashew-raisin pulao"},
      {"dish": "Kosha Mangsho & Hot Puffy Luchi", "highlight": "Slow-caramelized dark Bengali mutton cooked for hours with browned onions, yogurt, ginger-garlic and whole spices paired with golden fried luchis"},
      {"dish": "Murgir Patla Jhol (Light Sunday Chicken Curry) & Rice", "highlight": "Home-style runny potato-and-chicken broth scented with crushed cardamom, cinnamon, ginger and bay leaf for an effortless Sunday lunch"},
      {"dish": "Traditional Bengali Shukto & Steamed Rice", "highlight": "Classic bitter-sweet starter medley of bitter gourd, raw banana, sweet potato and drumsticks in creamy milk-poppy gravy tempered with radhuni and ghee"},
      {"dish": "Dhokar Dalna (Spiced Lentil Cake Curry) & Ghee Bhat", "highlight": "Pan-fried spiced chana-dal diamonds infused with ginger and nigella seeds, simmered in rich cumin-hing-tomato gravy with golden potato cubes"},
      {"dish": "Chhanar Dalna (Cottage Cheese Kofta Curry) & Tawa Roti", "highlight": "Melt-in-the-mouth homemade paneer dumplings fried golden and simmered in mildly sweet ginger-cardamom-potato gravy finished with pure ghee"},
      {"dish": "Potoler Dolma (Stuffed Pointed Gourd) & Jeera Pulao", "highlight": "Scooped-out parwal shells packed with spiced paneer or minced-prawn filling, seared golden and braised in creamy tomato-cashew-garam masala sauce"},
      {"dish": "Mochar Ghonto (Banana Blossom Curry) & Steamed Rice", "highlight": "Finely hand-chopped banana flower slow-cooked with diced potatoes, grated coconut, roasted peanuts, whole garam masala and a dollop of ghee"},
      {"dish": "Echor Chingri (Raw Jackfruit & Prawn Curry) & Hot Rice", "highlight": "Meaty young jackfruit cubes and sweet river prawns braised together in rich onion-ginger-cumin masala that rivals mutton in texture"},
      {"dish": "Dab Chingri (Tender Coconut Prawns) & Plain Rice", "highlight": "Mustard-and-coconut-cream marinated prawns slow-baked inside a sealed green tender coconut until infused with smoky sweet coconut aroma"},
      {"dish": "Kolkata Bhetki Paturi & Steamed Gobindobhog Rice", "highlight": "Boneless Kolkata bhetki fillets coated in sharp mustard-coconut-green chilli paste, wrapped in greased banana leaves and pan-steamed to perfection"},
      {"dish": "Kolkata Bhetki Fish Fry & Sharp Kasundi", "highlight": "Crisp breadcrumb-coated bhetki fillet marinated in fresh coriander, mint, ginger-garlic and lime juice, served hot with pungent Bengali mustard sauce"},
      {"dish": "Fish Kabiraji (Lacy Egg-Net Cutlet) & Onion Salad", "highlight": "Juicy herb-spiced fish cutlet dipped in frothy beaten egg and fried inside a crispy, airy golden egg-web with sliced onions and kasundi"},
      {"dish": "Macher Matha Diye Moong Dal & Jhuri Aloo Bhaja", "highlight": "Dry-roasted yellow moong dal simmered with crisp fried rohu fish head, bay leaf, ginger and whole garam masala alongside ultra-thin potato fries"},
      {"dish": "Macher Matha Diye Bandhakopir Ghonto & Hot Rice", "highlight": "Sweet winter cabbage slow-braised with crumbled crisp rohu fish head, diced potatoes, green peas, roasted cumin and fresh coriander"},
      {"dish": "Pabda Macher Tel Jhal & Steamed Rice", "highlight": "Delicate butter-soft river catfish simmered in a light nigella-seed, turmeric, tomato and slit green-chilli broth finished with raw mustard oil"},
      {"dish": "Parshe Macher Shorshe Jhal & Plain Rice", "highlight": "Fresh river mullet fish cooked quickly in a sharp yellow-mustard, ripe tomato and fresh coriander leaf gravy ready in 15 minutes"},
      {"dish": "Tangra Macher Aloo-Begun Jhol & Steamed Rice", "highlight": "Light rustic catfish curry simmered with tender purple brinjal wedges, potato fingers, kalonji tadka and plenty of fresh green chillies"},
      {"dish": "Koi Macher Tel Koi & Hot Steamed Rice", "highlight": "Climbing perch braised in rich mustard-oil, ginger-cumin paste, Kashmiri chilli and whole green chillies for a bold winter lunch"},
      {"dish": "Chitol Macher Muitha & Fragrant Ghee Rice", "highlight": "Hand-rolled spiced featherback fish-paste dumplings boiled and simmered in thick aromatic onion-ginger-garam masala gravy"},
      {"dish": "Dimer Devil (Kolkata Egg Chop) & Mustard-Tomato Dip", "highlight": "Hard-boiled egg halves wrapped in spiced mashed potato and keema crust, crumb-coated and deep-fried crisp for rainy evening tea"},
      {"dish": "Kolkata Mughlai Paratha & Sada Aloor Tarkari", "highlight": "Crispy envelope-folded pan-fried paratha stuffed with beaten egg, chopped onion, green chilli and spiced keema served with light potato curry"},
      {"dish": "Radhaballabhi & Coconut-Studded Cholar Dal", "highlight": "Flaky urad-dal and fennel stuffed fried flatbreads paired with sweet-spiced Bengal gram dal topped with golden fried coconut bits"},
      {"dish": "Hing-er Kochuri & Nigella-Spiced Aloor Torkari", "highlight": "Asafoetida-scented crisp puffy kachoris served steaming hot with a simple, tangy nigella-seed and green-chilli white potato curry"},
      {"dish": "Biulir Dal (Fennel Urad Dal) & Creamy Aloo Posto", "highlight": "Smooth, velvety white urad dal tempered with crushed fennel seeds and ginger, paired with classic nutty poppy-seed sautéed potatoes"},
      {"dish": "Tetor Dal (Bitter Gourd Moong Dal) & Steamed Rice", "highlight": "Refreshing light yellow moong dal simmered with crisp fried bitter gourd slices, ginger and radhuni tadka for hot afternoons"},
      {"dish": "Kancha Aam-er Tok Dal & Crispy Aloo Bhaja", "highlight": "Tangy summer red-lentil soup soured with green mango slices and mustard-seed tadka, served with golden matchstick potato fries"},
      {"dish": "Tetuler Tok Dal (Tamarind Lentils) & Begun Bhaja", "highlight": "Sweet-and-sour tamarind-infused masoor dal tempered with panch phoron and dried red chillies alongside thick pan-fried brinjal rounds"},
      {"dish": "Jhuri Aloo Bhaja, Ghee-Bhat & Musur Dal", "highlight": "Ultra-thin crispy fried potato straws tossed with roasted peanuts and curry leaves over steaming rice, pure ghee and comforting red lentils"},
      {"dish": "Kumro Phuler Bora (Pumpkin Blossom Fritters) & Dal-Rice", "highlight": "Delicate golden pumpkin flowers dipped in crisp poppy-seed and rice-flour batter and pan-fried crunchy in mustard oil"},
      {"dish": "Postor Bora (Crispy Poppy Seed Patties) & Masoor Dal", "highlight": "Crunchy outside, soft inside spiced poppy-seed and green-chilli patties fried golden in mustard oil to elevate simple dal-rice"},
      {"dish": "Crispy Beguni & Muri-Cha (Rainy Evening Platter)", "highlight": "Thinly sliced purple brinjal dipped in airy nigella-and-poppy besan batter, fried golden crisp and served with puffed rice and hot tea"},
      {"dish": "Kolkata Street-Style Aloo Kabli Chaat", "highlight": "Diced boiled potatoes tossed with black chickpeas, tangy tamarind water, roasted cumin-chilli bhaja moshla, chopped onion and fresh coriander"},
      {"dish": "Ghugni Chaat (Spiced Yellow Peas) & Gondhoraj Lime", "highlight": "Slow-simmered dried white peas topped with crunchy raw onion, coriander, tamarind pulp, green chilli and a squeeze of fragrant lime"},
      {"dish": "Chirer Pulao (Bengali Flattened Rice Pilaf)", "highlight": "Light fluffy poha tossed with pure ghee, roasted cashews, golden raisins, sweet winter peas, carrots and mild whole garam masala"},
      {"dish": "Jhal Suji (Savory Vegetable Semolina Upma)", "highlight": "Dry-roasted semolina cooked with mustard seeds, curry leaves, diced winter veggies and crunchy peanuts for a 15-minute breakfast"},
      {"dish": "Gola Ruti (Quick Kolkata Egg-Flour Crepe)", "highlight": "Ten-minute savory batter crepe whisked with egg, finely chopped onion, green chilli and coriander, pan-toasted soft with butter"},
      {"dish": "Dimer Mamlet Curry (Omelette Curry) & Steamed Rice", "highlight": "Fluffy folded masala omelette squares simmered in a quick, comforting spicy onion-tomato-potato gravy when short on groceries"},
      {"dish": "Dim Aloo Soya Keema Kosha & Steamed Rice", "highlight": "Rich dry-spiced curd-marinated minced soya, golden potato and boiled egg masala finished with kasuri methi, black pepper and ghee"},
      {"dish": "Gondhoraj Chicken & Steamed Gobindobhog Rice", "highlight": "Fragrant white yogurt-and-green-chilli chicken curry infused with fresh zest and juice of aromatic Bengali Gondhoraj kaffir lime"},
      {"dish": "Goalondo Steamer Chicken Curry & Hot Rice", "highlight": "Rustic river-boatman style mustard-oil chicken curry cooked simply with sliced onion, crushed garlic, whole red chillies and potatoes"},
      {"dish": "Dakbunglow Chicken / Mutton & Flaky Tawa Roti", "highlight": "Colonial rest-house style rich spiced meat curry topped with pan-fried boiled eggs, roasted potatoes and aromatic garam masala"},
      {"dish": "Kolkata Chicken Chaap & Roomali / Lachha Paratha", "highlight": "Slow-cooked nutty poppy-seed, cashew, yogurt and saffron chicken leg quarters braised in rich aromatic gravy"},
      {"dish": "Kolkata Chicken Rezala & Ghee Paratha", "highlight": "Velvety white yogurt-and-cashew gravy scented with kewra water, white pepper, cardamom and whole dried red chillies"},
      {"dish": "Kolkata Mutton Biryani (with Golden Aloo & Egg)", "highlight": "Subtly spiced fragrant long-grain rice layered with tender meat, saffron-tinted potato, boiled egg, rose water and pure ghee"},
      {"dish": "Tangra Chilli Chicken & Smoky Egg Fried Rice", "highlight": "Kolkata Indo-Chinese crispy battered chicken tossed in fiery soy-garlic-green-chilli sauce alongside high-flame wok fried rice"},
      {"dish": "Kolkata Street-Style Mixed Hakka Chowmein", "highlight": "High-flame wok-tossed noodles loaded with tender shredded chicken, juicy prawns, fluffy egg strips, cabbage and white pepper"},
      {"dish": "Panchmishali Torkari (Five-Spice Mixed Veg) & Roti", "highlight": "Rustic everyday Bengali medley of sweet pumpkin, potato, brinjal, radish and leafy greens tempered with aromatic panch phoron"},
      {"dish": "Kumro Chokka (Pumpkin & Black Chickpea Curry) & Luchi", "highlight": "Sweet-spiced red pumpkin cubes braised with boiled kala chana, ginger and panch phoron for a classic Bengali breakfast"},
      {"dish": "Potol Posto (Pointed Gourd in Poppy Paste) & Rice", "highlight": "Pan-browned parwal halves coated in creamy white poppy-seed and green-chilli paste drizzled with pungent raw mustard oil"},
      {"dish": "Jhinge Aloo Posto & Hot Masoor Dal", "highlight": "Juicy summer ridge gourd and crisp potato cubes simmered in comforting nutty posto paste alongside steaming red-lentil soup"},
      {"dish": "Pepe-Chingri Ghonto (Raw Papaya & Prawn Stew)", "highlight": "Lightly spiced shredded green papaya slow-cooked with tiny sweet prawns, ginger and freshly roasted cumin powder"},
      {"dish": "Kochur Loti Chingri (Taro Stolons with Prawns)", "highlight": "Tender taro stems braised in pungent mustard-garlic-green chilli paste with small river prawns until rich and oil-glazed"},
      {"dish": "Pui Shaak-Kumro-Chingri Chorchori & Steamed Rice", "highlight": "Crisp Malabar spinach stems and sweet red pumpkin slow-cooked in mustard oil with tiny shrimp and panch phoron"},
      {"dish": "Palong Shaaker Ghonto (Winter Spinach Medley) & Rice", "highlight": "Fresh winter spinach slow-cooked with crunchy fried bori, purple brinjal, white radish and sweet baby potatoes"},
      {"dish": "Lal Shaak Bhaja (Red Amaranth Stir-Fry) & Dal-Rice", "highlight": "Vibrant ruby-red leafy greens stir-fried quickly with crushed garlic cloves, dried red chilli and crunchy roasted peanuts"},
      {"dish": "Kolmi Shaak Bhaja (Water Spinach Stir-Fry) & Hot Rice", "highlight": "Crisp water spinach leaves tossed on high heat with garlic, nigella seeds and slit green chillies in under 8 minutes"},
      {"dish": "Lau Chingri (Bottle Gourd with Prawns) & Steamed Rice", "highlight": "Delicate, naturally sweet bottle gourd simmered with small prawns, grated ginger, roasted cumin and fresh coriander leaves"},
      {"dish": "Bandhakopir Dalna (Winter Cabbage & Pea Curry) & Roti", "highlight": "Sweet new-season cabbage braised with green peas, ripe tomatoes, ginger and roasted garam masala for a cozy dinner"},
      {"dish": "Enchorer Dalna (Raw Jackfruit & Potato Curry) & Ghee Rice", "highlight": "Hearty vegetarian jackfruit curry spiced like traditional meat with bay leaf, cinnamon, cardamom, ginger and pure ghee"},
      {"dish": "Ol-er Dalna (Elephant Foot Yam Curry) & Steamed Rice", "highlight": "Velvety yam cubes pan-fried golden and simmered in aromatic ginger-cumin gravy finished with a bright squeeze of lime"},
      {"dish": "Kanchkolar Kofta Curry (Raw Banana Dumplings) & Rice", "highlight": "Spiced green plantain and potato koftas fried golden and simmered in a comforting tomato-ginger-garam masala gravy"},
      {"dish": "Macher Dim-er Bora (Crispy Fish Roe Fritters) & Dal", "highlight": "Crunchy onion, ginger and green-chilli spiced fish-roe patties fried golden in mustard oil to pair with hot dal-rice"},
      {"dish": "Macher Dim-er Torkari (Fish Roe & Potato Curry)", "highlight": "Crumbled spiced fish roe braised with diced golden potatoes in rich onion-garlic-tomato masala and garam masala"},
      {"dish": "Loitta Macher Jhuri (Spiced Bombay Duck Scramble)", "highlight": "Soft, melt-in-the-mouth loitta fish slow-cooked dry with caramelized onions, garlic, ginger, red chilli and fresh coriander"},
      {"dish": "Chuno Macher Chorchori (Small River Fish Medley)", "highlight": "Crispy tiny river fish tossed with julienned potatoes, brinjal, sharp mustard paste and fresh coriander leaves"},
      {"dish": "Mourala Macher Peyaj-Tomato Jhal & Steamed Rice", "highlight": "Crisp fried river carplets simmered in a tangy onion, ripe tomato and green-chilli mustard broth"},
      {"dish": "Katla Kalia (Rich Festive Carp Curry) & Ghee Rice", "highlight": "Thick celebratory catla steaks braised in rich caramelized onion, yogurt, golden raisin and whole garam masala gravy"},
      {"dish": "Pomfret Shorshe Jhal & Hot Steamed Rice", "highlight": "Whole pan-seared silver pomfret simmered in sharp yellow-and-black mustard paste with slit green chillies and mustard oil"},
      {"dish": "Chhanar Payesh (Cottage Cheese Kheer)", "highlight": "Delicate crumbled fresh paneer simmered in slow-thickened cardamom, saffron and pistachio milk for a light sweet finish"},
      {"dish": "Nolen Gurer Payesh (Date-Palm Jaggery Rice Pudding)", "highlight": "Fragrant gobindobhog rice slow-cooked in creamy milk and melted winter liquid date-palm jaggery with cashews and raisins"},
      {"dish": "Patishapta Pitha (Stuffed Winter Rice Crepes)", "highlight": "Thin lacy rice-and-semolina crepes rolled around a warm caramelized coconut, khoya and date-palm jaggery filling"},
      {"dish": "Warm Rosogolla / Chhanar Jilipi (Sweet Finish)", "highlight": "Spongy syrup-soaked Bengali cottage cheese treats served warm to complete a comforting traditional meal"},
      {"dish": "Earthen-Pot Mishti Doi & Warm Pantua", "highlight": "Caramelized terracotta-pot sweet yogurt paired with soft, syrup-soaked khoya-stuffed fried dumplings"},
      {"dish": "Ilish Macher Matha Diye Kochu Shaak & Rice", "highlight": "Velvety taro stems slow-cooked with crisp fried hilsa fish head, boiled black chickpeas and fiery green chillies"},
      {"dish": "Bhapa Ilish (Tiffin-Box Steamed Mustard Hilsa)", "highlight": "Fresh hilsa steaks steamed inside a sealed stainless-steel box with mustard paste, yogurt, grated coconut and mustard oil"},
      {"dish": "Ilish Macher Tel Jhol (Kalonji Hilsa Broth) & Rice", "highlight": "Light fragrant monsoon hilsa curry tempered simply with nigella seeds, slit green chillies, turmeric and raw mustard oil"},
      {"dish": "Ilish Beguner Jhol & Hot Steamed Rice", "highlight": "Classic Bengali hilsa stew simmered with tender purple brinjal wedges, kalonji and green chillies in a light golden broth"},
      {"dish": "Chingri Macher Bora (Crispy Prawn Fritters) & Masoor Dal", "highlight": "Crunchy hand-chopped prawn patties mixed with onion, ginger, green chilli and rice flour, fried golden in mustard oil"},
      {"dish": "Kucho Chingri Chorchori (Tiny Shrimp & Potato Fry)", "highlight": "Sweet tiny river prawns tossed with matchstick potatoes, sliced onions, ripe tomatoes and pungent mustard oil"},
      {"dish": "Bagda Chingri Posto (Tiger Prawns in Poppy Gravy)", "highlight": "Juicy tiger prawns simmered in creamy white poppy-seed and green-chilli paste finished with a drizzle of mustard oil"},
      {"dish": "Chingri Paturi (Banana-Leaf Steamed Prawns) & Rice", "highlight": "Marinated prawns coated in sharp mustard-coconut paste, wrapped in banana leaf parcels and pan-steamed juicy"},
      {"dish": "Bhetki Macher Kalia & Fragrant Jeera Rice", "highlight": "Thick boneless Kolkata bhetki fillets braised in rich onion-ginger-yogurt-garam masala gravy with golden raisins"},
      {"dish": "Kolkata Bhetki Butter Fry & Mint-Kasundi Dip", "highlight": "Crisp crumb-coated juicy bhetki fillet fried golden in butter and herbs, served hot with tangy mustard-mint sauce"},
      {"dish": "Bhetki Fish Roll (Stuffed Crumb-Fried Fillet)", "highlight": "Crispy golden fried bhetki fillet rolled around a spicy shrimp, ginger and fresh herb filling for special occasions"},
      {"dish": "Rui Posto (Rohu Fish in Poppy-Seed Gravy) & Rice", "highlight": "Pan-fried rohu steaks simmered in a mild, nutty white poppy-seed and yogurt gravy scented with green chillies"},
      {"dish": "Rui Macher Jhal (Mustard-Tomato Rohu Curry)", "highlight": "Everyday spicy rohu fish curry cooked with freshly ground mustard paste, ripe tomatoes and chopped coriander"},
      {"dish": "Katla Macher Doi Kalia & Steamed Gobindobhog Rice", "highlight": "Rich yogurt-and-cashew spiced catla steaks infused with whole green cardamom, cinnamon, cloves and ghee"},
      {"dish": "Aar Macher Jhol (River Catfish & Potato Curry)", "highlight": "Meaty, boneless-feel river catfish simmered in a rustic onion-garlic-potato gravy finished with roasted cumin"},
      {"dish": "Chitol Macher Peti Kalia & Ghee Bhat", "highlight": "Tender belly cuts of featherback fish braised in rich festive caramelized onion, ginger and whole garam masala gravy"},
      {"dish": "Magur Macher Jhol (Light Walking-Catfish Stew)", "highlight": "Wholesome, lightly spiced ginger-cumin-raw papaya fish broth prized in Bengali homes for light, nourishing meals"},
      {"dish": "Shol Macher Mulo Diye Jhol (Murrel & Radish Stew)", "highlight": "Winter river murrel cooked with sweet white radish wedges, kalonji tempering and fresh coriander leaves"},
      {"dish": "Bata Macher Shorshe Jhal & Hot Steamed Rice", "highlight": "Crisp fried river bata fish simmered in a sharp yellow-mustard, turmeric and slit green-chilli broth"},
      {"dish": "Topshe Fry (Crispy Mango Fish) & Sharp Kasundi", "highlight": "Whole delicate topshe fish dipped in airy turmeric-besan batter and fried ultra-crisp for festive starters"},
      {"dish": "Kankrar Jhal (Spicy Bengali Crab Curry) & Steamed Rice", "highlight": "Fresh river crabs simmered in fiery onion-garlic-ginger gravy finished with roasted garam masala and mustard oil"},
      {"dish": "Kacha Aam Diye Macher Tok (Tangy Raw Mango Fish)", "highlight": "Sweet-and-sour summer fish broth soured with tart green mango slices and tempered with mustard seeds"},
      {"dish": "Tetul Diye Macher Tok (Tamarind Sour Fish Stew)", "highlight": "Tangy palate-cleansing small-fish stew soured with ripe tamarind pulp and tempered with panch phoron"},
      {"dish": "Shukto Diye Macher Jhol (Bitter-Sweet Fish Stew)", "highlight": "Traditional heritage fish broth cooked with bitter gourd, ridge gourd, raw banana and aromatic radhuni"},
      {"dish": "Niramish Mangsho (No-Onion-Garlic Bengali Mutton)", "highlight": "Temple-style slow-cooked goat meat braised with ginger paste, whisked yogurt, asafoetida and whole garam masala"},
      {"dish": "Kochi Pathar Jhol (Light Sunday Mutton Broth) & Rice", "highlight": "Classic runny Bengali goat curry with large golden potatoes eaten with steaming rice every Sunday afternoon"},
      {"dish": "Keema Matar Ghugni & Hot Puffy Luchi", "highlight": "Spiced minced mutton slow-cooked with dried yellow peas and topped with ginger juliennes, chopped onion and lime"},
      {"dish": "Mutton Kabiraji Cutlet & Onion-Kasundi Salad", "highlight": "Herb-spiced minced mutton cutlet dipped in beaten egg and fried inside a crispy lacy golden egg-net"},
      {"dish": "Mutton Pantheras (Stuffed Crumb-Fried Crepe)", "highlight": "Savory thin pancake stuffed with spicy minced mutton, rolled tight, crumb-coated and fried golden crisp"},
      {"dish": "Chicken Pantheras & Tangy Kasundi Dip", "highlight": "Crispy breadcrumb-coated crepe parcel filled with juicy peppery minced chicken and caramelized onions"},
      {"dish": "Chicken Kabiraji & Crisp Cucumber-Onion Salad", "highlight": "Juicy herb-spiced chicken cutlet wrapped in an airy, crunchy golden fried egg-web"},
      {"dish": "Kolkata Chicken Stew with Poached Egg & Butter Bun", "highlight": "Clear aromatic black-pepper and butter chicken vegetable broth topped with a soft poached egg and toasted bun"},
      {"dish": "Doi Chicken (Bengali Yogurt Chicken Curry) & Paratha", "highlight": "Tender chicken braised in tangy whisked curd, ginger, green chilli, crushed black pepper and whole spices"},
      {"dish": "Kacha Lonka Murgi (Green Chilli Coriander Chicken)", "highlight": "Vibrant green-herb chicken curry blended with fresh coriander, mint leaves, green chillies and yogurt"},
      {"dish": "Aam Kasundi Chicken & Steamed Rice", "highlight": "Tangy mango-mustard marinated chicken simmered into a zesty golden gravy finished with slit green chillies"},
      {"dish": "Posto Chicken (Poppy-Seed Chicken Curry) & Tawa Roti", "highlight": "Creamy white poppy-seed and green-chilli chicken curry finished with a pungent drizzle of raw mustard oil"},
      {"dish": "Peyaj Posto (Caramelized Onion & Poppy Seed Fry)", "highlight": "Sweet sliced onions stir-fried golden with crunchy poppy-seed paste, nigella seeds and slit green chillies"},
      {"dish": "Bori Posto (Lentil Dumplings in Poppy Paste) & Dal", "highlight": "Crisp fried biuli-dal bori tossed in rich creamy poppy-seed and mustard oil paste for a crunchy side dish"},
      {"dish": "Jhinge Posto (Ridge Gourd in Poppy Paste) & Dal-Rice", "highlight": "Soft sweet ridge gourd simmered in nutty white posto paste with kalonji and green chillies"},
      {"dish": "Dherosh Posto (Okra in Poppy-Seed Masala) & Roti", "highlight": "Pan-seared ladyfingers coated in thick spiced poppy-seed and turmeric paste without any sliminess"},
      {"dish": "Begun Posto (Brinjal in Mustard-Poppy Gravy)", "highlight": "Golden pan-fried eggplant slices simmered in a rich poppy-seed and yellow-mustard sauce"},
      {"dish": "Soyabean Posto & Hot Steamed Rice", "highlight": "Juicy protein-rich soya chunks cooked in creamy Bengali poppy-seed and green-chilli gravy"},
      {"dish": "Aloo-Phulkopi-Motor Dalna (Winter Trio Curry)", "highlight": "Golden cauliflower florets, baby potatoes and sweet green peas braised in roasted cumin-garam masala gravy"},
      {"dish": "Aloo-Potol-er Dalna (Pointed Gourd & Potato Curry)", "highlight": "Everyday Bengali comfort curry of golden fried parwal and potatoes simmered in ginger-cumin sauce"},
      {"dish": "Aloo-Dherosh-er Jhol (Light Okra & Potato Stew)", "highlight": "Quick light turmeric-and-kalonji broth with tender okra and potato wedges for an easy weekday lunch"},
      {"dish": "Aloo-Jhinge-Bori-er Jhol & Hot Steamed Rice", "highlight": "Cooling summer ridge-gourd and potato stew studded with crisp sun-dried lentil dumplings"},
      {"dish": "Aloo-Kumro-r Chokka & Soft Tawa Phulka", "highlight": "Sweet-and-savory red pumpkin and potato stir-fry tempered with panch phoron and dried red chillies"},
      {"dish": "Kacha Kolar Dalna (Green Banana & Potato Curry)", "highlight": "Firm raw plantain cubes and potatoes braised in comforting ginger-asafoetida-cumin gravy"},
      {"dish": "Thor Ghonto (Banana Stem Stir-Fry with Coconut)", "highlight": "Finely chopped crunchy banana stem cooked with grated coconut, roasted peanuts and mustard seeds"},
      {"dish": "Mulo Ghonto (Grated Winter Radish Medley) & Rice", "highlight": "Sweet grated white radish simmered with green peas, grated ginger, crisp bori and fresh coriander"},
      {"dish": "Olkopi-r Dalna (Kohlrabi & Potato Curry) & Roti", "highlight": "Tender winter knol-khol cubes braised with baby potatoes in aromatic cumin-garam masala gravy"},
      {"dish": "Sheem Shorshe (Flat Beans in Mustard Sauce) & Rice", "highlight": "Winter hyacinth beans simmered in pungent yellow-mustard and green-chilli paste with mustard oil"},
      {"dish": "Begun Shorshe (Brinjal in Mustard Gravy) & Hot Rice", "highlight": "Pan-seared eggplant halves coated in sharp mustard-turmeric sauce finished with raw mustard oil"},
      {"dish": "Dherosh Shorshe (Mustard-Glazed Okra) & Dal-Rice", "highlight": "Crisp stir-fried okra tossed in tangy mustard paste and slit green chillies in 15 minutes"},
      {"dish": "Chhanar Kofta Kaliya & Saffron Basanti Pulao", "highlight": "Raisin-stuffed homemade paneer dumplings simmered in rich tomato-cashew-cardamom festive gravy"},
      {"dish": "Niramish Aloor Dum (No-Onion-Garlic Baby Potatoes)", "highlight": "Tangy yogurt-and-ginger baby potatoes spiced with roasted cumin, hing and kasuri methi"},
      {"dish": "Bengali-Style Kashmiri Aloor Dum & Hot Luchi", "highlight": "Sweet-spiced baby potatoes simmered in rich ginger-fennel-yogurt-cashew red gravy"},
      {"dish": "Chhanar Dalna with Green Peas & Ghee Bhat", "highlight": "Soft cottage cheese cubes cooked with sweet winter peas in mildly spiced ginger-cumin gravy"},
      {"dish": "Paneer-Koraishutir Dalna & Flaky Tawa Paratha", "highlight": "Golden pan-seared paneer cubes and sweet green peas braised in rich Bengali tomato-garam masala gravy"},
      {"dish": "Doi Potol (Pointed Gourd in Spiced Yogurt Gravy)", "highlight": "Pan-browned parwal simmered in creamy whisked curd, ginger, cashew paste and whole garam masala"},
      {"dish": "Tel Potol (Mustard-Oil Braised Pointed Gourd)", "highlight": "Slow-roasted whole parwal caramelized in mustard oil with kalonji, turmeric and slit green chillies"},
      {"dish": "Begun Basanti (Saffron-Mustard Yogurt Brinjal)", "highlight": "Golden fried eggplant slices draped in sweet-tangy yellow mustard, poppy-seed and yogurt sauce"},
      {"dish": "Begun Bahar (Spiced Coconut-Mustard Brinjal)", "highlight": "Tender brinjal wedges cooked in rich onion-tomato-grated coconut-mustard masala"},
      {"dish": "Lau Ghonto (Bottle Gourd with Milk & Bori)", "highlight": "Delicate shredded bottle gourd simmered with a splash of milk, sugar, pure ghee and fried bori"},
      {"dish": "Lau-er Khosha Bhaja (Crispy Bottle-Gourd Peel Fry)", "highlight": "Zero-waste julienned bottle gourd peels stir-fried crisp with kalonji, poppy seeds and green chilli"},
      {"dish": "Aloo-r Khosha Bhaja (Crispy Potato-Skin Fry) & Dal", "highlight": "Thick potato peels fried crunchy with poppy seeds, nigella seeds and turmeric for a nostalgic side"},
      {"dish": "Kumro Bhaja & Hot Masoor Dal-Bhat", "highlight": "Thick sweet red pumpkin slices pan-fried golden with kalonji and a pinch of sugar"},
      {"dish": "Potol Bhaja & Ghee-Bhat-Dal", "highlight": "Halved pointed gourds marinated in turmeric-salt and pan-fried crisp in mustard oil"},
      {"dish": "Pur Bhora Kakrol (Stuffed Spiny Gourd Fry)", "highlight": "Spiny gourd halves stuffed with spiced coconut-mustard filling, dipped in batter and pan-fried crisp"},
      {"dish": "Uchhe-Aloo Bhaja (Crispy Bitter Gourd & Potato Fry)", "highlight": "Thinly sliced bitter gourd and potatoes fried golden as a classic palate-cleansing Bengali meal starter"},
      {"dish": "Neem Begun (Neem Leaves & Brinjal Stir-Fry)", "highlight": "Crispy tender neem leaves tossed with diced brinjal in mustard oil for a traditional spring starter"},
      {"dish": "Note Shaak Bhaja (Green Amaranth Stir-Fry) & Rice", "highlight": "Tender green amaranth leaves sautéed quickly with crushed garlic, dried red chilli and fried bori"},
      {"dish": "Hinche Shaak Bhaja (Watercress Stir-Fry) & Dal", "highlight": "Slightly bitter wild marsh greens stir-fried crisp with garlic cloves and pungent mustard oil"},
      {"dish": "Methi Shaak-Aloo Bhaja (Winter Fenugreek & Potato)", "highlight": "Fragrant fresh winter methi leaves tossed with baby potato cubes and kalonji in mustard oil"},
      {"dish": "Sorshe Shaak Bhaja (Mustard Greens Stir-Fry) & Rice", "highlight": "Peppery winter mustard leaves sautéed simply with garlic cloves and slit green chillies"},
      {"dish": "Mulo Shaak Bhaja (Radish Greens Stir-Fry) & Dal-Rice", "highlight": "Finely chopped tender radish leaves stir-fried with crunchy poppy seeds and dried red chilli"},
      {"dish": "Motor Dal (Split Yellow Pea Dal) & Begun Bhaja", "highlight": "Thick comforting mattar dal tempered with panch phoron, grated ginger and green chillies"},
      {"dish": "Khesari Dal-er Bora & Steaming Masoor Dal", "highlight": "Crunchy grass-pea lentil fritters fried golden and served alongside hot red-lentil soup"},
      {"dish": "Chhanar Bora (Sweet-Savory Cottage Cheese Fritters)", "highlight": "Soft golden paneer patties seasoned with grated ginger, roasted cumin and a hint of sugar"},
      {"dish": "Dalpuri & Nigella-Spiced Aloor Torkari", "highlight": "Spiced chana-dal stuffed flaky pooris served with runny nigella-spiced white potato curry"},
      {"dish": "Koraishutir Paratha & Tangy Doi-Aloo", "highlight": "Whole-wheat flatbreads stuffed with spiced green-pea mash and pan-roasted golden in ghee"},
      {"dish": "Chhatur Paratha (Roasted Gram-Flour Stuffed Paratha)", "highlight": "Hearty sattu-stuffed paratha seasoned with nigella seeds, mango pickle masala and green chilli"},
      {"dish": "Mulo-r Paratha (Spiced Winter Radish Paratha) & Curd", "highlight": "Flaky pan-roasted paratha stuffed with squeezed grated winter radish, ginger and coriander"},
      {"dish": "Bhoger Khichuri & Five-Spice Labra", "highlight": "Sacred roasted moong-gobindobhog khichuri paired with slow-cooked panch-phoron mixed vegetables"},
      {"dish": "Sabudana Khichuri (Tapioca Pearl Pilaf) & Curd", "highlight": "Fluffy soaked sago pearls tossed with roasted peanuts, diced potatoes, curry leaves and ghee"},
      {"dish": "Ghee Bhat & Masala Egg-Potato Omelette", "highlight": "Steaming aromatic gobindobhog rice tossed with pure ghee, whole garam masala and a fluffy omelette"},
      {"dish": "Panta Bhat, Aloo Seddho & Dim Bhaja", "highlight": "Cooling fermented overnight rice served with mustard-oil mashed potatoes, raw onion and fried egg"},
      {"dish": "Fena Bhat (Starchy Comfort Rice) with Ghee & Boiled Egg", "highlight": "Soft, comforting gruel-style gobindobhog rice mashed with butter, boiled potato and soft-boiled egg"},
      {"dish": "Kancha Aam-er Chutney (Sweet-Tangy Raw Mango Chutney)", "highlight": "Translucent green mango slices simmered in sugar-panch phoron syrup to end a Bengali meal"},
      {"dish": "Tomato-Khejur-Amsotto Chutney (Wedding-Style Chutney)", "highlight": "Rich sweet-and-tangy ripe tomato chutney studded with dates, golden raisins and mango leather"},
      {"dish": "Anarosher Chutney (Spiced Pineapple Chutney)", "highlight": "Juicy grated pineapple simmered with mustard seeds, dried red chilli and golden raisins"},
      {"dish": "Plastic Chutney (Translucent Raw Papaya Chutney)", "highlight": "Paper-thin raw papaya slices cooked in sparkling lemon-sugar syrup with cashews and raisins"},
      {"dish": "Tetuler Chutney (Sweet-Sour Tamarind Pulp Chutney)", "highlight": "Thick tangy tamarind sauce tempered with panch phoron and melted date-palm jaggery"},
      {"dish": "Gokul Pithe (Khoya-Coconut Fried Dumplings in Syrup)", "highlight": "Crisp batter-fried coconut-kheer discs soaked in warm cardamom-date-palm jaggery syrup"},
      {"dish": "Dudh Puli (Stuffed Rice Dumplings in Sweet Milk)", "highlight": "Half-moon rice-flour dumplings filled with coconut-gur and simmered in cardamom-thickened milk"},
      {"dish": "Bhapa Pitha (Steamed Coconut-Jaggery Rice Cake)", "highlight": "Fluffy steamed rice-flour winter cake layered with fresh grated coconut and melted nolen gur"},
      {"dish": "Chitoi Pitha & Liquid Nolen Gur (Skillet Pancakes)", "highlight": "Spongy clay-pan rice crepes dipped into aromatic liquid winter date-palm jaggery"},
      {"dish": "Malpoa (Fennel-Scented Fried Sweet Pancakes)", "highlight": "Crisp-edged milk-and-flour pancakes infused with fennel seeds and soaked in saffron-cardamom syrup"},
      {"dish": "Labanga Latika (Clove-Sealed Khoya Pastry)", "highlight": "Flaky syrup-dipped pastry parcel stuffed with spiced khoya and coconut, sealed with a whole clove"},
      {"dish": "Narkel Naru & Til-er Naru (Coconut & Sesame Laddoos)", "highlight": "Classic homemade Bengali festive sweets bound with caramelized date-palm jaggery"},
      {"dish": "Chhanar Jilipi & Thickened Rabri", "highlight": "Dark caramelized paneer pretzels soaked in cardamom syrup and served with chilled saffron rabri"},
  ]

  return dishes[now_ist.timetuple().tm_yday % len(dishes)]


def get_daily_bedtime_remedy(now_ist: datetime) -> dict:
  """14-day rotating Indian bedtime home remedies so ginger-honey tea & eucalyptus steam never repeat."""
  remedies = [
      {"pair": "Roasted Ajwain-Saunf Warm Water & Warm Mustard-Oil Foot Rub", "benefit": "Calms late-night acidity, bloating and chilly feet before sleep"},
      {"pair": "Haldi-Black Pepper-Nutmeg Warm Milk & Palm-Warming Eye Rest", "benefit": "Eases winter throat scratchiness and relieves late-night screen eye strain"},
      {"pair": "Mulethi (Licorice) Cinnamon Infusion & 4-7-8 Slow Breathing", "benefit": "Soothes dry winter cough and quiets a racing mind before bed"},
      {"pair": "Jeera-Coriander-Ginger Digestion Tea & Warm Salt-Water Gargle", "benefit": "Settles heavy late dinners and clears early morning throat tickle"},
      {"pair": "Cardamom (Elaichi) Warm Milk & Clove-Tulsi Steam", "benefit": "Opens stuffy winter sinuses and promotes deeper uninterrupted rest"},
      {"pair": "Chamomile-Tulsi Herbal Steep & Warm Sesame-Oil Temple Massage", "benefit": "Eases work-day headaches and screen-induced brow tension"},
      {"pair": "Roasted Fennel (Mouri) & Mishri Chew + Lukewarm Ginger Water", "benefit": "Freshens digestion after spicy dinner without keeping you awake"},
      {"pair": "Jaggery (Nolen Gur) & Black Pepper Drop + Warm Sock Foot Wrap", "benefit": "Traditional Bengal winter warmth for mild throat irritation and cold toes"},
      {"pair": "Cinnamon-Clove Honey Spoon & Cool Rose-Water Cotton Eye Pads", "benefit": "Soothes dry winter air throat while cooling tired laptop eyes"},
      {"pair": "Ashwagandha-Cardamom Warm Milk & Neck-Shoulder Roll Stretch", "benefit": "Releases desk stiffness and helps night owls unwind naturally"},
      {"pair": "Tulsi-Black Pepper Kadha (Light) & Ghee Dab on Soles of Feet", "benefit": "Classic grandma winter immunity support and deep calming warmth"},
      {"pair": "Warm Lemon-Ajwain Sip & Diluted Lavender/Eucalyptus Pillow Mist", "benefit": "Clears sluggish digestion and eases mild night-time congestion"},
      {"pair": "Saffron (Kesar) Almond Warm Milk & 2-Minute Digital Screen Cutoff", "benefit": "Calms winter restlessness and supports overnight skin and sleep recovery"},
      {"pair": "Dry-Roasted Carom (Ajwain) Potli Inhalation & Warm Ginger-Basil Tea", "benefit": "Clears foggy winter nose blockages gently before hitting the pillow"},
      {"pair": "Warm Jeera-Black Salt Digestion Water & 3-Minute Ankle-Calf Stretch", "benefit": "Settles late biryani/takeout heaviness and relieves tired commuter legs before bed"},
      {"pair": "20-20-20 Cold Spoon Eye De-Puff & Warm Chamomile-Honey Steep", "benefit": "Cools late-night laptop/phone eye burn and eases mental overdrive"},
      {"pair": "Warm Betel-Leaf (Paan Pata) & Honey Throat Sip + Nasal Steam", "benefit": "Traditional Bengal relief for Kolkata bike/metro dust throat irritation"},
      {"pair": "Roasted Dhania (Coriander Seed) Steep & Warm Oil Shoulder Rub", "benefit": "Cools late-night acid reflux while releasing tight desk shoulders"},
      {"pair": "Warm Hing (Asafoetida) Pinch in Lukewarm Water & Left-Side Sleep Tip", "benefit": "Fast Indian home comfort for midnight gas and bloated stomach"},
      {"pair": "Mint-Fennel (Pudina-Mouri) Warm Tea & 5-Minute Box Breathing", "benefit": "Settles spicy late dinners and slows a racing mind after late shifts"},
      {"pair": "Warm Turmeric-Salt Throat Gargle & Hand-Warmth Forehead Press", "benefit": "Soothes early weather-change sore throat and evening tension headaches"},
      {"pair": "Soaked Raisin (Kishmish) Water Prep for Morning & Warm Clove Sip", "benefit": "Warms chilly nights while setting up gentle digestion for tomorrow morning"},
      {"pair": "Warm Poppy-Seed (Posto) Almond Milk & Phone-Out-of-Reach Rule", "benefit": "Classic Bengali cooling bedtime sip to trigger deeper, calmer sleep"},
      {"pair": "Warm Ginger-Cinnamon-Tulsi Steep & 2-Minute Seated Spine Twist", "benefit": "Unwinds stiff lower back after long desk hours and warms winter chills"},
  ]
  return remedies[now_ist.timetuple().tm_yday % len(remedies)]


def get_daily_global_guests(now_ist: datetime, show_type: str) -> dict:
  """Rotates all-female global friends living in/visiting India across Asia, Europe, Africa, Oceania & Americas."""
  pink_guests = [
      {"name": "MINJI", "voice_accent": "KOREA", "origin": "Seoul, South Korea", "backstory": "Korean UX designer living in Kolkata for 8 months who adapted her Seoul glow routine for Bengal weather", "ritual_hint": "Korean fermented rice & green-tea barrier layering"},
      {"name": "CAMILLE", "voice_accent": "FRANCE", "origin": "Lyon, France", "backstory": "French pastry & art student staying in India this winter who swears by minimalist pharmacy skincare", "ritual_hint": "French 2-step thermal mist & cold-cream barrier ritual"},
      {"name": "YUKI", "voice_accent": "JAPAN", "origin": "Kyoto, Japan", "backstory": "Japanese textile designer working with Bengal weavers who shares her grandmother's Kyoto ritual", "ritual_hint": "Kyoto diluted fermented rice-water & camellia oil glow"},
      {"name": "AMARA", "voice_accent": "NIGERIA", "origin": "Lagos, Nigeria", "backstory": "Nigerian tech consultant living in Bengaluru & visiting Kolkata who loves raw botanical skincare", "ritual_hint": "West African unrefined shea-butter & black-soap winter glow"},
      {"name": "MEI", "voice_accent": "SINGAPORE", "origin": "Singapore", "backstory": "Singaporean food writer living in India who knows every humidity-proof Asian glow trick", "ritual_hint": "Singapore pearl-barley & aloe cooling skin-plumping routine"},
      {"name": "SOPHIE", "voice_accent": "UK", "origin": "London, UK", "backstory": "British-born designer visiting family in Kolkata who brings cold-weather lip & skin rescue habits", "ritual_hint": "London oat-milk cleanse & rosehip winter skin rescue"},
      {"name": "ZURI", "voice_accent": "KENYA", "origin": "Nairobi, Kenya", "backstory": "Kenyan wildlife photographer based in India who swears by natural baobab and honey hydration", "ritual_hint": "East African baobab-oil & raw honey wind-burn glow mask"},
      {"name": "CHLOE", "voice_accent": "AUSTRALIA", "origin": "Melbourne, Australia", "backstory": "Australian surfer-turned-remote-worker living in Goa & Kolkata who obsesses over gentle SPF glow", "ritual_hint": "Australian non-chalky SPF layering & kakadu-plum Vitamin C glow"},
      {"name": "EMILY", "voice_accent": "IRELAND", "origin": "Dublin, Ireland", "backstory": "Irish literature researcher staying in Kolkata who shares gentle winter wind-protection skincare", "ritual_hint": "Irish seaweed-gel & chamomile soothing redness routine"},
      {"name": "CLARA", "voice_accent": "PHILIPPINES", "origin": "Manila, Philippines", "backstory": "Filipino hospitality manager living in India who mastered tropical-to-winter dewy skin", "ritual_hint": "Filipino calamansi-diluted brightening & virgin coconut seal"},
  ]
  owls_anime_guests = [
      {"name": "YUKI", "voice_accent": "JAPAN", "origin": "Tokyo, Japan", "role": "Japanese anime superfan living in India who drops in on Segment #1 (Anime) to rate sub vs. Hindi dub"},
      {"name": "HANA", "voice_accent": "HONG_KONG", "origin": "Hong Kong", "role": "Hong Kong cinema & anime buff living in India who joins Segment #1 (Anime) with sharp /10 takes"},
      {"name": "MINJI", "voice_accent": "KOREA", "origin": "Seoul, South Korea", "role": "Korean K-drama & anime binge-watcher living in India who joins Segment #1 with honest /10 banter"},
      {"name": "MEI", "voice_accent": "SINGAPORE", "origin": "Singapore", "role": "Singaporean animation artist visiting Kolkata who joins Segment #1 (Anime) to spotlight sleeper hits"},
  ]
  owls_lifestyle_guests = [
      {"name": "EMILY", "voice_accent": "IRELAND", "origin": "Dublin, Ireland", "role": "Irish backpacker currently exploring India who joins Segment #3 (Travel) with honest route & cafe tips"},
      {"name": "CHLOE", "voice_accent": "AUSTRALIA", "origin": "Sydney, Australia", "role": "Australian solo traveler touring the Himalayas & Bengal who joins Segment #3 (Travel)"},
      {"name": "LEAH", "voice_accent": "SOUTH_AFRICA", "origin": "Cape Town, South Africa", "role": "South African travel blogger living in India who joins Segment #3 (Travel) with road-trip stories"},
      {"name": "ELENA", "voice_accent": "GERMANY", "origin": "Munich, Germany", "role": "German mountain-lover working in India who joins Segment #3 (Travel) to rave about offbeat Indian hills"},
      {"name": "MOLLY", "voice_accent": "NEW_ZEALAND", "origin": "Auckland, New Zealand", "role": "Kiwi traveler living in India who joins Segment #3 (Travel) with budget homestay advice"},
      {"name": "MAYA", "voice_accent": "CANADA", "origin": "Toronto, Canada", "role": "Canadian-Indian travel vlogger visiting Kolkata who joins Segment #3 (Travel)"},
  ]
  d = now_ist.timetuple().tm_yday
  pink_pick = pink_guests[d % len(pink_guests)]
  if show_type == "PINK_BULLETIN":
    return {"global_beauty_guest": pink_pick}

  # Owl's Box strictly has NO international guests — 4 tired after-work friends + optional DIDI for bedtime comfort
  return {
      "remedy_elder": {"name": "DIDI", "voice_accent": "ELDER_INDIA", "role": "Warm elder voice sharing bedtime comfort when needed"},
  }


def get_daily_story_situation(now_ist: datetime, show_type: str) -> dict:
  """Deterministic zero-repeat story-builder situations matched to day-of-year & weekday."""
  pink_situations = [
      {"title": "Cousin's Biye Bari in 3 Days", "setup": "Sohini is panicking because their cousin's winter wedding is in 3 days—her skin feels tight, her cupboard feels empty, and banquet photos always wash her out."},
      {"title": "Office Annual Party This Friday", "setup": "Sohini has her office annual party coming up and wants a polished glow and effortless Indo-western look without spending a fortune."},
      {"title": "School Friends Reunion After 5 Years", "setup": "Their nursery-to-school gang is finally meeting after 5 years, and Sohini wants to walk in looking fresh, rested, and effortlessly put together."},
      {"title": "First Solo Work Trip Packing", "setup": "Sohini is packing one cabin bag for a 3-day work trip and needs weather-proof skin, mix-and-match Indian wear, and quick solo-photo tricks."},
      {"title": "Sunday Winter Family Picnic", "setup": "The whole family planned a crisp winter day-out picnic—Sohini wants sun-safe glow, comfy stylish ethnic wear, and candid outdoor photos."},
      {"title": "Best Friend's Housewarming Invite", "setup": "Their childhood friend just bought a new flat and invited everyone over—Sohini wants warm festive glow and a comfortable, photogenic outfit."},
      {"title": "New Job First-Week Wardrobe & Glow", "setup": "Sohini is prepping for a big new week at work and wants a 30-second morning skin routine plus smart kurtis and sarees that look sharp all day."},
      {"title": "Cousin Visiting Kolkata From Abroad", "setup": "Their NRI cousin is flying in for a week of adda and dinners—Nandini and Sohini are planning their glow-up, outfits, and late-night binge list."},
      {"title": "College Fest & Farewell Prep", "setup": "Sohini is helping her younger cousin prep for a winter farewell—sharing budget-friendly skincare, bold color combos, and camera-angle tricks."},
      {"title": "Weekend Heritage Cafe & Photoshoot", "setup": "The two sisters planned a Saturday heritage cafe hop in South Kolkata and want dewy skin, chic handloom fusion, and natural window selfies."},
      {"title": "Post-Exam Glow-Up Reset", "setup": "After exhausting late nights and dull tired skin, Sohini asks Nandini for an instant weekend reset from skincare to cozy binge shows."},
      {"title": "Family Anniversary Dinner Tonight", "setup": "Their parents' anniversary dinner is coming up—Sohini needs a quick glow fix, an elegant saree pairing, and flattering low-light dinner selfies."},
      {"title": "Chilly Afternoon Cupboard Detox", "setup": "Clearing out their winter wardrobe over afternoon snacks turns into discovering hidden ethnic gems, fixing dry skin, and picking a cozy watch."},
      {"title": "Last-Minute Reception Invite Rescue", "setup": "A surprise wedding reception invite just landed in the family WhatsApp group—Nandini helps Sohini pull together skin, outfit, and poses in one go."},
      {"title": "Gariahat & Hatibagan Shopping Haul Trial", "setup": "Back home with bags from Gariahat and Hatibagan, Sohini needs a fast kitchen rescue for dusty tired skin before trying on her new cotton sarees and testing mirror selfies."},
      {"title": "Cousin's Boubhat Evening Prep", "setup": "The day after a late wedding night, Sohini's skin feels dull from heavy makeup—Nandini whips up a gentle Bengali home glow reset and lighter handloom look for the Boubhat."},
      {"title": "Kolkata Book Fair (Boi Mela) Day Out", "setup": "Hours of walking around Boi Mela mean dust, sun, and endless book-stall photos—Sohini wants sweat-proof skincare, breathable ethnic fusion, and effortless candid poses."},
      {"title": "Best Friend's Sangeet & Mehendi Night", "setup": "With a high-energy sangeet night ahead, Sohini wants a natural home-kitchen glow, twirl-friendly Indian wear from her almirah, and blur-free dance-floor photo tips."},
      {"title": "Sudden Kolkata Shower Commute Rescue", "setup": "Caught in unexpected Kolkata drizzle on the way back, Sohini battles frizz and damp dull skin while Nandini plans a quick home reset and crisp evening outfit swap."},
      {"title": "Raiding Ma's Vintage Saree Trunk", "setup": "Opening Ma's old steel trunk uncovers classic Tant, Tussar, and Jamdani sarees—Nandini shows Sohini how to style heritage weaves fresh for modern portraits."},
      {"title": "Big Video-Call Interview Tomorrow", "setup": "Prepping for an important online job interview, Sohini wants fresh camera-ready skin using kitchen staples, sharp solid-color kurtis, and natural window framing."},
      {"title": "Sunday Morning Princep Ghat & Park Street", "setup": "Planning a breezy riverside walk at Princep Ghat followed by Park Street brunch—needs lightweight skin protection, pastel ethnic wear, and golden-hour selfie angles."},
      {"title": "Para Cultural Evening & Recital", "setup": "Getting ready for a neighborhood Rabindra Sangeet and cultural evening at the local auditorium—Sohini wants graceful Bengali styling, subtle glow, and stage-light photo fixes."},
      {"title": "Post-Train Journey Skin Recovery", "setup": "Just stepped off an overnight express train at Howrah feeling dehydrated and rumpled—Nandini guides a 15-minute home skin revival and fresh outfit pick before guests arrive."},
      {"title": "Cousin's Annaprashan Morning Ceremony", "setup": "A bright morning family rice ceremony means harsh courtyard sunlight and non-stop relatives' cameras—Sohini wants cool radiant skin, comfy festive wear, and relaxed poses."},
      {"title": "Terrace Birthday Dinner for Bestie", "setup": "Hosting a fairy-lit Kolkata rooftop birthday dinner for a close friend—the sisters trade kitchen glow shortcuts, bold color-block pairings, and clean night-mode selfie tips."},
      {"title": "Sector V & Metro Week Exhaustion Reset", "setup": "Five days of harsh office AC and Metro dust left Sohini's skin parched—time for a Friday home-remedy spa, effortless weekend ethnic wear, and a comfort binge."},
      {"title": "Indian Museum & Art Gallery Weekend", "setup": "Planning a quiet afternoon at the Indian Museum and Academy of Fine Arts—Sohini wants artsy handloom fusion, bare-skin glow, and aesthetic candid camera angles."},
      {"title": "Festive Family Portrait Day at Home", "setup": "Everyone in the family is finally home together for a proper balcony photo session—prepping quick home face masks, coordinated Indian shades, and flattering group poses."},
      {"title": "Month-End Zero-Cost Glow Challenge", "setup": "Last week before salary day! Sohini challenges Nandini to nail a full skincare fix, almirah outfit remix, and sharp selfies using strictly zero-cost Bengali home staples."},
      {"title": "Cousins Crashing Over for a Sleepover", "setup": "Cousins are piling into their bedroom tonight—the sisters mix homemade kitchen packs, swap dupattas, test cozy indoor selfies, and shortlist women-led shows."},
      {"title": "College Street & North Kolkata Walk", "setup": "Heading out for a nostalgic North Kolkata lanes and Coffee House morning—needs humidity-proof skin care, retro Bengali handloom styling, and vintage-frame selfie tricks."},
      {"title": "Festive Morning Courtyard Puja Prep", "setup": "A bright festive morning calls for classic yellow-and-contrast ethnic combinations, a quick kacha-holud kitchen glow, and sunlit balcony photo angles."},
      {"title": "Rooftop Evening Family Adda", "setup": "A breezy Kolkata terrace get-together with neighbors and cousins—needs wind-proof hair and skin prep, smart dupatta draping, and crisp evening phone portraits."},
      {"title": "Rabindra Sarobar Morning Walk Glow", "setup": "Starting a morning walk routine around the lakes, Sohini wants fast post-sweat home skin care, easy walk-to-errand kurti styling, and fresh no-makeup selfies."},
      {"title": "Dakshinapan Craft Exhibition Hop", "setup": "Heading to a South Kolkata handloom and craft exhibition at Dakshinapan—Sohini wants effortless indie-ethnic styling, light home-prepped glow, and clean mirror shots."},
  ]
  owls_situations = [
      {"title": "Midnight Sudden Weekend-Escape Fever", "setup": "Wide awake past midnight on living-room cushions, Koel suddenly wants to book an impromptu trip while Shreya refuses to budge before picking tonight's thriller."},
      {"title": "Sunday-Night Work Blues Rescue", "setup": "All three friends are dreading Monday morning—so they curl up for comfort OTT picks, sports banter, dream travel spots, and a warm bedtime reset."},
      {"title": "Post-Match Adrenaline Couch Hangout", "setup": "Still buzzing from tonight's sports action, Shreya, Koel, and Mohua refuse to sleep and slide into OTT ratings, road-trip plans, and winter chills."},
      {"title": "Winter Blanket Binge & Snack Night", "setup": "Wrapped in shawls after dinner, the trio debates what deserves an 8+ rating tonight before daydreaming about misty hills and cozy home remedies."},
      {"title": "Long-Weekend Bucket List Session", "setup": "With a weekend right around the corner, Mohua opens a travel list on the couch while Shreya and Koel debate binge-watches and chilly weather."},
      {"title": "Full-Squad Late-Night Living Room Adda", "setup": "All three claim their favorite corners of the living-room cushions tonight, trading bold OTT scores, sports laughs, dream drives, and inspiring stories."},
      {"title": "Breezy Balcony & Night Chill Adda", "setup": "Stepping back inside from a chilly Kolkata balcony, they warm up with honest OTT reviews, travel daydreams, and Didi's bedtime kitchen ritual."},
      {"title": "Post-Wedding Exhausted Decompression", "setup": "Finally out of heavy festive clothes after a long evening out, the three flop onto the sofa for mindless comfort shows, sports updates, and throat care."},
      {"title": "Midweek Burnout Sofa Reset", "setup": "Drained from a chaotic midweek, Koel and Shreya ask Mohua for one killer binge pick, one realistic escape, and a goosebumps comeback story."},
      {"title": "Misty Foggy Night Stuck Indoors", "setup": "Thick winter mist outside cancels late-night plans, turning their living room into a cozy hub of anime ratings, sports talk, and warm remedies."},
      {"title": "Planning a Birthday Surprise Getaway", "setup": "Secretly plotting a quick birthday trip on the couch leads from offbeat travel routes to weather checks, binge-watches, and midnight encouragement."},
      {"title": "Late-Night Cravings & Watchlist Debate", "setup": "Arguing over midnight snacks turns into a full-blown rating war over OTT/anime drops, sports highlights, and tomorrow's weather check."},
      {"title": "Payday Weekend Splurge vs. Save Chat", "setup": "Debating whether to splurge on a quick Indian getaway or stay in for a cozy OTT/anime marathon under blankets."},
      {"title": "Cozy Lamp-Lit Living Room Wind-Down", "setup": "Phones on silent and warm lamps on, the three close friends trade their best entertainment, travel, sports, and real-life grit stories before bed."},
      {"title": "Power-Cut Rooftop Breeze Adda", "setup": "A brief para power cut sends Shreya, Koel, and Mohua onto the breezy rooftop with charged phones, debating top OTT ratings, dream road trips, and sports drama."},
      {"title": "Midnight Muri-Chanachur & Thriller Night", "setup": "Passing around a bowl of spicy muri and chanachur on the floor cushions, the trio argues over which crime thriller deserves a 9/10 before planning a weekend drive."},
      {"title": "Post-Derby Football Fever Living Room", "setup": "Still fired up after a tense Kolkata football night, Koel keeps dissecting goals while Shreya and Mohua steer the adda toward anime, hill trips, and bedtime care."},
      {"title": "Late-Night Rainstorm on the Grille", "setup": "Rain drumming against the Kolkata window grille turns midnight into peak adda—ranking moody web series, trading misty mountain routes, and prepping warm kitchen remedies."},
      {"title": "Insomnia Doom-Scroll Intervention", "setup": "Catching each other endlessly scrolling past midnight, they toss their phones onto the table to swap real OTT gems, sports highlights, travel dreams, and sleep tips."},
      {"title": "Distant Train Horn Travel Daydream", "setup": "Hearing a late-night express train horn sparks a wild debate over the best Indian sleeper-train routes from Howrah and Sealdah, anime to download, and comeback grit."},
      {"title": "Post-Late-Shift Office Rescue", "setup": "Koel just logged off a grueling late shift—Shreya and Mohua rescue her night with sharp 10-point show verdicts, quick sports recaps, and screen-fatigue remedies."},
      {"title": "Month-End Broke Home Theater Night", "setup": "Zero budget left for eating out this week, so the living room turns into a free home theater—hunting hidden YouTube/OTT gems, budget escapes, and kitchen remedies."},
      {"title": "Last-Over Cricket Replay Debate", "setup": "Rewatching tense match highlights on the couch turns into a full breakdown of sports drama, bingeable anime, weather updates, and gritty underdog heroes."},
      {"title": "Imaginary Himalayan Backpack Packing", "setup": "Mohua opens a map of North Bengal and the Himalayas at 11:30 PM, sparking a tug-of-war between mountain treks, coastal drives, and tonight's OTT watchlist."},
      {"title": "Nearby Marriage-Hall Band Keeping Them Up", "setup": "Distant wedding band music from down the lane kills any chance of early sleep, so the trio leans into loud action/comedy ratings, travel chat, and calming remedies."},
      {"title": "Solo-Trip vs. Chaotic Group-Trip Clash", "setup": "Shreya insists solo travel is freeing while Koel votes for chaotic highway road trips—spinning into destination routes, weather checks, OTT picks, and bedtime care."},
      {"title": "Old-School vs. New-Gen Anime Showdown", "setup": "A playful couch argument over classic anime legends versus brand-new seasonal drops kicks off tonight's ratings, sports banter, travel dreams, and comeback tales."},
      {"title": "Post-Feast Heavy Dinner Digestion Adda", "setup": "Stuffed after a massive family dinner, nobody can lie down yet—staying awake with crisp show reviews, road-trip plans, sports scores, and Didi's digestion remedy."},
      {"title": "Friday Midnight No-Alarm Celebration", "setup": "With zero alarms set for tomorrow morning, the trio stretches out on cushions for a double-feature OTT/anime rating war, weekend weather check, and getaway picks."},
      {"title": "Early-Morning Airport Cab Wait-Out", "setup": "Staying awake until a friend's 4 AM Kolkata airport cab turns into an all-night session of thriller reviews, travel hacks, sports thrills, and soothing kitchen sips."},
      {"title": "Waterlogged Weekend Indoor Binge Rescue", "setup": "Wet Kolkata streets ruined outdoor plans, so Shreya, Koel, and Mohua map out the ultimate indoor marathon, dream dry-weather escapes, and cozy remedies."},
      {"title": "Secret College-Gang Reunion Trip Plot", "setup": "Sketching out a surprise reunion getaway on a notepad leads from Kolkata commute math to weather forecasts, sports chatter, and inspiring underdog stories."},
      {"title": "Midnight Biryani-Craving Distraction", "setup": "Trying hard not to order midnight biryani, the three distract themselves with spicy OTT ratings, thrilling match recaps, regional travel spots, and calming remedies."},
      {"title": "Quiet Post-Festival Wind-Down Night", "setup": "After days of noisy crowds and festive chaos, the quiet lamp-lit room feels perfect for sleeper-hit cinema, peaceful offbeat hills, comeback grit, and 12-Rashi peeks."},
      {"title": "Mid-Month Routine Shake-Up Chat", "setup": "Feeling stuck in the same weekday loop, the trio trades goosebumps real-life comeback stories, energizing sports moments, fresh anime gems, and one realistic weekend trip."},
      {"title": "Midnight Kolkata Skyline Reset", "setup": "Watching the quiet city skyline past midnight sparks candid talk on what to binge tonight, where to drive next, tomorrow's weather chill, and peaceful bedtime habits."},
  ]
  evening_moods = {
      0: {"weekday": "Monday", "mood": "Monday 7 PM Commute Exhale — wrapping up a heavy start to the week with clear money moves, quick dinner comfort, and tomorrow's plan."},
      1: {"weekday": "Tuesday", "mood": "Tuesday 7 PM Smart Reset — checking where your money moved today, practical wedding-gold timing, and a stress-free 20-minute dinner."},
      2: {"weekday": "Wednesday", "mood": "Midweek 7 PM Unwind — half the workweek is done; time for quick portfolio clarity, crisp evening weather, and a cozy kitchen shortcut."},
      3: {"weekday": "Thursday", "mood": "Thursday 7 PM Almost-Weekend Buzz — closing the desk, eyeing a 1-hour weekend getaway once mist clears, and lining up Friday's triggers."},
      4: {"weekday": "Friday", "mood": "Friday 7 PM Weekend Mode — closing bell wrapped, wedding/festive gold checked, 1-hour Saturday drive picked, and cozy Friday comfort food."},
      5: {"weekday": "Saturday", "mood": "Saturday 7 PM Family Evening — relaxed weekend check-in on markets/gold, crisp night chill, comforting winter dinner, and Sunday outlook."},
      6: {"weekday": "Sunday", "mood": "Sunday 7 PM Calm Prep — winding down the weekend smoothly with Monday market setups, evening chill care, easy dinner, and tomorrow's watchlist."},
  }
  d = now_ist.timetuple().tm_yday
  if show_type == "PINK_BULLETIN":
    pick_p = dict(pink_situations[d % len(pink_situations)])
    pick_p["room_vibe"] = "Comforting, Intimate and sisterly safe-space closeness between 2 Bengali sisters — tender, private, reassuring, zero-judgment sister talk."
    return pick_p
  if show_type == "OWLS_BOX":
    hostel_situations = [
        {"title": "Lights-Dim Hostel Room Blanket Circle", "setup": "Pushing their hostel beds together under warm fairy lights, kindergarten besties Shreya, Koel, Mohua, Riya, and Puja curl up in blankets for comforting late-night OTT scores, sports laughs, kettle snacks, and bedtime calm."},
        {"title": "Kindergarten Throwback & Midnight Kettle Night", "setup": "Still sharing the same hostel room years after kindergarten, Puja puts the electric kettle on while Shreya, Koel, Mohua, and Riya trade honest movie ratings, sports debates, and comforting sleep rituals."},
        {"title": "Rain on the Hostel Balcony Grille", "setup": "Soft night rain outside their shared hostel window turns bedtime into a relaxing childhood-friends huddle—rating comfort series, debating sports moments, making 5-minute hostel snacks, and winding down peacefully."},
        {"title": "Sunday Night Hostel Reset Together", "setup": "Easing gently into the week ahead from their shared hostel room, the five kindergarten friends trade relaxing watchlist gems, quick comfort bites, tomorrow's weather check, and calm bedtime care."},
        {"title": "Post-Match Hostel Room Buzz to Calm", "setup": "Still smiling from tonight's sports finish inside their shared hostel room, Koel and Puja tease Shreya, Mohua, and Riya before sliding into cozy OTT picks, midnight cravings, and sleep wind-down."},
        {"title": "Hostel Power-Cut Fairy-Light Adda", "setup": "A quiet hostel power dip leaves only battery fairy lights glowing as the five kindergarten roommates sprawl on shared quilts, rating shows, sharing curiosities, and soothing tired eyes before sleep."},
        {"title": "Exam & Work Exhaustion Hostel Decompression", "setup": "After a long draining day, all five kindergarten besties flop onto their hostel beds with phones dimmed—trading easy /10 comfort watches, simple room snacks, and relaxing sleep tips."},
        {"title": "No-Alarm Weekend Hostel Sleepover Vibe", "setup": "With zero morning alarms set in their shared hostel room, Shreya, Koel, Mohua, Riya, and Puja unwind slowly over cinema picks, sports banter, comforting midnight bites, and tomorrow's 12-Rashi peek."},
        {"title": "Chilly Winter Window Hostel Quilt Huddle", "setup": "Pulling extra blankets over their shared hostel beds as the Kolkata night breeze cools down, the five childhood friends swap warm stories, binge verdicts, and relaxing bedtime home remedies."},
        {"title": "Month-End Broke Hostel Home-Theater Night", "setup": "Skipping delivery apps together in their hostel room, the five kindergarten friends turn one laptop into a cozy mini-theater—ranking hidden OTT/anime gems, sharing quick snacks, and resting easy."},
        {"title": "Late-Night Hostel Nostalgia & Watchlist", "setup": "Laughing over a funny memory from kindergarten days inside their shared hostel room sparks a soothing night of movie/anime verdicts, sports talk, weather checks, and peaceful bedtime comfort."},
        {"title": "Quiet Lamp-Lit Hostel Room Wind-Down", "setup": "With desk lamps glowing softly in their shared hostel room, the five lifelong friends ease out of the day with honest entertainment picks, comforting kitchen hacks, and warm good-night wishes."},
    ]
    pick_o = dict(hostel_situations[d % len(hostel_situations)])
    pick_o["room_vibe"] = "Intimate and friendly shared hostel-room closeness among 4-5 lifelong best friends since kindergarten days — unguarded, warm, playful midnight comfort."
    return pick_o
  return evening_moods.get(now_ist.weekday(), evening_moods[4])


def get_day_and_holiday_context(now_ist: datetime, edition_slot: str) -> dict:
  """Explicit Indian public/NSE holiday + weekday/weekend context for Gemini articulation."""
  wd_idx = now_ist.weekday()  # 0=Mon .. 5=Sat, 6=Sun
  wd_name = now_ist.strftime("%A")
  slot_u = (edition_slot or "").upper()
  ymd = now_ist.strftime("%Y-%m-%d")
  md = (now_ist.month, now_ist.day)

  # Fixed + 2026-2027 Indian NSE/BSE & Public Holidays
  nse_holidays_fixed = {
      (1, 26): "Republic Day",
      (8, 15): "Independence Day",
      (10, 2): "Gandhi Jayanti",
      (12, 25): "Christmas",
  }
  nse_holidays_dated = {
      "2026-03-03": "Holi",
      "2026-04-03": "Good Friday",
      "2026-04-14": "Ambedkar Jayanti",
      "2026-05-01": "Maharashtra Day",
      "2026-05-28": "Bakri Id",
      "2026-06-26": "Muharram",
      "2026-09-14": "Ganesh Chaturthi",
      "2026-10-20": "Dussehra",
      "2026-11-10": "Diwali Balipratipada",
      "2026-11-24": "Guru Nanak Jayanti",
      "2027-03-22": "Holi",
      "2027-03-26": "Good Friday",
      "2027-10-10": "Dussehra",
      "2027-10-29": "Diwali",
  }
  pub_holiday_name = nse_holidays_dated.get(ymd) or nse_holidays_fixed.get(md, "")

  if pub_holiday_name:
    holiday_status = "PUBLIC_MARKET_HOLIDAY"
    next_open_lbl = "Monday morning" if wd_idx in (4, 5, 6) else "the next trading morning"
    audience_vibe = (
        f"Today is {pub_holiday_name.upper()} ({wd_name}) — a festive public holiday across India! "
        "Banks, government offices, and markets are closed, and Kolkata is in relaxed holiday/outing mood. "
        "NEVER joke about bosses, managers, or shutting office laptops today!"
    )
    market_open_today = False
    market_instruction = (
        f"NSE, BSE & MCX ARE CLOSED TODAY FOR {pub_holiday_name.upper()}! Present a crisp holiday market recap "
        f"using the previous session's closing levels — explicitly say markets are closed for {pub_holiday_name} "
        f"and track these setups when trading resumes on {next_open_lbl}. NEVER say markets open at 9:15 AM today!"
    )
    return {
        "today_date": f"{now_ist.day} {now_ist.strftime('%B %Y')}",
        "today_weekday": wd_name,
        "holiday_status": holiday_status,
        "public_holiday_name": pub_holiday_name,
        "audience_energy_and_holiday_rule": audience_vibe,
        "nse_market_open_today": market_open_today,
        "market_calendar_rule": market_instruction,
    }

  if wd_idx == 6:
    holiday_status = "FULL_HOLIDAY_SUNDAY"
    audience_vibe = (
        "Today is SUNDAY — generally EVERYONE has a holiday! Lazy morning sleep-in, family adda, slow afternoon, "
        "relaxed outing or sofa time, mild Sunday-night prep for Monday. NEVER joke about bosses, managers, or "
        "shutting office laptops on Sunday!"
    )
    market_open_today = False
    market_instruction = (
        "NSE/BSE STOCK MARKETS ARE CLOSED TODAY (SUNDAY)! Present a full 'Weekend Market Recap & Monday Morning Watchlist' "
        "using Friday's closing levels—say 'When markets reopen Monday morning, keep these setups on your radar.' NEVER pretend markets opened today, and NEVER mention markets outside the MARKETS beat!"
    )
  elif wd_idx == 5:
    holiday_status = "PARTIAL_HOLIDAY_SATURDAY"
    audience_vibe = (
        "Today is SATURDAY — SOME people have a holiday and are sleeping in or planning outings, while OTHERS have "
        "working/half-day Saturdays! Tease playfully about the lucky ones with Saturday off vs. those still stuck at work."
    )
    market_open_today = False
    market_instruction = (
        "NSE/BSE STOCK MARKETS ARE CLOSED TODAY (SATURDAY) AND TOMORROW (SUNDAY)! Present a 'Weekend Market Recap & Monday Watchlist' "
        "based on Friday's close—explicitly say 'Markets are closed for the weekend; track these setups on Monday morning' and "
        "NEVER say 'tomorrow's open' or 'before you shut your laptop' on Saturday!"
    )
  elif wd_idx == 4 and slot_u in ("EVENING", "OWLS_BOX"):
    holiday_status = "FRIDAY_NIGHT_ALMOST_WEEKEND"
    audience_vibe = (
        "Today is FRIDAY — everyone survived a tiring weekday with no holiday, and now the weekend is finally starting! "
        "Playful relief about escaping the boss/office and debating Saturday plans."
    )
    market_open_today = True
    market_instruction = (
        "Today is Friday evening—markets just closed for the weekend (Saturday & Sunday CLOSED). "
        "Frame all Buy/Avoid stock setups explicitly for MONDAY MORNING's open, NOT tomorrow!"
    )
  else:
    holiday_status = "WORKING_WEEKDAY_NO_HOLIDAY"
    audience_vibe = (
        f"Today is {wd_name.upper()} — a full working weekday where NO ONE has a holiday and everyone is tired from "
        "commutes, traffic, classes, or office work! Lean into relatable everyday banter ('How was your boss today?', "
        "'Did your manager leave early?', 'Survived the Metro rush?')."
    )
    market_open_today = True
    is_pre_open = (now_ist.hour < 9) or (now_ist.hour == 9 and now_ist.minute < 15)
    is_live_session = (not is_pre_open) and (now_ist.hour < 15 or (now_ist.hour == 15 and now_ist.minute < 30))
    if is_pre_open:
      market_instruction = (
          "NSE/BSE markets OPEN AT 9:15 AM IST (PRE-OPEN RIGHT NOW)! Say 'Ahead of the 9:15 AM opening bell, "
          "Nifty starts from its previous close of...' — NEVER say 'Nifty opens active' before 9:15 AM!"
      )
    elif slot_u == "MORNING" and is_live_session:
      market_instruction = (
          "NSE/BSE markets are LIVE right now (past 9:15 AM IST)! Say 'In morning Dalal Street trade, "
          "Nifty sits near...' — NEVER say 'Ahead of the 9:15 AM opening bell' after 9:15 AM!"
      )
    elif slot_u == "EVENING":
      market_instruction = (
          "NSE/BSE markets CLOSED at 3:30 PM IST today. Present today's closing levels + tomorrow morning's Buy-on-Dips and Sell/Avoid setups."
      )
    else:
      market_instruction = (
          "NSE/BSE markets are ACTIVE today. Give live index intro + explicit Buy-on-Dips and Sell/Avoid setups."
      )

  return {
      "today_date": f"{now_ist.day} {now_ist.strftime('%B %Y')}",
      "today_weekday": wd_name,
      "holiday_status": holiday_status,
      "audience_energy_and_holiday_rule": audience_vibe,
      "nse_market_open_today": market_open_today,
      "market_calendar_rule": market_instruction,
  }


RASHI_PATTERNS: list[tuple[str, str]] = [
    ("Mesh (Aries)", r"\b(mesh|aries)\b"),
    ("Brisha (Taurus)", r"\b(brisha|vrishabha|vrishab|taurus)\b"),
    ("Mithun (Gemini)", r"\b(mithun|gemini)\b"),
    ("Karkat (Cancer)", r"\b(karkat|kark|cancer)\b"),
    ("Singha (Leo)", r"\b(singha|singh|leo)\b"),
    ("Kanya (Virgo)", r"\b(kanya|virgo)\b"),
    ("Tula (Libra)", r"\b(tula|libra)\b"),
    ("Vrishchik (Scorpio)", r"\b(vrishchik|vrishchika|scorpio)\b"),
    ("Dhanu (Sagittarius)", r"\b(dhanu|dhunu|sagittarius)\b"),
    ("Makar (Capricorn)", r"\b(makar|makara|capricorn)\b"),
    ("Kumbha (Aquarius)", r"\b(kumbha|kumbh|aquarius)\b"),
    ("Meen (Pisces)", r"\b(meen|meena|pisces)\b"),
]


def find_missing_rashis(segments: List[dict]) -> List[str]:
  """Returns any missing signs OR flags an empty/bare-list Astrology beat lacking real per-sign predictions."""
  astro_chunks = []
  for seg in segments:
    seg_reg = str(seg.get("region", "")).upper()
    for b in seg.get("beats") or []:
      b_reg = str(b.get("beat_region") or seg_reg).upper()
      b_cat = str(b.get("beat_category") or seg.get("category", "")).upper()
      b_meta = f"{b.get('screen_tag', '')} {b.get('hero_stat', '')} {b.get('screen_headline', '')}".upper()
      lines = [str(t.get("line") or "").strip() for t in (b.get("dialogue_turns") or []) if str(t.get("line") or "").strip()]
      b_text = " ".join(lines) if lines else str(b.get("narration") or "")
      rashi_hits_in_beat = sum(1 for _, pat in RASHI_PATTERNS if re.search(pat, b_text, re.I))
      if (
          "ASTROLOGY" in b_reg
          or "RASHI" in b_cat
          or any(k in b_meta for k in ("RASHI", "ZODIAC", "ASTROLOGY"))
          or rashi_hits_in_beat >= 2
      ):
        astro_chunks.append(b_text)
  blob = " ".join(astro_chunks).strip()
  if not blob:
    return ["ASTROLOGY_BEAT_MISSING"]
  missing = [name for name, pat in RASHI_PATTERNS if not re.search(pat, blob, re.I)]
  if missing:
    return missing
  # Block bare comma-separated name dumps with zero actual predictions (e.g. "Mesh, Brisha, Mithun, Karkat...")
  if re.search(r"\b(?:mesh|aries)\s*,\s*(?:brisha|vrishabha|taurus)\s*,\s*(?:mithun|gemini)\b", blob, re.I):
    return ["BARE_RASHI_NAME_LIST_NO_PREDICTIONS"]
  if len(blob.split()) < 72:
    return ["RASHI_PREDICTIONS_TOO_SHORT"]
  return []


def sanitize_package_hygiene(package_data: dict, live_grounding_data: dict, edition_slot: str):
  """Deterministic guardrails: strips redundant prefixes, engagement bait, prompt leaks & syncs Market/Bullion widgets."""
  # 1. Strip redundant header prefix (e.g. 'MORNING BRIEFING: ...')
  bt = str(package_data.get("bulletin_title") or "").strip()
  bt = re.sub(r"^(?:MORNING|EVENING|NIGHTLY|AFTERNOON)\s+(?:BRIEFING|EDITION|NEWS|BULLETIN)\s*[:|\-–—]\s*", "", bt, flags=re.I).strip()
  if bt:
    package_data["bulletin_title"] = re.sub(r"\b(AI(?:\s+POLICE)?)\s+FIRES\b", r"\1 FIRS", bt, flags=re.I)
  if package_data.get("lead_boom_catchphrase"):
    package_data["lead_boom_catchphrase"] = re.sub(
        r"\b(AI(?:\s+POLICE)?)\s+FIRES\b", r"\1 FIRS", str(package_data["lead_boom_catchphrase"]), flags=re.I
    )

  # 2. Prevent intro_beat (Turn 0 OR last turn) from repeating Story #1 Beat 1's opening sentence verbatim
  intro = package_data.get("intro_beat") or {}
  stories = package_data.get("top_stories") or []
  if intro and stories and stories[0].get("beats"):
    st1_turns = stories[0]["beats"][0].get("dialogue_turns") or []
    st1_narr = str(st1_turns[0].get("line") if st1_turns else stories[0]["beats"][0].get("narration") or "").strip()
    st1_first = re.split(r"(?<=[.!?])\s+", st1_narr)[0] if st1_narr else ""
    if st1_first and intro.get("dialogue_turns"):
      # Protect Story #1's crafted Mattress-Rule hook — NEVER overwrite Story #1 Turn 0 with generic filler!
      if len(intro["dialogue_turns"]) >= 2:
        last_ln = str(intro["dialogue_turns"][-1].get("line") or "").strip()
        if last_ln and headlines_match(last_ln, st1_first, threshold=0.65):
          intro["dialogue_turns"][-1]["line"] = "Let's unpack every detail, starting right now."
          intro["narration"] = " ".join(str(t.get("line") or "").strip() for t in intro["dialogue_turns"])

  # 3. Clean leaked internal prompt words, 'chai' clichés & ALL Meta engagement bait across beats + outro tag
  banned_chip_re = re.compile(
      r"\b(NO\s+GENDER\s+FILTERS?|GENDER[\s-]+NEUTRAL|VOTE\s+IN\s+COMMENTS?|VOTE\s+NOW|CAST\s+YOUR\s+VOTE|DROP\s+A\s+COMMENT|COMMENT\s+BELOW)\b",
      re.I,
  )
  bait_speech_re = re.compile(
      r"\b(tell\s+us\s+your\s+thoughts\s+in\s+the\s+comments(?:\s+below)?|cast\s+your\s+vote\s+in\s+(?:our\s+)?comments|"
      r"vote\s+in\s+(?:our\s+|the\s+)?comments(?:\s+below)?|drop\s+a\s+comment(?:\s+below)?|"
      r"in\s+the\s+comments\s+below|comment\s+below|vote\s+now)\b",
      re.I,
  )
  chai_re = re.compile(r"\b(a\s+warm\s+cup\s+of\s+chai|warm\s+cup\s+of\s+chai|cup\s+of\s+chai|over\s+chai)\b", re.I)

  outro = package_data.get("outro_beat")
  if isinstance(outro, dict):
    outro["screen_tag"] = "OUTRO • THE AI NEWSROOM"
    if str(edition_slot).upper() == "OWLS_BOX":
      outro["bgm_mood"] = "AMBIENT_NIGHT"
      outro_narr = str(outro.get("narration") or "")
      has_ab = len(outro.get("screen_bullets") or []) >= 2 and str(outro["screen_bullets"][0]).upper().startswith("A:")
      if "?" not in outro_narr and not has_ab:
        outro["screen_bullets"] = ["GOOD NIGHT", "SPREAD LOVE"]

  if package_data.get("lead_teaser_summary") and chai_re.search(package_data["lead_teaser_summary"]):
    package_data["lead_teaser_summary"] = chai_re.sub("a cozy night in", package_data["lead_teaser_summary"])

  _wb_story_fix_re = re.compile(
      r"\b(r\.?\s*g\.?\s*kar|kolkata|west\s+bengal|howrah|salt\s+lake|new\s+town|behala|brigade\s+parade|"
      r"barrackpore|asansol|durgapur|siliguri|darjeeling|malda|birbhum|murshidabad|suvendu\s+adhikari|mamata\s+banerjee)\b",
      re.I,
  )
  pkg_has_vande = bool(re.search(r"\b(?:vande|bande)\s+mataram\b", json.dumps(package_data, ensure_ascii=False), re.I))

  all_beats = [b for b in [intro, outro] if isinstance(b, dict)]
  total_segs_hyg = len(stories)
  for st in stories:
    s_rk = int(st.get("story_rank", 0) or 0)
    st_reg_u = str(st.get("region") or "").upper()
    if st_reg_u == "WORLD":
      st_head_blob = " ".join([
          str(st.get("category_slug") or ""),
          str(st.get("source_name") or ""),
          str(((st.get("beats") or [{}])[0]).get("screen_headline") or ""),
          str(((st.get("beats") or [{}])[0]).get("narration") or "")[:220],
      ])
      if _wb_story_fix_re.search(st_head_blob):
        st["region"] = "WEST_BENGAL"
        for b_fix in (st.get("beats") or []):
          if b_fix.get("screen_tag"):
            b_fix["screen_tag"] = re.sub(r"^\s*WORLD\b", "WEST BENGAL", str(b_fix["screen_tag"]), flags=re.I)
    for b_st in (st.get("beats") or []):
      if total_segs_hyg and s_rk and b_st.get("screen_tag"):
        b_st["screen_tag"] = re.sub(
            r"\b\d+\s+OF\s+\d+\b",
            f"{s_rk} OF {total_segs_hyg}",
            str(b_st["screen_tag"]),
            flags=re.I,
        )
    all_beats.extend(st.get("beats") or [])
  if isinstance(intro, dict) and total_segs_hyg and intro.get("screen_tag"):
    intro["screen_tag"] = re.sub(
        r"\b(\d+)\s+OF\s+\d+\b",
        rf"\1 OF {total_segs_hyg}",
        str(intro["screen_tag"]),
        flags=re.I,
    )

  for b in all_beats:
    hs = str(b.get("hero_stat") or "").strip()
    if banned_chip_re.search(hs):
      b["hero_stat"] = "YOUR VOICE MATTERS" if ("VOTE" in hs.upper() or "COMMENT" in hs.upper()) else "ALL-NIGHT ADDA"
    clean_chips = []
    for ch in b.get("screen_bullets") or []:
      ch_s = str(ch).strip()
      if banned_chip_re.search(ch_s):
        ch_s = "ALL-NIGHT ADDA" if "GENDER" in ch_s.upper() else "YOUR VIEW"
      if ch_s:
        clean_chips.append(ch_s)
    b["screen_bullets"] = clean_chips
    def _clean_screen_text(txt: str, all_caps_field: bool = True) -> str:
      s = re.sub(r"\s+", " ", str(txt or "")).strip()
      # Remove accidental consecutive duplicate words (e.g. 'THE THE', 'BEAUTY BEAUTY') while preserving 'Dum Dum'
      s = re.sub(r"\b(?!dum\b)([A-Za-z]{2,})\s+\1\b", r"\1", s, flags=re.I)
      # Fix missing space after comma/colon/semicolon when followed by letters (e.g. 'A:BAN' -> 'A: BAN')
      s = re.sub(r"([,:;])([A-Za-z])", r"\1 \2", s)
      # Common proper-noun / LLM slip corrections caught in audits
      hc_rep = "HIGH COURT" if all_caps_field else "High Court"
      sc_rep = "SUPREME COURT" if all_caps_field else "Supreme Court"
      ec_rep = "ELECTION COMMISSION" if all_caps_field else "Election Commission"
      typo_fixes = (
          (r"\bSFAVOURITE\b", "FAVOURITE"),
          (r"\bMOLWOOD\b", "MOLLYWOOD"),
          (r"\bKALIACHAH\b", "KALIACHAK"),
          (r"\bLCKED\b", "LOCKED"),
          (r"\b(AI(?:\s+POLICE)?)\s+FIRES\b", r"\1 FIRS"),
          (r"\bDum\s+(?:and|&)\s+Salt\s+Lake\b", "Dum Dum & Salt Lake"),
          (r"\bDum\s+Salt\s+Lake\b", "Dum Dum & Salt Lake"),
          (r"\bBardwan\s+Memo\b", "Bardhaman MEMU"),
          (r"\b(\d+(?:\.\d+)?°C?)\s+DUM\b(?!\s+DUM)", r"\1 DUM DUM"),
          (r"^\s*DUM\s*:", "DUM DUM:"),
          (r"\balipore\b", "Alipore"),
          (r"\bbehala\b", "Behala"),
          (r"\bdum\s+dum\b", "Dum Dum"),
          (r"\bsalt\s+lake\b", "Salt Lake"),
          (r"\bBHARTIARTL\b", "Bharti Airtel"),
          (r"\bSBIN\b", "SBI"),
          (r"\bINDIAN FASHIONS\b", "INDIAN FASHION"),
          (r"\bRETRY ANIME\b", "REWATCH ANIME"),
          (r"\bMASH\s*,\s*BRISHA\b", "MESH, BRISHA"),
          (r"\bSuvendu\s+Adhari\b", "Suvendu Adhikari"),
          (r"\bFORTY[\s-]+FIVE\s+DEGREE\b", "45°"),
          (r"\bB\s+S\s+F\b", "BSF"),
          (r"\bN\s+D\s+R\s+F\b", "NDRF"),
          (r"\bC\s+B\s+I\b", "CBI"),
      )
      for pat, rep in typo_fixes:
        s = re.sub(pat, rep, s, flags=re.I)
      for c_pat, c_rep in (
          (r"(?<!\.)\bHC\b", hc_rep),
          (r"(?<!\.)\bSC\b(?!\s*(?:/\s*ST\b|(?:Braga|Freiburg|Heerenveen|East\s+Bengal|Delhi|Paderborn|Internacional|Corinthians|Goa|Kerala)\b))", sc_rep),
          (r"(?<!\.)\bEC\b(?!\s+(?:B|U|O)\b)", ec_rep),
      ):
        s = re.sub(c_pat, c_rep, s)
      s = re.sub(r"((?:₹|Rs\.?)\s*\d[\d,]*)\.0\b", r"\1", s)
      return s

    if b.get("screen_headline"):
      hl_c = _clean_screen_text(b["screen_headline"])
      if str(b.get("beat_region") or "").upper() in ("ASTROLOGY", "WEATHER", "BULLION", "MARKETS") or "RASHI" in hl_c.upper() or "MESH," in hl_c.upper():
        hl_c = re.sub(r"\s*:\s*P\b", "", hl_c, flags=re.I).strip()
      b["screen_headline"] = hl_c
    if b.get("hero_stat"):
      b["hero_stat"] = _clean_screen_text(b["hero_stat"])
    if b.get("screen_bullets"):
      dedup_chips = []
      for x in b["screen_bullets"]:
        cx = _clean_screen_text(x)
        if not cx:
          continue
        if dedup_chips and headlines_match(cx, dedup_chips[-1], threshold=0.60):
          continue
        dedup_chips.append(cx)
      b["screen_bullets"] = dedup_chips
    meta_bullet_re = re.compile(
        r"(^\s*next\s+up\s*[:.\-–—]|(?:transition|bridge)\s+(?:smoothly|into|to)|walking\s+in\s+right\s+on\s+cue|both\s+sisters\s+laugh|flop\s+onto\s+the\s+bed|"
        r"zero\s+male\s+superhero|now\s+let\s+us\s+test|now\s+open\s+the\s+cupboard|okay\s+skin\s+is\s+sorted|"
        r"notice\s+our\s+global\s+friend|saved\s+for\s+tomorrow'?s\s+bulletin|today'?s\s+blueprint)",
        re.I,
    )
    if b.get("screen_headline"):
      b["screen_headline"] = re.sub(r"\s+AND\s+TOMORROW\s+TEASE\b", "", b["screen_headline"], flags=re.I).strip()
    if b.get("card_takeaways"):
      cleaned_tks = [_clean_screen_text(x, all_caps_field=False) for x in b["card_takeaways"] if str(x).strip()]
      filtered_tks = [x for x in cleaned_tks if not meta_bullet_re.search(x)]
      b["card_takeaways"] = filtered_tks or cleaned_tks[:2]
    if b.get("visual_stats"):
      _dead_bento_re = re.compile(
          r"^\s*(?:NEXT(?:\s+\w+)?\s*:|STAY\s+TUNED\s*:|UP\s+NEXT\s*:|STATUS\s*:\s*(?:ONGOING|BODY\s+WITH|PENDING|ACTIVE|SITUATION\s+FLUID|FLUID|DEVELOPING|READY)\b|"
          r"FOCUS\s*:\s*GROWTH\b|ACTION\s*:\s*COMPARE\s+AIRFARES|MILESTONE\s*:\s*UNCERTAIN|"
          r"HITS\s*:\s*MULTIPLE\b|LEGACY\s*:\s*(?:ETERNAL|TIMELESS)\b|IMPACT\s*:\s*(?:HUGE|MASSIVE)\b)",
          re.I,
      )
      clean_vs = [
          _clean_screen_text(x)
          for x in b["visual_stats"]
          if str(x).strip() and not _dead_bento_re.search(str(x))
      ]
      # Enforce 2x2 Bento symmetry (0, 2, or 4 tiles ONLY — never 1 or 3 leaving an empty bottom-right hole!)
      if len(clean_vs) == 3:
        clean_vs = clean_vs[:2]
      elif len(clean_vs) == 1:
        clean_vs = []
      b["visual_stats"] = clean_vs[:4]

    banned_speech_re = re.compile(
        r"^(?:welcome\s+to\s+(?:the\s+)?(?:owl'?s\s+box|pink\s+bulletin|morning\s+riser|quick\s+evening\s+bites|the\s+ai\s+newsroom)[,!.\s]*(?:everyone[,!.\s]*)?|"
        r"thank\s+you\s+for\s+joining\s+us(?:\s+tonight|\s+today)?[,!.\s]*|"
        r"before\s+we\s+wrap\s+up[,!.\s]*)",
        re.I,
    )

    prompt_leak_re = re.compile(
        r"(?:\b(?:1\.[135]|1\.0)\s*[xX]\s*(?:Bengali|Kolkata|India|Indian)?\s*|"
        r"\bgender[\s-]+neutral\s+|"
        r"\bfrom\s+today['’]?s\s+blueprint\b|"
        r"\blet\s+us\s+vote\s+on\s+our\s+poll\s+question(?:\s+right\s+now)?[.!]?)",
        re.I,
    )

    def _clean_speech(ln: str, speaker: str = "") -> str:
      s = str(ln or "").strip()
      s = re.sub(
          r"^(?:ANANYA|MEERA|NANDINI|SOHINI|SHREYA|KOEL|MOHUA|RIYA|PUJA|DIDI)(?:\s+here)?\s*[:.,\-–—]+\s*",
          "",
          s,
          flags=re.I,
      )
      s = re.sub(r"\bcompletely\s+parried\b", "completely parched", s, flags=re.I)
      s = re.sub(r"\bcomfort\s+bowl\b", "comfort dinner", s, flags=re.I)
      s = re.sub(r"\bSuvendu\s+Adhari\b", "Suvendu Adhikari", s, flags=re.I)
      for _raw_t, _nice_t in (
          ("SBIN", "SBI"), ("HDFCBANK", "HDFC Bank"), ("ICICIBANK", "ICICI Bank"),
          ("BHARTIARTL", "Bharti Airtel"), ("AXISBANK", "Axis Bank"), ("KOTAKBANK", "Kotak Bank"),
          ("SUNPHARMA", "Sun Pharma"), ("BAJFINANCE", "Bajaj Finance"), ("TATAMOTORS", "Tata Motors"),
          ("ADANIENT", "Adani Enterprises"),
      ):
        s = re.sub(rf"\b{_raw_t}\b", _nice_t, s)
      if pkg_has_vande:
        s = re.sub(r"\bnational\s+anthems?\b", "National Song", s, flags=re.I)
      s = re.sub(r"\bsorson\b", "sarson", s, flags=re.I)
      s = re.sub(r"\bDidi\s+kitchen\b", "Didi's kitchen", s)
      s = re.sub(r"\bA\s+way\s+series\b", "Away series", s)
      s = re.sub(r"\bhome\s+habits\s+beats\b", "home habits beat", s, flags=re.I)
      s = re.sub(r"\bassigned\s+color\s+power\s+combinations\b", "color pairings", s, flags=re.I)
      s = re.sub(r"\bassigned\s+color\s+pairs\b", "color pairings", s, flags=re.I)
      s = prompt_leak_re.sub("", s)
      # Natural spoken contractions so Edge-TTS sounds conversational instead of robotic
      s = re.sub(r"\bLet us\b", "Let's", s)
      s = re.sub(r"\blet us\b", "let's", s)
      s = re.sub(r"\bThat is\b(?!\s*[,.;:!?—–-])", "That's", s)
      s = re.sub(r"\bIt is\b(?!\s*[,.;:!?—–-])", "It's", s)
      s = re.sub(r"\bcannot\b", "can't", s)
      s = re.sub(r"\bpure\s+jasmine\b", "fresh jasmine", s, flags=re.I)
      s = re.sub(r"\bnariyal\s+(?:tel|tael)\b", "narkel tael", s, flags=re.I)
      s = re.sub(r"\bnarkel\s+tel\b", "narkel tael", s, flags=re.I)
      s = re.sub(r"\bshorsher\s+tel\b", "shorsher tael", s, flags=re.I)
      # Elder sister Nandini must NEVER call younger sister Sohini 'Didi'
      if speaker.upper() == "NANDINI":
        s = re.sub(r"\bDidi\b", "Sohini", s)
      s = banned_speech_re.sub("", s).strip()
      s = re.sub(r"\bBefore\s+we\s+go[,:\s\-–—]+", "", s, flags=re.I).strip()
      s = re.sub(r"\b(?!dum\b)([A-Za-z]{3,})\s*[,(]\s*\1\s*\)?", r"\1", s, flags=re.I)
      s = re.sub(r"((?:₹|Rs\.?)\s*\d[\d,]*)\.0\b", r"\1", s)
      for z_pat, z_rep in ((r"\balipore\b", "Alipore"), (r"\bbehala\b", "Behala"), (r"\bdum\s+dum\b", "Dum Dum"), (r"\bsalt\s+lake\b", "Salt Lake")):
        s = re.sub(z_pat, z_rep, s, flags=re.I)
      s = chai_re.sub("a cozy night in", bait_speech_re.sub("share your view", s))
      s = re.sub(r"\s{2,}", " ", s).strip()
      if s and s[0].islower():
        s = s[0].upper() + s[1:]
      return s

    _spk_typo_map = {
        "ANANYO": "ANANYA", "ANANYAA": "ANANYA", "MEERAH": "MEERA", "MIRA": "MEERA",
        "NANDINEE": "NANDINI", "SOHINEE": "SOHINI", "SHREYAA": "SHREYA",
        "KOYEL": "KOEL", "MAHUA": "MOHUA", "RIYAA": "RIYA", "POOJA": "PUJA", "PUJAA": "PUJA",
    }
    if b.get("narration"):
      b["narration"] = _clean_speech(b["narration"])
    for t in b.get("dialogue_turns") or []:
      raw_spk = str(t.get("speaker") or "").strip().upper()
      if raw_spk in _spk_typo_map:
        t["speaker"] = _spk_typo_map[raw_spk]
      if t.get("line"):
        t["line"] = _clean_speech(t["line"], speaker=str(t.get("speaker") or ""))

  # 4. Disable widgets on ASTROLOGY (zero scroll collision) & deterministically lock MARKETS/BULLION widgets to live data
  nse_data = live_grounding_data.get("nse_gainers_losers") or live_grounding_data.get("market_closing_summary") or {}
  bull_data = live_grounding_data.get("bullion_rates_inr") or live_grounding_data.get("bullion_prices_inr") or {}
  for st in stories:
    s_reg = str(st.get("region", "")).upper()
    for b in st.get("beats") or []:
      eff_reg = str(b.get("beat_region") or s_reg).upper()
      if str(edition_slot).upper() == "OWLS_BOX" and eff_reg in ("REMEDY", "ASTROLOGY"):
        b["bgm_mood"] = "AMBIENT_NIGHT"
      if "ASTROLOGY" in eff_reg:
        b["visual_stats"] = []
      elif eff_reg == "MARKETS" and nse_data:
        idx_map = nse_data.get("indices") or {}
        buys = nse_data.get("buy_recommendations") or []
        avoids = nse_data.get("sell_avoid_recommendations") or []
        synced_rows = []
        if (idx_map.get("NIFTY_50") or {}).get("price"):
          synced_rows.append(f"NIFTY 50: {idx_map['NIFTY_50']['price']:,.1f}")
        if (idx_map.get("SENSEX") or {}).get("price"):
          synced_rows.append(f"SENSEX: {idx_map['SENSEX']['price']:,.1f}")
        ticker_names = {
            "LT": "Larsen & Toubro", "INFY": "Infosys", "INFSY": "Infosys", "TCS": "TCS",
            "HDFCBANK": "HDFC Bank", "ICICIBANK": "ICICI Bank", "SBIN": "SBI",
            "AXISBANK": "Axis Bank", "KOTAKBANK": "Kotak Bank", "SUNPHARMA": "Sun Pharma",
            "BAJFINANCE": "Bajaj Finance", "BHARTIARTL": "Bharti Airtel",
            "TATAMOTORS": "Tata Motors", "ADANIENT": "Adani Enterprises", "RELIANCE": "Reliance",
            "ITC": "ITC", "MARUTI": "Maruti Suzuki", "NTPC": "NTPC",
            "ONGC": "ONGC", "TITAN": "Titan", "WIPRO": "Wipro",
        }
        def _fmt_px_clean(v: float) -> str:
          return f"{v:,.0f}" if (v >= 100 or abs(v - round(v)) < 0.05) else f"{v:,.1f}"

        if buys:
          b0 = buys[0]
          b_disp = ticker_names.get(b0["symbol"], b0["symbol"])
          synced_rows.append(
              f"BUY DIP: {b_disp} ₹{_fmt_px_clean(float(b0['buy_zone_inr']))} (Tgt ₹{_fmt_px_clean(float(b0['near_term_target_inr']))})"
          )
        if avoids:
          a0 = avoids[0]
          a_disp = ticker_names.get(a0["symbol"], a0["symbol"])
          synced_rows.append(f"AVOID: {a_disp} ₹{_fmt_px_clean(float(a0['current_price_inr']))}")
        if synced_rows:
          b["visual_stats"] = synced_rows[:4] if len(synced_rows) >= 4 else synced_rows[:2]
        nifty_p = (idx_map.get("NIFTY_50") or {}).get("price")
        sensex_p = (idx_map.get("SENSEX") or {}).get("price")
        if nifty_p:
          nifty_str = f"{nifty_p:,.0f}"
          b["hero_stat"] = f"NIFTY {nifty_str}"
          # Order slabs chronologically: 01 Index opening levels -> 02 Buy setup (with CMP & dip zone) -> 03 Avoid setup
          tks_sync = [
              f"Nifty 50 at {nifty_str} | Sensex {sensex_p:,.0f}" if sensex_p else f"Nifty 50 near {nifty_str} points"
          ]
          chips_sync = []
          if buys:
            b0 = buys[0]
            b_name = ticker_names.get(b0["symbol"], b0["symbol"])
            b_cmp_fmt = _fmt_px_clean(float(b0["current_price_inr"]))
            b_zone_fmt = _fmt_px_clean(float(b0["buy_zone_inr"]))
            tks_sync.append(f"Buy {b_name} on dips near ₹{b_zone_fmt} (CMP ₹{b_cmp_fmt})")
            chips_sync.append(f"BUY: {b_name} ₹{b_zone_fmt}")
          if avoids:
            a0 = avoids[0]
            a_name = ticker_names.get(a0["symbol"], a0["symbol"])
            a_px_fmt = _fmt_px_clean(float(a0["current_price_inr"]))
            tks_sync.append(f"Avoid chasing {a_name} at ₹{a_px_fmt}")
            chips_sync.append(f"AVOID: {a_name} ₹{a_px_fmt}")
          b["card_takeaways"] = tks_sync[:3]
          if chips_sync:
            b["screen_bullets"] = chips_sync[:2]
          # Preserve Gemini's rich multi-turn MARKETS dialogue! Only normalize raw ticker symbols & clean fallback if empty.
          if b.get("dialogue_turns"):
            for t_m in b["dialogue_turns"]:
              ln_m = str(t_m.get("line") or "")
              for raw_tk, nice_tk in ticker_names.items():
                if len(raw_tk) >= 3:
                  ln_m = re.sub(rf"\b{re.escape(raw_tk)}\b", nice_tk, ln_m)
              t_m["line"] = re.sub(r"((?:₹|Rs\.?)\s*\d[\d,]*)\.0\b", r"\1", ln_m)
            b["narration"] = " ".join(str(t_m.get("line") or "").strip() for t_m in b["dialogue_turns"])
          else:
            b_sym_spoken = ticker_names.get(buys[0]["symbol"], buys[0]["symbol"]) if buys else ""
            a_sym_spoken = ticker_names.get(avoids[0]["symbol"], avoids[0]["symbol"]) if avoids else ""
            day_ctx_m = live_grounding_data.get("day_and_holiday_context") or {}
            open_lbl = "Markets are closed today, with Nifty resting at" if not day_ctx_m.get("nse_market_open_today", True) else "Nifty stands near"
            t0_line = f"{open_lbl} {nifty_str} points—so where's the smart money watching next?"
            t1_line = (
                f"Track {b_sym_spoken} on dips near ₹{_fmt_px_clean(float(buys[0]['buy_zone_inr']))} "
                f"and avoid chasing {a_sym_spoken} around ₹{_fmt_px_clean(float(avoids[0]['current_price_inr']))}—for educational study only."
                if (buys and avoids)
                else "Keep fresh positions disciplined and staggered—for educational study only."
            )
            b["dialogue_turns"] = [
                {"speaker": "ANANYA", "voice_accent": "INDIA", "emotion": "TENSE_URGENT", "line": t0_line},
                {"speaker": "MEERA", "voice_accent": "INDIA", "emotion": "COZY_INTIMATE", "line": t1_line},
            ]
            b["narration"] = f"{t0_line} {t1_line}"
      elif eff_reg == "BULLION" and bull_data:
        def _fmt_inr_b(val) -> str:
          s = str(int(round(float(val))))
          if len(s) <= 3:
            return s
          last3, rest, parts = s[-3:], s[:-3], []
          while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
          if rest:
            parts.append(rest)
          return ",".join(reversed(parts)) + "," + last3

        b_rows = []
        g24 = bull_data.get("gold_24k_10g_inr_est")
        g22 = bull_data.get("gold_22k_10g_inr_est")
        sil = bull_data.get("silver_1kg_inr_est")
        pt10 = bull_data.get("platinum_10g_inr_est")
        pt1 = bull_data.get("platinum_1g_inr_est") or (round(pt10 / 10) if pt10 else None)
        dm_base = bull_data.get("diamond_1ct_base_inr")

        if g24 and g22:
          b_rows.append(f"GOLD (10G): 24K ₹{_fmt_inr_b(g24)} | 22K ₹{_fmt_inr_b(g22)}")
        elif g24:
          b_rows.append(f"GOLD 24K (10G): ₹{_fmt_inr_b(g24)}")
        if sil:
          b_rows.append(f"SILVER (1 KG): ₹{_fmt_inr_b(sil)}")
        if pt10:
          b_rows.append(f"PLATINUM (10G): ₹{_fmt_inr_b(pt10)}")
        if dm_base:
          b_rows.append("DIAMOND (1 CT): Nat ₹2.6-3.8L | Lab ₹35-55K")
        if b_rows:
          b["visual_stats"] = b_rows[:4]
        if not str(b.get("screen_headline") or "").strip() or re.match(r"^KOLKATA\s+GOLD\s*&\s*SILVER$", str(b.get("screen_headline") or "").strip(), re.I):
          b["screen_headline"] = "GOLD WINDOW OPEN. DON'T MISS IT!"
        if g24:
          b["hero_stat"] = f"24K GOLD ₹{_fmt_inr_b(g24)}"
        if g24 and pt10:
          b["screen_bullets"] = [f"24K ₹{_fmt_inr_b(g24)}", f"PLATINUM ₹{_fmt_inr_b(pt10)}"]

        # Preserve Gemini's expanded multi-turn BULLION dialogue! Only append missing metal line if needed, never wipe turns.
        cur_narr_low = str(b.get("narration") or "").lower()
        if g24 and sil and pt10 and dm_base:
          if not b.get("dialogue_turns"):
            t0_b = f"24K gold sits at ₹{_fmt_inr_b(g24)} and 22K at ₹{_fmt_inr_b(g22)} per 10 grams, with silver at ₹{_fmt_inr_b(sil)} a kilo."
            t1_b = f"Platinum stands at ₹{_fmt_inr_b(pt10)} per 10 grams, while 1-carat diamonds start near ₹{_fmt_inr_b(dm_base)} base—plus 3% GST and making charges."
            b["dialogue_turns"] = [
                {"speaker": "ANANYA", "voice_accent": "INDIA", "emotion": "TENSE_URGENT", "line": t0_b},
                {"speaker": "MEERA", "voice_accent": "INDIA", "emotion": "COZY_INTIMATE", "line": t1_b},
            ]
            b["narration"] = f"{t0_b} {t1_b}"
          elif not all(k in cur_narr_low for k in ("silver", "platinum", "diamond")):
            missing_parts = []
            if "silver" not in cur_narr_low:
              missing_parts.append(f"silver is at ₹{_fmt_inr_b(sil)} a kilo")
            if "platinum" not in cur_narr_low:
              missing_parts.append(f"platinum at ₹{_fmt_inr_b(pt10)} per 10 grams")
            if "diamond" not in cur_narr_low:
              missing_parts.append(f"and 1-carat diamonds start near ₹{_fmt_inr_b(dm_base)} base (lab-grown ₹35,000 to ₹55,000 by 4Cs)")
            if missing_parts:
              add_ln = "Quick metal check too: " + ", ".join(missing_parts) + "—plus 3% GST and making charges."
              b["dialogue_turns"].append({"speaker": "MEERA", "voice_accent": "INDIA", "emotion": "COZY_INTIMATE", "line": add_ln})
              b["narration"] = " ".join(str(t_x.get("line") or "").strip() for t_x in b["dialogue_turns"])

  # 5. Drop ticker lines that directly contradict today's verified Kolkata gold/silver direction
  b_deltas = (live_grounding_data.get("verified_metric_deltas") or {}).get("BULLION") or {}
  g24_trend = str((b_deltas.get("Kolkata 24K Gold (10g)") or {}).get("trend") or "").upper()
  if g24_trend in ("UP", "DOWN"):
    bad_dir_re = (
        re.compile(r"\b(gold|silver|bullion)\b.*\b(decline|drop|drops|fall|falls|dip|dips|slump|cheaper|down)\b", re.I)
        if g24_trend == "UP"
        else re.compile(r"\b(gold|silver|bullion)\b.*\b(surge|surges|jump|jumps|rally|rallies|record\s+high|soar|soars)\b", re.I)
    )
    if isinstance(package_data.get("ticker_items"), list):
      package_data["ticker_items"] = [
          it for it in package_data["ticker_items"]
          if not bad_dir_re.search(str((it or {}).get("headline") or ""))
      ]
    if isinstance(package_data.get("ticker_headlines"), list):
      package_data["ticker_headlines"] = [
          h for h in package_data["ticker_headlines"]
          if not bad_dir_re.search(str(h or ""))
      ]


def save_held_achievement(teaser_text: str, edition_id: str):
  clean = (teaser_text or "").strip()
  if not clean:
    if os.path.isfile(HELD_ACHIEVEMENT_PATH):
      try:
        os.remove(HELD_ACHIEVEMENT_PATH)
      except OSError:
        pass
    return
  os.makedirs(os.path.dirname(HELD_ACHIEVEMENT_PATH), exist_ok=True)
  with open(HELD_ACHIEVEMENT_PATH, "w", encoding="utf-8") as hf:
    json.dump({"saved_from": edition_id, "achievement_teaser": clean}, hf, indent=2, ensure_ascii=False)


def get_daily_pink_blueprint(now_ist: datetime, recently_aired: Optional[List[dict]] = None) -> dict:
  """30-day randomized Pink Bulletin sub-topics across beauty, eyeliner, hairstyles, nails, fashion, gym, nutrition & portraits."""
  aired_blob = " ".join(
      f"{r.get('headline', '')} {r.get('summary', '')}" for r in (recently_aired or [])
  ).upper()

  def _pick_fresh(pool: list[dict], offset: int) -> dict:
    base = (now_ist.timetuple().tm_yday + offset) % len(pool)
    for step in range(len(pool)):
      cand = pool[(base + step) % len(pool)]
      if cand["key"].upper() not in aired_blob:
        return cand
    return pool[base]

  beauty_pool = [
      {"key": "BEAUTY:NARKEL_TAEL_MODHU_DAMP_SEAL", "subtopic": "Bengali Home Skin Repair", "focus": "Warm narkel tael (coconut oil) + modhu (honey) damp-skin seal made at home with exact drop ratios and 10-minute gentle wipe"},
      {"key": "BEAUTY:WINGED_KAJAL_ROUND_EYES", "subtopic": "Eyeliner & Kajal Styles", "focus": "Smudge-proof Bengali winged kajal & thin brown liner trick tailored for round/almond Indian eyes using cotton bud & loose powder"},
      {"key": "BEAUTY:CHALER_GURO_RAW_MILK_GLOW", "subtopic": "Bengali Kitchen Exfoliation", "focus": "Soaked chaler guro (rice flour) + raw milk gentle brightening paste made at home (exact spoon ratio, 8-minute soft polish)"},
      {"key": "BEAUTY:OFFICE_LOW_MESSY_BUN_GAJRA", "subtopic": "Quick Hairstyles", "focus": "3-minute twist-and-pin low messy bun for office-to-biye-bari transition with optional Gariahat fresh gajra (flower garland) upgrade"},
      {"key": "BEAUTY:HOODED_EYE_TIGHTLINE_TRICK", "subtopic": "Eyeliner & Eye Shape Hacks", "focus": "Tightlining upper waterline + micro-flick eyeliner for hooded or deep-set eyes so lids look lifted without panda smudges"},
      {"key": "BEAUTY:SHORSHER_TAEL_METHI_HAIR_MASK", "subtopic": "Bengali Home Hair Care", "focus": "Warm shorsher tael (mustard oil) + soaked methi (fenugreek) seeds pre-wash scalp oil made at home to nourish dry winter scalps and reduce hair breakage"},
      {"key": "BEAUTY:MINIMAL_ALTA_NAIL_GROOMING", "subtopic": "Nail, Alta & Hand Grooming", "focus": "Home lemon-sugar cuticle soak, clean short-squoval nail shaping & modern thin-line Bengali alta (red lac dye) festive design"},
      {"key": "BEAUTY:BESAN_MALAI_GULAB_JAL_PACK", "subtopic": "Bengali Kitchen Glow Pack", "focus": "Besan (gram flour) + tok doi (plain curd) + gulab jal (rose water) 10-minute rinse-off home ubtan (add 1/2 tsp malai only for very dry skin, skip malai if acne-prone)"},
      {"key": "BEAUTY:FRIZZ_FREE_SIDE_BRAID_HACK", "subtopic": "Humidity-Proof Hairstyles", "focus": "Taming Kolkata humidity baby-hair frizz using 2 drops of aloe gel on a clean toothbrush + soft crown-volume side braid"},
      {"key": "BEAUTY:WHEATISH_LIP_UNDERTONE_MATCH", "subtopic": "Lipstick & Undertone Guide", "focus": "Finding flattering terracotta, rose-brown & berry lip shades for warm Bengali wheatish/dusky skin + Vaseline-blush tint hack"},
      {"key": "BEAUTY:NEEM_TULSI_ICE_PORE_TONER", "subtopic": "Home Herbal Skincare", "focus": "Simmering fresh neem & tulsi (holy basil) leaves at home for 10 minutes into a cooling pore-calming mist for oily T-zones"},
      {"key": "BEAUTY:DOUBLE_WING_COLORED_LINER", "subtopic": "Festive Eyeliner Design", "focus": "Classic black kajal paired with a subtle emerald or bronze double-wing eyeliner pop for evening celebrations"},
      {"key": "BEAUTY:HIBISCUS_TOK_DOI_HAIR_SHINE", "subtopic": "Bengali Home Hair Spa", "focus": "Crushed jaba phool (red hibiscus petals) + tok doi (plain curd) home hair mask for mirror-like natural shine without salon costs"},
      {"key": "BEAUTY:SIMPLE_ARABIC_PALM_MEHENDI", "subtopic": "Quick Mehendi & Wrist Styling", "focus": "5-minute minimalist diagonal-vine palm mehendi design at home + clove-steam home trick to deepen natural stain"},
      {"key": "BEAUTY:GLYCERIN_LEBU_OVERNIGHT_LIPS", "subtopic": "Personal Grooming & Lip Care", "focus": "Homemade glycerin + rose water + 2 drops lebu (lemon) night serum for cracked winter heels, elbows & soft rosy lips"},
      {"key": "BEAUTY:INTIMATE_PH_LUKEWARM_CARE", "subtopic": "Women's Intimate Hygiene", "focus": "Gentle external intimate care: why plain lukewarm water beats scented soaps or perfumed washes that disturb natural pH balance, plus patting dry gently with a clean separate cotton towel"},
      {"key": "BEAUTY:INTIMATE_COTTON_HUMIDITY_CARE", "subtopic": "Intimate Comfort & Breathable Fabrics", "focus": "Kolkata humidity intimate comfort: choosing 100% breathable cotton innerwear, changing out of sweaty gym or metro-commute clothes quickly, and sleeping in airy cotton to prevent damp discomfort"},
      {"key": "BEAUTY:INTIMATE_PERIOD_HYGIENE_HABITS", "subtopic": "Smart Period Hygiene & Comfort", "focus": "Healthy period care habits: changing pads or liners every 4 to 6 hours even on light days, sun-drying reusable cotton period wear, proper sanitizing basics for menstrual cups, and safe disposal"},
      {"key": "BEAUTY:INTIMATE_CHAFING_GENTLE_GROOMING", "subtopic": "Chafing Relief & Safe Grooming", "focus": "Preventing inner-thigh chafing under sarees or kurtis using a light external dab of pure narkel tael (coconut oil) or plain aloe gel on outer thigh skin only, plus safe hair-growth-direction trimming to avoid razor bumps"},
      {"key": "BEAUTY:INTIMATE_COMMUTE_HYDRATION_HABITS", "subtopic": "Everyday Urinary & Intimate Wellness", "focus": "Practical everyday intimate wellness for working women & students: staying hydrated on long commutes, never holding urine for hours, front-to-back hygiene, and knowing when to consult a gynaecologist"},
  ]
  fashion_pool = [
      {"key": "FASHION:DHAKAI_JAMDANI_ATPOURE_CORAL_IVORY", "subtopic": "Saree Drape & Blouse Cut", "focus": "Lightweight Dhakai Jamdani draped in modern pinned atpoure (classic Bengali wrap) with elbow-sleeve sweetheart-neck blouse & piping", "colors": ["CORAL + IVORY", "TEAL + GOLD"]},
      {"key": "FASHION:KANTHA_ALINE_KURTA_MUSTARD_INDIGO", "subtopic": "Kurta Cut & Stitch Craft", "focus": "A-line handloom cotton kurta featuring hand-sewn kantha running stitch along placket, V-neck collar & straight cigarette pants", "colors": ["MUSTARD + INDIGO", "RUST + BEIGE"]},
      {"key": "FASHION:BACKLESS_DORI_BLOUSE_TANT_SAREE", "subtopic": "Blouse Back Design & Drape", "focus": "Restyling Ma's crisp Tant cotton saree with a deep U-back cotton blouse tied with fabric dori tassels & narrow pleated aanchal", "colors": ["WINE + CREAM", "OLIVE + GOLD"]},
      {"key": "FASHION:ANGRAKHA_MULMUL_DUPATTA_DRAPE", "subtopic": "Cut, Ties & Dupatta Styling", "focus": "Flared mulmul angrakha (overlap wrap) kurta with delicate gota-patti border & one-shoulder pleated contrast dupatta", "colors": ["PEACH + MINT", "PLUM + SILVER"]},
      {"key": "FASHION:SHAKHA_POLA_OXIDIZED_FUSION", "subtopic": "Jewelry & Ethnic Accessories", "focus": "Pairing traditional Bengali shakha-pola bangles or oxidized Gariahat jhumkas with a crisp collared linen kurta & Kolhapuri flats", "colors": ["CHARCOAL + RED", "NAVY + SAND"]},
      {"key": "FASHION:CHIKANKARI_PINTUCK_PALAZZO_SET", "subtopic": "Embroidery Stitch & Proportion", "focus": "Shadow-work chikankari straight kurta with front pintuck pleats, airy wide-leg palazzo & waist-defining belt drape", "colors": ["LAVENDER + WHITE", "SAGE + IVORY"]},
      {"key": "FASHION:TUSSAR_SILK_FLOATING_AANCHAL", "subtopic": "Evening Drape & Temple Border", "focus": "Unpinned floating aanchal drape on raw Tussar silk highlighting woven temple borders with a boat-neck raw-silk sleeveless blouse", "colors": ["BRONZE + MAROON", "FOREST GREEN + GOLD"]},
      {"key": "FASHION:BELTED_SAREE_INDO_WESTERN", "subtopic": "Modern Drape Remix", "focus": "Securing a soft handloom cotton-silk saree with a slim fabric belt over a turtleneck or crop top for winter evenings", "colors": ["BLACK + OCHRE", "ROSE + CHARCOAL"]},
      {"key": "FASHION:KALAMKARI_SHIRT_LONG_SKIRT", "subtopic": "Almirah Remix & Skirt Cut", "focus": "Tucking a crisp white cotton shirt into a paneled kalidar (flared) Kalamkari skirt with antique silver neckpiece", "colors": ["CRIMSON + WHITE", "TURQUOISE + MUSTARD"]},
      {"key": "FASHION:BALUCHARI_PLEAT_BROOCH_TRICK", "subtopic": "Heritage Weave & Clean Pleating", "focus": "Keeping heavy mythological Baluchari silk aanchal pleats crisp all evening using hidden safety pins & a classic shoulder brooch", "colors": ["ROYAL BLUE + GOLD", "MAGENTA + BEIGE"]},
      {"key": "FASHION:SQUARE_NECK_PUFF_SLEEVE_KURTI", "subtopic": "Flattering Neckline & Sleeve Cut", "focus": "Tailoring a breathable handloom kurti with a wide square neckline and gentle elbow puff sleeves to balance pear & petite frames", "colors": ["TERRACOTTA + CREAM", "INDIGO + PINK"]},
      {"key": "FASHION:DUPATTA_CAPE_DRAPE_WINTER", "subtopic": "Winter Layering & Shawl Drape", "focus": "Draping a handwoven Kantha stole or light Pashmina-style shawl as an asymmetric belted cape over straight ethnic suits", "colors": ["EMERALD + BEIGE", "BURGUNDY + BLUSH"]},
  ]
  gym_pool = [
      {"key": "GYM:GLUTE_BRIDGE_WALL_ANGELS", "subtopic": "Lower Back & Posture Strength", "focus": "Gym hip-thrust or glute bridge paired with freehand bedroom floor glute bridges & wall angels for desk posture"},
      {"key": "GYM:DUMBBELL_GOBLET_SQUAT_CHAIR", "subtopic": "Leg Strength & Knee Stability", "focus": "Light-dumbbell goblet squat at the gym paired with freehand sit-to-stand chair squats at home for strong knees & stamina"},
      {"key": "GYM:CABLE_FACE_PULL_TOWEL_ROW", "subtopic": "Neck & Rounded-Shoulder Fix", "focus": "Gym cable face-pulls paired with freehand bedsheet/towel doorway rows at home to undo phone-neck stiffness"},
      {"key": "GYM:INCLINE_PUSHUP_KITCHEN_COUNTER", "subtopic": "Upper Body & Arm Toning", "focus": "Gym assisted chest press paired with freehand kitchen-counter incline pushups at home (3 sets of 10, zero wrist pain)"},
      {"key": "GYM:DEAD_BUG_CORE_BREATHING", "subtopic": "Core Stability & Lower Back Care", "focus": "Gym mat stability ball press paired with freehand supine dead-bug core holds at home for bloating & back support"},
      {"key": "GYM:STEP_UPS_STAIRCASE_CARDIO", "subtopic": "Everyday Stamina & Balance", "focus": "Gym box step-ups with light weights paired with freehand staircase step-ups at home for metro-commute stamina"},
      {"key": "GYM:CALF_RAISES_ANKLE_MOBILITY", "subtopic": "Heel-Wear & Standing Relief", "focus": "Gym seated calf press paired with freehand wall-supported slow calf raises at home to stop leg fatigue in heels or flats"},
      {"key": "GYM:CAT_COW_STRESS_SLEEP_RESET", "subtopic": "5-Min Stress & Cycle-Friendly Mobility", "focus": "Gentle gym foam-roller thoracic opener paired with freehand cat-cow + child's pose breathing on a bedroom mat before sleep"},
      {"key": "GYM:DUMBBELL_ROW_WATER_BOTTLE", "subtopic": "Upper Back & Saree-Posture Lift", "focus": "Single-arm gym dumbbell row paired with freehand 1-litre water-bottle bent-over rows at home for graceful shoulder posture"},
      {"key": "GYM:WALL_SIT_ENDURANCE_HOLD", "subtopic": "Thigh Strength & Joint Safety", "focus": "Gym leg-press light reps paired with freehand 30-second bedroom wall-sits at home (zero jumping, joint-friendly)"},
  ]
  nutrition_pool = [
      {"key": "NUTRITION:SATTU_LEBU_MORNING_COOLER", "subtopic": "Bengali Home Protein & Hydration", "focus": "Roasted chhola sattu (roasted chickpea flour) mixed with water, lebu (lemon), bit noon (black salt) & roasted jeera — slow protein & steady energy"},
      {"key": "NUTRITION:PALONG_SHAAK_DAL_IRON_PAIR", "subtopic": "Women's Iron & Hemoglobin Boost", "focus": "Seasonal palong shaak (spinach) with masoor dal (red lentils) + fresh squeezed lebu (Vitamin C unlocks plant iron absorption for women)"},
      {"key": "NUTRITION:ROASTED_MAKHANA_CHHOLA_SNACK", "subtopic": "Bloat-Free 5 PM Snack", "focus": "Dry-roasted makhana (fox nuts) & sprouted chhola (black chickpeas) replacing fried telebhaja/biscuits to prevent afternoon sugar crashes"},
      {"key": "NUTRITION:CHIRE_TOK_DOI_BANANA_BOWL", "subtopic": "Gut-Friendly Bengali Breakfast", "focus": "Washed lal chire (red flattened rice) + tok doi (plain probiotic curd) + ripe banana & pinch of jaggery for gut health & hormone calm"},
      {"key": "NUTRITION:BOILED_DIM_MOONG_SPROUT_PLATE", "subtopic": "Hair & Skin Protein Plate", "focus": "Two boiled dim (eggs) or homemade chhena (cottage cheese) paired with warm moong sprouts for keratin, iron & strong hair roots"},
      {"key": "NUTRITION:TIL_GUR_CALCIUM_BITE", "subtopic": "Bone & Period-Comfort Bite", "focus": "Homemade roasted til (sesame seeds) + nolen gur (date-palm jaggery) small laddu for bioavailable calcium, magnesium & cycle cramp relief"},
      {"key": "NUTRITION:DALIA_KHICHURI_FIBER_DINNER", "subtopic": "Light Hormone-Friendly Meal", "focus": "One-pot moong dal & broken-wheat dalia with winter beans & 1 tsp ghee for steady blood sugar, fiber & restful overnight recovery"},
      {"key": "NUTRITION:AMLA_ADAA_GLOW_SHOT", "subtopic": "Collagen & Skin-Glow Sip", "focus": "Fresh grated amloki (Indian gooseberry) + tiny ada (ginger) infused in warm water for natural Vitamin C collagen support"},
      {"key": "NUTRITION:METHI_WATER_SOAKED_ALMONDS", "subtopic": "Morning Metabolism & PCOS Support", "focus": "Overnight soaked 4 almonds + 1 tsp methi (fenugreek) seed water on waking for steady insulin balance & fewer midday cravings"},
      {"key": "NUTRITION:LIGHT_MACHER_JHOL_OMEGA", "subtopic": "Bengali Omega-3 & B12 Bowl", "focus": "Light home-style rohu/katla macher jhol (fish stew) with raw banana & kalonji (or walnut-flaxseed swap for vegetarians) for brain fog & skin glow"},
  ]
  portrait_pool = [
      {"key": "PORTRAIT:GOLDEN_HOUR_SILHOUETTE_LOW", "subtopic": "Outdoor Sunlight Portraits", "focus": "Low waist-level camera angle tilted slightly up during late-afternoon sun for an elongating full-frame golden-hour silhouette portrait"},
      {"key": "PORTRAIT:WINDOW_BOKEH_3_4_CHIN", "subtopic": "Indoor Natural Window Portraits", "focus": "Turning shoulders 3/4 toward a side window with a subtle forehead-forward chin push for a sculpted-jawline magazine half-portrait"},
      {"key": "PORTRAIT:CANDID_AANCHAL_MOTION_SHOT", "subtopic": "Candid Saree & Ethnic Poses", "focus": "Burst-mode capture while gently adjusting your saree aanchal or earring and looking slightly off-camera for a relaxed candid editorial portrait"},
      {"key": "PORTRAIT:MIRROR_OUTFIT_GRID_RULE", "subtopic": "Mirror & Outfit-Check Framing", "focus": "Using 2x telephoto zoom + 3x3 camera grid eyes on top line in mirror shots to avoid wide-angle distortion and get crisp fashion-blog portraits"},
      {"key": "PORTRAIT:WARM_LAMP_NIGHT_PORTRAIT", "subtopic": "Biye Bari & Evening Low-Light", "focus": "Facing a warm tungsten fairy-light or venue lamp at 30 degrees instead of harsh overhead tube lights for a glowing soft-skin dinner portrait"},
      {"key": "PORTRAIT:GROUP_STAGGERED_STANCE", "subtopic": "Family & Friends Group Framing", "focus": "Front-foot slightly angled + staggered heights with elbows gently away from waist so group celebration photos look natural and balanced"},
      {"key": "PORTRAIT:OVER_SHOULDER_BACK_BLOUSE", "subtopic": "Back-Detail & Hair-Style Portraits", "focus": "Standing angled away and glancing warmly back over one shoulder to showcase Kantha/dori blouse backs & gajra hairstyles cleanly"},
      {"key": "PORTRAIT:BACKLIT_RIM_GLOW_BALCONY", "subtopic": "Balcony & Terrace Backlight", "focus": "Placing soft morning sun slightly behind hair and locking phone focus on cheek for a dreamy backlit halo-rim portrait"},
  ]

  b_pick = _pick_fresh(beauty_pool, 0)
  f_pick = _pick_fresh(fashion_pool, 3)
  g_pick = _pick_fresh(gym_pool, 5)
  n_pick = _pick_fresh(nutrition_pool, 7)
  p_pick = _pick_fresh(portrait_pool, 11)

  return {
      "beauty_segment_pick": b_pick,
      "fashion_segment_pick": f_pick,
      "gym_segment_pick": g_pick,
      "nutrition_segment_pick": n_pick,
      "portrait_segment_pick": p_pick,
      "logged_keys": [b_pick["key"], f_pick["key"], g_pick["key"], n_pick["key"], p_pick["key"]],
  }


def get_daily_owls_blueprint(now_ist: datetime, recently_aired: Optional[List[dict]] = None) -> dict:
  """30-day universal gender-neutral randomization blueprint for Owl's Box (film reviews, OTT, sports, travel, wildcard, comeback, Rashi lens)."""
  aired_blob = " ".join(
      f"{r.get('headline', '')} {r.get('summary', '')}" for r in (recently_aired or [])
  ).upper()

  def _pick_fresh(pool: list[dict], offset: int) -> dict:
    base = (now_ist.timetuple().tm_yday + offset) % len(pool)
    for step in range(len(pool)):
      cand = pool[(base + step) % len(pool)]
      if cand["key"].upper() not in aired_blob:
        return cand
    return pool[base]

  cinema_ott_pool = [
      {"key": "OWLS_FILM:HINDI_OR_SOUTH_THEATRE_PLUS_CRIME_ANIME", "focus": "Beat 1: Ongoing Hindi/South Indian theatrical release currently in cinemas (honest /10 + Theatre vs Wait-for-OTT verdict) | Beat 2: Gritty action/thriller anime | Beat 3: Regional Bengali/Malayalam OTT sleeper hit"},
      {"key": "OWLS_FILM:BENGALI_OR_BOLLYWOOD_THEATRE_PLUS_COMEDY_YT", "focus": "Beat 1: Ongoing Bengali/Hindi theatrical release currently in cinemas (/10 + Theatre vs OTT verdict) | Beat 2: High-energy sports or adventure anime | Beat 3: Sharp TVF/YouTube or SonyLIV mini-series"},
      {"key": "OWLS_FILM:HOLLYWOOD_OR_PANINDIA_THEATRE_PLUS_SCIFI_ANIME", "focus": "Beat 1: Ongoing big-screen pan-India/Hollywood release currently in cinemas (/10 + big-screen worthiness) | Beat 2: Mind-bending sci-fi/cyberpunk anime | Beat 3: Underrated Hoichoi/ZEE5 mystery series"},
      {"key": "OWLS_FILM:THRILLER_THEATRE_PLUS_SEINEN_ANIME", "focus": "Beat 1: Ongoing suspense/courtroom/crime film in theatres now (/10 + spoiler-free twist check) | Beat 2: Acclaimed seinen/dark-fantasy anime | Beat 3: Free MX Player or Prime sleeper comedy/thriller"},
      {"key": "OWLS_FILM:FAMILY_DRAMA_THEATRE_PLUS_SHONEN_ANIME", "focus": "Beat 1: Ongoing crowd-pleasing drama/comedy in Indian cinemas now (/10 + weekend ticket verdict) | Beat 2: Trending shonen battle anime (sub vs Hindi dub) | Beat 3: Critically acclaimed regional Indian OTT gem"},
      {"key": "OWLS_FILM:ACTION_THEATRE_PLUS_RETRO_ANIME", "focus": "Beat 1: Ongoing action/spy theatrical release in cinemas right now (/10 + pacing review) | Beat 2: Cult-classic or sleeper seasonal anime | Beat 3: Tight 6-episode weekend bingeable web series"},
  ]
  sports_pool = [
      {"key": "OWLS_SPORTS:TACTICAL_TURNING_POINT", "angle": "Tactical Turning Point — break down the single over, substitution, captaincy gamble, or move that flipped the match"},
      {"key": "OWLS_SPORTS:KOLKATA_CLUB_PASSION", "angle": "Kolkata & Indian Club Passion — prioritize Mohun Bagan, East Bengal, ISL, Bengal Ranji, or fierce domestic rivalries if in feeds"},
      {"key": "OWLS_SPORTS:BEYOND_CRICKET_SPOTLIGHT", "angle": "Beyond-Cricket Spotlight — spotlight Chess (Gukesh/Pragg), Badminton, Hockey, F1, Tennis, or Athletics if in feeds, else fresh cricket angle"},
      {"key": "OWLS_SPORTS:CLUTCH_VS_HYPE_DEBATE", "angle": "Fan Couch Debate — playful argument over clutch big-match performers vs overhyped stars or bold team selection calls"},
  ]
  travel_pool = [
      {"key": "OWLS_TRAVEL:OVERNIGHT_SLEEPER_TRAIN", "archetype": "Overnight Sleeper-Train Gem — board from Howrah/Sealdah Friday night, wake up to hills, forests, or coastline"},
      {"key": "OWLS_TRAVEL:BUDGET_UNDER_3500_DRIVE", "archetype": "Under-₹3,500 Budget Weekend Drive — realistic Bengal, Jharkhand, or Odisha escape without breaking salary budgets"},
      {"key": "OWLS_TRAVEL:NORTHEAST_HIMALAYAN_OFFBEAT", "archetype": "Offbeat Northeast or Himalayan Village — quiet homestays, misty viewpoints, and real nearest-airport/station logistics from Kolkata"},
      {"key": "OWLS_TRAVEL:HIGHWAY_ROADTRIP_BIKER_LOOP", "archetype": "Road-Trip & Biker Route — scenic highway stretch, dhaba pit-stops, fuel/time math from Kolkata"},
      {"key": "OWLS_TRAVEL:SOLO_WORKCATION_CAFE_TOWN", "archetype": "Solo-Friendly Backpacker & Workcation Spot — safe budget stays, Wi-Fi cafes, and chill local vibe"},
      {"key": "OWLS_TRAVEL:WILDLIFE_HERITAGE_RIVER_ISLAND", "archetype": "Wildlife, Heritage Fort or River Escape — Dooars, Sundarbans edges, historic ruins, or tranquil riverbanks"},
      {"key": "OWLS_TRAVEL:REGIONAL_FOOD_TRAIL_CITY", "archetype": "Regional Indian Food-Trail Trip — traveling specifically for iconic local street food and heritage kitchens"},
  ]
  wildcard_pool = [
      {"key": "OWLS_WILDCARD:SNACK_DIM_PAURUTI_UPGRADE", "region": "CULINARY", "title": "MIDNIGHT KITCHEN HACK", "focus": "5-minute Kolkata-style crispy butter-pepper dim-pauruti (egg toast) with green chilli, onion & black salt — zero food-app delivery fee"},
      {"key": "OWLS_WILDCARD:TECH_PHONE_BATTERY_PRIVACY", "region": "WELLNESS", "title": "NIGHT TECH SHORTCUT", "focus": "2-minute phone settings audit before bed: stopping background battery-draining apps, turning off lock-screen OTP previews, and night-shift blue-light schedule"},
      {"key": "OWLS_WILDCARD:SNACK_SPICED_CHIRE_MURI_BOWL", "region": "CULINARY", "title": "MIDNIGHT KITCHEN HACK", "focus": "5-minute crunchy roasted chire (flattened rice) or jhalmuri upgrade with roasted peanuts, mustard oil, kasundi & lemon for guilt-free midnight munching"},
      {"key": "OWLS_WILDCARD:MONEY_LATE_NIGHT_APP_TRAP", "region": "WELLNESS", "title": "SMART MONEY HABIT", "focus": "Beating the midnight ₹450 impulse food-delivery & shopping-app trap with the 24-hour cart rule and small weekly UPI auto-save"},
      {"key": "OWLS_WILDCARD:NOSTALGIA_90S_CARTOONS_CRICKET", "region": "WELLNESS", "title": "MIDNIGHT NOSTALGIA", "focus": "Playful late-night throwback debating iconic 90s/2000s Indian TV cartoons, classic cricket moments, or unforgettable Bengali/Hindi cinema dialogues"},
      {"key": "OWLS_WILDCARD:SCIENCE_SLEEP_MYTHS_BRAIN", "region": "WELLNESS", "title": "WEIRD NIGHT SCIENCE", "focus": "Fascinating real sleep science: why 90-minute sleep cycles explain waking up groggy after 7 hours vs refreshed after 6 or 7.5 hours"},
      {"key": "OWLS_WILDCARD:TECH_SCAM_SHIELD_QUICK_CHECK", "region": "WELLNESS", "title": "DIGITAL SAFETY HACK", "focus": "30-second WhatsApp & UPI safety checklist for night owls: silencing unknown international calls, disabling auto-media downloads, and verifying fake delivery links"},
      {"key": "OWLS_WILDCARD:SNACK_ONE_MUG_BESAN_CHILLA", "region": "CULINARY", "title": "MIDNIGHT KITCHEN HACK", "focus": "7-minute crisp besan (gram flour) & ajwain savory tawa pancake with chopped onion and coriander — protein-packed midnight comfort"},
      {"key": "OWLS_WILDCARD:CAREER_LATE_SHIFT_BURNOUT_RESET", "region": "WELLNESS", "title": "LATE-SHIFT SURVIVAL", "focus": "Practical 10-minute 'brain shutdown' ritual after stressful office or study nights (writing tomorrow's top 3 tasks on paper so your brain stops looping in bed)"},
      {"key": "OWLS_WILDCARD:SPACE_ISRO_COSMOS_CURIOSITY", "region": "WELLNESS", "title": "COSMOS & SCIENCE", "focus": "Mind-blowing night-sky & space curiosity: how ISRO's low-cost orbital slingshots work or why stars twinkle differently on clear winter Kolkata nights"},
  ]
  comeback_pool = [
      {"key": "OWLS_COMEBACK:INJURY_OR_DROPPED_ATHLETE", "archetype": "Athlete returning from serious injury, slump, or selection rejection to win big"},
      {"key": "OWLS_COMEBACK:SMALL_TOWN_FOUNDER", "archetype": "Small-town Indian founder or innovator who failed early and built something remarkable"},
      {"key": "OWLS_COMEBACK:LATE_BLOOMER_RESTART", "archetype": "Late-bloomer or second-innings restart after career collapse or personal setback"},
      {"key": "OWLS_COMEBACK:GRASSROOTS_UNSUNG_HERO", "archetype": "Everyday grassroots Indian hero, scientist, teacher, or conservationist overcoming huge odds"},
  ]
  rashi_lens_pool = [
      {"key": "OWLS_RASHI:CAREER_BOSS_MOVES", "lens": "Career, Office & Study Moves (smart wins to grab or workplace traps to dodge tomorrow)"},
      {"key": "OWLS_RASHI:MONEY_IMPULSE_TRAPS", "lens": "Money, Spending & Practical Decisions (where to stay cautious or seize a small financial win)"},
      {"key": "OWLS_RASHI:RELATIONSHIPS_PATIENCE", "lens": "Relationships, Family & Conversations (when to speak up vs stay calm tomorrow)"},
      {"key": "OWLS_RASHI:ENERGY_COMMUTE_TIMING", "lens": "Energy, Commute & Lucky Timing (best focus window and mood reset for tomorrow)"},
  ]

  f_pick = _pick_fresh(cinema_ott_pool, 0)
  s_pick = _pick_fresh(sports_pool, 2)
  t_pick = _pick_fresh(travel_pool, 4)
  w_pick = _pick_fresh(wildcard_pool, 6)
  c_pick = _pick_fresh(comeback_pool, 8)
  r_pick = _pick_fresh(rashi_lens_pool, 10)

  return {
      "cinema_ott_pick": f_pick,
      "sports_angle_pick": s_pick,
      "travel_archetype_pick": t_pick,
      "midnight_wildcard_pick": w_pick,
      "comeback_archetype_pick": c_pick,
      "rashi_lens_pick": r_pick,
      "logged_keys": [f_pick["key"], s_pick["key"], t_pick["key"], w_pick["key"], c_pick["key"], r_pick["key"]],
  }


def build_edition_special_instructions(
    edition_slot: str,
    recently_aired: Optional[List[dict]] = None,
    keys: Optional[List[str]] = None,
) -> tuple[str, dict, int]:
  now_ist = datetime.now(IST)
  day_ctx = get_day_and_holiday_context(now_ist, edition_slot)
  if edition_slot == "MORNING":
    weather = fetch_live_india_weather()
    bullion = fetch_live_bullion_inr()
    nse = fetch_live_nse_movers()
    weather_news = fetch_topic_headlines(["weather", "rain", "IMD", "fog", "cold wave", "cyclone", "Metro", "Howrah", "Sealdah"])
    finance_wires = fetch_topic_headlines(["RBI", "UPI", "tax", "EPFO", "EMI", "bank", "sensex", "nifty"])
    rahu_kaal_by_weekday = {
        0: "7:30 AM to 9:00 AM IST",
        1: "3:00 PM to 4:30 PM IST",
        2: "12:00 PM to 1:30 PM IST",
        3: "1:30 PM to 3:00 PM IST",
        4: "10:30 AM to 12:00 PM IST",
        5: "9:00 AM to 10:30 AM IST",
        6: "4:30 PM to 6:00 PM IST",
    }
    live_astro_sources = fetch_live_utility_candidates("ASTROLOGY", keys=keys, limit=8)
    live_travel_sources = fetch_live_utility_candidates("TRAVEL", keys=keys, limit=8)
    live_data = {
        "day_and_holiday_context": day_ctx,
        "rahu_kaal_ist": rahu_kaal_by_weekday.get(now_ist.weekday(), "10:30 AM to 12:00 PM IST"),
        "scraped_astrology_sources": live_astro_sources,
        "upcoming_gold_occasion": get_upcoming_gold_occasion(now_ist),
        "scraped_travel_sources": live_travel_sources,
        "weekend_1hr_tours_fallback": [] if live_travel_sources else get_1hr_weekend_tour_picks(now_ist),
        "kolkata_and_regional_weather": weather,
        "bullion_rates_inr": bullion,
        "nse_gainers_losers": nse,
        "weather_and_transit_news": weather_news,
        "personal_finance_wires": finance_wires,
    }
    instructions = """
### ADDITIONAL MORNING MINI-REELS (PLANNED BUDGET: ~<<UTIL_TOTAL_MIN>> MIN | TARGET <<UTIL_TOTAL_W>>w | FLOOR <<UTIL_MIN_W>>w | CEILING <<UTIL_MAX_W>>w — ZERO RUSHING!):
Treat BOTH Segment #9 and Segment #10 as full, rich standalone mini-reels with lively back-and-forth between `ANANYA` & `MEERA`, cross-field insight, retention hooks, and smooth handoffs:
9. **Segment #9 — Complete Expanded Panchang & Daily Rashifal Mini-Reel for All 12 Signs (Target <<U0_TARGET_W>>w / ~<<U0_TARGET_SEC>>s | Range <<U0_MIN_W>>–<<U0_MAX_W>>w | `region: "ASTROLOGY"`, `category: "DAILY RASHIFAL"`, `source_article_id: "SPECIAL_ASTROLOGY"`):**
   - Persona: **Sharp, Relatable Life Coach & Astrologer** (`emotion: "COZY_INTIMATE"`, `voice_rate: "+0%"`, `voice_pitch: "+0Hz"`, `bgm_mood: "CULINARY_LIFESTYLE"`).
   - **ZERO greetings or robotic transitions** (NEVER say *"Good morning everyone"*, *"Welcome to your daily cosmic briefing"*, *"Continuing our 12 sign forecast"*, or *"Moving forward with celestial alignments"*).
   - **3 TO 4 COMPLETE LINES PER RASHI (MANDATORY — NEVER RUSH A SINGLE SIGN!):** Ground today's cues in `scraped_astrology_sources` when populated, giving **EVERY SINGLE ONE of the 12 signs 3 to 4 distinct spoken lines** paced to your planned beat budgets below: **(1) Career / Money / Study outlook**, **(2) Relationships / Mood / Specific trap to dodge today**, and **(3) Concrete practical action, timing cue, or grounding tip**! Weave a quick **#7 Progress Rehook** on Beat 3 reminding listeners that Kolkata weather, weekend travel, real gold bangle/necklace bills & Dalal Street setups are right behind this!
   - **MANDATORY 12-SIGN COVERAGE (NEVER SKIP A SINGLE SIGN!):** Leave `visual_stats: []` on ALL 4 Rashifal beats and spell **MESH** (NEVER `MASH`!). Exact planned beat budgets: **<<U0_BEAT_BUDGETS>>**:
     - Beat 1 (`HOOK_CARD`): State today's `rahu_kaal_ist` window (**#11 Countdown**) AND give a concrete prediction (win + trap) for EACH of **Mesh (Aries)**, **Brisha (Taurus)**, and **Mithun (Gemini)**.
     - Beat 2 (`STAT_CALLOUT`, `hero_stat: "12 RASHI GUIDE"`): **Karkat (Cancer)**, **Singha (Leo)**, **Kanya (Virgo)**
     - Beat 3 (`IMPACT_CARD`): **Tula (Libra)**, **Vrishchik (Scorpio)**, **Dhanu (Sagittarius)** + brief **#7** progress tease.
     - Beat 4 (`IMPACT_CARD`): **Makar (Capricorn)**, **Kumbha (Aquarius)**, **Meen (Pisces)** + smooth **#8 Bridge** into Kolkata Weather & Weekend Escape.
10. **Segment #10 — Expanded Weather + Travel, Cross-Field Bullion & Dalal Street Mini-Reel (Target <<U1_TARGET_W>>w / ~<<U1_TARGET_SEC>>s | Range <<U1_MIN_W>>–<<U1_MAX_W>>w | `region: "WEATHER"`, `category: "WEATHER, GOLD & STOCKS"`, `source_article_id: "SPECIAL_WEATHER"`):**
   - Emit **3 richly detailed beats** matching exact planned budgets (**<<U1_BEAT_BUDGETS>>** — ZERO mid-video greetings and ZERO `"Before we go"`!):
     - Beat 1 (`HOOK_CARD`, `emotion: "COZY_INTIMATE"`): **Dual-Lens Weather, All 4 Kolkata Zones & Full Mini-Travel Guide** — Open with **#18 Small Win First** or **#16 Contrast**, say **"this morning"** (NEVER *"tonight"*!), and speak **ALL 4 Kolkata zones** (**Alipore, Dum Dum, Salt Lake, and Behala**) with exact morning min °C and afternoon max °C + verified delta if available. Explain the **dual-lens impact** (commuter/joint/skin care vs. winter outing weather), contrast 2–3 key hill/metro stations (Darjeeling, Shantiniketan, Delhi/Mumbai), AND give a **real mini-travel guide** for 1 fresh getaway from `scraped_travel_sources` (or `weekend_1hr_tours_fallback` if empty): **route/travel time from Kolkata, realistic budget, 1 local dish to try, and 1 mist/crowd/timing caution**, then bridge smoothly (**#8**) into Bullion!
     - Beat 2 (`STAT_CALLOUT`, `emotion: "TENSE_URGENT"`): **Cross-Field Gold, Silver, Platinum & Diamond + Real Bangle/Necklace Bill Math** — Cite exact Kolkata 24K/22K Gold (10g), Silver (1kg), Platinum (10g), and 1-carat Diamond (studded base + certified natural ₹2.6–3.8L vs. IGI lab-grown ₹35–55K by 4Cs) driven through `upcoming_gold_occasion`. **MANDATORY REAL JEWELLERY BILL BREAKDOWN:** Calculate aloud what a family actually pays today to make a **10g–12g 22K Bengali bangle (*bala*)** OR a **20g–25g 22K festive necklace**, directly comparing a **branded Kolkata showroom like P.C. Chandra Jewellers** (exact 22K gold value + ~14%–20% showroom making charges + 3% GST + standardized HUID buyback peace of mind) vs. a **trusted local *para* or Bowbazar gold shop** (exact 22K gold value + ~8%–12% making charges + 3% GST — reminding buyers to check HUID hallmark & wastage clearly!). Unpack USD/INR + global cues + **buy-now vs. stagger verdict**, bridging smoothly (**#8**) into Dalal Street!
     - Beat 3 (`IMPACT_CARD`, `emotion: "TENSE_URGENT"`): **Dalal Street Macro + Buy/Avoid Setups + Two Scenarios (OBEY `day_and_holiday_context.market_calendar_rule`!)** — Give Nifty & Sensex levels + verified prev-close delta, explain **why** the leader/laggard moved, **MUST speak the exact #1 stock from `buy_recommendations` (with exact `buy_zone_inr` & `near_term_target_inr`) AND the exact #1 stock from `sell_avoid_recommendations` (with exact `current_price_inr`)**, close with **#10 Two Possible Endings** for the next trading open + *"for educational study only"*, and hand cleanly into the Outro debate! Put explicit `BUY:` / `AVOID:` chips in `screen_bullets`!
"""
    instructions += "\n" + get_rehook_20_prompt_block("MORNING")
    return instructions, live_data, 7

  if edition_slot == "EVENING":
    nse = fetch_live_nse_movers()
    bullion = fetch_live_bullion_inr()
    weather = fetch_live_india_weather()
    tomorrow_wires = fetch_topic_headlines(["tomorrow", "Supreme Court", "High Court", "match", "clash", "RBI", "ISRO"])
    ev_mood = dict(get_daily_story_situation(now_ist, "EVENING"))
    if not day_ctx.get("nse_market_open_today", True):
      h_lbl = day_ctx.get("public_holiday_name") or "Weekend"
      ev_mood["mood"] = f"{ev_mood.get('weekday', 'Today')} 7 PM {h_lbl} Holiday Unwind — markets closed today, festive gold checked, 1-hour getaway picked, and cozy 20-minute dinner."
    live_food_sources = fetch_live_utility_candidates("FOOD", keys=keys, limit=8)
    live_travel_sources = fetch_live_utility_candidates("TRAVEL", keys=keys, limit=8)
    live_data = {
        "day_and_holiday_context": day_ctx,
        "evening_wind_down_mood": ev_mood,
        "scraped_food_sources": live_food_sources,
        "todays_20min_dinner_fallback": {} if live_food_sources else get_daily_comfort_dinner(now_ist),
        "upcoming_gold_occasion": get_upcoming_gold_occasion(now_ist),
        "scraped_travel_sources": live_travel_sources,
        "weekend_1hr_tours_fallback": [] if live_travel_sources else get_1hr_weekend_tour_picks(now_ist),
        "market_closing_summary": nse,
        "bullion_prices_inr": bullion,
        "kolkata_and_regional_weather": weather,
        "tomorrows_watchlist_wires": tomorrow_wires,
    }
    instructions = """
### ADDITIONAL EVENING MINI-REELS (PLANNED BUDGET: ~<<UTIL_TOTAL_MIN>> MIN | TARGET <<UTIL_TOTAL_W>>w | FLOOR <<UTIL_MIN_W>>w | CEILING <<UTIL_MAX_W>>w — "7 PM WIND-DOWN" THREAD):
Weave Segments #6 and #7 as rich standalone mini-reels between **ANANYA** and **MEERA** obeying `day_and_holiday_context` (light affectionate banter allowed; NEVER mention "shutting your laptop" on Sat/Sun and NEVER say *"Before we go"*!):
6. **Segment #6 — Expanded Dalal Street & Cross-Field Bullion Mini-Reel (Target <<U0_TARGET_W>>w / ~<<U0_TARGET_SEC>>s | Range <<U0_MIN_W>>–<<U0_MAX_W>>w | `region: "BULLION"`, `category: "STOCKS & GOLD"`, `source_article_id: "SPECIAL_BULLION"`):**
   - Emit **2 richly detailed conversational beats** (`ANANYA` + `MEERA`, exact planned budgets: **<<U0_BEAT_BUDGETS>>**, `bgm_mood: "BREAKING_TENSION"`):
     - Beat 1 (`HOOK_CARD`, `emotion: "TENSE_URGENT"`): **OBEY `day_and_holiday_context.market_calendar_rule`!** Cite Nifty & Sensex levels + verified prev-close delta, unpack the sector/macro driver, **MUST speak the exact #1 stock from `buy_recommendations` (with exact `buy_zone_inr` & `near_term_target_inr`) AND the exact #1 stock from `sell_avoid_recommendations` (with exact `current_price_inr`)**, lay out **#10 Two Possible Endings** for the next open + *"for educational study only"*, and bridge smoothly (**#8**) into Bullion! Put `BUY:` / `AVOID:` chips in `screen_bullets`!
     - Beat 2 (`STAT_CALLOUT`, `emotion: "COZY_INTIMATE"`): Cite exact 24K/22K Gold (10g), Silver (1kg), Platinum (10g), and 1-carat Diamond (studded base + Natural ₹2.6–3.8L / Lab-grown ₹35–55K 4Cs note) tied to `upcoming_gold_occasion`. **MANDATORY REAL JEWELLERY BILL BREAKDOWN:** Break down the real out-of-pocket bill today for a **10g–12g 22K Bengali bangle (*bala*)** or **20g–25g 22K necklace** comparing a **branded Kolkata showroom like P.C. Chandra Jewellers** (~14%–20% making + 3% GST + HUID buyback assurance) vs. a **local *para* / Bowbazar gold shop** (~8%–12% making + 3% GST, verifying HUID hallmark & wastage), unpack USD/INR + global cues + buy-now vs. stagger verdict, bridging smoothly (**#8**) into Weather!
7. **Segment #7 — Expanded Tonight's Chill + Escape, 20-Min Dinner Craft & Tomorrow's Watchlist Mini-Reel (Target <<U1_TARGET_W>>w / ~<<U1_TARGET_SEC>>s | Range <<U1_MIN_W>>–<<U1_MAX_W>>w | `region: "WEATHER"`, `category: "WEATHER & TONIGHT"`, `source_article_id: "SPECIAL_WEATHER"`):**
   - Emit **3 vivid, unhurried beats** matching exact planned budgets (**<<U1_BEAT_BUDGETS>>**):
     - Beat 1 (`HOOK_CARD`, `emotion: "COZY_INTIMATE"`, `bgm_mood: "AMBIENT_NIGHT"`): Use ONLY `last_night_or_tonight_chill_min_c` for tonight's chill and `tomorrow_afternoon_warm_max_c` for tomorrow's afternoon warmth. Speak **ALL 4 Kolkata zones** (**Alipore, Dum Dum, Salt Lake, and Behala**) with exact tonight min & tomorrow max °C, weigh the **dual-lens impact** (commute/skin/joints vs. crisp evening outing), contrast 2–3 hill/metro cities, AND pitch 1 fresh getaway from `scraped_travel_sources` (or `weekend_1hr_tours_fallback` if empty) with **route, time/budget math, local dish, and mist/crowd tip** — bridging smoothly (**#8**) into dinner!
     - Beat 2 (`STAT_CALLOUT`, `emotion: "PROUD_TRIUMPHANT"`, `bgm_mood: "CULINARY_LIFESTYLE"`): Pick **1 fresh, unrepeated homemade Bengali/Indian dinner dish directly from `scraped_food_sources`** (or `todays_20min_dinner_fallback` if empty). Walk through **ALL the easy steps end-to-end** (exact ingredients -> prep -> pan heat & spice sequence -> timing/aroma cue -> plating), flavour pairing, seasonal bazaar shortcut, AND a quick medical/digestion caution (who should modify for acidity/diabetes/late-night heaviness) — bridging smoothly (**#8**) into Tomorrow's Watchlist!
     - Beat 3 (`IMPACT_CARD`, `emotion: "TENSE_URGENT"`, `bgm_mood: "AMBIENT_NIGHT"`): **Tomorrow's 3-Point Citizen Watchlist (#19 Reveal Piece by Piece)** — Preview 3 concrete triggers hitting middle-class households tomorrow morning and why each matters, handing smoothly into the Outro debate (NEVER say *"Rest up well"*, *"Good night"*, or *"We'll see you tomorrow morning"* here!).
"""
    instructions += "\n" + get_rehook_20_prompt_block("EVENING")
    return instructions, live_data, 7

  if edition_slot == "PINK_BULLETIN":
    weather = fetch_live_india_weather()
    held_prev = load_held_achievement()
    pink_guest_info = get_daily_global_guests(now_ist, "PINK_BULLETIN")
    pink_bone = ensure_episode_blueprint("PINK_BULLETIN")
    pink_story = dict(pink_bone.get("story_situation") or get_daily_story_situation(now_ist, "PINK_BULLETIN"))
    _bg_lane = str((pink_bone.get("bone_categories") or {}).get("BEAUTY_GLOBAL") or "")
    _is_indian_ritual_lane = bool(re.search(
        r"\b(himalayan|bengali|indian|ayurvedic|thakuma|kitchen|pantry|bridal|seasonal|post-travel|chafing|lip\s*&\s*hand|scalp-massage|botanical\s+hair)\b",
        _bg_lane,
        re.I,
    ))
    _lane_guest_map = (
        (r"\b(australia|australian|spf)\b", {"name": "CHLOE", "voice_accent": "AUSTRALIA", "origin": "Melbourne, Australia", "backstory": "Australian remote-worker living in Kolkata who swears by non-chalky SPF layering", "ritual_hint": "Australian non-chalky SPF layering & kakadu-plum Vitamin C glow"}),
        (r"\b(japan|japanese|kyoto|tokyo|rice[\s-]water|camellia)\b", {"name": "YUKI", "voice_accent": "JAPAN", "origin": "Kyoto, Japan", "backstory": "Japanese textile designer working with Bengal weavers who shares her grandmother's Kyoto ritual", "ritual_hint": "Kyoto diluted fermented rice-water & camellia oil glow"}),
        (r"\b(korea|korean|seoul|k[\s-]beauty|glass[\s-]skin)\b", {"name": "MINJI", "voice_accent": "KOREA", "origin": "Seoul, South Korea", "backstory": "Korean UX designer living in Kolkata who adapted her Seoul glow routine for Bengal weather", "ritual_hint": "Korean fermented rice & green-tea barrier layering"}),
        (r"\b(france|french|paris|lyon|europe|european|thermal)\b", {"name": "CAMILLE", "voice_accent": "FRANCE", "origin": "Lyon, France", "backstory": "French art student staying in Kolkata who swears by minimalist pharmacy skincare", "ritual_hint": "French 2-step thermal mist & cold-cream barrier ritual"}),
        (r"\b(africa|african|middle\s+east|shea|baobab|morocc)\b", {"name": "AMARA", "voice_accent": "NIGERIA", "origin": "Lagos, Nigeria", "backstory": "Nigerian tech consultant visiting Kolkata who loves raw botanical skincare", "ritual_hint": "West African unrefined shea-butter & botanical winter glow"}),
        (r"\b(uk\b|london|british|ireland|irish)\b", {"name": "SOPHIE", "voice_accent": "UK", "origin": "London, UK", "backstory": "British designer visiting family in Kolkata who brings cold-weather barrier rescue habits", "ritual_hint": "London oat-milk cleanse & rosehip winter skin rescue"}),
        (r"\b(singapore|philippines|southeast\s+asia|asian)\b", {"name": "MEI", "voice_accent": "SINGAPORE", "origin": "Singapore", "backstory": "Singaporean food writer living in India who knows humidity-proof Asian glow tricks", "ritual_hint": "Singapore pearl-barley & aloe cooling skin-plumping routine"}),
    )
    matched_lane_guest = next((g_d for pat_g, g_d in _lane_guest_map if re.search(pat_g, _bg_lane, re.I)), None)
    active_pink_guest = None if _is_indian_ritual_lane else (matched_lane_guest or pink_guest_info["global_beauty_guest"])
    live_data = {
        "day_and_holiday_context": day_ctx,
        "todays_story_situation": pink_story,
        "todays_save_checkpoint_line": pick_save_checkpoint_line(
            "PINK_BULLETIN",
            now_ist.strftime("%Y-%m-%d"),
            "fashion, global rituals, body care, smart nutrition, filming tips, cinema and our growth story",
        ),
        "todays_bone_blueprint": pink_bone,
        "todays_global_guest": active_pink_guest,
        "live_kolkata_and_india_weather": weather,
        "yesterdays_saved_achievement_if_any": held_prev,
        "all_ott_and_anime_tiers": [
            "By Language: Bengali, Hindi, Malayalam, Tamil, Telugu, Korean/Asian, English & Global (Sub vs Dub)",
            "By Genre: Feel-Good Comedy/Rom-Com, Family/Relationship Drama, Suspense/Crime/Mystery, Biopic/Period, Cozy/Healing Anime, Short/YouTube Originals",
            "Platforms: Netflix, Prime Video, Hoichoi, JioHotstar, SonyLIV, ZEE5, Crunchyroll, Muse India YouTube, TVF",
        ],
    }
    instructions = """
### THE PINK BULLETIN — COMFORTING, INTIMATE 2-SISTER SAFE SPACE FOR GIRLS (SEGMENTS 1–7) + SEGMENT 8 BONUS:
**CAST, AGE & ROOM TEMPERATURE:** Strictly **2 close Bengali sisters** — **NANDINI** (elder sister, around 35, `Didi`) & **SOHINI** (younger sister, in her 20s) (`voice_accent: "INDIA"`) — creating a **deeply comforting, intimate, soothing sisterly safe space for girls** where every worry, grooming question, outfit doubt, body/cycle care issue, or dream feels heard, understood, and gently solved without judgment! An **international female guest** (`todays_global_guest`) may join naturally in Segment #3. NEVER say *"long time no see"*, NEVER let Nandini call Sohini *"Didi"*, and NEVER speak `"1.5x"` or `"1.3x"` aloud!
- **TRUE BONE -> MEAT STORY SPINE RULE (MANDATORY — NEVER WRITE 8 DISCONNECTED LISTICLES!):**
  - **THE BONE (Skeleton) = `[todays_story_situation]` + `[todays_bone_blueprint.bone_categories]`.**
  - **THE MEAT (Flesh) = Real scraped facts, tips, cuts, recipes, workouts, and `/10` reviews from `SOURCE BRIEFS`** attached directly onto that skeleton so the episode plays as **ONE living, continuous afternoon story** between Nandini and Sohini:
    * **Setup (~1-Min Intro Turn 0 + Segment #1 Turn 1):** Drop listeners immediately into **`todays_story_situation`** (e.g. Sohini panicking over *Cousin's Biye Bari in 3 Days* / *Office Annual Party* / *Raiding Ma's Vintage Saree Trunk*) before delivering Segment #1's real meat as Step 1 of solving today's situation.
    * **Running Callbacks (Segments #2 through #7):** Deliver 100% concrete Step 1 meat for each drawn `bone_categories` slot AND weave a crisp 1-line natural callback to **`todays_story_situation`** on entry or handoff (e.g., how this drape, global ritual, posture fix, bloat-free snack, camera angle, or unwind watch fits right into today's exact event!).
    * **Warm Payoff (Segment #8 + Outro):** Resolve **`todays_story_situation`** warmly before signing off so the episode feels like one real, memorable sisterly afternoon.
- **BODY, BREAST, CYCLE & INTIMATE CARE WOVEN NATURALLY:** Whenever a drawn category touches breast firmness/sagging, bra fitting, nipple itching, menstrual cramps, burning urination/UTI, vaginal/intimate hygiene, or postpartum/hormonal care, address it openly, compassionately, and Reels-safely right inside Grooming, Fashion, Movement, Nutrition, Rituals, or Filming & Portraits—relying strictly on vetted medical guidance and calmly advising a gynaecologist for persistent burning, itching, discharge changes, or lumps.
- **FILMING & PORTRAITS (SEGMENT #6) + GENRE/LANGUAGE FILM & OTT (SEGMENT #7):** Frame Segment #6 broadly as **Filming & Portraits** (poses, framing, lighting, short video/reels, or digital presence per `todays_bone_blueprint.bone_categories.SELFIE`), and curate Segment #7 by **genre and language** per `todays_bone_blueprint.bone_categories.OTT`.
- **AUTHENTIC BENGALI + ENGLISH PAIRING:** On first mention of any Bengali word, pair the true Bengali word immediately with its English meaning (e.g. *narkel tael*—pure coconut oil, *tok doi*—plain curd, *chhena*—fresh cottage cheese, *aanchal*—saree end-drape).

- **SISTERLY INTIMACY & WARMTH LOCK (MANDATORY EVEN DURING DEEP RESEARCH & REHOOKS!):**
  - Expanding cross-field clinical, dermatological, nutrition, styling, and budget depth MUST **NEVER** turn Pink Bulletin into a cold textbook lecture or harsh debate!
  - Every medical caution, patch-test warning, myth-busting rehook, or cost-per-wear tip MUST sound like **two deeply affectionate Bengali sisters sitting side-by-side** (*"Come sit here, Sohini..."*, *"Wait, before you try that—let me save your skin from the mistake I made last winter..."*). Pushback is always warm, protective, and gently teasing—NEVER sharp or preachy!
- **IN-SCENE EVENT-PREP OPENER (`intro_beat` — TARGET <<INTRO_TARGET_W>>w | RANGE <<INTRO_MIN_W>>–<<INTRO_MAX_W>>w | <<INTRO_TURNS>> TURNS | ~<<INTRO_TARGET_SEC>>s alternating `NANDINI` & `SOHINI` — ZERO NEWS-ANCHOR TONE!):**
  - Set `intro_beat.screen_headline` to a short 2–4 word **EVENT-PREP TITLE** matching `todays_story_situation` (e.g., `"BIYE BARI IN 3 DAYS"`, `"ANNAPRASHAN PREP"`, `"PARTY READY TONIGHT"` — NEVER `"PINK HEADLINES"`!).
  - **Turn 0 (`NANDINI`, `sfx_cue: "chime"`):** Open **in the middle of the real bedroom panic/prep** of **`todays_story_situation`** (*"Sohini, stop tossing sarees on the bed—breathe! Let's sort everything step-by-step right now."* — NEVER say *"Full breakdown starts right now"* or *"packed into today's Pink Bulletin"*!).
  - **Turns 1–8 (1 natural <<INTRO_CARD_MIN_W>>–<<INTRO_CARD_MAX_W>> word sisterly prep-checklist teaser per step #1 through #8, alternating `SOHINI` & `NANDINI`):** Sound like two sisters ticking through their real prep list for the event (skin -> outfit/bag -> ritual -> energy/routine -> snack -> photo check -> post-event unwind -> life/money win), tagging literal `sfx_cue` (`sparkle`, `cooking`, `levelup`, `heartwarm`, `chime`, `whoosh`, `achievement`).
  - **STRICT ZERO-PRESENTER BAN ACROSS ALL 8 SEGMENTS:** NEVER say *"our next segment"*, *"two pillars left"*, *"bonus achiever story"*, *"let's move on to..."*, *"let's dive into our watchlist reviews"*, *"full breakdown starts right now"*, or *"that wraps up..."*. Transition purely through **physical action in the room** (putting down the comb, trying on the blouse, taking a bite of curd, checking the mirror/phone) as you actively prepare for **`todays_story_situation`**!
  - Put **1 crisp 4–6 word tagline** in `intro_beat.card_takeaways` (e.g. `["Two sisters prepping together live"]`).

*(FULL MINI-REEL EXPANSION — PLANNED SHOW ALLOCATION: **<<PILLAR_SUMMARY>>** — each pillar plays as a complete sisterly mini-reel with hook -> deep cross-field how/why & who-should-avoid cautions -> smooth affectionate transition into the next pillar! Include a warm **#7 Progress Check-In** around Segment #4 and Segment #7!)*

1. **Segment #1 — Lead Care, Grooming, Life or Everyday Fix (`region: "BEAUTY_WEATHER"`, `category: "SELF-CARE & LIFE"`, `source_article_id: "SPECIAL_BEAUTY_WEATHER"` | Elastic slides per `MASTER_SHOW_PLAN`):**
   - **BUILD DIRECTLY AROUND `todays_bone_blueprint.bone_categories.BEAUTY_WEATHER`:** Adapt warmly to today's drawn category using `SOURCE BRIEFS` + deeper dermatological/home research! Keep any body/intimate care compassionate, vetted, and Reels-safe (advising a gynaecologist for persistent symptoms).
   - Unpack the core problem, step-by-step Kolkata/home fix, and one common mistake cleanly across your planned slides (opening inside `todays_story_situation`), ending the **final slide** with a clean standalone turn: `"Follow The AI Newsroom, we have more."` (never mash it into Segment #2!).

2. **Segment #2 — Fashion, Fit & Styling (`region: "FASHION"`, `category: "FASHION & STYLING"`, `source_article_id: "SPECIAL_FASHION"` | Elastic slides per `MASTER_SHOW_PLAN`):**
   - Do NOT repeat any `"Save this reel"` or Follow line here — launch straight into Segment #2's hook.
   - **BUILD DIRECTLY AROUND `todays_bone_blueprint.bone_categories.FASHION`:** Detail practical cuts, drapes, stitches, tailoring tweaks, or fit checks from `SOURCE BRIEFS` + deeper styling research, plus 2 specific color/fabric pairings (`COLOR + COLOR` chips in `screen_bullets`), bridging into Segment #3.

3. **Segment #3 — Beauty & Self-Care Rituals (`region: "BEAUTY_GLOBAL"`, `category: "BEAUTY RITUALS"`, `source_article_id: "SPECIAL_BEAUTY_GLOBAL"` | Elastic slides per `MASTER_SHOW_PLAN`):**
   - **BUILD DIRECTLY AROUND `todays_bone_blueprint.bone_categories.BEAUTY_GLOBAL`:** If `todays_global_guest` is present (not `null`), the guest **MUST actually speak 2–3 natural turns** (`speaker: <GUEST NAME>`, matching `voice_accent`) — NEVER announce a guest in Segment #2 or #3 unless she actually speaks! If `todays_global_guest` is `null`, keep it strictly Nandini & Sohini with ZERO mention of any foreign guest name. Explain exact step-by-step measurements/timing AND give our own researched Kolkata home-kitchen or local-bazaar swap (true Bengali + English names, ZERO mention of `"1.5x"`!).

4. **Segment #4 — Fitness, Body Care & Mindset (`region: "LADIES_GYM"`, `category: "BODY & MOVEMENT"`, `source_article_id: "SPECIAL_LADIES_GYM"` | Elastic slides per `MASTER_SHOW_PLAN`):**
   - **BUILD DIRECTLY AROUND `todays_bone_blueprint.bone_categories.LADIES_GYM`:** Pair practical gym/routine guidance with a **zero-equipment home option** (`SOHINI` & `NANDINI` debating and problem-solving together). Populate `visual_stats` (`["FOCUS: ...", "HOME OPTION: ...", "ROUTINE: ...", "WHY IT HELPS: ..."]`).

5. **Segment #5 — Food, Cycle & Smart Nutrition (`region: "EATING_HABITS"`, `category: "SMART NUTRITION"`, `source_article_id: "SPECIAL_EATING_HABITS"` | Elastic 2–3 slides per `MASTER_SHOW_PLAN`):**
   - **BUILD DIRECTLY AROUND `todays_bone_blueprint.bone_categories.EATING_HABITS`:** First empathize with the exact body fatigue/craving/bloat problem, then give **ALL the easy homemade cooking/prep steps end-to-end** using **fresh everyday Bengali/Indian kitchen staples** (so if a scraped seed recipe uses canned chickpeas, canned tomatoes, paprika, or olive oil, adapt it into fresh tomatoes, soaked chhola/dal, mustard oil/ghee, jeera, turmeric, and tok doi—NEVER recommend canned food as "Bengali home eating", and keep prep-time math consistent!). Explain exact nutrients & why they support a woman's body, plus who should modify/consult a doctor. Populate `visual_stats` (`["HOME PICK: ...", "WHAT IT HAS: ...", "WHY FOR WOMEN: ...", "BEST TIMING: ..."]`).

6. **Segment #6 — Filming, Portraits & Digital Presence (`region: "SELFIE"`, `category: "FILMING & PORTRAITS"`, `source_article_id: "SPECIAL_SELFIE"` | Elastic 2–3 slides per `MASTER_SHOW_PLAN`):**
   - **BUILD DIRECTLY AROUND `todays_bone_blueprint.bone_categories.SELFIE`:** Start with the exact frustrating photo/video problem (harsh shadows, washed-out skin, awkward arms), walk through exact angle, lighting, framing, portrait look created, and privacy habits tied to `todays_story_situation`, bridging into Segment #7.

7. **Segment #7 — Culture, OTT, Anime, Books or Budget Getaways (`region: "OTT"`, `category: "CULTURE & PICKS"`, `source_article_id: "SPECIAL_PINK_OTT"` | Elastic 3–4 slides per `MASTER_SHOW_PLAN`):**
   - **BUILD STRICTLY AROUND `todays_bone_blueprint.bone_categories.OTT`:**
     * If today's drawn lane is **Travel / Staycations / Homestays / Outings / Books / Podcasts**, stay 100% on that exact lane (name 2–3 real destinations/homestays/books/podcasts with realistic Kolkata budget/route math, safety tips & honest `/10` sisterly verdicts — NEVER hijack it with movies or anime!).
     * If today's drawn lane is **Films / OTT / Anime / K-Drama**, cover 2–3 real named films/series + 1 anime/secondary pick (`beat_region: "ANIME"`) with warm debated `/10` ratings, exact titles in `screen_headline`, and platform/genre/verdict rows in `visual_stats`.

8. **Segment #8 — BONUS SEGMENT: Career, Money, Gold Smarts, Rights or Named Woman Achiever (`region: "WOMEN_WINS"`, `category: "WOMEN'S GROWTH"`, `source_article_id: "SPECIAL_WOMEN_WINS"` | Elastic 2–4 slides per `MASTER_SHOW_PLAN`):**
   - **BUILD DIRECTLY AROUND `todays_bone_blueprint.bone_categories.WOMEN_WINS`:** Feel the real barrier/struggle first, unpack the complete cross-domain breakdown & actionable steps (speaking any real woman achiever's FULL REAL NAME, location, and numbers aloud; if the drawn lane is Gold & Jewellery Buying Smarts, include a concrete **10g bangle / 20g necklace bill comparison between branded showrooms like P.C. Chandra Jewellers vs. trusted local Kolkata gold shops** with making charges + 3% GST + HUID check!), and tease tomorrow's bonus story cleanly in `held_for_tomorrow_achievement`.

- **OUTRO BEAT (`outro_beat` — TARGET <<OUTRO_TARGET_W>>w | RANGE <<OUTRO_MIN_W>>–<<OUTRO_MAX_W>>w across <<OUTRO_TURNS>> turns @ <<OUTRO_WPT>>w/turn + VISUAL A-vs-B POLL):**
  - `SOHINI` (`INDIA`, `COZY_INTIMATE`) asks `your_voice_debate_cta` (relatable either/or women's question).
  - `NANDINI` (`INDIA`, `COZY_INTIMATE`) closes warmly: *"Follow Pink Bulletin on The AI Newsroom for beauty, fashion, fitness, smart eating and women's wins—meet us tomorrow at 2 PM, and catch Quick Evening Bites at 7 PM and Owl's Box tonight!"*
  - Put the 2 short poll choices in `outro_beat.screen_bullets` strictly prefixed with `A:` and `B:` (e.g., `["A: CLASSIC HANDLOOM", "B: INDO-WESTERN FUSION"]`).
"""
    instructions += "\n" + get_rehook_20_prompt_block("PINK_BULLETIN")
    return instructions, live_data, 8

  # OWLS_BOX (24-Hr Nightly — 5 Kindergarten Hostel Besties, Bone -> Meat, NO International Guest)
  weather = fetch_live_india_weather()
  owls_guests = get_daily_global_guests(now_ist, "OWLS_BOX")
  owls_bone = ensure_episode_blueprint("OWLS_BOX")
  owls_story = dict(owls_bone.get("story_situation") or get_daily_story_situation(now_ist, "OWLS_BOX"))
  live_astro_owls = fetch_live_utility_candidates("ASTROLOGY", keys=keys, limit=6)
  live_data = {
      "day_and_holiday_context": day_ctx,
      "todays_story_situation": owls_story,
      "scraped_astrology_sources": live_astro_owls,
      "todays_save_checkpoint_line": pick_save_checkpoint_line(
          "OWLS_BOX",
          now_ist.strftime("%Y-%m-%d"),
          "sports, night kitchen cravings, weather, late-night curiosity, bedtime care and 12-Rashi",
      ),
      "todays_bone_blueprint": owls_bone,
      "todays_global_guests": owls_guests,
      "live_kolkata_and_india_weather": weather,
      "all_ott_and_anime_tiers": [
          "Cinema by Language: Bengali, Hindi, Malayalam, Tamil, Telugu, Regional Indian, Hollywood, Korean/Japanese & Global",
          "OTT by Genre & Language: Crime, Suspense, Sci-Fi, Comedy, Courtroom, Docu-Series across Netflix, Prime, Hoichoi, JioHotstar, SonyLIV, ZEE5, YouTube",
          "Anime & LitRPG: Shonen, Seinen, Cyberpunk, Sports, Cozy, System/Cultivation/Dungeon/Isekai/Progression LitRPG",
      ],
  }
  instructions = """
### OWL'S BOX — INTIMATE & FRIENDLY SHARED HOSTEL-ROOM UNWIND (5 KINDERGARTEN BEST FRIENDS | SEGMENTS 1–5 + SEGMENT 6 WIND-DOWN):
ZERO hard politics, ZERO murders/arrests/scams, ZERO war news. **CONTENT IS FOR EVERYONE AWAKE — ZERO GENDER FILTERS!**
- **CAST & ROOM TEMPERATURE (STRICTLY NO INTERNATIONAL GUESTS!):** **SHREYA**, **KOEL**, **MOHUA**, **RIYA**, and **PUJA** (`voice_accent: "INDIA"` ONLY) are **4 to 5 lifelong best friends since kindergarten days who live together in the same shared hostel room**. Their vibe is **intimate and friendly**—unguarded, close-quarters midnight chatter from pushed-together hostel beds, finishing each other's jokes and sharing candid late-night confessions like best friends who know each other inside out, gently helping everyone listening unwind before sleep! NEVER invite a foreign/international guest on Owl's Box! (`DIDI` with `ELDER_INDIA` may optionally join Beat 1 of Segment #6 for bedtime comfort.)
- **BONE -> MEAT RULE (ZERO HARDCODED SLIDE COUNTS):** Build all 6 segments dynamically using `MASTER_SHOW_PLAN` around today's randomized broad lanes inside **`todays_bone_blueprint.bone_categories`**:
  1. **Segment #1 (`OTT` / `ANIME`):** Cinema by language (`CINEMA`), Anime or LitRPG subgenre (`ANIME`), and OTT by genre & language (`OTT`) — all with debated `/10` verdicts.
  2. **Segment #2 (`SPORTS_OTT`):** Indian & International Sports Adda (`SPORTS_OTT`).
  3. **Segment #3 (`CULINARY`):** Night Kitchen by food genre (`CULINARY`) — including what elevates taste, quick hostel swaps, and who should avoid/modify it late at night.
  4. **Segment #4 (`WEATHER` / `WELLNESS`):** Live Weather check (`live_kolkata_and_india_weather`) + Tech/Money/Work/Curiosity wildcard (`WELLNESS`).
  5. **Segment #5 (`WELLNESS`):** Late-Night Curiosity, History, Science, Pop-Culture or Work/Life Debate (`LATE_CURIOSITY_2`).
  6. **Segment #6 (`REMEDY` / `ASTROLOGY`):** Everyday Bedtime Remedy & Wind-Down for anyone awake (`REMEDY` — NEVER say `"gender neutral"` aloud!) + Tomorrow's complete 12-Rashi Sneak Peek across all 12 signs.
- **DAY & HOLIDAY AWARENESS:** Obey `day_and_holiday_context`! On weekdays, lean into tired after-work unwinding (*"Survived the commute?"*, *"My eyes are burning from screens"*). On Saturday/Sunday, match weekend energy.
- **TRUE BONE -> MEAT HOSTEL STORY SPINE RULE (MANDATORY — NEVER WRITE 6 DISCONNECTED SEGMENTS!):**
  - **THE BONE (Skeleton) = `[todays_story_situation]` + `[todays_bone_blueprint.bone_categories]`.**
  - **THE MEAT (Flesh) = Real scraped `/10` cinema/anime/OTT verdicts, sports turns, late-night hostel recipes, live Kolkata weather, tech/curiosity facts, and bedtime care from `SOURCE BRIEFS`** attached directly onto that skeleton so the entire episode unfolds as **ONE living, unforgettable late-night hostel story** among kindergarten besties (`SHREYA`, `KOEL`, `MOHUA`, `RIYA`, `PUJA`):
    * **Setup (~1-Min Intro Turn 0 + Segment #1 Beat 1 Turn 1):** Drop listeners immediately into **`todays_story_situation`** (e.g., *Hostel Power-Cut Rooftop Breeze Adda*, *Nearby Marriage-Hall Band Keeping Hostel Up*, *Early-Morning Airport Cab Hostel Wait-Out*, *Month-End Broke Hostel Home-Theater Night*) before firing Segment #1's real `/10` entertainment meat.
    * **Running Callbacks (Segments #2 through #5):** Deliver 100% concrete Step 1 meat for each drawn `bone_categories` slot AND weave a crisp 1-line natural hostel callback to **`todays_story_situation`** on entry or handoff so the whole room feels alive inside tonight's exact plot.
    * **Soothing Payoff (Segment #6 + Outro):** Ease tonight's hostel chaos gently into calm sleep remedies, tomorrow's 12-Rashi peek, and warm goodnights.
- **KINDERGARTEN-FRIENDS HOSTEL WARMTH LOCK (MANDATORY EVEN DURING DEEP RESEARCH & REHOOKS!):**
  - Expanding film/anime craft, sports tactics, culinary/nutrition cautions, live tech/UPI tests (#15), and curiosity depth MUST **NEVER** sound like a formal podcast panel or loud news-desk argument!
  - Every disagreement (`/10` ratings, sports calls, delivery-vs-kettle math) MUST feel like **lifelong best friends laughing across pushed-together hostel beds**—affectionate teasing, shared nostalgia, and easy camaraderie that tapers softly into peaceful bedside calm on Segment #6 and Outro!
- **MINI-REEL "HIGHLIGHTS" OPENER (`intro_beat` — TARGET <<INTRO_TARGET_W>>w | RANGE <<INTRO_MIN_W>>–<<INTRO_MAX_W>>w | <<INTRO_TURNS>> TURNS | ~<<INTRO_TARGET_SEC>>s rotating across `SHREYA`, `KOEL`, `MOHUA`, `RIYA`, `PUJA`, ZERO "SAVE"!):**
  - Set `intro_beat.screen_headline` to **`"TONIGHT'S LINEUP"`**.
  - **Turn 0 (`SHREYA`, `sfx_cue: "chime"`):** Drop straight into **`todays_story_situation`** hooking Segment #1 directly (NEVER say *"Welcome to"* or *"Let's check what made"*).
  - **Turns 1–6 (1 crisp <<INTRO_CARD_MIN_W>>–<<INTRO_CARD_MAX_W>> word teaser per segment #1 through #6):** Vary rehook styles across cards (mix #2 unexpected twist, #6 guess, #9 myth-bust, #14 shock score, #16 contrast — NEVER repeat identical `[Fact] + [Question]?` phrasing!) and tag a literal `sfx_cue` (`sparkle`, `cheer`, `cooking`, `wind`, `chime`, `crickets`).
  - Put **1 crisp 4–6 word tagline** in `intro_beat.card_takeaways` (e.g. `["Tonight's hostel adda highlights"]`).
- Keep full comforting, unhurried runtime following each slide's exact `turns` and `words_per_turn` in `MASTER_SHOW_PLAN`'s `slide_budgets`, rotating naturally across **`SHREYA`, `KOEL`, `MOHUA`, `RIYA`, and `PUJA`** (`voice_accent: "INDIA"` ONLY — ZERO international guests!) AND **2 to 3 crisp `card_takeaways`** (5–8 words each) on every beat!

*(FULL MINI-REEL EXPANSION — PLANNED SHOW ALLOCATION: **<<PILLAR_SUMMARY>>** — each pillar plays as a complete hostel mini-reel with hook -> deep cross-field craft/cautions/live-test -> smooth friendly transition into the next pillar! On Segment #6, split Remedy + 12-Rashi cleanly across its planned slides so zero zodiac signs are ever rushed! Include a warm **#7 Progress Check-In** around Segment #3 and Segment #5!)*

1. **Segment #1 — Multi-Title Cinema, Anime/LitRPG & OTT Critics' Hostel Debate (`region: "OTT"`, `category: "CINEMA, OTT & ANIME"`, `source_article_id: "SPECIAL_OWLS_OTT"` | Elastic 3–5 slides per `MASTER_SHOW_PLAN`):**
   - **CRITICAL EXACT-TITLE MANDATE:** On EVERY slide, put the **EXACT REAL MOVIE / ANIME / LITRPG / SERIES TITLE** in `screen_headline`, speak the title + platform aloud in Turn 1, and put `TITLE: <Exact Name>` in `visual_stats` (never repeat the `/10` score inside `VERDICT:`). Zero overlap with Pink Bulletin!
   - **MULTI-TITLE & CRITICS' DEBATE MANDATE:** Pack **3 to 5 real named titles** across **Cinema (`CINEMA`)**, **Anime or LitRPG (`ANIME`, `beat_region: "ANIME"`, `beat_category: "ANIME & LITRPG"` — NO foreign guest!)**, and **OTT (`OTT`)** with a lively, playful **hostel critics' debate** (comparing critic scores vs. real audience hype, pacing/writing/acting craft, sub vs. dub, Bengali/Indian storytelling pride, ticket vs. OTT ROI, and conflicting roommate `/10` verdicts!), ending the **final slide** with a clean standalone turn: `"Follow The AI Newsroom, we have more."` STRICTLY entertainment ONLY!

2. **Segment #2 — Indian & International Sports Adda (`region: "SPORTS_OTT"`, `category: "SPORTS ADDA"`, `source_article_id: "SPECIAL_OWLS_SPORTS"` | Elastic 2–3 slides per `MASTER_SHOW_PLAN`):**
   - Do NOT repeat any `"Save this reel"` or Follow line here — launch straight into Segment #2's sports hook.
   - **BUILD DIRECTLY AROUND `todays_bone_blueprint.bone_categories.SPORTS_OTT`:** Unpack tactical turning points, pitch/weather/injury workload, history, and playful hostel couch debate from `SOURCE BRIEFS` + deeper match research across your planned slides, bridging into tonight's kitchen cravings. Fill 4-row scorecard `visual_stats`.

3. **Segment #3 — Night Kitchen: Complete Easy End-to-End Recipe (`region: "CULINARY"`, `category: "NIGHT KITCHEN"`, `source_article_id: "SPECIAL_OWLS_KITCHEN"` | Elastic 2–3 slides per `MASTER_SHOW_PLAN`):**
   - **BUILD DIRECTLY AROUND `todays_bone_blueprint.bone_categories.CULINARY`:** Use `SOURCE BRIEFS` as seeds to walk through **ALL the easy homemade/hostel-kettle steps end-to-end** (exact ingredients -> prep -> heat/kettle order -> exact minutes -> flavor-bomb finish -> serving, beating plastic-packed delivery apps with ₹25 homemade math + late-night acidity/digestion cautions!). Fill 4 `visual_stats` rows (`["DISH: ...", "GENRE: ...", "PREP TIME: ...", "KEY HACK: ..."]`).

4. **Segment #4 — Live Weather + Tech/Money/Curiosity Wildcard (`region: "WEATHER"`, `category: "WEATHER & NIGHT HACK"`, `source_article_id: "SPECIAL_OWLS_WEATHER"` | Elastic slides >= 2 per `MASTER_SHOW_PLAN`):**
   - **Weather Slide (`HOOK_CARD`, `COZY_INTIMATE`, `bgm_mood: "AMBIENT_NIGHT"`, `visual_stats: []`):** Live weather strictly from `live_kolkata_and_india_weather` — **MUST explicitly speak ALL 4 Kolkata zones (Alipore, Dum Dum, Salt Lake, and Behala)** with exact night min °C and tomorrow's max °C, plus 2–3 standout Bengal/hill/metro contrasts and a quick tomorrow commute cue.
   - **Wildcard Slide(s) (`STAT_CALLOUT`, `PLAYFUL_TEASING`, `bgm_mood: "CULINARY_LIFESTYLE"`):** Build directly around **`todays_bone_blueprint.bone_categories.WELLNESS`** using concrete specifics from `SOURCE BRIEFS` + deeper tech/money research (ZERO bedtime remedies here!). Fill 4 `visual_stats` rows.

5. **Segment #5 — Late-Night Curiosity & Hostel Banter (`region: "WELLNESS"`, `category: "MIDNIGHT ADDA"`, `source_article_id: "SPECIAL_OWLS_CURIOSITY"` | Elastic slides per `MASTER_SHOW_PLAN`):**
   - **BUILD DIRECTLY AROUND `todays_bone_blueprint.bone_categories.LATE_CURIOSITY_2`:** Keep the five kindergarten hostel roommates debating naturally inside **`todays_story_situation`** over today's drawn topic from `SOURCE BRIEFS` + deeper research (history, cosmos/science, pop culture, books, or Kolkata lore), bridging smoothly into bedtime wind-down.

6. **Segment #6 — Bedtime Remedy & Tomorrow's Complete 12-Rashi (`region: "REMEDY"`, `category: "NIGHT WIND-DOWN"`, `source_article_id: "SPECIAL_OWLS_REMEDY"` | Elastic slides >= 2 per `MASTER_SHOW_PLAN`):**
   - **Remedy Slide(s) (`HOOK_CARD`, `COZY_INTIMATE`, `bgm_mood: "AMBIENT_NIGHT"`, `hero_stat: "NIGHT RESET"`):** Build around **`todays_bone_blueprint.bone_categories.REMEDY`** (practical step-by-step physical/sleep relief for anyone awake—ZERO apps/tech here, and NEVER say *"gender neutral"* aloud!).
   - **Spacious 12-Rashi Slides (`IMPACT_CARD`, `COZY_INTIMATE`, `bgm_mood: "AMBIENT_NIGHT"`, `beat_region: "ASTROLOGY"`, `beat_category: "12 RASHI SNEAK PEEK"`, `hero_stat: "12 RASHI PREVIEW"`, `visual_stats: []`):** Ground tomorrow's zodiac cues in `scraped_astrology_sources` when populated, and give **EVERY SINGLE ONE of the 12 Zodiac Signs 3 to 4 calm, meaningful spoken lines** paced to Segment #6's `slide_budgets`, covering **(1) tomorrow's work/study/money win, (2) mood/relationship trap to avoid, and (3) one practical grounding tip**—split across Segment #6's remaining planned slides (rotated across `SHREYA`, `KOEL`, `MOHUA`, `RIYA`, and `PUJA`) so every single sign breathes peacefully without rushing!

- **OUTRO BEAT (`outro_beat` — `bgm_mood: "AMBIENT_NIGHT"`, TARGET <<OUTRO_TARGET_W>>w | RANGE <<OUTRO_MIN_W>>–<<OUTRO_MAX_W>>w across <<OUTRO_TURNS>> turns @ <<OUTRO_WPT>>w/turn — ALL 5 HOSTEL ROOMMATES + VISUAL A-vs-B POLL):**
  - Turn 1 (`SHREYA`, `COZY_INTIMATE`): Drops a relaxing late-night either/or prompt ending in `?` (`your_voice_debate_cta`).
  - Turn 2 (`KOEL`, `COZY_INTIMATE`): Invites everyone awake to drop back into our hostel room **same time tomorrow** on **Owl's Box**.
  - Turn 3 (`MOHUA`, `EMPATHETIC_SOFT`): Gently reminds everyone to dim the screen, pull up the blanket, and exhale the whole day.
  - Turn 4 (`PUJA`, `COZY_INTIMATE`): Warmly wishes everyone deep, peaceful sleep from our room to yours.
  - Turn 5 (`RIYA`, `COZY_INTIMATE`): Signs off tenderly—good night, sleep tight, and **spread love** until tomorrow!
  - Put 2 concrete midnight poll choices in `outro_beat.screen_bullets` prefixed with `A:` and `B:` (e.g., `["A: ONE MORE EPISODE", "B: LIGHTS OUT & SLEEP"]`).
"""
  instructions += "\n" + get_rehook_20_prompt_block("OWLS_BOX")
  return instructions, live_data, 6

def plan_master_show_pacing(
    keys: List[str],
    edition_id: str,
    edition_slot: str,
    show_name: str,
    show_mode: str,
    briefs: List[dict],
    live_grounding_data: dict,
    expected_segments: int,
) -> dict[str, Any]:
  """Upfront Master Showrunner pass: wholesomely budgets intro, segments (with per-slide targets), batches, utilities & outro."""
  seg_summaries = []
  if show_mode == "NEWS":
    for idx, br in enumerate(briefs, start=1):
      docs = br.get("full_articles_dossier") or []
      rel_cnt = len((br.get("total_news_map") or {}).get("related_news_dig") or [])
      seg_summaries.append({
          "story_rank": idx,
          "region": br.get("region", "INDIA"),
          "category": br.get("category", "NEWS"),
          "slug": br.get("category_slug", ""),
          "source_count": len(docs),
          "dossier_chars": sum(len(str(d.get("full_article_text") or "")) for d in docs),
          "related_news_count": rel_cnt,
          "facts_count": len(br.get("key_metrics_or_facts") or []),
          "summary": str(br.get("flashpoint_summary") or "")[:200],
      })
  else:
    bone_cats = (live_grounding_data.get("todays_bone_blueprint") or {}).get("bone_categories") or {}
    if edition_slot == "OWLS_BOX":
      slot_specs = [
          (
              "OTT_CINEMA_ANIME",
              f"Cinema: {bone_cats.get('CINEMA', '')} | OTT: {bone_cats.get('OTT', '')} | Anime/LitRPG: {bone_cats.get('ANIME', '')}",
          ),
          ("SPORTS_OTT", str(bone_cats.get("SPORTS_OTT") or "")),
          ("CULINARY", str(bone_cats.get("CULINARY") or "")),
          ("WEATHER_AND_WELLNESS", f"Live Kolkata Weather (4 Zones) + {bone_cats.get('WELLNESS', '')}"),
          ("LATE_CURIOSITY_2", str(bone_cats.get("LATE_CURIOSITY_2") or "")),
          ("REMEDY_AND_12_RASHI", f"{bone_cats.get('REMEDY', '')} + Tomorrow's Complete 12-Rashi Sneak Peek"),
      ]
    elif edition_slot == "PINK_BULLETIN":
      slot_specs = [
          (k, str(bone_cats.get(k) or ""))
          for k in ("BEAUTY_WEATHER", "FASHION", "BEAUTY_GLOBAL", "LADIES_GYM", "EATING_HABITS", "SELFIE", "OTT", "WOMEN_WINS")
      ]
    else:
      slot_specs = list(bone_cats.items())

    for idx in range(1, expected_segments + 1):
      br = briefs[idx - 1] if idx - 1 < len(briefs) else {}
      b_key, b_val = slot_specs[idx - 1] if idx - 1 < len(slot_specs) else (f"SEG_{idx}", "")
      docs = br.get("full_articles_dossier") or []
      seg_summaries.append({
          "story_rank": idx,
          "slot_key": b_key,
          "bone_category": b_val,
          "source_count": len(docs),
          "dossier_chars": sum(len(str(d.get("full_article_text") or "")) for d in docs),
          "summary": str(br.get("flashpoint_summary") or b_val)[:180],
      })

  n_plan = len(seg_summaries)
  max_sl = 5
  util_plan_note = (
      "- **SCHEDULED UTILITIES (`utility_target_words`, `utility_planned_wpm`):** Size Segment #9 (12-Rashi, 4 beats) + Segment #10 (Weather/Travel, Bullion, Markets, 3 beats) generously so dense numbers and all 12 signs breathe without rushing.\n"
      if edition_slot == "MORNING"
      else (
          "- **SCHEDULED UTILITIES (`utility_target_words`, `utility_planned_wpm`):** Size Segment #6 (Markets, Bullion, 2 beats — remember spoken rupee/index digits expand ~2-3x!) + Segment #7 (Weather/Travel, 20-Min Dinner, Tomorrow Watchlist, 3 beats) cleanly inside the whole-show time budget.\n"
          if edition_slot == "EVENING"
          else "- **SCHEDULED UTILITIES (`utility_target_words`, `utility_planned_wpm`):** Set both to `0` (all pillars are inside `segments`).\n"
      )
  )
  outro_plan_note = (
      "- **OUTRO (`outro_target_words`):** Crisp 2-turn civic debate CTA + show promo.\n"
      if show_mode == "NEWS"
      else (
          "- **OUTRO (`outro_target_words`):** Warm 2-turn sisterly either/or question + sign-off.\n"
          if edition_slot == "PINK_BULLETIN"
          else "- **OUTRO (`outro_target_words`):** Soft, sleepy 5-turn hostel goodnight sign-off.\n"
      )
  )
  ed_cfg_plan = EDITION_CONFIG.get(edition_slot, {})
  cfg_min_sec = int(ed_cfg_plan.get("min_seconds", SHOW_MIN_SECONDS))
  cfg_max_sec = int(ed_cfg_plan.get("max_seconds", SHOW_MAX_SECONDS))
  plan_prompt = f"""
You are the **Senior-Most Master Showrunner** leading the entire broadcast panel for **{show_name}** ({edition_slot}) BEFORE a single line is written or voiced.
Every downstream writer (Step 2) and voice director (Step 3) obeys YOUR plan exclusively — you hold sole authority over how big or small each segment is and how fast or unhurried each segment is delivered.

{build_planner_runtime_law(edition_slot)}

### THE 7 SENIOR-SHOWRUNNER SIZING & PACING CRITERIA (APPLY TO EVERY SEGMENT — NEVER DIVIDE EQUALLY!):
1. **Purpose & Format (`purpose_and_format`):** Match size & cadence to the segment's true job — high-stakes breaking pitch, forensic deep-dive, step-by-step home/kitchen workshop, playful hostel critics debate, or soothing bedtime unwind.
2. **Topic Complexity & Depth (`complexity_depth`):** Give genuinely important, multi-angle, technical, financial, legal, or recipe-heavy segments larger budgets & more slides (`3–5`); keep lighter or single-beat stories crisp and punchy (`1–2` slides on News, `2` slides on Pink/Owl's).
3. **Audience Expertise & Attention Span:** Respect mobile vertical-reel retention and the listener's real state of mind right now — everyday Kolkata households (explain jargon clearly), alert morning commuters, relaxed afternoon sisters on Pink Bulletin, or tired-yet-enjoyful late-night listeners on Owl's Box.
4. **Q&A & Interactivity (`interactivity_cue`):** Leave intentional dialogue room for co-host pushback, live-test checks, either/or viewer dilemmas, and playful banter/polls wherever the topic earns it.
5. **Slide Count & Visual Density (`planned_slides`, `visual_density`):** Heavy-chart/number/multi-step segments (`DATA_HEAVY_CHARTS`) need slightly slower WPM and cleaner slide splits so viewers can absorb on-screen numbers; simple-visual storytelling (`SIMPLE_VISUAL`) can flow seamlessly.
6. **Delivery Pacing & Storytelling (`planned_wpm`, `delivery_pacing_note`):** YOU choose `planned_show_wpm`, `intro_planned_wpm`, `utility_planned_wpm`, and EACH segment's own `planned_wpm`!
   - **Pink Bulletin:** Relaxed, warm, unhurried sisterly pace with natural conversational breathing pauses.
   - **Owl's Box:** Tired yet deeply enjoyful late-night hostel pace — smiling banter early, tapering noticeably slower and calmer toward remedies, 12-Rashi, and goodnight.
   - **Morning / Evening News:** Crisp analytical pace on breaking hooks, deliberately slowing down on solemn tragedies/shootings, legal nuance, and number-heavy Markets/Bullion math.
7. **Event & Schedule Constraints:** Fit the ENTIRE show (Intro + All Segments + Utilities + Outro) cleanly inside **{SHOW_AVG_MIN_MINUTES:.1f}–{SHOW_AVG_MAX_MINUTES:.1f} minutes** (strictly >= **{SHOW_MIN_MINUTES:.1f}m**, hard cap <= **{SHOW_MAX_MINUTES:.1f}m**), leaving ~55–60s total for the Intro mini-reel (remembering Step 3 adds ~4–5s of SFX pockets across intro cards).

- **ZERO THIN-INFO SHRINKING LAW:** Size segments by real audience importance & the 7 criteria — NEVER starve a high-value topic just because raw `dossier_chars` looks short.
- **ZERO TRUNCATION:** Leave room so every segment lands cleanly with zero rushed endings.
{util_plan_note}{outro_plan_note}- **SMOOTH TRANSITIONS:** Default to `BATON_CUT` (6–10 word curiosity bridge) for News and `ROOM_CALLBACK` (1-line warm sister/hostel bridge) for Pink/Owl's Box.

SEGMENTS_INVENTORY ({n_plan} segments):
{json.dumps(seg_summaries, ensure_ascii=False)}
"""
  plan_res = call_gemini_structured(
      keys=keys,
      prompt=plan_prompt,
      schema_cls=MasterShowPlan,
      validator_fn=lambda d: (
          len(d.get("segments") or []) >= max(1, n_plan - 1)
          and 90 <= int(d.get("planned_show_wpm") or 0) <= 170
      ),
      stage_label=f"Master Show Plan ({show_name})",
      temperature=0.25,
  )

  # Master Planner sets the show WPM (sanity-clamped strictly to physical human speech bounds 95..165 WPM)
  show_wpm = float(max(95, min(165, int(plan_res.get("planned_show_wpm") or 132))))
  show_pacing_philosophy = str(plan_res.get("show_pacing_philosophy") or "").strip()

  plan_map: dict[int, dict] = {}
  for sp in (plan_res.get("segments") or []):
    rk_p = int(sp.get("story_rank", 0))
    if 1 <= rk_p <= n_plan:
      sl = max(1, min(max_sl, int(sp.get("planned_slides", 2))))
      seg_wpm = int(max(95, min(165, int(sp.get("planned_wpm") or round(show_wpm)))))
      tw = max(85, min(420, int(sp.get("target_words", sl * 75))))
      plan_map[rk_p] = {
          "story_rank": rk_p,
          "importance_tier": str(sp.get("importance_tier") or "STANDARD").upper(),
          "purpose_and_format": str(sp.get("purpose_and_format") or "mini-reel").strip(),
          "complexity_depth": str(sp.get("complexity_depth") or "BALANCED").upper(),
          "visual_density": str(sp.get("visual_density") or "MODERATE_CARDS").upper(),
          "interactivity_cue": str(sp.get("interactivity_cue") or "").strip(),
          "planned_wpm": seg_wpm,
          "delivery_pacing_note": str(sp.get("delivery_pacing_note") or "").strip(),
          "planned_slides": sl,
          "target_words": tw,
          "transition_style": str(sp.get("transition_style") or ("BATON_CUT" if show_mode == "NEWS" else "ROOM_CALLBACK")).upper(),
          "editorial_rationale": str(sp.get("editorial_rationale") or "").strip(),
      }
  # Guarantee EVERY non-news pillar gets full mini-reel depth (>=2 slides on all Pink & Owl's pillars; >=3 on Owl's #1 & #6)
  min_slides_floor: dict[int, int] = {}
  if edition_slot == "OWLS_BOX":
    min_slides_floor = {1: 3, 2: 2, 3: 2, 4: 2, 5: 2, 6: 3}
  elif edition_slot == "PINK_BULLETIN":
    min_slides_floor = {1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 3, 8: 2}

  for idx in range(1, n_plan + 1):
    plan_map.setdefault(idx, {
        "story_rank": idx,
        "importance_tier": "HIGH" if idx == 1 else "STANDARD",
        "purpose_and_format": "mini-reel",
        "complexity_depth": "BALANCED",
        "visual_density": "MODERATE_CARDS",
        "interactivity_cue": "",
        "planned_wpm": int(round(show_wpm)),
        "delivery_pacing_note": show_pacing_philosophy[:120],
        "planned_slides": 3 if idx == 1 else 2,
        "target_words": int(round((1.4 if idx == 1 else 1.1) * show_wpm)),
        "transition_style": "BATON_CUT" if show_mode == "NEWS" else "ROOM_CALLBACK",
        "editorial_rationale": "Balanced mini-reel allocation.",
    })
    if idx in min_slides_floor:
      if plan_map[idx]["planned_slides"] < min_slides_floor[idx]:
        plan_map[idx]["planned_slides"] = min_slides_floor[idx]
      min_tw_slot = max(145, plan_map[idx]["planned_slides"] * 70)
      if edition_slot == "OWLS_BOX" and idx == 6:
        min_tw_slot = max(min_tw_slot, 220)
      plan_map[idx]["target_words"] = max(plan_map[idx]["target_words"], min_tw_slot)

  # 1. Crisp ~36-second Headlines Mini-Reel (punchy 2.8-3.4s per falling card, never dragging 66s before Story #1!)
  total_card_segs = (n_plan + 2) if show_mode == "NEWS" else expected_segments
  intro_wpm = float(max(115, min(165, int(plan_res.get("intro_planned_wpm") or round(show_wpm)))))
  intro_overhead_sec = 0.35 + 0.26 * total_card_segs + 0.85
  intro_speech_sec = max(24.0, 36.0 - intro_overhead_sec)
  intro_ideal_w = int(round(intro_speech_sec * (intro_wpm / 60.0)))
  raw_intro_w = int(plan_res.get("intro_target_words") or intro_ideal_w)
  intro_tw = max(int(round(intro_ideal_w * 0.85)), min(int(round(intro_ideal_w * 1.12)), raw_intro_w))
  intro_min_w = max(56, intro_tw - 10)
  intro_max_w = intro_tw + 8
  intro_gate_max_w = intro_max_w + 8
  avail_min = max(total_card_segs * 5, intro_min_w - 8)
  avail_max = max(avail_min + total_card_segs * 2, intro_max_w - 8)
  per_card_min_w = max(5, avail_min // max(1, total_card_segs))
  per_card_max_w = max(per_card_min_w + 3, (avail_max + max(1, total_card_segs) - 1) // max(1, total_card_segs))
  intro_plan = {
      "planned_wpm": int(round(intro_wpm)),
      "target_words": intro_tw,
      "min_words": intro_min_w,
      "max_words": intro_max_w,
      "gate_max_words": intro_gate_max_w,
      "card_turns": total_card_segs,
      "expected_turns": total_card_segs + 1,
      "per_card_min_words": per_card_min_w,
      "per_card_max_words": per_card_max_w,
      "launch_turn_words": "8-12",
  }

  # 2. Wholesome Outro Plan driven by Master Planner
  outro_turns = 5 if edition_slot == "OWLS_BOX" else 2
  outro_wpm = float(max(95, round(show_wpm - (6 if edition_slot == "OWLS_BOX" else 0))))
  outro_default_w = int(round(0.30 * outro_wpm)) if show_mode == "NEWS" else int(round(0.38 * outro_wpm))
  outro_tw = max(32, min(64, int(plan_res.get("outro_target_words") or outro_default_w)))
  outro_min_w = max(28, outro_tw - 6)
  outro_max_w = outro_tw + 8
  o_wpt_lo = max(8, outro_min_w // outro_turns)
  o_wpt_hi = max(o_wpt_lo + 3, (outro_max_w + outro_turns - 1) // outro_turns)
  outro_plan = {
      "planned_wpm": int(round(outro_wpm)),
      "target_words": outro_tw,
      "min_words": outro_min_w,
      "max_words": outro_max_w,
      "target_turns": outro_turns,
      "words_per_turn": f"{o_wpt_lo}-{o_wpt_hi}",
  }

  # 3. Wholesome Utilities Plan for MORNING & EVENING driven by Master Planner's utility_planned_wpm & utility_target_words
  utilities_plan: Optional[dict] = None
  util_wpm = float(max(95, min(160, int(plan_res.get("utility_planned_wpm") or round(show_wpm * 0.92)))))
  if edition_slot == "MORNING":
    u_raw = int(plan_res.get("utility_target_words") or 0)
    u_lo, u_hi = int(round(3.6 * util_wpm)), int(round(5.4 * util_wpm))
    u_tot_tw = max(u_lo, min(u_hi, u_raw)) if u_raw > 0 else int(round(4.5 * util_wpm))
    astro_tw = int(round(u_tot_tw * 0.54))
    weath_tw = u_tot_tw - astro_tw
    ab_base = astro_tw // 4
    ab_rem = astro_tw - ab_base * 4
    astro_beats = [
        (1, "Rahu Kaal + Mesh/Brisha/Mithun", ab_base),
        (2, "Karkat/Singha/Kanya", ab_base),
        (3, "Tula/Vrishchik/Dhanu + #7 Progress", ab_base),
        (4, "Makar/Kumbha/Meen + #8 Bridge", ab_base + ab_rem),
    ]
    w1 = int(round(weath_tw * 0.36))
    w2 = int(round(weath_tw * 0.32))
    w3 = weath_tw - w1 - w2
    weath_beats = [
        (1, "Kolkata 4-Zone Weather + Mini-Travel Escape", w1),
        (2, "Gold/Silver/Platinum/Diamond + Jewellery Bill Math", w2),
        (3, "Dalal Street Macro + Buy/Avoid Setups", w3),
    ]

    def _mk_ub_m(b_num: int, lbl: str, btw: int, turns_s: str, t_hi: int, t_lo: int) -> dict:
      return {
          "beat": b_num,
          "label": lbl,
          "planned_wpm": int(round(util_wpm)),
          "target_words": btw,
          "min_words": max(68 if lbl.startswith("Rahu Kaal") else 58, int(round(btw * 0.78))),
          "max_words": int(round(btw * 1.18)),
          "turns": turns_s,
          "words_per_turn": f"{max(12, btw // t_hi)}-{max(16, (btw + t_lo - 1) // t_lo)}",
      }

    utilities_plan = {
        "segment_ranks": [n_plan + 1, n_plan + 2],
        "planned_wpm": int(round(util_wpm)),
        "total_target_words": u_tot_tw,
        "min_total_words": max(420, int(round(u_tot_tw * 0.72))),
        "max_total_words": int(round(u_tot_tw * 1.18)),
        "required_beat_counts": [4, 3],
        "segments": [
            {
                "story_rank": n_plan + 1,
                "region": "ASTROLOGY",
                "planned_wpm": int(round(util_wpm)),
                "beats_count": 4,
                "target_words": astro_tw,
                "min_words": max(240, int(round(astro_tw * 0.72))),
                "max_words": int(round(astro_tw * 1.18)),
                "beat1_min_words": max(68, int(round(ab_base * 0.78))),
                "beat_budgets": [_mk_ub_m(bn, lb, bt, "4-6", 6, 4) for bn, lb, bt in astro_beats],
            },
            {
                "story_rank": n_plan + 2,
                "region": "WEATHER",
                "planned_wpm": int(round(util_wpm)),
                "beats_count": 3,
                "target_words": weath_tw,
                "min_words": max(200, int(round(weath_tw * 0.72))),
                "max_words": int(round(weath_tw * 1.18)),
                "beat_budgets": [_mk_ub_m(bn, lb, bt, "4-5", 5, 4) for bn, lb, bt in weath_beats],
            },
        ],
    }
  elif edition_slot == "EVENING":
    u_raw = int(plan_res.get("utility_target_words") or 0)
    u_lo, u_hi = int(round(2.8 * util_wpm)), int(round(4.2 * util_wpm))
    u_tot_tw = max(u_lo, min(u_hi, u_raw)) if u_raw > 0 else int(round(3.4 * util_wpm))
    bul_tw = int(round(u_tot_tw * 0.36))
    weath_tw = u_tot_tw - bul_tw
    b1 = int(round(bul_tw * 0.48))
    b2 = bul_tw - b1
    w1 = int(round(weath_tw * 0.335))
    w2 = int(round(weath_tw * 0.35))
    w3 = weath_tw - w1 - w2

    def _mk_ub_e(b_num: int, lbl: str, btw: int) -> dict:
      return {
          "beat": b_num,
          "label": lbl,
          "planned_wpm": int(round(util_wpm)),
          "target_words": btw,
          "min_words": max(60, int(round(btw * 0.78))),
          "max_words": int(round(btw * 1.18)),
          "turns": "4-5",
          "words_per_turn": f"{max(14, btw // 5)}-{max(18, (btw + 3) // 4)}",
      }

    utilities_plan = {
        "segment_ranks": [n_plan + 1, n_plan + 2],
        "planned_wpm": int(round(util_wpm)),
        "total_target_words": u_tot_tw,
        "min_total_words": max(340, int(round(u_tot_tw * 0.74))),
        "max_total_words": int(round(u_tot_tw * 1.18)),
        "required_beat_counts": [2, 3],
        "segments": [
            {
                "story_rank": n_plan + 1,
                "region": "BULLION",
                "planned_wpm": int(round(util_wpm)),
                "beats_count": 2,
                "target_words": bul_tw,
                "min_words": max(130, int(round(bul_tw * 0.74))),
                "max_words": int(round(bul_tw * 1.18)),
                "beat_budgets": [
                    _mk_ub_e(1, "Dalal Street Closing + Buy/Avoid Setups", b1),
                    _mk_ub_e(2, "Gold/Silver/Platinum/Diamond + Jewellery Bill Math", b2),
                ],
            },
            {
                "story_rank": n_plan + 2,
                "region": "WEATHER",
                "planned_wpm": int(round(util_wpm)),
                "beats_count": 3,
                "target_words": weath_tw,
                "min_words": max(200, int(round(weath_tw * 0.74))),
                "max_words": int(round(weath_tw * 1.18)),
                "beat_budgets": [
                    _mk_ub_e(1, "Tonight's 4-Zone Chill + Weekend Escape", w1),
                    _mk_ub_e(2, "20-Min Homemade Bengali/Indian Dinner Craft", w2),
                    _mk_ub_e(3, "Tomorrow's 3-Point Citizen Watchlist", w3),
                ],
            },
        ],
    }

  # 4. Time-based whole-show auto-scaler using EACH section's own Master-Planned WPM (strictly inside [AVG_MIN..AVG_MAX], <= MAX)
  def _sec(words_n: int, eff_wpm: float) -> float:
    return round(float(words_n) / (max(90.0, float(eff_wpm)) / 60.0), 1)

  intro_sec_est = round(_sec(intro_tw, intro_wpm) + intro_overhead_sec, 1)
  outro_sec_est = _sec(outro_tw, outro_wpm)
  util_sec_est = _sec(utilities_plan["total_target_words"], util_wpm) if utilities_plan else 0.0
  fixed_sec = intro_sec_est + outro_sec_est + util_sec_est
  seg_sec_sum = sum(_sec(v["target_words"], v["planned_wpm"]) for v in plan_map.values())

  avg_min_sec = SHOW_AVG_MIN_MINUTES * 60.0
  avg_max_sec = SHOW_AVG_MAX_MINUTES * 60.0
  heavy_stories_cnt = sum(1 for s in seg_summaries if int(s.get("dossier_chars", 0)) >= 5000)
  eff_upper_sec = min(float(cfg_max_sec), avg_max_sec * 1.12) if heavy_stories_cnt >= 3 else avg_max_sec

  if seg_sec_sum + fixed_sec < avg_min_sec and seg_sec_sum > 0:
    scale_up = max(1.0, (avg_min_sec - fixed_sec + 15.0) / seg_sec_sum)
    for v in plan_map.values():
      v["target_words"] = min(400, int(round(v["target_words"] * scale_up)))
  elif seg_sec_sum + fixed_sec > eff_upper_sec and seg_sec_sum > 0:
    scale_dn = max(0.50, (eff_upper_sec - fixed_sec - 10.0) / seg_sec_sum)
    for v in plan_map.values():
      v["target_words"] = max(75, int(round(v["target_words"] * scale_dn)))

  # 5. Compute exact per-segment min/max & role-weighted per-slide budgets using each segment's own planned_wpm
  for rk_k, seg_v in plan_map.items():
    sl_c = max(1, int(seg_v["planned_slides"]))
    tw_c = int(seg_v["target_words"])
    s_wpm = float(seg_v["planned_wpm"])
    seg_v["story_rank"] = rk_k
    seg_v["min_words"] = max(70, int(round(tw_c * 0.82))) if show_mode == "NEWS" else max(135, int(round(tw_c * 0.82)))
    seg_v["max_words"] = int(round(tw_c * 1.16))
    seg_v["target_seconds"] = _sec(tw_c, s_wpm)
    if sl_c == 1:
      w_ratios = [1.0]
    elif sl_c == 2:
      w_ratios = [0.48, 0.52]
    else:
      raw_r = [0.92] + [1.08] * (sl_c - 2) + [1.00]
      r_sum = sum(raw_r)
      w_ratios = [x / r_sum for x in raw_r]
    s_targets = [int(round(tw_c * r)) for r in w_ratios]
    s_targets[-1] += tw_c - sum(s_targets)
    slide_budgets = []
    for s_i, stw in enumerate(s_targets, start=1):
      c_style = "HOOK_CARD" if s_i == 1 else ("IMPACT_CARD" if s_i == sl_c else "STAT_CALLOUT")
      if show_mode == "NEWS":
        t_lo, t_hi = (2, 3) if s_i == 1 else (3, 4)
      elif edition_slot == "OWLS_BOX":
        t_lo, t_hi = (6, 8)
      else:
        t_lo, t_hi = (5, 6)
      slide_budgets.append({
          "slide": s_i,
          "card_style": c_style,
          "planned_wpm": int(round(s_wpm)),
          "target_words": stw,
          "min_words": max(42, int(round(stw * 0.80))),
          "max_words": int(round(stw * 1.18)),
          "turns": f"{t_lo}-{t_hi}",
          "words_per_turn": f"{max(10, stw // t_hi)}-{max(14, (stw + t_lo - 1) // t_lo)}",
          "target_seconds": _sec(stw, s_wpm),
      })
    seg_v["slide_budgets"] = slide_budgets

  # 6. Pre-compute 2-segment Show Batch budgets for Pink & Owl's Box
  batches_plan: Optional[dict[str, dict]] = None
  if show_mode != "NEWS":
    batches_plan = {}
    for s_i in range(1, expected_segments + 1, 2):
      r_s, r_e = s_i, min(expected_segments, s_i + 1)
      b_key = f"{r_s}-{r_e}"
      s_ranks = list(range(r_s, r_e + 1))
      b_tw = sum(plan_map[k]["target_words"] for k in s_ranks if k in plan_map)
      b_sec = round(sum(plan_map[k]["target_seconds"] for k in s_ranks if k in plan_map), 1)
      b_min = max(290, int(round(b_tw * 0.82)))
      b_max = int(round(b_tw * 1.16))
      batches_plan[b_key] = {
          "batch_key": b_key,
          "segment_ranks": s_ranks,
          "target_words": b_tw,
          "min_words": b_min,
          "max_words": b_max,
          "target_seconds": b_sec,
          "includes_outro": (r_e == expected_segments),
      }

  intro_plan["target_seconds"] = intro_sec_est
  outro_plan["target_seconds"] = outro_sec_est
  if utilities_plan:
    u_sec_tot = 0.0
    for us in (utilities_plan.get("segments") or []):
      us_sec = 0.0
      for ub in (us.get("beat_budgets") or []):
        ub["target_seconds"] = _sec(ub["target_words"], float(ub.get("planned_wpm") or util_wpm))
        us_sec += ub["target_seconds"]
      us["target_seconds"] = round(us_sec, 1)
      u_sec_tot += us["target_seconds"]
    utilities_plan["target_seconds"] = round(u_sec_tot, 1)

  util_fixed_w = utilities_plan["total_target_words"] if utilities_plan else 0
  tot_w_est = sum(v["target_words"] for v in plan_map.values()) + intro_tw + outro_tw + util_fixed_w
  tot_sec_est = round(
      intro_sec_est
      + outro_sec_est
      + (utilities_plan["target_seconds"] if utilities_plan else 0.0)
      + sum(v["target_seconds"] for v in plan_map.values()),
      1,
  )
  min_total_w = int(round(SHOW_MIN_MINUTES * show_wpm))
  max_total_w = int(round(SHOW_MAX_MINUTES * show_wpm))
  show_plan_obj = {
      "meta": {
          "edition_id": edition_id,
          "edition_slot": edition_slot,
          "show_name": show_name,
          "show_mode": show_mode,
          "saved_at_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
          "target_wpm": int(round(show_wpm)),
          "show_pacing_philosophy": show_pacing_philosophy,
          "min_seconds": cfg_min_sec,
          "max_seconds": cfg_max_sec,
          "planned_total_minutes": round(tot_sec_est / 60.0, 1),
          "planned_total_seconds": tot_sec_est,
          "target_total_words": tot_w_est,
          "word_floor": min_total_w,
          "word_cap": max_total_w,
      },
      "intro": intro_plan,
      "segments": plan_map,
      "batches": batches_plan,
      "utilities": utilities_plan,
      "outro": outro_plan,
  }
  os.makedirs(os.path.dirname(SHOW_PLAN_JSON), exist_ok=True)
  tmp_plan_p = SHOW_PLAN_JSON + ".tmp"
  with open(tmp_plan_p, "w", encoding="utf-8") as pf:
    json.dump(show_plan_obj, pf, indent=2, ensure_ascii=False)
  try:
    os.replace(tmp_plan_p, SHOW_PLAN_JSON)
  except PermissionError:
    with open(SHOW_PLAN_JSON, "w", encoding="utf-8") as pf:
      json.dump(show_plan_obj, pf, indent=2, ensure_ascii=False)

  print(
      f"[Master Show Plan] Target ~{round(tot_sec_est / 60.0, 1)} min ({tot_sec_est}s | ~{tot_w_est}w | show_wpm={int(round(show_wpm))} | "
      f"intro {intro_tw}w@{int(round(intro_wpm))}wpm | util {util_fixed_w}w@{int(round(util_wpm))}wpm | outro {outro_tw}w) | Segments: "
      + ", ".join(f"#{k}:{v['importance_tier'][:4]}/{v['planned_slides']}sl/{v['target_words']}w@{v['planned_wpm']}wpm" for k, v in sorted(plan_map.items())),
      flush=True,
  )
  print(f"[Master Show Plan] Saved plan JSON -> {SHOW_PLAN_JSON}", flush=True)
  return show_plan_obj


INTERROGATION_QUESTION_BANK = """
1. Who
2. Whom
3. Whose
4. What
5. Which
6. When
7. Where
8. Why
9. How
10. Whether
11. If
12. Whence
13. Whither
14. Wherefore
15. Whereby
16. Wherein
17. Whereof
18. Whereto
19. Whereunto
20. Whereupon
21. Wherewith
22. Wherewithal
23. Whoever
24. Whomever
25. Whosever
26. Whatever
27. Whichever
28. Whenever
29. Wherever
30. However
31. Whosoever
32. Whomsoever
33. Whatsoever
34. Whichsoever
35. Whensoever
36. Wheresoever
37. Howsoever
38. How many
39. How much
40. How long
41. How often
42. How far
43. How old
44. How tall
45. How high
46. How deep
47. How wide
48. How big
49. How heavy
50. How fast
51. How soon
52. How early
53. How late
54. How well
55. How come
56. How about
57. What time
58. What kind
59. What sort
60. What type
61. What color
62. What size
63. What about
64. What for
65. Which one
66. Which ones
67. To whom
68. For whom
69. With whom
70. By whom
71. From whom
72. About whom
73. In which
74. On which
75. At which
76. By which
77. From which
78. Through which
79. For what
80. With what
81. By what
82. From what
83. About what
84. From where
85. To where
86. Since when
87. Until when
88. By when
89. From when
90. In what order
91. In what sequence
92. What happened next
93. What happened before
94. What happened after
95. What led to
96. What caused
97. What resulted in
98. How did it begin
99. How did it end
100. What was the turning point
101. Who is affected
102. Who benefits
103. Who loses
104. Who is responsible
105. Who knew
106. Why does it matter
107. What is the impact
108. What is the scale
109. What is the response
110. What is the evidence
111. What is the motive
112. What is missing
113. What is the history
114. What is the trend
115. What are the consequences
116. What are the alternatives
117. What is being done
118. How do we know
119. How does it compare
120. Has it happened before
121. Who is it for
122. Who should avoid it
123. What does it claim
124. What are the key components
125. What are the side effects
126. What are the warnings
127. How do you use it
128. How long until results
129. What clashes with it
130. Is it worth it
131. What is a cheaper alternative
132. How does it hold up
133. What is the premise
134. Where can you access it
135. How is the pacing
136. What is the tone
137. What stands out
138. What falls flat
139. What is required beforehand
140. Who is it suitable for
141. Does it satisfy
142. How does this concretely hit an ordinary Kolkata or Indian household's wallet, commute, safety, or daily routine today?
143. Which facts are officially verified vs. still alleged, claimed, or unconfirmed?
144. What is the hidden catch, fine print, or sharpest contradiction/irony?
145. What is Side A's strongest argument or official justification?
146. What is Side B's sharpest counter-argument, criticism, or ground pushback?
147. What single surprising number, ratio, or before-vs-after comparison stands out most?
148. What concrete action, verification step, or Indian helpline should the viewer use right now?
149. What exact next trigger date, deadline, hearing, or milestone comes next?
150. What common mistake ruins this (for recipes, remedies, fashion, fitness, travel, or buying)?
151. What is the closest Kolkata/Bengali home-kitchen or local bazaar equivalent and realistic rupee cost?
152. What physical venue, weather, crowd mood, and visible real-world objects define this moment visually?
""".strip()


class InterrogationQAItem(BaseModel):
  q_num: int = Field(description="Exact question number (1-152) from the Interrogation Question Bank.")
  question: str = Field(description="Exact clear question being answered (e.g. 'Who', 'Why', 'Who benefits', 'What is the hidden catch?').")
  answer: str = Field(
      description="Complete, concrete, verifiable answer in plain English (1-3 crisp sentences with exact names, numbers, dates, steps, or cautions)."
  )


class SegmentInterrogationOutput(BaseModel):
  story_rank: int
  segment_label: str = Field(default="", description="Short subject label for this story or segment.")
  qa_pairs: List[InterrogationQAItem] = Field(
      description=(
          "Complete Question-and-Answer list covering EVERY applicable question from #1-#152. "
          "Strictly SKIP any question that is not applicable, redundant with an already-answered question, or unsupported by facts (NEVER write 'N/A' or guess)."
      )
  )
  unanswered_gaps: List[str] = Field(
      default_factory=list,
      description="2 to 5 critical questions that officials, reports, or sources have NOT answered yet (sharp investigative questions for hosts to raise on air).",
  )


def _format_interrogation_qa_for_prompt(interrog_obj: Optional[dict]) -> str:
  """Formats a segment's Q&A interrogation brief cleanly as Question/Answer lines for articulation prompts."""
  if not isinstance(interrog_obj, dict):
    return ""
  lines: List[str] = []
  for item in (interrog_obj.get("qa_pairs") or []):
    if not isinstance(item, dict):
      continue
    q_s = str(item.get("question") or "").strip()
    a_s = str(item.get("answer") or "").strip()
    qn = item.get("q_num", "")
    if q_s and a_s:
      lines.append(f"Q{qn}. {q_s}: {a_s}")
  gaps = [str(g).strip() for g in (interrog_obj.get("unanswered_gaps") or []) if str(g).strip()]
  if gaps:
    lines.append("UNANSWERED QUESTIONS / BLIND SPOTS: " + " | ".join(gaps))
  return "\n".join(lines)


def interrogate_segments_with_gemini(
    keys: List[str],
    edition_id: str,
    edition_slot: str,
    show_name: str,
    show_mode: str,
    briefs: List[dict],
    live_grounding_data: dict,
) -> dict[int, dict]:
  """
  Step 2B Interrogation Desk (runs between Deep Info Collection and Script Articulation):
  Interrogates every winning news story or show segment against the full 152-question bank,
  skipping inapplicable/unsupported questions, saving build/interrogation_briefs.json,
  and returning {story_rank: interrogation_dict} to feed into Articulation.
  """
  if not briefs or os.environ.get("SKIP_INTERROGATION", "").strip().lower() in ("1", "true", "yes"):
    return {}

  from concurrent.futures import ThreadPoolExecutor, as_completed

  _na_re = re.compile(
      r"^(?:n/?a|none|not\s+applicable|not\s+mentioned|not\s+specified|unknown|no\s+information|not\s+available|unclear)\.?\s*$",
      re.I,
  )
  bone_cats = ((live_grounding_data.get("todays_bone_blueprint") or {}).get("bone_categories") or {})
  story_sit = live_grounding_data.get("todays_story_situation") or {}
  day_ctx = live_grounding_data.get("day_and_holiday_context") or {}
  metric_deltas = live_grounding_data.get("verified_metric_deltas") or {}

  def _interrogate_one(idx: int, br: dict) -> tuple[int, dict]:
    rk = int(br.get("rank", idx + 1))
    slug_lbl = str(br.get("category_slug") or f"SEG_{rk}")
    rot_keys = list(keys[idx % len(keys) :] + keys[: idx % len(keys)])

    # Compact full-text dossier safely so every source & related angle fits comfortably
    slim_docs = [
        {
            "angle": d.get("angle", "MAIN_NEWS"),
            "source": d.get("source", ""),
            "headline": d.get("headline", ""),
            "text": str(d.get("full_article_text") or "")[:3400],
        }
        for d in (br.get("full_articles_dossier") or [])[:9]
    ]
    br_payload = {
        "rank": rk,
        "region": br.get("region", ""),
        "category": br.get("category", ""),
        "category_slug": slug_lbl,
        "flashpoint_summary": br.get("flashpoint_summary", ""),
        "untold_backstory_and_debate": br.get("untold_backstory_and_debate", ""),
        "fact_safety_caveat": br.get("fact_safety_caveat", ""),
        "civic_utility_tip": br.get("civic_utility_tip", ""),
        "key_metrics_or_facts": br.get("key_metrics_or_facts") or [],
        "total_news_map": br.get("total_news_map") or {},
        "official_metrics_reference": br.get("official_metrics_reference") or [],
        "source_articles": slim_docs,
    }
    if show_mode == "NEWS":
      truth_rule = (
          "- **HARD NEWS EVIDENCE LOCK:** Answer strictly from `SEGMENT DOSSIER`, `official_metrics_reference`, `LIVE CONTEXT`, and established public historical record. "
          "NEVER invent unverified numbers, quotes, motives, or physical dimensions! If an important question (like official reason, motive, or missing safety audit) is genuinely unanswered by sources, OMIT it from `qa_pairs` and list it inside `unanswered_gaps`."
      )
      extra_ctx = json.dumps({"day_context": day_ctx, "verified_metric_deltas": metric_deltas}, ensure_ascii=False)
    else:
      truth_rule = (
          "- **LIFESTYLE / ENTERTAINMENT / UTILITY FULL-DEPTH LOCK:** Synthesize `SEGMENT DOSSIER` + `LIVE CONTEXT` + verified domain expertise "
          "(exact kitchen measurements/steps, dermatologist/doctor/physio cautions, who should avoid, Kolkata home/bazaar swaps & rupee math, exact named OTT/cinema/anime titles, platforms, pacing, tone, what stands out vs. falls flat, and honest verdict). "
          "NEVER invent fake breaking-news quotes or fake real-person biographies."
      )
      extra_ctx = json.dumps(
          {"day_context": day_ctx, "todays_story_situation": story_sit, "bone_categories": bone_cats},
          ensure_ascii=False,
      )

    interrog_prompt = f"""
You are the **Senior Forensic Interrogation Desk** for **{show_name}** ({edition_slot} | {edition_id}), working between Deep Info Collection and Script Articulation.
Interrogate **Segment #{rk} (`{slug_lbl}`)** thoroughly using the **152-Question Interrogation Bank** below and return a rich, complete **Question & Answer (`qa_pairs`)** dossier so the scriptwriters have EVERY angle, nuance, sequence, metric, and caveat before writing a single line of dialogue!

### STRICT INTERROGATION RULES:
1. **GO THROUGH ALL 152 QUESTIONS & ANSWER EVERY APPLICABLE ONE:** Cover every single relevant dimension (actors, victims/beneficiaries, sequence, root cause, turning point, numbers/scale/timing, history/precedent, Side A vs. Side B, hidden catch/irony, household wallet/commute/safety impact, usage/steps/side-effects/who-should-avoid/cheaper-alternative for lifestyle, premise/access/pacing/tone/standouts/flaws for entertainment, and visual ground reality).
2. **STRICTLY LEAVE OUT NON-APPLICABLE OR UNSUPPORTED QUESTIONS:** If a question does NOT apply to this story/segment (e.g. movie pacing on a train timetable story, archaic duplicates already fully answered by a direct question, or unverified specs), **SKIP IT COMPLETELY**. NEVER emit `"N/A"`, `"Not applicable"`, `"Not mentioned"`, or `"Unknown"` as an answer!
3. **CLEAN Q&A FORMAT:** Keep each answer concrete, specific, and dense with real names, numbers, dates, steps, and mechanisms (1–3 crisp sentences each; target **22 to 45 high-value answered Q&As** per segment, strictly Latin ASCII English).
{truth_rule}

### 152-QUESTION INTERROGATION BANK:
{INTERROGATION_QUESTION_BANK}

### LIVE CONTEXT:
{extra_ctx}

### SEGMENT #{rk} COMPLETE COLLECTED DOSSIER:
{json.dumps(br_payload, ensure_ascii=False)}
"""

    def _validate_interrog(d: dict) -> AuditReport:
      rep = AuditReport()
      raw_qas = d.get("qa_pairs") or []
      clean_qas = [
          q for q in raw_qas
          if isinstance(q, dict)
          and str(q.get("question") or "").strip()
          and str(q.get("answer") or "").strip()
          and not _na_re.match(str(q.get("answer") or "").strip())
      ]
      d["qa_pairs"] = clean_qas
      if len(clean_qas) < 12:
        rep.add_defect(
            gate="INTERROGATION_DEPTH",
            exact_path="qa_pairs",
            offending_value=f"{len(clean_qas)} valid Q&As (need >=12)",
            why_it_failed=f"Returned only {len(clean_qas)} non-empty applicable Q&As for Segment #{rk} (need at least 12 thorough Q&As).",
            how_to_fix="Answer more applicable questions from #1-#152 (covering who/what/when/where/why/how, timeline, scale, history, Side A vs Side B, hidden catch, household impact, and domain specifics) while skipping inapplicable ones.",
            severity=25,
            category="STRUCTURAL",
        )
      if re.search(r"[\u0980-\u09FF]", json.dumps(d, ensure_ascii=False)):
        rep.add_defect(
            gate="NON_LATIN",
            exact_path="qa_pairs",
            offending_value="Bengali Unicode detected",
            why_it_failed="Interrogation Q&A contained non-Latin script.",
            how_to_fix="Write all questions and answers strictly in clean English Latin script.",
            severity=20,
            category="STRUCTURAL",
        )
      return rep

    res = call_gemini_structured(
        keys=rot_keys,
        prompt=interrog_prompt,
        schema_cls=SegmentInterrogationOutput,
        validator_fn=_validate_interrog,
        stage_label=f"Step 2B Interrogation Desk ({rk}/{len(briefs)} - {slug_lbl})",
        temperature=0.25,
    )
    res["story_rank"] = rk
    res["segment_label"] = res.get("segment_label") or slug_lbl
    print(
        f"[Step 2B | Interrogation OK] Rank #{rk} ({slug_lbl}): "
        f"{len(res.get('qa_pairs') or [])} Q&As answered, {len(res.get('unanswered_gaps') or [])} blind spot(s).",
        flush=True,
    )
    return rk, res

  print(
      f"\n[{edition_id}] STEP 2B INTERROGATION DESK: Running 152-question Q&A deep interrogation across "
      f"{len(briefs)} segment(s) in parallel...",
      flush=True,
  )
  results_map: dict[int, dict] = {}
  workers = max(1, min(4, len(keys), len(briefs)))
  with ThreadPoolExecutor(max_workers=workers) as iq_pool:
    futs = [iq_pool.submit(_interrogate_one, i, br) for i, br in enumerate(briefs)]
    for fut in as_completed(futs):
      rk_done, iq_done = fut.result()
      results_map[rk_done] = iq_done

  os.makedirs(os.path.dirname(INTERROGATION_JSON), exist_ok=True)
  with open(INTERROGATION_JSON, "w", encoding="utf-8") as iqf:
    json.dump(
        {
            "edition_id": edition_id,
            "edition_slot": edition_slot,
            "saved_at_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
            "segments": {str(k): results_map[k] for k in sorted(results_map.keys())},
        },
        iqf,
        indent=2,
        ensure_ascii=False,
    )
  print(f"[Step 2B | Interrogation Desk] Saved full Q&A dossier -> {INTERROGATION_JSON}", flush=True)
  return results_map


def generate_broadcast_package(edition_override: str = ""):
  edition_id, edition_slot = get_current_edition(edition_override)
  cfg = EDITION_CONFIG[edition_slot]
  show_name = cfg["show_name"]
  show_mode = cfg["mode"]
  keys = load_gemini_keys()
  candidates = fetch_fresh_candidates(edition_slot=edition_slot)
  if show_mode != "NEWS":
    candidates = filter_scraped_entertainment(candidates, edition_slot=edition_slot)
  evergreen_block = build_rotation_and_ban_prompt(edition_slot)
  ex_state = new_episode_state()
  global_ex_rules = format_global_guardrails()

  if len(candidates) < 10:
    print(f"Only {len(candidates)} fresh unseen stories found. Run step1_ingest_news.py first.")
    return None

  history_hrs = 744 if show_mode != "NEWS" else 72  # >=31 days (1+ month) anti-repeat for all non-news shows
  history_lim = 260 if show_mode != "NEWS" else 60
  recently_aired_history = fetch_recently_aired_stories(
      hours=history_hrs, limit=history_lim, show_mode=show_mode
  )

  # Stage 1A (Canonical English Translation/Transliteration + Fingerprinting) + Stage 1B (Cross-Language Dedup + Pre-Clustering)
  candidates = canonicalize_and_fingerprint_candidates(candidates, keys, edition_slot=edition_slot)
  candidates = deduplicate_and_cluster_candidates(candidates, recently_aired_history, edition_slot=edition_slot)
  cand_fp_by_id = {c["article_id"]: str(c.get("event_fingerprint") or c.get("canonical_en") or "") for c in candidates}

  special_instructions, live_grounding_data, expected_segments = build_edition_special_instructions(
      edition_slot, recently_aired=recently_aired_history, keys=keys
  )
  live_grounding_data["verified_metric_deltas"] = build_verified_metric_deltas(
      live_grounding_data, edition_slot=edition_slot
  )
  active_fest = detect_active_indian_festival_brief(datetime.now(IST))
  active_fest_key = str(active_fest.get("festival_key") or "").upper()
  if active_fest:
    live_grounding_data["active_indian_festival"] = active_fest
    print(f"[Step 2 | Festival Active] {active_fest['festival_name']} ({active_fest_key})", flush=True)
  compact_feed = [
      {
          "article_id": c["article_id"],
          "bucket": c.get("bucket", "NEWS"),
          "region": c["region"],
          "lang": c.get("lang", "en"),
          "age_hours": c.get("age_hours"),
          "sources": c["all_sources"],
          "is_bengal_front_page": any(s == "Anandabazar Front Page" for s in (c.get("all_sources") or [c.get("source", "")])),
          "is_active_holiday_story": bool(active_fest_key and matches_active_festival(f"{c.get('canonical_en', '')} {c.get('title', '')} {c.get('summary', '')}", active_fest_key)),
          "buzz_count": c["buzz_count"],
          "local_weight": c.get("local_weight", 1.0),
          "local_tier": c.get("local_tier", "STANDARD"),
          "canonical_en": c.get("canonical_en", c["title"]),
          "event_fingerprint": c.get("event_fingerprint", ""),
          "pre_clustered_angles": (c.get("pre_clustered_angles") or [])[:4],
          "title": c["title"],
          "summary": (c["summary"] or "")[:240],
          "full_context": c.get("full_context", "")[:420],
      }
      for c in candidates
  ]

  now_ist = datetime.now(IST)
  edition_date_display = f"{now_ist.day} {now_ist.strftime('%B %Y').upper()}"

  if show_mode == "PINK_F2F":
    pink_bone_cats = (live_grounding_data.get("todays_bone_blueprint") or {}).get("bone_categories") or {}
    pink_bone_sit = live_grounding_data.get("todays_story_situation") or {}
    call1_role_header = f"""
You are the Chief Showrunner for **{show_name}** (Comforting, Intimate 2-Sister Safe Space for Girls — ZERO News Bulletin Tone!).
**BONE (STORY SITUATION + 8 SEGMENT SLOTS) FIRST -> 1-TO-1 MEAT SECOND:**
- **LOCKED STORY SITUATION (BONE PART 1 — EPISODE SPINE):** {json.dumps(pink_bone_sit, ensure_ascii=False)}
- **LOCKED 8 SEGMENT CATEGORIES (BONE PART 2):** {json.dumps(pink_bone_cats, ensure_ascii=False)}
For EVERY selected brief, pick real scraped meat matching its exact drawn category AND note in `untold_backstory_and_debate` how Nandini & Sohini can tie that real tip/review naturally into today's locked story situation!
Select **EXACTLY 8 COMPLETELY DISTINCT, NON-OVERLAPPING Source Briefs** (rank 1 to 8 — NEVER assign the same recipe, person, or topic to two slots!):
- Rank #1 (`BEAUTY_WEATHER` -> LOCKED TODAY TO: **{pink_bone_cats.get('BEAUTY_WEATHER', 'Self-Care & Life')}**): Match THIS exact drawn category strictly (whether beauty/intimate care, relationships/family, life stage, pet parenting from a woman's perspective, or home living — use vetted clinical sources if intimate/medical!).
- Rank #2 (`FASHION` -> LOCKED TODAY TO: **{pink_bone_cats.get('FASHION', 'Fashion & Styling')}**): Match THIS exact drawn category strictly (favoring Bengali home / Kolkata bazaar accessibility).
- Rank #3 (`BEAUTY_GLOBAL` -> LOCKED TODAY TO: **{pink_bone_cats.get('BEAUTY_GLOBAL', 'Global Ritual')}**): Match THIS exact drawn category strictly with a Kolkata kitchen/bazaar swap.
- Rank #4 (`LADIES_GYM` -> LOCKED TODAY TO: **{pink_bone_cats.get('LADIES_GYM', 'Body & Mindset')}**): Match THIS exact drawn category strictly (whether workout/body care OR mental health/confidence/mindset!).
- Rank #5 (`EATING_HABITS` -> LOCKED TODAY TO: **{pink_bone_cats.get('EATING_HABITS', 'Smart Nutrition')}**): Match THIS exact drawn category strictly (MUST be a DIFFERENT dish/ingredient from Rank #1 & #3!).
- Rank #6 (`SELFIE` -> LOCKED TODAY TO: **{pink_bone_cats.get('SELFIE', 'Filming & Digital')}**): Match THIS exact drawn category strictly (whether portraits/reels/editing OR cyber safety/gadgets/digital habits — ZERO corporate M&A!).
- Rank #7 (`OTT` -> LOCKED TODAY TO: **{pink_bone_cats.get('OTT', 'Films, OTT & Outings')}**): Match THIS exact drawn category strictly with EXACT NAMED real titles/platforms/places (NEVER generic 'best streaming hits'!).
- Rank #8 (`WOMEN_WINS` -> LOCKED TODAY TO: **{pink_bone_cats.get('WOMEN_WINS', 'Women Growth')}**): Match THIS exact drawn category strictly (whether career, money/finance, safety/rights, or a named real woman achiever — ZERO court crime, divorce decrees, murders, or politics!).
- **STRICT WOMEN-ONLY & ON-THEME GATE (ZERO OFF-THEME VIRAL NEWS!):** Every single one of the 8 briefs MUST belong strictly to women's self-care, fashion, beauty, fitness, nutrition, filming/portraits, films/OTT, or a **woman's** real achievement/career/money growth. STRICTLY REJECT any male-protagonist story or unrelated viral human-interest news (e.g., a man rescuing a dog, random animal rescues, or generic male feel-good stories)!
"""
  elif show_mode == "OWLS_ADDA":
    owls_bone_cats = (live_grounding_data.get("todays_bone_blueprint") or {}).get("bone_categories") or {}
    owls_bone_sit = live_grounding_data.get("todays_story_situation") or {}
    call1_role_header = f"""
You are the Chief Showrunner for **{show_name}** (Comforting, Relaxing Shared Hostel-Room Unwind of 4-5 Kindergarten Best Friends — ZERO Hard News!).
**BONE (HOSTEL STORY SITUATION + 6 SEGMENT SLOTS) FIRST -> 1-TO-1 MEAT SECOND:**
- **LOCKED HOSTEL STORY SITUATION (BONE PART 1 — EPISODE SPINE):** {json.dumps(owls_bone_sit, ensure_ascii=False)}
- **LOCKED 6 SEGMENT CATEGORIES (BONE PART 2):** {json.dumps(owls_bone_cats, ensure_ascii=False)}
For EVERY selected brief, pick real scraped meat matching its exact drawn category AND note in `untold_backstory_and_debate` how the 5 kindergarten hostel roommates can weave that real rating/match/dish/curiosity organically into tonight's locked hostel situation!
Select **EXACTLY 6 COMPLETELY DISTINCT, NON-OVERLAPPING Source Briefs** (rank 1 to 6):
- Rank #1 (`OTT` -> LOCKED TODAY TO: Cinema=**{owls_bone_cats.get('CINEMA', 'Cinema')}** | Anime/LitRPG=**{owls_bone_cats.get('ANIME', 'Anime')}** | OTT=**{owls_bone_cats.get('OTT', 'OTT')}**): EXACT NAMED real title(s) & platforms matching today's drawn lanes (NEVER generic roundups or corporate tech news!).
- Rank #2 (`SPORTS_OTT` -> LOCKED TODAY TO: **{owls_bone_cats.get('SPORTS_OTT', 'Sports Adda')}**): Match THIS exact drawn sports category/lens strictly.
- Rank #3 (`CULINARY` -> LOCKED TODAY TO: **{owls_bone_cats.get('CULINARY', 'Night Kitchen')}**): Specific named late-night dish/hostel hack matching THIS exact drawn food category.
- Rank #4 (`WELLNESS` -> LOCKED TODAY TO: **{owls_bone_cats.get('WELLNESS', 'Night Wildcard')}**): Match THIS exact drawn category strictly for Segment #4 Beat 2 (paired with live Kolkata weather).
- Rank #5 (`LATE_CURIOSITY_2` -> LOCKED TODAY TO: **{owls_bone_cats.get('LATE_CURIOSITY_2', 'Midnight Curiosity')}**): Match THIS exact drawn category strictly (MUST be completely distinct from Rank #4!).
- Rank #6 (`REMEDY` -> LOCKED TODAY TO: **{owls_bone_cats.get('REMEDY', 'Bedtime Comfort')}**): Gender-neutral bedtime comfort/sleep reset matching THIS exact drawn category (paired with 12-Rashi).
- STRICTLY EXCLUDE politics, courts, murders, arrests, scams, corporate buyouts, and war news.
"""
  else:
    call1_role_header = f"""
You are the Chief Editorial Strategist & Investigative Researcher for "The AI Newsroom" ({edition_slot} — 12-Hour Hard News Window).
Perform **Stage 1: Heavy Analytical Prioritization, Emotional Human-Stake & Debate Extraction** for **{edition_slot}** ({edition_date_display} | {edition_id}).
"""

  target_news_cnt = int(cfg["news_count"])

  if show_mode == "NEWS":
    call1_rules_block = f"""
Review the {len(compact_feed)} multilingual news candidates (`en`, `bn`, `hi`, `ml`, `ta`, `te`, `mr`, `ja`, `ko`, `zh`, `fr`, `es`, `de`, `it`, `pt`) and select the **Top {target_news_cnt} Highest-TRP Front-Page Breaking News Stories** + **15 English Ticker Items**.

### 1. FRONT-PAGE NEWSROOM COMPOSITE TRP & VIRALITY RANKING RULES (OUTLET-NEUTRAL & COMPACT):
- **STRICT MEDIA-HOUSE NEUTRALITY (ZERO OUTLET BIAS):** Treat EVERY local, Indian, and global publisher equally—**NEVER favor or prioritize any specific newspaper, TV channel, or wire agency!** Score strictly on citizen impact, freshness, and multi-outlet convergence (`buzz_count`).
- **Base Virality, Front-Page Shocks & Boring-PR Rejection (`base_virality_score`: 0–60 pts — STORY POWER IS KING!):**
  - Give **50–60 pts** ONLY to genuinely **FRESH, HIGH-EMOTION, HIGH-STAKES** front-page shocks (check `is_bengal_front_page: true` leads first!): **police encounters / dramatic justice twists**, **Bangladesh/Bengal-border political shocks (Sheikh Hasina return, Dhaka unrest)**, **100% US tariffs / trade wars / fuel & rupee shocks**, **major disasters or blasts**, **viral Bollywood/celebrity crime or extortion**, **landmark Supreme Court / High Court verdicts**, **Kolkata Metro / CESC / daily commuter & wallet shocks**, **massive bank/UPI cyberattacks**, and **marquee sports drama**.
  - **ACTIVE HOLIDAY / FESTIVAL PRIORITY BOOST (`is_active_holiday_story: true`):** Whenever today is an active festival or public holiday (`{active_fest.get('festival_name', 'None') if active_fest else 'None'}`), give genuine holiday-linked stories (Kolkata heritage bakeries, Park Street/pandal crowds & traffic advisories, festive markets, travel surges, cultural spotlights, or holiday security alerts) a strong **+12 to +14 priority boost** so **1 to 2** standout holiday stories naturally earn slots in today's main slate alongside top breaking shocks (never letting hollow fluff outrank a major crisis!).
  - **HARD LOW-TRP CEILING (MAX 15–22 PTS — NEVER WASTE MAIN SLOTS ON BORING WIRE FILLER!):**
    * Routine state cabinet approvals, MoUs, foundation stones, or future promises (*"approved 4 new colleges"*, *"land pattas in 3 months"*) -> **max 18 pts** (ticker only!).
    * Minor earthquakes/tremors (`< 5.5 magnitude`) with **zero damage and zero casualties** -> **max 18 pts**!
    * Routine diplomatic praise or thank-you shoutouts (*"Trump thanks Air India for Boeing order"*) -> **max 20 pts**!
    * Dry B2B corporate IPO filings (*"Quest Global files DRHP"*) -> **max 22 pts** unless it is a household consumer mega-brand!
  - **KOLKATA EMOTIONAL GRAVITY (WHAT MAKES A KOLKATAN STOP SCROLLING):** Rank highest for (a) **systemic betrayal & local pain** (hospital negligence, 9-hour Metro breakdowns, deadly adulterated food/liquor), (b) **moral defiance & pride** (turning down huge money on principle, refusing a trophy in protest), (c) **silent kitchen-table & SIP threats** (pesticides in daily food, global rate hikes hitting Indian mutual funds), and (d) **immediate Bengal-border tremors** (Bangladesh unrest, Ganga water treaty).
  - **EVENT SHELF-LIFE — EXPIRED THREATS ARE TRASH:** A bomb threat or abandoned-bag scare (*Park Street bag*, *threat mail*) is top priority **ONLY while live on that same day**. Once the day passes with no explosion and no arrest, **REJECT IT COMPLETELY** the next morning — yesterday's cleared scare is trash!
  - **NO NEWSPAPER FOLLOW-UP SLOTS (ONLY "NEWS NEWS" BREAKS):** We have 5–8 video slots, NOT a 20-page newspaper. Once an event has aired, **DO NOT pick follow-ups** — skip incremental death tolls, rescue methods (borehole, camera, drilling, pumping water), routine arrests/remands/bail, probe panels, statements, or court dates. Only pick an already-aired topic if a **standalone major break** hits that stops viewers cold on its own (e.g. *a new mine disaster*, *people taking revenge / mob retaliation*, *a major escape*, or a *dramatic reversal*).
  - **SLATE ORDERING — CARRYOVER SPORTS GOES LAST:** Slots #1–#2 belong to fresh, high-pain Kolkata/Bengal or national shocks. Yesterday's carryover sports debates (e.g. *Kohli & Gill — veterans outclassing youngsters*) belong strictly in the **FINAL hard-news slot** (and must extract the *debate/thesis answered*, never just yesterday's scorecard)!
- **BALANCED REGION PRIORITY HIERARCHY (`KOLKATA > WEST_BENGAL > INDIA > WORLD` — STRONG LOCAL EDGE WITHOUT LETTING BORING PR BEAT BIG NEWS!):**
  - **`KOLKATA` (Kolkata city & Greater Kolkata Metro — Kolkata Metro lines, CESC, KMC, Kolkata Police, Park Street, Salt Lake, Howrah, East Bengal / Mohun Bagan) = `region_weight: +22`** *(set `region: "WEST_BENGAL"`)*.
  - **`WEST_BENGAL` (Rest of West Bengal districts — Nadia, Asansol, Durgapur, Siliguri, Darjeeling, Malda, Birbhum, Murshidabad, Bangladesh-border shocks directly impacting Bengal) = `region_weight: +18`** (`region: "WEST_BENGAL"`).
  - **`INDIA` (National India — Supreme Court verdicts, RBI/UPI shocks, viral Bollywood/celebrity crime, major defense/diplomacy, Indian sports) = `region_weight: +12`** (`region: "INDIA"`).
  - **`WORLD` (Major Global Shock — 100% US tariffs, Hasina/Bangladesh crisis, war/bombings, oil/Fed shocks, Big Tech/AI crises) = `region_weight: +8`** (`region: "WORLD"` — US/Trump/UK stories are strictly `WORLD`!).
  - **`WORLD` (Other Foreign Domestic Politics) = `region_weight: +3`** (`region: "WORLD"`).
- **Archetype Weightage (`archetype_weight`: +8 to +10 pts):**
  - `HOUSEHOLD_HEALTH_CLIMATE` (`+10` — disasters/blasts, electricity/milk/fuel wallet shocks, Metro/aviation disruptions & major consumer/airline deals)
  - `POLITICAL_FLASHPOINT` (`+10` — FRESH eye-catching political flashpoints & decisive court orders ONLY; apply the Follow-Up Decay penalty to dragging battles and routine session-opening wrappers!)
  - `CULTURE_SPORTS_VIRAL` (`+9` — high audience appetite! Boost major Kolkata football, India cricket, chess & marquee sports drama)
  - `SCANDAL_CRIME_FRAUD` (`+8`)
  - `BORDER_GEOPOLITICS_CYBER` (`+8` — central-bank rate hikes, trade deals, AI cyber threats & Big Tech fines)
- **RELATED NEWS DISCOVERY RULE (`related_news_items` — BUILD "THE TOTAL NEWS" FOR DEEP DIVE!):**
  - First pick the winning stories purely by priority/TRP as above. Then, for EACH winning story, scan ALL remaining items in `CANDIDATE STORIES` and attach **up to 3 genuinely related news items** in `related_news_items` (linking their exact `article_id` both in `related_news_items[].article_id` and `related_article_ids`, plus focused `search_query` keywords so Stage 2 digs up full reports on EVERY item!):
    - **Pattern 1 — Multi-Angle & Impact Thread:** Main news: *"PM Modi signed a trade deal with US"* -> attach related items: (1) *"PM Modi signed a trade deal with UK"* (`PARALLEL_EVENT`), (2) *"Farmers will get more benefit from the UK deal"* (`IMPACT_DETAIL`).
    - **Pattern 2 — Parallel Sibling Events:** Main news: *"Mohun Bagan drew against Mumbai City FC"* -> attach related item: (1) *"East Bengal drew against Bengaluru FC"* (`PARALLEL_EVENT`).
    - **Pattern 3 — Same-Crisis / Household Cluster:** Attach arrests, official safety audits, or linked household utility hikes belonging to the same theme.
  - Once an article is pulled into a story's `related_news_items`, **DO NOT** give it a separate Top-{target_news_cnt} slot or repeat it in `ticker_items`. If a story has no genuinely related news in the feed, leave `related_news_items: []`—NEVER force unrelated stories together!
- **Multi-Paper Repetition (`buzz_weight`: 0 to +16 pts):** `+4 pts` per additional outlet covering the same event.
- **Exact Category Accuracy:** Assign the exact true `category` (`POLITICS`, `DISASTER`, `AVIATION`, `ECONOMY`, `CRIME`, `HEALTH`, `WORLD AFFAIRS`, `SPORTS`, `ENTERTAINMENT`, `SCIENCE & TECH`, `DEFENSE`) — tag movies/box-office/cinema strictly as `ENTERTAINMENT` (NEVER `SPORTS`!), AI/tech governance as `SCIENCE & TECH`, rail/Vande Bharat as `ECONOMY`, airline deals/outages as `AVIATION`, and NEVER tag a mine blast or airline outage as `HEALTH`! Always write the plural of FIR as **`FIRS`** (NEVER `FIRES`!).
- **PURE WEIGHT-BASED MERIT (STRICTLY NO FORCED REGIONAL QUOTA!):** Return **EXACTLY {target_news_cnt} stories** in `top_5_stories` ranked strictly by composite TRP score (`base_virality_score + region_weight + archetype_weight + buzz_weight`). The balanced region weights (`Kolkata +22 > West Bengal +18 > India +12 > World +8/+3`) give local news a natural edge without letting boring PR outrank major breaking news—**NEVER force a weak Kolkata or West Bengal story into the slate just to hit a quota!** On days when Kolkata or West Bengal has no strong breaking news, it is 100% acceptable to have **0 Kolkata/WB stories** and fill all `{target_news_cnt}` slots with the strongest India & World stories.
- **COHERENT CLUBBING ONLY:** Only club micro-stories that share a real unifying theme (e.g., two Kolkata football matches, or two household utility hikes, or all updates on one disaster/summit) — NEVER mash unrelated Supreme Court rulings onto a GST Parliament bill!
- **STRICT LEADER DIVERSITY & ANTI-FILLER RULE:** Max 1 story per political leader unless two completely unrelated crises break simultaneously (hard cap: 2). Reject stale items (>24h old launches/events), quiet foreign obituaries, **routine "Parliament session opens / bills listed" wrappers** (unless a specific bill actually passed/notified today), and dry PR ceremonies whenever breaking Kolkata Metro/civic shocks, oil/central-bank moves, or major sports results exist in the pool. Story #1 MUST have an active shock verb and a named person, city, or institution.

### 2. MANDATORY DEBATE, HUMAN STAKE & HISTORICAL DEPTH EXTRACTION (FOR EACH OF THE TOP {target_news_cnt}):
- **HEALTH:** Contrast ignored past failures vs urgent action now, centered on ordinary families.
- **SCANDAL / CRIME:** Highlight concrete actions taken and how accused/criminals are being punished.
- **WAR / GEOPOLITICS:** Trace rival history, allies, and real impact on Indian fuel, travel, or citizens.
- **SPORTS (`CULTURE_SPORTS_VIRAL`):** Highlight the drama in terms of **fans who watched live vs. those who missed out**, plus past struggle and tactical turning point.
- **POLITICS:** Reframe political clashes around **public safety, everyday commuter/taxpayer impact, and accountability**.
- **USEFUL MIDDLE-CLASS QUESTION:** Turn `verdict_and_debate_question` into ONE plain-English question a middle-class viewer genuinely wants to debate.

### 3. FACT-SAFETY & OPTIONAL INDIAN HELPLINE EXTRACTION:
- Populate `fact_safety_caveat` accurately when allegations or unverified claims exist.
- `civic_utility_tip` is **STRICTLY OPTIONAL**: leave it empty `""` for politics, sports, court orders, and foreign news. Populate ONLY when the story itself is an active Indian cyber scam, medical-billing dispute, or local safety alert using real Indian helplines (`1930`, `cybercrime.gov.in`, `100`, `1915`).
"""
  else:
    call1_rules_block = f"""
Review the {len(compact_feed)} topic-filtered candidates (`WOMEN_WINS`, `BEAUTY_FASHION`, `OTT_ANIME`, `WOMEN_FITNESS`, `WOMEN_NUTRITION`, `SPORTS`, `TRAVEL`, `COMEBACKS`, `FOOD`) and return **{target_news_cnt} Distinct Source Briefs** matching the show's exact pillars above + **15 On-Theme English Ticker Highlights** (ZERO murders, arrests, or partisan politics in either briefs or ticker!).
- **LOCAL ACCESSIBILITY PRIORITY (`local_weight`):** For beauty, skincare, fashion, food, and lifestyle selections, strongly favor **`1.5x` (`BENGALI_HOME_1.5X`)** home remedies/home-prepared Bengali staples first, then **`1.3x` (`KOLKATA_MARKET_1.3X`)** Kolkata-market finds, then **`1.1x` (`INDIA_MARKET_1.1X`)** Indian-market items before purely global picks!
- Prioritize candidates from non-`NEWS` buckets first, using `NEWS` candidates only if a positive women's achievement, sports win, comeback, or active-holiday cultural highlight (`is_active_holiday_story: true` on `{active_fest.get('festival_name', 'None') if active_fest else 'None'}`) appears there!
- Keep `fact_safety_caveat` accurate (e.g., noting skincare/remedies support daily wellness and don't replace doctors).
- Score `base_virality_score` (0–50), `region_weight` (`WEST_BENGAL` +40, `INDIA` +25, `WORLD` +10), `archetype_weight` (+6 to +10), and `buzz_weight` (+4 per extra source).
{ORIGINAL_SYNTHESIS_RESEARCH_RULE}
"""

  call1_ex_key = "NEWS" if show_mode == "NEWS" else edition_slot
  call1_examples = format_section_examples(
      "step2_call1_prioritization",
      call1_ex_key,
      seed=f"{edition_id}:call1",
      header_label=f"PRIORITIZATION EXAMPLES ({call1_ex_key} — 2 RANDOMIZED)",
  )

  # GEMINI CALL 1: HEAVY PRIORITIZATION, WEIGHTED SCORING & DEBATE EXTRACTION
  call1_prompt = f"""
{call1_role_header}

{call1_rules_block}
{RAW_PSYCHOLOGICAL_DESIRE_ENGINE}
{evergreen_block if show_mode != "NEWS" else ""}
{call1_examples}

### STRICT ANTI-REPEAT — STANDALONE "NEWS NEWS" MAJOR BREAKS ONLY (ALL LANGUAGES):
- Default rule: **DO NOT select** any candidate (in Bengali, Hindi, English, or any language) about an event already in `RECENTLY_AIRED_DO_NOT_REPEAT`. We do **NOT** have newspaper space for follow-up columns!
- **STRICTLY *NOT* A MAJOR UPDATE — SKIP COMPLETELY:** Incremental death tolls, more bodies recovered, continuing rescue/search ops, drilling boreholes, lowering cameras, pumping water, fan/ventilation delays, routine arrests/remands/bail/chargesheets, probe/inquiry panels, official statements, or rescue wrap-ups.
- **ONLY VALID EXCEPTION (MAX 1 PER EDITION, NEVER RANK #1):** Allow an already-aired topic **ONLY** when a **standalone major break** happens that qualifies as breaking "news news" all by itself—for example, **a new mine disaster**, **enraged people taking revenge / mob retaliation**, or an extraordinary reversal (mass jailbreak, top-level fall/resignation, war declared). Set `is_major_update_to_aired: true` and state ONLY that major break in `major_update_delta`.

"""

  aired_news_index = [
      (
          rec,
          f"{rec.get('event_fingerprint', '')} {rec.get('category_slug', '')} {rec.get('headline', '')}".lower(),
          normalize_tokens(f"{rec.get('event_fingerprint', '')} {rec.get('category_slug', '')} {rec.get('headline', '')}"),
          normalize_tokens(f"{rec.get('event_fingerprint', '')} {rec.get('category_slug', '')} {rec.get('headline', '')} {rec.get('summary', '')}"),
      )
      for rec in recently_aired_history
  ]

  _generic_match_toks = {
      "india", "indian", "west", "bengal", "kolkata", "delhi", "mumbai", "world", "state",
      "police", "court", "govt", "government", "minister", "chief", "official", "officials",
      "news", "report", "reports", "deal", "case", "probe", "order", "orders", "people",
      "today", "years", "first", "major", "after", "under", "against", "between",
  }
  _weak_delta_re = re.compile(
      r"\b(death\s+toll|toll\s+(?:hits|reaches|rises|climbs)|bodies\s+recovered|more\s+bodies|additional\s+bodies|"
      r"probe\s+panel|high[- ]level\s+panel|inquiry\s+panel|committee\s+formed|search\s+continues|rescue\s+continues|"
      r"rescue\s+(?:ends|called\s+off)|fan\s+fail|exhaust\s+fan|ventilation|"
      r"borehole|lower(?:ing|s)?\s+a?\s*camera|drill(?:ing|s)?|pump(?:ing)?\s+water|rescue\s+(?:plan|tactic|method)|"
      r"remand|custody|bail|chargesheet|hearing|adjourned|notice|show[- ]cause|suspended|ex[- ]gratia|compensation)\b",
      re.I,
  )
  _pink_offtheme_re = re.compile(
      r"\b((?:a\s+|this\s+|young\s+|old\s+)?(?:man|guy|boy|father|dad|husband)\s+(?:who\s+)?(?:rescues?|rescued|saves?|saved|adopts?|adopted|helps?|helped|wins?|won|builds?|built)|"
      r"(?:stray\s+)?(?:dog|puppy|cat|kitten|animal)\s+rescue|rescues?\s+(?:a\s+)?(?:stray\s+)?(?:dog|puppy|cat|kitten|animal)|"
      r"rescued\s+(?:a\s+)?(?:stray\s+)?(?:dog|puppy|cat|kitten|animal)|high\s+court|supreme\s+court|divorce\s+decree|acquisition\s+deal)\b",
      re.I,
  )

  def _inspect_call1_slate(d: dict) -> tuple[bool, set[str], List[str]]:
    stories_c1 = d.get("top_5_stories") or []
    if len(stories_c1) < target_news_cnt:
      return False, set(), []
    bad_ids: set[str] = set()
    bad_slugs: List[str] = []

    if show_mode == "PINK_F2F":
      for st_p in stories_c1[:target_news_cnt]:
        p_chk = f"{st_p.get('category_slug', '')} {st_p.get('flashpoint_summary', '')}"
        if _pink_offtheme_re.search(p_chk):
          slug_p = str(st_p.get("category_slug") or "").strip()
          bad_slugs.append(slug_p)
          if st_p.get("source_article_id"):
            bad_ids.add(str(st_p["source_article_id"]).strip())
          bad_ids.update(str(x).strip() for x in (st_p.get("related_article_ids") or []) if x)
      return (len(bad_slugs) == 0), bad_ids, bad_slugs

    if show_mode != "NEWS" or not aired_news_index:
      return True, set(), []

    major_updates_used = 0
    max_allowed_updates = 1
    for st in stories_c1[:target_news_cnt]:
      b_slug = str(st.get("category_slug") or "")
      b_sum = str(st.get("flashpoint_summary") or "")
      b_slug_tok = normalize_tokens(b_slug)
      b_slug_spec = b_slug_tok - _generic_match_toks
      b_all_low = f"{b_slug} {b_sum}".lower()
      b_all_tok = normalize_tokens(b_all_low)
      b_all_spec = b_all_tok - _generic_match_toks

      matched_recs = []
      matched_all_tok: set[str] = set()
      for rec, a_head_low, a_head_tok, a_all_tok in aired_news_index:
        a_all_spec = a_all_tok - _generic_match_toks
        if (
            len(b_slug_tok & a_head_tok) >= 2
            or len(b_all_tok & a_head_tok) >= 3
            or len(b_slug_spec & a_all_spec) >= 2
            or len(b_all_spec & a_all_spec) >= 4
            or _fast_headlines_match(b_all_low, b_all_tok, a_head_low, a_head_tok, threshold=0.45)
        ):
          matched_recs.append(rec)
          matched_all_tok |= a_all_tok

      if matched_recs:
        is_maj = bool(st.get("is_major_update_to_aired"))
        delta = str(st.get("major_update_delta") or "").strip()
        novel_delta_toks = normalize_tokens(delta) - matched_all_tok
        has_major_break = bool(MAJOR_BREAK_RE.search(delta))
        is_weak_followup = bool(_weak_delta_re.search(delta)) and not has_major_break

        if (
            not is_maj
            or not has_major_break
            or is_weak_followup
            or len(delta) < 18
            or len(novel_delta_toks) < 2
            or major_updates_used >= max_allowed_updates
        ):
          bad_slugs.append(b_slug)
          if st.get("source_article_id"):
            bad_ids.add(str(st["source_article_id"]).strip())
          bad_ids.update(str(x).strip() for x in (st.get("related_article_ids") or []) if x)
        else:
          major_updates_used += 1
          print(f"[Step 2 | Major Break Accepted] '{b_slug}' -> NEW: {delta}", flush=True)

    return (len(bad_slugs) == 0), bad_ids, bad_slugs

  print(f"[{edition_id}] GEMINI CALL 1/2: Heavy Prioritization (Target: {target_news_cnt} stories), Scoring & Debate Extraction...")
  active_feed = list(compact_feed)
  hard_banned_slugs: List[str] = []
  call1_attempt = 0
  while True:
    call1_attempt += 1
    ban_clause = (
        f"\nREJECTED_ALREADY_AIRED_DO_NOT_PICK_AGAIN:\n{json.dumps(hard_banned_slugs, ensure_ascii=False)}\n"
        if hard_banned_slugs
        else ""
    )
    gate_c1_block = (
        f"\n### HARD VALIDATION GATES — CALL 1 (AUTO-REJECTED IF ANY RULE FAILS):\n"
        f"1. **Minimum Count:** Return at least **{target_news_cnt}** ranked items in `top_5_stories`.\n"
        + (
            "2. **Pink Bulletin Theme Filter:** Every item's `category_slug` and `flashpoint_summary` MUST pass the Pink theme filter — "
            "ZERO male-protagonist rescue/help/win/build stories (`man/guy/boy/father/dad/husband rescues/saves/adopts/helps/wins/builds`), "
            "ZERO stray-animal/pet-rescue stories (`dog/puppy/cat/kitten/animal rescue`), and ZERO hard-news/court/corporate M&A stories "
            "(`High Court`, `Supreme Court`, `divorce decree`, `acquisition deal`, crime, politics, men's sports).\n"
            if show_mode == "PINK_F2F"
            else (
                "2. **Anti-Repeat & Major-Break Gate:** Any story overlapping `RECENTLY_AIRED_DO_NOT_REPEAT` "
                "(>=2 slug words with an aired headline, >=3 story words with an aired headline, >=2 specific slug words with an aired record, "
                ">=4 specific story words with an aired record, or >=45% headline similarity) is AUTO-REJECTED unless ALL 6 conditions hold:\n"
                "   - Max **1** major follow-up allowed across the entire slate.\n"
                "   - `is_major_update_to_aired` is `true`.\n"
                "   - `major_update_delta` is **>=18 characters** long.\n"
                "   - `major_update_delta` contains **>=2 brand-new words** absent from the already-aired record.\n"
                "   - `major_update_delta` names a true standalone break (new disaster/blast/explosion/collapse/crash/quake, encounter/police firing/shot dead/gunned down/weapon snatch, "
                "revenge/lynch/ransack/torched/arson/mob attack/stormed site, jail/custody escape, war declared, assassination, 100% tariff/tariff war, "
                "extortion threat, ex-PM return/extradition, CM/PM/Minister/CEO resignation, death penalty, or life sentence).\n"
                "   - NOT a weak/routine follow-up (death toll updates, bodies/additional bodies recovered, probe/high-level/inquiry panel, committee formed, "
                "search/rescue continues/ends/called off, fan/exhaust fan/ventilation failure, borehole/lowering a camera/drilling/pumping water/rescue plan-tactic-method, "
                "routine arrests, remand, custody, bail, chargesheet, hearing, adjourned, notice, show-cause, suspended, ex-gratia, compensation, troops deployed, or ongoing tension).\n"
                if show_mode == "NEWS"
                else ""
            )
        )
    )
    attempt_prompt = (
        call1_prompt
        + gate_c1_block
        + ban_clause
        + f"\nRECENTLY_AIRED_DO_NOT_REPEAT:\n{json.dumps(recently_aired_history, ensure_ascii=False)}\n"
        + f"\nCANDIDATE STORIES:\n{json.dumps(active_feed, ensure_ascii=False)}\n"
    )
    def _val_call1_count(d: dict) -> AuditReport:
      rep_c1 = AuditReport()
      got_n = len(d.get("top_5_stories") or [])
      if got_n < target_news_cnt:
        rep_c1.add_defect(
            gate="STORY_COUNT",
            exact_path="top_5_stories",
            offending_value=f"{got_n}/{target_news_cnt} stories",
            why_it_failed=f"Returned only {got_n} stories in `top_5_stories`; need EXACTLY {target_news_cnt}.",
            how_to_fix=f"Keep your existing ranked stories and add {target_news_cnt - got_n} more distinct candidates from `CANDIDATE STORIES` so `top_5_stories` has {target_news_cnt} items.",
            severity=30,
            category="STRUCTURAL",
        )
      return rep_c1

    cand_slate = call_gemini_structured(
        keys=keys,
        prompt=attempt_prompt,
        schema_cls=PrioritizedSlate,
        validator_fn=_val_call1_count,
        stage_label=f"Gemini Call 1 - Prioritization (Attempt #{call1_attempt})",
        temperature=0.35,
    )
    ok_c1, rej_ids, rej_slugs = _inspect_call1_slate(cand_slate)
    if ok_c1:
      slate_data = cand_slate
      break

    for sl in rej_slugs:
      if sl and sl not in hard_banned_slugs:
        hard_banned_slugs.append(sl)
    rej_tok_sets = [normalize_tokens(sl) - _generic_match_toks for sl in rej_slugs if sl]
    pruned_feed = []
    for c_it in active_feed:
      if c_it["article_id"] in rej_ids:
        continue
      c_blob = f"{c_it.get('canonical_en', '')} {c_it.get('event_fingerprint', '')} {c_it.get('title', '')}"
      c_spec = normalize_tokens(c_blob) - _generic_match_toks
      if any(len(r_t) >= 2 and len(c_spec & r_t) >= 2 for r_t in rej_tok_sets):
        continue
      pruned_feed.append(c_it)
    if len(pruned_feed) >= target_news_cnt:
      removed_cnt = len(active_feed) - len(pruned_feed)
      active_feed = pruned_feed
    else:
      removed_cnt = 0
    print(
        f"[Step 2 | Anti-Repeat Reject #{call1_attempt}] Rejected {rej_slugs}; "
        f"removed {removed_cnt} matching candidate(s) ({len(active_feed)} fresh left); retrying indefinitely...",
        flush=True,
    )
    keys = keys[1:] + keys[:1]
  # Deterministically enforce KOLKATA (+45) > WEST_BENGAL (+35) > INDIA (+25) > WORLD (+10/+5) & recompute exact TRP
  _kol_city_re = re.compile(
      r"\b(kolkata|calcutta|howrah|salt\s+lake|new\s+town|behala|dum\s+dum|alipore|strand\s+road|park\s+street|"
      r"dakshineswar|sealdah|esplanade|tollygunge|jadavpur|gariahat|ballygunge|cesc|kmc|kolkata\s+metro|"
      r"kolkata\s+police|mohun\s+bagan|east\s+bengal|eden\s+gardens)\b",
      re.I,
  )
  _wb_dist_re = re.compile(
      r"\b(west\s+bengal|bengal|asansol|chinakuri|durgapur|siliguri|darjeeling|malda|purulia|kulti|"
      r"bardhaman|nadia|hooghly|midnapore|murshidabad|mamata|suvendu|abhishek\s+banerjee|wbsedcl)\b",
      re.I,
  )
  _in_strict_re = re.compile(
      r"\b(india|indian|modi|murmu|delhi|mumbai|chennai|bengaluru|hyderabad|lucknow|punjab|amritsar|sambhal|varanasi|ayodhya|"
      r"noida|gurugram|pune|ahmedabad|jaipur|uttar\s+pradesh|tamil\s+nadu|kerala|maharashtra|gujarat|bihar|karnataka|odisha|"
      r"kashmir|jammu|srinagar|vande\s+bharat|indian\s+railways|rbi|sebi|isro|pmla|cbi|dgca|aai|nse|bse|nifty|sensex|centre|"
      r"adani|ambani|tata|reliance|indigo|air\s+india|gangwal|choksi|pnb|oyo|zomato|swiggy|paytm|infosys|wipro|hdfc|icici|sbi|"
      r"gst|bjp|tmc|dmk|aap|allahabad\s+high\s+court|lok\s+sabha|rajya\s+sabha|rupees?|crore|lakh)\b|"
      r"(?<!us\s)(?<!u\.s\.\s)(?<!american\s)\bcongress\b",
      re.I,
  )
  _world_only_re = re.compile(
      r"\b(white\s+house|pentagon|u\.?s\.?\s+(?:senate|congress|commerce|president|federal|arms|weapons|troops)|arms\s+sale|manhattan|new\s+york|unitedhealthcare|"
      r"mangione|california|texas|trump|biden|britain|british|uk\s+parliament|downing\s+street|buckingham\s+palace|king\s+charles|"
      r"andy\s+burnham|house\s+of\s+lords|starmer|russia|putin|ukraine|zelensky|kerch|china|beijing|xi\s+jinping|israel|tel\s+aviv|netanyahu|eisenkot|"
      r"bangladesh|dhaka|chattogram|hasina|yunus|awami\s+league|bnp|pakistan|islamabad|lahore|karachi|myanmar|nepal|kathmandu|sri\s+lanka|colombo|afghanistan|kabul|"
      r"iran|gaza|lebanon|syria|hormuz|japan|tokyo|europe|eu\s+fines|nato|venezuela|icc\s+seeks|serbia|australia|france|french|chile|congo)\b",
      re.I,
  )
  front_page_ids = {
      c["article_id"]
      for c in candidates
      if "Anandabazar Front Page" in (c.get("all_sources") or [c.get("source", "")])
  }
  for brief in slate_data["top_5_stories"]:
    fatigue_pen = 0
    if show_mode == "NEWS":
      b_blob = " ".join([
          str(brief.get("category_slug") or ""),
          str(brief.get("flashpoint_summary") or ""),
          " ".join(brief.get("key_metrics_or_facts") or []),
      ])
      orig_reg = str(brief.get("region") or "INDIA").upper()
      if _kol_city_re.search(b_blob):
        brief["region"] = "WEST_BENGAL"
        brief["region_weight"] = 22
      elif _wb_dist_re.search(b_blob):
        brief["region"] = "WEST_BENGAL"
        brief["region_weight"] = 18
      elif _world_only_re.search(b_blob) and not _in_strict_re.search(b_blob):
        brief["region"] = "WORLD"
        brief["region_weight"] = 8 if int(brief.get("region_weight", 8)) >= 6 else 3
      elif _in_strict_re.search(b_blob) or orig_reg == "INDIA":
        brief["region"] = "INDIA"
        brief["region_weight"] = 12
      else:
        brief["region"] = "WORLD"
        brief["region_weight"] = 8 if int(brief.get("region_weight", 8)) >= 6 else 3

      # Boost genuine Bengal front-page shocks (encounters, Hasina/border, 100% tariffs, extortion) & active holiday stories
      src_aid_b = str(brief.get("source_article_id") or "").strip()
      if src_aid_b in front_page_ids or "Anandabazar Front Page" in str(brief.get("source_name") or ""):
        brief["region_weight"] += 6
      if active_fest_key and matches_active_festival(b_blob, active_fest_key):
        brief["base_virality_score"] = min(60, int(brief.get("base_virality_score", 42)) + 14)
      if re.search(r"\b(encounter|police\s+firing|shot\s+dead|100%\s+tariff|extortion|sheikh\s+hasina)\b", b_blob, re.I):
        brief["base_virality_score"] = min(60, int(brief.get("base_virality_score", 45)) + 6)

      # Penalize dull cabinet PR, zero-damage minor quakes, diplomatic praise & dry B2B IPO filings
      _boring_pr_re = re.compile(
          r"\b(cabinet\s+approv|foundation\s+stone|patta|mou\s+signed|no\s+major\s+damage|no\s+casualties|"
          r"magnitude\s+[234]\.\d|personally\s+thank|shout[\s-]?out|files?\s+(?:drhp|ipo\s+papers))\b",
          re.I,
      )
      if _boring_pr_re.search(b_blob):
        fatigue_pen += 24

      # Deterministic multi-day fatigue penalty (additive so it never wipes out boring-PR penalty)
      b_slug_t = normalize_tokens(str(brief.get("category_slug") or ""))
      b_all_t = normalize_tokens(b_blob)
      prior_eds = {
          str(rec.get("edition_id") or "")
          for rec, a_hl, a_ht, _ in aired_news_index
          if len(b_slug_t & a_ht) >= 2 or _fast_headlines_match(b_blob.lower(), b_all_t, a_hl, a_ht, threshold=0.45)
      }
      if len(prior_eds) >= 2:
        fatigue_pen += 32
        brief["is_major_update_to_aired"] = True
      elif len(prior_eds) == 1 or brief.get("is_major_update_to_aired"):
        fatigue_pen += 18
        brief["is_major_update_to_aired"] = True
    brief["trp_score"] = max(
        10,
        int(brief.get("base_virality_score", 0))
        + int(brief.get("region_weight", 0))
        + int(brief.get("archetype_weight", 0))
        + int(brief.get("buzz_weight", 0))
        - fatigue_pen,
    )
  if edition_slot not in ("PINK_BULLETIN", "OWLS_BOX"):
    slate_data["top_5_stories"].sort(key=lambda s: s["trp_score"], reverse=True)
  else:
    slate_data["top_5_stories"].sort(key=lambda s: int(s.get("rank", 999)))
  # Guarantee Rank #1 is ALWAYS a genuinely fresh story (never a multi-day ongoing update)
  if show_mode == "NEWS" and len(slate_data["top_5_stories"]) >= 2 and slate_data["top_5_stories"][0].get("is_major_update_to_aired"):
    fresh_idx = next((i for i, s in enumerate(slate_data["top_5_stories"]) if not s.get("is_major_update_to_aired")), -1)
    if fresh_idx > 0:
      fresh_lead = slate_data["top_5_stories"].pop(fresh_idx)
      slate_data["top_5_stories"].insert(0, fresh_lead)
      print(f"[Step 2 | Fresh Lead Guard] Promoted fresh breaking story '{fresh_lead.get('category_slug')}' to Rank #1.", flush=True)
  reserve_bench_briefs = list(slate_data["top_5_stories"][target_news_cnt: target_news_cnt + 2])
  slate_data["top_5_stories"] = slate_data["top_5_stories"][:target_news_cnt]
  # Push carryover/older sports items to the final hard-news slot so fresh shocks own Slots #1-#2
  if show_mode == "NEWS" and len(slate_data["top_5_stories"]) >= 3:
    non_carry_sports = []
    carry_sports = []
    for st_s in slate_data["top_5_stories"]:
      is_sp = str(st_s.get("category") or "").upper() == "SPORTS"
      is_older = bool(st_s.get("is_major_update_to_aired")) or bool(re.search(r"\byesterday\b", str(st_s.get("flashpoint_summary") or ""), re.I))
      if is_sp and is_older:
        carry_sports.append(st_s)
      else:
        non_carry_sports.append(st_s)
    if carry_sports:
      slate_data["top_5_stories"] = non_carry_sports + carry_sports
  winner_primary_ids = {str(b.get("source_article_id") or "").strip() for b in slate_data["top_5_stories"]}
  if len(reserve_bench_briefs) < 2:
    used_r_ids = set(winner_primary_ids) | {str(b.get("source_article_id") or "") for b in reserve_bench_briefs}
    _casual_crime_re = re.compile(r"\b(rape|gang-raped|murder|arrested|police|fir|court|covid|vaishnaw|parliament)\b", re.I)
    for cand_r in candidates:
      if len(reserve_bench_briefs) >= 2:
        break
      if cand_r["article_id"] in used_r_ids:
        continue
      if show_mode == "NEWS" and int(cand_r.get("buzz_count", 1)) < 2:
        continue
      if show_mode != "NEWS" and (
          str(cand_r.get("bucket") or "NEWS") == "NEWS"
          or _casual_crime_re.search(str(cand_r.get("title") or ""))
      ):
        continue
      reserve_bench_briefs.append({
          "source_article_id": cand_r["article_id"],
          "source_name": ", ".join((cand_r.get("all_sources") or [cand_r.get("source", "")])[:3]),
          "region": cand_r.get("region", "INDIA"),
          "buzz_count": cand_r.get("buzz_count", 1),
          "title": cand_r.get("title", ""),
          "summary": (cand_r.get("summary") or "")[:360],
          "full_context": (cand_r.get("full_context") or "")[:480],
      })
      used_r_ids.add(cand_r["article_id"])
  claimed_rel_ids: set[str] = set()
  for r_idx, brief in enumerate(slate_data["top_5_stories"], start=1):
    brief["rank"] = r_idx
    own_id = str(brief.get("source_article_id") or "").strip()
    clean_rels: List[dict] = []
    seen_rel_hls: set[str] = set()
    rel_ids = list(brief.get("related_article_ids") or [])
    main_core_toks = normalize_tokens(f"{brief.get('category_slug', '')} {brief.get('flashpoint_summary', '')}")
    for rel in (brief.get("related_news_items") or [])[:3]:
      if not isinstance(rel, dict):
        continue
      r_hl = str(rel.get("headline") or "").strip()
      r_aid = str(rel.get("article_id") or "").strip()
      if not r_hl or r_hl.lower() in seen_rel_hls:
        continue
      if r_aid and (r_aid == own_id or r_aid in winner_primary_ids or r_aid in claimed_rel_ids):
        continue
      # Block random unrelated story mashups (e.g. Quest Global IPO + Bangladesh Chinese jets!)
      if main_core_toks and len(main_core_toks & normalize_tokens(r_hl)) < 1:
        continue
      seen_rel_hls.add(r_hl.lower())
      clean_rels.append(rel)
      if r_aid:
        claimed_rel_ids.add(r_aid)
        if r_aid not in rel_ids:
          rel_ids.append(r_aid)
    brief["related_news_items"] = clean_rels
    brief["related_article_ids"] = list(dict.fromkeys(rel_ids))
    if clean_rels and not brief.get("bundled_sub_angles"):
      brief["bundled_sub_angles"] = [r["headline"] for r in clean_rels]

  # Fetch 100% UNSHORTENED full article text for winning briefs + every related news item before Call 2!
  enrich_winners_with_full_articles(slate_data["top_5_stories"], edition_slot=edition_slot)
  if show_mode == "NEWS":
    macro_metrics = attach_official_metrics_to_stories(slate_data["top_5_stories"])
    if macro_metrics:
      live_grounding_data["official_gov_and_central_bank_metrics"] = macro_metrics

  plan_master_show_pacing(
      keys=keys,
      edition_id=edition_id,
      edition_slot=edition_slot,
      show_name=show_name,
      show_mode=show_mode,
      briefs=slate_data["top_5_stories"],
      live_grounding_data=live_grounding_data,
      expected_segments=expected_segments,
  )
  # Read saved build/master_show_plan.json from disk as the single source of truth for all downstream prompts & gates
  show_plan = load_master_show_plan(expected_edition_id=edition_id)
  plan_meta = show_plan.get("meta") or {}
  master_plan = {int(k): v for k, v in (show_plan.get("segments") or {}).items()}
  intro_plan = show_plan["intro"]
  outro_plan = show_plan["outro"]
  util_plan = show_plan.get("utilities")
  batches_plan = show_plan.get("batches")
  special_instructions = inject_plan_vars_into_instructions(special_instructions, show_plan)
  interrogation_by_rank = interrogate_segments_with_gemini(
      keys=keys,
      edition_id=edition_id,
      edition_slot=edition_slot,
      show_name=show_name,
      show_mode=show_mode,
      briefs=slate_data["top_5_stories"],
      live_grounding_data=live_grounding_data,
  )

  deep_research_dossier: dict[str, Any] = {
      "edition_id": edition_id,
      "master_show_plan": show_plan,
      "stories": {},
      "grounding_snapshot": live_grounding_data,
      "reserve_bench": reserve_bench_briefs,
  }

  if show_mode == "NEWS":
    day_ctx = live_grounding_data.get("day_and_holiday_context") or get_day_and_holiday_context(now_ist, edition_slot)
    next_promo = (
        "Catch Pink Bulletin this afternoon at 2 PM for beauty, fashion and selfie tips, Quick Evening Bites at 7 PM, and Owl's Box tonight on The AI Newsroom."
        if edition_slot == "MORNING"
        else "Catch Owl's Box tonight for OTT ratings, travel and remedies, Morning Riser tomorrow at 8 AM, and Pink Bulletin at 2 PM on The AI Newsroom."
    )

    # --- STAGE 2A: PER-STORY DEEP-DIVE STUDIED ARTICULATION (1 FOCUSED CALL PER WINNING STORY) ---
    deep_news_list: List[dict] = []
    used_episode_pivots: set[str] = set()
    episode_cliche_uses = {"wait": 0, "hold_on": 0}
    has_wb_in_slate = any(str(b.get("region", "")).upper() == "WEST_BENGAL" for b in slate_data["top_5_stories"])
    for s_idx, brief in enumerate(slate_data["top_5_stories"], start=1):
      story_pivots = pick_randomized_pivots(f"{edition_id}:st{s_idx}", count=3, exclude=used_episode_pivots)
      used_episode_pivots.update(story_pivots)
      rk = int(brief.get("rank", s_idx))
      slug_lbl = brief.get("category_slug") or f"STORY_{rk}"
      seg_plan = master_plan.get(rk) or {
          "story_rank": rk, "planned_slides": 2, "target_words": 165, "min_words": 119, "max_words": 191,
          "transition_style": "BATON_CUT", "editorial_rationale": "", "slide_budgets": [],
      }
      planned_slides = max(1, min(5, int(seg_plan["planned_slides"])))
      target_words = int(seg_plan["target_words"])
      story_min_w = int(seg_plan.get("min_words") or max(70, int(round(target_words * 0.72))))
      story_max_w = int(seg_plan.get("max_words") or int(round(target_words * 1.16)))
      slide_budgets = seg_plan.get("slide_budgets") or []
      slide_budget_lines = " | ".join(
          f"Slide {sb['slide']} ({sb['card_style']}): target {sb['target_words']}w ({sb['min_words']}–{sb['max_words']}w, {sb['turns']} turns @ {sb['words_per_turn']}w/turn)"
          for sb in slide_budgets
      )
      trans_style = str(seg_plan["transition_style"]).upper()
      nxt_slug_only = ""
      if s_idx < len(slate_data["top_5_stories"]):
        nxt_st = slate_data["top_5_stories"][s_idx]
        nxt_slug_only = str(nxt_st.get("category_slug") or "").strip()
        next_story_topic = (
            f"Smooth 6–10 word #8 curiosity bridge into the next mini-reel ({nxt_slug_only}) — "
            f"keep the handoff sharp and natural (NEVER invent fake causality, NEVER use upbeat phrasing before a death, NEVER say 'major twist' or 'Speaking of...')."
        )
      else:
        next_story_topic = (
            "Smooth 6–10 word #8 bridge into today's expanded 12-Rashi, Kolkata weather, gold & Dalal Street mini-reels."
            if edition_slot == "MORNING"
            else "Smooth 6–10 word #8 bridge into Dalal Street, Kolkata wedding gold, tonight's chill & dinner mini-reels."
        )
      end_payoff_reminder = "NEVER pad the final slide with generic wrap-ups ('We'll keep watching closely', 'For families, stakes are high') — land the sharpest concrete fact or takeaway and stop cleanly!"
      major_update_rule = (
          f"- **MAJOR BREAK FRAMING (TREAT AS FRESH BREAKING NEWS):** This is a standalone major break tied to an earlier event: "
          f"\"{brief.get('major_update_delta', '')}\". Lead Slide 1 immediately with THIS new break "
          f"(do NOT re-open with old background—keep earlier context to 1 quick clause!)."
          if brief.get("is_major_update_to_aired") and brief.get("major_update_delta")
          else ""
      )
      save_after_story1_rule = (
          f'- **END-OF-STORY-1 FOLLOW CTA (MANDATORY ON STORY #1\'S FINAL SLIDE — SLIDE {planned_slides}):** '
          'Give verbatim `"Follow The AI Newsroom, we have more."` its OWN clean standalone final turn on the last slide '
          '(strictly standalone — NEVER jam it into Story #2, and NEVER put it on Story #2\'s screen!).'
          if rk == 1
          else "- Do NOT include any 'Follow The AI Newsroom' or 'Save this reel' line on this story."
      )
      news_ex_block = format_news_examples(
          brief,
          seed=f"{edition_id}:story{rk}",
          state=ex_state,
      )
      _kol_alipore_live = (live_grounding_data.get("kolkata_and_regional_weather") or {}).get("Kolkata - Alipore") or {}
      _kol_temp_guard = (
          f"- **LIVE KOLKATA WEATHER CROSS-CHECK:** Today's live Alipore Open-Meteo reading is "
          f"`min {_kol_alipore_live.get('last_night_or_tonight_chill_min_c')}°C / max {_kol_alipore_live.get('today_afternoon_warm_max_c')}°C`. "
          f"If this story mentions a colder/warmer temperature (e.g. a seasonal/district low), label it explicitly as a seasonal or district reading so it NEVER contradicts today's Weather segment!\n"
          if _kol_alipore_live.get("last_night_or_tonight_chill_min_c") is not None
          else ""
      )
      _story_iq_txt = _format_interrogation_qa_for_prompt(interrogation_by_rank.get(rk))
      _story_iq_block = (
          f"\n### INTERROGATION DESK — FULL Q&A FACT SHEET FOR STORY #{rk} (MINE THESE ANSWERS & BLIND SPOTS FOR SHARP DEPTH, CONTRADICTIONS & NUMBERS):\n"
          f"{_story_iq_txt}\n"
          if _story_iq_txt
          else ""
      )
      per_story_prompt = f"""
You are the Senior Investigative Producer & Local Scriptwriter for **{show_name}** (`{edition_slot}` | {edition_date_display}).
Deep-dive into **Story #{rk} of {target_news_cnt} ONLY** (`{slug_lbl}`) using ALL {len(brief.get('full_articles_dossier') or [])} unshortened multi-source reports below.

### STEP 1 — FILL `studied_research_brief` FIRST (COMPLETE 360-DEGREE MULTI-PERSPECTIVE & HISTORICAL ANALYSIS):
Read EVERY paragraph across EVERY source (Main + Related News) in `full_articles_dossier` plus `untold_backstory_and_debate` and extract the **COMPLETE NEWS** before writing dialogue:
1. **Exact Geography, Time & Scale** (exact town/locality, hour, radius, verified figures reconciled across outlets).
2. **Micro-Timeline & Root Trigger** (what triggered it first -> what unfolded -> official/court/market reaction).
3. **Side A — Official / Proponent Perspective (`side_a_official_or_proponent_view`)**: The strongest case, promise, or data put forward by the government, company, prosecution, or supporters.
4. **Side B — Critic / Counter-Perspective (`side_b_critic_or_counter_view`)**: What critics, opposition, defense, independent experts, or affected locals push back with—the hidden cost, risk, loophole, or contradiction! NEVER produce a one-sided press release!
5. **History & Track Record (`historical_precedent_and_pattern`)**: Dig into real past history! What happened the last time this promise was made, this rival clashed, this alliance shifted, or this safety lapse occurred? (Use verified history from the dossier/established record—NEVER invent fake dates or stats!)
6. **Hidden Friction & Unspoken Catch (`hidden_friction_and_backstory`)**: The exact money trail, legal loophole, or contradiction behind the headline.
7. **Exact Citizen Mechanism (`ground_human_impact`)**: Concrete cause-and-effect on an ordinary household's monthly bill, commute, job, safety, or rights.
8. **Data & Metrics + Cross-Field Ripple Analysis (`data_and_metrics_analysis`, `situation_and_related_news_synthesis`, `cross_field_ripple_analysis`):** Reconcile all numbers/deltas, synthesize main + ALL related news, and trace how this event ripples across economy/wallet, law/policy, weather/infra, health/safety, tech/privacy, or border/diaspora!
9. **Official Status, Verified Numbers & Visual Facts** (every card number MUST appear in `verified_key_numbers`!).
10. **Lock ±25% Articulation Stance (`editorial_lean`, `lean_target`, `closing_frame`):** Explicitly decide `SUPPORT_PLUS_25`, `SKEPTICAL_MINUS_25`, or `NEUTRAL` per `EDITORIAL_CALIBRATION_RULE`, name the exact `lean_target`, and write the exact 1-sentence `closing_frame` that MUST own the final slide's takeaway!

### STEP 2 — WRITE `story_package` (EXPERT DATA-ANALYST DEDUCTION + CLEAR ADULT SPEECH + EVERY-3-SECONDS HOOKS, `ANANYA` + `MEERA`):
- **TWO PROFESSIONAL, HIGHLY EXPERT DATA ANALYSTS (`ANANYA` + `MEERA`, `voice_accent: "INDIA"` ONLY):**
  - Both hosts are **razor-sharp, professional senior data analysts**—NOT passive newsreaders! They **inspect every story through three converging lenses**: **(1) Hard Metrics & Numbers** (ratios, deltas, budgets, frequency, scale), **(2) Past Happenings & Historical Pattern** (what happened the last time this policy, leader, market, or lapse played out), and **(3) Current On-Ground Situation** (what the numbers actually prove right now)—**deducing the real truth and next likely outcome** cleanly in plain, sharp adult Kolkata Indian English!
  - Put an authentic grounded **Kolkata/Bengal analytical lens** into how they translate macro metrics into household reality, while sounding unmistakably composed, forensic, and deeply informed.
{EXPRESSIVE_PUNCTUATION_RULE}
- **UNHURRIED, INFORMATIVE ADULT JOURNALISM (EXPLAIN THE 'HOW' & 'WHY', NEVER KIDS' NEWS!):**
  - Do NOT rush through bare headlines—take the time across all **{planned_slides} planned slide(s)** to explain **what happened, how it unfolded, the cross-field ripple effects, why it affects everyday Kolkata & Indian households, and what happens next** in clear, plain everyday Indian English while keeping **100% of the serious adult facts, context, numbers, and nuances**!
  - Cover **EVERY serious adult angle in full detail**—politics, crime, courts, money, official vs. independent claims, geopolitics, exact quotes, and real human stakes. Unpack complex legal, financial, or policy moves naturally in conversation without watering down facts, talking down to viewers, or using a childish or teacher-like tone!
  - Use **plain, clean everyday Indian English** whose *words* are simple enough for a Class 6 student to follow effortlessly, delivered with **sharp, credible, prime-time adult authority**.
  - Swap stiff jargon for direct plain words (`allegations` -> `claims`, `detonations` -> `loud blasts`, `evacuated` -> `moved to safety`, `bilateral` -> `two-country`, `escalation` -> `rising tension`, `retaliation` -> `hitting back`, `infrastructure` -> `roads and buildings`, `accountability` -> `responsibility`). Keep real names, sections, and global terms intact, clarifying any technical word inline in 4–6 plain words.
- **THE TOTAL NEWS (MAIN NEWS + DEEP-DIVED RELATED NEWS — YOU PICK THE BEST OPENER & INFORMATION!):**
  - `full_articles_dossier` below contains full deep-dived reports labeled by `angle`: **`MAIN_NEWS`** plus every **`RELATED_NEWS_*`** item found for this story (summarized in `total_news_map`).
  - Read the **ENTIRE** combined dossier first, extract key facts from BOTH the main news and all related news into `studied_research_brief`, and then **decide on your own** which single sharpest angle/hook makes the strongest Slide 1 opener and which concrete details from the main + related news (e.g., both US & UK deals plus exact farmer gains, or both Mohun Bagan & East Bengal match results and standings) belong across your 3 slides!
  - Fit the full story cleanly inside the exact Master-Planned budget (**{planned_slides} slide(s), ~{target_words} words total**) — weave the main news, related news, Side A, Side B, and real citizen impact without padding thin items or starving heavy stories!
- **REAL TWO-ANCHOR CONVERSATION RULE (SLIDE 1 CO-PRESENTED TOGETHER -> ANALYTICAL BACK-AND-FORTH ON SLIDES 2+):**
  - **TRUE TEAM FLOW & LISTENING:** On Slide 1, Ananya and Meera co-present the breaking hook smoothly **together as one aligned anchor team** (complementary handoff — NOT solo monologue and NOT adversarial ping-pong pushback). Starting on Slide 2+, Meera and Ananya react, push back, and deduce directly off what the other *just said*—NEVER read disconnected bullet points one after another!
  - **SPARING, OPTIONAL PIVOTS (MAX 1 PER STORY — ZERO STAMPING!):** You may use **at most 1** of `{json.dumps(story_pivots, ensure_ascii=False)}` ONLY if it fits the sentence seamlessly; start all other turns cleanly with direct conversational speech. NEVER start turns with `"Wait..."` or `"Hold on..."`!
  - **TRANSITION DISCIPLINE (`{trans_style}`):** Obey `{next_story_topic}` strictly on the final slide (NEVER invent false links, NEVER end mid-sentence, and NEVER say `"tomorrow's"` when referring to today's morning rates!).
{SCROLL_STOP_TITLE_RULE}
{RAW_PSYCHOLOGICAL_DESIRE_ENGINE}
{EDITORIAL_CALIBRATION_RULE}
{METRIC_DELTA_AND_DUAL_LENS_RULE}
{DEEP_ANALYSIS_AND_ZERO_TRUNCATION_RULE}
{get_rehook_20_prompt_block(edition_slot, seed_key=edition_id, story_rank=rk)}
- **OFFICIAL VS. INDEPENDENT DUAL-ATTRIBUTION RULE (AUTHENTICITY + EXCITEMENT):**
  - Check `official_metrics_reference` (official PIB/RBI/SEBI/MoSPI/UN/IMF/Fed/Eurostat data) AND official figures in `full_articles_dossier`.
  - Whenever official numbers differ from ground reports, independent estimates, or analyst projections, present BOTH crisply for maximum credibility and drama: e.g., *"Official [PIB/RBI/ministry] numbers put it at [X], though ground reports / independent analysts warn it could climb/drop to [Y]."*
  - NEVER invent a second figure if none exists in the provided sources, and NEVER pass off unverified claims as official data!
- **ZERO HALLUCINATED NUMBERS OR TITLES:** Every figure in `hero_stat`, `screen_bullets`, or `card_takeaways` MUST match the verified numbers in `full_articles_dossier` / `official_metrics_reference` AND be spoken aloud in `dialogue_turns`! Copy exact political offices/titles strictly verbatim from `full_articles_dossier`—NEVER guess or swap offices!
- **FULL WEIGHTY INSTITUTION NAMES ON SCREEN (NO CRYPTIC ABBREVIATIONS):** Always write **`HIGH COURT`** (NEVER `HC`), **`SUPREME COURT`** (NEVER `SC`), **`ELECTION COMMISSION`** (NEVER `EC`), and **`BENGAL`** (NEVER `WB`) in `screen_headline`, `hero_stat`, and `screen_bullets` so headlines carry real broadcast weight!
- **STRICT ZERO-TYPO SPELLING AUDIT (MANDATORY BEFORE OUTPUT):** Proofread EVERY single word in `screen_headline`, `screen_bullets`, `card_takeaways`, `hero_stat`, `visual_stats`, and `dialogue_turns` letter-by-letter! ZERO typos, ZERO stray letters (e.g. never `SFAVOURITE`, never `KALIACHAH`), ZERO misspelled Indian/world names, towns, or scientific terms (copy exact spellings verbatim from `full_articles_dossier`), and ZERO missing spaces or doubled words!
- **ANCHOR DEEP-ANALYSIS & ANGLE-UNCOVERING RULE (MAKE THE DIALOGUE DELIVER EVERYTHING THE TITLE PROMISES!):**
  - Your anchors (`ANANYA` & `MEERA`) are **investigative analysts, NOT polite wire readers**. Every sharp angle baked into your `screen_headline`—the doubt, the irony, the hidden catch, the competing motives, and the real history—MUST be uncovered aloud in conversation!
  - **HOW COMPLETE NEWS SOUNDS ACROSS 3 SLIDES (STUDY THESE PATTERNS):**
    - *Power/Economy Deal (`WILL POWER BILLS DROP?`):* Slide 1 lays out the exact pact + scale; Slide 2 clashes **Side A** (official lower-tariff promise) against **Side B + History** (*why past power deals still left fixed grid/fuel charges pushing bills up*); Slide 3 explains what actually decides a family's monthly bill + timeline.
    - *Crime/Court Verdict (`JUSTICE SERVED AT 35?`):* Slide 1 lands the verdict & exact sentence; Slide 2 uncovers **both sides + backstory** (prosecution vs. defense AND the years of wider public anger/history that turned one crime into a national flashpoint); Slide 3 explains the pending next trial & real accountability stakes.
    - *Politics / Geopolitics (`CONGRESS TO FALL DOWN NOW` / `WAR AGAIN?`):* Slide 1 hooks with the flashpoint + any bundled related news; Slide 2 pulls in **real history** (past splits, broken truces, or prior court/policy fights) + both rival claims; Slide 3 pins down what shifts for ordinary voters, fuel, or travel right now.
  - **SHOW, NEVER ANNOUNCE THE IRONY (ZERO META-COMMENTARY!):** Let the sharp contrast between Side A, Side B, and past history speak for itself—viewers are smart and catch the wink immediately! **STRICTLY BANNED in spoken lines:** NEVER say `"Wait, really?"`, `"Isn't that ironic?"`, `"Isn't this sarcastic?"`, `"How ironic"`, `"Talk about irony"`, `"Quite sarcastic"`, or `"The irony is..."`. Deliver the contradiction straight and crisp!
  - **FACTUAL HONESTY LOCK:** Only cite real, verified history from `full_articles_dossier`, `untold_backstory_and_debate`, or established public record—NEVER invent fake past years, fake quotes, or unverified numbers!
- **ELASTIC MASTER-PLANNED ARCHITECTURE — STORY #{rk} | EXACTLY {planned_slides} SLIDE(S) | TARGET {target_words}w (HARD FLOOR {story_min_w}w | SOFT CEILING {story_max_w}w | `{seg_plan.get('editorial_rationale', '')}`):**
  - **BINDING MASTER_SHOW_PLAN JSON FOR STORY #{rk}:** `{json.dumps(seg_plan, ensure_ascii=False)}`
  - **SENIOR PLANNER DIRECTION:** Tier `{seg_plan.get('importance_tier', 'STANDARD')}` | Format `{seg_plan.get('purpose_and_format', '')}` | Depth `{seg_plan.get('complexity_depth', 'BALANCED')}` | Visual Density `{seg_plan.get('visual_density', 'MODERATE_CARDS')}` | Interactivity `{seg_plan.get('interactivity_cue', '')}` | Pacing `{seg_plan.get('planned_wpm', '?')} WPM — {seg_plan.get('delivery_pacing_note', '')}`
  - **PRE-CALCULATED PER-SLIDE BUDGETS (OBEY DIRECTLY — NO MENTAL MATH):** {slide_budget_lines}
  {save_after_story1_rule}
  {major_update_rule}
  - **EARN EVERY SLIDE (ANTI-STRETCH & ANTI-STARVATION LAW):** Emit **{planned_slides} slide(s)** (adjust by ±1 ONLY if verified facts strictly demand it; hard bounds `1` to `5`). Every additional slide MUST introduce **at least 2 new verified facts, numbers, quotes, or bundled `RELATED_NEWS` angles**—ZERO empty commentary slides!
  - **SLIDE 1 TOGETHER -> SLIDES 2+ ANALYTICAL INTERPLAY (`ANANYA` + `MEERA`, following the exact per-slide turn & word budgets above to hit {target_words}w total, min {story_min_w}w / max {story_max_w}w):**
  - **Slide 1 (`HOOK_CARD` — CO-PRESENTED TOGETHER):** `ANANYA` and `MEERA` deliver the opening facts **together in unified anchor rhythm** (2–3 smooth complementary turns: `ANANYA` opens the lived human hook and breaking event, `MEERA` seamlessly completes the verified scale, location, or immediate stakes — zero solo monologue and zero adversarial pushback on Slide 1!).
    - **Middle Slides (`STAT_CALLOUT`, if 2+ slides) — OBEY `editorial_lean` 62/38 SPEAKING ORDER:** Switch into sharp analytical back-and-forth unpacking Side A, Side B, `historical_precedent_and_pattern`, and any bundled `RELATED_NEWS` **in the exact order required by your locked `editorial_lean`**: if `SUPPORT_PLUS_25`, air the hurdle/critique FIRST in 1 brief turn and let verified scale, progress, or resilience answer it strongly; if `SKEPTICAL_MINUS_25`, put the claim/spin FIRST and let `MEERA`'s sharpest dry Kolkata skepticism, track record, and hidden cost dismantle it! NEVER write 50/50 wire fence-sitting (*"Supporters point out... while critics argue..."* or *"That tension defines..."*).
    - **Final Slide (`IMPACT_CARD`):** Deliver your locked `closing_frame` + ONE concrete citizen/wallet/safety takeaway (plus real Indian helpline if relevant) so the intended ±25% lean clearly owns the final word! Transition mode (`{trans_style}`): **{next_story_topic}**. {end_payoff_reminder}
  - **BAN EMPTY AGREEMENT TURNS:** NEVER waste a turn just saying *"Exactly."*, *"True."*, or *"It really does."* Every turn must add a new fact, flip to Side B, or deliver practical impact.
  - **TONE & BGM LOCK ON DISASTERS/DEATHS:** If this story involves deaths, casualties, fires, blasts, or tragedies, NEVER set `emotion` to `PROUD_TRIUMPHANT` or `PLAYFUL_TEASING` and NEVER set `bgm_mood` to `TRIUMPH_SPORTS` — use `EMPATHETIC_SOFT` or `TENSE_URGENT` with `DARK_INVESTIGATIVE` or `BREAKING_TENSION`!
  - **MANDATORY `dialogue_turns` ON ALL SLIDES:** Populate `dialogue_turns` (2–4 crisp alternating turns) on EVERY slide. NEVER leave `dialogue_turns` empty!
  - **STRICT CARD & NUMBER ISOLATION (ZERO NEXT-STORY OR HALLUCINATED STATS!):** Keep the final slide's `screen_headline`, `hero_stat`, `screen_bullets`, `card_takeaways`, and `visual_stats` **100% about Story #{rk} ONLY** — NEVER add a `NEXT:` row in `visual_stats`, and NEVER put any number or fact in `hero_stat` or `visual_stats` unless that EXACT number appears in `verified_key_numbers` AND is spoken aloud in `dialogue_turns`!
  - **NEVER write speaker names (`Ananya`, `Meera`) inside `dialogue_turns[].line`!**
- **MATTRESS RULE + PING-PONG FRICTION + CHRONOLOGICAL CARD-SYNC:**
  - Start Slide 1 Turn 1 inside the **lived human moment or personal wallet/safety shock** (NEVER a dry institutional lead!).
  - On Slides 2 & 3, let `MEERA` push back with sharp Kolkata-style skepticism (using one of today's story pivots like `{story_pivots[0]}` or a direct question—never generic `"Wait..."` / `"Hold on..."`) so dialogue crackles with live friction every 3 seconds.
  - Order `card_takeaways` strictly in the **exact chronological order** those points are spoken in `dialogue_turns` (Step 4 reveals each bullet & Bento tile progressively as they speak!).
- **HARD CARD-VS-SPEECH SEPARATION (NEVER READ THE CARD ALOUD!):**
  - `card_takeaways` = **2 to 3 TELEGRAPHIC FORENSIC CHIPS (3–6 words ONLY — raw proof, culprits, contradictions, e.g. `₹92 Cr drained via fake sites`, `Pilot forced emergency U-turn`)**. NEVER write full corporate sentences on cards!
  - `dialogue_turns` = **SHARP KOLKATA NEWSROOM STORYTELLING**—two editors dissecting hypocrisy, anger, pride, or dark irony like an Anandabazar front-page debate. Anchors MUST NEVER parrot or read `card_takeaways` word-for-word!
  - **INSTANT-REJECT AI SLOP (BANNED IN BOTH CARDS & SPEECH):** `"official claim cites"`, `"standard safety protocol"`, `"mirrored.*standards"`, `"global attention shifts"`, `"lesson for all of us"`, `"raises serious questions"`, `"only time will tell"`, `"let's track how this unfolds"`.
- **CARDS, SPOKEN-EQUALS-PRINTED, ZERO SPOILERS & BENTO SYMMETRY:** Set `story_rank: {rk}`, `source_article_id: "{brief.get('source_article_id', '')}"`, `region: "{brief.get('region', 'INDIA')}"`; exact `highlight_words` (1–2 sharpest words or `:P`), `visual_stats` with **STRICTLY 0, 2, or 4** crisp `LABEL: VALUE` rows (NEVER 3 rows, ZERO dead filler like `STATUS: ONGOING` or `ACTION: Compare...`), and a bold literal `sfx_cue`. NEVER print any stat, age, count, or acronym (`MRO`) on `hero_stat`/`screen_bullets`/`visual_stats` unless it is explained and spoken aloud in THAT SAME slide (zero Slide-3 spoilers on Slide 1–2!).
{_kol_temp_guard}- **DAY & HOLIDAY CONTEXT:** {json.dumps(day_ctx, ensure_ascii=False)}
{global_ex_rules}
{news_ex_block}
{_story_iq_block}
STORY #{rk} BRIEF + COMPLETE MULTI-SOURCE UNSHORTENED ARTICLES:
{json.dumps(brief, ensure_ascii=False)}
"""
      print(f"[{edition_id}] GEMINI CALL 2A ({rk}/{target_news_cnt}): Deep-Dive Studied Articulation -> {slug_lbl}...", flush=True)
      _ph_re = re.compile(r"\[(?:Full Name|Exact |Use verified)[^\]]*\]|[\u0980-\u09FF]", re.I)
      _dangling_end_re = re.compile(r"(?:\b(?:of|the|a|an|to|in|for|with|and|or|but|by|on|at|from|as|that|which|who|into)|(?<!on\s)\btrack)\s*[.!?]?$", re.I)
      _dangling_hl_re = re.compile(r"\b(?:IN|OF|TO|FOR|WITH|ON|AT|BY|FROM|THE|A|AN|AND|OR|BUT)\s*$", re.I)
      _empty_agree_re = re.compile(r"^(?:(?:exactly|so\s+true|absolutely|indeed)(?:[,.\s!—-]+|$)|true[,!—-]+)", re.I)
      _markets_leak_re = re.compile(r"\b(?:when\s+markets\s+reopen|nifty\s+resting\s+at)\b", re.I)
      _dry_open_re = re.compile(r"^(?:in\s+a\s+major\s+diplomatic\s+move|parliament\s+opens\s+its\s+doors|a\s+massive\s+political\s+earthquake|death\s+toll\s+in\s+the)\b", re.I)
      _2a_retries = [0]

      min_story_w_2a = max(70, int(target_words * 0.72))
      _cliche_open_re = re.compile(r"^(?:wait|hold\s+on)\b", re.I)
      _meta_explain_re = re.compile(
          r"\b(?:wait,?\s*really|isn'?t\s+(?:that|this)\s+(?:ironic|sarcastic)|how\s+(?:ironic|sarcastic)|"
          r"talk\s+about\s+(?:irony|satire)|the\s+irony\s+is|quite\s+(?:ironic|sarcastic))\b",
          re.I,
      )

      def _validate_2a(d: dict) -> AuditReport:
        rep = AuditReport()
        pkg_2a = d.get("story_package") or {}
        bts_2a = pkg_2a.get("beats") or []
        srb_2a = d.get("studied_research_brief") or {}

        if not srb_2a:
          rep.add_defect(
              gate="DEEP_STUDY", exact_path="studied_research_brief", offending_value="missing",
              why_it_failed=f"Story #{rk} omitted `studied_research_brief`.",
              how_to_fix="Populate the complete `studied_research_brief` object grounded in Turn 1's source dossier.",
              severity=35, category="STRUCTURAL", story_rank=rk,
          )
        elif (
            len(str(srb_2a.get("cross_field_ripple_analysis") or "").strip()) < 25
            or len(str(srb_2a.get("data_and_metrics_analysis") or "").strip()) < 20
        ):
          rep.add_defect(
              gate="DEEP_STUDY", exact_path="studied_research_brief",
              offending_value=f"cross_field={len(str(srb_2a.get('cross_field_ripple_analysis') or '').strip())}c, data={len(str(srb_2a.get('data_and_metrics_analysis') or '').strip())}c",
              why_it_failed=f"Story #{rk} has thin `cross_field_ripple_analysis` (<25 chars) or `data_and_metrics_analysis` (<20 chars).",
              how_to_fix="Expand `cross_field_ripple_analysis` (>=25 chars) and `data_and_metrics_analysis` (>=20 chars) with verified facts from Turn 1.",
              severity=30, category="STRUCTURAL", story_rank=rk,
          )
        elif (
            str(srb_2a.get("editorial_lean") or "").strip().upper() not in ("SUPPORT_PLUS_25", "SKEPTICAL_MINUS_25", "NEUTRAL")
            or (
                str(srb_2a.get("editorial_lean") or "").strip().upper() != "NEUTRAL"
                and len(str(srb_2a.get("closing_frame") or "").strip()) < 12
            )
        ):
          rep.add_defect(
              gate="EDITORIAL_LEAN", exact_path="studied_research_brief.editorial_lean",
              offending_value=f"lean={srb_2a.get('editorial_lean')!r}, closing_frame={len(str(srb_2a.get('closing_frame') or '').strip())}c",
              why_it_failed=f"Story #{rk} must set valid `editorial_lean` (SUPPORT_PLUS_25 / SKEPTICAL_MINUS_25 / NEUTRAL) and a concrete `closing_frame` (>=12 chars) when non-neutral.",
              how_to_fix="Set `editorial_lean`, `lean_target`, and a crisp 1-sentence `closing_frame` inside `studied_research_brief`, and ensure the closing slide lands on that frame.",
              severity=16, category="STRUCTURAL", story_rank=rk,
          )
        else:
          rep.passing_sections.append("studied_research_brief")

        if not bts_2a:
          rep.add_defect(
              gate="SLIDE_COUNT", exact_path="story_package.beats", offending_value="0 slides",
              why_it_failed=f"Story #{rk} returned 0 beats.",
              how_to_fix=f"Emit {planned_slides} complete slides (1-5 allowed) inside `story_package.beats`.",
              severity=40, category="STRUCTURAL", story_rank=rk,
          )
          _2a_retries[0] += 1
          print(f"[Step 2 | Audit 2A #{_2a_retries[0]}] Story #{rk} score={rep.fitness_score}/100 | defects={[x['gate'] for x in rep.defects]}", flush=True)
          return rep

        if not (1 <= len(bts_2a) <= 5):
          rep.add_defect(
              gate="SLIDE_COUNT", exact_path="story_package.beats", offending_value=f"{len(bts_2a)} slides",
              why_it_failed=f"Story #{rk} returned {len(bts_2a)} slides (must be 1 to 5).",
              how_to_fix=f"Adjust `story_package.beats` to {planned_slides} slides (strictly 1-5).",
              severity=25, category="STRUCTURAL", story_rank=rk,
          )

        _story_blob_2a = json.dumps(pkg_2a, ensure_ascii=False)
        m_ph = _ph_re.search(_story_blob_2a) or re.search(r"[\u0980-\u09FF]+", _story_blob_2a)
        if m_ph:
          rep.add_defect(
              gate="PLACEHOLDER", exact_path="story_package", offending_value=m_ph.group(0),
              why_it_failed=f"Story #{rk} contains a literal bracket placeholder or Bengali Unicode (`{m_ph.group(0)}`).",
              how_to_fix="Replace every bracket placeholder with real verified facts from Turn 1 and use strictly English Latin script.",
              severity=25, category="STRUCTURAL", story_rank=rk,
          )

        story_cliche_cnt = 0
        cliche_paths: List[str] = []
        bad_slide_idxs: set[int] = set()
        _dry_wire_title_re = re.compile(r"\b(?:DEAL\s+SIGNED|DEATH\s+TOLL\s+RISES|EARTHQUAKE\s+HITS)\b", re.I)

        for b_idx_chk, b_chk in enumerate(bts_2a):
          b_path = f"story_package.beats[{b_idx_chk}]"
          turns_chk = b_chk.get("dialogue_turns") or []
          if len(turns_chk) < 2:
            bad_slide_idxs.add(b_idx_chk)
            rep.add_defect(
                gate="DIALOGUE_DEPTH", exact_path=f"{b_path}.dialogue_turns", offending_value=f"{len(turns_chk)} turn(s)",
                why_it_failed=f"Story #{rk} Slide {b_idx_chk + 1} has fewer than 2 dialogue_turns.",
                how_to_fix=f"Give `{b_path}.dialogue_turns` 2-4 alternating ANANYA/MEERA turns and sync `narration`.",
                severity=20, category="STRUCTURAL", story_rank=rk,
            )
          if b_idx_chk == 0 and turns_chk and _dry_open_re.match(str(turns_chk[0].get("line") or "").strip()):
            bad_slide_idxs.add(b_idx_chk)
            ln0 = str(turns_chk[0].get("line") or "").strip()
            rep.add_defect(
                gate="HOOK_OPENER", exact_path=f"{b_path}.dialogue_turns[0].line", offending_value=ln0[:80],
                why_it_failed=f"Slide 1 Turn 1 used a banned dry wire opener (`{ln0[:50]}`).",
                how_to_fix="Rewrite ONLY Slide 1 Turn 1 into a vivid Mattress-Rule sensory/human-stakes hook.",
                severity=12, category="CREATIVE", story_rank=rk,
            )
          for t_i_chk, t_chk in enumerate(turns_chk):
            ln_chk = str(t_chk.get("line") or "").strip()
            t_path = f"{b_path}.dialogue_turns[{t_i_chk}].line"
            spk_2a = str(t_chk.get("speaker") or "").strip().upper()
            spk_2a = {"ANANYO": "ANANYA", "ANANYAA": "ANANYA", "MEERAH": "MEERA", "MIRA": "MEERA"}.get(spk_2a, spk_2a)
            t_chk["speaker"] = spk_2a
            acc_2a = str(t_chk.get("voice_accent") or "INDIA").strip().upper()
            if spk_2a not in ("ANANYA", "MEERA") or acc_2a != "INDIA":
              bad_slide_idxs.add(b_idx_chk)
              rep.add_defect(
                  gate="CAST_PURITY", exact_path=f"{b_path}.dialogue_turns[{t_i_chk}]",
                  offending_value=f"speaker={spk_2a}, voice_accent={acc_2a}",
                  why_it_failed=f"News story used unauthorized speaker/accent (`{spk_2a}` / `{acc_2a}`).",
                  how_to_fix="Use strictly `speaker` in `['ANANYA', 'MEERA']` and `voice_accent: 'INDIA'` on Morning/Evening News.",
                  severity=20, category="STRUCTURAL", story_rank=rk,
              )
            if _cliche_open_re.match(ln_chk):
              story_cliche_cnt += 1
              cliche_paths.append(t_path)
            if _meta_explain_re.search(ln_chk):
              bad_slide_idxs.add(b_idx_chk)
              rep.add_defect(
                  gate="META_CLICHE", exact_path=t_path, offending_value=ln_chk[:75],
                  why_it_failed="Line used a banned meta-cliché ('Wait, really' / 'how ironic' / 'the irony is').",
                  how_to_fix=f"Rewrite `{t_path}` in sharp deadpan Kolkata voice without explaining irony or saying 'Wait, really'.",
                  severity=10, category="CREATIVE", story_rank=rk,
              )
            if ln_chk and _dangling_end_re.search(ln_chk):
              bad_slide_idxs.add(b_idx_chk)
              rep.add_defect(
                  gate="TRUNCATED_LINE", exact_path=t_path, offending_value=ln_chk[-45:],
                  why_it_failed=f"Spoken line ended on a dangling incomplete word (`{ln_chk[-35:]}`).",
                  how_to_fix=f"Complete the sentence cleanly in `{t_path}` (never end on prepositions/articles/conjunctions or bare 'track').",
                  severity=15, category="STRUCTURAL", story_rank=rk,
              )
            if ln_chk and _markets_leak_re.search(ln_chk):
              bad_slide_idxs.add(b_idx_chk)
              rep.add_defect(
                  gate="MARKETS_LEAK", exact_path=t_path, offending_value=ln_chk[:70],
                  why_it_failed="Orphan Markets phrase leaked into a hard-news story.",
                  how_to_fix=f"Remove market-reopen / Nifty chatter from `{t_path}` and stick strictly to Story #{rk}.",
                  severity=18, category="STRUCTURAL", story_rank=rk,
              )
            if ln_chk and _empty_agree_re.match(ln_chk):
              bad_slide_idxs.add(b_idx_chk)
              rep.add_defect(
                  gate="FILLER_OPENER", exact_path=t_path, offending_value=ln_chk[:50],
                  why_it_failed=f"Turn opened with a banned empty-agreement filler (`{ln_chk[:30]}`).",
                  how_to_fix=f"Rewrite ONLY the opening of `{t_path}` to jump straight into a concrete fact, contrast, or question.",
                  severity=10, category="CREATIVE", story_rank=rk,
              )
            if ln_chk and re.search(r"\bbefore\s+we\s+go\b", ln_chk, re.I):
              bad_slide_idxs.add(b_idx_chk)
              rep.add_defect(
                  gate="EARLY_SIGNOFF", exact_path=t_path, offending_value=ln_chk[:70],
                  why_it_failed="Used banned phrase 'Before we go' mid-show.",
                  how_to_fix=f"Remove 'Before we go' from `{t_path}` and bridge smoothly forward.",
                  severity=12, category="CREATIVE", story_rank=rk,
              )

          sh_t = str(b_chk.get("screen_headline") or "").strip()
          sh_words = sh_t.split()
          is_compound_mashup = ("..." in sh_t or "—" in sh_t) and len(sh_words) >= 6
          is_clipped_hl = len(sh_words) >= 2 and bool(_dangling_hl_re.search(sh_t.strip(" .—–-")))
          t_reasons = []
          if is_compound_mashup:
            t_reasons.append("compound mashup with '...' or '—' and >=6 words")
          if is_clipped_hl:
            t_reasons.append("ends on a dangling preposition/article")
          if _dry_wire_title_re.search(sh_t):
            t_reasons.append("uses banned dry wire label")
          if len(sh_words) > 7 or len(sh_t) > 46:
            t_reasons.append(f"too long ({len(sh_words)}w / {len(sh_t)} chars; max 7w & 46 chars)")
          if t_reasons:
            bad_slide_idxs.add(b_idx_chk)
            rep.add_defect(
                gate="TITLE_HOOK", exact_path=f"{b_path}.screen_headline", offending_value=sh_t,
                why_it_failed=f"Headline `{sh_t}` failed: {'; '.join(t_reasons)}.",
                how_to_fix=f"Rewrite ONLY `{b_path}.screen_headline` into a sharp 2-5 word (<=38 chars) layered blade hook and update `highlight_words` to match.",
                severity=12, category="CREATIVE", story_rank=rk,
            )

          tks_p = [str(x).strip() for x in (b_chk.get("card_takeaways") or []) if str(x).strip()]
          if len(tks_p) < 2:
            bad_slide_idxs.add(b_idx_chk)
            rep.add_defect(
                gate="CARD_TAKEAWAYS", exact_path=f"{b_path}.card_takeaways", offending_value=f"{len(tks_p)} item(s)",
                why_it_failed=f"Slide {b_idx_chk + 1} has only {len(tks_p)} `card_takeaways` (need 2-3).",
                how_to_fix=f"Provide 2-3 telegraphic 3-6 word evidence fragments in `{b_path}.card_takeaways`.",
                severity=14, category="STRUCTURAL", story_rank=rk,
            )
          sp_toks = normalize_tokens(" ".join(str(t.get("line") or "") for t in turns_chk))
          sp_joined_low = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", " ".join(str(t.get("line") or "") for t in turns_chk).lower())).strip()
          for tk_i, tk_p in enumerate(tks_p):
            tk_clean_low = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(tk_p).lower())).strip()
            tk_toks = normalize_tokens(str(tk_p))
            is_verbatim_run = len(tk_clean_low.split()) >= 6 and (tk_clean_low in sp_joined_low)
            is_long_copy = len(tk_toks) >= 7 and (len(tk_toks & sp_toks) / len(tk_toks) >= 0.85)
            if is_verbatim_run or is_long_copy:
              bad_slide_idxs.add(b_idx_chk)
              rep.add_defect(
                  gate="CARD_PARROT", exact_path=f"{b_path}.card_takeaways[{tk_i}]", offending_value=tk_p,
                  why_it_failed=f"Card bullet `{tk_p}` copies >=80% of the spoken dialogue verbatim.",
                  how_to_fix=f"Rewrite `{b_path}.card_takeaways[{tk_i}]` as a crisp 3-5 word telegraphic evidence note (numbers/dates/entities, <80% word overlap with dialogue).",
                  severity=10, category="CREATIVE", story_rank=rk,
              )

        if story_cliche_cnt > 0 and (episode_cliche_uses["wait"] + episode_cliche_uses["hold_on"] >= 1 or story_cliche_cnt > 1):
          rep.add_defect(
              gate="CLICHE_OPENER", exact_path=", ".join(cliche_paths[:3]), offending_value=f"{story_cliche_cnt} Wait/Hold on opener(s)",
              why_it_failed="Exceeded episode 'Wait'/'Hold on' opener quota.",
              how_to_fix=f"Replace the opening 'Wait'/'Hold on' in {', '.join(cliche_paths[:3])} with a fresh pivot from Turn 1 or direct speech.",
              severity=10, category="CREATIVE", story_rank=rk,
          )

        _ai_slop_re = re.compile(
            r"\b(official\s+claim\s+cites|standard\s+safety\s+protocol|mirrored\s+(?:senior\s+)?national\s+unity|"
            r"global\s+attention\s+shifts|lesson\s+for\s+all\s+of\s+us|only\s+time\s+will\s+tell|"
            r"let'?s\s+track\s+how\s+this\s+unfolds|we(?:'re|\s+are)\s+watching\s+(?:the\s+investigation|this)\s+closely|"
            r"we(?:'ll|\s+will)\s+keep\s+(?:watching|tracking)\s+(?:this|closely|how)|"
            r"supporters\s+point\s+out.{0,120}\bwhile\s+critics\b|proponents\s+(?:say|argue).{0,120}\bwhile\s+critics\b|"
            r"that\s+tension\s+defines|remains\s+to\s+be\s+seen\s+whether)\b",
            re.I,
        )
        m_slop = _ai_slop_re.search(_story_blob_2a)
        if m_slop:
          rep.add_defect(
              gate="AI_SLOP", exact_path="story_package", offending_value=m_slop.group(0),
              why_it_failed=f"Banned corporate AI-slop phrase detected: `{m_slop.group(0)}`.",
              how_to_fix=f"Remove `{m_slop.group(0)}` and replace with concrete verified evidence or a sharp curiosity bridge.",
              severity=12, category="CREATIVE", story_rank=rk,
          )

        story_spoken_2a = " ".join(
            " ".join(str(t.get("line") or "") for t in (b.get("dialogue_turns") or [])) or str(b.get("narration") or "")
            for b in bts_2a
        )
        story_w_2a = len(story_spoken_2a.split())
        if story_w_2a < story_min_w:
          gap_2a = story_min_w - story_w_2a
          rep.add_defect(
              gate="WORD_FLOOR", exact_path="story_package.beats[].dialogue_turns",
              offending_value=f"{story_w_2a}w < {story_min_w}w (target={target_words}w)",
              why_it_failed=f"Story #{rk} spoken length is {story_w_2a}w, which is {gap_2a}w below the {story_min_w}w floor.",
              how_to_fix=f"Keep existing strong beats intact and add +{gap_2a + 20} concrete spoken words across the shortest slides using verified facts from Turn 1 (sync `narration`).",
              severity=min(22, max(4, gap_2a // 5 + 3)), category="CREATIVE", story_rank=rk,
          )
        m_trunc = re.search(r"\b(running\s+out\s+of\s+time|out\s+of\s+time|no\s+time\s+left|short\s+on\s+time\s+so)\b", story_spoken_2a, re.I)
        if m_trunc:
          rep.add_defect(
              gate="EARLY_SIGNOFF", exact_path="story_package.beats[].dialogue_turns", offending_value=m_trunc.group(0),
              why_it_failed=f"Story #{rk} used banned rush-off phrase `{m_trunc.group(0)}`.",
              how_to_fix=f"Remove `{m_trunc.group(0)}` and let the story close cleanly with a smooth bridge.",
              severity=14, category="CREATIVE", story_rank=rk,
          )
        if nxt_slug_only and len(bts_2a) >= 2:
          b3_chk = bts_2a[-1]
          nxt_toks = normalize_tokens(nxt_slug_only)
          b3_card_toks = normalize_tokens(
              f"{b3_chk.get('screen_headline', '')} {b3_chk.get('hero_stat', '')} "
              f"{' '.join(b3_chk.get('visual_stats') or [])}"
          )
          ov_nxt = sorted(nxt_toks & b3_card_toks)
          if nxt_toks and len(ov_nxt) >= 2:
            bad_slide_idxs.add(len(bts_2a) - 1)
            rep.add_defect(
                gate="CARD_ISOLATION", exact_path=f"story_package.beats[{len(bts_2a) - 1}]",
                offending_value=f"overlap={ov_nxt} with next story '{nxt_slug_only}'",
                why_it_failed=f"Final slide card text overlapped >=2 words ({ov_nxt}) with next story '{nxt_slug_only}'.",
                how_to_fix=f"Keep `screen_headline`, `hero_stat`, and `visual_stats` on Slide {len(bts_2a)} strictly about Story #{rk} (put the transition bridge ONLY in the final spoken line).",
                severity=14, category="CREATIVE", story_rank=rk,
            )

        for bi_ok in range(len(bts_2a)):
          if bi_ok not in bad_slide_idxs:
            rep.passing_sections.append(f"story_package.beats[{bi_ok}] (Slide {bi_ok + 1})")

        if not rep.passed:
          _2a_retries[0] += 1
          print(
              f"[Step 2 | Audit 2A #{_2a_retries[0]}] Story #{rk} score={rep.fitness_score}/100 | "
              f"{len(rep.defects)} defect(s): {[x['gate'] for x in rep.defects]}",
              flush=True,
          )
        return rep

      _wait_left = 0 if (episode_cliche_uses["wait"] + episode_cliche_uses["hold_on"]) >= 1 else 1
      _iso_line = (
          f"   - **Card Isolation:** On the final slide (when >=2 slides exist), `screen_headline`, `hero_stat`, and `visual_stats` MUST share **<2 words** "
          f"with next story '{nxt_slug_only}' (keep the transition bridge strictly inside the final spoken line, never on the card).\n"
          if nxt_slug_only
          else ""
      )
      gate_2a_block = (
          f"\n### HARD VALIDATION GATES — CALL 2A STORY #{rk} (AUTO-REJECTED IF ANY RULE FAILS):\n"
          f"1. **Research & Structure Floors (FROM MASTER_SHOW_PLAN):**\n"
          f"   - Populate `studied_research_brief` with `cross_field_ripple_analysis` **>=25 chars** and `data_and_metrics_analysis` **>=20 chars**.\n"
          f"   - Emit **1 to 5 slides** (planned: **{planned_slides}**), **>=2 `dialogue_turns` per slide**, and **>={story_min_w} total spoken words** (target **{target_words}w**, ceiling **{story_max_w}w**).\n"
          f"   - ZERO literal bracket placeholders (`[Full Name...]`, `[Exact ...]`, `[Use verified ...]`) and ZERO Bengali script (`\\u0980-\\u09FF`).\n"
          f"2. **Title, Card & Isolation Gates:**\n"
          f"   - `screen_headline`: max **7 words** AND **<=46 chars**; NO `...` or `—` compound mashups if >=6 words; "
          f"NEVER use `'DEAL SIGNED'`, `'DEATH TOLL RISES'`, or `'EARTHQUAKE HITS'`; "
          f"NEVER end on a dangling word (`IN, OF, TO, FOR, WITH, ON, AT, BY, FROM, THE, A, AN, AND, OR, BUT`).\n"
          f"   - `card_takeaways` (Anti-Parrot): Every bullet with >=4 content words MUST share **<80% word overlap** with that slide's spoken dialogue (write telegraphic evidence notes, never copy spoken lines).\n"
          f"{_iso_line}"
          f"3. **Dialogue Openers, Endings & Banned-Phrase Gates:**\n"
          f"   - Slide 1 Turn 1 MUST NOT start with `'In a major diplomatic move'`, `'Parliament opens its doors'`, `'A massive political earthquake'`, or `'Death toll in the'`.\n"
          f"   - NO turn may start with `'Exactly'`, `'So true'`, `'Absolutely'`, `'Indeed'`, or `'True,'` / `'True!'` / `'True—'`.\n"
          f"   - Episode-wide `'Wait'` / `'Hold on'` opener quota remaining: **{_wait_left}** across this entire story.\n"
          f"   - NO spoken line may end on a dangling word (`of, the, a, an, to, in, for, with, and, or, but, by, on, at, from, as, that, which, who, into`, or `track` except `on track`).\n"
          f"   - ZERO meta-clichés (`'Wait, really'`, `'isn't that/this ironic/sarcastic'`, `'how ironic/sarcastic'`, `'talk about irony/satire'`, `'the irony is'`, `'quite ironic/sarcastic'`).\n"
          f"   - ZERO AI slop or 50/50 wire fence-sitting (`'official claim cites'`, `'standard safety protocol'`, `'mirrored national unity'`, `'global attention shifts'`, `'lesson for all of us'`, `'only time will tell'`, `'let's track how this unfolds'`, `'supporters point out... while critics'`, `'proponents say... while critics'`, `'that tension defines'`, `'remains to be seen whether'`).\n"
          f"   - Lock `studied_research_brief.editorial_lean` (`SUPPORT_PLUS_25`, `SKEPTICAL_MINUS_25`, or `NEUTRAL`) + `closing_frame` (>=12 chars when non-neutral) and land the final slide clearly on that 62/38 frame.\n"
          f"   - ZERO rush-offs (`'before we go'`, `'running out of time'`, `'out of time'`, `'no time left'`, `'short on time so'`) and ZERO orphan Markets leaks (`'when markets reopen'`, `'Nifty resting at'`).\n"
      )
      story_out = call_gemini_structured(
          keys=keys,
          prompt=per_story_prompt + gate_2a_block,
          schema_cls=SingleDeepStoryOutput,
          validator_fn=_validate_2a,
          stage_label=f"Gemini Call 2A ({rk}/{target_news_cnt}) - {slug_lbl}",
          temperature=0.42,
      )
      st_pkg = story_out["story_package"]
      for _b_cnt in (st_pkg.get("beats") or []):
        for _t_cnt in (_b_cnt.get("dialogue_turns") or []):
          _ln_l = str(_t_cnt.get("line") or "").strip().lower()
          if _ln_l.startswith("wait"):
            episode_cliche_uses["wait"] += 1
          elif _ln_l.startswith("hold on"):
            episode_cliche_uses["hold_on"] += 1
      st_pkg["story_rank"] = rk
      st_pkg["source_article_id"] = brief.get("source_article_id", st_pkg.get("source_article_id", ""))
      st_pkg["related_article_ids"] = brief.get("related_article_ids", st_pkg.get("related_article_ids", []))
      st_pkg["trp_score"] = brief.get("trp_score", st_pkg.get("trp_score", 70))

      # Deterministic region check using ONLY core story facts (ignores Beat 3 bridge / 'for us in Kolkata' commentary)
      _core_blob = " ".join([
          str(brief.get("category_slug") or ""),
          str(brief.get("flashpoint_summary") or ""),
          str((st_pkg.get("beats") or [{}])[0].get("screen_headline") or ""),
      ])
      _in_ent_re = re.compile(
          r"\b(india|indian|modi|murmu|delhi|mumbai|kolkata|bengal|chennai|bengaluru|hyderabad|lucknow|punjab|amritsar|sambhal|varanasi|ayodhya|"
          r"noida|gurugram|pune|ahmedabad|jaipur|uttar\s+pradesh|tamil\s+nadu|kerala|maharashtra|gujarat|bihar|karnataka|odisha|"
          r"kashmir|jammu|srinagar|katra|vande\s+bharat|indian\s+railways|rbi|sebi|isro|pmla|cbi|dgca|aai|nse|bse|nifty|sensex|centre|gst|"
          r"adani|ambani|tata|reliance|indigo|air\s+india|gangwal|choksi|pnb|oyo|zomato|swiggy|paytm|infosys|wipro|hdfc|icici|sbi|"
          r"bjp|tmc|dmk|aap|allahabad\s+high\s+court|supreme\s+court\s+of\s+india|lok\s+sabha|rajya\s+sabha|rupees?|crore|lakh)\b|"
          r"(?<!us\s)(?<!u\.s\.\s)(?<!american\s)\bcongress\b|(?<!uk\s)(?<!british\s)\bparliament\b",
          re.I,
      )
      _wb_ent_re = re.compile(
          r"\b(kolkata|calcutta|west\s+bengal|bengal|howrah|salt\s+lake|new\s+town|behala|dum\s+dum|alipore|dakshineswar|"
          r"siliguri|darjeeling|asansol|chinakuri|durgapur|malda|nadia|purulia|kulti|bardhaman|burdwan|hooghly|midnapore|"
          r"medinipur|murshidabad|birbhum|bankura|jalpaiguri|cooch\s+behar|haldia|barrackpore|serampore|krishnanagar|"
          r"kalyani|barasat|basirhat|diamond\s+harbour|sundarbans|parganas|mamata|abhishek\s+banerjee|suvendu|strand\s+road|"
          r"mohun\s+bagan|east\s+bengal|calcutta\s+high\s+court)\b",
          re.I,
      )
      if _wb_ent_re.search(_core_blob):
        st_pkg["region"] = "WEST_BENGAL"
      elif _world_only_re.search(_core_blob) and not _in_ent_re.search(_core_blob):
        st_pkg["region"] = "WORLD"
      elif _in_ent_re.search(_core_blob) or str(brief.get("region") or "").upper() == "INDIA":
        st_pkg["region"] = "INDIA"
      else:
        st_pkg["region"] = "WORLD"

      # Deterministic solemn/obituary clamp + single locked BGM mood across all 3 slides of a story (zero mid-story hip-hop flips!)
      is_solemn_story = (
          str(st_pkg.get("category", "")).upper() == "DISASTER"
          or bool(re.search(r"\b(death\s+toll|dead|killed|tragedy|trapped|passes?\s+away|passed\s+away|dies?\s+at|died\s+at|obituary|mourns?|funeral|shut\s+down|fire\s+safety|shooting|gunfire|hospitalized|mass\s+shooting)\b", _core_blob, re.I))
      )
      st_beats_list = st_pkg.get("beats") or []
      if st_beats_list:
        lead_mood = str(st_beats_list[0].get("bgm_mood") or "BREAKING_TENSION").upper()
        if is_solemn_story:
          lead_mood = "DARK_INVESTIGATIVE"
        elif lead_mood == "CULINARY_LIFESTYLE" and str(st_pkg.get("category", "")).upper() in ("POLITICS", "CRIME", "DISASTER", "WORLD AFFAIRS", "DEFENSE"):
          lead_mood = "BREAKING_TENSION"
        for b_tr in st_beats_list:
          b_tr["bgm_mood"] = lead_mood
          if is_solemn_story:
            if str(b_tr.get("emotion", "")).upper() in ("PROUD_TRIUMPHANT", "PLAYFUL_TEASING"):
              b_tr["emotion"] = "EMPATHETIC_SOFT"
            for t_tr in (b_tr.get("dialogue_turns") or []):
              if str(t_tr.get("emotion", "")).upper() in ("PROUD_TRIUMPHANT", "PLAYFUL_TEASING"):
                t_tr["emotion"] = "EMPATHETIC_SOFT"
      deep_news_list.append(st_pkg)
      dossier_docs = brief.get("full_articles_dossier") or []
      deep_research_dossier["stories"][str(rk)] = {
          "category_slug": st_pkg.get("category_slug", slug_lbl),
          "region": st_pkg.get("region", "INDIA"),
          "source_count": len(dossier_docs),
          "source_names": [str(d.get("source") or "") for d in dossier_docs if d.get("source")][:6],
          "related_news_dig": (brief.get("total_news_map") or {}).get("related_news_dig", []),
          "interrogation_qa": interrogation_by_rank.get(rk, {}),
          "studied_research_brief": story_out["studied_research_brief"],
      }

    os.makedirs(os.path.dirname(DOSSIER_JSON), exist_ok=True)
    with open(DOSSIER_JSON, "w", encoding="utf-8") as df:
      json.dump(deep_research_dossier, df, indent=2, ensure_ascii=False)
    print(f"[Step 2 | Dossier] Saved {len(deep_news_list)} BBC-depth research briefs -> {DOSSIER_JSON}", flush=True)

    deep_hooks_summary = [
        {
            "rank": st.get("story_rank"),
            "region": st.get("region"),
            "category": st.get("category"),
            "category_slug": st.get("category_slug"),
            "headline": st["beats"][0]["screen_headline"] if st.get("beats") else "",
            "lead_narration": st["beats"][0]["narration"] if st.get("beats") else "",
            "closing_question": st["beats"][-1]["narration"] if st.get("beats") else "",
            "studied_brief": deep_research_dossier["stories"].get(str(st.get("story_rank")), {}).get("studied_research_brief", {}),
        }
        for st in deep_news_list
    ]

    util_num_lbl = "#9 & #10" if edition_slot == "MORNING" else "#6 & #7"
    util_keys = (
        ["ASTROLOGY_RASHIFAL", "WEATHER_TRAVEL", "BULLION_GOLD", "MARKETS_CALLS", "OUTRO_NEWS"]
        if edition_slot == "MORNING"
        else ["MARKETS_CALLS", "BULLION_GOLD", "WEATHER_TRAVEL", "CULINARY_DINNER", "OUTRO_NEWS"]
    )
    util_ex_parts = [
        format_section_examples(
            "step2_news_utilities",
            uk,
            seed=f"{edition_id}:2b:{uk}",
            state=ex_state,
        )
        for uk in util_keys
    ]
    util_examples_block = "\n### UTILITY & PACKAGING EXAMPLES (2 RANDOMIZED PAIRS PER SEGMENT — FRAMING ONLY):\n" + "\n\n".join(p for p in util_ex_parts if p) + "\n"
    req_beats_2b = tuple(util_plan["required_beat_counts"])
    u_seg_ranks = util_plan["segment_ranks"]
    u_target_w = int(util_plan["total_target_words"])
    min_util_w_2b = int(util_plan["min_total_words"])
    u_max_w = int(util_plan["max_total_words"])
    astro_b1_min_w = int(util_plan["segments"][0].get("beat1_min_words", 68)) if edition_slot == "MORNING" else 0
    util_beat_budget_lines = "\n".join(
        f"  - Seg #{us['story_rank']} ({us['region']} — {us['beats_count']} beats | target {us['target_words']}w, min {us['min_words']}w, max {us['max_words']}w): "
        + " | ".join(
            f"Beat {ub['beat']} [{ub['label']}]: {ub['target_words']}w ({ub['min_words']}–{ub['max_words']}w, {ub['turns']} turns @ {ub['words_per_turn']}w/turn)"
            for ub in (us.get("beat_budgets") or [])
        )
        for us in (util_plan.get("segments") or [])
    )
    turn0_rule = (
        '`sfx_cue: "alarm"`, zero-delay morning wake-up hooking straight into Story #1\'s core shock (NEVER start with "Good morning", "Welcome to", or "Let\'s check what made")'
        if edition_slot == "MORNING"
        else '`sfx_cue: "sigh"`, zero-delay evening commute hook jumping straight into Story #1\'s core shock (NEVER start with "It\'s been a long", "Welcome to", or "Let\'s check what made")'
    )
    call2b_prompt = f"""
You are the Showrunner & Voice Director for **{show_name}** (`{edition_slot}` | {edition_date_display}).
Perform **Stage 2B: 1-Line Topics Intro, Local Utility Segments ({util_num_lbl} | `segment_ranks: {u_seg_ranks}`), Outro & Packaging**.

### 1. DAY, HOLIDAY & MARKET CALENDAR RULE (STRICTLY OBEY!):
{json.dumps(day_ctx, ensure_ascii=False)}
- **TWO PROFESSIONAL EXPERT DATA ANALYSTS (`ANANYA` & `MEERA`, `voice_accent: "INDIA"` ONLY):** Frame headlines, Dalal Street setups, bullion trends, and Kolkata weather with **sharp data-analyst deduction**—linking live metrics, past historical baselines, and today's real situation into crisp, practical conclusions in plain everyday Kolkata Indian English (7–12 words per turn). Apply **1.5x Bengali-home > 1.3x Kolkata-market > 1.1x India-market** priority silently on practical tips!
- **NEVER say "long time no see"**—you meet listeners every single day!

{EXPRESSIVE_PUNCTUATION_RULE}
{SCROLL_STOP_TITLE_RULE}
{RAW_PSYCHOLOGICAL_DESIRE_ENGINE}
{EDITORIAL_CALIBRATION_RULE}
{METRIC_DELTA_AND_DUAL_LENS_RULE}
{DEEP_ANALYSIS_AND_ZERO_TRUNCATION_RULE}

### 2. ~1-MINUTE STANDALONE "HEADLINES" MINI-REEL (`intro_beat` — TARGET {intro_plan['target_words']}w | RANGE {intro_plan['min_words']}–{intro_plan['max_words']} WORDS | {intro_plan['expected_turns']} TURNS, ~55–65 SECONDS!):
- **BINDING INTRO_PLAN JSON:** `{json.dumps(intro_plan, ensure_ascii=False)}`
- Think of `intro_beat` as a **self-contained 60-second viral reel inside the reel** that drives cold scrollers straight into Story #1!
- Set `lead_boom_catchphrase` to **2 to 4 ALL-CAPS WORDS** about Story #1.
- Set `intro_beat.screen_headline` to **`"HEADLINES"`**.
- Set `bulletin_title` to 4–6 clean words naming top 2 stories (ZERO redundant prefix like `MORNING RISER:` or `EVENING EDITION:`).
- Put **1 crisp 4–6 word sub-line** in `intro_beat.card_takeaways` (e.g. `["60-second headlines before deep dives"]`).
- **EXACT TURN-BY-TURN MINI-REEL STRUCTURE (ALTERNATING `ANANYA` & `MEERA`, EVERY TURN HAS A BOLD LITERAL `sfx_cue`):**
  - **Turn 0 (`ANANYA`):** {turn0_rule}
  - **Turns 1 to {target_news_cnt} (ONE crisp {intro_plan['per_card_min_words']}–{intro_plan['per_card_max_words']} word headline flash per story from `DEEP NEWS HOOKS`, alternating `MEERA` & `ANANYA`):** Part 1 hits hard with that story's exact `headline` blade (strip `:P` from speech); Part 2 lands ONE unresolved curiosity sting (never spoiling the full answer!). Tag EACH turn with its bold literal `sfx_cue` (`explosion`, `gunshot`, `heartbeat`, `loot`, `steam_engine`, `screech`, `slam`, `wardrum`, `cheer`, `disappointed`, `coin` — NEVER repeat the same `sfx_cue` back-to-back, NEVER tag metaphors!).
  - **Final Utility Turn (`MEERA` or `ANANYA`, `sfx_cue: "coin"` or `"cooking"` — {intro_plan['per_card_min_words']}–{intro_plan['per_card_max_words']} words):** Tease today's exact utility payoff (`{"12-Rashi traps, Kolkata's exact Alipore chill, wedding gold rates, and Dalal Street's top call" if edition_slot == "MORNING" else "Dalal Street's top call, Kolkata wedding gold, tonight's chill, and tonight's 20-minute dinner"}`) and hand straight into Story #1 (`"Stay locked in—Story one breaks right now."`). ZERO "Save" ask here!

### 3. UTILITY SEGMENTS (`segment_ranks: {u_seg_ranks}` | TARGET {u_target_w}w | HARD FLOOR {min_util_w_2b}w | CEILING {u_max_w}w — POPULATE `deep_utility_analyses` FIRST, THEN SCRIPT `ANANYA` & `MEERA`, `voice_accent: "INDIA"`):
- **BINDING MASTER_SHOW_PLAN UTILITIES BUDGET (AUTHORITY FOR ALL WORD COUNTS BELOW):**
  `{json.dumps(util_plan, ensure_ascii=False)}`
{util_beat_budget_lines}
- **MANDATORY PRE-SCRIPT STUDY:** Fill `deep_utility_analyses` (2 items, one per utility segment) with full Data, Cross-Field Factors (weather -> health/commute/tourism; gold -> USD/INR/GST/wedding demand; food -> nutrition & who should avoid; travel -> weather/food/culture/route), explicit `editorial_lean` / `lean_target` / `closing_frame`, and Original Verdict BEFORE writing dialogue!
{ORIGINAL_SYNTHESIS_RESEARCH_RULE}
{special_instructions}
{evergreen_block}
- **SMOOTH MINI-REEL-TO-MINI-REEL BRIDGES (ZERO HARD CUTS, ZERO `"Before we go"`, ZERO ROBOTIC RASHIFAL PHRASING!):**
  - Treat EVERY utility beat as a rich, unhurried mini-reel following the exact `beat_budgets` above (total target **{u_target_w}w**, hard floor **{min_util_w_2b}w**, ceiling **{u_max_w}w**), ending with a crisp 5–9 word #8 handoff into the next beat (Weather -> Bullion: *"Now check what today's winter rush is doing to Kolkata gold."*; Bullion -> Markets: *"And while bullion shifts, look at Dalal Street's biggest trap."*; Markets -> Outro: *"Now weigh in on today's biggest clash."*).
  - On Rashifal, NEVER use textbook bridges like `"Moving forward to..."` or `"Rounding off with..."`, always write times as crisp digits (`7:30–9:00 AM`, never `"seven-thirty"`), and NEVER truncate `hero_stat` (write `"RAHU 7:30–9:00 AM"`).
  - Use **STRICTLY 0, 2, or 4** rows in `visual_stats` (NEVER 3) and NEVER print raw NSE tickers (`BHARTIARTL` -> `Bharti Airtel`).
- **STRICT AUDIO-TO-WIDGET SYNC ON MARKETS:** Speak the exact #1 `BUY` stock (with `buy_zone_inr` & `near_term_target_inr`) and #1 `AVOID` stock (with `current_price_inr`) from `LIVE_GROUNDING_DATA`!

### 4. OUTRO (`outro_beat` — TARGET {outro_plan['target_words']}w | RANGE {outro_plan['min_words']}–{outro_plan['max_words']} WORDS ACROSS {outro_plan['target_turns']} TURNS @ {outro_plan['words_per_turn']}w/turn — PLAIN KOLKATA TALK, ZERO TEXTBOOK JARGON!):
- **BINDING OUTRO_PLAN JSON:** `{json.dumps(outro_plan, ensure_ascii=False)}`
- `your_voice_debate_cta` MUST be ONE blunt, everyday middle-class question about **TODAY'S Story #1 (`{deep_news_list[0].get('category_slug', '')}`)** — NEVER write economics-exam wording like *"strict domestic tariff caps"*!
- `MEERA` asks `your_voice_debate_cta` in warm Kolkata English; `ANANYA` promotes our other shows naturally: *"{next_promo}"*
- **STRICTLY BANNED:** NEVER say `"vote in comments"`, `"cast your vote in our comments"`, or `"drop a comment"`—and NEVER put `VOTE IN COMMENTS` or generic `WHAT'S YOUR TAKE?` in `screen_headline`!
- Put **2 punchy everyday A/B choices** (2–4 words each) in `outro_beat.screen_bullets` (e.g. `["A: CAP AIRFARES NOW", "B: LET AIRLINES DECIDE"]`).

### 4B. STRICT ZERO-TYPO SPELLING AUDIT (MANDATORY BEFORE OUTPUT):
- Proofread EVERY word in `bulletin_title`, `lead_boom_catchphrase`, `intro_beat`, `utility_segments`, and `outro_beat` (`screen_headline`, `screen_bullets`, `card_takeaways`, `hero_stat`, `visual_stats`) letter-by-letter!
- ZERO typos, ZERO glued/stray letters, ZERO doubled words, and exact spellings for every Indian city, stock name, Rashi sign, and dish.

{global_ex_rules}
{util_examples_block}
### 5. ANTI-REPEAT MEMORY:
{json.dumps(recently_aired_history, ensure_ascii=False)}

DEEP NEWS HOOKS ALREADY ARTICULATED (FROM CALL 2A):
{json.dumps(deep_hooks_summary, ensure_ascii=False)}

LIVE GROUNDING DATA (WEATHER MIN/MAX, GOLD, MARKETS, RASHIFAL / EVENING MOOD):
{json.dumps(live_grounding_data, ensure_ascii=False)}
"""
    print(f"[{edition_id}] GEMINI CALL 2B: BBC Intro Hook, Local Utility Segments & Packaging...", flush=True)
    rashi_checks_2b = [0]
    repeat_checks_2b = [0]

    _ph_re_2b = re.compile(r"\[(?:Full Name|Exact |Use verified)[^\]]*\]", re.I)

    outro_checks_2b = [0]
    beat_cnt_checks_2b = [0]
    weather_checks_2b = [0]
    intro_checks_2b = [0]
    today_news_tokens = normalize_tokens(
        " ".join(
            f"{st.get('category_slug', '')} {st['beats'][0].get('screen_headline', '')} {st['beats'][0].get('narration', '')}"
            for st in deep_news_list if st.get("beats")
        )
    )

    def _validate_2b(d: dict) -> AuditReport:
      rep = AuditReport()
      u_segs = d.get("utility_segments") or []
      # Normalize utility story_ranks by position so Protected-Segment Merge & defect paths stay locked
      for su_i, seg_u in enumerate(u_segs):
        if isinstance(seg_u, dict) and su_i < len(u_seg_ranks):
          seg_u["story_rank"] = int(u_seg_ranks[su_i])

      if len(u_segs) < 2:
        rep.add_defect(
            gate="UTILITY_STRUCTURE", exact_path="utility_segments", offending_value=f"{len(u_segs)}/2 segments",
            why_it_failed=f"Returned {len(u_segs)} utility_segments (need 2 for ranks {u_seg_ranks}).",
            how_to_fix=f"Return BOTH utility segments (`story_rank` {u_seg_ranks[0]} and {u_seg_ranks[1]}) matching `MASTER_SHOW_PLAN`.",
            severity=35, category="STRUCTURAL",
        )
      dua = d.get("deep_utility_analyses") or []
      if len(dua) < 2:
        rep.add_defect(
            gate="DEEP_STUDY", exact_path="deep_utility_analyses", offending_value=f"{len(dua)}/2",
            why_it_failed=f"`deep_utility_analyses` returned {len(dua)}/2 entries.",
            how_to_fix=f"Populate `deep_utility_analyses` with 2 complete objects for `story_rank` {u_seg_ranks[0]} and {u_seg_ranks[1]} (never `[]`).",
            severity=25, category="STRUCTURAL",
        )
      else:
        rep.passing_sections.append("deep_utility_analyses (2/2)")

      if not d.get("intro_beat"):
        rep.add_defect(
            gate="INTRO_MISSING", exact_path="intro_beat", offending_value="missing",
            why_it_failed="Missing `intro_beat`.",
            how_to_fix="Include a complete `intro_beat` matching `INTRO_PLAN`.",
            severity=30, category="STRUCTURAL",
        )
      d_blob_2b = json.dumps(d, ensure_ascii=False)
      m_ph2b = _ph_re_2b.search(d_blob_2b) or re.search(r"[\u0980-\u09FF]+", d_blob_2b)
      if m_ph2b:
        rep.add_defect(
            gate="PLACEHOLDER", exact_path="output", offending_value=m_ph2b.group(0),
            why_it_failed=f"Literal bracket placeholder or Bengali Unicode `{m_ph2b.group(0)}` detected.",
            how_to_fix="Replace every bracket placeholder with verified English Latin text.",
            severity=25, category="STRUCTURAL",
        )

      if len(u_segs) >= 2:
        for su_i in range(2):
          got_b_cnt = len(u_segs[su_i].get("beats") or [])
          if got_b_cnt < req_beats_2b[su_i]:
            beat_cnt_checks_2b[0] += 1
            rep.add_defect(
                gate="UTILITY_BEAT_COUNT", exact_path=f"utility_segments[{su_i}].beats",
                offending_value=f"got {got_b_cnt}, need >={req_beats_2b[su_i]}",
                why_it_failed=f"Utility segment #{u_seg_ranks[su_i]} has {got_b_cnt} beat(s), below required {req_beats_2b[su_i]}.",
                how_to_fix=f"Emit at least {req_beats_2b[su_i]} beats in `utility_segments[{su_i}]` (`story_rank={u_seg_ranks[su_i]}`) per `beat_budgets`.",
                severity=25, category="STRUCTURAL", story_rank=u_seg_ranks[su_i],
            )

      # Outro & Packaging Grounding + Poll Chips + Anti-Bait Guard
      outro_b = d.get("outro_beat") or {}
      cta_txt = str(d.get("your_voice_debate_cta") or "")
      outro_turns_2b = outro_b.get("dialogue_turns") or []
      outro_txt = " ".join(
          [cta_txt, str(outro_b.get("narration") or "")]
          + [str(t.get("line") or "") for t in outro_turns_2b]
      )
      overlap_cta = normalize_tokens(cta_txt) & today_news_tokens
      overlap_outro = normalize_tokens(outro_txt) & today_news_tokens
      outro_hl_2b = str(outro_b.get("screen_headline") or "").strip().upper()
      bt_toks_2b = normalize_tokens(str(d.get("bulletin_title") or ""))
      lead_slug_ref = str(deep_news_list[0].get("category_slug", "")) if deep_news_list else ""
      ground_issues = []
      if len(overlap_cta) < 1:
        ground_issues.append("`your_voice_debate_cta` shares 0 keywords with today's news")
      if len(overlap_outro) < 2:
        ground_issues.append("`outro_beat` shares <2 keywords with today's news")
      if outro_hl_2b in ("YOUR VOICE MATTERS", "WHAT'S YOUR TAKE?", "JOIN THE DEBATE", "VOTE IN COMMENTS"):
        ground_issues.append(f"`outro_beat.screen_headline` used banned generic label `{outro_hl_2b}`")
      if not (bt_toks_2b & today_news_tokens):
        ground_issues.append(f"`bulletin_title` (`{d.get('bulletin_title', '')}`) does not name today's news subjects")
      outro_chips = [str(c).strip().upper() for c in (outro_b.get("screen_bullets") or []) if str(c).strip()]
      has_ab_outro = len(outro_chips) >= 2 and outro_chips[0].startswith("A:") and outro_chips[1].startswith("B:")
      if not has_ab_outro:
        ground_issues.append("`outro_beat.screen_bullets` missing 2 concrete `A:` / `B:` stance chips")
      if re.search(r"\b(vote\s+in\s+(?:our\s+|the\s+)?comments|drop\s+a\s+comment|cast\s+your\s+vote\s+in)\b", outro_txt, re.I):
        ground_issues.append("`outro_beat` used banned engagement bait ('vote in comments' / 'drop a comment')")
      if ground_issues:
        outro_checks_2b[0] += 1
        rep.add_defect(
            gate="OUTRO_GROUNDING", exact_path="bulletin_title / your_voice_debate_cta / outro_beat",
            offending_value="; ".join(ground_issues),
            why_it_failed="; ".join(ground_issues) + ".",
            how_to_fix=(
                f"Anchor `bulletin_title`, `your_voice_debate_cta`, and `outro_beat` (non-generic `screen_headline` + "
                f"`screen_bullets: ['A: ...', 'B: ...']`, zero comment-bait) directly to TODAY's Story #1 (`{lead_slug_ref}`)."
            ),
            severity=18, category="CREATIVE",
        )
      else:
        rep.passing_sections.append("bulletin_title & outro_beat")

      for ti_o, t_o in enumerate(outro_turns_2b):
        spk_o = str(t_o.get("speaker") or "").strip().upper()
        if spk_o not in ("ANANYA", "MEERA"):
          rep.add_defect(
              gate="CAST_PURITY", exact_path=f"outro_beat.dialogue_turns[{ti_o}]", offending_value=spk_o,
              why_it_failed=f"News outro used unauthorized speaker `{spk_o}`.",
              how_to_fix="Use strictly `MEERA` and `ANANYA` (`voice_accent: 'INDIA'`) in News outro_beat.",
              severity=18, category="STRUCTURAL",
          )

      repeats = find_evergreen_repeats(d, edition_slot=edition_slot)
      if repeats:
        repeat_checks_2b[0] += 1
        rep.add_defect(
            gate="ANTI_REPEAT", exact_path="utility_segments", offending_value=str(repeats),
            why_it_failed=f"Reused banned/recently aired item(s): {repeats}.",
            how_to_fix=f"Replace {repeats} across headlines, chips, bullets, and dialogue with completely fresh unbanned items from Turn 1.",
            severity=16, category="CREATIVE",
            story_rank=(u_seg_ranks[1] if len(u_seg_ranks) >= 2 else None),
        )

      if edition_slot == "MORNING" and u_segs:
        astro_seg = u_segs[0]
        missing = find_missing_rashis([astro_seg])
        b1_words = 0
        if astro_seg.get("beats"):
          b1 = astro_seg["beats"][0]
          b1_txt = " ".join(str(t.get("line", "")) for t in (b1.get("dialogue_turns") or [])) or str(b1.get("narration", ""))
          b1_words = len(b1_txt.split())
        if missing or b1_words < astro_b1_min_w:
          rashi_checks_2b[0] += 1
          rep.add_defect(
              gate="RASHIFAL_12", exact_path="utility_segments[0].beats (ASTROLOGY)",
              offending_value=f"missing={missing}, beat1_words={b1_words} (<{astro_b1_min_w}w)",
              why_it_failed=f"Morning Rashifal check failed: missing={missing}, Beat 1 words={b1_words}w (need >={astro_b1_min_w}w).",
              how_to_fix=(
                  f"Speak ALL 12 Rashis (Mesh, Brisha, Mithun, Karkat, Singha, Kanya, Tula, Vrishchik, Dhanu, Makar, Kumbha, Meen) "
                  f"with 3-4 concrete lines per sign across the 4 Astrology beats, ensuring Beat 1 alone is >={astro_b1_min_w} words."
              ),
              severity=28, category="STRUCTURAL", story_rank=u_seg_ranks[0],
          )

      all_util_beats = [b_u for seg_u in u_segs for b_u in (seg_u.get("beats") or [])]
      util_words_tot = sum(
          len((" ".join(str(t.get("line", "")) for t in (b_u.get("dialogue_turns") or [])) or str(b_u.get("narration", ""))).split())
          for b_u in all_util_beats
      )
      if util_words_tot < min_util_w_2b:
        beat_cnt_checks_2b[0] += 1
        gap_u = min_util_w_2b - util_words_tot
        rep.add_defect(
            gate="WORD_FLOOR", exact_path="utility_segments[].beats[].dialogue_turns",
            offending_value=f"{util_words_tot}w < {min_util_w_2b}w (target={u_target_w}w)",
            why_it_failed=f"Utility segments total {util_words_tot}w, which is {gap_u}w below the {min_util_w_2b}w floor.",
            how_to_fix=f"Keep passing utility beats intact and expand the shortest beats by +{gap_u + 30} concrete spoken words grounded in Turn 1 (sync `narration`).",
            severity=min(22, max(4, gap_u // 5 + 3)), category="CREATIVE",
        )

      _dangling_hl_2b = re.compile(r"\b(?:IN|OF|TO|FOR|WITH|ON|AT|BY|FROM|THE|A|AN|AND|OR|BUT)\s*$", re.I)
      _dangling_ln_2b = re.compile(r"(?:\b(?:the|a|an|of|and|or|but|from|into|that|which)|(?<!on\s)\btrack)\s*[.!?]?$", re.I)
      _empty_ag_2b = re.compile(r"^(?:(?:exactly|so\s+true|absolutely|indeed)(?:[,.\s!—-]+|$)|true[,!—-]+)", re.I)
      _lead_strip_2b = re.compile(
          r"^\s*(?:exactly|so\s+true|absolutely|indeed|true)\b[\s,.!…\-–—]*(?:(?:and|but|that'?s|which\s+is)\s+)?",
          re.I,
      )
      for su_i, seg_u in enumerate(u_segs):
        rk_u = int(u_seg_ranks[su_i]) if su_i < len(u_seg_ranks) else (su_i + 1)
        for bu_i, b_u in enumerate(seg_u.get("beats") or []):
          b_u_path = f"utility_segments[{su_i}].beats[{bu_i}]"
          hl_u = str(b_u.get("screen_headline") or "").strip()
          if len(hl_u.split()) >= 2 and _dangling_hl_2b.search(hl_u.strip(" .—–-")):
            beat_cnt_checks_2b[0] += 1
            rep.add_defect(
                gate="TITLE_HOOK", exact_path=f"{b_u_path}.screen_headline",
                offending_value=hl_u,
                why_it_failed=f"Utility headline `{hl_u}` ends on a dangling preposition/article.",
                how_to_fix=f"Rewrite ONLY `{b_u_path}.screen_headline` as a complete 2-5 word hook.",
                severity=12, category="CREATIVE", story_rank=rk_u,
            )
          turns_u = b_u.get("dialogue_turns") or []
          if len(turns_u) < 2:
            rep.add_defect(
                gate="DIALOGUE_DEPTH", exact_path=f"{b_u_path}.dialogue_turns",
                offending_value=f"{len(turns_u)} turn(s)",
                why_it_failed=f"Utility beat `{b_u_path}` has <2 dialogue_turns.",
                how_to_fix=f"Give `{b_u_path}.dialogue_turns` at least 2-4 alternating ANANYA/MEERA turns matching `beat_budgets`.",
                severity=16, category="STRUCTURAL", story_rank=rk_u,
            )
          for ti_u, t_u in enumerate(turns_u):
            spk_u = str(t_u.get("speaker") or "").strip().upper()
            acc_u = str(t_u.get("voice_accent") or "INDIA").strip().upper()
            if spk_u not in ("ANANYA", "MEERA") or acc_u != "INDIA":
              rep.add_defect(
                  gate="CAST_PURITY", exact_path=f"{b_u_path}.dialogue_turns[{ti_u}]",
                  offending_value=f"{spk_u}/{acc_u}",
                  why_it_failed=f"News utility used unauthorized speaker/accent (`{spk_u}`/`{acc_u}`).",
                  how_to_fix="Use strictly `ANANYA` and `MEERA` (`voice_accent: 'INDIA'`) across all Morning/Evening utility beats.",
                  severity=18, category="STRUCTURAL", story_rank=rk_u,
              )
            ln_u = str(t_u.get("line") or "").strip()
            if ln_u and _empty_ag_2b.match(ln_u):
              cl_u = _lead_strip_2b.sub("", ln_u).strip()
              if len(cl_u.split()) >= 6:
                t_u["line"] = cl_u[0].upper() + cl_u[1:]
                ln_u = t_u["line"]
              else:
                rep.add_defect(
                    gate="FILLER_OPENER", exact_path=f"{b_u_path}.dialogue_turns[{ti_u}].line",
                    offending_value=ln_u[:45],
                    why_it_failed=f"Turn opened with banned filler `{ln_u[:30]}`.",
                    how_to_fix=f"Start `{b_u_path}.dialogue_turns[{ti_u}].line` directly with a fact, contrast, or question.",
                    severity=10, category="CREATIVE", story_rank=rk_u,
                )
            if ln_u and _dangling_ln_2b.search(ln_u):
              rep.add_defect(
                  gate="TRUNCATED_LINE", exact_path=f"{b_u_path}.dialogue_turns[{ti_u}].line",
                  offending_value=ln_u[-45:],
                  why_it_failed=f"Utility line ended on a dangling incomplete word (`{ln_u[-35:]}`).",
                  how_to_fix=f"Complete `{b_u_path}.dialogue_turns[{ti_u}].line` with a full closing word and punctuation.",
                  severity=15, category="STRUCTURAL", story_rank=rk_u,
              )
            if ln_u and re.search(r"\b(running\s+out\s+of\s+time|out\s+of\s+time|no\s+time\s+left|before\s+we\s+go)\b", ln_u, re.I):
              rep.add_defect(
                  gate="EARLY_SIGNOFF", exact_path=f"{b_u_path}.dialogue_turns[{ti_u}].line",
                  offending_value=ln_u[:65],
                  why_it_failed="Used banned rush-off phrase ('before we go' / 'out of time') inside utility beat.",
                  how_to_fix=f"Remove rush-off wording from `{b_u_path}.dialogue_turns[{ti_u}].line`.",
                  severity=12, category="CREATIVE", story_rank=rk_u,
              )

      # Weather Sync (Morning Seg #10 Beat 0 | Evening Seg #7 Beat 0)
      w_seg_idx = 1 if len(u_segs) >= 2 else 0
      w_seg = u_segs[w_seg_idx] if u_segs else None
      w_rk = u_seg_ranks[w_seg_idx] if w_seg_idx < len(u_seg_ranks) else None
      if w_seg and (w_seg.get("beats") or []):
        wb0 = w_seg["beats"][0]
        w_spoken = " ".join(str(t.get("line", "")) for t in (wb0.get("dialogue_turns") or [])) or str(wb0.get("narration", ""))
        w_low = w_spoken.lower()
        missing_kol = [z for z in ("alipore", "dum dum", "salt lake", "behala") if z not in w_low]
        temp_mentions = re.findall(
            r"\b\d+(?:\.\d+)?(?=\s*(?:°|degree|celsius|\bc\b|(?:to|and|-|–)\s*\d+(?:\.\d+)?\s*(?:°|degree|celsius|\bc\b)))",
            w_low,
        )
        if missing_kol or len(temp_mentions) < 2:
          weather_checks_2b[0] += 1
          rep.add_defect(
              gate="WEATHER_ZONES", exact_path=f"utility_segments[{w_seg_idx}].beats[0] (WEATHER)",
              offending_value=f"missing_zones={missing_kol}, temp_mentions={len(temp_mentions)}",
              why_it_failed=f"Weather Beat 1 missed Kolkata zone(s) {missing_kol} or had <2 numeric °C/degree temperatures ({len(temp_mentions)}).",
              how_to_fix="Explicitly speak ALL 4 Kolkata zones (Alipore, Dum Dum, Salt Lake, Behala) AND at least 2 numeric temperatures written with '°C' or 'degrees' (e.g. '18.3°C', '27.1 degrees') from Turn 1's `LIVE GROUNDING DATA`.",
              severity=25, category="STRUCTURAL", story_rank=w_rk,
          )
        # Evening Seg #7 Beat 3 (Tomorrow's Watchlist) must NOT sign off prematurely
        if edition_slot == "EVENING" and len(w_seg.get("beats") or []) >= 3:
          wb2 = w_seg["beats"][2]
          w2_sp = " ".join(str(t.get("line", "")) for t in (wb2.get("dialogue_turns") or [])) or str(wb2.get("narration", ""))
          m_gn = re.search(r"\b(rest\s+up\s+well|good\s+night|see\s+you\s+tomorrow\s+morning)\b", w2_sp, re.I)
          if m_gn:
            rep.add_defect(
                gate="EARLY_SIGNOFF", exact_path=f"utility_segments[{w_seg_idx}].beats[2]",
                offending_value=m_gn.group(0),
                why_it_failed=f"Evening Watchlist beat used premature sign-off `{m_gn.group(0)}` before `outro_beat`.",
                how_to_fix="Remove sign-off phrasing from Seg #7 Beat 3 and hand smoothly into the `outro_beat` debate.",
                severity=12, category="CREATIVE", story_rank=w_rk,
            )

      # Resilient Bullion & Markets Sync (Morning: inside utility_segments[1] | Evening: inside utility_segments[0])
      fin_seg_idx = 1 if edition_slot == "MORNING" else 0
      fin_seg = u_segs[fin_seg_idx] if len(u_segs) > fin_seg_idx else None
      fin_rk = u_seg_ranks[fin_seg_idx] if fin_seg_idx < len(u_seg_ranks) else None
      fin_beats = (fin_seg.get("beats") or []) if fin_seg else []

      def _beat_text_low(bt_obj: dict) -> str:
        return (" ".join(str(t.get("line", "")) for t in (bt_obj.get("dialogue_turns") or [])) or str(bt_obj.get("narration", ""))).lower()

      bull_live = live_grounding_data.get("bullion_rates_inr") or live_grounding_data.get("bullion_prices_inr") or {}
      if bull_live.get("gold_24k_10g_inr_est") and fin_beats:
        def_bul_idx = 1 if len(fin_beats) > 1 else 0
        bul_idx = next(
            (i for i, b in enumerate(fin_beats) if "BULLION" in str(b.get("beat_region") or "").upper()),
            def_bul_idx,
        )
        bul_miss = [m for m in ("gold", "silver", "platinum", "diamond") if m not in _beat_text_low(fin_beats[bul_idx])]
        if bul_miss:
          best_bul_i, best_bul_miss = bul_idx, bul_miss
          for i_b, b_cand in enumerate(fin_beats):
            m_cand = [m for m in ("gold", "silver", "platinum", "diamond") if m not in _beat_text_low(b_cand)]
            if len(m_cand) < len(best_bul_miss):
              best_bul_i, best_bul_miss = i_b, m_cand
          bul_idx, bul_miss = best_bul_i, best_bul_miss
        if bul_miss:
          weather_checks_2b[0] += 1
          rep.add_defect(
              gate="BULLION_SYNC", exact_path=f"utility_segments[{fin_seg_idx}].beats[{bul_idx}] (BULLION)",
              offending_value=f"missing_metals={bul_miss}",
              why_it_failed=f"Bullion beat (beats[{bul_idx}]) did not speak required metal(s): {bul_miss}.",
              how_to_fix=f"Explicitly speak ALL 4 metals (gold, silver, platinum, diamond) with exact live Kolkata rates from Turn 1 inside `utility_segments[{fin_seg_idx}].beats[{bul_idx}]`.",
              severity=20, category="STRUCTURAL", story_rank=fin_rk,
          )

      nse_live = live_grounding_data.get("nse_gainers_losers") or live_grounding_data.get("market_closing_summary") or {}
      if (nse_live.get("indices") or {}).get("NIFTY_50", {}).get("price") and fin_beats:
        def_mkt_idx = (len(fin_beats) - 1) if edition_slot == "MORNING" else 0
        mkt_idx = next(
            (i for i, b in enumerate(fin_beats) if "MARKET" in str(b.get("beat_region") or "").upper()),
            def_mkt_idx,
        )
        _sym_aliases = {
            "LT": ("lt", "larsen", "l&t", "l and t"), "INFY": ("infy", "infosys"), "TCS": ("tcs", "tata consultancy"),
            "HDFCBANK": ("hdfcbank", "hdfc"), "ICICIBANK": ("icicibank", "icici"), "SBIN": ("sbin", "sbi", "state bank"),
            "AXISBANK": ("axisbank", "axis"), "KOTAKBANK": ("kotakbank", "kotak"), "SUNPHARMA": ("sunpharma", "sun pharma"),
            "BAJFINANCE": ("bajfinance", "bajaj"), "BHARTIARTL": ("bhartiartl", "airtel", "bharti"),
            "TATAMOTORS": ("tatamotors", "tata motors"), "ADANIENT": ("adanient", "adani"), "RELIANCE": ("reliance",),
            "ITC": ("itc",), "MARUTI": ("maruti",), "NTPC": ("ntpc",), "ONGC": ("ongc",), "TITAN": ("titan",), "WIPRO": ("wipro",),
        }
        buys_l = nse_live.get("buy_recommendations") or []
        avoids_l = nse_live.get("sell_avoid_recommendations") or []

        def _missing_mkt_items(bt_low: str) -> List[str]:
          miss_m: List[str] = []
          if "nifty" not in bt_low:
            miss_m.append("Nifty")
          if buys_l:
            b_sym = str(buys_l[0]["symbol"]).upper()
            if not any(al in bt_low for al in _sym_aliases.get(b_sym, (b_sym.lower(),))):
              miss_m.append(f"Buy #1 ({b_sym})")
          if avoids_l:
            a_sym = str(avoids_l[0]["symbol"]).upper()
            if not any(al in bt_low for al in _sym_aliases.get(a_sym, (a_sym.lower(),))):
              miss_m.append(f"Avoid #1 ({a_sym})")
          return miss_m

        miss_mkt = _missing_mkt_items(_beat_text_low(fin_beats[mkt_idx]))
        if miss_mkt:
          best_mkt_i, best_mkt_miss = mkt_idx, miss_mkt
          for i_m, m_cand in enumerate(fin_beats):
            mm_cand = _missing_mkt_items(_beat_text_low(m_cand))
            if len(mm_cand) < len(best_mkt_miss):
              best_mkt_i, best_mkt_miss = i_m, mm_cand
          mkt_idx, miss_mkt = best_mkt_i, best_mkt_miss
        if miss_mkt:
          weather_checks_2b[0] += 1
          rep.add_defect(
              gate="MARKETS_SYNC", exact_path=f"utility_segments[{fin_seg_idx}].beats[{mkt_idx}] (MARKETS)",
              offending_value=", ".join(miss_mkt),
              why_it_failed=f"Markets beat (beats[{mkt_idx}]) omitted required live callout(s): {', '.join(miss_mkt)}.",
              how_to_fix=f"Explicitly speak {', '.join(miss_mkt)} with exact live price/zone/target from Turn 1's `LIVE GROUNDING DATA` inside `utility_segments[{fin_seg_idx}].beats[{mkt_idx}]`.",
              severity=22, category="STRUCTURAL", story_rank=fin_rk,
          )

      for su_i in range(min(len(u_segs), len(u_seg_ranks))):
        rk_u = int(u_seg_ranks[su_i])
        if rk_u not in rep.segment_defect_ranks:
          rep.passing_sections.append(f"Utility Segment story_rank={rk_u}")

      if not rep.passed:
        print(
            f"[Step 2 | Audit 2B] score={rep.fitness_score}/100 | {len(rep.defects)} defect(s): "
            f"{[(x['gate'], x['exact_path'], x['offending_value'][:60]) for x in rep.defects]}",
            flush=True,
        )
      return rep

    _nse_g = live_grounding_data.get("nse_gainers_losers") or live_grounding_data.get("market_closing_summary") or {}
    _buys_g = _nse_g.get("buy_recommendations") or []
    _avds_g = _nse_g.get("sell_avoid_recommendations") or []
    _buy0 = str(_buys_g[0].get("symbol", "")) if _buys_g else ""
    _avd0 = str(_avds_g[0].get("symbol", "")) if _avds_g else ""
    gate_2b_block = (
        f"\n### HARD VALIDATION GATES — CALL 2B UTILITIES & PACKAGING (FROM MASTER_SHOW_PLAN — AUTO-REJECTED IF ANY RULE FAILS):\n"
        f"1. **Structure, Word Floor & Hygiene (`segment_ranks: {u_seg_ranks}`):**\n"
        f"   - Return `intro_beat` + **2 `utility_segments`** with **>={req_beats_2b[0]} beats** in Segment #{u_seg_ranks[0]} and **>={req_beats_2b[1]} beats** in Segment #{u_seg_ranks[1]}.\n"
        f"   - Total spoken words across all utility beats MUST be **>={min_util_w_2b} words** (target **{u_target_w}w**, ceiling **{u_max_w}w**).\n"
        f"   - ZERO bracket placeholders (`[Full Name...]`, `[Exact ...]`, `[Use verified ...]`), ZERO Bengali script, and ZERO repeated evergreen dishes/getaways from the banned list.\n"
        f"   - NO utility `screen_headline` (>=2 words) may end on `IN, OF, TO, FOR, WITH, ON, AT, BY, FROM, THE, A, AN, AND, OR, BUT`.\n"
        f"2. **Outro Grounding Gate:**\n"
        f"   - `your_voice_debate_cta` MUST share **>=1 keyword** with TODAY's actual news stories, and combined `your_voice_debate_cta` + `outro_beat` MUST share **>=2 keywords** with TODAY's news (never copy generic examples); aim for **{outro_plan['target_words']}w** ({outro_plan['min_words']}–{outro_plan['max_words']}w).\n"
        f"3. **Live Domain Sync Checklists (MUST Be Spoken Aloud):**\n"
        + (
            f"   - **Morning Rashifal:** Speak ALL **12 Rashis** (`Mesh/Aries`, `Brisha/Taurus`, `Mithun/Gemini`, `Karkat/Cancer`, `Singha/Leo`, `Kanya/Virgo`, "
            f"`Tula/Libra`, `Vrishchik/Scorpio`, `Dhanu/Sagittarius`, `Makar/Capricorn`, `Kumbha/Aquarius`, `Meen/Pisces`) with real per-sign predictions "
            f"(NO bare comma-separated sign lists), **>=72 Rashifal words total**, AND **Rashifal Beat 1 alone >={astro_b1_min_w} words**.\n"
            if edition_slot == "MORNING"
            else ""
        )
        + "   - **Kolkata Weather (Weather Beat 1):** Speak ALL 4 Kolkata zones (**Alipore, Dum Dum, Salt Lake, Behala**) AND at least **2 numeric temperatures** written with `°` or `degree`.\n"
        + "   - **Bullion Beat:** Explicitly speak ALL 4 metals (**gold, silver, platinum, diamond**).\n"
        + f"   - **Markets Beat:** Explicitly speak **Nifty**"
        + (f", **{_buy0}** (or its full company name for Buy)" if _buy0 else "")
        + (f", and **{_avd0}** (or its full company name for Avoid)" if _avd0 else "")
        + ".\n"
    )
    util_res = call_gemini_structured(
        keys=keys,
        prompt=call2b_prompt + gate_2b_block,
        schema_cls=UtilityAndPackagingBatch,
        validator_fn=_validate_2b,
        stage_label="Gemini Call 2B - Utility & Packaging",
        temperature=0.48,
    )
    if util_res.get("deep_utility_analyses"):
      deep_research_dossier["utility_analyses"] = util_res["deep_utility_analyses"]
      with open(DOSSIER_JSON, "w", encoding="utf-8") as df:
        json.dump(deep_research_dossier, df, indent=2, ensure_ascii=False)
    package_data = {
        "bulletin_title": util_res["bulletin_title"],
        "lead_boom_catchphrase": util_res["lead_boom_catchphrase"],
        "lead_teaser_summary": util_res["lead_teaser_summary"],
        "your_voice_debate_cta": util_res["your_voice_debate_cta"],
        "social_caption": util_res["social_caption"],
        "intro_beat": util_res["intro_beat"],
        "top_stories": deep_news_list + list(util_res["utility_segments"]),
        "outro_beat": util_res["outro_beat"],
        "held_for_tomorrow_achievement": "",
        "ticker_items": slate_data.get("ticker_items", []),
    }
  else:
    for b_idx_d, brief in enumerate(slate_data["top_5_stories"], start=1):
      snippets = [
          f"{doc.get('source', '')}: {doc.get('headline', '')} — {doc.get('full_article_text', '')[:500]}"
          for doc in (brief.get("full_articles_dossier") or [])[:3]
      ]
      deep_research_dossier["stories"][str(b_idx_d)] = {
          "category_slug": brief.get("category_slug", ""),
          "region": brief.get("region", ""),
          "interrogation_qa": interrogation_by_rank.get(b_idx_d, {}),
          "studied_research_brief": {
              "exact_place_time_scale": brief.get("flashpoint_summary", ""),
              "hidden_friction_and_backstory": brief.get("untold_backstory_and_debate", ""),
              "verified_key_numbers": brief.get("key_metrics_or_facts", []),
              "source_excerpts": snippets,
          },
      }
    os.makedirs(os.path.dirname(DOSSIER_JSON), exist_ok=True)
    with open(DOSSIER_JSON, "w", encoding="utf-8") as df:
      json.dump(deep_research_dossier, df, indent=2, ensure_ascii=False)

    # Keep full unshortened articles for Hard News, but cap show source briefs so 40k+ chars never crowd out segment structure
    compact_show_briefs = []
    for br in slate_data["top_5_stories"]:
      br_copy = {k: v for k, v in br.items() if k != "full_articles_dossier"}
      all_docs = br.get("full_articles_dossier") or []
      primary_docs = [d for d in all_docs if not str(d.get("angle") or "").startswith(("CROSS_FIELD_", "RESEARCH_BACKFILL"))][:2]
      cross_docs = [d for d in all_docs if str(d.get("angle") or "").startswith(("CROSS_FIELD_", "RESEARCH_BACKFILL"))][:3]
      br_copy["source_excerpts"] = [
          {
              "angle": doc.get("angle", "MAIN"),
              "source": doc.get("source", ""),
              "headline": doc.get("headline", ""),
              "excerpt": str(doc.get("full_article_text") or "")[:2200],
          }
          for doc in (primary_docs + cross_docs)
      ]
      compact_show_briefs.append(br_copy)

    split_n = 4 if edition_slot == "PINK_BULLETIN" else 3
    second_n = expected_segments - split_n
    if edition_slot == "PINK_BULLETIN":
      bty_sub, bty_excl = resolve_pink_beauty_subtopic(live_grounding_data.get("todays_bone_blueprint") or {})
      ex_part1 = [
          format_section_examples("step2_pink_bulletin", "BEAUTY_WEATHER", seed=f"{edition_id}:BEAUTY_WEATHER", state=ex_state, subtopic_filter=bty_sub, exclude_subtopics=bty_excl),
          *[format_section_examples("step2_pink_bulletin", sk, seed=f"{edition_id}:{sk}", state=ex_state) for sk in ("FASHION", "BEAUTY_GLOBAL", "LADIES_GYM")],
      ]
      ex_part2 = [
          format_section_examples("step2_pink_bulletin", sk, seed=f"{edition_id}:{sk}", state=ex_state)
          for sk in ("EATING_HABITS", "SELFIE", "OTT_CINEMA_PINK", "ANIME_PINK", "WOMEN_WINS", "OUTRO_PINK")
      ]
    else:
      ex_part1 = [
          format_section_examples("step2_owls_box", ok, seed=f"{edition_id}:{ok}", state=ex_state)
          for ok in ("OTT_CINEMA_OWLS", "ANIME_OWLS", "SPORTS_OWLS")
      ]
      ex_part2 = [
          format_section_examples("step2_owls_box", ok, seed=f"{edition_id}:{ok}", state=ex_state)
          for ok in ("WEATHER_WILDCARD_OWLS", "REMEDY_OWLS", "OUTRO_OWLS")
      ]

    intimate_skeleton_law = (
        f"""
### SKELETON FIRST -> MEAT SECOND — COMFORTING, INTIMATE 2-SISTER SAFE SPACE FOR GIRLS (NON-NEGOTIABLE FOR PINK BULLETIN!):
- **LIVING SISTERLY STORYLINE (`todays_story_situation`):** Strictly 2 sisters—Nandini (`Didi`, ~35) and Sohini (20s)—creating a **deeply intimate, girlish, whispered-pillow-talk refuge for girls** sitting close on their Kolkata bed or mirror dresser, fixing each other's hair, trying on jhumkas and sarees from Ma's almirah, giggling over mirror checks, bloating, bad hair days, crushes, compliments, and private kitchen/body/grooming secrets (*"Come close, shona, let me fix your aanchal..."*, *"Promise you won't tell Ma?"*, *"Honestly Didi, touch my cheek—it feels so soft!"*, *"Don't overthink it, you're going to turn heads tonight..."*). Keep every beat warmly girlish, tender, playful, and emotionally close—NEVER dry or instructional!
- **ZERO NEWS-BULLETIN LANGUAGE (INSTANT REJECT!):** You are NOT news anchors! NEVER speak or write on cards: `"statutory rights"`, `"judicial review"`, `"bureaucratic"`, `"divorce decree"`, `"portfolio career"`, `"systemic barriers"`, `"acquisition deal"`, `"d-limonene"`, `"active agent"`, or `"official observations"`. Speak with genuine comforting sisterly intimacy in everyday home English!
- **STRICT 1-TO-1 SKELETON LOCK (ZERO DUPLICATE TOPICS!):** Each segment `#1..#8` MUST stick strictly to its locked `bone_categories` slot and its own assigned brief—NEVER repeat the same dish, person, or story across two segments, NEVER put court/crime/corporate M&A in any segment, and ALWAYS name real film/series/anime titles in Segment #7 (NEVER `"Streaming Hits"` / `"Various"`)!
- **OUTRO POLL MATCH:** `your_voice_debate_cta` and `outro_beat.screen_bullets` (`A:` / `B:`) MUST reference an actual segment spoken in TODAY'S show!
"""
        if edition_slot == "PINK_BULLETIN"
        else """
### SKELETON FIRST -> MEAT SECOND — INTIMATE & FRIENDLY SHARED HOSTEL-ROOM UNWIND (5 KINDERGARTEN BEST FRIENDS!):
- **LIVING HOSTEL-ROOM STORYLINE (`todays_story_situation`):** Shreya, Koel, Mohua, Riya, and Puja are **4 to 5 childhood best friends since kindergarten days living together in the same shared hostel room**—**intimate and friendly** late-night Bengali hostel *adda* from pushed-together beds! Keep close, unguarded, playful cross-talk flowing across 4–5 voices every slide—jumping in mid-thought, finishing each other's sentences, sharing candid hostel secrets, teasing old school habits, fighting over the kettle snack, and piling onto hot takes (*"Oh please, you cried at that ending too!"*, *"Pass the muri before Koel finishes the bowl!"*, *"Let Riya speak—no actually she's totally wrong!"*) with zero stiff polite turn-taking or monologues, easing gently into cozy whispered sleepy chatter on Segment #6 & Outro.
- **ZERO NEWS-BULLETIN OR STRESSFUL LANGUAGE:** Keep the room intimate, friendly, and relaxing—NEVER sound like studio anchors or aggressive debaters; ban corporate/legal/court/political vocabulary completely.
- **STRICT 1-TO-1 SKELETON LOCK:** Each segment `#1..#6` MUST stick strictly to its locked `bone_categories` slot and its own assigned brief with ZERO repeated topics across segments and EXACT named real titles on Cinema/Anime/OTT!
"""
    )

    shared_show_rules = f"""
{intimate_skeleton_law}
{special_instructions}
{evergreen_block}
{RETENTION_3S_20S_60S_RULE}
{BENGALI_MOULD_AND_WEIGHTING_RULE}
{ORIGINAL_SYNTHESIS_RESEARCH_RULE}
{EXPRESSIVE_PUNCTUATION_RULE}
{SCROLL_STOP_TITLE_RULE}
{RAW_PSYCHOLOGICAL_DESIRE_ENGINE}
{EDITORIAL_CALIBRATION_RULE}
{METRIC_DELTA_AND_DUAL_LENS_RULE}
{DEEP_ANALYSIS_AND_ZERO_TRUNCATION_RULE}

### AFFECTIONATE DEBATE, WARM VOICE ACTING, MINI-REEL EXPANSION & CARD RULES (WI-207):
- **AFFECTIONATE SISTERLY / HOSTEL DEBATE (WARMTH FIRST — BAN COLD LECTURING & EMPTY AGREEMENTS!):**
  - Real sisters and childhood hostel besties DO NOT nod mechanically (`"Exactly."`, `"So true."`) or hand out identical `9.2 / 9.5 / 9.6` scores—yet they NEVER bicker harshly or lecture like textbooks!
  - Inside **EVERY mini-reel segment**, weave **at least 1 warm, affectionate disagreement, gentle reality check, or playful tease** (*"Okay Didi, let's be honest—does that really survive Kolkata humidity?"*, *"9.5 out of 10? Seriously?! You only loved that cliffhanger!"*, *"You're really defending a ₹400 kettle hack against Ma's slow-cooked saag?"*).
  - On **Pink Bulletin**, keep every clinical/dermal/nutrition caution deeply tender, comforting, and sisterly; on **Owl's Box**, keep every `/10` debate, sports call, and midnight curiosity full of relaxed kindergarten-friends warmth tapering softly into bedside calm from Segment #6 onward!
  - **EXECUTE ±25% (62/38) LEAN IN DIALOGUE:** Before scripting each segment, lock `editorial_lean`, `lean_target`, and `closing_frame` in `deep_segment_analyses`. On `SUPPORT_PLUS_25` (homemade kitchen/remedy/workout solutions & everything Bengali), address any quick doubt early and let the homemade Bengali craft own the warm closing takeaway; on `SKEPTICAL_MINUS_25` (plastic, synthetic/chemical-heavy commercial hype, or Pakistani/Bangladeshi imports/media hype), state the hype first and let sharp playful Kolkata skepticism own the closing word!
- **WARM DYNAMIC VOICE ACTING & VOCAL REACTIONS (NO FLAT MONOTONE, NO HARSH SHOUTING!):**
  - Shift `emotion` naturally across turns (`COZY_INTIMATE` -> `PLAYFUL_TEASING` -> `EMPATHETIC_SOFT` -> `PROUD_TRIUMPHANT`) matched cleanly to the room's intimacy.
  - Use warm conversational Edge-TTS prosody: **`"-7%"` to `"+5%"` rate / `"-5Hz"` to `"+4Hz"` pitch on Pink Bulletin**; **`"-6%"` to `"+6%"` on Owl's Box #1–#5 tapering to `"-8%"` to `"-2%"` on Segment #6 & Outro**.
  - Use `vocal_react` (`SOFT_CHUCKLE`, `SURPRISE_GASP`, or `WARM_SIGH`) on **at least 1 warm reaction turn per beat**.
- **STRICT SEGMENT-TO-SLOT ISOLATION (NEVER SHIFT REMEDY INTO WEATHER OR TECH INTO REMEDY!):**
  - On **Owl's Box**: Segment #4 Beat 1 = Live Weather (speak ALL 4 Kolkata zones with exact °C temps!), Beat 2+ = Tech/Money Wildcard; Segment #5 = Midnight Curiosity/Pop Culture; **Segment #6 Beat 1 = Bedtime Remedy ONLY (zero apps/tech!)**, **Segment #6 Beats 2–3 = Tomorrow's Spacious 12-Rashi Sneak Peek** (give a real 10–14 word prediction for **every single one of the 12 signs** across 1–2 calm slides—NEVER rush or list bare names and NEVER say `"gender neutral"`!).
- **FULL MINI-REEL EXPANSION (PLANNED SHOW: ~{plan_meta.get('planned_total_minutes', '?')} MIN / {plan_meta.get('target_total_words', '?')}w FROM `MASTER_SHOW_PLAN`):** Strictly obey the injected `BATCH_PLAN` (`segment_ranks`, `target_words`, `min_words`, `max_words`) and each pillar's exact `planned_slides`, `target_words`, `min_words`, `max_words`, and per-slide `slide_budgets` from `MASTER_SHOW_PLAN` below (**at least 2 slides on EVERY pillar**, up to `5` slides)! Ban empty agreement openers like `"Exactly."` / `"True, and..."`, weave **2 distinct rehooks per pillar + a smooth #8 bridge into the next mini-reel**, synced `narration`, situational `sfx_cue`, **2–3 warm plain `card_takeaways`** (4–7 words each), and **STRICTLY 0, 2, or 4 `visual_stats`** rows (NEVER 1 or 3, and NEVER repeat the `/10` score inside `VERDICT:`!).
- **STRICTLY BANNED PHRASES & CHIPS:** NEVER say or print *"Welcome to..."*, *"long time no see"*, *"Before we go..."*, *"gender neutral"*, *"NO GENDER FILTERS"*, *"VOTE IN COMMENTS"*, *"Before we wrap up..."*, *"Thank you for joining us..."*, *"drop a comment below"*, or *"over chai"*.
- **NEVER COPY `bone_categories` INTO `screen_headline`:** Rewrite EVERY beat's `screen_headline` into a blunt 2–5 word scroll-stopping hook (ZERO dry `X & Y` or `<Title> On Netflix` labels!). Proofread every word and proper noun verbatim from `SOURCE BRIEFS`.
{global_ex_rules}
"""

    bone_cat_indexed = [
        (str(v).strip().lower(), normalize_tokens(str(v).strip()))
        for v in ((live_grounding_data.get("todays_bone_blueprint") or {}).get("bone_categories") or {}).values()
        if str(v).strip()
    ]
    dry_show_platform_re = re.compile(
        r"\bON\s+(?:NETFLIX|PRIME(?:\s+VIDEO)?|HOICHOI|JIOHOTSTAR|HOTSTAR|SONYLIV|ZEE5|CRUNCHYROLL|YOUTUBE)\s*$",
        re.I,
    )
    dry_show_textbook_re = re.compile(
        r"\b(?:COMFORT\s+IN\s+WINTER|ALL-DAY\s+COMFORT|NATURAL\s+LIGHTING|VEGETARIAN\s+DINNER|"
        r"SKINCARE\s+TIPS|BEAUTY\s+TIPS|GYM\s+TIPS|FASHION\s+TIPS|STYLING\s+TIPS|ROUTINE\s+GUIDE)\b",
        re.I,
    )
    _ph_re_show = re.compile(r"\[(?:Full Name|Exact |Use verified)[^\]]*\]|[\u0980-\u09FF]", re.I)
    generic_ott_hl_re = re.compile(
        r"^(?:ANIME\s+HIT|OTT\s+HIT|SLEEPER\s+HIT|BINGE\s+IT|MUST\s+WATCH|\d+(?:\.\d+)?/10\s+(?:BINGE|STREAM|MUST|ANIME|WORTH))",
        re.I,
    )
    vague_speech_re = re.compile(
        r"\b(this\s+new\s+action\s+thriller\s+hit|this\s+bengali\s+thriller|this\s+quiet\s+himalayan\s+village|"
        r"this\s+hidden\s+gem\s+in\s+the\s+northeast|this\s+athlete'?s\s+story)\b",
        re.I,
    )

    def _validate_show_half(
        segs_out: list,
        need_cnt: int,
        min_w_half: int,
        counters: dict,
        check_part2_extras: bool = False,
        analyses_out: Optional[list] = None,
        outro_beat_out: Optional[dict] = None,
        expected_ranks: Optional[List[int]] = None,
    ) -> AuditReport:
      rep = AuditReport()
      exp_rks = list(expected_ranks or [])
      _slot_by_rank = (
          {1: "BEAUTY_WEATHER", 2: "FASHION", 3: "BEAUTY_GLOBAL", 4: "LADIES_GYM", 5: "EATING_HABITS", 6: "SELFIE", 7: "OTT", 8: "WOMEN_WINS"}
          if edition_slot == "PINK_BULLETIN"
          else {1: "OTT", 2: "SPORTS_OTT", 3: "CULINARY", 4: "WEATHER", 5: "WELLNESS", 6: "REMEDY"}
      )
      pink_guest_obj = live_grounding_data.get("todays_global_guest") if edition_slot == "PINK_BULLETIN" else None
      pink_guest_name = str(pink_guest_obj.get("name") or "").strip().upper() if isinstance(pink_guest_obj, dict) else ""

      # Position-lock story_rank immediately so Seg #1/#3/#4/#6/#7 gates & Protected-Segment Merge NEVER misfire
      for s_i, seg in enumerate(segs_out):
        if isinstance(seg, dict) and s_i < len(exp_rks):
          seg["story_rank"] = int(exp_rks[s_i])

      if len(segs_out) < need_cnt:
        rep.add_defect(
            gate="SEGMENT_COUNT", exact_path="segments", offending_value=f"{len(segs_out)}/{need_cnt}",
            why_it_failed=f"Returned only {len(segs_out)}/{need_cnt} segments (expected ranks {exp_rks}).",
            how_to_fix=f"Return ALL {need_cnt} segments for `segment_ranks: {exp_rks}`.",
            severity=35, category="STRUCTURAL",
        )

      if check_part2_extras:
        if not outro_beat_out:
          rep.add_defect(
              gate="OUTRO_MISSING", exact_path="outro_beat", offending_value="missing",
              why_it_failed="Final batch omitted mandatory `outro_beat`.",
              how_to_fix="Include a complete `outro_beat` matching `OUTRO_PLAN` with concrete A:/B: poll chips in `screen_bullets`.",
              severity=30, category="STRUCTURAL",
          )
        else:
          outro_issues = []
          o_turns = outro_beat_out.get("dialogue_turns") or []
          o_chips = [str(c).strip().upper() for c in (outro_beat_out.get("screen_bullets") or []) if str(c).strip()]
          o_blob = " ".join([str(outro_beat_out.get("narration") or "")] + [str(t.get("line") or "") for t in o_turns])
          if not (len(o_chips) >= 2 and o_chips[0].startswith("A:") and o_chips[1].startswith("B:")):
            outro_issues.append("missing 2 `A:` / `B:` poll chips in `outro_beat.screen_bullets`")
          if re.search(r"\b(vote\s+in\s+(?:our\s+|the\s+)?comments|drop\s+a\s+comment|cast\s+your\s+vote)\b", o_blob, re.I):
            outro_issues.append("contains banned comment-bait wording")
          if edition_slot == "OWLS_BOX" and len(o_turns) < 4:
            outro_issues.append(f"Owl's Box outro has only {len(o_turns)} turn(s) (need 4-5 hostel roommates)")
          allowed_o_spks = {"NANDINI", "SOHINI"} if edition_slot == "PINK_BULLETIN" else {"SHREYA", "KOEL", "MOHUA", "RIYA", "PUJA"}
          bad_o_spks = [str(t.get("speaker") or "").strip().upper() for t in o_turns if str(t.get("speaker") or "").strip().upper() not in allowed_o_spks]
          if bad_o_spks:
            outro_issues.append(f"unauthorized outro speaker(s) {bad_o_spks}")
          if outro_issues:
            o_turn_fix = (
                f"Populate `outro_beat.dialogue_turns` with 5 alternating `DialogueTurn` objects (`SHREYA`, `KOEL`, `MOHUA`, `RIYA`, `PUJA`, `voice_accent: 'INDIA'`, `emotion: 'COZY_INTIMATE'`) — NEVER leave `outro_beat.dialogue_turns` as `[]`! "
                if (edition_slot == "OWLS_BOX" and len(o_turns) < 4)
                else ""
            )
            rep.add_defect(
                gate="OUTRO_QUALITY", exact_path="outro_beat", offending_value="; ".join(outro_issues),
                why_it_failed=f"Outro beat failed: {'; '.join(outro_issues)}.",
                how_to_fix=f"{o_turn_fix}Fix `outro_beat` using strictly {sorted(allowed_o_spks)}, concrete `['A: ...', 'B: ...']` chips in `screen_bullets`, and zero comment-bait.",
                severity=(24 if len(o_turns) == 0 else 16), category="STRUCTURAL",
            )
          else:
            rep.passing_sections.append("outro_beat")

      if analyses_out is not None and len(analyses_out) < need_cnt:
        counters["analysis"] = counters.get("analysis", 0) + 1
        got_a_rks = [a.get("story_rank") for a in analyses_out if isinstance(a, dict)]
        rep.add_defect(
            gate="DEEP_STUDY", exact_path="deep_segment_analyses",
            offending_value=f"{len(analyses_out)}/{need_cnt} (got ranks {got_a_rks})",
            why_it_failed=f"`deep_segment_analyses` has {len(analyses_out)}/{need_cnt} entries (must have 1 complete object per segment in {exp_rks}).",
            how_to_fix=(
                f"Populate `deep_segment_analyses` with {need_cnt} COMPLETE objects (one for each `story_rank` in {exp_rks}) "
                "filling `data_and_metrics_analysis`, `news_or_trend_analysis`, `situation_and_audience_analysis`, "
                "`domain_research_and_gap_fill`, `cross_field_factors_analysis`, `expert_advice_and_who_should_avoid`, and `counter_angle_and_own_verdict`. NEVER return `[]`."
            ),
            severity=35, category="STRUCTURAL",
        )
      elif analyses_out is not None:
        rep.passing_sections.append(f"deep_segment_analyses ({len(analyses_out)}/{need_cnt})")

      for s_i, seg in enumerate(segs_out):
        rk_s = int(seg.get("story_rank") or (exp_rks[s_i] if s_i < len(exp_rks) else s_i + 1))
        m_ph_s = _ph_re_show.search(json.dumps(seg, ensure_ascii=False))
        if m_ph_s:
          rep.add_defect(
              gate="PLACEHOLDER", exact_path=f"segments[{s_i}]", offending_value=m_ph_s.group(0),
              why_it_failed=f"Segment #{rk_s} contains a literal bracket placeholder or Bengali Unicode (`{m_ph_s.group(0)}`).",
              how_to_fix=f"Replace `{m_ph_s.group(0)}` in `segments[{s_i}]` with verified English text.",
              severity=25, category="STRUCTURAL", story_rank=rk_s,
          )

      repeats = find_evergreen_repeats({"segments": segs_out}, edition_slot=edition_slot)
      if repeats:
        counters["repeat"] += 1
        for rep_item in repeats:
          rep_reg = str(rep_item[0]).strip().upper() if isinstance(rep_item, (list, tuple)) and len(rep_item) >= 1 else ""
          rep_phrase = str(rep_item[2] if isinstance(rep_item, (list, tuple)) and len(rep_item) >= 3 else rep_item)
          rep_toks = sorted(normalize_tokens(rep_phrase))
          hit_path = "segments[]"
          hit_rk = None
          for s_i, seg in enumerate(segs_out):
            rk_s = int(seg.get("story_rank") or (exp_rks[s_i] if s_i < len(exp_rks) else s_i + 1))
            if rep_phrase.lower() in json.dumps(seg, ensure_ascii=False).lower():
              hit_path = f"segments[{s_i}] (story_rank={rk_s})"
              hit_rk = rk_s
              break
          if hit_rk is None:
            for s_i, seg in enumerate(segs_out):
              rk_s = int(seg.get("story_rank") or (exp_rks[s_i] if s_i < len(exp_rks) else s_i + 1))
              seg_reps = find_evergreen_repeats({"segments": [seg]}, edition_slot=edition_slot)
              if any(
                  str(sr[2] if isinstance(sr, (list, tuple)) and len(sr) >= 3 else sr).lower() == rep_phrase.lower()
                  for sr in seg_reps
              ):
                hit_path = f"segments[{s_i}] (story_rank={rk_s})"
                hit_rk = rk_s
                break
          if hit_rk is None and rep_reg:
            for s_i, seg in enumerate(segs_out):
              rk_s = int(seg.get("story_rank") or (exp_rks[s_i] if s_i < len(exp_rks) else s_i + 1))
              if _slot_by_rank.get(rk_s) == rep_reg or str(seg.get("region") or "").strip().upper() == rep_reg:
                hit_path = f"segments[{s_i}] (story_rank={rk_s})"
                hit_rk = rk_s
                break
          if hit_rk is None:
            # Never leave segment_defect_ranks empty on ANTI_REPEAT or Protected-Segment Merge will freeze the offending draft
            for s_i_u, seg_u in enumerate(segs_out):
              rep.segment_defect_ranks.add(int(seg_u.get("story_rank") or (exp_rks[s_i_u] if s_i_u < len(exp_rks) else s_i_u + 1)))
          tok_hint = f" AND replace its individual words {rep_toks} with fresh synonyms" if rep_toks else ""
          rep.add_defect(
              gate="ANTI_REPEAT", exact_path=hit_path, offending_value=str(rep_item),
              why_it_failed=f"Blocked recently aired/banned evergreen item `{rep_phrase}` inside `{hit_path}`.",
              how_to_fix=(
                  f"Remove `{rep_phrase}`{tok_hint} completely from `primary_subject`, `screen_headline`, `screen_bullets`, "
                  f"`card_takeaways`, `visual_stats`, `dialogue_turns`, and `narration` in `{hit_path}`."
              ),
              severity=16, category="CREATIVE", story_rank=hit_rk,
          )

      seg_beats = [b_item for seg in segs_out for b_item in (seg.get("beats") or [])]
      total_seg_turns = sum(len(b_item.get("dialogue_turns") or []) for b_item in seg_beats)
      avg_turns = total_seg_turns / max(1, len(seg_beats))
      if avg_turns < 2.5:
        counters["dialogue"] += 1
        thin_beats: List[str] = []
        for s_i, seg in enumerate(segs_out):
          rk_d = int(seg.get("story_rank") or (exp_rks[s_i] if s_i < len(exp_rks) else s_i + 1))
          seg_has_thin = False
          for b_i, b_item in enumerate(seg.get("beats") or []):
            tc_b = len(b_item.get("dialogue_turns") or [])
            if tc_b < 3:
              thin_beats.append(f"segments[{s_i}].beats[{b_i}] ({tc_b} turns)")
              seg_has_thin = True
          if seg_has_thin:
            rep.segment_defect_ranks.add(rk_d)
        cast_ex = "NANDINI/SOHINI" if edition_slot == "PINK_BULLETIN" else "SHREYA/KOEL/MOHUA/RIYA/PUJA"
        zero_note = (
            "CRITICAL: `dialogue_turns` is EMPTY (`[]`) while prose was left in `narration`! "
            f"Split EVERY beat's spoken text into 4-6 alternating `DialogueTurn` objects (`speaker` in {cast_ex}, `voice_accent: 'INDIA'`, `emotion`, `line`) inside `dialogue_turns` AND keep `narration` synced."
            if total_seg_turns == 0
            else f"Expand thin beat(s) ({', '.join(thin_beats[:6])}) to 4-6 alternating `DialogueTurn` objects ({cast_ex}) inside `dialogue_turns` matching `slide_budgets`."
        )
        rep.add_defect(
            gate="DIALOGUE_DEPTH", exact_path=", ".join(thin_beats[:6]) or "segments[].beats[].dialogue_turns",
            offending_value=f"avg {avg_turns:.1f} turns/beat (<2.5)",
            why_it_failed=f"Only {total_seg_turns} turns across {len(seg_beats)} beats (avg {avg_turns:.1f} < 2.5).",
            how_to_fix=zero_note,
            severity=(45 if total_seg_turns == 0 else 22), category="STRUCTURAL",
        )

      per_seg_words = []
      spoken_words = 0
      for s_i, seg in enumerate(segs_out):
        rk_s = int(seg.get("story_rank") or (exp_rks[s_i] if s_i < len(exp_rks) else s_i + 1))
        sw_s = sum(
            sum(len(str(t.get("line", "")).split()) for t in (b_item.get("dialogue_turns") or [])) or len(str(b_item.get("narration", "")).split())
            for b_item in (seg.get("beats") or [])
        )
        spoken_words += sw_s
        per_seg_words.append(f"Seg #{rk_s}={sw_s}w")
      if spoken_words < min_w_half:
        counters["length"] += 1
        gap_h = min_w_half - spoken_words
        # Mark all segments in this batch unlocked for expansion so Redline never tells Gemini to freeze short segments
        for s_i_w, seg_w in enumerate(segs_out):
          rep.segment_defect_ranks.add(int(seg_w.get("story_rank") or (exp_rks[s_i_w] if s_i_w < len(exp_rks) else s_i_w + 1)))
        rep.add_defect(
            gate="WORD_FLOOR", exact_path="segments[].beats[].dialogue_turns",
            offending_value=f"{spoken_words}w < {min_w_half}w ({', '.join(per_seg_words)})",
            why_it_failed=f"Batch spoken word count is {spoken_words}w ({', '.join(per_seg_words)}), which is {gap_h}w below the {min_w_half}w floor.",
            how_to_fix=(
                f"Keep every passing hook/fact intact and add +{gap_h + 28} concrete spoken words across the shortest slides "
                "using real details from Turn 1's `ASSIGNED SOURCE BRIEFS` and `LIVE GROUNDING DATA` (sync `narration` with `dialogue_turns`)."
            ),
            severity=min(22, max(4, gap_h // 5 + 3)), category="CREATIVE",
        )

      _dangling_hl_show = re.compile(r"\b(?:IN|OF|TO|FOR|WITH|ON|AT|BY|FROM|THE|A|AN|AND|OR|BUT)\s*$", re.I)
      _dangling_ln_show = re.compile(r"(?:\b(?:the|a|an|of|and|or|but|from|into|that|which)|(?<!on\s)\btrack)\s*[.!?]?$", re.I)
      _empty_ag_show = re.compile(r"^(?:(?:exactly|so\s+true|absolutely|indeed)(?:[,.\s!—-]+|$)|true[,!—-]+)", re.I)
      _lead_filler_strip_re = re.compile(
          r"^\s*(?:exactly|so\s+true|absolutely|indeed|true)\b[\s,.!…\-–—]*(?:(?:and|but|that'?s|which\s+is)\s+)?",
          re.I,
      )
      _trunc_phrase_re = re.compile(r"\b(running\s+out\s+of\s+time|out\s+of\s+time|no\s+time\s+left|short\s+on\s+time\s+so|before\s+we\s+go)\b", re.I)

      for s_i, seg in enumerate(segs_out):
        rk_s = int(seg.get("story_rank") or (exp_rks[s_i] if s_i < len(exp_rks) else s_i + 1))
        s_beats_c = seg.get("beats") or []
        if len(s_beats_c) < 2:
          counters["length"] += 1
          rep.add_defect(
              gate="SLIDE_COUNT", exact_path=f"segments[{s_i}].beats", offending_value=f"{len(s_beats_c)} slide(s)",
              why_it_failed=f"Segment #{rk_s} was cramped to {len(s_beats_c)} slide(s) (need >=2 slides).",
              how_to_fix=f"Expand `segments[{s_i}].beats` to match its planned slide count in `MASTER_SHOW_PLAN` (>=2 slides).",
              severity=22, category="STRUCTURAL", story_rank=rk_s,
          )
        s_reg = _slot_by_rank.get(rk_s, str(seg.get("region", "")).upper())
        seg_speakers_seen: set[str] = set()
        _pink_news_jargon_re = re.compile(
            r"\b(statutory\s+rights|judicial\s+review|divorce\s+decree|acquisition\s+deal|portfolio\s+career|official\s+observations)\b",
            re.I,
        )
        for b_i, b_item in enumerate(s_beats_c):
          b_path = f"segments[{s_i}].beats[{b_i}]"
          b_reg = str(b_item.get("beat_region") or s_reg).upper()
          hl_str = str(b_item.get("screen_headline") or "").strip()
          if edition_slot == "PINK_BULLETIN":
            m_pj = _pink_news_jargon_re.search(json.dumps(b_item, ensure_ascii=False))
            if m_pj:
              rep.add_defect(
                  gate="TONE_JARGON", exact_path=b_path, offending_value=m_pj.group(0),
                  why_it_failed=f"Pink Bulletin Seg #{rk_s} used banned legal/news jargon `{m_pj.group(0)}`.",
                  how_to_fix=f"Replace `{m_pj.group(0)}` in `{b_path}` with warm, everyday Bengali sisterly English.",
                  severity=12, category="CREATIVE", story_rank=rk_s,
              )
          if len(hl_str.split()) >= 2 and _dangling_hl_show.search(hl_str.strip(" .—–-")):
            counters["hook"] += 1
            rep.add_defect(
                gate="TITLE_HOOK", exact_path=f"{b_path}.screen_headline", offending_value=hl_str,
                why_it_failed=f"Headline `{hl_str}` ends on a dangling preposition/article.",
                how_to_fix=f"Rewrite ONLY `{b_path}.screen_headline` as a complete 2-5 word curiosity question (`?`) or punchy hook (`!`).",
                severity=12, category="CREATIVE", story_rank=rk_s,
            )
          sp_str = " ".join(str(t.get("line", "")) for t in (b_item.get("dialogue_turns") or [])) or str(b_item.get("narration") or "")
          m_tr = _trunc_phrase_re.search(sp_str)
          if m_tr:
            counters["length"] += 1
            rep.add_defect(
                gate="EARLY_SIGNOFF", exact_path=f"{b_path}.dialogue_turns", offending_value=m_tr.group(0),
                why_it_failed=f"Used banned rush-off phrase `{m_tr.group(0)}` in Segment #{rk_s} Slide {b_i + 1}.",
                how_to_fix=f"Remove `{m_tr.group(0)}` from `{b_path}` and transition naturally.",
                severity=14, category="CREATIVE", story_rank=rk_s,
            )
          m_outro_leak = re.search(
              r"\b(follow\s+pink\s+bulletin|meet\s+us\s+tomorrow\s+at\s+2\s*pm|catch\s+quick\s+evening\s+bites|"
              r"catch\s+owl'?s\s+box\s+tonight|same\s+time\s+tomorrow\s+on\s+owl'?s\s+box|good\s+night,\s+sleep\s+tight)\b",
              sp_str,
              re.I,
          )
          if m_outro_leak:
            rep.add_defect(
                gate="EARLY_SIGNOFF", exact_path=f"{b_path}.dialogue_turns", offending_value=m_outro_leak.group(0),
                why_it_failed=f"Full show closing Outro promo (`{m_outro_leak.group(0)}`) leaked mid-show inside Segment #{rk_s}!",
                how_to_fix=f"Delete the closing Outro promo from `{b_path}` and bridge smoothly into Segment #{rk_s + 1} instead.",
                severity=28, category="STRUCTURAL", story_rank=rk_s,
            )
          tks_sh = [str(x).strip() for x in (b_item.get("card_takeaways") or []) if str(x).strip()]
          if len(tks_sh) < 2:
            rep.add_defect(
                gate="CARD_TAKEAWAYS", exact_path=f"{b_path}.card_takeaways", offending_value=f"{len(tks_sh)} item(s)",
                why_it_failed=f"Segment #{rk_s} Slide {b_i + 1} has fewer than 2 concise `card_takeaways`.",
                how_to_fix=f"Provide 2-3 crisp 3-7 word summary chips in `{b_path}.card_takeaways` (never leave empty or copy dialogue).",
                severity=14, category="STRUCTURAL", story_rank=rk_s,
            )
          else:
            sp_sh_low = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", sp_str.lower())).strip()
            for tk_si, tk_sv in enumerate(tks_sh):
              tk_sw = tk_sv.split()
              tk_sc_low = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", tk_sv.lower())).strip()
              if len(tk_sw) > 10 or (len(tk_sw) >= 6 and tk_sc_low in sp_sh_low):
                rep.add_defect(
                    gate="CARD_PARROT", exact_path=f"{b_path}.card_takeaways[{tk_si}]", offending_value=tk_sv[:75],
                    why_it_failed=f"Card slab `{tk_sv[:55]}` is too long (>10w) or copies spoken dialogue verbatim.",
                    how_to_fix=f"Rewrite `{b_path}.card_takeaways[{tk_si}]` as a punchy 3-7 word takeaway chip (never a spoken sentence).",
                    severity=12, category="CREATIVE", story_rank=rk_s,
                )
          if b_reg in ("OTT", "ANIME") and (generic_ott_hl_re.search(hl_str) or vague_speech_re.search(sp_str)):
            counters["title"] += 1
            rep.add_defect(
                gate="NAMED_TITLE", exact_path=f"{b_path}.screen_headline", offending_value=hl_str,
                why_it_failed=f"OTT/Anime beat used a generic headline (`{hl_str}`) or vague unnamed show reference.",
                how_to_fix=f"Put the EXACT real film/series/anime title inside `{b_path}.screen_headline`, `dialogue_turns`, and `visual_stats`.",
                severity=14, category="CREATIVE", story_rank=rk_s,
            )
          for t_i_s, t_s in enumerate(b_item.get("dialogue_turns") or []):
            ln_s = str(t_s.get("line") or "").strip()
            spk_s = str(t_s.get("speaker") or "").strip().upper()
            spk_s = {
                "NANDINEE": "NANDINI", "SOHINEE": "SOHINI", "SHREYAA": "SHREYA",
                "KOYEL": "KOEL", "MAHUA": "MOHUA", "RIYAA": "RIYA", "POOJA": "PUJA", "PUJAA": "PUJA",
            }.get(spk_s, spk_s)
            t_s["speaker"] = spk_s
            acc_s = str(t_s.get("voice_accent") or "INDIA").strip().upper()
            seg_speakers_seen.add(spk_s)
            if edition_slot == "PINK_BULLETIN":
              allowed_spks = {"NANDINI", "SOHINI"} | ({pink_guest_name} if (rk_s == 3 and pink_guest_name) else set())
              if spk_s not in allowed_spks:
                rep.add_defect(
                    gate="CAST_PURITY", exact_path=f"{b_path}.dialogue_turns[{t_i_s}]",
                    offending_value=f"speaker={spk_s} (allowed={sorted(allowed_spks)})",
                    why_it_failed=f"Pink Bulletin Seg #{rk_s} used unauthorized speaker `{spk_s}`.",
                    how_to_fix=f"Use strictly speakers {sorted(allowed_spks)} inside Pink Bulletin Seg #{rk_s}.",
                    severity=18, category="STRUCTURAL", story_rank=rk_s,
                )
            elif edition_slot == "OWLS_BOX":
              allowed_spks = {"SHREYA", "KOEL", "MOHUA", "RIYA", "PUJA"} | ({"DIDI"} if (rk_s == 6 and b_i == 0) else set())
              if spk_s not in allowed_spks or acc_s not in ("INDIA", "ELDER_INDIA"):
                rep.add_defect(
                    gate="CAST_PURITY", exact_path=f"{b_path}.dialogue_turns[{t_i_s}]",
                    offending_value=f"speaker={spk_s}, voice_accent={acc_s}",
                    why_it_failed=f"Owl's Box Seg #{rk_s} used unauthorized speaker/accent (`{spk_s}`/`{acc_s}`; zero foreign guests allowed).",
                    how_to_fix=f"Use strictly {sorted(allowed_spks)} with `voice_accent: 'INDIA'` (or `'ELDER_INDIA'` for DIDI in Seg #6 Beat 1).",
                    severity=18, category="STRUCTURAL", story_rank=rk_s,
                )
            if ln_s and _empty_ag_show.match(ln_s):
              cleaned_ln = _lead_filler_strip_re.sub("", ln_s).strip()
              if len(cleaned_ln.split()) >= 6:
                t_s["line"] = cleaned_ln[0].upper() + cleaned_ln[1:]
                ln_s = t_s["line"]
              else:
                counters["dialogue"] += 1
                rep.add_defect(
                    gate="FILLER_OPENER", exact_path=f"{b_path}.dialogue_turns[{t_i_s}].line", offending_value=ln_s[:50],
                    why_it_failed=f"Turn opened with a banned empty-agreement filler (`{ln_s[:35]}`).",
                    how_to_fix=f"Rewrite `{b_path}.dialogue_turns[{t_i_s}].line` so it opens directly with a fresh point, pushback, or joke.",
                    severity=10, category="CREATIVE", story_rank=rk_s,
                )
            if ln_s and _dangling_ln_show.search(ln_s):
              counters["dialogue"] += 1
              rep.add_defect(
                  gate="TRUNCATED_LINE", exact_path=f"{b_path}.dialogue_turns[{t_i_s}].line", offending_value=ln_s[-45:],
                  why_it_failed=f"Spoken line ended on a dangling incomplete word (`{ln_s[-35:]}`).",
                  how_to_fix=f"Complete `{b_path}.dialogue_turns[{t_i_s}].line` cleanly with a full final word and punctuation.",
                  severity=15, category="STRUCTURAL", story_rank=rk_s,
              )

          if hl_str and not re.search(r"[?!:]", hl_str):
            hl_low, hl_tok = hl_str.lower(), normalize_tokens(hl_str)
            matched_bone = next(
                (b_low for b_low, b_tok in bone_cat_indexed if len(hl_tok & b_tok) >= 2 or _fast_headlines_match(hl_low, hl_tok, b_low, b_tok, threshold=0.52)),
                "",
            )
            dry_reasons = []
            if matched_bone:
              dry_reasons.append(f"overlaps bone category `{matched_bone}` without `?`, `!`, or `:`")
            if re.search(r"\s&\s", hl_str):
              dry_reasons.append("contains dry ` & ` label without `?`, `!`, or `:`")
            if dry_show_platform_re.search(hl_str):
              dry_reasons.append("ends in dry platform label (`ON NETFLIX`/`ON CRUNCHYROLL`/etc.)")
            if dry_show_textbook_re.search(hl_str):
              dry_reasons.append("uses banned textbook cliché")
            if dry_reasons:
              counters["hook"] += 1
              rep.add_defect(
                  gate="TITLE_HOOK", exact_path=f"{b_path}.screen_headline", offending_value=hl_str,
                  why_it_failed=f"Dry headline `{hl_str}` blocked: {'; '.join(dry_reasons)}.",
                  how_to_fix=(
                      f"Rewrite ONLY `{b_path}.screen_headline` into a completely fresh, blunt 2-5 word curiosity question ending in `?` "
                      f"(or sharp hook with `!` / `:`) using ZERO words copied from `{matched_bone or 'bone_categories'}` — update `highlight_words` to match."
                  ),
                  severity=12, category="CREATIVE", story_rank=rk_s,
              )

      if edition_slot == "PINK_BULLETIN" and pink_guest_name:
        seg3_p = next((s for s in segs_out if int(s.get("story_rank", 0)) == 3), None)
        if seg3_p:
          s3_spks = {
              str(t.get("speaker") or "").strip().upper()
              for b_p3 in (seg3_p.get("beats") or [])
              for t in (b_p3.get("dialogue_turns") or [])
          }
          if pink_guest_name not in s3_spks:
            rep.add_defect(
                gate="PINK_GUEST_MISSING", exact_path="segments (story_rank=3)",
                offending_value=f"guest '{pink_guest_name}' had 0 speaking turns",
                why_it_failed=f"`todays_global_guest` (`{pink_guest_name}`) is assigned for Seg #3 but never spoke.",
                how_to_fix=f"Give `{pink_guest_name}` (with `voice_accent: '{pink_guest_obj.get('voice_accent', 'INDIA')}'`) 2-3 natural speaking turns inside Seg #3.",
                severity=20, category="STRUCTURAL", story_rank=3,
            )

      if edition_slot == "OWLS_BOX":
        seg4 = next((s for s in segs_out if int(s.get("story_rank", 0)) == 4), None)
        if seg4 and (seg4.get("beats") or []):
          w4_spoken = " ".join(str(t.get("line", "")) for t in (seg4["beats"][0].get("dialogue_turns") or [])) or str(seg4["beats"][0].get("narration", ""))
          w4_low = w4_spoken.lower()
          miss_kol4 = [z for z in ("alipore", "dum dum", "salt lake", "behala") if z not in w4_low]
          temp_cnt4 = len(re.findall(
              r"\b\d+(?:\.\d+)?(?=\s*(?:°|degree|celsius|\bc\b|(?:to|and|-|–)\s*\d+(?:\.\d+)?\s*(?:°|degree|celsius|\bc\b)))",
              w4_low,
          ))
          if miss_kol4 or temp_cnt4 < 2:
            counters["weather"] = counters.get("weather", 0) + 1
            rep.add_defect(
                gate="WEATHER_ZONES", exact_path="segments (story_rank=4).beats[0]",
                offending_value=f"missing={miss_kol4}, temps={temp_cnt4}",
                why_it_failed=f"Seg #4 Beat 1 (Weather) missed Kolkata zone(s) {miss_kol4} or had <2 numeric °C/degree temperatures ({temp_cnt4}).",
                how_to_fix="Inside Seg #4 Beat 1 `dialogue_turns`, explicitly speak ALL 4 Kolkata zones (Alipore, Dum Dum, Salt Lake, Behala) AND at least 2 numeric temperatures written with '°C' or 'degrees' (e.g. '18.3°C', '27.1 degrees') from Turn 1's `LIVE GROUNDING DATA`.",
                severity=25, category="STRUCTURAL", story_rank=4,
            )
        seg6 = next((s for s in segs_out if int(s.get("story_rank", 0)) == 6 or "REMEDY" in str(s.get("region", "")).upper()), None)
        if seg6:
          s6_beats = seg6.get("beats") or []
          if len(s6_beats) < 2:
            counters["rashi"] += 1
            rep.add_defect(
                gate="SLIDE_COUNT", exact_path="segments (story_rank=6).beats",
                offending_value=f"{len(s6_beats)} beat(s)",
                why_it_failed=f"Seg #6 needs >=2 beats (Beat 1 Bedtime Remedy + Beat 2+ 12-Rashi); got {len(s6_beats)}.",
                how_to_fix="Give Seg #6 Beat 1 for the Bedtime Remedy AND Beat 2+ (`beat_region: 'ASTROLOGY'`) covering all 12 Rashis.",
                severity=25, category="STRUCTURAL", story_rank=6,
            )
          else:
            b1_blob = f"{s6_beats[0].get('screen_headline', '')} {s6_beats[0].get('narration', '')}".lower()
            if re.search(r"\b(ios\s+app|android\s+app|app\s+permission|calorie|mealumo|boox|smartphone\s+productivity)\b", b1_blob):
              counters["rashi"] += 1
              rep.add_defect(
                  gate="REMEDY_ISOLATION", exact_path="segments (story_rank=6).beats[0]",
                  offending_value=s6_beats[0].get("screen_headline", "tech app leak"),
                  why_it_failed="Tech/app content leaked into Seg #6 Beat 1 (Bedtime Remedy slot).",
                  how_to_fix="Replace Seg #6 Beat 1 strictly with a practical physical/sleep/kitchen bedtime remedy (ZERO apps/tech).",
                  severity=22, category="STRUCTURAL", story_rank=6,
              )
          missing = find_missing_rashis([seg6])
          if missing:
            counters["rashi"] += 1
            rep.add_defect(
                gate="RASHIFAL_12", exact_path="segments (story_rank=6).beats[1:] (ASTROLOGY)",
                offending_value=str(missing),
                why_it_failed=f"Seg #6 12-Rashi Astrology beat(s) missing/incomplete: {missing}.",
                how_to_fix=(
                    "Inside `segments` for `story_rank=6`, set the final 1-2 beats to `beat_region: 'ASTROLOGY'`, `beat_category: '12 RASHI SNEAK PEEK'`, "
                    "`visual_stats: []`, and write calm 3-4 line predictions (>=72 Rashifal words total, NO bare comma-lists) naming EVERY sign: "
                    "Mesh (Aries), Brisha (Taurus), Mithun (Gemini), Karkat (Cancer), Singha (Leo), Kanya (Virgo), Tula (Libra), Vrishchik (Scorpio), Dhanu (Sagittarius), Makar (Capricorn), Kumbha (Aquarius), Meen (Pisces)."
                ),
                severity=28, category="STRUCTURAL", story_rank=6,
            )

      for s_i, seg in enumerate(segs_out):
        rk_s = int(seg.get("story_rank") or (exp_rks[s_i] if s_i < len(exp_rks) else s_i + 1))
        if rk_s not in rep.segment_defect_ranks:
          rep.passing_sections.append(f"Segment story_rank={rk_s}")

      if not rep.passed:
        print(
            f"[Step 2 | Show Audit] score={rep.fitness_score}/100 | {len(rep.defects)} defect(s): "
            f"{[(x['gate'], x['exact_path'], x['offending_value'][:65]) for x in rep.defects]}",
            flush=True,
        )
      return rep

    # --- 2-SEGMENT MICRO-BATCHES (Pink: 1-2, 3-4, 5-6, 7-8+Outro | Owl's: 1-2, 3-4, 5-6+Outro) ---
    # Keeping each Flash-Lite call to 2 segments guarantees rich 10-15 min spoken depth without model compression!
    locked_story_sit = live_grounding_data.get("todays_story_situation") or {}
    p1_ex_block = "\n### FRAMING EXAMPLES (PART 1):\n" + "\n\n".join(p for p in ex_part1 if p) + "\n"
    p2_ex_block = "\n### FRAMING EXAMPLES (PART 2):\n" + "\n\n".join(p for p in ex_part2 if p) + "\n"
    batch_list = list((batches_plan or {}).values())
    if not batch_list:
      for s_i in range(1, expected_segments + 1, 2):
        r_s, r_e = s_i, min(expected_segments, s_i + 1)
        s_rks = list(range(r_s, r_e + 1))
        b_tw_fb = sum(master_plan[k]["target_words"] for k in s_rks if k in master_plan)
        batch_list.append({
            "batch_key": f"{r_s}-{r_e}",
            "segment_ranks": s_rks,
            "target_words": b_tw_fb,
            "min_words": max(340, int(round(b_tw_fb * 0.78))),
            "max_words": int(round(b_tw_fb * 1.16)),
            "includes_outro": (r_e == expected_segments),
        })

    all_show_segs: List[dict] = []
    all_show_analyses: List[dict] = []
    final_pkg_res: dict = {}

    for b_idx_m, batch_plan in enumerate(batch_list, start=1):
      seg_ranks = list(batch_plan["segment_ranks"])
      r_start, r_end = seg_ranks[0], seg_ranks[-1]
      is_first_b = (b_idx_m == 1)
      is_last_b = bool(batch_plan.get("includes_outro", b_idx_m == len(batch_list)))
      b_need = len(seg_ranks)
      b_plan = {k: master_plan[k] for k in seg_ranks if k in master_plan}
      b_target_w = int(batch_plan["target_words"])
      b_min_w = int(batch_plan["min_words"])
      b_max_w = int(batch_plan["max_words"])
      b_ex_block = p1_ex_block if r_end <= split_n else p2_ex_block
      b_slide_summary = "\n".join(
          f"  - Segment #{rk_s} [{sp.get('importance_tier', 'STANDARD')} | {sp.get('purpose_and_format', '')} | {sp.get('planned_wpm', '?')} WPM | {sp.get('delivery_pacing_note', '')}] "
          f"({sp['planned_slides']} slides | target {sp['target_words']}w, min {sp['min_words']}w, max {sp['max_words']}w): "
          + " | ".join(
              f"Slide {sb['slide']} ({sb['card_style']}): {sb['target_words']}w ({sb['min_words']}–{sb['max_words']}w, {sb['turns']} turns @ {sb['words_per_turn']}w/turn)"
              for sb in (sp.get("slide_budgets") or [])
          )
          for rk_s, sp in b_plan.items()
      )
      b_outro_budget_block = (
          f"\n- **BINDING OUTRO_PLAN JSON (`outro_beat`):** `{json.dumps(outro_plan, ensure_ascii=False)}` "
          f"(target **{outro_plan['target_words']}w**, range **{outro_plan['min_words']}–{outro_plan['max_words']}w**, "
          f"**{outro_plan['target_turns']} turns** @ **{outro_plan['words_per_turn']}w/turn**)."
          if is_last_b
          else ""
      )

      prior_recap_block = ""
      if all_show_segs:
        recap_rows = [
            {
                "rank": s.get("story_rank"),
                "region": s.get("region"),
                "headline": (s.get("beats") or [{}])[0].get("screen_headline", ""),
                "already_decided_items": [
                    str(ch) for b_r in (s.get("beats") or []) for ch in (b_r.get("screen_bullets") or [])
                ][:4],
                "closing_line": ((s.get("beats") or [{}])[-1].get("dialogue_turns") or [{}])[-1].get("line", ""),
            }
            for s in all_show_segs
        ]
        prior_recap_block = (
            f"\n### ALREADY SCRIPTED SEGMENTS (CONTINUE DIRECTLY FROM SEGMENT #{r_start - 1}'S CLOSING LINE — ZERO REPEATS!):\n"
            f"{json.dumps(recap_rows, ensure_ascii=False)}\n"
        )

      if is_first_b:
        scope_line = (
            f"Write **ONLY Batch {b_idx_m}/{len(batch_list)} — `segment_ranks: {seg_ranks}` (Segments #{r_start} through #{r_end})** "
            f"(`story_rank: {r_start}` to `{r_end}`) inside `segments` (do NOT write intro, outro, or later segments yet!)."
        )
        spine_note = (
            f"- Open Segment #1 Beat 1 Turn 1 **directly inside this exact situation** (establish the room conflict/event first, "
            f"then attach Segment #1's real scraped meat onto it), and thread a warm 1-line callback into Segment #{r_end}!"
        )
      elif is_last_b:
        scope_line = (
            f"Continue seamlessly and write **ONLY Final Batch {b_idx_m}/{len(batch_list)} — `segment_ranks: {seg_ranks}` (Segments #{r_start} through #{r_end})** "
            f"(`story_rank: {r_start}` to `{r_end}`) + **`outro_beat`** + packaging fields (`bulletin_title`, "
            f"`lead_boom_catchphrase`, `lead_teaser_summary`, `your_voice_debate_cta`, `social_caption`). "
            f"Do NOT include `\"Follow The AI Newsroom\"` or `\"Save this reel\"` here (already placed in Segment #1)!"
        )
        spine_note = (
            f"- Keep today's exact ongoing situation alive across Segments #{r_start}–#{r_end}, and land its warm emotional "
            f"resolution/payoff cleanly before signing off in `outro_beat`!"
        )
      else:
        scope_line = (
            f"Continue seamlessly and write **ONLY Batch {b_idx_m}/{len(batch_list)} — `segment_ranks: {seg_ranks}` (Segments #{r_start} through #{r_end})** "
            f"(`story_rank: {r_start}` to `{r_end}`) inside `segments` (do NOT repeat earlier segments, do NOT write outro yet, "
            f"and do NOT include `\"Follow The AI Newsroom\"` or `\"Save this reel\"` here!)."
        )
        spine_note = (
            f"- Keep today's exact ongoing situation, already-decided outfit/colors (check `already_decided_items` — NEVER re-pick colors or sarees already chosen in earlier segments!), and time-of-day 100% consistent across Segments #{r_start}–#{r_end}. "
            f"Keep the handoff into the next segment strictly to the **final 1 sentence (6–12 words)** of the segment's last slide (NEVER spend multiple turns talking about the next segment's topic on the current slide!). "
            f"Every stat, percentage, or helpline printed on `hero_stat`, `screen_bullets`, or `visual_stats` MUST be spoken aloud in that same slide and match the audio 100% (ZERO unspoken numbers like '290,000' or '181' and ZERO inverted percentages!). "
            f"NEVER resolve/leave for the event before Segment #{expected_segments}, and STRICTLY ZERO closing show promos in this batch!"
        )

      batch_prompt = f"""
You are the Showrunner & Lead Scriptwriter for **{show_name}** (`{edition_slot}` | {edition_date_display} | {edition_id}).
{scope_line}

### BINDING MASTER_SHOW_PLAN BUDGET FOR THIS BATCH (DO NOT COMPRESS — AUTHORITY FOR ALL WORD COUNTS):
- **BATCH_PLAN JSON:** `{json.dumps(batch_plan, ensure_ascii=False)}`
- **`segment_ranks`: `{seg_ranks}`** | **Target: `{b_target_w}` spoken words** | **HARD FLOOR (`min_words`): `{b_min_w}`w** | **SOFT CEILING (`max_words`): `{b_max_w}`w**
- **PRE-CALCULATED PER-SEGMENT & PER-SLIDE BUDGETS (OBEY DIRECTLY — NO MENTAL MATH):**
{b_slide_summary}{b_outro_budget_block}
### LOCKED STORY SITUATION — BONE PART 1:
{json.dumps(locked_story_sit, ensure_ascii=False)}
{spine_note}
### MASTER_SHOW_PLAN SEGMENTS JSON FOR `segment_ranks: {seg_ranks}`:
{json.dumps(b_plan, ensure_ascii=False)}
{prior_recap_block}
{shared_show_rules}
{b_ex_block}
### PIVOTS FOR BATCH {b_idx_m}:
{json.dumps(pick_randomized_pivots(f"{edition_id}:show_b{b_idx_m}", count=5), ensure_ascii=False)}

RECENTLY_AIRED_DO_NOT_REPEAT:
{json.dumps(recently_aired_history[:40], ensure_ascii=False)}

### INTERROGATION DESK — FULL Q&A FACT SHEETS FOR `segment_ranks: {seg_ranks}` (USE THESE ANSWERS, STEPS, CAUTIONS & VERDICTS DURING ARTICULATION):
{chr(10).join(f"--- SEGMENT #{rk_b} Q&A ---{chr(10)}{_format_interrogation_qa_for_prompt(interrogation_by_rank.get(rk_b))}" for rk_b in seg_ranks if interrogation_by_rank.get(rk_b))}

ASSIGNED SOURCE BRIEFS FOR `segment_ranks: {seg_ranks}` ONLY (1-TO-1):
{json.dumps([compact_show_briefs[rk_b - 1] for rk_b in seg_ranks if 1 <= rk_b <= len(compact_show_briefs)], ensure_ascii=False)}

LIVE GROUNDING DATA:
{json.dumps(live_grounding_data, ensure_ascii=False)}
"""
      _owls_batch_gate = ""
      if edition_slot == "OWLS_BOX":
        _owls_items: List[str] = []
        if 4 in seg_ranks:
          _owls_items.append("   - **Segment #4 Beat 1 (Weather):** Explicitly speak ALL 4 Kolkata zones (**Alipore, Dum Dum, Salt Lake, Behala**) AND at least **2 numeric temperatures** written with `°C` or `degrees` (e.g. `18.3°C`, `27.1 degrees`).")
        if 6 in seg_ranks:
          _owls_items.append(
              "   - **Segment #6 (Remedy + 12-Rashi):** Emit **>=2 beats** (Beat 1 Bedtime Remedy + Beat 2+ 12-Rashi). "
              "Beat 1 MUST contain ZERO tech/app leaks (`iOS app`, `Android app`, `app permission`, `calorie`, `Mealumo`, `Boox`, `smartphone productivity`)."
          )
          _owls_items.append(
              "   - **Segment #6 Astrology Beats:** Explicitly speak ALL **12 Rashis** (`Mesh/Aries`, `Brisha/Taurus`, `Mithun/Gemini`, `Karkat/Cancer`, "
              "`Singha/Leo`, `Kanya/Virgo`, `Tula/Libra`, `Vrishchik/Scorpio`, `Dhanu/Sagittarius`, `Makar/Capricorn`, `Kumbha/Aquarius`, `Meen/Pisces`) "
              "with real predictions (NO bare comma-separated sign lists, >=72 Rashifal words total)."
          )
        if _owls_items:
          _owls_batch_gate = "4. **Owl's Box Segment-Specific Gates:**\n" + "\n".join(_owls_items) + "\n"

      batch_prompt += (
          f"\n### HARD VALIDATION GATES — BATCH {b_idx_m} (`segment_ranks: {seg_ranks}` | FROM MASTER_SHOW_PLAN — AUTO-REJECTED IF ANY RULE FAILS):\n"
          f"1. **Structure, Analysis & Word Floors:**\n"
          f"   - Return ALL **{b_need} segments** (`segment_ranks: {seg_ranks}`), **>={b_need} entries** in `deep_segment_analyses`"
          + (f", AND a complete `outro_beat` (target **{outro_plan['target_words']}w**, range **{outro_plan['min_words']}–{outro_plan['max_words']}w**)" if is_last_b else "")
          + ".\n"
          f"   - EVERY segment MUST have **>=2 slides** (never cramped to 1 slide), average **>=2.5 `dialogue_turns`/slide** across the batch (follow `slide_budgets`), "
          f"and total spoken words across `segment_ranks: {seg_ranks}` MUST be **>={b_min_w} words** (target **{b_target_w}w**, ceiling **{b_max_w}w**).\n"
          f"   - ZERO bracket placeholders (`[Full Name...]`, `[Exact ...]`, `[Use verified ...]`), ZERO Bengali script, and ZERO repeated evergreen titles/dishes/remedies/ingredients/places/achievers from the banned list.\n"
          f"2. **Headlines & Named-Title Gates:**\n"
          f"   - NO `screen_headline` (>=2 words) may end on `IN, OF, TO, FOR, WITH, ON, AT, BY, FROM, THE, A, AN, AND, OR, BUT`.\n"
          f"   - Unless punctuated with `?`, `!`, or `:`, NO `screen_headline` may: (a) copy a `bone_categories` label (>=2 word overlap or >=52% match), "
          f"(b) contain `' & '`, (c) end in `'ON NETFLIX'`, `'ON PRIME'`, `'ON PRIME VIDEO'`, `'ON HOICHOI'`, `'ON JIOHOTSTAR'`, `'ON HOTSTAR'`, `'ON SONYLIV'`, `'ON ZEE5'`, `'ON CRUNCHYROLL'`, or `'ON YOUTUBE'`, "
          f"or (d) contain textbook clichés (`'COMFORT IN WINTER'`, `'ALL-DAY COMFORT'`, `'NATURAL LIGHTING'`, `'VEGETARIAN DINNER'`, `'SKINCARE TIPS'`, `'BEAUTY TIPS'`, `'GYM TIPS'`, `'FASHION TIPS'`, `'STYLING TIPS'`, `'ROUTINE GUIDE'`).\n"
          f"   - Every `OTT` or `ANIME` beat MUST name the **EXACT REAL TITLE** in BOTH `screen_headline` and spoken dialogue — "
          f"NEVER start an `OTT`/`ANIME` headline with `'ANIME HIT'`, `'OTT HIT'`, `'SLEEPER HIT'`, `'BINGE IT'`, `'MUST WATCH'`, or `'<score>/10 BINGE/STREAM/MUST/ANIME/WORTH'`, "
          f"and NEVER say vague unnamed references (`'this new action thriller hit'`, `'this bengali thriller'`, `'this quiet himalayan village'`, `'this hidden gem in the northeast'`, `'this athlete's story'`).\n"
          f"3. **Clean Speech & Anti-Truncation Gates:**\n"
          f"   - ZERO rush-offs (`'running out of time'`, `'out of time'`, `'no time left'`, `'short on time so'`, `'before we go'`).\n"
          f"   - NEVER start turns with empty agreement fillers (`'Exactly'`, `'So true'`, `'Absolutely'`, `'Indeed'`, `'True,'` / `'True!'` / `'True—'`).\n"
          f"   - NO spoken line may end on a dangling word (`the, a, an, of, and, or, but, from, into, that, which`, or bare `track` except `on track`).\n"
          f"{_owls_batch_gate}"
      )
      b_cnt = {"repeat": 0, "dialogue": 0, "length": 0, "title": 0, "hook": 0, "rashi": 0, "analysis": 0, "weather": 0}
      b_lbl = (
          f"Gemini Call 2.{b_idx_m}/{len(batch_list)} - {show_name} (Segs {r_start}-{r_end}"
          + (" + Outro)" if is_last_b else ")")
      )
      print(f"[{edition_id}] {b_lbl} (ranks {seg_ranks} | target {b_target_w}w, min {b_min_w}w, max {b_max_w}w)...", flush=True)
      if is_last_b:
        b_res = call_gemini_structured(
            keys=keys,
            prompt=batch_prompt,
            schema_cls=ShowSecondHalfAndPackagingBatch,
            validator_fn=lambda d, bn=b_need, bmw=b_min_w, bc=b_cnt, sr=seg_ranks: _validate_show_half(
                d.get("segments") or [],
                bn,
                bmw,
                bc,
                True,
                analyses_out=d.get("deep_segment_analyses") or [],
                outro_beat_out=d.get("outro_beat"),
                expected_ranks=sr,
            ),
            stage_label=b_lbl,
            temperature=0.52,
        )
        final_pkg_res = b_res
      else:
        b_res = call_gemini_structured(
            keys=keys,
            prompt=batch_prompt,
            schema_cls=ShowFirstHalfBatch,
            validator_fn=lambda d, bn=b_need, bmw=b_min_w, bc=b_cnt, sr=seg_ranks: _validate_show_half(
                d.get("segments") or [],
                bn,
                bmw,
                bc,
                False,
                analyses_out=d.get("deep_segment_analyses") or [],
                expected_ranks=sr,
            ),
            stage_label=b_lbl,
            temperature=0.52,
        )
      batch_segs = list(b_res["segments"])[:b_need]
      for off_i, seg_item in enumerate(batch_segs):
        seg_item["story_rank"] = r_start + off_i
      all_show_segs.extend(batch_segs)
      all_show_analyses.extend(list(b_res.get("deep_segment_analyses") or []))

    for da in all_show_analyses:
      da_rk = str(da.get("story_rank") or "")
      if da_rk in deep_research_dossier["stories"]:
        deep_research_dossier["stories"][da_rk]["deep_segment_analysis"] = da
    with open(DOSSIER_JSON, "w", encoding="utf-8") as df:
      json.dump(deep_research_dossier, df, indent=2, ensure_ascii=False)

    package_data = {
        "bulletin_title": final_pkg_res["bulletin_title"],
        "lead_boom_catchphrase": final_pkg_res["lead_boom_catchphrase"],
        "lead_teaser_summary": final_pkg_res["lead_teaser_summary"],
        "your_voice_debate_cta": final_pkg_res["your_voice_debate_cta"],
        "social_caption": final_pkg_res["social_caption"],
        "intro_beat": {
            "beat_number": 1, "card_style": "HOOK_CARD", "emotion": "COZY_INTIMATE",
            "voice_rate": "+0%", "voice_pitch": "+0Hz",
            "bgm_mood": "AMBIENT_NIGHT" if edition_slot == "OWLS_BOX" else "CULINARY_LIFESTYLE",
            "hero_stat": "HIGHLIGHTS", "highlight_words": ["HIGHLIGHTS"], "camera_angle": "WIDE_STUDIO",
            "screen_tag": show_name, "screen_headline": "HIGHLIGHTS", "screen_bullets": [],
            "card_takeaways": [], "visual_stats": [], "narration": "", "dialogue_turns": [],
        },
        "top_stories": all_show_segs,
        "outro_beat": final_pkg_res["outro_beat"],
        "held_for_tomorrow_achievement": final_pkg_res.get("held_for_tomorrow_achievement", ""),
        "ticker_items": slate_data.get("ticker_items", []),
    }

  package_data["edition_id"] = edition_id
  package_data["edition_slot"] = edition_slot
  package_data["show_name"] = show_name
  package_data["edition_date_display"] = edition_date_display
  package_data["max_seconds"] = int(plan_meta.get("max_seconds") or cfg["max_seconds"])
  package_data["generated_at"] = datetime.now(timezone.utc).isoformat()
  if package_data.get("intro_beat"):
    package_data["intro_beat"]["screen_tag"] = show_name
    if not str(package_data["intro_beat"].get("screen_headline") or "").strip():
      package_data["intro_beat"]["screen_headline"] = (
          "YOU ARE GLOWING" if edition_slot == "PINK_BULLETIN"
          else ("STILL AWAKE? SIT DOWN." if edition_slot == "OWLS_BOX" else f"{target_news_cnt} SHOCKS. PROTECT YOUR MONEY.")
      )
    if show_mode == "NEWS" and not package_data["intro_beat"].get("dialogue_turns") and package_data["intro_beat"].get("narration"):
      package_data["intro_beat"]["dialogue_turns"] = [{
          "speaker": "ANANYA",
          "voice_accent": "INDIA",
          "emotion": str(package_data["intro_beat"].get("emotion") or "TENSE_URGENT"),
          "line": str(package_data["intro_beat"]["narration"]).strip(),
      }]

  special_regions = {
      "ASTROLOGY", "WEATHER", "MARKETS", "BULLION", "CULINARY", "SPORTS_OTT", "WELLNESS",
      "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM", "EATING_HABITS", "SELFIE",
      "OTT", "ANIME", "WOMEN_WINS", "TRAVEL", "COMEBACK", "REMEDY",
  }

  if show_mode in ("PINK_F2F", "OWLS_ADDA"):
    # Strictly lock each segment to its Skeleton region & friendly category (NEVER allow CRIME / WORLD AFFAIRS / SCIENCE & TECH!)
    ordered_segments = list(package_data["top_stories"])
    locked_slots = (
        [
            ("BEAUTY_WEATHER", "SELF-CARE & LIFE"),
            ("FASHION", "FASHION & STYLE"),
            ("BEAUTY_GLOBAL", "GLOBAL RITUAL"),
            ("LADIES_GYM", "BODY & MOVEMENT"),
            ("EATING_HABITS", "SMART EATING"),
            ("SELFIE", "FILMING & POSES"),
            ("OTT", "FILMS & OTT"),
            ("WOMEN_WINS", "WOMEN'S GROWTH"),
        ]
        if show_mode == "PINK_F2F"
        else [
            ("OTT", "CINEMA & OTT"),
            ("SPORTS_OTT", "SPORTS ADDA"),
            ("CULINARY", "NIGHT KITCHEN"),
            ("WEATHER", "WEATHER & HACK"),
            ("WELLNESS", "MIDNIGHT ADDA"),
            ("REMEDY", "NIGHT WIND-DOWN"),
        ]
    )
    for si_l, seg_l in enumerate(ordered_segments):
      if si_l < len(locked_slots):
        seg_l["region"], seg_l["category"] = locked_slots[si_l]
    news_items = ordered_segments
    if show_mode == "PINK_F2F":
      save_held_achievement(package_data.get("held_for_tomorrow_achievement", ""), edition_id)
  else:
    news_items = list(deep_news_list)
    special_items = list(util_res["utility_segments"])
    brief_map = {b["source_article_id"]: b for b in slate_data["top_5_stories"]}
    for st in news_items:
      b_src = brief_map.get(st.get("source_article_id", ""))
      if b_src:
        st["story_rank"] = b_src["rank"]
        st["trp_score"] = b_src["trp_score"]
        if st.get("region") in special_regions:
          st["region"] = b_src.get("region", "INDIA")
      elif st.get("region") in special_regions:
        st["region"] = "INDIA"
    news_items.sort(key=lambda s: int(s.get("story_rank", 99)))
    ordered_segments = news_items + special_items

  package_data["top_stories"] = ordered_segments

  # Dedicated Call 2C: ZERO-DELAY 0:00.0 ~1-Minute (~55-65s) Headlines/Highlights Mini-Reel (driven by show_plan["intro"])
  def _build_dedicated_headlines_mini_reel():
    n_segs = len(ordered_segments)
    expected_turns = n_segs + 1  # Turns 0..N-1 = Segments 1..N (instant 0:00.0 hook!), Turn N = crisp launch into post-headlines bumper
    intro_target_w = int(intro_plan["target_words"])
    min_w = int(intro_plan["min_words"])
    max_w = int(intro_plan["max_words"])
    gate_max_w = int(intro_plan.get("gate_max_words") or (max_w + 15))
    launch_w_lbl = str(intro_plan.get("launch_turn_words") or "8-12")
    fest_name_intro = str((active_fest or {}).get("festival_name") or "").strip()
    fest_key_intro = str((active_fest or {}).get("festival_key") or "").strip().upper()
    _fest_greetings_map = {
        "NEW_YEAR": ("Happy New Year!", ("new year",)),
        "CHRISTMAS": ("Merry Christmas!", ("christmas",)),
        "DIWALI": ("Happy Diwali!", ("diwali", "deepavali", "kali puja")),
        "DURGA_PUJA": (
            ("Subho Bijoya!" if "bijoya" in fest_name_intro.lower() else "Happy Durga Puja!"),
            ("durga puja", "sharodiya", "bijoya", "sashthi", "saptami", "ashtami", "navami", "dashami"),
        ),
        "HOLI": ("Happy Holi!", ("holi", "dol")),
        "EID": ("Eid Mubarak!", ("eid",)),
        "SARASWATI_PUJA": ("Happy Saraswati Puja!", ("saraswati", "basant panchami")),
        "MAKAR_SANKRANTI": ("Happy Poush Sankranti!", ("sankranti", "poush")),
        "POHELA_BOISHAKH": ("Happy Pohela Boishakh!", ("pohela boishakh", "noboborsho", "bengali new year")),
        "REPUBLIC_DAY": ("Happy Republic Day!", ("republic day",)),
        "INDEPENDENCE_DAY": ("Happy Independence Day!", ("independence day",)),
        "GANDHI_JAYANTI": ("Warm regards on Gandhi Jayanti.", ("gandhi jayanti",)),
        "RAKSHA_BANDHAN": ("Happy Raksha Bandhan!", ("raksha bandhan", "rakhi")),
        "JANMASHTAMI": ("Happy Janmashtami!", ("janmashtami",)),
        "GANESH_CHATURTHI": ("Happy Ganesh Chaturthi!", ("ganesh chaturthi",)),
        "CHHATH_PUJA": ("Happy Chhath Puja!", ("chhath",)),
    }
    fest_greeting_example = ""
    fest_greeting_tokens: tuple[str, ...] = ()
    if fest_name_intro:
      fest_greeting_example, fest_greeting_tokens = _fest_greetings_map.get(
          fest_key_intro,
          (f"Happy {fest_name_intro}!", (fest_name_intro.lower(),)),
      )
      gate_max_w += 8
      launch_w_lbl = "10-16"
    if n_segs == int(intro_plan.get("card_turns") or n_segs):
      per_seg_min = int(intro_plan["per_card_min_words"])
      per_seg_max = int(intro_plan["per_card_max_words"])
    else:
      per_seg_min = max(10, max(n_segs * 10, min_w - 10) // max(1, n_segs))
      per_seg_max = max(per_seg_min + 3, (max(n_segs * 13, max_w - 10) + max(1, n_segs) - 1) // max(1, n_segs))
    active_intro_budget = {
        "segment_ranks": list(range(1, n_segs + 1)),
        "expected_turns": expected_turns,
        "target_words": intro_target_w,
        "min_words": min_w,
        "max_words": max_w,
        "gate_max_words": gate_max_w,
        "per_card_min_words": per_seg_min,
        "per_card_max_words": per_seg_max,
        "launch_turn_words": launch_w_lbl,
    }
    is_casual_show = edition_slot in ("PINK_BULLETIN", "OWLS_BOX")
    if edition_slot == "PINK_BULLETIN":
      cast_lbl = "alternating NANDINI and SOHINI (voice_accent='INDIA' ONLY)"
      bgm_default, hl_default, hl_tok, dur_lbl = "CULINARY_LIFESTYLE", "GETTING READY", "READY", "60-second Highlights Mini-Reel"
    elif edition_slot == "OWLS_BOX":
      cast_lbl = "rotating hostel roommates SHREYA, KOEL, MOHUA, RIYA, and PUJA (voice_accent='INDIA' ONLY)"
      bgm_default, hl_default, hl_tok, dur_lbl = "AMBIENT_NIGHT", "TONIGHT'S LINEUP", "LINEUP", "60-second Highlights Mini-Reel"
    elif edition_slot == "EVENING":
      cast_lbl = "alternating ANANYA and MEERA (voice_accent='INDIA' ONLY)"
      bgm_default, hl_default, hl_tok, dur_lbl = "BREAKING_TENSION", "EVENING HEADLINES", "HEADLINES", "60-second Headlines Mini-Reel"
    else:
      cast_lbl = "alternating ANANYA and MEERA (voice_accent='INDIA' ONLY)"
      bgm_default, hl_default, hl_tok, dur_lbl = "BREAKING_TENSION", "TODAY'S HEADLINES", "HEADLINES", "60-second Headlines Mini-Reel"

    story_sit_intro_block = ""
    if is_casual_show:
      sit_intro = live_grounding_data.get("todays_story_situation") or {}
      if sit_intro.get("title"):
        story_sit_intro_block = (
            f"\n### LOCKED STORY SITUATION (WEAVE INTO TURN 0 & TEASERS — ZERO GREETINGS!):\n"
            f"- **{sit_intro['title']}:** {sit_intro.get('setup', '')}\n"
            f"- Open Turn 0 (`0:00.0`) straight inside this situation as you hook Segment #1 (never say 'Welcome to' or 'Let's check'), "
            f"and let the remaining turns feel like solving/surviving this exact afternoon or night!\n"
        )

    seg_briefs = []
    for s_i, st in enumerate(ordered_segments, start=1):
      b0 = (st.get("beats") or [{}])[0]
      b_last = (st.get("beats") or [{}])[-1]
      seg_briefs.append({
          "turn_index": s_i - 1,
          "segment_rank": s_i,
          "region": st.get("region", ""),
          "category": st.get("category", ""),
          "screen_headline": str(b0.get("screen_headline") or ""),
          "key_points": [str(x) for x in (b0.get("card_takeaways") or [])[:2]],
          "gist": str(b0.get("narration") or "")[:240],
          "closing_gist": str(b_last.get("narration") or "")[:180] if b_last is not b0 else "",
      })
    s1_b0 = ((ordered_segments[0].get("beats") or [{}])[0]) if ordered_segments else {}
    s1_t0 = str(((s1_b0.get("dialogue_turns") or [{}])[0]).get("line") or s1_b0.get("narration") or "").strip()[:160]

    intro_prompt = f"""
You are producing the **ZERO-DELAY {dur_lbl}** (`VisualBeat`) for **{show_name}** ({edition_slot} | {edition_date_display}).
**CRITICAL 0:00 RETENTION LAW:** ZERO greetings, ZERO *"Good morning"*, ZERO *"It's been a long day"*, ZERO *"Let's check tonight's headlines"*! Frame 1 (`0:00.0`) lands directly on Card 01 with Segment #1's sharpest hook!
{story_sit_intro_block}
### STRICT STRUCTURAL & LENGTH CONTRACT (FROM MASTER_SHOW_PLAN — NON-NEGOTIABLE):
- **BINDING INTRO_PLAN JSON:** `{json.dumps(active_intro_budget, ensure_ascii=False)}`
- Emit **EXACTLY {expected_turns} turns** inside `dialogue_turns` targeting **{intro_target_w} words** (strict range **{min_w} to {max_w} words**, hard gate ceiling **{gate_max_w}w**) across all turns.
- **CAST:** {cast_lbl}.
- **Turns 0 to {n_segs - 1} (ONE dedicated turn per segment in EXACT forward order `segment_ranks: {active_intro_budget['segment_ranks']}` — {per_seg_min} to {per_seg_max} words EACH!):**
  - Turn `k` (`0`-indexed) MUST cover **ONLY** `segment_rank == k + 1` from `FINALIZED SEGMENTS` below so falling Card `0(k+1)` syncs 1:1 with audio (Turn 0 = Segment #1 at `0:00.0`, Turn 1 = Segment #2, ..., Turn {n_segs - 1} = Segment #{n_segs}).
  - **VARIED REHOOK CADENCE (NEVER REPEAT `[Fact] + [Question]?` ON EVERY CARD!):** Rotate distinct rehook styles across consecutive turns — mix **#2 Unexpected Twist** (blunt declarative flip), **#11 Countdown** (time ticking), **#14 Shock Result**, **#16 Sharp Contrast**, **#9 Myth-Bust**, and **#6 Guess What's Next** so the 60-second reel feels electric instead of repetitive!
  - **SHARP CURIOSITY TEASE ONLY (NO SPOILERS, ZERO VERBATIM OVERLAP WITH STORY #1 TURN 0!):** Fire ONE punchy {per_seg_min}–{per_seg_max} word hook per card without spoiling answers—and keep Turn 0 worded completely differently from Story #1's opening line (`"{s1_t0}"`)!
  - Tag EVERY turn with a distinct literal `sfx_cue` (`heartbeat`, `explosion`, `gunshot`, `slam`, `loot`, `coin`, `screech`, `wardrum`, `cheer`, `disappointed`, `cooking`, `wind`, `bells`, `sparkle`, `interface`, `crickets`, `heartwarm`, `achievement`, `impact`, `whoosh` — NEVER repeat consecutive `sfx_cue`s, NEVER tag metaphors, NEVER tag `steam_engine` unless it's a train/metro story!).
- **Turn {n_segs} ({launch_w_lbl} words, `sfx_cue: "whoosh"`):** {(f'FESTIVAL TRANSITION GREETING ({fest_name_intro}): Open this launch turn with a brief, warm greeting for {fest_name_intro} (e.g. "{fest_greeting_example}" — keep it warm and respectful if Story #1 is serious), then launch straight into Segment #1 (' + (f'"{fest_greeting_example} Alright, sit down—let\'s fix your skin first!" — NEVER say "Full breakdown starts right now"!' if edition_slot == 'PINK_BULLETIN' else (f'"{fest_greeting_example} Pull up your quilt—let\'s start right now!"' if edition_slot == 'OWLS_BOX' else f'"{fest_greeting_example} Full breakdown starts right now."')) + ').') if fest_greeting_example else ('Crisp launch straight into Segment #1 (' + ('in-scene sisterly launch like "Alright, sit down—let\'s fix your skin first!" — NEVER say "Full breakdown starts right now"!' if edition_slot == 'PINK_BULLETIN' else ('cozy hostel launch like "Pull up your quilt—let\'s start right now!"' if edition_slot == 'OWLS_BOX' else 'crisp anchor launch like "Full breakdown starts right now."')) + ') — ZERO festival or holiday greetings today.')} ZERO "Save" ask here!

Set `beat_number: 1`, `card_style: "HOOK_CARD"`, `bgm_mood: "{bgm_default}"`, `screen_headline: "{hl_default}"`, `highlight_words: ["{hl_tok}"]`, `card_takeaways: ["{dur_lbl}"]`.
Write clean, grammatically spotless Kolkata Indian English with expressive punctuation (`...`, `—`, `?!`, `?`, `!`).

FINALIZED SEGMENTS (EXACT FORWARD ORDER 1..{n_segs}):
{json.dumps(seg_briefs, ensure_ascii=False)}
"""
    def _validate_intro_only(d: dict) -> AuditReport:
      rep = AuditReport()
      ts = d.get("dialogue_turns") or []
      w_cnt = sum(len(str(t.get("line") or "").split()) for t in ts)

      if len(ts) != expected_turns:
        rep.add_defect(
            gate="INTRO_TURN_COUNT", exact_path="dialogue_turns",
            offending_value=f"{len(ts)} turns (need EXACTLY {expected_turns})",
            why_it_failed=f"Intro has {len(ts)} turns, but visual card sync requires EXACTLY {expected_turns} turns.",
            how_to_fix=f"Emit EXACTLY {expected_turns} turns (Turns 0..{expected_turns - 2} = 1 per segment in forward order + Turn {expected_turns - 1} = launch line).",
            severity=30, category="STRUCTURAL",
        )

      if w_cnt < min_w:
        gap_i = min_w - w_cnt
        rep.add_defect(
            gate="WORD_FLOOR", exact_path="dialogue_turns",
            offending_value=f"{w_cnt}w < {min_w}w (target {intro_target_w}w)",
            why_it_failed=f"Intro is {gap_i} words too short ({w_cnt}w vs {min_w}-{gate_max_w}w).",
            how_to_fix=f"Expand the shortest card teasers by +{gap_i + 8} concrete words total so total sits near {intro_target_w}w (strictly {min_w}-{gate_max_w}w).",
            severity=min(22, max(6, gap_i // 3 + 4)), category="CREATIVE",
        )
      elif w_cnt > gate_max_w:
        over_i = w_cnt - gate_max_w
        rep.add_defect(
            gate="WORD_CEILING", exact_path="dialogue_turns",
            offending_value=f"{w_cnt}w > {gate_max_w}w (target {intro_target_w}w)",
            why_it_failed=f"Intro is {over_i} words too long ({w_cnt}w vs {min_w}-{gate_max_w}w).",
            how_to_fix=f"Trim -{over_i + 8} excess words from the longest teasers so total lands near {intro_target_w}w (strictly {min_w}-{gate_max_w}w).",
            severity=min(22, max(6, over_i // 3 + 4)), category="CREATIVE",
        )

      if ts:
        t0_raw = str(ts[0].get("line") or "").strip()
        t0_low = t0_raw.lower()
        if re.search(r"^(?:good\s+morning|it'?s\s+been\s+a\s+long|welcome\s+to|let'?s\s+check\s+what\s+made)", t0_low):
          rep.add_defect(
              gate="INTRO_TURN0", exact_path="dialogue_turns[0].line", offending_value=t0_raw[:75],
              why_it_failed="Turn 0 opened with a banned throat-clearing greeting.",
              how_to_fix="Rewrite ONLY `dialogue_turns[0].line` to hook straight into Segment #1 at 0:00.0 with zero greeting.",
              severity=16, category="CREATIVE",
          )
        if s1_t0 and headlines_match(t0_low, s1_t0, threshold=0.60):
          rep.add_defect(
              gate="INTRO_DUPLICATE", exact_path="dialogue_turns[0].line", offending_value=t0_raw[:75],
              why_it_failed="Turn 0 was >=60% identical to Story #1's opening line.",
              how_to_fix=f"Rewrite ONLY `dialogue_turns[0].line` with completely fresh wording (<60% overlap with `{s1_t0[:90]}`).",
              severity=16, category="CREATIVE",
          )
        bad_wait_idxs = [
            f"dialogue_turns[{ti}].line"
            for ti, t in enumerate(ts)
            if re.match(r"^(?:wait|hold\s+on)\b", str(t.get("line") or "").strip(), re.I)
        ]
        if bad_wait_idxs:
          rep.add_defect(
              gate="CLICHE_OPENER", exact_path=", ".join(bad_wait_idxs), offending_value="Wait / Hold on opener",
              why_it_failed=f"Intro turn(s) {bad_wait_idxs} started with banned cliché 'Wait' or 'Hold on'.",
              how_to_fix=f"Remove 'Wait'/'Hold on' from {', '.join(bad_wait_idxs)} and open directly with the hook.",
              severity=10, category="CREATIVE",
          )
        allowed_intro_spks = (
            {"NANDINI", "SOHINI"} if edition_slot == "PINK_BULLETIN"
            else ({"SHREYA", "KOEL", "MOHUA", "RIYA", "PUJA"} if edition_slot == "OWLS_BOX" else {"ANANYA", "MEERA"})
        )
        _dangling_intro_re = re.compile(r"(?:\b(?:the|a|an|of|and|or|but|from|into|that|which)|(?<!on\s)\btrack)\s*[.!?]?$", re.I)
        intro_blob_c = json.dumps(d, ensure_ascii=False)
        m_ph_i = re.search(r"\[(?:Full Name|Exact |Use verified)[^\]]*\]|[\u0980-\u09FF]+", intro_blob_c, re.I)
        if m_ph_i:
          rep.add_defect(
              gate="PLACEHOLDER", exact_path="intro_beat", offending_value=m_ph_i.group(0),
              why_it_failed=f"Intro contains literal placeholder or Bengali Unicode (`{m_ph_i.group(0)}`).",
              how_to_fix="Use strictly verified English Latin text inside `intro_beat`.",
              severity=25, category="STRUCTURAL",
          )
        for ti_c, t_c in enumerate(ts):
          spk_i = str(t_c.get("speaker") or "").strip().upper()
          acc_i = str(t_c.get("voice_accent") or "INDIA").strip().upper()
          ln_i = str(t_c.get("line") or "").strip()
          if spk_i not in allowed_intro_spks or acc_i != "INDIA":
            rep.add_defect(
                gate="CAST_PURITY", exact_path=f"dialogue_turns[{ti_c}]",
                offending_value=f"{spk_i}/{acc_i}",
                why_it_failed=f"Intro turn {ti_c} used unauthorized speaker/accent `{spk_i}`/`{acc_i}`.",
                how_to_fix=f"Use strictly {sorted(allowed_intro_spks)} with `voice_accent: 'INDIA'` in `intro_beat`.",
                severity=18, category="STRUCTURAL",
            )
          if re.search(r"\b(?:save\s+this\s+reel|bookmark\s+this\s+reel|hit\s+save)\b", ln_i, re.I):
            rep.add_defect(
                gate="INTRO_SAVE_BAN", exact_path=f"dialogue_turns[{ti_c}].line", offending_value=ln_i[:65],
                why_it_failed="Intro included a forbidden 'Save/Bookmark this reel' ask.",
                how_to_fix=f"Remove the save/bookmark ask from `dialogue_turns[{ti_c}].line`.",
                severity=12, category="CREATIVE",
            )
          if edition_slot == "PINK_BULLETIN" and re.search(r"\bfull\s+breakdown\s+starts\s+right\s+now\b", ln_i, re.I):
            rep.add_defect(
                gate="TONE_JARGON", exact_path=f"dialogue_turns[{ti_c}].line", offending_value=ln_i[:65],
                why_it_failed="Pink Bulletin intro used banned news-presenter line 'Full breakdown starts right now'.",
                how_to_fix="Replace with a warm in-scene sisterly launch line.",
                severity=12, category="CREATIVE",
            )
          if ln_i and _dangling_intro_re.search(ln_i):
            rep.add_defect(
                gate="TRUNCATED_LINE", exact_path=f"dialogue_turns[{ti_c}].line", offending_value=ln_i[-45:],
                why_it_failed=f"Intro line ended on a dangling incomplete word (`{ln_i[-35:]}`).",
                how_to_fix=f"Complete `dialogue_turns[{ti_c}].line` cleanly with a full closing word.",
                severity=15, category="STRUCTURAL",
            )
        if fest_greeting_tokens and len(ts) == expected_turns:
          last_ln_raw = str(ts[-1].get("line") or "").strip()
          if not any(tok in last_ln_raw.lower() for tok in fest_greeting_tokens):
            rep.add_defect(
                gate="FESTIVAL_GREETING",
                exact_path=f"dialogue_turns[{len(ts) - 1}].line",
                offending_value=last_ln_raw[:75],
                why_it_failed=f"Today is {fest_name_intro}, so the final intro-to-detail transition turn must include a brief {fest_name_intro} greeting.",
                how_to_fix=f"Keep Turns 0..{len(ts) - 2} intact and open `dialogue_turns[{len(ts) - 1}].line` with a short greeting like `{fest_greeting_example}` right before launching into Segment #1.",
                severity=16,
                category="CREATIVE",
            )

      if not rep.passed:
        print(
            f"[Step 2 | 0:00 Mini-Reel Audit] score={rep.fitness_score}/100 | {len(rep.defects)} defect(s): {[x['gate'] for x in rep.defects]}",
            flush=True,
        )
      return rep

    _fest_gate_2c = (
        f"5. **Festival Transition Greeting (`{fest_name_intro}`):** The final launch turn (`dialogue_turns[{expected_turns - 1}]`) MUST include a short greeting for **{fest_name_intro}** (e.g. `{fest_greeting_example}`) right before transitioning into Detail Segment #1.\n"
        if fest_greeting_example
        else ""
    )
    gate_2c_block = (
        f"\n### HARD VALIDATION GATES — CALL 2C ZERO-DELAY INTRO (FROM MASTER_SHOW_PLAN — AUTO-REJECTED IF ANY RULE FAILS):\n"
        f"1. **Exact Turn Count:** Emit **EXACTLY {expected_turns}** items in `dialogue_turns` (strict 1:1 visual sync for `segment_ranks: {active_intro_budget['segment_ranks']}` + launch turn).\n"
        f"2. **Strict Word Range:** Total spoken words across all {expected_turns} turns MUST be strictly between **{min_w} and {gate_max_w} words** (target **{intro_target_w}w**, ideal **{min_w}–{max_w}w**).\n"
        f"3. **Zero Throat-Clearing Turn 0:** Turn 0 MUST NOT start with `'Good morning'`, `'It's been a long'`, `'Welcome to'`, or `'Let's check what made'` — hook straight into Story/Segment #1.\n"
        f"4. **Anti-Duplicate Turn 0:** Turn 0 MUST stay **<60% similar** to Story #1's opening line (write a distinct teaser, never repeat or closely paraphrase): {json.dumps(s1_t0, ensure_ascii=False)}\n"
        f"{_fest_gate_2c}"
    )
    print(
        f"[Step 2 | Call 2C] Building zero-delay 0:00.0 {dur_lbl} ({expected_turns} turns, {min_w}-{max_w}w)...",
        flush=True,
    )
    rebuilt_ib = call_gemini_structured(
        keys=keys,
        prompt=intro_prompt + gate_2c_block,
        schema_cls=VisualBeat,
        validator_fn=_validate_intro_only,
        stage_label="Gemini Call 2C - Zero-Delay Headlines Mini-Reel",
        temperature=0.45,
    )
    rebuilt_ib["screen_tag"] = show_name
    package_data["intro_beat"] = rebuilt_ib

  _build_dedicated_headlines_mini_reel()

  # Sync beat.narration cleanly from dialogue_turns for multi-voice shows
  all_sync_beats = [package_data.get("intro_beat"), package_data.get("outro_beat")]
  for st in ordered_segments:
    all_sync_beats.extend(st.get("beats", []))
  for sb in all_sync_beats:
    if isinstance(sb, dict) and sb.get("dialogue_turns"):
      joined_lines = " ".join(
          str(t.get("line", "")).strip() for t in sb["dialogue_turns"] if str(t.get("line", "")).strip()
      )
      if joined_lines:
        sb["narration"] = joined_lines

  # Guarantee every beat's highlight_words actually appear inside its screen_headline
  all_beats_ref = [package_data["intro_beat"], package_data["outro_beat"]]
  for st in ordered_segments:
    all_beats_ref.extend(st.get("beats", []))
  _emoticon_toks = {":P", ":D", ":)", ":/", "?!"}
  _flat_actor_words = {
      "us", "usa", "india", "bengal", "kolkata", "dhaka", "tel", "aviv", "israel", "bangladesh",
      "pakistan", "got", "in", "sale", "deal", "options", "trading", "stock", "stocks",
      "today", "tonight", "news", "morning", "evening",
  }
  for b_ref in all_beats_ref:
    raw_hl_toks = [t for t in str(b_ref.get("screen_headline", "")).upper().split() if t]
    clean_hl_toks = [
        t if t in _emoticon_toks else t.strip(".,!?:;\"'…—–-")
        for t in raw_hl_toks
        if (t in _emoticon_toks or t.strip(".,!?:;\"'…—–-"))
    ]
    clean_hl_set = set(clean_hl_toks)
    valid_hl = []
    for phrase in (b_ref.get("highlight_words") or []):
      for tok in str(phrase).upper().split():
        clean_k = tok if tok in _emoticon_toks else tok.strip(".,!?:;\"'…—–-")
        if clean_k in clean_hl_set and clean_k not in valid_hl:
          valid_hl.append(clean_k)
    # Strip flat city/helper highlights whenever a real punch/emoticon token exists in the title
    non_flat_hl = [w for w in valid_hl if w in _emoticon_toks or w.lower() not in _flat_actor_words]
    if non_flat_hl:
      valid_hl = non_flat_hl
    else:
      valid_hl = []
    if not valid_hl:
      emo_in_hl = [w for w in clean_hl_toks if w in _emoticon_toks]
      if emo_in_hl:
        valid_hl = emo_in_hl[:1]
      else:
        punch_fb = [
            w for w in clean_hl_toks
            if len(w) >= 3 and w.lower() not in STOPWORDS and w.lower() not in _flat_actor_words
        ]
        if not punch_fb:
          punch_fb = [w for w in clean_hl_toks if len(w) >= 3 and w.lower() not in STOPWORDS]
        valid_hl = punch_fb[-2:] if len(punch_fb) >= 2 else punch_fb
    b_ref["highlight_words"] = valid_hl[:2]

  total_news = len(news_items)
  for idx, st in enumerate(ordered_segments, start=1):
    st["story_rank"] = idx
    reg = st.get("region", "INDIA")
    if reg not in special_regions:
      reg_label = reg.replace("_", " ")
      for beat in st.get("beats", []):
        beat["screen_tag"] = f"{reg_label} • {idx} OF {total_news}"
    else:
      for b_idx, beat in enumerate(st.get("beats", [])):
        if show_mode in ("PINK_F2F", "OWLS_ADDA"):
          if idx == len(ordered_segments):
            beat["screen_tag"] = f"BONUS • {idx} OF {len(ordered_segments)}"
          else:
            beat["screen_tag"] = f"{st.get('category', reg)} • {idx} OF {len(ordered_segments)}"
        # Give multi-topic special beats distinct visual themes & icons
        if reg == "WEATHER" and edition_slot == "MORNING":
          if b_idx == 1:
            beat["beat_region"] = "BULLION"
            beat["beat_category"] = "GOLD, PLATINUM & GEMS"
          elif b_idx == 2:
            beat["beat_region"] = "MARKETS"
            beat["beat_category"] = "MARKET OPEN"
        elif reg == "BULLION" and edition_slot == "EVENING":
          if b_idx == 0:
            beat["beat_region"] = "MARKETS"
            beat["beat_category"] = "CLOSING BELL"
          else:
            beat["beat_region"] = "BULLION"
            beat["beat_category"] = "GOLD, PLATINUM & GEMS"
        elif reg == "WEATHER" and edition_slot == "EVENING":
          if b_idx == 1:
            beat["beat_region"] = "CULINARY"
            beat["beat_category"] = "20-MIN DINNER"
          elif b_idx == 2:
            beat["beat_region"] = "WELLNESS"
            beat["beat_category"] = "TOMORROW WATCH"
        elif reg == "REMEDY" and edition_slot == "OWLS_BOX":
          b_txt_r = f"{beat.get('screen_headline', '')} {beat.get('narration', '')}"
          is_rashi_beat = (
              str(beat.get("beat_region") or "").upper() == "ASTROLOGY"
              or bool(re.search(r"\b(mesh|brisha|mithun|karkat|singha|kanya|tula|vrishchik|dhanu|makar|kumbha|meen|rashi|zodiac)\b", b_txt_r, re.I))
              or (b_idx == len(st.get("beats", [])) - 1 and b_idx >= 1)
          )
          if is_rashi_beat:
            beat["beat_region"] = "ASTROLOGY"
            beat["beat_category"] = "12 RASHI SNEAK PEEK"
        elif reg == "OTT" and edition_slot in ("PINK_BULLETIN", "OWLS_BOX"):
          b_txt_o = f"{beat.get('screen_headline', '')} {beat.get('narration', '')} {' '.join(beat.get('visual_stats') or [])}"
          if str(beat.get("beat_region") or "").upper() == "ANIME" or re.search(r"\b(anime|crunchyroll|muse\s+india|litrpg|isekai|manga|shonen|seinen)\b", b_txt_o, re.I):
            beat["beat_region"] = "ANIME"
            beat["beat_category"] = "ANIME SPOTLIGHT"
        elif reg == "WEATHER" and b_idx >= 1 and edition_slot == "OWLS_BOX":
          wc_cat = ((live_grounding_data.get("todays_bone_blueprint") or {}).get("bone_categories") or {}).get("WELLNESS") or "MIDNIGHT WILDCARD"
          beat["beat_region"] = "WELLNESS"
          beat["beat_category"] = str(wc_cat).upper()[:24]
        if show_mode == "NEWS":
          eff_cat_lbl = str(beat.get("beat_category") or st.get("category") or reg).upper()
          beat["screen_tag"] = f"{eff_cat_lbl} • SPECIAL"

  # Deterministically attach ALL live city temperatures (MIN / MAX °C) to every WEATHER beat
  w_src = (
      live_grounding_data.get("live_kolkata_and_india_weather")
      or live_grounding_data.get("kolkata_and_regional_weather")
      or {}
  )
  if w_src:
    def _build_temp_rows(city_keys: list[tuple[str, str]]) -> list[dict]:
      rows = []
      for full_k, short_lbl in city_keys:
        info = w_src.get(full_k)
        if not info:
          continue
        t_min = info.get("last_night_or_tonight_chill_min_c")
        max_key = "tomorrow_afternoon_warm_max_c" if edition_slot == "EVENING" else "today_afternoon_warm_max_c"
        t_max = info.get(max_key) or info.get("today_afternoon_warm_max_c")
        if t_min is None and t_max is None:
          continue
        rows.append({
            "city": short_lbl,
            "min_c": f"{float(t_min):.1f}°" if t_min is not None else "--",
            "max_c": f"{float(t_max):.1f}°C" if t_max is not None else "--",
        })
      return rows

    east_cities = [
        ("Kolkata - Alipore", "KOL: ALIPORE"),
        ("Kolkata - Dum Dum", "KOL: DUM DUM"),
        ("Kolkata - Salt Lake", "KOL: SALT LAKE"),
        ("Kolkata - Behala", "KOL: BEHALA"),
        ("Puri (Odisha Coast)", "PURI"),
        ("Darjeeling (WB Hills)", "DARJEELING"),
        ("Shantiniketan (Bolpur)", "SHANTINIKETAN"),
        ("Siliguri (North Bengal)", "SILIGURI"),
        ("Durgapur (West Bengal)", "DURGAPUR"),
        ("Malda (North Bengal)", "MALDA"),
    ]
    india_cities = [
        ("Shimla (Himachal Hills)", "SHIMLA"),
        ("New Delhi", "NEW DELHI"),
        ("Mumbai", "MUMBAI"),
        ("Bengaluru", "BENGALURU"),
        ("Chennai", "CHENNAI"),
        ("Hyderabad", "HYDERABAD"),
        ("Varanasi", "VARANASI"),
    ]
    all_weather_cities = east_cities + india_cities
    weather_beats = [
        beat for st in ordered_segments for beat in st.get("beats", [])
        if str(beat.get("beat_region") or st.get("region", "")).upper() == "WEATHER"
    ]
    if len(weather_beats) >= 2:
      weather_beats[0]["weather_grid"] = _build_temp_rows(east_cities)
      weather_beats[1]["weather_grid"] = _build_temp_rows(india_cities)
    elif len(weather_beats) == 1:
      weather_beats[0]["weather_grid"] = _build_temp_rows(all_weather_cities)

  sanitize_package_hygiene(package_data, live_grounding_data, edition_slot)

  main_ids = []
  for st in ordered_segments:
    main_ids.append(st["source_article_id"])
    main_ids.extend(st.get("related_article_ids", []))
  if show_mode != "NEWS":
    for brief in slate_data.get("top_5_stories", []):
      if brief.get("source_article_id"):
        main_ids.append(brief["source_article_id"])
      main_ids.extend(brief.get("related_article_ids", []))

  # Also mark scraped utility Food/Travel/Astrology DB rows actually used in spoken narration so they stay blocked 31+ days
  all_spoken_toks = normalize_tokens(
      " ".join(str(b.get("narration") or "") for st in ordered_segments for b in (st.get("beats") or []))
  )
  for util_k in ("scraped_food_sources", "scraped_travel_sources", "scraped_astrology_sources"):
    for u_item in (live_grounding_data.get(util_k) or []):
      u_aid = str(u_item.get("article_id") or "").strip()
      u_toks = normalize_tokens(f"{u_item.get('title_en', '')} {u_item.get('event_fingerprint', '')}")
      if u_aid and len(u_toks & all_spoken_toks) >= 2:
        main_ids.append(u_aid)

  main_id_set = set(main_ids)
  main_story_refs = [
      (
          f"{st.get('category_slug', '')} {st['beats'][0].get('screen_headline', '')} {st['beats'][0].get('narration', '')[:160]}".lower(),
          normalize_tokens(f"{st.get('category_slug', '')} {st['beats'][0].get('screen_headline', '')} {st['beats'][0].get('narration', '')[:160]}"),
      )
      for st in ordered_segments
      if st.get("beats") and str(st.get("region", "")).upper() not in special_regions
  ]
  for brief in slate_data.get("top_5_stories", []):
    for rel in (brief.get("related_news_items") or []):
      r_hl = str(rel.get("headline") or "").strip() if isinstance(rel, dict) else ""
      if r_hl:
        main_story_refs.append((r_hl.lower(), normalize_tokens(r_hl)))

  aired_ticker_refs = [
      (
          f"{rec.get('event_fingerprint', '')} {rec.get('category_slug', '')} {rec.get('headline', '')}".lower(),
          normalize_tokens(f"{rec.get('event_fingerprint', '')} {rec.get('category_slug', '')} {rec.get('headline', '')}"),
      )
      for rec in recently_aired_history
  ]

  def _ticker_overlaps_main(hl: str) -> bool:
    h_low, h_tok = hl.lower(), normalize_tokens(hl)
    if any(
        len(h_tok & m_tok) >= 3 or _fast_headlines_match(h_low, h_tok, m_low, m_tok, threshold=0.42)
        for m_low, m_tok in main_story_refs
    ):
      return True
    # Block yesterday's already-aired stories from recycling in the top HIGHLIGHTS ticker!
    return any(
        len(h_tok & a_tok) >= 3 or _fast_headlines_match(h_low, h_tok, a_low, a_tok, threshold=0.42)
        for a_low, a_tok in aired_ticker_refs
    )

  merged_tickers = package_data.get("ticker_items") or slate_data.get("ticker_items", [])
  clean_tickers = []
  for t in merged_tickers:
    raw_th = re.sub(
        r"\s*[-|–—]\s*(?:SCROLL\.IN|THE\s+HINDU|NDTV|TOI|HT|REUTERS|PTI|ANI|BBC|CNN|LIVEMINT|IDIVA|FEMINA\.IN|HIGHSNOBIETY|NEWS18)\s*$",
        "",
        str(t.get("headline") or ""),
        flags=re.I,
    ).strip()
    if (
        t.get("article_id") not in main_id_set
        and raw_th
        and not _ticker_overlaps_main(raw_th)
        and not re.search(r"\b(FELICITATES|INSTITUTION|LAUNCHES|INAUGURATES|DAILY\s+HOROSCOPE|ZODIAC\s+SIGNS|WEST\s+BENGAL\s+WEATHER)\b", raw_th, re.I)
    ):
      t_clean = dict(t)
      t_clean["headline"] = raw_th
      clean_tickers.append(t_clean)
  used_t_ids = {t.get("article_id") for t in clean_tickers} | main_id_set
  if show_mode != "NEWS":
    # Keep Pink Bulletin / Owl's Box ticker strictly on-theme (zero politics, leaders, geopolitics, bank outages, or crime)
    off_theme_re = re.compile(
        r"\b(BABOONS?|SAHARA|STEROIDS?|BODYBUILD|MURDER|RAPE|ARRESTED|POLICE|BJP|TMC|CONGRESS|PARLIAMENT|"
        r"TRUMP|MODI|PM\b|BURNHAM|BIDEN|PUTIN|ZELENSKY|NETANYAHU|IRAN|ISRAEL|UKRAINE|RUSSIA|KUWAIT|GAZA|"
        r"BANK\s+OUTAGE|UPI|ATM|RBI|TIGER\s+HUNT|TERROR|BLAST|SCAM|FIRING|SEPSIS|DIES|DIED|DEATH|DEAD|HOSPITAL|"
        r"PREMATURE|SUICIDE|CRASH|KILLED|INJURY|INJURED|ICU|ACCIDENT|DEADLY|STROKE|ACCUSES|JAGAN|SHARMILA|"
        r"REDDY|PROPERTY\s+SHARE|MINISTER|MLA|MP\b|ELECTION|COURT|FIR|SARKARITEL|WISEVOTER)\b",
        re.I,
    )
    clean_tickers = [t for t in clean_tickers if not off_theme_re.search(t.get("headline", ""))]
    used_t_ids = {t.get("article_id") for t in clean_tickers} | main_id_set
    topic_cands = [
        c for c in candidates
        if c.get("bucket", "NEWS") != "NEWS"
        and c.get("lang", "en") == "en"
        and not str(c.get("source", "")).startswith("r/")
        and "reddit" not in str(c.get("title", "")).lower()
        and c["article_id"] not in used_t_ids
        and not off_theme_re.search(c.get("title", ""))
    ]
    for cand in topic_cands:
      if len(clean_tickers) >= 15:
        break
      raw_t_cand = str(cand.get("canonical_en") or cand.get("title") or "")
      if re.search(r"[\u0900-\u0D7F]", raw_t_cand):
        continue
      h_clean = re.sub(r"\s+", " ", raw_t_cand).strip().upper()
      if 20 <= len(h_clean) <= 95:
        clean_tickers.append({"article_id": cand["article_id"], "headline": h_clean})
        used_t_ids.add(cand["article_id"])
  elif len(clean_tickers) < 15:
    soft_noise_re = re.compile(r"\b(WEDDINGS?|FILM FEST|CENTENARY|FELICITATES|INAUGURATES|KIFF|DOCU)\b", re.I)
    buckets = {
        r: [
            c for c in candidates
            if c.get("region") == r and c.get("lang", "en") == "en"
            and c["article_id"] not in used_t_ids
            and not soft_noise_re.search(c.get("title", ""))
        ]
        for r in ("WEST_BENGAL", "INDIA", "WORLD")
    }
    while len(clean_tickers) < 15 and any(buckets.values()):
      for r in ("WEST_BENGAL", "INDIA", "WORLD"):
        while buckets[r] and len(clean_tickers) < 15:
          cand = buckets[r].pop(0)
          raw_t_n = str(cand.get("canonical_en") or cand.get("title") or "")
          if re.search(r"[\u0900-\u0D7F]", raw_t_n):
            continue
          h_clean = re.sub(r"\s+", " ", raw_t_n).strip().upper()
          if 25 <= len(h_clean) <= 95 and not _ticker_overlaps_main(h_clean):
            clean_tickers.append({"article_id": cand["article_id"], "headline": h_clean})
            used_t_ids.add(cand["article_id"])
            break

  package_data["ticker_items"] = clean_tickers[:15]
  package_data["ticker_headlines"] = [t["headline"] for t in package_data["ticker_items"]]

  with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(package_data, f, indent=2, ensure_ascii=False)

  aired_records = []
  for st in ordered_segments:
    beats_list = st.get("beats") or []
    if not beats_list:
      continue
    st_reg = str(st.get("region", "")).upper()
    if show_mode != "NEWS":
      all_hls = " | ".join(b.get("screen_headline", "").strip() for b in beats_list if b.get("screen_headline"))
      all_chips = " | ".join(
          str(ch).strip() for b in beats_list for ch in (b.get("screen_bullets") or []) if str(ch).strip()
      )
      all_tk = " ; ".join(
          str(tk).strip() for b in beats_list for tk in (b.get("card_takeaways") or []) if str(tk).strip()
      )
      aired_records.append({
          "category_slug": st.get("category_slug") or st.get("category") or st_reg,
          "headline": (all_hls or beats_list[0].get("screen_headline", ""))[:180],
          "summary": f"CHIPS: {all_chips} | POINTS: {all_tk}"[:260],
          "event_fingerprint": f"{st.get('category_slug') or st_reg} | {beats_list[0].get('screen_headline', '')}"[:220],
      })
    elif st_reg not in special_regions:
      fp_save = cand_fp_by_id.get(str(st.get("source_article_id") or ""), "")
      if not fp_save:
        fp_save = f"{st.get('category_slug', '')} | {beats_list[0]['screen_headline']}"
      aired_records.append({
          "category_slug": st.get("category_slug", ""),
          "headline": beats_list[0]["screen_headline"],
          "summary": " ".join(str(b.get("narration", "")).strip() for b in beats_list[:2])[:480],
          "event_fingerprint": fp_save,
      })
    else:
      # Also log rotating special-segment dinners, tours & remedies so they never repeat back-to-back
      for b_sp in beats_list:
        b_sp_reg = str(b_sp.get("beat_region") or st_reg).upper()
        if b_sp_reg in ("CULINARY", "REMEDY", "TRAVEL"):
          aired_records.append({
              "category_slug": b_sp_reg,
              "headline": str(b_sp.get("screen_headline", ""))[:180],
              "summary": str(b_sp.get("narration", ""))[:260],
          })
  # Log locked Bone categories into aired_stories as well as assets/evergreen_history.json
  bone_bp = live_grounding_data.get("todays_bone_blueprint") or {}
  for b_slot, b_cat in (bone_bp.get("bone_categories") or {}).items():
    aired_records.append({
        "category_slug": f"{edition_slot}_BONE",
        "headline": f"{b_slot}:{b_cat}",
        "summary": f"Bone category drawn for {edition_slot}: {b_cat}",
    })

  ticker_ids = [
      t["article_id"] for t in package_data.get("ticker_items", []) if t.get("article_id")
  ]
  mark_edition_usage(edition_id, main_ids, ticker_ids, aired_story_records=aired_records)
  record_metric_history(edition_id, edition_slot, live_grounding_data, deep_research_dossier)
  record_evergreen_history(package_data, edition_slot=edition_slot)
  if show_mode in ("PINK_F2F", "OWLS_ADDA"):
    record_blueprint_categories(live_grounding_data.get("todays_bone_blueprint") or {})

  all_narration = [package_data["intro_beat"]["narration"]]
  for st in ordered_segments:
    for b in st["beats"]:
      all_narration.append(b["narration"])
  all_narration.append(package_data["outro_beat"]["narration"])
  total_words = len(" ".join(all_narration).split())

  print(
      f"\nSaved {OUTPUT_JSON} | Edition: {edition_id} | Spoken Words: {total_words} "
      f"(Plan: {plan_meta.get('target_total_words', '?')}w @ {plan_meta.get('target_wpm', '?')} WPM / "
      f"~{plan_meta.get('planned_total_minutes', '?')}m | Window {plan_meta.get('word_floor', '?')}-{plan_meta.get('word_cap', '?')}w)"
  )
  for st in ordered_segments:
    if st.get("region") in special_regions:
      print(f"  #{st['story_rank']} [SPECIAL | {st['category']}] -> {st['beats'][0]['screen_headline']}")
    else:
      breakdown = (
          f"Base {st.get('base_virality_score', '?')} + "
          f"Region {st.get('region_weight', '?')} + "
          f"Tier {st.get('archetype_weight', '?')} + "
          f"Buzz {st.get('buzz_weight', '?')}"
      )
      print(
          f"  #{st['story_rank']} [{st['region']} | lang:{st.get('source_lang', 'en')} | "
          f"{st['front_page_tier']} | TOTAL {st['trp_score']}/100 ({breakdown})]"
      )
      print(f"     Headline: {st['beats'][0]['screen_headline']}")

  return package_data


if __name__ == "__main__":
  arg_slot = sys.argv[1] if len(sys.argv) > 1 else ""
  generate_broadcast_package(arg_slot)