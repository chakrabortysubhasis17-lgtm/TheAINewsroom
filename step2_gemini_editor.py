from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
import json
import os
import re
import sqlite3
import sys
import time
from typing import Any, List, Optional

from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
import requests

DB_PATH = "news_pipeline.db"
OUTPUT_JSON = "broadcast_package.json"
CREDENTIALS_PATH = r"D:\Projects\AINewsroom\api_credentials.json"
MODEL_CANDIDATES = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
IST = timezone(timedelta(hours=5, minutes=30))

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

# 12-Hr Hard News (MORNING & EVENING) + 24-Hr Flagship All-Female Shows (PINK_BULLETIN & OWLS_BOX)
EDITION_CONFIG = {
    "MORNING": {
        "show_name": "MORNING EDITION",
        "mode": "NEWS",
        "max_seconds": 480,
        "news_count": 5,
        "word_min": 860,
        "word_max": 940,
        "bonus_label": "5m Emotional Top 5 News + 2m Panchang & 12-Rashi + 1m Kolkata Weather, Bullion & Market Open/Stock Setups",
    },
    "PINK_BULLETIN": {
        "show_name": "THE PINK BULLETIN",
        "mode": "PINK_F2F",
        "max_seconds": 660,
        "news_count": 6,
        "word_min": 1120,
        "word_max": 1260,
        "bonus_label": "Intimate F-to-F (Nandini & Sohini): Weather Beauty + Global Beauty + Indian Fashion (15-45) + Selfie Tips + Women's OTT/Anime + 1 Achievement (+1 Teased)",
    },
    "EVENING": {
        "show_name": "EVENING EDITION",
        "mode": "NEWS",
        "max_seconds": 480,
        "news_count": 5,
        "word_min": 860,
        "word_max": 940,
        "bonus_label": "5m Emotional Top 5 News + 1m Closing Bell & Kolkata Gold/Silver + 1.2m 48-Hr Bengal & India Weather + 0.8m Michelin Dinner & Tomorrow Watchlist",
    },
    "OWLS_BOX": {
        "show_name": "OWL'S BOX",
        "mode": "OWLS_ADDA",
        "max_seconds": 690,
        "news_count": 6,
        "word_min": 1180,
        "word_max": 1340,
        "bonus_label": "All-Female Late-Night Adda (Shreya, Koel & Mohua): OTT & Anime (/10) + Sports + Indian Travel + Weather Adda + Comeback Story + Home Remedies & 12-Rashi",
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
  cities = {
      "Kolkata (South Bengal)": (22.5726, 88.3639),
      "Siliguri & North Bengal": (26.7271, 88.3953),
      "New Delhi (North)": (28.6139, 77.2090),
      "Mumbai (West)": (19.0760, 72.8777),
      "Bengaluru (South)": (12.9716, 77.5946),
      "Chennai (South)": (13.0827, 80.2707),
      "Guwahati (Northeast)": (26.1445, 91.7362),
      "Patna (East Plains)": (25.5941, 85.1376),
  }
  print(f"[Step 2 | Weather] Fetching live 2-day Open-Meteo forecast for {len(cities)} Indian cities...", flush=True)
  results = {}
  for c_idx, (city, (lat, lon)) in enumerate(cities.items(), start=1):
    print(f"[Step 2 | Weather {c_idx}/{len(cities)}] {city}...", flush=True)
    try:
      url = (
          f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
          f"&current=temperature_2m,relative_humidity_2m,wind_speed_10m"
          f"&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max"
          f"&timezone=Asia%2FKolkata&forecast_days=2"
      )
      r = requests.get(url, timeout=6).json()
      cur = r.get("current", {})
      daily = r.get("daily", {})
      results[city] = {
          "current_temp_c": cur.get("temperature_2m"),
          "humidity_pct": cur.get("relative_humidity_2m"),
          "wind_kmh": cur.get("wind_speed_10m"),
          "today_max_c": (daily.get("temperature_2m_max") or [None])[0],
          "today_min_c": (daily.get("temperature_2m_min") or [None])[0],
          "rain_prob_pct": (daily.get("precipitation_probability_max") or [None])[0],
          "tomorrow_max_c": (daily.get("temperature_2m_max") or [None, None])[1],
          "tomorrow_min_c": (daily.get("temperature_2m_min") or [None, None])[1],
          "tomorrow_rain_pct": (daily.get("precipitation_probability_max") or [None, None])[1],
      }
    except Exception:
      continue
  return results


def fetch_topic_headlines(keywords: List[str], db_path: str = DB_PATH, limit: int = 10) -> List[str]:
  if not os.path.isfile(db_path):
    return []
  conn = sqlite3.connect(db_path)
  where_clause = " OR ".join(["title LIKE ?" for _ in keywords])
  params = [f"%{kw}%" for kw in keywords]
  rows = conn.execute(
      f"SELECT title FROM articles WHERE {where_clause} ORDER BY fetched_at DESC LIMIT ?",
      [*params, limit],
  ).fetchall()
  conn.close()
  return [r[0] for r in rows]


def fetch_yahoo_quote(symbol: str) -> dict:
  try:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range=2d"
    resp = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        timeout=6,
    ).json()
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
  """Fetches Nifty/BankNifty + scans 20 Nifty 50 stocks to extract today's top gainers & losers."""
  print("[Step 2 | Markets] Fetching live Nifty 50, Sensex, Bank Nifty & India VIX...", flush=True)
  indices = {
      "NIFTY_50": fetch_yahoo_quote("%5ENSEI"),
      "SENSEX": fetch_yahoo_quote("%5EBSESN"),
      "BANK_NIFTY": fetch_yahoo_quote("%5ENSEBANK"),
      "INDIA_VIX": fetch_yahoo_quote("%5EINDIAVIX"),
  }
  basket = [
      "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
      "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "LT.NS", "AXISBANK.NS",
      "KOTAKBANK.NS", "SUNPHARMA.NS", "MARUTI.NS", "TATAMOTORS.NS", "NTPC.NS",
      "ONGC.NS", "TITAN.NS", "BAJFINANCE.NS", "WIPRO.NS", "ADANIENT.NS",
  ]
  print(f"[Step 2 | Markets] Scanning {len(basket)} Nifty 50 stocks for top gainers/losers...", flush=True)
  quotes = []
  for s_idx, sym in enumerate(basket, start=1):
    q = fetch_yahoo_quote(sym)
    if q and q.get("price"):
      quotes.append(q)
    if s_idx % 5 == 0 or s_idx == len(basket):
      print(f"[Step 2 | Markets] Scanned {s_idx}/{len(basket)} stocks ({len(quotes)} priced)", flush=True)
  quotes.sort(key=lambda x: x.get("change_pct", 0), reverse=True)
  return {
      "indices": indices,
      "top_gainers": quotes[:4],
      "top_losers": list(reversed(quotes[-4:])) if len(quotes) >= 4 else [],
  }


def fetch_live_bullion_inr() -> dict:
  print("[Step 2 | Bullion] Fetching live Gold, Silver & USD/INR quotes...", flush=True)
  gold_usd = fetch_yahoo_quote("GC=F")
  silver_usd = fetch_yahoo_quote("SI=F")
  usdinr = fetch_yahoo_quote("INR=X")
  fx = usdinr.get("price", 84.5)
  out = {"usd_inr": fx}
  if gold_usd.get("price"):
    inr_per_10g_24k = round((gold_usd["price"] * fx / 31.1035) * 10 * 1.092)
    inr_per_10g_22k = round(inr_per_10g_24k * 0.916)
    out["gold_24k_10g_inr_est"] = inr_per_10g_24k
    out["gold_22k_10g_inr_est"] = inr_per_10g_22k
    out["gold_global_change_pct"] = gold_usd.get("change_pct")
  if silver_usd.get("price"):
    inr_per_kg = round((silver_usd["price"] * fx / 31.1035) * 1000 * 1.092)
    out["silver_1kg_inr_est"] = inr_per_kg
    out["silver_global_change_pct"] = silver_usd.get("change_pct")
  return out


def normalize_tokens(text: str) -> set[str]:
  words = re.findall(r"[\w]{3,}", text.lower())
  return {w for w in words if w not in STOPWORDS}


def headlines_match(title_a: str, title_b: str, threshold: float = 0.56) -> bool:
  tok_a = normalize_tokens(title_a)
  tok_b = normalize_tokens(title_b)
  if not tok_a or not tok_b:
    return False
  jaccard = len(tok_a & tok_b) / max(1, min(len(tok_a), len(tok_b)))
  seq_ratio = SequenceMatcher(None, title_a.lower(), title_b.lower()).ratio()
  return jaccard >= threshold or seq_ratio >= 0.68


def fetch_article_lead(url: str) -> str:
  if not url or "#" in url or not url.startswith("http"):
    return ""
  try:
    resp = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0"},
        timeout=7,
    )
    if resp.status_code != 200:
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
  category: str = Field(description="POLITICS, HEALTH, CRIME, WORLD AFFAIRS, or SPORTS")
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
  key_metrics_or_facts: List[str]


class TickerItem(BaseModel):
  article_id: str
  headline: str = Field(description="8-11 word uppercase ENGLISH wire flash")


class PrioritizedSlate(BaseModel):
  top_5_stories: List[PrioritizedStoryBrief]
  ticker_items: List[TickerItem]


# --- STAGE 2 SCHEMA: Gemini Call 2 (Articulation, Multi-Voice Dialogue, Emotion & BGM Direction) ---
class DialogueTurn(BaseModel):
  speaker: str = Field(
      description="Speaker uppercase name: 'NANDINI' or 'SOHINI' (Pink Bulletin); 'SHREYA', 'KOEL', or 'MOHUA' (Owl's Box); 'ANCHOR' (News)"
  )
  emotion: str = Field(
      description="Strictly one of: EMPATHETIC_SOFT, TENSE_URGENT, PROUD_TRIUMPHANT, PLAYFUL_TEASING, COZY_INTIMATE"
  )
  line: str = Field(
      description=(
          "Natural 10-16 word conversational line in Indian English. ALWAYS write numbers, ratings, temps, and "
          "percentages as CRISP DIGITS (e.g. '8.5/10', '21.7°C', '80%', '14.4°C', '12-year-old', '45°')—NEVER spell numbers out as words."
      )
  )


class VisualBeat(BaseModel):
  beat_number: int = Field(description="Sequential beat index starting at 1")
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
  dialogue_turns: List[DialogueTurn] = Field(
      default_factory=list,
      description=(
          "REQUIRED for PINK_BULLETIN (NANDINI/SOHINI) and OWLS_BOX (SHREYA/KOEL/MOHUA): emit 5 to 7 back-and-forth "
          "conversational turns per story/segment beat (75-100 words per beat total) so the show reaches ~9-11 minutes. "
          "Leave empty [] for single-anchor MORNING/EVENING news."
      ),
  )
  hero_stat: str = Field(
      description=(
          "Bold 2-4 word uppercase metric/callout using CRISP DIGITS & SYMBOLS (e.g. 'NIFTY 25,620', '₹2.2 CRORE', "
          "'49 ARRESTED', 'AGE 21', '7.5-5.5 WIN'). NEVER spell numbers as words, NEVER invent cryptic acronyms."
      )
  )
  highlight_words: List[str] = Field(
      description="1-3 exact uppercase words COPIED VERBATIM from screen_headline (must exist in screen_headline)."
  )
  camera_angle: str = Field(
      description="One of: WIDE_STUDIO, OVER_SHOULDER_SCREEN, DESK_MEDIUM"
  )
  screen_tag: str = Field(
      description="Short English pill badge, e.g. 'WEST BENGAL • 1 OF 5', 'MORNING BRIEFING', 'ASTROLOGY', 'WEATHER'"
  )
  screen_headline: str = Field(
      description="Bold 4-7 word TV-chyron headline using digits/symbols where needed (NOT a newspaper sentence)"
  )
  screen_bullets: List[str] = Field(
      description=(
          "STRICTLY 2 ultra-short visual data chips (2-4 words each) using CRISP DIGITS & EXACT FIGURES "
          "(e.g. 'DIAL 1930', '24K GOLD', '7.5-5.5 SCORE', '₹1.39L SILVER', '23.2°C KOLKATA'). "
          "NEVER spell numbers as words and NEVER round misleadingly."
      )
  )
  narration: str = Field(
      description=(
          "Natural, conversational Indian-English TV broadcast speech—NEVER stiff policy jargon or mid-video greetings. "
          "Keep exact helplines, URLs, and scores readable for subtitles (e.g. '1930', 'cybercrime.gov.in', '7.5 to 5.5') "
          "—Step 3 converts them for voice automatically. LENGTH: 32-38 words per regular news beat; follow exact beat caps on specials."
      )
  )


class MainStoryPackage(BaseModel):
  story_rank: int
  region: str = Field(
      description=(
          "WEST_BENGAL, INDIA, WORLD, ASTROLOGY, WEATHER, MARKETS, BULLION, CULINARY, SPORTS_OTT, WELLNESS, "
          "BEAUTY_WEATHER, BEAUTY_GLOBAL, FASHION, SELFIE, OTT, ANIME, WOMEN_WINS, TRAVEL, COMEBACK, or REMEDY"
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
          "STRICTLY 28-36 WORDS TOTAL — CATCHY DIALOGUE COLD OPEN: Open immediately with a snappy spoken dialogue/reaction "
          "line mirroring lead_boom_catchphrase, state today's date in 5 words, and tease the special utility ahead. "
          "ZERO greetings ('Welcome', 'Good morning/evening')."
      )
  )
  top_stories: List[MainStoryPackage] = Field(
      description="Top 5 ranked news stories (~5 mins) followed by the edition's diurnal special segments"
  )
  outro_beat: VisualBeat = Field(
      description=(
          "STRICTLY 18-26 WORDS TOTAL: Speak your_voice_debate_cta directly and sign off briskly for the next edition today. "
          "ZERO webinar filler ('Before we wrap up', 'Thank you for joining us') and ZERO engagement bait."
      )
  )
  held_for_tomorrow_achievement: str = Field(
      default="",
      description="For PINK_BULLETIN only: 1-sentence summary of the 2nd Women's Achievement story saved & teased for tomorrow's show; else ''.",
  )
  ticker_items: List[TickerItem]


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
          summary TEXT DEFAULT ''
      )
  """)


def fetch_recently_aired_stories(db_path: str = DB_PATH, hours: int = 72) -> List[dict]:
  if not os.path.isfile(db_path):
    return []
  conn = sqlite3.connect(db_path)
  conn.row_factory = sqlite3.Row
  ensure_aired_history_table(conn)
  cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
  rows = conn.execute(
      """
        SELECT edition_id, category_slug, headline, summary
        FROM aired_stories
        WHERE aired_at >= ?
        ORDER BY aired_at DESC
        LIMIT 30
      """,
      (cutoff,),
  ).fetchall()
  conn.close()
  return [dict(r) for r in rows]


def fetch_fresh_candidates(edition_slot: str = "MORNING", db_path: str = DB_PATH) -> List[dict]:
  conn = sqlite3.connect(db_path)
  conn.row_factory = sqlite3.Row
  ensure_aired_history_table(conn)
  cur = conn.cursor()

  existing_cols = {r[1] for r in cur.execute("PRAGMA table_info(articles)").fetchall()}
  has_bucket = "bucket" in existing_cols
  bucket_sel = "bucket" if has_bucket else "'NEWS' AS bucket"

  now_utc = datetime.now(timezone.utc)
  cutoff_hours = 168 if edition_slot in ("PINK_BULLETIN", "OWLS_BOX") else 72
  cutoff_iso = (now_utc - timedelta(hours=cutoff_hours)).isoformat()
  aired_rows = cur.execute(
      "SELECT title, used_as FROM articles WHERE processed = 1 AND aired_at >= ?",
      (cutoff_iso,),
  ).fetchall()
  recently_aired_titles = [r["title"] for r in aired_rows]

  aired_eng = cur.execute(
      "SELECT headline, category_slug FROM aired_stories WHERE aired_at >= ?",
      (cutoff_iso,),
  ).fetchall()
  for row in aired_eng:
    if row["headline"]:
      recently_aired_titles.append(row["headline"])

  sources = [
      row["source"]
      for row in cur.execute("SELECT DISTINCT source FROM articles").fetchall()
  ]
  raw_candidates = []
  for src in sources:
    rows = cur.execute(
        f"""
            SELECT article_id, source, region, lang, {bucket_sel}, title, summary, url, published_at
            FROM articles
            WHERE processed = 0 AND source = ?
            ORDER BY fetched_at DESC, rowid ASC
            LIMIT 25
        """,
        (src,),
    ).fetchall()
    raw_candidates.extend([dict(r) for r in rows])

  conn.close()

  allowed_buckets = {
      "MORNING": {"NEWS"},
      "EVENING": {"NEWS"},
      "PINK_BULLETIN": {"WOMEN_WINS", "BEAUTY_FASHION", "OTT_ANIME", "NEWS"},
      "OWLS_BOX": {"OTT_ANIME", "SPORTS", "TRAVEL", "WOMEN_WINS", "NEWS"},
  }.get(edition_slot, {"NEWS"})
  max_age_hr = 72.0 if edition_slot in ("PINK_BULLETIN", "OWLS_BOX") else 24.0

  deduped: List[dict] = []
  for cand in raw_candidates:
    if cand.get("bucket", "NEWS") not in allowed_buckets:
      continue
    pdt = parse_published_dt(cand.get("published_at", ""))
    if pdt is not None:
      age_hrs = round((now_utc - pdt).total_seconds() / 3600.0, 1)
      if age_hrs > max_age_hr:
        continue
      cand["age_hours"] = max(0.0, age_hrs)
    else:
      cand["age_hours"] = None

    if any(headlines_match(cand["title"], aired, threshold=0.45) for aired in recently_aired_titles):
      continue

    merged = False
    for existing in deduped:
      if headlines_match(cand["title"], existing["title"], threshold=0.52):
        if cand["source"] not in existing["all_sources"]:
          existing["buzz_count"] += 1
          existing["all_sources"].append(cand["source"])
          existing["related_ids"].append(cand["article_id"])
          if cand["region"] == "WEST_BENGAL":
            existing["region"] = "WEST_BENGAL"
          elif cand["region"] == "INDIA" and existing["region"] == "WORLD":
            existing["region"] = "INDIA"
          if cand["summary"] and cand["summary"] not in existing["summary"]:
            existing["summary"] = f"{existing['summary']} | {cand['source']}: {cand['summary']}"
        merged = True
        break

    if not merged:
      cand["buzz_count"] = 1
      cand["all_sources"] = [cand["source"]]
      cand["related_ids"] = []
      deduped.append(cand)

  deduped.sort(key=lambda x: (x.get("bucket", "NEWS") != "NEWS", x["buzz_count"]), reverse=True)
  if edition_slot in ("PINK_BULLETIN", "OWLS_BOX"):
    topic_pool = [c for c in deduped if c.get("bucket", "NEWS") != "NEWS"][:85]
    wb_pool = [c for c in deduped if c.get("bucket") == "NEWS" and c["region"] == "WEST_BENGAL"][:18]
    india_pool = [c for c in deduped if c.get("bucket") == "NEWS" and c["region"] == "INDIA"][:18]
    world_pool = [c for c in deduped if c.get("bucket") == "NEWS" and c["region"] == "WORLD"][:10]
    selected_pool = topic_pool + wb_pool + india_pool + world_pool
  else:
    wb_pool = [c for c in deduped if c["region"] == "WEST_BENGAL"][:35]
    india_pool = [c for c in deduped if c["region"] == "INDIA"][:45]
    world_pool = [c for c in deduped if c["region"] == "WORLD"][:35]
    selected_pool = wb_pool + india_pool + world_pool

  enrich_list = selected_pool[:22]
  print(
      f"[Step 2] Enriching top {len(enrich_list)} candidates with full article context "
      f"({len(wb_pool)} West Bengal, {len(india_pool)} India, {len(world_pool)} World)...",
      flush=True,
  )
  for e_idx, item in enumerate(enrich_list, start=1):
    print(f"[Step 2 | Context {e_idx}/{len(enrich_list)}] Fetching lead from {item.get('source', 'web')}...", flush=True)
    lead = fetch_article_lead(item.get("url", ""))
    if lead:
      item["full_context"] = lead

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
              INSERT INTO aired_stories (edition_id, aired_at, category_slug, headline, summary)
              VALUES (?, ?, ?, ?, ?)
          """,
          (
              edition_id,
              now_iso,
              str(rec.get("category_slug", ""))[:80],
              str(rec.get("headline", ""))[:180],
              str(rec.get("summary", ""))[:260],
          ),
      )

  conn.commit()
  conn.close()
  print(
      f"[Step 2 | DB] Recorded edition {edition_id}: {len(real_main_ids)} main IDs, "
      f"{len(ticker_ids)} ticker IDs, {len(aired_story_records or [])} aired stories.",
      flush=True,
  )


def call_gemini_structured(
    keys: List[str],
    prompt: str,
    schema_cls: Any,
    validator_fn: Any,
    stage_label: str,
    temperature: float = 0.4,
) -> dict:
  active_keys = list(keys)
  round_num = 0

  while True:
    if not active_keys:
      raise RuntimeError("All Gemini API keys are permanently suspended or invalid.")

    round_num += 1
    if round_num > 1:
      print(f"\n[{stage_label}] Starting Retry Round #{round_num} immediately...", flush=True)

    dead_keys: List[str] = []
    for idx, api_key in enumerate(active_keys, start=1):
      masked = f"{api_key[:10]}...{api_key[-4:]}" if len(api_key) > 14 else "***"
      client = genai.Client(api_key=api_key)
      key_permanently_dead = False

      for model_name in MODEL_CANDIDATES:
        print(
            f"[{stage_label}] Round {round_num} | Key {idx}/{len(active_keys)} ({masked}) | Model: {model_name}...",
            flush=True,
        )
        t_req = time.perf_counter()
        try:
          response = client.models.generate_content(
              model=model_name,
              contents=prompt,
              config=types.GenerateContentConfig(
                  response_mime_type="application/json",
                  response_schema=schema_cls,
                  temperature=temperature,
                  safety_settings=SAFETY_SETTINGS,
              ),
          )
          raw_text = response.text if response else ""
          if not raw_text and response and response.candidates:
            for part in response.candidates[0].content.parts:
              if getattr(part, "text", None):
                raw_text = part.text
                break
          parsed = clean_and_parse_json(raw_text)
          if isinstance(parsed, dict) and validator_fn(parsed):
            print(
                f"[{stage_label}] OK via Key {idx} ({model_name}) in {time.perf_counter() - t_req:.1f}s.",
                flush=True,
            )
            return parsed
          print(
              f"[{stage_label}] Key {idx} ({model_name}) returned incomplete JSON; rotating immediately...",
              flush=True,
          )
        except Exception as exc:
          err_msg = str(exc)
          print(
              f"[{stage_label}] Key {idx} ({model_name}) failed ({err_msg[:120]}); rotating immediately...",
              flush=True,
          )
          if "CONSUMER_SUSPENDED" in err_msg or "API_KEY_INVALID" in err_msg:
            print(f"[{stage_label}] Permanently removing invalid/suspended key {masked}.", flush=True)
            dead_keys.append(api_key)
            key_permanently_dead = True
            break

      if key_permanently_dead:
        continue

    for dk in dead_keys:
      if dk in active_keys:
        active_keys.remove(dk)


def load_held_achievement() -> str:
  if os.path.isfile(HELD_ACHIEVEMENT_PATH):
    try:
      with open(HELD_ACHIEVEMENT_PATH, "r", encoding="utf-8") as hf:
        return str(json.load(hf).get("achievement_teaser", "")).strip()
    except Exception:
      return ""
  return ""


def save_held_achievement(teaser_text: str, edition_id: str):
  clean = (teaser_text or "").strip()
  if not clean:
    return
  os.makedirs(os.path.dirname(HELD_ACHIEVEMENT_PATH), exist_ok=True)
  with open(HELD_ACHIEVEMENT_PATH, "w", encoding="utf-8") as hf:
    json.dump({"saved_from": edition_id, "achievement_teaser": clean}, hf, indent=2, ensure_ascii=False)


def build_edition_special_instructions(edition_slot: str) -> tuple[str, dict, int]:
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
    live_data = {
        "rahu_kaal_ist": rahu_kaal_by_weekday.get(datetime.now(IST).weekday(), "10:30 AM to 12:00 PM IST"),
        "india_weather": weather,
        "bullion_rates_inr": bullion,
        "nse_gainers_losers": nse,
        "weather_and_transit_news": weather_news,
        "personal_finance_wires": finance_wires,
    }
    instructions = """
### ADDITIONAL MORNING SEGMENTS (+3 MINUTES AFTER TOP 5 NEWS — CLUBBED MORNING & DAYTIME UTILITY):
6. **Segment #6 — Panchang & Daily Rashifal for All 12 Signs (~1.8 mins / ~220–245 words | `region: "ASTROLOGY"`, `category: "DAILY RASHIFAL"`, `source_article_id: "SPECIAL_ASTROLOGY"`):**
   - Persona: **Master Vedic & Modern Astrologer** (`emotion: "COZY_INTIMATE"`, `voice_rate: "+4%"`, `voice_pitch: "+1Hz"`, `bgm_mood: "CULINARY_LIFESTYLE"`).
   - Emit **4 beats** (3 signs per beat, **55–62 words per beat**) citing today's exact `rahu_kaal_ist` plus all **12 signs** using `Bengali Rashi (English Sign)`:
     - Beat 1 (`HOOK_CARD`): `rahu_kaal_ist` + **Mesh (Aries)**, **Brisha (Taurus)**, **Mithun (Gemini)**
     - Beat 2 (`STAT_CALLOUT`, `hero_stat: "12 RASHI FORECAST"`): **Karkat (Cancer)**, **Singha (Leo)**, **Kanya (Virgo)**
     - Beat 3 (`IMPACT_CARD`): **Tula (Libra)**, **Vrishchik (Scorpio)**, **Dhanu (Sagittarius)**
     - Beat 4 (`IMPACT_CARD`): **Makar (Capricorn)**, **Kumbha (Aquarius)**, **Meen (Pisces)** + grounded Rashi question.
7. **Segment #7 — Kolkata Weather, Gold/Silver & Dalal Street Momentum Setup (~1.2 mins / ~145–165 words | `region: "WEATHER"`, `category: "MORNING ESSENTIALS"`, `source_article_id: "SPECIAL_WEATHER"`):**
   - Emit **3 crisp beats** (**46–55 words per beat**):
     - Beat 1 (`HOOK_CARD`, `emotion: "COZY_INTIMATE"`): **Kolkata Weather & Commute** — Live Kolkata temp/humidity, North Bengal chill, Howrah/Sealdah/Metro status.
     - Beat 2 (`STAT_CALLOUT`, `emotion: "TENSE_URGENT"`): **Kolkata Gold & Silver** — Exact 24K/22K Gold per 10g, Silver per kg + local GST/making-charges buyer caveat.
     - Beat 3 (`IMPACT_CARD`, `emotion: "TENSE_URGENT"`): **Dalal Street Open & Top Stock Mover** — Exact Nifty 50, Sensex, Bank Nifty levels, 1 breakout stock from `nse_gainers_losers` (*"for educational research only"*), plus 1 RBI/UPI tip.
"""
    return instructions, live_data, 7

  if edition_slot == "EVENING":
    nse = fetch_live_nse_movers()
    bullion = fetch_live_bullion_inr()
    weather = fetch_live_india_weather()
    tomorrow_wires = fetch_topic_headlines(["tomorrow", "Supreme Court", "High Court", "match", "clash", "RBI", "ISRO"])
    live_data = {
        "market_closing_summary": nse,
        "bullion_prices_inr": bullion,
        "detailed_india_weather": weather,
        "tomorrows_watchlist_wires": tomorrow_wires,
    }
    instructions = """
### ADDITIONAL EVENING SEGMENTS (+3 MINUTES AFTER TOP 5 NEWS — CLUBBED EVENING UTILITY):
6. **Segment #6 — Dalal Street Closing Bell & Kolkata Gold/Silver (~1.1 mins / ~130–150 words | `region: "BULLION"`, `category: "CLOSING BELL & GOLD"`, `source_article_id: "SPECIAL_BULLION"`):**
   - Emit **2 crisp beats** (**64–74 words per beat**, `bgm_mood: "BREAKING_TENSION"`):
     - Beat 1 (`HOOK_CARD`, `emotion: "TENSE_URGENT"`): Exact Nifty 50, Sensex, Bank Nifty closing levels & biggest NSE mover.
     - Beat 2 (`STAT_CALLOUT`, `emotion: "COZY_INTIMATE"`): Kolkata 24K/22K Gold per 10g & Silver per kg + jeweller/GST/making-charges caveat.
7. **Segment #7 — 48-Hr Bengal & India Weather, Quick Chef Dinner & Tomorrow's Watchlist (~1.9 mins / ~220–245 words | `region: "WEATHER"`, `category: "WEATHER & TONIGHT"`, `source_article_id: "SPECIAL_WEATHER"`):**
   - Emit **3 vivid beats** (**70–80 words per beat**):
     - Beat 1 (`HOOK_CARD`, `emotion: "COZY_INTIMATE"`, `bgm_mood: "AMBIENT_NIGHT"`): **Kolkata, South & North Bengal + Major Metros 48-Hr Weather** (exact temps, humidity, mist/rain alerts).
     - Beat 2 (`STAT_CALLOUT`, `emotion: "PROUD_TRIUMPHANT"`, `bgm_mood: "CULINARY_LIFESTYLE"`): **Michelin 20-Min Dinner Craft** — Name the cuisine (Bengali/Indian/fusion), describe aroma, spice tempering, and plating.
     - Beat 3 (`IMPACT_CARD`, `emotion: "TENSE_URGENT"`, `bgm_mood: "AMBIENT_NIGHT"`): **Tomorrow's 3-Point Watchlist** — Preview 3 key hearings, matches, or triggers for tomorrow morning.
"""
    return instructions, live_data, 7

  if edition_slot == "PINK_BULLETIN":
    weather = fetch_live_india_weather()
    held_prev = load_held_achievement()
    live_data = {
        "live_kolkata_and_india_weather": weather,
        "yesterdays_saved_achievement_if_any": held_prev,
        "all_ott_and_anime_tiers": [
            "Mainstream: JioHotstar, Netflix, Amazon Prime Video, ZEE5, SonyLIV, Apple TV+, Lionsgate Play",
            "Free/Micro: Amazon MX Player, JioCinema",
            "Bengali & Regional: Hoichoi, Addatimes, Klikk, Chorki, Aha, Sun NXT, ManoramaMAX, STAGE, Chaupal",
            "Indie & YouTube: MUBI India, Girliyapa, TVF, FilterCopy, Dice Media, SVF YouTube, Hoichoi TV",
            "Anime: Crunchyroll, Netflix Anime, Prime Anime Times, Muse India YouTube, Ani-One India YouTube",
        ],
    }
    instructions = """
### THE PINK BULLETIN — 6 MANDATORY SEGMENTS IN THIS EXACT ORDER (INTIMATE F-TO-F: NANDINI & SOHINI):
Every beat MUST populate `dialogue_turns` with 4–6 intimate, close-friend turns (7–14 words each, alternating `NANDINI` and `SOHINI`) AND mirror the joined spoken lines in `narration`.
- **INTRO BEAT (`intro_beat` — 35–48 words across 2 turns):**
  - Turn 1 (`SOHINI`, `EMPATHETIC_SOFT`): MUST start with `"Nandini, be honest..."` asking why her own skincare/beauty routine isn't working in today's weather while Nandini's skin looks effortlessly fresh.
  - Turn 2 (`NANDINI`, `COZY_INTIMATE`): Teases the quick 30-second weather fix, the global beauty secret, two Indian outfit formulas, a selfie hack, women-led OTT/anime, and one inspiring Bengal/India woman's triumph waiting at the end.

1. **Segment #1 — Current-Weather Beauty & Skincare Routine (`region: "BEAUTY_WEATHER"`, `category: "WEATHER BEAUTY"`, `source_article_id: "SPECIAL_BEAUTY_WEATHER"` | 2 beats, ~170–195 words):**
   - Grounded directly in `live_kolkata_and_india_weather` (cite exact current Kolkata/India temperature & humidity!).
   - Beat 1 (`HOOK_CARD`, `COZY_INTIMATE`, `bgm_mood: "CULINARY_LIFESTYLE"`): Nandini explains the exact 30-second skincare/haircare adjustment for TODAY'S live weather (e.g., light gel barrier/humectant balance for winter dryness or sweat-proof mist for humidity) while Sohini shares her relatable struggle.
   - Beat 2 (`IMPACT_CARD`, `EMPATHETIC_SOFT`): 1 common weather-beauty mistake to stop making today + exact step-by-step fix.

2. **Segment #2 — Generic Global Beauty Secret (`region: "BEAUTY_GLOBAL"`, `category: "GLOBAL BEAUTY"`, `source_article_id: "SPECIAL_BEAUTY_GLOBAL"` | 2 beats, ~170–195 words):**
   - Spotlight 1 authentic, evergreen beauty ritual from around the world (e.g., Kyoto diluted rice-water mist, Korean 7-skin hydration layering, French pharmacy minimalist cleansing, Moroccan ghassoul/argan ritual, or Bengali *kacha halud* & *chandan* science).
   - Beat 1 (`HOOK_CARD`, `COZY_INTIMATE`, `bgm_mood: "CULINARY_LIFESTYLE"`): Origin + exact kitchen/vanity prep steps.
   - Beat 2 (`STAT_CALLOUT`, `PLAYFUL_TEASING`): Sohini tests whether it works on Indian skin tones/types; Nandini clarifies skin-type tweaks.

3. **Segment #3 — Indian Dress & Fashion Formulas for Ages 15–45 (`region: "FASHION"`, `category: "INDIAN FASHION"`, `source_article_id: "SPECIAL_FASHION"` | 2 beats, ~180–210 words):**
   - Use **savable "A + B = Vibe" formulas** (like viral side-by-side styling guides):
   - Beat 1 (`HOOK_CARD`, `PLAYFUL_TEASING`, `hero_stat: "A + B = VIBE"`): Silhouette & footwear pairing for ages 15–45 (e.g., *Wide-leg ivory palazzos + fitted maroon short kurti + pointed-toe juttis*, or *Handloom jamdani saree + structured black crop top + slim waist belt*). Put the exact formula in `screen_bullets`.
   - Beat 2 (`STAT_CALLOUT`, `COZY_INTIMATE`, `hero_stat: "COLOR POWER"`): 2-Color Power Combo + occasion vibe (e.g., *Burgundy + Jet Black = Powerful*; *Emerald + Antique Gold = Festive*) + wardrobe myth-buster.

4. **Segment #4 — Everyday Selfie & Pose Tips (`region: "SELFIE"`, `category: "SELFIE TIPS"`, `source_article_id: "SPECIAL_SELFIE"` | 2 beats, ~165–190 words):**
   - Beat 1 (`HOOK_CARD`, `COZY_INTIMATE`, `hero_stat: "45° WINDOW LIGHT"`): Lighting & phone camera formula (facing a window at 45°, avoiding harsh yellow overhead light, top-third grid line for eyes, sliding exposure down `-0.3` for rich Indian skin tones).
   - Beat 2 (`IMPACT_CARD`, `PLAYFUL_TEASING`, `hero_stat: "CANDID POSE"`): Natural hand, hair & drape poses (brushing hair behind an earring, holding a saree pallu/dupatta mid-step, soft look-away smile).

5. **Segment #5 — Women-Led Films, Big/Small/YouTube OTT & Shojo/Josei Anime (`region: "OTT"`, `category: "FILMS, OTT & ANIME"`, `source_article_id: "SPECIAL_PINK_OTT"` | 2 beats, ~185–215 words):**
   - Draw from `all_ott_and_anime_tiers` and candidate feeds (NOT limited to 4 big platforms—include Hoichoi/regional/MX Player/YouTube series like Girliyapa/TVF/FilterCopy AND female-led shojo/josei/slice-of-life anime on Crunchyroll/Netflix/Muse India!).
   - Beat 1 (`HOOK_CARD`, `PLAYFUL_TEASING`, `bgm_mood: "TRIUMPH_SPORTS"`): 2 standout women-led Indian/Bengali/global films or OTT/YouTube series.
   - Beat 2 (`STAT_CALLOUT`, `COZY_INTIMATE`, `beat_region: "ANIME"`, `beat_category: "WOMEN-LED ANIME"`): 1 trending female-led/cozy anime recommendation (noting sub/Hindi dub & platform like Crunchyroll or Muse India YouTube) + verified showbiz style buzz.

6. **Segment #6 — Women's Achievements & Empowerment FINALE (`region: "WOMEN_WINS"`, `category: "WOMEN ACHIEVERS"`, `source_article_id: "SPECIAL_WOMEN_WINS"` | 2 beats, ~200–225 words):**
   - **SHARE ONLY 1 DEEP ACHIEVEMENT STORY TODAY + EXPLICITLY SAVE A 2ND ACHIEVEMENT FOR TOMORROW!**
   - Beat 1 (`HOOK_CARD`, `EMPATHETIC_SOFT`, `bgm_mood: "DARK_INVESTIGATIVE"`): **Human Stake** — Open with the real struggle/barrier faced by today's #1 woman achiever (from `yesterdays_saved_achievement_if_any` or Call 1's #1 women's story) before her breakthrough.
   - Beat 2 (`IMPACT_CARD`, `PROUD_TRIUMPHANT`, `bgm_mood: "TRIUMPH_SPORTS"`): **Triumph + Tomorrow Teaser** — Celebrate her exact win with genuine emotion, then explicitly say *"And we found another incredible story about [Name/2nd Achievement], which we are saving for tomorrow's show!"* Populate `held_for_tomorrow_achievement` with that 2nd story.
- **OUTRO BEAT (`outro_beat` — 30–42 words across 2 turns):**
  - `SOHINI` asks `your_voice_debate_cta` (nuanced either/or women's empowerment question).
  - `NANDINI` closes warmly: *"Follow The Pink Bulletin right here for exciting beauty, fashion, and women's stories—we will meet you again tomorrow at the exact same time!"*
"""
    return instructions, live_data, 6

  # OWLS_BOX (24-Hr Nightly — All-Female Kolkata Late-Night Adda: Shreya, Koel & Mohua — ZERO HARD NEWS)
  weather = fetch_live_india_weather()
  live_data = {
      "live_kolkata_and_india_weather": weather,
      "all_ott_and_anime_tiers": [
          "Mainstream: JioHotstar, Netflix, Amazon Prime Video, ZEE5, SonyLIV, Apple TV+, Lionsgate Play",
          "Free/Micro: Amazon MX Player, JioCinema",
          "Bengali & Regional: Hoichoi, Addatimes, Klikk, Chorki, Aha, Sun NXT, ManoramaMAX, STAGE, Chaupal",
          "Indie & YouTube: MUBI India, TVF, Girliyapa, Dice Media, FilterCopy, The Timeliners, SVF YouTube, Hoichoi TV",
          "Anime: Crunchyroll, Netflix Anime, Prime Anime Times, Muse India YouTube, Muse Asia, Ani-One India",
      ],
  }
  instructions = """
### OWL'S BOX — 6 MANDATORY SEGMENTS IN THIS EXACT ORDER (ALL-FEMALE LATE-NIGHT ADDA: SHREYA, KOEL & MOHUA):
ZERO hard politics, ZERO murders/arrests/scams, ZERO war news. Every segment beat MUST populate `dialogue_turns` with **5 to 7 snappy, witty 3-way Kolkata *adda* turns (10–16 words each, ~80–100 words per beat)** so the full show runs **1,180–1,340 words (~9.5–11 minutes)**.
- **SEAMLESS MOHUA INTEGRATION RULE:** Mohua MUST participate naturally from the very first intro/OTT/sports segments and pick up directly from Koel's or Shreya's preceding line—NEVER let Mohua sound isolated!
- **INTRO BEAT (`intro_beat` — 45–60 words across 3 turns — ALL 3 VOICES, ZERO "Welcome to"):**
  - `KOEL` addresses `SHREYA` directly in 2nd person (`PLAYFUL_TEASING`, e.g. *"Shreya, 8.5/10? You are way too generous with thrillers tonight!"*);
  - `MOHUA` jumps in (`PLAYFUL_TEASING`, e.g. *"Honestly Koel, I'm siding with Shreya once you hear that episode twist!"*);
  - `SHREYA` (`COZY_INTIMATE` — NEVER say `"Welcome to"`): *"Tonight on Owl's Box, we are rating OTT and anime drops, debating sports, checking weather, and sharing home remedies."*

1. **Segment #1 — OTT Web Series, Films & Anime Reviews with Official `/10` Ratings (`region: "OTT"`, `category: "OTT & ANIME REVIEWS"`, `source_article_id: "SPECIAL_OWLS_OTT"` | 3 beats, ~245–275 words):**
   - Draw across ALL 5 streaming tiers (`all_ott_and_anime_tiers`) including regional OTTs (Hoichoi/ZEE5/SonyLIV/MX Player/Aha), YouTube series, AND trending anime (Crunchyroll/Netflix/Muse India/Ani-One, noting sub vs. Hindi dub).
   - Beat 1 (`HOOK_CARD`, `PLAYFUL_TEASING`, `hero_stat: "8.5/10 STREAM IT"`, `bgm_mood: "TRIUMPH_SPORTS"`): Review Pick #1 (big or regional OTT) — Shreya & Koel debate its exact `/10` score and pacing.
   - Beat 2 (`STAT_CALLOUT`, `PLAYFUL_TEASING`, `beat_region: "ANIME"`, `beat_category: "ANIME REVIEW"`, `hero_stat: "8.8/10 ANIME HIT"`): Review a trending Anime (from Jikan/ANN/Reddit candidates) with explicit `/10` rating, Hindi dub/sub note, and watch platform (Crunchyroll / Muse India YouTube / Netflix).
   - Beat 3 (`IMPACT_CARD`, `PLAYFUL_TEASING`, `hero_stat: "STREAM OR SKIP?"`): Review a 3rd sleeper gem (small/regional OTT or YouTube series) with `/10` verdict and Mohua's personal pick.

2. **Segment #2 — Sports Updates (`region: "SPORTS_OTT"`, `category: "SPORTS ADDA"`, `source_article_id: "SPECIAL_OWLS_SPORTS"` | 2 beats, ~175–200 words):**
   - Beat 1 (`HOOK_CARD`, `TENSE_URGENT`, `bgm_mood: "TRIUMPH_SPORTS"`): Cricket, ISL/Kolkata football (Mohun Bagan, East Bengal), chess, or Indian athletics thriller from today's sports candidates—Koel leads with fan energy, Mohua & Shreya react.
   - Beat 2 (`IMPACT_CARD`, `PLAYFUL_TEASING`): Quick tactical takeaway + friendly rivalry banter.

3. **Segment #3 — New Travel Destinations in India (`region: "TRAVEL"`, `category: "INDIAN TRAVEL"`, `source_article_id: "SPECIAL_OWLS_TRAVEL"` | 2 beats, ~180–205 words):**
   - Beat 1 (`HOOK_CARD`, `COZY_INTIMATE`, `bgm_mood: "CULINARY_LIFESTYLE"`): Mohua picks up off the weekend vibe to pitch 1–2 emerging/offbeat Indian destinations (e.g., Sittong/North Bengal, Ziro Valley, Spiti, Gandikota, Varkala, or candidate feed pick) with exact route & best season.
   - Beat 2 (`STAT_CALLOUT`, `PLAYFUL_TEASING`): Koel & Shreya ask practical questions (travel time from Kolkata/metro, budget, homestay/food highlight) like friends actually planning the trip.

4. **Segment #4 — Kolkata, Bengal & India Weather in Late-Night *Adda* Tone (`region: "WEATHER"`, `category: "WEATHER ADDA"`, `source_article_id: "SPECIAL_OWLS_WEATHER"` | 2 beats, ~165–190 words):**
   - Grounded strictly in `live_kolkata_and_india_weather` (exact °C temps, humidity %, rain %)!
   - Beat 1 (`HOOK_CARD`, `COZY_INTIMATE`, `bgm_mood: "AMBIENT_NIGHT"`): Casual *adda* banter about tonight's Kolkata, South Bengal & North Bengal feel (whether you need a light shawl, AC, or umbrella tomorrow morning, mist on EM Bypass/Hooghly/Siliguri).
   - Beat 2 (`STAT_CALLOUT`, `PLAYFUL_TEASING`): Quick friend-chat check on Delhi, Mumbai, Bengaluru, Chennai & Guwahati for anyone commuting or flying tomorrow.

5. **Segment #5 — Inspiring Comeback Story (`region: "COMEBACK"`, `category: "COMEBACK STORY"`, `source_article_id: "SPECIAL_OWLS_COMEBACK"` | 2 beats, ~185–210 words):**
   - Beat 1 (`HOOK_CARD`, `EMPATHETIC_SOFT`, `bgm_mood: "DARK_INVESTIGATIVE"`): **The Darkest Setback** — Mohua & Shreya trace an athlete, creator, or everyday hero's injury, rejection, or lowest chapter with genuine empathy.
   - Beat 2 (`IMPACT_CARD`, `PROUD_TRIUMPHANT`, `bgm_mood: "TRIUMPH_SPORTS"`): **The Goosebumps Return** — Reveal how they fought back to win, with Koel reacting to the quiet grit behind the victory.

6. **Segment #6 — Home Remedies & Tomorrow's 12-Rashi Sneak Peek (`region: "REMEDY"`, `category: "REMEDIES & RASHI"`, `source_article_id: "SPECIAL_OWLS_REMEDY"` | 2 beats, ~205–235 words):**
   - Beat 1 (`HOOK_CARD`, `COZY_INTIMATE`, `bgm_mood: "AMBIENT_NIGHT"`, `hero_stat: "HOME REMEDY"`): Mohua shares 2 safe, seasonal Indian kitchen/Ayurvedic wellness remedies (matched to today's live weather/late-night screen fatigue), briefly noting kitchen remedies support daily wellness and never replace a doctor.
   - Beat 2 (`IMPACT_CARD`, `COZY_INTIMATE`, `beat_region: "ASTROLOGY"`, `beat_category: "12 RASHI SNEAK PEEK"`, `hero_stat: "12 RASHI PREVIEW"`): All 3 voices riff briskly through all **12 Zodiac Signs** for tomorrow morning using `Bengali Rashi (English Sign)` (`Mesh (Aries)` through `Meen (Pisces)`).

- **OUTRO BEAT (`outro_beat` — 36–48 words across 3 MANDATORY TURNS — ALL 3 VOICES):**
  - Turn 1 (`SHREYA`, `COZY_INTIMATE`): Invites everyone to meet right here, **same place, same time tomorrow** on **Owl's Box**, and spreads warm love.
  - Turn 2 (`KOEL`, `EMPATHETIC_SOFT`): Wishes everyone a peaceful **good night**, be kind to yourselves, and **spread love**.
  - Turn 3 (`MOHUA`, `COZY_INTIMATE`): Wishes **good night**, sleep tight, and **keep spreading love** until tomorrow!
"""
  return instructions, live_data, 6

def generate_broadcast_package(edition_override: str = ""):
  edition_id, edition_slot = get_current_edition(edition_override)
  cfg = EDITION_CONFIG[edition_slot]
  show_name = cfg["show_name"]
  show_mode = cfg["mode"]
  keys = load_gemini_keys()
  candidates = fetch_fresh_candidates(edition_slot=edition_slot)

  if len(candidates) < 10:
    print(f"Only {len(candidates)} fresh unseen stories found. Run step1_ingest_news.py first.")
    return None

  special_instructions, live_grounding_data, expected_segments = build_edition_special_instructions(edition_slot)

  history_hrs = 168 if show_mode != "NEWS" else 72
  recently_aired_history = fetch_recently_aired_stories(hours=history_hrs)
  compact_feed = [
      {
          "article_id": c["article_id"],
          "bucket": c.get("bucket", "NEWS"),
          "region": c["region"],
          "lang": c.get("lang", "en"),
          "age_hours": c.get("age_hours"),
          "sources": c["all_sources"],
          "buzz_count": c["buzz_count"],
          "title": c["title"],
          "summary": (c["summary"] or "")[:240],
          "full_context": c.get("full_context", "")[:420],
      }
      for c in candidates
  ]

  now_ist = datetime.now(IST)
  edition_date_display = f"{now_ist.day} {now_ist.strftime('%B %Y').upper()}"

  if show_mode == "PINK_F2F":
    call1_role_header = f"""
You are the Chief Showrunner for **{show_name}** (100% Woman-Centric Afternoon Show, Ages 15–45).
Select **5 Topic-Matched Source Briefs** from the candidates below to fuel today's segments:
- Brief #1 & #2: **2 Women's Achievement / Empowerment Stories** (Bengal/India/World — Brief #1 will air deeply today; Brief #2 will be saved & teased for tomorrow!).
- Brief #3 & #4: **2 Women-Led Films, Big/Small/YouTube OTT Shows, or Shojo/Josei Anime Picks** (from OTT_ANIME/Reddit/Jikan candidates).
- Brief #5: **1 Beauty, Skincare, or Indian Fashion Trend** (from BEAUTY_FASHION/Reddit candidates).
- STRICTLY EXCLUDE dry male partisan politics, routine crime blotters, and war casualties.
"""
  elif show_mode == "OWLS_ADDA":
    call1_role_header = f"""
You are the Chief Showrunner for **{show_name}** (All-Female Late-Night Adda — ZERO Hard News).
Select **5 Non-Political Source Briefs** matching Owl's Box pillars:
- Brief #1 & #2: **2 Trending OTT Web Series / Films / Anime Titles** (across big OTTs, Hoichoi/regional, YouTube series, and Jikan/Crunchyroll/Muse India anime).
- Brief #3: **1 High-Energy Sports Story** (cricket, ISL/Mohun Bagan/East Bengal football, chess, or athletics).
- Brief #4: **1 Offbeat / Emerging Indian Travel Destination** (Northeast, Himalayas, Bengal eco-trails, or coastal spots).
- Brief #5: **1 Inspiring Comeback Story** (athlete, creator, or hero overcoming major hardship to triumph).
- STRICTLY EXCLUDE partisan politics, murders, encounters, arrests, scams, and war casualties.
"""
  else:
    call1_role_header = f"""
You are the Chief Editorial Strategist & Investigative Researcher for "The AI Newsroom" ({edition_slot} — 12-Hour Hard News Window).
Perform **Stage 1: Heavy Analytical Prioritization, Emotional Human-Stake & Debate Extraction** for **{edition_slot}** ({edition_date_display} | {edition_id}).
"""

  if show_mode == "NEWS":
    call1_rules_block = f"""
Review the {len(compact_feed)} multilingual news candidates (`en`, `bn`, `hi`, `ml`, `ta`, `te`, `mr`, `ja`, `ko`, `zh`, `fr`, `es`, `de`, `it`, `pt`) and select the **Top 5 Distinct News Stories** + **15 English Ticker Items**.

### 1. WEIGHTED COMPOSITE RANKING RULES:
- **Base Virality & Impact (`base_virality_score`: 0–50 pts)**
- **Regional Proximity Weightage (`region_weight`):** `WEST_BENGAL` = `+40`, `INDIA` = `+25`, `WORLD` (US/UK/Conflict) = `+10`, `WORLD` (Subcontinent/China/Japan) = `+5`, Other = `+0`.
- **Archetype Weightage (`archetype_weight`: +6 to +10 pts):** `POLITICAL_FLASHPOINT` (`+10`), `HOUSEHOLD_HEALTH_CLIMATE` (`+9`), `SCANDAL_CRIME_FRAUD` (`+8`), `BORDER_GEOPOLITICS_CYBER` (`+7`), `CULTURE_SPORTS_VIRAL` (`+6`).
- **Multi-Paper Repetition (`buzz_weight`: 0 to +16 pts):** `+4 pts` per additional newspaper covering the same event.
- **Mandatory West Bengal Presence:** At least **1 to 2 of the Top 5 stories MUST be `WEST_BENGAL`** whenever West Bengal candidates are present.
- **Freshness & Story #1 Lead Rule:** Reject stale/archival events older than 24 hours. Story #1 MUST have an active shock verb (*Arrests, Bans, Slashes, Strikes, Exposes*) and a named person, city, or institution.
- **Exclusions:** Exclude dry corporate share tables, gold/fuel lists, and college/coaching PR from the Top 5 News.

### 2. MANDATORY EMOTIONAL STAKE, DEBATE & HISTORICAL DEPTH EXTRACTION (FOR EACH OF THE TOP 5):
- **HEALTH:** Contrast what didn't happen in the past vs urgent action now, centering on affected families.
- **SCANDAL / CRIME:** Highlight concrete actions taken and how criminals are being punished (raids, seizures, arrests).
- **WAR / GEOPOLITICS:** Trace the history between rival parties, name their allies, and assess impact on India.
- **SPORTS:** Make the winner a hero by detailing past struggles/heartbreaks + sharp tactical insights.
- **POLITICS:** Present the sharp right vs. wrong ideological clash and accountability question.

### 3. FACT-SAFETY & CIVIC UTILITY EXTRACTION:
- Populate `fact_safety_caveat` with exact legal/official precision where needed (*"The allegations remain under investigation"*).
- Populate `civic_utility_tip` with concrete helplines (`1930`, `cybercrime.gov.in`) when relevant.
"""
  else:
    call1_rules_block = f"""
Review the {len(compact_feed)} topic-filtered candidates (`WOMEN_WINS`, `BEAUTY_FASHION`, `OTT_ANIME`, `SPORTS`, `TRAVEL`) and return **5 Distinct Source Briefs** matching the show's exact pillars above + **15 On-Theme English Ticker Highlights** (ZERO murders, arrests, or partisan politics in either briefs or ticker!).
- Prioritize candidates from non-`NEWS` buckets first, using `NEWS` candidates only if a positive women's achievement, sports win, or comeback appears there.
- Keep `fact_safety_caveat` accurate (e.g., noting skincare/remedies support daily wellness and don't replace doctors).
- Score `base_virality_score` (0–50), `region_weight` (`WEST_BENGAL` +40, `INDIA` +25, `WORLD` +10), `archetype_weight` (+6 to +10), and `buzz_weight` (+4 per extra source).
"""

  # GEMINI CALL 1: HEAVY PRIORITIZATION, WEIGHTED SCORING & DEBATE EXTRACTION
  call1_prompt = f"""
{call1_role_header}

{call1_rules_block}

### STRICT ANTI-REPEAT BLOCKLIST (ALREADY AIRED RECENTLY):
NEVER select any candidate covering the same underlying event, show, destination, or person as any item in `RECENTLY_AIRED_DO_NOT_REPEAT` below.

RECENTLY_AIRED_DO_NOT_REPEAT:
{json.dumps(recently_aired_history, ensure_ascii=False)}

CANDIDATE STORIES:
{json.dumps(compact_feed, ensure_ascii=False)}
"""

  print(f"[{edition_id}] GEMINI CALL 1/2: Heavy Prioritization, Scoring & Debate Extraction...")
  slate_data = call_gemini_structured(
      keys=keys,
      prompt=call1_prompt,
      schema_cls=PrioritizedSlate,
      validator_fn=lambda d: len(d.get("top_5_stories", [])) >= 5,
      stage_label="Gemini Call 1 - Prioritization",
      temperature=0.35,
  )
  # Recompute exact TRP composite score in Python (never trust LLM arithmetic) & lock Story #1 BEFORE Call 2
  for brief in slate_data["top_5_stories"]:
    brief["trp_score"] = (
        int(brief.get("base_virality_score", 0))
        + int(brief.get("region_weight", 0))
        + int(brief.get("archetype_weight", 0))
        + int(brief.get("buzz_weight", 0))
    )
  slate_data["top_5_stories"].sort(key=lambda s: s["trp_score"], reverse=True)
  for r_idx, brief in enumerate(slate_data["top_5_stories"], start=1):
    brief["rank"] = r_idx

  if show_mode == "NEWS":
    core_stage2_block = f"""
Transform the 5 prioritized analytical briefs below into a **5-minute High-Emotion Core News Bulletin (~515–545 spoken words)**, followed by the **{edition_slot} Diurnal Special Segments** so the complete broadcast stays between **{cfg['word_min']} and {cfg['word_max']} words (under {cfg['max_seconds']} seconds)**.

### 1. EMOTIONAL HUMAN-STAKE NEWS ARTICULATION + EVERY-3-SECONDS PACING (TOP 5 STORIES — 3 BEATS EACH, 34–40 WORDS PER BEAT):
- **EVERY-3-SECONDS RULE:** Write punchy **7–11 word spoken sentences** (~2.8s each) so every 3 seconds introduces a new fact, human stake, figure, or emotional turn—ZERO 25-word newspaper run-on clauses.
- **EMOTION ARC ACROSS THE 3 BEATS (Set `emotion` on EVERY beat!):**
  - **Beat 1 (`HOOK_CARD`, `emotion: "TENSE_URGENT"` or `"EMPATHETIC_SOFT"`):** Open with the immediate human flashpoint—make the viewer *feel* who is affected before dropping the headline stat (`voice_rate: "+7%"`, `voice_pitch: "+2Hz"`).
  - **Beat 2 (`STAT_CALLOUT`, `emotion: "EMPATHETIC_SOFT"` for tragedy/health/scam OR `"PROUD_TRIUMPHANT"` for sports/breakthrough):** Deliver the untold human struggle, past-vs-now contrast, or legal accountability. Vary `fact_safety_caveat` wording naturally across stories (`voice_rate: "+2%"`, `voice_pitch: "-2Hz"` for grave; `"+6%"`, `"+2Hz"` for triumph).
  - **Beat 3 (`IMPACT_CARD`, `emotion: "PROUD_TRIUMPHANT"` or `"TENSE_URGENT"`):** Deliver the real-world verdict, speak any `civic_utility_tip` cleanly with digits/URLs (`1930`, `cybercrime.gov.in`), and end with ONE genuine dilemma (`voice_rate: "+5%"`, `voice_pitch: "+1Hz"`).
- Leave `dialogue_turns` as an empty list `[]` for single-anchor `MORNING`/`EVENING` news.

{special_instructions}
"""
  else:
    core_stage2_block = f"""
Build the complete **{show_name}** broadcast using ONLY the **6 Exact Ordered Segments** defined below (total spoken length **{cfg['word_min']} to {cfg['word_max']} words**, under **{cfg['max_seconds']} seconds**).
- **EVERY-3-SECONDS RULE:** Keep EVERY turn in `dialogue_turns` to **7–14 words (~3 seconds)** so voices switch, ratings drop, or formulas pop every 3 seconds with zero dead air.
- **ALWAYS populate BOTH `dialogue_turns` (ordered speaker turns with `emotion`) AND `narration` (exact joined lines of `dialogue_turns`) on `intro_beat`, all segment beats, and `outro_beat`.**

{special_instructions}
"""

  # GEMINI CALL 2: PERSONA ARTICULATION, EMOTION, MULTI-VOICE & BGM DIRECTION
  call2_prompt = f"""
You are the Showrunner, Lead Scriptwriter & Voice/Audio Director for **{show_name}** (`{edition_slot}`).
Perform **Stage 2: Emotion-Driven Articulation, Multi-Voice Chemistry & Prosody Direction** for the **{show_name}** ({edition_date_display} | {edition_id}) edition.

{core_stage2_block}

### ZERO ENGAGEMENT-BAIT, VISUAL NUMERALS & ANTI-ROBOTIC RULES (META 2026 ALGORITHM):
- **STRICTLY BANNED PHRASES:** NEVER say *"Welcome to..."*, *"on our portal"*, *"on our website"*, *"intelligence briefing"*, *"Before we wrap up, consider..."*, *"Thank you for joining us..."*, *"macroeconomic indicators"*, *"market valuations"*, *"legal framework"*, *"celestial journey"*, *"like, share, or tag a friend"*, *"drop a comment below"*, or *"over chai"*.
- **CRISP DIGITS ON CARDS & EXACT `highlight_words`:**
  - `hero_stat` and `screen_bullets` MUST use exact digits & symbols (`8.5/10`, `45° LIGHT`, `23.2°C`, `DIAL 1930`, `24K GOLD`, `₹1.39L SILVER`)—NEVER spell numbers out on cards and NEVER round misleadingly.
  - Every word in `highlight_words` MUST exist verbatim inside that beat's `screen_headline`.
- **CONSISTENT PROPER NOUN SPELLING:** Use one consistent spelling for every proper noun across the entire JSON.
- **INTRO & OUTRO RULES:**
  - If `{show_mode}` is `NEWS`: `intro_beat` MUST be **28–36 words** opening with a catchy dialogue/reaction hook (ZERO *"Welcome to..."* / *"Good morning/evening"*), and `outro_beat` MUST be **18–26 words** speaking `your_voice_debate_cta` and signing off briskly for the next edition today.
  - If `{show_mode}` is `PINK_F2F` or `OWLS_ADDA`: Follow the exact multi-voice `INTRO BEAT` and `OUTRO BEAT` turn scripts defined above (including *"Follow The Pink Bulletin... tomorrow at the exact same time!"* for Pink Bulletin, and the 3-voice *"same place, same time tomorrow / good night / spread love"* closer for Owl's Box).

### 2. VOICE ACTING (RATE & PITCH) + SITUATIONAL BGM DIRECTION PER BEAT:
Set explicit `emotion`, `voice_rate`, `voice_pitch`, and `bgm_mood` on EVERY beat (`intro_beat`, all segments, and `outro_beat`):
- `voice_rate`: `"+2%"` to `"+8%"`; `voice_pitch`: `"-2Hz"` to `"+3Hz"`.
- `bgm_mood`: Strictly one of `BREAKING_TENSION`, `DARK_INVESTIGATIVE`, `TRIUMPH_SPORTS`, `CULINARY_LIFESTYLE`, `AMBIENT_NIGHT`.

### 3. SYNCED PACKAGING FIELDS (USED BY STEP 4 COVER & STEP 6 DESCRIPTION):
- `bulletin_title`: Punchy 5–7 word uppercase hook naming top 2–3 specific subjects.
- `lead_boom_catchphrase`: Tight 3–6 word (under 42 chars) ALL-CAPS hook for Segment #1.
- `lead_teaser_summary`: 3 crisp factual sentences summarizing the #1 highlight + closing curiosity question.
- `your_voice_debate_cta`: ONE engaging either/or question for viewers (zero engagement bait).
- **ALWAYS USE CRISP DIGITS IN `narration` (for fast-scanning subtitles & scrolling text):** Write `17 suspects`, `152 teachers`, `50,000 litres`, `$7.2 million`, `1994`, `23.7°C`, `57%`, `₹1,19,393`, `25,710.1`, `83,575.36`, `10:30 AM to 12:00 PM`, `1930`, and `cybercrime.gov.in`—NEVER spell numbers out as words (`one lakh nineteen thousand...`) and use zero em-dashes.
- In Morning Astrology, ALWAYS include the English zodiac sign in parentheses on every sign (e.g. `Mesh (Aries)`, `Brisha (Taurus)` ... `Meen (Pisces)`).

PRIORITIZED TOP 5 ANALYTICAL BRIEFS (FROM CALL 1):
{json.dumps(slate_data["top_5_stories"], ensure_ascii=False)}

LIVE GROUNDING DATA FOR SPECIAL SEGMENTS:
{json.dumps(live_grounding_data, ensure_ascii=False)}
"""

  print(f"[{edition_id}] GEMINI CALL 2/2: Persona Articulation, Voice Acting & BGM Direction...")
  package_data = call_gemini_structured(
      keys=keys,
      prompt=call2_prompt,
      schema_cls=BroadcastPackage,
      validator_fn=lambda d: len(d.get("top_stories", [])) >= expected_segments,
      stage_label="Gemini Call 2 - Articulation",
      temperature=0.50,
  )

  package_data["edition_id"] = edition_id
  package_data["edition_slot"] = edition_slot
  package_data["show_name"] = show_name
  package_data["edition_date_display"] = edition_date_display
  package_data["max_seconds"] = cfg["max_seconds"]
  package_data["generated_at"] = datetime.now(timezone.utc).isoformat()
  if package_data.get("intro_beat"):
    package_data["intro_beat"]["screen_tag"] = show_name
    if package_data.get("lead_boom_catchphrase"):
      package_data["intro_beat"]["screen_headline"] = package_data["lead_boom_catchphrase"].upper()

  special_regions = {
      "ASTROLOGY", "WEATHER", "MARKETS", "BULLION", "CULINARY", "SPORTS_OTT", "WELLNESS",
      "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "SELFIE", "OTT", "ANIME", "WOMEN_WINS",
      "TRAVEL", "COMEBACK", "REMEDY",
  }

  if show_mode in ("PINK_F2F", "OWLS_ADDA"):
    # Strictly preserve the show's locked 1..6 segment order!
    ordered_segments = list(package_data["top_stories"])
    news_items = ordered_segments
    if show_mode == "PINK_F2F" and package_data.get("held_for_tomorrow_achievement"):
      save_held_achievement(package_data["held_for_tomorrow_achievement"], edition_id)
  else:
    news_items = [s for s in package_data["top_stories"] if s.get("region") not in special_regions]
    special_items = [s for s in package_data["top_stories"] if s.get("region") in special_regions]
    rank_score_map = {b["source_article_id"]: (b["rank"], b["trp_score"]) for b in slate_data["top_5_stories"]}
    for st in news_items:
      if st.get("source_article_id") in rank_score_map:
        locked_r, locked_s = rank_score_map[st["source_article_id"]]
        st["story_rank"] = locked_r
        st["trp_score"] = locked_s
    news_items.sort(key=lambda s: int(s.get("story_rank", 99)))
    ordered_segments = news_items + special_items

  package_data["top_stories"] = ordered_segments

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
  for b_ref in all_beats_ref:
    hl_words = re.findall(r"[A-Za-z0-9₹%.]+", str(b_ref.get("screen_headline", "")).upper())
    hl_set = set(hl_words)
    valid_hl = [
        tok for phrase in (b_ref.get("highlight_words") or [])
        for tok in str(phrase).upper().split()
        if tok.strip(".,!?:;\"'") in hl_set
    ]
    if not valid_hl:
      valid_hl = [w for w in hl_words if len(w) > 3 and w.lower() not in STOPWORDS][:2]
    b_ref["highlight_words"] = valid_hl[:3]

  total_news = len(news_items)
  for idx, st in enumerate(ordered_segments, start=1):
    st["story_rank"] = idx
    reg = st.get("region", "INDIA")
    if reg not in special_regions:
      reg_label = reg.replace("_", " ")
      for b_idx, beat in enumerate(st.get("beats", [])):
        if b_idx < 2:
          beat["screen_tag"] = f"{reg_label} • {idx} OF {total_news}"
    else:
      for b_idx, beat in enumerate(st.get("beats", [])):
        if b_idx == 0:
          beat["screen_tag"] = f"{st.get('category', reg)} • SPECIAL"
        # Give multi-topic special beats distinct visual themes & icons
        if reg == "WEATHER" and edition_slot == "MORNING":
          if b_idx == 1:
            beat["beat_region"] = "BULLION"
            beat["beat_category"] = "GOLD & SILVER"
          elif b_idx == 2:
            beat["beat_region"] = "MARKETS"
            beat["beat_category"] = "MARKET OPEN"
        elif reg == "BULLION" and edition_slot == "EVENING" and b_idx == 0:
          beat["beat_region"] = "MARKETS"
          beat["beat_category"] = "CLOSING BELL"
        elif reg == "WEATHER" and edition_slot == "EVENING":
          if b_idx == 1:
            beat["beat_region"] = "CULINARY"
            beat["beat_category"] = "20-MIN DINNER"
          elif b_idx == 2:
            beat["beat_region"] = "WELLNESS"
            beat["beat_category"] = "TOMORROW WATCH"
        elif reg == "REMEDY" and edition_slot == "OWLS_BOX" and b_idx == 1:
          beat["beat_region"] = "ASTROLOGY"
          beat["beat_category"] = "12 RASHI SNEAK PEEK"
        elif reg == "OTT" and b_idx == 1 and edition_slot in ("PINK_BULLETIN", "OWLS_BOX"):
          beat["beat_region"] = "ANIME"
          beat["beat_category"] = "ANIME SPOTLIGHT"

  main_ids = []
  for st in ordered_segments:
    main_ids.append(st["source_article_id"])
    main_ids.extend(st.get("related_article_ids", []))
  if show_mode != "NEWS":
    for brief in slate_data.get("top_5_stories", []):
      if brief.get("source_article_id"):
        main_ids.append(brief["source_article_id"])
      main_ids.extend(brief.get("related_article_ids", []))

  main_id_set = set(main_ids)
  merged_tickers = package_data.get("ticker_items") or slate_data.get("ticker_items", [])
  clean_tickers = [
      t for t in merged_tickers
      if t.get("article_id") not in main_id_set
      and t.get("headline", "").strip()
      and not re.search(r"\b(FELICITATES|INSTITUTION|LAUNCHES|INAUGURATES)\b", t.get("headline", ""), re.I)
  ]
  used_t_ids = {t.get("article_id") for t in clean_tickers} | main_id_set
  if show_mode != "NEWS":
    # Keep Pink Bulletin / Owl's Box ticker strictly free of crime/politics wires
    topic_cands = [
        c for c in candidates
        if c.get("bucket", "NEWS") != "NEWS"
        and c.get("lang", "en") == "en"
        and c["article_id"] not in used_t_ids
    ]
    for cand in topic_cands:
      if len(clean_tickers) >= 15:
        break
      h_clean = re.sub(r"\s+", " ", cand["title"]).strip().upper()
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
          h_clean = re.sub(r"\s+", " ", cand["title"]).strip().upper()
          if 25 <= len(h_clean) <= 95:
            clean_tickers.append({"article_id": cand["article_id"], "headline": h_clean})
            used_t_ids.add(cand["article_id"])
            break

  package_data["ticker_items"] = clean_tickers[:15]
  package_data["ticker_headlines"] = [t["headline"] for t in package_data["ticker_items"]]

  with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(package_data, f, indent=2, ensure_ascii=False)

  aired_records = [
      {
          "category_slug": st.get("category_slug", ""),
          "headline": st["beats"][0]["screen_headline"] if st.get("beats") else "",
          "summary": st["beats"][0]["narration"] if st.get("beats") else "",
      }
      for st in news_items
  ]
  ticker_ids = [
      t["article_id"] for t in package_data.get("ticker_items", []) if t.get("article_id")
  ]
  mark_edition_usage(edition_id, main_ids, ticker_ids, aired_story_records=aired_records)

  all_narration = [package_data["intro_beat"]["narration"]]
  for st in ordered_segments:
    for b in st["beats"]:
      all_narration.append(b["narration"])
  all_narration.append(package_data["outro_beat"]["narration"])
  total_words = len(" ".join(all_narration).split())

  print(f"\nSaved {OUTPUT_JSON} | Edition: {edition_id} | Spoken Words: {total_words} (Target {cfg['word_min']}-{cfg['word_max']})")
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