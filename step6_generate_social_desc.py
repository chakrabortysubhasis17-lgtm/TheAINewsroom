from datetime import datetime, timedelta, timezone
import json
import os
import re
import time
from typing import List
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_JSON = os.path.join(BASE_DIR, "broadcast_package.json")
DOSSIER_JSON = os.path.join(BASE_DIR, "build", "deep_research_dossier.json")
DESC_TXT = os.path.join(BASE_DIR, "desc.txt")

IST = timezone(timedelta(hours=5, minutes=30))
MAX_FB_CHARS = 2190

TOP_WIDENET_TAGS = ["#Kolkata", "#WestBengal", "#IndiaNews", "#WorldNews"]

STOPWORDS = {
    "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "with",
    "is", "are", "was", "were", "as", "by", "from", "after", "over", "says",
    "new", "amid", "into", "up", "out", "that", "this", "it", "be", "has",
    "your", "our", "more", "what", "how", "why", "will", "just", "per", "cent",
    "top", "live", "news", "update", "updates", "today", "briefing", "edition",
    "special", "segment", "ahead", "watch", "full", "story", "stories",
}

SECTION_HASHTAG_MAP = {
    "MARKETS": ["#Nifty50", "#Sensex", "#ShareMarket"],
    "BULLION": ["#GoldRate", "#KolkataGold", "#SilverRate"],
    "ASTROLOGY": ["#DailyRashifal", "#Rashifal", "#HoroscopeToday"],
    "WEATHER": ["#KolkataWeather", "#WeatherUpdate"],
    "CULINARY": ["#BengaliFood", "#KolkataFood"],
    "SPORTS_OTT": ["#IndianSports", "#ISL", "#Cricket"],
    "WELLNESS": ["#HealthTips", "#Wellness"],
    "BEAUTY_WEATHER": ["#PinkBulletin", "#SkincareIndia", "#BeautyTips"],
    "BEAUTY_GLOBAL": ["#GlobalBeauty", "#GlowTips"],
    "FASHION": ["#IndianFashion", "#StyleTips", "#SareeStyle"],
    "LADIES_GYM": ["#LadiesGym", "#WomenFitness", "#FitnessIndia"],
    "EATING_HABITS": ["#HealthyEating", "#BengaliDiet", "#NutritionTips"],
    "SELFIE": ["#SelfieTips", "#PoseIdeas"],
    "WOMEN_WINS": ["#WomenEmpowerment", "#IndianWomen"],
    "OTT": ["#OTTReviews", "#WebSeries", "#Hoichoi", "#NetflixIndia"],
    "ANIME": ["#AnimeIndia", "#HindiAnime"],
    "TRAVEL": ["#IndianTravel", "#IncredibleIndia", "#OffbeatIndia"],
    "REMEDY": ["#HomeRemedies", "#Ayurveda", "#NaturalWellness"],
    "COMEBACK": ["#ComebackStory", "#OwlsBox"],
}


class HeadlineItem(BaseModel):
  emoji: str = Field(
      description=(
          "Single clean category emoji: '🔴' (Bengal/India/Crime/Politics), '🌍' (World), '📉' (Markets), '💰' (Gold/Silver), "
          "'🌦️' (Weather), '🔮' (Rashifal), '🍽️' (Culinary), '🏏' (Sports), '🎬' (OTT/Anime/Films), '🏔️' (Travel), "
          "'🔥' (Comeback/Discovery), '🌿' (Home Remedies/Bonus Wind-Down), '💄' (Weather Beauty), '👗' (Indian Fashion), "
          "'🌸' (Global Beauty), '📸' (Selfie Tips), '🏆' (Women Achievers), '⏰' (Tomorrow Watchlist)"
      )
  )
  category_slug: str = Field(
      description="ALL-CAPS 1-3 word subject slug (e.g. 'NADIMUL HAQUE', 'MALDA DOUBLE MURDER', 'CYBER FRAUD', 'ISRAEL', 'MARKETS', 'KOLKATA GOLD & SILVER')"
  )
  summary: str = Field(
      description=(
          "2-3 crisp, authoritative sentences with exact dates, numbers, legal caveats ('allegations remain under investigation'), "
          "actionable civic tips ('Never install APKs from unknown links. Report cyber fraud at 1930 or cybercrime.gov.in.'), "
          "or local gold disclaimers ('prices vary by source, jeweller, taxes and making charges')."
      )
  )


class Option2FacebookPost(BaseModel):
  fb_high_search_keywords: List[str] = Field(
      description=(
          "STEP 1A (COMPLETE FIRST): 8 to 14 highest-searched natural-language phrases Indian, Kolkata/Bengal & global "
          "users actively type into the Facebook Search bar today for these exact stories (e.g. 'PM Modi G20 Miami', "
          "'Asansol coal mine blast', 'IndiGo flight cancelled today', 'Kolkata gold rate today', 'Nifty 50 levels', "
          "'Daily Rashifal today', exact OTT/anime titles or fashion/skincare queries). Keep every phrase grounded in today's stories."
      )
  )
  fb_high_search_hashtags: List[str] = Field(
      description=(
          "STEP 1B (COMPLETE FIRST): 6 to 8 highest-searched Facebook discovery hashtags (PascalCase starting with '#') "
          "directly tied to today's breaking names, places, shows & utilities (mix high-demand entity tags + mid-volume "
          "niche tags; exclude #Kolkata, #WestBengal, #IndiaNews, #WorldNews)."
      )
  )
  lead_boom_catchphrase: str = Field(
      description="ALL-CAPS 4-7 word breaking catchphrase for Story #1 (e.g. 'WEST BENGAL TO BECOME PASCHIMBANGA?')"
  )
  lead_teaser: str = Field(
      description=(
          "3-4 factual sentences explaining Story #1, explicitly clarifying legal/official status (e.g. 'West Bengal has NOT "
          "been officially renamed yet.'), and ending with one sharp curiosity question."
      )
  )
  top_headlines: List[HeadlineItem] = Field(
      description=(
          "Ordered list covering Stories #2-#8 (MORNING) or Stories #2-#5 (EVENING) PLUS EVERY additional diurnal segment "
          "(Markets, Gold & Silver, Weather, Rashifal, Culinary, Sports/OTT, Tomorrow Watchlist)."
      )
  )
  your_voice_question: str = Field(
      description=(
          "ONE practical, relatable middle-class question on Story #1 (NO academic jargon and NO engagement bait)."
      )
  )
  helpful_resources: List[str] = Field(
      default_factory=list,
      description=(
          "2 to 3 verified Indian/West Bengal citizen help portals or helplines matching today's stories "
          "(e.g. 'Cyber Fraud: 1930 | cybercrime.gov.in', 'Kolkata Police: 100', 'IMD Weather: mausam.imd.gov.in', "
          "'WB Tourism: wbtdcl.com', 'Consumer Helpline: 1915'). NEVER include US/foreign helplines."
      ),
  )
  bottom_entity_hashtags: List[str] = Field(
      description=(
          "5 to 7 PascalCase story & additional-section hashtags starting with '#' (e.g. #Paschimbanga, #NadimulHaque, "
          "#CyberFraud, #Nifty50, #GoldRate, #BengaliFood)."
      )
  )


def _normalize_hashtag(raw: str) -> str:
  cleaned = re.sub(r"[^A-Za-z0-9]", "", str(raw).lstrip("#")).strip()
  if len(cleaned) < 3 or len(cleaned) > 26 or not cleaned[0].isalpha():
    return ""
  return f"#{cleaned[0].upper()}{cleaned[1:]}"


def build_bottom_hashtags(package: dict, extra_tags: List[str]) -> str:
  """Outputs 6-8 focused vertical + breaking-entity tags (zero overlap with the 4 top wide-net tags)."""
  blocked = {t.lower() for t in TOP_WIDENET_TAGS} | {"#kolkatanews", "#india", "#world", "#breakingnews"}
  tags: List[str] = []

  # Prioritize specific story entities first, then edition verticals
  for raw in extra_tags:
    norm = _normalize_hashtag(raw)
    if norm and norm.lower() not in blocked and norm not in tags:
      tags.append(norm)

  for st in package.get("top_stories", []):
    reg = str(st.get("region", "")).upper()
    cat = str(st.get("category", "")).upper()
    for key, sec_tags in SECTION_HASHTAG_MAP.items():
      if key in reg or key in cat:
        for t in sec_tags:
          if t.lower() not in blocked and t not in tags:
            tags.append(t)

  return " ".join(tags[:8])


def assemble_option2_post(payload: Option2FacebookPost, package: dict) -> str:
  now_ist = datetime.now(IST)
  date_banner = (
      package.get("edition_date_display")
      or f"{now_ist.day} {now_ist.strftime('%B %Y').upper()}"
  )

  slot_up = str(package.get("edition_slot", "")).upper()
  if slot_up == "PINK_BULLETIN":
    banner_suffix = "THE AI NEWSROOM | PINK BULLETIN | BEAUTY, FASHION, SELFIE, OTT & WOMEN"
  elif slot_up == "OWLS_BOX":
    banner_suffix = "THE AI NEWSROOM | OWL'S BOX | OTT & ANIME, SPORTS, TRAVEL & REMEDIES"
  elif slot_up == "EVENING":
    banner_suffix = "THE AI NEWSROOM | QUICK EVENING BITES | BENGAL, INDIA & WORLD NEWS"
  else:
    banner_suffix = "THE AI NEWSROOM | MORNING RISER | BENGAL, INDIA & WORLD NEWS"

  top_tags_line = " ".join(TOP_WIDENET_TAGS)
  header_line = f"{date_banner} | {banner_suffix}"

  boom = payload.lead_boom_catchphrase.replace("**", "").strip().upper()
  teaser = payload.lead_teaser.replace("**", "").strip()
  lead_block = f"{boom} {teaser}"

  def _pick_exact_emoji(slug_u: str, summ_u: str, raw_em: str, slot_code: str) -> str:
    txt = f"{slug_u} {summ_u}"
    if any(k in slug_u for k in ("OTT", "ANIME", "FILM", "MOVIE", "SERIES", "SHOW", "EETHA")):
      return "🎬"
    if any(k in slug_u for k in ("GLOBAL BEAUTY", "AUSTRALIAN", "KOREAN", "JAPANESE", "FRENCH", "KENYAN")):
      return "🌸"
    if any(k in slug_u for k in ("WEATHER BEAUTY", "SKINCARE", "SKIN", "GLOW")):
      return "💄"
    if any(k in slug_u for k in ("FASHION", "SAREE", "STYLE", "DRESS", "KURTI")):
      return "👗"
    if any(k in slug_u for k in ("GYM", "WORKOUT", "FITNESS", "STRENGTH", "POSTURE")):
      return "💪"
    if any(k in slug_u for k in ("EATING", "NUTRITION", "DIET", "HABIT", "PROTEIN")):
      return "🥗"
    if "SELFIE" in slug_u or "POSE" in slug_u:
      return "📸"
    if any(k in slug_u for k in ("WOMEN", "ACHIEVER", "KISAN", "EMPOWER")):
      return "🏆"
    if any(k in slug_u for k in ("RASHI", "ASTRO", "HOROSCOPE", "PANCHANG")):
      return "🔮"
    if any(k in slug_u for k in ("REMEDY", "REMEDIES", "WIND-DOWN", "AYURVED", "BEDTIME")):
      return "🌿"
    if any(k in slug_u for k in ("TRAVEL", "ESCAPE", "SONAMARG", "DARJEELING", "DIGHA", "GETAWAY", "HILL")):
      return "🏔️"
    if any(k in slug_u for k in ("SPORTS", "CRICKET", "HOCKEY", "FOOTBALL", "ISL", "WORLD CUP", "MATCH")):
      return "🏏"
    if any(k in slug_u for k in ("COMEBACK", "DISCOVERY", "GECKO", "HERO")):
      return "🔥"
    if any(k in slug_u for k in ("DINNER", "CULINARY", "RECIPE", "KHICHDI")):
      return "🍽️"
    if "WATCHLIST" in slug_u or "TOMORROW" in slug_u:
      return "⏰"
    if any(k in slug_u for k in ("GOLD", "SILVER", "BULLION")):
      return "💰"
    if any(k in slug_u for k in ("MARKET", "NIFTY", "SENSEX", "STOCK", "DALAL")):
      return "📉"
    if "WEATHER" in slug_u or "CHILL" in slug_u or "TEMPERATURE" in txt:
      return "🌦️"
    if any(k in slug_u for k in ("INDIGO", "FLIGHT", "AVIATION", "AIRLINE", "AIRPORT")):
      return "✈️"
    if any(k in slug_u for k in ("MINE", "BLAST", "QUAKE", "EARTHQUAKE", "FIRE", "RESCUE", "STRANDED", "DISASTER")):
      return "🚨"
    if any(k in slug_u for k in ("DEFENSE", "DEFENCE", "ARMY", "MISSILE", "IAF", "NAVY")):
      return "🛡️"
    if any(k in slug_u for k in ("SERBIA", "UKRAINE", "RUSSIA", "ISRAEL", "IRAN", "US ", "WORLD", "CANADA", "CHINA", "GANSU")):
      return "🌍"
    clean_raw = raw_em.strip()
    if clean_raw and clean_raw != "🩺":
      return clean_raw
    return "✨" if slot_code in ("PINK_BULLETIN", "OWLS_BOX") else "🔴"

  chai_clean_re = re.compile(r"\b(grab\s+your\s+warm\s+cup\s+of\s+chai|warm\s+cup\s+of\s+chai|cup\s+of\s+chai|over\s+chai)\b", re.I)
  lead_block = chai_clean_re.sub("settle in for the night", lead_block)

  headline_lines = []
  for item in payload.top_headlines:
    slug = item.category_slug.replace("**", "").strip().upper().rstrip(":")
    slug = re.sub(r"\b(\w+)\s+\1\b", r"\1", slug)
    summ = chai_clean_re.sub("a cozy evening", item.summary.replace("**", "").strip())
    em = _pick_exact_emoji(slug, summ.upper(), item.emoji, slot_up)
    if slug == "BEAUTY" and em == "💄":
      slug = "WEATHER BEAUTY"
    headline_lines.append(f"{em} {slug}: {summ}")

  if slot_up in ("MORNING", "EVENING"):
    res_list = [r.replace("**", "").strip() for r in (payload.helpful_resources or []) if r and r.strip()][:3]
    if not res_list:
      res_list = ["Kolkata Police: 100", "Cyber Fraud: 1930 (cybercrime.gov.in)", "IMD Weather: mausam.imd.gov.in"]
    resources_block = "USEFUL HELPLINES & PORTALS: " + " • ".join(res_list)
  else:
    resources_block = ""

  voice_q = payload.your_voice_question.replace("**", "").strip()
  cta_block = f"YOUR VOICE MATTERS: {voice_q} Share your view below."
  if slot_up == "PINK_BULLETIN":
    follow_line = "Follow The AI Newsroom: Pink Bulletin (2 PM) | Quick Evening Bites (7 PM) | Owl's Box (Nightly) | Morning Riser (8 AM)."
  elif slot_up == "OWLS_BOX":
    follow_line = "Follow The AI Newsroom: Owl's Box (Nightly) | Morning Riser (8 AM) | Pink Bulletin (2 PM) | Quick Evening Bites (7 PM)."
  else:
    follow_line = "Follow The AI Newsroom: Morning Riser (8 AM) | Pink Bulletin (2 PM) | Quick Evening Bites (7 PM) | Owl's Box (Nightly)."
  merged_entity_tags = list(payload.fb_high_search_hashtags or []) + list(payload.bottom_entity_hashtags or [])
  bottom_tags_line = build_bottom_hashtags(package, merged_entity_tags)

  sec_title = (
      "INSIDE TODAY'S PINK BULLETIN:" if slot_up == "PINK_BULLETIN"
      else ("INSIDE TONIGHT'S OWL'S BOX:" if slot_up == "OWLS_BOX" else "TOP HEADLINES:")
  )

  def _compose(h_lines: List[str]) -> str:
    headlines_section = f"{sec_title}\n\n" + "\n\n".join(h_lines)
    parts = [f"{top_tags_line}\n{header_line}", lead_block, headlines_section]
    if resources_block:
      parts.append(resources_block)
    parts.extend([cta_block, follow_line, bottom_tags_line])
    return "\n\n".join(parts).strip()

  full_text = _compose(headline_lines)
  if len(full_text) <= MAX_FB_CHARS:
    return full_text

  # Trim longest headline items at full sentence boundaries first (avoiding ugly mid-sentence '...' cuts)
  trimmed = list(headline_lines)
  while len(_compose(trimmed)) > MAX_FB_CHARS:
    multi_sent = [
        i for i, ln in enumerate(trimmed)
        if len(re.findall(r"[.!?](?:\s|$)", ln)) >= 2 and len(ln) > 95
    ]
    if multi_sent:
      longest_idx = max(multi_sent, key=lambda i: len(trimmed[i]))
      line = trimmed[longest_idx]
      sents = re.split(r"(?<=[.!?])\s+", line.strip())
      if len(sents) >= 2:
        trimmed[longest_idx] = " ".join(sents[:-1]).strip()
        continue

    longest_idx = max(range(len(trimmed)), key=lambda i: len(trimmed[i]))
    line = trimmed[longest_idx]
    if len(line) <= 90:
      break
    cut = line[: len(line) - 35]
    last_sep = max(cut.rfind("."), cut.rfind("?"), cut.rfind("!"), cut.rfind(","), cut.rfind(";"))
    if last_sep > 55:
      trimmed[longest_idx] = cut[:last_sep].rstrip(",; ") + "."
    else:
      sp = cut.rfind(" ")
      trimmed[longest_idx] = (cut[:sp].rstrip(",; ") + ".") if sp > 45 else cut

  return _compose(trimmed)


def generate_descriptions():
  if not os.path.isfile(PACKAGE_JSON):
    raise FileNotFoundError(f"Missing {PACKAGE_JSON}")

  print(f"[Step 6] Loading {PACKAGE_JSON} & deep research dossier for Option 2 Facebook description...", flush=True)
  with open(PACKAGE_JSON, "r", encoding="utf-8") as f:
    package = json.load(f)

  dossier_stories: dict = {}
  if os.path.isfile(DOSSIER_JSON):
    try:
      with open(DOSSIER_JSON, "r", encoding="utf-8") as df:
        dossier_stories = (json.load(df) or {}).get("stories") or {}
      print(f"[Step 6] Loaded deep multi-source dossier ({len(dossier_stories)} stories) from {DOSSIER_JSON}.", flush=True)
    except Exception:
      dossier_stories = {}

  from google import genai
  from google.genai import types
  from step2_gemini_editor import MODEL_CANDIDATES, SAFETY_SETTINGS, clean_and_parse_json, load_gemini_keys

  keys = load_gemini_keys()
  slot_code = str(package.get("edition_slot", "DAILY")).upper()
  is_morning_8 = slot_code == "MORNING"
  per_item_words = (
      "10–15 words (1 crisp complete sentence)"
      if slot_code in ("MORNING", "PINK_BULLETIN")
      else "14–21 words (1–2 crisp complete sentences)"
  )
  news_range_txt = "Stories #2–#8" if is_morning_8 else "Stories #2–#5"

  prompt = f"""
You are the Senior Social Media Editor & Facebook Search SEO Specialist for a high-trust Indian digital news desk (Kolkata, West Bengal, India & World).
Execute this strictly in **TWO SEQUENTIAL PHASES** inside the JSON output (targeting **1,750 to 2,060 total characters** in the final Option 2 description; hard cap 2,190 chars):

### PHASE 1 — IDENTIFY HIGHEST-SEARCHED FACEBOOK KEYWORDS & HASHTAGS FIRST (`fb_high_search_keywords`, `fb_high_search_hashtags`):
- Scan ALL stories, `deep_research_brief` facts, named leaders/celebrities/athletes, exact cities/districts, OTT/anime titles, market/gold terms, and weather/rashifal topics below.
- Populate `fb_high_search_keywords` with **8 to 14 exact search queries** people in Kolkata, West Bengal, and India type into the Facebook Search bar today (e.g., exact person + event, city + incident, show title + platform, `"Kolkata gold rate today"`, `"IndiGo flight delay"`).
- Populate `fb_high_search_hashtags` with **6 to 8 highest-searched, clickable Facebook hashtags** (balancing high-volume breaking entity tags with targeted niche tags—zero generic filler like `#Viral` or `#Trending`, and zero overlap with `#Kolkata #WestBengal #IndiaNews #WorldNews`).

### PHASE 2 — WRITE THE EXACT OPTION 2 DESCRIPTION USING THOSE KEYWORDS & HASHTAGS:
- **NATURAL FACEBOOK SEO WEAVING (ZERO KEYWORD STUFFING):** Naturally integrate the top keywords from `fb_high_search_keywords` into `lead_boom_catchphrase`, `lead_teaser`, `top_headlines`, and `your_voice_question` so every sentence reads smoothly for human readers while matching real Facebook Search intent.
- Copy your highest-performing tags from `fb_high_search_hashtags` into `bottom_entity_hashtags` cleanly.

STRICT EDITORIAL & META 2026 ALGORITHM RULES:
1. **STRICT VIDEO-TO-DESCRIPTION TRUTH LOCK (ZERO MISMATCHES ALLOWED!):**
   - Treat `stories[].narration`, `headline`, `bullets`, and `visual_stats` (what viewers actually hear and see in the final video) as the **STRICT SINGLE SOURCE OF TRUTH**.
   - Use `deep_research_brief` ONLY to confirm exact spellings of names/towns and official legal caveats—**NEVER introduce any country, trade partner, leader, or number in `desc.txt` that differs from or contradicts the spoken video narration!**
2. **Lead Boom & Teaser (`lead_boom_catchphrase`, `lead_teaser`):**
   - Use Story #1 to write a tight ALL-CAPS **2–5 word (under 36 characters)** catchphrase matching `package.lead_boom_catchphrase`.
   - Write **2 tight, complete sentences (under 38 words total)** capturing the real deep trigger, exact place/official status (`fact_safety_caveat`), and ending with one sharp curiosity question. Do NOT repeat Story #1 inside `top_headlines`.
3. **`top_headlines` (Definite Categories — ZERO Timestamps, STRICTLY {per_item_words} per item so ALL bullets fit under 2,190 chars with ZERO trimming!):**
   - Write **sharp, detailed adult journalism using plain everyday Indian English** (simple clear words any Class 6 student can read, while keeping 100% of the serious adult facts, numbers, and nuances—never childish or watered down; keep authentic remedy/show names intact explained simply). NEVER repeat words in `category_slug` (e.g., use `WEATHER BEAUTY`, NEVER `BEAUTY BEAUTY`).
   - For `MORNING`/`EVENING`, cover **{news_range_txt}** + Markets & Gold (pre-9:15 AM or weekend clearly labeled!) + Weather (cite exact NIGHT MIN chill, NEVER afternoon max as night chill!) + Evening 20-Min Dinner & Tomorrow's 3-Point Watchlist (or Morning 12-Rashi).
   - For `PINK_BULLETIN`, follow the EXACT video order (`💄 WEATHER BEAUTY` -> `👗 INDIAN FASHION` -> `🌸 GLOBAL BEAUTY` -> `💪 LADIES GYM` -> `🥗 EATING HABITS` -> `📸 SELFIE TIPS` -> `🎬 FILMS, OTT & ANIME` -> `🏆 BONUS: WOMEN ACHIEVERS`). ALWAYS name EVERY OTT film/show AND anime title covered in the video, today's global guest ritual, A+B fashion combo, Sohini's ladies-gym tip, Nandini's Bengali-home eating habit, selfie setting, AND both today's named woman achiever + `held_for_tomorrow_achievement` teaser! Leave `helpful_resources` as `[]`.
   - For `OWLS_BOX` (100% gender-neutral late-night show for ALL viewers—NEVER use `"chai"`!), follow the EXACT video order and ALWAYS include ALL reviewed OTT & anime titles with their exact `/10` ratings (`🎬`), sports (`🏏`), Indian travel commute from Kolkata (`🏔️`), weather (`🌦️`), comeback/discovery hero (`🔥`), AND both bedtime home remedies + 12-Rashi Sneak Peek (`🌿` / `🔮`). Leave `helpful_resources` as `[]`.
   - For `MORNING`/`EVENING` News ONLY: include occasion gold utility (with brief jeweller GST/making-charges caveat), explicit Dalal Street Buy/Avoid names matching `visual_stats`, ultra-compact 12-sign Rashifal if present, and populate `helpful_resources` with 2–3 verified Indian/Bengal helplines/portals (`1930 / cybercrime.gov.in`, `Kolkata Police 100`, `mausam.imd.gov.in`, `wbtdcl.com`, `1915`).
4. **Zero Engagement Bait, Zero Markdown & Strict Spelling Proofread:**
   - NEVER include `**`, `##`, timestamps, file names, `"vote in comments"`, or `"like, share, tag a friend"`.
   - Proofread every word, proper noun, show title, Indian city, and hashtag letter-by-letter—ZERO typos, ZERO stray letters, and ZERO doubled words.
   - `your_voice_question` must be ONE relatable middle-class either/or question on Story #1 (use `package.your_voice_debate_cta` if provided).

BROADCAST DATA + DEEP MULTI-SOURCE RESEARCH BRIEFS:
{json.dumps({
    "edition_slot": package.get("edition_slot", "DAILY"),
    "edition_date_display": package.get("edition_date_display", ""),
    "today_weekday": datetime.now(IST).strftime("%A"),
    "lead_boom_catchphrase": package.get("lead_boom_catchphrase", ""),
    "lead_teaser_summary": package.get("lead_teaser_summary", ""),
    "your_voice_debate_cta": package.get("your_voice_debate_cta", ""),
    "held_for_tomorrow_achievement": package.get("held_for_tomorrow_achievement", ""),
    "stories": [
        {
            "rank": st.get("story_rank"),
            "region": st.get("region", ""),
            "category": st.get("category", ""),
            "category_slug": st.get("category_slug", ""),
            "fact_safety_caveat": st.get("fact_safety_caveat", ""),
            "civic_utility_tip": st.get("civic_utility_tip", ""),
            "headline": st["beats"][0]["screen_headline"] if st.get("beats") else "",
            "bullets": [b for beat in st.get("beats", []) for b in beat.get("screen_bullets", [])][:6],
            "card_takeaways": [t for beat in st.get("beats", []) for t in beat.get("card_takeaways", [])][:6],
            "visual_stats": [v for beat in st.get("beats", []) for v in beat.get("visual_stats", [])][:8],
            "weather_grid": [w for beat in st.get("beats", []) for w in beat.get("weather_grid", [])][:12],
            "narration": " ".join(beat.get("narration", "") for beat in st.get("beats", [])),
            "deep_research_brief": (dossier_stories.get(str(st.get("story_rank"))) or {}).get("studied_research_brief", {}),
        }
        for st in package.get("top_stories", [])
    ],
}, ensure_ascii=False)}
"""

  facebook_desc = ""
  active_keys = list(keys)
  round_num = 0

  while not facebook_desc:
    if not active_keys:
      raise RuntimeError("All Gemini API keys are permanently suspended or invalid.")

    round_num += 1
    if round_num > 1:
      print(f"\n[Gemini Call 3 - Facebook Desc] Starting Retry Round #{round_num} immediately...", flush=True)

    dead_keys: list[str] = []
    for idx, api_key in enumerate(active_keys, start=1):
      masked = f"{api_key[:10]}...{api_key[-4:]}" if len(api_key) > 14 else "***"
      client = genai.Client(api_key=api_key)
      key_permanently_dead = False

      for model_name in MODEL_CANDIDATES:
        print(
            f"[Gemini Call 3 - Facebook Desc] Round {round_num} | Key {idx}/{len(active_keys)} ({masked}) | Model: {model_name}...",
            flush=True,
        )
        t_req = time.perf_counter()
        try:
          resp = client.models.generate_content(
              model=model_name,
              contents=prompt,
              config=types.GenerateContentConfig(
                  response_mime_type="application/json",
                  response_schema=Option2FacebookPost,
                  temperature=0.40,
                  safety_settings=SAFETY_SETTINGS,
              ),
          )
          raw_text = resp.text if resp else ""
          if not raw_text and resp and resp.candidates:
            for part in resp.candidates[0].content.parts:
              if getattr(part, "text", None):
                raw_text = part.text
                break
          parsed_dict = clean_and_parse_json(raw_text)
          payload_obj = Option2FacebookPost(**parsed_dict)
          cand_txt = assemble_option2_post(payload_obj, package)
          if len(cand_txt) >= 1100:
            print(
                f"[Gemini Call 3 - Facebook Desc] OK via Key {idx} ({model_name}) in {time.perf_counter() - t_req:.1f}s.",
                flush=True,
            )
            print(f"[Step 6 | FB Search Keywords] {', '.join(payload_obj.fb_high_search_keywords)}", flush=True)
            print(f"[Step 6 | FB Search Hashtags] {' '.join(payload_obj.fb_high_search_hashtags)}", flush=True)
            facebook_desc = cand_txt
            break
          print(
              f"[Gemini Call 3 - Facebook Desc] Key {idx} ({model_name}) returned short output ({len(cand_txt)} chars); rotating immediately...",
              flush=True,
          )
        except Exception as exc:
          err_msg = str(exc)
          print(
              f"[Gemini Call 3 - Facebook Desc] Key {idx} ({model_name}) failed ({err_msg[:120]}); rotating immediately...",
              flush=True,
          )
          if "CONSUMER_SUSPENDED" in err_msg or "API_KEY_INVALID" in err_msg:
            print(f"[Gemini Call 3 - Facebook Desc] Permanently removing invalid/suspended key {masked}.", flush=True)
            dead_keys.append(api_key)
            key_permanently_dead = True
            break

      if facebook_desc:
        break
      if key_permanently_dead:
        continue

    for dk in dead_keys:
      if dk in active_keys:
        active_keys.remove(dk)

  with open(DESC_TXT, "w", encoding="utf-8-sig") as out:
    out.write(facebook_desc.strip() + "\n")
    out.flush()

  print(f"[OK] Saved Option 2 Facebook description ({len(facebook_desc)} chars) to: {DESC_TXT}", flush=True)


if __name__ == "__main__":
  generate_descriptions()