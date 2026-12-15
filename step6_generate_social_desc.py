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
TIMELINE_JSON = os.path.join(BASE_DIR, "build", "timeline.json")
DESC_TXT = os.path.join(BASE_DIR, "desc.txt")

IST = timezone(timedelta(hours=5, minutes=30))
MAX_FB_CHARS = 2190

TOP_WIDENET_TAGS = ["#Kolkata", "#WestBengal", "#IndiaNews", "#WorldNews"]
UNIVERSAL_REELS_TAGS = ["#FacebookReels", "#ReelsIndia"]

PINK_HASHTAG_CLUSTERS = {
    "general": ["#WomenTips", "#GirlsHacks", "#DailyTipsForWomen", "#LifeHacksForGirls", "#WomenLifestyle", "#TrendingReels"],
    "beauty": ["#BeautyTips", "#SkincareTips", "#MakeupHacks", "#NaturalBeauty", "#GlowingSkinTips", "#WomenBeauty", "#FBReels", "#ViralReels"],
    "fashion": ["#FashionTips", "#StylingHacks", "#WomenFashion", "#OutfitIdeas", "#StyleTipsForWomen", "#DesiFashion", "#ExplorePage"],
    "wellness": ["#WomensHealth", "#SelfCareTips", "#WellnessForWomen", "#HealthyHabits", "#FitnessTipsForWomen", "#WomenEmpowerment", "#Trending"],
}

OWLS_HASHTAG_CLUSTERS = {
    "general": ["#OwlsBox", "#LateNightAdda", "#NightOwlsIndia", "#KolkataNightlife", "#TrendingReels", "#ExplorePage", "#ViralReels"],
    "cinema_ott": ["#MovieReviews", "#CinemaReview", "#OTTReviews", "#WebSeriesIndia", "#AnimeIndia", "#NetflixIndia", "#Hoichoi", "#MustWatch"],
    "travel_sports": ["#IndianTravel", "#WeekendGetawayKolkata", "#OffbeatIndia", "#IndianSports", "#CricketIndia", "#ComebackStory", "#MotivationIndia"],
    "night_hacks": ["#HomeRemedies", "#SleepTips", "#MidnightSnacks", "#LifeHacksIndia", "#TechTipsIndia", "#DailyRashifal", "#WellnessIndia"],
}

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
  story_rank: int = Field(
      default=0,
      description="Exact numeric rank (1..10) from the input stories[] list so Python attaches the exact MM:SS chapter timestamp."
  )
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
          "1 crisp, complete, high-impact sentence preserving the strongest exact numbers, names, ratings, or legal caveats "
          "directly from stories[].narration (e.g. '5,000+ artisans', '9.0/10', '₹1,20,213', '14.9°C')."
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
          "2 tight factual sentences derived strictly from stories[].narration (never inventing outfits or details not spoken), "
          "including any required legal/official caveat. Do NOT add a question here (reserved for your_voice_question)."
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


def load_chapter_timestamps(timeline_path: str = TIMELINE_JSON) -> tuple[dict[int, str], int]:
  """Extracts exact MM:SS chapter timestamps per story_rank and total runtime minutes from timeline.json."""
  if not os.path.isfile(timeline_path):
    return {}, 8
  try:
    with open(timeline_path, "r", encoding="utf-8") as tf:
      tl = json.load(tf)
    rank_ts: dict[int, str] = {}
    for b in tl.get("beats", []):
      rk = int(b.get("story_rank", 0))
      if 1 <= rk <= 20 and rk not in rank_ts:
        sec = max(0, int(round(float(b.get("start_sec", 0.0)))))
        rank_ts[rk] = f"{sec // 60:02d}:{sec % 60:02d}"
    total_sec = float(tl.get("total_duration_sec", 420.0))
    total_mins = max(1, int(round(total_sec / 60.0)))
    return rank_ts, total_mins
  except Exception:
    return {}, 8


def build_bottom_hashtags(package: dict, extra_tags: List[str]) -> str:
  """Builds show-matched bottom hashtags (4 Pink clusters + universal #FacebookReels #ReelsIndia on ALL shows)."""
  slot_up = str(package.get("edition_slot", "")).upper()
  day_idx = datetime.now(IST).timetuple().tm_yday
  tags: List[str] = []

  def _push(raw_t: str):
    norm = _normalize_hashtag(raw_t)
    if norm and all(norm.lower() != existing.lower() for existing in tags):
      tags.append(norm)

  if slot_up == "PINK_BULLETIN":
    _push("#PinkBulletin")
    _push("#KolkataLifestyle")
    # Put up to 5 high-search episode entity hashtags FIRST (film/anime/achiever/fashion topic)
    entity_added = 0
    for raw in extra_tags:
      norm = _normalize_hashtag(raw)
      if norm and norm.lower() not in {"#indianews", "#worldnews", "#breakingnews", "#kolkata", "#beautytips", "#fashiontips", "#facebookreels", "#reelsindia"}:
        before = len(tags)
        _push(norm)
        if len(tags) > before:
          entity_added += 1
      if entity_added >= 5:
        break
    # Fill remaining slots with rotating picks across all 4 women's discovery clusters
    for cluster_key, pick_n in (("beauty", 2), ("fashion", 1), ("wellness", 2), ("general", 1)):
      pool = PINK_HASHTAG_CLUSTERS[cluster_key]
      start = day_idx % len(pool)
      added = 0
      for step in range(len(pool)):
        cand = pool[(start + step) % len(pool)]
        if cand.lower() in {"#beautytips", "#fashiontips"}:
          continue
        before = len(tags)
        _push(cand)
        if len(tags) > before:
          added += 1
        if added >= pick_n:
          break
    return " ".join(tags[:12])

  if slot_up == "OWLS_BOX":
    _push("#KolkataNightlife")
    _push("#LateNightAdda")
    # Put up to 5 high-search episode entity hashtags FIRST (film/anime/sport/travel place/hero)
    entity_added = 0
    for raw in extra_tags:
      norm = _normalize_hashtag(raw)
      if norm and norm.lower() not in {"#indianews", "#worldnews", "#breakingnews", "#kolkata", "#owlsbox", "#moviereviews", "#ottreviews", "#facebookreels", "#reelsindia"}:
        before = len(tags)
        _push(norm)
        if len(tags) > before:
          entity_added += 1
      if entity_added >= 5:
        break
    for cluster_key, pick_n in (("cinema_ott", 2), ("travel_sports", 2), ("night_hacks", 2), ("general", 1)):
      pool = OWLS_HASHTAG_CLUSTERS[cluster_key]
      start = day_idx % len(pool)
      added = 0
      for step in range(len(pool)):
        cand = pool[(start + step) % len(pool)]
        if cand.lower() in {"#owlsbox", "#moviereviews", "#ottreviews"}:
          continue
        before = len(tags)
        _push(cand)
        if len(tags) > before:
          added += 1
        if added >= pick_n:
          break
    return " ".join(tags[:12])

  # MORNING / EVENING Hard News: mix #FacebookReels #ReelsIndia + wide-net news tags + top entity tags at bottom
  for ut in UNIVERSAL_REELS_TAGS:
    _push(ut)
  for wt in TOP_WIDENET_TAGS:
    _push(wt)
  for raw in extra_tags:
    _push(raw)
    if len(tags) >= 12:
      break
  for st in package.get("top_stories", []):
    reg = str(st.get("region", "")).upper()
    cat = str(st.get("category", "")).upper()
    for key, sec_tags in SECTION_HASHTAG_MAP.items():
      if key in reg or key in cat:
        for t in sec_tags:
          _push(t)
          if len(tags) >= 13:
            break
  return " ".join(tags[:13])


def assemble_option2_post(payload: Option2FacebookPost, package: dict) -> str:
  now_ist = datetime.now(IST)
  date_banner = (
      package.get("edition_date_display")
      or f"{now_ist.day} {now_ist.strftime('%B %Y').upper()}"
  )
  slot_up = str(package.get("edition_slot", "")).upper()
  rank_ts, total_mins = load_chapter_timestamps()

  boom = payload.lead_boom_catchphrase.replace("**", "").strip().upper()
  teaser = payload.lead_teaser.replace("**", "").strip()
  voice_q = payload.your_voice_question.replace("**", "").strip()

  if slot_up == "PINK_BULLETIN":
    teaser = re.sub(r"\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s+morning\b", "Today's afternoon adda", teaser, flags=re.I)
    teaser = re.sub(r"\bthis\s+morning\b", "today", teaser, flags=re.I)

  chai_clean_re = re.compile(r"\b(grab\s+your\s+warm\s+cup\s+of\s+chai|warm\s+cup\s+of\s+chai|cup\s+of\s+chai|over\s+chai)\b", re.I)
  teaser = chai_clean_re.sub("settle in for the night", teaser)

  # Avoid repeating the exact same question in both lead_teaser and YOUR VOICE MATTERS
  if voice_q and voice_q.lower() in teaser.lower():
    teaser = re.sub(re.escape(voice_q), "", teaser, flags=re.I).strip()
  elif "?" in teaser:
    t_sents = re.split(r"(?<=[.!?])\s+", teaser)
    if len(t_sents) >= 2 and t_sents[-1].endswith("?"):
      q_toks = {w for w in re.findall(r"[a-z]{4,}", voice_q.lower()) if w not in STOPWORDS}
      l_toks = {w for w in re.findall(r"[a-z]{4,}", t_sents[-1].lower()) if w not in STOPWORDS}
      if q_toks and len(q_toks & l_toks) / max(1, min(len(q_toks), len(l_toks))) >= 0.5:
        teaser = " ".join(t_sents[:-1]).strip()

  # Restore high-discovery Top Hashtags on Line 1 across ALL 4 shows (proven views driver)
  if slot_up == "PINK_BULLETIN":
    top_tags_line = "#Kolkata #BeautyTips #FashionTips #FacebookReels #ReelsIndia"
    lead_block = f"{top_tags_line}\n\n{boom} — {teaser}"
  elif slot_up == "OWLS_BOX":
    top_tags_line = "#Kolkata #OwlsBox #MovieReviews #OTTReviews #FacebookReels #ReelsIndia"
    lead_block = f"{top_tags_line}\n\n{boom} — {teaser}"
  else:
    top_tags_line = "#Kolkata #WestBengal #IndiaNews #WorldNews #FacebookReels #ReelsIndia"
    lead_block = f"{top_tags_line}\n\n{boom} — {teaser}"

  def _pick_exact_emoji(slug_u: str, summ_u: str, raw_em: str, slot_code: str, seg_region: str = "") -> str:
    txt = f"{slug_u} {summ_u}"
    if seg_region == "WOMEN_WINS" or any(k in slug_u for k in ("WOMEN", "ACHIEVER", "BONUS", "KISAN", "EMPOWER")):
      return "🏆"
    if seg_region in ("OTT", "ANIME") or any(k in slug_u for k in ("OTT", "ANIME", "FILM", "MOVIE", "SERIES", "SHOW", "CINEMA")):
      return "🎬"
    if seg_region == "BEAUTY_GLOBAL" or any(k in slug_u for k in ("GLOBAL BEAUTY", "AUSTRALIAN", "KOREAN", "JAPANESE", "FRENCH", "KENYAN", "DUBLIN")):
      return "🌸"
    if seg_region == "BEAUTY_WEATHER" or any(k in slug_u for k in ("WEATHER BEAUTY", "SKINCARE", "SKIN", "GLOW", "EYELINER", "KAJAL", "HAIR", "GROOMING", "NAIL", "MEHENDI")):
      return "💄"
    if seg_region == "FASHION" or any(k in slug_u for k in ("FASHION", "SAREE", "STYLE", "DRESS", "KURTI", "BLOUSE", "DRAPE")):
      return "👗"
    if seg_region == "LADIES_GYM" or any(k in slug_u for k in ("GYM", "WORKOUT", "FITNESS", "STRENGTH", "POSTURE", "FREEHAND")):
      return "💪"
    if seg_region == "EATING_HABITS" or any(k in slug_u for k in ("EATING", "NUTRITION", "DIET", "HABIT", "PROTEIN")):
      return "🥗"
    if seg_region == "SELFIE" or "SELFIE" in slug_u or "POSE" in slug_u or "PORTRAIT" in slug_u:
      return "📸"
    if any(k in slug_u for k in ("RASHI", "ASTRO", "HOROSCOPE", "PANCHANG")):
      return "🔮"
    if any(k in slug_u for k in ("REMEDY", "REMEDIES", "WIND-DOWN", "AYURVED", "BEDTIME")):
      return "🌿"
    if "WEATHER" in slug_u or "WINTER" in slug_u or "CHILL" in slug_u or "RAIN" in slug_u or "TEMPERATURE" in txt:
      return "🌦️"
    if any(k in slug_u for k in ("TRAVEL", "ESCAPE", "SONAMARG", "DARJEELING", "DIGHA", "GETAWAY")) or re.search(r"\bHILLS?\b", slug_u):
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
    if any(k in slug_u for k in ("INDIGO", "FLIGHT", "AVIATION", "AIRLINE", "AIRPORT")):
      return "✈️"
    if any(k in slug_u for k in ("MINE", "BLAST", "QUAKE", "EARTHQUAKE", "FIRE", "RESCUE", "STRANDED", "DISASTER")):
      return "🚨"
    if any(k in slug_u for k in ("DEFENSE", "DEFENCE", "ARMY", "MISSILE", "IAF", "NAVY", "ROBOT")):
      return "🛡️"
    if any(k in slug_u for k in ("SUPREME COURT", "HIGH COURT", "CBI", "ED ", "SECURITY", "FRAUD", "ARREST", "MURDER")):
      return "🔴"
    if any(k in slug_u for k in ("SERBIA", "UKRAINE", "RUSSIA", "ISRAEL", "IRAN", "US ", "WORLD", "CANADA", "CHINA", "GANSU", "COMEY", "WASHINGTON")):
      return "🌍"
    clean_raw = raw_em.strip()
    if clean_raw and clean_raw != "🩺":
      return clean_raw
    return "✨" if slot_code in ("PINK_BULLETIN", "OWLS_BOX") else "🔴"

  top_stories_meta = package.get("top_stories") or []
  total_ranks = len(top_stories_meta)
  rank_to_region = {int(st.get("story_rank", 0)): str(st.get("region", "")).upper() for st in top_stories_meta}
  raw_items = list(payload.top_headlines)

  # Smart Story #1 duplicate removal on MORNING/EVENING so chapters never double Story #1 or shift timestamps
  if slot_up in ("MORNING", "EVENING") and len(raw_items) >= total_ranks and raw_items:
    first_it = raw_items[0]
    first_toks = {w for w in re.findall(r"[a-z]{4,}", f"{first_it.category_slug} {first_it.summary}".lower()) if w not in STOPWORDS}
    lead_toks = {w for w in re.findall(r"[a-z]{4,}", f"{boom} {teaser}".lower()) if w not in STOPWORDS}
    if first_it.story_rank == 1 or (first_toks and lead_toks and len(first_toks & lead_toks) >= 2):
      raw_items = raw_items[1:]

  rank_offset = 1 if slot_up in ("PINK_BULLETIN", "OWLS_BOX") else 2
  headline_lines = []
  used_ranks: set[int] = set()
  for idx, item in enumerate(raw_items):
    cand_rank = int(getattr(item, "story_rank", 0) or 0)
    if 1 <= cand_rank <= total_ranks and cand_rank not in used_ranks and not (slot_up in ("MORNING", "EVENING") and cand_rank == 1):
      mapped_rank = cand_rank
    else:
      mapped_rank = idx + rank_offset
    used_ranks.add(mapped_rank)

    slug = item.category_slug.replace("**", "").strip().upper().rstrip(":")
    slug = re.sub(r"\b(\w+)\s+\1\b", r"\1", slug)
    summ = chai_clean_re.sub("a cozy evening", item.summary.replace("**", "").strip())
    em = _pick_exact_emoji(slug, summ.upper(), item.emoji, slot_up, seg_region=rank_to_region.get(mapped_rank, ""))
    if slug == "BEAUTY" and em == "💄":
      slug = "BEAUTY & GROOMING"
    ts_str = rank_ts.get(mapped_rank, "")
    ts_prefix = f"{ts_str} " if ts_str else ""
    headline_lines.append(f"{ts_prefix}{em} {slug}: {summ}")

  if slot_up in ("MORNING", "EVENING"):
    res_list = [r.replace("**", "").strip() for r in (payload.helpful_resources or []) if r and r.strip()][:3]
    if not res_list:
      res_list = ["Cyber Fraud: 1930 (cybercrime.gov.in)", "Kolkata Police: 100", "IMD: mausam.imd.gov.in"]
    resources_block = "HELPLINES: " + " • ".join(res_list)
  else:
    resources_block = ""

  cta_block = f"YOUR VOICE MATTERS: {voice_q} Share your view below."
  if slot_up == "PINK_BULLETIN":
    follow_line = f"✨ Follow The AI Newsroom ({date_banner}): Pink Bulletin (2 PM) | Evening Bites (7 PM) | Owl's Box (Nightly) | Morning Riser (8 AM)."
  elif slot_up == "OWLS_BOX":
    follow_line = f"✨ Follow The AI Newsroom ({date_banner}): Owl's Box (Nightly) | Morning Riser (8 AM) | Pink Bulletin (2 PM) | Evening Bites (7 PM)."
  else:
    follow_line = f"Follow The AI Newsroom ({date_banner}): Morning Riser (8 AM) | Pink Bulletin (2 PM) | Evening Bites (7 PM) | Owl's Box (Nightly)."

  merged_entity_tags = list(payload.fb_high_search_hashtags or []) + list(payload.bottom_entity_hashtags or [])
  bottom_tags_line = build_bottom_hashtags(package, merged_entity_tags)
  # Remove tags already placed on Line 1 so bottom block carries fresh high-search entity & topic tags
  top_set = {t.lower() for t in top_tags_line.split()}
  dedup_bottom = [t for t in bottom_tags_line.split() if t.lower() not in top_set]
  bottom_tags_line = " ".join(dedup_bottom[:10]) if dedup_bottom else bottom_tags_line

  sec_title = (
      "⏱️ JUMP TO ANY CHAPTER:" if slot_up in ("PINK_BULLETIN", "OWLS_BOX")
      else "⏱️ TODAY'S CHAPTERS & HEADLINES:"
  )

  def _compose(h_lines: List[str], res_blk: str = resources_block, b_tags: str = bottom_tags_line) -> str:
    headlines_section = f"{sec_title}\n\n" + "\n\n".join(h_lines)
    parts = [lead_block, headlines_section]
    if res_blk:
      parts.append(res_blk)
    parts.extend([cta_block, follow_line])
    if b_tags:
      parts.append(b_tags)
    return "\n\n".join(parts).strip()

  full_text = _compose(headline_lines)
  if len(full_text) <= MAX_FB_CHARS:
    return full_text

  # Safe trimmer: ONLY drop extra sentences at true sentence endings (NEVER split on decimals like 14.5 or commas like 25,921!)
  trimmed = list(headline_lines)
  sent_end_re = re.compile(r"(?<!\d)[.!?](?=\s|$)")
  while len(_compose(trimmed)) > MAX_FB_CHARS:
    multi_sent = [i for i, ln in enumerate(trimmed) if len(sent_end_re.findall(ln)) >= 2 and len(ln) > 95]
    if not multi_sent:
      break
    longest_idx = max(multi_sent, key=lambda i: len(trimmed[i]))
    sents = [s.strip() for s in re.split(r"(?<=[.!?])(?<!\d\.)\s+", trimmed[longest_idx].strip()) if s.strip()]
    if len(sents) >= 2:
      trimmed[longest_idx] = " ".join(sents[:-1]).strip()
    else:
      break

  # If still slightly over cap after dropping 2nd sentences, trim trailing bottom tags cleanly instead of chopping words/numbers!
  cur_tags = bottom_tags_line.split()
  while len(_compose(trimmed, resources_block, " ".join(cur_tags))) > MAX_FB_CHARS and len(cur_tags) > 4:
    cur_tags.pop()

  return _compose(trimmed, resources_block, " ".join(cur_tags))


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
      "10–14 words (STRICTLY 1 complete punchy sentence with exact numbers — NEVER 2 sentences!)"
      if slot_code in ("MORNING", "PINK_BULLETIN")
      else "13–18 words (STRICTLY 1 complete punchy sentence with exact numbers)"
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
   - On `MORNING`/`EVENING` News, write **2 tight factual sentences (under 36 words)** on Story #1; on `PINK_BULLETIN` and `OWLS_BOX`, write **2 tight factual sentences (under 36 words)** summarizing the overall episode adda across multiple segments (derived strictly from `stories[].narration`, never inventing details). Do NOT put a question in `lead_teaser`!
   - Populate `story_rank` on EVERY item in `top_headlines` matching the exact `rank` from `stories[]`! On `MORNING`/`EVENING` News, start `top_headlines` strictly at `story_rank: 2` through the final utility segment (NEVER repeat `story_rank: 1` inside `top_headlines`!); on `PINK_BULLETIN` and `OWLS_BOX`, you **MUST include ALL 8 / 6 segments starting with `story_rank: 1`** so Chapter 1 (`00:13`) is never missing!
3. **`top_headlines` (Definite Categories — Python auto-prepends exact MM:SS timestamps, so DO NOT write timestamps yourself; keep STRICTLY {per_item_words} per item so ALL bullets fit under 2,190 chars cleanly!):**
   - Write **sharp, informative plain everyday Indian English** (keep Bengali terms paired cleanly with English meaning, e.g. *narkel tael (coconut oil)*, *chhena (cottage cheese)*). NEVER repeat words in `category_slug` and NEVER say `"Monday morning"` on `PINK_BULLETIN` (it is a 2 PM afternoon / anytime show!).
   - For `MORNING`/`EVENING`, cover **{news_range_txt}** + Markets & Gold (pre-9:15 AM or weekend clearly labeled!) + Weather (cite exact NIGHT MIN chill, NEVER afternoon max as night chill!) + Evening 20-Min Dinner & Tomorrow's 3-Point Watchlist (or Morning 12-Rashi).
   - For `PINK_BULLETIN`, emit **8 ordered items** matching the EXACT video order (`💄 BEAUTY & GROOMING` -> `👗 INDIAN FASHION` -> `🌸 GLOBAL BEAUTY` -> `💪 LADIES GYM` -> `🥗 EATING HABITS` -> `📸 SELFIE PORTRAITS` -> `🎬 CINEMA, OTT & ANIME` -> `🏆 BONUS ACHIEVER`). Base `lead_teaser` strictly on the actual spoken segment narration (never say "saree" if Segment #2 is a kurta!). On item #7 (`🎬`), ALWAYS name ALL THREE titles — the theatrical film (`/10`), the OTT show + platform, AND the anime title + platform — and on item #3 (`🌸`) name the global guest/city alongside the Kolkata swap. Leave `helpful_resources` as `[]`.
   - For `OWLS_BOX` (100% gender-neutral late-night show for ALL viewers—NEVER use `"chai"`!), emit **6 ordered items** matching the EXACT video order and ALWAYS include the ongoing theatrical film review (`/10` + theatre-vs-OTT verdict) alongside the anime & OTT picks (`🎬`), sports (`🏏`), Indian travel commute from Kolkata (`🏔️`), weather + tonight's Midnight Wildcard hack (`🌦️`), comeback hero (`🔥`), AND bedtime home remedy + 12-Rashi Sneak Peek (`🌿`). Leave `helpful_resources` as `[]`.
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
          ranks_present = {int(getattr(it, "story_rank", 0) or 0) for it in payload_obj.top_headlines}
          expected_show_cnt = len(package.get("top_stories") or [])
          has_all_show_chapters = (
              slot_code not in ("PINK_BULLETIN", "OWLS_BOX")
              or (1 in ranks_present and len(payload_obj.top_headlines) >= expected_show_cnt)
          )
          cand_txt = assemble_option2_post(payload_obj, package)
          if len(cand_txt) >= 1100 and has_all_show_chapters:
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