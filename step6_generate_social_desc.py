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
CAPTION_SHORT_TXT = os.path.join(BASE_DIR, "caption_short.txt")
FIRST_COMMENT_TXT = os.path.join(BASE_DIR, "first_comment.txt")

IST = timezone(timedelta(hours=5, minutes=30))
MAX_FB_CHARS = 2190
DESC_STRICT_400_ONLY = False  # Set True if you want desc.txt itself to contain ONLY the <=400-char block

CORE_BENGALI_PREFIX_TAGS = ["#kolkata", "#bengali", "#WestBengal", "#indian", "#bongculture"]
TOP_WIDENET_TAGS = ["#Kolkata", "#WestBengal", "#IndiaNews", "#WorldNews"]
UNIVERSAL_REELS_TAGS = ["#FacebookReels", "#ReelsIndia"]

# High-Volume Wide-Net Facebook Fallback Pools (authentic Facebook autocomplete casing)
# News: 25+ men & women (skewing male — politics, economy, markets, gold, weather, world, sports)
NEWS_ALL_ROTATING_POOL = [
    "#BreakingNews", "#IndiaNews", "#kolkatanews", "#sharemarket",
    "#goldrate", "#nifty50prediction", "#kolkataweatherupdate", "#WestBengalNews",
    "#indianeconomy", "#worldnews", "#bengalpolitics", "#cricket",
    "#kolkatadiaries", "#stockmarketindia", "#currentaffairs", "#bengalnews",
]

# Pink Bulletin: Women of ALL ages across Bengal & India (beauty, fashion, saree, health, lifestyle)
PINK_GIRLS_ROTATING_POOL = [
    "#IndianWomen", "#beautytips", "#skincare", "#saree",
    "#indianfashion", "#womenshealth", "#bengaliwomen", "#kolkatafashion",
    "#selfcare", "#makeup", "#fitness", "#healthyeating",
    "#kolkatadiaries", "#womenempowerment", "#lifestyle", "#sareelove",
]

# Owl's Box: 15–50 men & women who love OTTs, movies, web series, anime & late-night bingeing
OWLS_AWAKE_ROTATING_POOL = [
    "#NetflixIndia", "#webseries", "#ott", "#moviereview",
    "#BengaliCinema", "#bollywood", "#anime", "#PrimeVideo",
    "#hoichoi", "#cinema", "#cricket", "#kolkatafoodie",
    "#whattowatch", "#bingewatch", "#foodie", "#kolkatadiaries",
]

PINK_HASHTAG_CLUSTERS = {
    "general": ["#WomenTips", "#GirlsHacks", "#DailyTipsForWomen", "#LifeHacksForGirls", "#WomenLifestyle"],
    "beauty": ["#BeautyTips", "#SkincareTips", "#MakeupHacks", "#NaturalBeauty", "#GlowingSkinTips", "#WomenBeauty"],
    "fashion": ["#FashionTips", "#StylingHacks", "#WomenFashion", "#OutfitIdeas", "#StyleTipsForWomen", "#DesiFashion"],
    "wellness": ["#WomensHealth", "#SelfCareTips", "#WellnessForWomen", "#HealthyHabits", "#FitnessTipsForWomen", "#WomenEmpowerment"],
}

OWLS_HASHTAG_CLUSTERS = {
    "general": ["#OwlsBox", "#LateNightAdda", "#NightOwlsIndia", "#StillAwake"],
    "cinema_ott": ["#MovieReviews", "#OTTReviews", "#WebSeriesIndia", "#AnimeIndia", "#LitRPG", "#NetflixIndia", "#Hoichoi", "#MustWatch"],
    "travel_sports": ["#IndianSports", "#CricketIndia", "#KolkataNights", "#WeekendGetawayKolkata", "#AfterWorkUnwind"],
    "night_hacks": ["#HomeRemedies", "#SleepTips", "#MidnightSnacks", "#LifeHacksIndia", "#TechTipsIndia", "#DailyRashifal"],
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
    "BULLION": ["#GoldRate", "#KolkataGold", "#SilverRate", "#PlatinumRate", "#DiamondPrice"],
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
      description="Exact numeric rank (1..10) from the input stories[] list in broadcast order."
  )
  category_slug: str = Field(
      default="",
      description="Short internal topic label (not printed as an ALL-CAPS prefix)."
  )
  summary: str = Field(
      description=(
          "1-2 natural, editorial, keyword-dense sentences (22-32 words, ZERO emojis, ZERO hashtags, ZERO timestamps, "
          "NO ALL-CAPS label prefix) starting directly with the action, hack, person, place, or verdict, preserving exact "
          "spoken ingredients, measurements, color pairings, ratings, OTT platforms, prices, temperatures, or legal caveats."
      )
  )


class Option2FacebookPost(BaseModel):
  fb_high_search_keywords: List[str] = Field(
      description=(
          "STEP 1A (COMPLETE FIRST): 10 to 15 highest-searched natural-language terms Kolkata, West Bengal & Indian "
          "users actively type into Facebook Search today for these exact segments (real names, cities, stock/gold terms, "
          "exact movie/OTT/anime titles, fashion/skincare/diet queries). Strictly grounded in today's spoken video."
      )
  )
  fb_high_search_hashtags: List[str] = Field(
      description=(
          "STEP 1B (COMPLETE FIRST): 6 to 7 MOST POPULAR, REAL, WIDE-NET applicable Facebook hashtags starting with '#' "
          "using natural Facebook dominant upper/lower casing (e.g. #BreakingNews, #IndiaNews, #kolkatanews, #sharemarket, "
          "#goldrate, #nifty50prediction, #kolkataweatherupdate, #IndianWomen, #beautytips, #skincare, #saree, #NetflixIndia, "
          "#webseries, #ott, #moviereview, #BengaliCinema, #anime, #hoichoi). NEVER use spam tags (#Viral, #Trending, #FYP), "
          "and EXCLUDE #kolkata #bengali #WestBengal #indian #bongculture #india #bong."
      )
  )
  short_all_keywords_line: str = Field(
      description=(
          "PRIMARY DELIVERABLE — STRICTLY 155 to 185 characters total (ZERO emojis, ZERO hashtags, crisp digits like "
          "13.9°C, 25,728, ₹1.27L, 8.8/10): Ultra-compressed, keyword-dense Facebook SEO line packing EVERY segment's "
          "core searchable name, place, number, OTT/film title, or fix with zero filler words so Line 1 (15-16 hashtags) "
          "+ Line 2 fit strictly inside 400 characters."
      )
  )
  top_headlines: List[HeadlineItem] = Field(
      description=(
          "Ordered list covering ALL segments starting at story_rank 1 through the final segment on ALL 4 shows "
          "(MORNING: Stories #1-#8 + 2 utilities; EVENING: Stories #1-#5 + 2 utilities; PINK_BULLETIN: 1-8; OWLS_BOX: 1-6)."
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
          "4 to 5 high-search, story-specific person, landmark, town, or title hashtags from today's ACTUAL segments "
          "using natural Facebook casing (e.g. #soniagandhinews, #SaltLakeStadium, #diljitdosanjh, #Chinakuri for News; "
          "exact saree/ritual/film/anime/achiever names for Pink & Owl's Box). NEVER invent generic bureaucratic phrases."
      )
  )


_HASHTAG_TYPO_FIXES: dict[str, str] = {}
_rules_p = os.path.join(BASE_DIR, "assets", "chief_editor", "copy_desk_rules.json")
if os.path.isfile(_rules_p):
  try:
    with open(_rules_p, "r", encoding="utf-8") as _rf:
      _rm = (json.load(_rf) or {}).get("hashtag_typo_fixes") or {}
      _HASHTAG_TYPO_FIXES = {str(k).lower(): str(v) for k, v in _rm.items() if k and v}
  except Exception:
    _HASHTAG_TYPO_FIXES = {}


def _normalize_hashtag(raw: str) -> str:
  import unicodedata
  nfkc = unicodedata.normalize("NFKC", str(raw or ""))
  cleaned = re.sub(r"[^A-Za-z0-9]", "", nfkc.lstrip("#")).strip()
  if len(cleaned) < 3 or len(cleaned) > 24 or not cleaned[0].isalpha():
    return ""
  tag = f"#{cleaned}"
  return _HASHTAG_TYPO_FIXES.get(tag.lower(), tag)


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


def _strip_emoticons(text: str) -> str:
  cleaned = re.sub(r"[^\x20-\x7E₹°%–—’‘“”|]+", "", str(text or ""))
  return re.sub(r" {2,}", " ", cleaned).strip()


def _strip_prose_artifacts(text: str, strip_slug_prefix: bool = True) -> str:
  s = _strip_emoticons(str(text or "").replace("**", ""))
  # Strip any stray timestamps ('00:13 -', '[01:36]') or inline #hashtags past Line 1
  s = re.sub(r"^\s*\[?\d{1,2}:\d{2}\]?\s*[-–—:]?\s*", "", s)
  s = re.sub(r"#([A-Za-z0-9_]+)", r"\1", s)
  s = re.sub(r"\b(\d+(?:\.\d+)?)\s*degrees?\s+Celsius\b", r"\1°C", s, flags=re.I)
  s = re.sub(r"\b(\d+(?:\.\d+)?)\s*out\s+of\s+10\b", r"\1/10", s, flags=re.I)
  s = re.sub(r"\b(\d+)\s*-?\s*degrees?\b", r"\1°", s, flags=re.I)
  s = re.sub(r"((?:₹|Rs\.?)\s*\d[\d,]*)\.0\b", r"\1", s)
  s = re.sub(r"\bBefore\s+we\s+go[,:\s\-–—]+", "", s, flags=re.I)
  for z_pat, z_rep in ((r"\balipore\b", "Alipore"), (r"\bbehala\b", "Behala"), (r"\bdum\s+dum\b", "Dum Dum"), (r"\bsalt\s+lake\b", "Salt Lake")):
    s = re.sub(z_pat, z_rep, s, flags=re.I)
  if strip_slug_prefix:
    # Strip robotic ALL-CAPS prefix slugs if Gemini emits one (e.g. 'SHAKHA POLA FUSION: ...')
    s = re.sub(r"^[A-Z0-9&/\-\s]{4,42}:\s+", "", s)
  return re.sub(r" {2,}", " ", s).strip()


def assemble_option2_post(payload: Option2FacebookPost, package: dict) -> str:
  now_ist = datetime.now(IST)
  date_banner = (
      package.get("edition_date_display")
      or f"{now_ist.day} {now_ist.strftime('%B %Y').upper()}"
  )
  slot_up = str(package.get("edition_slot", "")).upper()

  chai_clean_re = re.compile(
      r"\b(grab\s+your\s+warm\s+cup\s+of\s+chai|warm\s+cup\s+of\s+chai|cup\s+of\s+chai|over\s+chai)\b",
      re.I,
  )

  short_all = _strip_prose_artifacts(chai_clean_re.sub("settle in for the night", getattr(payload, "short_all_keywords_line", "") or ""))
  voice_q = _strip_prose_artifacts(payload.your_voice_question)

  if slot_up == "PINK_BULLETIN":
    short_all = re.sub(r"\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s+morning\b", "today's afternoon", short_all, flags=re.I)
    short_all = re.sub(r"\bthis\s+morning\b", "today", short_all, flags=re.I)

  # Line 2: Ultra-keyword-dense SEO summary (target 155-185 chars, hard cap 190) leaving ~209+ chars for 14-16 Line 1 hashtags inside 400 chars
  line2 = short_all
  if len(line2) > 190:
    cut = line2[:190]
    last_end = max(cut.rfind("! "), cut.rfind("? "), cut.rfind(". "), cut.rfind("; "), cut.rfind(" — "), cut.rfind(", "))
    if last_end >= 130:
      line2 = cut[: last_end + 1].rstrip(",; —")
      if line2 and line2[-1] not in ".!?":
        line2 += "."
    else:
      sp = cut.rfind(" ")
      line2 = (cut[:sp].rstrip(",; —") + ".") if sp >= 125 else cut

  # Line 1: 5 Core Bengali/Kolkata/India Tags -> Up to 7 Wide-Net Popular FB Tags -> Up to 4 Story-Specific Entity/Place Tags
  from evergreen_rotation import get_recent_hashtags
  recent_tags = get_recent_hashtags(slot_up, last_n_runs=3)
  day_idx = now_ist.timetuple().tm_yday

  def _pick_rotating(pool: List[str], count: int) -> List[str]:
    shifted = [pool[(day_idx + i) % len(pool)] for i in range(len(pool))]
    fresh = [t for t in shifted if t.lower() not in recent_tags]
    ordered = fresh + [t for t in shifted if t not in fresh]
    return ordered[:count]

  if slot_up == "PINK_BULLETIN":
    fallback_pool = _pick_rotating(PINK_GIRLS_ROTATING_POOL, 8)
  elif slot_up == "OWLS_BOX":
    fallback_pool = _pick_rotating(OWLS_AWAKE_ROTATING_POOL, 8)
  else:
    fallback_pool = _pick_rotating(NEWS_ALL_ROTATING_POOL, 8)

  filler_tags = {
      "#viralreels", "#trendingreels", "#explorepage", "#fbreels", "#trending", "#viral",
      "#fyp", "#foryou", "#foryoupage", "#instagood", "#likeforlikes", "#followforfollowback",
      "#india", "#bong",  # Already covered by #indian & #bongculture in CORE_BENGALI_PREFIX_TAGS
  }
  max_line1_chars = max(185, 400 - len(line2) - 1)
  chosen_tags: List[str] = list(CORE_BENGALI_PREFIX_TAGS)
  seen_low: set[str] = {t.lower() for t in chosen_tags}
  cur_len = len(" ".join(chosen_tags))

  def _append_bucket(candidates: List[str], max_add: int, max_total: int = 16):
    nonlocal cur_len
    added = 0
    for raw_t in candidates:
      if added >= max_add or len(chosen_tags) >= max_total:
        break
      norm = _normalize_hashtag(raw_t)
      if not norm:
        continue
      low = norm.lower()
      if low in seen_low or low in filler_tags:
        continue
      if slot_up == "OWLS_BOX" and low in {
          "#indianews", "#worldnews", "#breakingnews", "#politics", "#sharemarket", "#nifty50", "#stockmarketindia",
          "#skincare", "#beautytips", "#makeup", "#saree", "#sareelove", "#indianwomen",
          "#indianfashion", "#kolkatafashion", "#bengaliwomen", "#womenshealth", "#womenempowerment", "#pinkbulletin",
      }:
        continue
      if slot_up == "PINK_BULLETIN" and low in {
          "#indianews", "#worldnews", "#breakingnews", "#politics", "#sharemarket", "#nifty50", "#stockmarketindia",
          "#cricket", "#ipl", "#anime", "#litrpg", "#owlsbox", "#moviereview", "#moviereviews",
          "#bingewatch", "#goldrate", "#kolkataweatherupdate",
      }:
        continue
      add_len = len(norm) + 1
      if cur_len + add_len > max_line1_chars:
        continue
      chosen_tags.append(norm)
      seen_low.add(low)
      cur_len += add_len
      added += 1

  # Tier 2: Up to 7 Wide-Net Popular FB tags (Gemini's episode-matched wide tags first, topped up from demographic pool)
  _append_bucket(list(payload.fb_high_search_hashtags or []) + fallback_pool, max_add=7, max_total=12)
  # Tier 3: Up to 4 Story-Specific Entity/Place/Person tags — strictly verified against today's actual script!
  script_blob_low = " ".join(
      f"{st.get('category_slug', '')} "
      + " ".join(f"{b.get('screen_headline', '')} {b.get('narration', '')}" for b in (st.get("beats") or []))
      for st in (package.get("top_stories") or [])
  ).lower()
  script_compact = re.sub(r"[^a-z0-9]", "", script_blob_low)
  verified_entity_tags = []
  for raw_et in (payload.bottom_entity_hashtags or []):
    norm_et = _normalize_hashtag(raw_et)
    core_et = norm_et.lstrip("#").lower()
    if norm_et and (core_et in script_compact or any(p in script_blob_low for p in re.findall(r"[a-z]{4,}", core_et))):
      verified_entity_tags.append(norm_et)
  _append_bucket(verified_entity_tags, max_add=4, max_total=16)
  # Top-up any spare room under 400 chars with remaining wide-net tags
  _append_bucket(fallback_pool, max_add=2, max_total=16)
  line1_tags = " ".join(chosen_tags)

  # Natural single-line editorial prose paragraphs (ZERO timestamps, ZERO emojis, ZERO ALL-CAPS slugs, ZERO body hashtags)
  ordered_items = sorted(
      enumerate(payload.top_headlines),
      key=lambda pair: (
          int(getattr(pair[1], "story_rank", 0) or (pair[0] + 1)),
          pair[0],
      ),
  )
  body_lines: List[str] = []
  for _, item in ordered_items:
    summ = _strip_prose_artifacts(chai_clean_re.sub("a cozy evening", item.summary))
    if summ:
      body_lines.append(summ)

  if slot_up in ("MORNING", "EVENING"):
    res_list = [_strip_prose_artifacts(r, strip_slug_prefix=False) for r in (payload.helpful_resources or []) if r and r.strip()][:3]
    if not res_list:
      res_list = ["Cyber Fraud 1930 (cybercrime.gov.in)", "Kolkata Police 100", "IMD mausam.imd.gov.in"]
    resources_line = "Helplines: " + " | ".join(res_list)
  else:
    resources_line = ""

  if slot_up == "PINK_BULLETIN":
    follow_text = f"Follow Pink Bulletin on The AI Newsroom ({date_banner}) for Kolkata beauty, fashion and lifestyle updates."
  elif slot_up == "OWLS_BOX":
    follow_text = f"Follow Owl's Box on The AI Newsroom ({date_banner}) for nightly cinema, OTT, anime, sports and midnight adda."
  elif slot_up == "EVENING":
    follow_text = f"Follow Quick Evening Bites on The AI Newsroom ({date_banner}) for Kolkata, India, world and market updates."
  else:
    follow_text = f"Follow Morning Riser on The AI Newsroom ({date_banner}) for daily Kolkata, Bengal, India and world briefings."

  closing_line = f"{voice_q} {follow_text}".strip() if voice_q else follow_text

  if DESC_STRICT_400_ONLY:
    return f"{line1_tags}\n{line2}".strip()

  def _compose(b_lines: List[str]) -> str:
    # Single line breaks ONLY (zero blank-line separate paragraphs, zero bottom hashtag dump)
    lines = [line1_tags, line2] + b_lines
    if resources_line:
      lines.append(resources_line)
    lines.append(closing_line)
    return "\n".join(ln for ln in lines if ln).strip()

  full_text = _compose(body_lines)
  if len(full_text) <= MAX_FB_CHARS:
    return full_text

  # Safe sentence-boundary trimming ONLY (never splits decimals like 14.9 or commas like 25,921)
  trimmed = list(body_lines)
  sent_end_re = re.compile(r"(?<!\d)[.!?](?=\s|$)")
  while len(_compose(trimmed)) > MAX_FB_CHARS:
    multi_sent = [i for i, ln in enumerate(trimmed) if len(sent_end_re.findall(ln)) >= 2 and len(ln) > 105]
    if not multi_sent:
      break
    longest_idx = max(multi_sent, key=lambda i: len(trimmed[i]))
    sents = [s.strip() for s in re.split(r"(?<=[.!?])(?<!\d\.)\s+", trimmed[longest_idx].strip()) if s.strip()]
    if len(sents) >= 2:
      trimmed[longest_idx] = " ".join(sents[:-1]).strip()
    else:
      break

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

  chief_pr_directives: dict = {}
  handoff_json = os.path.join(BASE_DIR, "build", "production_handoff_plan.json")
  if os.path.isfile(handoff_json):
    try:
      with open(handoff_json, "r", encoding="utf-8") as hf:
        chief_pr_directives = (json.load(hf) or {}).get("step6_social_pr_directives") or {}
    except Exception:
      chief_pr_directives = {}

  from google import genai
  from google.genai import types
  from prompt_examples_loader import format_section_examples
  from step2_gemini_editor import MODEL_CANDIDATES, SAFETY_SETTINGS, clean_and_parse_json, load_gemini_keys

  keys = load_gemini_keys()
  slot_code = str(package.get("edition_slot", "DAILY")).upper()
  desc_key = "DESC_PINK" if slot_code == "PINK_BULLETIN" else ("DESC_OWLS" if slot_code == "OWLS_BOX" else "DESC_NEWS")
  desc_excl: tuple[str, ...] = ()
  if slot_code == "PINK_BULLETIN":
    s1_beats = ((package.get("top_stories") or [{}])[0]).get("beats") or []
    s1_txt = " ".join(f"{b.get('screen_headline', '')} {b.get('narration', '')}" for b in s1_beats).lower()
    if not re.search(r"\b(intimate|period|menstrual|vaginal|gynecolog|gynaecolog|innerwear|breast|nipple|burning|urinary|cramp)\b", s1_txt):
      desc_excl = ("INTIMATE_HYGIENE",)
  desc_examples = format_section_examples(
      "step6_social_desc",
      desc_key,
      seed=f"{package.get('edition_id', slot_code)}:desc",
      exclude_subtopics=desc_excl,
      header_label=f"TOP-400-CHAR CAPTION EXAMPLES ({desc_key} — 2 RANDOMIZED, FRAMING ONLY)",
  )
  is_morning_8 = slot_code == "MORNING"
  per_item_words = (
      "20–28 words (1–2 crisp, natural editorial sentences with exact spoken recipes, numbers, ratings, colors, or legal caveats — ZERO emojis, ZERO timestamps, ZERO hashtags, NO ALL-CAPS prefix!)"
      if slot_code in ("MORNING", "PINK_BULLETIN")
      else "22–30 words (1–2 crisp, natural editorial sentences with exact spoken facts, numbers, ratings, or routes — ZERO emojis, ZERO timestamps, ZERO hashtags, NO ALL-CAPS prefix!)"
  )
  news_range_txt = "ALL Stories #1–#8" if is_morning_8 else "ALL Stories #1–#5"
  if slot_code == "OWLS_BOX":
    show_seo_block = """- **ACTIVE SHOW — OWL'S BOX (WIDE-NET KEYWORDS):** Target **15–50 men & women who love OTTs, movies, web series, anime & late-night adda** across Kolkata, Bengal & India — pack broad, high-volume search phrases (exact movie/OTT/anime titles + platforms like `Netflix`, `Prime Video`, `Hoichoi`, `JioHotstar`, `SonyLIV`, `Crunchyroll`, sports, winter food, night remedies, 12-Rashi).
- **ALLOWED WIDE-NET HASHTAGS:** `#NetflixIndia`, `#webseries`, `#ott`, `#moviereview`, `#BengaliCinema`, `#bollywood`, `#anime`, `#PrimeVideo`, `#hoichoi`, `#cricket`, `#kolkatafoodie`, `#bingewatch`.
- **BLOCKED FOR OWL'S BOX:** `#skincare`, `#beautytips`, `#makeup`, `#saree`, `#sareelove`, `#indianwomen`, `#indianfashion`, `#kolkatafashion`, `#bengaliwomen`, `#womenshealth`, `#womenempowerment`, `#pinkbulletin`, `#BreakingNews`, `#IndiaNews`, `#sharemarket`."""
  elif slot_code == "PINK_BULLETIN":
    show_seo_block = """- **ACTIVE SHOW — PINK BULLETIN (WIDE-NET KEYWORDS):** Target **Bengali & Indian women of ALL ages** across Kolkata, Bengal & India — pack broad, high-volume search phrases (skincare, home remedies, saree drapes, blouses, haircare, fitness, smart eating, portraits, women's wins).
- **ALLOWED WIDE-NET HASHTAGS:** `#IndianWomen`, `#beautytips`, `#skincare`, `#saree`, `#indianfashion`, `#womenshealth`, `#bengaliwomen`, `#kolkatafashion`, `#selfcare`, `#makeup`, `#fitness`, `#healthyeating`.
- **BLOCKED FOR PINK BULLETIN:** `#cricket`, `#anime`, `#litrpg`, `#owlsbox`, `#moviereview`, `#bingewatch`, `#BreakingNews`, `#IndiaNews`, `#sharemarket`."""
  else:
    show_seo_block = """- **MORNING / EVENING NEWS:** Target **25+ working men & women (skewing male)** across Kolkata, West Bengal & India — emphasize searchable terms around politics, geopolitics, stock market/Nifty, gold rates, civic safety, courts, and sports.
- **ALLOWED WIDE-NET HASHTAGS:** `#BreakingNews`, `#IndiaNews`, `#kolkatanews`, `#sharemarket`, `#goldrate`, `#nifty50prediction`, `#kolkataweatherupdate`, `#WestBengalNews`, `#indianeconomy`, `#worldnews`, `#cricket`, `#bengalpolitics`."""

  prompt = f"""
You are the Senior Social Media Editor & Facebook Search SEO Specialist for a high-trust Indian digital news desk (Kolkata, West Bengal, India & World).
Execute this strictly in **TWO SEQUENTIAL PHASES** inside the JSON output (targeting **1,750 to 2,060 total characters** in the final Option 2 description; hard cap 2,190 chars):

### TARGET AUDIENCE & TRAFFIC PROFILE (CALIBRATE KEYWORDS & HASHTAGS TO THIS EXACT CROWD):
- **Core Base (ALL Editions):** Bengali, Kolkata, West Bengal & pan-India viewers (`#kolkata #bengali #WestBengal #indian #bongculture` are auto-placed first on Line 1 — DO NOT repeat them or `#india`/`#bong` in `fb_high_search_hashtags`).
{show_seo_block}

### PHASE 1 — EXTRACT HIGHEST-SEARCHED FACEBOOK KEYWORDS & WIDE-NET POPULAR HASHTAGS FIRST:
- **`fb_high_search_keywords` (10–15 phrases):** Broad, high-volume terms this edition's crowd actually types into Facebook Search today.
- **`fb_high_search_hashtags` (6–7 MOST POPULAR WIDE-NET APPLICABLE FACEBOOK HASHTAGS — MATCH AUTHENTIC FB CASING!):**
  - Pick **REAL, HIGH-VOLUME, WIDE-NET Facebook hashtags** (max 22 chars) using authentic Facebook upper/lower casing from the allowed list above.
  - **STRICTLY BANNED:** NEVER use spam tags (`#Viral`, `#Trending`, `#FYP`, `#ExplorePage`), NEVER invent bureaucratic tags, and NEVER repeat `#kolkata`, `#bengali`, `#WestBengal`, `#indian`, `#bongculture`, `#india`, `#bong`.
- **`bottom_entity_hashtags` (4–5 STORY-SPECIFIC HIGH-SEARCH ENTITY/PLACE TAGS — GUARANTEED ON LINE 1!):**
  - Put today's biggest searchable real **names, stadiums/places, towns, movies, OTT/anime titles, or fabrics** using natural Facebook casing (e.g. `#soniagandhinews`, `#SaltLakeStadium`, `#diljitdosanjh`, `#Chinakuri` — NEVER repeat wide-net tags already in `fb_high_search_hashtags`!).

### PHASE 2 — PACK MAXIMUM SEARCHABLE KEYWORDS INTO THE 400-CHAR TOP BLOCK & SUPPORTING DETAILS:
1. **STRICT VIDEO-TO-DESCRIPTION TRUTH LOCK (ZERO MISMATCHES ALLOWED!):**
   - Treat `stories[].narration`, `headline`, `bullets`, and `visual_stats` (what viewers actually hear and see in the final video) as the **STRICT SINGLE SOURCE OF TRUTH**.
   - Use `deep_research_brief` ONLY to confirm exact spellings of names/towns and official legal caveats—**NEVER introduce any country, trade partner, leader, or number in `desc.txt` that differs from or contradicts the spoken video narration!**
2. **THE 400-CHAR KEYWORD POWERHOUSE (`short_all_keywords_line` — HIGHEST PRIORITY!):**
   - Write `short_all_keywords_line` strictly between **155 and 185 characters** (ZERO emojis, ZERO hashtags, crisp digits `13.9°C`, `25,728`, `₹1.27L`, `8.8/10` — NEVER spell out `"degree Celsius"` or `"out of 10"`).
   - Pack **EVERY SINGLE segment's wide-net Facebook search keywords** from `fb_high_search_keywords` into clean, **naturally spaced** English terms separated by commas or `|` (e.g. `Anatomy of a Fall 9.2/10, Frieren, Severance S2, India vs SA, Sarson Ka Saag, Alipore 16.9°C, Harry Potter HBO` — **NEVER smash words into CamelCase like `AnatomyofAFall`, `IndiavsSA`, or `SarsonKaSaag`**) so **Line 1 + Line 2 lands cleanly at 360–400 characters!**
   - Populate `story_rank` on EVERY item in `top_headlines` matching the exact `rank` from `stories[]`, starting strictly at **`story_rank: 1`** through the final segment on **ALL 4 shows** (`MORNING`, `EVENING`, `PINK_BULLETIN`, `OWLS_BOX`). Write each `summary` as clean natural editorial prose (ZERO emojis, ZERO timestamps, ZERO `ALL-CAPS SLUG:` prefixes, ZERO `#` hashtags, crisp digits).
3. **`top_headlines` (Mattress-Rule Human-Impact Prose + Crisp Digits — ZERO emojis, ZERO timestamps, ZERO hashtags, NO ALL-CAPS prefixes; keep STRICTLY {per_item_words} per item!):**
   - Lead each micro-paragraph with **human impact, lived stakes, or the sharpest actionable win/trap from each expanded mini-reel** rather than dry wire phrasing, and ALWAYS write **crisp scannable digits & symbols** (`57 miners`, `Dec 31`, `₹500 crore`, `44.64%`, `1,702`, `25,900`, `₹1,19,991` — NEVER trailing `.0` like `₹2,266.0`, and NEVER spell numbers out as `'fifty seven'`, `'December thirty first'`, or `'five hundred crore'`!).
   - **EXPRESSIVE SHOW-MATCHED VOICE (ADDITIVE):** Keep `PINK_BULLETIN` summaries warm, inviting, and sisterly (zero cold textbook/clinical phrasing); keep `OWLS_BOX` summaries breezy, witty, and hostel-adda natural; keep `MORNING`/`EVENING` summaries crisp, investigative, and citizen-first!
   - Write **sharp, informative plain everyday Indian English** (keep Bengali terms paired cleanly with English meaning, e.g. *narkel tael (coconut oil)*, *chhena (cottage cheese)*). NEVER say `"Monday morning"` on `PINK_BULLETIN` (it is a 2 PM afternoon / anytime show!).
   - For `MORNING`/`EVENING`, cover **{news_range_txt}** + Markets & Gold (pre-9:15 AM or weekend clearly labeled!) + Weather (cite exact NIGHT MIN chill, NEVER afternoon max as night chill!) + Evening 20-Min Dinner & Tomorrow's 3-Point Watchlist (or Morning 12-Rashi).
   - For `PINK_BULLETIN` (targeting all girls & women), emit **8 ordered natural-prose items (`story_rank: 1..8`)** matching the exact video order (Grooming & Body Care -> Fashion & Styling -> Global Beauty Rituals -> Fitness & Movement -> Smart Nutrition -> Filming & Portraits -> Genre/Language Film, OTT & Anime -> Growth & Achiever). Keep any breast/cycle/intimate wellness phrasing dignified and Reels-safe. Leave `helpful_resources` as `[]`.
   - For `OWLS_BOX` (targeting everyone awake — 4 tired friends unwinding after work, ZERO international guests, NEVER use `"chai"`!), emit **6 ordered natural-prose items (`story_rank: 1..6`)** matching the exact video order: language Cinema + genre/language OTT + Anime/LitRPG picks (`/10`), Indian/International sports, food-genre Night Kitchen (plus any Kolkata-radius escape if discussed), weather + tech/money/curiosity wildcard, late-night curiosity/debate, AND gender-neutral bedtime remedy + 12-Rashi Sneak Peek. Leave `helpful_resources` as `[]`.
   - For `MORNING`/`EVENING` News ONLY: include Kolkata Gold (24K/22K), Silver, Platinum, and 1-carat Diamond rates (with brief 4Cs & 3% GST/making-charges caveat), explicit Dalal Street Buy/Avoid names matching `visual_stats`, ultra-compact 12-sign Rashifal if present, and populate `helpful_resources` with 2–3 verified Indian/Bengal helplines/portals (`1930 / cybercrime.gov.in`, `Kolkata Police 100`, `mausam.imd.gov.in`, `wbtdcl.com`, `1915`).
4. **Zero Engagement Bait, Zero Markdown & Strict Spelling Proofread:**
   - NEVER include `**`, `##`, timestamps, file names, `"vote in comments"`, or `"like, share, tag a friend"`.
   - Proofread every word, proper noun, show title, Indian city, and hashtag letter-by-letter—ZERO typos, ZERO stray letters, and ZERO doubled words.
   - `your_voice_question` must be ONE relatable middle-class either/or question strictly anchored in a topic/fabric/story ACTUALLY featured in today's spoken `stories[].narration` (e.g. raw Tussar silk if Segment #2 is Tussar — NEVER invent Jamdani or another episode's garment/story!).

{desc_examples}

CHIEF EDITOR APPROVED PR & ENTITY GUARD (OBEY STRICTLY IF POPULATED):
{json.dumps(chief_pr_directives, ensure_ascii=False)}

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
            "weather_grid": [w for beat in st.get("beats", []) for w in beat.get("weather_grid", [])][:18],
            "narration": " ".join(beat.get("narration", "") for beat in st.get("beats", [])),
            "deep_research_brief": (
                (dossier_stories.get(str(st.get("story_rank"))) or {}).get("studied_research_brief", {})
                if slot_code in ("MORNING", "EVENING")
                else {}
            ),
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
      client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=75_000))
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
          ranks_present = {int(getattr(it, "story_rank", 0) or 0) for it in payload_obj.top_headlines if int(getattr(it, "story_rank", 0) or 0) >= 1}
          expected_show_cnt = len(package.get("top_stories") or [])
          has_all_show_chapters = (
              1 in ranks_present and len(ranks_present) >= expected_show_cnt
          )
          cand_txt = assemble_option2_post(payload_obj, package)
          cand_lines = cand_txt.splitlines()
          first_two = "\n".join(cand_lines[:2])
          short_raw_len = len(_strip_prose_artifacts(getattr(payload_obj, "short_all_keywords_line", "") or ""))
          line1_tag_cnt = len(cand_lines[0].split()) if cand_lines else 0
          min_total_ok = (len(cand_txt) >= 280) if DESC_STRICT_400_ONLY else (len(cand_txt) >= 950)
          if (
              min_total_ok
              and has_all_show_chapters
              and 290 <= len(first_two) <= 400
              and 130 <= short_raw_len <= 198
              and line1_tag_cnt >= 11
          ):
            print(
                f"[Gemini Call 3 - Facebook Desc] OK via Key {idx} ({model_name}) in {time.perf_counter() - t_req:.1f}s "
                f"(top_block={len(first_two)}/400 chars, total={len(cand_txt)} chars).",
                flush=True,
            )
            print(f"[Step 6 | FB Search Keywords] {', '.join(payload_obj.fb_high_search_keywords)}", flush=True)
            print(f"[Step 6 | FB Search Hashtags] {' '.join(payload_obj.fb_high_search_hashtags)}", flush=True)
            facebook_desc = cand_txt
            break
          print(
              f"[Gemini Call 3 - Facebook Desc] Key {idx} ({model_name}) rejected "
              f"(chars={len(cand_txt)}, all_chapters={has_all_show_chapters}, top_block={len(first_two)}); rotating immediately...",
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

  desc_lines = facebook_desc.strip().splitlines()
  short_cap = "\n".join(desc_lines[:2]).strip()

  # Build a distinct, punchy pinned engagement comment (question + A/B options + helplines + schedule) instead of duplicating desc.txt
  outro_chips = [
      _strip_prose_artifacts(c, strip_slug_prefix=False)
      for c in ((package.get("outro_beat") or {}).get("screen_bullets") or [])
      if str(c).strip()
  ][:2]
  q_line = _strip_prose_artifacts(package.get("your_voice_debate_cta") or "")
  if not q_line and desc_lines:
    q_line = desc_lines[-1]
  helpline_ln = next((ln for ln in desc_lines if ln.startswith("Helplines:")), "")
  date_lbl = package.get("edition_date_display") or datetime.now(IST).strftime("%d %B %Y").upper()
  schedule_map = {
      "MORNING": f"Morning Riser ({date_lbl}) — Catch Pink Bulletin at 2 PM, Quick Evening Bites at 7 PM & Owl's Box tonight.",
      "PINK_BULLETIN": f"Pink Bulletin ({date_lbl}) — Catch Quick Evening Bites at 7 PM, Owl's Box tonight & Pink Bulletin tomorrow at 2 PM.",
      "EVENING": f"Quick Evening Bites ({date_lbl}) — Catch Owl's Box tonight, Morning Riser at 8 AM & Pink Bulletin at 2 PM.",
      "OWLS_BOX": f"Owl's Box ({date_lbl}) — Good night & spread love! Meet us same time tomorrow, plus Morning Riser at 8 AM.",
  }
  q_toks = {w for w in re.findall(r"[a-z]{4,}", q_line.lower()) if w not in STOPWORDS}
  chip_toks = {w for w in re.findall(r"[a-z]{4,}", " ".join(outro_chips).lower()) if w not in STOPWORDS}
  chips_match_q = len(outro_chips) == 2 and (slot_code in ("MORNING", "EVENING") or bool(q_toks & chip_toks))
  comment_parts = [p for p in [
      q_line,
      (" | ".join(outro_chips) if chips_match_q else ""),
      helpline_ln,
      schedule_map.get(slot_code, ""),
  ] if p]
  pinned_body = "\n".join(comment_parts).strip()

  with open(CAPTION_SHORT_TXT, "w", encoding="utf-8-sig") as out_s:
    out_s.write(short_cap + "\n")
  with open(FIRST_COMMENT_TXT, "w", encoding="utf-8-sig") as out_c:
    out_c.write(pinned_body + "\n")

  from evergreen_rotation import record_hashtag_history
  if desc_lines:
    core_set_low = {t.lower() for t in CORE_BENGALI_PREFIX_TAGS}
    record_hashtag_history(
        slot_code,
        [t for t in desc_lines[0].split() if t.startswith("#") and t.lower() not in core_set_low],
    )

  print(
      f"[OK] Saved full desc ({len(facebook_desc)} chars) -> {DESC_TXT} | "
      f"<=400-char caption ({len(short_cap)} chars) -> {CAPTION_SHORT_TXT} | "
      f"pinned comment -> {FIRST_COMMENT_TXT}",
      flush=True,
  )


if __name__ == "__main__":
  generate_descriptions()