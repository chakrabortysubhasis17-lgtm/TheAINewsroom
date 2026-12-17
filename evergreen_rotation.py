import datetime
from difflib import SequenceMatcher
import glob
import json
import os
import re
from typing import Optional

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
LEDGER_PATH = os.path.join(_BASE_DIR, "assets", "evergreen_history.json")

# Regions tracked by the rolling ledger (hard news regions WEST_BENGAL/INDIA/WORLD/MARKETS/BULLION/ASTROLOGY stay exempt)
EVERGREEN_REGIONS = {
    "OTT", "ANIME", "BEAUTY_WEATHER", "FASHION", "BEAUTY_GLOBAL",
    "LADIES_GYM", "EATING_HABITS", "SELFIE", "WOMEN_WINS",
    "CULINARY", "TRAVEL", "WEATHER", "REMEDY", "COMEBACK", "WELLNESS",
}

REGION_COOLDOWN_DAYS = {
    "WOMEN_WINS": 60,
    "COMEBACK": 60,
    "WELLNESS": 21,
}
DEFAULT_COOLDOWN_DAYS = 14

# Shared collision families (blocks Pink <-> Owl's Box <-> Evening <-> Morning cross-repeats)
REGION_FAMILIES = {
    "OTT": {"OTT", "ANIME"},
    "ANIME": {"OTT", "ANIME"},
    "BEAUTY_WEATHER": {"BEAUTY_WEATHER", "BEAUTY_GLOBAL"},
    "BEAUTY_GLOBAL": {"BEAUTY_WEATHER", "BEAUTY_GLOBAL"},
    "FASHION": {"FASHION"},
    "LADIES_GYM": {"LADIES_GYM"},
    "EATING_HABITS": {"EATING_HABITS"},
    "CULINARY": {"CULINARY"},
    "REMEDY": {"REMEDY"},
    "SELFIE": {"SELFIE"},
    "TRAVEL": {"TRAVEL", "WEATHER"},
    "WEATHER": {"TRAVEL", "WEATHER"},
    "WOMEN_WINS": {"WOMEN_WINS", "COMEBACK"},
    "COMEBACK": {"WOMEN_WINS", "COMEBACK"},
    "WELLNESS": {"WELLNESS"},
}

# Same-day cross-show ingredient guard (2 PM Pink Nutrition -> 7 PM Evening Dinner -> 10 PM Owl's Box Remedy)
FOOD_FAMILY = {"EATING_HABITS", "CULINARY", "REMEDY"}

_STOPWORDS = {
    "the", "and", "for", "with", "from", "your", "this", "that", "into", "over",
    "review", "tips", "tip", "hack", "hacks", "fix", "pick", "picks", "guide", "best",
    "watch", "winter", "summer", "monsoon", "kolkata", "bengali", "indian", "india",
    "minute", "minutes", "min", "mins", "easy", "quick", "home", "style", "look",
    "secret", "secrets", "story", "hero", "ott", "film", "movie", "anime", "series",
    "season", "episode", "show", "dinner", "comfort", "recipe", "smart", "eating",
    "weekend", "escape", "trip", "travel", "getaway", "night", "morning", "evening",
    "glow", "skin", "hair", "face", "body", "care", "routine", "workout", "gym",
    "selfie", "portrait", "remedy", "bedtime", "sleep", "bonus", "achiever", "comeback",
    "woman", "women", "ladies", "girls", "today", "tonight", "fresh", "warm", "hot",
    "soft", "crisp", "natural", "simple", "daily", "new", "top", "big", "real", "out",
    "comedy", "horror", "action", "thriller", "drama", "romance", "mystery", "crime",
    "fantasy", "chicken", "paneer", "masala", "saree", "blouse", "kurta", "kurti",
    "kajal", "eyeliner", "bengal", "cinema", "classic", "regional", "hidden", "sleeper",
}

_SUBJECT_STAT_KEYS = (
    "TITLE", "FILM", "MOVIE", "THEATRE", "SHOW", "SERIES", "OTT", "ANIME",
    "DISH", "RECIPE", "DINNER", "INGREDIENT", "SUPERFOOD", "FOOD", "NUTRIENT",
    "REMEDY", "HACK", "RITUAL", "COUNTRY", "DESTINATION", "PLACE", "ESCAPE",
    "GETAWAY", "WORKOUT", "MOVE", "EXERCISE", "COLORS", "COMBO", "DRAPE",
    "POSE", "SETTING", "HERO", "ACHIEVER", "PERSON", "TOPIC", "WILDCARD",
)

# ---------------------------------------------------------------------------
# 7-DAY DETERMINISTIC ROTATING WHEELS (seeded by date.toordinal() % 7)
# ---------------------------------------------------------------------------
PINK_WHEELS = {
    "BEAUTY_WEATHER": [
        "Lips & Cuticles (chapped winter lips, natural tint/balm, zero honey-malai repeat)",
        "Scalp & Hair-Fall Rescue (warm herbal oil infusion, comb ritual, frizz control)",
        "Under-Eye De-Puff & Morning Freshness (chilled compress, lymphatic tap, concealer prep)",
        "Eyeliner & Kajal Longevity (smudge-proof tightlining, hooded-eye wing, gentle removal)",
        "Overnight Cracked Heels & Soft Feet (warm soak, kitchen scrub, cotton-sock lock)",
        "Body Glow & Dry Elbows/Knees Polish (gentle kitchen exfoliant, damp-skin moisturizing)",
        "Nail Strength & Hand Youth Care (cuticle oil, stain removal, winter hand mask)",
    ],
    "FASHION": [
        "Saree Drape & Pleat Trick (modern belt/pallu styling) — Swatch palette: Emerald + Rust OR Ivory + Bronze",
        "Blouse Back, Neckline & Sleeve Cut (boat/sweetheart/elbow-sleeve tailoring) — Swatch palette: Indigo + Mustard OR Plum + Silver",
        "Kurta Neckline & Palazzo/Cigarette-Pant Balance (elongating proportions) — Swatch palette: Teal + Sand OR Wine + Champagne",
        "Winter Shawl, Stole & Dupatta Layering (elevating everyday kurtas) — Swatch palette: Forest Green + Ochre OR Charcoal + Blush",
        "Effortless Co-ord & Fusion Office Wear (cotton-silk / linen layering) — Swatch palette: Navy + Terracotta OR Sage + Cream",
        "Festive & Wedding-Guest Lightweight Styling (jewellery + fabric balance) — Swatch palette: Magenta + Gold OR Royal Blue + Peach",
        "Ma's Almirah Vintage Remix (restyling an heirloom saree/dupatta modernly) — Swatch palette: Crimson + Beige OR Lavender + Charcoal",
    ],
    "BEAUTY_GLOBAL": [
        "Japan (guest voice_accent: JAPAN) — traditional Japanese skin/hair ritual + Kolkata kitchen swap",
        "South Korea (guest voice_accent: KOREA) — lesser-known K-beauty barrier/scalp ritual (NOT generic rice water!) + Kolkata swap",
        "France (guest voice_accent: FRANCE) — Parisian minimalist cold-water/pharmacy-style skincare habit + Kolkata swap",
        "Morocco (guest voice_accent: FRANCE) — Moroccan clay/argan/rosewater hammam ritual + Kolkata swap",
        "Greece / Mediterranean (guest voice_accent: UK) — olive-oil, honey-yogurt or herbal steam habit + Kolkata swap",
        "Thailand (guest voice_accent: SINGAPORE) — Thai tamarind/lemongrass/turmeric spa polish + Kolkata swap",
        "Ireland / Nordic (guest voice_accent: IRELAND) — cold-weather oat/seaweed/barrier hydration ritual + Kolkata swap",
    ],
    "LADIES_GYM": [
        "Glutes & Hip Stability (1 gym machine + 1 zero-equipment bedroom substitute)",
        "Upper Back & Desk-Posture Rescue (1 cable/machine move + 1 home wall/towel move)",
        "Deep Core & Lower-Belly Strength (non-crunch gym move + safe home mat move)",
        "Toned Arms & Shoulder Definition (light dumbbell/cable move + water-bottle home move)",
        "Pelvic Mobility & Period-Comfort Flow (gentle gym stretch + cozy bedroom stretch)",
        "Knee-Friendly Legs & Stair Stamina (supported gym move + chair/wall home move)",
        "10-Minute Full-Body Energy Burn (busy-day circuit: gym option + living-room option)",
    ],
    "EATING_HABITS": [
        "Iron & Afternoon Fatigue Fix (vitamin-C pairing with everyday leafy greens/dates/poha)",
        "Hair Fall & Natural Collagen Support (seasonal winter seeds, roasted til/flax, protein combo)",
        "Bone & Calcium Strength for Women 25+ (sesame/ragi/curd/paneer timing trick)",
        "Gut Health & Post-Lunch Bloat Relief (fermented/fiber-rich Bengali home staple + spice pairing)",
        "Hormone & PCOS-Friendly Blood Sugar Balance (protein-first breakfast / fiber starter hack)",
        "Winter Immunity & Clear-Skin Glow (amla/ginger/haldi/citrus real-food habit — no supplements)",
        "Busy-Day Vegetarian/Egg Protein Upgrade (sattu/chhena/dal-egg/roasted chana smart swap)",
    ],
    "SELFIE": [
        "Soft Window Daylight Close-Up (45-degree face angle + AE/AF exposure lock trick)",
        "Full-Length Saree & Ethnic Outfit Frame (waist-level lens + front-foot toe-point elongator)",
        "Warm Cafe / Indoor Low-Light Portrait (avoiding overhead shadows + hand-near-cup pose)",
        "Candid Laugh & Natural Motion Shot (burst-mode look-away trick + shoulder tilt)",
        "Clean Mirror Outfit-Check Framing (phone-at-chest height + clean background crop)",
        "Evening Fairy-Lights / Street Bokeh Portrait (portrait mode f-stop + warm backlight)",
        "Car Window / Travel Golden-Hour Portrait (chin-forward jawline cue + horizon rule)",
    ],
    "OTT": [
        "Women-Led/Comfort OTT Platform: HOICHOI (Bengali original) + Cozy/Slice-of-Life Anime + Theatre Release (or Still-Running/Upcoming Regional Pick if top Friday films are banned)",
        "Women-Led/Comfort OTT Platform: NETFLIX INDIA (drama/comedy/feel-good) + Studio Ghibli/Iyashikei Anime + Theatre Release (or Upcoming Friday Preview)",
        "Women-Led/Comfort OTT Platform: PRIME VIDEO (slice-of-life/family/romance) + Food/Craft Cozy Anime + Theatre Release (or Regional Gem)",
        "Women-Led/Comfort OTT Platform: JIOHOTSTAR (heartfelt drama/miniseries) + Fantasy-Comfort Anime + Theatre Release (or Hidden Gem)",
        "Women-Led/Comfort OTT Platform: SONYLIV (acclaimed grounded Indian drama) + Friendship/Music Anime + Theatre Release (or Bengali Theatre Pick)",
        "Women-Led/Comfort OTT Platform: ZEE5 (regional/Hindi human story) + Romantic-Comedy Anime + Theatre Release (or Upcoming Release)",
        "Women-Led/Comfort OTT Platform: CLASSIC / REGIONAL HIDDEN GEM (Malayalam/Marathi/Bengali on OTT) + Warm Nostalgia Anime + Theatre Pick",
    ],
    "WOMEN_WINS": [
        "Indian Woman in Science, Space, Climate or Medicine",
        "Grassroots / Small-Town Woman Entrepreneur (Bengal or East India)",
        "Woman Athlete or Coach Breaking Barriers in Non-Mainstream Sport",
        "Rural Tech, Agri-Innovation or Self-Help Group Leader",
        "Handloom, Craft, Literature or Performing-Arts Revivalist",
        "Public Service, Conservation, Wildlife or Civic Trailblazer",
        "Young Under-30 Woman Innovator, Founder or Inventor",
    ],
}

OWLS_WHEELS = {
    "OTT": [
        "Genre/Platform Lens: MALAYALAM / TAMIL CRIME-THRILLER OTT + Seinen/Mystery Anime + Theatre Thriller/Action (or Underrated Still-Running/Upcoming Pick if top film is banned)",
        "Genre/Platform Lens: KOREAN / JAPANESE SUSPENSE SERIES + Psychological/Sci-Fi Anime + Theatre Pick",
        "Genre/Platform Lens: BENGALI DETECTIVE / HOICHOI NOIR (Byomkesh/Feluda/Eken/original thriller) + Action-Adventure Anime + Theatre Pick",
        "Genre/Platform Lens: INTERNATIONAL SCI-FI / MIND-BENDER MINISERIES + Cyberpunk/Mecha Anime + Theatre Pick",
        "Genre/Platform Lens: HINDI GRITTY CRIME / COURTROOM SERIES (SonyLIV/Prime/Netflix) + Sports/Underdog Anime + Theatre Pick",
        "Genre/Platform Lens: YOUTUBE INDIE SHORT FILM / DOCUMENTARY GEM (free to watch!) + Dark-Fantasy Anime + Theatre Pick",
        "Genre/Platform Lens: CULT REWATCH CLASSIC (forgotten 2000s–2010s thriller/comedy) + Historical/Samurai Anime + Theatre Pick",
    ],
    "TRAVEL": [
        "North Bengal / Dooars Offbeat Forest or Tea-Estate Hamlet (with exact Howrah/Sealdah train + budget math)",
        "Purulia / Bankura / Jangal Mahal Red-Earth Hills & Lakes (exact train/drive math from Kolkata)",
        "Odisha Offbeat Coast, Mangroves or Hill Valley (Bhitarkanika / Daringbadi / Chandipur / Simlipal)",
        "Jharkhand Waterfalls, Plateaus or Pine Forests (Netarhat / McCluskieganj / Hundru belt)",
        "Sikkim / Kalimpong Quiet Ridge Village (Zuluk / Sillery Gaon / Rishyap / Ravangla — NOT generic Darjeeling Mall)",
        "Sundarbans / River-Delta / Heritage Rajbari Overnighter (Taki / Itachuna / Mahishadal / Gosaba)",
        "Pan-India Sleeper Hill / Desert / Backwater Gem Reachable by Overnight Train or Budget Flight from CCU",
    ],
    "WELLNESS": [
        "5-Minute Midnight Bengali Kitchen Craving Hack (zero-delivery late-night snack)",
        "Smart Phone / UPI / Cyber-Scam Shield Shortcut You Can Set in 60 Seconds Tonight",
        "90s–2000s Kolkata / Indian Pop-Culture Nostalgia Throwback",
        "Science-Backed 3-Minute Sleep & Overthinking Reset for Night Owls",
        "Untold History Behind an Iconic Kolkata Street, Food or Landmark",
        "One Mind-Expanding Free Podcast Episode or Short Book Worth Bookmarking Tonight",
        "Everyday Money / Commute / Productivity Micro-Hack for Working Indians",
    ],
    "COMEBACK": [
        "Sports Underdog Comeback After Career-Threatening Injury or Rejection",
        "Founder / Artisan Who Rebuilt After Bankruptcy or Disaster",
        "Late-Bloomer Achiever Who Started Fresh After Age 40",
        "Small-Town Student / Scientist Who Cracked Global Recognition Against Odds",
        "Artist / Musician / Filmmaker Rejected Dozens of Times Before Breakthrough",
        "Everyday Citizen / Rescuer Whose Quiet Grit Transformed a Village or Town",
        "Historic Indian or World Comeback Story Most People Forgot",
    ],
    "REMEDY": [
        "Sore Throat & Winter Cough Soother (warm spice/herb kitchen brew — zero repeat)",
        "Post-Dinner Acidity & Heavy-Stomach Calmer (mouri/ajwain/jeera gentle bedtime sip)",
        "Deep Restful Sleep & Racing-Mind Wind-Down (warm nutmeg/poppy/chamomile-style Indian home tip)",
        "Cold Feet, Joint Stiffness & Winter Circulation Warmth (simple home oil/spice comfort)",
        "Eye Strain & Screen-Fatigue Relief Before Bed (2-minute compress + palming habit)",
        "Morning Sinus & Blocked-Nose Prevention (steam/saline/ginger bedtime prep)",
        "Stress Headache & Neck Tension Release (warm kitchen infusion + 60-second pressure point)",
    ],
}

EVENING_DINNER_WHEEL = [
    "Comfort Winter Soup & Toast Bowl (e.g., Palong-Masoor Dal Soup, Roasted Tomato-Garlic Soup, Clear Veggie-Egg Broth)",
    "Classic Bengali Bhorta & Steaming Rice (e.g., Sheem Bhorta, Begun-Tomato Pora, Kumro Bhorta, Chingri/Shutki-optional)",
    "One-Pot Light Dal-Veggie Khichdi or Daliya (e.g., Moong Dal Winter Veggie Daliya, Koraishuti Pulao-Lite)",
    "High-Protein Quick Chilla / Egg Skillet (e.g., Koraishuti-Oats Chilla, Dhaba-Style Dimer Torka, Besan-Palak Cheela)",
    "Quick Bengali Stir-Fry / Posto / Jhal (e.g., Peyajkoli Posto, Phulkopi Roast, Lau-Bori Ghonto — NOT Doi Begun!)",
    "Paneer / Soya / Mushroom 20-Min Tawa Bowl (e.g., Methi-Garlic Paneer Bhurji, Pepper Mushroom-Peas Stir-Fry)",
    "Weekend Bengali Comfort Classic (e.g., Cholar Dal & Phulka, Light Macher Jhol with Bori, Aloo-Phulkopi Dalna)",
]

KOLKATA_ESCAPE_WHEEL = [
    "Riverfront & Riverside Retreats (Raichak, Diamond Harbour, Falta, Gadiara, Barrackpore Gandhi Ghat)",
    "Heritage Rajbaris & Terracotta Towns (Itachuna Rajbari, Bawali Rajbari, Kalna 108 Temples, Guptipara)",
    "Border & Eco-Nature Drives (Taki Ichamati, Bibhutibhushan Parmadan Forest, Chintamoni Kar Bird Sanctuary)",
    "Quiet Lakes, Parks & Wetlands (Machranga Dwip, East Kolkata Wetlands walk, Deulti-Bagnan Sarat Chandra House)",
    "Artisan & Handloom Day-Trips (Shantipur-Phulia weaver belt, Krishnanagar Ghurni clay town, Chandannagar Strand)",
    "Mangrove & Coastal Breezes (Henry Island, Bakkhali-Frazerganj, Tajpur, Henry's watchtower)",
    "Temple & Literary Heritage Loops (Bandel-Hooghly Imambara, Serampore Danish Tavern, Dakshineswar-Belur ferry loop)",
]


def _today_date(target_date: Optional[str] = None) -> datetime.date:
  if target_date:
    try:
      return datetime.date.fromisoformat(str(target_date)[:10])
    except ValueError:
      pass
  return datetime.datetime.now(_IST).date()


def _normalize_text(s: str) -> str:
  cleaned = re.sub(r"[^a-z0-9\s]", " ", str(s or "").lower())
  return re.sub(r"\s+", " ", cleaned).strip()


def _core_tokens(s: str) -> list[str]:
  toks = [t for t in _normalize_text(s).split() if len(t) >= 3 and t not in _STOPWORDS and not t.isdigit()]
  return toks


def _clean_subject(raw: str) -> str:
  s = re.sub(r"\b\d+(?:\.\d+)?\s*/\s*10\b", "", str(raw or ""), flags=re.I)
  s = re.sub(r"\b\d+\s*-?\s*min(?:ute)?s?\b", "", s, flags=re.I)
  s = re.sub(r"\s+", " ", s).strip(" -:|•,.'\"")
  return s[:72]


def load_ledger(ledger_path: str = LEDGER_PATH) -> list[dict]:
  if not os.path.isfile(ledger_path):
    return []
  try:
    with open(ledger_path, "r", encoding="utf-8") as f:
      data = json.load(f)
    return data if isinstance(data, list) else []
  except Exception:
    return []


def save_ledger(entries: list[dict], ledger_path: str = LEDGER_PATH) -> None:
  os.makedirs(os.path.dirname(os.path.abspath(ledger_path)), exist_ok=True)
  # Keep last 75 days cleanly (IST)
  cutoff = (datetime.datetime.now(_IST).date() - datetime.timedelta(days=75)).isoformat()
  pruned = [e for e in entries if str(e.get("date", "")) >= cutoff]
  with open(ledger_path, "w", encoding="utf-8") as f:
    json.dump(pruned, f, indent=2, ensure_ascii=False)


def _extract_subjects_from_beat(beat: dict) -> list[str]:
  reg = str(beat.get("region") or "").upper()
  if reg not in EVERGREEN_REGIONS:
    return []

  raw_candidates: list[str] = []
  ps = str(beat.get("primary_subject") or "").strip()
  if ps:
    raw_candidates.extend(re.split(r"[|;•]+", ps))

  for vs in (beat.get("visual_stats") or []):
    vs_str = str(vs or "").strip()
    if ":" in vs_str:
      k, v = vs_str.split(":", 1)
      ku = k.strip().upper()
      if any(tag in ku for tag in _SUBJECT_STAT_KEYS):
        raw_candidates.extend(re.split(r"[|;•]+", v))

  hl = str(beat.get("locked_title") or beat.get("screen_headline") or "").strip()
  if hl and (not raw_candidates or reg in ("OTT", "ANIME", "CULINARY", "WOMEN_WINS", "COMEBACK", "TRAVEL")):
    raw_candidates.append(hl)

  # On WEATHER beats, specifically pull the weekend getaway name so Morning/Evening don't repeat Banabithi/Raichak
  if reg == "WEATHER":
    narr = " ".join(str(t.get("line", "")) for t in (beat.get("dialogue_turns") or [])) or str(beat.get("narration", ""))
    m_esc = re.search(
        r"\b(?:bookmark|trip\s+to|escape\s+to|drive\s+to|visit|getaway\s+to)\s+([A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){0,2})",
        narr,
    )
    if m_esc:
      raw_candidates = [m_esc.group(1)]

  cleaned: list[str] = []
  seen_norm: set[str] = set()
  for rc in raw_candidates:
    c = _clean_subject(rc)
    cn = _normalize_text(c)
    if len(cn) < 4 or not _core_tokens(c):
      continue
    if cn not in seen_norm:
      seen_norm.add(cn)
      cleaned.append(c)
  return cleaned[:4]


def get_banned_map(
    edition_slot: str,
    target_date: Optional[str] = None,
    ledger_path: str = LEDGER_PATH,
) -> tuple[dict[str, list[str]], list[str]]:
  """Returns (banned_by_region, same_day_food_items) from the rolling ledger."""
  today = _today_date(target_date)
  entries = load_ledger(ledger_path)
  banned: dict[str, list[str]] = {}
  same_day_food: list[str] = []

  for e in entries:
    try:
      e_date = datetime.date.fromisoformat(str(e.get("date", ""))[:10])
    except ValueError:
      continue
    age = (today - e_date).days
    if age < 0:
      continue
    e_reg = str(e.get("region") or "").upper()
    if e_reg not in EVERGREEN_REGIONS:
      continue
    cooldown = REGION_COOLDOWN_DAYS.get(e_reg, DEFAULT_COOLDOWN_DAYS)
    subs = [str(x).strip() for x in (e.get("subjects") or []) if str(x).strip()]

    if age == 0 and e_reg in FOOD_FAMILY and str(e.get("edition_slot", "")).upper() != edition_slot.upper():
      for s in subs:
        if s not in same_day_food:
          same_day_food.append(s)

    if age <= cooldown:
      for fam_reg in REGION_FAMILIES.get(e_reg, {e_reg}):
        bucket = banned.setdefault(fam_reg, [])
        for s in subs:
          if s not in bucket:
            bucket.append(s)

  return banned, same_day_food


def build_rotation_and_ban_prompt(
    edition_slot: str,
    target_date: Optional[str] = None,
    ledger_path: str = LEDGER_PATH,
) -> str:
  """Generates today's mandatory 7-day rotating lanes + rolling DO-NOT-REPEAT blocklist for Step 2."""
  slot_u = (edition_slot or "MORNING").upper()
  today = _today_date(target_date)
  idx = today.toordinal() % 7
  banned_map, same_day_food = get_banned_map(slot_u, target_date=today.isoformat(), ledger_path=ledger_path)

  lines = [
      f"\n### DAILY ROTATION WHEEL & ANTI-REPEAT MEMORY ({today.isoformat()} | {slot_u} — STRICTLY MANDATORY!):",
      "- Populate `primary_subject` on EVERY non-news beat with the exact short title/dish/ingredient/place/person featured "
      "(for multi-title OTT/Anime beats, separate with ` | `, e.g. `Chhaava | Paatal Lok S2 | Frieren`).",
      "- **TODAY'S ASSIGNED FRESH LANES (OBEY THESE EXACT ANGLES SO EVERY DAY FEELS BRAND NEW):**",
  ]

  if slot_u == "PINK_BULLETIN":
    lines.append(f"  * **OTT & ANIME PLATFORM LENS:** {PINK_WHEELS['OTT'][idx]}")
    lines.append(
        "  * **THEATRE OVERFLOW RULE:** If today's top Friday Kolkata theatre releases appear in the BANNED list below, "
        "do NOT re-review them—pick a still-running underrated regional/indie theatre film or an upcoming Friday preview!"
    )
    lines.append("  * **OTHER SEGMENTS:** Follow `todays_pink_blueprint` in LIVE_GROUNDING_DATA strictly without repeating any banned item below.")
    relevant_regs = list(PINK_WHEELS.keys()) + ["ANIME"]
  elif slot_u == "OWLS_BOX":
    lines.append(f"  * **OTT & ANIME PLATFORM LENS:** {OWLS_WHEELS['OTT'][idx]}")
    lines.append(
        "  * **DISJOINT FROM PINK BULLETIN & THEATRE OVERFLOW:** Never pick any film, OTT series, or anime reviewed on "
        "Pink Bulletin today or in the last 14 days. If top Friday theatre films are banned, pick an underrated still-running "
        "thriller/regional release or an upcoming Friday preview!"
    )
    lines.append("  * **OTHER SEGMENTS:** Follow `todays_owls_blueprint` & `todays_bedtime_remedy_pick` strictly without repeating any banned item below.")
    relevant_regs = list(OWLS_WHEELS.keys()) + ["ANIME"]
  elif slot_u == "EVENING":
    lines.append("  * **DINNER & ESCAPE:** Follow `todays_20min_dinner_pick` & `weekend_1hr_tours` strictly without repeating any banned item below.")
    relevant_regs = ["CULINARY", "WEATHER", "TRAVEL"]
  else:  # MORNING
    lines.append("  * **1-HR ESCAPE:** Follow `weekend_1hr_tours` strictly without repeating any banned item below.")
    relevant_regs = ["WEATHER", "TRAVEL"]

  ban_lines: list[str] = []
  for r in relevant_regs:
    items = banned_map.get(r) or []
    if items:
      ban_lines.append(f"  * **BANNED FOR {r} (already covered recently):** {', '.join(items[:24])}")

  if same_day_food and slot_u in ("EVENING", "OWLS_BOX", "PINK_BULLETIN"):
    ban_lines.append(
        f"  * **SAME-DAY INGREDIENT LOCK (featured earlier today on another show — DO NOT repeat main ingredient/dish):** "
        f"{', '.join(same_day_food[:12])}"
    )

  if ban_lines:
    lines.append("- **STRICTLY BANNED TITLES / DISHES / HACKS / HEROES (HARD REJECTION IF REPEATED!):**")
    lines.extend(ban_lines)

  return "\n".join(lines) + "\n"


def _is_subject_match(candidate_text: str, banned_item: str) -> bool:
  b_norm = _normalize_text(banned_item)
  c_norm = _normalize_text(candidate_text)
  if len(b_norm) < 4 or not c_norm:
    return False
  # 1. Exact phrase match on meaningful multi-char titles/dishes
  if re.search(rf"\b{re.escape(b_norm)}\b", c_norm):
    return True
  # 2. High core-token overlap (catches 'Pushpa 2 The Rule' vs 'Pushpa 2')
  b_toks = set(_core_tokens(banned_item))
  c_toks = set(_core_tokens(candidate_text))
  if b_toks and c_toks:
    overlap = len(b_toks & c_toks)
    if len(b_toks) >= 2 and overlap / len(b_toks) >= 0.75:
      return True
    if len(b_toks) == 1 and len(next(iter(b_toks))) >= 7 and overlap == 1 and len(c_toks) <= 8:
      return True
  # 3. Direct fuzzy title match
  if len(c_norm) <= len(b_norm) * 2.2 and SequenceMatcher(None, b_norm, c_norm).ratio() >= 0.84:
    return True
  return False


def find_evergreen_repeats(
    package_or_segments: dict,
    edition_slot: str,
    target_date: Optional[str] = None,
    ledger_path: str = LEDGER_PATH,
) -> list[tuple[str, str, str]]:
  """Returns [(beat_id, region, matched_banned_item)] if any evergreen beat repeats a banned item."""
  banned_map, same_day_food = get_banned_map(edition_slot, target_date=target_date, ledger_path=ledger_path)
  if not banned_map and not same_day_food:
    return []

  # Collect all beats whether passed full package (top_stories), stories[], or utility_segments[]
  beats: list[dict] = []
  for key in ("top_stories", "stories", "utility_segments", "segments"):
    for st in (package_or_segments.get(key) or []):
      st_reg = str(st.get("region") or "").upper()
      for b in (st.get("beats") or []):
        b_copy = dict(b)
        eff_b_reg = str(b_copy.get("beat_region") or b_copy.get("region") or st_reg).upper()
        if eff_b_reg:
          b_copy["region"] = eff_b_reg
        beats.append(b_copy)
  if package_or_segments.get("beats"):
    beats.extend(package_or_segments["beats"])

  collisions: list[tuple[str, str, str]] = []
  for b in beats:
    reg = str(b.get("region") or "").upper()
    if reg not in EVERGREEN_REGIONS:
      continue
    bid = str(b.get("beat_id") or reg)
    pool = list(banned_map.get(reg) or [])
    if reg in FOOD_FAMILY:
      pool.extend(same_day_food)
    if not pool:
      continue

    check_texts = [
        str(b.get("primary_subject") or ""),
        str(b.get("screen_headline") or ""),
        " ".join(str(x) for x in (b.get("visual_stats") or [])),
    ]
    # For OTT/Anime/Travel/Achievers, also check spoken dialogue so hidden repeats can't slip through
    if reg in ("OTT", "ANIME", "WOMEN_WINS", "COMEBACK", "CULINARY", "TRAVEL"):
      dlg = " ".join(str(t.get("line", "")) for t in (b.get("dialogue_turns") or []))
      check_texts.append(dlg)

    combined = " ".join(x for x in check_texts if x).strip()
    for banned_item in pool:
      if _is_subject_match(combined, banned_item):
        collisions.append((bid, reg, banned_item))
        break
  return collisions


def filter_scraped_entertainment(
    articles: list[dict],
    edition_slot: str = "PINK_BULLETIN",
    target_date: Optional[str] = None,
    ledger_path: str = LEDGER_PATH,
) -> list[dict]:
  """Demotes/drops scraped movie/OTT articles whose titles were already reviewed in the last 14 days."""
  banned_map, _ = get_banned_map(edition_slot, target_date=target_date, ledger_path=ledger_path)
  ent_banned = list(dict.fromkeys((banned_map.get("OTT") or []) + (banned_map.get("ANIME") or [])))
  if not ent_banned or not articles:
    return articles

  fresh, demoted = [], []
  for art in articles:
    bkt = str(art.get("bucket") or "").upper()
    if bkt and bkt != "OTT_ANIME":
      fresh.append(art)
      continue
    hay = f"{art.get('title', '')} {art.get('headline', '')} {art.get('summary', '')}"
    if any(_is_subject_match(hay, b_item) for b_item in ent_banned):
      demoted.append(art)
    else:
      fresh.append(art)

  if demoted:
    print(
        f"[Evergreen Filter] Filtered {len(demoted)} already-reviewed entertainment article(s) "
        f"(keeping {len(fresh)} fresh).",
        flush=True,
    )
  return fresh if len(fresh) >= 3 else (fresh + demoted)


def record_evergreen_history(
    package_dict: dict,
    edition_slot: str,
    target_date: Optional[str] = None,
    ledger_path: str = LEDGER_PATH,
) -> int:
  """Logs every evergreen beat's primary subjects to build/evergreen_history.json after Step 2 succeeds."""
  today_iso = _today_date(target_date).isoformat()
  slot_u = (edition_slot or "MORNING").upper()
  entries = load_ledger(ledger_path)

  per_region: dict[str, list[str]] = {}
  all_beats: list[dict] = []
  for key in ("top_stories", "stories", "utility_segments", "segments"):
    for st in (package_dict.get(key) or []):
      st_reg = str(st.get("region") or "").upper()
      for b in (st.get("beats") or []):
        bc = dict(b)
        eff_b_reg = str(bc.get("beat_region") or bc.get("region") or st_reg).upper()
        if eff_b_reg:
          bc["region"] = eff_b_reg
        all_beats.append(bc)
  if package_dict.get("beats"):
    all_beats.extend(package_dict["beats"])

  for b in all_beats:
    reg = str(b.get("region") or "").upper()
    if reg not in EVERGREEN_REGIONS:
      continue
    for sub in _extract_subjects_from_beat(b):
      bucket = per_region.setdefault(reg, [])
      if sub not in bucket:
        bucket.append(sub)

  if not any(per_region.values()):
    return 0

  # Replace previous run from the EXACT same date + slot ONLY when new subjects were extracted
  entries = [
      e for e in entries
      if not (str(e.get("date", "")) == today_iso and str(e.get("edition_slot", "")).upper() == slot_u)
  ]

  added = 0
  for reg, subs in per_region.items():
    if subs:
      entries.append({
          "date": today_iso,
          "edition_slot": slot_u,
          "region": reg,
          "subjects": subs,
      })
      added += len(subs)

  save_ledger(entries, ledger_path=ledger_path)
  print(f"[Evergreen Ledger] Saved {added} subject(s) for {today_iso} {slot_u} -> {ledger_path}", flush=True)
  return added


def _map_slug_to_region(slug: str) -> str:
  su = re.sub(r"[^A-Z0-9]+", "_", str(slug or "").upper()).strip("_")
  if su in EVERGREEN_REGIONS:
    return su
  if "ANIME" in su:
    return "ANIME"
  if any(k in su for k in ("OTT", "FILM", "CINEMA", "MOVIE", "SERIES")):
    return "OTT"
  if "GLOBAL" in su:
    return "BEAUTY_GLOBAL"
  if any(k in su for k in ("BEAUTY", "SELF_CARE", "SKINCARE", "HAIR", "EYELINER", "KAJAL")):
    return "BEAUTY_WEATHER"
  if any(k in su for k in ("FASHION", "DRAPE", "SAREE", "KURTA")):
    return "FASHION"
  if any(k in su for k in ("GYM", "FITNESS", "WORKOUT")):
    return "LADIES_GYM"
  if any(k in su for k in ("EATING", "NUTRITION", "DIET")):
    return "EATING_HABITS"
  if any(k in su for k in ("SELFIE", "PORTRAIT")):
    return "SELFIE"
  if any(k in su for k in ("ACHIEVER", "WOMEN_WIN", "WOMAN_WIN")):
    return "WOMEN_WINS"
  if any(k in su for k in ("TRAVEL", "ESCAPE", "GETAWAY")):
    return "TRAVEL"
  if "COMEBACK" in su:
    return "COMEBACK"
  if any(k in su for k in ("REMEDY", "WIND_DOWN", "BEDTIME")):
    return "REMEDY"
  if any(k in su for k in ("CULINARY", "DINNER", "RECIPE")):
    return "CULINARY"
  if "WEATHER" in su:
    return "WEATHER"
  return ""


def seed_from_existing_builds(search_dirs: tuple[str, ...] = ("build", "output")) -> int:
  """One-time backfill: extracts recent evergreen titles/dishes/topics from news_pipeline.db, backups & JSONs."""
  import sqlite3

  total = 0
  entries = load_ledger()
  existing_keys = {(e.get("date"), e.get("edition_slot"), e.get("region")) for e in entries}

  # 1. Scan SQLite aired_stories from main DB and any pre-run backups
  db_paths = ["news_pipeline.db"] + sorted(glob.glob(os.path.join("backups", "*.db")))
  grouped_db: dict[tuple[str, str, str], list[str]] = {}
  generic_chips = {
      "PRIME VIDEO", "NETFLIX", "HOTSTAR", "JIOHOTSTAR", "HOICHOI", "SONYLIV", "ZEE5",
      "CRUNCHYROLL", "MUSE INDIA", "MUST WATCH", "THEATRE WATCH", "WAIT FOR OTT",
      "IN THEATRES", "BINGE IT", "ANIME HIT", "HOME REMEDY", "PORTRAIT STYLE",
      "POSE FRAME", "COLOR POWER", "DRAPE CUT STITCH", "GOOD NIGHT", "SPREAD LOVE",
  }

  for db_p in db_paths:
    if not os.path.isfile(db_p):
      continue
    try:
      conn = sqlite3.connect(db_p)
      rows = conn.execute(
          "SELECT edition_id, aired_at, category_slug, headline, summary FROM aired_stories ORDER BY aired_at ASC"
      ).fetchall()
      conn.close()
    except Exception:
      continue

    for ed_id, aired_at, slug, headline, summary in rows:
      slug_u = str(slug or "").upper()
      if slug_u in ("PINK_BLUEPRINT", "OWLS_BLUEPRINT"):
        continue
      reg = _map_slug_to_region(slug_u)
      if not reg:
        continue
      ed_str = str(ed_id or "")
      m_dt = re.search(r"(202\d-\d{2}-\d{2})", ed_str)
      dt_str = m_dt.group(1) if m_dt else str(aired_at or "")[:10]
      if len(dt_str) != 10:
        continue
      slot_u = ed_str.split("_", 1)[1].upper() if "_" in ed_str else "PINK_BULLETIN"

      cands = [p.strip() for p in str(headline or "").split("|") if p.strip()]
      m_chips = re.search(r"CHIPS:\s*([^|]+(?:\|[^|]+)*?)(?:\s*\|\s*POINTS:|$)", str(summary or ""))
      if m_chips and reg in ("OTT", "ANIME", "FASHION", "CULINARY", "TRAVEL"):
        for ch in m_chips.group(1).split("|"):
          ch_c = ch.strip()
          if ch_c and ch_c.upper() not in generic_chips:
            cands.append(ch_c)

      bucket = grouped_db.setdefault((dt_str, slot_u, reg), [])
      for raw_c in cands:
        cleaned = _clean_subject(raw_c)
        if len(_normalize_text(cleaned)) >= 4 and _core_tokens(cleaned):
          if all(_normalize_text(cleaned) != _normalize_text(x) for x in bucket):
            bucket.append(cleaned)

  for (dt_str, slot_u, reg), subs in sorted(grouped_db.items()):
    if not subs:
      continue
    if (dt_str, slot_u, reg) in existing_keys:
      entries = [
          e for e in entries
          if not (e.get("date") == dt_str and e.get("edition_slot") == slot_u and e.get("region") == reg)
      ]
    entries.append({"date": dt_str, "edition_slot": slot_u, "region": reg, "subjects": subs[:6]})
    existing_keys.add((dt_str, slot_u, reg))
    total += len(subs[:6])

  if total > 0:
    save_ledger(entries)

  # 2. Also scan root broadcast_package.json and any JSONs in build/ or output/
  found_files: list[str] = ["broadcast_package.json"] if os.path.isfile("broadcast_package.json") else []
  for root in search_dirs:
    if os.path.isdir(root):
      found_files.extend(glob.glob(os.path.join(root, "**", "*broadcast_package*.json"), recursive=True))
  for fp in sorted(set(found_files)):
    try:
      with open(fp, "r", encoding="utf-8") as f:
        pkg = json.load(f)
      slot = str(pkg.get("edition_slot") or "").upper()
      ed_id = str(pkg.get("edition_id") or os.path.basename(fp))
      m_dt = re.search(r"(202\d-\d{2}-\d{2})", ed_id)
      dt_str = m_dt.group(1) if m_dt else datetime.date.fromtimestamp(os.path.getmtime(fp)).isoformat()
      if slot:
        total += record_evergreen_history(pkg, edition_slot=slot, target_date=dt_str)
    except Exception:
      continue
  return total


if __name__ == "__main__":
  import sys
  if "--seed-from-build" in sys.argv:
    n = seed_from_existing_builds()
    print(f"Backfilled {n} evergreen subject(s) into {LEDGER_PATH}.")
  else:
    slot_arg = sys.argv[1] if len(sys.argv) > 1 else "PINK_BULLETIN"
    print(build_rotation_and_ban_prompt(slot_arg))
