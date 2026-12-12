from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import re
import sqlite3
import sys
import time
from urllib.parse import urljoin, urlparse

import warnings
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning
import feedparser
import requests

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

DB_PATH = "news_pipeline.db"
IST = timezone(timedelta(hours=5, minutes=30))

# Format: "Source Name": (url, region, lang_code)
RSS_FEEDS = {
    # --- Priority 1: West Bengal & Kolkata ---
    "TOI Kolkata": (
        "https://timesofindia.indiatimes.com/rssfeeds/-2128830821.cms",
        "WEST_BENGAL",
        "en",
    ),
    "IE Kolkata": (
        "https://indianexpress.com/section/cities/kolkata/feed/",
        "WEST_BENGAL",
        "en",
    ),
    "The Hindu WB": (
        "https://www.thehindu.com/news/national/west-bengal/feeder/default.rss",
        "WEST_BENGAL",
        "en",
    ),
    "HT Kolkata": (
        "https://www.hindustantimes.com/feeds/rss/cities/kolkata-news/rssfeed.xml",
        "WEST_BENGAL",
        "en",
    ),
    "ABP Ananda Kolkata": (
        "https://bengali.abplive.com/news/kolkata/feed",
        "WEST_BENGAL",
        "bn",
    ),
    "ABP Ananda District": (
        "https://bengali.abplive.com/district/feed",
        "WEST_BENGAL",
        "bn",
    ),
    # --- Priority 2: National India (English + Regional Languages) ---
    "The Hindu": (
        "https://www.thehindu.com/news/national/feeder/default.rss",
        "INDIA",
        "en",
    ),
    "Indian Express": (
        "https://indianexpress.com/section/india/feed/",
        "INDIA",
        "en",
    ),
    "TOI India": (
        "https://timesofindia.indiatimes.com/rssfeeds/-2128936835.cms",
        "INDIA",
        "en",
    ),
    "Hindustan Times": (
        "https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml",
        "INDIA",
        "en",
    ),
    "India Today India": (
        "https://www.indiatoday.in/rss/1206578",
        "INDIA",
        "en",
    ),
    "India Today Nation": (
        "https://www.indiatoday.in/rss/1206514",
        "INDIA",
        "en",
    ),
    "LiveMint News": (
        "https://www.livemint.com/rss/news",
        "INDIA",
        "en",
    ),
    "LiveMint Markets": (
        "https://www.livemint.com/rss/markets",
        "INDIA",
        "en",
    ),
    "ABP Live India": (
        "https://www.abplive.com/news/india/feed",
        "INDIA",
        "en",
    ),
    "The Wire": (
        "https://thewire.in/feed/",
        "INDIA",
        "en",
    ),
    "Amar Ujala": (
        "https://www.amarujala.com/rss/breaking-news.xml",
        "INDIA",
        "hi",
    ),
    "Dainik Bhaskar": (
        "https://www.bhaskar.com/rss-v1--category-1061.xml",
        "INDIA",
        "hi",
    ),
    "Dina Thanthi": (
        "https://www.dailythanthi.com/rss",
        "INDIA",
        "ta",
    ),
    "Mathrubhumi": (
        "https://www.mathrubhumi.com/rss",
        "INDIA",
        "ml",
    ),
    # --- Priority 3: Global World (English + International Languages) ---
    "Al Jazeera": (
        "https://www.aljazeera.com/xml/rss/all.xml",
        "WORLD",
        "en",
    ),
    "India Today World": (
        "https://www.indiatoday.in/rss/1206577",
        "WORLD",
        "en",
    ),
    "BBC World": (
        "https://feeds.bbci.co.uk/news/world/rss.xml",
        "WORLD",
        "en",
    ),
    "The Guardian": (
        "https://www.theguardian.com/world/rss",
        "WORLD",
        "en",
    ),
    "NPR World": (
        "https://feeds.npr.org/1004/rss.xml",
        "WORLD",
        "en",
    ),
    "NY Times": (
        "https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml",
        "WORLD",
        "en",
    ),
    "WSJ World": (
        "https://feeds.a.dj.com/rss/RSSWorldNews.xml",
        "WORLD",
        "en",
    ),
    "Washington Post": (
        "https://feeds.washingtonpost.com/rss/world",
        "WORLD",
        "en",
    ),
    "Financial Times": (
        "https://www.ft.com/world?format=rss",
        "WORLD",
        "en",
    ),
    "UK Telegraph": (
        "https://www.telegraph.co.uk/rss.xml",
        "WORLD",
        "en",
    ),
    "Daily Mail": (
        "https://www.dailymail.co.uk/articles.rss",
        "WORLD",
        "en",
    ),
    "Asahi Shimbun": (
        "http://rss.asahi.com/rss/asahi/newsheadlines.rdf",
        "WORLD",
        "ja",
    ),
    "Mainichi Shimbun": (
        "https://mainichi.jp/rss/etc/mainichi-flash.rss",
        "WORLD",
        "ja",
    ),
    "Chosun Ilbo": (
        "https://www.chosun.com/arc/outboundfeeds/rss/?outputType=xml",
        "WORLD",
        "ko",
    ),
    "Le Monde": (
        "https://www.lemonde.fr/rss/une.xml",
        "WORLD",
        "fr",
    ),
    "El Pais": (
        "https://feeds.elpais.com/mrss-s/pages/ep/site/elpais.com/portada",
        "WORLD",
        "es",
    ),
    "Bild": (
        "https://www.bild.de/feed/home.xml",
        "WORLD",
        "de",
    ),
    "La Repubblica": (
        "https://www.repubblica.it/rss/homepage/rss2.0.xml",
        "WORLD",
        "it",
    ),
    "Folha de S.Paulo": (
        "https://feeds.folha.uol.com.br/emcimadahora/rss091.xml",
        "WORLD",
        "pt",
    ),
}

# Topic-Bucketed Feeds (ONLY fetched when running PINK_BULLETIN or OWLS_BOX)
# Format: "Source Name": (url, region, lang_code, bucket)
TOPIC_RSS_FEEDS = {
    # Women's Achievements & Empowerment
    "The Better India": ("https://thebetterindia.com/feed/", "INDIA", "en", "WOMEN_WINS"),
    "YourStory": ("https://yourstory.com/feed", "INDIA", "en", "WOMEN_WINS"),
    "India Today Big Story": ("https://www.indiatoday.in/rss/1206614", "INDIA", "en", "WOMEN_WINS"),
    "ABP Live Trending": ("https://www.abplive.com/trending/feed", "INDIA", "en", "WOMEN_WINS"),
    # Beauty, Skincare & Indian Fashion
    "Vogue India": ("https://www.vogue.in/feed/rss", "INDIA", "en", "BEAUTY_FASHION"),
    "ABP Fashion": ("https://www.abplive.com/lifestyle/fashion/feed", "INDIA", "en", "BEAUTY_FASHION"),
    "ABP Lifestyle": ("https://www.abplive.com/lifestyle/feed", "INDIA", "en", "BEAUTY_FASHION"),
    "India Today Leisure": ("https://www.indiatoday.in/rss/1206551", "INDIA", "en", "BEAUTY_FASHION"),
    "IE Lifestyle": ("https://indianexpress.com/section/lifestyle/feed/", "INDIA", "en", "BEAUTY_FASHION"),
    "TOI Lifestyle": ("https://timesofindia.indiatimes.com/rssfeeds/2886704.cms", "INDIA", "en", "BEAUTY_FASHION"),
    "HT Lifestyle": ("https://www.hindustantimes.com/feeds/rss/lifestyle/rssfeed.xml", "INDIA", "en", "BEAUTY_FASHION"),
    "Femina Lifestyle": ("https://www.femina.in/feeds/feeds-lifestyle.xml", "INDIA", "en", "BEAUTY_FASHION"),
    # Big, Regional, Indie & YouTube OTT + Films + Anime
    "Pinkvilla": ("https://www.pinkvilla.com/rss.xml", "INDIA", "en", "OTT_ANIME"),
    "ABP OTT": ("https://www.abplive.com/entertainment/ott/feed", "INDIA", "en", "OTT_ANIME"),
    "India Today Showbuzz": ("https://www.indiatoday.in/rss/1837848", "INDIA", "en", "OTT_ANIME"),
    "Koimoi": ("https://www.koimoi.com/feed", "INDIA", "en", "OTT_ANIME"),
    "Bollywood Hungama News": ("https://www.bollywoodhungama.com/rss/news.xml", "INDIA", "en", "OTT_ANIME"),
    "Bollywood Hungama Reviews": ("https://www.bollywoodhungama.com/rss/movie_reviews.xml", "INDIA", "en", "OTT_ANIME"),
    "IE Entertainment": ("https://indianexpress.com/section/entertainment/feed/", "INDIA", "en", "OTT_ANIME"),
    "TOI Entertainment": ("https://timesofindia.indiatimes.com/rssfeeds/1081479906.cms", "INDIA", "en", "OTT_ANIME"),
    "HT Entertainment": ("https://www.hindustantimes.com/feeds/rss/entertainment/rssfeed.xml", "INDIA", "en", "OTT_ANIME"),
    "Anime News Network": ("https://www.animenewsnetwork.com/all/rss.xml?ann-edition=in", "WORLD", "en", "OTT_ANIME"),
    "YT TVF": ("https://www.youtube.com/feeds/videos.xml?channel_id=UCNJcSUSzUeFm8W9P7UUlSeQ", "INDIA", "en", "OTT_ANIME"),
    "YT FilterCopy": ("https://www.youtube.com/feeds/videos.xml?channel_id=UC7IMq6lLHbptAnSucW1pClA", "INDIA", "en", "OTT_ANIME"),
    "YT Dice Media": ("https://www.youtube.com/feeds/videos.xml?channel_id=UCC89oVFqenaffhBoyqxd6qw", "INDIA", "en", "OTT_ANIME"),
    "YT Muse Asia": ("https://www.youtube.com/feeds/videos.xml?channel_id=UCGbshtvS9t-8CW11W7TooQg", "WORLD", "en", "OTT_ANIME"),
    "YT Ani-One Asia": ("https://www.youtube.com/feeds/videos.xml?channel_id=UC0wNSTMWIL3qaorLx0jie6A", "WORLD", "en", "OTT_ANIME"),
    # Sports & Comebacks
    "ESPNcricinfo India": ("https://www.espncricinfo.com/rss/content/story/feeds/6.xml", "INDIA", "en", "SPORTS"),
    "India Today Sports": ("https://www.indiatoday.in/rss/1206550", "INDIA", "en", "SPORTS"),
    "ABP Sports": ("https://www.abplive.com/sports/feed", "INDIA", "en", "SPORTS"),
    "LiveMint Sports": ("https://www.livemint.com/rss/sports", "INDIA", "en", "SPORTS"),
    "IE Sports": ("https://indianexpress.com/section/sports/feed/", "INDIA", "en", "SPORTS"),
    "TOI Sports": ("https://timesofindia.indiatimes.com/rssfeeds/4719148.cms", "INDIA", "en", "SPORTS"),
    "The Bridge Sports": ("https://thebridge.in/feed", "INDIA", "en", "SPORTS"),
    "Khel Now": ("https://khelnow.com/feed", "INDIA", "en", "SPORTS"),
    # New Indian Travel & Food Destinations
    "ABP Travel": ("https://www.abplive.com/lifestyle/travel/feed", "INDIA", "en", "TRAVEL"),
    "ABP Food": ("https://www.abplive.com/lifestyle/food/feed", "INDIA", "en", "TRAVEL"),
    "HT Travel": ("https://www.hindustantimes.com/feeds/rss/lifestyle/travel/rssfeed.xml", "INDIA", "en", "TRAVEL"),
    "TOI Travel": ("https://timesofindia.indiatimes.com/rssfeeds/3942693.cms", "INDIA", "en", "TRAVEL"),
}

# Sites without official public RSS feeds (ONLY scraped on MORNING / EVENING hard-news runs)
# Format: "Source Name": (url, region, lang_code, min_chars)
HTML_SCRAPE_SOURCES = {
    "Sangbad Pratidin": (
        "https://www.sangbadpratidin.in/bengal/",
        "WEST_BENGAL",
        "bn",
        18,
    ),
    "Ei Samay": (
        "https://eisamay.com/west-bengal-news",
        "WEST_BENGAL",
        "bn",
        18,
    ),
    "Dainik Jagran": (
        "https://www.jagran.com/news/national-news-hindi.html",
        "INDIA",
        "hi",
        20,
    ),
    "Eenadu": (
        "https://www.eenadu.net/latest-news",
        "INDIA",
        "te",
        18,
    ),
    "Punjab Kesari": (
        "https://www.punjabkesari.in/national",
        "INDIA",
        "hi",
        20,
    ),
    "Sakal": (
        "https://www.esakal.com/desh",
        "INDIA",
        "mr",
        18,
    ),
    "Yomiuri Shimbun": (
        "https://www.yomiuri.co.jp/national/",
        "WORLD",
        "ja",
        14,
    ),
    "Peoples Daily": (
        "http://world.people.com.cn/",
        "WORLD",
        "zh",
        12,
    ),
    "Al-Ahram": (
        "https://gate.ahram.org.eg/",
        "WORLD",
        "ar",
        16,
    ),
}

NAV_NOISE_WORDS = {
    "home", "national", "international", "business", "entertainment",
    "sports", "crime", "legal", "health & science", "press releases",
    "fact check", "pti special", "login", "subscribe", "bhasha/भाषा",
    "disabled", "prefer pti on google", "privacy policy", "terms of use",
    "advertise with us", "contact us", "about us", "epaper", "e-paper",
    "sign in", "register", "cookie policy",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml, text/html;q=0.9, */*;q=0.8",
}


def get_current_edition(override: str = "") -> str:
  """
  4 Daily Editions (6-hour blocks in IST):
    MORNING   : 06:00 - 11:59
    AFTERNOON : 12:00 - 17:59
    EVENING   : 18:00 - 23:59
    NIGHTLY   : 00:00 - 05:59
  """
  now_ist = datetime.now(IST)
  date_str = now_ist.strftime("%Y-%m-%d")
  valid_slots = ("MORNING", "AFTERNOON", "EVENING", "NIGHTLY")
  if override and override.strip().upper() in valid_slots:
    slot = override.strip().upper()
  else:
    hr = now_ist.hour
    if 6 <= hr < 12:
      slot = "MORNING"
    elif 12 <= hr < 18:
      slot = "AFTERNOON"
    elif 18 <= hr < 24:
      slot = "EVENING"
    else:
      slot = "NIGHTLY"
  return f"{date_str}_{slot}"


def init_db(db_path: str = DB_PATH) -> sqlite3.Connection:
  conn = sqlite3.connect(db_path)
  conn.execute("""
        CREATE TABLE IF NOT EXISTS articles (
            article_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            region TEXT NOT NULL DEFAULT 'INDIA',
            lang TEXT NOT NULL DEFAULT 'en',
            title TEXT NOT NULL,
            summary TEXT,
            url TEXT UNIQUE,
            published_at TEXT,
            fetched_at TEXT NOT NULL,
            processed INTEGER DEFAULT 0,
            edition_id TEXT DEFAULT '',
            used_as TEXT DEFAULT '',
            aired_at TEXT DEFAULT ''
        )
    """)
  existing_cols = {
      row[1] for row in conn.execute("PRAGMA table_info(articles)").fetchall()
  }
  for col_name, col_def in [
      ("region", "TEXT NOT NULL DEFAULT 'INDIA'"),
      ("lang", "TEXT NOT NULL DEFAULT 'en'"),
      ("bucket", "TEXT NOT NULL DEFAULT 'NEWS'"),
      ("edition_id", "TEXT DEFAULT ''"),
      ("used_as", "TEXT DEFAULT ''"),
      ("aired_at", "TEXT DEFAULT ''"),
  ]:
    if col_name not in existing_cols:
      conn.execute(f"ALTER TABLE articles ADD COLUMN {col_name} {col_def}")
  conn.commit()
  return conn


def make_id(url: str, title: str) -> str:
  raw = (url.strip() or title.strip()).encode("utf-8")
  return hashlib.sha256(raw).hexdigest()[:16]


def clean_text(text: str) -> str:
  if not text:
    return ""
  stripped = text.strip()
  if stripped.startswith(("http://", "https://")) and " " not in stripped:
    return ""
  if "<" not in stripped and "&" not in stripped:
    return re.sub(r"\s+", " ", stripped).strip()
  soup = BeautifulSoup(stripped, "html.parser")
  return re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()


def parse_single_rss(
    source_name: str,
    feed_url: str,
    region: str,
    lang: str,
    bucket: str = "NEWS",
    max_age_hours: float = 24.0,
) -> list[dict]:
  now_iso = datetime.now(timezone.utc).isoformat()
  items = []
  try:
    resp = requests.get(feed_url, headers=HEADERS, timeout=14)
    resp.raise_for_status()
    feed = feedparser.parse(resp.content)
  except Exception:
    try:
      feed = feedparser.parse(feed_url)
    except Exception as exc:
      print(f"[RSS Warning] {source_name} failed: {exc}")
      return []

  now_utc = datetime.now(timezone.utc)
  for entry in feed.entries[:35]:
    title = clean_text(entry.get("title", ""))
    url = entry.get("link", "").strip()
    summary = clean_text(
        entry.get("summary", "") or entry.get("description", "")
    )
    if not title or not url or len(title) < 10:
      continue

    pub_dt = parse_rss_entry_dt(entry)
    if pub_dt is not None:
      age_hours = (now_utc - pub_dt).total_seconds() / 3600.0
      if age_hours > max_age_hours:
        continue
      published = pub_dt.isoformat()
    else:
      published = now_iso

    items.append({
        "article_id": make_id(url, title),
        "source": source_name,
        "region": region,
        "lang": lang,
        "bucket": bucket,
        "title": title,
        "summary": summary[:600],
        "url": url,
        "published_at": published,
        "fetched_at": now_iso,
    })
  return items


def fetch_jikan_airing_anime(limit: int = 12) -> list[dict]:
  """Fetches trending airing anime via AniList GraphQL first (fast/reliable), falling back to Jikan."""
  now_iso = datetime.now(timezone.utc).isoformat()
  out: list[dict] = []
  try:
    q = f"""
    query {{
      Page(page: 1, perPage: {limit}) {{
        media(type: ANIME, sort: TRENDING_DESC, status: RELEASING) {{
          title {{ english romaji }}
          averageScore
          genres
          siteUrl
          description(asHtml: false)
        }}
      }}
    }}
    """
    r = requests.post("https://graphql.anilist.co", json={"query": q}, timeout=10).json()
    for m in (((r.get("data") or {}).get("Page") or {}).get("media") or []):
      t_obj = m.get("title") or {}
      title = clean_text(t_obj.get("english") or t_obj.get("romaji") or "")
      url = str(m.get("siteUrl") or "").strip()
      if not title or not url:
        continue
      sc = round(float(m["averageScore"]) / 10.0, 1) if m.get("averageScore") else "N/A"
      genres = ", ".join((m.get("genres") or [])[:4])
      syn = clean_text(str(m.get("description") or ""))[:420]
      out.append({
          "article_id": make_id(url, title),
          "source": "AniList Trending",
          "region": "WORLD",
          "lang": "en",
          "bucket": "OTT_ANIME",
          "title": f"Anime: {title} (Score {sc}/10 | {genres})",
          "summary": syn,
          "url": url,
          "published_at": now_iso,
          "fetched_at": now_iso,
      })
  except Exception as exc:
    print(f"[AniList Warning] Primary fetch failed ({str(exc)[:60]}); falling back to Jikan...", flush=True)

  if not out:
    try:
      resp = requests.get(
          f"https://api.jikan.moe/v4/top/anime?filter=airing&limit={limit}",
          headers={"User-Agent": HEADERS["User-Agent"]},
          timeout=6,
      ).json()
      for item in resp.get("data") or []:
        title = clean_text(item.get("title_english") or item.get("title") or "")
        url = str(item.get("url") or "").strip()
        if not title or not url:
          continue
        score = item.get("score") or "N/A"
        genres = ", ".join(g.get("name", "") for g in (item.get("genres") or [])[:4])
        syn = clean_text(str(item.get("synopsis") or ""))[:420]
        out.append({
            "article_id": make_id(url, title),
            "source": "MyAnimeList Airing",
            "region": "WORLD",
            "lang": "en",
            "bucket": "OTT_ANIME",
            "title": f"Anime: {title} (MAL {score}/10 | {genres})",
            "summary": syn,
            "url": url,
            "published_at": now_iso,
            "fetched_at": now_iso,
        })
    except Exception as exc2:
      print(f"[Jikan Warning] Fallback skipped: {str(exc2)[:60]}")
  return out


def fetch_reddit_community_feeds(wanted_buckets: set[str] | None = None) -> list[dict]:
  """Pulls weekly top Indian community posts via fast Reddit Atom/RSS feeds (scoped to active show buckets)."""
  subreddits = [
      ("r/IndianSkincareAddicts", "INDIA", "BEAUTY_FASHION"),
      ("r/IndianFashionAddicts", "INDIA", "BEAUTY_FASHION"),
      ("r/IndianOTTbestof", "INDIA", "OTT_ANIME"),
      ("r/AnimeMirchi", "INDIA", "OTT_ANIME"),
      ("r/IndianSports", "INDIA", "SPORTS"),
      ("r/SoloTravel_India", "INDIA", "TRAVEL"),
  ]
  if wanted_buckets:
    subreddits = [s for s in subreddits if s[2] in wanted_buckets]

  now_iso = datetime.now(timezone.utc).isoformat()
  out: list[dict] = []
  r_headers = {"User-Agent": "Mozilla/5.0 (compatible; AINewsroomRSS/2.0)"}
  for sub, region, bucket in subreddits:
    try:
      resp = requests.get(
          f"https://www.reddit.com/{sub}/top/.rss?t=week",
          headers=r_headers,
          timeout=5,
      )
      if resp.status_code != 200:
        continue
      feed = feedparser.parse(resp.content)
      for entry in feed.entries[:8]:
        title = clean_text(entry.get("title", ""))
        url = str(entry.get("link") or "").strip()
        if len(title) < 15 or not url:
          continue
        body = clean_text(entry.get("summary", ""))[:400]
        out.append({
            "article_id": make_id(url, title),
            "source": sub,
            "region": region,
            "lang": "en",
            "bucket": bucket,
            "title": title,
            "summary": body,
            "url": url,
            "published_at": now_iso,
            "fetched_at": now_iso,
        })
    except Exception:
      continue
  return out


def extract_json_headlines(
    payload, base_url: str, source_name: str, region: str, lang: str, min_chars: int, seen: set, out: list
):
  now_iso = datetime.now(timezone.utc).isoformat()

  def walk(node):
    if isinstance(node, dict):
      raw_title = (
          node.get("headline")
          or node.get("title")
          or node.get("storyHeadline")
          or node.get("newsTitle")
      )
      raw_url = (
          node.get("url")
          or node.get("slug")
          or node.get("canonicalUrl")
          or node.get("seoUrl")
          or ""
      )
      raw_desc = (
          node.get("summary")
          or node.get("excerpt")
          or node.get("strapline")
          or node.get("shortDescription")
          or ""
      )
      if isinstance(raw_title, str):
        title = clean_text(raw_title)
        if (
            len(title) >= min_chars
            and title.lower() not in NAV_NOISE_WORDS
            and title not in seen
        ):
          seen.add(title)
          full_url = (
              urljoin(base_url, str(raw_url))
              if raw_url
              else f"{base_url}#{make_id('', title)}"
          )
          out.append({
              "article_id": make_id(full_url, title),
              "source": source_name,
              "region": region,
              "lang": lang,
              "title": title,
              "summary": clean_text(str(raw_desc))[:600] if isinstance(raw_desc, str) else "",
              "url": full_url,
              "published_at": now_iso,
              "fetched_at": now_iso,
          })
      for val in node.values():
        walk(val)
    elif isinstance(node, list):
      for elem in node:
        walk(elem)

  walk(payload)


def scrape_all_html_sources() -> list[dict]:
  """Scrapes all non-RSS newspaper home/section pages using a single shared Playwright browser."""
  from playwright.sync_api import sync_playwright

  now_iso = datetime.now(timezone.utc).isoformat()
  all_scraped: list[dict] = []

  print("[Step 1 | HTML] Launching headless Chromium browser...", flush=True)
  with sync_playwright() as p:
    browser = p.chromium.launch(
        headless=True,
        args=["--disable-blink-features=AutomationControlled"],
    )
    context = browser.new_context(
        user_agent=HEADERS["User-Agent"],
        viewport={"width": 1366, "height": 900},
    )
    page = context.new_page()

    total_html = len(HTML_SCRAPE_SOURCES)
    for h_idx, (source_name, (target_url, region, lang, min_chars)) in enumerate(HTML_SCRAPE_SOURCES.items(), start=1):
      t_site = time.perf_counter()
      print(f"[Step 1 | HTML {h_idx}/{total_html}] Visiting {source_name} ({target_url})...", flush=True)
      seen_titles: set[str] = set()
      source_items: list[dict] = []
      json_payloads = []
      domain = urlparse(target_url).netloc.replace("www.", "")

      def on_response(response):
        try:
          ctype = response.headers.get("content-type", "")
          if "application/json" in ctype and domain in response.url:
            json_payloads.append(response.json())
        except Exception:
          pass

      page.on("response", on_response)
      try:
        page.goto(target_url, wait_until="domcontentloaded", timeout=22000)
        page.wait_for_timeout(1800)
        html = page.content()
      except Exception as exc:
        print(f"[HTML Warning] {source_name} timed out/failed: {exc}")
        page.remove_listener("response", on_response)
        continue

      page.remove_listener("response", on_response)

      # 1. Extract any intercepted JSON API headlines (e.g., PTI / SPA news sites)
      for payload in json_payloads:
        extract_json_headlines(
            payload, target_url, source_name, region, lang, min_chars, seen_titles, source_items
        )

      # 2. Extract headline links from rendered DOM
      soup = BeautifulSoup(html, "html.parser")
      for cand in soup.find_all(["h1", "h2", "h3", "h4", "a"]):
        title = clean_text(cand.get_text())
        if (
            len(title) < min_chars
            or len(title) > 220
            or title.lower() in NAV_NOISE_WORDS
            or title in seen_titles
        ):
          continue
        # For spaced languages (en, hi, bn, mr, etc.) ensure at least 3 words
        if lang not in ("ja", "zh", "ko") and len(title.split()) < 3:
          continue

        a_tag = (
            cand
            if cand.name == "a"
            else (cand.find("a", href=True) or cand.find_parent("a", href=True))
        )
        href = a_tag["href"].strip() if (a_tag and a_tag.get("href")) else ""
        if not href or href.startswith(("javascript:", "mailto:", "tel:", "#")):
          continue

        full_url = urljoin(target_url, href)
        if any(skip in full_url.lower() for skip in ("login", "subscribe", "preferences", "epaper", "/tag/", "/author/")):
          continue

        seen_titles.add(title)
        source_items.append({
            "article_id": make_id(full_url, title),
            "source": source_name,
            "region": region,
            "lang": lang,
            "title": title,
            "summary": "",
            "url": full_url,
            "published_at": now_iso,
            "fetched_at": now_iso,
        })
        if len(source_items) >= 25:
          break

      print(
          f"[Step 1 | HTML {h_idx}/{total_html}] Done: {source_name} -> "
          f"{len(source_items)} headlines ({time.perf_counter() - t_site:.1f}s)",
          flush=True,
      )
      all_scraped.extend(source_items)

    print("[Step 1 | HTML] Closing Chromium browser...", flush=True)
    browser.close()

  return all_scraped


def save_articles(conn: sqlite3.Connection, articles: list[dict]) -> list[dict]:
  newly_inserted = []
  cursor = conn.cursor()
  for item in articles:
    cursor.execute(
        """
            INSERT OR IGNORE INTO articles
            (article_id, source, region, lang, bucket, title, summary, url, published_at, fetched_at, processed)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
        """,
        (
            item["article_id"],
            item["source"],
            item["region"],
            item["lang"],
            item.get("bucket", "NEWS"),
            item["title"],
            item["summary"],
            item["url"],
            item["published_at"],
            item["fetched_at"],
        ),
    )
    if cursor.rowcount == 1:
      newly_inserted.append(item)
  conn.commit()
  return newly_inserted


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


def parse_rss_entry_dt(entry):
  st = entry.get("published_parsed") or entry.get("updated_parsed")
  if st:
    try:
      return datetime(*st[:6], tzinfo=timezone.utc)
    except Exception:
      pass
  return parse_published_dt(entry.get("published", "") or entry.get("updated", ""))


def purge_old_articles(conn: sqlite3.Connection, hours: int = 24, keep_aired_days: int = 7) -> int:
  now_utc = datetime.now(timezone.utc)
  cutoff_unprocessed = (now_utc - timedelta(hours=hours)).isoformat()
  cutoff_aired = (now_utc - timedelta(days=keep_aired_days)).isoformat()
  cur = conn.cursor()

  cutoff_topics = (now_utc - timedelta(hours=72)).isoformat()
  # 1. Delete old UNPROCESSED NEWS (>24h) and topic buckets (>72h), keeping processed=1 rows for 7 days
  cur.execute("DELETE FROM articles WHERE processed = 0 AND bucket = 'NEWS' AND fetched_at < ?", (cutoff_unprocessed,))
  deleted = cur.rowcount
  cur.execute("DELETE FROM articles WHERE processed = 0 AND bucket != 'NEWS' AND fetched_at < ?", (cutoff_topics,))
  deleted += cur.rowcount

  # 2. Delete any UNPROCESSED NEWS rows whose original published_at is already older than 24h
  stale_ids = []
  for aid, pub_str in cur.execute("SELECT article_id, published_at FROM articles WHERE processed = 0 AND bucket = 'NEWS'").fetchall():
    pdt = parse_published_dt(pub_str)
    if pdt and (now_utc - pdt).total_seconds() > hours * 3600.0:
      stale_ids.append(aid)
  if stale_ids:
    ph = ",".join("?" for _ in stale_ids)
    cur.execute(f"DELETE FROM articles WHERE article_id IN ({ph})", stale_ids)
    deleted += cur.rowcount

  # 3. Prune aired history only after 7 days so slow RSS feeds never re-insert aired URLs
  cur.execute(
      "DELETE FROM articles WHERE processed = 1 AND COALESCE(NULLIF(aired_at, ''), fetched_at) < ?",
      (cutoff_aired,),
  )
  conn.commit()
  return deleted


def run_ingestion(edition_slot: str = ""):
  slot_up = (edition_slot or "").strip().upper()
  if slot_up in ("PINK", "PINK_BULLETIN", "AFTERNOON"):
    mode = "PINK_BULLETIN"
  elif slot_up in ("OWLS", "OWLS_BOX", "NIGHTLY"):
    mode = "OWLS_BOX"
  elif slot_up in ("MORNING", "EVENING"):
    mode = "NEWS"
  else:
    hr = datetime.now(IST).hour
    mode = "NEWS" if ((5 <= hr < 12) or (17 <= hr < 21)) else ("PINK_BULLETIN" if 12 <= hr < 17 else "OWLS_BOX")

  conn = init_db()
  purged = purge_old_articles(conn, hours=24)
  if purged:
    print(f"Purged {purged} stale articles older than 24 hours from {DB_PATH}.")
  all_fetched: list[dict] = []

  if mode == "NEWS":
    # Hard-News Editions (MORNING / EVENING): fetch ONLY hard-news RSS + HTML portals (zero wasted topic calls)
    total_rss = len(RSS_FEEDS)
    print(f"[Step 1 | {mode}] Fetching {total_rss} hard-news RSS feeds...", flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
      futures = {
          pool.submit(parse_single_rss, name, url, region, lang): name
          for name, (url, region, lang) in RSS_FEEDS.items()
      }
      done_cnt = 0
      for fut in as_completed(futures):
        done_cnt += 1
        src_name = futures[fut]
        res = fut.result()
        all_fetched.extend(res)
        print(f"[Step 1 | RSS {done_cnt}/{total_rss}] {src_name}: {len(res)} fresh (<24h) items", flush=True)

    print(f"[Step 1 | {mode}] Scraping {len(HTML_SCRAPE_SOURCES)} regional newspaper portals...", flush=True)
    all_fetched.extend(scrape_all_html_sources())
  else:
    # Show Editions (PINK_BULLETIN / OWLS_BOX): fetch ONLY relevant topic buckets + local Kolkata/India English RSS
    wanted_buckets = (
        {"WOMEN_WINS", "BEAUTY_FASHION", "OTT_ANIME"}
        if mode == "PINK_BULLETIN"
        else {"OTT_ANIME", "SPORTS", "TRAVEL", "WOMEN_WINS"}
    )
    scoped_topics = {k: v for k, v in TOPIC_RSS_FEEDS.items() if v[3] in wanted_buckets}
    print(f"[Step 1 | {mode}] Fetching {len(scoped_topics)} show-specific topic feeds ({sorted(wanted_buckets)})...", flush=True)
    with ThreadPoolExecutor(max_workers=10) as t_pool:
      t_futs = {
          t_pool.submit(parse_single_rss, name, url, region, lang, bucket, 72.0): name
          for name, (url, region, lang, bucket) in scoped_topics.items()
      }
      for fut in as_completed(t_futs):
        res = fut.result()
        all_fetched.extend(res)
        print(f"[Step 1 | Topic RSS] {t_futs[fut]}: {len(res)} items", flush=True)

    local_rss = {k: v for k, v in RSS_FEEDS.items() if v[2] == "en" and v[1] in ("WEST_BENGAL", "INDIA")}
    with ThreadPoolExecutor(max_workers=8) as l_pool:
      l_futs = {
          l_pool.submit(parse_single_rss, name, url, region, lang, "NEWS", 24.0): name
          for name, (url, region, lang) in local_rss.items()
      }
      for fut in as_completed(l_futs):
        all_fetched.extend(fut.result())

    jikan_items = fetch_jikan_airing_anime()
    reddit_items = fetch_reddit_community_feeds(wanted_buckets=wanted_buckets)
    print(f"[Step 1 | {mode}] Anime API: {len(jikan_items)} | Community Pulse: {len(reddit_items)}", flush=True)
    all_fetched.extend(jikan_items)
    all_fetched.extend(reddit_items)

  print(f"[Step 1] Saving {len(all_fetched)} fetched articles into {DB_PATH}...", flush=True)
  new_items = save_articles(conn, all_fetched)

  region_counts = {}
  lang_counts = {}
  for item in all_fetched:
    r_key = item["region"]
    l_key = item["lang"]
    region_counts[r_key] = region_counts.get(r_key, 0) + 1
    lang_counts[l_key] = lang_counts.get(l_key, 0) + 1

  print("\nFetched by Region:", region_counts)
  print("Fetched by Language:", lang_counts)
  print(f"New unique stories saved to {DB_PATH}: {len(new_items)}")
  conn.close()
  return new_items


if __name__ == "__main__":
  arg_slot = sys.argv[1] if len(sys.argv) > 1 else ""
  run_ingestion(arg_slot)