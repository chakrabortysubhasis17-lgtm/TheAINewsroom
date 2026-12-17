from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from urllib.parse import quote_plus, urljoin, urlparse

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
        "https://feeds.content.dowjones.io/public/rss/RSSWorldNews",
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
    # --- Priority 1B: Additional West Bengal & Kolkata Dailies (Including Anandabazar Patrika) ---
    "GNews Anandabazar Bengal": (
        "https://news.google.com/rss/search?q=site:anandabazar.com/west-bengal+OR+site:anandabazar.com/kolkata+when:1d&hl=bn&gl=IN&ceid=IN:bn",
        "WEST_BENGAL",
        "bn",
    ),
    "GNews Anandabazar India": (
        "https://news.google.com/rss/search?q=site:anandabazar.com/india+when:1d&hl=bn&gl=IN&ceid=IN:bn",
        "INDIA",
        "bn",
    ),
    "GNews Anandabazar World": (
        "https://news.google.com/rss/search?q=site:anandabazar.com/world+when:1d&hl=bn&gl=IN&ceid=IN:bn",
        "WORLD",
        "bn",
    ),
    "GNews Anandabazar Business & Tech": (
        "https://news.google.com/rss/search?q=site:anandabazar.com/business+OR+site:anandabazar.com/tech+OR+site:anandabazar.com/science+when:1d&hl=bn&gl=IN&ceid=IN:bn",
        "INDIA",
        "bn",
    ),
    "GNews Anandabazar Sports": (
        "https://news.google.com/rss/search?q=site:anandabazar.com/sports+when:1d&hl=bn&gl=IN&ceid=IN:bn",
        "WEST_BENGAL",
        "bn",
    ),
    "The Statesman": (
        "https://www.thestatesman.com/feed",
        "WEST_BENGAL",
        "en",
    ),
    "GNews Kolkata English Dailies": (
        "https://news.google.com/rss/search?q=site:telegraphindia.com+OR+site:millenniumpost.in+OR+site:thestatesman.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "WEST_BENGAL",
        "en",
    ),
    # --- Priority 2B: Additional India National, Business & Regional Dailies (35 Added) ---
    "Economic Times": (
        "https://economictimes.indiatimes.com/rssfeedstopstories.cms",
        "INDIA",
        "en",
    ),
    "Business Standard": (
        "https://www.business-standard.com/rss/home_page_top_stories.rss",
        "INDIA",
        "en",
    ),
    "Financial Express": (
        "https://www.financialexpress.com/feed/",
        "INDIA",
        "en",
    ),
    "Hindu BusinessLine": (
        "https://www.thehindubusinessline.com/feeder/default.rss",
        "INDIA",
        "en",
    ),
    "Deccan Chronicle": (
        "https://www.deccanchronicle.com/rss_feed/",
        "INDIA",
        "en",
    ),
    "Deccan Herald": (
        "https://www.deccanherald.com/rss/national.rss",
        "INDIA",
        "en",
    ),
    "The Tribune": (
        "https://www.tribuneindia.com/rss/feed?catId=42",
        "INDIA",
        "en",
    ),
    "New Indian Express": (
        "https://www.newindianexpress.com/nation/rssfeed/?id=170&getXmlFeed=true",
        "INDIA",
        "en",
    ),
    "GNews India Metro & City Dailies": (
        "https://news.google.com/rss/search?q=site:asianage.com+OR+site:dailypioneer.com+OR+site:mid-day.com+OR+site:freepressjournal.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews India Mirror Network": (
        "https://news.google.com/rss/search?q=site:mumbaimirror.indiatimes.com+OR+site:bangaloremirror.indiatimes.com+OR+site:ahmedabadmirror.com+OR+site:punemirror.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews Jammu & Kashmir Dailies": (
        "https://news.google.com/rss/search?q=site:dailyexcelsior.com+OR+site:greaterkashmir.com+OR+site:risingkashmir.com+OR+site:kashmirtimes.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews South East & Goa Dailies": (
        "https://news.google.com/rss/search?q=site:telanganatoday.com+OR+site:thehansindia.com+OR+site:orissapost.com+OR+site:heraldgoa.in+OR+site:navhindtimes.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews Northeast India Dailies 1": (
        "https://news.google.com/rss/search?q=site:assamtribune.com+OR+site:theshillongtimes.com+OR+site:arunachaltimes.in+OR+site:sikkimexpress.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews Northeast India Dailies 2": (
        "https://news.google.com/rss/search?q=site:nagalandpost.com+OR+site:morungexpress.com+OR+site:ifp.co.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    # --- Priority 3B: United States & Canada (17 Added) ---
    "LA Times": (
        "https://www.latimes.com/world-nation/rss2.0.xml",
        "WORLD",
        "en",
    ),
    "NY Post": (
        "https://nypost.com/news/feed/",
        "WORLD",
        "en",
    ),
    "GNews US National Dailies": (
        "https://news.google.com/rss/search?q=site:usatoday.com+OR+site:chicagotribune.com+OR+site:bostonglobe.com+OR+site:csmonitor.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "WORLD",
        "en",
    ),
    "GNews US Regional Dailies 1": (
        "https://news.google.com/rss/search?q=site:sfchronicle.com+OR+site:seattletimes.com+OR+site:miamiherald.com+OR+site:inquirer.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "WORLD",
        "en",
    ),
    "GNews US Regional Dailies 2": (
        "https://news.google.com/rss/search?q=site:houstonchronicle.com+OR+site:dallasnews.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "WORLD",
        "en",
    ),
    "GNews Canada Major Dailies": (
        "https://news.google.com/rss/search?q=site:theglobeandmail.com+OR+site:thestar.com+OR+site:nationalpost.com+OR+site:montrealgazette.com+OR+site:vancouversun.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "WORLD",
        "en",
    ),
    # --- Priority 3C: United Kingdom & Ireland (11 Added) ---
    "The Independent UK": (
        "https://www.independent.co.uk/news/world/rss",
        "WORLD",
        "en",
    ),
    "Daily Mirror UK": (
        "https://www.mirror.co.uk/news/world-news/?service=rss",
        "WORLD",
        "en",
    ),
    "Daily Express UK": (
        "https://www.express.co.uk/posts/rss/1/uk",
        "WORLD",
        "en",
    ),
    "Evening Standard": (
        "https://www.standard.co.uk/rss",
        "WORLD",
        "en",
    ),
    "Metro UK": (
        "https://metro.co.uk/news/feed/",
        "WORLD",
        "en",
    ),
    "The Irish Times": (
        "https://www.irishtimes.com/arc/outboundfeeds/rss/",
        "WORLD",
        "en",
    ),
    "GNews UK Scotland & Ireland": (
        "https://news.google.com/rss/search?q=site:thetimes.com+OR+site:thesun.co.uk+OR+site:scotsman.com+OR+site:heraldscotland.com+OR+site:independent.ie+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "WORLD",
        "en",
    ),
    # --- Priority 3D: Asia-Pacific & South Asia (18 Added) ---
    "South China Morning Post": (
        "https://www.scmp.com/rss/91/feed",
        "WORLD",
        "en",
    ),
    "The Straits Times": (
        "https://www.straitstimes.com/news/world/rss.xml",
        "WORLD",
        "en",
    ),
    "The Japan Times": (
        "https://www.japantimes.co.jp/feed/",
        "WORLD",
        "en",
    ),
    "Bangkok Post": (
        "https://www.bangkokpost.com/rss/data/topstories.xml",
        "WORLD",
        "en",
    ),
    "The Star Malaysia": (
        "https://www.thestar.com.my/rss/News/Nation",
        "WORLD",
        "en",
    ),
    "Philippine Daily Inquirer": (
        "https://newsinfo.inquirer.net/feed",
        "WORLD",
        "en",
    ),
    "Dawn Pakistan": (
        "https://www.dawn.com/feeds/home",
        "WORLD",
        "en",
    ),
    "The Daily Star Bangladesh": (
        "https://www.thedailystar.net/frontpage/rss.xml",
        "WORLD",
        "en",
    ),
    "GNews East Asia English": (
        "https://news.google.com/rss/search?q=site:asahi.com/ajw+OR+site:mainichi.jp/english+OR+site:koreaherald.com+OR+site:koreatimes.co.kr+OR+site:chinadaily.com.cn+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "WORLD",
        "en",
    ),
    "GNews SE Asia & Taiwan": (
        "https://news.google.com/rss/search?q=site:businesstimes.com.sg+OR+site:taipeitimes.com+OR+site:nst.com.my+OR+site:thejakartapost.com+OR+site:mb.com.ph+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "WORLD",
        "en",
    ),
    # --- Priority 3E: Middle East, Africa, South Asia & Oceania (12 Added) ---
    "Arab News": (
        "https://www.arabnews.com/rss.xml",
        "WORLD",
        "en",
    ),
    "The Jerusalem Post": (
        "https://www.jpost.com/rss/rssfeedsfrontpage.aspx",
        "WORLD",
        "en",
    ),
    "Sydney Morning Herald": (
        "https://www.smh.com.au/rss/world.xml",
        "WORLD",
        "en",
    ),
    "NZ Herald": (
        "https://www.nzherald.co.nz/arc/outboundfeeds/rss/curated/78/?outputType=xml",
        "WORLD",
        "en",
    ),
    "Mail & Guardian SA": (
        "https://mg.co.za/feed/",
        "WORLD",
        "en",
    ),
    "GNews South Asia Neighbors": (
        "https://news.google.com/rss/search?q=site:dailymirror.lk+OR+site:kathmandupost.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "WORLD",
        "en",
    ),
    "GNews Middle East & Africa": (
        "https://news.google.com/rss/search?q=site:gulfnews.com+OR+site:khaleejtimes.com+OR+site:haaretz.com+OR+site:theaustralian.com.au+OR+site:nation.africa+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "WORLD",
        "en",
    ),
}

# Official Government, Statistical Bureau & Central Bank Metric Feeds (bucket='OFFICIAL_METRICS', cached 6h, kept 7d)
# Format: "Agency Name": (url, region, lang_code)
OFFICIAL_METRICS_FEEDS = {
    # --- 1. Global & Supranational Data Feeds (1-7) ---
    "Eurostat EU": ("https://ec.europa.eu/eurostat/api/dissemination/catalogue/rss/en/statistics-update.rss", "WORLD", "en"),
    "BIS Central Banks": ("https://www.bis.org/doclist/rss_all_categories.rss", "WORLD", "en"),
    "UN Economic News": ("https://news.un.org/feed/subscribe/en/news/topic/economic-development/feed/rss.xml", "WORLD", "en"),
    "World Bank Open Data": ("https://news.google.com/rss/search?q=site:data.worldbank.org+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "IMF Press & Data": ("https://www.imf.org/en/News/RSS", "WORLD", "en"),
    "OECD Newsroom": ("https://www.oecd.org/newsroom/index.xml", "WORLD", "en"),
    "WTO Trade News": ("https://www.wto.org/library/rss/latest_news_e.xml", "WORLD", "en"),
    # --- 2. Asia-Pacific (8-39) ---
    "India PIB Official": ("https://pib.gov.in/RssMain.aspx?ModId=6&Lang=1&Regid=3", "INDIA", "en"),
    "India RBI Press": ("https://rbi.org.in/pressreleases_rss.xml", "INDIA", "en"),
    "India SEBI": ("https://www.sebi.gov.in/sebirss.xml", "INDIA", "en"),
    "India MoSPI Data": ("https://news.google.com/rss/search?q=site:mospi.gov.in+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en"),
    "India DD News PIB Fact Check": ("https://ddnews.gov.in/en/tag/pib-fact-check/feed/", "INDIA", "en"),
    "India PRS Legislative": ("https://prsindia.org/feed", "INDIA", "en"),
    "Japan BOJ": ("https://www.boj.or.jp/en/rss/whatsnew.xml", "WORLD", "en"),
    "Japan e-Stat Bureau": ("https://www.stat.go.jp/english/info/news/rss.xml", "WORLD", "en"),
    "China NBS Stats": ("https://news.google.com/rss/search?q=site:stats.gov.cn/english+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "China PBOC": ("https://news.google.com/rss/search?q=site:pbc.gov.cn/en+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "South Korea KOSTAT": ("https://kostat.go.kr/board.es?mid=a20108010000&bid=11747&act=rss", "WORLD", "en"),
    "South Korea BOK": ("https://news.google.com/rss/search?q=site:bok.or.kr/eng+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Australia ABS": ("https://www.abs.gov.au/rss.xml", "WORLD", "en"),
    "Australia RBA": ("https://www.rba.gov.au/rss/rss-cb-media-releases.xml", "WORLD", "en"),
    "New Zealand Stats NZ": ("https://news.google.com/rss/search?q=site:stats.govt.nz+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "New Zealand RBNZ": ("https://www.rbnz.govt.nz/feeds/news", "WORLD", "en"),
    "Singapore SingStat": ("https://news.google.com/rss/search?q=site:singstat.gov.sg+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Singapore MAS": ("https://www.mas.gov.sg/rss/news", "WORLD", "en"),
    "Indonesia Bank Indonesia": ("https://www.bi.go.id/en/rss/Pages/Berita.aspx", "WORLD", "en"),
    "Indonesia BPS Stats": ("https://news.google.com/rss/search?q=site:bps.go.id+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Malaysia DOSM": ("https://news.google.com/rss/search?q=site:dosm.gov.my+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Malaysia BNM": ("https://www.bnm.gov.my/rss/press-releases", "WORLD", "en"),
    "Thailand BOT": ("https://news.google.com/rss/search?q=site:bot.or.th/en+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Philippines PSA": ("https://psa.gov.ph/rss.xml", "WORLD", "en"),
    "Philippines BSP": ("https://www.bsp.gov.ph/SitePages/RSS.aspx", "WORLD", "en"),
    "Vietnam GSO": ("https://news.google.com/rss/search?q=site:gso.gov.vn/en+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Bangladesh BBS": ("https://news.google.com/rss/search?q=site:bbs.gov.bd+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Bangladesh Bank": ("https://news.google.com/rss/search?q=site:bb.org.bd+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Pakistan PBS": ("https://news.google.com/rss/search?q=site:pbs.gov.pk+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Pakistan SBP": ("https://www.sbp.org.pk/rss/press.xml", "WORLD", "en"),
    "Sri Lanka DCS": ("https://news.google.com/rss/search?q=site:statistics.gov.lk+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Sri Lanka CBSL": ("https://www.cbsl.gov.lk/en/rss/press-releases", "WORLD", "en"),
    # --- 3. North & South America (40-56) ---
    "US BLS Labor Stats": ("https://www.bls.gov/feed/bls_latest.rss", "WORLD", "en"),
    "US Federal Reserve": ("https://www.federalreserve.gov/feeds/press_all.xml", "WORLD", "en"),
    "US GovInfo Federal Register": ("https://www.govinfo.gov/rss/fr.xml", "WORLD", "en"),
    "US Census Economic Indicators": ("https://www.census.gov/economic-indicators/indicator.xml", "WORLD", "en"),
    "US BEA Economic Analysis": ("https://apps.bea.gov/rss/rss.xml", "WORLD", "en"),
    "Canada StatCan Daily": ("https://www150.statcan.gc.ca/n1/dai-quo/ssi/homepage-eng.xml", "WORLD", "en"),
    "Canada Bank of Canada": ("https://www.bankofcanada.ca/content_type/press-releases/feed/", "WORLD", "en"),
    "Brazil BCB Central Bank": ("https://www.bcb.gov.br/api/feed/sitebcb/sitefeeds/noticias?idioma=en", "WORLD", "en"),
    "Brazil IBGE": ("https://news.google.com/rss/search?q=site:ibge.gov.br+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Mexico INEGI": ("https://news.google.com/rss/search?q=site:inegi.org.mx+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Mexico Banxico": ("https://www.banxico.org.mx/rsscb/rss?BMXC_canal=pagos&BMXC_idioma=en", "WORLD", "en"),
    "Argentina INDEC": ("https://news.google.com/rss/search?q=site:indec.gob.ar+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Argentina BCRA": ("https://news.google.com/rss/search?q=site:bcra.gob.ar+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Chile Central Bank": ("https://www.bcentral.cl/en/rss", "WORLD", "en"),
    "Chile INE": ("https://news.google.com/rss/search?q=site:ine.gob.cl+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Colombia DANE": ("https://news.google.com/rss/search?q=site:dane.gov.co+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Peru INEI": ("https://news.google.com/rss/search?q=site:gob.pe/inei+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    # --- 4. Europe (57-86) ---
    "UK ONS Statistics": ("https://www.gov.uk/search/research-and-statistics.atom?content_store_document_type=statistics_published&organisations%5B%5D=office-for-national-statistics", "WORLD", "en"),
    "UK Bank of England": ("https://www.bankofengland.co.uk/rss/news", "WORLD", "en"),
    "Eurozone ECB": ("https://www.ecb.europa.eu/rss/press.html", "WORLD", "en"),
    "Germany Destatis": ("https://www.destatis.de/SiteGlobals/Functions/RSSFeed/EN/RSSNewsfeed/RSSNewsfeed.xml", "WORLD", "en"),
    "Germany Bundesbank": ("https://www.bundesbank.de/service/rss/en/633276/feed.rss", "WORLD", "en"),
    "France INSEE": ("https://www.insee.fr/en/flux/2", "WORLD", "en"),
    "France Banque de France": ("https://www.banque-france.fr/en/rss.xml", "WORLD", "en"),
    "Italy ISTAT": ("https://www.istat.it/en/feed/", "WORLD", "en"),
    "Italy Banca d'Italia": ("https://www.bancaditalia.it/util/rss/index.html?rss_id=comunicati&lingua=en", "WORLD", "en"),
    "Spain INE": ("https://www.ine.es/en/rss/noticias_en.xml", "WORLD", "en"),
    "Spain Banco de Espana": ("https://www.bde.es/wbe/en/inicio/rss/", "WORLD", "en"),
    "Netherlands CBS": ("https://www.cbs.nl/en-gb/rss", "WORLD", "en"),
    "Switzerland FSO": ("https://www.bfs.admin.ch/bfs/en/home.rss.xml", "WORLD", "en"),
    "Switzerland SNB": ("https://www.snb.ch/en/rss/press", "WORLD", "en"),
    "Sweden SCB": ("https://news.google.com/rss/search?q=site:scb.se/en+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Sweden Riksbank": ("https://www.riksbank.se/en-gb/rss/press-releases/", "WORLD", "en"),
    "Norway SSB": ("https://news.google.com/rss/search?q=site:ssb.no/en+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Norway Norges Bank": ("https://www.norges-bank.no/en/rss/news/", "WORLD", "en"),
    "Denmark Stats Denmark": ("https://news.google.com/rss/search?q=site:dst.dk/en+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Finland Stats Finland": ("https://news.google.com/rss/search?q=site:stat.fi+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Ireland CSO": ("https://news.google.com/rss/search?q=site:cso.ie+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Austria Stats Austria": ("https://news.google.com/rss/search?q=site:statistik.at/en+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Belgium Statbel": ("https://news.google.com/rss/search?q=site:statbel.fgov.be/en+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Poland GUS": ("https://stat.gov.pl/en/rss/", "WORLD", "en"),
    "Portugal INE": ("https://news.google.com/rss/search?q=site:ine.pt+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Greece ELSTAT": ("https://news.google.com/rss/search?q=site:statistics.gr/en+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Czech CSO": ("https://news.google.com/rss/search?q=site:csu.gov.cz+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Romania INSSE": ("https://news.google.com/rss/search?q=site:insse.ro+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Hungary KSH": ("https://news.google.com/rss/search?q=site:ksh.hu+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Ukraine SSSU": ("https://news.google.com/rss/search?q=site:ukrstat.gov.ua+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    # --- 5. Middle East & Africa (87-100) ---
    "UAE FCSC": ("https://news.google.com/rss/search?q=site:fcsc.gov.ae+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "UAE Central Bank": ("https://news.google.com/rss/search?q=site:centralbank.ae+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Saudi GASTAT": ("https://news.google.com/rss/search?q=site:stats.gov.sa+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Saudi SAMA": ("https://news.google.com/rss/search?q=site:sama.gov.sa+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Qatar NPC": ("https://news.google.com/rss/search?q=site:npc.qa+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Israel CBS": ("https://www.cbs.gov.il/en/Pages/rss.aspx", "WORLD", "en"),
    "Turkey TurkStat": ("https://news.google.com/rss/search?q=site:tuik.gov.tr+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Turkey CBRT": ("https://www.tcmb.gov.tr/wps/wcm/connect/EN/TCMB+EN/Main+Menu/Announcements/Press+Releases/RSS", "WORLD", "en"),
    "South Africa Stats SA": ("https://www.statssa.gov.za/?feed=rss2", "WORLD", "en"),
    "South Africa SARB": ("https://news.google.com/rss/search?q=site:resbank.co.za+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Nigeria NBS": ("https://news.google.com/rss/search?q=site:nigerianstat.gov.ng+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Nigeria CBN": ("https://www.cbn.gov.ng/RSS/rss.xml", "WORLD", "en"),
    "Egypt CAPMAS": ("https://news.google.com/rss/search?q=site:capmas.gov.eg+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
    "Kenya KNBS": ("https://news.google.com/rss/search?q=site:knbs.or.ke+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en"),
}

# Topic-Bucketed Feeds (ONLY fetched when running PINK_BULLETIN or OWLS_BOX — Tripled Coverage)
# Format: "Source Name": (url, region, lang_code, bucket)
TOPIC_RSS_FEEDS = {
    # --- 1. WOMEN_WINS & INSPIRING COMEBACKS (14 Feeds) ---
    "The Better India": ("https://thebetterindia.com/feed/", "INDIA", "en", "WOMEN_WINS"),
    "YourStory": ("https://yourstory.com/feed", "INDIA", "en", "WOMEN_WINS"),
    "ABP Live Trending": ("https://www.abplive.com/trending/feed", "INDIA", "en", "WOMEN_WINS"),
    "SheThePeople": ("https://www.shethepeople.tv/rss", "INDIA", "en", "WOMEN_WINS"),
    "The Hindu Society": ("https://www.thehindu.com/society/feeder/default.rss", "INDIA", "en", "WOMEN_WINS"),
    "IE Trending India": ("https://indianexpress.com/section/trending/trending-in-india/feed/", "INDIA", "en", "WOMEN_WINS"),
    "IE Sunday Eye": ("https://indianexpress.com/section/express-sunday-eye/feed/", "INDIA", "en", "WOMEN_WINS"),
    "News18 Viral": ("https://www.news18.com/commonfeeds/v1/eng/rss/viral.xml", "INDIA", "en", "WOMEN_WINS"),
    "Oneindia Feature": ("https://www.oneindia.com/rss/feeds/feature-fb.xml", "INDIA", "en", "WOMEN_WINS"),
    "NDTV Top Stories": ("https://feeds.feedburner.com/ndtvnews-top-stories", "INDIA", "en", "WOMEN_WINS"),
    "GNews Women Achievers India": ("https://news.google.com/rss/search?q=Indian+woman+achiever+OR+scientist+OR+founder+wins+award+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "WOMEN_WINS"),
    "GNews Bengal Women Wins": ("https://news.google.com/rss/search?q=West+Bengal+OR+Kolkata+woman+achiever+OR+doctor+OR+athlete+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WEST_BENGAL", "en", "WOMEN_WINS"),
    "GNews Inspiring Comebacks": ("https://news.google.com/rss/search?q=India+inspiring+comeback+story+OR+overcomes+injury+OR+odds+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "WOMEN_WINS"),
    "GNews Rural Grassroots Heroes": ("https://news.google.com/rss/search?q=India+grassroots+hero+OR+Padma+OR+rural+innovator+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "WOMEN_WINS"),

    # --- 2. INDIAN & GLOBAL BEAUTY, SKINCARE, SELFIE & FASHION (All 70 Publishers Covered) ---
    # Indian Direct RSS
    "Vogue India": ("https://www.vogue.in/feed/rss", "INDIA", "en", "BEAUTY_FASHION"),
    "Pinkvilla Fashion & Beauty": ("https://news.google.com/rss/search?q=site:pinkvilla.com/fashion+OR+site:pinkvilla.com/lifestyle+when:10d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "BEAUTY_FASHION"),
    "MissMalini": ("https://www.missmalini.com/feed/", "INDIA", "en", "BEAUTY_FASHION"),
    "StyleCraze": ("https://www.stylecraze.com/feed/", "INDIA", "en", "BEAUTY_FASHION"),
    "Homegrown India": ("https://homegrown.co.in/feed", "INDIA", "en", "BEAUTY_FASHION"),
    "ABP Fashion": ("https://www.abplive.com/lifestyle/fashion/feed", "INDIA", "en", "BEAUTY_FASHION"),
    "ABP Lifestyle": ("https://www.abplive.com/lifestyle/feed", "INDIA", "en", "BEAUTY_FASHION"),
    "India Today Leisure": ("https://www.indiatoday.in/rss/1206551", "INDIA", "en", "BEAUTY_FASHION"),
    "IE Lifestyle": ("https://indianexpress.com/section/lifestyle/feed/", "INDIA", "en", "BEAUTY_FASHION"),
    "IE Life Style Sub": ("https://indianexpress.com/section/lifestyle/life-style/feed/", "INDIA", "en", "BEAUTY_FASHION"),
    "TOI Lifestyle": ("https://timesofindia.indiatimes.com/rssfeeds/2886704.cms", "INDIA", "en", "BEAUTY_FASHION"),
    "HT Lifestyle": ("https://www.hindustantimes.com/feeds/rss/lifestyle/rssfeed.xml", "INDIA", "en", "BEAUTY_FASHION"),
    "The Hindu Life & Style": ("https://www.thehindu.com/life-and-style/feeder/default.rss", "INDIA", "en", "BEAUTY_FASHION"),
    "Oneindia Health & Beauty": ("https://www.oneindia.com/rss/feeds/news-health-fb.xml", "INDIA", "en", "BEAUTY_FASHION"),
    "News18 Lifestyle": ("https://www.news18.com/commonfeeds/v1/eng/rss/lifestyle.xml", "INDIA", "en", "BEAUTY_FASHION"),
    # Indian Grouped Site Bundles (Covers all remaining Indian 1–35 sites)
    "GNews Indian Ecomm Beauty Hubs": ("https://news.google.com/rss/search?q=site:nykaa.com+OR+site:nykaafashion.com+OR+site:purplle.com+OR+site:tirabeauty.com+OR+site:myntra.com+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "BEAUTY_FASHION"),
    "GNews Indian Glossy Magazines": ("https://news.google.com/rss/search?q=site:elle.in+OR+site:bazaarindia.in+OR+site:grazia.co.in+OR+site:cosmo.in+OR+site:femina.in+when:10d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "BEAUTY_FASHION"),
    "GNews Indian Women Lifestyle": ("https://news.google.com/rss/search?q=site:thevoiceoffashion.com+OR+site:idiva.com+OR+site:popxo.com+OR+site:hauterrfly.com+OR+site:herzindagi.com+when:10d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "BEAUTY_FASHION"),
    "GNews Indian Beauty & Culture": ("https://news.google.com/rss/search?q=site:bebeautiful.in+OR+site:vervemagazine.in+OR+site:lbb.in+OR+site:manifestmagazine.in+OR+site:fashionlady.in+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "BEAUTY_FASHION"),
    "GNews Indian Bridal & Wedding": ("https://news.google.com/rss/search?q=site:bridestoday.in+OR+site:wedmegood.com+OR+site:weddingsutra.com+OR+site:shaadiwish.com+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "BEAUTY_FASHION"),
    "GNews Indian Beauty Blogs": ("https://news.google.com/rss/search?q=site:cherryontopblog.com+OR+site:vanitynoapologies.com+OR+site:makeupandbeauty.com+OR+site:corallista.com+OR+site:indianbeautyforever.com+when:30d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "BEAUTY_FASHION"),
    "GNews Bollywood Style Watch": ("https://news.google.com/rss/search?q=site:bollywoodhungama.com+fashion+OR+style+OR+beauty+when:10d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "BEAUTY_FASHION"),
    "GNews Anandabazar Lifestyle": ("https://news.google.com/rss/search?q=site:anandabazar.com/lifestyle+when:10d&hl=bn&gl=IN&ceid=IN:bn", "WEST_BENGAL", "bn", "BEAUTY_FASHION"),
    "GNews Bengal Handloom Saree": ("https://news.google.com/rss/search?q=Jamdani+OR+Tant+OR+Kantha+OR+Kolkata+fashion+saree+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WEST_BENGAL", "en", "BEAUTY_FASHION"),
    "GNews Selfie & Pose Guide": ("https://news.google.com/rss/search?q=selfie+lighting+tips+OR+smartphone+portrait+pose+tips+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "BEAUTY_FASHION"),
    "GNews Ayurveda & Kitchen Care": ("https://news.google.com/rss/search?q=Indian+kitchen+remedy+OR+Ayurvedic+hair+skin+wellness+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "BEAUTY_FASHION"),
    # Global Fashion & Beauty Direct RSS (Conde Nast, Hearst & Penske)
    "WWD": ("https://wwd.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Vogue US": ("https://www.vogue.com/feed/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "Vogue UK": ("https://www.vogue.co.uk/feed/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "Allure": ("https://www.allure.com/feed/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "Harper's Bazaar US": ("https://www.harpersbazaar.com/rss/all.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "Elle US": ("https://www.elle.com/rss/all.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "Glamour": ("https://www.glamour.com/feed/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "Cosmopolitan US": ("https://www.cosmopolitan.com/rss/all.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "Vanity Fair Style": ("https://www.vanityfair.com/feed/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "Town & Country": ("https://www.townandcountrymag.com/rss/all.xml", "WORLD", "en", "BEAUTY_FASHION"),
    # Global Fashion & Beauty Grouped Site Bundles (Covers all remaining Global 36–70 sites)
    "GNews Global Fashion Business": ("https://news.google.com/rss/search?q=site:businessoffashion.com+OR+site:glossy.co+OR+site:fashionista.com+OR+site:beautyindependent.com+OR+site:wmagazine.com+when:10d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "BEAUTY_FASHION"),
    "GNews Global Skincare Guides": ("https://news.google.com/rss/search?q=site:byrdie.com+OR+site:refinery29.com+OR+site:intothegloss.com+OR+site:temptalia.com+OR+site:wellandgood.com+when:10d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "BEAUTY_FASHION"),
    "GNews Global Trend & Style": ("https://news.google.com/rss/search?q=site:whowhatwear.com+OR+site:marieclaire.com+OR+site:instyle.com+OR+site:graziadaily.co.uk+OR+site:thezoereport.com+when:10d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "BEAUTY_FASHION"),
    "GNews Global Streetwear Culture": ("https://news.google.com/rss/search?q=site:highsnobiety.com+OR+site:hypebae.com+OR+site:dazeddigital.com+OR+site:i-d.co+OR+site:papermag.com+when:10d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "BEAUTY_FASHION"),
    "GNews Global Beauty Editorial": ("https://news.google.com/rss/search?q=site:repeller.com+OR+site:thecut.com+OR+site:coveteur.com+OR+site:popsugar.com+OR+site:mindbodygreen.com+when:10d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "BEAUTY_FASHION"),
    "GNews Global Beauty Rituals": ("https://news.google.com/rss/search?q=Korean+OR+Japanese+OR+French+skincare+beauty+ritual+glow+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "BEAUTY_FASHION"),

    # --- 3. INDIAN & GLOBAL OTT, STREAMING, CINEMA & ANIME (All 30 OTT Publishers + Anime News) ---
    "OTTplay": ("https://www.ottplay.com/rss", "INDIA", "en", "OTT_ANIME"),
    "Pinkvilla": ("https://www.pinkvilla.com/rss.xml", "INDIA", "en", "OTT_ANIME"),
    "ABP OTT": ("https://www.abplive.com/entertainment/ott/feed", "INDIA", "en", "OTT_ANIME"),
    "India Today Showbuzz": ("https://www.indiatoday.in/rss/1837848", "INDIA", "en", "OTT_ANIME"),
    "Koimoi": ("https://www.koimoi.com/feed", "INDIA", "en", "OTT_ANIME"),
    "Bollywood Hungama News": ("https://www.bollywoodhungama.com/rss/news.xml", "INDIA", "en", "OTT_ANIME"),
    "Bollywood Life": ("https://www.bollywoodlife.com/feed/", "INDIA", "en", "OTT_ANIME"),
    "Filmfare": ("https://www.filmfare.com/feeds/feeds.xml", "INDIA", "en", "OTT_ANIME"),
    "IE Entertainment": ("https://indianexpress.com/section/entertainment/feed/", "INDIA", "en", "OTT_ANIME"),
    "IE Web Series": ("https://indianexpress.com/section/entertainment/web-series/feed/", "INDIA", "en", "OTT_ANIME"),
    "IE Movie Reviews": ("https://indianexpress.com/section/entertainment/movie-review/feed/", "INDIA", "en", "OTT_ANIME"),
    "IE Hollywood Reviews": ("https://indianexpress.com/section/entertainment/hollywood/english-movie-review/feed/", "INDIA", "en", "OTT_ANIME"),
    "IE Kollywood Reviews": ("https://indianexpress.com/section/entertainment/tamil/kollywood-movie-review/feed/", "INDIA", "en", "OTT_ANIME"),
    "IE Mollywood Reviews": ("https://indianexpress.com/section/entertainment/malayalam/mollywood-movie-review/feed/", "INDIA", "en", "OTT_ANIME"),
    "IE Regional Cinema": ("https://indianexpress.com/section/entertainment/regional/feed/", "INDIA", "en", "OTT_ANIME"),
    "IE Tamil Cinema": ("https://indianexpress.com/section/entertainment/tamil/feed/", "INDIA", "en", "OTT_ANIME"),
    "IE Telugu Cinema": ("https://indianexpress.com/section/entertainment/telugu/feed/", "INDIA", "en", "OTT_ANIME"),
    "TOI Entertainment": ("https://timesofindia.indiatimes.com/rssfeeds/1081479906.cms", "INDIA", "en", "OTT_ANIME"),
    "HT Entertainment": ("https://www.hindustantimes.com/feeds/rss/entertainment/rssfeed.xml", "INDIA", "en", "OTT_ANIME"),
    "The Hindu Entertainment": ("https://www.thehindu.com/entertainment/feeder/default.rss", "INDIA", "en", "OTT_ANIME"),
    "NDTV Movies": ("https://feeds.feedburner.com/ndtvmovies-latest", "INDIA", "en", "OTT_ANIME"),
    "News18 Showsha": ("https://www.news18.com/commonfeeds/v1/eng/rss/entertainment.xml", "INDIA", "en", "OTT_ANIME"),
    "Oneindia OTT": ("https://www.oneindia.com/rss/feeds/tag-ott-fb.xml", "INDIA", "en", "OTT_ANIME"),
    "Oneindia Entertainment": ("https://www.oneindia.com/rss/feeds/news-entertainment-fb.xml", "INDIA", "en", "OTT_ANIME"),
    "Variety": ("https://variety.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "Deadline": ("https://deadline.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "Hollywood Reporter Movies": ("https://www.hollywoodreporter.com/c/movies/feed/", "WORLD", "en", "OTT_ANIME"),
    "IndieWire": ("https://www.indiewire.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "Collider": ("https://collider.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "Screen Rant": ("https://screenrant.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "What's on Netflix": ("https://www.whats-on-netflix.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "Decider": ("https://decider.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "TVLine": ("https://tvline.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "Anime News Network": ("https://www.animenewsnetwork.com/all/rss.xml?ann-edition=in", "WORLD", "en", "OTT_ANIME"),
    "Anime Corner": ("https://animecorner.me/feed/", "WORLD", "en", "OTT_ANIME"),
    "Otaku USA Anime": ("https://otakuusamagazine.com/anime/feed/", "WORLD", "en", "OTT_ANIME"),
    "Crunchyroll News": ("https://cr-news-api-service.prd.crunchyrollsvc.com/v1/en-US/rss", "WORLD", "en", "OTT_ANIME"),
    "GNews Indian OTT Critics": ("https://news.google.com/rss/search?q=site:ottplay.com+OR+site:storyboard18.com+OR+site:filmcompanion.in+OR+site:peepingmoon.com+OR+site:filmibeat.com+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "OTT_ANIME"),
    "GNews Bengali Binodon": ("https://news.google.com/rss/search?q=site:anandabazar.com/entertainment+OR+site:sangbadpratidin.in/entertainment+when:10d&hl=bn&gl=IN&ceid=IN:bn", "WEST_BENGAL", "bn", "OTT_ANIME"),
    "GNews Global OTT & Critics": ("https://news.google.com/rss/search?q=site:netflix.com/tudum+OR+site:vulture.com+OR+site:ew.com+OR+site:rottentomatoes.com+OR+site:imdb.com+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "OTT_ANIME"),
    "GNews UK Streaming TV": ("https://news.google.com/rss/search?q=site:digitalspy.com+OR+site:radiotimes.com+streaming+OR+Netflix+OR+review+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "OTT_ANIME"),
    "GNews Bengali OTT Hoichoi": ("https://news.google.com/rss/search?q=Hoichoi+OR+Addatimes+OR+Klikk+Bengali+web+series+film+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WEST_BENGAL", "en", "OTT_ANIME"),
    "GNews India Streaming Drops": ("https://news.google.com/rss/search?q=Netflix+India+OR+Prime+Video+OR+JioHotstar+OR+SonyLIV+ZEE5+web+series+review+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "OTT_ANIME"),
    "GNews Women Led OTT India": ("https://news.google.com/rss/search?q=women-led+Indian+web+series+OR+film+Netflix+Prime+ZEE5+Hoichoi+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "OTT_ANIME"),
    "GNews Ongoing Theatre Film Reviews India": ("https://news.google.com/rss/search?q=movie+review+in+theatres+OR+box+office+India+release+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "OTT_ANIME"),
    "GNews Bengali Theatre Film Reviews": ("https://news.google.com/rss/search?q=Bengali+film+review+OR+Tollywood+movie+release+Kolkata+theatres+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WEST_BENGAL", "en", "OTT_ANIME"),
    "GNews Women Led Cinema Reviews India": ("https://news.google.com/rss/search?q=movie+review+actress+OR+female+lead+Indian+film+theatres+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "OTT_ANIME"),
    "GNews YouTube Web Series": ("https://news.google.com/rss/search?q=TVF+OR+FilterCopy+OR+Dice+Media+OR+Girliyapa+new+series+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "OTT_ANIME"),
    "YT TVF": ("https://www.youtube.com/feeds/videos.xml?channel_id=UCNJcSUSzUeFm8W9P7UUlSeQ", "INDIA", "en", "OTT_ANIME"),
    "YT FilterCopy": ("https://www.youtube.com/feeds/videos.xml?channel_id=UC7IMq6lLHbptAnSucW1pClA", "INDIA", "en", "OTT_ANIME"),
    "YT Dice Media": ("https://www.youtube.com/feeds/videos.xml?channel_id=UCC89oVFqenaffhBoyqxd6qw", "INDIA", "en", "OTT_ANIME"),

    # --- 4. SPORTS & COMEBACKS (19 Feeds) ---
    "ESPNcricinfo India": ("https://www.espncricinfo.com/rss/content/story/feeds/6.xml", "INDIA", "en", "SPORTS"),
    "India Today Sports": ("https://www.indiatoday.in/rss/1206550", "INDIA", "en", "SPORTS"),
    "ABP Sports": ("https://www.abplive.com/sports/feed", "INDIA", "en", "SPORTS"),
    "LiveMint Sports": ("https://www.livemint.com/rss/sports", "INDIA", "en", "SPORTS"),
    "IE Sports": ("https://indianexpress.com/section/sports/feed/", "INDIA", "en", "SPORTS"),
    "IE Cricket": ("https://indianexpress.com/section/sports/cricket/feed/", "INDIA", "en", "SPORTS"),
    "IE Football": ("https://indianexpress.com/section/sports/football/feed/", "INDIA", "en", "SPORTS"),
    "TOI Sports": ("https://timesofindia.indiatimes.com/rssfeeds/4719148.cms", "INDIA", "en", "SPORTS"),
    "The Hindu Sport": ("https://www.thehindu.com/sport/feeder/default.rss", "INDIA", "en", "SPORTS"),
    "News18 Sports": ("https://www.news18.com/commonfeeds/v1/eng/rss/sports.xml", "INDIA", "en", "SPORTS"),
    "Oneindia Sports": ("https://www.oneindia.com/rss/feeds/news-sports-fb.xml", "INDIA", "en", "SPORTS"),
    "Oneindia Cricket": ("https://www.oneindia.com/rss/feeds/news-sports-cricket-fb.xml", "INDIA", "en", "SPORTS"),
    "NDTV Sports": ("https://feeds.feedburner.com/ndtvsports-latest", "INDIA", "en", "SPORTS"),
    "RevSportz": ("https://revsportz.in/feed/", "INDIA", "en", "SPORTS"),
    "India.com Sports": ("https://www.india.com/sports/feed/", "INDIA", "en", "SPORTS"),
    "The Bridge Sports": ("https://thebridge.in/feed", "INDIA", "en", "SPORTS"),
    "Khel Now": ("https://khelnow.com/feed", "INDIA", "en", "SPORTS"),
    "GNews Anandabazar Sports Topic": ("https://news.google.com/rss/search?q=site:anandabazar.com/sports+when:7d&hl=bn&gl=IN&ceid=IN:bn", "WEST_BENGAL", "bn", "SPORTS"),
    "GNews Kolkata Football ISL": ("https://news.google.com/rss/search?q=Mohun+Bagan+OR+East+Bengal+OR+ISL+football+match+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "WEST_BENGAL", "en", "SPORTS"),
    "GNews Chess Hockey F1 India": ("https://news.google.com/rss/search?q=Gukesh+OR+Praggnanandhaa+OR+Indian+hockey+OR+badminton+OR+athletics+OR+F1+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "SPORTS"),

    # --- 5. NEW INDIAN TRAVEL, OFFBEAT ESCAPES & FOOD (14 Feeds) ---
    "ABP Travel": ("https://www.abplive.com/lifestyle/travel/feed", "INDIA", "en", "TRAVEL"),
    "ABP Food": ("https://www.abplive.com/lifestyle/food/feed", "INDIA", "en", "TRAVEL"),
    "HT Travel": ("https://www.hindustantimes.com/feeds/rss/lifestyle/travel/rssfeed.xml", "INDIA", "en", "TRAVEL"),
    "TOI Travel": ("https://timesofindia.indiatimes.com/rssfeeds/3942693.cms", "INDIA", "en", "TRAVEL"),
    "Conde Nast Traveler": ("https://www.cntraveler.com/feed/rss", "WORLD", "en", "TRAVEL"),
    "Inditales India Travel": ("https://www.inditales.com/feed/", "INDIA", "en", "TRAVEL"),
    "Trawell India Blog": ("https://www.trawell.in/blog/feed/", "INDIA", "en", "TRAVEL"),
    "Travel Tales India": ("https://www.traveltalesfromindia.in/feed/", "INDIA", "en", "TRAVEL"),
    "The Travel Curry": ("https://thetravelcurry.com/feed/", "INDIA", "en", "TRAVEL"),
    "GNews Offbeat India Travel": ("https://news.google.com/rss/search?q=offbeat+destination+India+OR+Northeast+India+OR+Himalayas+travel+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "TRAVEL"),
    "GNews Bengal Weekend Trips": ("https://news.google.com/rss/search?q=West+Bengal+OR+Kolkata+weekend+getaway+OR+North+Bengal+OR+Sikkim+OR+Digha+travel+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WEST_BENGAL", "en", "TRAVEL"),
    "GNews CNTraveller Outlook": ("https://news.google.com/rss/search?q=site:cntraveller.in+OR+site:outlooktraveller.com+India+travel+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "TRAVEL"),
    "GNews Indian Winter Treks": ("https://news.google.com/rss/search?q=India+winter+trek+OR+snow+destination+OR+road+trip+2026+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "TRAVEL"),
    "GNews Anandabazar Travel & Food": ("https://news.google.com/rss/search?q=site:anandabazar.com/travel+OR+site:anandabazar.com/recipes+OR+site:anandabazar.com/aamarkolkata+when:14d&hl=bn&gl=IN&ceid=IN:bn", "WEST_BENGAL", "bn", "TRAVEL"),
    "GNews Indian Regional Food": ("https://news.google.com/rss/search?q=Bengali+winter+food+OR+Indian+regional+street+food+travel+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WEST_BENGAL", "en", "TRAVEL"),

    # --- 6. EXPANDED BEAUTY, SKINCARE & HAIRCARE (Missing Direct RSS Feeds) ---
    "Refinery29 Beauty": ("https://www.refinery29.com/beauty/rss.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "Harper's BAZAAR Beauty": ("https://www.harpersbazaar.com/rss/beauty.xml/", "WORLD", "en", "BEAUTY_FASHION"),
    "ELLE Beauty": ("https://www.elle.com/rss/beauty.xml/", "WORLD", "en", "BEAUTY_FASHION"),
    "Cosmopolitan Beauty": ("https://www.cosmopolitan.com/rss/beauty.xml/", "WORLD", "en", "BEAUTY_FASHION"),
    "Byrdie": ("https://www.byrdie.com/feeds/all", "WORLD", "en", "BEAUTY_FASHION"),
    "Into The Gloss": ("https://intothegloss.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Nykaa Beauty Book": ("https://www.nykaa.com/beauty-blog/feed/", "INDIA", "en", "BEAUTY_FASHION"),
    "Marie Claire Beauty": ("https://www.marieclaire.com/feeds/all.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "InStyle Beauty": ("https://www.instyle.com/feeds/all/rss.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "PopSugar Beauty": ("https://www.popsugar.com/beauty/feed", "WORLD", "en", "BEAUTY_FASHION"),
    "Women's Health Beauty": ("https://www.womenshealthmag.com/rss/beauty.xml/", "WORLD", "en", "BEAUTY_FASHION"),
    "Good Housekeeping Beauty": ("https://www.goodhousekeeping.com/rss/beauty.xml/", "WORLD", "en", "BEAUTY_FASHION"),
    "Real Simple Beauty": ("https://www.realsimple.com/feeds/all/rss.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "Coveteur": ("https://coveteur.com/feeds/feed.rss", "WORLD", "en", "BEAUTY_FASHION"),
    "The Cut": ("https://www.thecut.com/rss/index.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "NewBeauty": ("https://www.newbeauty.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Beautiful With Brains": ("https://www.beautifulwithbrains.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Lab Muffin Beauty Science": ("https://labmuffin.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Kind of Stephen": ("https://kindofstephen.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "The Beauty Brains": ("https://thebeautybrains.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Caroline Hirons": ("https://www.carolinehirons.com/feed", "WORLD", "en", "BEAUTY_FASHION"),
    "Fifty Shades of Snail": ("https://fiftyshadesofsnail.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Snow White and the Asian Pear": ("http://www.snowwhiteandtheasianpear.com/feeds/posts/default", "WORLD", "en", "BEAUTY_FASHION"),
    "The Klog Soko Glam": ("https://theklog.co/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Peach & Lily Blog": ("https://www.peachandlily.com/blogs/news.atom", "WORLD", "en", "BEAUTY_FASHION"),
    "Temptalia": ("https://www.temptalia.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Musings of a Muse": ("https://www.musingsofamuse.com/feed", "WORLD", "en", "BEAUTY_FASHION"),
    "Makeup and Beauty Blog": ("https://www.makeupandbeautyblog.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Phyrra": ("https://phyrra.net/feed", "WORLD", "en", "BEAUTY_FASHION"),
    "Ethical Elephant": ("https://ethicalelephant.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Cruelty-Free Kitty": ("https://www.crueltyfreekitty.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Hello Glow": ("https://helloglow.co/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "MindBodyGreen": ("https://www.mindbodygreen.com/rss/feed.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "Well+Good": ("https://www.wellandgood.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Bustle": ("https://www.bustle.com/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "The Zoe Report": ("https://www.thezoereport.com/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "Nylon": ("https://www.nylon.com/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "Teen Vogue": ("https://www.teenvogue.com/feed/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "Seventeen": ("https://www.seventeen.com/rss/all.xml/", "WORLD", "en", "BEAUTY_FASHION"),
    "Grazia UK": ("https://graziadaily.co.uk/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Stylist UK": ("https://www.stylist.co.uk/feed", "WORLD", "en", "BEAUTY_FASHION"),
    "Who What Wear": ("https://www.whowhatwear.com/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "SheerLuxe": ("https://sheerluxe.com/rss.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "Get The Gloss": ("https://www.getthegloss.com/feed", "WORLD", "en", "BEAUTY_FASHION"),
    "British Beauty Blogger": ("https://britishbeautyblogger.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),

    # --- 7. EXPANDED FASHION, COUTURE & GLOBAL STYLE (Missing Direct RSS Feeds) ---
    "Business of Fashion": ("https://www.businessoffashion.com/arc/outboundfeeds/rss/", "WORLD", "en", "BEAUTY_FASHION"),
    "Fashionista": ("https://fashionista.com/.rss/full/", "WORLD", "en", "BEAUTY_FASHION"),
    "Vogue Runway": ("https://www.vogue.com/feed/runway/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "Vogue France": ("https://www.vogue.fr/feed/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "ELLE Fashion": ("https://www.elle.com/rss/fashion.xml/", "WORLD", "en", "BEAUTY_FASHION"),
    "ELLE India Direct": ("https://elle.in/feed/", "INDIA", "en", "BEAUTY_FASHION"),
    "Harper's BAZAAR Fashion": ("https://www.harpersbazaar.com/rss/fashion.xml/", "WORLD", "en", "BEAUTY_FASHION"),
    "Harper's BAZAAR India": ("https://news.google.com/rss/search?q=site:harpersbazaar.in+when:10d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "BEAUTY_FASHION"),
    "W Magazine": ("https://www.wmagazine.com/feed/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "Dazed Digital": ("https://www.dazeddigital.com/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "i-D Magazine": ("https://i-d.co/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Highsnobiety": ("https://www.highsnobiety.com/feeds/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "Hypebeast": ("https://hypebeast.com/feed", "WORLD", "en", "BEAUTY_FASHION"),
    "Hypebae": ("https://hypebae.com/feed", "WORLD", "en", "BEAUTY_FASHION"),
    "Complex Style": ("https://www.complex.com/feeds/channels/style.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "Who What Wear UK": ("https://www.whowhatwear.co.uk/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "The Beauty Look Book": ("https://thebeautylookbook.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "The Fashion Spot": ("https://www.thefashionspot.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "FashionUnited": ("https://fashionunited.com/rss/news.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "FashionNetwork": ("https://ww.fashionnetwork.com/rss/news.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "Drapers Online": ("https://www.drapersonline.com/feed", "WORLD", "en", "BEAUTY_FASHION"),
    "Glossy": ("https://www.glossy.co/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Retail Dive": ("https://www.retaildive.com/feeds/news/", "WORLD", "en", "BEAUTY_FASHION"),
    "Sourcing Journal": ("https://sourcingjournal.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "Fibre2Fashion": ("https://www.fibre2fashion.com/rss/news.xml", "INDIA", "en", "BEAUTY_FASHION"),
    "Apparel Resources": ("https://apparelresources.com/feed/", "INDIA", "en", "BEAUTY_FASHION"),
    "Indian Retailer": ("https://www.indianretailer.com/rss/news.xml", "INDIA", "en", "BEAUTY_FASHION"),
    "PopSugar Fashion": ("https://www.popsugar.com/fashion/feed", "WORLD", "en", "BEAUTY_FASHION"),
    "Refinery29 Fashion": ("https://www.refinery29.com/fashion/rss.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "Marie Claire UK": ("https://www.marieclaire.co.uk/feed", "WORLD", "en", "BEAUTY_FASHION"),
    "InStyle Fashion": ("https://www.instyle.com/feeds/fashion/rss.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "Tatler": ("https://www.tatler.com/feed/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "The Cut Fashion": ("https://www.thecut.com/rss/fashion.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "Paper Magazine": ("https://www.papermag.com/feeds/feed.rss", "WORLD", "en", "BEAUTY_FASHION"),
    "Walk In Wonderland": ("https://walkinwonderland.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "CR Fashion Book": ("https://crfashionbook.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "AnOther Magazine": ("https://www.anothermag.com/feed/rss", "WORLD", "en", "BEAUTY_FASHION"),
    "SHOWstudio": ("https://www.showstudio.com/rss.xml", "WORLD", "en", "BEAUTY_FASHION"),
    "10 Magazine": ("https://10magazine.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "RUSSH Magazine": ("https://www.russh.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),
    "The Good Trade": ("https://www.thegoodtrade.com/feed/", "WORLD", "en", "BEAUTY_FASHION"),

    # --- 8. GLOBAL, INDIAN & BENGALI CUISINES (70 Feeds -> bucket='FOOD' for Owl's Box & Culinary) ---
    "Bong Eats": ("https://www.bongeats.com/feed.xml", "WEST_BENGAL", "en", "FOOD"),
    "Pikturenama": ("https://pikturenama.com/feed/", "WEST_BENGAL", "en", "FOOD"),
    "Banglar Rannaghor": ("https://www.banglarrannaghor.com/feed/", "WEST_BENGAL", "en", "FOOD"),
    "Playful Cooking": ("https://www.playfulcooking.com/feed/", "WEST_BENGAL", "en", "FOOD"),
    "Archana's Kitchen": ("https://www.archanaskitchen.com/feed", "INDIA", "en", "FOOD"),
    "Hebbars Kitchen": ("https://hebbarskitchen.com/feed/", "INDIA", "en", "FOOD"),
    "Veg Recipes of India": ("https://www.vegrecipesofindia.com/feed/", "INDIA", "en", "FOOD"),
    "Swasthi's Recipes": ("https://www.indianhealthyrecipes.com/feed/", "INDIA", "en", "FOOD"),
    "Ministry of Curry": ("https://ministryofcurry.com/feed/", "INDIA", "en", "FOOD"),
    "Cook With Manali": ("https://www.cookwithmanali.com/feed/", "INDIA", "en", "FOOD"),
    "Tea for Turmeric": ("https://www.teaforturmeric.com/feed/", "INDIA", "en", "FOOD"),
    "My Heart Beets": ("https://myheartbeets.com/feed/", "INDIA", "en", "FOOD"),
    "Piping Pot Curry": ("https://pipingpotcurry.com/feed/", "INDIA", "en", "FOOD"),
    "Padhuskitchen": ("https://www.padhuskitchen.com/feed", "INDIA", "en", "FOOD"),
    "Raks Kitchen": ("https://www.rakskitchen.net/feed/", "INDIA", "en", "FOOD"),
    "Kannamma Cooks": ("https://www.kannammacooks.com/feed/", "INDIA", "en", "FOOD"),
    "Saffron Trail": ("https://www.saffrontrail.com/feed/", "INDIA", "en", "FOOD"),
    "Nisha Madhulika": ("https://nishamadhulika.com/feed", "INDIA", "hi", "FOOD"),
    "Tarla Dalal": ("https://www.tarladalal.com/rss/recipes.xml", "INDIA", "en", "FOOD"),
    "Slurrp India": ("https://news.google.com/rss/search?q=site:slurrp.com+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "FOOD"),
    "Bon Appetit": ("https://www.bonappetit.com/feed/rss", "WORLD", "en", "FOOD"),
    "Bon Appetit Healthyish": ("https://www.bonappetit.com/feed/healthyish/rss", "WORLD", "en", "FOOD"),
    "Serious Eats Recipes": ("https://feeds.feedburner.com/seriouseats/recipes", "WORLD", "en", "FOOD"),
    "Serious Eats Main": ("https://feeds.feedburner.com/seriouseats/main", "WORLD", "en", "FOOD"),
    "Eater Global": ("https://www.eater.com/rss/index.xml", "WORLD", "en", "FOOD"),
    "Eater Travel & Dining": ("https://www.eater.com/rss/travel/index.xml", "WORLD", "en", "FOOD"),
    "Food52 Blog": ("https://food52.com/blog.rss", "WORLD", "en", "FOOD"),
    "Food52 Recipes": ("https://food52.com/recipes.rss", "WORLD", "en", "FOOD"),
    "Smitten Kitchen": ("https://smittenkitchen.com/feed/", "WORLD", "en", "FOOD"),
    "Saveur World": ("https://www.saveur.com/feed/", "WORLD", "en", "FOOD"),
    "Saveur Recipes": ("https://www.saveur.com/category/recipes/feed/", "WORLD", "en", "FOOD"),
    "Epicurious": ("https://www.epicurious.com/feed/rss", "WORLD", "en", "FOOD"),
    "NYT Dining & Wine": ("https://rss.nytimes.com/services/xml/rss/nyt/DiningandWine.xml", "WORLD", "en", "FOOD"),
    "The Kitchn": ("https://www.thekitchn.com/main.rss", "WORLD", "en", "FOOD"),
    "Delish": ("https://www.delish.com/rss/all.xml/", "WORLD", "en", "FOOD"),
    "Food & Wine": ("https://www.foodandwine.com/feeds/all/rss.xml", "WORLD", "en", "FOOD"),
    "Tasting Table": ("https://www.tastingtable.com/feed/", "WORLD", "en", "FOOD"),
    "Mashed": ("https://www.mashed.com/feed/", "WORLD", "en", "FOOD"),
    "Simply Recipes": ("https://www.simplyrecipes.com/feeds/all/rss.xml", "WORLD", "en", "FOOD"),
    "Alexandra's Kitchen": ("https://alexandracooks.com/feed/", "WORLD", "en", "FOOD"),
    "BBC Good Food": ("https://www.bbcgoodfood.com/feed", "WORLD", "en", "FOOD"),
    "Delicious Magazine UK": ("https://www.deliciousmagazine.co.uk/feed/", "WORLD", "en", "FOOD"),
    "Olive Magazine": ("https://www.olivemagazine.com/feed/", "WORLD", "en", "FOOD"),
    "Great British Chefs": ("https://www.greatbritishchefs.com/rss", "WORLD", "en", "FOOD"),
    "David Lebovitz French": ("https://www.davidlebovitz.com/feed/", "WORLD", "en", "FOOD"),
    "Chocolate & Zucchini": ("https://cnz.to/feed/", "WORLD", "en", "FOOD"),
    "Just One Cookbook": ("https://www.justonecookbook.com/feed/", "WORLD", "en", "FOOD"),
    "No Recipes Asian": ("https://norecipes.com/feed/", "WORLD", "en", "FOOD"),
    "The Woks of Life": ("https://thewoksoflife.com/feed/", "WORLD", "en", "FOOD"),
    "Omnivore's Cookbook": ("https://omnivorescookbook.com/feed/", "WORLD", "en", "FOOD"),
    "Red House Spice": ("https://redhousespice.com/feed/", "WORLD", "en", "FOOD"),
    "Maangchi Korean": ("https://www.maangchi.com/feed", "WORLD", "en", "FOOD"),
    "Korean Bapsang": ("https://www.koreanbapsang.com/feed/", "WORLD", "en", "FOOD"),
    "My Korean Kitchen": ("https://mykoreankitchen.com/feed/", "WORLD", "en", "FOOD"),
    "Hot Thai Kitchen": ("https://hot-thai-kitchen.com/feed/", "WORLD", "en", "FOOD"),
    "SheSimmers Thai": ("https://shesimmers.com/feed", "WORLD", "en", "FOOD"),
    "Rasa Malaysia": ("https://rasamalaysia.com/feed/", "WORLD", "en", "FOOD"),
    "RecipeTin Eats": ("https://www.recipetineats.com/feed/", "WORLD", "en", "FOOD"),
    "Mexico In My Kitchen": ("https://www.mexicoinmykitchen.com/feed/", "WORLD", "en", "FOOD"),
    "Isabel Eats": ("https://www.isabeleats.com/feed/", "WORLD", "en", "FOOD"),
    "Laylita's Recipes": ("https://www.laylita.com/recipes/feed/", "WORLD", "en", "FOOD"),
    "The Mediterranean Dish": ("https://www.themediterraneandish.com/feed/", "WORLD", "en", "FOOD"),
    "Olive Tomato": ("https://www.olivetomato.com/feed/", "WORLD", "en", "FOOD"),
    "Minimalist Baker": ("https://minimalistbaker.com/feed/", "WORLD", "en", "FOOD"),
    "Love and Lemons": ("https://www.loveandlemons.com/feed/", "WORLD", "en", "FOOD"),
    "Cookie and Kate": ("https://cookieandkate.com/feed/", "WORLD", "en", "FOOD"),
    "Oh She Glows": ("https://ohsheglows.com/feed/", "WORLD", "en", "FOOD"),
    "101 Cookbooks": ("https://www.101cookbooks.com/feed", "WORLD", "en", "FOOD"),
    "King Arthur Baking": ("https://www.kingarthurbaking.com/blog/feed", "WORLD", "en", "FOOD"),
    "Sally's Baking Addiction": ("https://sallysbakingaddiction.com/feed/", "WORLD", "en", "FOOD"),

    # --- 9. EXPANDED WOMEN ACHIEVERS (24 Feeds -> bucket='WOMEN_WINS' for Pink & Owls) ---
    "HerStory by YourStory": ("https://yourstory.com/herstory/feed", "INDIA", "en", "WOMEN_WINS"),
    "The Better India Women": ("https://www.thebetterindia.com/tag/women-achievers/feed/", "INDIA", "en", "WOMEN_WINS"),
    "SheThePeople Direct": ("https://www.shethepeople.tv/feed/", "INDIA", "en", "WOMEN_WINS"),
    "Forbes Women": ("https://www.forbes.com/women/feed/", "WORLD", "en", "WOMEN_WINS"),
    "Entrepreneur Women": ("https://www.entrepreneur.com/topic/women-entrepreneurs.rss", "WORLD", "en", "WOMEN_WINS"),
    "Female Founders Fund": ("https://femalefoundersfund.com/feed/", "WORLD", "en", "WOMEN_WINS"),
    "Female Founders Fund Blog": ("https://blog.femalefoundersfund.com/feed", "WORLD", "en", "WOMEN_WINS"),
    "Ellevest Magazine": ("https://www.ellevest.com/magazine/rss.xml", "WORLD", "en", "WOMEN_WINS"),
    "Create & Cultivate": ("https://www.createcultivate.com/feed/", "WORLD", "en", "WOMEN_WINS"),
    "Girlboss": ("https://www.girlboss.com/feed", "WORLD", "en", "WOMEN_WINS"),
    "Career Contessa": ("https://www.careercontessa.com/feed/", "WORLD", "en", "WOMEN_WINS"),
    "The Everygirl": ("https://theeverygirl.com/feed/", "WORLD", "en", "WOMEN_WINS"),
    "Women's Media Center": ("https://womensmediacenter.com/feed", "WORLD", "en", "WOMEN_WINS"),
    "Fairygodboss": ("https://fairygodboss.com/feed", "WORLD", "en", "WOMEN_WINS"),
    "Catalyst Women": ("https://www.catalyst.org/feed/", "WORLD", "en", "WOMEN_WINS"),
    "Lean In": ("https://leanin.org/feed", "WORLD", "en", "WOMEN_WINS"),
    "UN Women News": ("https://www.unwomen.org/en/rss-feeds/news", "WORLD", "en", "WOMEN_WINS"),
    "Malala Fund": ("https://malala.org/newsroom/rss", "WORLD", "en", "WOMEN_WINS"),
    "Women's Agenda AU": ("https://womensagenda.com.au/feed/", "WORLD", "en", "WOMEN_WINS"),
    "Coralus SheEO": ("https://coralus.world/feed/", "WORLD", "en", "WOMEN_WINS"),
    "Women Who Code": ("https://www.womenwhocode.com/blog/feed", "WORLD", "en", "WOMEN_WINS"),
    "Girls Who Code": ("https://girlswhocode.com/feed", "WORLD", "en", "WOMEN_WINS"),
    "SocialStory by YourStory": ("https://yourstory.com/socialstory/feed", "INDIA", "en", "WOMEN_WINS"),
    "YourStory SMB": ("https://yourstory.com/smbstory/feed", "INDIA", "en", "WOMEN_WINS"),

    # --- 10. GENERAL SUCCESS, FOUNDERS & INSPIRING COMEBACKS (38 Feeds -> bucket='COMEBACKS' for Owl's Box) ---
    "Inc42 India": ("https://inc42.com/feed/", "INDIA", "en", "COMEBACKS"),
    "Entrackr": ("https://entrackr.com/feed/", "INDIA", "en", "COMEBACKS"),
    "VCCircle": ("https://www.vccircle.com/rss", "INDIA", "en", "COMEBACKS"),
    "StartupTalky": ("https://startuptalky.com/feed/", "INDIA", "en", "COMEBACKS"),
    "IndianWeb2": ("https://www.indianweb2.com/feeds/posts/default", "INDIA", "en", "COMEBACKS"),
    "Ketto Impact Stories": ("https://www.ketto.org/blog/feed", "INDIA", "en", "COMEBACKS"),
    "Milaap Stories": ("https://milaap.org/stories/feed", "INDIA", "en", "COMEBACKS"),
    "Forbes Entrepreneurs": ("https://www.forbes.com/entrepreneurs/feed/", "WORLD", "en", "COMEBACKS"),
    "Forbes Leadership": ("https://www.forbes.com/leadership/feed/", "WORLD", "en", "COMEBACKS"),
    "Forbes Small Business": ("https://www.forbes.com/small-business/feed/", "WORLD", "en", "COMEBACKS"),
    "Entrepreneur Latest": ("https://www.entrepreneur.com/latest.rss", "WORLD", "en", "COMEBACKS"),
    "Inc Magazine": ("https://www.inc.com/rss/", "WORLD", "en", "COMEBACKS"),
    "Fast Company": ("https://www.fastcompany.com/latest/rss", "WORLD", "en", "COMEBACKS"),
    "Harvard Business Review": ("http://feeds.hbr.org/harvardbusiness", "WORLD", "en", "COMEBACKS"),
    "MIT Sloan Review": ("https://sloanreview.mit.edu/feed/", "WORLD", "en", "COMEBACKS"),
    "Stanford Social Innovation": ("https://ssir.org/site/rss_2.0", "WORLD", "en", "COMEBACKS"),
    "TechCrunch": ("https://techcrunch.com/feed/", "WORLD", "en", "COMEBACKS"),
    "Sifted Europe": ("https://sifted.eu/feed", "WORLD", "en", "COMEBACKS"),
    "EU-Startups": ("https://www.eu-startups.com/feed/", "WORLD", "en", "COMEBACKS"),
    "Tech in Asia": ("https://www.techinasia.com/feed", "WORLD", "en", "COMEBACKS"),
    "e27 SE Asia": ("https://e27.co/feed/", "WORLD", "en", "COMEBACKS"),
    "Disrupt Africa": ("https://disrupt-africa.com/feed/", "WORLD", "en", "COMEBACKS"),
    "TechCabal Africa": ("https://techcabal.com/feed/", "WORLD", "en", "COMEBACKS"),
    "SmartCompany AU": ("https://www.smartcompany.com.au/feed/", "WORLD", "en", "COMEBACKS"),
    "Foundr Magazine": ("https://foundr.com/feed", "WORLD", "en", "COMEBACKS"),
    "Starter Story": ("https://www.starterstory.com/feed", "WORLD", "en", "COMEBACKS"),
    "Indie Hackers": ("https://www.indiehackers.com/feed.xml", "WORLD", "en", "COMEBACKS"),
    "Mixergy": ("https://mixergy.com/feed/", "WORLD", "en", "COMEBACKS"),
    "NPR How I Built This": ("https://feeds.npr.org/510313/podcast.xml", "WORLD", "en", "COMEBACKS"),
    "Masters of Scale": ("https://rss.art19.com/masters-of-scale", "WORLD", "en", "COMEBACKS"),
    "First Round Review": ("https://review.firstround.com/feed.xml", "WORLD", "en", "COMEBACKS"),
    "Y Combinator Blog": ("https://www.ycombinator.com/blog/rss/", "WORLD", "en", "COMEBACKS"),
    "a16z Blog": ("https://a16z.com/feed/", "WORLD", "en", "COMEBACKS"),
    "Sequoia Capital": ("https://www.sequoiacap.com/feed/", "WORLD", "en", "COMEBACKS"),
    "Good News Network": ("https://www.goodnewsnetwork.org/feed/", "WORLD", "en", "COMEBACKS"),
    "Positive News UK": ("https://www.positive.news/feed/", "WORLD", "en", "COMEBACKS"),
    "Reasons to be Cheerful": ("https://reasonstobecheerful.world/feed/", "WORLD", "en", "COMEBACKS"),
    "Upworthy": ("https://www.upworthy.com/feeds/feed.rss", "WORLD", "en", "COMEBACKS"),
    "Humans of New York": ("https://www.humansofnewyork.com/feed", "WORLD", "en", "COMEBACKS"),

    # --- 11. EXPANDED CINEMA, FILM & OTT REVIEWS (53 Missing Direct Feeds -> bucket='OTT_ANIME') ---
    "Variety Film Reviews": ("https://variety.com/v/film/reviews/feed/", "WORLD", "en", "OTT_ANIME"),
    "Variety TV Reviews": ("https://variety.com/v/tv/reviews/feed/", "WORLD", "en", "OTT_ANIME"),
    "THR Movie Reviews": ("https://www.hollywoodreporter.com/c/movies/movie-reviews/feed/", "WORLD", "en", "OTT_ANIME"),
    "THR TV Reviews": ("https://www.hollywoodreporter.com/c/tv/tv-reviews/feed/", "WORLD", "en", "OTT_ANIME"),
    "IndieWire Movie Criticism": ("https://www.indiewire.com/c/criticism/movies/feed/", "WORLD", "en", "OTT_ANIME"),
    "RogerEbert Reviews": ("https://www.rogerebert.com/reviews/feed", "WORLD", "en", "OTT_ANIME"),
    "Collider Movie Reviews": ("https://collider.com/feed/category/movie-reviews/", "WORLD", "en", "OTT_ANIME"),
    "Collider TV Streaming": ("https://collider.com/feed/category/tv/", "WORLD", "en", "OTT_ANIME"),
    "Screen Daily": ("https://www.screendaily.com/rss", "WORLD", "en", "OTT_ANIME"),
    "Empire Magazine": ("https://www.empireonline.com/rss", "WORLD", "en", "OTT_ANIME"),
    "GamesRadar Total Film": ("https://www.gamesradar.com/feeds/all/", "WORLD", "en", "OTT_ANIME"),
    "BFI Sight & Sound": ("https://www.bfi.org.uk/sight-and-sound/rss", "WORLD", "en", "OTT_ANIME"),
    "Guardian Film Reviews": ("https://www.theguardian.com/film+tone/reviews/rss", "WORLD", "en", "OTT_ANIME"),
    "Guardian TV Streaming": ("https://www.theguardian.com/uk/tv-and-radio/rss", "WORLD", "en", "OTT_ANIME"),
    "NYT Movies": ("https://rss.nytimes.com/services/xml/rss/nyt/Movies.xml", "WORLD", "en", "OTT_ANIME"),
    "New Yorker Culture": ("https://www.newyorker.com/feed/culture", "WORLD", "en", "OTT_ANIME"),
    "Vulture Direct": ("https://www.vulture.com/rss/index.xml", "WORLD", "en", "OTT_ANIME"),
    "The AV Club": ("https://www.avclub.com/rss", "WORLD", "en", "OTT_ANIME"),
    "SlashFilm": ("https://www.slashfilm.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "Screen Rant Movie Reviews": ("https://screenrant.com/feed/category/movie-reviews/", "WORLD", "en", "OTT_ANIME"),
    "CBR Movies & TV": ("https://www.cbr.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "Polygon Entertainment": ("https://www.polygon.com/rss/index.xml", "WORLD", "en", "OTT_ANIME"),
    "IGN Movies": ("https://feeds.feedburner.com/ign/movies-articles", "WORLD", "en", "OTT_ANIME"),
    "Rotten Tomatoes Editorial": ("https://editorial.rottentomatoes.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "Metacritic Features": ("https://www.metacritic.com/rss/features", "WORLD", "en", "OTT_ANIME"),
    "Letterboxd Journal": ("https://letterboxd.com/journal/feed/", "WORLD", "en", "OTT_ANIME"),
    "MUBI Notebook": ("https://mubi.com/en/notebook/posts.rss", "WORLD", "en", "OTT_ANIME"),
    "Criterion Current": ("https://www.criterion.com/current/posts.rss", "WORLD", "en", "OTT_ANIME"),
    "Little White Lies": ("https://lwlies.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "Slant Film": ("https://www.slantmagazine.com/film/feed/", "WORLD", "en", "OTT_ANIME"),
    "Reverse Shot": ("https://reverseshot.org/rss", "WORLD", "en", "OTT_ANIME"),
    "Film Comment": ("https://www.filmcomment.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "Cineaste": ("https://www.cineaste.com/feed", "WORLD", "en", "OTT_ANIME"),
    "Asian Movie Pulse": ("https://asianmoviepulse.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "EasternKicks": ("https://www.easternkicks.com/feed", "WORLD", "en", "OTT_ANIME"),
    "Dramabeans K-Drama": ("https://www.dramabeans.com/feed/", "WORLD", "en", "OTT_ANIME"),
    "Soompi K-Ent": ("https://www.soompi.com/feed", "WORLD", "en", "OTT_ANIME"),
    "Baradwaj Rangan": ("https://baradwajrangan.wordpress.com/feed/", "INDIA", "en", "OTT_ANIME"),
    "The Hindu Cinema Reviews": ("https://www.thehindu.com/entertainment/movies/feeder/default.rss", "INDIA", "en", "OTT_ANIME"),
    "GNews Scroll Reel": ("https://news.google.com/rss/search?q=site:scroll.in/reel+when:10d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "OTT_ANIME"),
    "The Wire Culture": ("https://thewire.in/culture/feed", "INDIA", "en", "OTT_ANIME"),
    "The News Minute Cinema": ("https://www.thenewsminute.com/feed", "INDIA", "en", "OTT_ANIME"),
    "Firstpost Entertainment": ("https://www.firstpost.com/commonfeeds/v1/mfp/rss/entertainment.xml", "INDIA", "en", "OTT_ANIME"),
    "HT Bollywood Reviews": ("https://www.hindustantimes.com/feeds/rss/entertainment/bollywood/rssfeed.xml", "INDIA", "en", "OTT_ANIME"),
    "Bollywood Hungama Reviews": ("https://www.bollywoodhungama.com/rss/movie-reviews.xml", "INDIA", "en", "OTT_ANIME"),
    "Koimoi Reviews": ("https://www.koimoi.com/category/reviews/feed/", "INDIA", "en", "OTT_ANIME"),
    "Binged OTT Reviews": ("https://www.binged.com/feed/", "INDIA", "en", "OTT_ANIME"),
    "High On Films": ("https://www.highonfilms.com/feed/", "INDIA", "en", "OTT_ANIME"),
    "UpperStall": ("https://upperstall.com/feed/", "INDIA", "en", "OTT_ANIME"),
    "Sangbad Pratidin Cinema": ("https://www.sangbadpratidin.in/entertainment/feed/", "WEST_BENGAL", "bn", "OTT_ANIME"),
    "GNews Ei Samay Cinema": ("https://news.google.com/rss/search?q=site:eisamay.com/entertainment+when:10d&hl=bn&gl=IN&ceid=IN:bn", "WEST_BENGAL", "bn", "OTT_ANIME"),
    "Cinema Express": ("https://www.cinemaexpress.com/feed", "INDIA", "en", "OTT_ANIME"),
    "The Quint Entertainment": ("https://www.thequint.com/entertainment/feed", "INDIA", "en", "OTT_ANIME"),
    "News18 Movies OTT": ("https://www.news18.com/commonfeeds/v1/eng/rss/movies.xml", "INDIA", "en", "OTT_ANIME"),
    "DNA Entertainment": ("https://www.dnaindia.com/feeds/entertainment.xml", "INDIA", "en", "OTT_ANIME"),
    "Deccan Herald Entertainment": ("https://www.deccanherald.com/entertainment.rss", "INDIA", "en", "OTT_ANIME"),
    "Mid-Day Entertainment": ("https://www.mid-day.com/Resources/midday/rss/entertainment.xml", "INDIA", "en", "OTT_ANIME"),

    # --- 12. PINK-ONLY LADIES GYM, STRENGTH & WORKOUT TIPS (bucket='WOMEN_FITNESS') ---
    "IE Lifestyle Fitness": ("https://indianexpress.com/section/lifestyle/fitness/feed/", "INDIA", "en", "WOMEN_FITNESS"),
    "HealthifyMe Blog": ("https://www.healthifyme.com/blog/feed/", "INDIA", "en", "WOMEN_FITNESS"),
    "Women's Health All": ("https://www.womenshealthmag.com/rss/all.xml", "WORLD", "en", "WOMEN_FITNESS"),
    "PopSugar Fitness": ("https://www.popsugar.com/fitness/feed", "WORLD", "en", "WOMEN_FITNESS"),
    "Girls Gone Strong": ("https://www.girlsgonestrong.com/feed/", "WORLD", "en", "WOMEN_FITNESS"),
    "Love Sweat Fitness": ("https://lovesweatfitness.com/blogs/news.atom", "WORLD", "en", "WOMEN_FITNESS"),
    "MyFitnessPal Blog": ("https://blog.myfitnesspal.com/feed/", "WORLD", "en", "WOMEN_FITNESS"),
    "Born Fitness": ("https://www.bornfitness.com/feed/", "WORLD", "en", "WOMEN_FITNESS"),
    "BODi Fitness Blog": ("https://www.bodi.com/blog/feed/", "WORLD", "en", "WOMEN_FITNESS"),
    "Yoga Journal": ("https://www.yogajournal.com/feed/", "WORLD", "en", "WOMEN_FITNESS"),
    "Nerd Fitness": ("https://www.nerdfitness.com/feed/", "WORLD", "en", "WOMEN_FITNESS"),
    "GNews HealthShots Fitness": ("https://news.google.com/rss/search?q=site:healthshots.com/fitness+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "WOMEN_FITNESS"),
    "GNews Shape & Self Fitness": ("https://news.google.com/rss/search?q=site:shape.com/fitness+OR+site:self.com/fitness+OR+site:verywellfit.com+workout+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "WOMEN_FITNESS"),
    "GNews Indian Women Gym Tips": ("https://news.google.com/rss/search?q=Indian+women+gym+workout+OR+strength+training+OR+posture+tips+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "WOMEN_FITNESS"),
    "GNews TOI & HT Women Fitness": ("https://news.google.com/rss/search?q=site:timesofindia.indiatimes.com/life-style/health-fitness+OR+site:hindustantimes.com/lifestyle/health+workout+women+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "WOMEN_FITNESS"),
    "GNews Bengal Women Fitness": ("https://news.google.com/rss/search?q=site:anandabazar.com/lifestyle+OR+site:eisamay.com/lifestyle+fitness+OR+yoga+OR+gym+when:14d&hl=bn&gl=IN&ceid=IN:bn", "WEST_BENGAL", "bn", "WOMEN_FITNESS"),

    # --- 13. PINK-ONLY HEALTHY EATING HABITS & INDIAN NUTRITION (bucket='WOMEN_NUTRITION') ---
    "IE Lifestyle Health": ("https://indianexpress.com/section/lifestyle/health/feed/", "INDIA", "en", "WOMEN_NUTRITION"),
    "TOI Health & Diet": ("https://timesofindia.indiatimes.com/rssfeeds/3908999.cms", "INDIA", "en", "WOMEN_NUTRITION"),
    "The Hindu Health": ("https://www.thehindu.com/sci-tech/health/feeder/default.rss", "INDIA", "en", "WOMEN_NUTRITION"),
    "ABP Lifestyle Health": ("https://www.abplive.com/lifestyle/health/feed", "INDIA", "en", "WOMEN_NUTRITION"),
    "NDTV Food & Diet": ("https://feeds.feedburner.com/ndtvcooks-latest", "INDIA", "en", "WOMEN_NUTRITION"),
    "EatingWell": ("https://feeds-api.dotdashmeredith.com/v1/rss/google/dcbd6d38-4ab3-42e8-a5f6-37a8a48ceb94", "WORLD", "en", "WOMEN_NUTRITION"),
    "Precision Nutrition": ("https://www.precisionnutrition.com/feed", "WORLD", "en", "WOMEN_NUTRITION"),
    "NutritionFacts": ("https://nutritionfacts.org/feed/", "WORLD", "en", "WOMEN_NUTRITION"),
    "Eat This Not That": ("https://www.eatthis.com/feed/", "WORLD", "en", "WOMEN_NUTRITION"),
    "Nutrition.gov": ("https://www.nutrition.gov/rss.xml", "WORLD", "en", "WOMEN_NUTRITION"),
    "GNews HealthShots Eating": ("https://news.google.com/rss/search?q=site:healthshots.com/healthy-eating+OR+site:healthshots.com/preventive-care+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "WOMEN_NUTRITION"),
    "GNews OnlyMyHealth Diet": ("https://news.google.com/rss/search?q=site:onlymyhealth.com+OR+site:thehealthsite.com+nutrition+OR+eating+habits+OR+diet+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "WOMEN_NUTRITION"),
    "GNews Indian Dietitian Tips": ("https://news.google.com/rss/search?q=Indian+dietitian+OR+nutritionist+healthy+eating+habits+women+protein+iron+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "WOMEN_NUTRITION"),
    "GNews Bengali Healthy Diet": ("https://news.google.com/rss/search?q=Bengali+diet+OR+Kolkata+nutritionist+healthy+eating+dal+rice+protein+when:30d&hl=en-IN&gl=IN&ceid=IN:en", "WEST_BENGAL", "en", "WOMEN_NUTRITION"),
    "GNews Shape & Harvard Nutrition": ("https://news.google.com/rss/search?q=site:shape.com/healthy-eating+OR+site:verywellfit.com+OR+site:nutritionsource.hsph.harvard.edu+eating+habits+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "WOMEN_NUTRITION"),

    # --- 14. PINK-ONLY RANDOMIZED SUB-TOPIC FEEDS (Eyeliner, Hairstyles, Blouse Cuts, Mehendi & Grooming) ---
    "GNews Eyeliner & Kajal Hacks": ("https://news.google.com/rss/search?q=eyeliner+hacks+OR+kajal+eye+makeup+tips+Indian+eyes+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "BEAUTY_FASHION"),
    "GNews Indian Hairstyles & Haircare": ("https://news.google.com/rss/search?q=Indian+hairstyle+ideas+saree+kurti+OR+frizz+hair+care+home+remedy+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "BEAUTY_FASHION"),
    "GNews Blouse & Saree Drape Designs": ("https://news.google.com/rss/search?q=saree+blouse+neck+design+OR+saree+draping+hack+OR+kantha+stitch+kurti+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "BEAUTY_FASHION"),
    "GNews Mehendi Nail & Grooming": ("https://news.google.com/rss/search?q=minimal+mehendi+design+OR+nail+care+tips+OR+personal+grooming+habits+women+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "BEAUTY_FASHION"),
    "GNews Women Sleep & Stress Reset": ("https://news.google.com/rss/search?q=women+stress+relief+OR+better+sleep+habits+home+mobility+stretches+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "WOMEN_FITNESS"),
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
  valid_slots = ("MORNING", "AFTERNOON", "PINK_BULLETIN", "EVENING", "NIGHTLY", "OWLS_BOX")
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


def _gnews_domain_fallback(
    source_name: str, feed_url: str, region: str, lang: str, bucket: str, max_age_hours: float
) -> list[dict]:
  """Rescues 0-result / Cloudflare-blocked direct RSS feeds via a fast Google News site:<domain> lookup."""
  dom = urlparse(feed_url).netloc.lower().replace("www.", "")
  skip_hosts = ("news.google.com", "youtube.com", "feeds.feedburner.com", "feeds.bbci.co.uk", "feeds.npr.org", "feeds.a.dj.com")
  if not dom or any(h in dom for h in skip_hosts):
    return []
  # Strip RSS subdomains like rss.nytimes.com -> nytimes.com
  parts = dom.split(".")
  if len(parts) >= 3 and parts[0] in ("rss", "feeds", "feed", "cr-news-api-service"):
    dom = ".".join(parts[-2:])
  days_win = max(1, min(14, int(round(max_age_hours / 24.0))))
  hl_map = {"bn": "bn", "hi": "hi", "ta": "ta", "ml": "ml", "te": "te", "mr": "mr"}
  hl = hl_map.get(lang, "en-IN")
  ceid = f"IN:{hl_map[lang]}" if lang in hl_map else "IN:en"
  g_url = f"https://news.google.com/rss/search?q=site:{quote_plus(dom)}+when:{days_win}d&hl={hl}&gl=IN&ceid={ceid}"
  return parse_single_rss(
      source_name, g_url, region, lang, bucket=bucket, max_age_hours=max_age_hours, allow_gnews_fallback=False
  )[:12]


def parse_single_rss(
    source_name: str,
    feed_url: str,
    region: str,
    lang: str,
    bucket: str = "NEWS",
    max_age_hours: float = 24.0,
    allow_gnews_fallback: bool = True,
    timeout: int = 11,
) -> list[dict]:
  now_iso = datetime.now(timezone.utc).isoformat()
  items = []
  try:
    resp = requests.get(feed_url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    feed = feedparser.parse(resp.content)
  except Exception:
    try:
      feed = feedparser.parse(feed_url)
    except Exception:
      feed = None

  entries = getattr(feed, "entries", []) if feed else []
  now_utc = datetime.now(timezone.utc)
  for entry in entries[:65]:
    if len(items) >= 35:
      break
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

  if not items and allow_gnews_fallback:
    items = _gnews_domain_fallback(source_name, feed_url, region, lang, bucket, max_age_hours)
  return items


def fetch_jikan_airing_anime(limit: int = 24) -> list[dict]:
  """Fetches both trending airing AND top-scored seasonal anime via AniList GraphQL, falling back to Jikan."""
  now_iso = datetime.now(timezone.utc).isoformat()
  out: list[dict] = []
  seen_urls: set[str] = set()
  for sort_mode, src_lbl, status_clause in [
      ("TRENDING_DESC", "AniList Trending", "status: RELEASING"),
      ("SCORE_DESC", "AniList Top Rated", "status: RELEASING, popularity_greater: 15000"),
  ]:
    try:
      q = f"""
      query {{
        Page(page: 1, perPage: {limit // 2}) {{
          media(type: ANIME, sort: {sort_mode}, {status_clause}) {{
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
        if not title or not url or url in seen_urls:
          continue
        seen_urls.add(url)
        sc = round(float(m["averageScore"]) / 10.0, 1) if m.get("averageScore") else "N/A"
        genres = ", ".join((m.get("genres") or [])[:4])
        syn = clean_text(str(m.get("description") or ""))[:420]
        out.append({
            "article_id": make_id(url, title),
            "source": src_lbl,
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
      print(f"[AniList Warning] {sort_mode} fetch failed ({str(exc)[:60]})...", flush=True)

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


YT_CACHE_PATH = os.path.join("assets", "yt_channel_cache.json")

# Official YouTube Anime Channels: (label, handle_or_channel_id, region)
YOUTUBE_ANIME_CHANNELS = [
    # --- Official India & South Asia Channels (8) ---
    ("YT Muse India", "@MuseIndia", "INDIA"),
    ("YT Muse Asia", "UCGbshtvS9t-8CW11W7TooQg", "WORLD"),
    ("YT Ani-One India", "@AniOneIN", "INDIA"),
    ("YT Ani-One Asia", "UC0wNSTMWIL3qaorLx0jie6A", "WORLD"),
    ("YT Ani-Mi Asia", "@AniMiAsia", "WORLD"),
    ("YT Anime Times", "@AnimeTimesOfficial", "WORLD"),
    ("YT Tropics Anime Asia", "@TropicsAnimeAsia", "WORLD"),
    ("YT Crunchyroll India", "@CrunchyrollIndia", "INDIA"),
    # --- Global Studio & Distributor Channels (17) ---
    ("YT It's Anime (REMOW)", "@ItsAnimeJP", "WORLD"),
    ("YT Anime! on TMS Official", "@AnimeonTMSOfficialChannel", "WORLD"),
    ("YT GundamInfo", "@GundamInfo", "WORLD"),
    ("YT JUMP Channel", "@jumpchannel", "WORLD"),
    ("YT Crunchyroll", "@crunchyroll", "WORLD"),
    ("YT Crunchyroll Dubs", "@CrunchyrollDubs", "WORLD"),
    ("YT Nozomi Entertainment", "@nozomient", "WORLD"),
    ("YT RetroCrush", "@RetroCrushTV", "WORLD"),
    ("YT VIZ Media", "@vizmedia", "WORLD"),
    ("YT Toei Animation World", "@ToeiAnimationWorld", "WORLD"),
    ("YT BANDAI SPIRITS", "@BANDAISPIRITS", "WORLD"),
    ("YT D4DJ English", "@D4DJ_global", "WORLD"),
    ("YT BanG Dream! EN", "@bang_dream_gbp_EN", "WORLD"),
    ("YT Pokemon Asia Official", "@PokemonAsiaOfficial", "INDIA"),
    ("YT Pokemon Asia Hindi", "@PokemonAsiaHindi", "INDIA"),
    ("YT Beyblade Official", "@BeybladeOfficial", "WORLD"),
    ("YT Cardfight!! Vanguard", "@CARDFIGHTVanguard", "WORLD"),
    ("YT Yu-Gi-Oh! Official", "@yugioh", "WORLD"),
]


def _resolve_yt_channel_id(handle_or_id: str, cache: dict) -> str:
  if handle_or_id.startswith("UC") and len(handle_or_id) >= 22:
    return handle_or_id
  if handle_or_id in cache:
    return cache[handle_or_id]
  try:
    resp = requests.get(
        f"https://www.youtube.com/{handle_or_id}",
        headers={
            "User-Agent": HEADERS["User-Agent"],
            "Cookie": "CONSENT=YES+cb.20210328-17-p0.en+FX+417",
        },
        timeout=7,
    )
    if resp.status_code == 200:
      for pat in (
          r'"externalId"\s*:\s*"(UC[A-Za-z0-9_-]{22})"',
          r'channel_id=(UC[A-Za-z0-9_-]{22})',
          r'itemprop="identifier"\s+content="(UC[A-Za-z0-9_-]{22})"',
      ):
        m = re.search(pat, resp.text)
        if m:
          cache[handle_or_id] = m.group(1)
          return m.group(1)
  except Exception:
    pass
  cache[handle_or_id] = ""
  return ""


def fetch_youtube_anime_channels() -> list[dict]:
  """Fetches latest episodes/drops from all 25 official India + Global YouTube anime channels (cached IDs + fallback)."""
  cache: dict[str, str] = {}
  if os.path.isfile(YT_CACHE_PATH):
    try:
      with open(YT_CACHE_PATH, "r", encoding="utf-8") as cf:
        cache = json.load(cf) or {}
    except Exception:
      cache = {}

  dirty = False
  resolved_list: list[tuple[str, str, str]] = []
  for label, h_or_id, reg in YOUTUBE_ANIME_CHANNELS:
    before = h_or_id in cache
    cid = _resolve_yt_channel_id(h_or_id, cache)
    if not before and h_or_id in cache:
      dirty = True
    resolved_list.append((label, cid, reg))

  if dirty:
    os.makedirs(os.path.dirname(YT_CACHE_PATH), exist_ok=True)
    try:
      with open(YT_CACHE_PATH, "w", encoding="utf-8") as cf:
        json.dump(cache, cf, indent=2, ensure_ascii=False)
    except OSError:
      pass

  out: list[dict] = []

  def _fetch_one(label: str, cid: str, reg: str) -> list[dict]:
    if cid:
      items = parse_single_rss(
          label,
          f"https://www.youtube.com/feeds/videos.xml?channel_id={cid}",
          reg,
          "en",
          "OTT_ANIME",
          336.0,
      )
      if items:
        return items[:8]
    # Resilient Google News fallback if a handle wasn't resolvable or had no upload in 14d
    clean_lbl = label.replace("YT ", "").strip()
    q_enc = quote_plus(f'"{clean_lbl}" anime YouTube when:14d')
    return parse_single_rss(
        label,
        f"https://news.google.com/rss/search?q={q_enc}&hl=en-IN&gl=IN&ceid=IN:en",
        reg,
        "en",
        "OTT_ANIME",
        336.0,
    )[:5]

  with ThreadPoolExecutor(max_workers=14) as yt_pool:
    futs = [yt_pool.submit(_fetch_one, lbl, cid, reg) for lbl, cid, reg in resolved_list]
    for fut in as_completed(futs):
      out.extend(fut.result())

  return out


def fetch_reddit_community_feeds(wanted_buckets: set[str] | None = None) -> list[dict]:
  """Pulls Indian community pulse via Reddit JSON/RSS with automatic Google News subreddit fallback (never 0)."""
  subreddits = [
      ("r/IndianSkincareAddicts", "INDIA", "BEAUTY_FASHION"),
      ("r/IndianFashionAddicts", "INDIA", "BEAUTY_FASHION"),
      ("r/IndianMakeupAddicts", "INDIA", "BEAUTY_FASHION"),
      ("r/IndianOTTbestof", "INDIA", "OTT_ANIME"),
      ("r/AnimeMirchi", "INDIA", "OTT_ANIME"),
      ("r/IndianCinema", "INDIA", "OTT_ANIME"),
      ("r/IndianSports", "INDIA", "SPORTS"),
      ("r/SoloTravel_India", "INDIA", "TRAVEL"),
      ("r/TwoXIndia", "INDIA", "WOMEN_WINS"),
      ("r/xxfitness", "WORLD", "WOMEN_FITNESS"),
      ("r/HealthyFood", "WORLD", "WOMEN_NUTRITION"),
  ]
  if wanted_buckets:
    subreddits = [s for s in subreddits if s[2] in wanted_buckets]

  now_iso = datetime.now(timezone.utc).isoformat()
  out: list[dict] = []
  r_headers = {"User-Agent": "windows:AINewsroomPulse:v2.1 (by /u/ainewsroom_desk)"}

  for sub, region, bucket in subreddits:
    got_sub = False
    # 1. Try old.reddit JSON API (cleaner & less aggressively rate-limited than www.reddit .rss)
    try:
      resp = requests.get(
          f"https://old.reddit.com/{sub}/top.json?t=week&limit=10",
          headers=r_headers,
          timeout=6,
      )
      if resp.status_code == 200:
        children = ((resp.json().get("data") or {}).get("children") or [])
        for ch in children:
          d = ch.get("data") or {}
          title = clean_text(str(d.get("title") or ""))
          plink = str(d.get("permalink") or "").strip()
          url = f"https://www.reddit.com{plink}" if plink else str(d.get("url") or "").strip()
          if len(title) < 15 or not url:
            continue
          body = clean_text(str(d.get("selftext") or ""))[:420]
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
          got_sub = True
    except Exception:
      pass

    # 2. Automatic Google News fallback indexing that exact subreddit if Reddit returns 429/403
    if not got_sub:
      try:
        sub_slug = sub.replace("r/", "")
        g_url = f"https://news.google.com/rss/search?q=site:reddit.com/r/{sub_slug}+when:14d&hl=en-IN&gl=IN&ceid=IN:en"
        g_resp = requests.get(g_url, headers=HEADERS, timeout=7)
        if g_resp.status_code == 200:
          g_feed = feedparser.parse(g_resp.content)
          for entry in g_feed.entries[:6]:
            title = clean_text(entry.get("title", ""))
            url = str(entry.get("link") or "").strip()
            if len(title) < 15 or not url:
              continue
            out.append({
                "article_id": make_id(url, title),
                "source": sub,
                "region": region,
                "lang": "en",
                "bucket": bucket,
                "title": title,
                "summary": clean_text(entry.get("summary", ""))[:400],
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
  cutoff_official = (now_utc - timedelta(hours=168)).isoformat()
  # 1. Delete old UNPROCESSED NEWS (>24h), topics (>72h), and official metrics (>7d), keeping processed=1 rows 7d
  cur.execute("DELETE FROM articles WHERE processed = 0 AND bucket = 'NEWS' AND fetched_at < ?", (cutoff_unprocessed,))
  deleted = cur.rowcount
  cur.execute(
      "DELETE FROM articles WHERE processed = 0 AND bucket NOT IN ('NEWS', 'OFFICIAL_METRICS') AND fetched_at < ?",
      (cutoff_topics,),
  )
  deleted += cur.rowcount
  cur.execute(
      "DELETE FROM articles WHERE processed = 0 AND bucket = 'OFFICIAL_METRICS' AND fetched_at < ?",
      (cutoff_official,),
  )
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
    with ThreadPoolExecutor(max_workers=20) as pool:
      futures = {
          pool.submit(parse_single_rss, name, url, region, lang): name
          for name, (url, region, lang) in RSS_FEEDS.items()
      }
      done_cnt = 0
      zero_feeds: list[str] = []
      for fut in as_completed(futures):
        done_cnt += 1
        src_name = futures[fut]
        res = fut.result()
        all_fetched.extend(res)
        if not res:
          zero_feeds.append(src_name)
        print(f"[Step 1 | RSS {done_cnt}/{total_rss}] {src_name}: {len(res)} fresh (<24h) items", flush=True)
      if zero_feeds:
        print(f"[Step 1 | 0-Item Feeds ({len(zero_feeds)})] {', '.join(sorted(zero_feeds))}", flush=True)

    print(f"[Step 1 | {mode}] Scraping {len(HTML_SCRAPE_SOURCES)} regional newspaper portals...", flush=True)
    all_fetched.extend(scrape_all_html_sources())

    # Fetch Official Gov & Central Bank Metrics (smart 6-hour DB cache so Evening reuses Morning's fresh stats!)
    last_off_row = conn.execute(
        "SELECT MAX(fetched_at) FROM articles WHERE bucket = 'OFFICIAL_METRICS'"
    ).fetchone()
    last_off_dt = parse_published_dt(last_off_row[0]) if (last_off_row and last_off_row[0]) else None
    need_official = (last_off_dt is None) or ((datetime.now(timezone.utc) - last_off_dt).total_seconds() > 6 * 3600)
    if need_official:
      print(f"[Step 1 | OFFICIAL METRICS] Refreshing {len(OFFICIAL_METRICS_FEEDS)} Gov/Central Bank endpoints...", flush=True)
      off_cnt = 0
      with ThreadPoolExecutor(max_workers=24) as o_pool:
        o_futs = {
            o_pool.submit(parse_single_rss, name, url, region, lang, "OFFICIAL_METRICS", 168.0, False, 8): name
            for name, (url, region, lang) in OFFICIAL_METRICS_FEEDS.items()
        }
        for fut in as_completed(o_futs):
          res = fut.result()
          if res:
            all_fetched.extend(res[:8])
            off_cnt += len(res[:8])
      print(f"[Step 1 | OFFICIAL METRICS] Captured {off_cnt} official statistical & central-bank releases.", flush=True)
    else:
      print("[Step 1 | OFFICIAL METRICS] Fresh (<6h) official gov/central-bank metrics already cached in DB.", flush=True)
  else:
    # Show Editions (PINK_BULLETIN / OWLS_BOX): fetch ONLY relevant topic buckets + local Kolkata/India English RSS
    wanted_buckets = (
        {"WOMEN_WINS", "BEAUTY_FASHION", "OTT_ANIME", "WOMEN_FITNESS", "WOMEN_NUTRITION"}
        if mode == "PINK_BULLETIN"
        else {"OTT_ANIME", "SPORTS", "TRAVEL", "WOMEN_WINS", "COMEBACKS", "FOOD"}
    )
    scoped_topics = {k: v for k, v in TOPIC_RSS_FEEDS.items() if v[3] in wanted_buckets}
    print(f"[Step 1 | {mode}] Fetching {len(scoped_topics)} show-specific topic feeds ({sorted(wanted_buckets)})...", flush=True)
    zero_topics: list[str] = []
    with ThreadPoolExecutor(max_workers=28) as t_pool:
      t_futs = {
          t_pool.submit(
              parse_single_rss,
              name,
              url,
              region,
              lang,
              bucket,
              336.0 if (name.startswith(("YT ", "GNews ")) or bucket in ("TRAVEL", "WOMEN_WINS", "COMEBACKS", "FOOD", "WOMEN_FITNESS", "WOMEN_NUTRITION")) else 120.0,
              False,
              8,
          ): name
          for name, (url, region, lang, bucket) in scoped_topics.items()
      }
      for fut in as_completed(t_futs):
        src_name = t_futs[fut]
        res = fut.result()
        all_fetched.extend(res)
        if not res:
          zero_topics.append(src_name)
        print(f"[Step 1 | Topic RSS] {src_name}: {len(res)} items", flush=True)
    if zero_topics:
      print(f"[Step 1 | 0-Item Topic Feeds ({len(zero_topics)})] {', '.join(sorted(zero_topics))}", flush=True)

    local_rss = {
        k: v for k, v in RSS_FEEDS.items()
        if v[2] == "en" and v[1] in ("WEST_BENGAL", "INDIA") and not k.startswith("GNews ")
    }
    with ThreadPoolExecutor(max_workers=8) as l_pool:
      l_futs = {
          l_pool.submit(parse_single_rss, name, url, region, lang, "NEWS", 24.0): name
          for name, (url, region, lang) in local_rss.items()
      }
      for fut in as_completed(l_futs):
        all_fetched.extend(fut.result())

    jikan_items = fetch_jikan_airing_anime()
    yt_anime_items = fetch_youtube_anime_channels()
    reddit_items = fetch_reddit_community_feeds(wanted_buckets=wanted_buckets)
    print(
        f"[Step 1 | {mode}] Anime API: {len(jikan_items)} | Official YT Anime ({len(YOUTUBE_ANIME_CHANNELS)} ch): {len(yt_anime_items)} | "
        f"Community Pulse: {len(reddit_items)}",
        flush=True,
    )
    all_fetched.extend(jikan_items)
    all_fetched.extend(yt_anime_items)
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