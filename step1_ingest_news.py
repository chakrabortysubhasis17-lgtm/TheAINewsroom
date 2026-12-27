from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
import re
import socket
import sqlite3
import sys
import time
from urllib.parse import quote_plus, urljoin, urlparse

import warnings
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning
import feedparser
import requests
from requests.adapters import HTTPAdapter

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)
socket.setdefaulttimeout(12.0)

_INGEST_HTTP = requests.Session()
_INGEST_HTTP.mount("https://", HTTPAdapter(pool_connections=32, pool_maxsize=32))
_INGEST_HTTP.mount("http://", HTTPAdapter(pool_connections=32, pool_maxsize=32))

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
    "TOI Top Stories": (
        "https://timesofindia.indiatimes.com/rssfeedstopstories.cms",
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
    "LiveMint Economy": (
        "https://www.livemint.com/rss/economy",
        "INDIA",
        "en",
    ),
    "CNBC World": (
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100727362",
        "WORLD",
        "en",
    ),
    "CNA World": (
        "https://www.channelnewsasia.com/api/v1/rss-outbound-feed?_format=xml&category=6311",
        "WORLD",
        "en",
    ),
    "NHK World": (
        "https://www3.nhk.or.jp/rss/news/cat6.xml",
        "WORLD",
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
    # --- Priority 1B: West Bengal Native RSS + Anandabazar National/World/Business ---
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
    "The Statesman": (
        "https://www.thestatesman.com/feed",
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
    # --- Priority 1C: Kolkata Civic & Utility Alerts ---
    "GNews Kolkata Civic & Utility": (
        "https://news.google.com/rss/search?q=(Kolkata+OR+\"West+Bengal\")+(CESC+OR+WBSEDCL+OR+\"power+bill\"+OR+electricity+OR+Metro+OR+milk+OR+fare+OR+fire+OR+blast)+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "WEST_BENGAL",
        "en",
    ),
    # --- Priority 2C: Indian Courts, Policy, Markets & Wires ---
    "LiveLaw India": (
        "https://www.livelaw.in/google_feeds.xml",
        "INDIA",
        "en",
    ),
    "Sangbad Pratidin Bengal": (
        "https://www.sangbadpratidin.in/bengal/feed/",
        "WEST_BENGAL",
        "bn",
    ),
    "Sangbad Pratidin Kolkata": (
        "https://www.sangbadpratidin.in/kolkata/feed/",
        "WEST_BENGAL",
        "bn",
    ),
    "GNews Bar & Bench": (
        "https://news.google.com/rss/search?q=site:barandbench.com+when:2d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "Moneycontrol Latest": (
        "https://www.moneycontrol.com/rss/latestnews.xml",
        "INDIA",
        "en",
    ),
    "ThePrint India": (
        "https://theprint.in/category/india/feed/",
        "INDIA",
        "en",
    ),
    "ThePrint Science": (
        "https://theprint.in/category/science/feed/",
        "INDIA",
        "en",
    ),
    "DownToEarth Direct": (
        "https://www.downtoearth.org.in/rss/news",
        "INDIA",
        "en",
    ),
    "GNews PTI & ANI Wires": (
        "https://news.google.com/rss/search?q=site:ptinews.com+OR+site:aninews.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    # --- Priority 3F: Global Public Broadcasters, Wires & Breaking Science/Tech ---
    "DW News World": (
        "https://rss.dw.com/rdf/rss-en-all",
        "WORLD",
        "en",
    ),
    "France 24 World": (
        "https://www.france24.com/en/rss",
        "WORLD",
        "en",
    ),
    "Euronews World": (
        "https://www.euronews.com/rss",
        "WORLD",
        "en",
    ),
    "ABC Australia World": (
        "https://www.abc.net.au/news/feed/45910/rss.xml",
        "WORLD",
        "en",
    ),
    "CBC World": (
        "https://www.cbc.ca/webfeed/rss/rss-world",
        "WORLD",
        "en",
    ),
    "Sky News World": (
        "https://feeds.skynews.com/feeds/rss/world.xml",
        "WORLD",
        "en",
    ),
    "GNews AP & Reuters Wires": (
        "https://news.google.com/rss/search?q=site:apnews.com+OR+site:reuters.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "WORLD",
        "en",
    ),
    "GNews Reuters India & Global Macro": (
        "https://news.google.com/rss/search?q=site:reuters.com+(India+OR+Adani+OR+IndiGo+OR+\"Bank+of+Japan\"+OR+Fed+OR+tariff+OR+cyber+OR+AI)+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "The Verge Breaking": (
        "https://www.theverge.com/rss/index.xml",
        "WORLD",
        "en",
    ),
    "Ars Technica": (
        "https://feeds.arstechnica.com/arstechnica/index",
        "WORLD",
        "en",
    ),
    "Wired News": (
        "https://www.wired.com/feed/rss",
        "WORLD",
        "en",
    ),
    "Phys.org News": (
        "https://phys.org/rss-feed/",
        "WORLD",
        "en",
    ),
    "ScienceDaily Top": (
        "https://www.sciencedaily.com/rss/top.xml",
        "WORLD",
        "en",
    ),
    # --- Priority 1D: Direct RSS Feeds From Master List (Missing or Upgraded From GNews/Topics) ---
    "NDTV Top Stories News": (
        "https://feeds.feedburner.com/ndtvnews-top-stories",
        "INDIA",
        "en",
    ),
    "News18 India": (
        "https://www.news18.com/commonfeeds/v1/eng/rss/india.xml",
        "INDIA",
        "en",
    ),
    "ANI News Direct": (
        "https://aninews.in/rss/feed/category/national/politics.xml",
        "INDIA",
        "en",
    ),
    "Scroll.in Direct": (
        "https://feeds.feedburner.com/ScrollinArticles.rss",
        "INDIA",
        "en",
    ),
    "Asianet News Tamil": (
        "https://tamil.asianetnews.com/rss",
        "INDIA",
        "ta",
    ),
    "Dinamalar": (
        "https://rss.dinamalar.com/?cat=ara1",
        "INDIA",
        "ta",
    ),
    "Vikatan": (
        "https://www.vikatan.com/stories.rss",
        "INDIA",
        "ta",
    ),
    "Divya Bhaskar": (
        "https://www.divyabhaskar.co.in/rss-v1--category-1037.xml",
        "INDIA",
        "gu",
    ),
    # --- Barak Valley (Assam) Bengali & WB Broadcast Fallback ---
    "GNews Barak Valley Bengali": (
        "https://news.google.com/rss/search?q=site:samayikprasanga.in+OR+site:nababartaprasanga.com+OR+site:prantajyoti.com+OR+site:sangbadlahari.com+when:1d&hl=bn&gl=IN&ceid=IN:bn",
        "INDIA",
        "bn",
    ),
    "GNews WB Dainik Statesman & DD Bangla": (
        "https://news.google.com/rss/search?q=(\"Dainik+Statesman\"+OR+\"DD+Bangla\")+when:1d&hl=bn&gl=IN&ceid=IN:bn",
        "WEST_BENGAL",
        "bn",
    ),
    "GNews WB TV & Digital Rescue": (
        "https://news.google.com/rss/search?q=site:kolkatatvonline.in+OR+site:republicbangla.co.in+OR+site:jugasankha.com+when:1d&hl=bn&gl=IN&ceid=IN:bn",
        "WEST_BENGAL",
        "bn",
    ),
    # --- National English TV, Digital, Fact-Check, Legal & Opinion ---
    "GNews India National TV 1": (
        "https://news.google.com/rss/search?q=site:republicworld.com+OR+site:timesnownews.com+OR+site:indiatvnews.com+OR+site:wionews.com+OR+site:newsnationtv.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews India Digital News 1": (
        "https://news.google.com/rss/search?q=site:firstpost.com+OR+site:oneindia.com+OR+site:ddnews.gov.in+OR+site:dnaindia.com+OR+site:etvbharat.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews India Magazines & Law": (
        "https://news.google.com/rss/search?q=site:outlookindia.com+OR+site:theweek.in+OR+site:frontline.thehindu.com+OR+site:caravanmagazine.in+OR+site:verdictum.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews India Independent & Digital": (
        "https://news.google.com/rss/search?q=site:newslaundry.com+OR+site:thequint.com+OR+site:opindia.com+OR+site:swarajyamag.com+OR+site:newsclick.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews India Fact-Check": (
        "https://news.google.com/rss/search?q=site:altnews.in+OR+site:boomlive.in+OR+site:factly.in+OR+site:vishvasnews.com+OR+site:newsmobile.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews India Data & South": (
        "https://news.google.com/rss/search?q=site:indiaspend.com+OR+site:article-14.com+OR+site:thenewsminute.com+OR+site:maktoobmedia.com+OR+site:twocircles.net+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews India Opinion & Others": (
        "https://news.google.com/rss/search?q=site:millattimes.com+OR+site:clarionindia.net+OR+site:organiser.org+OR+site:panchjanya.com+OR+site:nationalheraldindia.com+OR+site:navjivanindia.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    # --- Business, Finance, Startups & Tech ---
    "GNews India Business TV & Mags": (
        "https://news.google.com/rss/search?q=site:cnbctv18.com+OR+site:zeebiz.com+OR+site:etnownews.com+OR+site:ndtvprofit.com+OR+site:businesstoday.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews India Business & Startups 1": (
        "https://news.google.com/rss/search?q=site:fortuneindia.com+OR+site:forbesindia.com+OR+site:inc42.com+OR+site:yourstory.com+OR+site:entrackr.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews India Startups & Deep Dive": (
        "https://news.google.com/rss/search?q=site:vccircle.com+OR+site:the-ken.com+OR+site:themorningcontext.com+OR+site:medianama.com+OR+site:techcircle.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews India Tech & AI": (
        "https://news.google.com/rss/search?q=site:gadgets360.com+OR+site:digit.in+OR+site:91mobiles.com+OR+site:beebom.com+OR+site:trak.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews India AI & Tech Analysis": (
        "https://news.google.com/rss/search?q=site:analyticsindiamag.com+OR+site:factordaily.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    # --- Hindi National & Regional ---
    "GNews Hindi National 1": (
        "https://news.google.com/rss/search?q=site:aajtak.in+OR+site:zeenews.india.com+OR+site:livehindustan.com+OR+site:patrika.com+OR+site:navbharattimes.indiatimes.com+when:1d&hl=hi&gl=IN&ceid=IN:hi",
        "INDIA",
        "hi",
    ),
    "GNews Hindi National & East": (
        "https://news.google.com/rss/search?q=site:tv9hindi.com+OR+site:prabhatkhabar.com+OR+site:naidunia.com+OR+site:haribhoomi.com+OR+site:enavabharat.com+when:1d&hl=hi&gl=IN&ceid=IN:hi",
        "INDIA",
        "hi",
    ),
    "GNews Hindi Central & Regional": (
        "https://news.google.com/rss/search?q=site:lokmatnews.in+OR+site:deshbandhu.co.in+OR+site:ibc24.in+OR+site:bansalnews.com+OR+site:firstindianews.com+when:1d&hl=hi&gl=IN&ceid=IN:hi",
        "INDIA",
        "hi",
    ),
    "GNews Hindi Regional Networks": (
        "https://news.google.com/rss/search?q=site:hindi.news18.com+OR+site:zeenews.india.com/hindi/india/bihar-jharkhand+OR+site:azadsipahi.in+when:1d&hl=hi&gl=IN&ceid=IN:hi",
        "INDIA",
        "hi",
    ),
    "GNews Hindi Himachal & Uttarakhand": (
        "https://news.google.com/rss/search?q=site:divyahimachal.com+OR+site:himachaldastak.com+OR+site:shahtimesnews.com+when:1d&hl=hi&gl=IN&ceid=IN:hi",
        "INDIA",
        "hi",
    ),
    "GNews Uttarakhand English": (
        "https://news.google.com/rss/search?q=site:garhwalpost.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    # --- Marathi & Goa ---
    "GNews Marathi Major 1": (
        "https://news.google.com/rss/search?q=site:lokmat.com+OR+site:tv9marathi.com+OR+site:marathi.abplive.com+OR+site:maharashtratimes.com+OR+site:loksatta.com+when:1d&hl=mr&gl=IN&ceid=IN:mr",
        "INDIA",
        "mr",
    ),
    "GNews Marathi Major 2": (
        "https://news.google.com/rss/search?q=site:saamana.com+OR+site:lokmat.news18.com+OR+site:zeenews.india.com/marathi+OR+site:pudhari.news+OR+site:tarunbharat.com+when:1d&hl=mr&gl=IN&ceid=IN:mr",
        "INDIA",
        "mr",
    ),
    "GNews Marathi Regional 1": (
        "https://news.google.com/rss/search?q=site:divyamarathi.bhaskar.com+OR+site:jaimaharashtranews.com+OR+site:esakal.com+OR+site:navakal.in+OR+site:prahaar.in+when:1d&hl=mr&gl=IN&ceid=IN:mr",
        "INDIA",
        "mr",
    ),
    "GNews Marathi Regional 2": (
        "https://news.google.com/rss/search?q=site:deshdoot.com+OR+site:ekmat.com+OR+site:epunyanagari.com+OR+site:dailykesari.com+OR+site:mymahanagar.com+when:1d&hl=mr&gl=IN&ceid=IN:mr",
        "INDIA",
        "mr",
    ),
    "GNews Marathi Local & Goa": (
        "https://news.google.com/rss/search?q=site:mumbaichoufer.com+OR+site:vruttakesari.com+OR+site:gomantaktimes.com+when:1d&hl=mr&gl=IN&ceid=IN:mr",
        "INDIA",
        "mr",
    ),
    "GNews Goa English TV": (
        "https://news.google.com/rss/search?q=site:prudentmedia.in+OR+site:goa365.tv+OR+site:ingoa24x7.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    # --- Gujarati ---
    "GNews Gujarati Major 1": (
        "https://news.google.com/rss/search?q=site:gujarati.abplive.com+OR+site:gujaratsamachar.com+OR+site:sandesh.com+OR+site:tv9gujarati.com+OR+site:gujarati.news18.com+when:1d&hl=gu&gl=IN&ceid=IN:gu",
        "INDIA",
        "gu",
    ),
    "GNews Gujarati Regional 1": (
        "https://news.google.com/rss/search?q=site:gujaratmitra.in+OR+site:akilanews.com+OR+site:nobat.com+OR+site:phulchhab.com+OR+site:kutchmitradaily.com+when:1d&hl=gu&gl=IN&ceid=IN:gu",
        "INDIA",
        "gu",
    ),
    "GNews Gujarati TV & News": (
        "https://news.google.com/rss/search?q=site:vtvgujarati.com+OR+site:gstv.in+OR+site:zeenews.india.com/gujarati+OR+site:janmabhoominewspapers.com+OR+site:sambhaavnews.com+when:1d&hl=gu&gl=IN&ceid=IN:gu",
        "INDIA",
        "gu",
    ),
    "GNews Gujarati Regional 2": (
        "https://news.google.com/rss/search?q=site:jaihinddaily.com+OR+site:westerntimesnews.in+OR+site:sardargurjari.com+OR+site:rakhewaldaily.com+OR+site:navgujaratsamay.com+when:1d&hl=gu&gl=IN&ceid=IN:gu",
        "INDIA",
        "gu",
    ),
    "GNews Gujarati Regional 3": (
        "https://news.google.com/rss/search?q=site:mantavyanews.com+OR+site:loktej.com+when:1d&hl=gu&gl=IN&ceid=IN:gu",
        "INDIA",
        "gu",
    ),
    # --- Odia ---
    "GNews Odia Dailies": (
        "https://news.google.com/rss/search?q=site:sambad.in+OR+site:dharitri.com+OR+site:pragativadi.com+OR+site:thesamaja.in+OR+site:prameyanews7.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "or",
    ),
    "GNews Odia TV & Digital": (
        "https://news.google.com/rss/search?q=site:odishabhaskar.com+OR+site:odishatv.in+OR+site:kanaknews.com+OR+site:kalingatv.com+OR+site:argusnews.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "or",
    ),
    "GNews Odisha English": (
        "https://news.google.com/rss/search?q=site:sambadenglish.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    # --- Telugu ---
    "GNews Telugu Major 1": (
        "https://news.google.com/rss/search?q=site:tv9telugu.com+OR+site:sakshi.com+OR+site:andhrajyothy.com+OR+site:v6velugu.com+OR+site:ntvtelugu.com+when:1d&hl=te&gl=IN&ceid=IN:te",
        "INDIA",
        "te",
    ),
    "GNews Telugu Major 2": (
        "https://news.google.com/rss/search?q=site:ntnews.com+OR+site:vaartha.com+OR+site:siasat.com+OR+site:greatandhra.com+OR+site:tupaki.com+when:1d&hl=te&gl=IN&ceid=IN:te",
        "INDIA",
        "te",
    ),
    "GNews Telugu Dailies": (
        "https://news.google.com/rss/search?q=site:suryaa.com+OR+site:prabhanews.com+OR+site:prajasakti.com+OR+site:visalaandhra.com+OR+site:manatelangana.news+when:1d&hl=te&gl=IN&ceid=IN:te",
        "INDIA",
        "te",
    ),
    "GNews Telugu Regional & TV": (
        "https://news.google.com/rss/search?q=site:navatelangana.com+OR+site:janamsakshi.org+OR+site:sakshitv.com+OR+site:tnewstelugu.com+OR+site:10tv.in+when:1d&hl=te&gl=IN&ceid=IN:te",
        "INDIA",
        "te",
    ),
    "GNews Telugu TV 2": (
        "https://news.google.com/rss/search?q=site:hmtvlive.com+OR+site:mahaanews.co.in+OR+site:cvrnews.net+OR+site:prime9news.com+OR+site:rajnewstelugu.com+OR+site:studionnews.com+when:1d&hl=te&gl=IN&ceid=IN:te",
        "INDIA",
        "te",
    ),
    # --- Tamil ---
    "GNews Tamil Major 1": (
        "https://news.google.com/rss/search?q=site:dinakaran.com+OR+site:puthiyathalaimurai.com+OR+site:polimernews.com+OR+site:sunnews.in+OR+site:dinamani.com+when:1d&hl=ta&gl=IN&ceid=IN:ta",
        "INDIA",
        "ta",
    ),
    "GNews Tamil Major 2": (
        "https://news.google.com/rss/search?q=site:maalaimalar.com+OR+site:hindutamil.in+OR+site:thanthitv.com+OR+site:news7tamil.live+OR+site:tamil.news18.com+when:1d&hl=ta&gl=IN&ceid=IN:ta",
        "INDIA",
        "ta",
    ),
    "GNews Tamil Regional 1": (
        "https://news.google.com/rss/search?q=site:jayanetwork.in+OR+site:kalaignarseithigal.com+OR+site:nakheeran.in+OR+site:murasoli.in+OR+site:makkalkural.net+when:1d&hl=ta&gl=IN&ceid=IN:ta",
        "INDIA",
        "ta",
    ),
    "GNews Tamil Regional 2": (
        "https://news.google.com/rss/search?q=site:viduthalai.in+OR+site:theekkathir.in+OR+site:malaimurasu.com+OR+site:thinaboomi.com+OR+site:namadhuamma.com+when:1d&hl=ta&gl=IN&ceid=IN:ta",
        "INDIA",
        "ta",
    ),
    "GNews Tamil Murasu SG": (
        "https://news.google.com/rss/search?q=site:tamilmurasu.com.sg+when:1d&hl=ta&gl=IN&ceid=IN:ta",
        "WORLD",
        "ta",
    ),
    # --- Malayalam ---
    "GNews Malayalam Major 1": (
        "https://news.google.com/rss/search?q=site:onmanorama.com+OR+site:asianetnews.com+OR+site:keralakaumudi.com+OR+site:madhyamam.com+OR+site:mangalam.com+when:1d&hl=ml&gl=IN&ceid=IN:ml",
        "INDIA",
        "ml",
    ),
    "GNews Malayalam Dailies": (
        "https://news.google.com/rss/search?q=site:deshabhimani.com+OR+site:deepika.com+OR+site:chandrikadaily.com+OR+site:janmabhumi.in+OR+site:sirajlive.com+when:1d&hl=ml&gl=IN&ceid=IN:ml",
        "INDIA",
        "ml",
    ),
    "GNews Malayalam TV 1": (
        "https://news.google.com/rss/search?q=site:manoramanews.com+OR+site:twentyfournews.com+OR+site:mediaoneonline.com+OR+site:reporterlive.com+OR+site:kairalinewsonline.com+when:1d&hl=ml&gl=IN&ceid=IN:ml",
        "INDIA",
        "ml",
    ),
    "GNews Malayalam TV 2": (
        "https://news.google.com/rss/search?q=site:janamtv.com+OR+site:malayalam.news18.com+OR+site:suprabhaatham.com+when:1d&hl=ml&gl=IN&ceid=IN:ml",
        "INDIA",
        "ml",
    ),
    # --- Kannada ---
    "GNews Kannada Major 1": (
        "https://news.google.com/rss/search?q=site:tv9kannada.com+OR+site:vijayavani.net+OR+site:prajavani.net+OR+site:udayavani.com+OR+site:kannadaprabha.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "kn",
    ),
    "GNews Kannada Dailies": (
        "https://news.google.com/rss/search?q=site:vijaykarnataka.com+OR+site:samyuktakarnataka.com+OR+site:varthabharati.in+OR+site:sanjevani.com+OR+site:hosadigantha.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "kn",
    ),
    "GNews Kannada TV 1": (
        "https://news.google.com/rss/search?q=site:kannada.asianetnews.com+OR+site:publictv.in+OR+site:kannada.news18.com+OR+site:zeenews.india.com/kannada+OR+site:powertvnews.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "kn",
    ),
    "GNews Kannada TV 2": (
        "https://news.google.com/rss/search?q=site:vistaranews.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "kn",
    ),
    # --- Punjabi ---
    "GNews Punjabi Major": (
        "https://news.google.com/rss/search?q=site:punjabi.abplive.com+OR+site:ajitjalandhar.com+OR+site:jagbani.punjabkesari.in+OR+site:rozanaspokesman.com+OR+site:punjabitribuneonline.com+when:1d&hl=pa&gl=IN&ceid=IN:pa",
        "INDIA",
        "pa",
    ),
    "GNews Punjabi Dailies": (
        "https://news.google.com/rss/search?q=site:charhdikala.com+OR+site:nawanzamana.in+OR+site:deshsewak.org+OR+site:akalipatrika.com+OR+site:dailypehredar.com+when:1d&hl=pa&gl=IN&ceid=IN:pa",
        "INDIA",
        "pa",
    ),
    "GNews Punjabi TV & News": (
        "https://news.google.com/rss/search?q=site:sachkahoon.com+OR+site:chardiklatimetv.com+OR+site:ptcnews.tv+OR+site:mhonenews.com+OR+site:livingindianews.co.in+when:1d&hl=pa&gl=IN&ceid=IN:pa",
        "INDIA",
        "pa",
    ),
    # --- Urdu ---
    "GNews Urdu Major": (
        "https://news.google.com/rss/search?q=site:inquilab.com+OR+site:saharasamay.com+OR+site:munsifdaily.com+OR+site:etemaaddaily.com+OR+site:sahafat.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "ur",
    ),
    "GNews Urdu Regional": (
        "https://news.google.com/rss/search?q=site:rahnuma.com+OR+site:qaumiawaz.com+OR+site:avadhnama.com+OR+site:hamarasamaj.com+OR+site:jadeedkhabar.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "ur",
    ),
    "GNews Urdu Misc & Networks": (
        "https://news.google.com/rss/search?q=site:taasir.com+OR+site:pindaan.com+OR+site:urdu.news18.com+OR+site:zeenews.india.com/urdu+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "ur",
    ),
    # --- Assam, Northeast & Tripura Bengali ---
    "GNews Assam Assamese 1": (
        "https://news.google.com/rss/search?q=site:asomiyapratidin.in+OR+site:dainikjanambhumi.co.in+OR+site:niyomiyabarta.com+OR+site:glpublications.in+OR+site:dainikagradoot.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "as",
    ),
    "GNews Assam TV": (
        "https://news.google.com/rss/search?q=site:pratidintime.com+OR+site:dy365.in+OR+site:newslivetv.com+OR+site:pragnews.com+OR+site:assamtalks.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "as",
    ),
    "GNews NE English 1": (
        "https://news.google.com/rss/search?q=site:sentinelassam.com+OR+site:nenow.in+OR+site:eastmojo.com+OR+site:highlandpost.com+OR+site:meghalayamonitor.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews NE English 2": (
        "https://news.google.com/rss/search?q=site:easternmirrornagaland.com+OR+site:nagalandpage.com+OR+site:thesangaiexpress.com+OR+site:arunachal24.in+OR+site:echoofarunachal.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews NE Local Languages": (
        "https://news.google.com/rss/search?q=site:poknapham.in+OR+site:hueiyenlanpao.com+OR+site:vanglaini.org+OR+site:zozamtimes.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews Tripura Bengali": (
        "https://news.google.com/rss/search?q=site:dainiksambad.net+OR+site:syandanpatrika.in+OR+site:dailydesherkatha.net+OR+site:channeldinraat.com+when:1d&hl=bn&gl=IN&ceid=IN:bn",
        "INDIA",
        "bn",
    ),
    "GNews Tripura & Sikkim English": (
        "https://news.google.com/rss/search?q=site:tripurainfo.com+OR+site:summittimes.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    # --- Jammu & Kashmir ---
    "GNews JK English": (
        "https://news.google.com/rss/search?q=site:kashmirobserver.net+OR+site:kashmirreader.com+OR+site:statetimes.in+OR+site:earlytimes.in+OR+site:kashmirlife.net+OR+site:brighterkashmir.com+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "en",
    ),
    "GNews JK Urdu & Regional": (
        "https://news.google.com/rss/search?q=site:kashmiruzma.net+OR+site:dailyaftab.com+OR+site:gulistannews.in+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
        "INDIA",
        "ur",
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
    "India NPCI UPI Stats": ("https://news.google.com/rss/search?q=site:npci.org.in+OR+\"NPCI+UPI\"+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en"),
    "India TRAI Telecom": ("https://news.google.com/rss/search?q=site:trai.gov.in+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en"),
    "India NITI Aayog": ("https://news.google.com/rss/search?q=site:niti.gov.in+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en"),
    "India CRISIL & ICRA": ("https://news.google.com/rss/search?q=(site:crisil.com+OR+site:icra.in)+India+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en"),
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
    # --- 1. WOMEN_WINS (Strictly Women-Only) & GENERAL COMEBACKS (Owl's Box Only) ---
    "The Better India": ("https://thebetterindia.com/feed/", "INDIA", "en", "COMEBACKS"),
    "YourStory": ("https://yourstory.com/feed", "INDIA", "en", "COMEBACKS"),
    "ABP Live Trending": ("https://www.abplive.com/trending/feed", "INDIA", "en", "COMEBACKS"),
    "SheThePeople": ("https://www.shethepeople.tv/rss", "INDIA", "en", "WOMEN_WINS"),
    "The Hindu Society": ("https://www.thehindu.com/society/feeder/default.rss", "INDIA", "en", "COMEBACKS"),
    "IE Trending India": ("https://indianexpress.com/section/trending/trending-in-india/feed/", "INDIA", "en", "COMEBACKS"),
    "IE Sunday Eye": ("https://indianexpress.com/section/express-sunday-eye/feed/", "INDIA", "en", "COMEBACKS"),
    "News18 Viral": ("https://www.news18.com/commonfeeds/v1/eng/rss/viral.xml", "INDIA", "en", "COMEBACKS"),
    "Oneindia Feature": ("https://www.oneindia.com/rss/feeds/feature-fb.xml", "INDIA", "en", "COMEBACKS"),
    "GNews Women Achievers India": ("https://news.google.com/rss/search?q=Indian+woman+achiever+OR+scientist+OR+founder+wins+award+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "WOMEN_WINS"),
    "GNews Bengal Women Wins": ("https://news.google.com/rss/search?q=West+Bengal+OR+Kolkata+woman+achiever+OR+doctor+OR+athlete+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WEST_BENGAL", "en", "WOMEN_WINS"),
    "GNews Inspiring Comebacks": ("https://news.google.com/rss/search?q=India+inspiring+comeback+story+OR+overcomes+injury+OR+odds+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "COMEBACKS"),
    "GNews Rural Grassroots Heroes": ("https://news.google.com/rss/search?q=India+grassroots+hero+OR+Padma+OR+rural+innovator+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "COMEBACKS"),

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
    "GNews Selfie & Pose Guide": ("https://news.google.com/rss/search?q=selfie+lighting+tips+OR+smartphone+portrait+pose+tips+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "FILMING_PORTRAITS"),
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
    "ABP Food": ("https://www.abplive.com/lifestyle/food/feed", "INDIA", "en", "FOOD"),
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
    "GNews Indian Regional Food": ("https://news.google.com/rss/search?q=Bengali+winter+food+OR+Indian+regional+street+food+travel+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WEST_BENGAL", "en", "FOOD"),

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

    # --- 15. PINK-ONLY MENTAL HEALTH, RELATIONSHIPS & VETTED BODY CARE (bucket='WOMEN_HEALTH_MIND') ---
    "Psychology Today": ("https://www.psychologytoday.com/us/front/feed", "WORLD", "en", "WOMEN_HEALTH_MIND"),
    "ScienceDaily Health": ("https://www.sciencedaily.com/rss/top/health.xml", "WORLD", "en", "WOMEN_HEALTH_MIND"),
    "Medium Mental Health": ("https://medium.com/feed/tag/mental-health", "WORLD", "en", "WOMEN_HEALTH_MIND"),
    "GNews Vetted Women Clinical": ("https://news.google.com/rss/search?q=(breast+OR+menstrual+OR+PCOS+OR+UTI+OR+thyroid+OR+perimenopause+OR+intimate)+(site:healthshots.com+OR+site:nhs.uk+OR+site:mayoclinic.org+OR+site:clevelandclinic.org+OR+site:verywellhealth.com)+when:30d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "WOMEN_HEALTH_MIND"),
    "GNews Verywell Mind & Relationships": ("https://news.google.com/rss/search?q=site:verywellmind.com+OR+site:gottman.com+OR+site:mindbodygreen.com+relationships+OR+boundaries+OR+burnout+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "WOMEN_HEALTH_MIND"),
    "GNews Harvard & NHS Women Health": ("https://news.google.com/rss/search?q=(site:health.harvard.edu+OR+site:nhs.uk)+women+(health+OR+hormones+OR+sleep+OR+skin+OR+nutrition)+when:30d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "WOMEN_HEALTH_MIND"),

    # --- 16. PINK-ONLY PERSONAL FINANCE, CAREER & WOMEN'S RIGHTS (bucket='WOMEN_MONEY_CAREER') ---
    "Freefincal India": ("https://freefincal.com/feed/", "INDIA", "en", "WOMEN_MONEY_CAREER"),
    "LiveMint Personal Finance": ("https://www.livemint.com/rss/money", "INDIA", "en", "WOMEN_MONEY_CAREER"),
    "Value Research Online": ("https://www.valueresearchonline.com/rss/stories/", "INDIA", "en", "WOMEN_MONEY_CAREER"),
    "FundsIndia Blog": ("https://www.fundsindia.com/blog/feed", "INDIA", "en", "WOMEN_MONEY_CAREER"),
    "ReLakhs Finance": ("https://www.relakhs.com/feed/", "INDIA", "en", "WOMEN_MONEY_CAREER"),
    "BasuNivesh": ("https://www.basunivesh.com/feed/", "INDIA", "en", "WOMEN_MONEY_CAREER"),
    "iPleaders Legal Rights": ("https://blog.ipleaders.in/feed", "INDIA", "en", "WOMEN_MONEY_CAREER"),
    "LiveLaw Women & Rights": ("https://news.google.com/rss/search?q=site:livelaw.in+(women+rights+OR+maternity+benefit+OR+POSH+OR+workplace+equality+OR+inheritance+rights)+when:30d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "WOMEN_MONEY_CAREER"),
    "Medium Personal Finance": ("https://medium.com/feed/tag/personal-finance", "WORLD", "en", "WOMEN_MONEY_CAREER"),
    "Medium Women In Tech": ("https://medium.com/feed/tag/women-in-tech", "WORLD", "en", "WOMEN_MONEY_CAREER"),
    "GNews ET Wealth & Moneycontrol PF": ("https://news.google.com/rss/search?q=(site:economictimes.indiatimes.com/wealth+OR+site:moneycontrol.com/news/business/personal-finance)+SIP+OR+tax+OR+gold+OR+insurance+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "WOMEN_MONEY_CAREER"),

    # --- 17. PINK-ONLY FILMING, PORTRAITS & PHOTOGRAPHY (bucket='FILMING_PORTRAITS') ---
    "PetaPixel": ("https://petapixel.com/feed/", "WORLD", "en", "FILMING_PORTRAITS"),
    "Fstoppers": ("https://fstoppers.com/rss.xml", "WORLD", "en", "FILMING_PORTRAITS"),
    "DIY Photography": ("https://www.diyphotography.net/feed/", "WORLD", "en", "FILMING_PORTRAITS"),
    "Digital Photography School": ("https://digital-photography-school.com/feed/", "WORLD", "en", "FILMING_PORTRAITS"),
    "Medium Photography": ("https://medium.com/feed/tag/photography", "WORLD", "en", "FILMING_PORTRAITS"),

    # --- 18. PINK-ONLY HOME, DECOR, PLANTS & LIVING (bucket='HOME_LIVING') ---
    "Becoming Minimalist": ("https://www.becomingminimalist.com/feed/", "WORLD", "en", "HOME_LIVING"),
    "GNews Indian Home Decor & Plants": ("https://news.google.com/rss/search?q=site:architecturaldigest.in+OR+site:beautifulhomes.asianpaints.com+OR+site:apartmenttherapy.com+OR+site:thespruce.com+decor+OR+plants+OR+declutter+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "HOME_LIVING"),

    # --- 19. OWLS-ONLY LITRPG, PROGRESSION FANTASY & SFF (bucket='LITRPG_SFF') ---
    "Reactor Mag SFF": ("https://reactormag.com/feed", "WORLD", "en", "LITRPG_SFF"),
    "Royal Road Blog": ("https://www.royalroad.com/blog/feed", "WORLD", "en", "LITRPG_SFF"),
    "GNews LitRPG & Progression": ("https://news.google.com/rss/search?q=(LitRPG+OR+\"progression+fantasy\"+OR+webnovel+OR+xianxia+OR+\"Royal+Road\")+when:30d&hl=en-IN&gl=IN&ceid=IN:en", "WORLD", "en", "LITRPG_SFF"),

    # --- 20. EXPANDED INTERNATIONAL & INDIAN SPORTS (bucket='SPORTS') ---
    "BBC Sport Main": ("https://feeds.bbci.co.uk/sport/rss.xml", "WORLD", "en", "SPORTS"),
    "BBC Sport Football": ("https://feeds.bbci.co.uk/sport/football/rss.xml", "WORLD", "en", "SPORTS"),
    "BBC Sport Cricket": ("https://feeds.bbci.co.uk/sport/cricket/rss.xml", "WORLD", "en", "SPORTS"),
    "BBC Sport Motorsport": ("https://feeds.bbci.co.uk/sport/motorsport/rss.xml", "WORLD", "en", "SPORTS"),
    "BBC Sport Tennis": ("https://feeds.bbci.co.uk/sport/tennis/rss.xml", "WORLD", "en", "SPORTS"),
    "GNews Sportstar & ChessBase India": ("https://news.google.com/rss/search?q=site:sportstar.thehindu.com+OR+site:chessbase.in+OR+site:cricbuzz.com+OR+site:autosport.com+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "SPORTS"),

    # --- 21. OWLS-ONLY NIGHT TECH, CYBER/UPI SAFETY & PRODUCTIVITY (bucket='NIGHT_TECH') ---
    "BleepingComputer": ("https://www.bleepingcomputer.com/feed/", "WORLD", "en", "NIGHT_TECH"),
    "The Hacker News": ("https://feeds.feedburner.com/TheHackersNews", "WORLD", "en", "NIGHT_TECH"),
    "Lifehacker": ("https://lifehacker.com/rss", "WORLD", "en", "NIGHT_TECH"),
    "The Verge Night": ("https://www.theverge.com/rss/index.xml", "WORLD", "en", "NIGHT_TECH"),
    "Ars Technica Night": ("https://feeds.arstechnica.com/arstechnica/index", "WORLD", "en", "NIGHT_TECH"),
    "TechRadar": ("https://www.techradar.com/feeds.xml", "WORLD", "en", "NIGHT_TECH"),
    "Hacker News Frontpage": ("https://hnrss.org/frontpage?count=15", "WORLD", "en", "NIGHT_TECH"),
    "Hacker News Ask": ("https://hnrss.org/ask?count=12", "WORLD", "en", "NIGHT_TECH"),
    "Lemmy Technology": ("https://lemmy.world/feeds/c/technology.xml?sort=Hot", "WORLD", "en", "NIGHT_TECH"),
    "GNews Indian Tech & Scams": ("https://news.google.com/rss/search?q=(site:gadgets360.com+OR+site:beebom.com)+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "NIGHT_TECH"),
    "GNews India UPI & Cyber Scams": ("https://news.google.com/rss/search?q=(\"UPI+scam\"+OR+\"cyber+fraud\"+OR+\"digital+arrest\")+India+when:7d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "NIGHT_TECH"),

    # --- 22. OWLS-ONLY SCIENCE, SPACE, HISTORY, BOOKS & KOLKATA LORE (bucket='NIGHT_CURIOSITY') ---
    "Quanta Magazine": ("https://api.quantamagazine.org/feed/", "WORLD", "en", "NIGHT_CURIOSITY"),
    "Atlas Obscura": ("https://www.atlasobscura.com/feeds/latest", "WORLD", "en", "NIGHT_CURIOSITY"),
    "ScienceDaily Strange & Offbeat": ("https://www.sciencedaily.com/rss/strange_offbeat.xml", "WORLD", "en", "NIGHT_CURIOSITY"),
    "ScienceDaily Science": ("https://www.sciencedaily.com/rss/top/science.xml", "WORLD", "en", "NIGHT_CURIOSITY"),
    "Phys.org Curiosity": ("https://phys.org/rss-feed/", "WORLD", "en", "NIGHT_CURIOSITY"),
    "Space.com": ("https://www.space.com/feeds/all", "WORLD", "en", "NIGHT_CURIOSITY"),
    "Lemmy TodayILearned": ("https://lemmy.world/feeds/c/todayilearned.xml?sort=Hot", "WORLD", "en", "NIGHT_CURIOSITY"),
    "Lemmy Books": ("https://lemmy.world/feeds/c/books.xml?sort=Hot", "WORLD", "en", "NIGHT_CURIOSITY"),
    "GNews My Kolkata & LBB Kolkata": ("https://news.google.com/rss/search?q=site:telegraphindia.com/my-kolkata+OR+site:lbb.in/kolkata+when:14d&hl=en-IN&gl=IN&ceid=IN:en", "WEST_BENGAL", "en", "NIGHT_CURIOSITY"),
    "Aeon Essays": ("https://aeon.co/feed.rss", "WORLD", "en", "NIGHT_CURIOSITY"),
    "Smithsonian Magazine": ("https://www.smithsonianmag.com/rss/latest_articles/", "WORLD", "en", "NIGHT_CURIOSITY"),
    "Live Science": ("https://www.livescience.com/feeds/all", "WORLD", "en", "NIGHT_CURIOSITY"),
    "NASA Breaking News": ("https://www.nasa.gov/rss/dyn/breaking_news.rss", "WORLD", "en", "NIGHT_CURIOSITY"),

    # --- 23. DAILY RASHIFAL & ASTROLOGY (bucket='ASTROLOGY' for Morning & Owl's Box) ---
    "GNews Daily Bengali Rashifal": ("https://news.google.com/rss/search?q=(Rashifal+OR+\"Ajker+Rashifal\"+OR+রাশিফল)+(Bengali+OR+Kolkata+OR+West+Bengal)+when:2d&hl=bn&gl=IN&ceid=IN:bn", "WEST_BENGAL", "bn", "ASTROLOGY"),
    "GNews India Daily Horoscope": ("https://news.google.com/rss/search?q=(\"daily+horoscope\"+OR+\"today+rashifal\")+India+when:2d&hl=en-IN&gl=IN&ceid=IN:en", "INDIA", "en", "ASTROLOGY"),
}

# Sites without official public RSS feeds (ONLY scraped on MORNING / EVENING hard-news runs)
# Format: "Source Name": (url, region, lang_code, min_chars)
HTML_SCRAPE_SOURCES = {
    # --- West Bengal & Kolkata Major Bengali & English Dailies ---
    "Anandabazar Front Page": (
        "https://www.anandabazar.com/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Anandabazar Kolkata": (
        "https://www.anandabazar.com/kolkata",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Anandabazar West Bengal": (
        "https://www.anandabazar.com/west-bengal",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Anandabazar Sports": (
        "https://www.anandabazar.com/sports",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Telegraph Front Page": (
        "https://www.telegraphindia.com/",
        "WEST_BENGAL",
        "en",
        20,
    ),
    "Telegraph Kolkata": (
        "https://www.telegraphindia.com/west-bengal/kolkata",
        "WEST_BENGAL",
        "en",
        20,
    ),
    "Telegraph West Bengal": (
        "https://www.telegraphindia.com/west-bengal",
        "WEST_BENGAL",
        "en",
        20,
    ),
    "Bartaman Patrika": (
        "https://bartamanpatrika.com/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Ei Samay Front Page": (
        "https://eisamay.com/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Ei Samay Kolkata": (
        "https://eisamay.com/west-bengal-news/kolkata-news",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Sangbad Pratidin Front Page": (
        "https://www.sangbadpratidin.in/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "ABP Ananda Front Page": (
        "https://bengali.abplive.com/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Ei Samay West Bengal": (
        "https://eisamay.com/west-bengal-news",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Aajkaal": (
        "https://www.aajkaal.in/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Millennium Post Bengal": (
        "https://www.millenniumpost.in/bengal",
        "WEST_BENGAL",
        "en",
        20,
    ),
    # --- North Bengal (Uttarbanga) & West Bengal District Dailies ---
    "Uttarbanga Sambad": (
        "https://uttarbangasambad.com/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Manbhum Sambad": (
        "https://manbhumsambad.com/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    # --- West Bengal & Kolkata TV News Portals ---
    "TV9 Bangla Front Page": (
        "https://tv9bangla.com/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Zee 24 Ghanta Front Page": (
        "https://www.zee24ghanta.com/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "News18 Bangla Front Page": (
        "https://bengali.news18.com/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "TV9 Bangla Kolkata": (
        "https://tv9bangla.com/kolkata",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "TV9 Bangla WB": (
        "https://tv9bangla.com/west-bengal",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Zee 24 Ghanta Kolkata": (
        "https://www.zee24ghanta.com/west-bengal/kolkata",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Zee 24 Ghanta WB": (
        "https://www.zee24ghanta.com/west-bengal",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "News18 Bangla Kolkata": (
        "https://bengali.news18.com/kolkata/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "News18 Bangla WB": (
        "https://bengali.news18.com/west-bengal/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Republic Bangla": (
        "https://www.republicbangla.co.in/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "R Plus News": (
        "https://rplus.in/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Calcutta News": (
        "https://calcuttanews.tv/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "High News Bangla": (
        "https://highnews.in/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Aakash Aath": (
        "https://aakashaath.com/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    # --- Other West Bengal & Kolkata Bengali, Hindi & Urdu Dailies ---
    "Ganashakti": (
        "https://ganashakti.com/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Puber Kalom": (
        "https://puberkalom.com/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Jugasankha": (
        "https://jugasankha.com/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Kolkata 24x7": (
        "https://kolkata24x7.in/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Jago Bangla": (
        "https://jagobangla.in/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Ganadabi": (
        "https://ganadabi.com/",
        "WEST_BENGAL",
        "bn",
        14,
    ),
    "Sanmarg Kolkata": (
        "https://sanmarg.in/",
        "WEST_BENGAL",
        "hi",
        16,
    ),
    "Vishwamitra Kolkata": (
        "https://dainikvishwamitra.com/",
        "WEST_BENGAL",
        "hi",
        16,
    ),
    "Taaza TV Kolkata": (
        "https://taazatv.com/",
        "WEST_BENGAL",
        "hi",
        16,
    ),
    "Akhbar-e-Mashriq": (
        "https://akhbarmashriq.com/",
        "WEST_BENGAL",
        "ur",
        16,
    ),
    # --- Non-RSS National & Global Portals ---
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
    resp = _INGEST_HTTP.get(feed_url, headers=HEADERS, timeout=(4, timeout))
    resp.raise_for_status()
    feed = feedparser.parse(resp.content)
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
    # Bluesky & Mastodon native RSS items often omit <title> and store post copy in <description>
    if len(title) < 10 and len(summary) >= 15:
      snippet = summary[:140]
      cut = snippet.rfind(" ")
      title = (snippet[:cut] if cut >= 40 else snippet).strip(" -:|,;")
    if not title or not url or len(title) < 10:
      continue

    pub_dt = parse_rss_entry_dt(entry)
    if pub_dt is not None:
      age_hours = (now_utc - pub_dt).total_seconds() / 3600.0
      # Enforce time cap strictly on breaking NEWS, OFFICIAL_METRICS & live SPORTS; evergreen non-news has NO age cap
      if bucket in ("NEWS", "OFFICIAL_METRICS", "SPORTS") and max_age_hours and age_hours > max_age_hours:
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
    futs = {yt_pool.submit(_fetch_one, lbl, cid, reg): lbl for lbl, cid, reg in resolved_list}
    for fut in as_completed(futs):
      try:
        out.extend(fut.result() or [])
      except Exception as exc:
        print(f"[Step 1 | YT Anime Skip] {futs[fut]} ({type(exc).__name__}: {str(exc)[:80]})", flush=True)

  return out


YOUTUBE_CREATOR_CHANNELS = [
    # Existing entries
    ("YT Atanur Rannaghar", "@AtanurRannaghar", "WEST_BENGAL", "bn", "FOOD"),
    ("YT Smitha Deepak", "@SmithaDepak", "INDIA", "en", "BEAUTY_FASHION"),
    ("YT Anaysa", "@Anaysa", "INDIA", "en", "BEAUTY_FASHION"),
    ("YT Dr Aanchal MD", "@DrAanchalMD", "INDIA", "en", "WOMEN_HEALTH_MIND"),
    ("YT Rajyog Channel", "@rajyogchannel", "WEST_BENGAL", "bn", "ASTROLOGY"),

    # OTT_ANIME
    ("YT BNF TV", "@BNFTV", "INDIA", "hi", "OTT_ANIME"),
    ("YT AnimeTM Talks", "@AnimeTMTalks", "INDIA", "hi", "OTT_ANIME"),
    ("YT PJ Explained", "@PJExplained", "INDIA", "hi", "OTT_ANIME"),
    ("YT Tried and Refused Productions", "@TriedRefusedProductions", "INDIA", "en", "OTT_ANIME"),
    ("YT ComicVerse", "@ComicVerse", "INDIA", "hi", "OTT_ANIME"),
    ("YT Gigguk", "@gigguk", "WORLD", "en", "OTT_ANIME"),

    # BEAUTY_FASHION
    ("YT Shreya Jain", "@ShreyaJain", "INDIA", "en", "BEAUTY_FASHION"),
    ("YT Komal Pandey", "@KomalPandeyOfficial", "INDIA", "en", "BEAUTY_FASHION"),
    ("YT Debasree Banerjee", "@DebasreeBanerjee", "INDIA", "en", "BEAUTY_FASHION"),
    ("YT Super Style Tips", "@SuperStyleTips", "INDIA", "hi", "BEAUTY_FASHION"),
    ("YT Sohini Chanda", "@SohiniChanda", "WEST_BENGAL", "bn", "BEAUTY_FASHION"),

    # FOOD
    ("YT Bong Eats", "@BongEats", "WEST_BENGAL", "en", "FOOD"),
    ("YT Kolkata Foody", "@kolkatafoody", "WEST_BENGAL", "bn", "FOOD"),
    ("YT Foodyy Bangali", "@FoodyyBangali", "WEST_BENGAL", "bn", "FOOD"),
    ("YT Kabitas Kitchen", "@KabitasKitchen", "INDIA", "hi", "FOOD"),
    ("YT Ranveer Brar", "@ChefRanveer", "INDIA", "hi", "FOOD"),

    # LITRPG_SFF
    ("YT Daniel Greene", "@DanielGreeneReviews", "WORLD", "en", "LITRPG_SFF"),
    ("YT Merphy Napier", "@MerphyNapier", "WORLD", "en", "LITRPG_SFF"),
    ("YT Captured in Words", "@CapturedInWords", "WORLD", "en", "LITRPG_SFF"),

    # SPORTS
    ("YT Talk Football HD", "@TalkFootballHD", "INDIA", "en", "SPORTS"),
    ("YT Dhanraj Dhurve", "@DhanrajDhurve", "INDIA", "hi", "SPORTS"),
    ("YT Aakash Chopra", "@CricketAakash", "INDIA", "hi", "SPORTS"),
    ("YT Formula 1", "@Formula1", "WORLD", "en", "SPORTS"),

    # TRAVEL
    ("YT Tanya Khanijow", "@TanyaKhanijow", "INDIA", "en", "TRAVEL"),
    ("YT Kritika Goel", "@KritikaGoel", "INDIA", "en", "TRAVEL"),
    ("YT Traveller Sunita", "@TravellerSunita", "WEST_BENGAL", "bn", "TRAVEL"),
    ("YT Monkey Magic", "@MonkeyMagic", "INDIA", "hi", "TRAVEL"),

    # WOMEN_WINS
    ("YT Faye D Souza", "@FayeDSouza", "INDIA", "en", "WOMEN_WINS"),
    ("YT Barkha Dutt Mojo Story", "@MojoStory", "INDIA", "en", "WOMEN_WINS"),
    ("YT We The Women", "@WeTheWomenAsia", "INDIA", "en", "WOMEN_WINS"),

    # WOMEN_FITNESS
    ("YT Chloe Ting", "@ChloeTing", "WORLD", "en", "WOMEN_FITNESS"),
    ("YT Blogilates", "@blogilates", "WORLD", "en", "WOMEN_FITNESS"),
    ("YT Yasmin Karachiwala", "@YasminKarachiwala", "INDIA", "en", "WOMEN_FITNESS"),

    # WOMEN_NUTRITION
    ("YT Rujuta Diwekar", "@RujutaDiwekarOfficial", "INDIA", "en", "WOMEN_NUTRITION"),
    ("YT Pooja Makhija", "@PoojaMakhija", "INDIA", "en", "WOMEN_NUTRITION"),
    ("YT Pick Up Limes", "@PickUpLimes", "WORLD", "en", "WOMEN_NUTRITION"),

    # WOMEN_MONEY_CAREER
    ("YT CA Rachana Ranade", "@CARachanaRanade", "INDIA", "en", "WOMEN_MONEY_CAREER"),
    ("YT Neha Nagar", "@nehanagar", "INDIA", "hi", "WOMEN_MONEY_CAREER"),
    ("YT Anushka Rathod", "@AnushkaRathodFinance", "INDIA", "en", "WOMEN_MONEY_CAREER"),
    ("YT Shreyaa Kapoor", "@shreyaakapoor", "INDIA", "en", "WOMEN_MONEY_CAREER"),

    # WOMEN_HEALTH_MIND
    ("YT Dr Cuterus", "@DrCuterus", "INDIA", "en", "WOMEN_HEALTH_MIND"),
    ("YT Doctorly", "@Doctorly", "WORLD", "en", "WOMEN_HEALTH_MIND"),
    ("YT Therapy in a Nutshell", "@TherapyinaNutshell", "WORLD", "en", "WOMEN_HEALTH_MIND"),

    # HOME_LIVING
    ("YT Her Happy Face", "@HerHappyFace", "INDIA", "en", "HOME_LIVING"),
    ("YT Simplifying Your Space", "@SimplifyingYourSpace", "INDIA", "en", "HOME_LIVING"),
    ("YT The Urban Fight", "@TheUrbanFight", "INDIA", "en", "HOME_LIVING"),

    # NIGHT_CURIOSITY
    ("YT Sunday Suspense", "@MirchiBangla", "WEST_BENGAL", "bn", "NIGHT_CURIOSITY"),
    ("YT Kurzgesagt", "@kurzgesagt", "WORLD", "en", "NIGHT_CURIOSITY"),
    ("YT Gaurav Thakur", "@GauravThakur-GSF", "INDIA", "hi", "NIGHT_CURIOSITY"),
    ("YT Veritaseum", "@veritasium", "WORLD", "en", "NIGHT_CURIOSITY"),

    # NIGHT_TECH
    ("YT Tech Burner", "@TechBurner", "INDIA", "hi", "NIGHT_TECH"),
    ("YT Trakin Tech", "@TrakinTech", "INDIA", "hi", "NIGHT_TECH"),
    ("YT Geekyranjit", "@geekyranjit", "INDIA", "en", "NIGHT_TECH"),
    ("YT Marques Brownlee", "@mkbhd", "WORLD", "en", "NIGHT_TECH"),
]



def fetch_youtube_creator_channels(wanted_buckets: set[str] | None = None) -> list[dict]:
  """Fetches latest videos from creator YouTube channels (cooking, beauty, derm, astrology) via cached RSS + GNews fallback."""
  cache: dict[str, str] = {}
  if os.path.isfile(YT_CACHE_PATH):
    try:
      with open(YT_CACHE_PATH, "r", encoding="utf-8") as cf:
        cache = json.load(cf) or {}
    except Exception:
      cache = {}

  dirty = False
  resolved: list[tuple[str, str, str, str, str]] = []
  for label, handle, reg, lang, bkt in YOUTUBE_CREATOR_CHANNELS:
    if wanted_buckets and bkt not in wanted_buckets:
      continue
    before = handle in cache
    cid = _resolve_yt_channel_id(handle, cache)
    if not before and handle in cache:
      dirty = True
    resolved.append((label, cid, reg, lang, bkt))

  if dirty:
    os.makedirs(os.path.dirname(YT_CACHE_PATH), exist_ok=True)
    try:
      with open(YT_CACHE_PATH, "w", encoding="utf-8") as cf:
        json.dump(cache, cf, indent=2, ensure_ascii=False)
    except OSError:
      pass

  out: list[dict] = []

  def _fetch_creator(label: str, cid: str, reg: str, lang: str, bkt: str) -> list[dict]:
    if cid:
      items = parse_single_rss(
          label,
          f"https://www.youtube.com/feeds/videos.xml?channel_id={cid}",
          reg,
          lang,
          bkt,
          720.0,
          allow_gnews_fallback=False,
          timeout=8,
      )
      if items:
        return items[:6]
    clean_lbl = label.replace("YT ", "").strip()
    q_enc = quote_plus(f'"{clean_lbl}" YouTube when:30d')
    return parse_single_rss(
        label,
        f"https://news.google.com/rss/search?q={q_enc}&hl=en-IN&gl=IN&ceid=IN:en",
        reg,
        lang,
        bkt,
        720.0,
        allow_gnews_fallback=False,
        timeout=8,
    )[:4]

  with ThreadPoolExecutor(max_workers=5) as c_pool:
    futs = {
        c_pool.submit(_fetch_creator, lbl, cid, reg, lg, bkt): lbl
        for lbl, cid, reg, lg, bkt in resolved
    }
    for fut in as_completed(futs):
      try:
        out.extend(fut.result() or [])
      except Exception as exc:
        print(f"[Step 1 | YT Creator Skip] {futs[fut]} ({type(exc).__name__}: {str(exc)[:80]})", flush=True)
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
      ("r/LitRPG", "WORLD", "LITRPG_SFF"),
      ("r/ProgressionFantasy", "WORLD", "LITRPG_SFF"),
      ("r/IndianSports", "INDIA", "SPORTS"),
      ("r/IndianFootball", "INDIA", "SPORTS"),
      ("r/f1india", "INDIA", "SPORTS"),
      ("r/SoloTravel_India", "INDIA", "TRAVEL"),
      ("r/kolkata", "WEST_BENGAL", "NIGHT_CURIOSITY"),
      ("r/IndianFood", "INDIA", "FOOD"),
      ("r/TwoXIndia", "INDIA", "WOMEN_WINS"),
      ("r/xxfitness", "WORLD", "WOMEN_FITNESS"),
      ("r/HealthyFood", "WORLD", "WOMEN_NUTRITION"),
      ("r/PersonalFinanceIndia", "INDIA", "WOMEN_MONEY_CAREER"),
      ("r/MentalHealthIndia", "INDIA", "WOMEN_HEALTH_MIND"),
      ("r/PCOS", "WORLD", "WOMEN_HEALTH_MIND"),
      ("r/WomensHealth", "WORLD", "WOMEN_HEALTH_MIND"),
      ("r/IndianHomeDecor", "INDIA", "HOME_LIVING"),
      ("r/IndianBooks", "INDIA", "NIGHT_CURIOSITY"),
      ("r/gadgets", "WORLD", "NIGHT_TECH"),
      ("r/sleep", "WORLD", "NIGHT_CURIOSITY"),
      ("r/todayilearned", "WORLD", "NIGHT_CURIOSITY"),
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


def fetch_social_media_pulse(mode: str) -> list[dict]:
  """Pulls free public social posts via FxTwitter (X), Bluesky native RSS, and Mastodon tags (zero paid APIs)."""
  # Format: (label, url, region, bucket, max_age_hours)
  if mode == "NEWS":
    feeds = [
        # X / Twitter official Indian & global wire handles via FxTwitter
        ("X @PIB_India", "https://fxtwitter.com/PIB_India/feed.xml?count=12&safe=1", "INDIA", "NEWS", 24.0),
        ("X @IMDWeather", "https://fxtwitter.com/IMDWeather/feed.xml?count=10&safe=1", "INDIA", "NEWS", 24.0),
        ("X @isro", "https://fxtwitter.com/isro/feed.xml?count=10&safe=1", "INDIA", "NEWS", 48.0),
        ("X @KolkataPolice", "https://fxtwitter.com/KolkataPolice/feed.xml?count=10&safe=1", "WEST_BENGAL", "NEWS", 24.0),
        ("X @ANI", "https://fxtwitter.com/ANI/feed.xml?count=15&safe=1", "INDIA", "NEWS", 24.0),
        ("X @PTI_News", "https://fxtwitter.com/PTI_News/feed.xml?count=15&safe=1", "INDIA", "NEWS", 24.0),
        # Bluesky native public RSS handles
        ("Bluesky @thehindu.com", "https://bsky.app/profile/thehindu.com/rss", "INDIA", "NEWS", 24.0),
        ("Bluesky @thenewsminute.com", "https://bsky.app/profile/thenewsminute.com/rss", "INDIA", "NEWS", 24.0),
        ("Bluesky @cseindia", "https://bsky.app/profile/cseindia.bsky.social/rss", "INDIA", "NEWS", 48.0),
        ("Bluesky @nytimes.com", "https://bsky.app/profile/nytimes.com/rss", "WORLD", "NEWS", 24.0),
    ]
  elif mode == "PINK_BULLETIN":
    feeds = [
        ("X @NetflixIndia", "https://fxtwitter.com/NetflixIndia/feed.xml?count=10&safe=1", "INDIA", "OTT_ANIME", 168.0),
        ("X @PrimeVideoIN", "https://fxtwitter.com/PrimeVideoIN/feed.xml?count=10&safe=1", "INDIA", "OTT_ANIME", 168.0),
        ("X @hoichoitv", "https://fxtwitter.com/hoichoitv/feed.xml?count=10&safe=1", "WEST_BENGAL", "OTT_ANIME", 168.0),
        ("Mastodon #skincare", "https://mastodon.social/tags/skincare.rss", "WORLD", "BEAUTY_FASHION", 168.0),
        ("Mastodon #photography", "https://mastodon.social/tags/photography.rss", "WORLD", "FILMING_PORTRAITS", 168.0),
        ("Mastodon #books", "https://mastodon.social/tags/books.rss", "WORLD", "OTT_ANIME", 168.0),
        ("Mastodon #fashion", "https://mastodon.social/tags/fashion.rss", "WORLD", "BEAUTY_FASHION", 168.0),
    ]
  else:  # OWLS_BOX
    feeds = [
        ("X @NetflixIndia", "https://fxtwitter.com/NetflixIndia/feed.xml?count=10&safe=1", "INDIA", "OTT_ANIME", 168.0),
        ("X @PrimeVideoIN", "https://fxtwitter.com/PrimeVideoIN/feed.xml?count=10&safe=1", "INDIA", "OTT_ANIME", 168.0),
        ("X @hoichoitv", "https://fxtwitter.com/hoichoitv/feed.xml?count=10&safe=1", "WEST_BENGAL", "OTT_ANIME", 168.0),
        ("X @Crunchyroll", "https://fxtwitter.com/Crunchyroll/feed.xml?count=10&safe=1", "WORLD", "OTT_ANIME", 168.0),
        ("X @BCCI", "https://fxtwitter.com/BCCI/feed.xml?count=10&safe=1", "INDIA", "SPORTS", 72.0),
        ("X @ICC", "https://fxtwitter.com/ICC/feed.xml?count=10&safe=1", "WORLD", "SPORTS", 72.0),
        ("Mastodon #anime", "https://mastodon.social/tags/anime.rss", "WORLD", "OTT_ANIME", 168.0),
        ("Mastodon #litrpg", "https://mastodon.social/tags/litrpg.rss", "WORLD", "LITRPG_SFF", 336.0),
        ("Mastodon #cybersecurity", "https://mastodon.social/tags/cybersecurity.rss", "WORLD", "NIGHT_TECH", 168.0),
        ("Mastodon #science", "https://mastodon.social/tags/science.rss", "WORLD", "NIGHT_CURIOSITY", 168.0),
        ("Mastodon #cooking", "https://mastodon.social/tags/cooking.rss", "WORLD", "FOOD", 168.0),
    ]

  out: list[dict] = []
  with ThreadPoolExecutor(max_workers=10) as s_pool:
    futs = {
        s_pool.submit(parse_single_rss, lbl, url, reg, "en", bkt, max_h, False, 6): lbl
        for lbl, url, reg, bkt, max_h in feeds
    }
    for fut in as_completed(futs):
      try:
        res = fut.result() or []
        if res:
          out.extend(res[:8])
      except Exception as exc:
        print(f"[Step 1 | Social Pulse Skip] {futs[fut]} ({type(exc).__name__}: {str(exc)[:80]})", flush=True)
  print(f"[Step 1 | Social Pulse ({mode})] Captured {len(out)} posts across X (FxTwitter), Bluesky & Mastodon.", flush=True)
  return out


X_VIP_PROFILES_PATH = os.path.join("assets", "x_vip_profiles.json")


def _load_x_vip_batches(mode: str) -> list[dict]:
  if not os.path.isfile(X_VIP_PROFILES_PATH):
    return []
  try:
    with open(X_VIP_PROFILES_PATH, "r", encoding="utf-8") as f:
      data = json.load(f) or {}
    return [b for b in (data.get(mode) or []) if isinstance(b, dict) and b.get("enabled", True)]
  except Exception as exc:
    print(f"[Step 1 | X VIP Config Warning] Could not read {X_VIP_PROFILES_PATH}: {exc}", flush=True)
    return []


def fetch_ddgs_x_pulse(mode: str, blueprint: dict | None = None) -> list[dict]:
  """Resilient VIP X (via FxTwitter RSS) + clean DDGS open-web/news funnel (zero dead site:x.com queries)."""
  now_iso = datetime.now(timezone.utc).isoformat()
  out: list[dict] = []
  seen_urls: set[str] = set()
  source_counts: dict[str, int] = {}

  # 1. Fetch VIP X handles directly via FxTwitter RSS (works reliably where DDGS site:x.com returns 0)
  tlim_hours = {"d": 24.0, "w": 168.0, "m": 720.0}
  vip_jobs: list[tuple[str, str, str, str, float]] = []
  seen_vip_handles: set[str] = set()
  for batch in _load_x_vip_batches(mode):
    reg = str(batch.get("region") or "INDIA")
    bkt = str(batch.get("bucket") or "NEWS")
    max_h = tlim_hours.get(str(batch.get("timelimit") or ("d" if mode == "NEWS" else "w")).lower(), 48.0)
    for raw_h in (batch.get("handles") or []):
      handle = str(raw_h).lstrip("@").strip()
      if handle and handle.lower() not in seen_vip_handles:
        seen_vip_handles.add(handle.lower())
        vip_jobs.append((handle, f"https://fxtwitter.com/{handle}/feed.xml?count=8&safe=1", reg, bkt, max_h))

  if vip_jobs:
    vip_added = 0
    vip_zero = 0

    def _fetch_vip_handle(h: str, u: str, reg: str, bkt: str, mh: float) -> list[dict]:
      time.sleep(0.35)
      rows = parse_single_rss(f"X VIP @{h}", u, reg, "en", bkt, mh, False, 12)
      if not rows:
        alt_u = u.replace("https://fxtwitter.com/", "https://fixupx.com/")
        rows = parse_single_rss(f"X VIP @{h}", alt_u, reg, "en", bkt, mh, False, 12)
      return rows

    with ThreadPoolExecutor(max_workers=2) as v_pool:
      v_futs = {
          v_pool.submit(_fetch_vip_handle, h, u, reg, bkt, mh): h
          for h, u, reg, bkt, mh in vip_jobs
      }
      for fut in as_completed(v_futs):
        try:
          rows_v = fut.result() or []
          if not rows_v:
            vip_zero += 1
          for it in rows_v[:3]:
            u = str(it.get("url") or "").strip()
            if u and u not in seen_urls:
              seen_urls.add(u)
              out.append(it)
              vip_added += 1
        except Exception:
          vip_zero += 1
          continue
    source_counts["X VIP (FxTwitter)"] = vip_added
    print(
        f"[Step 1 | X VIP FxTwitter ({mode})] Captured {vip_added} posts across {len(vip_jobs)} VIP handles "
        f"({vip_zero} empty/throttled).",
        flush=True,
    )

  # 2. Run clean DDGS news/web queries (NO site:x.com or bloated OR chains that trip 'No results found.')
  try:
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
  except ImportError:
    try:
      from duckduckgo_search import DDGS
      DDGSException = RatelimitException = TimeoutException = Exception
    except ImportError:
      print("[Step 1 | DDGS Funnel] DDGS skipped (install with: pip install -U ddgs).", flush=True)
      return out

  # Task tuple: (kind: "text"|"news", label, query, region, bucket, timelimit, max_res)
  tasks: list[tuple[str, str, str, str, str, str, int]] = []
  if mode == "NEWS":
    mkt_tlim = "w" if datetime.now(IST).weekday() >= 5 else "d"
    tasks.extend([
        ("news", "DDGS News Kolkata", "Kolkata Bengal news", "WEST_BENGAL", "NEWS", "d", 8),
        ("news", "DDGS News India", "India news", "INDIA", "NEWS", "d", 8),
        ("news", "DDGS News Markets", "India gold Nifty market", "INDIA", "NEWS", mkt_tlim, 6),
        ("news", "DDGS News World", "world news", "WORLD", "NEWS", "d", 6),
    ])
  else:
    bone_cats = (blueprint or {}).get("bone_categories") or {}
    vetted_set = {str(x).lower() for x in ((blueprint or {}).get("vetted_health_categories") or [])}
    bkt_map = {
        "BEAUTY_WEATHER": "BEAUTY_FASHION",
        "FASHION": "BEAUTY_FASHION",
        "BEAUTY_GLOBAL": "BEAUTY_FASHION",
        "LADIES_GYM": "WOMEN_FITNESS",
        "EATING_HABITS": "WOMEN_NUTRITION",
        "SELFIE": "FILMING_PORTRAITS",
        "CINEMA": "OTT_ANIME",
        "OTT": "OTT_ANIME",
        "ANIME": "OTT_ANIME",
        "SPORTS_OTT": "SPORTS",
        "CULINARY": "FOOD",
        "REMEDY": "WOMEN_HEALTH_MIND" if mode == "PINK_BULLETIN" else "NIGHT_CURIOSITY",
        "WELLNESS": "NIGHT_TECH",
        "LATE_CURIOSITY_2": "NIGHT_CURIOSITY",
        "WOMEN_WINS": "WOMEN_WINS",
    }
    social_slots = (
        {"BEAUTY_WEATHER", "OTT", "WOMEN_WINS"}
        if mode == "PINK_BULLETIN"
        else {"ANIME", "CINEMA", "SPORTS_OTT"}
    )
    for slot_key, cat_label in bone_cats.items():
      is_vetted = (mode == "PINK_BULLETIN" and cat_label.lower() in vetted_set)
      if not is_vetted and slot_key not in social_slots:
        continue
      raw_c = re.sub(r"\([^)]*\)", "", str(cat_label or "")).strip()
      parts_c = [p.strip() for p in re.split(r"\s*(?:&|,|/)\s*", raw_c) if p.strip()]
      short_q = " ".join(parts_c[:2]).strip() or raw_c
      if not short_q:
        continue
      bkt = bkt_map.get(slot_key, "BEAUTY_FASHION" if mode == "PINK_BULLETIN" else "OTT_ANIME")
      if is_vetted:
        tasks.append(("text", f"DDGS Vetted:{slot_key}", f"{short_q} women health guide nhs mayo", "WORLD", "WOMEN_HEALTH_MIND", "m", 5))
      elif mode == "OWLS_BOX" and re.search(r"\b(litrpg|progression|xianxia|wuxia|isekai|cultivation)\b", cat_label, re.I):
        tasks.append(("text", f"DDGS Bone:{slot_key}", f"{short_q} LitRPG progression fantasy", "WORLD", "LITRPG_SFF", "m", 5))
      else:
        reg_c = "WEST_BENGAL" if "kolkata" in raw_c.lower() else ("INDIA" if mode == "PINK_BULLETIN" else "WORLD")
        tasks.append(("news", f"DDGS Bone:{slot_key}", f"{short_q} India", reg_c, bkt, "w", 5))

  consec_rl = 0
  consec_empty = 0

  try:
    with DDGS(timeout=10) as ddgs:
      for kind, lbl, q, reg, bkt, tlim, max_res in tasks:
        if consec_rl >= 2 or consec_empty >= 4:
          print("[Step 1 | DDGS Funnel] Stopping early after repeated empty/throttled queries.", flush=True)
          break
        added_here = 0
        try:
          if kind == "news":
            rows = ddgs.news(q, region="in-en", timelimit=tlim, max_results=max_res, backend="auto") or []
          else:
            rows = ddgs.text(q, region="in-en", timelimit=tlim, max_results=max_res, backend="auto") or []
          consec_rl = 0

          for r in rows:
            url = str(r.get("url") if kind == "news" else r.get("href") or "").strip()
            title = clean_text(str(r.get("title") or ""))
            body = clean_text(str(r.get("body") or ""))
            if not url or url in seen_urls:
              continue
            if len(title) < 10 and len(body) >= 15:
              title = body[:130]
            if len(title) < 10:
              continue

            seen_urls.add(url)
            pub_raw = str(r.get("date") or "").strip() if kind == "news" else ""
            pub_dt = parse_published_dt(pub_raw) if pub_raw else None
            src_lbl = f"{lbl} ({r.get('source')})" if (kind == "news" and r.get("source")) else lbl

            out.append({
                "article_id": make_id(url, title),
                "source": src_lbl[:80],
                "region": reg,
                "lang": "en",
                "bucket": bkt,
                "title": title,
                "summary": body[:600],
                "url": url,
                "published_at": pub_dt.isoformat() if pub_dt else now_iso,
                "fetched_at": now_iso,
            })
            added_here += 1
        except RatelimitException as exc:
          consec_rl += 1
          wait_s = 3.5 * consec_rl
          print(f"[Step 1 | DDGS RateLimit {consec_rl}/2] {lbl} ({str(exc)[:60]}); pausing {wait_s:.1f}s...", flush=True)
          time.sleep(wait_s)
          continue
        except (TimeoutException, DDGSException, Exception) as exc:
          print(f"[Step 1 | DDGS Skip] {lbl} ({str(exc)[:75]})", flush=True)

        source_counts[lbl] = added_here
        consec_empty = 0 if added_here > 0 else (consec_empty + 1)
        time.sleep(1.8)
  except Exception as exc:
    print(f"[Step 1 | DDGS Funnel Warning] Session closed early ({str(exc)[:80]})", flush=True)

  summary_str = " | ".join(f"{k}:{v}" for k, v in source_counts.items())
  print(f"[Step 1 | DDGS Funnel Summary ({mode})] Total: {len(out)} | {summary_str}", flush=True)
  return out


WIKI_HEADERS = {"User-Agent": "AINewsroomPulse/1.0 (local research bot)"}


def fetch_google_trends_india(mode: str, limit: int = 18) -> list[dict]:
  """Fetches India's live Trending Now RSS via XML ElementTree so nested <ht:news_item_url> resolves to the real article URL."""
  if mode == "PINK_BULLETIN":
    return []
  import xml.etree.ElementTree as ET

  now_iso = datetime.now(timezone.utc).isoformat()
  out: list[dict] = []
  try:
    resp = requests.get("https://trends.google.com/trending/rss?geo=IN", headers=HEADERS, timeout=10)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    ns = {"ht": "https://trends.google.com/trending/rss"}
    bkt = "NEWS" if mode == "NEWS" else "NIGHT_CURIOSITY"
    for item in root.findall(".//item")[:limit]:
      term = clean_text(item.findtext("title") or "")
      traffic = clean_text(item.findtext("ht:approx_traffic", namespaces=ns) or "")
      news_el = item.find("ht:news_item", namespaces=ns)
      news_title = clean_text(news_el.findtext("ht:news_item_title", namespaces=ns) or "") if news_el is not None else ""
      news_url = (news_el.findtext("ht:news_item_url", namespaces=ns) or "").strip() if news_el is not None else ""
      news_src = clean_text(news_el.findtext("ht:news_item_source", namespaces=ns) or "") if news_el is not None else ""
      if not news_url or "trends.google.com/trending/rss" in news_url:
        continue
      if not term:
        continue
      title_str = f"Trending IN ({traffic}): {term} — {news_title}" if news_title else f"Trending IN ({traffic}): {term}"
      reg = "WEST_BENGAL" if re.search(r"\b(kolkata|bengal|howrah|mamata|mohun|east\s+bengal)\b", title_str, re.I) else "INDIA"
      out.append({
          "article_id": make_id(news_url, title_str),
          "source": f"Google Trends IN ({news_src})" if news_src else "Google Trends IN",
          "region": reg,
          "lang": "en",
          "bucket": bkt,
          "title": title_str[:220],
          "summary": f"Live India search spike ({traffic or 'rising'}): {term}. {news_title}".strip()[:550],
          "url": news_url,
          "published_at": now_iso,
          "fetched_at": now_iso,
      })
  except Exception as exc:
    print(f"[Step 1 | Google Trends] Skipped ({str(exc)[:70]})", flush=True)
  print(f"[Step 1 | Google Trends IN] Captured {len(out)} trending items.", flush=True)
  return out


def fetch_gdelt_news(mode: str) -> list[dict]:
  """Queries GDELT 2.0 DOC API directly with proper User-Agent, 6.5s pacing & 429 retry (zero silent RateLimitError)."""
  if mode == "NEWS":
    specs = [
        ("GDELT India & Bengal", "(Kolkata OR \"West Bengal\" OR India) sourcecountry:IN sourcelang:eng", "INDIA", "NEWS", "24h", 18),
        ("GDELT World", "(geopolitics OR tariff OR economy OR summit OR conflict) sourcelang:eng", "WORLD", "NEWS", "24h", 12),
    ]
  elif mode == "PINK_BULLETIN":
    specs = [
        ("GDELT Women Health", "(wellness OR skincare OR nutrition) sourcecountry:IN sourcelang:eng", "INDIA", "WOMEN_HEALTH_MIND", "7d", 8),
        ("GDELT Women Leaders", "(women entrepreneur OR women scientist) sourcecountry:IN sourcelang:eng", "INDIA", "WOMEN_WINS", "7d", 8),
    ]
  else:
    specs = [
        ("GDELT Science Tech", "(cybersecurity OR ISRO OR space) sourcelang:eng", "WORLD", "NIGHT_TECH", "7d", 8),
        ("GDELT Global Sports", "(cricket OR football) sourcecountry:IN sourcelang:eng", "WORLD", "SPORTS", "48h", 8),
    ]

  now_iso = datetime.now(timezone.utc).isoformat()
  out: list[dict] = []
  seen: set[str] = set()
  gd_headers = {"User-Agent": "AINewsroomPulse/2.0 (Mozilla/5.0 compatible; research news aggregator)"}

  for idx_g, (lbl, q_str, reg, bkt, tspan, lim) in enumerate(specs):
    if idx_g > 0:
      time.sleep(6.5)
    params = {
        "query": q_str,
        "mode": "ArtList",
        "maxrecords": str(lim),
        "timespan": tspan,
        "format": "json",
        "sort": "DateDesc",
    }
    articles = []
    for attempt in range(2):
      try:
        resp = _INGEST_HTTP.get(
            "https://api.gdeltproject.org/api/v2/doc/doc",
            params=params,
            headers=gd_headers,
            timeout=(6, 25),
        )
        if resp.status_code == 429:
          if attempt == 0:
            time.sleep(10.0)
            continue
          print(f"[Step 1 | {lbl}] Skipped (HTTP 429 after retry)", flush=True)
          break
        if resp.status_code != 200:
          print(f"[Step 1 | {lbl}] Skipped (HTTP {resp.status_code})", flush=True)
          break
        txt = (resp.text or "").strip()
        if not txt.startswith("{"):
          if attempt == 0 and "limit" in txt.lower():
            time.sleep(10.0)
            continue
          print(f"[Step 1 | {lbl}] Skipped ({txt[:70]})", flush=True)
          break
        articles = (resp.json() or {}).get("articles") or []
        break
      except requests.exceptions.Timeout:
        if attempt == 0:
          time.sleep(4.0)
          continue
        print(f"[Step 1 | {lbl}] Skipped (ReadTimeout after 25s retry)", flush=True)
        break
      except Exception as exc:
        print(f"[Step 1 | {lbl}] Skipped ({type(exc).__name__}: {str(exc)[:70]})", flush=True)
        break

    for row in articles:
      url = str(row.get("url") or "").strip()
      title = clean_text(str(row.get("title") or ""))
      dom = str(row.get("domain") or lbl).strip()
      if not url or url in seen or len(title) < 12:
        continue
      seen.add(url)
      row_reg = "WEST_BENGAL" if (reg == "INDIA" and re.search(r"\b(kolkata|bengal|howrah|siliguri|asansol|mamata)\b", title, re.I)) else reg
      out.append({
          "article_id": make_id(url, title),
          "source": f"{lbl} ({dom})"[:80],
          "region": row_reg,
          "lang": "en",
          "bucket": bkt,
          "title": title[:220],
          "summary": f"GDELT indexed from {dom} ({row.get('sourcecountry', '')}).",
          "url": url,
          "published_at": now_iso,
          "fetched_at": now_iso,
      })
  print(f"[Step 1 | GDELT ({mode})] Captured {len(out)} articles.", flush=True)
  return out


def fetch_wikipedia_trending(mode: str, limit: int = 10) -> list[dict]:
  """Fetches yesterday's most-viewed English Wikipedia articles (Owl's Box curiosity only)."""
  if mode != "OWLS_BOX":
    return []
  now_utc = datetime.now(timezone.utc)
  yday = now_utc - timedelta(days=1)
  now_iso = now_utc.isoformat()
  bkt = "NIGHT_CURIOSITY"
  out: list[dict] = []
  skip_p = ("Main_Page", "Special:", "Wikipedia:", "Portal:", "File:", "Help:", "Category:", "Template:", "Draft:")
  try:
    pv_url = (
        f"https://wikimedia.org/api/rest_v1/metrics/pageviews/top/"
        f"en.wikipedia/all-access/{yday.strftime('%Y')}/{yday.strftime('%m')}/{yday.strftime('%d')}"
    )
    r = requests.get(pv_url, headers=WIKI_HEADERS, timeout=10)
    if r.status_code != 200:
      return []
    for art in (((r.json().get("items") or [{}])[0]).get("articles") or []):
      if len(out) >= limit:
        break
      slug = str(art.get("article") or "").strip()
      views = int(art.get("views") or 0)
      if not slug or slug.startswith(skip_p) or slug.lower() in ("search", "cookie_(informatique)"):
        continue
      try:
        sr = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote_plus(slug)}",
            headers=WIKI_HEADERS,
            timeout=6,
        )
        if sr.status_code != 200:
          continue
        sd = sr.json()
        title = clean_text(sd.get("title") or slug.replace("_", " "))
        extract = clean_text(sd.get("extract") or "")
        page_url = ((sd.get("content_urls") or {}).get("desktop") or {}).get("page") or f"https://en.wikipedia.org/wiki/{slug}"
        if len(extract) < 40:
          continue
        out.append({
            "article_id": make_id(page_url, title),
            "source": "Wikipedia Trending",
            "region": "WORLD",
            "lang": "en",
            "bucket": bkt,
            "title": f"Wikipedia Trending ({views:,} views): {title}",
            "summary": extract[:580],
            "url": page_url,
            "published_at": now_iso,
            "fetched_at": now_iso,
        })
      except Exception:
        continue
  except Exception as exc:
    print(f"[Step 1 | Wikipedia] Skipped ({str(exc)[:70]})", flush=True)
  print(f"[Step 1 | Wikipedia Trending] Captured {len(out)} summaries.", flush=True)
  return out


def fetch_europe_pmc_studies(mode: str, blueprint: dict | None = None) -> list[dict]:
  """Fetches peer-reviewed clinical study abstracts from Europe PMC (PubMed) with zero API keys."""
  now_iso = datetime.now(timezone.utc).isoformat()
  if mode == "PINK_BULLETIN":
    vetted = (blueprint or {}).get("vetted_health_categories") or []
    q = f"({re.sub(r'[&()/]+', ' ', str(vetted[0])).strip()}) AND women" if vetted else "(women health OR menstrual OR PCOS OR thyroid OR skin)"
    bkt = "WOMEN_HEALTH_MIND"
  elif mode == "OWLS_BOX":
    q = "(sleep quality OR circadian rhythm OR screen fatigue OR digestion OR stress recovery)"
    bkt = "NIGHT_CURIOSITY"
  else:
    q = "(public health OR infectious disease OR air pollution OR heatwave) AND India"
    bkt = "NEWS"

  out: list[dict] = []
  try:
    url = (
        f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
        f"query={quote_plus(q + ' AND HAS_ABSTRACT:Y')}&format=json&resultType=core&pageSize=8&sort=P_PDATE_D%20desc"
    )
    resp = requests.get(url, headers=HEADERS, timeout=10)
    if resp.status_code == 200:
      for res in ((resp.json().get("resultList") or {}).get("result") or []):
        title = clean_text(str(res.get("title") or ""))
        abstract = clean_text(str(res.get("abstractText") or ""))
        pmid = str(res.get("pmid") or res.get("id") or "").strip()
        src = str(res.get("source") or "MED").strip()
        link = f"https://europepmc.org/article/{src}/{pmid}" if pmid else ""
        if len(title) < 15 or not link:
          continue
        journal = clean_text(str(res.get("journalTitle") or "Europe PMC"))
        out.append({
            "article_id": make_id(link, title),
            "source": f"PubMed/EPMC ({journal})"[:80],
            "region": "WORLD",
            "lang": "en",
            "bucket": bkt,
            "title": f"Clinical Study: {title[:195]}",
            "summary": abstract[:580],
            "url": link,
            "published_at": now_iso,
            "fetched_at": now_iso,
        })
  except Exception as exc:
    print(f"[Step 1 | Europe PMC] Skipped ({str(exc)[:70]})", flush=True)
  print(f"[Step 1 | Europe PMC ({mode})] Captured {len(out)} peer-reviewed studies.", flush=True)
  return out


def fetch_arxiv_science(mode: str, limit: int = 8) -> list[dict]:
  """Fetches fresh AI, space & astrophysics preprints via fast rss.arxiv.org first, falling back to export API."""
  if mode == "PINK_BULLETIN":
    return []
  now_iso = datetime.now(timezone.utc).isoformat()
  bkt = "NEWS" if mode == "NEWS" else "NIGHT_CURIOSITY"
  rss_cats = "cs.AI+astro-ph.EP+physics.pop-ph" if mode == "OWLS_BOX" else "cs.AI+cs.CR+astro-ph"
  api_cats = "cat:cs.AI+OR+cat:astro-ph.EP+OR+cat:physics.pop-ph" if mode == "OWLS_BOX" else "cat:cs.AI+OR+cat:cs.CR+OR+cat:astro-ph"
  arxiv_hdrs = {"User-Agent": "AINewsroomPulse/2.0 (mailto:research@ainewsroom.local)"}
  out: list[dict] = []

  endpoints = [
      (f"https://rss.arxiv.org/rss/{rss_cats}", (5, 10)),
      (f"https://export.arxiv.org/api/query?search_query={api_cats}&sortBy=submittedDate&sortOrder=descending&max_results={limit}", (6, 22)),
  ]
  for ep_url, t_out in endpoints:
    if out:
      break
    try:
      resp = _INGEST_HTTP.get(ep_url, headers=arxiv_hdrs, timeout=t_out)
      if resp.status_code != 200:
        continue
      feed = feedparser.parse(resp.content)
      for entry in (feed.entries or [])[:limit]:
        title = clean_text(entry.get("title", ""))
        link = str(entry.get("link") or "").strip()
        summ = clean_text(entry.get("summary", ""))
        if len(title) < 15 or not link:
          continue
        out.append({
            "article_id": make_id(link, title),
            "source": "arXiv Research",
            "region": "WORLD",
            "lang": "en",
            "bucket": bkt,
            "title": f"Science/AI Paper: {title[:195]}",
            "summary": summ[:580],
            "url": link,
            "published_at": now_iso,
            "fetched_at": now_iso,
        })
    except Exception as exc:
      print(f"[Step 1 | arXiv] Endpoint skipped ({str(exc)[:70]})", flush=True)
  print(f"[Step 1 | arXiv ({mode})] Captured {len(out)} preprints.", flush=True)
  return out


def fetch_local_searxng_pulse(mode: str, blueprint: dict | None = None) -> list[dict]:
  """Optional zero-limit local metasearch funnel (activates automatically if SEARXNG_URL env var is set)."""
  base_url = os.environ.get("SEARXNG_URL", "").strip().rstrip("/")
  if not base_url:
    return []
  now_iso = datetime.now(timezone.utc).isoformat()
  if mode == "NEWS":
    qs = [
        ("SearXNG Bengal", "Kolkata West Bengal breaking news", "WEST_BENGAL", "NEWS"),
        ("SearXNG India", "India breaking news", "INDIA", "NEWS"),
    ]
  else:
    bone_cats = (blueprint or {}).get("bone_categories") or {}
    qs = [
        (f"SearXNG:{k}", f"{re.sub(r'[&()/]+', ' ', str(v)).strip()} India", "INDIA", "BEAUTY_FASHION" if mode == "PINK_BULLETIN" else "NIGHT_CURIOSITY")
        for k, v in list(bone_cats.items())[:4]
    ]
  out: list[dict] = []
  for lbl, q, reg, bkt in qs:
    try:
      r = requests.get(
          f"{base_url}/search",
          params={"q": q, "format": "json", "categories": "news" if mode == "NEWS" else "general", "time_range": "day" if mode == "NEWS" else "week"},
          timeout=8,
      )
      if r.status_code != 200:
        continue
      for item in (r.json().get("results") or [])[:5]:
        u = str(item.get("url") or "").strip()
        t = clean_text(str(item.get("title") or ""))
        c = clean_text(str(item.get("content") or ""))
        if not u or len(t) < 12:
          continue
        out.append({
            "article_id": make_id(u, t),
            "source": lbl,
            "region": reg,
            "lang": "en",
            "bucket": bkt,
            "title": t[:220],
            "summary": c[:580],
            "url": u,
            "published_at": now_iso,
            "fetched_at": now_iso,
        })
    except Exception:
      continue
  print(f"[Step 1 | SearXNG ({mode})] Captured {len(out)} results.", flush=True)
  return out


def enrich_youtube_items_with_transcripts(items: list[dict], max_videos: int = 20) -> int:
  """Enriches fetched YouTube RSS items in-place with spoken transcripts (prioritizing creator channels over anime)."""
  try:
    from youtube_transcript_api import YouTubeTranscriptApi
  except ImportError:
    return 0

  ytt_api = YouTubeTranscriptApi()
  # Prioritize Food, Travel, Astrology, Beauty & Health creators so anime channels don't consume all slots
  ordered_items = sorted(
      items,
      key=lambda it: 0 if str(it.get("bucket") or "") in ("FOOD", "TRAVEL", "ASTROLOGY", "BEAUTY_FASHION", "WOMEN_HEALTH_MIND", "WOMEN_NUTRITION") else 1,
  )
  enriched = 0
  for it in ordered_items:
    if enriched >= max_videos:
      break
    url = str(it.get("url") or "")
    if "youtube.com/watch" not in url and "youtu.be/" not in url:
      continue
    if len(str(it.get("summary") or "")) >= 300:
      continue
    m_v = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    if not m_v:
      continue
    vid = m_v.group(1)
    try:
      if hasattr(ytt_api, "fetch"):
        fetched = ytt_api.fetch(vid, languages=["bn", "en", "en-IN", "hi"])
        text_parts = [getattr(s, "text", s.get("text", "") if isinstance(s, dict) else "") for s in fetched]
      else:
        fetched = YouTubeTranscriptApi.get_transcript(vid, languages=["bn", "en", "en-IN", "hi"])
        text_parts = [s.get("text", "") for s in fetched]
      transcript_snip = clean_text(" ".join(text_parts))[:580]
      if len(transcript_snip) >= 60:
        it["summary"] = transcript_snip
        enriched += 1
    except Exception:
      continue
  if enriched:
    print(f"[Step 1 | YouTube Transcripts] Enriched {enriched} YouTube items with spoken transcripts.", flush=True)
  return enriched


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


def _extract_html_page_headlines(
    html: str,
    target_url: str,
    source_name: str,
    region: str,
    lang: str,
    min_chars: int,
    seen_titles: set[str],
    source_items: list[dict],
    limit: int = 25,
):
  now_iso = datetime.now(timezone.utc).isoformat()
  soup = BeautifulSoup(html, "html.parser")

  # 1. Extract embedded JSON-LD or Next.js __NEXT_DATA__ headlines (rescues JS-heavy portals)
  for sc in soup.find_all("script"):
    sc_type = str(sc.get("type") or "").lower()
    sc_id = str(sc.get("id") or "")
    if sc_type == "application/ld+json" or sc_id == "__NEXT_DATA__":
      raw_js = (sc.string or sc.get_text() or "").strip()
      if raw_js and len(raw_js) < 600000:
        try:
          extract_json_headlines(
              json.loads(raw_js), target_url, source_name, region, lang, min_chars, seen_titles, source_items
          )
        except Exception:
          pass
      if len(source_items) >= limit:
        del source_items[limit:]
        return

  # 2. Extract headline links from rendered DOM (strip nav/footer chrome first)
  for chrome in soup(["script", "style", "nav", "footer", "noscript"]):
    chrome.decompose()

  for cand in soup.find_all(["h1", "h2", "h3", "h4", "a"]):
    if len(source_items) >= limit:
      break
    title = clean_text(cand.get_text())
    if (
        len(title) < min_chars
        or len(title) > 220
        or title.lower() in NAV_NOISE_WORDS
        or title in seen_titles
    ):
      continue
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
    low_u = full_url.lower()
    if any(skip in low_u for skip in ("login", "subscribe", "preferences", "epaper", "/tag/", "/author/", "privacy", "terms")):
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


def scrape_all_html_sources() -> list[dict]:
  """Fast parallel requests scrape first; Playwright fallback ONLY for reachable JS/403 portals (skips dead domains)."""
  all_scraped: list[dict] = []
  needs_playwright: list[tuple[str, str, str, str, int]] = []
  dead_sites: list[str] = []
  total_html = len(HTML_SCRAPE_SOURCES)

  def _fast_req_scrape(name: str, url: str, reg: str, lang: str, min_c: int) -> tuple[str, list[dict], bool, float]:
    t0 = time.perf_counter()
    items: list[dict] = []
    seen: set[str] = set()
    reachable = False
    try:
      resp = requests.get(url, headers=HEADERS, timeout=7, allow_redirects=True)
      reachable = resp.status_code in (200, 403, 503)
      if resp.status_code == 200 and len(resp.text) > 1000:
        _extract_html_page_headlines(resp.text, url, name, reg, lang, min_c, seen, items, limit=25)
    except Exception:
      reachable = False
    return name, items, reachable, time.perf_counter() - t0

  print(f"[Step 1 | Direct Web] Fast parallel scrape across {total_html} portals (WB/Kolkata + regional)...", flush=True)
  with ThreadPoolExecutor(max_workers=16) as req_pool:
    futs = {
        req_pool.submit(_fast_req_scrape, n, u, r, l, mc): (n, u, r, l, mc)
        for n, (u, r, l, mc) in HTML_SCRAPE_SOURCES.items()
    }
    for fut in as_completed(futs):
      n, u, r, l, mc = futs[fut]
      _, items, reachable, dt = fut.result()
      if len(items) >= 5:
        all_scraped.extend(items)
        print(f"[Step 1 | Direct Web OK] {n} -> {len(items)} headlines ({dt:.1f}s)", flush=True)
      elif reachable:
        needs_playwright.append((n, u, r, l, mc))
      else:
        dead_sites.append(n)

  if dead_sites:
    print(f"[Step 1 | Direct Web Unreachable ({len(dead_sites)})] {', '.join(sorted(dead_sites))}", flush=True)

  if not needs_playwright:
    return all_scraped

  from playwright.sync_api import sync_playwright

  print(f"[Step 1 | HTML] Launching headless Chromium fallback for {len(needs_playwright)} JS/protected portal(s)...", flush=True)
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

    for h_idx, (source_name, target_url, region, lang, min_chars) in enumerate(needs_playwright, start=1):
      t_site = time.perf_counter()
      print(f"[Step 1 | Playwright {h_idx}/{len(needs_playwright)}] Visiting {source_name} ({target_url})...", flush=True)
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
        page.goto(target_url, wait_until="domcontentloaded", timeout=10000)
        page.wait_for_timeout(1200)
        html = page.content()
      except Exception as exc:
        print(f"[HTML Warning] {source_name} timed out/failed: {str(exc)[:100]}", flush=True)
        page.remove_listener("response", on_response)
        continue

      page.remove_listener("response", on_response)

      for payload in json_payloads:
        extract_json_headlines(
            payload, target_url, source_name, region, lang, min_chars, seen_titles, source_items
        )
      if len(source_items) > 25:
        source_items = source_items[:25]
      if len(source_items) < 25:
        _extract_html_page_headlines(html, target_url, source_name, region, lang, min_chars, seen_titles, source_items, limit=25)

      print(
          f"[Step 1 | Playwright {h_idx}/{len(needs_playwright)}] Done: {source_name} -> "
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


def purge_old_articles(
    conn: sqlite3.Connection,
    hours: int = 24,
    keep_aired_days: int = 7,
    keep_non_news_aired_days: int = 35,
) -> int:
  now_utc = datetime.now(timezone.utc)
  cutoff_unprocessed = (now_utc - timedelta(hours=hours)).isoformat()
  cutoff_aired_news = (now_utc - timedelta(days=keep_aired_days)).isoformat()
  cutoff_aired_non_news = (now_utc - timedelta(days=keep_non_news_aired_days)).isoformat()
  cutoff_official = (now_utc - timedelta(hours=168)).isoformat()
  cutoff_sports = (now_utc - timedelta(hours=168)).isoformat()
  cutoff_evergreen_backlog = (now_utc - timedelta(days=180)).isoformat()
  cur = conn.cursor()

  # 1. Purge stale UNPROCESSED NEWS (>24h), OFFICIAL_METRICS (>7d) & live SPORTS (>7d); keep unused evergreen non-news up to 180d
  cur.execute("DELETE FROM articles WHERE processed = 0 AND bucket = 'NEWS' AND fetched_at < ?", (cutoff_unprocessed,))
  deleted = cur.rowcount
  cur.execute("DELETE FROM articles WHERE processed = 0 AND bucket = 'OFFICIAL_METRICS' AND fetched_at < ?", (cutoff_official,))
  deleted += cur.rowcount
  cur.execute("DELETE FROM articles WHERE processed = 0 AND bucket = 'SPORTS' AND fetched_at < ?", (cutoff_sports,))
  deleted += cur.rowcount
  cur.execute(
      "DELETE FROM articles WHERE processed = 0 AND bucket NOT IN ('NEWS', 'OFFICIAL_METRICS', 'SPORTS') AND fetched_at < ?",
      (cutoff_evergreen_backlog,),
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

  # 3. Keep aired NEWS 7 days, and aired NON-NEWS >=35 days (>1 full month) so feeds never re-insert or repeat them
  cur.execute(
      "DELETE FROM articles WHERE processed = 1 AND bucket = 'NEWS' AND COALESCE(NULLIF(aired_at, ''), fetched_at) < ?",
      (cutoff_aired_news,),
  )
  cur.execute(
      "DELETE FROM articles WHERE processed = 1 AND bucket != 'NEWS' AND COALESCE(NULLIF(aired_at, ''), fetched_at) < ?",
      (cutoff_aired_non_news,),
  )
  conn.commit()
  return deleted


VETTED_MEDICAL_SITES = (
    "site:healthshots.com OR site:nhs.uk OR site:mayoclinic.org OR site:clevelandclinic.org OR site:webmd.com"
)


def fetch_blueprint_category_feeds(mode: str, blueprint: dict) -> list[dict]:
  """Fetches fresh RSS/web meat tailored to today's randomized broad categories from build/episode_blueprint.json."""
  bone_cats = blueprint.get("bone_categories") or {}
  if not bone_cats:
    return []

  vetted_set = {str(x).lower() for x in (blueprint.get("vetted_health_categories") or [])}
  bucket_map = {
      "BEAUTY_WEATHER": "BEAUTY_FASHION",
      "FASHION": "BEAUTY_FASHION",
      "BEAUTY_GLOBAL": "BEAUTY_FASHION",
      "LADIES_GYM": "WOMEN_FITNESS",
      "EATING_HABITS": "WOMEN_NUTRITION",
      "SELFIE": "FILMING_PORTRAITS",
      "CINEMA": "OTT_ANIME",
      "OTT": "OTT_ANIME",
      "ANIME": "OTT_ANIME",
      "SPORTS_OTT": "SPORTS",
      "CULINARY": "FOOD",
      "REMEDY": "WOMEN_HEALTH_MIND" if mode == "PINK_BULLETIN" else "NIGHT_CURIOSITY",
      "WELLNESS": "NIGHT_TECH",
      "LATE_CURIOSITY_2": "NIGHT_CURIOSITY",
      "WOMEN_WINS": "WOMEN_WINS",
  }

  def _or_query_from_label(label: str) -> str:
    raw = re.sub(r"\([^)]*\)", "", str(label or "")).strip()
    parts = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\s*(?:&|,|/)\s*", raw) if p.strip()]
    quoted = [f'"{p}"' if " " in p else p for p in parts[:3]]
    return "(" + " OR ".join(quoted) + ")" if len(quoted) > 1 else (quoted[0] if quoted else raw)

  queries: list[tuple[str, str, str, str]] = []
  for slot_key, cat_label in bone_cats.items():
    or_q = _or_query_from_label(cat_label)
    bkt = bucket_map.get(slot_key, "BEAUTY_FASHION" if mode == "PINK_BULLETIN" else "OTT_ANIME")
    if mode == "PINK_BULLETIN" and cat_label.lower() in vetted_set:
      q = f"{or_q} ({VETTED_MEDICAL_SITES}) when:30d"
      src_name = f"VettedMed:{slot_key}"
    elif mode == "OWLS_BOX" and re.search(r"\b(litrpg|progression|xianxia|wuxia|isekai|cultivation)\b", cat_label, re.I):
      q = f'{or_q} OR LitRPG OR "progression fantasy" when:30d'
      src_name = f"BoneLitRPG:{slot_key}"
      bkt = "LITRPG_SFF"
    else:
      q = f"{or_q} when:30d"
      src_name = f"BoneCat:{slot_key}"
    url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"
    queries.append((src_name, url, "INDIA", bkt))

  if mode == "OWLS_BOX":
    queries.append((
        "BoneKolkataEscape",
        f"https://news.google.com/rss/search?q={quote_plus('(\"weekend getaway\" OR \"road trip\" OR \"offbeat\") (Kolkata OR \"West Bengal\") when:30d')}&hl=en-IN&gl=IN&ceid=IN:en",
        "WEST_BENGAL",
        "TRAVEL",
    ))

  out: list[dict] = []
  print(f"[Step 1 | Bone Meat Fetch] Querying {len(queries)} targeted category feeds for {mode}...", flush=True)
  with ThreadPoolExecutor(max_workers=10) as b_pool:
    futs = {
        b_pool.submit(parse_single_rss, name, url, reg, "en", bkt, 720.0, False, 8): name
        for name, url, reg, bkt in queries
    }
    for fut in as_completed(futs):
      try:
        res = fut.result() or []
        out.extend(res[:8])
        print(f"[Step 1 | Bone Meat] {futs[fut]}: {len(res[:8])} items", flush=True)
      except Exception as exc:
        print(f"[Step 1 | Bone Meat Skip] {futs[fut]} ({type(exc).__name__}: {str(exc)[:80]})", flush=True)
  return out


def _safe_fetch(label: str, fn, *args, default=None, **kwargs):
  """Runs any Step 1 source fetcher safely—logs and skips on any error so ingestion never crashes."""
  try:
    res = fn(*args, **kwargs)
    return res if res is not None else ([] if default is None else default)
  except Exception as exc:
    print(f"[Step 1 | Skip] {label} failed ({type(exc).__name__}: {str(exc)[:110]}); continuing...", flush=True)
    return [] if default is None else default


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
        try:
          res = fut.result() or []
        except Exception as exc:
          res = []
          print(f"[Step 1 | RSS Skip] {src_name} ({type(exc).__name__}: {str(exc)[:80]})", flush=True)
        all_fetched.extend(res)
        if not res:
          zero_feeds.append(src_name)
        print(f"[Step 1 | RSS {done_cnt}/{total_rss}] {src_name}: {len(res)} fresh (<24h) items", flush=True)
      if zero_feeds:
        print(f"[Step 1 | 0-Item Feeds ({len(zero_feeds)})] {', '.join(sorted(zero_feeds))}", flush=True)

    print(f"[Step 1 | {mode}] Scraping {len(HTML_SCRAPE_SOURCES)} regional newspaper portals...", flush=True)
    all_fetched.extend(_safe_fetch("HTML Scrape", scrape_all_html_sources))
    all_fetched.extend(_safe_fetch("Social Pulse", fetch_social_media_pulse, "NEWS"))
    all_fetched.extend(_safe_fetch("DDGS Funnel", fetch_ddgs_x_pulse, "NEWS"))
    all_fetched.extend(_safe_fetch("Google Trends", fetch_google_trends_india, "NEWS"))
    all_fetched.extend(_safe_fetch("GDELT", fetch_gdelt_news, "NEWS"))
    all_fetched.extend(_safe_fetch("Europe PMC", fetch_europe_pmc_studies, "NEWS"))
    all_fetched.extend(_safe_fetch("arXiv", fetch_arxiv_science, "NEWS"))
    all_fetched.extend(_safe_fetch("SearXNG", fetch_local_searxng_pulse, "NEWS"))

    # Refresh Food, Travel & Astrology creator channels + Bengal feeds (6h cache so Morning/Evening utilities use live DB sources)
    last_util_row = conn.execute(
        "SELECT MAX(fetched_at) FROM articles WHERE bucket IN ('FOOD', 'TRAVEL', 'ASTROLOGY')"
    ).fetchone()
    last_util_dt = parse_published_dt(last_util_row[0]) if (last_util_row and last_util_row[0]) else None
    if (last_util_dt is None) or ((datetime.now(timezone.utc) - last_util_dt).total_seconds() > 6 * 3600):
      util_buckets = {"FOOD", "TRAVEL", "ASTROLOGY"}
      yt_util_items = _safe_fetch("YT Utility Creators", fetch_youtube_creator_channels, wanted_buckets=util_buckets)
      util_rss_keys = (
          "Bong Eats", "Pikturenama", "Banglar Rannaghor", "Playful Cooking", "ABP Food",
          "GNews Indian Regional Food", "GNews Bengal Weekend Trips", "GNews Offbeat India Travel",
          "GNews Anandabazar Travel & Food", "GNews Daily Bengali Rashifal", "GNews India Daily Horoscope",
      )
      util_rss_items: list[dict] = []
      with ThreadPoolExecutor(max_workers=10) as u_pool:
        u_futs = {
            u_pool.submit(parse_single_rss, k, TOPIC_RSS_FEEDS[k][0], TOPIC_RSS_FEEDS[k][1], TOPIC_RSS_FEEDS[k][2], TOPIC_RSS_FEEDS[k][3], 336.0, True, 8): k
            for k in util_rss_keys if k in TOPIC_RSS_FEEDS
        }
        for fut in as_completed(u_futs):
          try:
            util_rss_items.extend((fut.result() or [])[:6])
          except Exception:
            pass
      _safe_fetch("YT Utility Transcripts", enrich_youtube_items_with_transcripts, yt_util_items, max_videos=10, default=0)
      all_fetched.extend(yt_util_items)
      all_fetched.extend(util_rss_items)
      print(f"[Step 1 | NEWS Utility Feeds] Captured {len(yt_util_items)} YT creator + {len(util_rss_items)} RSS items (Food/Travel/Astrology).", flush=True)

    # Fetch Official Gov & Central Bank Metrics (smart 6-hour DB cache so Evening reuses Morning's fresh stats!)
    last_off_row = conn.execute(
        "SELECT MAX(fetched_at) FROM articles WHERE bucket = 'OFFICIAL_METRICS'"
    ).fetchone()
    last_off_dt = parse_published_dt(last_off_row[0]) if (last_off_row and last_off_row[0]) else None
    need_official = (last_off_dt is None) or ((datetime.now(timezone.utc) - last_off_dt).total_seconds() > 6 * 3600)
    if need_official:
      total_off = len(OFFICIAL_METRICS_FEEDS)
      print(f"[Step 1 | OFFICIAL METRICS] Refreshing {total_off} Gov/Central Bank endpoints (max 40s budget)...", flush=True)
      off_cnt = 0
      off_done = 0
      o_pool = ThreadPoolExecutor(max_workers=24)
      o_futs = {
          o_pool.submit(parse_single_rss, name, url, region, lang, "OFFICIAL_METRICS", 168.0, False, 6): name
          for name, (url, region, lang) in OFFICIAL_METRICS_FEEDS.items()
      }
      try:
        for fut in as_completed(o_futs, timeout=40):
          off_done += 1
          try:
            res = fut.result() or []
            if res:
              all_fetched.extend(res[:8])
              off_cnt += len(res[:8])
          except Exception:
            pass
          if off_done % 25 == 0 or off_done == total_off:
            print(f"[Step 1 | OFFICIAL METRICS {off_done}/{total_off}] {off_cnt} releases captured...", flush=True)
      except TimeoutError:
        print(f"[Step 1 | OFFICIAL METRICS] Reached 40s cap at {off_done}/{total_off}; proceeding with {off_cnt} releases.", flush=True)
      finally:
        o_pool.shutdown(wait=False, cancel_futures=True)
      print(f"[Step 1 | OFFICIAL METRICS] Captured {off_cnt} official statistical & central-bank releases.", flush=True)
    else:
      print("[Step 1 | OFFICIAL METRICS] Fresh (<6h) official gov/central-bank metrics already cached in DB.", flush=True)
  else:
    # Show Editions (PINK_BULLETIN / OWLS_BOX): fetch ONLY relevant topic buckets + local Kolkata/India English RSS
    wanted_buckets = (
        {
            "WOMEN_WINS", "BEAUTY_FASHION", "OTT_ANIME", "WOMEN_FITNESS", "WOMEN_NUTRITION",
            "WOMEN_HEALTH_MIND", "WOMEN_MONEY_CAREER", "FILMING_PORTRAITS", "HOME_LIVING",
        }
        if mode == "PINK_BULLETIN"
        else {
            "OTT_ANIME", "LITRPG_SFF", "SPORTS", "TRAVEL", "WOMEN_WINS",
            "COMEBACKS", "FOOD", "NIGHT_TECH", "NIGHT_CURIOSITY", "ASTROLOGY",
        }
    )
    dead_or_redundant_topics = {
        "Asian Movie Pulse", "BFI Sight & Sound", "BODi Fitness Blog",
        "Bollywood Hungama Reviews", "Bollywood Life",
        "Bon Appetit Healthyish", "Born Fitness", "British Beauty Blogger",
        "Byrdie", "CR Fashion Book", "Career Contessa", "Caroline Hirons", "Catalyst Women",
        "Chocolate & Zucchini", "Cineaste", "Complex Style", "Cook With Manali",
        "Coralus SheEO", "Cosmopolitan Beauty", "Create & Cultivate", "Criterion Current",
        "Cruelty-Free Kitty", "Deccan Herald Entertainment", "Delicious Magazine UK",
        "Disrupt Africa", "ELLE India Direct", "EU-Startups", "Eater Travel & Dining",
        "Ellevest Magazine", "Empire Magazine", "Entrackr", "Entrepreneur Women",
        "Ethical Elephant", "Fairygodboss", "FashionNetwork", "FashionUnited",
        "Female Founders Fund", "Female Founders Fund Blog", "Fibre2Fashion",
        "Fifty Shades of Snail", "First Round Review", "Firstpost Entertainment",
        "Food & Wine", "Food52 Recipes", "Forbes Entrepreneurs", "Forbes Leadership",
        "Forbes Small Business",
        "GNews Blouse & Saree Drape Designs", "GNews Indian Beauty Blogs",
        "GNews Indian Dietitian Tips", "GNews Indian Hairstyles & Haircare",
        "GNews Mehendi Nail & Grooming", "GNews Shape & Harvard Nutrition",
        "GNews Women Led OTT India", "Girls Gone Strong", "Girls Who Code",
        "Grazia UK", "Great British Chefs", "HealthifyMe Blog",
        "Hello Glow", "Humans of New York", "Hypebae", "Hypebeast", "IE Hollywood Reviews",
        "IE Kollywood Reviews", "IE Life Style Sub", "IE Mollywood Reviews", "InStyle Beauty",
        "InStyle Fashion", "India Today Leisure", "Indian Retailer", "Indie Hackers",
        "Into The Gloss", "Isabel Eats", "Ketto Impact Stories", "Kind of Stephen", "Koimoi",
        "Korean Bapsang", "Lemmy TodayILearned", "Letterboxd Journal",
        "Little White Lies", "Love Sweat Fitness", "MIT Sloan Review", "MUBI Notebook",
        "Malala Fund", "Marie Claire Beauty", "Masters of Scale", "Metacritic Features",
        "Mexico In My Kitchen", "Milaap Stories", "Ministry of Curry", "MissMalini",
        "Mixergy", "Musings of a Muse", "My Heart Beets", "My Korean Kitchen",
        "NPR How I Built This", "News18 Lifestyle", "Nisha Madhulika", "No Recipes Asian",
        "Nutrition.gov", "Nykaa Beauty Book", "OTTplay", "Oh She Glows", "Oneindia Feature",
        "Oneindia Health & Beauty", "Oneindia OTT", "Otaku USA Anime", "Padhuskitchen",
        "Peach & Lily Blog", "Phyrra", "Pinkvilla Fashion & Beauty", "PopSugar Fashion",
        "PopSugar Fitness", "Positive News UK", "Precision Nutrition", "Psychology Today",
        "RUSSH Magazine", "Real Simple Beauty",
        "Red House Spice", "Reverse Shot", "SHOWstudio", "Saffron Trail",
        "Sangbad Pratidin Cinema", "Screen Daily", "Screen Rant Movie Reviews", "Seventeen",
        "SheSimmers Thai", "Simply Recipes", "Slant Film",
        "Snow White and the Asian Pear", "Sourcing Journal", "Starter Story", "StyleCraze",
        "TOI Health & Diet", "Tarla Dalal", "Temptalia",
        "The Beauty Brains", "The Beauty Look Book", "The Cut",
        "The Cut Fashion", "The Fashion Spot", "The Klog Soko Glam", "The Quint Entertainment",
        "The Travel Curry", "The Wire Culture", "UpperStall", "VCCircle", "Vulture Direct",
        "W Magazine", "Walk In Wonderland", "Well+Good", "Women Who Code",
        "Women's Media Center", "YT Dice Media", "YourStory SMB", "a16z Blog",
        "iPleaders Legal Rights",
    }
    scoped_topics = {
        k: v for k, v in TOPIC_RSS_FEEDS.items()
        if v[3] in wanted_buckets and k not in dead_or_redundant_topics
    }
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
              336.0 if (name.startswith(("YT ", "GNews ")) or bucket in (
                  "TRAVEL", "WOMEN_WINS", "COMEBACKS", "FOOD", "WOMEN_FITNESS", "WOMEN_NUTRITION",
                  "WOMEN_HEALTH_MIND", "WOMEN_MONEY_CAREER", "FILMING_PORTRAITS", "HOME_LIVING",
                  "LITRPG_SFF", "NIGHT_TECH", "NIGHT_CURIOSITY",
              )) else 120.0,
              True,
              8,
          ): name
          for name, (url, region, lang, bucket) in scoped_topics.items()
      }
      for fut in as_completed(t_futs):
        src_name = t_futs[fut]
        try:
          res = fut.result() or []
        except Exception as exc:
          res = []
          print(f"[Step 1 | Topic RSS Skip] {src_name} ({type(exc).__name__}: {str(exc)[:80]})", flush=True)
        all_fetched.extend(res)
        if not res:
          zero_topics.append(src_name)
        print(f"[Step 1 | Topic RSS] {src_name}: {len(res)} items", flush=True)
    if zero_topics:
      print(f"[Step 1 | 0-Item Topic Feeds ({len(zero_topics)})] {', '.join(sorted(zero_topics))}", flush=True)

    jikan_items = _safe_fetch("Anime API", fetch_jikan_airing_anime)
    yt_anime_items = _safe_fetch("YT Anime", fetch_youtube_anime_channels)
    yt_creator_items = _safe_fetch("YT Creators", fetch_youtube_creator_channels, wanted_buckets=wanted_buckets)
    reddit_items = _safe_fetch("Community Pulse", fetch_reddit_community_feeds, wanted_buckets=wanted_buckets)
    print(
        f"[Step 1 | {mode}] Anime API: {len(jikan_items)} | Official YT Anime ({len(YOUTUBE_ANIME_CHANNELS)} ch): {len(yt_anime_items)} | "
        f"YT Creators: {len(yt_creator_items)} | Community Pulse: {len(reddit_items)}",
        flush=True,
    )
    all_fetched.extend(jikan_items)
    all_fetched.extend(yt_anime_items)
    all_fetched.extend(yt_creator_items)
    all_fetched.extend(reddit_items)
    all_fetched.extend(_safe_fetch("Social Pulse", fetch_social_media_pulse, mode))

    from evergreen_rotation import ensure_episode_blueprint
    ep_blueprint = _safe_fetch("Episode Blueprint", ensure_episode_blueprint, mode, default={})
    bone_items = _safe_fetch("Bone Meat", fetch_blueprint_category_feeds, mode, ep_blueprint)
    all_fetched.extend(bone_items)
    all_fetched.extend(_safe_fetch("DDGS Funnel", fetch_ddgs_x_pulse, mode, blueprint=ep_blueprint))
    all_fetched.extend(_safe_fetch("Google Trends", fetch_google_trends_india, mode))
    all_fetched.extend(_safe_fetch("GDELT", fetch_gdelt_news, mode))
    all_fetched.extend(_safe_fetch("Wikipedia", fetch_wikipedia_trending, mode))
    all_fetched.extend(_safe_fetch("Europe PMC", fetch_europe_pmc_studies, mode, blueprint=ep_blueprint))
    all_fetched.extend(_safe_fetch("arXiv", fetch_arxiv_science, mode))
    all_fetched.extend(_safe_fetch("SearXNG", fetch_local_searxng_pulse, mode, blueprint=ep_blueprint))
    _safe_fetch("YouTube Transcripts", enrich_youtube_items_with_transcripts, all_fetched, max_videos=20, default=0)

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