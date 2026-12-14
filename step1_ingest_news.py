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
    "Pinkvilla Fashion & Beauty": ("https://www.pinkvilla.com/rss.xml", "INDIA", "en", "BEAUTY_FASHION"),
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
) -> list[dict]:
  now_iso = datetime.now(timezone.utc).isoformat()
  items = []
  try:
    resp = requests.get(feed_url, headers=HEADERS, timeout=11)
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
  else:
    # Show Editions (PINK_BULLETIN / OWLS_BOX): fetch ONLY relevant topic buckets + local Kolkata/India English RSS
    wanted_buckets = (
        {"WOMEN_WINS", "BEAUTY_FASHION", "OTT_ANIME"}
        if mode == "PINK_BULLETIN"
        else {"OTT_ANIME", "SPORTS", "TRAVEL", "WOMEN_WINS"}
    )
    scoped_topics = {k: v for k, v in TOPIC_RSS_FEEDS.items() if v[3] in wanted_buckets}
    print(f"[Step 1 | {mode}] Fetching {len(scoped_topics)} show-specific topic feeds ({sorted(wanted_buckets)})...", flush=True)
    zero_topics: list[str] = []
    with ThreadPoolExecutor(max_workers=18) as t_pool:
      t_futs = {
          t_pool.submit(
              parse_single_rss,
              name,
              url,
              region,
              lang,
              bucket,
              336.0 if (name.startswith(("YT ", "GNews ")) or bucket in ("TRAVEL", "WOMEN_WINS")) else 96.0,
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
        f"[Step 1 | {mode}] Anime API: {len(jikan_items)} | Official YT Anime (25 ch): {len(yt_anime_items)} | "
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