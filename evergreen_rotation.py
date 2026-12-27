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
BLUEPRINT_PATH = os.path.join(_BASE_DIR, "build", "episode_blueprint.json")
HASHTAG_HISTORY_PATH = os.path.join(_BASE_DIR, "assets", "hashtag_history.json")
OPENER_CATCHPHRASES_PATH = os.path.join(_BASE_DIR, "assets", "opener_catchphrases.json")


def pick_opener_catchphrase(
    edition_slot: str,
    target_date: Optional[str] = None,
    ledger_path: str = LEDGER_PATH,
) -> dict:
  """Selects a non-repeating RJ greeting + reflective catchphrase from assets/opener_catchphrases.json."""
  import random

  slot_u = (edition_slot or "MORNING").upper()
  today = _today_date(target_date)
  if not os.path.isfile(OPENER_CATCHPHRASES_PATH):
    return {"rj_greeting": "", "sting_file": "", "catchphrase": ""}
  try:
    with open(OPENER_CATCHPHRASES_PATH, "r", encoding="utf-8") as f:
      bank = (json.load(f) or {}).get(slot_u) or {}
  except Exception:
    return {"rj_greeting": "", "sting_file": "", "catchphrase": ""}

  pool = [str(c).strip() for c in (bank.get("catchphrases") or []) if str(c).strip()]
  if not pool:
    return {"rj_greeting": str(bank.get("rj_greeting") or ""), "sting_file": str(bank.get("sting_file") or ""), "catchphrase": ""}

  used = {
      str(s).strip().lower()
      for e in load_ledger(ledger_path)
      if str(e.get("edition_slot", "")).upper() == slot_u and str(e.get("region", "")).upper() == "OPENER_CATCHPHRASE"
      for s in (e.get("subjects") or [])
  }
  fresh = [c for c in pool if c.lower() not in used]
  rng = random.Random(f"{today.isoformat()}:{slot_u}:opener")
  chosen = rng.choice(fresh or pool)

  # Persist immediately so consecutive runs don't repeat the same catchphrase
  entries = load_ledger(ledger_path)
  entries.append({
      "date": today.isoformat(),
      "edition_slot": slot_u,
      "region": "OPENER_CATCHPHRASE",
      "subjects": [chosen],
  })
  save_ledger(entries, ledger_path=ledger_path)

  return {
      "rj_greeting": str(bank.get("rj_greeting") or "").strip(),
      "sting_file": str(bank.get("sting_file") or "").strip(),
      "catchphrase": chosen,
  }

PINK_VETTED_HEALTH_RE = re.compile(
    r"\b(breast|bra\s+fit|nipple|menstrual|period|cramp|pms|intimate|urinary|burning|vaginal|"
    r"pelvic|pcos|hormone|thyroid|iron|calcium|vitamin|postpartum|perimenopause|midlife|reproductive|gut)\b",
    re.I,
)

# 180 Broad Standalone Categories for Pink Bulletin (grouped by active segment slot)
PINK_180_CATEGORIES: dict[str, list[str]] = {
    "BEAUTY_WEATHER": [
        # 1-18: Beauty & Grooming (body, nipple, intimate & urinary care woven in)
        "Skincare", "Haircare", "Hairstyles & Haircuts", "Makeup & Beauty Basics",
        "Eyeliner & Kajal", "Lip Care & Lip Shades", "Nail Care & Nail Art", "Mehendi & Alta",
        "Fragrance & Perfumes", "Sun Protection & Tan Care", "Body Care & Scrubs",
        "Eyebrow & Lash Grooming", "Hand & Foot Care", "Intimate Hygiene & pH Care",
        "Urinary & Burning Comfort Care", "Nipple & Breast Skin Comfort",
        "Beauty Myths & Ingredient Safety", "Everyday Grooming Routines",
        # 113-128: Relationships, Family & Life Stages
        "Female Friendships & Sisterhood", "Dating & Modern Relationships",
        "Marriage & Partnership", "Navigating In-Laws & Joint Families",
        "Parent-Daughter Dynamics", "Parenting & Motherhood", "Red Flags & Toxic Dynamics",
        "Breakups & Moving On", "Long-Distance Relationships", "Hosting Guests & Family Gatherings",
        "Gifting Ideas for Loved Ones", "Pet Parenting & Animal Care", "Conflict Resolution at Home",
        "Supporting Aging Parents", "Menstrual & Reproductive Health Awareness",
        "Perimenopause & Midlife Wellness",
        # 171-176: Home & Living
        "Bedroom & Desk Makeovers", "Budget Home Decor", "Indoor Plants & Balcony Gardens",
        "Decluttering & Minimalism", "Cleaning, Laundry & Home Care", "Living Alone & Renting Tips",
    ],
    "FASHION": [
        # Fashion & Styling (30 topics — bra fitting & breast support myths woven in)
        "Saree & Blouse Styling", "Kurtas & Ethnic Wear", "Indo-Western Fusion",
        "Office & Workwear Styling", "College & Casual Outfits", "Wedding & Festive Fashion",
        "Handloom & Traditional Weaves", "Winter Layering & Shawls", "Monsoon & Summer Dressing",
        "Bra Fitting & Everyday Support", "Breast Comfort & Support Myths", "Jewelry & Accessories",
        "Footwear & All-Day Comfort", "Handbags & Everyday Totes", "Color Pairing & Undertones",
        "Wardrobe & Capsule Closets", "Budget Shopping & Local Bazaars", "Outfit Upcycling & Tailoring",
        "Blouse Neckline & Back Dori Cuts", "Dupatta & Stole Draping Styles",
        "Shapewear, Slips & Saree Petticoat Fit", "Petite & Curvy Proportion Hacks",
        "Breathable Cotton & Mulmul Homewear", "Ma's Almirah Vintage Saree Restyling",
        "Necklace & Earring Face-Shape Pairing", "Travel & Cabin-Bag Outfit Capsules",
        "Fabric Care, Starch & Stain Rescue", "Minimalist Everyday Silver & Oxidized Looks",
        "Day-to-Evening Quick Outfit Transitions", "Sleepwear & Nightwear Fabric Comfort",
    ],
    "BEAUTY_GLOBAL": [
        # Global Beauty & Self-Care Rituals (30 topics)
        "Global Beauty Trends", "East Asian Skin & Hair Rituals", "European Minimalist Beauty",
        "Middle Eastern & African Rituals", "Regional Indian Beauty Traditions",
        "Kitchen & Pantry Beauty Swaps", "Seasonal Weather Skin & Hair Shifts",
        "Post-Travel Skin & Hair Recovery", "Fragrance Layering Traditions",
        "Bridal & Festive Prep Rituals", "Gentle Grooming & Chafing Prevention",
        "Cultural Self-Care Habits",
        "Korean Barrier & Double-Cleanse Rituals", "Japanese Rice-Water & Camellia Hair Care",
        "French Pharmacy Minimalist Skincare", "Moroccan Hammam Clay & Argan Rituals",
        "Mediterranean Olive-Oil & Herbal Steam", "Thai Botanical & Tamarind Body Polish",
        "West African Raw Shea & Black-Soap Care", "East African Baobab & Raw Honey Glow",
        "Nordic & Irish Cold-Weather Skin Barrier", "Australian Sun-Smart Glow & SPF Layering",
        "Ayurvedic South Indian Herbal Oil Baths", "Bengali Thakuma'r Kitchen Totka Swaps",
        "Himalayan Rosewater & Apricot-Oil Rituals", "Filipino Tropical Humidity Skin Secrets",
        "Turkish Rose-Oil & Steam Bath Habits", "Minimalist Nighttime Lip & Hand Rituals",
        "Natural Botanical Hair-Rinse Traditions", "Global Scalp-Massage & Relaxation Rituals",
    ],
    "LADIES_GYM": [
        # 49-66: Fitness, Body Care & Movement
        "Ladies Gym Workouts", "Home Freehand Workouts", "Yoga & Mobility",
        "Strength Training for Women", "Walking & Daily Stamina", "Core & Pelvic Floor Fitness",
        "Menstrual Cramp & Period Movement", "Breast Firmness & Upper-Body Tone",
        "Posture & Back Care", "Desk & Commute Stretches", "Dance Fitness & Movement",
        "Cycle-Synced Workouts", "Joint & Knee-Friendly Exercise", "Post-Workout Recovery",
        "Body Changes & Postpartum Recovery", "Stretch Marks & Skin Elasticity",
        "Sleep & Wind-Down Routines", "Fitness Myths for Women",
        # 99-112: Mental Health, Confidence & Mindset
        "Stress & Anxiety Management", "Burnout & Emotional Fatigue", "Confidence & Self-Esteem",
        "Setting Personal Boundaries", "Overthinking & Mental Clutter", "Journaling & Self-Reflection",
        "Loneliness & Quiet Solitude", "Handling Criticism & Comparison", "Emotional Intelligence",
        "Time Management & Daily Rhythm", "Saying No Without Guilt",
        "Period Mood Swings & Emotional Care", "Resilience Through Setbacks", "Mindful Living Habits",
    ],
    "EATING_HABITS": [
        # Food, Cycle & Smart Nutrition (30 topics)
        "Women's Daily Nutrition", "Period & PMS Relief Foods", "Iron, Calcium & Vitamin Nutrition",
        "PCOS & Hormone-Friendly Eating", "Thyroid & Metabolic Nutrition", "Gut Health & Digestion",
        "High-Protein Vegetarian & Egg Meals", "Quick Breakfast Ideas", "Healthy Evening Snacks",
        "Office & College Tiffin Ideas", "20-Minute Comfort Dinners", "Traditional Bengali Home Food",
        "Hydration & Seasonal Coolers", "Herbal Teas & Infusions", "Cravings & Mindful Eating",
        "Reading Food Labels", "Meal Prep & Kitchen Shortcuts", "Festive & Street Food Swaps",
        "Skin-Glow & Collagen-Support Foods", "Hair-Fall & Keratin-Boosting Plates",
        "Pre- & Post-Workout Bites for Women", "Iron-Rich Bengali Leafy Greens & Dal",
        "Low-GI Smart Rice & Roti Pairings", "Sugar-Crash & 4 PM Slump Fixes",
        "Perimenopause & 35+ Bone Nutrition", "Fermented Foods & Probiotic Curd Habits",
        "Seasonal Winter & Summer Fruits Guide", "Smart Eating Out & Wedding-Feast Balance",
        "Anti-Inflammatory Spices in Daily Cooking", "Budget High-Protein Pantry Staples",
    ],
    "SELFIE": [
        # Filming, Portraits & Digital Presence (30 topics)
        "Filming & Portrait Poses", "Selfie Framing & Angles", "Smartphone Photography & Lighting",
        "Short Video & Reels Shooting", "Photo & Video Editing Tips", "Online Privacy & Cyber Safety",
        "Phone Storage & Battery Care", "Smart Gadgets & Wearables", "Social Media Boundaries",
        "Content & Personal Branding", "Audio, Mic & Lighting Setup", "Candid & Group Shot Framing",
        "Travel & Event Filming", "Digital Detox & Screen Habits",
        "Golden-Hour & Balcony Window Portraits", "Full-Length Saree & Ethnic Pose Framing",
        "Low-Light Dinner & Biye Bari Photos", "Mirror Outfit-Check Composition",
        "Candid Motion & Natural Laugh Shots", "Over-the-Shoulder Hair & Blouse Back Shots",
        "Phone Camera Grid & Lens-Distortion Fixes", "Natural Color Grading & Subtle Retouching",
        "Voiceover & Clean Smartphone Audio Tips", "B-Roll & Aesthetic Daily Vlog Transitions",
        "Video-Call & Online Interview Framing", "Solo Travel Tripod & Timer Self-Portraits",
        "Flat-Lay Food, Outfit & Aesthetic Shots", "Protecting Photos & Social Account Security",
        "Storytelling Hooks for Short Vertical Reels", "Backup, Cloud Hygiene & Organizing Galleries",
    ],
    "OTT": [
        # Film & OTT by Genre & Language + Culture & Outings (30 topics)
        "Bengali Cinema & OTT (Genre & Language)", "Hindi Cinema & OTT (Genre & Language)",
        "Malayalam, Tamil & Telugu Cinema & OTT", "Korean Dramas & Asian Series",
        "English & Global Film & OTT Releases", "Feel-Good Comedy, Rom-Com & Light Watches",
        "Family, Relationship & Slice-of-Life Dramas", "Suspense, Crime & Mystery Thrillers",
        "Period, Biopic & Inspiring True Stories", "Cozy, Healing & Fantasy Anime Picks",
        "Short Series, YouTube Originals & Weekend Watches", "Books, Podcasts & Music Playlists",
        "Solo Female Travel & Girls' Trips", "Weekend Getaways Near Kolkata",
        "Budget Train, Road Trips & Offbeat Escapes", "Cultural Events, Cafes & City Hangouts",
        "Women-Led Biopics & Unsung Heroine Films", "Classic 90s & 2000s Comfort Rewatch Films",
        "Short Films & Indie Festival Gems", "Heartwarming Culinary & Travel Shows",
        "True-Story Documentaries & Investigative Series", "Lighthearted Detective & Cozy Mystery Series",
        "Bengali Literary Adaptations on Screen", "Asian Romantic-Comedy & Healing Dramas",
        "Music, Concerts & Indie Bengali Playlists", "Audiobooks & Story Podcasts for Commutes",
        "Heritage Walks, Bookstores & Art Galleries", "Girls' Cafe Hopping & Dessert Trails",
        "Monsoon & Winter Day-Trips Around Bengal", "Budget Solo Staycations & Homestay Picks",
    ],
    "WOMEN_WINS": [
        # 129-142: Career, Study & Ambition
        "Resume & Interview Prep", "Salary & Career Negotiation", "Workplace Growth & Dynamics",
        "Career Switches & Restarts", "Women Entrepreneurs & Side Hustles", "Freelancing & Remote Work",
        "Public Speaking & Communication", "Leadership & Management", "Exam Prep & Study Hacks",
        "Scholarships & Higher Studies", "Work-Life Balance", "Networking & Mentorship",
        "Returning After a Career Break", "Women Achievers & Role Models",
        # 143-154: Money & Financial Independence
        "Personal Budgeting", "Saving Habits & Emergency Funds", "Gold & Jewellery Buying Smarts",
        "Mutual Funds & SIP Basics", "Fixed Deposits & Safe Savings", "Credit Cards & EMI Traps",
        "Tax Basics for Women", "Health & Term Insurance", "UPI & Online Payment Safety",
        "Splitting Money in Relationships", "Festival & Wedding Budgeting",
        "Financial Independence Milestones",
        # 177-180: Safety, Rights & Community
        "Travel Safety for Women", "Self-Defense & Street Safety",
        "Women's Legal & Workplace Rights", "Community & Social Impact",
    ],
}

# 180 Broad Standalone Categories for Owl's Box (grouped by active segment slot)
OWLS_180_CATEGORIES: dict[str, list[str]] = {
    "CINEMA": [
        # Cinema by Language (Indian & Global) + Review Lenses (30 topics)
        "Bengali Cinema", "Hindi Cinema", "Malayalam Cinema", "Tamil Cinema", "Telugu Cinema",
        "Marathi, Kannada & Other Regional Indian Cinema", "Pan-India Blockbusters & Big Releases",
        "Indian Indie, Festival & Art-House Films", "Classic & Cult Indian Films",
        "Upcoming Indian Theatre Releases", "Hollywood & English-Language Cinema",
        "Korean & Japanese Cinema", "European & World Cinema",
        "Global Action, Thriller & Sci-Fi Films", "Global Comedy, Drama & Award Contenders",
        "Classic & Cult World Films", "Upcoming Global Theatre Releases",
        "/10 Score & Honest Breakdown", "Theatre Ticket vs. Wait-for-OTT Call",
        "Pacing, Script & Twist Check", "Acting, Direction & Craft Notes",
        "Zero Awkward Scenes Watch Check", "Ending & Plot Explainers", "Cast, Studio & Release Buzz",
        "Low-Budget Indie Breakout Films", "Soundtrack, Score & Cinematography Breakdowns",
        "Underrated Sequels & Franchise Reboots", "Late-Night Horror & Folk-Thriller Cinema",
        "Sports Biopics & Underdog Arena Films", "Festival Winners & National/Oscar Award Picks",
    ],
    "OTT": [
        # 25-54: OTT & Streaming by Genre & Language + Review Lenses
        "Crime & Investigative Thrillers", "Psychological, Suspense & Mystery Series",
        "Action, Espionage & Survival Shows", "Sci-Fi, Fantasy & Supernatural Series",
        "Comedy, Satire & Workplace Series", "Drama, Family & Relationship Series",
        "Courtroom, Political & Period Series", "True Crime & Docu-Series",
        "YouTube Series, Sketch & Short Shows", "Binge-Worthy vs. Week-to-Week Shows",
        "Bengali OTT & Web Series", "Hindi OTT & Web Series", "Malayalam OTT & Web Series",
        "Tamil & Telugu OTT & Web Series", "Marathi, Gujarati & Other Regional OTT",
        "Korean Dramas & K-Series", "Japanese Live-Action & Doramas",
        "English & Global Streaming Series", "Dubbed vs. Original Audio Picks",
        "Budget & Free-to-Watch Streaming Picks", "Season Ratings & Worth-the-Hype Check",
        "Episode-1 Hook & Pacing Verdict", "Hidden Sleeper Gems vs. Overhyped Drops",
        "Rewatch & Comfort Binge Picks", "Plot Twists & Finale Reactions",
        "Showrunner, Writing & Performance Notes", "Late-Night Mood Matchers",
        "New Drops vs. Older Must-Watches", "Ensemble & Character Chemistry", "Weekend Watchlist Debates",
    ],
    "ANIME": [
        # 55-86: Anime, Manga & LitRPG Subgenres
        "Action & Shonen Anime", "Dark Fantasy & Seinen Anime", "Sci-Fi, Mecha & Cyberpunk Anime",
        "Mystery, Psychological & Thriller Anime", "Sports & Competition Anime",
        "Slice-of-Life & Cozy Iyashikei Anime", "Comedy, Parody & Gag Anime",
        "Romance, Drama & Coming-of-Age Anime", "Historical, Samurai & Mythological Anime",
        "Horror & Supernatural Anime", "Anime Movies & OVAs", "Free YouTube Anime Drops",
        "Sub vs. Hindi Dub Comparisons", "Seasonal & Classic Throwback Anime",
        "Manga, Manhwa & Webtoon Picks", "Anime Ratings, Pacing & Studio Craft",
        "System & Status-Screen LitRPG", "Cultivation & Xianxia / Wuxia Progression",
        "Isekai & Reincarnation LitRPG", "Dungeon Crawler & Tower-Climb LitRPG",
        "VRMMO & Game-World LitRPG", "Portal Fantasy & Magic-Academy Progression",
        "Apocalypse & Survival LitRPG", "Villain, Anti-Hero & Ruthless-MC Progression",
        "Town-Building, Crafting & Base-Defense LitRPG", "Slice-of-Life & Cozy Tavern/Shop LitRPG",
        "Martial Arts, Qi & Body-Refining Progression", "Deck-Builder, Class-Evolution & Skill-Tree LitRPG",
        "Sci-Fi Space & Mecha Progression", "Regression & Time-Loop Progression Fantasy",
        "Monster-Evolution & Tamer LitRPG", "LitRPG Tropes, Power-Scaling & Audio/Read Picks",
    ],
    "SPORTS_OTT": [
        # Sports Adda (Indian & International + Universal Lenses — 30 topics)
        "Indian Cricket (Men's & Women's)", "IPL, WPL & Domestic Indian Cricket",
        "Kolkata Football & Derby Adda", "Indian Football & ISL", "Indian Chess & Mind Sports",
        "Indian Badminton, Tennis & Table Tennis", "Indian Hockey & Olympic Disciplines",
        "Kabaddi, Wrestling, Boxing & Athletics", "Rising Young Indian Athletes",
        "Historic Indian Sporting Moments", "Global Cricket & ICC Tournaments",
        "European Football (Premier League, UCL, La Liga)", "International Football & World Tournaments",
        "Formula 1 & Global Motorsport", "Global Tennis, Golf & Combat Sports",
        "International Esports & Mind Competitions", "Match Turning Points & Key Moments",
        "Tactics, Strategy & Game Plans", "Squad Selection, Captaincy & Leadership Calls",
        "Form, Slumps & Injury Returns", "Clutch Performers vs. Hype Debates",
        "Conditions, Pitch, Weather & Venue Impact", "Rules, Refereeing, VAR & DRS Debates",
        "Fan Culture, Rivalries & Stadium Buzz", "Upset Wins & Underdog Runs",
        "Upcoming Match & Series Previews",
        "Domestic Leagues, Ranji & Grassroots Talent", "Transfer Rumors, Auctions & Team Rebuilds",
        "Record-Breaking Milestones & Stat Mysteries", "Greatest Late-Night Comebacks & Thrillers",
    ],
    "CULINARY": [
        # Night Kitchen by Food Genre (30 topics)
        "Bengali Kitchen & Home Classics", "North Indian & Dhaba-Style Cooking",
        "South Indian & Coastal Dishes", "Street Food & Chaat Classics",
        "Indo-Chinese & Kolkata Tangra Style", "East & Southeast Asian Bowls / Noodles",
        "Mediterranean, Italian & Continental Bites", "Quick Egg, Paneer, Tofu & Lentil Dishes",
        "Snacks, Tikkis, Toasties & Fritters", "Soups, Stews & Light Comfort Bowls",
        "Rice, Khichdi, Pulao & Flatbread Pairings", "Desserts, Sweet Cravings & Warm Sips",
        "Leftover & Pantry Makeovers", "High-Protein & Filling Late Bites",
        "Budget & Hostel / Quick-Prep Meals", "Regional Indian Food Traditions",
        "Spice, Tadka & Flavour Pairings", "Kitchen Shortcuts & Prep Hacks",
        "Cooking Mistakes & Quick Fixes", "Craving-Crusher vs. Delivery-App Swaps",
        "Comfort Food for Rainy or Chilly Nights", "Late-Shift & Study-Break Bites",
        "Ingredient Spotlight & Swaps", "Late-Night Food Debates",
        "Electric-Kettle & No-Stove Hostel Hacks", "5-Minute Midnight Maggi & Noodle Upgrades",
        "Crunchy Roasted Chire, Muri & Chana Mixes", "One-Mug Microwave & Tawa Sweet Cravings",
        "Kolkata Street Roll & Sandwich Home Versions", "Zero-Waste Bread, Roti & Rice Reinventions",
    ],
    "REMEDY": [
        # Gender-Neutral Bedtime Remedies & Night Wind-Down (30 topics)
        "Throat Soothing & Winter Cough Comfort", "Acidity, Bloating & Heavy-Dinner Relief",
        "Sinus, Stuffiness & Cold Comfort", "Screen Fatigue & Tired Eye Care",
        "Headaches, Jaw Clenching & Temple Tension", "Neck, Shoulder & Upper-Back Stiffness",
        "Lower-Back & Desk-Posture Relief", "Tired Legs, Calves & Foot Comfort",
        "Winter Chill & Cold-Hands/Feet Warmth", "Hydration & Warm Nighttime Sips",
        "Safe Home Comfort vs. When to See a Doctor", "Gentle Mobility & Pre-Bed Stretches",
        "Falling Asleep Faster Habits", "Waking Up Less Groggy & Sleep Rhythm",
        "Overthinking & Racing-Mind Wind-Downs", "Late-Shift & Night-Owl Decompression",
        "Screen Cutoff & Phone-Out-of-Bed Habits", "Breathing & Calm-Down Techniques",
        "Sunday-Night & Next-Day Prep", "Home-Remedy Myths & Safety Checks",
        "Late-Night Gas & Indigestion Quick Comfort", "Dry Winter Lips, Hands & Skin Overnight Care",
        "Post-Commute Dust & Pollution Throat Rinse", "Shoulder-Blade & Wrist-Strain Desk Relief",
        "Leg Cramps & Calf-Tension Bedtime Soothers", "Post-Caffeine Jitters & Calm-Down Drinks",
        "Travel Fatigue & Overnight-Train Recovery", "Dry-AC Room Hydration & Nasal Comfort",
        "5-Minute Guided Unplug & Bedtime Journaling", "Gentle Morning-Prep Rituals Before Sleep",
    ],
    "WELLNESS": [
        # Tech, Money, Work & Everyday Curiosity (60 active topics across WELLNESS + LATE_CURIOSITY_2 -> full 30-day zero-repeat!)
        "UPI, Banking & Online Payment Safety", "Scams, Fake Links & Cyber Awareness",
        "Phone Battery, Storage & Performance", "Lock-Screen Privacy, App Permissions & Accounts",
        "Useful Apps, AI Tools & Digital Shortcuts", "Audio, Headphones, Displays & Gadgets",
        "Everyday Budgeting & Expense Tracking", "Impulse Spending, Sales & Subscriptions",
        "Emergency Funds, Saving & Investing Basics", "Gold, Silver & Market Basics",
        "Work, Study, Focus & Career Habits", "Splitting Bills, Commutes & Life Admin",
        "90s & 2000s Pop Culture, Cartoons & Nostalgia", "Kolkata Streets, Cafes, Landmarks & Local Lore",
        "Bengal, Indian & World History Snippets", "Origins of Iconic Foods & Cultural Habits",
        "Space, ISRO, Science & Why It Happens", "Psychology, Memory & Human Behavior",
        "Books, Essays, Music & Podcasts", "Weird Facts, Myths vs. Reality & Debates",
        "12-Rashi Tomorrow Outlook", "Panchang & Daily Timing Notes",
        "City Life & Commuter Observations", "Late-Night Reflections & Sign-Offs",
        "Hostel & Roommate Life-Hacks That Save Sanity", "Kindergarten & School-Days Nostalgia Throwbacks",
        "How Everyday Gadgets Actually Work Inside", "Hidden Browser, Keyboard & Laptop Shortcuts",
        "Cloud Storage, Passwords & Digital Declutter", "Free Skill-Building Websites & Hidden Courses",
        "Smart Salary-Day Budgeting & 50-30-20 Tweaks", "Hidden Charges in Delivery Apps, Travel & UPI",
        "Credit Score, Cashback & Reward-Card Reality", "Side-Hustle Ideas & Freelance Scam Warnings",
        "Exam, Interview & Deep-Focus Study Techniques", "Beat Procrastination & 5-Minute Start Tricks",
        "Weird Space Anomalies & Black-Hole Curiosities", "Ocean Depths & Unexplored Earth Mysteries",
        "Human Dreams, Deja Vu & Sleep-Brain Science", "Optical Illusions & Everyday Cognitive Biases",
        "Forgotten Indian Inventors & Breakthroughs", "Untold Stories of Old Calcutta & Heritage Houses",
        "Railways, Bridges & Engineering Marvels of India", "Famous Heists, Unsolved Mysteries & Cold Cases",
        "Mythology Parallel Tales Across Cultures", "Origins of Everyday English & Bengali Idioms",
        "Classic Board Games, Chess Lore & Brain Puzzles", "Retro Video Games & 2000s Cyber-Cafe Memories",
        "Iconic Indian Ad Jingles & Doordarshan Eras", "Great Scientific Accidents That Changed Life",
        "Animal Superpowers & Bizarre Nature Facts", "How Movies Create Sound Effects & CGI Magic",
        "Music Theory Quirks & Why Songs Get Stuck", "Budget Solo-Trip & Sleeper-Train Packing Hacks",
        "How Airline Pricing & Hotel Algorithms Work", "Quick Room-Organization & Desk-Setup Upgrades",
        "Plant Care & Low-Light Hostel-Window Greenery", "Everyday First-Aid & Emergency Readiness Myths",
        "Reading Weather Maps, AQI & Monsoon Patterns", "AI Tools That Actually Save Time After Work",
        "Spotting Deepfakes, AI Voice Clones & Hoaxes", "Late-Night Philosophical What-If Debates",
        "Small Acts of Kindness & Feel-Good Human Stories",
    ],
}

PINK_STORY_SITUATIONS: list[dict[str, str]] = [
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

OWLS_STORY_SITUATIONS: list[dict[str, str]] = [
    {"title": "Midnight Sudden Weekend-Escape Fever", "setup": "Wide awake past midnight on pushed-together hostel beds, Koel suddenly wants to book an impromptu trip while Shreya, Mohua, Riya, and Puja refuse to budge before picking tonight's thriller."},
    {"title": "Sunday-Night Hostel Work Blues Rescue", "setup": "All five kindergarten roommates are dreading Monday morning—so they pile onto one quilt for comfort OTT picks, sports banter, kettle snacks, and a warm bedtime reset."},
    {"title": "Post-Match Adrenaline Hostel Hangout", "setup": "Still buzzing from tonight's sports finish inside their shared hostel room, Shreya, Koel, Mohua, Riya, and Puja refuse to sleep and slide into OTT ratings, midnight food, and chill wind-down."},
    {"title": "Winter Blanket Binge & Kettle Snack Night", "setup": "Wrapped in shawls on their hostel beds after dinner, the five childhood friends debate what deserves an 8+ rating tonight before firing up the electric kettle and bedtime remedies."},
    {"title": "Long-Weekend Bucket List Hostel Session", "setup": "With a long weekend around the corner, Mohua opens a map on her hostel bed while Shreya, Koel, Riya, and Puja debate binge-watches, sports, and chilly weather."},
    {"title": "Full-Squad Late-Night Hostel Bed Adda", "setup": "All five lifelong friends claim their favorite corners of the pushed-together hostel beds tonight, trading bold OTT scores, sports laughs, midnight bites, and late-night curiosities."},
    {"title": "Breezy Hostel Balcony & Night Chill Adda", "setup": "Stepping back inside from a chilly Kolkata hostel balcony, the five roommates warm up with honest OTT reviews, kettle snacks, tomorrow's weather, and Didi's bedtime ritual."},
    {"title": "Post-Wedding Exhausted Hostel Decompression", "setup": "Finally out of heavy festive clothes back in their shared hostel room, all five flop onto their mattresses for comfort shows, sports updates, and soothing throat care."},
    {"title": "Midweek Burnout Hostel Quilt Reset", "setup": "Drained from a chaotic midweek, Koel and Puja ask Shreya, Mohua, and Riya for one killer binge pick, a quick hostel snack, and a calming sleep reset."},
    {"title": "Misty Foggy Night Stuck Inside Hostel", "setup": "Thick winter mist outside cancels late-night plans, turning their shared hostel room into a cozy hub of anime ratings, sports talk, midnight food, and warm remedies."},
    {"title": "Plotting a Surprise Birthday Hostel Plan", "setup": "Secretly whispering over a friend's birthday surprise on their hostel beds sparks debates on OTT watchlists, budget snacks, weather checks, and bedtime comfort."},
    {"title": "Late-Night Cravings & Watchlist War", "setup": "Arguing over midnight cravings inside their hostel room turns into a full-blown rating war over cinema/anime drops, sports highlights, and tomorrow's weather check."},
    {"title": "Payday Weekend Splurge vs. Save Hostel Chat", "setup": "Debating whether to splurge this weekend or stay in for a cozy hostel OTT/anime marathon under blankets leads straight into money hacks and kettle snacks."},
    {"title": "Cozy Lamp-Lit Hostel Room Wind-Down", "setup": "Phones dimmed and warm fairy lights on in their shared hostel room, the five kindergarten friends trade their best entertainment, sports, kitchen, and curiosity picks before sleep."},
    {"title": "Hostel Power-Cut Rooftop Breeze Adda", "setup": "A sudden hostel power cut sends Shreya, Koel, Mohua, Riya, and Puja onto the breezy rooftop with charged phones, debating top OTT ratings, sports drama, and midnight snacks."},
    {"title": "Midnight Muri-Chanachur & Thriller Night", "setup": "Passing around a steel bowl of spicy muri and chanachur across their hostel beds, the five argue over which thriller deserves a 9/10 before dissecting sports and night hacks."},
    {"title": "Post-Derby Football Fever Hostel Room", "setup": "Still fired up after a tense Kolkata football night, Koel and Puja keep dissecting goals while Shreya, Mohua, and Riya steer the hostel adda toward anime, kitchen snacks, and bedtime care."},
    {"title": "Late-Night Rainstorm on the Hostel Grille", "setup": "Rain drumming against the Kolkata hostel window grille turns midnight into peak adda—ranking moody web series, cooking hot kettle snacks, and prepping warm bedtime remedies."},
    {"title": "Hostel Insomnia Doom-Scroll Intervention", "setup": "Catching each other endlessly scrolling past midnight in the hostel room, they toss their phones onto the desk to swap real OTT gems, sports highlights, curiosities, and sleep tips."},
    {"title": "Distant Train Horn Hostel Daydream", "setup": "Hearing a late-night express train horn from the hostel window sparks a lively chat over Kolkata escapes, anime to download, midnight snacks, and calming sleep habits."},
    {"title": "Post-Late-Shift & Exam Hostel Rescue", "setup": "Koel and Riya just logged off a grueling late shift—Shreya, Mohua, and Puja rescue their night with sharp /10 show verdicts, quick sports recaps, kettle food, and screen-fatigue remedies."},
    {"title": "Month-End Broke Hostel Home-Theater Night", "setup": "Zero budget left for delivery apps this week, so the shared hostel room turns into a free home theater—hunting hidden OTT/anime gems, ₹30 kettle snacks, and budget hacks."},
    {"title": "Last-Over Cricket Replay Hostel Debate", "setup": "Rewatching tense match highlights on one laptop on the hostel bed turns into a full breakdown of sports drama, bingeable anime, weather updates, and late-night curiosities."},
    {"title": "Imaginary Hill-Trip Packing on Hostel Beds", "setup": "Mohua opens a map of North Bengal on her hostel quilt at 11:30 PM, sparking a tug-of-war between mountain plans, tonight's OTT watchlist, hot snacks, and weather checks."},
    {"title": "Nearby Marriage-Hall Band Keeping Hostel Up", "setup": "Distant wedding band music from down the Kolkata lane kills any chance of early sleep, so the five roommates lean into loud cinema/anime ratings, sports banter, and calming remedies."},
    {"title": "Kindergarten Throwback & Hostel Confessions", "setup": "Laughing over an embarrassing kindergarten memory inside their shared hostel room spirals into brutally honest movie ratings, sports debates, midnight cravings, and bedtime wind-down."},
    {"title": "Old-School vs. New-Gen Anime Hostel Showdown", "setup": "A playful bed-to-bed argument over classic anime legends versus brand-new seasonal drops kicks off tonight's ratings, sports banter, night kitchen, and sleep care."},
    {"title": "Post-Feast Heavy Dinner Hostel Digestion Adda", "setup": "Stuffed after a massive hostel feast, nobody can lie down yet—staying awake with crisp show reviews, sports scores, light curiosity talk, and Didi's digestion remedy."},
    {"title": "Friday Midnight No-Alarm Hostel Celebration", "setup": "With zero morning alarms set in their shared hostel room, all five stretch out on quilts for a double-feature OTT/anime rating war, weekend weather check, and midnight snacks."},
    {"title": "Early-Morning Airport Cab Hostel Wait-Out", "setup": "Staying awake together until Riya's 4 AM Kolkata airport cab turns into an all-night hostel session of thriller reviews, sports thrills, kettle snacks, and soothing sips."},
    {"title": "Waterlogged Weekend Hostel Indoor Binge", "setup": "Wet Kolkata streets ruined outdoor plans, so Shreya, Koel, Mohua, Riya, and Puja map out the ultimate indoor hostel marathon, hot snacks, and cozy bedtime remedies."},
    {"title": "Secret College-Gang Reunion Plot in Hostel", "setup": "Sketching out a surprise reunion plan on a hostel notebook leads from Kolkata commute math to weather forecasts, sports chatter, and midnight curiosities."},
    {"title": "Midnight Biryani-Craving Hostel Distraction", "setup": "Trying hard not to order ₹400 midnight biryani to the hostel gate, the five distract themselves with spicy OTT ratings, thrilling match recaps, 5-minute kettle food, and calming remedies."},
    {"title": "Quiet Post-Festival Hostel Wind-Down Night", "setup": "After days of noisy crowds and festive chaos, the quiet fairy-lit hostel room feels perfect for sleeper-hit cinema, comforting snacks, calm curiosities, and tomorrow's 12-Rashi peek."},
    {"title": "Mid-Month Routine Shake-Up Hostel Chat", "setup": "Feeling stuck in the same weekday loop, the five childhood friends trade energizing sports moments, fresh anime gems, smart money/tech shortcuts, and restful bedtime tips."},
    {"title": "Midnight Kolkata Skyline Hostel Reset", "setup": "Watching the quiet city skyline from the hostel window past midnight sparks candid talk on what to binge tonight, quick comfort food, tomorrow's chill, and peaceful sleep habits."},
]

SHOW_CAST_PROFILES: dict[str, dict] = {
    "PINK_BULLETIN": {
        "core_cast": ["NANDINI", "SOHINI"],
        "cast_summary": "2 close Bengali sisters (NANDINI elder ~35/Didi, SOHINI younger 20s) in a warm, comforting, intimate sisterly safe space for girls + optional international female guest.",
        "room_tone": "Comforting, intimate, tender, judgment-free sister-to-sister warmth for girls across everyday life.",
        "expressive_warmth_lock": "Deep cross-field clinical, styling, nutrition & budget insights stay warm, protective, and playfully affectionate—never cold textbook lecturing.",
        "allow_international_guest": True,
    },
    "OWLS_BOX": {
        "core_cast": ["SHREYA", "KOEL", "MOHUA", "RIYA", "PUJA"],
        "cast_summary": "4 to 5 childhood best friends since kindergarten days (SHREYA, KOEL, MOHUA, RIYA, PUJA) living together in the same shared hostel room.",
        "room_tone": "Comforting, relaxing, nostalgic, cozy late-night hostel-room unwinding with effortless childhood closeness.",
        "expressive_warmth_lock": "Animated kindergarten-friends laughter and bold /10 debates across Segments #1-#5 tapering softly into hushed bedside calm on Segment #6 and Outro.",
        "allow_international_guest": False,
    },
}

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
  if reg == "WELLNESS" and "WATCH" in f"{beat.get('beat_category', '')} {beat.get('screen_headline', '')}".upper():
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

  # On WEATHER beats, ONLY track the named weekend getaway (never ban generic 'Kolkata Weather' headlines!)
  if reg == "WEATHER":
    narr = " ".join(str(t.get("line", "")) for t in (beat.get("dialogue_turns") or [])) or str(beat.get("narration", ""))
    m_esc = re.search(
        r"\b(?:bookmark|trip\s+to|escape\s+to|drive\s+to|visit|getaway\s+to|toward(?:s)?)\s+([A-Z][A-Za-z'\u2019-]+(?:\s+[A-Z][A-Za-z'\u2019-]+){0,2})",
        narr,
    )
    raw_candidates = [m_esc.group(1)] if m_esc else []

  cleaned: list[str] = []
  seen_norm: set[str] = set()
  for rc in raw_candidates:
    c = _clean_subject(rc)
    cn = _normalize_text(c)
    if len(cn) < 4 or not _core_tokens(c) or cn in {"netflix", "prime video", "crunchyroll", "hoichoi", "zee5", "sonyliv", "jiohotstar", "rating", "binge it"}:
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


def load_episode_blueprint(path: str = BLUEPRINT_PATH) -> dict:
  if not os.path.isfile(path):
    return {}
  try:
    with open(path, "r", encoding="utf-8") as f:
      data = json.load(f)
    return data if isinstance(data, dict) else {}
  except Exception:
    return {}


def lock_episode_blueprint(
    edition_slot: str,
    target_date: Optional[str] = None,
    blueprint_path: str = BLUEPRINT_PATH,
    ledger_path: str = LEDGER_PATH,
) -> dict:
  """Step 0 Bone Lock: picks Situation + Broad Categories from 180-pools for Pink/Owls, or marks News event-first."""
  import random

  slot_u = (edition_slot or "MORNING").upper()
  today = _today_date(target_date)
  today_iso = today.isoformat()
  os.makedirs(os.path.dirname(os.path.abspath(blueprint_path)), exist_ok=True)

  opener_cfg = pick_opener_catchphrase(slot_u, target_date=today_iso, ledger_path=ledger_path)

  if slot_u not in ("PINK_BULLETIN", "OWLS_BOX"):
    bp = {
        "edition_slot": slot_u,
        "date": today_iso,
        "architecture": "EVENT_FIRST_NEWS",
        "bone_categories": {},
        "vetted_health_categories": [],
        "allow_international_guest": False,
        "opener_cold_open": opener_cfg,
    }
    with open(blueprint_path, "w", encoding="utf-8") as f:
      json.dump(bp, f, indent=2, ensure_ascii=False)
    return bp

  entries = load_ledger(ledger_path)
  last_used_by_cat: dict[str, str] = {}
  last_used_by_sit: dict[str, str] = {}
  cutoff_30d = (today - datetime.timedelta(days=30)).isoformat()
  for e in entries:
    if str(e.get("edition_slot", "")).upper() != slot_u:
      continue
    e_reg = str(e.get("region", "")).upper()
    if e_reg in ("BONE_CATEGORY", "BONE_SITUATION"):
      e_dt = str(e.get("date") or "")[:10]
      if e_dt == today_iso:
        continue
      target_map = last_used_by_cat if e_reg == "BONE_CATEGORY" else last_used_by_sit
      for s in (e.get("subjects") or []):
        sk = str(s).strip().lower()
        if sk and e_dt > target_map.get(sk, ""):
          target_map[sk] = e_dt

  seed_str = f"{today_iso}:{slot_u}:{today.toordinal()}"
  rng = random.Random(seed_str)
  bank = PINK_180_CATEGORIES if slot_u == "PINK_BULLETIN" else OWLS_180_CATEGORIES
  cast_cfg = SHOW_CAST_PROFILES[slot_u]

  drawn: dict[str, str] = {}
  vetted_health: list[str] = []
  _owls_reserved_beats = {
      "12-rashi tomorrow outlook",
      "panchang & daily timing notes",
      "late-night reflections & sign-offs",
  }

  def _eligible(items: list[str], s_key: str) -> list[str]:
    out_p = []
    for c in items:
      cl = c.lower()
      if "sunday-night" in cl and today.weekday() != 6:
        continue
      if slot_u == "OWLS_BOX" and s_key in ("WELLNESS", "LATE_CURIOSITY_2") and cl in _owls_reserved_beats:
        continue
      out_p.append(c)
    return out_p or list(items)

  def _pick_lru_30d(elig_items: list[str]) -> str:
    # 1. Never-used items first; 2. Items unused for >=30 days; 3. Least-recently-used oldest tier
    never_used = [c for c in elig_items if c.lower() not in last_used_by_cat]
    if never_used:
      return rng.choice(never_used)
    over_30d = [c for c in elig_items if last_used_by_cat.get(c.lower(), "") <= cutoff_30d]
    if over_30d:
      return rng.choice(over_30d)
    oldest_dt = min(last_used_by_cat.get(c.lower(), "") for c in elig_items)
    lru_pool = [c for c in elig_items if last_used_by_cat.get(c.lower(), "") == oldest_dt]
    return rng.choice(lru_pool or elig_items)

  for slot_key, pool in bank.items():
    elig = _eligible(pool, slot_key)
    chosen = _pick_lru_30d(elig)
    drawn[slot_key] = chosen
    if slot_u == "PINK_BULLETIN" and PINK_VETTED_HEALTH_RE.search(chosen):
      vetted_health.append(chosen)

  # Owls Box also gets a secondary curiosity/debate broad pick for Segment #5 (no dedicated Comeback/Travel category)
  if slot_u == "OWLS_BOX":
    elig_w = [c for c in _eligible(bank["WELLNESS"], "LATE_CURIOSITY_2") if c != drawn.get("WELLNESS")]
    drawn["LATE_CURIOSITY_2"] = _pick_lru_30d(elig_w)

  # Lock Bone Part 1: Story Situation (30-day LRU anti-repeat alongside Bone Part 2: Segment Categories)
  sit_pool = PINK_STORY_SITUATIONS if slot_u == "PINK_BULLETIN" else OWLS_STORY_SITUATIONS
  never_sit = [s for s in sit_pool if s["title"].lower() not in last_used_by_sit]
  if never_sit:
    chosen_sit = dict(rng.choice(never_sit))
  else:
    over_30d_sit = [s for s in sit_pool if last_used_by_sit.get(s["title"].lower(), "") <= cutoff_30d]
    if over_30d_sit:
      chosen_sit = dict(rng.choice(over_30d_sit))
    else:
      oldest_sit_dt = min(last_used_by_sit.get(s["title"].lower(), "") for s in sit_pool)
      lru_sit = [s for s in sit_pool if last_used_by_sit.get(s["title"].lower(), "") == oldest_sit_dt]
      chosen_sit = dict(rng.choice(lru_sit or sit_pool))
  chosen_sit["room_vibe"] = cast_cfg["room_tone"]

  bp = {
      "edition_slot": slot_u,
      "date": today_iso,
      "architecture": "BONE_THEN_MEAT",
      "cast_profile": cast_cfg,
      "allow_international_guest": bool(cast_cfg["allow_international_guest"]),
      "story_situation": chosen_sit,
      "bone_categories": drawn,
      "vetted_health_categories": vetted_health,
      "close_to_kolkata_escape_hint": (slot_u == "OWLS_BOX"),
      "opener_cold_open": opener_cfg,
  }
  with open(blueprint_path, "w", encoding="utf-8") as f:
    json.dump(bp, f, indent=2, ensure_ascii=False)
  print(
      f"[Step 0 | Bone Lock] {slot_u} ({today_iso}) -> Story='{chosen_sit['title']}' + "
      f"{len(drawn)} broad categories locked -> {blueprint_path}",
      flush=True,
  )
  return bp


def ensure_episode_blueprint(edition_slot: str, blueprint_path: str = BLUEPRINT_PATH) -> dict:
  slot_u = (edition_slot or "MORNING").upper()
  today_iso = _today_date().isoformat()
  existing = load_episode_blueprint(blueprint_path)
  if (
      existing
      and str(existing.get("edition_slot", "")).upper() == slot_u
      and str(existing.get("date", "")) == today_iso
      and (slot_u not in ("PINK_BULLETIN", "OWLS_BOX") or bool((existing.get("story_situation") or {}).get("title")))
  ):
    opener = existing.get("opener_cold_open") or {}
    if not str(opener.get("catchphrase") or "").strip():
      existing["opener_cold_open"] = pick_opener_catchphrase(slot_u, target_date=today_iso)
      try:
        with open(blueprint_path, "w", encoding="utf-8") as f:
          json.dump(existing, f, indent=2, ensure_ascii=False)
      except OSError:
        pass
    return existing
  return lock_episode_blueprint(slot_u, target_date=today_iso, blueprint_path=blueprint_path)


def record_blueprint_categories(blueprint: dict, ledger_path: str = LEDGER_PATH) -> None:
  cats = list((blueprint.get("bone_categories") or {}).values())
  if not cats:
    return
  slot_u = str(blueprint.get("edition_slot", "")).upper()
  today_iso = str(blueprint.get("date") or _today_date().isoformat())
  sit_title = str((blueprint.get("story_situation") or {}).get("title") or "").strip()
  entries = [
      e for e in load_ledger(ledger_path)
      if not (
          str(e.get("date", "")) == today_iso
          and str(e.get("edition_slot", "")).upper() == slot_u
          and str(e.get("region", "")).upper() in ("BONE_CATEGORY", "BONE_SITUATION")
      )
  ]
  entries.append({
      "date": today_iso,
      "edition_slot": slot_u,
      "region": "BONE_CATEGORY",
      "subjects": cats,
  })
  if sit_title:
    entries.append({
        "date": today_iso,
        "edition_slot": slot_u,
        "region": "BONE_SITUATION",
        "subjects": [sit_title],
    })
  save_ledger(entries, ledger_path=ledger_path)


def get_recent_hashtags(edition_slot: str, last_n_runs: int = 4, path: str = HASHTAG_HISTORY_PATH) -> set[str]:
  if not os.path.isfile(path):
    return set()
  try:
    with open(path, "r", encoding="utf-8") as f:
      data = json.load(f)
    slot_u = (edition_slot or "MORNING").upper()
    bucket_key = "PINK" if slot_u == "PINK_BULLETIN" else ("OWLS" if slot_u == "OWLS_BOX" else "NEWS")
    runs = (data.get(bucket_key) or [])[-last_n_runs:]
    return {str(t).lower() for run in runs for t in (run.get("tags") or [])}
  except Exception:
    return set()


def record_hashtag_history(edition_slot: str, tags: list[str], path: str = HASHTAG_HISTORY_PATH) -> None:
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  data: dict = {}
  if os.path.isfile(path):
    try:
      with open(path, "r", encoding="utf-8") as f:
        loaded = json.load(f)
      if isinstance(loaded, dict):
        data = loaded
    except Exception:
      data = {}
  slot_u = (edition_slot or "MORNING").upper()
  bucket_key = "PINK" if slot_u == "PINK_BULLETIN" else ("OWLS" if slot_u == "OWLS_BOX" else "NEWS")
  runs = list(data.get(bucket_key) or [])
  runs.append({"date": _today_date().isoformat(), "slot": slot_u, "tags": list(tags)})
  data[bucket_key] = runs[-20:]
  with open(path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)


def build_rotation_and_ban_prompt(
    edition_slot: str,
    target_date: Optional[str] = None,
    ledger_path: str = LEDGER_PATH,
) -> str:
  """Generates today's Bone broad-category lanes + rolling DO-NOT-REPEAT blocklist for Step 2."""
  slot_u = (edition_slot or "MORNING").upper()
  today = _today_date(target_date)
  banned_map, same_day_food = get_banned_map(slot_u, target_date=today.isoformat(), ledger_path=ledger_path)
  bp = load_episode_blueprint() if slot_u in ("PINK_BULLETIN", "OWLS_BOX") else {}
  bone_cats = bp.get("bone_categories") or {}

  lines = [
      f"\n### DAILY BONE CATEGORIES & ANTI-REPEAT MEMORY ({today.isoformat()} | {slot_u} — STRICTLY MANDATORY!):",
      "- Populate `primary_subject` on EVERY non-news beat with the exact short title/dish/ingredient/place/person featured "
      "(for multi-title OTT/Anime beats, separate with ` | `, e.g. `Chhaava | Paatal Lok S2 | Frieren`).",
      "- **TODAY'S DRAWN BROAD LANES (PULL FRESH RSS/WEB MEAT — ZERO HARDCODED REPEATS):**",
  ]

  story_sit = bp.get("story_situation") or {}
  if slot_u in ("PINK_BULLETIN", "OWLS_BOX") and story_sit.get("title"):
    lines.append(
        f"  * **LOCKED STORY SITUATION (BONE PART 1 — EPISODE SPINE):** {story_sit['title']} — {story_sit.get('setup', '')}"
    )

  if slot_u == "PINK_BULLETIN":
    for k, v in bone_cats.items():
      lines.append(f"  * **{k}:** {v}")
    lines.append(
        "  * **MINI-REEL DEPTH & SISTERLY WARMTH LOCK:** Give EVERY pillar >=2 unhurried slides with cross-field how/why craft, "
        "safety cautions, and smooth warm bridges—always sounding like two deeply affectionate sisters, never a cold lecture."
    )
    if bp.get("vetted_health_categories"):
      lines.append(
          f"  * **VETTED WOMEN'S HEALTH GUARDRAIL ({', '.join(bp['vetted_health_categories'])}):** "
          "Keep advice warm, shame-free, Reels-safe, strictly external/evidence-based, and calmly advise consulting a gynaecologist for persistent pain, burning urination, discharge changes, or lumps."
      )
    relevant_regs = list(PINK_WHEELS.keys()) + ["ANIME"]
  elif slot_u == "OWLS_BOX":
    for k, v in bone_cats.items():
      lines.append(f"  * **{k}:** {v}")
    lines.append(
        "  * **DISJOINT FROM PINK BULLETIN & CLOSE-TO-KOLKATA GROUNDING:** Never repeat any film, OTT series, or anime "
        "covered on Pink Bulletin in the last 14 days. Whenever an outing/escape comes up organically, ground it in real travel time from Kolkata."
    )
    lines.append(
        "  * **MINI-REEL DEPTH & HOSTEL WARMTH LOCK:** Give EVERY pillar >=2 spacious slides (3 on #1 & #6) with playful kindergarten-friends "
        "banter, concrete ratings/cautions, and smooth bridges—softening gently into bedside calm from Segment #6 onward."
    )
    relevant_regs = list(OWLS_WHEELS.keys()) + ["ANIME", "CULINARY"]
  elif slot_u == "EVENING":
    lines.append(
        "  * **EXPANDED DINNER & ESCAPE MINI-REEL:** Follow `todays_20min_dinner_pick` & `weekend_1hr_tours` with full recipe craft, "
        "route/budget math, and medical/digestion cautions without repeating any banned item below."
    )
    relevant_regs = ["CULINARY", "WEATHER", "TRAVEL"]
  else:  # MORNING
    lines.append(
        "  * **EXPANDED 1-HR ESCAPE MINI-REEL:** Follow `weekend_1hr_tours` with route/time from Kolkata, budget, 1 local dish, "
        "and mist/crowd caution without repeating any banned item below."
    )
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

  # Replace previous run from the EXACT same date + slot ONLY for evergreen subject regions (preserves BONE_CATEGORY)
  entries = [
      e for e in entries
      if not (
          str(e.get("date", "")) == today_iso
          and str(e.get("edition_slot", "")).upper() == slot_u
          and str(e.get("region", "")).upper() in EVERGREEN_REGIONS
      )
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
