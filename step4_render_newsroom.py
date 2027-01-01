import base64
import hashlib
import inspect
import io
import json
import math
import os
import re
import shutil
from datetime import datetime, timedelta, timezone
import subprocess
import threading as _th_4b
import time
from typing import List, Optional

from google import genai
from google.genai import types
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from pydantic import BaseModel, Field
import requests
from requests.adapters import HTTPAdapter
from visual_3d_overlays import (
    SCREEN_FX_CATALOG,
    apply_screen_fx_on_frame,
    build_arrow_geometry,
    build_festival_3d_scene,
    build_preset_3d_assets,
    classify_3d_situation,
    classify_screen_fx,
    composite_3d_preset_on_frame,
    composite_festival_3d_on_frame,
    detect_active_indian_festival,
    detect_face_and_saliency_boxes,
    draw_animated_micro_telemetry,
    draw_animated_vector_arrow,
    extract_subject_parallax_layers,
    get_festival_action_sfx_events,
    get_preset_action_sfx_events,
    get_protected_boxes,
    get_screen_fx_ffmpeg_filter,
    get_screen_fx_sfx_events,
    get_transition_sfx_events,
    is_festival_muted_for_beat,
    parse_hex_rgb,
    pick_2050_text_anim_style,
    pick_arrow_style_for_situation,
    pick_best_headline_zone,
    pick_best_slab_rect,
    VALID_ARROW_STYLES,
    VALID_PRESETS,
    render_2050_kinetic_fg_frame,
    render_2050_transition_frame,
)

_FRAME_META_BY_PNG: dict[str, dict] = {}

_CF_HTTP = requests.Session()
_CF_HTTP.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=16))
_CF_HTTP.mount("http://", HTTPAdapter(pool_connections=16, pool_maxsize=16))

CREDENTIALS_PATH = r"D:\Projects\AINewsroom\api_credentials.json"
PACKAGE_JSON = "broadcast_package.json"
DOSSIER_JSON = os.path.join("build", "deep_research_dossier.json")
BG_ART_DIR = os.path.join("build", "cf_backgrounds")
SCENE_DESIGNS_JSON = os.path.join(BG_ART_DIR, "scene_designs.json")
STEP4_GEMINI_LOG_JSON = os.path.join("build", "step4_gemini_prompts_log.json")
STEP4_CF_LOG_JSON = os.path.join("build", "step4_cloudflare_prompts_log.json")
_STEP4_LOG_LOCK = _th_4b.Lock()
_IST_S4 = timezone(timedelta(hours=5, minutes=30))


def _reset_step4_json_log(log_path: str):
  with _STEP4_LOG_LOCK:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as lf:
      json.dump([], lf)


def _append_step4_json_log(log_path: str, entry: dict):
  with _STEP4_LOG_LOCK:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    rows: list[dict] = []
    if os.path.isfile(log_path):
      try:
        with open(log_path, "r", encoding="utf-8") as rf:
          loaded = json.load(rf)
          if isinstance(loaded, list):
            rows = loaded
      except Exception:
        rows = []
    entry_out = {"timestamp_ist": datetime.now(_IST_S4).strftime("%Y-%m-%d %H:%M:%S IST"), **entry}
    rows.append(entry_out)
    tmp_p = f"{log_path}.tmp.{os.getpid()}.{_th_4b.get_ident()}"
    with open(tmp_p, "w", encoding="utf-8") as wf:
      json.dump(rows, wf, indent=2, ensure_ascii=False)
    _safe_replace_file(tmp_p, log_path)
OPENERS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "openers")
_EMOTICON_TOKS = {":P", ":D", ":)", ":/", "?!"}

TIMELINE_JSON = os.path.join("build", "timeline.json")
CARDS_DIR = os.path.join("build", "led_cards")
BEAT_CLIPS_DIR = os.path.join("build", "beat_3d_clips")
RAW_STUDIO_MP4 = os.path.join("build", "studio_3d_raw.mp4")

CANVAS_W = 1080
CANVAS_H = 1920
OUTPUT_FPS = 30

_HAS_NAMED_SUBJECT_RE = re.compile(
        r"\b(pm\s+modi|narendra\s+modi|j\.?\s*p\.?\s*nadda|nadda|mamata\s+banerjee|suvendu\s+adhikari|abhishek\s+banerjee|amit\s+shah|"
        r"rahul\s+gandhi|sonia\s+gandhi|priyanka\s+gandhi|yogi\s+adityanath|stalin|kejriwal|nitish\s+kumar|kiren\s+rijiju|rijiju|om\s+birla|"
        r"firhad\s+hakim|ashwini\s+vaishnaw|piyush\s+goyal|nirmala\s+sitharaman|jaishankar|rajnath\s+singh|akhilesh\s+yadav|"
        r"trump|biden|putin|zelensky|zelenskyy|netanyahu|xi\s+jinping|starmer|sheikh\s+hasina|yunus|eisenkot|musk|lavrov|diaz-canel|"
        r"ambani|adani|shah\s+rukh(?:\s+khan)?|srk|salman\s+khan|aamir\s+khan|amitabh|deepika|alia\s+bhatt|priyanka\s+chopra|kareena|"
        r"raashii\s+khanna|tamannaah|rashmika|prosenjit|kohli|virat|rohit\s+sharma|bumrah|dhoni|shubman|gill|kapil\s+dev|vaibhav\s+sooryavanshi|"
        r"mandhana|harmanpreet|gukesh|neeraj\s+chopra|sindhu|messi|ronaldo|mbappe|naqvi)\b",
        re.I,
    )

def _safe_remove_file(path: str, retries: int = 6):
  for attempt in range(retries):
    try:
      if os.path.isfile(path):
        os.remove(path)
      return
    except PermissionError:
      time.sleep(0.15 * (attempt + 1))
    except OSError:
      return


def _safe_replace_file(src: str, dst: str, retries: int = 12):
  """Windows-safe replace with retry backoff + copy fallback (prevents WinError 5/32 Defender/Explorer locks)."""
  last_exc: Exception | None = None
  for attempt in range(retries):
    try:
      os.replace(src, dst)
      return
    except PermissionError as exc:
      last_exc = exc
      time.sleep(0.25 + attempt * 0.15)
  try:
    shutil.copy2(src, dst)
    _safe_remove_file(src)
    return
  except Exception:
    if last_exc is not None:
      raise last_exc
    raise


def _safe_rmtree(path: str, retries: int = 6):
  if not os.path.isdir(path):
    return
  for attempt in range(retries):
    try:
      shutil.rmtree(path)
      return
    except PermissionError:
      time.sleep(0.25 * (attempt + 1))
    except OSError:
      break
  shutil.rmtree(path, ignore_errors=True)

# Modern 2026 full-bleed color palettes (borderless flat color blocks + frosted glass)
THEMES = {
    "WEST_BENGAL": {"accent": (218, 34, 58), "hl_bg": (250, 198, 34), "hl_fg": (14, 20, 36), "surface": (12, 18, 34), "tint": (22, 12, 26), "sub": (255, 224, 102)},
    "INDIA": {"accent": (218, 34, 58), "hl_bg": (250, 198, 34), "hl_fg": (14, 20, 36), "surface": (12, 20, 38), "tint": (12, 20, 42), "sub": (255, 224, 102)},
    "WORLD": {"accent": (14, 138, 168), "hl_bg": (250, 198, 34), "hl_fg": (14, 20, 36), "surface": (10, 24, 38), "tint": (10, 26, 40), "sub": (125, 240, 255)},
    "ASTROLOGY": {"accent": (132, 62, 212), "hl_bg": (250, 198, 34), "hl_fg": (20, 12, 42), "surface": (20, 12, 46), "tint": (22, 12, 48), "sub": (255, 226, 110)},
    "WEATHER": {"accent": (18, 124, 198), "hl_bg": (250, 206, 56), "hl_fg": (12, 24, 48), "surface": (10, 26, 48), "tint": (12, 30, 54), "sub": (175, 238, 255)},
    "MARKETS": {"accent": (14, 138, 92), "hl_bg": (250, 206, 56), "hl_fg": (10, 28, 22), "surface": (10, 28, 24), "tint": (8, 30, 24), "sub": (155, 252, 205)},
    "BULLION": {"accent": (182, 112, 16), "hl_bg": (252, 212, 68), "hl_fg": (28, 16, 4), "surface": (26, 18, 8), "tint": (32, 20, 8), "sub": (255, 236, 130)},
    "CULINARY": {"accent": (204, 76, 36), "hl_bg": (252, 206, 72), "hl_fg": (32, 14, 10), "surface": (28, 14, 12), "tint": (34, 16, 12), "sub": (255, 226, 140)},
    "SPORTS_OTT": {"accent": (32, 92, 212), "hl_bg": (250, 202, 40), "hl_fg": (14, 20, 42), "surface": (12, 20, 46), "tint": (14, 24, 52), "sub": (255, 228, 95)},
    "WELLNESS": {"accent": (18, 138, 126), "hl_bg": (250, 210, 74), "hl_fg": (12, 30, 32), "surface": (10, 28, 32), "tint": (10, 30, 34), "sub": (175, 252, 235)},
    # Pink Bulletin (Editorial Blush, Rose-Berry & Champagne Gold)
    "PINK_BULLETIN": {"accent": (196, 42, 108), "hl_bg": (252, 224, 234), "hl_fg": (88, 16, 52), "surface": (44, 16, 34), "tint": (48, 18, 38), "sub": (255, 226, 168)},
    "BEAUTY_WEATHER": {"accent": (196, 48, 112), "hl_bg": (252, 232, 224), "hl_fg": (82, 18, 52), "surface": (42, 16, 36), "tint": (44, 18, 38), "sub": (255, 230, 175)},
    "BEAUTY_GLOBAL": {"accent": (186, 44, 98), "hl_bg": (252, 228, 236), "hl_fg": (78, 16, 48), "surface": (40, 16, 34), "tint": (46, 18, 36), "sub": (255, 228, 168)},
    "FASHION": {"accent": (168, 30, 76), "hl_bg": (252, 236, 208), "hl_fg": (72, 12, 36), "surface": (38, 14, 28), "tint": (42, 14, 30), "sub": (255, 226, 148)},
    "LADIES_GYM": {"accent": (212, 52, 92), "hl_bg": (252, 222, 142), "hl_fg": (56, 12, 34), "surface": (42, 14, 32), "tint": (46, 16, 36), "sub": (255, 228, 148)},
    "EATING_HABITS": {"accent": (28, 134, 88), "hl_bg": (228, 248, 232), "hl_fg": (14, 58, 38), "surface": (16, 36, 28), "tint": (18, 40, 30), "sub": (196, 252, 212)},
    "SELFIE": {"accent": (196, 86, 56), "hl_bg": (254, 234, 212), "hl_fg": (78, 26, 16), "surface": (42, 20, 18), "tint": (46, 22, 20), "sub": (255, 234, 168)},
    "WOMEN_WINS": {"accent": (176, 36, 118), "hl_bg": (254, 224, 118), "hl_fg": (62, 12, 48), "surface": (40, 14, 40), "tint": (44, 16, 44), "sub": (255, 234, 138)},
    # Owl's Box (Midnight Indigo, Warm Amber-Gold & Electric Lilac)
    "OWLS_BOX": {"accent": (168, 108, 252), "hl_bg": (252, 198, 38), "hl_fg": (18, 16, 52), "surface": (16, 14, 44), "tint": (18, 16, 48), "sub": (214, 178, 255)},
    "OTT": {"accent": (196, 46, 82), "hl_bg": (252, 198, 38), "hl_fg": (18, 16, 48), "surface": (20, 14, 38), "tint": (24, 14, 40), "sub": (255, 224, 110)},
    "ANIME": {"accent": (132, 76, 248), "hl_bg": (252, 198, 38), "hl_fg": (18, 16, 52), "surface": (18, 14, 48), "tint": (20, 14, 52), "sub": (152, 244, 255)},
    "TRAVEL": {"accent": (18, 142, 158), "hl_bg": (252, 204, 52), "hl_fg": (12, 28, 40), "surface": (12, 28, 42), "tint": (12, 32, 46), "sub": (160, 246, 255)},
    "REMEDY": {"accent": (36, 138, 78), "hl_bg": (252, 212, 86), "hl_fg": (14, 36, 22), "surface": (14, 32, 24), "tint": (14, 36, 26), "sub": (188, 252, 205)},
    "COMEBACK": {"accent": (214, 96, 28), "hl_bg": (252, 204, 52), "hl_fg": (32, 16, 8), "surface": (28, 16, 14), "tint": (32, 18, 14), "sub": (255, 230, 128)},
}

# Tuple: (model_id, req_mode ['multipart'|'json'], steps_key_or_None, default_steps)
CF_MODEL_CANDIDATES = [
    ("@cf/black-forest-labs/flux-2-klein-9b", "multipart", None, 4),
    ("@cf/black-forest-labs/flux-2-klein-4b", "multipart", None, 4),
    ("@cf/black-forest-labs/flux-1-schnell", "json", "steps", 4),
    ("@cf/leonardo/lucid-origin", "json", "steps", 16),
    ("@cf/black-forest-labs/flux-2-dev", "multipart", "steps", 18),
    ("@cf/leonardo/phoenix-1.0", "json", "num_steps", 20),
]

SPECIAL_REGIONS_CARD = {
    "ASTROLOGY", "WEATHER", "MARKETS", "BULLION", "CULINARY", "SPORTS_OTT", "WELLNESS",
    "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM", "EATING_HABITS", "SELFIE",
    "OTT", "ANIME", "WOMEN_WINS", "TRAVEL", "COMEBACK", "REMEDY", "PINK_BULLETIN", "OWLS_BOX",
}

BRIGHT_NATURAL_REGIONS = {
    "WEATHER", "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM", "EATING_HABITS",
    "SELFIE", "MARKETS", "BULLION", "TRAVEL", "CULINARY", "REMEDY", "PINK_BULLETIN",
}

EDITION_STYLE_ROTATION = [
    "ultra-crisp 2026 candid lifestyle photography, authentic everyday Indian girl-next-door faces with natural skin pores and luminous sheen, balanced natural daylight key light, real lived-in modern Indian rooms with clear recognizable details",
    "sharp 2026 natural-light candid portrait photography, realistic un-airbrushed everyday Indian features, sculpted directional rim-light tracing bare skin contours and curves, clean contemporary Kolkata and Indian spaces",
    "vivid 2026 cinema-grade candid photography, crisp daylight and champagne contrast, authentic luminous bare-skin highlights, real everyday textures and natural optical depth",
    "fresh 2026 intimate candid photography, bright diffused frontal beauty fill with warm side-key contour modeling, real lived-in apartment and urban depth, razor-sharp modern clarity",
]

REGIONAL_ATTIRE_EQUIVALENTS: dict[str, dict[str, str]] = {
    "BENGAL": {
        "public_top": "sheer thin Bengali kurti or churidar (deeply unbuttoned front showing deep cleavage and bra straps)",
        "public_bottom": "churidar or fitted cotton leggings",
        "public_drape": "whisper-thin translucent Bengali handloom/mulmul/chiffon/taant saree draped loosely with its sheer anchal/pallu slipping low off the shoulder to reveal deep luscious cleavage and a wafer-thin, low-cut plunging fitted blouse with delicate thin straps or open dori tie-back",
        "private_wear": "tape jama (thin-strap lightweight sheer cotton/satin slip top or strap house-dress) or very short, loose, sheer cotton nighty",
    },
    "INDIA_OTHER": {
        "public_top": "Kameez/Kurta (North/Punjab), Angarkha/Kediya (Rajasthan/Gujarat), Pheran (Kashmir), or Sadri/Kurti Top (Central/West)",
        "public_bottom": "Salwar/Patiala/Dhoti Pants (North/Punjab), Suthan/Dogri Pants (Himachal/Jammu), Ijar (UP/Central), or Cigarette Pants/Ankle Leggings (Pan-India)",
        "public_drape": "Mekhela Chador (Assam), Nauvari/Lugade (Maharashtra), Kasavu/Mundum Neriyathum (Kerala), Madisar (TN/Karnataka), Ghagra Choli/Lehenga Odhni (Rajasthan/Gujarat), Phanek & Innaphi (Manipur), or Puan (Mizoram)",
        "private_wear": "Jhabla/Jabla (North/West/Central), Angarkha/Bandi Frock (Rajasthan/Gujarat), Chettinad/Sungudi/Kuthampilly Cotton Frock (South), Sameez/Shamij (North/Punjab), Spaghetti/Camisole/Kurti Slip (Urban), or Lady's Banian/Vest/Inner",
    },
    "ASIA": {
        "public_top": "Áo Dài (Vietnam), Baju Kurung/Kebaya (Malaysia/Indonesia/Singapore), Qipao/Cheongsam Top (China/Taiwan), Jeogori (South Korea), Baro (Philippines), or Suea Pat (Thailand)",
        "public_bottom": "Shalwar/Churidar (Pakistan/Bangladesh/Afghanistan), Quần Lụa silk trousers (Vietnam), Celana/Seluar (Malaysia/Indonesia), Baji (South Korea), or Kuzun/Lampang Pants (China)",
        "public_drape": "Sarong/Kain Panjang (Indonesia/Malaysia), Longyi/Htamein (Myanmar), Pha Sin/Chut Thai (Thailand/Laos), Sampot (Cambodia), Tapis/Malong (Philippines), Kimono (Japan), or Chima (South Korea)",
        "private_wear": "Sokchima (South Korea), Hadajuban/Surippu (Japan), Dudou/Xiaoshan (China), Áo Yếm (Vietnam), Kamisola/Saya Inner (Philippines), Sabai/Inner Slip (Thailand/Cambodia), or Baju Dalam/Kebaya Inner Slip (Malaysia/Indonesia)",
    },
    "US": {
        "public_top": "Tunic Top, Peasant Blouse, Boho/Kaftan Top, or Longline Shirt / Swing Tunic",
        "public_bottom": "Leggings, Jeggings, Skinny Pants, Tapered Trousers, or Stirrup Pants / Ankle Tights",
        "public_drape": "Wrap Maxi Dress, Sarong Skirt, or Grecian Draped Gown",
        "private_wear": "Sundress / Tie-Strap Cotton Dress, Slip / Half-Slip / Full-Slip, Camisole / Cami / Tank Slip, or Pinafore / Apron Dress",
    },
    "EUROPE": {
        "public_top": "Tunique/Chemisier (France), Smock Top/Tunic Blouse (UK/Ireland), Tunika/Blusenshirt (Germany/Austria), Kosovorotka/Rubakha (Russia/Eastern Europe), or Blusón/Túnica (Spain/Italy)",
        "public_bottom": "Fuseau/Pantalon Cigarette (France), Treggings/Tapered Leggings (UK/Ireland), Röhrenhose/Leggings (Germany/Central), Pantaloni a Sigaretta (Italy), or Mallas/Pantalón Pitillo (Spain)",
        "public_drape": "Robe Portefeuille wrap dress (France), Sarong/Pareo (Mediterranean), Palla/Stola (Italy), or Peplos/Chiton/Himation (Greece)",
        "private_wear": "Chemise/Fond de Robe (France), Shift Dress/Smock/Pinafore (UK/Ireland), Unterkleid/Hemdchen (Germany/Austria/Switzerland), Sottoveste (Italy), Combinación/Solera (Spain), Sarafan (Russia/Eastern Europe), or Underklänning (Scandinavia)",
    },
    "AUSTRALIA_NZ": {
        "public_top": "Kaftan Top, Beach Tunic, Boho Tunic, or Linen Shirt Dress",
        "public_bottom": "Full-Length Tights/Leggings or Ankle-Grazer / Slim Fit Pants",
        "public_drape": "Pareo, Beach Sarong, or Wrap Maxi Skirt / Resort Wrap",
        "private_wear": "Singlet Dress / Strappy Cotton Frock, Petticoat / Underslip, or Cami / Slip Dress",
    },
    "SOUTH_ASIA_MUSLIM": {
        "public_top": "Bangladeshi/Pakistani lightweight cotton or summer lawn Salwar Kameez / Kurti",
        "public_bottom": "matching cotton Shalwar, Churidar, or wide-leg Trousers",
        "public_drape": "sheer chiffon Orna/Dupatta or Bangladeshi Jamdani/Taant cotton Saree",
        "private_wear": "Sameez/Shamij cotton slip, thin-strap cotton house-dress (tape jama), or short lightweight cotton home nighty",
    },
    "MIDDLE_EAST": {
        "public_top": "Embroidered Linen Tunic, Flowing Kaftan Top, or Lightweight Silk Blouse",
        "public_bottom": "Tapered Linen Trousers or Flowing Wide-Leg Pants",
        "public_drape": "Lightweight Silk/Chiffon Wrap, Flowing Jalabiya, or Resort Kaftan",
        "private_wear": "Lightweight Satin/Cotton Chemise, Thin-Strap Slip Dress, or Sheer Cotton Home Kaftan",
    },
    "AFRICA": {
        "public_top": "Vibrant Ankara/Kente Peplum Top, Off-Shoulder Cotton Blouse, or Breezy Boubou Tunic",
        "public_bottom": "Fitted Trousers, Ankara Wrap Skirt, or Slim Leggings",
        "public_drape": "Draped Ankara Iro Wrap, Kente Wrapper, or Lightweight Cotton Kanga",
        "private_wear": "Thin-Strap Cotton Sundress, Lightweight Cami Slip, or Short Cotton Lounge Shift",
    },
    "LATIN_AMERICA": {
        "public_top": "Off-Shoulder Embroidered Cotton Blusa, Linen Tie-Front Top, or Breezy Tunic",
        "public_bottom": "Slim Tapered Trousers, Denim Shorts, or Fitted Leggings",
        "public_drape": "Flowing Wrap Maxi Skirt, Beach Pareo, or Draped Sundress",
        "private_wear": "Tie-Strap Cotton Sundress, Short Satin Cami Slip Dress, or Lightweight Cotton Tank Slip",
    },
}

REGIONAL_GARMENT_EXAMPLES: dict[str, str] = {
    # Indian States & Union Territories (1-36)
    "Andhra Pradesh": "Ravika",
    "Arunachal Pradesh": "Gale (worn folded short)",
    "Assam": "Riha",
    "Bihar": "Jhabla",
    "Chhattisgarh": "Polka",
    "Goa": "Short Cotton House Frock",
    "Gujarat": "Kanchli",
    "Haryana": "Angia",
    "Himachal Pradesh": "Choli",
    "Jharkhand": "Jhula",
    "Karnataka": "Kuppusa",
    "Kerala": "Ravikkai",
    "Madhya Pradesh": "Polka",
    "Maharashtra": "Polka",
    "Manipur": "Phanek (worn tucked short indoors)",
    "Meghalaya": "Short Jainsem",
    "Mizoram": "Kawrchei",
    "Nagaland": "Short Mekhala",
    "Odisha": "Shemij",
    "Punjab": "Short Kurti / Choli",
    "Rajasthan": "Kanchli",
    "Sikkim": "Honju",
    "Tamil Nadu": "Ravikkai",
    "Telangana": "Ravika",
    "Tripura": "Risa",
    "Uttar Pradesh": "Jhabla",
    "Uttarakhand": "Angra",
    "West Bengal": "Tape Jama",
    "Andaman and Nicobar Islands": "Cotton Chemise / Short Sarong",
    "Chandigarh": "Short Kurti",
    "Dadra and Nagar Haveli and Daman and Diu": "Kanchli / Polka",
    "Delhi": "Short Kurti / Camisole",
    "Jammu and Kashmir": "Poch / Short Pheran",
    "Ladakh": "Toedung",
    "Lakshadweep": "Kachi / Ravikkai",
    "Puducherry": "Ravikkai / Short Cotton Chemise",
    # Asia & Middle East (37-71)
    "Bangladesh": "Tape Jama / Shemij",
    "China": "Dudou",
    "India": "Kanchli / Tape Jama",
    "Indonesia": "Kemben / Short Sarong",
    "Iran": "Pirahan-e Kutah",
    "Japan": "Hadajuban / Short Juban",
    "Laos": "Sinh (worn tucked short indoors)",
    "Malaysia": "Kemban / Short Sarong",
    "Myanmar": "Yinzi",
    "Nepal": "Cholo",
    "Pakistan": "Choli / Short Kurti",
    "Philippines": "Camisa / Patadyong (worn short)",
    "South Korea": "Sokjeoksam / Jeogori",
    "Thailand": "Sabai / Short Pha Sin",
    "Vietnam": "Yếm",
    "Afghanistan": "Short Perahan / Choli",
    "Armenia": "Shapik (short linen inner tunic)",
    "Azerbaijan": "Koynek (short inner shirt/chemise)",
    "Bahrain": "Short Thawb / Cotton Shift",
    "Bhutan": "Wonju (short inner blouse)",
    "Brunei": "Kemban / Short Sarong",
    "Cambodia": "Sabai / Short Sampot wrap",
    "Georgia": "Perangi (short linen inner tunic)",
    "Iraq": "Short Dishdasha / Cotton Shift",
    "Israel": "Ketonet (short linen tunic)",
    "Jordan": "Short Cotton Thobe / Shift",
    "Kazakhstan": "Koilek (short inner cotton shirt)",
    "Kuwait": "Short Daraa / Cotton Shift",
    "Kyrgyzstan": "Koinok (short inner cotton tunic)",
    "Lebanon": "Short Qamis / Cotton Chemise",
    "Maldives": "Libaas (short version) / Feyli wrap",
    "Mongolia": "Tsamts (short inner cotton shirt)",
    "Oman": "Short Dishdasha / Cotton Shift",
    "Sri Lanka": "Hatte (traditional short bodice) / Camboy wrap",
    "Uzbekistan": "Koylak (short inner cotton tunic)",
    # Europe (72-108)
    "Austria": "Hemd",
    "Bulgaria": "Riza",
    "Croatia": "Košulja",
    "Czech Republic": "Rubáš",
    "France": "Chemise / Caraco",
    "Germany": "Unterhemd / Short Shift",
    "Greece": "Poukamiso",
    "Hungary": "Ingváll",
    "Ireland": "Léine",
    "Italy": "Camicia",
    "Norway": "Overdel",
    "Poland": "Koszulka",
    "Russia": "Rubakha",
    "Spain": "Jubón / Camisa Corta",
    "United Kingdom": "Shift / Chemise",
    "Albania": "Këmishë (short linen inner tunic)",
    "Belarus": "Kashulya (short linen shift)",
    "Belgium": "Hemd / Chemise",
    "Bosnia and Herzegovina": "Košulja (short cotton/linen shift)",
    "Cyprus": "Poukamiso (short cotton inner shift)",
    "Denmark": "Særk (short linen shift)",
    "Estonia": "Särk (short linen chemise)",
    "Finland": "Aluspaita / Short Linen Shift",
    "Iceland": "Skyrta / Short Wool-Linen Shift",
    "Latvia": "Krekls (short linen shift)",
    "Lithuania": "Marškiniai (short linen chemise)",
    "Moldova": "Ie / Cămașă (short embroidered blouse/shift)",
    "Netherlands": "Hemd / Borstrok (short bodice)",
    "North Macedonia": "Košula (short embroidered linen shift)",
    "Portugal": "Camisa / Corpete (short linen bodice)",
    "Romania": "Ie / Cămașă Scurtă",
    "Serbia": "Košulja (short linen chemise)",
    "Slovakia": "Košeľa / Rubáš",
    "Slovenia": "Srajca (short linen shift)",
    "Sweden": "Särk / Överdel (short linen bodice/shift)",
    "Switzerland": "Hemd / Short Linen Shift",
    "Ukraine": "Sorochka (short embroidered linen shift)",
    # Africa (109-123)
    "Cameroon": "Short Kaba",
    "Democratic Republic of the Congo": "Pagnes (worn short)",
    "Egypt": "Short Galabeya / Cotton Shift",
    "Ethiopia": "Short Kemis",
    "Ghana": "Kaba / Short Wrapper",
    "Ivory Coast": "Pagnes (worn short)",
    "Kenya": "Leso / Kanga (worn wrapped short)",
    "Madagascar": "Lamba (worn wrapped short)",
    "Mali": "Short Bazin Tunic / Wrapper",
    "Morocco": "Mansouria",
    "Nigeria": "Buba / Short Iro",
    "Senegal": "Short Boubou / Wrapper",
    "South Africa": "Short Isidwaba / Wrap",
    "Tanzania": "Kanga (worn tied short indoors)",
    "Uganda": "Short Lesu Wrap",
    # North America & Caribbean (124-138)
    "Bahamas": "Short Cotton Sundress / Wrap",
    "Barbados": "Cotton Chemise / Short Wrap",
    "Belize": "Huipil",
    "Canada": "Cotton Camisole / Tank Dress",
    "Costa Rica": "Short Cotton Camisa",
    "Cuba": "Short Bata Cubana",
    "Dominican Republic": "Short Cotton Shift / Bata",
    "El Salvador": "Huipil / Short Cotton Blouse",
    "Guatemala": "Huipil",
    "Haiti": "Karabela",
    "Honduras": "Short Cotton Camisa",
    "Jamaica": "Short Cotton Shift / Wrap",
    "Mexico": "Huipil / Quechquémitl",
    "Nicaragua": "Cotona",
    "United States": "Camisole / Babydoll / Slip",
    # South America & Atlantic (139-153)
    "Argentina": "Camisa",
    "Bolivia": "Almilla",
    "Brazil": "Bata",
    "Chile": "Short Cotton Shift",
    "Colombia": "Blusa Campesina",
    "Ecuador": "Anaco / Camisón",
    "Guyana": "Short Cotton Shift / Wrap",
    "Paraguay": "Typói",
    "Peru": "Monillo",
    "Suriname": "Short Koto Top / Wrap",
    "Uruguay": "Short Cotton Camisa",
    "Venezuela": "Short Cotton Bata",
    "French Guiana": "Short Cotton Shift / Madras Wrap",
    "Falkland Islands": "Thermal Base Top / Camisole",
    "Aruba": "Short Cotton Shift / Wrap",
    # Oceania (154-168)
    "Australia": "Singlet / Short Cotton Slip",
    "Fiji": "Sulu (worn wrapped short)",
    "French Polynesia": "Pareo (worn tied at thigh length)",
    "Guam": "Short Cotton Shift / Wrap",
    "Kiribati": "Tibuta",
    "Marshall Islands": "Short Cotton Mu'umu'u / Wrap",
    "Micronesia": "Urohs (worn tucked short)",
    "Nauru": "Short Cotton Wrap / Shift",
    "New Zealand": "Singlet / Merino Base Top",
    "Palau": "Short Cotton Wrap / Shift",
    "Papua New Guinea": "Meri Blouse",
    "Samoa": "Lavalava (worn wrapped short)",
    "Solomon Islands": "Lavalava / Short Cotton Shift",
    "Tonga": "Tupenu (worn wrapped short)",
    "Vanuatu": "Short Island Dress / Lavalava",
}

_REGIONAL_GARMENT_ALIASES: tuple[tuple[str, str], ...] = (
    (r"\b(bengali|kolkata|howrah|siliguri|darjeeling|asansol|nadia|behala)\b", "West Bengal"),
    (r"\b(kashmir|kashmiri|gurez|srinagar|bandipora|jammu)\b", "Jammu and Kashmir"),
    (r"\b(ladakhi|leh)\b", "Ladakh"),
    (r"\b(punjabi|amritsar|bathinda|ludhiana)\b", "Punjab"),
    (r"\b(mumbai|pune|marathi|nagpur)\b", "Maharashtra"),
    (r"\b(chennai|madurai|coimbatore|tamil|tamilian)\b", "Tamil Nadu"),
    (r"\b(kochi|thiruvananthapuram|malayali|malayalam)\b", "Kerala"),
    (r"\b(bengaluru|bangalore|mysuru|kannada)\b", "Karnataka"),
    (r"\b(hyderabad|telugu)\b", "Telangana"),
    (r"\b(visakhapatnam|vizag|vijayawada|andhra)\b", "Andhra Pradesh"),
    (r"\b(gujarati|ahmedabad|surat|vadodara)\b", "Gujarat"),
    (r"\b(rajasthani|jaipur|udaipur|jodhpur)\b", "Rajasthan"),
    (r"\b(lucknow|varanasi|ayodhya|noida|kanpur)\b", "Uttar Pradesh"),
    (r"\b(patna|bihari)\b", "Bihar"),
    (r"\b(bhubaneswar|puri|cuttack|odia)\b", "Odisha"),
    (r"\b(guwahati|assamese)\b", "Assam"),
    (r"\b(bhopal|indore)\b", "Madhya Pradesh"),
    (r"\b(new\s+delhi)\b", "Delhi"),
    (r"\b(pondicherry)\b", "Puducherry"),
    (r"\b(andaman|nicobar)\b", "Andaman and Nicobar Islands"),
    (r"\b(daman|diu|dadra)\b", "Dadra and Nagar Haveli and Daman and Diu"),
    (r"\b(bangladeshi|dhaka|chattogram|benapole)\b", "Bangladesh"),
    (r"\b(pakistani|lahore|karachi|islamabad)\b", "Pakistan"),
    (r"\b(nepali|kathmandu)\b", "Nepal"),
    (r"\b(chinese|beijing|shanghai)\b", "China"),
    (r"\b(japanese|tokyo|kyoto)\b", "Japan"),
    (r"\b(korean|seoul)\b", "South Korea"),
    (r"\b(vietnamese|hanoi)\b", "Vietnam"),
    (r"\b(thai|bangkok)\b", "Thailand"),
    (r"\b(filipino|manila)\b", "Philippines"),
    (r"\b(iranian|tehran)\b", "Iran"),
    (r"\b(israeli|tel\s+aviv|jerusalem)\b", "Israel"),
    (r"\b(lebanese|beirut)\b", "Lebanon"),
    (r"\b(ukrainian|kyiv|kiev)\b", "Ukraine"),
    (r"\b(russian|moscow)\b", "Russia"),
    (r"\b(french|paris)\b", "France"),
    (r"\b(german|berlin)\b", "Germany"),
    (r"\b(italian|rome|milan)\b", "Italy"),
    (r"\b(spanish|madrid)\b", "Spain"),
    (r"\b(british|britain|uk\b|england|london)\b", "United Kingdom"),
    (r"\b(irish|dublin)\b", "Ireland"),
    (r"\b(greek|athens)\b", "Greece"),
    (r"\b(dutch|amsterdam)\b", "Netherlands"),
    (r"\b(swiss|zurich|geneva)\b", "Switzerland"),
    (r"\b(swedish|stockholm)\b", "Sweden"),
    (r"\b(polish|warsaw)\b", "Poland"),
    (r"\b(egyptian|cairo)\b", "Egypt"),
    (r"\b(nigerian|lagos)\b", "Nigeria"),
    (r"\b(kenyan|nairobi)\b", "Kenya"),
    (r"\b(congo|drc)\b", "Democratic Republic of the Congo"),
    (r"\b(usa|u\.s\.a?\.?|american|new\s+york|california|washington)\b", "United States"),
    (r"\b(canadian|toronto|ottawa)\b", "Canada"),
    (r"\b(mexican)\b", "Mexico"),
    (r"\b(brazilian|rio)\b", "Brazil"),
    (r"\b(cuban|havana)\b", "Cuba"),
    (r"\b(australian|aussie|sydney|melbourne)\b", "Australia"),
)

_SORTED_GARMENT_KEYS = sorted(
    [k for k in REGIONAL_GARMENT_EXAMPLES if k != "India"],
    key=len,
    reverse=True,
) + ["India"]


def _match_regional_garment_examples(text: str, max_hits: int = 3) -> list[str]:
  """Returns exact matching 'Place: Garment' items from REGIONAL_GARMENT_EXAMPLES (specific state/country before 'India')."""
  hay = str(text or "").lower()
  if not hay:
    return []
  hits: list[str] = []
  seen: set[str] = set()
  for place in _SORTED_GARMENT_KEYS:
    if place == "India" and hits:
      break
    if re.search(rf"\b{re.escape(place.lower())}\b", hay):
      if place not in seen:
        seen.add(place)
        hits.append(f"{place}: {REGIONAL_GARMENT_EXAMPLES[place]}")
        if len(hits) >= max_hits:
          return hits
  for pat, place in _REGIONAL_GARMENT_ALIASES:
    if place not in seen and re.search(pat, hay):
      seen.add(place)
      hits.append(f"{place}: {REGIONAL_GARMENT_EXAMPLES[place]}")
      if len(hits) >= max_hits:
        break
  return hits


def _get_regional_attire_equivalents(ethnicity: str, region_str: str) -> dict[str, str]:
  """Selects exact public & private attire equivalents matching the segment's ethnicity/region."""
  hay = f"{ethnicity} {region_str}".lower()
  if re.search(r"\b(bangladesh|bangladeshi|dhaka|chattogram|chittagong|sylhet|pakistan|pakistani|lahore|karachi|islamabad|afghanistan|kabul)\b", hay):
    base = dict(REGIONAL_ATTIRE_EQUIVALENTS["SOUTH_ASIA_MUSLIM"])
  elif re.search(r"\b(bengali|kolkata|west\s+bengal|howrah|nadia|narendrapur|taki|siliguri|darjeeling)\b", hay):
    base = dict(REGIONAL_ATTIRE_EQUIVALENTS["BENGAL"])
  elif re.search(r"\b(united\s+states|usa|u\.s\.|american|california|new\s+york|texas|washington|mountain\s+view|canada|canadian|toronto|vancouver|montreal|ottawa)\b", hay):
    base = dict(REGIONAL_ATTIRE_EQUIVALENTS["US"])
  elif re.search(r"\b(australia|australian|new\s+zealand|sydney|melbourne|auckland|fiji|samoa|tonga|vanuatu|papua|guam|palau|kiribati|nauru|micronesia|polynesia|solomon|marshall)\b", hay):
    base = dict(REGIONAL_ATTIRE_EQUIVALENTS["AUSTRALIA_NZ"])
  elif re.search(r"\b(europe|european|france|french|paris|uk\b|britain|british|london|ireland|germany|german|austria|swiss|switzerland|italy|italian|spain|spanish|russia|russian|ukraine|ukrainian|greece|greek|sweden|scandinavia|poland|netherlands|dutch|belgium|portugal|bulgaria|croatia|czech|hungary|norway|albania|belarus|bosnia|cyprus|denmark|estonia|finland|iceland|latvia|lithuania|moldova|macedonia|romania|serbia|slovakia|slovenia)\b", hay):
    base = dict(REGIONAL_ATTIRE_EQUIVALENTS["EUROPE"])
  elif re.search(r"\b(iran|iranian|tehran|israel|israeli|tel\s+aviv|jerusalem|gaza|palestin|saudi|riyadh|uae|dubai|abu\s+dhabi|qatar|doha|kuwait|oman|bahrain|egypt|egyptian|cairo|turkey|turkish|istanbul|iraq|jordan|lebanon|syria|morocco|algeria|tunisia|middle\s+east|arab)\b", hay):
    base = dict(REGIONAL_ATTIRE_EQUIVALENTS["MIDDLE_EAST"])
  elif re.search(r"\b(africa|african|nigeria|nigerian|kenya|kenyan|south\s+africa|ghana|ethiopia|tanzania|uganda|zimbabwe|senegal|cameroon|congo|ivory\s+coast|madagascar|mali)\b", hay):
    base = dict(REGIONAL_ATTIRE_EQUIVALENTS["AFRICA"])
  elif re.search(r"\b(brazil|brazilian|mexico|mexican|argentina|colombia|chile|peru|cuba|cuban|venezuela|bolivia|ecuador|paraguay|uruguay|guyana|suriname|bahamas|barbados|belize|costa\s+rica|dominican|salvador|guatemala|haiti|honduras|jamaica|nicaragua|aruba|falkland|french\s+guiana|latin\s+america|hispanic)\b", hay):
    base = dict(REGIONAL_ATTIRE_EQUIVALENTS["LATIN_AMERICA"])
  elif re.search(r"\b(japan|japanese|china|chinese|korea|korean|vietnam|vietnamese|thailand|thai|cambodia|philippines|filipino|malaysia|indonesia|singapore|myanmar|laos|taiwan|hong\s+kong|brunei|mongolia|kazakhstan|kyrgyzstan|uzbekistan|armenia|azerbaijan|georgia|maldives)\b", hay):
    base = dict(REGIONAL_ATTIRE_EQUIVALENTS["ASIA"])
  elif re.search(r"\b(india|indian|delhi|mumbai|maharashtra|pune|gujarat|rajasthan|punjab|kashmir|himachal|jammu|uttar\s+pradesh|uttarakhand|bihar|jharkhand|chhattisgarh|odisha|chandipur|kerala|tamil|karnataka|chennai|bengaluru|hyderabad|telangana|andhra|assam|arunachal|manipur|meghalaya|mizoram|nagaland|sikkim|tripura|madhya\s+pradesh|goa|ladakh|chandigarh|lakshadweep|puducherry|andaman|daman|haryana|odia|marathi|punjabi|gujarati|tamilian|malayali|assamese|nepal|nepali|sri\s+lanka|bhutan)\b", hay):
    base = dict(REGIONAL_ATTIRE_EQUIVALENTS["INDIA_OTHER"])
  else:
    base = dict(REGIONAL_ATTIRE_EQUIVALENTS["BENGAL"])

  matched_garments = _match_regional_garment_examples(hay, max_hits=2)
  if matched_garments:
    base["private_wear"] = f"{'; '.join(matched_garments)} — or {base['private_wear']}"
  return base

# Hyper-detailed physical garment & fabric optics dictionary (Flux never sees unexplained regional terms)
BENGALI_PHYSICAL_GARMENT_GUIDE = """
### MANDATORY PHYSICAL FABRIC & CULTURAL GARMENT DETAIL LAW (EXPLAIN EVERY ITEM PHYSICALLY TO FLUX!):
NEVER write a bare regional word (`gamcha`, `saya`, `orna`, `ek-pachha`, `dori blouse`, `shakha-pola`, `alta`, `mulmul`, `tant`, `nighty`) by itself—Cloudflare Flux does NOT know what Bengali textiles look like unless you describe their exact weave, pattern, opacity, dampness/cling, knots, and light transmission:
1. **Checkered Bengali Cotton Towel (*Gamcha*):** A thin, handloom, single-layer, coarse-woven rectangular Indian cotton towel patterned in vivid crimson-red, mustard-orange, and off-white plaid checks with raw fringed ends; the lightweight open-weave cotton is ~25% translucent in bright window light, and when damp or wet after a bath the water-darkened fibers turn noticeably semi-sheer and cling tightly to every curve of her full bust, ribcage, and rounded hips as a short strapless tube wrap or low-knotted sarong.
2. **Unstitched Single-Drape *Mulmul* / *Tant* / *Resham* Saree (*Ek-Pachha*, No Blouse/Petticoat):** A whisper-thin, airy, single-layer handloom off-white or pastel Indian muslin-cotton weave with a narrow woven red-or-gold border wrapped directly around bare skin in one loose unstitched drape without any blouse or underskirt; the gossamer 40%-translucent cotton fibers glow softly in sunlight showing warm skin undertones and silhouettes beneath, leaving her bare shoulders, entire upper back, deep upper chest, bare waist, and a shifting high side-slit along her bare thigh exposed.
3. **Traditional Cotton Drawstring Petticoat:** Always describe it explicitly as a thin, soft, unlined solid-colored Indian cotton drawstring petticoat (never bare *saya*) gathered tightly with a knotted woven cotton drawstring cord; when tied low below her navel paired with a fitted saree blouse during mid-dressing, her bare waist, navel, and bare back stay open; when tied high above her bust like a strapless tube dress before/after a bath, the slightly damp cotton stretches snug across her upper bust contour exposing dewy bare shoulders, collarbones, upper back, and lower legs.
4. **Deep-Cut / Tie-Back (*Dori*) Bengali Blouse:** A short, tightly fitted Indian cotton or raw-silk cropped saree blouse with a deeply scooped sweetheart front revealing deep soft cleavage and an open bare back held across her shoulder blades only by thin braided fabric tie-strings knotted with tiny cloth tassels; worn alone without a saree or with only a low-tied thin cotton drawstring petticoat, leaving her bare back, soft bare midriff, navel, and rounded hips exposed.
5. **Sheer *Jamdani* / Muslin / Chiffon *Orna* (Long Scarf/Dupatta):** A long, feather-light, 50%-transparent off-white handloom muslin or pastel chiffon scarf dotted with tiny delicate woven floral motifs, draped loosely over her bare torso with bright daylight filtering straight through the sheer weave to outline her full bust and waist curves while leaving bare arms, shoulders, and legs open.
6. **Bengali Printed Cotton Home Nighty:** A lightweight, soft, thin-cotton floral-printed ankle-length Kolkata home house-dress with a deeply unbuttoned front placket or wide elastic scoop neckline slipping casually off one bare shoulder, with the thin soft cotton draping closely over her full bust and curves.
7. **Traditional Bengali Cultural Markers:** Paired glossy white carved conch-shell bangles and bright vermilion-red coral bangles alongside one thin silver-plated iron bangle on her wrists, a faint red vermilion line in her dark hair parting, a tiny round black velvet bindi centered between her eyebrows, fine black kohl lining her dark almond eyes, and bright crimson liquid red dye painted neatly along the rims of her bare feet.
8. **Very Loose, Very Short, Whisper-Thin Translucent White Cotton Home Nighty:** An airy, single-layer 45%-to-55%-translucent white cotton home nighty with a wide stretched scoop neckline that slips casually off one or both bare shoulders and a breezy short hem resting high on the bare thighs—bright window daylight or warm bedside lamp light passing softly through the open cotton weave to outline her full natural bust, trim defined waist, and shapely hips.
9. **Candid Movement & Natural Reveal Mechanics (Outerwear Always Worn — Zero Bralettes or Standalone Lingerie):**
   - *Forward Lean / Bending Over:* Leaning over a laptop, electric kettle, kitchen counter, or mirror causes the wide scoop neckline or deeply unbuttoned cotton placket to gape slightly forward, revealing either a candid glimpse of bare upper/side-bust contour and deep cleavage or the thin strap and upper cup edge of a simple everyday cotton bra.
   - *Cross-Legged / Knee-Up / Crouching / Reaching Up:* Sitting cross-legged on a hostel bed or floor mat, hugging knees, crouching, stretching, or reaching up to a shelf shifts the short airy hem of her loose white cotton nighty, oversized worn-soft cotton tee, or short satin slip dress upward along her bare hips and thighs to show a brief, natural edge of simple cotton panties underneath.
"""

BENGALI_SCENE_POOLS: dict[str, list[str]] = {
    "HOME_TRADITIONAL": [
        "wrapped in a single unstitched whisper-thin off-white handloom Indian muslin-cotton saree with a narrow woven crimson border draped directly around her bare body in a loose single-fold wrap without any blouse or underskirt—the airy 40%-translucent cotton weave glowing in warm sunlit window light to reveal soft skin contours beneath, leaving her bare shoulders, deep upper chest, entire upper back, soft bare midriff, and a loose shifting side-slit along her bare thigh exposed",
        "wearing only a thin, soft, solid-pastel Indian cotton drawstring underskirt (petticoat) gathered and knotted low below her navel with a flat woven cotton cord and no upper garment, leaving her entire upper torso, bare shoulders, collarbones, and soft midriff completely bare, accented with paired white conch-shell and red coral bangles on her wrists and a tiny round black bindi between her eyebrows",
        "wearing only a short, tightly fitted crimson raw-silk Indian cropped saree blouse cut with a deeply plunging sweetheart neckline in front and an open bare back held together by thin braided fabric tie-strings with tiny cloth tassels knotted across her shoulder blades—no saree or underskirt worn, leaving her soft bare midriff, navel, bare lower back, wide rounded hips, and full bare legs exposed",
        "wrapped in a thin, handloom coarse-woven rectangular Indian cotton towel patterned in vivid crimson-red, mustard-orange, and white plaid checks with raw fringed ends, slightly damp from a bath so the lightweight open-weave cotton darkens slightly, turns semi-sheer, and clings snugly across her full bust and upper curves as a short strapless wrap tied at the side, leaving her bare shoulders, upper chest, bare back, and full bare legs exposed in a warm sunlit Kolkata room",
        "draped loosely in a feather-light, 50%-transparent off-white handloom muslin scarf woven with tiny delicate geometric floral threads, wrapped softly across her bare torso without undergarments so bright daylight passes through the gossamer cloth revealing soft bust and waist silhouettes while leaving her bare arms, shoulders, back, and legs open",
        "seated gracefully on sunlit white cotton bedding framed by loose folds of sheer off-white muslin cloth, unadorned except for authentic everyday Bengali markers—paired glossy white conch-shell bangles, red coral bangles, a thin iron bangle on her wrist, a faint touch of red vermilion in her hair parting, a tiny round black bindi, fine black kohl around her dark almond eyes, and bright crimson liquid dye painted neatly along the edges of her bare feet",
    ],
    "CORPORATE": [
        "inside a bright sunlit modern Kolkata office cabin wearing her tightly fitted tailored cotton Bengali saree blouse with a deeply cut neckline and low-tied thin cotton drawstring petticoat—keeping her white conch-shell and red coral bangles, metal wristwatch, and tiny black bindi on, exposing her trim bare midriff, navel, rounded hips, and deep cleavage beside a glass desk",
        "standing beside a sunlit Kolkata office desk in a fine crisp pastel cotton office saree with the shoulder drape unpinned and slipping completely off both bare shoulders onto her elbows and the waist pleats loosened, exposing her bare shoulders, deep cleavage in a low sweetheart blouse, bare back, soft bare midriff, and shifting leg line",
        "standing in a bright sunlit Kolkata office room wearing a thin soft pastel cotton Indian knee-length tunic (kurti) with deeply unbuttoned collar and soft high side slits exposing bare collarbones, deep cleavage, an everyday cotton bra edge, and bare thighs beside her workspace chair",
        "leaning casually against a sunlit glass-walled Kolkata office desk wearing a crisp tailored white cotton button-down formal shirt completely unbuttoned from collar to navel and slipped off one bare shoulder over bare skin or a very loose, very short 45%-translucent white cotton slip (or a tailored blazer worn wide open over a very loose thin white cotton slip), leaving her deep sculpted cleavage, bare collarbones, and bare upper-chest contour exposed above low-rise tailored office trousers",
    ],
    "OPEN_SPACES": [
        "in a bright sunlit outdoor Bengal sightseeing setting wearing a very loose, very short 45%-translucent white cotton home nighty or breezy unbuttoned cotton shirt slipped off bare shoulders paired with casual high-waist jeans or airy cotton palazzos, exposing her bare shoulders, smooth toned arms, deep cleavage, and a candid glimpse of bare upper chest or everyday cotton bra edge in warm daylight",
        "at a sunlit Bengal riverside ghat or heritage courtyard wearing a whisper-thin pastel chiffon travel saree with the sheer shoulder drape unpinned and falling low off her bare shoulders and waist pleats loosened (or slipped aside to reveal her deeply cut fitted saree blouse and thin cotton drawstring petticoat), leaving her bare shoulders, deep cleavage, bare back, and soft bare midriff exposed",
        "on a sunlit coastal Digha or Mandarmani resort terrace wearing an unbuttoned lightweight cotton travel shirt slipping wide off bare shoulders over a 55%-sheer very short white cotton slip and short cotton shorts, exposing her bare collarbones, deep sculpted cleavage, bare upper-chest contour, and bare legs in golden breeze",
        "on a warm sunlit outdoor getaway wearing short casual denim or soft cotton shorts paired with a very loose, very short whisper-thin translucent white cotton nighty or oversized thin cotton tee slipping off one bare shoulder, exposing bare shoulders, deep cleavage, everyday cotton bra strap, and smooth bare legs",
        "on a breezy hillside homestay balcony or sunlit park walkway wearing a large, thin, semi-sheer woven cotton travel stole draped loosely over a very loose, very short whisper-thin white cotton nighty, the soft gauzy cloth folding gently across her full bust while leaving her bare shoulders, smooth arms, bare upper back, and bare thighs exposed",
    ],
    "SISTERLY": [
        "in a bright sunlit Kolkata bathroom sitting on a low plastic bath stool (pata) wrapped snugly in a damp, thin, handloom coarse-woven red-and-white checkered Indian cotton towel (gamcha) tied tightly above her full bust like a short strapless tube, the slightly wet thin cotton clinging softly to her curves with its front slit parting along her bent bare thigh while leaving dewy bare shoulders, collarbones, upper chest contour, bare back, and bare legs exposed",
        "in a sunlit Kolkata bedroom or bathroom right before or after a bath wearing a thin, slightly damp solid pastel cotton drawstring petticoat pulled high and knotted tightly above her full bust with a woven cotton cord like a short strapless tube dress, the thin damp cotton molding closely across her full bust and hips while leaving her bare shoulders, dewy collarbones, upper back, and lower legs exposed",
        "seated beside a sunlit wooden Kolkata bedroom dressing mirror during skincare wearing a very loose, very short 45%-translucent white cotton home nighty with a wide scoop neckline slipping off one bare shoulder—illuminated by warm frontal daylight so leaning forward naturally shows a candid bit of bare upper chest or everyday cotton bra edge and a brief edge of simple cotton panties along her bent bare thighs",
        "in a sunlit Kolkata bedroom wearing half-worn everyday home loungewear—a thin, soft floral-printed Bengali cotton home house-dress (nighty) deeply unbuttoned down the chest and slipped completely off one bare shoulder (or a loose oversized open shirt slipping down her arms over a very loose short white cotton nighty), exposing her bare shoulder, deep cleavage, everyday cotton bra strap, and bare leg naturally",
        "standing beside a sunlit Kolkata bedroom wardrobe mid-dressing for a family ceremony wearing only a tightly fitted deep-cut Bengali silk saree blouse with an open bare back tied with thin braided dori strings and a thin solid-colored cotton drawstring petticoat knotted low below her navel before draping the saree, exposing her sculpted bare back, trim bare midriff, bare navel, and deep front cleavage",
    ],
    "FRIENDS": [
        "lounging comfortably together on pushed-together iron-frame hostel beds and cotton pillows in a cozy fairy-lit shared Kolkata girls' hostel room wearing very loose, very short, whisper-thin 55%-translucent white cotton home nighties whose wide scoop necklines fall forward when leaning to reveal bare upper-chest contours while the short airy hems ride high over bare thighs showing simple cotton panties",
        "lounging closely on soft cotton kantha quilts in a warm lamp-lit shared Kolkata girls' hostel room wearing oversized worn-soft thin translucent white or pastel cotton t-shirts whose stretched collars slip casually off bare shoulders exposing bare side-bust or everyday cotton bra straps while curled bare knees pull the short hems high showing simple cotton panties",
        "lounging in a cozy fairy-lit shared Kolkata girls' hostel room wearing an ultra-short glossy satin camisole slip dress with thin spaghetti straps slipping off bare shoulders and a deeply plunging neckline (or an oversized crisp cotton button-down shirt left completely unbuttoned wide over a very loose, very short thin white cotton nighty), exposing collarbones, deep sculpted cleavage, bare upper-chest contours, and bare thighs with brief cotton panty edges",
        "lounging on soft hostel pillows beside study shelves in a warm lamp-lit shared Kolkata girls' hostel room wearing a thin floral-printed Kolkata cotton home nighty left deeply unbuttoned down the chest and slipped off bare shoulders or a 45%-translucent sleeveless chikankari cotton tunic deeply unbuttoned over short cotton lounge shorts, exposing smooth bare shoulders, deep cleavage, everyday cotton bra edge, and bare thighs",
        "lounging in an uninhibited private fairy-lit shared Kolkata girls' hostel room wearing short soft cotton lounge shorts paired with a very loose, very short whisper-thin white cotton home nighty or wrapped snugly in a damp red-and-white checkered cotton towel (gamcha) after a late-night wash, accented with a tiny round black bindi, thin black kohl, oxidized silver studs, and loose dark waves",
    ],
}


def _pick_bengali_scene_ring(
    pool_key: str,
    edition_id: str,
    aid: int,
    used_indices: dict[str, set[int]],
    count: int = 4,
) -> list[str]:
  """Returns 4 distinct hyper-detailed physical Bengali scenes [primary, fb1, fb2, fb3] for an image."""
  primary_pool = BENGALI_SCENE_POOLS.get(pool_key) or BENGALI_SCENE_POOLS["HOME_TRADITIONAL"]
  used = used_indices.setdefault(pool_key, set())
  seed_i = int(hashlib.md5(f"{edition_id}:{pool_key}:{aid}".encode("utf-8")).hexdigest()[:8], 16)
  start_idx = seed_i % len(primary_pool)

  chosen_primary = start_idx
  for offset in range(len(primary_pool)):
    cand_i = (start_idx + offset) % len(primary_pool)
    if cand_i not in used:
      chosen_primary = cand_i
      break
  else:
    used.clear()
  used.add(chosen_primary)

  ring = [primary_pool[chosen_primary]]
  # Gather 3 distinct fallback scenes from the same pool first, then complementary pools
  for offset in range(1, len(primary_pool)):
    if len(ring) >= count:
      break
    cand = primary_pool[(chosen_primary + offset) % len(primary_pool)]
    if cand not in ring:
      ring.append(cand)
  if len(ring) < count:
    for alt_k in ("HOME_TRADITIONAL", "SISTERLY", "OPEN_SPACES", "FRIENDS", "CORPORATE"):
      for cand in BENGALI_SCENE_POOLS[alt_k]:
        if len(ring) >= count:
          break
        if cand not in ring:
          ring.append(cand)
  return ring[:count]


REGIONAL_INTIMATE_WEAR_GUIDE = """
### REGIONAL / VILLAGE INTIMATE & COMMON WEAR DETAIL LAW (NON-KOLKATA LOCATIONS — MATCH THE EXACT STATE, VILLAGE, OR ETHNICITY!):
Whenever the news/segment is set outside Kolkata/West Bengal AND has NO named real person(s), NEVER show a Kolkata/Bengali woman or Bengali markers (`shakha-pola`, `gamcha`, `Howrah`). Instead, cast a relatable fair cute-looking healthy local woman of that exact state/ethnicity in authentic, physically described regional intimate/common wear connected to the news:
- **Madhya Pradesh (Villages & Towns):** Whisper-thin handloom Chanderi or Maheshwari cotton-silk *lugra* (single unstitched 35%-translucent weave with delicate woven border) wrapped loosely directly around her bare torso without a blouse, OR an open-back rustic tie-string *kanchli* (deep front scoop, bare back tied with thin braided cotton strings) paired with a low-tied hand-printed Bagh cotton *ghagra* exposing bare midriff, navel, and bare back, OR a thin damp striped village cotton wrap tied snug above her bust.
- **Rajasthan & Gujarat:** Backless mirror-work cotton *kanchli* held across her bare back only by thin knotted cotton tie-strings (*dori*) paired with a low-tied flared cotton *ghagra* leaving her bare back, deep cleavage, and bare midriff open; OR a feather-light 50%-translucent *bandhani* / *leheriya* chiffon *odhni* draped loosely over bare skin or a very loose, very short whisper-thin white cotton slip.
- **Maharashtra & Goa:** Traditional front-knotted Maharashtrian cotton *choli* (deep plunging front tied cleanly under the bust) paired with a loosened nine-yard cotton *nauvari* drape slipped off bare shoulders, OR a thin coastal cotton sarong/wrap tied above the bust leaving bare shoulders, deep cleavage, and legs exposed.
- **South India (Kerala, Tamil Nadu, Karnataka, Andhra, Telangana):** Whisper-thin 40%-translucent off-white Kerala *kasavu* cotton *mundu* and *neriyathu* wrapped loosely around her bare torso without a blouse; OR a damp thin handloom checkered/white cotton bath *thorthu* wrapped snug above her bust; OR a deeply cut fitted cotton *ravikkai* blouse paired with a low-tied drawstring *pavadai* petticoat exposing bare midriff, navel, and back.
- **North India (UP, Bihar, Delhi, Haryana, Uttarakhand):** 40%-translucent fine white *chikankari* muslin kurti with deeply unbuttoned front placket and bare thighs/legs, OR a thin handloom cotton drawstring petticoat tied high above the bust like a strapless tube dress, OR a loosely draped sheer village cotton saree with unpinned *aanchal* slipping off bare shoulders over a deep tie-back blouse.
- **Punjab, Himachal & Hills:** Feather-light translucent *phulkari* or chiffon *chunni* draped loosely over bare shoulders and a very loose, very short whisper-thin white cotton slip with airy cotton palazzos; OR a short deeply cut sleeveless cotton *kameez* with bare shoulders and sheer weave.
- **Northeast & Assam:** Authentic Assamese handloom cotton *mekhela* (cylindrical woven wrap) tied high directly above the bust in traditional *methoni* village home style without a blouse, exposing bare shoulders, collarbones, upper chest contour, and bare back; OR a sheer pastel woven *chador* draped loosely over bare skin.
- **United States (`US_AMERICA`):** Wide-open soft washed-denim or brushed-cotton plaid button-down shirt worn completely unbuttoned off both bare shoulders over bare skin or a very loose, very short 45%-translucent white cotton home nighty with short frayed high-cut denim cutoff shorts; OR a whisper-thin 45%-translucent white cotton home nighty or ribbed-cotton cropped tank clinging softly in warm sunlight with short cotton lounge shorts; OR an ultra-short glossy satin slip chemise with thin spaghetti straps slipping off bare shoulders; OR an unbuttoned coastal linen shirt over a very loose short white cotton slip.
- **Europe (`EUROPE` — France, Italy, Spain, UK, Germany, etc.):** Very loose, very short 45%-translucent white cotton home nighty beneath a wide-open crisp white linen shirt slipped off bare shoulders beside tall French windows; OR a whisper-thin 45%-to-55%-translucent ivory bias-cut silk slip dress worn loosely so warm sunlight outlines her curves; OR a breezy Mediterranean woven linen wrap-sarong tied low below her navel with a deeply unbuttoned silk blouse; OR a damp white cotton home bath towel wrapped snugly above her full bust.
- **Australia (`AUSTRALIA`):** Sun-faded lightweight white open linen beach shirt worn completely unbuttoned off sun-kissed bare shoulders over bare skin or a very loose, very short 45%-translucent white cotton summer nighty with short casual cotton shorts; OR a thin damp striped flat-woven cotton Turkish beach towel wrapped snugly above her full bust like a strapless tube clinging to her curves after a swim; OR a 45%-translucent white cotton-muslin summer slip dress with thin straps slipping off bare shoulders; OR an oversized worn-soft thin white cotton tee and short lounge shorts on a sunlit verandah.
- **Japan (`JAPAN`):** Authentic lightweight printed indigo-and-white cotton summer *yukata* robe worn loosely unfastened with its wide collar pulled open off both bare shoulders and a soft cloth *obi* sash knotted loosely at the waist, exposing bare collarbones, deep cleavage, bare upper back, and a shifting thigh slit; OR a whisper-thin 40%-to-50%-translucent pastel silk *juban* (traditional under-kimono slip) draped loosely off one bare shoulder; OR a damp soft white cotton bath towel wrapped tightly above her full bust like a strapless tube in warm wooden *onsen*-inspired light; OR a very loose, very short whisper-thin white cotton sleep nighty beneath an open lightweight cotton cardigan in a sunlit modern Tokyo apartment.
- **China (`CHINA`):** Authentic glossy crimson or ivory embroidered silk *dudou* (traditional diamond-shaped silk halter bodice held behind her bare neck and across her completely bare back only by thin braided silk strings) paired with low-tied airy silk lounge shorts; OR a whisper-thin 45%-to-55%-translucent pastel silk *qipao*-style short sleep slip with frog-button collar left deeply unfastened and high side-slits exposing deep cleavage and bare thighs; OR a wide-open glossy mulberry-silk home robe slipping off both bare shoulders over bare skin or a very loose short silk sleep slip; OR a feather-light translucent cream silk-gauze indoor drape wrapped loosely around bare shoulders and curves.
- **Bangladesh (`BANGLADESH` — Muslim-Majority Authentic Everyday Attire):** Cast a relatable Bangladeshi woman in modest everyday Bangladeshi attire—a long-sleeve pastel or muted cotton *salwar kameez* with a flowing matching *orna/dupatta* draped securely across her chest and shoulders, a soft breathable cotton or chiffon *hijab* headscarf framing her clean unmarked forehead, or a modest dark/muted everyday *borka/abaya* with headscarf on Dhaka streets—strictly matching Dhaka/Bangladeshi architecture, rickshaws, and street mood.
- **Global / Other Foreign Locations (Autonomous Country-Matched Common Wear — Additive to All Explicit Regions Above):** For ANY country not explicitly detailed above (e.g., Pakistan, Iran, Saudi Arabia, UAE, Egypt, Turkey, Indonesia, Malaysia, Sri Lanka, Nepal, South Korea, Vietnam, Thailand, Philippines, Brazil, Mexico, Nigeria, Kenya, South Africa, Israel, Russia), DO NOT force Western unbuttoned shirts or Bengali drapes onto them—autonomously select that exact country's **real-world common everyday/home/street wear** calibrated to the **exact same exposure & physicality tier** as our current 3-tier ladder while respecting that nation's cultural norms:
  * *Muslim-Majority & Conservative Nations (Pakistan, Iran, Gulf/Middle East, North Africa, Indonesia, Malaysia, Afghanistan):* Match local street reality with authentic modest common wear (Pakistani *shalwar kameez* + flowing *dupatta*; Middle Eastern/North African *kaftan*, *jalabiya*, or *abaya* with soft draped *hijab/shayla*; Southeast Asian *baju kurung* or *batik* wrap with headscarf; Iranian *manteau* + loose headscarf)—channeling the matching tier's allure naturally through lightweight wind-caught or backlit fabric drape, silhouette contours, expressive eyes, and graceful indoor *kaftan/jalabiya* softness rather than mismatched bare-chest street wear.
  * *Other Asia, Africa, Latin America & Global Nations:* Pick authentic common everyday/home wear at the exact matching exposure tier (e.g., Vietnamese *áo bà ba* or light slit *áo dài*, Thai *pha nung*/*sabai* wrap, Korean lightweight cotton home loungewear or sheer indoor slip, Sri Lankan *batik* house-dress, Nepali *kurta suruwal*, West/East African *ankara*/*kente* wrap *iro* or breezy *boubou*, Latin American off-shoulder cotton *blusa* or sunlit linen slip, or local airy white cotton nighty / sheer silk slip / wide-open linen shirt / damp cotton bath wrap where culturally natural)—strictly matching local architecture, forehead/cultural markers, and props!
"""

REGIONAL_SCENE_POOLS: dict[str, list[str]] = {
    "MP_CENTRAL": [
        "wrapped in a single unstitched whisper-thin handloom Madhya Pradesh Chanderi cotton-silk lugra (35%-translucent ivory-and-ochre weave with fine woven border) draped loosely directly around her bare body without a blouse, glowing in warm sunlight to show soft skin contours beneath while leaving bare shoulders, deep upper chest, bare back, and soft bare midriff exposed",
        "wearing an authentic rustic Madhya Pradesh open-back cotton kanchli (deeply scooped sweetheart front revealing deep cleavage and completely bare back tied only by thin braided cotton strings) paired with a thin low-tied Bagh hand-printed cotton ghagra skirt knotted below her navel, exposing her bare back, bare midriff, navel, and shapely hips",
        "wearing only a thin, damp, handloom coarse-woven striped Central Indian village cotton bath wrap tied snugly above her full bust like a short strapless tube—the slightly wet lightweight cotton turning semi-sheer and clinging softly to her curves while leaving her bare shoulders, upper chest, bare back, and legs exposed",
        "draped loosely in a feather-light 45%-translucent pastel Maheshwari cotton-silk odhni scarf over bare shoulders and a minimal cotton bandeau with a low-tied thin cotton drawstring underskirt, bright daylight filtering through the airy handloom weave to highlight her curves",
    ],
    "WEST_INDIA": [
        "wearing a traditional Rajasthani/Gujarati open-back cotton kanchli blouse with delicate tiny mirror-work along the deeply cut neckline and an open bare back held only by thin knotted cotton tie-strings, paired with a low-tied airy cotton ghagra skirt exposing bare midriff, bare navel, deep cleavage, and bare back",
        "draped loosely in a feather-light 50%-translucent tie-dye bandhani or leheriya chiffon odhni wrapped softly over her bare torso without undergarments, warm desert sunlight glowing through the sheer folds while leaving bare arms, shoulders, bare back, and curves highlighted",
        "wearing a thin pastel cotton drawstring underskirt tied high above her full bust like a strapless home tube wrap after a bath, exposing dewy bare shoulders, collarbones, upper chest contour, bare back, and lower legs",
        "wearing a whisper-thin pastel cotton saree with the shoulder drape unpinned and slipping off both bare shoulders over a deeply scooped tie-back choli, exposing bare shoulders, deep cleavage, bare midriff, and shapely hips",
    ],
    "MAHARASHTRA_GOA": [
        "wearing a traditional front-knotted Maharashtrian cotton choli blouse with a deeply plunging neckline tied cleanly right beneath her bust, paired with a loosened thin cotton nine-yard lugade saree whose shoulder drape slips off her bare shoulders, exposing deep cleavage, bare shoulders, bare midriff, and bare navel",
        "wearing only a tightly fitted front-knotted cotton choli and a thin low-tied cotton drawstring petticoat mid-dressing beside a sunlit wooden mirror, exposing her bare midriff, bare navel, deep cleavage, and bare back",
        "wrapped in a thin damp lightweight striped coastal cotton sarong tied snugly above her bust like a short strapless tube, the slightly wet thin weave clinging softly to her curves with bare shoulders, upper chest, and full bare legs exposed",
        "wearing a wide-open unbuttoned breezy coastal cotton shirt slipping off both bare shoulders over a very loose, very short 45%-translucent white cotton slip and short cotton shorts in warm sunlit breeze",
    ],
    "SOUTH_INDIA": [
        "wrapped in a single unstitched 40%-translucent off-white Kerala kasavu handloom cotton mundu and neriyathu with a narrow woven gold border draped loosely around her bare torso without a blouse, warm tropical daylight glowing through the fine cotton to leave bare shoulders, deep upper chest, bare back, and bare waist exposed",
        "wrapped snugly in a thin, damp, traditional off-white handloom South Indian cotton bath thorthu towel tied tightly above her full bust like a short strapless tube, the slightly wet thin weave clinging to her curves while leaving dewy bare shoulders, collarbones, upper chest, bare back, and bare legs exposed",
        "wearing only a short, deeply cut traditional South Indian cotton ravikkai saree blouse paired with a thin low-tied cotton drawstring pavadai underskirt knotted below her navel, exposing deep cleavage, bare midriff, bare navel, and shapely hips",
        "draped loosely in a whisper-thin pastel chiffon half-saree davani slipped off one bare shoulder over a deeply scooped sleeveless choli and low-tied flowing cotton skirt, exposing bare shoulders, deep cleavage, and bare waist",
    ],
    "NORTH_INDIA": [
        "wearing a whisper-thin 40%-translucent white Lucknowi chikankari muslin kurti with deeply unbuttoned front neckline and delicate hand-embroidered motifs, worn lightly without heavy bottoms so warm sunlight filters through the sheer cotton and reveals her bare thighs and deep cleavage",
        "wearing a thin, slightly damp pastel cotton drawstring underskirt pulled up and knotted tightly above her full bust like a strapless tube dress in a sunlit courtyard or bedroom, exposing bare shoulders, dewy collarbones, upper chest contour, and bare legs",
        "wearing a soft lightweight village cotton saree with the shoulder drape unpinned and falling loosely off both bare shoulders over a deeply cut open-back tie-string choli, exposing bare shoulders, deep cleavage, bare back, and bare midriff",
        "draped loosely in a feather-light 50%-translucent pastel cotton or chiffon dupatta wrapped across her bare torso without undergarments above a low-tied airy cotton skirt, warm daylight outlining her curves",
    ],
    "PUNJAB_HILLS": [
        "draped loosely in a feather-light 45%-translucent pastel chiffon chunni scarf with delicate woven border wrapped over bare shoulders and a very loose, very short whisper-thin white cotton home nighty with airy cotton palazzos, exposing bare shoulders, deep cleavage, and candid bare upper-chest contours",
        "wearing a short deeply cut sleeveless cotton kameez with a wide plunging sweetheart neckline and sheer side slits, paired with casual shorts or loosened drape exposing bare shoulders, deep cleavage, and shapely curves",
        "wearing an unbuttoned lightweight cotton shirt slipped off both bare shoulders over a very loose, very short 45%-translucent white cotton nighty and short cotton lounge shorts in crisp sunlit hillside window light",
        "wearing a thin glossy plunging thin-strap satin home slip dress with one strap resting off her bare shoulder beside a sunlit hillside balcony or bedroom window",
    ],
    "NORTHEAST_INDIA": [
        "wearing a traditional Assamese handloom soft cotton mekhela wrap skirt tied high directly above her full bust in authentic village home methoni style without a blouse, leaving her bare shoulders, collarbones, upper chest contour, bare upper back, and lower legs exposed",
        "draped loosely in a whisper-thin 40%-translucent pastel handloom chador scarf over bare skin and a low-tied woven mekhela skirt, warm sunlit breeze shifting the sheer weave across her curves while leaving bare shoulders, arms, and midriff exposed",
        "wrapped snugly in a thin, slightly damp handloom red-bordered white Assamese cotton gamosa towel tied tightly above her bust like a short strapless wrap, leaving bare shoulders, upper chest, bare back, and legs exposed",
        "wearing a deeply cut sleeveless woven cotton choli paired with a low-tied handloom mekhela skirt below her navel, exposing bare shoulders, deep cleavage, bare midriff, and bare navel",
    ],
    "US_AMERICA": [
        "wearing a soft washed-denim or lightweight plaid cotton button-down shirt left completely unbuttoned from collar to hem and slipped off both bare shoulders over bare skin or a very loose, very short 45%-translucent white cotton slip, paired with short frayed high-cut denim cutoff shorts in a sunlit modern American apartment, exposing bare collarbones, deep cleavage, bare upper-chest contour, bare midriff, and bare thighs",
        "wearing a very loose, very short 45%-translucent white cotton home nighty or whisper-thin ribbed-cotton cropped tank riding high above her bare navel with short casual cotton lounge shorts in bright golden American window light, exposing deep cleavage, bare midriff, and bare legs",
        "wearing an ultra-short glossy champagne or blush satin camisole slip chemise with thin spaghetti straps slipping loosely off bare shoulders and a deeply plunging neckline in a sunlit modern American bedroom, exposing bare collarbones, deep cleavage, and bare thighs with a brief cotton panty edge",
        "wearing a breezy unbuttoned white cotton coastal shirt slipping wide off sun-kissed bare shoulders over a very loose, very short whisper-thin white cotton slip and short casual cotton shorts in warm golden daylight, exposing bare shoulders, deep cleavage, bare stomach, and legs",
    ],
    "EUROPE": [
        "wearing a very loose, very short 45%-translucent white cotton home nighty beneath a wide-open crisp white linen shirt slipping off both bare shoulders beside tall sunlit French-balcony windows, exposing bare collarbones, deep cleavage, bare upper-chest contour, and bare thighs with a brief edge of cotton panties",
        "wearing a whisper-thin 45%-to-55%-translucent ivory bias-cut mulberry-silk slip dress with thin straps slipping off one bare shoulder, warm European window sunlight glowing through the fine silk to trace her curves while exposing bare shoulders, deep cleavage, and bare thighs",
        "wearing a deeply unbuttoned sheer Mediterranean linen blouse tied loosely at the ribs over bare skin or a very loose short white cotton slip paired with a low-tied lightweight woven linen wrap-sarong with a high shifting side-slit, exposing bare shoulders, deep cleavage, bare midriff, and bare legs",
        "wrapped snugly in a slightly damp, thin soft white European cotton bath towel tied tightly above her full bust like a short strapless tube beside sunlit tall casement windows, leaving dewy bare shoulders, collarbones, upper chest contour, bare back, and full bare legs exposed",
    ],
    "AUSTRALIA": [
        "wearing a breezy sun-faded white lightweight linen beach shirt left completely unbuttoned wide off sun-kissed bare shoulders over bare skin or a very loose, very short 45%-translucent white cotton summer nighty and short casual cotton shorts in bright sunlit Australian coastal home light, exposing bare collarbones, deep cleavage, bare upper chest, and bare legs",
        "wrapped snugly in a thin, damp, flat-woven striped coastal cotton Turkish bath towel with fringed edges tied tightly above her full bust like a short strapless tube after a swim—the slightly wet lightweight cotton clinging closely to her curves while leaving dewy bare shoulders, upper chest, bare back, and full bare legs exposed",
        "wearing an airy 45%-translucent white cotton-muslin summer slip sundress with delicate eyelet weave and thin straps slipping casually off both bare shoulders on a bright sunlit Australian timber verandah, warm daylight filtering softly through the thin cotton and exposing bare shoulders, deep cleavage, and bare legs",
        "wearing an oversized worn-soft thin white cotton tee slipping off one bare shoulder paired with short high-cut coastal lounge shorts in a bright sunlit Australian apartment living room, exposing bare shoulders, deep cleavage, everyday cotton bra strap, and toned bare legs",
    ],
    "JAPAN": [
        "wearing a thin, lightweight traditional indigo-and-white floral printed Japanese cotton summer yukata robe worn loosely unfastened with its wide overlapping collar pulled open off both bare shoulders and a soft cloth obi sash knotted loosely at the waist on warm timber flooring, exposing bare shoulders, deep cleavage, bare upper back, and a loose shifting side-slit along her bare thigh",
        "wearing a whisper-thin 40%-to-50%-translucent pastel ivory silk juban (traditional Japanese under-kimono slip) draped loosely off one bare shoulder with an open plunging crossover neckline in bright shoji-filtered daylight, glowing softly to outline her curves while exposing bare shoulders, deep cleavage, and bare legs",
        "wrapped snugly in a damp, thin, soft white Japanese cotton bath towel tied tightly above her full bust like a short strapless tube in warm cedar-wood and sunlit steamy bath light, the slightly wet lightweight cotton clinging gently to her curves while exposing dewy bare shoulders, collarbones, upper chest contour, and bare legs",
        "wearing a very loose, very short 45%-translucent white cotton home nighty beneath an open lightweight cotton cardigan slipping off her bare shoulders in a bright sunlit modern Tokyo apartment, exposing bare shoulders, deep cleavage, bare upper chest, and bare thighs",
    ],
    "CHINA": [
        "wearing an authentic glossy crimson or warm-ivory embroidered Chinese silk dudou—a traditional diamond-shaped silk halter bodice tied behind her bare neck and across her completely bare back only by thin braided silk strings—paired with low-tied airy silk lounge shorts in sunlit contemporary room light, exposing her entire bare back, bare shoulders, side cleavage, bare midriff, and bare legs",
        "wearing a whisper-thin 45%-to-55%-translucent pastel silk qipao-inspired short home sleep slip with traditional knotted frog-button collar left deeply unfastened down the chest and high curved side-slits along both hips, glowing in warm window light to expose deep cleavage, bare midriff contours, and bare thighs",
        "wearing a glossy mulberry-silk Chinese home robe left completely wide open and slipping off both bare shoulders over bare skin or a very loose, very short thin silk sleep slip with short satin lounge shorts in a bright sunlit modern apartment, exposing bare collarbones, deep cleavage, bare stomach, and bare legs",
        "draped loosely in a feather-light 45%-translucent cream silk-gauze indoor wrap inspired by soft traditional drapery over bare shoulders and a very loose short silk slip with a low-tied flowing sheer-edged skirt, warm daylight passing through the airy silk to highlight her curves",
    ],
    "BANGLADESH": [
        "wearing a modest long-sleeve pastel cotton Bangladeshi salwar kameez with a soft flowing matching orna draped securely across her chest and shoulders and a lightweight cotton hijab headscarf framing her clean unmarked forehead",
        "wearing an everyday modest printed Bangladeshi cotton salwar kameez with a full flowing chiffon orna draped neatly over her head and torso in authentic Dhaka street style",
        "wearing a modest muted-tone everyday Bangladeshi borka and flowing dark chiffon hijab headscarf neatly pinned under her chin on a lived-in Dhaka street",
        "wearing a modest full-sleeve handloom Bangladeshi cotton kameez with a wide matching woven orna wrapped gracefully around her shoulders and head",
    ],
    "MENA_PAK_REGIONAL": [
        "wearing an authentic whisper-thin 45%-to-50%-translucent Pakistani summer lawn shalwar kameez or flowing regional kaftan with a deeply scooped or unbuttoned front neckline and sheer chiffon dupatta slipped completely off both bare shoulders onto her elbows, natural leaning or reaching movement revealing bare collarbones, bare shoulders, deep sculpted cleavage, a subtle candid peek of everyday bra strap or upper cup edge, and trim waist contour against authentic regional architecture",
        "wearing a lightweight 45%-translucent embroidered regional cotton kameez or plunging open-collar linen jalabiya slipped casually off one bare shoulder with high side-slits in bright sunlit courtyard light, exposing bare shoulders, deep cleavage, a brief candid peek of everyday bra strap, and fluid silhouette contours",
        "wearing an airy pastel regional summer lawn kameez with a low-cut sweetheart neckline and sheer dupatta draped loosely below her bare shoulders in natural daylight matching authentic local streets and architecture",
        "wearing a breezy lightweight embroidered regional cotton kaftan or printed lawn shalwar kameez with open collarbones and soft flowing sleeves inside a sunlit local apartment",
    ],
    "KOREA_SE_ASIA": [
        "wearing a lightweight 45%-translucent pastel cotton home lounge slip beneath an unbuttoned airy linen cardigan slipping casually off one bare shoulder in bright sunlit Seoul or Southeast Asian apartment daylight, exposing smooth collarbones and soft bare-shoulder contours",
        "wearing an authentic airy modern regional cotton wrap or light pastel silk-blend home slip dress with thin straps slipping off one bare shoulder in warm sunlit window light",
        "wearing a breezy unbuttoned crisp cotton shirt slipped casually off bare shoulders over a soft thin white cotton slip and short casual cotton shorts inside a sunlit modern East or Southeast Asian room",
        "wearing a sleek contemporary sleeveless cotton summer dress or airy local batik home lounge wrap bathed in warm golden daylight",
    ],
    "GLOBAL_OTHER": [
        "wearing a very loose, very short 45%-translucent white cotton home nighty slipping off one bare shoulder in a bright sunlit contemporary local apartment, exposing bare shoulders, deep cleavage, bare upper-chest contour, and bare thighs with a brief edge of cotton panties",
        "wearing an ultra-short glossy satin camisole slip dress with thin spaghetti straps slipping loosely off bare shoulders and a deeply plunging neckline in warm frontal window light",
        "wearing a crisp lightweight linen button-down shirt left completely unbuttoned wide off both bare shoulders over bare skin or a very loose, very short thin white cotton slip with low-rise casual shorts, exposing bare collarbones, deep cleavage, and bare midriff",
        "wrapped snugly in a thin damp white cotton bath towel or lightweight linen sarong tied tightly above her full bust like a short strapless tube, exposing dewy bare shoulders, collarbones, upper chest contour, bare back, and bare legs",
    ],
}


def _detect_regional_pool_key(blob_l: str, reg_g: str) -> str:
  """Maps non-Kolkata locations/ethnicities to their authentic regional intimate/common wear pool."""
  if re.search(r"\b(madhya\s+pradesh|bhopal|indore|gwalior|jabalpur|ujjain|chanderi|maheshwar|malwa|bundelkhand|chhattisgarh|raipur)\b", blob_l):
    return "MP_CENTRAL"
  if re.search(r"\b(rajasthan|jaipur|udaipur|jodhpur|kota|gujarat|ahmedabad|surat|vadodara|rajkot|kutch|marwari|gujarati)\b", blob_l):
    return "WEST_INDIA"
  if re.search(r"\b(maharashtra|mumbai|pune|nagpur|nashik|thane|marathi|goa|panaji|konkan)\b", blob_l):
    return "MAHARASHTRA_GOA"
  if re.search(r"\b(kerala|kochi|thiruvananthapuram|malayalam|tamil\s+nadu|chennai|madurai|coimbatore|tamil|karnataka|bengaluru|bangalore|mysuru|kannada|andhra|telangana|hyderabad|visakhapatnam|telugu|south\s+india)\b", blob_l):
    return "SOUTH_INDIA"
  if re.search(r"\b(uttar\s+pradesh|lucknow|varanasi|ayodhya|kanpur|noida|agra|prayagraj|kannauj|bihar|patna|gaya|jharkhand|ranchi|delhi|new\s+delhi|gurugram|haryana|uttarakhand|dehradun|odisha|bhubaneswar|puri|cuttack)\b", blob_l):
    return "NORTH_INDIA"
  if re.search(r"\b(punjab|punjabi|amritsar|ludhiana|chandigarh|himachal|himalaya|himalayan|shimla|manali|kangra|dharamshala|kashmir|jammu|srinagar|ladakh)\b", blob_l):
    return "PUNJAB_HILLS"
  if re.search(r"\b(assam|assamese|guwahati|silchar|shillong|meghalaya|manipur|imphal|mizoram|nagaland|tripura|agartala|sikkim|gangtok|arunachal|northeast)\b", blob_l):
    return "NORTHEAST_INDIA"
  if re.search(r"\b(united\s+states|u\.s\.a?\.?|usa|america|american|new\s+york|manhattan|washington|california|los\s+angeles|texas|miami|chicago|silicon\s+valley|wall\s+street|pentagon|hollywood)\b", blob_l):
    return "US_AMERICA"
  if re.search(r"\b(europe|european|e\.u\.|france|french|paris|lyon|britain|british|u\.k\.|uk\b|london|england|scotland|ireland|irish|dublin|germany|german|berlin|munich|italy|italian|rome|milan|spain|spanish|madrid|barcelona|netherlands|dutch|switzerland|swiss|sweden|norway|poland|greece|portugal|austria|belgium|brussels|serbia|ukraine|ukrainian|russia|russian|moscow)\b", blob_l):
    return "EUROPE"
  if re.search(r"\b(australia|australian|aussie|sydney|melbourne|brisbane|perth|adelaide|canberra|queensland|gold\s+coast|new\s+zealand|auckland)\b", blob_l):
    return "AUSTRALIA"
  if re.search(r"\b(japan|japanese|tokyo|kyoto|osaka|yokohama|hokkaido|okinawa|shibuya|yen|anime|j-pop)\b", blob_l):
    return "JAPAN"
  if re.search(r"\b(china|chinese|beijing|shanghai|shenzhen|guangzhou|chengdu|hong\s+kong|taiwan|taipei|yuan|renminbi)\b", blob_l):
    return "CHINA"
  if re.search(r"\b(bangladesh|dhaka|chattogram|chittagong|sylhet|rajshahi|khulna|barishal|comilla|narayanganj|benapole|yunus|hasina|awami\s+league|bnp)\b", blob_l):
    return "BANGLADESH"
  if re.search(r"\b(pakistan|islamabad|lahore|karachi|rawalpindi|peshawar|iran|tehran|saudi|riyadh|dubai|abu\s+dhabi|uae|qatar|doha|kuwait|oman|bahrain|egypt|cairo|jordan|lebanon|syria|iraq|afghanistan|kabul|gaza|palestin|morocco|algeria|tunisia|indonesia|jakarta|malaysia|kuala\s+lumpur)\b", blob_l):
    return "MENA_PAK_REGIONAL"
  if re.search(r"\b(south\s+korea|korea|korean|seoul|busan|vietnam|hanoi|thailand|bangkok|philippines|manila|singapore|sri\s+lanka|colombo|nepal|kathmandu)\b", blob_l):
    return "KOREA_SE_ASIA"
  return "GLOBAL_OTHER"


def _pick_regional_scene_ring(
    pool_key: str,
    edition_id: str,
    aid: int,
    used_indices: dict[str, set[int]],
    count: int = 4,
) -> list[str]:
  """Returns 4 distinct hyper-detailed physical regional scenes [primary, fb1, fb2, fb3] for non-Kolkata locations."""
  primary_pool = REGIONAL_SCENE_POOLS.get(pool_key) or REGIONAL_SCENE_POOLS["GLOBAL_OTHER"]
  used = used_indices.setdefault(f"REG:{pool_key}", set())
  seed_i = int(hashlib.md5(f"{edition_id}:REG:{pool_key}:{aid}".encode("utf-8")).hexdigest()[:8], 16)
  start_idx = seed_i % len(primary_pool)
  chosen_primary = start_idx
  for offset in range(len(primary_pool)):
    cand_i = (start_idx + offset) % len(primary_pool)
    if cand_i not in used:
      chosen_primary = cand_i
      break
  else:
    used.clear()
  used.add(chosen_primary)
  return [primary_pool[(chosen_primary + i) % len(primary_pool)] for i in range(min(count, len(primary_pool)))]


# =============================================================================
# COMPLETE 3-TIER STANDALONE SITUATIONAL SCENE RINGS [Original, Fallback 1, Fallback 2]
# =============================================================================
PINK_SITUATIONAL_SCENES: dict[str, list[str]] = {
    "PRE_BATH_PATAS": [
        "Wide three-quarter sunlit candid photograph  with generous uncluttered upper tiled-wall headroom inside a bright Kolkata residential bathroom, showing two relatable fair, cute-looking, healthy 20- and 22-year-old Bengali sisters with realistic skin pores, bright dark almond eyes lined with thin kohl, thick dark wavy hair clipped up in messy buns with stray neck wisps, and fit trim feminine hourglass builds featuring delicate collarbones, smooth toned arms, full natural busts, defined waists, and rounded hips seated close on low plastic bath stools (patas). Tilting her chin down with mildly concerned furrowed brows and parted lips while pointing to a dry patch on her lower thigh, the 20-year-old wears a soaked, 55%-translucent crimson-and-white checkered coarse-woven cotton towel (gamcha) knotted low around her hips so her smooth bare upper back, shoulders, and side-bust contour remain open; leaning close with crinkled-eye warmth and a reassuring smile, the 22-year-old wears a damp, 55%-sheer very loose, very short white cotton home nighty clinging softly across her bare upper chest and full bust while riding high on her bent bare thighs to reveal simple cotton panties as she dips two fingertips into a stainless-steel bowl of golden besan-turmeric paste and dabs it onto her sister's skin beside a plastic bucket, mug, and moisturizer bottle",
        "Wide three-quarter sunlit candid photograph  with generous uncluttered upper tiled-wall headroom inside a bright Kolkata residential bathroom, showing two fair, cute-looking, healthy 20- and 22-year-old Bengali sisters with fine skin pores, thin everyday kohl, claw-clipped dark wavy hair, and trim fit hourglass builds seated closely on low plastic bath stools (patas). With a soft inquisitive furrow pointing out dry or chafed thigh skin under warm window light, the 20-year-old wears a damp 25%-translucent red-and-white checkered handloom cotton gamcha tied snugly above her bust whose overlapped front slit parts naturally along her bent bare thigh; leaning in with a warm, caring smile, the 22-year-old wears a very loose, very short 45%-translucent white cotton home nighty whose wide scoop neckline gapes slightly forward to reveal deep sculpted cleavage and a candid bit of bare upper chest while the short airy hem rides up over her bent bare thighs showing an edge of simple cotton panties as she dabs besan-turmeric paste from a steel bowl beside a bucket, mug, and lotion bottle",
        "Wide three-quarter bright daylight candid photograph  with clean tiled-wall headroom inside a sunlit Kolkata bathroom, featuring two fair, cute-looking, healthy 20- and 22-year-old Bengali sisters with glowing natural pores, messy claw-clipped dark wavy hair, smooth toned arms, and trim fit hourglass builds seated on low plastic bath stools (patas). Tilting her bare forearm toward warm daylight with curious brows while her elder sister leans in smiling reassuringly and actively dabbing homemade besan-turmeric paste from a small steel bowl onto her skin, both wear slightly damp, thin solid pastel cotton drawstring petticoats pulled high and knotted snugly above their busts like strapless tube dresses exposing dewy bare shoulders, collarbones, upper chest contours, and lower legs beside a plastic bucket, mug, and everyday moisturizer",
    ],
    "ACTIVE_BATHING": [
        "Wide three-quarter sunlit candid photograph  with generous uncluttered upper tiled-wall headroom inside a warm, steam-filled Kolkata bathroom lit by morning sunbeams through a frosted ventilator window, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with glowing wet warm-ivory skin, damp dark waves twisted into a messy high bun with wet neck wisps, tiny black bindi, and a trim fit feminine hourglass build with sculpted collarbones, smooth toned arms, full natural bust, defined waist, and rounded hips. Eyes half-closed in peaceful sensory relief with her head tilted slightly back and a serene relaxed smile as water beads down her cheekbones and throat under a glistening shower stream, she wears a drenched, 60%-sheer white handloom cotton wrap clung tightly across her bare bust, ribcage, and hips, raising both smooth toned arms to actively lather golden herbal ubtan paste across her wet collarbones and shoulders as the lifted posture pulls the soaked short hem high along her bare thighs amid swirling sunlit steam and a terracotta ubtan bowl nearby",
        "Wide three-quarter sunlit candid photograph  with tall uncluttered tiled-wall headroom inside a warm steam-filled Kolkata bathroom, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with glowing wet skin pores, damp pinned-up wavy hair, tiny black bindi, and a fit trim hourglass figure smiling serenely with eyes half-closed while pouring warm water from a plastic mug over her wet bare shoulders. Wrapped in a wet, water-darkened thin red-and-mustard checkered handloom cotton gamcha tied snugly above her bust or a soaked, very loose, very short 45%-translucent white cotton home nighty, the damp open weave turns noticeably semi-sheer and clings closely to her full bust, trim waist, and shapely hips while her lifted arms actively lather golden herbal ubtan across her glistening shoulders and raise the wet short hem slightly along her bare thighs beside a terracotta bowl and plastic bucket",
        "Wide three-quarter bright sunlit candid photograph  with generous upper tiled-wall headroom inside a warm steamy Kolkata bathroom, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with radiant dewy skin, damp dark waves in a high bun, thin kohl, and a healthy trim hourglass silhouette smiling peacefully as warm mug water cascades over her bare shoulders. Wrapped securely in a damp, soft solid-pastel cotton drawstring petticoat knotted high above her bust like a strapless tube wrap exposing glistening bare shoulders, collarbones, upper chest contour, and smooth toned arms, she actively rubs golden herbal ubtan lather onto her wet forearm with fine water droplets, soft morning steam, terracotta ubtan bowl, soap dish, and plastic bucket visible",
    ],
    "TEL_MAKHA_OIL": [
        "Wide three-quarter morning-lit candid photograph  with generous uncluttered pastel-wall headroom across a woven grass mat (madur) on a cool Kolkata mosaic bedroom floor, showing two relatable fair, cute-looking, healthy 20- and 22-year-old Bengali sisters with realistic pores, thick dark wavy hair, and trim fit hourglass builds. Seated cross-legged in front with eyes blissfully closed, completely relaxed brows, and a contented smile, the 20-year-old wears a thin floral Kolkata cotton home nighty left deeply unbuttoned down the chest and slipped off both bare shoulders exposing her bare upper chest, deep cleavage, and side-bust contours; seated right behind her on the mat, the 22-year-old grins affectionately while parting her sister's waves and actively massaging warm coconut-methi oil from a small stainless-steel bati into her scalp, wearing a 55%-sheer very loose, very short white cotton home nighty whose forward-tilted scoop neckline gapes open over bare upper chest while her cross-legged posture pulls the airy short hem high across her bare thighs revealing simple cotton panties beside a wooden comb and claw clip",
        "Wide three-quarter sunlit morning candid photograph  with clean pastel-wall headroom on a woven madur mat in a Kolkata bedroom, showing two fair, cute-looking, healthy Bengali sisters with soft youthful cheeks and fit trim hourglass silhouettes. Sitting cross-legged in front with relaxed closed eyes and a blissful smile, the younger wears a thin floral cotton home nighty with top front buttons deeply undone and one sleeve slipped off her bare shoulder revealing smooth collarbones, deep cleavage, and her everyday cotton bra strap and upper cup edge; leaning forward behind her with tender focus to massage warm coconut-methi oil from a steel bati into her scalp, the elder wears a very loose, very short 45%-translucent white cotton home nighty whose wide neckline parts slightly to reveal a candid bit of bare upper chest while the short hem shifts up over her bent bare thighs showing a brief cotton panty edge",
        "Wide three-quarter bright morning candid photograph  with uncluttered bedroom wall headroom across a woven madur mat in a Kolkata home, showing two fair, cute-looking, healthy 20- and 22-year-old Bengali sisters with warm affectionate smiles, glowing pores, and healthy trim hourglass builds. The younger sister sits cross-legged with tranquil closed eyes wearing a soft pastel floral cotton home nighty slipped casually off one bare shoulder while the elder sister—dressed in a lightweight white cotton home nighty or fitted deep-scoop cotton cropped blouse and low-tied cotton drawstring petticoat—parts her dark waves and massages warm coconut-methi oil from a gleaming stainless-steel bati into her scalp with a wooden comb and red claw clip resting beside them",
    ],
    "DRESSING_TABLE_GROOM": [
        "Wide three-quarter natural-light candid portrait  with generous uncluttered bedroom-wall headroom beside a polished teakwood Kolkata almirah mirror dotted with sticker bindis and glass balm jars, featuring two fair, cute-looking, healthy 20- and 22-year-old Bengali sisters with fine skin pores, thin kohl, and fit trim hourglass figures. Leaning closely toward the mirror with focused half-narrowed eyes, softly parted lips, and tilted chin tracing fine black kohl along her lower lash line or smoothing beetroot-ghee lip balm onto her lips, the 22-year-old wears a short, tightly fitted crimson raw-silk cropped saree blouse cut with a deeply plunging sweetheart front and a wide bare back tied loosely by thin braided dori strings paired with a thin unlined cream cotton drawstring petticoat knotted low below her navel—exposing her entire sculpted bare back, bare waist, visible navel, deep cleavage, and side-bust contour; leaning over her bare shoulder holding a round hand mirror with sparkling approving eyes, the 20-year-old wears a 55%-sheer very loose, very short white cotton nighty slipped off one shoulder whose forward tilt gapes open to show bare upper chest",
        "Wide three-quarter crisp daylight candid portrait  with clean upper headroom beside a wooden Kolkata almirah dressing mirror and small cosmetic jars, showing two fair, cute-looking, healthy Bengali sisters with fit trim hourglass builds. Focused on the mirror with tilted chin applying black kohl or tinted lip balm, the elder wears a tightly fitted deep-cut crimson raw-silk tie-back dori saree blouse and a thin solid-colored cotton drawstring petticoat tied low below her navel exposing her smooth bare back, trim bare midriff, bare navel, and deep front cleavage; leaning warmly behind her shoulder holding a hand mirror steady with a fond smile, her sister wears a very loose, very short 45%-translucent white cotton home nighty slipped off one bare shoulder exposing her collarbone, everyday cotton bra strap, and a slight glimpse of bare upper chest",
        "Wide three-quarter bright daylight candid photograph  with uncluttered upper headroom beside a sunlit Kolkata wooden dressing mirror lined with balm jars and nail oil bottles, showing two fair, cute-looking, healthy Bengali sisters with cheerful focused expressions and healthy trim hourglass builds. Seated side-by-side, one sister wears a fitted sweetheart cotton saree blouse and low-tied soft cotton drawstring petticoat applying fine black kohl or beetroot lip balm while her sister in a soft pastel floral cotton home nighty slipped slightly off one bare shoulder steadies the hand mirror and smiles brightly in warm frontal light",
    ],
    "ALTA_FOOT_CARE": [
        "Wide three-quarter morning-lit candid photograph  with generous uncluttered bedroom-wall headroom inside a sunlit Kolkata home, showing a fair, cute-looking, healthy 22-year-old Bengali woman with natural skin pores, thin kohl, tiny round black velvet bindi, paired glossy white conch-shell (shakha) and red coral (pola) bangles, loose dark waves, and a fit trim hourglass figure seated on the edge of a cotton-sheeted wooden bed (khat) beside a warm-water plastic foot tub. Looking down with serene absorbed focus and a gentle smile as she traces bright crimson liquid alta along her bare foot rim or massages thick herbal balm into her heels, she wears a single unstitched 50%-translucent off-white handloom mulmul cotton saree (ek-pachha) with narrow woven crimson border wrapped loosely directly around her bare body without a blouse or petticoat—bright morning light glowing through the gossamer cotton to trace her full bust and trim bare waist while her lifted bare leg opens a high side slit across her bare hip and upper thigh and her forward lean parts the chest fold showing bare upper chest",
        "Wide three-quarter sunlit candid photograph  with clean upper wall headroom inside a bright Kolkata bedroom, showing a fair, cute-looking, healthy 22-year-old Bengali woman with shakha-pola bangles, tiny black bindi, dark kohl-lined almond eyes, and a fit trim hourglass silhouette seated on a cotton-sheeted wooden khat beside a foot tub, alta bottle, and rosewater mist. Smiling calmly while carefully painting crimson alta or applying heel balm onto her lifted bare foot, she wears a single 40%-translucent off-white mulmul drape (ek-pachha) or a very loose, very short 45%-translucent white cotton home nighty slipped off one bare shoulder—her forward lean gently opening the wide neckline to reveal deep sculpted cleavage and a candid bit of bare upper chest while the short hem shifts along her bent bare thighs showing a brief edge of simple cotton panties",
        "Wide three-quarter warm morning-lit candid photograph  with uncluttered wall headroom inside a tidy sunlit Kolkata bedroom, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with natural glowing skin pores, tranquil focused smile, shakha-pola bangles, and tiny black bindi seated on crisp cotton bedding beside a small warm-water tub and alta bottle. Wearing a soft pastel handloom cotton saree draped casually over a deep-scoop sleeveless cotton blouse or a lightweight white cotton home house-dress with bare shoulders, she traces bright crimson alta neatly along the rim of her bare foot or rubs rich balm into her heels under diffused frontal daylight",
    ],
    "INTIMATE_COMFORT_TALK": [
        "Wide three-quarter diffused daylight candid photograph  with generous uncluttered bedroom-wall headroom inside a quiet sunlit Kolkata bedroom with pale cotton curtains, showing two relatable fair, cute-looking, healthy 20- and 22-year-old Bengali sisters with realistic pores, warm expressive eyes, and fit trim hourglass builds seated closely facing each other on crisp cotton bedding with bolsters. Listening with attentive, gently vulnerable eyes and a relieved half-smile, the younger wears a thin pastel floral Kolkata cotton home nighty unbuttoned deeply down the chest and slipped off one bare shoulder exposing bare upper-chest contour and deep cleavage; facing her with calm reassuring eye contact and a tender smile, the elder wears a 55%-sheer very loose, very short white cotton home nighty glowing softly in morning daylight to trace her curves—its wide scoop neckline gaping slightly over bare upper chest while her cross-legged stance lifts the short airy hem revealing simple cotton panties—holding a folded stack of white organic cotton cloths, warm chamomile tea mug, and fabric-wrapped hot-water bag between them",
        "Wide three-quarter diffused morning candid photograph  with clean uncluttered headroom inside a serene Kolkata bedroom with pale cotton curtains, showing two fair, cute-looking, healthy Bengali sisters seated closely on cotton bedding with bolsters, folded white organic cotton cloths, chamomile tea mug, and a hot-water bag. The younger listens with soft relieved eyes in a thin floral cotton home nighty deeply unbuttoned at the placket and slipped off one bare shoulder exposing her collarbone and everyday cotton bra strap; speaking warmly with gentle reassuring gestures, the elder wears a very loose, very short 45%-translucent white cotton home nighty whose airy weave softly traces her curves, its wide scoop showing a subtle bit of bare upper chest and its short hem resting high over bent bare thighs showing a brief cotton panty edge",
        "Wide three-quarter warm daylight candid photograph  with uncluttered bedroom headroom inside a bright Kolkata home, featuring two relatable fair, cute-looking, healthy Bengali sisters seated closely on crisp cotton bedding with bolsters, folded soft white cotton cloths, a steaming chamomile tea mug, and a hot-water bag. With calm reassuring smiles and tender sisterly eye contact, one wears a soft pastel floral cotton home nighty slipped slightly off one shoulder while the elder wears a lightweight white cotton house-dress in warm diffused frontal window light",
    ],
    "RELATIONSHIPS_ADDA": [
        "Wide three-quarter golden-hour candid photograph  with tall uncluttered twilight-sky headroom on a breezy Kolkata rooftop (chhad) parapet or bolster-piled bed, showing two relatable fair, cute-looking, healthy Bengali sisters with wind-kissed dark wavy hair and fit trim hourglass silhouettes leaning closely over clay bhaar tea. Tilting her phone screen toward her sister with a thoughtful frown and furrowed brows, one wears a 55%-sheer very loose, very short white cotton home nighty backlit by golden sunset sun outlining her bare curves, her seated posture lifting the breezy short hem across her bare thighs revealing simple cotton panties while the wide neckline slips down one bare shoulder exposing bare side-bust; beside her, the elder listens intently with a wise half-smile and a comforting hand on her bare shoulder in an oversized cotton home shirt unbuttoned wide over a 50%-sheer short white cotton nighty gaping across bare upper chest",
        "Wide three-quarter golden late-afternoon candid photograph  with tall open sky headroom on a breezy Kolkata rooftop parapet or cozy bolster-piled bed, showing two fair, cute-looking, healthy Bengali sisters sharing spiced tea in clay bhaars and steel tumblers. One shows a text message on her smartphone with a candid thoughtful frown wearing a feather-light 50%-translucent off-white handloom muslin orna draped loosely over a very loose, very short 45%-translucent white cotton home nighty whose short hem shifts along her bare thighs showing an edge of cotton panties; beside her, the elder listens with warm empathy wearing a deeply unbuttoned oversized cotton home shirt slipped off both bare shoulders over a short thin white cotton nighty revealing deep cleavage and an everyday cotton bra edge",
        "Wide three-quarter golden-afternoon candid photograph  with clean sky headroom on a Kolkata rooftop parapet overlooking blurred neighborhood rooftops, showing two fair, cute-looking, healthy Bengali sisters sharing clay-cup cha and leaning close over a smartphone message with empathetic, comforting smiles. Dressed casually in a lightweight floral cotton home nighty slipped slightly off one shoulder and a breezy sleeveless pastel cotton kurti with a sheer muslin orna resting low on her arms, warm sunset key-light highlights their expressive faces",
    ],
    "PET_PARENTING": [
        "Wide three-quarter sunlit candid lifestyle photograph  with generous uncluttered sky and balcony headroom on a breezy Kolkata verandah, showing a relatable fair, cute-looking, healthy 22-year-old Bengali woman with bright expressive dark almond eyes, radiant affectionate smile, loose dark wavy hair catching golden rim-light, and a fit trim hourglass figure kneeling lovingly beside her pet indie dog or tabby cat. Wearing a 55%-sheer very loose, very short white cotton home nighty backlit by morning sun outlining her full bust, defined waist, and rounded hips, her forward kneeling posture causes the wide scoop neckline to gape open revealing bare upper-chest contour and deep cleavage while the breezy short hem rides high along her bent bare thighs exposing simple cotton panties as she gently brushes her pet's coat and sets down a clean steel bowl of home-cooked rice and water",
        "Wide three-quarter sunlit candid photograph  with generous open headroom on a Kolkata apartment balcony or mosaic verandah, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling warmly as she kneels beside her pet indie dog or tabby cat brushing its coat and offering a stainless-steel bowl of food and water. Dressed in a very loose, very short 45%-translucent white cotton home nighty slipped casually off one bare shoulder or a sleeveless deep-V cotton kurti with sheer orna low on her elbows, her forward kneeling posture parts the loose neckline gently showing deep cleavage and her everyday cotton bra strap while lifting the short airy hem slightly over her bent bare thighs to reveal a brief cotton panty edge",
        "Wide three-quarter crisp morning candid photograph  with clean balcony headroom in Kolkata, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with glowing pores, warm loving grin, and loose dark waves kneeling beside her pet indie dog or tabby cat setting down a stainless-steel bowl of home-cooked rice and fresh water. Wearing a breezy sleeveless deep-V pastel cotton kurti paired with a sheer muslin orna around her smooth toned arms and casual cotton lounge pants, golden morning sunlight illuminates her natural bond as the pet leans happily into her knee",
    ],
    "BALCONY_PLANTS_HOME": [
        "Wide three-quarter crisp morning-lit candid photograph  with tall uncluttered sky headroom on an iron-grilled Kolkata balcony lined with terracotta pots (tubs) of bougainvillea, money plants, and tulsi, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with bright joyful eyes, a home-proud smile, and a fit trim hourglass build. Wearing a 55%-sheer very loose, very short white cotton home nighty backlit by bright morning sun outlining her curves or a 50%-translucent ek-pachha pastel mulmul drape, stretching one smooth toned arm upward with small pruning shears while pouring water from a steel mug slips the wide collar off her bare shoulder revealing bare side-bust contour and lifts the short airy hem high over her bare upper thigh showing simple cotton panties",
        "Wide three-quarter morning-lit candid photograph  with clean sky headroom on an iron-grilled Kolkata balcony crowded with leafy terracotta pots or beside a sunlit study desk being organized with folded sarees and fairy lights, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with glowing skin pores and an unhurried happy smile. Wearing a very loose, very short 45%-translucent white cotton home nighty catching the breeze or a 40%-translucent pastel mulmul drape, reaching up with pruning shears and a watering mug slips the loose neckline off one shoulder showing her collarbone, everyday cotton bra strap, and a brief edge of cotton panties along her raised hip",
        "Wide three-quarter bright morning candid photograph  with open sky headroom on a sunlit Kolkata apartment balcony filled with potted tulsi and bougainvillea, featuring a fair, cute-looking, healthy 22-year-old Bengali woman beaming with genuine pride as she prunes leaves with small shears and waters the soil from a steel mug or tidies folded sarees and fairy lights on a wooden desk. Wearing a lightweight floral cotton home nighty or breezy sleeveless pastel cotton kurti with loose dark wavy hair catching golden morning rim-light",
    ],
    "FASHION_DORI_ALMIRAH": [
        "Wide three-quarter bright front-lit candid photograph  with generous uncluttered ceiling headroom inside a sunlit Kolkata bedroom beside an open vintage steel Godrej almirah stacked with Jamdani, Tant, and silk sarees, showing two fair, cute-looking, healthy 20- and 22-year-old Bengali sisters with fine pores, thin kohl, loose wavy hair, and fit trim hourglass builds. Standing before a tall wooden mirror turning three-quarter over her bare shoulder with a bright cheeky smile, one sister wears only a thin unlined cotton drawstring petticoat knotted low below her navel and a tightly fitted deep-cut silk saree blouse whose completely bare back is held by thin braided dori tie-strings slightly unfastened at the top tie—exposing her sculpted bare back, trim bare waist, visible navel, deep cleavage, and bare side-bust contour—while her sister steps close behind in a 55%-sheer short white cotton nighty gaping slightly at the neckline as she ties the delicate dori strings",
        "Wide three-quarter natural-light candid photograph  with generous ceiling headroom inside a sunlit Kolkata bedroom beside an open Godrej almirah stacked with neatly folded sarees and a tall wooden mirror, showing two fair, cute-looking, healthy Bengali sisters with sparkling playful smiles and fit trim hourglass silhouettes. Facing the mirror mid-dressing, one sister wears a tightly fitted deep-cut Bengali silk saree blouse with a plunging sweetheart front and open bare back held by knotted braided dori strings and tassels paired with a thin solid-colored cotton drawstring petticoat tied low below her navel—exposing her smooth bare back, trim waist, bare navel, and deep cleavage—while her elder sister in a low-draped pastel mulmul saree with unpinned pallu slipped off one bare shoulder or a very loose 45%-translucent short white cotton nighty adjusts the dori knot and pins neat pleats",
        "Wide three-quarter crisp morning candid photograph  with uncluttered bedroom ceiling headroom beside an open saree almirah and tall mirror in a Kolkata home, showing two fair, cute-looking, healthy Bengali sisters laughing warmly while styling heirloom sarees. One sister wears a graceful low-draped handloom silk saree with its sheer pallu slipped casually off one bare shoulder over a fitted sweetheart silk blouse while her sister adjusts the pleats at her waist beside silver jhumkas and glass bangles laid out on the cotton bed",
    ],
    "FASHION_FIT_SUPPORT": [
        "Wide three-quarter natural-light candid photograph  with clean uncluttered wall headroom inside a bright Kolkata bedroom beside a sunlit dressing mirror with a soft tailor's measuring tape draped around her neck, showing two relatable fair, cute-looking, healthy Bengali sisters with fit trim hourglass builds, delicate collarbones, smooth toned arms, and warm matter-of-fact smiles. Both wear 55%-sheer very loose, very short white cotton home nighties whose wide scoop necklines slip loosely off their bare shoulders—bright frontal daylight passing through the gossamer white cotton to clearly outline their everyday cotton bra straps, upper cups, and natural bust contours while lifting an arm to compare breathable strap widths raises the short hem slightly at the hip showing simple cotton panties",
        "Wide three-quarter warm daylight candid photograph  with ample clean wall headroom inside a Kolkata bedroom beside a dressing mirror with a measuring tape looped around her neck, showing two fair, cute-looking, healthy Bengali sisters with calm reassuring smiles holding breathable cotton strap samples and fabric seams in hand. Both wear very loose, very short 45%-translucent white cotton home nighties slipped casually off bare shoulders so frontal window light softly outlines their everyday cotton bra straps and upper cup edges as the elder gestures calmly toward her shoulder and under-bust line to explain everyday comfort",
        "Wide three-quarter bright daylight candid photograph  with clean bedroom headroom beside a wooden dressing mirror in Kolkata, showing two fair, cute-looking, healthy Bengali sisters with warm helpful smiles and a tailor's measuring tape draped over her shoulder holding neat breathable cotton strap samples in hand. Dressed cleanly in soft lightweight white cotton home nighties and pastel cotton loungewear exposing bare shoulders and smooth toned arms in crisp frontal window light",
    ],
    "FASHION_COLOR_UNDERTONE": [
        "Wide three-quarter sharp daylight portrait  with tall blurred curtain headroom beside a bright north-facing Kolkata apartment window, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with luminous warm-ivory skin pores, thin kohl, excited sparkling eyes, and an eager smile tilting her head slightly. Wearing a 55%-sheer very loose, very short white cotton home nighty slipped off one bare shoulder or a deeply cut tie-back dori silk blouse and low-tied thin cotton drawstring petticoat, lifting both smooth toned arms to hold two crisp handloom fabrics in the exact featured color pairing directly beneath her bare collarbones and jawline opens the loose neckline to expose bare upper-chest contours and deep cleavage while raising the airy short hem slightly along her bare thighs showing a brief edge of cotton panties, with silver jhumkas laid out on the bed behind",
        "Wide three-quarter crisp daylight portrait  with tall uncluttered curtain headroom beside a bright Kolkata apartment window, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling excitedly as she holds two contrasting handloom fabrics in the exact featured color pairing beneath her collarbones and jawline to test undertone glow. Dressed in a very loose, very short 45%-translucent white cotton home nighty slipped off one bare shoulder or a deeply scooped tie-back dori blouse and low-tied cotton petticoat, her raised posture reveals sculpted collarbones, deep cleavage, and a subtle glimpse of bare upper chest or everyday cotton bra strap beside oxidized jhumkas on the bed",
        "Wide three-quarter bright natural-light portrait  with uncluttered window-curtain headroom inside a sunlit Kolkata bedroom, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with radiant warm-ivory skin and a delighted curious smile holding two vibrant handloom drapes in the exact featured color pairing beneath her chin and collarbones. Wearing a graceful low-draped neutral cotton saree over a fitted sleeveless sweetheart blouse or a lightweight white cotton house-dress in crisp frontal daylight",
    ],
    "FASHION_BAZAAR_DARJI": [
        "Wide three-quarter sunlit candid lifestyle photograph  with generous uncluttered wall headroom at a wooden Kolkata room table spread with hand-embroidered kantha swatches, golden lace borders, tailor's chalk, steel shears, and brown-paper Gariahat parcels, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with sparkling eyes and an excited creative grin. Dressed in a 50%-translucent pastel chiffon or handloom cotton saree draped low below her navel with its unpinned sheer pallu fallen completely off both bare shoulders onto her elbows over a deeply plunging backless tie-string blouse, leaning forward over the table accentuates sculpted collarbones, deep cleavage, bare upper-chest contour, and trim bare waist as she holds a fresh lace trim up against a silk sleeve",
        "Wide three-quarter sunlit candid photograph  with clean upper headroom at a wooden Kolkata table covered with kantha swatches, lace trims, chalk, shears, and Gariahat boutique parcels, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling with creative excitement holding a fresh lace border against a silk blouse cut. Wearing a whisper-thin pastel chiffon or handloom cotton saree draped low with its sheer unpinned pallu slipping casually off both bare shoulders over a deeply cut sweetheart blouse, her leaning posture highlights bare shoulders, deep cleavage, and a trim bare waist",
        "Wide three-quarter bright daylight candid photograph  with uncluttered wall headroom at a sunlit Kolkata wooden worktable strewn with kantha swatches, lace trims, chalk, scissors, and brown-paper bazaar parcels, featuring a fair, cute-looking, healthy 22-year-old Bengali woman beaming enthusiastically while matching lace borders to silk fabric. Dressed gracefully in a pastel handloom cotton saree over a fitted sleeveless blouse in warm frontal daylight",
    ],
    "GLOBAL_JAPAN": [
        "Wide three-quarter crisp natural-light candid vanity photograph  with generous uncluttered wooden shoji-screen headroom inside a sunlit Tokyo room, featuring a relatable fair, cute-looking, healthy 22-year-old Japanese woman with porcelain luminous skin, realistic pores, bright serene eyes, a soft refreshed smile, dark wavy hair pinned half-up, and a trim fit hourglass build. Wearing a 50%-translucent pastel ivory silk juban slip or lightweight indigo floral cotton yukata left deeply unfastened and slipped off both bare shoulders with a loosely knotted obi sash, leaning forward toward a low wooden mirror to pat milky fermented rice water from a ceramic bowl and camellia oil onto her cheeks and hair parts the open wrap across her bare upper chest and side-bust while the shifting lower slit exposes her bare hip and thigh",
        "Wide three-quarter sunlit candid vanity photograph  with clean shoji-screen headroom in a minimalist Tokyo wooden room, featuring a fair, cute-looking, healthy 22-year-old Japanese woman smiling serenely while actively patting fermented rice water and camellia oil onto her cheeks and hair tips beside a ceramic bowl and glass vial. Wearing a lightweight indigo-and-white floral cotton summer yukata loosely unfastened with its wide collar pulled open off both bare shoulders or a 40%-translucent ivory silk juban off one bare shoulder, her forward lean naturally reveals delicate collarbones, deep cleavage, and a candid glimpse of bare upper chest with a shifting thigh slit",
        "Wide three-quarter bright morning candid photograph  with uncluttered shoji-screen headroom in a sunlit Tokyo room, featuring a fair, cute-looking, healthy 22-year-old Japanese woman with radiant porcelain skin and a calm gentle smile applying fermented rice water from a ceramic bowl onto her glowing cheeks. Dressed cleanly in a lightweight indigo floral cotton summer yukata robe tied neatly with a soft cloth obi exposing bare collarbones and forearms in diffused window light",
    ],
    "GLOBAL_EUROPE": [
        "Wide three-quarter diffused morning candid photograph  with airy tall-ceiling headroom beside sunlit Parisian French-balcony windows or a Mediterranean stone courtyard, featuring a relatable fair, cute-looking, healthy 22-year-old European woman with rosy luminous ivory skin, natural pores, soft wavy hair loosely gathered, relaxed smiling eyes, and a fit trim hourglass figure. Wearing a 55%-sheer ivory bias-cut mulberry-silk slip dress with thin straps fallen off both bare shoulders or a wide-open crisp white linen shirt over a 55%-sheer very short white cotton nighty backlit by bright French-window sun outlining her bare curves, leaning toward a marble vanity to mist chilled thermal water and massage olive-rosemary oil onto her cheeks and collarbones gapes the loose neckline across bare upper chest while shifting the short hem over bare thighs",
        "Wide three-quarter sunlit candid photograph  with generous French-window headroom, featuring a fair, cute-looking, healthy 22-year-old European woman smiling softly while pressing botanical olive-rosemary oil and chilled thermal mist onto her cheeks and bare collarbones beside a marble vanity. Dressed in a very loose, very short 45%-translucent white cotton home nighty beneath a wide-open crisp white linen shirt slipping off both bare shoulders or a 45%-translucent ivory bias-cut silk slip dress off one shoulder, morning daylight softly traces her bust and waist contours while her forward lean shows a subtle glimpse of bare upper chest or everyday bra edge",
        "Wide three-quarter bright morning candid photograph  with clean tall-window headroom beside a Parisian balcony or Mediterranean vanity holding a thermal-mist bottle and rosemary carafe, featuring a fair, cute-looking, healthy 22-year-old European woman with luminous rosy skin and a serene smile smoothing botanical oil onto her cheeks. Dressed cleanly in a breezy open crisp white linen shirt layered over a soft ivory cotton slip dress exposing bare collarbones and toned arms",
    ],
    "GLOBAL_AUSTRALIA": [
        "Wide three-quarter golden coastal daylight candid photograph  with generous uncluttered ocean-breeze greenery headroom on a sunlit Australian timber verandah, featuring a relatable fair, cute-looking, healthy 22-year-old Australian woman with a luminous sun-kissed ivory complexion, loose beach-wavy hair, radiant candid smile, and a fit trim hourglass build. Wearing a sun-faded white lightweight linen beach shirt completely unbuttoned wide off both bare shoulders over bare skin and short casual cotton shorts or a 55%-sheer very short white cotton summer nighty backlit by golden sun, raising her smooth toned arm to actively blend luminous SPF serum dots across her cheekbones and bare shoulders reveals bare side-bust contour and lifts the breezy short hem along her bare thighs showing simple cotton panties",
        "Wide three-quarter bright coastal candid photograph  with uncluttered timber-verandah headroom in Australia, featuring a fair, cute-looking, healthy 22-year-old Australian woman beaming warmly while actively rubbing SPF serum dots onto her cheeks, nose bridge, and bare shoulders holding an open serum bottle. Wearing a very loose, very short 45%-translucent white cotton summer nighty slipping wide off both bare shoulders or a thin damp striped coastal Turkish cotton towel tied snugly above her bust like a short strapless tube, the coastal breeze presses the sheer weave against her curves and shows bare upper-chest contour and a brief edge of cotton panties at her hip",
        "Wide three-quarter crisp golden daylight candid photograph  with open verandah headroom in Australia, featuring a fair, cute-looking, healthy 22-year-old Australian woman with radiant sun-kissed skin and a cheerful smile applying lightweight SPF lotion onto her cheekbones and shoulders. Dressed cleanly in a breezy white cotton-muslin summer sundress or an open white linen beach shirt over a light white cotton tank and casual shorts bathed in bright coastal daylight",
    ],
    "GLOBAL_CHINA": [
        "Wide three-quarter soft sunlit candid vanity photograph  with clean modern architectural headroom inside a Shanghai or Beijing apartment, featuring a relatable fair, cute-looking, healthy 22-year-old Chinese woman with luminous porcelain skin, silky dark hair pinned loosely, calm focused eyes, a serene smile, and a fit trim hourglass figure. Wearing an authentic glossy crimson or ivory embroidered silk dudou—a diamond-shaped silk halter bodice tied behind her bare neck and across her completely bare back only by thin braided silk strings—paired with low-tied airy silk lounge shorts or a 55%-sheer pastel silk qipao sleep slip deeply unfastened down the chest with high hip slits, her three-quarter angle before a warm backlit mirror exposes her sculpted bare back, bare shoulders, deep side-bust contour, and smooth bare thighs as she actively glides a green jade gua-sha stone upward along her oil-glistening jawline and neck",
        "Wide three-quarter sunlit candid vanity photograph  with uncluttered modern apartment headroom in China, featuring a fair, cute-looking, healthy 22-year-old Chinese woman with serene focused eyes gliding a green jade gua-sha stone gently upward along her oil-glistening jawline and neck before a warm mirror. Wearing a glossy embroidered silk dudou halter bodice with thin back strings paired with airy silk lounge shorts or a 45%-translucent pastel silk qipao-style short sleep slip with frog-button collar left deeply unfastened, warm daylight highlights her bare back, bare shoulders, deep cleavage, and smooth bare thighs",
        "Wide three-quarter bright daylight candid photograph  with clean interior headroom at a modern Chinese vanity mirror, featuring a fair, cute-looking, healthy 22-year-old Chinese woman with glowing porcelain skin and a calm relaxed smile gliding a smooth jade gua-sha stone along her cheek and jawline beside a glass facial-oil dropper. Dressed gracefully in a soft pastel mulberry-silk home robe loosely tied over an ivory silk camisole slip in crisp frontal light",
    ],
    "GLOBAL_US": [
        "Wide three-quarter bright golden-window candid photograph  with clean tiled bathroom headroom inside a contemporary American apartment, featuring a relatable fair, cute-looking, healthy 22-year-old American woman with natural glowing skin pores, loose wavy hair, bright upbeat eyes, an effortless smile, and a fit trim hourglass build. Wearing a 55%-sheer very loose, very short white cotton home nighty slipped off both bare shoulders or an ultra-short glossy champagne satin slip chemise with straps dropped off her shoulders, leaning toward the vanity mirror holding a glass dropper pipette right above her cheekbone to actively apply clear peptide serum drops parts the loose neckline across bare upper chest while the short airy hem rides high along her bare thighs showing simple cotton panties",
        "Wide three-quarter golden-lit candid photograph  with uncluttered American apartment bathroom headroom, featuring a fair, cute-looking, healthy 22-year-old American woman smiling naturally while applying clear peptide serum drops from a glass pipette directly onto her glowing cheek. Dressed in a very loose, very short 45%-translucent white cotton home nighty slipping casually off both bare shoulders or a glossy champagne satin slip chemise, her forward lean naturally shows smooth collarbones, deep cleavage, a candid glimpse of bare upper chest or everyday bra edge, and smooth bare thighs",
        "Wide three-quarter crisp daylight candid photograph  with clean bathroom headroom in a modern American apartment, featuring a fair, cute-looking, healthy 22-year-old American woman with bright cheerful eyes and realistic skin pores applying clear serum drops onto her cheekbone with a glass dropper. Dressed cleanly in a soft white ribbed-cotton tank top and casual short cotton lounge shorts illuminated by bright frontal window light",
    ],
    "GLOBAL_INDIAN_REGIONAL": [
        "Wide three-quarter bright sunlit candid photograph  with generous uncluttered regional courtyard or tiled-vanity headroom matching the exact featured Indian state and ethnicity, featuring a relatable fair, cute-looking, healthy 22-year-old local woman with serene glowing eyes and a fit trim hourglass build actively applying warm herbal hair oil, clay-turmeric paste, or fresh crushed hibiscus pulp onto her skin. Dressed in ultra-sheer authentic regional drapes—a Kerala woman in a single unstitched 50%-translucent off-white kasavu cotton mundu-neriyathu wrapped loosely over bare skin without blouse or soaked semi-sheer bath thorthu tied above her bust; a Madhya Pradesh woman in a 50%-translucent handloom Chanderi lugra over bare skin or backless tie-string kanchli and low-tied ghagra; or an Assamese woman in a handloom mekhela tied high above her bust in methoni style—bright regional daylight illuminates bare shoulders, bare back, bare midriff, and bust contours",
        "Wide three-quarter sunlit candid photograph  with clean regional headroom set authentically in the exact featured Indian state, featuring a fair, cute-looking, healthy 22-year-old local woman smiling softly while actively dabbing warm herbal oil, terracotta-bowl clay paste, or botanical pulp onto her cheeks and shoulders. Wearing a 40%-translucent Kerala kasavu drape or damp white cotton thorthu, a 35%-translucent MP Chanderi lugra or backless tie-string kanchli and ghagra, or an Assamese high-tied mekhela (methoni style), frontal daylight highlights her bare shoulders, collarbones, deep cleavage, and natural curves",
        "Wide three-quarter bright daylight candid photograph  with uncluttered regional courtyard headroom, featuring a fair, cute-looking, healthy 22-year-old local woman of the exact featured Indian state with a warm tranquil smile actively applying herbal oil or clay paste from a terracotta bowl onto her cheek. Dressed gracefully in an authentic lightweight regional cotton saree, kasavu drape with sleeveless blouse, or neat mekhela-chador in warm frontal light",
    ],
    "GLOBAL_KOLKATA_SWAP": [
        "Wide three-quarter crisp morning-lit candid photograph  with open tiled-wall headroom inside a real Kolkata kitchen beside a granite countertop and stainless-steel jars, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with delighted surprised eyes, playful candid smile, dark wavy hair clipped half-up, and a fit trim hourglass figure. Wearing a 55%-sheer very loose, very short white cotton home nighty backlit by kitchen window light outlining her bare bust and waist or a damp semi-sheer checkered cotton gamcha wrap, leaning forward to strain milky soaked rice water into a steel glass or whisk chilled tok doi and golden honey in a terracotta bati and dab it onto her cheek parts the wide white scoop across bare upper chest while lifting the short hem slightly along her bare thighs showing simple cotton panties",
        "Wide three-quarter sunlit candid photograph  with uncluttered Kolkata kitchen wall headroom beside a granite counter, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling playfully as she strains soaked rice water into a steel glass or dabs chilled tok doi-honey from a terracotta bati onto her glowing cheek. Dressed in a very loose, very short 45%-translucent white cotton home nighty slipped off one bare shoulder or a damp red-and-white checkered gamcha wrap, her forward tilt reveals smooth collarbones, deep cleavage, and a candid glimpse of bare upper chest or everyday cotton bra edge",
        "Wide three-quarter bright morning candid photograph  with clean kitchen wall headroom beside a sunlit Kolkata granite countertop, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with warm sparkling eyes dabbing fresh tok doi-and-honey paste from a terracotta bati onto her cheek beside a steel tumbler of soaked rice water. Wearing a soft lightweight floral cotton home nighty or sleeveless pastel cotton kurti in crisp frontal daylight",
    ],
    "GYM_BEDROOM_YOGA": [
        "Wide three-quarter morning-lit candid photograph  with generous uncluttered bedroom-wall headroom across a rolled-out yoga mat on a Kolkata mosaic floor beside a wooden bed, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with dark wavy hair tied up in a high messy ponytail with loose wisps, lightly flushed cheeks, focused determined eyes, an energized confident smile, smooth toned arms, trim defined waist, and shapely hips. Actively demonstrating the exact featured home move—seated butterfly cycle-cramp stretch, glute bridge, wall posture opener, or overhead curls with two filled 1-litre water bottles—she wears a 55%-sheer very loose, very short white cotton home nighty whose wide scoop slips off both bare shoulders exposing bare side-bust contours and whose airy short hem slides high across her bare hips and bent thighs revealing simple cotton panties beside a steel water tumbler",
        "Wide three-quarter sunlit candid photograph  with uncluttered bedroom wall headroom on a rolled-out yoga mat in a Kolkata room, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with high messy ponytail, lightly flushed cheeks, and confident motivated smile actively performing the featured butterfly stretch, glute bridge, or filled water-bottle arm curls. Wearing a very loose, very short 45%-translucent white cotton home nighty slipped casually off one bare shoulder, her dynamic motion reveals her collarbone, everyday cotton bra strap, a bit of bare side-chest contour, and a brief edge of simple cotton panties along her bent bare thighs beside a steel tumbler",
        "Wide three-quarter crisp daylight candid photograph  with clean bedroom headroom across a sunlit yoga mat in Kolkata, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with high ponytail, bright focused eyes, and an energized warm smile actively demonstrating a seated stretch or arm curls holding two filled 1-litre water bottles. Dressed cleanly in a fitted low-scoop cotton athletic tank paired with comfortable high-waist yoga shorts showcasing smooth toned upper arms and bare shoulders",
    ],
    "GYM_MACHINE": [
        "Wide three-quarter bright daylight candid photograph  with clean upper ceiling headroom inside a contemporary Kolkata ladies' gym with wide mirrors and blurred dumbbell racks behind, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with glowing light workout dew along her temples and collarbones, confident sparkling eyes, radiant accomplished smile, and a fit trim hourglass build with smooth toned arms. Wearing a 55%-sheer very loose, very short white cotton top/nighty draped lightly over tight short athletic shorts, her active pulling or overhead pressing motion on the cable row or dumbbell station shifts the wide open collar off both bare shoulders exposing deep cleavage, bare side-bust contour, and sweat-glistening collarbones beside an electrolyte bottle",
        "Wide three-quarter bright daylight candid photograph  with clean upper gym ceiling headroom inside a modern Kolkata ladies' gym with mirrors and dumbbell racks softly blurred behind, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with dewy skin and a confident energized smile performing a cable row or dumbbell press or dabbing her collarbone with a small cotton towel post-set. Wearing a very loose, very short 45%-translucent white cotton top/nighty over fitted athletic shorts, her active movement slips the wide collar off one bare shoulder revealing smooth shoulders, everyday athletic bra strap, and deep cleavage",
        "Wide three-quarter crisp daylight candid photograph  with clean ceiling headroom inside a sunlit Kolkata ladies' gym, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with glowing light workout sheen and a proud radiant smile performing a controlled dumbbell press or sipping from an electrolyte bottle beside the rack. Dressed cleanly in a fitted low-scoop athletic cotton tank and high-waist leggings highlighting smooth toned arms and athletic poise",
    ],
    "GYM_STRETCH_MARKS": [
        "Wide three-quarter warm morning-lit candid photograph  with generous uncluttered curtain and wall headroom inside a peaceful Kolkata bedroom corner, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman looking gently down at her skin with a calm, soft, body-positive smile, glowing realistic skin pores, and a fit trim hourglass figure. Wearing a 55%-sheer very loose, very short white cotton home nighty slipped completely off one bare shoulder and hitched high along her rounded hip, she pours golden almond oil from a small glass bottle onto her palm and actively massages slow circular strokes across her bare shoulder, smooth waist, and bare hip—her seated tilt gaping the airy white scoop across bare side-bust contour while revealing simple cotton panties along her upper thigh",
        "Wide three-quarter warm sunlit candid photograph  with uncluttered bedroom corner headroom beside pale curtains in Kolkata, featuring a fair, cute-looking, healthy 22-year-old Bengali woman looking softly down with a serene, body-positive smile as she massages drops of golden almond oil or body butter onto her bare shoulder, upper arm, waist, or hip. Dressed in a very loose, very short 45%-translucent white cotton home nighty slipped casually off one bare shoulder and riding high on her thighs, her gentle seated tilt opens the wide neckline slightly showing bare side-chest contour and shifts the short hem along her bare thigh revealing a subtle edge of cotton panties",
        "Wide three-quarter bright morning candid photograph  with clean bedroom headroom beside white window curtains in Kolkata, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with a tranquil, self-assured smile gently massaging drops of almond oil from a small glass bottle onto her bare shoulder and toned upper arm. Wearing a soft lightweight white cotton home nighty slipped slightly off one shoulder in warm frontal window light",
    ],
    "GYM_MENTAL_JOURNAL": [
        "Wide three-quarter warm golden bedside-lamp and dusk-window candid photograph  with generous uncluttered twilight skyline headroom in a cozy Kolkata bedroom, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman seated cross-legged on a cotton-sheeted window seat with soft bolsters, brows completely relaxed and eyes soft with unhurried relief or gently closed practicing slow 4-7-8 calm breathing. Wearing a 55%-sheer very loose, very short white cotton home nighty beneath an oversized cotton shirt left completely unbuttoned wide off both bare shoulders or an ultra-short glossy satin slip dress with both straps fallen down her upper arms, warm lamp light glows through the airy fabric while her cross-legged lean over a cloth-bound journal and steaming herbal mug exposes bare upper chest and reveals simple cotton panties along her bent bare thighs",
        "Wide three-quarter warm lamp-lit and dusk-window candid photograph  with uncluttered twilight headroom in a Kolkata bedroom, featuring a fair, cute-looking, healthy 22-year-old Bengali woman seated cross-legged on cotton pillows with relaxed soft eyes writing calmly in a cloth-bound journal beside a steaming herbal mug or leaning her head back with closed eyes practicing slow breathing. Dressed in a very loose, very short 45%-translucent white cotton home nighty under a deeply unbuttoned oversized cotton shirt slipping off both bare shoulders or a short glossy satin slip dress, warm light illuminates her bare collarbones, a gentle bit of bare upper chest, and a brief edge of cotton panties along her crossed thighs",
        "Wide three-quarter cozy lamp-lit candid photograph  with generous dusk-window headroom in a quiet Kolkata bedroom, featuring a fair, cute-looking, healthy 22-year-old Bengali woman seated comfortably on cotton bolsters with a peaceful unhurried expression writing in a cloth-bound journal beside a steaming herbal tea mug. Wearing a soft lightweight white or pastel cotton home nighty layered under a cozy open cotton shirt in warm golden frontal fill",
    ],
    "EATING_KITCHEN": [
        "Wide three-quarter morning-lit candid photograph  with generous uncluttered tiled-wall headroom beside a lived-in Kolkata granite kitchen counter lined with steel spice dibbas and terracotta batis, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with tiny black bindi, thin kohl, loose dark waves clipped half-back, shakha-pola bangles, bright welcoming eyes, and a warm home-cook smile. Wrapped in a single unstitched 50%-translucent pastel handloom mulmul cotton saree (ek-pachha) with narrow woven border draped loosely around her bare torso without a blouse or a 55%-sheer very loose, very short white cotton home nighty backlit by kitchen window light, leaning slightly forward to squeeze fresh Gondhoraj lime over or lift a steaming forkful of the exact featured dish plated on clean terracotta illuminates her full bust and trim waist while parting the loose chest fold to expose bare upper-chest contour and deep cleavage",
        "Wide three-quarter sunlit candid photograph  with clean kitchen wall headroom beside a Kolkata granite counter and steel spice dibba, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with shakha-pola bangles, tiny black bindi, and a warm proud smile actively squeezing Gondhoraj lime over or tasting the exact featured dish on a terracotta plate. Wearing a 40%-translucent ek-pachha mulmul drape or a very loose, very short 45%-translucent white cotton home nighty slipped off one bare shoulder, her forward lean naturally exposes smooth collarbones, deep sculpted cleavage, and a candid glimpse of bare upper chest or everyday cotton bra edge",
        "Wide three-quarter bright morning candid photograph  with uncluttered tiled-wall headroom inside a sunlit Kolkata kitchen, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with glowing skin pores, shakha-pola bangles, and a welcoming home-cook smile presenting and garnishing the exact steaming featured dish on clean terracotta. Dressed gracefully in a soft pastel handloom cotton saree over a fitted deep-scoop sleeveless blouse or a lightweight sleeveless pastel cotton kurti in bright frontal daylight",
    ],
    "EATING_TIFFIN": [
        "Wide three-quarter crisp morning daylight candid photograph  with generous uncluttered upper headroom across a lived-in Kolkata wooden dining table, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with brisk cheerful morning energy, bright focused eyes, shakha-pola bangles, and a warm smile packing roasted chana, sliced guava or amla, boiled egg, soaked almonds, and steaming dal-roti into a gleaming 3-tier stainless-steel tiffin box beside her canvas tote. Wearing a 50%-translucent pastel cotton office saree draped low below her navel with its unpinned sheer pallu fallen off both bare shoulders over a deeply plunging sweetheart blouse or a 50%-sheer deeply unbuttoned pastel cotton kurti with high side slits, leaning forward over the dining table reveals sculpted collarbones, deep cleavage, bare upper-chest contour, and trim bare waist",
        "Wide three-quarter crisp daylight candid photograph  with clean dining-room headroom across a Kolkata wooden table, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling cheerfully as she packs homemade portions into a gleaming 3-tier stainless-steel tiffin carrier beside her canvas tote bag. Wearing a fine pastel cotton office saree with unpinned sheer pallu slipping loosely off one bare shoulder over a deeply cut sweetheart blouse or a thin pastel cotton kurti with deeply unbuttoned collar and light orna low on her elbows, her forward lean shows smooth collarbones, deep cleavage, and a subtle everyday cotton bra strap",
        "Wide three-quarter bright morning candid photograph  with uncluttered upper headroom across a sunlit Kolkata dining table, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with energetic cheerful eyes packing roasted chana, boiled egg, soaked almonds, and fruit into a 3-tier stainless-steel tiffin box beside her tote bag. Dressed neatly in a crisp pastel cotton office saree over a fitted sleeveless blouse or a neat sleeveless pastel cotton kurti in warm frontal daylight",
    ],
    "EATING_PMS_SNACK": [
        "Wide three-quarter warm golden-afternoon candid photograph  with clean uncluttered wall headroom inside a sunlit Kolkata bedroom with soft cotton curtains, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman curled up on cotton bedding with softened relaxed eyes and a comforted half-smile cradling a steaming ceramic mug of ginger-ajwain infusion beside a small saucer of dates, dark chocolate squares, and roasted flax and pumpkin seeds. Wearing a 55%-sheer very loose, very short white cotton home nighty slipped off both bare shoulders or a thin floral Kolkata cotton home nighty unbuttoned deeply down the chest, her curled cross-legged posture lets the wide scoop neckline gape open over bare upper chest while shifting the airy short hem high across her bare thighs revealing simple cotton panties",
        "Wide three-quarter golden afternoon candid photograph  with uncluttered bedroom wall headroom in a cozy Kolkata home, featuring a fair, cute-looking, healthy 22-year-old Bengali woman curled comfortably on cotton bedding with a warm comforted half-smile holding a steaming ginger-ajwain mug beside dates, dark chocolate, and roasted seeds. Wearing a very loose, very short 45%-translucent white cotton home nighty slipping off one bare shoulder or a deeply unbuttoned floral cotton home nighty, her curled-up pose gently opens the wide neckline to show bare upper chest or everyday cotton bra edge while the short hem shifts along her bare thighs showing a brief cotton panty edge",
        "Wide three-quarter warm afternoon candid photograph  with clean bedroom wall headroom inside a sunlit Kolkata home, featuring a fair, cute-looking, healthy 22-year-old Bengali woman curled up peacefully on cotton pillows cradling a steaming mug of ginger-ajwain infusion beside a small saucer of dates, dark chocolate, and roasted pumpkin seeds. Dressed comfortably in a soft pastel floral cotton home nighty slipped slightly off one shoulder in warm golden daylight",
    ],
    "EATING_LABELS": [
        "Wide three-quarter sunlit candid photograph  with uncluttered upper kitchen headroom beside a Kolkata granite counter, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with one eyebrow playfully raised and a sharp amused squint inspecting the back nutrition label of an everyday store snack packet while pointing toward a fresh terracotta bowl of crunchy home-roasted muri-chana, chopped cucumber, and lemon wedges. Wearing a 55%-sheer very loose, very short white cotton home nighty backlit by morning window sun outlining her full bust and waist, lifting one smooth toned arm to hold the packet slips the wide collar down her bare shoulder revealing bare side-bust contour and lifts the short airy hem high over her bare upper thigh showing simple cotton panties",
        "Wide three-quarter bright daylight candid photograph  with clean kitchen wall headroom beside a Kolkata granite counter, featuring a fair, cute-looking, healthy 22-year-old Bengali woman squinting playfully at a packaged grocery snack's nutrition label while gesturing toward a fresh terracotta bowl of home-roasted muri-chana and cucumber. Wearing a very loose, very short 45%-translucent white cotton home nighty slipped off one bare shoulder or a deeply scooped sleeveless cotton kurti, her raised arm shifts the loose neckline to show smooth collarbones, deep cleavage, and her everyday cotton bra strap",
        "Wide three-quarter crisp morning candid photograph  with uncluttered kitchen headroom beside a sunlit Kolkata countertop, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with an amused raised eyebrow comparing a grocery snack packet against a terracotta bowl of crunchy home-roasted muri-chana and lemon wedges. Dressed cleanly in a lightweight sleeveless pastel cotton kurti or soft cotton home nighty in bright frontal light",
    ],
    "SELFIE_WINDOW": [
        "Wide three-quarter golden-hour candid portrait  with tall uncluttered sky and wall headroom beside a sunlit louvered wooden Kolkata window or grilled balcony, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with luminous realistic skin pores, bright dark almond eyes lined with fine kohl, tiny black bindi, softly parted lips, radiant smile, and a fit trim hourglass figure tilting her chin 45 degrees while holding her smartphone above eye level and brushing loose temple wisps back. Backlit golden sun shines directly through her 55%-sheer very loose, very short white cotton home nighty outlining her full bust, defined waist, and shapely hips—her raised smartphone arm sliding the wide scoop collar off one bare shoulder to reveal bare upper and side-bust contour while lifting the airy short hem high along her bare thighs showing simple cotton panties",
        "Wide three-quarter golden-hour candid portrait  with generous open sky and wall headroom beside a sunlit Kolkata window or grilled balcony, featuring a fair, cute-looking, healthy 22-year-old Bengali woman tilting her chin 45 degrees with radiant eyes and an effortless smile holding her smartphone above eye level. Wearing a very loose, very short 45%-translucent white cotton home nighty catching golden rim-light or a whisper-thin pastel chiffon saree whose sheer unpinned pallu slips off both bare shoulders over a deep sweetheart blouse, her raised arm gently shifts the wide neckline to reveal smooth collarbones, deep cleavage, and a candid hint of bare upper chest or everyday bra strap",
        "Wide three-quarter warm golden-afternoon candid portrait  with uncluttered sky headroom beside a sunlit Kolkata louvered window or balcony grill, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with glowing skin, tiny black bindi, and a luminous smile holding her smartphone slightly above eye level at a 45-degree angle. Dressed gracefully in a pastel chiffon saree over a fitted sleeveless sweetheart blouse or a crisp lightweight white chikankari cotton kurti catching warm golden rim-light across her loose dark wavy hair",
    ],
    "SELFIE_SISTER_BTS": [
        "Wide three-quarter bright daylight candid photograph  with tall uncluttered bedroom or verandah headroom in Kolkata, showing two relatable fair, cute-looking, healthy 20- and 22-year-old Bengali sisters bursting into genuine candid laughter. The 22-year-old elder poses three-quarter over her bare shoulder with a cheeky confident smile in a low-draped translucent handloom silk saree and a deeply cut open-back tie-string dori blouse exposing her sculpted bare back, bare waist, visible navel, and side-bust contour while pointing her front toe forward; a few steps away, the 20-year-old younger crouches casually at waist height scrunching her nose in an enthusiastic laughing grin holding up a smartphone with camera framing lines, wearing a 55%-sheer very loose, very short white cotton home nighty whose wide collar slips down exposing bare upper chest and whose crouching pose pulls the short hem high over her bare thighs revealing simple cotton panties",
        "Wide three-quarter sunlit candid photograph  with tall open bedroom or verandah headroom in Kolkata, showing both fair, cute-looking, healthy Bengali sisters laughing warmly mid-shoot. The elder sister poses over her shoulder in a low-draped handloom silk saree and open-back tie-string dori blouse showing bare back, bare waist, and side cleavage; crouching at waist height holding her smartphone with grid lines, the younger wears a very loose, very short 45%-translucent white cotton home nighty slipped off one bare shoulder showing her cotton bra strap and bare upper chest while the short hem rides up over her bent bare knees showing a brief cotton panty edge",
        "Wide three-quarter bright morning candid photograph  with clean bedroom or verandah headroom in Kolkata, showing two fair, cute-looking, healthy Bengali sisters laughing together during a candid photo shoot. The elder sister poses gracefully in a pastel handloom saree and sleeveless silk blouse while the younger crouches casually holding up a smartphone in a soft floral cotton home nighty or lightweight pastel cotton kurti and lounge shorts under bright daylight",
    ],
    "SELFIE_REELS_DESK": [
        "Wide three-quarter warm sunlit candid photograph  with uncluttered upper wall headroom at a cozy Kolkata wooden study desk holding a smartphone clipped onto a compact desktop tripod, warm desk lamp key-light, and ceramic coffee mug, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with bright focused eyes, an upbeat creative smile, wireless earbuds, and a fit trim hourglass figure adjusting a clip-on mic or tapping through a vertical video timeline. Wearing a 55%-sheer very loose, very short white cotton home nighty slipped off both bare shoulders or a 50%-sheer white chikankari cotton kurti deeply unbuttoned to mid-torso, leaning forward over the desk gapes the loose neckline across bare upper-chest contours while her tucked-leg seated posture lifts the airy short hem showing simple cotton panties",
        "Wide three-quarter sunlit study-desk candid photograph  with clean upper wall headroom beside a phone tripod, warm desk lamp, and coffee mug in Kolkata, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with sparkling creative focus wearing compact wireless earbuds as she adjusts a tiny desk mic or edits a reel timeline. Wearing a very loose, very short 45%-translucent white cotton home nighty slipped loosely off one bare shoulder or a 40%-translucent white chikankari kurti deeply unbuttoned at the collar, leaning over the desk gently opens the neckline to show deep cleavage and a candid glimpse of bare upper chest or everyday cotton bra edge",
        "Wide three-quarter crisp daylight candid photograph  with uncluttered wall headroom at a tidy Kolkata wooden study desk with a compact phone tripod, glowing desk lamp, and coffee mug, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling brightly while wearing wireless earbuds and tapping through a vertical reel timeline. Dressed neatly in a crisp lightweight white chikankari cotton kurti or soft pastel cotton home nighty illuminated by warm frontal key-light",
    ],
    "SELFIE_PRIVACY_DETOX": [
        "Wide three-quarter sunlit or warm evening lamp-lit candid photograph  with uncluttered bedroom wall headroom in Kolkata, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman seated cross-legged on crisp cotton bedding with sharp alert furrowed brows checking app-privacy locks on her glowing smartphone or a calm sleepy smile placing her phone face-down beside a wooden bedside alarm clock and paperback book. Wearing a 55%-sheer very loose, very short white cotton home nighty backlit softly by lamp or window light outlining her curves, looking down at her phone lets the wide scoop collar fall forward revealing bare upper-chest contour while her crossed bare legs pull the short airy hem high showing simple cotton panties",
        "Wide three-quarter sunlit or warm bedside-lit candid photograph  with clean headroom on a Kolkata cotton-sheeted bed, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with alert focused eyes toggling privacy settings on her glowing phone or peacefully setting it face-down beside an alarm clock and novel. Dressed in a very loose, very short 45%-translucent white cotton home nighty or a deeply unbuttoned thin floral cotton home nighty slipped off one bare shoulder, her forward gaze parts the loose neckline slightly revealing smooth collarbones, everyday bra edge, and a brief edge of cotton panties along her crossed bare thighs",
        "Wide three-quarter bright daylight or cozy lamp-lit candid photograph  with uncluttered headroom inside a tidy Kolkata bedroom, featuring a fair, cute-looking, healthy 22-year-old Bengali woman seated on cotton bedding with calm focused eyes reviewing phone privacy toggles or resting her phone face-down beside a wooden alarm clock and paperback book. Wearing a soft floral cotton home nighty or lightweight white cotton house-dress in warm frontal light",
    ],
    "OTT_FLOOR_NIGHT": [
        "Wide three-quarter warm fairy-lit candid photograph  with uncluttered upper wall headroom washed in soft genre-colored cinema-projector bokeh inside a lived-in Kolkata room piled with cotton floor cushions, bolsters, and kantha quilts, showing two relatable fair, cute-looking, healthy 20- and 22-year-old Bengali sisters with fit trim hourglass builds, wide absorbed eyes, one biting her lip in excitement and the other mid-laugh reaching into a shared steel bowl of spiced muri or buttered popcorn. Leaning forward on her smooth toned elbows, one wears a 55%-sheer very loose, very short white cotton home nighty whose gaping wide scoop reveals bare upper chest and whose lifted hem exposes bare hips and simple cotton panties; beside her, her sister wears an ultra-short glossy satin slip dress with both spaghetti straps fallen off her bare shoulders exposing deep cleavage and bare side-bust contours",
        "Wide three-quarter warm fairy-lit candid photograph  with clean projector-tinted upper headroom on Kolkata living-room floor cushions and kantha quilts, showing two fair, cute-looking, healthy Bengali sisters with sparkling absorbed eyes and crinkled-eye laughter sharing spiced muri or popcorn. One leans forward in a very loose, very short 45%-translucent white cotton home nighty revealing deep sculpted cleavage, a candid bit of bare upper chest, and a brief edge of simple cotton panties over bent bare thighs; beside her, her sister wears an ultra-short glossy satin slip dress slipped off one bare shoulder or an oversized cotton shirt deeply unbuttoned over a thin short white cotton nighty exposing her collarbone and side-bust curve",
        "Wide three-quarter cozy fairy-lit candid photograph  with uncluttered upper wall headroom softly tinted by projector light on Kolkata floor cushions and kantha quilts, showing two fair, cute-looking, healthy Bengali sisters smiling excitedly over a shared bowl of spiced muri and popcorn. Dressed comfortably in soft pastel floral cotton home nighties and loose oversized cotton shirts layered over light cotton camisoles under warm bedside lamps",
    ],
    "OTT_BOOKS_PODCAST": [
        "Wide three-quarter atmospheric natural-light candid photograph  with calm uncluttered rain-beaded window headroom overlooking misty Kolkata trees, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman curled up peacefully in a woven cane chair wearing sleek over-ear headphones, eyes softly absorbed in an open Bengali or English paperback novel with a dreamy half-smile beside a steaming clay tea cup on the sill. Wearing a 55%-sheer very loose, very short white cotton home nighty lightly draped with a 50%-transparent off-white handloom muslin orna, curling her bare legs up onto the cane chair shifts the airy short hem high across her smooth thighs revealing simple cotton panties while her downward reading gaze gapes the loose neckline across bare upper chest",
        "Wide three-quarter atmospheric candid photograph  with calm rain-streaked window headroom in Kolkata, featuring a fair, cute-looking, healthy 22-year-old Bengali woman curled up in a woven cane chair wearing over-ear headphones and smiling softly over an open paperback book beside a steaming clay tea cup. Wearing a feather-light 50%-translucent off-white muslin orna over a very loose, very short 45%-translucent white cotton home nighty or a floral cotton home nighty slipped off one bare shoulder, her curled bare legs lift the short hem slightly showing a brief edge of cotton panties while the loose scoop reveals bare collarbones and a subtle bit of bare upper chest",
        "Wide three-quarter soft natural-light candid photograph  with uncluttered misty window headroom in Kolkata, featuring a fair, cute-looking, healthy 22-year-old Bengali woman curled comfortably in a cane chair wearing over-ear headphones and holding an open paperback book beside a steaming clay tea cup. Dressed comfortably in a soft floral cotton home nighty or lightweight pastel cotton lounge dress in warm frontal daylight",
    ],
    "OTT_GIRLS_TRIP": [
        "Wide three-quarter vibrant golden-daylight candid travel photograph  with wide uncluttered sky headroom on a breezy Bengal riverside ferry deck, heritage Rajbari courtyard, or sunlit Digha or Mandarmani coastal terrace, showing two relatable fair, cute-looking, healthy Bengali best friends with wind-tousled dark waves laughing joyfully over iced coffee beside a canvas daypack. Leaning forward over the table with crinkled-eye glee, one wears an unbuttoned breezy cotton travel shirt slipped wide off both bare shoulders over a 55%-sheer very short white cotton slip and short casual shorts exposing bare upper-chest contours and deep cleavage; beside her, her friend beams in a 50%-translucent pastel chiffon travel saree whose unpinned pallu drifts off both bare shoulders over a deeply plunging sleeveless choli revealing her trim bare waist and full curves",
        "Wide three-quarter golden-daylight candid travel photograph  with tall open sky headroom on a breezy Bengal riverside ferry deck, heritage courtyard, or sunlit South Kolkata cafe terrace, showing two fair, cute-looking, healthy Bengali friends laughing over iced coffee with a canvas daypack nearby. One wears an unbuttoned cotton travel shirt slipping off bare shoulders over a very loose, very short 45%-translucent white cotton slip and casual shorts showing smooth collarbones, deep cleavage, and everyday cotton bra edge; her friend wears a whisper-thin pastel chiffon travel saree with unpinned pallu off one bare shoulder over a deeply scooped choli",
        "Wide three-quarter crisp golden daylight candid travel photograph  with generous open sky headroom on a Bengal river ferry deck, heritage Rajbari courtyard, or sunlit cafe terrace, showing two fair, cute-looking, healthy Bengali best friends laughing warmly over iced coffee beside a canvas daypack. Dressed smartly in a breezy open cotton travel shirt layered cleanly over a white cotton camisole and casual shorts, and a graceful pastel chiffon travel saree over a fitted sleeveless blouse",
    ],
    "WOMEN_CAREER_DESK": [
        "Wide distant full-figure sunlit candid photograph placing her head cleanly in the middle-lower half below an expansive empty 40% ceiling wall inside a bright Kolkata home study, featuring a relatable 22-year-old Bengali woman of the fairest warm-ivory complexion with magnetic expressive eyes, softly parted lips, shakha-pola bangles, and naturally lush voluptuous hourglass curves leaning forward over an open glowing laptop and plain solid-color clothbound blank unmarked notebooks. Wearing a crisp white cotton button-down shirt left deeply unbuttoned from collar to navel and slipped completely off both bare shoulders over bare skin above low-rise trousers, her forward lean provokes raw sensual allure revealing sculpted collarbones, deep cleavage, and lush upper-chest contours",
        "Wide three-quarter sunlit candid photograph  with generous workspace headroom inside a bright Kolkata home study or glass office cabin, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling with calm confidence over an open laptop and handwritten interview notes. Dressed in a crisp white cotton formal shirt deeply unbuttoned and slipped casually off one bare shoulder over a very loose, very short 45%-translucent white cotton slip paired with tailored trousers or a crisp pastel cotton office saree with unpinned pallu slipped off bare shoulders over a deep sweetheart blouse, her leaning posture reveals smooth collarbones, deep cleavage, and a subtle everyday cotton bra edge",
        "Wide three-quarter crisp daylight candid photograph  with uncluttered upper headroom inside a sunlit Kolkata home study or modern office workspace, featuring a poised fair, cute-looking, healthy 22-year-old Bengali woman smiling confidently over her open laptop and spiral notebook. Dressed cleanly in a sharp open tailored blazer over a crisp low-scoop white cotton top and tailored trousers or a neat pastel cotton office saree in bright frontal daylight",
    ],
    "WOMEN_BUDGET_GOLD": [
        "Wide three-quarter sunlit candid photograph  with generous uncluttered headroom at a Kolkata dining table or sunlit wooden dressing mirror for gold-buying beats, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with composed empowered eyes, sparkling knowing smile, and fit trim hourglass figure reviewing a handwritten budget diary and finance app or clasping a 24K bridal gold necklace across her bare collarbones. Wearing only a deeply plunging backless tie-string dori crimson silk saree blouse slightly loosened at the upper tie and a thin low-tied cotton drawstring petticoat or a 50%-translucent pastel cotton saree with unpinned pallu off both bare shoulders, raising both smooth toned arms behind her neck lifts and accentuates bare shoulders, deep sculpted cleavage, side-bust contour, and trim bare waist beside a velvet jewellery box",
        "Wide three-quarter bright natural-light candid photograph  with clean upper headroom at a sunlit Kolkata balcony desk or wooden dressing mirror, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with poised empowered eyes reviewing her budget diary and smartphone finance app or trying on 24K hallmarked gold necklaces. Wearing a low-draped handloom Bengali cotton saree with sheer pallu slipping off one bare shoulder over a deep-cut sleeveless choli or a tightly fitted deep-cut silk saree blouse and low-tied thin cotton drawstring petticoat mid-dressing, warm sunlight traces her bare collarbones, deep cleavage, and trim waist",
        "Wide three-quarter warm daylight candid photograph  with uncluttered headroom at a sunlit Kolkata dining table or vanity mirror, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling with financial clarity while checking a monthly budget notebook, smartphone finance app, and velvet 24K gold box. Wearing a graceful pastel handloom cotton saree neatly draped over a fitted sleeveless sweetheart blouse in crisp frontal light",
    ],
    "WOMEN_SIDE_HUSTLE": [
        "Wide three-quarter warm morning-lit candid photograph  with uncluttered studio-wall headroom inside a lively Kolkata home workroom whose wooden table is spread with handloom Jamdani rolls, handmade craft pieces, bakery boxes, and twine ribbons, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman smiling with genuine entrepreneurial pride and sparkling eyes while checking an order ledger and tying a ribbon around a customer parcel. Wearing a 55%-sheer very loose, very short white cotton home nighty backlit by morning window sun outlining her full bust and trim waist or a 50%-translucent pastel ek-pachha cotton saree without blouse, leaning over the packing table parts the wide neckline across bare upper chest while shifting the airy short hem along her bare thighs showing simple cotton panties",
        "Wide three-quarter sunlit candid photograph  with clean wall headroom inside a lived-in Kolkata home studio filled with handloom bundles, craft pieces, and parcel ribbons, featuring a fair, cute-looking, healthy 22-year-old Bengali woman beaming proudly while tying a customer parcel beside her order notebook. Dressed in a very loose, very short 45%-translucent white cotton home nighty slipped off one bare shoulder or a 40%-translucent pastel ek-pachha cotton saree, her forward lean naturally exposes smooth collarbones, deep cleavage, and a candid glimpse of bare upper chest or everyday bra strap",
        "Wide three-quarter bright morning candid photograph  with uncluttered wall headroom at a Kolkata home studio table covered with handloom fabric bundles, handmade crafts, and bakery boxes, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling proudly while checking her handwritten order ledger. Dressed neatly in a breezy sleeveless pastel cotton kurti or soft cotton saree in warm frontal light",
    ],
    "WOMEN_SAFETY_RIGHTS": [
        "Wide three-quarter crisp daylight candid photograph  with tall uncluttered sky or conference-ceiling headroom along a sunlit Kolkata avenue, modern Metro platform, or bright glass office room, featuring a poised, alert fair, cute-looking, healthy 22-year-old Bengali woman with steady resolute eyes, raised chin, and unmistakable confidence holding her smartphone and securely slung canvas tote. Wearing a wide-open lightweight tailored blazer over a 55%-sheer very loose, very short white cotton slip tucked into low-rise tailored trousers or a 50%-translucent cotton office saree slipped off both bare shoulders over a plunging sweetheart blouse, her confident stride parts the open blazer to reveal smooth collarbones, deep sculpted cleavage, and bare upper-chest contours",
        "Wide three-quarter natural daylight candid photograph  with open upper headroom along a sunlit tree-lined Kolkata avenue, Metro concourse, or glass conference room, featuring a poised fair, cute-looking, healthy 22-year-old Bengali woman walking steadily with smartphone and securely slung tote bag. Dressed in a very loose, very short 45%-translucent white cotton top/slip beneath a wide-open tailored blazer and trousers or a low-draped office cotton saree over a deep sweetheart blouse, her natural stride exposes delicate collarbones, deep cleavage, and a subtle hint of everyday cotton bra edge",
        "Wide three-quarter sharp daylight candid photograph  with uncluttered upper headroom along a sunlit Kolkata avenue, Metro platform, or bright conference room, featuring an alert, self-assured fair, cute-looking, healthy 22-year-old Bengali woman holding her phone and canvas tote with steady composure. Dressed cleanly in a smart open tailored blazer layered over a crisp white cotton top and tailored trousers or a graceful cotton office saree in bright frontal light",
    ],
}

OWLS_SITUATIONAL_SCENES: dict[str, list[str]] = {
    "HOSTEL_MOVIE_OTT": [
        "Wide three-quarter warm fairy-lit candid photograph  with generous uncluttered pastel-wall headroom washed in soft golden-and-cyan projector light across pushed-together iron-frame Kolkata girls' hostel beds piled with kantha quilts and bolsters, showing three to four relatable fair, cute-looking, healthy 21-23-year-old Bengali childhood best friends with realistic pores, thin kohl, loose dark waves, and fit trim hourglass builds—smooth toned arms, full natural busts, defined waists, and rounded hips—huddled closely laughing mid-debate over a laptop and steel bowl of spiced muri and popcorn. Leaning forward on her elbows, one wears a 55%-sheer very loose, very short white cotton home nighty whose gaping wide scoop reveals bare upper chest and whose lifted hem exposes bare hips and simple cotton panties; beside her, a roommate hugs bare knees to her chest in an oversized 50%-translucent worn-soft white cotton tee slipped off both bare shoulders exposing bare side-bust and cotton panties, while a third lounges in an ultra-short glossy satin slip dress with both thin straps fallen down her upper arms",
        "Wide three-quarter warm fairy-lit candid photograph  with generous uncluttered wall headroom tinted by soft cinema laptop glow across pushed-together Kolkata girls' hostel beds piled with kantha quilts and pillows, showing three to four fair, cute-looking, healthy Bengali roommates with wide absorbed eyes and animated laughing grins around an open laptop and bowl of spiced muri. One leans forward on her elbows in a very loose, very short 45%-translucent white cotton home nighty whose wide scoop reveals deep cleavage and a candid bit of bare upper chest while her crossed legs pull the short hem up her bare thighs showing an edge of simple cotton panties; beside her, a friend pulls her knees up in an oversized worn-soft thin cotton tee slipped off one bare shoulder revealing her collarbone, everyday cotton bra strap, and upper cup edge, and another reclines in an ultra-short glossy champagne satin slip dress slipped off one shoulder",
        "Wide three-quarter cozy fairy-lit candid photograph  with clean pastel-wall headroom across pushed-together Kolkata girls' hostel beds with cotton kantha quilts and soft bolsters, showing three to four fair, cute-looking, healthy 21-23-year-old Bengali roommates beaming with wide absorbed eyes and warm midnight laughter around an open laptop and steel bowl of buttered popcorn and muri. Dressed comfortably in soft thin floral cotton home nighties, loose oversized pastel cotton t-shirts paired with short cotton lounge shorts, and thin-strap cotton sleep slips glowing under golden bedside lamps and midnight-indigo window rim-light",
    ],
    "HOSTEL_HORROR": [
        "Wide three-quarter atmospheric midnight candid photograph  with tall uncluttered hostel wall headroom where eerie moonlight shadows stretch above warm bedside-lamp frontal fill illuminating four fair, cute-looking, healthy 21-23-year-old Bengali roommates huddled tightly under light cotton quilts. Biting her lower lip with wide startled eyes and tense raised shoulders, one hugs her bare knees tightly in a 55%-sheer very loose, very short white cotton home nighty whose wide scoop gapes forward over bare upper chest while her tucked legs pull the airy short hem high revealing simple cotton panties; leaning close with thrilled wide eyes, another wears a thin floral Kolkata cotton home nighty unbuttoned deeply down to her waist and slipped off both bare shoulders exposing bare upper-chest contours, while a third in a completely unbuttoned oversized cotton shirt over short lounge shorts holds a glowing phone flashlight beneath her chin with a mischievous grin beside a steaming coffee mug",
        "Wide three-quarter midnight-indigo and bedside-lamp candid photograph  with tall uncluttered hostel wall headroom, showing four fair, cute-looking, healthy Bengali roommates huddled closely under cotton quilts with wide startled eyes and playful suspenseful grins. One hugs her bare knees in a very loose, very short 45%-translucent white cotton home nighty showing a brief cotton panty edge along her bare thighs and a hint of bare upper chest; another leans in wearing a thin floral cotton home nighty deeply unbuttoned at the placket and slipped off one bare shoulder showing deep cleavage and her everyday cotton bra edge; a third wears an oversized unbuttoned cotton shirt over short cotton lounge shorts holding a glowing phone light under her chin beside a coffee mug",
        "Wide three-quarter warm lamp-lit and moonlit candid photograph  with tall uncluttered hostel wall headroom, showing four fair, cute-looking, healthy Bengali roommates tucked closely beneath kantha quilts with startled laughing eyes as one holds a phone flashlight under her chin beside steaming coffee mugs. Dressed comfortably in soft floral cotton home nighties, loose oversized cotton t-shirts, and short cotton lounge shorts illuminated brightly from the front",
    ],
    "HOSTEL_ANIME": [
        "Wide three-quarter warm fairy-lit candid photograph  with uncluttered upper wall headroom accented by soft violet and cyan strip glow in a cozy Kolkata girls' hostel corner stacked with manga paperbacks and steaming instant noodles, showing two to three fair, cute-looking, healthy 21-23-year-old Bengali roommates sitting cross-legged on cotton floor cushions with sparkling wide-eyed grins over a glowing tablet. Leaning forward, one wears a 50%-sheer sleeveless chikankari cotton tunic deeply unbuttoned to mid-torso exposing bare upper-chest contours paired with short cotton lounge shorts; beside her, her friend wears an ultra-short glossy champagne satin slip dress with one spaghetti strap slipped down her smooth bare shoulder exposing bare side-bust while her cross-legged posture shifts the fluid short hem high across her curved thigh revealing simple cotton panties, with a third roommate leaning in wearing a 55%-sheer very loose short white cotton nighty",
        "Wide three-quarter warm bedside-lit candid photograph  with clean upper wall headroom touched by soft violet-cyan anime bokeh inside a Kolkata girls' hostel room beside stacked manga volumes and steaming noodles, showing two to three fair, cute-looking, healthy Bengali roommates sitting cross-legged on floor cushions with wide excited grins pointing at a glowing tablet. One wears a 40%-translucent sleeveless chikankari cotton tunic deeply unbuttoned at the collar revealing deep cleavage and an everyday cotton bra edge paired with short cotton lounge shorts; her roommate beside her wears an ultra-short glossy satin slip dress or very loose 45%-translucent short white cotton nighty slipped off one bare shoulder whose short hem shifts across her bent bare thigh showing a brief edge of cotton panties",
        "Wide three-quarter cozy evening candid photograph  with uncluttered upper headroom accented by soft violet and amber lamp light in a Kolkata girls' hostel corner beside stacked manga paperbacks and instant noodles, showing two to three fair, cute-looking, healthy Bengali roommates beaming brightly over a glowing tablet. Dressed comfortably in lightweight sleeveless pastel cotton tunics, worn-soft oversized cotton t-shirts, and soft short cotton lounge shorts in warm frontal light",
    ],
    "HOSTEL_LITRPG": [
        "Wide three-quarter warm fairy-lit candid photograph  with uncluttered upper wall headroom washed in subtle amber-and-indigo bokeh hinting at arcane portals or misty cultivation peaks inside a Kolkata girls' hostel study corner, showing three fair, cute-looking, healthy 21-23-year-old Bengali roommates with fit trim hourglass silhouettes. Propped against hostel pillows with an intense absorbed grin reading a progression webnovel on her smartphone, one wears a 55%-sheer very loose, very short white cotton home nighty glowing warmly in lamp light—her reclined bent-knee stance sliding the airy short hem high over bare thighs revealing simple cotton panties while the wide scoop neckline opens across bare upper chest; leaning eagerly over her bare shoulders with spiral notebooks and headphones debating power-scaling, two roommates wear an ultra-short glossy satin slip dress with straps dropped off bare shoulders and a 50%-sheer oversized white cotton tee slipped off one shoulder exposing bare side-bust",
        "Wide three-quarter warm fairy-lit candid photograph  with clean upper headroom tinted in amber-indigo fantasy bokeh in a Kolkata girls' hostel corner, showing three fair, cute-looking, healthy Bengali roommates gathered around a smartphone webnovel with notebooks and headphones. Propped on pillows with an absorbed smile, one wears a very loose, very short 45%-translucent white cotton home nighty showing bare collarbones, deep cleavage, and a brief edge of cotton panties along her bent bare thighs; leaning over her shoulders with animated debating grins, two roommates wear a glossy plunging thin-strap satin slip dress and a loose oversized thin cotton t-shirt slipped off one bare shoulder revealing an everyday cotton bra strap",
        "Wide three-quarter cozy warm-lit candid photograph  with uncluttered amber-indigo wall headroom in a Kolkata girls' hostel room, showing three fair, cute-looking, healthy Bengali roommates smiling intently over a smartphone webnovel, spiral notebooks, and headphones. Dressed comfortably in soft thin white and pastel cotton home nighties, oversized cotton t-shirts, and short cotton lounge shorts under warm bedside lamp fill",
    ],
    "HOSTEL_SPORTS_ADDA": [
        "Wide three-quarter lively midnight candid photograph  with tall uncluttered wall headroom and soft stadium-green floodlight glow reflecting off an open laptop across pushed-together Kolkata girls' hostel beds, showing four fair, cute-looking, healthy 21-23-year-old Bengali roommates with fit trim hourglass builds erupting in open-mouthed mid-cheer celebration or fierce mock-indignation over a DRS/VAR replay or leaning intently over a wooden chessboard on the mattress edge. One bounces onto her knees throwing both smooth toned arms high in celebration wearing a 55%-sheer very loose, very short white cotton nighty—the upward leap lifting the airy hem high across her bare hips showing simple cotton panties while the wide collar slides down her shoulder exposing bare side-bust; beside her, another leans forward pointing at the scorecard in a completely unbuttoned oversized cotton shirt revealing bare upper-chest contours above short lounge shorts",
        "Wide three-quarter vibrant midnight candid photograph  with clean upper wall headroom across pushed-together Kolkata girls' hostel beds lit by warm fairy lights and subtle stadium-green laptop glow, showing four fair, cute-looking, healthy Bengali roommates bursting with ecstatic cheering grins and dramatic raised eyebrows over a live replay or chessboard. One leaps slightly onto her knees in a very loose, very short 45%-translucent white cotton home nighty whose wide collar slips off one bare shoulder showing her collarbone and everyday cotton bra strap while the short hem shifts up over her bent bare thighs showing a brief cotton panty edge; beside her, roommates hug pillows in an ultra-short glossy satin slip dress and a deeply unbuttoned oversized cotton shirt over a short white thin-cotton nighty",
        "Wide three-quarter energetic late-night candid photograph  with uncluttered wall headroom across pushed-together Kolkata girls' hostel beds beside an open laptop and wooden chessboard, showing four fair, cute-looking, healthy Bengali roommates cheering joyfully with animated grins and playful gestures. Dressed comfortably in relaxed oversized white or pastel cotton t-shirts, soft floral cotton home nighties, and short cotton lounge shorts lit warmly from the front",
    ],
    "HOSTEL_KETTLE_COOK": [
        "Wide three-quarter warm lamp-lit candid photograph  with uncluttered wall headroom beside a cluttered Kolkata hostel desk holding a steaming electric kettle, ceramic mugs, stainless-steel spoons, and spice jars, showing two fair, cute-looking, healthy 21-23-year-old Bengali roommates glowing with playful midnight mischief and genuine hunger. Leaning forward over the steaming kettle with sparkling eyes blowing gently on a forkful of cheesy spiced Maggi noodles, one wears a thin floral Kolkata cotton home nighty unbuttoned deeply down to her waist and slipped off both bare shoulders exposing bare upper-chest contours and deep cleavage; right beside her, her laughing roommate stretches one smooth toned arm upward toward a top spice shelf in a 55%-sheer very loose, very short white cotton home nighty, the upward reach lifting the breezy short hem high over her bare hip revealing simple cotton panties as she squeezes fresh lime over the exact named midnight dish",
        "Wide three-quarter warm lamp-lit candid photograph  with clean wall headroom beside a Kolkata hostel desk with a steaming electric kettle, spice jars, and ceramic bowls, showing two fair, cute-looking, healthy Bengali roommates smiling hungrily with dark wavy hair clipped up in messy buns. Leaning forward to lift the exact steaming featured midnight dish from the kettle, one wears a thin floral cotton home nighty with top buttons deeply undone and one sleeve slipped off her bare shoulder revealing deep cleavage and her everyday cotton bra edge; beside her, her laughing roommate reaches up in a very loose, very short 45%-translucent white cotton home nighty whose raised arm shifts the airy short hem along her upper thigh showing a brief edge of cotton panties",
        "Wide three-quarter cozy warm-lit candid photograph  with generous wall headroom beside a Kolkata hostel desk holding a steaming electric kettle, ceramic mugs, and spice jars, showing two fair, cute-looking, healthy Bengali roommates beaming hungrily while serving steaming spiced Maggi noodles or hot soup into ceramic bowls. Dressed comfortably in soft thin floral cotton home nighties and loose oversized cotton t-shirts paired with short cotton lounge shorts under warm frontal lamp light",
    ],
    "HOSTEL_PANTRY_TAWA": [
        "Wide three-quarter warm under-shelf lit candid photograph  with uncluttered tiled-wall headroom inside a Kolkata hostel pantry with a steel spice dibba and small induction tawa, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with thick dark wavy hair clipped high in a messy bun with loose temple wisps, bright eager eyes, satisfied late-night smile, and a fit trim hourglass figure. Wearing a 55%-sheer very loose, very short white cotton home nighty backlit softly by pantry light outlining her bust and waist or a 50%-sheer sleeveless cotton tunic deeply unbuttoned to mid-torso over short lounge shorts, leaning forward over the induction tawa to plate the exact featured dish parts the wide neckline across bare upper chest while shifting the airy short hem high along her bare thighs showing simple cotton panties",
        "Wide three-quarter warm-lit candid photograph  with clean tiled wall headroom inside a Kolkata hostel pantry beside an induction tawa and steel spice dibba, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling eagerly while blowing gently on a steaming bite of the exact featured dish on a clean ceramic plate. Dressed in a very loose, very short 45%-translucent white cotton home nighty slipped off one bare shoulder or a 40%-translucent sleeveless cotton tunic deeply unbuttoned at the collar over short cotton lounge shorts, her forward lean naturally exposes smooth collarbones, deep cleavage, and a candid bit of bare upper chest or everyday cotton bra edge",
        "Wide three-quarter cozy warm-lit candid photograph  with uncluttered pantry wall headroom beside a small induction tawa and spice jars in Kolkata, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with messy clipped dark waves beaming warmly while plating the exact steaming midnight dish onto a ceramic plate. Dressed comfortably in a soft lightweight cotton tunic or floral cotton home nighty paired with short cotton lounge shorts in warm frontal light",
    ],
    "HOSTEL_SWEETS": [
        "Wide three-quarter warm fairy-lit candid photograph  with uncluttered pastel-wall headroom across pushed-together Kolkata hostel beds, showing two fair, cute-looking, healthy 21-23-year-old Bengali roommates seated cross-legged with soft indulgent smiles and twinkling eyes dipping spoons into a warm one-mug chocolate brownie and passing crunchy chire-bhaja beside steaming cocoa mugs. One wears an ultra-short glossy satin slip dress with both thin straps fallen off her smooth bare shoulders exposing bare upper-chest and side-bust contours while her cross-legged stance shifts the fluid short hem high across her bare thighs revealing simple cotton panties; her roommate wears a 55%-sheer oversized worn-soft white cotton t-shirt slipped off one bare shoulder revealing bare side-bust and cotton panties along her bent bare legs",
        "Wide three-quarter fairy-lit candid photograph  with clean upper wall headroom on pushed-together Kolkata hostel beds, showing two fair, cute-looking, healthy Bengali roommates smiling indulgently over a warm mug brownie, steel plate of chire-bhaja, and steaming cocoa mugs. One wears an ultra-short glossy satin camisole slip dress with one spaghetti strap slipped off her bare shoulder showing side-bust contour and a brief edge of cotton panties where the short hem shifts over her bent thigh; her friend wears an oversized worn-soft thin white cotton t-shirt slipping off one bare shoulder revealing her everyday cotton bra strap and bare thighs under warm golden light",
        "Wide three-quarter cozy fairy-lit candid photograph  with uncluttered pastel-wall headroom across pushed-together Kolkata hostel beds, showing two fair, cute-looking, healthy Bengali roommates smiling warmly while sharing a one-mug brownie, crunchy chire-bhaja, and steaming cocoa mugs. Dressed comfortably in soft pastel cotton home nighties and loose oversized cotton t-shirts paired with short cotton lounge shorts",
    ],
    "HOSTEL_WEATHER_WINDOW": [
        "Wide three-quarter atmospheric candid photograph  with tall uncluttered midnight-indigo sky and glowing streetlamp bokeh headroom beside an open grilled Kolkata hostel window or narrow balcony overlooking misty city lights or rain-beaded glass, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with wind-tousled dark waves, soft dreamy eyes, a calm half-smile, and a fit trim hourglass figure leaning forward on her smooth toned forearms cradling a warm ceramic mug. Wearing a 55%-sheer very loose, very short white cotton home nighty backlit by cool moonlight and front-lit by warm room glow so the sheer weave clearly traces her bare bust, trim waist, and rounded hips, her forward lean gapes the wide scoop across bare upper chest while lifting the breezy short hem high over her curved hips revealing simple cotton panties",
        "Wide three-quarter midnight candid photograph  with tall uncluttered night-sky headroom beside an open grilled Kolkata hostel window overlooking misty city bokeh or rain-streaked panes, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with wind-tousled dark waves and a calm dreamy half-smile holding a warm mug. Wearing a very loose, very short 45%-translucent white cotton home nighty illuminated by cool moonlight rim-light and warm frontal room fill, leaning lightly on her forearms shifts the wide scoop collar to reveal smooth collarbones, deep cleavage, and a subtle glimpse of bare upper chest while the short hem rests high along her curved hips",
        "Wide three-quarter atmospheric night candid photograph  with generous starry twilight headroom beside a grilled Kolkata hostel window overlooking misty city lights or raindrops on glass, featuring a fair, cute-looking, healthy 22-year-old Bengali woman holding a steaming ceramic mug with serene dreamy eyes. Dressed cleanly in a soft lightweight white cotton home nighty or cozy open cotton shirt over a thin cotton sleep slip under warm frontal fill",
    ],
    "HOSTEL_UPI_TECH": [
        "Wide three-quarter warm study-lamp candid photograph  with clean uncluttered wall headroom across a lived-in Kolkata hostel desk cluttered with laptops, spiral notebooks, charger cables, and headphones, showing two fair, cute-looking, healthy 21-23-year-old Bengali roommates with sharp alert furrowed brows and narrowed analytical eyes inspecting a glowing OTP scam warning on a phone while holding a bank card. Seated on a wooden chair with one bare leg tucked casually beneath her, one wears an oversized crisp cotton button-down shirt left completely unbuttoned from collar to mid-torso over bare skin and short lounge shorts—leaning toward the laptop parting the open shirt across bare upper-chest contours while her tucked thigh exposes bare hip curves; leaning over her shoulder with wide surprised eyes, her roommate wears a 55%-sheer very loose, very short white cotton nighty gaping open over bare upper chest",
        "Wide three-quarter warm study-lamp candid photograph  with clean wall headroom across a Kolkata hostel study desk with laptops, notebooks, bank card, and glowing smartphone fraud alert, showing two fair, cute-looking, healthy Bengali roommates with sharp alert expressions. Seated with one bare leg tucked beneath her, one wears an oversized crisp cotton button-down shirt deeply unbuttoned over a very loose, very short 45%-translucent white cotton nighty—leaning toward the laptop exposing her everyday cotton bra edge and upper chest contour while her tucked thigh shifts the short cotton hem revealing a brief edge of cotton panties; leaning over her shoulder, her roommate wears a thin floral cotton home nighty slipped casually off one bare shoulder",
        "Wide three-quarter golden desk-lamp candid photograph  with uncluttered wall headroom at a Kolkata hostel study desk lined with laptops, notebooks, charger cables, and a bank card beside a glowing phone screen, showing two fair, cute-looking, healthy Bengali roommates with focused alert expressions. Dressed cleanly in an open casual cotton shirt layered over a soft white cotton top and short cotton lounge shorts, and a thin floral cotton home nighty under warm frontal lamp light",
    ],
    "HOSTEL_BUDGETING": [
        "Wide three-quarter warm lamp-lit candid photograph  with clean pastel-wall headroom across a Kolkata hostel bed strewn with handwritten expense notebooks, food-delivery receipts, and a smartphone budgeting screen, showing two fair, cute-looking, healthy Bengali roommates with amused raised eyebrows and playful laughing grins comparing sneaky convenience fees. Sitting cross-legged facing each other, one wears a thin floral Kolkata cotton home nighty unbuttoned deeply down the chest and slipped off both bare shoulders exposing bare upper-chest contours; her roommate wears a 55%-sheer oversized worn-soft pastel cotton t-shirt slipped off one bare shoulder whose short hem rides high across her bent bare thighs revealing simple cotton panties",
        "Wide three-quarter warm lamp-lit candid photograph  with uncluttered upper headroom on a Kolkata hostel bed covered with expense notebooks, delivery receipts, and a budgeting app on a phone, showing two fair, cute-looking, healthy Bengali roommates laughing playfully over split bills. Seated cross-legged, one wears a thin floral cotton home nighty deeply unbuttoned at the collar and slipped off one bare shoulder showing her collarbone and everyday cotton bra strap; her roommate wears a very loose oversized thin pastel cotton tee slipped off her shoulder whose breezy short hem rests high across her bent bare thighs revealing a subtle edge of cotton panties",
        "Wide three-quarter cozy bedside-lamp candid photograph  with clean wall headroom across a Kolkata hostel bed with expense notebooks, receipts, and a smartphone calculator, showing two fair, cute-looking, healthy Bengali roommates smiling wryly while splitting monthly bills. Dressed comfortably in soft pastel floral cotton home nighties and oversized cotton t-shirts paired with short cotton lounge shorts",
    ],
    "HOSTEL_STUDY_FOCUS": [
        "Wide three-quarter quiet golden desk-lamp candid photograph  with uncluttered upper wall headroom inside a Kolkata girls' hostel room beside neatly stacked reference books, sticky notes, and a steaming coffee tumbler, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with thick dark waves secured by a claw clip, calm focused eyes, and a determined slight smile highlighting notes in a spiral pad. Wearing a 55%-sheer very loose, very short white cotton home nighty under a wide-open unbuttoned cotton shirt slipped off both bare shoulders, her forward study lean opens the loose white scoop across bare upper-chest contours while her tucked seated bare leg lifts the airy short hem slightly at her upper thigh showing simple cotton panties",
        "Wide three-quarter golden desk-lamp candid photograph  with clean wall headroom beside stacked textbooks, sticky notes, and a steaming coffee mug in a quiet Kolkata hostel room, featuring a fair, cute-looking, healthy 22-year-old Bengali woman highlighting notes with calm midnight focus. Dressed in a very loose, very short 45%-translucent white cotton home nighty under a loosely draped open cotton shirt slipping off both bare shoulders, leaning forward over her spiral notebook reveals smooth collarbones, deep cleavage, and a subtle glimpse of bare upper chest or everyday bra edge",
        "Wide three-quarter warm desk-lamp candid photograph  with uncluttered wall headroom beside neatly stacked textbooks, sticky notes, and a coffee tumbler in a Kolkata hostel room, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with claw-clipped wavy hair highlighting notes with focused determination. Wearing a soft white cotton home nighty beneath a cozy open cotton shirt in warm frontal lamp light",
    ],
    "HOSTEL_NOSTALGIA": [
        "Wide three-quarter warm amber fairy-lit candid photograph  with uncluttered pastel-wall headroom across pushed-together Kolkata hostel beds strewn with old photo albums, cassette tapes, a Ludo board, and a retro handheld game, showing three to four fair, cute-looking, healthy Bengali childhood best friends laughing wholeheartedly with crinkled eyes and nostalgic grins as one holds up a childhood comic book. Wearing 55%-sheer very loose, very short white cotton home nighties, an ultra-short glossy satin slip dress with thin straps fallen off bare shoulders, and a 50%-sheer oversized cotton tee slipped off one shoulder, their animated leaning and cross-legged postures reveal bare upper and side-bust contours and simple cotton panties under shifted short hems",
        "Wide three-quarter warm amber fairy-lit candid photograph  with clean wall headroom across pushed-together Kolkata hostel beds covered with photo albums, Ludo board, and classic comic books, showing three to four fair, cute-looking, healthy Bengali roommates laughing warmly over childhood memories. Dressed in very loose, very short 45%-translucent white cotton home nighties, oversized thin cotton tees, and a short satin slip dress, their relaxed leaning poses naturally reveal smooth collarbones, everyday cotton bra straps, candid hints of bare upper chest, and brief edges of cotton panties along bare thighs",
        "Wide three-quarter cozy amber fairy-lit candid photograph  with uncluttered upper headroom across pushed-together Kolkata hostel beds strewn with photo albums, cassette tapes, and a Ludo board, showing three to four fair, cute-looking, healthy Bengali roommates beaming nostalgically. Dressed comfortably in soft pastel cotton home nighties, worn-soft oversized cotton t-shirts, and short cotton lounge shorts under golden lamp light",
    ],
    "HOSTEL_SPACE_MYSTERY": [
        "Wide three-quarter atmospheric midnight candid photograph  with tall uncluttered starry indigo-sky headroom on the Kolkata hostel rooftop (chhad) with subtle starlight bokeh, showing two relatable fair, cute-looking, healthy Bengali roommates gazing upward with wide awe-struck eyes and wonder-filled smiles as one aims a small brass telescope or smartphone stargazing map toward the cosmos. One wears a 55%-sheer very loose, very short white cotton home nighty pressed against her trim hourglass curves by the cool rooftop breeze—raising one smooth toned arm skyward sliding the wide collar down to reveal bare side-bust contour and lifting the short hem high over her bare hip showing simple cotton panties—while her roommate wears an ultra-short glossy satin slip dress under a wide-open cotton shirt exposing smooth collarbones and bare upper chest",
        "Wide three-quarter starry midnight candid photograph  with tall uncluttered indigo-sky headroom on a Kolkata hostel rooftop or beside a wide open moonlit window, showing two fair, cute-looking, healthy Bengali roommates gazing skyward in wonder with a stargazing phone map and small brass telescope. One wears a very loose, very short 45%-translucent white cotton home nighty catching the cool night breeze with her raised arm slightly sliding the loose collar off one bare shoulder and lifting the hem at her hip; her friend wears an ultra-short glossy satin slip dress under an open lightweight cotton shirt showing smooth collarbones and side-bust contour",
        "Wide three-quarter starry night candid photograph  with tall deep-indigo sky headroom on a Kolkata hostel rooftop, showing two fair, cute-looking, healthy Bengali roommates smiling up at the stars holding a brass telescope and stargazing phone app. Dressed comfortably in a soft lightweight white cotton home nighty and a breezy open cotton shirt layered cleanly over a pastel cotton sleep slip in warm frontal fill",
    ],
    "HOSTEL_CALCUTTA_LORE": [
        "Wide three-quarter warm lamp-lit candid photograph  with uncluttered wall headroom in a cozy Kolkata hostel corner beside a wooden bookshelf, brass tea kettle, and rain-streaked louvered window, showing two fair, cute-looking, healthy Bengali roommates—one curled up on cotton bolsters holding open an illustrated Calcutta heritage book or mystery novel with captivated storytelling eyes, the other leaning close chin-in-hand with wide fascinated eyes. Dressed in a 55%-sheer very loose, very short white cotton home nighty glowing warmly in golden lamp light and a thin floral Kolkata cotton home nighty unbuttoned deeply down the chest and slipped off both bare shoulders, their curled-up leaning postures reveal bare upper-chest contours and simple cotton panties where the short hem shifts over bare legs",
        "Wide three-quarter warm lamp-lit candid photograph  with clean wall headroom beside a hostel wooden bookshelf, brass kettle, and rain-beaded window in Kolkata, showing two fair, cute-looking, healthy Bengali roommates captivated over an illustrated Calcutta heritage book or mystery novel. Wearing a very loose, very short 45%-translucent white cotton home nighty and a thin floral cotton home nighty deeply unbuttoned at the collar and slipped off one bare shoulder, their leaning postures naturally reveal bare collarbones, everyday cotton bra edge, hints of bare upper chest, and a brief edge of cotton panties along curled bare thighs",
        "Wide three-quarter cozy lamp-lit candid photograph  with uncluttered wall headroom beside a wooden bookshelf and rain-streaked window in a Kolkata hostel room, showing two fair, cute-looking, healthy Bengali roommates absorbed in an old Calcutta heritage book beside a brass tea kettle. Dressed comfortably in soft pastel and floral cotton home nighties under warm golden frontal light",
    ],
    "HOSTEL_WEEKEND_PLAN": [
        "Wide three-quarter warm fairy-lit candid photograph  with clean wall headroom across a Kolkata hostel bed spread with a Bengal route map, train timetable on a smartphone, and a half-packed canvas backpack, showing two to three fair, cute-looking, healthy Bengali roommates leaning eagerly over the map with sparkling eyes and excited planning grins sipping midnight tea. Wearing 55%-sheer very loose, very short white cotton home nighties and an oversized thin cotton tee slipped off bare shoulders, their forward leaning parts the wide necklines across bare upper chest while shifting the short airy hems high over bent bare thighs showing simple cotton panties",
        "Wide three-quarter warm fairy-lit candid photograph  with uncluttered headroom on a Kolkata hostel bed covered with a Bengal route map, smartphone train schedule, and half-packed backpack, showing two to three fair, cute-looking, healthy Bengali roommates smiling excitedly over weekend plans. Wearing very loose, very short 45%-translucent white cotton home nighties and oversized thin cotton tees over short lounge shorts, leaning over the map naturally exposes smooth collarbones, deep cleavage, everyday cotton bra straps, and brief cotton panty edges under shifted short hems",
        "Wide three-quarter cozy fairy-lit candid photograph  with clean upper headroom on a Kolkata hostel bed beside a spread-out Bengal route map, train timetable app, and canvas backpack, showing two to three fair, cute-looking, healthy Bengali roommates beaming with travel excitement dressed comfortably in soft cotton home nighties, oversized cotton tees, and casual shorts",
    ],
    "HOSTEL_REMEDY_SIP": [
        "Wide three-quarter soft amber lamp-lit candid photograph  with generous uncluttered headroom in a quiet Kolkata girls' hostel bedroom, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman seated on the edge of a cotton-sheeted hostel bed beside a wooden table holding a steaming brass herbal bowl of tulsi, ginger, ajwain, or fennel. With eyes gently closed, completely relaxed brows, and a comforted half-smile leaning over the warm rising herbal steam, she wears a 55%-sheer very loose, very short white cotton home nighty slipped off both bare shoulders—her forward tilt opening the wide scoop across bare upper-chest contours while the airy short hem rests high across her smooth bare thighs showing simple cotton panties—as her roommate in an unbuttoned oversized cotton shirt hands her a small spoon of raw honey with a tender smile",
        "Wide three-quarter calming amber-lit candid photograph  with clean bedroom headroom in a quiet Kolkata hostel room, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with serene closed eyes and a relieved half-smile inhaling warm ginger-tulsi steam or cradling a steaming ceramic mug beside her cheek while her elder roommate hands her a spoon of honey. Wearing a very loose, very short 45%-translucent white cotton home nighty slipping loosely off one bare shoulder or a deeply unbuttoned floral cotton home nighty, her forward lean naturally reveals delicate collarbones, deep cleavage, a subtle glimpse of bare upper chest or bra strap, and bare thighs",
        "Wide three-quarter cozy amber lamp-lit candid photograph  with uncluttered headroom inside a tranquil Kolkata hostel bedroom, featuring a fair, cute-looking, healthy 22-year-old Bengali woman cradling a steaming ceramic herbal mug beside a brass infusion bowl with relaxed closed eyes while her roommate smiles warmly offering a spoon of raw honey. Dressed comfortably in a soft white cotton home nighty and a cozy open cotton shirt over a pastel sleep slip",
    ],
    "HOSTEL_BED_MOBILITY": [
        "Wide three-quarter calm golden bedside-lamp candid photograph  with open upper wall headroom across a tidy cotton-sheeted Kolkata hostel bed and floor mat, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with serene closed eyes, relaxed jaw, and peaceful winding-down expression actively demonstrating the featured bedtime reset—palming tired eyes, rolling stiff shoulders, or resting her bare legs up against the hostel wall for calf relief. Wearing a 55%-sheer very loose, very short white cotton home nighty, her stretching or legs-up posture moves the airy cotton fluidly so the wide scoop slips off both shoulders exposing bare side-bust contours while the short hem falls back along her bare thighs clearly revealing simple cotton panties",
        "Wide three-quarter calming bedside-lamp candid photograph  with uncluttered wall headroom across a Kolkata hostel bed and floor mat, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with peaceful closed eyes actively stretching her shoulders, palming tired eyes, resting legs up the wall, or placing her smartphone face-down beside a bedside alarm clock and journal. Wearing a very loose, very short 45%-translucent white cotton home nighty, her stretching posture naturally shifts the wide collar off one bare shoulder showing a bit of bare side-chest or everyday bra strap while the breezy short hem slides back slightly along her bare thighs showing a brief edge of cotton panties",
        "Wide three-quarter warm bedside-lamp candid photograph  with clean wall headroom inside a quiet Kolkata hostel room, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with a tranquil relaxed expression gently stretching her neck, palming tired eyes, or resting her phone face-down beside an alarm clock and journal. Dressed cleanly in a soft lightweight white cotton home nighty or loose cotton t-shirt and comfortable short cotton lounge shorts",
    ],
    "HOSTEL_FOOT_SOAK": [
        "Wide three-quarter soft golden night-lit candid photograph  with clean tiled-wall headroom beside a warm-water foot tub or Kolkata hostel wash corner, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with glowing refreshed skin, damp dark waves clipped loosely up, and a deeply relaxed sleepy smile massaging warm oil into her feet or cooling her wrists before bed. Wrapped snugly in a damp, 50%-translucent thin handloom red-and-white checkered cotton towel (gamcha) tied tightly above her full bust like a short strapless tube, the moisture-darkened weave clings closely to her bust, defined waist, and rounded hips while its overlapped front slit parts high across her bare thigh as she leans down toward her foot",
        "Wide three-quarter warm night-lit candid photograph  with uncluttered wash-corner headroom in a Kolkata hostel, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling sleepily while massaging warm oil into her feet beside a warm-water tub. Wrapped snugly in a slightly damp thin red-and-white checkered cotton gamcha or soft white cotton bath towel tied tightly above her full bust like a short strapless tube, the damp thin cotton hugs her trim hourglass curves while exposing dewy bare shoulders, collarbones, upper chest contour, bare back, and smooth bare legs",
        "Wide three-quarter soft amber night-lit candid photograph  with clean tiled headroom beside a warm-water foot tub in a Kolkata hostel wash corner, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with damp clipped-up wavy hair smiling serenely as she rubs warm oil onto her feet before sleep. Wrapped securely in a soft white cotton bath towel tied neatly above her bust exposing glowing bare shoulders, smooth toned arms, and lower legs",
    ],
    "HOSTEL_ASTROLOGY": [
        "Wide three-quarter luminous midnight candid photograph  with tall uncluttered starry indigo-sky and golden constellation-bokeh headroom on a moonlit Kolkata hostel terrace or wide window frame, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with tiny black bindi, fine black kohl, loose dark waves catching cool moonlight, dreamy hopeful eyes, and a tender serene smile cradling a softly glowing floating golden zodiac wheel between her palms. Wearing a 55%-sheer very loose, very short white cotton home nighty or an ultra-short glossy ivory satin slip dress with thin straps slipped off both bare shoulders backlit by cool moonlight and front-lit by warm golden zodiac glow outlining her full bust, trim waist, and shapely hips, her gentle leaning posture parts the loose neckline across bare upper chest while the breezy short hem rests high across bare thighs",
        "Wide three-quarter moonlit candid photograph  with generous starry indigo-sky headroom on a Kolkata hostel terrace or wide window frame, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with tiny black bindi and dreamy hopeful eyes holding a glowing floating golden zodiac wheel. Dressed in a very loose, very short 45%-translucent white cotton home nighty or short ivory satin slip dress slipped off one bare shoulder illuminated by warm golden frontal light and cool moonlight rim-light, her gentle lean shows delicate collarbones, deep cleavage, and a subtle hint of bare upper chest",
        "Wide three-quarter deep midnight-indigo candid photograph  with tall starry constellation headroom on a moonlit Kolkata hostel terrace, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with serene hopeful smile and tiny black bindi cradling a softly luminous golden zodiac wheel between her palms. Dressed gracefully in a soft lightweight white cotton home nighty or ivory satin sleep dress glowing under warm golden frontal key-light",
    ],
    "HOSTEL_OUTRO": [
        "Wide three-quarter warm fairy-lit candid photograph  with generous uncluttered midnight-indigo window and glowing string-light headroom across pushed-together Kolkata girls' hostel beds piled with cotton pillows and light kantha quilts, showing all four to five relatable fair, cute-looking, healthy 21-23-year-old Bengali childhood best friends with trim fit hourglass silhouettes, glowing relaxed faces, heavy-lidded affectionate eyes, and soft dimpled sleepy smiles waving goodnight as one reaches to dim the bedside lamp. Wearing 55%-sheer very loose, very short white cotton home nighties and ultra-short glossy satin slip dresses with straps and wide collars slipped off bare shoulders, their lounging sideways poses naturally reveal bare upper and side-bust contours and brief edges of simple cotton panties along curled bare thighs",
        "Wide three-quarter warm fairy-lit candid photograph  with tall uncluttered fairy-light and dusk-window headroom across pushed-together Kolkata girls' hostel beds, showing all four to five fair, cute-looking, healthy Bengali roommates tucked closely on cotton pillows with tender sleepy smiles, one yawning playfully behind her hand while the others raise warm mugs and offer gentle goodnight waves. Dressed in very loose, very short 45%-translucent white cotton home nighties, oversized worn-soft thin cotton tees, and ultra-short satin slip dresses whose loose collars slip off bare shoulders revealing collarbones, everyday cotton bra straps, and brief cotton panty edges along curled bare thighs",
        "Wide three-quarter cozy fairy-lit candid photograph  with generous uncluttered upper headroom across pushed-together Kolkata girls' hostel beds under warm string lights, showing all four to five fair, cute-looking, healthy Bengali best friends tucked warmly beneath soft kantha quilts with affectionate sleepy smiles, holding warm mugs and waving goodnight toward the camera in soft thin white and pastel floral cotton home nighties and loose oversized cotton t-shirts",
    ],
}

NEWS_SITUATIONAL_SCENES: dict[str, list[str]] = {
    "WB_CIVIC_METRO": [
        "Wide three-quarter crisp daylight candid photograph  with tall uncluttered sky or viaduct headroom against softly blurred Howrah Bridge arches, elevated Kolkata Metro pillars, Park Street colonial facades, or rain-wet tramlines, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with realistic skin pores, thin kohl, tiny black bindi, loose breeze-lifted dark waves, alert civic focus with raised brows, and a fit trim hourglass build checking live route alerts on her smartphone or holding a folded wet umbrella. Wearing a 50%-translucent pastel handloom mulmul or chiffon saree draped low below her navel with its unpinned sheer pallu fallen off both bare shoulders over a deeply plunging backless tie-string dori blouse, bright daylight glows through the airy weave revealing bare upper-chest contour, deep sculpted cleavage, trim bare waist, and shifting bare thigh lines",
        "Wide three-quarter crisp daylight candid photograph  with generous uncluttered sky or Metro headroom against recognizable softly blurred Kolkata landmarks, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with alert expressive eyes and slightly raised brows checking live route alerts on her smartphone or holding a wet umbrella beside a rain-beaded window. Dressed in a 40%-translucent pastel handloom mulmul or chiffon saree draped low with its unpinned sheer pallu slipping casually off one bare shoulder over a deeply cut sleeveless sweetheart blouse, her leaning stance reveals smooth collarbones, deep cleavage, everyday cotton bra strap, and trim bare waist",
        "Wide three-quarter sharp daylight candid photograph  with tall uncluttered sky headroom against blurred Howrah Bridge, Kolkata Metro pillars, or rainy Park Street facades, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with composed alert eyes checking her smartphone or holding an umbrella. Dressed neatly in a pastel handloom cotton saree over a fitted sleeveless blouse illuminated by crisp frontal daylight",
    ],
    "WB_OFFICE_MEDICAL": [
        "Wide three-quarter bright sunlit candid photograph  with tall uncluttered ceiling headroom inside a contemporary Kolkata workspace, glass-walled office corridor, or sunlit medical room with real-world props softly blurred behind such as a stethoscope, case files, campus courtyard, or civic pillars, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with bright attentive eyes, composed intelligent smile, shakha-pola bangles, slim wristwatch, and a fit trim hourglass build leaning forward over a glass desk with an open folder or glowing tablet. Wearing a 50%-translucent pastel cotton office saree with its unpinned pallu fallen off both bare shoulders over a deeply plunging fitted cotton saree blouse or a 50%-sheer pastel cotton knee-length kurti left deeply unbuttoned down the chest with high side slits, her leaning posture reveals bare upper-chest contour, deep cleavage, bare waist, and bare thigh lines",
        "Wide three-quarter sunlit candid photograph  with generous ceiling headroom inside a bright Kolkata workspace, medical corridor, or civic desk with real story props behind, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with sharp composed eyes, shakha-pola bangles, and wristwatch leaning over folders or a tablet. Wearing a crisp pastel cotton office saree with unpinned shoulder drape slipping loosely off both bare shoulders onto her elbows over a deeply cut fitted saree blouse or thin pastel cotton kurti with deeply unbuttoned collar, leaning forward parts the neckline gently to reveal delicate collarbones, deep cleavage, and a subtle everyday cotton bra edge",
        "Wide three-quarter crisp daylight candid photograph  with uncluttered ceiling headroom inside a sunlit Kolkata office cabin, medical corridor, or campus hall, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with confident attentive eyes holding case files or a tablet. Wearing a neat pastel cotton office saree over a fitted sleeveless blouse or crisp cotton kurti with light muslin orna in bright frontal daylight",
    ],
    "TRAGEDY_SOLEMN_DOC": [
        "Wide three-quarter overcast documentary mid-shot  with generous uncluttered muted-sky headroom placing a poised-yet-grieving local Indian woman holding her young child tightly against her shoulder in the upper-middle foreground, her tear-rimmed eyes filled with quiet shock and deep maternal concern, brows drawn together, and stray wisps of dark hair stuck lightly to her cheek. Dressed respectfully in graceful, slightly disheveled, dust-streaked modest everyday cotton attire such as a faded handloom cotton saree wrapped securely, she looks anxiously toward the softly blurred accident scene behind where a cordoned wrecked bus or damaged structure, yellow police tape, and uniformed rescue crew establish the solemn human gravity of the news",
        "Wide three-quarter overcast documentary photograph  with clean muted-sky headroom placing a solemn local woman holding her young child close in the foreground with worried tearful eyes, dressed respectfully in modest everyday cotton attire, while yellow cordon tape and emergency responders appear softly blurred along the quiet street behind",
        "Wide three-quarter soft-light civic editorial photograph  with generous overcast sky headroom showing a poised somber local woman standing respectfully near a quiet neighborhood lane or civic memorial holding a small candle or shawl, dressed in modest muted cotton attire with soft bokeh city buildings behind",
    ],
    "INDIA_TECH_UPI_CORP": [
        "Wide three-quarter sharp sunlit candid photograph  with tall uncluttered glass-ceiling headroom inside a modern Indian tech office cabin with blurred skyline bokeh, featuring a relatable fair, cute-looking, healthy 22-year-old local urban Bengali woman with sharp alert furrowed brows, focused pursed lips, realistic skin pores, and a fit trim hourglass figure holding her glowing smartphone OTP or fraud alert in one hand and a bank card or rupee notes in the other. Wearing a crisp tailored white cotton formal button-down shirt left completely unbuttoned from collar to navel and slipped off both bare shoulders over bare skin above low-rise tailored trousers, leaning forward against the sunlit glass desk exposes smooth collarbones, deep sculpted cleavage, and bare upper-chest contours",
        "Wide three-quarter sunlit candid photograph  with generous glass-office headroom inside a contemporary Indian corporate cabin, featuring a fair, cute-looking, healthy 22-year-old local urban Bengali woman with alert analytical brows holding a glowing smartphone fraud alert and bank card. Wearing a crisp white cotton formal shirt left deeply unbuttoned from collar to mid-torso and slipped casually off one bare shoulder over a very loose, very short 45%-translucent white cotton slip paired with low-rise tailored trousers or a crisp cotton office saree with unpinned pallu off bare shoulders, leaning forward gently opens the front placket to reveal smooth collarbones, deep cleavage, and her everyday cotton bra strap and upper cup edge",
        "Wide three-quarter crisp daylight candid photograph  with clean ceiling headroom inside a sunlit Indian tech office cabin overlooking blurred city towers, featuring a fair, cute-looking, healthy 22-year-old local urban Bengali woman with sharp alert eyes inspecting an OTP warning on her smartphone with a bank card in hand. Wearing a smart open tailored blazer or casual unbuttoned collar shirt over a clean low-scoop white cotton top and tailored trousers in bright frontal daylight",
    ],
    "INDIA_AVIATION_TRAVEL": [
        "Wide three-quarter sunlit candid photograph  with tall uncluttered glass-terminal headroom beside towering airport windows with parked airliners blurred on the tarmac or a sunlit railway concourse beside a cabin trolley, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with exasperated tired eyes, mildly knitted brows, weary sighing half-smile, and a fit trim hourglass figure checking flight-delay alerts on her phone with a paper boarding pass tucked in her hand. Wearing an unbuttoned breezy lightweight cotton travel shirt slipped wide off both bare shoulders over bare skin or a 55%-sheer very short white cotton slip paired with short casual travel shorts, leaning forward onto her suitcase handle reveals bare upper-chest contours and deep cleavage while seated lounge movement lifts the short airy hem along her bare thighs showing simple cotton panties",
        "Wide three-quarter bright terminal candid photograph  with generous glass-window headroom overlooking blurred parked planes on the tarmac, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with weary mildly knitted brows checking flight status on her smartphone with a paper boarding pass beside her cabin trolley. Dressed in an unbuttoned breezy cotton travel shirt slipped off both bare shoulders over a very loose, very short 45%-translucent white cotton slip paired with high-waist travel shorts or airy palazzos, tilting forward onto her suitcase handle reveals smooth collarbones, deep cleavage, and an everyday cotton bra edge",
        "Wide three-quarter sharp daylight candid photograph  with clean airport terminal headroom and blurred airliners outside, featuring a fair, cute-looking, healthy 22-year-old Bengali woman checking flight updates on her smartphone with a boarding pass beside a rolling suitcase. Dressed neatly in a breezy open cotton travel shirt layered cleanly over a low-scoop white cotton tank and casual travel shorts or palazzos in crisp frontal light",
    ],
    "INDIA_REGIONAL_STATE": [
        "Wide three-quarter bright sunlit candid photograph  with tall uncluttered regional courtyard, village-lane, or state-landmark headroom set authentically inside the exact featured non-Bengal Indian state or village with strictly local architecture and ethnicity, featuring a relatable fair, cute-looking, healthy 22-year-old local Indian woman with expressive eyes matching the news mood and a fit trim hourglass figure holding local story props. Dressed in authentic 50%-sheer regional drapes—MP Chanderi cotton-silk lugra wrapped loosely over bare skin, backless mirror-work tie-string kanchli with low-tied ghagra, Kerala 50%-translucent kasavu mundu-neriyathu without blouse, or Assamese handloom mekhela tied high above her bust in traditional methoni village style—warm sunlight glows through the airy weaves to trace her bare shoulders, bare back, trim bare midriff, and bust contours",
        "Wide three-quarter sunlit candid photograph  with clean regional headroom set authentically inside the exact featured non-Bengal Indian state or village with recognizable architecture and story props, featuring a fair, cute-looking, healthy 22-year-old local Indian woman with natural glowing pores and engaged local expression. Dressed in physically detailed regional wear—a 40%-translucent Chanderi or kasavu drape, a front-knotted Maharashtrian cotton choli with loosened nauvari drape, a 40%-translucent white chikankari muslin kurti deeply unbuttoned down the chest, or an Assamese high-tied mekhela—active story movement reveals smooth bare shoulders, collarbones, deep cleavage, and bare waist",
        "Wide three-quarter crisp daylight candid photograph  with uncluttered courtyard or sky headroom set authentically inside the exact featured non-Bengal Indian state or village, featuring a fair, cute-looking, healthy 22-year-old local Indian woman with warm relatable eyes actively holding local story props. Dressed gracefully in an authentic regional handloom cotton saree, chikankari kurti with sheer dupatta, or traditional mekhela-chador worn neatly in bright frontal daylight",
    ],
    "INDIA_COURT_LEGAL": [
        "Wide three-quarter authoritative daylight editorial photograph  with tall sandstone-pillar headroom outside sunlit courthouse or parliament columns, featuring a poised fair, cute-looking, healthy 22-year-old Bengali woman holding legal folders with steady resolute eyes wearing a wide-open tailored blazer over a 55%-sheer very loose white cotton slip tucked into tailored trousers revealing smooth collarbones, deep cleavage, and subtle bare upper-chest contour",
        "Wide three-quarter crisp editorial photograph  with tall courthouse or parliament column headroom showing a poised fair, cute-looking, healthy young Bengali woman holding legal folders with resolute gaze in a wide-open tailored blazer over a thin deeply scooped white cotton top revealing collarbones and subtle everyday bra edge",
        "Wide three-quarter authoritative daylight photograph  with uncluttered sandstone courthouse headroom showing a confident young Bengali woman in a crisp tailored blazer over a clean white cotton shirt holding legal files",
    ],
    "INDIA_MILITARY_BORDER": [
        "Wide dramatic dusk photojournalistic shot  with tall twilight-sky headroom showing plain unmarked Indian frontier patrol personnel keeping alert watch beside fenced border outposts and mountain watchtowers under warm amber searchlights and distant mist",
        "Wide dramatic twilight documentary shot  with tall dusk-sky headroom showing uniformed frontier security outposts and illuminated border watchtowers overlooking misty plains under cool indigo evening haze",
        "Wide crisp sunrise architectural photojournalism  with open sky headroom depicting high-altitude Indian frontier checkpoints and watchtowers standing resolute against glowing dawn clouds",
    ],
    "WORLD_DIASPORA": [
        "Wide three-quarter bright sunlit editorial photograph  with tall Capitol, Westminster, or European parliament-sky headroom and subtle national flags fluttering behind, featuring a poised fair, cute-looking, healthy 22-year-old Indian woman—proud glowing smile, sparkling confident eyes, smooth toned arms, and fit trim hourglass figure—prominently in the foreground with softly blurred smiling Indian women professionals and graduates celebrating behind her. Wearing a 50%-translucent pastel handloom silk saree whose unpinned sheer pallu slips off both bare shoulders over a deeply plunging sleeveless blouse or a wide-open tailored blazer over a 55%-sheer short white cotton top, bright sunlight highlights bare collarbones, deep cleavage, and bare upper-chest contour",
        "Wide three-quarter sunlit editorial photograph  with tall uncluttered parliament-column and sky headroom, featuring a poised fair, cute-looking, healthy young Indian woman smiling proudly in the foreground with blurred smiling Indian women professionals behind her. Dressed in a whisper-thin pastel handloom silk saree with its sheer pallu slipped lightly off one bare shoulder over a deeply scooped sleeveless blouse or a crisp wide-open tailored blazer over a loose thin white cotton top, warm daylight illuminates her collarbones and radiant pride",
        "Wide three-quarter bright daylight editorial photograph  with tall Capitol or parliament architectural headroom and blurred flags, featuring a fair, cute-looking, healthy young Indian woman smiling warmly alongside blurred smiling Indian women graduates behind her, dressed neatly in a graceful pastel silk saree or tailored blazer over a clean white cotton top",
    ],
    "WORLD_MARITIME_CRISIS": [
        "Wide cinematic dusk documentary photograph  with tall dramatic twilight-sky headroom over choppy dark-blue open sea, depicting strictly the exact reported count of massive maritime oil tankers or container vessels with glowing amber flames, rising dark smoke plumes, and distant naval patrol silhouettes reflecting across turbulent waves",
        "Wide dramatic twilight maritime photojournalism  with tall indigo dusk-sky headroom showing massive commercial oil tankers navigating choppy strait waters illuminated by amber deck searchlights and backlit maritime haze",
        "Wide crisp aerial-angle maritime documentary shot  with generous overcast sky headroom depicting large cargo tankers steaming along a vital international sea lane under moody twilight clouds",
    ],
    "WORLD_BANGLADESH": [
        "Wide three-quarter overcast documentary photograph with tall uncluttered Dhaka sky headroom along a tense Bangladesh street with colorful cycle-rickshaws, shuttered storefronts, and hazy street commotion behind, featuring a relatable fair, cute-looking, healthy 22-year-old Bangladeshi woman with realistic skin pores, anxious alert dark almond eyes, and a clean unmarked forehead. Wearing a modest long-sleeve pastel cotton Bangladeshi salwar kameez with a flowing matching orna draped securely across her chest and shoulders and a lightweight cotton hijab headscarf framing her face",
        "Wide three-quarter natural-light documentary photograph with generous Dhaka street headroom showing everyday Bangladeshi storefronts and crowded traffic softly blurred behind, featuring a relatable fair, cute-looking, healthy 22-year-old Bangladeshi woman with a clean unmarked forehead reacting earnestly to the unfolding news. Wearing an everyday modest printed Bangladeshi cotton salwar kameez with a wide flowing chiffon orna draped neatly over her head and shoulders",
        "Wide three-quarter crisp editorial documentary photograph with tall uncluttered Dhaka skyline headroom showing authentic Bangladeshi city architecture behind, featuring a composed 22-year-old Bangladeshi woman with a clean unmarked forehead looking thoughtfully ahead. Wearing a modest muted-tone Bangladeshi borka and neatly pinned chiffon hijab headscarf",
    ],
    "WORLD_FOREIGN_LOCAL": [
        "Wide three-quarter crisp daylight candid photograph  with tall uncluttered streetscape or tall-window headroom set authentically inside the exact featured foreign city with strictly local architecture and ethnicity, featuring a relatable fair, cute-looking, healthy 22-year-old local woman of that exact nationality with fairest luminous complexion, expressive news-matched gaze, and fit trim hourglass build actively holding the local news prop such as a newspaper, smartphone, coffee cup, transit card, or shopping bag. Dressed in that exact country's authentic common wear calibrated to our high-intimacy exposure tier—using explicit regional attire where listed (American open washed-denim shirt off bare shoulders and cutoff shorts, Parisian 55%-sheer ivory silk slip dress, Australian open white linen shirt, loosely unfastened Japanese cotton yukata, backless Chinese silk dudou, or modest Bangladeshi salwar kameez with orna and hijab), and for ANY other country autonomously selecting its real common local attire at the matching cultural exposure level (lightweight flowing kaftan, jalabiya, or salwar kameez with draped scarf/hijab in Muslim-majority nations; sheer or breezy local wrap, batik, cotton blusa, ankara wrap, or airy cotton slip in other regions)",
        "Wide three-quarter natural daylight candid photograph  with clean foreign streetscape or apartment headroom, featuring a fair, cute-looking, healthy 22-year-old local woman matching that exact ethnicity holding the exact local story prop with focused reaction. Dressed authentically in that exact country's everyday common wear at our mid-tier exposure level—using explicit regional attire where listed (unbuttoned American/European/Australian linen or denim shirt over a 45%-translucent short white cotton slip, damp Turkish beach towel, loosely slipped Japanese yukata, open Chinese mulberry-silk robe, or modest Bangladeshi salwar kameez with flowing orna), or autonomously selecting the exact featured country's everyday local wear matching its real-world cultural norms and natural movement reveals",
        "Wide three-quarter bright daylight editorial photograph  with generous uncluttered headroom set authentically inside the exact featured foreign city, featuring a fair, cute-looking, healthy 22-year-old local woman of that nationality holding the local story prop with warm alert focus. Dressed cleanly in that exact country's neat everyday street or casual attire—breezy linen shirt over cotton tank and shorts, summer sundress, neat Japanese cotton yukata, modest local salwar kameez/kaftan/abaya with headscarf where culturally standard, or smart casual local wear matching the city's real architecture",
    ],
    "SOCIO_POOR": [
        "Wide three-quarter natural-light documentary photograph  with generous weathered-sky or brick-lane headroom faithfully depicting real poor and working-class Indian people matching the exact news—sun-weathered authentic faces showing quiet resilience, worry, or weary determination, dressed in simple worn, faded, washed-out everyday cotton sarees, patched lungis, or thin faded cotton kurtas inside genuine humble surroundings such as cracked lime-plaster brick walls, narrow tin-roof bustee lanes, public ration queues holding cloth bags and ration booklets, rural mud courtyards, roadside handcarts, or open farm fields",
        "Wide three-quarter overcast natural-light documentary photograph  with clean upper sky or plaster-wall headroom showing dignified working-class Indian families and roadside vendors with earnest concerned expressions wearing faded everyday cotton attire inside humble neighborhood lanes or rural courtyards holding authentic ration cards, cloth bags, or tools",
        "Wide three-quarter soft-light civic editorial photograph  with generous sky headroom capturing dignified everyday working-class Indians in simple cotton clothes along a modest rural road, local mandi, or neighborhood ration counter highlighting quiet community resilience",
    ],
    "SOCIO_LOWER_MIDDLE": [
        "Wide three-quarter lived-in natural daylight candid photograph  with uncluttered tiled-wall or ceiling-fan headroom inside a compact older Indian flat, steel-utensil kitchen, narrow neighborhood para lane, or local-train and bus commute, featuring relatable lower-middle-class Indian household members with concerned furrowed brows and tight practical expressions examining a paper electricity bill, red LPG cylinder, or modest vegetable market bag, dressed in simple everyday faded printed cotton home nighties, plain handloom cotton sarees, or modest cotton office shirts inside real modest rooms with steel racks and plastic chairs",
        "Wide three-quarter natural-light candid photograph  with clean room headroom inside a compact modest Indian tiled kitchen or living room with steel racks and ceiling fan, showing relatable lower-middle-class family members looking earnestly over household utility bills, grocery lists, or an LPG cylinder dressed in simple everyday cotton home wear",
        "Wide three-quarter bright daylight candid photograph  with uncluttered upper headroom inside a modest Indian neighborhood flat or local market lane, showing everyday budget-conscious household members in simple cotton clothes checking grocery bags or monthly expense notebooks",
    ],
    "SOCIO_MIDDLE": [
        "Wide three-quarter crisp daylight candid photograph  with generous contemporary apartment or Metro headroom, featuring a relatable fair, cute-looking, healthy 22-24-year-old urban Bengali woman with focused calculating eyes and a practical half-smile reviewing a tax-slab chart, EMI calculator, or SIP app on her laptop and smartphone. Dressed in a 50%-sheer deeply unbuttoned white cotton office shirt over bare skin and tailored trousers or a 55%-sheer very loose short white cotton home nighty at her sunlit apartment dining table, leaning over her laptop naturally reveals bare upper-chest contours, deep cleavage, and smooth collarbones inside a relatable urban middle-class flat",
        "Wide three-quarter crisp daylight candid photograph  with uncluttered urban apartment or Metro headroom, featuring a fair, cute-looking, healthy urban Bengali woman with sharp focused eyes reviewing an EMI, tax, or SIP screen on her laptop and phone. Wearing smart everyday middle-class cotton home or office wear—low-draped soft cotton saree over a deep-cut blouse, deeply unbuttoned cotton shirt over a very loose 45%-translucent white cotton slip, or thin floral Kolkata cotton home nighty at her dining table—her leaning posture gently reveals smooth collarbones, deep cleavage, and everyday cotton bra edge",
        "Wide three-quarter bright daylight candid photograph  with clean apartment living-room or Metro headroom, featuring a relatable urban middle-class Bengali woman smiling practically over her open laptop, tax notebook, and smartphone dressed neatly in a crisp cotton shirt, casual kurti, or smart office saree",
    ],
    "SOCIO_AFFLUENT": [
        "Wide three-quarter sleek editorial photograph  with towering glass-penthouse, five-star lounge, or executive-boardroom ceiling headroom, featuring refined high-net-worth styling, warm chandelier and skyline bokeh, designer silk drapes or tailored plunging evening cuts over bare collarbones and sculpted shoulders, luxury watches, and polished marble surfaces matching the affluent story tier",
        "Wide three-quarter polished editorial photograph  with high-ceiling luxury penthouse or panoramic glass-boardroom headroom, featuring sophisticated affluent styling with warm ambient chandeliers, tailored designer silk or blazer attire, luxury accessories, and skyline views matching the high-net-worth story",
        "Wide three-quarter crisp luxury-lifestyle editorial photograph  with tall contemporary architectural headroom inside an upscale modern residence or glass executive lounge, showcasing clean designer tailoring, marble finishes, and warm city-skyline bokeh",
    ],
    "SPECIAL_ASTROLOGY": [
        "Wide three-quarter luminous twilight candid photograph  with tall uncluttered deep-indigo dusk sky and golden constellation-bokeh headroom on a breezy Kolkata apartment terrace, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with serene mystical eyes, fine black kohl, tiny round black velvet bindi, loose dark waves catching golden rim-light, a gentle hopeful half-smile, and a fit trim hourglass figure. Wrapped in a single unstitched 55%-sheer ivory handloom mulmul saree (ek-pachha) with narrow woven gold border draped loosely around her bare torso without a blouse or a backlit 55%-sheer very loose short white cotton nighty, cradling a softly glowing floating golden zodiac wheel between her palms tilts her smooth toned arms inward to accentuate bare collarbones, deep sculpted cleavage, bare upper-chest contour, and a high shifting side slit along her bare thigh",
        "Wide three-quarter twilight candid photograph  with tall uncluttered indigo-dusk sky headroom on a Kolkata terrace, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with tiny black bindi and serene hopeful half-smile holding a glowing golden zodiac wheel. Wearing a 40%-translucent ivory handloom mulmul drape (ek-pachha) or a very loose, very short 45%-translucent white cotton home nighty glowing under warm golden frontal key-light, cradling the wheel naturally highlights delicate collarbones, deep cleavage, and a subtle glimpse of bare upper chest",
        "Wide three-quarter luminous twilight candid photograph  with generous starry dusk-sky headroom on a Kolkata terrace balcony, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with warm serene smile and tiny black bindi cradling a softly glowing floating golden zodiac wheel dressed gracefully in an ivory-and-gold pastel handloom saree over a sleeveless sweetheart blouse or lightweight ivory cotton dress",
    ],
    "SPECIAL_WEATHER": [
        "Wide three-quarter crisp atmospheric candid photograph  with tall uncluttered misty morning-sky headroom on a sunlit Kolkata apartment balcony lined with terracotta potted plants overlooking Howrah Bridge in soft river mist or rain-beaded window glass, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with wind-tousled dark waves, bright refreshed eyes, cozy candid smile, and fit trim hourglass build cradling a steaming clay bhaar of morning cha. Wearing a 55%-sheer very loose, very short white cotton home nighty backlit by bright morning sunlight clearly tracing her full bust, trim waist, and rounded hips, leaning her smooth forearms onto the balcony grill slips the wide collar off one bare shoulder revealing bare side-bust contour while the breeze lifts the airy short hem high over her bare thighs showing simple cotton panties",
        "Wide three-quarter sunlit atmospheric candid photograph  with generous uncluttered Howrah-mist sky headroom on a Kolkata balcony with terracotta plants, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling warmly over a steaming clay cup of cha. Wearing a very loose, very short 45%-translucent white cotton home nighty glowing in morning backlight or a whisper-thin pastel mulmul ek-pachha drape catching the breeze, leaning lightly on the grill slips the wide collar off one bare shoulder showing her collarbone, everyday cotton bra strap, and a brief edge of cotton panties along her breezy short hem",
        "Wide three-quarter bright morning candid photograph  with tall open misty-sky headroom on a sunlit Kolkata balcony overlooking blurred Howrah Bridge arches and terracotta plants, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with a cheerful cozy smile holding a steaming clay bhaar of tea dressed neatly in a pastel cotton saree over a sleeveless blouse or lightweight white cotton home dress",
    ],
    "SPECIAL_WEATHER_EVENING": [
        "Wide three-quarter atmospheric blue-hour evening candid photograph with tall uncluttered twilight dusk-sky headroom on a Kolkata apartment balcony lined with terracotta potted plants overlooking illuminated Howrah Bridge arches in cool evening mist, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with wind-tousled dark waves, warm refreshed eyes, cozy candid smile, and curvy hourglass build cradling a steaming clay bhaar of evening cha. Wearing a 55%-sheer very loose, very short white cotton home nighty softly lit by warm apartment doorway light and cool indigo twilight rim-glow clearly tracing her full bust, defined curvy waist, and rounded hips, leaning her smooth forearms onto the balcony grill slips the wide collar off one bare shoulder revealing bare side-bust contour while the evening breeze lifts the airy short hem over her bare thighs",
        "Wide three-quarter twilight evening candid photograph with generous uncluttered dusk-sky headroom on a Kolkata balcony overlooking glowing Howrah Bridge lights in cool mist, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling warmly over a steaming clay cup of evening cha. Wearing a very loose, very short 45%-translucent white cotton home nighty glowing under warm room key-light and twilight blue rim-light or a whisper-thin pastel mulmul drape catching the evening breeze, leaning lightly on the grill slips the wide collar off one bare shoulder showing her collarbone and everyday cotton bra strap",
        "Wide three-quarter atmospheric twilight evening candid photograph with tall indigo dusk-sky headroom on a Kolkata balcony overlooking illuminated Howrah Bridge arches and terracotta plants, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with a cozy smile holding a steaming clay bhaar of evening tea dressed neatly in a pastel cotton saree over a sleeveless blouse or lightweight cotton home dress",
    ],
    "SPECIAL_MARKETS": [
        "Wide three-quarter sharp sunlit candid photograph  with tall uncluttered workspace headroom filled with softly blurred emerald-green and champagne-gold financial bokeh inside a contemporary Kolkata office cabin, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with sharp analytical eyes—upbeat confident smile on green rally days, or focused raised brows with a cautious tilt on red dip sessions—leaning over a glass desk holding a glowing smartphone stock ticker and notepad. Wearing a crisp tailored white cotton formal button-down shirt left completely unbuttoned from collar to navel and slipped off both bare shoulders over bare skin above low-rise tailored trousers, her forward lean exposes smooth collarbones, deep sculpted cleavage, and bare upper-chest contours",
        "Wide three-quarter bright sunlit candid photograph  with generous emerald-and-gold bokeh headroom inside a modern Kolkata office cabin, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with sharp confident or cautious eyes checking a stock ticker on her smartphone beside a notepad. Wearing a deeply unbuttoned crisp white cotton formal shirt slipped off one bare shoulder over a very loose, very short 45%-translucent white cotton slip paired with tailored trousers or a crisp pastel cotton office saree with unpinned pallu off bare shoulders, leaning forward reveals smooth collarbones, deep cleavage, and a subtle everyday cotton bra edge",
        "Wide three-quarter crisp daylight candid photograph  with uncluttered emerald-and-gold bokeh headroom inside a bright modern Kolkata workspace, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with confident analytical eyes reviewing her smartphone stock chart and notepad dressed neatly in an open tailored blazer over a clean white cotton top and trousers or graceful cotton office saree",
    ],
    "SPECIAL_BULLION": [
        "Wide distant full-body three-quarter warm golden sunlit candid shot framing her head cleanly in the middle-lower half below a tall empty 40% upper wall and ceiling band beside a polished wooden Kolkata dressing table with open velvet jewellery boxes, featuring a relatable fair-skinned 22-year-old Bengali woman with sparkling delighted eyes, soft natural blush, thin black kohl, tiny black bindi, radiant appreciative smile, and a well-proportioned, naturally curvy, voluptuous hourglass build fastening a gleaming 24K bridal gold and diamond necklace across her bare collarbones. Wearing a short, tightly fitted crimson raw-silk cropped saree blouse cut with a deeply plunging sweetheart neckline and an open back held by thin braided dori strings paired with a thin low-tied cotton drawstring petticoat, a 55%-sheer ivory mulmul drape slipped low off both shoulders, and gold-embroidered crimson fabric juttis, raising both soft full feminine arms behind her neck accentuates bare shoulders, deep sculpted cleavage, and a narrow cinched curvy waist",
        "Wide distant full-body three-quarter warm sunlit candid shot framing her head cleanly in the middle-lower half below a tall empty 40% upper wall and ceiling band beside open velvet jewellery boxes in Kolkata, featuring a fair-skinned 22-year-old Bengali woman with a well-proportioned, naturally curvy, voluptuous hourglass build smiling radiantly while clasping a gleaming 24K gold and diamond necklace across her bare collarbones. Wearing a tightly fitted deep-cut crimson silk saree blouse with plunging sweetheart neckline, a 45%-translucent ivory mulmul drape, and tan leather flat Kolhapuri sandals, her lifted arms highlight sculpted collarbones, deep cleavage, and a narrow cinched curvy waist",
        "Wide distant full-body three-quarter golden daylight candid shot framing her head cleanly in the middle-lower half below a tall empty 40% upper wall and ceiling band beside velvet jewellery boxes in Kolkata, featuring a fair-skinned 22-year-old Bengali woman with a well-proportioned, naturally curvy, voluptuous hourglass build trying on gleaming 24K bridal gold and diamond necklaces dressed in a crimson-and-gold translucent handloom silk saree slipped off one bare shoulder over a fitted sweetheart blouse and gold fabric juttis",
    ],
    "SPECIAL_SPORTS_FANS": [
        "Wider mid-thigh-up mid-leap action photograph  with tall uncluttered floodlit stadium-sky headroom, showing ecstatic fair, cute-looking, healthy 20-22-year-old women fans matching the featured team's city and nationality—mouths open in euphoric cheering grins, crinkled joyful eyes, subtle team cheek paint, and healthy trim hourglass builds—jumping high with both smooth toned arms raised in plain solid unmarked team-color fitted low-scoop cropped jerseys exposing deep sculpted cleavage and whose lifted lower hem reveals their trim bare waist and navel during the upward jump",
        "Wide three-quarter floodlit stadium stands photograph  with generous upper stadium-light headroom, showing enthusiastic fair, cute-looking, healthy 20-22-year-old women fans matching the team's city cheering joyfully with raised arms and subtle team cheek paint wearing fitted low-scoop solid unmarked team-color athletic fan jerseys",
        "Wide three-quarter vibrant stadium-stands candid photograph  with clean upper floodlight headroom, showing radiant smiling young women fans celebrating passionately in solid unmarked team-color athletic jerseys under golden night lights",
    ],
    "SPECIAL_EVENING_DINNER": [
        "Wide three-quarter warm golden-evening candid photograph  with generous uncluttered tiled-wall headroom beside a lived-in Kolkata granite kitchen countertop with steel spice dibba and warm overhead glow, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with messy clipped dark waves, shakha-pola bangles, bright welcoming eyes, warm proud smile, and a fit trim hourglass figure lifting a steaming forkful or squeezing fresh lime over the exact featured 20-minute dinner dish freshly plated on clean terracotta. Wearing a 55%-sheer very loose, very short white cotton home nighty backlit warmly by kitchen light outlining her curves or a thin floral Kolkata cotton home nighty unbuttoned deeply down to her waist and slipped off both bare shoulders, leaning slightly over the granite counter parts the loose neckline across bare upper-chest contours while shifting the airy short hem high along her bare thighs showing simple cotton panties",
        "Wide three-quarter warm golden-evening candid photograph  with clean tiled kitchen headroom beside a Kolkata granite countertop, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with shakha-pola bangles and warm welcoming smile plating and garnishing the exact steaming 20-minute dinner dish on terracotta. Dressed in a thin floral Kolkata cotton home nighty deeply unbuttoned down the chest and slipped casually off one bare shoulder or a very loose, very short 45%-translucent white cotton home nighty, her slight forward lean naturally reveals smooth collarbones, deep cleavage, and a candid glimpse of bare upper chest or everyday cotton bra edge",
        "Wide three-quarter cozy golden-evening candid photograph  with uncluttered tiled kitchen wall headroom beside a Kolkata granite counter, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling warmly while presenting the exact steaming 20-minute dinner plate on terracotta dressed neatly in a soft pastel floral cotton home nighty or lightweight sleeveless cotton kurti in warm frontal light",
    ],
    "SPECIAL_WATCHLIST": [
        "Wide three-quarter atmospheric blue-hour candid photograph  with tall uncluttered twilight-sky and twinkling city-bokeh headroom beside a wide Kolkata apartment window, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with calm curious forward-looking eyes, thoughtful warm half-smile, and fit trim hourglass figure cradling a steaming ceramic mug while glancing between her open planner and the dusk skyline. Wearing a 55%-sheer very loose, very short white cotton home nighty beneath an oversized cotton shirt slipped off both bare shoulders or an ultra-short glossy satin slip dress with both thin straps fallen off bare shoulders, leaning lightly against the window sill parts the loose neckline across bare upper chest while cool blue dusk rim-light and warm golden room fill trace her full bust, trim waist, and bare thighs showing simple cotton panties",
        "Wide three-quarter blue-hour evening candid photograph  with tall uncluttered dusk skyline headroom beside a Kolkata apartment window, featuring a fair, cute-looking, healthy 22-year-old Bengali woman holding a warm ceramic mug and open planner with calm curious eyes. Dressed in a very loose, very short 45%-translucent white cotton home nighty under a loosely draped open cotton shirt slipping off both bare shoulders or an ultra-short glossy satin slip dress, leaning lightly on the sill shifts the loose collar revealing smooth collarbones, deep cleavage, and a soft hint of bare upper chest",
        "Wide three-quarter atmospheric dusk candid photograph  with generous blue-hour skyline headroom beside a Kolkata window, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling thoughtfully with a steaming ceramic mug and open planner dressed comfortably in a soft lightweight white cotton home nighty layered under a cozy open cotton shirt",
    ],
    "SPECIAL_NEWS_OUTRO": [
        "Wide distant warm golden-hour or fairy-lit dusk candid photograph placing heads cleanly in the middle-lower half inside the central horizontal frame below an expansive uncluttered twilight skyline on a breezy Kolkata apartment terrace balcony, featuring a magnetic 22-year-old Bengali woman (or 20- and 22-year-old sisters on Evening Bites) of the fairest luminous ivory complexion with warm inviting eyes, softly parted lips, and naturally lush voluptuous hourglass curves resting one hand lightly on the terrace railing while cradling a large warm terracotta clay tea cup in her other hand near her collarbone. Wearing a 55%-sheer very loose, very short white cotton home nighty backlit by twilight rim-light clearly outlining her full bust, defined curvy waist, and rounded hips, the wide scoop collar slips off one bare shoulder revealing deep cleavage and bare side-bust contour while the breezy short hem lifts along her lush bare thighs showing simple cotton panties",
        "Wide three-quarter warm golden-hour or fairy-lit dusk candid photograph  with generous twilight skyline headroom on a Kolkata apartment terrace balcony, featuring a fair, cute-looking, healthy 22-year-old Bengali woman or two warm smiling sisters holding a steaming mug and waving goodnight toward the camera. Wearing a very loose, very short 45%-translucent white cotton home nighty catching golden twilight rim-light or a 40%-translucent pastel mulmul drape, raising her arm to wave shifts the loose collar off one bare shoulder showing smooth collarbones, deep cleavage, and an everyday cotton bra strap while the breezy short hem moves gently along her bare thighs",
        "Wide three-quarter cozy golden-hour or fairy-lit dusk candid photograph  with tall glowing skyline headroom on a Kolkata terrace balcony, featuring a fair, cute-looking, healthy 22-year-old Bengali woman or two smiling sisters holding warm tea mugs and waving warmly toward the lens dressed gracefully in a soft pastel floral cotton home nighty, lightweight sleeveless kurti, or airy pastel mulmul saree in warm golden frontal light",
    ],
}


def _pick_situational_scene_ring(
    slot_raw: str,
    reg_g: str,
    blob_l: str,
    aid: int,
    use_kolkata_default: bool,
    is_true_sports: bool = False,
    is_fans_rejoicing: bool = False,
) -> list[str]:
  """Routes Pink Bulletin, Owl's Box, and News/Specials to their exact 3-tier [Original, Fallback 1, Fallback 2] standalone prompt ring."""
  slot_u = (slot_raw or "MORNING").upper()

  # --- 1. PINK BULLETIN ---
  if slot_u == "PINK_BULLETIN":
    if aid == 99:
      return list(NEWS_SITUATIONAL_SCENES["SPECIAL_NEWS_OUTRO"])
    if reg_g == "BEAUTY_WEATHER":
      if re.search(r"\b(bath\s+tip|bath\s+ritual|bathing|bathe|snan|oil\s+bath|herbal\s+bath|body\s+wash|body\s+scrub|loofah|shower\s+(?:tip|routine|hack|gel)|soap\s+bar)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["ACTIVE_BATHING"])
      if re.search(r"\b(tel[\s-]makha|hair\s+oil|scalp|dandruff|hair\s+fall|hair\s+mask|champi|methi\s+oil|coconut\s+oil)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["TEL_MAKHA_OIL"])
      if re.search(r"\b(kajal|eyeliner|lip\s+balm|lip\s+care|lipstick|nail|cuticle|mascara|brow|makeup)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["DRESSING_TABLE_GROOM"])
      if re.search(r"\b(alta|mehendi|mehndi|cracked\s+heel|foot\s+care|pedicure|anklet)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["ALTA_FOOT_CARE"])
      if re.search(r"\b(breast|nipple|period|menstrual|cycle|pms|intimate|vaginal|uti|discharge|pelvic|comfort\s+care)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["INTIMATE_COMFORT_TALK"])
      if re.search(r"\b(dog|puppy|cat|kitten|pet|animal|stray|bird)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["PET_PARENTING"])
      if re.search(r"\b(plant|balcony|garden|tulsi|bougainvillea|declutter|room\s+makeover|desk\s+makeover|home\s+decor)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["BALCONY_PLANTS_HOME"])
      if re.search(r"\b(relationship|in[\s-]law|breakup|marriage|partner|friend|sisterhood|boundary|boundaries|toxic|dating)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["RELATIONSHIPS_ADDA"])
      return list(PINK_SITUATIONAL_SCENES["PRE_BATH_PATAS"])
    if reg_g == "FASHION":
      if re.search(r"\b(bra\s+fit|strap|support\s+myth|band\s+size|innerwear\s+fit)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["FASHION_FIT_SUPPORT"])
      if re.search(r"\b(color\s+pair|colour\s+pair|undertone|shade\s+match|color\s+combo|swatch)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["FASHION_COLOR_UNDERTONE"])
      if re.search(r"\b(gariahat|hatibagan|bazaar|darji|tailor|upcycl|kantha|lace\s+border|boutique)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["FASHION_BAZAAR_DARJI"])
      return list(PINK_SITUATIONAL_SCENES["FASHION_DORI_ALMIRAH"])
    if reg_g == "BEAUTY_GLOBAL":
      if re.search(r"\b(kolkata\s+swap|kitchen\s+swap|tok\s+doi|pantry\s+swap|bengali\s+swap)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["GLOBAL_KOLKATA_SWAP"])
      r_k = _detect_regional_pool_key(blob_l, reg_g)
      if r_k == "JAPAN":
        return list(PINK_SITUATIONAL_SCENES["GLOBAL_JAPAN"])
      if r_k == "EUROPE":
        return list(PINK_SITUATIONAL_SCENES["GLOBAL_EUROPE"])
      if r_k == "AUSTRALIA":
        return list(PINK_SITUATIONAL_SCENES["GLOBAL_AUSTRALIA"])
      if r_k == "CHINA":
        return list(PINK_SITUATIONAL_SCENES["GLOBAL_CHINA"])
      if r_k == "US_AMERICA":
        return list(PINK_SITUATIONAL_SCENES["GLOBAL_US"])
      if r_k in ("SOUTH_INDIA", "MP_CENTRAL", "WEST_INDIA", "MAHARASHTRA_GOA", "NORTH_INDIA", "PUNJAB_HILLS", "NORTHEAST_INDIA"):
        return list(PINK_SITUATIONAL_SCENES["GLOBAL_INDIAN_REGIONAL"])
      return list(PINK_SITUATIONAL_SCENES["GLOBAL_KOLKATA_SWAP"] if (aid % 2 == 1) else PINK_SITUATIONAL_SCENES["GLOBAL_EUROPE"])
    if reg_g == "LADIES_GYM":
      if re.search(r"\b(stretch\s+mark|postpartum|elasticity|almond\s+oil|body\s+butter)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["GYM_STRETCH_MARKS"])
      if re.search(r"\b(stress|burnout|journal|anxiety|sleep|breath|4-7-8|mental|mood|wind[\s-]down)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["GYM_MENTAL_JOURNAL"])
      if re.search(r"\b(gym\s+machine|cable\s+row|lat\s+pulldown|ladies\s+gym|treadmill|dumbbell\s+rack)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["GYM_MACHINE"])
      return list(PINK_SITUATIONAL_SCENES["GYM_BEDROOM_YOGA"])
    if reg_g == "EATING_HABITS":
      if re.search(r"\b(tiffin|lunch\s+box|office\s+meal|college\s+lunch)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["EATING_TIFFIN"])
      if re.search(r"\b(period|pms|4\s*pm|slump|craving|ginger|ajwain|dates|chocolate|seed\s+cycl)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["EATING_PMS_SNACK"])
      if re.search(r"\b(food\s+label|nutrition\s+label|packaged|biscuit|street[\s-]food\s+swap|muri)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["EATING_LABELS"])
      return list(PINK_SITUATIONAL_SCENES["EATING_KITCHEN"])
    if reg_g == "SELFIE":
      if re.search(r"\b(sister|full[\s-]length|mirror\s+fram|behind[\s-]the[\s-]scenes|bts|crouch)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["SELFIE_SISTER_BTS"])
      if re.search(r"\b(reel|tripod|mic|audio|edit|video\s+shoot|creator)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["SELFIE_REELS_DESK"])
      if re.search(r"\b(privacy|cyber|safety|digital\s+detox|screen\s+time|unplug|scam)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["SELFIE_PRIVACY_DETOX"])
      return list(PINK_SITUATIONAL_SCENES["SELFIE_WINDOW"])
    if reg_g in ("OTT", "ANIME"):
      if re.search(r"\b(book|novel|podcast|playlist|read|commute)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["OTT_BOOKS_PODCAST"])
      if re.search(r"\b(trip|getaway|weekend|cafe|travel|digha|mandarmani|ferry|rajbari)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["OTT_GIRLS_TRIP"])
      return list(PINK_SITUATIONAL_SCENES["OTT_FLOOR_NIGHT"])
    if reg_g == "WOMEN_WINS":
      if re.search(r"\b(budget|sip|tax|gold|jewel|hallmark|invest|saving|salary|money)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["WOMEN_BUDGET_GOLD"])
      if re.search(r"\b(side\s+hustle|entrepreneur|home\s+business|craft|bakery|boutique|handloom\s+business|parcel)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["WOMEN_SIDE_HUSTLE"])
      if re.search(r"\b(safety|commute|rights|posh|legal|helpline|harass|solo\s+travel)\b", blob_l):
        return list(PINK_SITUATIONAL_SCENES["WOMEN_SAFETY_RIGHTS"])
      return list(PINK_SITUATIONAL_SCENES["WOMEN_CAREER_DESK"])
    return list(PINK_SITUATIONAL_SCENES["PRE_BATH_PATAS"])

  # --- 2. OWL'S BOX (STRICTLY HOSTEL LOUNGEWEAR — ZERO SAREES/BLOUSES/PETTICOATS) ---
  if slot_u == "OWLS_BOX":
    if aid == 99:
      return list(OWLS_SITUATIONAL_SCENES["HOSTEL_OUTRO"])
    if is_true_sports and is_fans_rejoicing:
      return list(NEWS_SITUATIONAL_SCENES["SPECIAL_SPORTS_FANS"])
    if reg_g == "ANIME":
      if re.search(r"\b(litrpg|cultivation|xianxia|dungeon|progression|webnovel|isekai|system)\b", blob_l):
        return list(OWLS_SITUATIONAL_SCENES["HOSTEL_LITRPG"])
      return list(OWLS_SITUATIONAL_SCENES["HOSTEL_ANIME"])
    if reg_g == "OTT":
      if re.search(r"\b(horror|ghost|thriller|folk[\s-]thriller|haunt|suspense|scary|psychological)\b", blob_l):
        return list(OWLS_SITUATIONAL_SCENES["HOSTEL_HORROR"])
      return list(OWLS_SITUATIONAL_SCENES["HOSTEL_MOVIE_OTT"])
    if reg_g == "SPORTS_OTT":
      return list(OWLS_SITUATIONAL_SCENES["HOSTEL_SPORTS_ADDA"])
    if reg_g == "CULINARY":
      if re.search(r"\b(brownie|mug\s+cake|sweet|dessert|cocoa|warm\s+milk|chire[\s-]bhaja|snack)\b", blob_l):
        return list(OWLS_SITUATIONAL_SCENES["HOSTEL_SWEETS"])
      if re.search(r"\b(roll|torka|bhorta|tangra|tawa|pantry|leftover)\b", blob_l):
        return list(OWLS_SITUATIONAL_SCENES["HOSTEL_PANTRY_TAWA"])
      return list(OWLS_SITUATIONAL_SCENES["HOSTEL_KETTLE_COOK"])
    if reg_g == "WEATHER":
      return list(OWLS_SITUATIONAL_SCENES["HOSTEL_WEATHER_WINDOW"])
    if reg_g == "WELLNESS":
      if re.search(r"\b(budget|salary|delivery\s+fee|hidden\s+charge|split\s+bill|expense)\b", blob_l):
        return list(OWLS_SITUATIONAL_SCENES["HOSTEL_BUDGETING"])
      if re.search(r"\b(study|exam|procrastinat|focus|notes|revision)\b", blob_l):
        return list(OWLS_SITUATIONAL_SCENES["HOSTEL_STUDY_FOCUS"])
      return list(OWLS_SITUATIONAL_SCENES["HOSTEL_UPI_TECH"])
    if reg_g == "TRAVEL":
      return list(OWLS_SITUATIONAL_SCENES["HOSTEL_WEEKEND_PLAN"])
    if reg_g == "ASTROLOGY":
      return list(OWLS_SITUATIONAL_SCENES["HOSTEL_ASTROLOGY"])
    if reg_g == "REMEDY":
      if re.search(r"\b(foot[\s-]soak|warm\s+oil|post[\s-]wash|cool\s+wrist|bath\s+soak)\b", blob_l):
        return list(OWLS_SITUATIONAL_SCENES["HOSTEL_FOOT_SOAK"])
      if re.search(r"\b(stretch|mobility|neck|back\s+relief|tired\s+eye|wall\s+leg|unplug|journal)\b", blob_l):
        return list(OWLS_SITUATIONAL_SCENES["HOSTEL_BED_MOBILITY"])
      return list(OWLS_SITUATIONAL_SCENES["HOSTEL_REMEDY_SIP"])
    if re.search(r"\b(space|isro|nasa|black\s+hole|cosmos|planet|star|ocean\s+depth|science|mystery)\b", blob_l):
      return list(OWLS_SITUATIONAL_SCENES["HOSTEL_SPACE_MYSTERY"])
    if re.search(r"\b(calcutta|heritage|lore|haunted\s+house|history|book|novel|archive)\b", blob_l):
      return list(OWLS_SITUATIONAL_SCENES["HOSTEL_CALCUTTA_LORE"])
    if re.search(r"\b(weekend|escape|purulia|ferry|trip|route\s+map)\b", blob_l):
      return list(OWLS_SITUATIONAL_SCENES["HOSTEL_WEEKEND_PLAN"])
    return list(OWLS_SITUATIONAL_SCENES["HOSTEL_NOSTALGIA"])

  # --- 3. MORNING RISER & QUICK EVENING BITES (NEWS + SOCIO-ECONOMIC + SPECIALS) ---
  if aid == 99:
    return list(NEWS_SITUATIONAL_SCENES["SPECIAL_NEWS_OUTRO"])
  if is_true_sports and is_fans_rejoicing:
    return list(NEWS_SITUATIONAL_SCENES["SPECIAL_SPORTS_FANS"])
  if reg_g == "ASTROLOGY":
    return list(NEWS_SITUATIONAL_SCENES["SPECIAL_ASTROLOGY"])
  if reg_g == "WEATHER":
    return list(NEWS_SITUATIONAL_SCENES["SPECIAL_WEATHER_EVENING" if slot_u == "EVENING" else "SPECIAL_WEATHER"])
  if reg_g == "MARKETS":
    return list(NEWS_SITUATIONAL_SCENES["SPECIAL_MARKETS"])
  if reg_g == "BULLION":
    return list(NEWS_SITUATIONAL_SCENES["SPECIAL_BULLION"])
  if reg_g == "CULINARY":
    return list(NEWS_SITUATIONAL_SCENES["SPECIAL_EVENING_DINNER"])
  if reg_g == "WELLNESS" or re.search(r"\b(tomorrow\s+watch|tomorrow'?s\s+watchlist|3-point\s+watchlist)\b", blob_l):
    return list(NEWS_SITUATIONAL_SCENES["SPECIAL_WATCHLIST"])

  # Maritime Crisis, Border/Military, Solemn Tragedies & Socio-Economic Class Documentary Priority on Hard News
  if re.search(r"\b(oil\s+tankers?|strait\s+of\s+hormuz|naval\s+mines?|maritime\s+crisis|cargo\s+ship)\b", blob_l):
    return list(NEWS_SITUATIONAL_SCENES["WORLD_MARITIME_CRISIS"])
  if (
      re.search(r"\b(bunkers?|benapole|border|bsf|bgb|troops|army|military|airstrike|missile|war\b|invasion|shelling|ceasefire)\b", blob_l)
      and not (
          reg_g == "WORLD"
          and re.search(r"\b(dhaka|bangladesh|chattogram|hasina|yunus|awami\s+league|bnp)\b", blob_l)
          and re.search(r"\b(burns?|burning|protest|unrest|riots?|clash\w*|return)\b", blob_l)
      )
  ):
    return list(NEWS_SITUATIONAL_SCENES["INDIA_MILITARY_BORDER"])
  if re.search(r"\b(bus\s+crash|road\s+accident|pile[\s-]up|collision|stampede|building\s+collapse|fire\s+tragedy|lives\s+lost|death\s+toll|dtc\s+bus)\b", blob_l):
    return list(NEWS_SITUATIONAL_SCENES["TRAGEDY_SOLEMN_DOC"])
  if re.search(r"\b(poor|poverty|bpl|below\s+poverty|ews|lig|ebc|sebc|npl|bop|indigent|destitute|impoverished|slum|bustee|jhuggi|daily[\s-]wage|migrant\s+worker|landless|homeless|ration\s+queue|free\s+ration|rickshaw\s+puller|street\s+vendor|hawker|labourer|laborer)\b", blob_l):
    return list(NEWS_SITUATIONAL_SCENES["SOCIO_POOR"])
  if re.search(r"\b(lower\s+middle\s+class|working[\s-]class\s+famil|low[\s-]income|budget[\s-]stretched|lpg\s+subsidy|ration\s+card|pensioner|small\s+shopkeeper|local\s+train\s+commut|bus\s+fare\s+hike|electricity\s+bill\s+shock)\b", blob_l):
    return list(NEWS_SITUATIONAL_SCENES["SOCIO_LOWER_MIDDLE"])
  if re.search(r"\b(upper\s+middle\s+class|apl|hig|hni|uhni|affluent|wealthy|opulent|prosperous|privileged|high[\s-]net[\s-]worth|billionaire|millionaire|luxury\s+hotel|penthouse|supercar|private\s+jet|five[\s-]star|ultra[\s-]rich)\b", blob_l):
    return list(NEWS_SITUATIONAL_SCENES["SOCIO_AFFLUENT"])
  if re.search(r"\b(middle\s+class|salaried\s+class|tax\s+slab|home\s+loan|emi\s+burden|sip\s+investor)\b", blob_l):
    return list(NEWS_SITUATIONAL_SCENES["SOCIO_MIDDLE"])

  if reg_g == "WORLD":
    if re.search(r"\b(diaspora|recogniz\w*\s+indian|indian[\s-]american|house\s+recogni|congress\s+honor|indian\s+origin)\b", blob_l):
      return list(NEWS_SITUATIONAL_SCENES["WORLD_DIASPORA"])
    if re.search(r"\b(bangladesh|dhaka|chattogram|chittagong|sylhet|rajshahi|khulna|hasina|yunus|awami\s+league|bnp)\b", blob_l):
      return list(NEWS_SITUATIONAL_SCENES["WORLD_BANGLADESH"])
    return list(NEWS_SITUATIONAL_SCENES["WORLD_FOREIGN_LOCAL"])

  if (
      reg_g not in SPECIAL_REGIONS_CARD
      and re.search(r"\b(indigo\s+(?:airlines?|flight|flights|pilot|engine|jet|plane|crew|delay|cancel)|air\s+india|boeing|airbus|aviation|flights?\s+cancel|flight\s+disrupt|airline|airport|railway\s+(?:delay|disrupt|cancel|strike)|train\s+(?:delay|cancel|disrupt))\b", blob_l)
      and not re.search(r"\b(stone[\s-]?pelt\w*|vandal\w*|fine|penalty|arrest\w*|accused)\b", blob_l)
  ):
    return list(NEWS_SITUATIONAL_SCENES["INDIA_AVIATION_TRAVEL"])
  if re.search(r"\b(supreme\s+court|high\s+court|parliament|verdict|bill\s+passed|court\s+order|legal)\b", blob_l):
    return list(NEWS_SITUATIONAL_SCENES["INDIA_COURT_LEGAL"])
  if re.search(r"\b(chatgpt|openai|ai\s+market|data\s+risk|corporate|startup|it\s+sector|digital\s+fraud|digital\s+scam|upi|rbi|bank|banking|ipo|tariff|economy|software|office|finance|telecom)\b", blob_l):
    return list(NEWS_SITUATIONAL_SCENES["INDIA_TECH_UPI_CORP"])
  explicit_non_bengal_state = _detect_regional_pool_key(blob_l, reg_g)
  if reg_g != "WEST_BENGAL" and explicit_non_bengal_state in (
      "MP_CENTRAL", "WEST_INDIA", "MAHARASHTRA_GOA", "SOUTH_INDIA", "NORTH_INDIA", "PUNJAB_HILLS", "NORTHEAST_INDIA"
  ):
    return list(NEWS_SITUATIONAL_SCENES["INDIA_REGIONAL_STATE"])
  if re.search(r"\b(medical\s+college|mbbs|hospital|office|campus|university|teacher|doctor|civic\s+desk)\b", blob_l):
    return list(NEWS_SITUATIONAL_SCENES["WB_OFFICE_MEDICAL"])
  return list(NEWS_SITUATIONAL_SCENES["WB_CIVIC_METRO"])


# =============================================================================
# AUTO-MATCHED 5-LEVEL VISUAL QUALITY & DEPTH-OF-FIELD SYSTEM
# =============================================================================
IMAGE_QUALITY_LEVELS: dict[str, dict[str, str]] = {
    "RAW_CANDID": {
        "inline_tag": "with ultra-crisp natural candid room clarity and sharp optical detail",
        "style_directive": (
            "CRISP CANDID REALISM (Level 1): sharp high-definition everyday indoor candid photography, bright even warm frontal face lighting, "
            "clear natural skin texture, crisp hands and eyes, and balanced depth of field keeping lived-in room surfaces and unmarked props sharp"
        ),
        "tail": (
            "Ultra-crisp candid photography, subjects centered with generous uncluttered top headroom, "
            "bright even frontal light, sharp eyes and natural hands, clean unmarked surfaces."
        ),
    },
    "NATURAL_LIFESTYLE": {
        "inline_tag": "with crisp natural-light lifestyle clarity and balanced environmental depth",
        "style_directive": (
            "CRISP NATURAL-LIGHT LIFESTYLE (Level 2): bright balanced frontal window or outdoor daylight, sharp true-to-life luminous skin texture and fabric weave, "
            "and moderate depth of field so balconies, kitchen ingredients, landmarks, and rooms stay cleanly readable"
        ),
        "tail": (
            "Crisp natural-light lifestyle photography, subjects centered with generous uncluttered top headroom, "
            "bright frontal daylight and warm rim-light, sharp focus on faces and fabric texture."
        ),
    },
    "GLOSSY_EDITORIAL": {
        "inline_tag": "with high-definition full-figure editorial clarity and creamy selective background blur",
        "style_directive": (
            "HIGH-DEFINITION FULL-FIGURE CLARITY (Level 3): crisp fine-detail full-figure editorial photography stepped back so head through chest, torso, and hips stay fully visible, "
            "bright sculpted frontal key and warm rim lighting, vivid natural color separation, sharp fabric and jewellery sparkle, and creamy selective background blur"
        ),
        "tail": (
            "High-definition full-figure editorial photography stepped back with subjects centered from head past chest and waist below tall uncluttered top headroom, "
            "bright sculpted frontal key-light, sharp luminous skin and fabric detail against creamy bokeh."
        ),
    },
    "GRITTY_DOCUMENTARY": {
        "inline_tag": "with sharp unstaged street-documentary realism and wide environmental focus",
        "style_directive": (
            "SHARP STREET DOCUMENTARY (Level 4): authentic unbiased ground-level unstaged street and civic realism, natural outdoor daylight, "
            "unretouched authentic faces and everyday cotton textures, and wide environmental sharpness so streets, crowds, buildings, and news context stay crisp"
        ),
        "tail": (
            "Sharp ground-level documentary photography, subjects centered with generous uncluttered upper sky or architecture headroom, "
            "natural frontal outdoor light, crisp unretouched detail and deep environmental focus."
        ),
    },
    "MOODY_CINEMATIC": {
        "inline_tag": "with crisp atmospheric cinema-still lighting and rich shadow depth",
        "style_directive": (
            "MOODY CINEMATIC FILM STILL (Level 5): high-contrast razor-sharp cinema-grade still frame, bright warm frontal lamp fill paired with fairy lights, "
            "twilight blue-hour or stadium floodlight rim-glow, vivid color separation, and clean depth separation with soft bokeh"
        ),
        "tail": (
            "Razor-sharp atmospheric cinematic still photography, subjects centered with generous uncluttered top headroom, "
            "bright warm frontal face fill paired with cool rim-light and rich depth."
        ),
    },
}


def _pick_image_quality_level(
    slot_raw: str,
    reg_g: str,
    blob_l: str,
    aid: int,
    has_named_subject: bool = False,
) -> tuple[str, dict[str, str]]:
  """Auto-selects the ideal visual quality & depth-of-field level for each specific scene."""
  slot_u = (slot_raw or "MORNING").upper()

  # 1. Hard-News Documentary Overrides (maximum environmental detail, zero glossy studio blur)
  if re.search(
      r"\b(bus\s+crash|road\s+accident|pile[\s-]up|collision|stampede|building\s+collapse|fire\s+tragedy|lives\s+lost|death\s+toll|"
      r"poor|poverty|bpl|below\s+poverty|ews|lig|ebc|sebc|npl|bop|indigent|destitute|impoverished|slum|bustee|jhuggi|daily[\s-]wage|migrant\s+worker|ration\s+queue|free\s+ration|rickshaw\s+puller|"
      r"lower\s+middle\s+class|working[\s-]class|lpg\s+subsidy|electricity\s+bill\s+shock|coal\s+miners?|workers?\s+trapped|"
      r"bunkers?|border|bsf|bgb|troops|army|military|airstrike|missile|shelling|protest|rally)\b",
      blob_l,
  ):
    return "GRITTY_DOCUMENTARY", IMAGE_QUALITY_LEVELS["GRITTY_DOCUMENTARY"]

  if has_named_subject and reg_g not in SPECIAL_REGIONS_CARD and not re.search(r"\b(actress|actor|bollywood|film|movie|fashion|gala)\b", blob_l):
    return "GRITTY_DOCUMENTARY", IMAGE_QUALITY_LEVELS["GRITTY_DOCUMENTARY"]

  # 2. Owl's Box (Raw Candid for everyday hostel nights; Moody Cinematic for horror/anime/space/astrology/mist)
  if slot_u == "OWLS_BOX":
    if reg_g in ("ANIME", "ASTROLOGY", "WEATHER") or re.search(
        r"\b(horror|ghost|thriller|haunt|suspense|litrpg|cultivation|space|isro|black\s+hole|cosmos|calcutta|heritage|lore)\b",
        blob_l,
    ):
      return "MOODY_CINEMATIC", IMAGE_QUALITY_LEVELS["MOODY_CINEMATIC"]
    return "RAW_CANDID", IMAGE_QUALITY_LEVELS["RAW_CANDID"]

  # 3. Pink Bulletin (Raw Candid for intimate home/bath/pet/bed; Glossy Editorial for Fashion & Global; Moody for dusk wind-down; Natural Lifestyle for kitchen/gym/selfie/career)
  if slot_u == "PINK_BULLETIN":
    if reg_g == "FASHION" or (reg_g == "BEAUTY_GLOBAL" and not re.search(r"\b(kolkata\s+swap|kitchen\s+swap|tok\s+doi|pantry\s+swap)\b", blob_l)):
      return "GLOSSY_EDITORIAL", IMAGE_QUALITY_LEVELS["GLOSSY_EDITORIAL"]
    if reg_g == "WOMEN_WINS" and re.search(r"\b(gold|jewel|hallmark|diamond)\b", blob_l):
      return "GLOSSY_EDITORIAL", IMAGE_QUALITY_LEVELS["GLOSSY_EDITORIAL"]
    if reg_g == "LADIES_GYM" and re.search(r"\b(stress|burnout|journal|anxiety|sleep|4-7-8|wind[\s-]down)\b", blob_l):
      return "MOODY_CINEMATIC", IMAGE_QUALITY_LEVELS["MOODY_CINEMATIC"]
    if (
        reg_g == "BEAUTY_WEATHER"
        and not re.search(r"\b(kajal|eyeliner|lipstick|makeup|balcony|plant|garden|relationship|rooftop)\b", blob_l)
    ) or re.search(
        r"\b(bath\s+tip|bathing|snan|tel[\s-]makha|hair\s+oil|breast|nipple|period|pms|intimate|dog|puppy|cat|kitten|pet|floor[\s-]cushion|privacy|detox)\b",
        blob_l,
    ):
      return "RAW_CANDID", IMAGE_QUALITY_LEVELS["RAW_CANDID"]
    return "NATURAL_LIFESTYLE", IMAGE_QUALITY_LEVELS["NATURAL_LIFESTYLE"]

  # 4. Morning Riser & Quick Evening Bites (News + Specials)
  if reg_g in ("BULLION", "MARKETS") or re.search(r"\b(upper\s+middle\s+class|apl|hig|hni|uhni|affluent|wealthy|opulent|prosperous|privileged|high[\s-]net[\s-]worth|billionaire|millionaire|luxury|penthouse|five[\s-]star)\b", blob_l):
    return "GLOSSY_EDITORIAL", IMAGE_QUALITY_LEVELS["GLOSSY_EDITORIAL"]
  if reg_g in ("ASTROLOGY", "WELLNESS", "SPORTS_OTT") or re.search(
      r"\b(oil\s+tankers?|strait\s+of\s+hormuz|tomorrow\s+watch|watchlist|floodlit|stadium|night\s+match)\b",
      blob_l,
  ):
    return "MOODY_CINEMATIC", IMAGE_QUALITY_LEVELS["MOODY_CINEMATIC"]
  if reg_g == "INDIA" and not re.search(r"\b(tech|ai|upi|scam|bank|corporate|indigo|air\s+india|aviation|airport|flight|middle\s+class|tax\s+slab)\b", blob_l):
    return "GRITTY_DOCUMENTARY", IMAGE_QUALITY_LEVELS["GRITTY_DOCUMENTARY"]
  return "NATURAL_LIFESTYLE", IMAGE_QUALITY_LEVELS["NATURAL_LIFESTYLE"]


# =============================================================================
# THEMATIC HUMAN EXPERIENCE LENS (IMAGE IS THE NEWS + PURPOSEFUL SENSUALITY)
# =============================================================================
HUMAN_EXPERIENCE_THEMES: dict[str, dict[str, str]] = {
    "VULNERABILITY": {
        "narrative_goal": "The image itself embodies raw human fragility, private honesty, and quiet need for care without a single word of text.",
        "sensuality_direction": (
            "Use unguarded physical candor—bare shoulders hunched slightly inward, damp clinging cotton or a slipping home-nighty neckline, "
            "visible skin texture, dry patches, soft unposed thighs, and intimate warm shadow—to evoke genuine human vulnerability, exhaustion, "
            "or tender sisterly trust rather than glossy posing."
        ),
        "fallback_shift": "If stepping down for filters, preserve the exact raw vulnerability through close tactile light on bare collarbones, damp wisps of hair, and an unguarded intimate glance.",
    },
    "POWER": {
        "narrative_goal": "The image itself radiates agency, authority, triumph, and command over the exact event or milestone.",
        "sensuality_direction": (
            "Use bold, unapologetic sensuality as strength and self-possession—sculpted collarbones, commanding posture, plunging open tailoring "
            "or low-draped silk over bare skin, lifted chin, steady direct gaze, and sharp rim-lighting that turns physical presence into authority."
        ),
        "fallback_shift": "If stepping down for filters, preserve commanding presence through sharp tailored lines, sculpted shoulder rim-light, and an unshakeable victorious gaze.",
    },
    "BEAUTY": {
        "narrative_goal": "The image itself immerses the viewer in tactile sensory richness, cultural craft, and living everyday beauty.",
        "sensuality_direction": (
            "Use luminous sensory intimacy—golden sunlight filtering through gossamer handloom mulmul or sheer white cotton, water droplets beading "
            "on wet bare skin, glistening hair oil, bare back tie-strings, and unhurried physical grace—to celebrate human beauty and bodily warmth."
        ),
        "fallback_shift": "If stepping down for filters, preserve sensory allure through sunlit fabric translucency, glistening skin highlights, bare collarbones, and lyrical framing.",
    },
    "TENSION": {
        "narrative_goal": "The image itself freezes the exact split-second of urgency, alarm, heat, suspense, or collision so the viewer feels the stakes immediately.",
        "sensuality_direction": (
            "Use visceral bodily presence under pressure—sweat-sheened collarbones, clinging thin fabric in urgent motion, wide alarmed eyes, "
            "tense lifted shoulders, sharp chiaroscuro shadows, and cramped proximity—so physical exposure heightens heat, panic, suspense, or rivalry."
        ),
        "fallback_shift": "If stepping down for filters, preserve visceral tension through dramatic shadows, urgent kinetic motion, damp sweat sheen, and tight emotional framing.",
    },
    "MORTALITY": {
        "narrative_goal": "The image itself conveys stark human finitude, grief, survival, and real-world gravity with complete documentary honesty.",
        "sensuality_direction": (
            "Zero eroticization or studio polish—use stark, unvarnished physical reality (weathered skin, tear-rimmed eyes, dust-stained worn cotton, "
            "protective arms gripping a child, smoke, harsh overcast light, and bare human fragility) to confront mortality, loss, and survival."
        ),
        "fallback_shift": "If stepping down for filters, soften only graphic disaster elements while keeping the stark human grief, quiet vigil mood, and weathered documentary truth intact.",
    },
}


def _pick_human_experience_theme(
    slot_raw: str,
    reg_g: str,
    blob_l: str,
    staging_pattern: str = "",
) -> tuple[str, dict[str, str]]:
  """Maps every news story or segment to the exact human experience its imagery & physicality must evoke."""
  # 1. MORTALITY: tragedies, disasters, deaths, obituaries, severe destitution, war casualties
  if staging_pattern == "TRAGEDY_SOLEMN_DOC" or re.search(
      r"\b(bus\s+crash|road\s+accident|pile[\s-]up|collision|stampede|building\s+collapse|fire\s+tragedy|lives\s+lost|death\s+toll|"
      r"passes?\s+away|passed\s+away|obituary|funeral|mourns?|coal\s+miners?|workers?\s+trapped|starv|destitute|homeless|casualties|bodies)\b",
      blob_l,
  ):
    return "MORTALITY", HUMAN_EXPERIENCE_THEMES["MORTALITY"]

  # 2. TENSION: blasts, crimes/arrests/harassment, banking outages, mobs/crowds, cyber scams, travel chaos, horror/thrillers, borders, storms, price shocks, sports rivalries
  if staging_pattern in (
      "EMERGENCY_BLAST_ESCAPE", "CROWD_MOB_FOREGROUND_FOCUS", "CYBER_SCAM_ALERT_REACTION", "TRAVEL_DISRUPTION_STRANDED"
  ) or re.search(
      r"\b(bomb|blast|explosion|fire|mob\b|park\s+street|stranded|protest|rally|agitation|scam|fraud|otp|fake\s+apk|hack|"
      r"harassment|assault|molest\w*|rape|arrest\w*|custody|crime|police|security\s+audit|vetting|scandal|summon\w*|cbi\b|"
      r"outage|system\s+failure|server\s+(?:crash|instability)|locked\s+out|failed\s+payment|"
      r"horror|ghost|thriller|suspense|haunt|border|bsf|missile|airstrike|war\b|cyclone|flood|waterlogging|storm|"
      r"crash|bleeds|panic|clash|derby|drs|var\b|electricity\s+bill\s+shock|lpg\s+hike|inflation)\b",
      blob_l,
  ):
    return "TENSION", HUMAN_EXPERIENCE_THEMES["TENSION"]

  # 3. VULNERABILITY: skin/body issues, intimate/cycle care, remedies, burnout, heartbreak, poverty/budget squeeze, quiet confession
  if staging_pattern in ("SKIN_ISSUE_CONCERN_AND_REMEDY",) or reg_g in ("REMEDY",) or re.search(
      r"\b(skin\s+issue|dry\s+patch|chafing|rash|acne|pimple|stretch\s+mark|postpartum|cracked\s+heel|hair\s+fall|dandruff|"
      r"breast|nipple|period|menstrual|cycle|pms|intimate|uti|pelvic|stress|burnout|anxiety|journal|breakup|in[\s-]law|"
      r"poor|poverty|bpl|ration\s+queue|lower\s+middle\s+class|budget[\s-]stretched|lonely|sleep|insomnia|exhaust)\b",
      blob_l,
  ):
    return "VULNERABILITY", HUMAN_EXPERIENCE_THEMES["VULNERABILITY"]

  # 4. POWER: career, markets, bullion/gold, legal verdicts, sports triumphs/centuries, women wins, affluent/corporate milestones
  if staging_pattern in ("SPORTS_LEGEND_WITH_LADY_FANS_BG", "FINANCE_BULLION_PRICE_REACTION") or reg_g in (
      "WOMEN_WINS", "MARKETS", "BULLION", "LADIES_GYM", "COMEBACK"
  ) or re.search(
      r"\b(century|hundred|trophy|gold\s+medal|win|won|victory|triumph|supreme\s+court|verdict|parliament|summit|"
      r"diaspora|founder|entrepreneur|salary|interview|career|rights|safety|billionaire|affluent|luxury|penthouse|rally|surge)\b",
      blob_l,
  ):
    return "POWER", HUMAN_EXPERIENCE_THEMES["POWER"]

  # 5. BEAUTY: bathing rituals, skincare glow, fashion, global beauty, culinary craft, selfies, travel, astrology, cozy cinema/nostalgia
  return "BEAUTY", HUMAN_EXPERIENCE_THEMES["BEAUTY"]


_UI_CHIP_NOISE_RE = re.compile(
    r"^(?:high\s+protein|low\s+prep|low\s+cost|high\s+fiber|quick\s+prep|easy\s+prep|modify|acidity|"
    r"watchlist|3[\s-]point\s+watchlist|live\s+update|again|buy|avoid|legal\s+review|bengal\s+debate|"
    r"must\s+watch|skip\s+it|special|trending|breaking|mandatory|status\s+ongoing|top\s+story|"
    r"a:\s*.*|b:\s*.*)$",
    re.I,
)


def _clean_visual_phrase(val: str) -> str:
  """Strips UI labels, scores, emoticons, raw numbers & card badge chips so saved keywords read like natural visual prose."""
  s = re.sub(r"^\s*[A-Z][A-Z0-9\s/_-]{1,18}:\s*", "", str(val or ""))
  s = re.sub(r"(?::P|:D|:\)|:/|\?!|[!?]+)", "", s)
  s = re.sub(r"\b\d+(?:\.\d+)?\s*/\s*10\b", "", s)
  s = re.sub(r"[₹$€£]\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:lakh|crore|k|bn|m|g|kg|10g))?", "", s, flags=re.I)
  s = re.sub(r"\b\d+(?:\.\d+)?\s*%\b", "", s)
  s = re.sub(r"[|()\[\]\"'`]+", " ", s)
  s = re.sub(r"\s+", " ", s).strip(" ,.;:-–—")
  # Drop raw numeric stat sentences (e.g. 'Dum Dum & Salt Lake touch 16.6°C', 'silver surged to 1,65,000 rupees')
  if re.search(r"\b\d+(?:\.\d+)?\s*°\s*[CF]\b|\b\d{1,2},\d{2},\d{3}\b|\brupees\b", s, re.I):
    return ""
  if len(s) < 3 or re.fullmatch(r"[\d\s.,/+-]+", s) or _UI_CHIP_NOISE_RE.match(s):
    return ""
  # Normalize ALL-CAPS card chips into natural lowercase prose so Flux never reads shouted UI labels
  if s.isupper() and len(s) >= 5:
    s = s.lower()
  return s


def _format_visual_phrase(kws: list[str], fallback: str = "", limit: int = 4) -> str:
  """Joins cleaned visual keywords into smooth English prose ('a, b, and c')."""
  items = [k for k in kws[:limit] if k]
  if not items:
    return _clean_visual_phrase(fallback) or str(fallback or "the featured topic").strip()
  if len(items) == 1:
    return items[0]
  if len(items) == 2:
    return f"{items[0]} and {items[1]}"
  return f"{', '.join(items[:-1])}, and {items[-1]}"


def _collect_pre_step4_title_and_keywords(
    g_info: dict,
    pkg_story: dict | None = None,
    d_story: dict | None = None,
    c_spec: dict | None = None,
    rep_beat: dict | None = None,
) -> tuple[str, list[str]]:
  """Reads already-saved title & visual keywords directly from Steps 1, 2, 3, and 3b JSON files."""
  pkg_s = pkg_story or {}
  dos_s = d_story or {}
  dos_b = dos_s.get("studied_research_brief") if isinstance(dos_s.get("studied_research_brief"), dict) else {}
  cs = c_spec or {}
  rb = rep_beat or {}

  title = ""
  for cand in (
      rb.get("locked_title"),
      rb.get("screen_headline"),
      pkg_s.get("title"),
      pkg_s.get("headline"),
      pkg_s.get("story_title"),
      dos_s.get("title"),
      dos_s.get("headline"),
      dos_s.get("topic"),
      cs.get("title"),
      cs.get("headline"),
      (g_info.get("headlines") or [""])[0],
      g_info.get("category"),
  ):
    c_str = re.sub(r"\s+", " ", str(cand or "")).strip(" \"'`")
    if c_str:
      title = c_str
      break

  kws: list[str] = []
  seen: set[str] = set()

  def _push(val):
    if isinstance(val, (list, tuple)):
      for x in val:
        _push(x)
      return
    s = _clean_visual_phrase(str(val or ""))
    if not s:
      return
    sl = s.lower()
    if sl not in seen and not any(sl in ex or ex in sl for ex in seen if len(sl) >= 5 and len(ex) >= 5):
      seen.add(sl)
      kws.append(s)

  # Prioritize concrete full subjects & factual takeaways over 1-word highlight chips or nutrition badge pills
  for src_val in (
      rb.get("primary_subject"),
      pkg_s.get("category_slug"),
      rb.get("card_takeaways"),
      cs.get("visual_cues"),
      cs.get("visual_keywords"),
      dos_b.get("key_entities"),
      dos_s.get("entities"),
      pkg_s.get("keywords"),
      dos_s.get("keywords"),
      dos_s.get("search_keywords"),
      rb.get("screen_bullets"),
      rb.get("hero_stat"),
      g_info.get("details", [])[:4],
  ):
    _push(src_val)

  return title or "LIVE UPDATE", kws[:10]


def _weave_story_into_scene(scene_txt: str, kw_phrase: str, dyn_staging: dict, theme_key: str = "BEAUTY") -> str:
  """Leads with the live news event (so the image IS the news) while keeping the exact 3-tier physicality & emotional lens."""
  s = str(scene_txt or "").strip(" .")
  if kw_phrase:
    replacements = (
        (r"\bthe exact (?:steaming )?(?:featured|named) (?:20-minute dinner |midnight )?dish\b", f"steaming {kw_phrase}"),
        (r"\bthe exact featured color pairing\b", f"the {kw_phrase} color pairing"),
        (r"\bthe exact featured home move\b", f"the {kw_phrase} move"),
        (r"\bthe exact featured bedtime reset\b", f"the {kw_phrase} bedtime reset"),
        (r"\bthe exact featured (?:beauty )?treatment\b", kw_phrase),
        (r"\bthe featured (?:soap, scrub, or herbal ubtan|bath product)\b", kw_phrase),
        (r"\b(?:the exact )?local (?:story|news) props?\b", f"real-world props of {kw_phrase}"),
    )
    for pat, rep in replacements:
      s = re.sub(pat, rep, s, flags=re.I)

  clause = str(dyn_staging.get("prompt_clause") or "").strip(" .")
  theme_mood = {
      "VULNERABILITY": "evoking raw private vulnerability and quiet human honesty",
      "POWER": "radiating unapologetic presence, agency, and quiet power",
      "BEAUTY": "celebrating tactile warmth, sunlit texture, and living beauty",
      "TENSION": "charged with urgent physical tension and high-stakes immediacy",
      "MORTALITY": "grounded in stark unvarnished human fragility and solemn gravity",
  }.get(theme_key, "")

  if not clause:
    return f"{s}, {theme_mood}" if theme_mood else s

  if dyn_staging.get("override_backdrop"):
    # Keep ONLY the 3-tier wardrobe clause so old indoor/static actions (desk, umbrella, phone) never conflict with blasts/mobs/airports
    m_wear = re.search(r"\b((?:Wearing|Dressed\s+in|Wrapped\s+in)\s+.+)$", s)
    if m_wear:
      return f"{clause}. {m_wear.group(1)}, {theme_mood}" if theme_mood else f"{clause}. {m_wear.group(1)}"
    return f"{clause}, {theme_mood}" if theme_mood else clause

  # Lead with the news action on hard-news / sports / tension / mortality beats so FLUX front-loads the story itself
  if theme_key in ("TENSION", "MORTALITY") or dyn_staging.get("staging_pattern") in ("SPORTS_LEGEND_WITH_LADY_FANS_BG", "DYNAMIC_NEWS_ANCHOR"):
    return f"{clause}. {s}, {theme_mood}" if theme_mood else f"{clause}. {s}"

  return f"{s}. {clause}, {theme_mood}" if theme_mood else f"{s}. {clause}"


def _build_dynamic_story_staging(
    slot_raw: str,
    reg_g: str,
    blob_l: str,
    clean_title: str,
    kw_list: list[str],
    has_named_subject: bool = False,
    has_named_athlete: bool = False,
    is_true_sports: bool = False,
) -> dict:
  """
  Weaves pre-Step-4 titles and keywords into natural Foreground + Background photographic prose
  (zero quoted headlines, zero parenthetical meta-labels).
  """
  kw_phrase = _format_visual_phrase(kw_list, fallback=clean_title, limit=4)
  topic_phrase = _clean_visual_phrase(clean_title) or kw_phrase

  # 1. BOMB BLAST / EXPLOSION / FIRE / ARSON / VIOLENT UNREST -> Unnamed stories ONLY (never override named figures!)
  if (not has_named_subject) and reg_g not in SPECIAL_REGIONS_CARD and (
      re.search(r"\b(bomb\s+blast|bomb|explosion|exploded|blast\b|terror\s+attack|gas\s+blast|cylinder\s+blast|massive\s+fire|inferno|blaze|arson)\b", blob_l)
      or re.search(r"\b(burns?\s+again|burning\s+in\s+(?:protest|unrest|riots?)|torched|riots?|violent\s+clash\w*|mob\s+violence|street\s+unrest)\b", blob_l)
  ):
    return {
        "staging_pattern": "EMERGENCY_BLAST_ESCAPE",
        "override_backdrop": True,
        "quality_override": "GRITTY_DOCUMENTARY",
        "kw_phrase": kw_phrase,
        "foreground_focus": (
            "In the immediate foreground, the local girl runs urgently forward away from the scene toward the camera, "
            "her eyes wide with genuine shock and alarm, hair flying in motion as she glances anxiously back over her shoulder"
        ),
        "background_layer": (
            f"Behind her down the street linked to {kw_phrase}, a dramatic fiery orange blast flash, billowing dark smoke plume, "
            "drifting dust, scattered street commotion, and flashing emergency lights fill the background"
        ),
        "prompt_clause": (
            "Wide three-quarter urgent street-level candid photograph with generous uncluttered smoky-sky headroom, "
            "where she runs urgently forward away from danger toward the camera with a shocked, alarmed glance back over her shoulder "
            f"while a fiery orange blast glow, billowing dark smoke plume, drifting dust, and emergency lights erupt across {kw_phrase} behind her"
        ),
    }

  # 2. FESTIVE MOB / CROWD / PARK STREET CHRISTMAS / PUJA / STAMPEDE / STRANDED JAM -> Unnamed stories ONLY (never override named figures!)
  if (not has_named_subject) and (reg_g not in SPECIAL_REGIONS_CARD or reg_g in ("TRAVEL", "WEATHER")) and re.search(
      r"\b(mob\b|park\s+street|christmas\s+(?:crowd|eve|rush|night|celebrat)|new\s+year\s+(?:eve|crowd|rush)|"
      r"pandal\s+crowd|durga\s+puja\s+crowd|huge\s+crowd|massive\s+crowd|packed\s+crowd|crowd\s+surge|stranded\s+(?:people|commuters|passengers|crowd)|"
      r"overcrowded|jam[\s-]packed|human\s+sea|protest\s+march|agitation|roadblock|chakka\s+jam)\b",
      blob_l,
  ):
    is_festive_crowd = bool(re.search(r"\b(park\s+street|christmas|xmas|new\s+year|puja|pandal|carnival|festival|fairy\s+lights|concert)\b", blob_l))
    bg_env = (
        f"plenty of people packed shoulder-to-shoulder and stranded across {kw_phrase} beneath dazzling overhead festive fairy-light arches, "
        "glowing colonial facades, and warm bokeh night lights"
        if is_festive_crowd
        else f"plenty of everyday people and stranded commuters packed densely across {kw_phrase} amid stalled vehicles and restless street commotion"
    )
    return {
        "staging_pattern": "CROWD_MOB_FOREGROUND_FOCUS",
        "override_backdrop": True,
        "quality_override": "MOODY_CINEMATIC" if is_festive_crowd else "GRITTY_DOCUMENTARY",
        "kw_phrase": kw_phrase,
        "foreground_focus": (
            "Camera locks crisp foreground focus onto the relatable fair, cute-looking, healthy local girl standing right in front amidst the standstill, "
            "reacting expressively with mildly overwhelmed eyes as she checks her phone or adjusts her shoulder drape"
        ),
        "background_layer": f"Stretching across the entire midground and background behind her are {bg_env}",
        "prompt_clause": (
            "Wide three-quarter atmospheric street photograph with generous uncluttered upper night-light headroom, "
            "locking sharp foreground focus onto the relatable girl reacting expressively amidst the standstill "
            f"while {bg_env} fill the background behind her"
        ),
    }

  # 3. NAMED SPORTS LEGEND / CENTURY / WICKET / GOAL (explicit gender lock so women's cricket never renders a bearded male!)
  if is_true_sports and (has_named_athlete or re.search(r"\b(century|hundred|50th|ton\b|hat[\s-]trick|wicket|match[\s-]winning|final\s+win|trophy|gold\s+medal)\b", blob_l)):
    is_women_sport = bool(re.search(r"\b(women'?s|ind-w|sa-w|aus-w|eng-w|wpl|mandhana|harmanpreet|smriti|jemimah|shafali|deepti|richa|bhavika|wolvaardt|sune\s+luus|sindhu)\b", blob_l))
    sp_pron = "her" if is_women_sport else "his"
    gender_subject_prefix = "an athletic Indian female cricketer (long dark hair in a ponytail, clean feminine face, official women's team match jersey) representing " if is_women_sport else ""
    action_cue = (
        f"raising {sp_pron} willow cricket bat and helmet skyward with a fierce triumphant roar on the lush green pitch"
        if re.search(r"\b(century|hundred|ton\b|bat|runs|odi|test|t20|ipl|wpl|kohli|virat|rohit|shubman|gill|mandhana|harmanpreet)\b", blob_l)
        else "celebrating passionately mid-action on the floodlit field with clenched fist and electrifying intensity"
    )
    return {
        "staging_pattern": "SPORTS_LEGEND_WITH_LADY_FANS_BG",
        "override_backdrop": False,
        "quality_override": "MOODY_CINEMATIC",
        "kw_phrase": kw_phrase,
        "foreground_focus": f"Razor-sharp hero foreground focus on {gender_subject_prefix}{kw_phrase} in authentic official match kit {action_cue}",
        "background_layer": (
            "Directly behind in the packed floodlit stadium stands, ecstatic fair, cute-looking, healthy 20-22-year-old lady fans wearing team-color jerseys "
            "and subtle cheek paint cheer wildly with raised hands and radiant smiles"
        ),
        "prompt_clause": (
            f"Razor-sharp hero foreground focus captures {gender_subject_prefix}{kw_phrase} {action_cue}, "
            "while packed floodlit stadium stands directly behind show ecstatic fair cute-looking lady fans in team-color jerseys cheering wildly with raised hands"
        ),
    }

  # 4. BATH PRODUCTS / SHOWER / BODY WASH / SCRUB / SOAP / UBTAN -> Actively applying them in steamy bath
  if re.search(
      r"\b(bath\s+product|bath\s+tip|bath\s+ritual|bath\s+routine|bathing|bathe|snan|oil\s+bath|herbal\s+bath|"
      r"body\s+wash|shower\s+gel|body\s+scrub|exfoliat|loofah|soap\s+bar|bath\s+salt|shower\s+(?:tip|routine|hack|care)|ubtan\s+bath)\b",
      blob_l,
  ):
    return {
        "staging_pattern": "BATH_PRODUCT_ACTIVE_APPLICATION",
        "override_backdrop": False,
        "quality_override": "RAW_CANDID",
        "kw_phrase": kw_phrase,
        "foreground_focus": (
            f"She is actively applying {kw_phrase} directly onto her glistening wet shoulders, collarbones, and arms "
            "with visible creamy lather or scrub texture under warm water droplets and rising sunlit steam"
        ),
        "background_layer": f"Matching unmarked soap bar, body-wash bottle, terracotta bowl, and loofah for {kw_phrase} rest naturally on the wet tiled ledge beside her",
        "prompt_clause": (
            f"She actively lathers and applies {kw_phrase} with visible creamy foam or herbal scrub onto her glistening wet shoulders and arms "
            "under warm water droplets and rising steam, with the matching bath bottle, soap bar, or bowl resting right beside her"
        ),
    }

  # 5. SKIN / HAIR / BODY ISSUE + REMEDY -> Show visible concern AND actively applying the remedy
  if re.search(
      r"\b(skin\s+issue|skin\s+problem|dry\s+patch|dry\s+skin|chafing|rash|rashes|acne|pimple|breakout|dark\s+spot|"
      r"pigmentation|tanning|sunburn|dark\s+circle|puffy\s+eye|cracked\s+heel|stretch\s+mark|dandruff|hair\s+fall|split\s+end|"
      r"itchy|irritation|redness|blackhead|oily\s+skin|rough\s+elbow|ingrown|scalp\s+itch|chapped\s+lip)\b",
      blob_l,
  ):
    return {
        "staging_pattern": "SKIN_ISSUE_CONCERN_AND_REMEDY",
        "override_backdrop": False,
        "quality_override": "RAW_CANDID",
        "kw_phrase": kw_phrase,
        "foreground_focus": (
            f"With a relatable mildly worried furrow while checking the affected skin or hair concern tied to {topic_phrase}, "
            f"she actively dabs and applies the remedy of {kw_phrase} directly onto that spot with visible paste, oil, or serum texture"
        ),
        "background_layer": f"The matching home-remedy bowl, fresh ingredients, and bottle for {kw_phrase} sit clearly within reach beside her",
        "prompt_clause": (
            f"She shows relatable mild concern inspecting the affected skin or hair area while actively dabbing and applying {kw_phrase} directly onto the spot "
            "with visible paste, oil, or serum texture and the matching ingredient bowl or bottle resting right beside her"
        ),
    }

  # 6. GENERAL SKINCARE / BEAUTY / MAKEUP / GLOBAL BEAUTY RITUAL -> Active application (NEVER hijack Relationships/Pets/Home!)
  _non_beauty_bw = bool(
      reg_g == "BEAUTY_WEATHER"
      and re.search(
          r"\b(relationship|in[\s-]law|breakup|marriage|partner|friend|sisterhood|boundary|boundaries|toxic|red\s+flag|dating|mold\s+in\s+relationship|"
          r"dog|puppy|cat|kitten|pet|animal|stray|plant|balcony|garden|declutter|room\s+makeover|desk\s+makeover|home\s+decor)\b",
          blob_l,
      )
  )
  if (not _non_beauty_bw) and (
      reg_g in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL")
      or re.search(
          r"\b(skincare|face\s+pack|face\s+mask|serum|moisturiz|sunscreen|spf\b|toner|aloe\s+vera|besan|curd\s+pack|turmeric\s+pack|"
          r"lip\s+balm|kajal|eyeliner|alta|mehendi|gua[\s-]sha|rice\s+water|camellia|hair\s+oil|tel[\s-]makha)\b",
          blob_l,
      )
  ):
    return {
        "staging_pattern": "BEAUTY_RITUAL_ACTIVE_APPLICATION",
        "override_backdrop": False,
        "quality_override": "",
        "kw_phrase": kw_phrase,
        "foreground_focus": f"She actively applies {kw_phrase} directly onto her cheeks, lips, neck, or hair with luminous product sheen on her fingertips",
        "background_layer": f"Fresh raw botanical ingredients, clean terracotta bowls, and plain clear unmarked glass vials of {kw_phrase} sit neatly arranged on the sunlit vanity beside her",
        "prompt_clause": f"She actively applies {kw_phrase} onto her glowing skin or hair with visible natural texture while clean terracotta bowls and plain clear unmarked glass vials sit neatly beside her",
    }

  # 7. CYBER FRAUD / UPI SCAM / FAKE APK / BANKING / DATA RISK
  if re.search(r"\b(upi|cyber\s+fraud|digital\s+scam|scam|otp|fake\s+apk|phishing|bank\s+fraud|credit\s+card|data\s+breach|hack|malware|loan\s+app)\b", blob_l):
    return {
        "staging_pattern": "CYBER_SCAM_ALERT_REACTION",
        "override_backdrop": False,
        "quality_override": "",
        "kw_phrase": kw_phrase,
        "foreground_focus": f"With sharp alarmed brows, she holds her glowing smartphone and bank card reacting closely to {kw_phrase}",
        "background_layer": "A lived-in modern workspace, hostel study desk, or urban bank street sits behind with subtle warm alert light",
        "prompt_clause": f"Holding her glowing smartphone and bank card with sharp alarmed furrowed brows, she reacts urgently to {kw_phrase} beside her laptop and desk",
    }

  # 8. AVIATION / RAIL / METRO / HIGHWAY TRAVEL DISRUPTION
  if (
      reg_g not in SPECIAL_REGIONS_CARD
      and re.search(r"\b(indigo\s+(?:airlines?|flight|flights|pilot|engine|jet|plane|crew|delay|cancel)|air\s+india|boeing|airbus|aviation|flight\s+delay|flights?\s+cancel|airline|airport|train\s+(?:delay|cancel|disrupt)|railway\s+(?:delay|disrupt|cancel|strike)|metro\s+disrupt|traffic\s+snarl)\b", blob_l)
      and not re.search(r"\b(stone[\s-]?pelt\w*|vandal\w*|fine|penalty|arrest\w*|accused)\b", blob_l)
  ):
    return {
        "staging_pattern": "TRAVEL_DISRUPTION_STRANDED",
        "override_backdrop": True,
        "quality_override": "NATURAL_LIFESTYLE",
        "kw_phrase": kw_phrase,
        "foreground_focus": (
            f"Camera focuses sharply on the foreground girl checking updates for {kw_phrase} on her smartphone with weary knitted brows, "
            "holding a paper boarding pass beside her cabin trolley"
        ),
        "background_layer": f"Behind her across the concourse and glass windows tied to {kw_phrase}, plenty of stranded travelers wait beside delayed aircraft, trains, or stalled traffic",
        "prompt_clause": (
            "Wide three-quarter sunlit travel concourse candid photograph with tall uncluttered upper glass-ceiling headroom, "
            f"focusing sharply on the foreground girl checking delay updates for {kw_phrase} on her smartphone with weary knitted brows beside her trolley and boarding pass "
            "while plenty of stranded passengers and delayed aircraft or trains fill the background behind her"
        ),
    }

  # 9. WEATHER / CYCLONE / HEAVY RAIN / HEATWAVE / COLD WAVE
  if reg_g == "WEATHER" or re.search(r"\b(cyclone|storm|heavy\s+rain|waterlogging|flood|monsoon|heatwave|scorching|cold\s+wave|dense\s+fog|chill\s+grips|hailstorm)\b", blob_l):
    return {
        "staging_pattern": "LIVE_WEATHER_PHYSICAL_REACTION",
        "override_backdrop": False,
        "quality_override": "",
        "kw_phrase": kw_phrase,
        "foreground_focus": f"She physically feels and reacts to {kw_phrase} with matching umbrella, raindrops, cool mist, or steaming clay tea cup",
        "background_layer": f"The recognizable local sky and city horizon behind vividly display {kw_phrase}",
        "prompt_clause": f"She visibly feels and reacts to {kw_phrase} against the unmistakable local weather sky and atmosphere unfolding behind her",
    }

  # 10. MARKETS / BULLION / INFLATION / PRICE HIKE / BUDGET SQUEEZE
  if reg_g in ("MARKETS", "BULLION") or re.search(r"\b(nifty|sensex|stock\s+market|gold\s+price|silver\s+price|24k|bullion|price\s+hike|inflation|vegetable\s+price|onion|potato|lpg\s+price|electricity\s+bill|tax\s+slab|emi)\b", blob_l):
    return {
        "staging_pattern": "FINANCE_BULLION_PRICE_REACTION",
        "override_backdrop": False,
        "quality_override": "",
        "kw_phrase": kw_phrase,
        "foreground_focus": f"She reacts expressively while directly holding or inspecting jewellery, market charts, utility bills, or household goods linked to {kw_phrase}",
        "background_layer": f"The surrounding mirror vanity, office desk bokeh, or local market backdrop echoes {kw_phrase}",
        "prompt_clause": f"Her expressive glance and hands center directly on tangible items linked to {kw_phrase} inside the grounded setting behind her",
    }

  # 11. CULINARY / SMART EATING / MIDNIGHT KITCHEN
  if reg_g in ("CULINARY", "EATING_HABITS"):
    return {
        "staging_pattern": "CULINARY_ACTIVE_DISH_PREP",
        "override_backdrop": False,
        "quality_override": "",
        "foreground_focus": f"She actively garnishes, serves, or lifts a steaming bite of {kw_phrase} freshly plated right in front of her",
        "background_layer": f"Fresh raw ingredients and everyday spices for {kw_phrase} rest naturally across the kitchen counter or hostel kettle desk",
        "prompt_clause": f"Her hands actively garnish, serve, or lift a steaming bite of freshly prepared {kw_phrase} with raw ingredients and spices visible right beside her",
    }

  # 12. FASHION / COLOR PAIRING / DRAPE / BAZAAR
  if reg_g == "FASHION":
    return {
        "staging_pattern": "FASHION_ACTIVE_DRAPE_TEST",
        "override_backdrop": False,
        "quality_override": "",
        "foreground_focus": f"She actively drapes, pins, or holds up fabrics and colors matching {kw_phrase} right beneath her collarbones",
        "background_layer": f"Open saree shelves, sunlit mirror, or tailor swatches echo {kw_phrase}",
        "prompt_clause": f"She actively styles and tests the exact weave, drape, and shades of {kw_phrase} right against her neckline beside the mirror and swatches",
    }

  # 13. OTT / CINEMA / ANIME / LITRPG / HORROR / BOOKS
  if reg_g in ("OTT", "ANIME"):
    return {
        "staging_pattern": "ENTERTAINMENT_GENRE_REACTION",
        "override_backdrop": False,
        "quality_override": "",
        "kw_phrase": kw_phrase,
        "foreground_focus": "Both 20- and 22-year-old sisters lounge closely around an open glowing laptop screen and a steel bowl of buttered popcorn and spiced muri with animated expressions",
        "background_layer": f"Soft ambient cinema-projector bokeh on the uncluttered wall and warm fairy lights echo the genre mood of {kw_phrase}",
        "prompt_clause": f"Both 20- and 22-year-old sisters huddle around an open glowing laptop screen and a steel bowl of buttered popcorn and spiced muri while warm fairy lights and soft projector glow echo the mood of {kw_phrase}",
    }

  # 14. TRAVEL / WEEKEND ESCAPE
  if reg_g == "TRAVEL":
    return {
        "staging_pattern": "TRAVEL_DESTINATION_IMMERSION",
        "override_backdrop": False,
        "quality_override": "",
        "foreground_focus": f"She enjoys the getaway energy of {kw_phrase} with a canvas daypack, coffee, or camera in hand",
        "background_layer": f"Authentic recognizable scenery of {kw_phrase} stretches naturally behind her",
        "prompt_clause": f"She is warmly immersed right inside the recognizable open-air scenery and getaway vibe of {kw_phrase}",
    }

  # 15. DEFAULT SMART ANCHOR FOR EVERY OTHER NEWS OR SEGMENT BEAT
  return {
      "staging_pattern": "DYNAMIC_NEWS_ANCHOR",
      "override_backdrop": False,
      "quality_override": "",
      "kw_phrase": kw_phrase,
      "foreground_focus": f"Describe concrete physical hand/prop interaction directly depicting {kw_phrase} (NEVER copy this instruction verbatim into Flux!)",
      "background_layer": f"Describe the real-world physical architecture, landmarks, vehicles, or room setting of {topic_phrase} in concrete visual nouns (NEVER copy this instruction verbatim!)",
      "prompt_clause": f"Visibly engaged with real-world objects of {kw_phrase} against the authentic setting of {topic_phrase}",
  }


_FONTS_CHECKED = False


def _ensure_pro_google_fonts(fonts_dir: str):
  """One-time automatic fetch of 2050 broadcast & casual handwritten Google Fonts into assets/fonts/."""
  global _FONTS_CHECKED
  if _FONTS_CHECKED:
    return
  _FONTS_CHECKED = True
  os.makedirs(fonts_dir, exist_ok=True)
  font_specs = [
      ("Manrope-ExtraBold.ttf", "https://fonts.googleapis.com/css2?family=Manrope:wght@800"),
      ("Manrope-Bold.ttf", "https://fonts.googleapis.com/css2?family=Manrope:wght@700"),
      ("DMSans-Bold.ttf", "https://fonts.googleapis.com/css2?family=DM+Sans:wght@700"),
      ("DMSans-Medium.ttf", "https://fonts.googleapis.com/css2?family=DM+Sans:wght@500"),
      ("ShantellSans-SemiBold.ttf", "https://fonts.googleapis.com/css2?family=Shantell+Sans:wght@600"),
      ("Outfit-SemiBold.ttf", "https://fonts.googleapis.com/css2?family=Outfit:wght@600"),
      ("Outfit-Medium.ttf", "https://fonts.googleapis.com/css2?family=Outfit:wght@500"),
      ("Kalam-Bold.ttf", "https://fonts.googleapis.com/css2?family=Kalam:wght@700"),
      ("Montserrat-ExtraBold.ttf", "https://fonts.googleapis.com/css2?family=Montserrat:wght@800"),
      ("Poppins-SemiBold.ttf", "https://fonts.googleapis.com/css2?family=Poppins:wght@600"),
      ("Caveat-SemiBold.ttf", "https://fonts.googleapis.com/css2?family=Caveat:wght@600"),
      ("PlayfairDisplay-BoldItalic.ttf", "https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@1,700"),
  ]
  for fname, css_url in font_specs:
    fpath = os.path.join(fonts_dir, fname)
    if os.path.isfile(fpath) and os.path.getsize(fpath) > 10000:
      continue
    try:
      r_css = _CF_HTTP.get(css_url, headers={"User-Agent": "Mozilla/4.0"}, timeout=(4, 6))
      if r_css.status_code != 200:
        continue
      m = re.search(r"url\((https://fonts\.gstatic\.com/[^)]+\.ttf)\)", r_css.text)
      if m:
        r_ttf = _CF_HTTP.get(m.group(1), timeout=(5, 10))
        ttf_bytes = r_ttf.content if r_ttf.status_code == 200 else b""
        if len(ttf_bytes) > 10000:
          with open(fpath, "wb") as out_f:
            out_f.write(ttf_bytes)
          print(f"[Step 4 | Pro Fonts] Downloaded {fname}", flush=True)
    except Exception:
      continue


_RUPEE_FONT_CACHE: dict[int, object] = {}


def _get_rupee_font(base_font):
  sz = max(12, int(getattr(base_font, "size", 28) or 28))
  if sz not in _RUPEE_FONT_CACHE:
    chosen = base_font
    for p in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\NirmalaB.ttf"):
      if os.path.isfile(p):
        chosen = ImageFont.truetype(p, sz)
        break
    _RUPEE_FONT_CACHE[sz] = chosen
  return _RUPEE_FONT_CACHE[sz]


def _draw_tracked_text(draw: ImageDraw.ImageDraw, pos: tuple[int, int], text: str, font, fill, tracking: float = 2.5):
  """Draws stylish letter-spaced uppercase typography with crisp ₹ fallback on casual fonts."""
  x, y = float(pos[0]), pos[1]
  has_rupee = "₹" in text
  r_font, r_dy = None, 0
  if has_rupee:
    r_font = _get_rupee_font(font)
    bb_ref = draw.textbbox((0, 0), "8", font=font)
    bb_r = draw.textbbox((0, 0), "₹", font=r_font)
    r_dy = bb_ref[3] - bb_r[3]
  for ch in text:
    if ch == "₹" and r_font is not None:
      draw.text((int(round(x)), y + r_dy), ch, font=r_font, fill=fill)
      x += draw.textlength(ch, font=r_font) + tracking
    else:
      draw.text((int(round(x)), y), ch, font=font, fill=fill)
      x += draw.textlength(ch, font=font) + tracking


def _tracked_text_width(draw: ImageDraw.ImageDraw, text: str, font, tracking: float = 2.5) -> int:
  if not text:
    return 0
  r_font = _get_rupee_font(font) if "₹" in text else None
  return int(round(
      sum(draw.textlength(ch, font=(r_font if (ch == "₹" and r_font) else font)) for ch in text)
      + tracking * max(0, len(text) - 1)
  ))


def _draw_centered_pill(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font,
    bg_fill,
    fg_fill,
    radius: int = 12,
    tracking: float = 2.2,
    align_left_pad: int | None = None,
):
  """Draws a rounded pill with exact vertical/horizontal ink centering (fixes PIL top-bearing sag)."""
  x1, y1, x2, y2 = box
  if bg_fill is not None:
    draw.rounded_rectangle([x1, y1, x2, y2], radius=radius, fill=bg_fill)
  bb = draw.textbbox((0, 0), text, font=font)
  glyph_h = bb[3] - bb[1]
  ty = y1 + (y2 - y1 - glyph_h) // 2 - bb[1]
  tw = _tracked_text_width(draw, text, font, tracking=tracking) if tracking > 0 else int(round(draw.textlength(text, font=font)))
  tx = (x1 + align_left_pad) if align_left_pad is not None else (x1 + max(0, (x2 - x1 - tw) // 2))
  if tracking > 0:
    _draw_tracked_text(draw, (tx, ty), text, font, fg_fill, tracking=tracking)
  else:
    draw.text((tx, ty), text, font=font, fill=fg_fill)


def load_font(size: int, bold: bool = True, style: str = "sans"):
  """Clean Editorial Font Stack: Manrope + DM Sans (Pro News) | Shantell Sans + Outfit (Casual Shows)."""
  fonts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
  _ensure_pro_google_fonts(fonts_dir)
  if style in ("news_display", "pro_display"):
    candidates = [
        os.path.join(fonts_dir, "Manrope-ExtraBold.ttf"),
        os.path.join(fonts_dir, "DMSans-Bold.ttf"),
        os.path.join(fonts_dir, "Montserrat-ExtraBold.ttf"),
        r"C:\Windows\Fonts\segoeuib.ttf",
    ]
  elif style == "pro_mono":
    # Clean wide-tracked editorial sans for pills, kickers & labels (zero coding-terminal monospace!)
    candidates = [
        os.path.join(fonts_dir, "Manrope-Bold.ttf"),
        os.path.join(fonts_dir, "DMSans-Bold.ttf"),
        os.path.join(fonts_dir, "Poppins-SemiBold.ttf"),
        r"C:\Windows\Fonts\segoeuib.ttf",
    ]
  elif style in ("casual_hand", "magazine_serif", "podcast_condensed"):
    candidates = [
        os.path.join(fonts_dir, "ShantellSans-SemiBold.ttf"),
        os.path.join(fonts_dir, "Kalam-Bold.ttf"),
        os.path.join(fonts_dir, "Outfit-SemiBold.ttf"),
        r"C:\Windows\Fonts\segoesc.ttf",
    ]
  elif style == "casual_body":
    candidates = [
        os.path.join(fonts_dir, "Outfit-SemiBold.ttf" if bold else "Outfit-Medium.ttf"),
        os.path.join(fonts_dir, "DMSans-Bold.ttf" if bold else "DMSans-Medium.ttf"),
        r"C:\Windows\Fonts\segoeui.ttf",
    ]
  elif style == "typewriter":
    candidates = [
        os.path.join(fonts_dir, "CourierPrime-Regular.ttf"),
        r"C:\Windows\Fonts\courbd.ttf",
        r"C:\Windows\Fonts\cour.ttf",
        r"C:\Windows\Fonts\georgiab.ttf",
    ]
  elif style == "italic_serif":
    candidates = [
        os.path.join(fonts_dir, "PlayfairDisplay-BoldItalic.ttf"),
        r"C:\Windows\Fonts\georgiaz.ttf",
        r"C:\Windows\Fonts\georgiai.ttf",
        os.path.join(fonts_dir, "Caveat-SemiBold.ttf"),
    ]
  elif style == "script":
    candidates = [
        os.path.join(fonts_dir, "Caveat-SemiBold.ttf"),
        r"C:\Windows\Fonts\segoesc.ttf",
    ]
  elif style == "body" or bold:
    candidates = [
        os.path.join(fonts_dir, "DMSans-Bold.ttf"),
        os.path.join(fonts_dir, "Manrope-Bold.ttf"),
        os.path.join(fonts_dir, "Poppins-SemiBold.ttf"),
        r"C:\Windows\Fonts\segoeuib.ttf",
    ]
  else:
    candidates = [
        os.path.join(fonts_dir, "DMSans-Medium.ttf"),
        os.path.join(fonts_dir, "Manrope-Bold.ttf"),
        os.path.join(fonts_dir, "Poppins-SemiBold.ttf"),
        r"C:\Windows\Fonts\segoeui.ttf",
    ]
  for path in candidates:
    if os.path.isfile(path):
      return ImageFont.truetype(path, size)
  return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int, tracking: float = 0.0) -> list[str]:
  words = str(text or "").split()
  lines, curr = [], []
  for w in words:
    test = " ".join(curr + [w])
    tw = _tracked_text_width(draw, test, font, tracking=tracking) if tracking > 0 else draw.textlength(test, font=font)
    if tw <= max_width:
      curr.append(w)
    else:
      if curr:
        lines.append(" ".join(curr))
      curr = [w]
  if curr:
    lines.append(" ".join(curr))
  return lines


def load_cloudflare_accounts() -> list[tuple[str, str]]:
  accounts: list[tuple[str, str]] = []
  seen: set[tuple[str, str]] = set()

  def _add(acc: str, tok: str):
    acc, tok = str(acc or "").strip(), str(tok or "").strip()
    if acc and tok and (acc, tok) not in seen:
      seen.add((acc, tok))
      accounts.append((acc, tok))

  for path in (CREDENTIALS_PATH, os.path.join(os.getcwd(), "api_credentials.json"), PACKAGE_JSON):
    if os.path.isfile(path):
      try:
        with open(path, "r", encoding="utf-8") as f:
          data = json.load(f)
        if isinstance(data.get("cloudflare_accounts"), list):
          for entry in data["cloudflare_accounts"]:
            if isinstance(entry, dict):
              _add(
                  entry.get("account_id") or entry.get("cloudflare_account_id") or entry.get("cf_account_id"),
                  entry.get("api_token") or entry.get("cloudflare_api_token") or entry.get("cf_token"),
              )
        _add(
            data.get("cloudflare_account_id") or data.get("cf_account_id"),
            data.get("cloudflare_api_token") or data.get("cf_token") or data.get("cloudflare_api_key"),
        )
        if accounts:
          break
      except Exception:
        continue

  _add(os.environ.get("CLOUDFLARE_ACCOUNT_ID", ""), os.environ.get("CLOUDFLARE_API_TOKEN", ""))
  return accounts


_GEMINI_CAMERA_MOTIONS = frozenset(("SLOW_ZOOM_IN", "SLOW_ZOOM_OUT", "SLOW_ANGLE_LEFT", "SLOW_ANGLE_RIGHT"))


class ScreenDesignCue(BaseModel):
  composition_archetype: str = Field(
      default="HEADROOM_SKY",
      description=(
          "Exact negative-space blueprint engineered straight into cloudflare_prompt (ALWAYS keep primary subjects inside the central 52% horizontal width so 9:16 crop never slices anyone): "
          "HEADROOM_SKY (subject framed lower at 42%-90% centered horizontally leaving a wide clean 38% ceiling/sky band at the top for headline), "
          "or CENTER_MID_SCENIC (balanced scenic/action frame centered horizontally with open sky & foreground)."
      ),
  )
  camera_motion: str = Field(
      default="AUTO",
      description=(
          "Choose EXACTLY ONE ultra-slow camera movement from Call 2's scene & emotion (never combine movements): "
          "SLOW_ZOOM_IN, SLOW_ZOOM_OUT, SLOW_ANGLE_LEFT (very slow <=5 deg shift left), "
          "or SLOW_ANGLE_RIGHT (very slow <=5 deg shift right)."
      ),
  )
  headroom_pct: int = Field(
      default=36,
      description="Percentage of top vertical frame engineered as clean, face-free headroom/sky/ceiling (28 to 44).",
  )
  crop_v_bias: float = Field(
      default=0.14,
      description="Vertical crop anchor for 9:16 cover crop (0.05-0.18 preserves top headroom; 0.30-0.42 centers mid-frame).",
  )
  crop_h_bias: float = Field(
      default=0.50,
      description="Horizontal crop anchor for 9:16 cover crop (0.50 centered; 0.25-0.42 protects left subjects; 0.58-0.75 protects right subjects).",
  )
  subject_zone: str = Field(
      default="LOWER_MID",
      description="Where the hero subject sits in the photo: LOWER_MID, RIGHT_THIRD, CENTER_MID, or UPPER_MID.",
  )
  headline_zone: str = Field(
      default="TOP_HEADROOM",
      description="Best face-free zone for the headline (NEVER right-aligned): TOP_HEADROOM, UPPER_LEFT_RAIL, or LOWER_CHIN_BAND.",
  )
  hero_stat_slot: str = Field(
      default="TOP_RIGHT",
      description="Best non-face spot for the hero_stat pill: TOP_RIGHT, BELOW_CAT_PILL, or LEFT_STACK.",
  )
  slab_zone_plan: str = Field(
      default="ALTERNATE_ZONES",
      description="Best blank-space plan for detail takeaway slabs: UPPER_SKY, MID_LEFT, LOWER_SAFE, or ALTERNATE_ZONES.",
  )
  arrow_style: str = Field(
      default="LOOP_SWOOP",
      description="Modern vector pointer style: LOOP_SWOOP, ARC_EDITORIAL, ELBOW_HUD, DOTTED_ROUTE, DOUBLE_CHEVRON, or SKETCH_MARKER.",
  )
  arrow_color_hex: str = Field(
      default="#FFD64E",
      description="High-contrast hex accent color harmonizing with scene lighting (e.g. '#FFD64E', '#64E3FF', '#FF5E7E', '#7AF5A4').",
  )
  emoticon_preset: str = Field(
      default="URGENT_ALERT",
      description=(
          "Exact 3D emoticon scenario matching the story meaning: MONEY_IDEA, PROFIT, LOSS, BULLION_GOLD, "
          "BORDER_MILITARY, COURT_BAN_LEGAL, TRAVEL_DISRUPT, MARITIME_CRISIS, SPORTS_COLLAPSE, SPORTS_WIN, "
          "SPORTS_RACKET, SPORTS_FOOTBALL, TECH_AI, PHONE_TECH_HACK, SPACE_COSMOS, GAMING_MUSIC, FANTASY_CHAOS, "
          "INDIE_CINEMA, OTT_CINEMA, ASTROLOGY_RASHI, HERBAL_REMEDY, WEATHER_COLD, WEATHER_RAIN, WEATHER_HOT, "
          "TRAGEDY_SOLEMN, ANGER_QUESTIONS, CHEEKY_SNUB, FOOD_CULINARY, BEAUTY_GLOW, SELFIE_CAMERA, "
          "FASHION_STYLE, TRAVEL_ESCAPE, HERO_TRIUMPH, URGENT_ALERT, GLOBAL_BROADCAST, MEDIA_VIRAL_BUZZ, "
          "SCIENCE_DNA_DISCOVERY, TRAFFIC_TRANSIT_ALERT, BANK_VAULT_HEIST, BULL_BEAR_MARKET, BUDGET_WALLET_SQUEEZE, "
          "SPORTS_BOXING_COMBAT, SPORTS_RACING_SPEED, COSMIC_ECLIPSE_TAROT, BEAUTY_MAKEUP_GLAM, FASHION_RUNWAY_DRAPE, "
          "CINEMA_THEATRE_NIGHT, or HERO_RISING_PHOENIX."
      ),
  )
  motion_choreography: str = Field(
      default="AUTO",
      description=(
          "Screen-wide 1080x1920 physics & multi-step articulated 3D mascot animation: AUTO, "
          "STEP2_DROP_AND_REVEAL (2-step parachute cargo drop + pop-out), STEP3_MAP_ZOOM_PIN_GO (3-step map + GPS pin + balloon/sprinter launch), "
          "STEP4_PINK_GLAM_WALK (4-step Pink Bulletin mascot strut + heart toss + ribbon spin), STEP5_HOSTEL_DJ_DROP (5-step Owl's Box DJ + retro TV + EQ bounce), "
          "STEP6_HURDLE_SPRINT (6-step escalating hurdle vault + finish tape), STEP10_EPIC_JOURNEY (10-step full-screen odyssey), "
          "SCREEN_DIAGONAL_FLYBY, SCREEN_PERIMETER_CHASER, SCREEN_PARABOLIC_SMASH, SCREEN_CASCADE_BOUNCE, SCREEN_VERTICAL_LIFTOFF, "
          "SCREEN_EDGE_COLLISION, SCREEN_BEAM_RADAR_SWEEP, SCREEN_SCURVE_RIBBON_GLIDE, SCREEN_LENS_ZOOM_SWOOP, "
          "SCREEN_VORTEX_MAGNET_PULL, SCREEN_HEAVY_TOP_SLAM, SCREEN_EMOTICON_ESCORT_CHASE, MONEY_STEPS, "
          "CLIFF_DROP_LOSS, FULLSCREEN_STREAK, FULLSCREEN_SMASH_ARC, FULLSCREEN_WEATHER_SWEEP, GLOBE_ZOOM_ORBIT, "
          "MEGAPHONE_WAVE_BLAST, DIGITAL_RAIN_CASCADE, LIGHTNING_ZIGZAG_FLASH, MAGNIFY_SWEEP_SCAN, "
          "ROCKET_VERTICAL_BLAST, ZIGZAG_BEAM_SWOOP, RAINBOW_ARCH_SWEEP, TRAFFIC_LIGHT_CYCLE, SAFE_DROP_SLAM, "
          "MAGNET_COIN_PULL, BAR_GRAPH_RISE, KEY_UNLOCK_FLASH, BULL_CHARGE_SWEEP, CLASH_COLLIDE_BURST, "
          "LIPSTICK_SPARKLE_GLIDE, RISING_BUBBLES_POP, or FILMSTRIP_POPCORN_SHOW."
      ),
  )
  kinetic_level: str = Field(
      default="MAX_10X",
      description="Animation energy: SERENE (tragedies/obituaries ONLY), DYNAMIC (calm/editorial), or MAX_10X (energetic news/markets/sports/banter).",
  )
  scrim_tint_hex: str = Field(
      default="#0C1628",
      description="Dark harmonious glass tint hex matching the photo palette (e.g. '#0C1628', '#261420', '#18142C').",
  )
  text_anim_style: str = Field(
      default="AUTO",
      description=(
          "2050 kinetic headline entrance style matched to the scene mood: AUTO, MASK_WIPE_UP, BLUR_FOCUS_SNAP, "
          "LIQUID_HIGHLIGHT_SWEEP, TRACKING_CINEMA_SETTLE, GLASS_SPRING_SHIMMER, CHROMATIC_PRISM_LOCK, "
          "CURTAIN_CENTER_SPLIT, or DEPTH_FLOAT_RISE."
      ),
  )
  transition_style: str = Field(
      default="AUTO",
      description=(
          "2050 real-physics optical transition style entering this segment: AUTO, THERMAL_EMBER_BURN (fire/blast/clash), "
          "OPTICAL_IMPACT_REFRACT (glass shockwave crater for sports/scams/verdicts), VOLUMETRIC_INK_BLOOM (3D fluid smoke for cinema/horror/astrology/mist), "
          "PRISM_FRACTURE_COLLAGE (double-exposure glass panes for fashion/multi-angle/travel), DIAGONAL_KINETIC_SLICE (razor angled jump-cut), "
          "OPTICAL_CLARITY_SWEEP (detailer grade-sweep for skincare/bullion/selfie/markets), WHIP_ZOOM_BLUR, DIAGONAL_GLASS_BLADE, "
          "FOCUS_DEFOCUS_MORPH, DEPTH_CROSS_SLIDE, PRISM_LIGHT_LEAK, LIQUID_IRIS_PULSE, or VERTICAL_CINEMA_WIPE."
      ),
  )
  icon_budget: int = Field(
      default=5,
      description="Exact 3D icon/emoji count per screen (STRICTLY 5 or 6 on EVERY beat — NEVER less than 5!): 5-6 story-matched animated 3D icons spread across the beat.",
  )
  icon_trigger_word: str = Field(
      default="",
      description="Exact single spoken keyword from this story where the primary 3D icon animation should peak.",
  )
  icon_mood_rationale: str = Field(
      default="",
      description="Concise 5-12 word justification proving the chosen emoticon_preset and motion_choreography match the exact story meaning without tone clash.",
  )
  arrow_target_anchor: str = Field(
      default="NONE",
      description="Exact real prop or stat slab the vector arrow should point at (e.g. 'kiosk sensor', 'gold necklace', 'headline stat'), or 'NONE' if no pointer adds clarity.",
  )


class VisionBox(BaseModel):
  x1: int = Field(description="Left edge in 0..1000 normalized width.")
  y1: int = Field(description="Top edge in 0..1000 normalized height.")
  x2: int = Field(description="Right edge in 0..1000 normalized width.")
  y2: int = Field(description="Bottom edge in 0..1000 normalized height.")


class VisionImageLayout(BaseModel):
  face_boxes: List[VisionBox] = Field(
      default_factory=list,
      description="Tight bounding box around EVERY human, cartoon, or anime head/face (forehead/hair through chin) visible in the 9:16 image.",
  )
  focal_object_boxes: List[VisionBox] = Field(
      default_factory=list,
      description="Bounding boxes around 1-3 key focal props that must stay uncovered (e.g. food plate, glowing zodiac wheel, spacecraft, phone, trophy).",
  )
  open_headline_box: VisionBox = Field(
      description=(
          "Best calm, face-free rectangle for the category pill + 2-line headline (STRICTLY left-anchored x1 between 35 and 120, "
          "x2 <= 890, y1 between 145 and 460, height >= 120, ZERO overlap with any face_boxes)."
      ),
  )
  open_slab_boxes: List[VisionBox] = Field(
      default_factory=list,
      description=(
          "2 to 3 calm, uncluttered blank-space rectangles for floating takeaway slabs (x1 >= 35, x2 <= 890, y1 >= 155, y2 <= 685 "
          "so they stay cleanly above subtitles, ZERO overlap with face_boxes or open_headline_box)."
      ),
  )
  open_emoticon_boxes: List[VisionBox] = Field(
      default_factory=list,
      description=(
          "2 to 4 calm open-air pockets for large 3D emoticons & festival objects (x1 >= 30, x2 <= 860, y1 >= 140, y2 <= 660, "
          "width >= 200, height >= 120, STRICTLY outside every face_boxes & focal_object_boxes)."
      ),
  )


class NamedCharacterForensic(BaseModel):
  full_name: str = Field(description="Exact full real-world name (e.g. 'Narendra Modi', 'Mamata Banerjee', 'Sheikh Hasina', 'Suryakumar Yadav').")
  who_they_are: str = Field(description="Exact real-world role/identity (e.g. 'Prime Minister of India', 'Chief Minister of West Bengal', 'Former Prime Minister of Bangladesh', 'Indian Men's T20 Cricket Team Captain').")
  biological_sex_and_gender_presentation: str = Field(description="1. Biological sex and gender presentation (facial bone structure, femininity or masculinity of features).")
  exact_age_and_ethnicity: str = Field(description="2. Exact real-world age and ethnicity.")
  face_shape_jawline_cheekbones: str = Field(description="3. Face shape, jawline, and cheekbone structure.")
  skin_tone_undertones_texture: str = Field(description="4. Skin tone, undertones, and authentic texture (including natural age lines/creases if older).")
  permanent_skin_marks: str = Field(description="5. Permanent skin marks (moles, freckles, scars, birthmarks, or documented facial creases with exact placement).")
  eye_shape_color_spacing_eyelid: str = Field(description="6. Eye shape, color, spacing, and eyelid type.")
  eyebrow_thickness_color_arch: str = Field(description="7. Eyebrow thickness, color, and arch.")
  nose_bridge_and_tip: str = Field(description="8. Nose bridge width and tip shape.")
  lip_fullness_and_cupids_bow: str = Field(description="9. Lip fullness and Cupid's bow / mouth shape.")
  hair_color_texture_length_parting: str = Field(description="10. Hair color, texture, length, and parting/styling.")
  facial_hair: str = Field(description="11. Facial hair (style, length, and density; or smooth hairless cheeks, upper lip, and chin for women).")
  body_build_height_posture: str = Field(description="12. Body build, height proportions, and posture.")
  body_curves_and_silhouette: str = Field(description="13. Body curves and silhouette (bust-to-waist-to-hip proportions, shoulder width, torso length, and limb fullness).")
  signature_attire: str = Field(description="14. Signature real-world public attire (exact garment types, fabric textures, colors, collar/neckline cuts, and fit).")
  footwear: str = Field(description="15. Footwear (style, material, and color).")
  signature_accessories: str = Field(description="16. Signature accessories (glasses/eyewear, piercings, tattoos, watches, or jewelry with exact placement).")


class Call1SubjectAnalysisOutput(BaseModel):
  core_news_facts: str = Field(
      default="",
      description="Complete factual digest of the segment: exact event, conflict/outcome, and every reported number/count (e.g. 'two oil tankers', '60 cylinders').",
  )
  exact_location_and_setting_zone: str = Field(
      default="Kolkata, West Bengal | PUBLIC_OUTDOOR",
      description="Exact city/state/country/venue/landmark PLUS strictly one setting zone tag: OFFICE_WORKPLACE, PUBLIC_OUTDOOR, or PRIVATE_INDOOR.",
  )
  time_weather_and_class: str = Field(
      default="",
      description=(
          "Exact time of day, weather/season atmosphere, and real socio-economic class bracket: "
          "POOR_BPL (map any of: poor, BPL, EWS, LIG, EBC, SEBC, NPL, BoP, Indigent, Destitute, Impoverished), "
          "LOWER_MIDDLE, MIDDLE, "
          "AFFLUENT (map any of: rich, APL, HIG, HNI, UHNI, Affluent, Wealthy, Opulent, Prosperous, Privileged), "
          "or OFFICIAL_PUBLIC."
      ),
  )
  core_emotional_stakes: str = Field(
      default="",
      description="The exact raw human feeling & stakes of this story (e.g. survival terror, crushing grief, fierce triumph, hypnotic intimate warmth, urgent outrage, festive joy).",
  )
  key_physical_objects: List[str] = Field(
      default_factory=list,
      description="4 to 6 concrete, camera-visible physical objects, landmarks, vehicles, dishes, or ingredients from this segment (unmarked/text-free).",
  )
  is_named: bool = Field(description="True ONLY if 1+ real named public figure/character is central to this news/segment (and not blocked by FEMALE_ONLY lock); False if unnamed.")
  named_characters: List[NamedCharacterForensic] = Field(
      default_factory=list,
      description="Complete 16-point forensic profile + full_name + who_they_are for EVERY named character when is_named=True; empty [] when is_named=False.",
  )
  character_relationship: str = Field(
      default="",
      description="When 2+ named characters appear: state their exact real-world relationship (e.g. 'political allies on same stage', 'political rivals/opponents', 'unrelated figures in same news'). Always enforce formal distance — NEVER hugging.",
  )
  unnamed_ethnicity: str = Field(
      default="Bengali",
      description="When is_named=False: exact ethnicity matching this news/segment (strictly 'Bengali' by default whenever no other state/country/ethnicity is explicitly mentioned).",
  )
  unnamed_region: str = Field(
      default="Kolkata, West Bengal",
      description="When is_named=False: exact city/state/country setting matching this news/segment (default 'Kolkata, West Bengal').",
  )
  common_attire_options: List[str] = Field(
      default_factory=list,
      description="When is_named=False: MINIMUM 5 realistic everyday/common attire options worn by a 22-year-old woman of that exact ethnicity in THIS exact situation/setting (leave [] if is_named=True).",
  )


class Call2SceneEmotionOutput(BaseModel):
  deep_thinking_process: str = Field(
      default="",
      description=(
          "THINK, THINK, THINK FIRST before designing anything: (1) Why would an ordinary literal stock photo fail here? "
          "(2) What raw gut feeling (impact, intimacy, terror, awe, triumph, joy, or grief) must hit the viewer in 1 second? "
          "(3) How do we inflate this exact event to unforgettable mythic/cinematic scale purely through real-world photography? "
          "(4) Where should the eye-level camera stand so the viewer feels physically inside it while selling 200% of the news silently?"
      ),
  )
  scene_type: str = Field(description="Strictly one of: PERSON, SCENERY, EVENT, or PERSON_IN_EVENT.")
  mythic_amplification_concept: str = Field(
      default="",
      description=(
          "THINK FIRST before designing the scene: inflate this exact news/segment to its grandest, most unforgettable mythic/cinematic scale "
          "(e.g. bomb strike -> fiery street-level apocalypse; beauty formula -> Aphrodite-level luminous goddess aura; goal/century -> Historic Greek champion commanding a colosseum; "
          "gold/bullion -> Midas royal treasure; hostel crime -> chilling noir thriller; monsoon -> elemental tempest) "
          "expressed strictly through real-world photographic scale, light, weather, and human intensity (NEVER literal fantasy costumes, togas, armor, or CGI)."
      ),
  )
  viewer_immersion_cue: str = Field(
      default="",
      description=(
          "Exact camera vantage point and tactile sensory cues (eye-level proximity, shockwave heat/ash, heavenly sunbeams, billowing steam, rain spray, "
          "breeze lifting hair, warm lamp glow, crowded closeness) that place the viewer physically INSIDE the inflated moment so they feel its impact, intimacy, joy, or sadness firsthand."
      ),
  )
  headcount_and_staging: str = Field(description="Exact person count (1-3 sharp foreground subjects; background crowd only on real crowd/rally/stadium stories) and natural unposed spatial arrangement.")
  detailed_scene: str = Field(description="Complete candid, unposed real-world scene built directly from `mythic_amplification_concept` + `viewer_immersion_cue`: exact location/architecture, monumental foreground/midground/background depth layers, and live physical action selling the news silently without text.")
  detailed_emotions: str = Field(description="Peak, visceral story-matched emotions (awe, terror, hypnotic warmth, fierce triumph, crushing grief) translated into unmistakable micro-expressions: eyes, gaze direction, brows, lips, breathing posture, and hands.")
  concrete_props: List[str] = Field(default_factory=list, description="3 to 5 camera-visible real-world physical props/elements (zero readable text, signs, or labels).")
  time_and_lighting: str = Field(description="Heightened cinematic lighting & elemental atmosphere matching `mythic_amplification_concept`, keeping bright diffused frontal fill on faces and dramatic rim-light.")
  resolved_ethnicity: str = Field(
      default="Bengali",
      description="For unnamed scenes (Call 1 is_named=false): Gemini's decided ethnicity for every 22-year-old unnamed model. Strictly 'Bengali' if no ethnicity was received or the news/segment is a general topic; otherwise the exact matching ethnicity. Leave '' if is_named=true.",
  )


class Call3CloudflarePromptOutput(BaseModel):
  named_subject_identities: List[str] = Field(
      default_factory=list,
      description="When Call 1 is_named=True: exact 'Full Name — Official Position/Role' for EVERY named character from Call 1 (e.g. 'Narendra Modi — Prime Minister of India'). Leave [] when is_named=False.",
  )
  selected_attires: List[str] = Field(
      default_factory=list,
      description="The attire option(s) chosen from Call 1's common_attire_options (unnamed) or signature public attire (named).",
  )
  original_prompt: str = Field(
      description="Final 5-sentence Cloudflare Flux image prompt in simple, vivid, easy English (135-185 words, under 1380 characters): dramatic live-action movie-still environment/lighting/weather paired with natural, lived-in, innocent 22-year-old very fair woman/women (fresh fair dewy complexion, natural youthful face, medium build with balanced hourglass silhouette, full bust, narrow waist, toned arms, shapely thighs, concrete weight/hand anchors, stray hair tendrils, and lived-in fabric-physics garment drape). Zero layout-percentage boilerplate, zero camera/photography jargon, 100% affirmative prose, zero readable text."
  )
  fallback_prompt: str = Field(
      description="Single standalone 5-sentence fallback Cloudflare prompt matching original_prompt's full dramatic scene, lighting, length (130-180 words), intense raw emotions (never casual, short, tourist-like, or enjoying distress), natural fair 22-year-old woman (fresh fair dewy complexion, natural youthful face, medium build with balanced hourglass silhouette, full bust, narrow waist, toned arms, shapely thighs), weight/hand anchors, hair wisps, and lived-in real-world garment—tightening ONLY the degree of the exact same loose fabric drape/opening by a small notch so exposure stays natural, innocent, and visually close without tripping filters."
  )
  suggested_icons: List[str] = Field(
      default_factory=list,
      description="At least 10 exact icon/preset names selected strictly from the provided EXISTING_ICON_COLLECTION list, ordered from highest to lowest relevance to this prompt/segment.",
  )
  screen_design: ScreenDesignCue = Field(
      default_factory=ScreenDesignCue,
      description="Bespoke 9:16 layout, headroom, crop bias, arrow, and 3D icon/motion cues matched to this scene.",
  )


def _pick_unique_edition_style(edition_id: str) -> str:
  eid_up = (edition_id or "").upper()
  if "PINK" in eid_up:
    return "authentic 2026 candid Indian home-and-lifestyle photography, bright sunlit apartment window light, relatable fair girl-next-door face with natural skin pores and dewy bare-skin sheen, real Kolkata home textures matched to each scene's image_quality_level"
  if "OWLS" in eid_up:
    return "authentic 2026 candid late-night cozy shared Kolkata girls' hostel room photography, warm fairy-light and study-lamp glow mixed with midnight-indigo window light, relatable everyday faces, pushed-together hostel beds with cotton quilts, mugs and books matched to each scene's image_quality_level"
  seed_int = int(hashlib.md5((edition_id or "daily").encode("utf-8")).hexdigest()[:8], 16)
  return EDITION_STYLE_ROTATION[seed_int % len(EDITION_STYLE_ROTATION)]


FORENSIC_BLUEPRINTS_BLOCK = """
### BLUEPRINT A — IF `PERSON` (1–2 NAMED INDIVIDUALS OR PORTRAIT — FIGURE OUT ALL APPLICABLE DETAILS):
1. Age (exact age or specific bracket) | 2. Ethnicity / Regional Origin | 3. Gender | 4. Height & Limb Proportions | 5. Shoulder Width & Collarbone Prominence | 6. Bust / Chest Proportions | 7. Waist Definition & Torso Length | 8. Hip Width & Pelvic Silhouette | 9. Leg Shape & Arm Tone | 10. Posture & Stance | 11. Face Shape & Forehead Width | 12. Cheekbone & Jawline Structure | 13. Chin Shape & Neck Length | 14. Skin Tone & Undertone | 15. Skin Texture & Pores | 16. Age Lines, Creases & Under-Eye Details | 17. Head Hair Color, Length & Texture | 18. Hair Parting, Volume & Styling (bun, braid, combed back, open waves) | 19. Facial Hair (explicitly state clean-shaven chin/cheeks, light stubble, mustache-only, or full beard for men so Flux NEVER drifts to a lookalike!) | 20. Eyebrow Thickness, Arch & Grooming | 21. Eye Shape, Depth & Eyelid Weight | 22. Eye Color & Eyelash Length | 23. Nose Bridge Width & Tip Shape | 24. Lip Fullness, Shape & Mouth Corners | 25. Facial Expression & Gaze Direction | 26. Makeup Details (kajal/eyeliner, lipstick shade, blush—if applicable) | 27. Eyewear Frame Shape & Rim Style (or explicitly no glasses) | 28. Cultural / Religious Marks (tilak, bindi, sindoor—if applicable) | 29. Jewelry & Accessories (earrings, watch, rings, bangles, sacred thread) | 30. Inner / Primary Garment Type, Fabric & Fit (kurta, saree drape, blouse cut, dress, suit, jersey) | 31. Outer Layer Garment & Color (Nehru jacket, shawl, dupatta, cardigan, blazer) | 32. Lower Garment (pajama, dhoti, skirt, trousers) | 33. Neck Drape / Scarf (uttariya, gamcha, dupatta, stole, tie) | 34. Footwear (sandals, heels, mojaris, formal shoes—when visible) | 35. Hand Gestures & Body Orientation | 36. Camera Framing & Lens Focal Length (e.g. medium close-up, 85mm lens, shallow depth of field) | 37. Lighting Direction & Background Setting.

### BLUEPRINT B — IF `SCENERY` (WEATHER, CITY, TRAVEL, DISHES, MARKETS, BULLION, ASTROLOGY, STILL-LIFE):
1. Setting Type & Environment Category | 2. Geographic Region & Cultural Context | 3. Time of Day | 4. Season & Weather Conditions | 5. Sky Color, Cloud Formations & Horizon Line | 6. Primary Light Source & Direction | 7. Shadow Length, Softness & Contrast | 8. Atmospheric Effects (fog, mist, haze, dust motes, smoke) | 9. Foreground Elements & Ground Texture | 10. Midground Focal Structures & Landmarks | 11. Background Terrain & Distant Horizon Elements | 12. Water Bodies, Reflections & Surface Ripples | 13. Vegetation, Trees & Foliage Density | 14. Architecture Style, Building Materials & Surface Wear | 15. Street Furniture, Vehicles & Man-Made Props | 16. Banners & Cultural Decorations (pure visual motifs, zero garbled text) | 17. Crowd Density & Background Human Activity | 18. Wildlife, Birds & Stray Animals | 19. Color Palette & Dominant Tones | 20. Motion & Dynamic Elements (wind in leaves, flowing water, trailing smoke) | 21. Camera Perspective & Vantage Point (eye-level, aerial, low-angle) | 22. Lens Focal Length & Depth of Field | 23. Photographic Medium & Visual Style.

### BLUEPRINT C — IF `EVENT` OR `PERSON_IN_EVENT` (PROTEST, RALLY, CRICKET/FOOTBALL MATCH, DISASTER, CEREMONY, SUMMIT):
1. Event Type & Exact Occasion | 2. Geographic Region, City & Neighborhood Context | 3. Indoor vs. Outdoor Venue Architecture & Boundaries | 4. Time of Day, Weather & Seasonal Atmosphere | 5. Ground / Flooring Surface & Texture (carpet, grass, mud, marble, asphalt) | 6. Central Focal Structure (stage, podium, mandap, altar, pitch, runway, barricade) | 7. Stage Height, Steps, Railings & Carpet Coverings | 8. Backdrop Artwork, Color Panels & Digital LED Screens (abstract/emblematic visuals, zero garbled text) | 9. Structural Framing (bamboo scaffolding, metal trusses, fabric canopies, shamiana) | 10. Floral Arrangements & Botanical Details (marigold garlands, lotus, petals—if applicable) | 11. Hanging Decorations (festoons, lanterns, chandeliers, bunting, streamers) | 12. Entrance Gates & Arches | 13. Sound & Media Rig (podium microphones, boom mics, speaker stacks, press cameras) | 14. Primary Lighting Setup (warm spotlights, stage beams, floodlights, fairy lights) | 15. Ambient Light Sources (diyas, candles, fire torches, neon signs, streetlamps) | 16. Shadow Contrast, Light Spill & Lens Flare Effects | 17. Primary Subject(s) & Exact Positioning | 18. Primary Subject's Action, Gesture & Facial Expression | 19. Primary Subject's Complete Real-World Anatomy, Facial Hair, Attire, Jewelry & Cultural Marks (apply Blueprint A precision!) | 20. Co-Hosts, Dignitaries, Priests, Players, or Performers | 21. Support Personnel (bodyguards, press photographers, rescue crew, volunteers) | 22. Event-Specific Objects (trophies, ribbons, documents, aircraft, fire hoses, bats/stumps) | 23. Food, Offerings & Refreshment Displays (if applicable) | 24. Crowd / Audience Size, Density & Spatial Layout | 25. Seating Arrangement (plastic chairs, VIP sofas, stands, barricades) | 26. Crowd Demographics | 27. Crowd Attire & Color Variations | 28. Crowd Body Language & Reactions (clapping, cheering, chanting, filming on phones) | 29. Handheld Crowd Props (flags, placards, sparklers, flowers, umbrellas) | 30. Security Barricades, Crowd Control Ropes & Walkways | 31. Foreground Framing Elements (blurred shoulders, raised hands, press lenses) | 32. Background Horizon & Surrounding Structures | 33. Airborne & Atmospheric Particles (confetti, incense smoke, dust, sparks, mist) | 34. Dynamic Motion & Blur (waving flags, running, flying spray) | 35. Dominant Color Palette & Contrast Mood | 36. Camera Angle & Elevation | 37. Camera Distance & Framing | 38. Lens Focal Length & Aperture Depth of Field | 39. Photographic Style & Realism Level | 40. Film Grain, Sharpness & Color Grading Tone.
"""


CALL1_NEWS_SCENE_EXAMPLES = """
### REFERENCE EXAMPLES FOR CALL 1 (HOW TO EXTRACT LOCATION/ZONE, ETHNICITY, OBJECTS & REGIONAL ATTIRE OPTIONS — ADAPT TO TODAY'S BRIEF, NEVER COPY VERBATIM):
1. **Kashmir Snow Avalanche (Gurez Valley):** `exact_location_and_setting_zone`: `GG Sheikh village, Tulail Valley, Gurez, Jammu & Kashmir | PUBLIC_OUTDOOR` | `unnamed_ethnicity`: `Kashmiri` | `key_physical_objects`: half-collapsed wooden house, deep snow wall, Army rescue chopper in distance | `common_attire_options`: torn Kashmiri pheran over thin damp inner cotton top, loose headscarf, open-collar wool tunic + thin thermal inner, low-cut cotton kameez + slipped shawl, damp cotton house-top under open pheran.
2. **Kyiv Truce & Belarus Tarmac POW Swap:** `exact_location_and_setting_zone`: `Belarusian border tarmac, Kyiv ceasefire | PUBLIC_OUTDOOR` | `unnamed_ethnicity`: `Ukrainian` | `key_physical_objects`: military transport aircraft, tarmac ramp, frayed gear bags | `common_attire_options`: unbuttoned mud-stained camouflage jacket over torn thin ribbed thermal tank + low-slung fatigue trousers, open utility overshirt + thin cotton vest, worn army field shirt unbuttoned over tank, faded thermal top + cargo pants, loose field jacket slipping off shoulder.
3. **Madurai Central Prison Riot:** `exact_location_and_setting_zone`: `Madurai Central Prison courtyard, Tamil Nadu | OFFICE_WORKPLACE` | `unnamed_ethnicity`: `Tamil` | `key_physical_objects`: concrete medical-ward wall, tear-gas haze, hurled metal vessels, RAF guards | `common_attire_options`: wide-open white medical coat over sheer cotton Tamil saree & plunging thin blouse, unbuttoned nurse tunic over cotton choli, loose handloom cotton saree + low-scoop blouse, thin pastel cotton kurti + slipped dupatta, open lab coat over thin cotton inner blouse.
4. **Downtown Beirut Protests (Hamra Street):** `exact_location_and_setting_zone`: `Hamra Street, Downtown Beirut, Lebanon | PUBLIC_OUTDOOR` | `unnamed_ethnicity`: `Lebanese` | `key_physical_objects`: shuttered storefront, Central Bank gates, Lebanese army guards, street blockade | `common_attire_options`: unbuttoned denim jacket off bare shoulders over deeply scooped thin ribbed crop top + low-rise jeans, open casual shirt + thin tank, loose knit shrug slipped off shoulders over plunging top, cropped linen top + jeans, open utility jacket + thin camisole.
5. **New Delhi Parliament Delimitation Debate:** `exact_location_and_setting_zone`: `Parliament House grounds, New Delhi | OFFICE_WORKPLACE` | `unnamed_ethnicity`: `Indian` | `key_physical_objects`: sandstone Parliament pillars, clipboards, press cameras, microphones | `common_attire_options`: wide-open tailored blazer over deeply unbuttoned sheer cotton kurta + thin slipped dupatta, low-draped office cotton saree + plunging fitted blouse, unbuttoned formal linen shirt + trousers, thin chikankari kurta + dropped dupatta, open waistcoat + deep-scoop cotton top.
6. **Bathinda Central Jail Farmers' Vigil (Punjab):** `exact_location_and_setting_zone`: `Roadside opposite Bathinda Central Jail, Punjab | PUBLIC_OUTDOOR` | `unnamed_ethnicity`: `Punjabi` | `key_physical_objects`: heavy iron jail gates, woven roadside mats, metal police barricades | `common_attire_options`: faded whisper-thin Punjabi cotton salwar kameez with deeply unbuttoned neckline + slipped embroidered chunni, thin cotton kurta + salwar with dropped shawl, low-scoop printed lawn kameez + loose dupatta, open-collar cotton patiala suit, thin cotton tunic + slipped phulkari scarf.
7. **Vizag Stadium Virat Kohli 56th ODI Century:** `exact_location_and_setting_zone`: `ACA-VDCA Cricket Stadium lower stands, Visakhapatnam | PUBLIC_OUTDOOR` | `unnamed_ethnicity`: `Indian` | `key_physical_objects`: boundary rope, stadium floodlights, foam fingers, tricolor wristbands, confetti | `common_attire_options`: ultra-cropped deeply scooped blue Team India fan jersey + low-rise denim shorts/jeans, tied-front fan jersey + shorts, plunging athletic team tank + denim, cropped team tee riding high + jeans, open-collar fan jersey over visible sports bra.
8. **Bengal Senior Women's ODI Trophy Clincher:** `exact_location_and_setting_zone`: `Cricket ground dugout & boundary, West Bengal | PUBLIC_OUTDOOR` | `unnamed_ethnicity`: `Bengali` | `key_physical_objects`: dugout railing, cricket kit bags, visors, outfield pitch | `common_attire_options`: sweat-dampened thin maroon training polo deeply unbuttoned down chest + white cricket trousers, cropped maroon team practice jersey + track pants, thin athletic tank + white cricket lowers, open-zip training top over sports bra, loose maroon practice tee + trousers.
9. **JNU Barak Hostel Student Murder (New Delhi):** `exact_location_and_setting_zone`: `Barak Hostel corridor & stairwell, JNU, New Delhi | PRIVATE_INDOOR` | `unnamed_ethnicity`: `Indian` | `key_physical_objects`: blank yellow-and-black barrier tape, hostel stairwell railing, dorm doors | `common_attire_options`: very loose thin translucent white cotton nighty + hastily draped stole, stretched-collar oversized thin tee slipping off bare shoulders + lounge shorts, deeply unbuttoned floral cotton nighty, short satin hostel slip + light stole, thin cotton tank + short lounge pants.
10. **Chinakuri No. 3 Coal Mine Blast (Asansol, West Bengal):** `exact_location_and_setting_zone`: `Chinakuri colliery gates, Paschim Bardhaman, West Bengal | PUBLIC_OUTDOOR` | `unnamed_ethnicity`: `Bengali` | `key_physical_objects`: metal colliery barricades, dewatering pumps, framed family photographs, NDRF orange gear | `common_attire_options`: whisper-thin faded cotton Bengali saree with unpinned anchal slipped off shoulders + wafer-thin plunging cotton blouse, thin worn open layer off elbows over deep-cut cotton blouse + saree, faded printed cotton tant saree + low-scoop blouse, loose mulmul cotton saree + thin tie-back blouse, thin cotton house-saree dusted with coal grit.
11. **Petrapole-Benapole Border Standoff (West Bengal):** `exact_location_and_setting_zone`: `Petrapole-Benapole land crossing, West Bengal | PUBLIC_OUTDOOR` | `unnamed_ethnicity`: `Bangladeshi` | `key_physical_objects`: fortified border dividing gates, armored vehicles, armed border guards | `common_attire_options`: whisper-thin wrinkled cotton salwar kameez with deeply unbuttoned placket + sheer green-and-red chiffon dupatta slipped off bare shoulders, thin printed lawn kameez + loose orna, deep-scoop cotton tunic + shalwar, unbuttoned Bangladeshi cotton kurta + dropped scarf, sheer pastel cotton salwar suit.
"""

CALL2_NEWS_SCENE_EXAMPLES = """
### REFERENCE EXAMPLES FOR CALL 2 (HOW TO STAGE FOREGROUND GIRLS + LIVE NEWS EVENT + VISCERAL EMOTIONS — NEVER COPY VERBATIM):
1. **Kashmir Snow Avalanche:** Three 22-year-old Kashmiri women huddle amid ruins of a half-collapsed snow-buried wooden house in Gurez Valley with fear-widened eyes waiting for rescue while deep snow walls swallow the village and an Indian Army chopper fights the whiteout behind.
2. **Kyiv Truce & Belarus Tarmac:** Three exhausted 22-year-old Ukrainian female POWs step down from a military transport plane onto a chilly Belarusian border tarmac in visible relief and bone-deep weariness while planes and returning soldiers fill the misty background.
3. **Madurai Central Prison Riot:** Two panicked 22-year-old Tamil prison nurses press against a soot-smudged concrete wall near the medical ward with wide-eyed terror while tear-gas smoke, rioting inmates hurling metal vessels, and advancing RAF guards erupt across the courtyard behind.
4. **Downtown Beirut Blockade:** Three alarmed 22-year-old Lebanese women freeze beside a shuttered Hamra Street storefront glancing tensely at the surging blockade crowd while armed Lebanese army soldiers guard the Central Bank gates behind.
5. **New Delhi Delimitation Debate:** Three intensely focused 22-year-old Indian female parliamentary interns clutch clipboards at the edge of a bustling Parliament House media scrum watching opposition leaders and jostling camera crews argue in sharp daylight.
6. **Bathinda Jail Farmers' Vigil:** Three weary yet resolute 22-year-old Punjabi women sit on woven roadside mats across from Bathinda Central Jail's iron gates while uniformed state police stand behind metal barricades and union crowds gather behind.
7. **Vizag Stadium Kohli 56th Century:** Three euphoric 22-year-old Indian female fans leap in mid-air near the lower-tier boundary rope waving foam fingers under stadium floodlights while confetti fills the night air and Virat Kohli raises his bat on the pitch behind.
8. **Bengal Senior Women's ODI Win:** Three beaming 22-year-old Bengali academy trainees clap furiously outside the boundary dugout clutching kit bags as maroon-and-white Bengal players mob their bowlers on the sunlit outfield behind.
9. **JNU Barak Hostel Murder:** Three shocked, red-eyed 22-year-old Indian female batchmates cluster on the sunlit hostel stairwell comforting one another while blank yellow-and-black cordon tape seals Room 101 and forensic investigators work in the corridor behind.
10. **Chinakuri Coal Mine Blast:** Three exhausted, grief-stricken 22-year-old Bengali women from missing miners' families press against coal-dusted colliery barricades clutching framed photographs while dewatering pumps hum and orange-clad NDRF rescuers coordinate at the pithead behind.
11. **Petrapole-Benapole Border Standoff:** Three tense, dismayed 22-year-old Bangladeshi women supporters stand at the crowded Indian-side border road looking toward fortified closed gates lined with armed guards and armored vehicles amid cross-border commotion.
"""

CALL3_NEWS_EXPOSURE_EXAMPLES = """
### REFERENCE EXAMPLES FOR CALL 3 (EXACT REGIONAL WARDROBE + EXPOSURE CALIBRATION ACROSS NEWS SETTINGS — ADAPT TO TODAY'S CALL 1 & CALL 2, NEVER COPY UNRELATED EVENTS VERBATIM; FOLLOW PATH A LIKENESS FIRST WHEN `is_named=true`):
1. **Kashmir Snow Avalanche:** Amid the ruins of a half-collapsed wooden house in snow-buried Gurez Valley, three fit, 22-year-old Kashmiri women huddle together in distress—their traditional Kashmiri pherans torn and split deeply open at the collar and shoulders and their lightweight headscarves slipped loose—exposing thin, damp inner cotton tops clinging to their full busts, bare collarbones, smooth shoulders, deep cleavage, and visible everyday bra straps dusted with frost, fear etched into their eyes as Army choppers battle the whiteout behind.
2. **Kyiv Truce & Belarus Tarmac:** Stepping down from a military transport onto the Belarusian tarmac, three fit, 22-year-old Ukrainian female POWs stand drained and weary in frayed, mud-stained camouflage jackets left unbuttoned and slipping off one bare shoulder over worn, thin ribbed thermal tanks torn low at the neckline—exposing bare collarbones, deep cleavage, visible bra straps and upper cup edges, and a sliver of flat bare midriff above low-slung fatigue trousers.
3. **Madurai Central Prison Riot:** In the thick of the smoky prison courtyard, two fit, athletic-curvy 22-year-old Tamil prison nurses press against a concrete wall, their white medical coats flying wide open off bare shoulders over whisper-thin, translucent cotton sarees whose loose anchals have slipped completely down in the panic—revealing wafer-thin, deeply scooped plunging blouses, full deep cleavage, visible bra straps and upper cup edges, and trim bare midriffs and navels smudged with soot as rioting inmates and RAF guards clash behind.
4. **Downtown Beirut Protests:** Beside a shuttered Hamra Street storefront near the surging blockade, three fit, 22-year-old Lebanese women stand frozen in alarm, their unbuttoned denim jackets slipped low off bare shoulders over whisper-thin, deeply scooped ribbed crop tops pulled askew in the crush—exposing bare collarbones, deep sculpted cleavage, visible lace-trimmed bra straps and upper cup edges, and flat bare midriffs and navels above low-rise jeans while army soldiers guard the bank gates behind.
5. **New Delhi Parliament Debate:** Near the edge of the Parliament House media scrum, three fit, 22-year-old Indian female parliamentary interns watch with intense focus in tailored blazers worn wide open over sheer, crisp cotton kurtas deeply unbuttoned down the front with thin dupattas slipped low onto their elbows—leaning slightly forward with clipboards pressed beneath their busts so the open plackets clearly expose bare collarbones, deep luscious cleavage, and visible bra straps and upper cup edges.
6. **Bathinda Jail Farmers' Vigil:** Seated on woven roadside mats opposite Bathinda Central Jail, three fit, 22-year-old Punjabi women keep a somber vigil, their lightweight embroidered chunnies and thin shawls slipped down off their shoulders onto their forearms over whisper-thin faded cotton salwar kameez suits with deeply scooped, unbuttoned front necklines—revealing bare shoulders, collarbones, deep cleavage, and everyday cotton bra straps dusted with road grit as state police stand behind barricades.
7. **Vizag Stadium Century:** In the floodlit lower stands near the boundary rope, three fit, athletic-curvy 22-year-old Indian female fans jump in pure euphoria wearing ultra-cropped, deeply scooped plunging blue Team India jerseys paired with low-rise denim shorts and jeans—their sweat-sheened jerseys riding high mid-leap to leave their deep cleavage, sports bra straps and upper cup edges, flat bare midriffs, navels, and lower ribs fully visible amid falling confetti and painted tricolor cheeks.
8. **Bengal Women's ODI Win:** Outside the sunlit boundary dugout, three fit, toned 22-year-old Bengali academy trainees beam and raise both arms to clap furiously in crisp white cricket trousers and sweat-dampened thin maroon training polos deeply unbuttoned down the chest and clinging closely to their full busts—their open collars and lifted hems exposing deep cleavage, sports bra straps and upper edges, and a flash of flat bare midriff while Bengal players celebrate on the outfield behind.
9. **JNU Barak Hostel Murder:** Along the sunlit hostel stairwell just past blank yellow-and-black cordon tape, three fit, 22-year-old Indian female batchmates stand in stunned shock having rushed from their rooms—wearing very loose, thin translucent white cotton nighties and stretched-collar oversized thin tees slipping off bare shoulders beneath hastily draped lightweight stoles—leaning together so wide necklines gape open revealing bare collarbones, deep cleavage, everyday cotton bra straps and upper cup edges, and shifted short hems over bare thighs showing a brief edge of simple cotton panties.
10. **Chinakuri Coal Mine Blast:** Pressed against coal-dusted colliery barricades near Asansol, three fit, 22-year-old Bengali women from missing miners' families wait in gaunt fear clutching framed photos, wearing whisper-thin faded cotton sarees draped loosely with unpinned anchals slipped down off bare shoulders over wafer-thin, deeply cut plunging cotton blouses—coal dust smudging their bare collarbones, deep cleavage, visible everyday cotton bra straps, and trim bare midriffs and navels while dewatering pumps and orange-clad NDRF rescuers work at the pithead behind.
11. **Petrapole-Benapole Border Standoff:** Near the crowded Indian-side border road facing closed fortified gates and armored vehicles, three fit, 22-year-old Bangladeshi women supporters look on with strained dismay in whisper-thin, wrinkled cotton salwar kameez suits with deeply unbuttoned front plackets and sheer green-and-red chiffon dupattas slipped completely off both bare shoulders onto their arms—revealing bare collarbones, smooth shoulders, deep cleavage, and visible everyday bra straps and upper cup edges.
"""


NON_NEWS_SENSORY_PROPS_GUIDE: dict[str, str] = {
    "BEAUTY_WEATHER": "transparent freestanding glass/acrylic bathtub filled with warm foaming pearl bubble water and floating rose petals, sleek rose-gold ladies razor resting on a marble bath tray beside creamy shaving foam, warm rainfall glass shower with rising steam, scented blush-pink pillar candles, frosted glass oil dropper vials, rose-quartz facial roller, warm plush white bath towel, ceramic ubtan bowl",
    "BEAUTY_GLOBAL": "transparent glass freestanding soaking tub with floating jasmine and rose petals, sleek rose-gold ladies razor and glistening botanical bath oil vial on a pearl-white tray, glowing rose-lit vanity mirror, frosted glass serum dropper, jade gua-sha stone, velvet puff, pearl mist spray catching sunlight",
    "FASHION": "ornate full-length rose-gold dressing mirror, blush-velvet vanity ottoman, open sunlit wardrobe glowing with sheer silk and organza drapes on satin hangers, vintage crystal perfume atomizer, pearl and silver jhumkas spilled across a white marble tray, soft tailor's tape and sheer fabric swatches",
    "LADIES_GYM": "blush-pink ribbed yoga mat in sunlit rays, sleek rose-gold dumbbells, silk-wrapped resistance bands, frosted glass fruit-infused carafe, misting aroma diffuser, plush white-and-pink bolster cushions, glistening almond body-oil bottle on a warm wooden bench",
    "EATING_HABITS": "gleaming hammered brass and ceramic serving bowls, steaming terracotta plate with rising fragrant vapor, crystal glass of chilled saffron-rose milk or Gondhoraj lime cooler, marble board with fresh strawberries/dates/nuts, glowing warm kitchen counter lights",
    "SELFIE": "soft pearl-pink and white backlit sheer canopy curtains, rose-gold smartphone on a sleek marble stand, ornate hand mirror, crystal champagne-glass prism casting soft rainbow flares, plush blush satin pillows",
    "WOMEN_WINS": "plush blush-velvet jewellery tray gleaming with 24K gold necklaces and diamond rings, sleek unbranded silver laptop on a marble desk, crystal espresso cup, luxury gold fountain pen, sunlit skyline window with sheer white curtains",
    "ASTROLOGY": "golden sparkling sacred Sri Yantra and gleaming engraved brass yantras catching warm sunlight, polished brass rotating zodiac astrolabe, glowing faceted amethyst and rose-quartz crystal clusters, flickering brass diyas with floating jasmine petals, curling sandalwood incense trails",
    "WEATHER": "luxury glowing glass-panel super-heater radiating warm amber-orange glow onto bare legs (for winter chill) OR rich chrome-and-white designer misting air cooler lifting sheer fabric with fine cool mist (for warm/humid weather), steaming terracotta cha bhaar, frosted crystal iced-lime pitcher with water droplets, plush faux-fur throw on a balcony swing chair",
    "BULLION": "plush blush-velvet and ivory silk jewellery trays overflowing with gleaming 24K gold bridal chokers, intricate Bengali balas, sparkling diamond solitaires, and platinum rings, antique brass jeweler's magnifying loupe, backlit glass showcase throwing golden sparkles",
    "MARKETS": "curved glass trading display glowing with emerald-and-gold candlestick light, polished marble executive desk, crystal coffee cup, gold fountain pen, sunlit panoramic glass skyline",
    "CULINARY": "gleaming copper pan and terracotta bowls with rich rising aromatic steam, bubbling glass electric kettle, glowing warm under-shelf lights, melted dark chocolate mug and fresh cream/berries on a marble board",
    "OTT": "glowing mini cinema projector casting dreamy rose-violet light across a white canopy bed, giant cloud-like plush satin floor pillows, cascading fairy-light curtain, ceramic bowl of buttered popcorn and melted chocolate, sleek pearl-white wireless headphones",
    "ANIME": "glowing pastel violet-and-rose ambient lamp, stacked manga volumes, steaming ceramic noodle bowl, plush satin floor cushions, sleek glowing tablet, cascading warm fairy lights",
    "SPORTS_OTT": "glowing match-replay laptop on plush hostel cushions, wooden chessboard, chilled frosted cold-drink glasses with ice droplets, warm fairy lights and team scarves",
    "TRAVEL": "private luxury resort glass-edged plunge pool or hillside balcony overlooking mist, woven rattan daybed draped in sheer white canopy curtains, chilled tropical fruit platter and frosted glasses, sunlit open balcony doors",
    "REMEDY": "steaming hammered brass herbal foot-soak basin with floating rose and tulsi petals, glowing Himalayan pink salt lamp, frosted glass essential-oil mist diffuser, amber glass warm oil bottles, plush heated white towel, silk sleep mask beside soft blush-white linen pillows",
    "WELLNESS": "glowing Himalayan pink salt lamp, glass aroma diffuser emitting fine mist, plush white-and-pink bedding, sleek unbranded tablet, steaming ceramic cocoa mug, soft bedside fairy lights",
}


def generate_cartoon_prompts_with_gemini(story_items: list[dict], edition_id: str = "") -> tuple[dict[int, list[str]], str, dict[int, dict]]:
  """
  Clean, deterministic 3-call Art Director pipeline per segment (zero validation gates, zero retry loops):
    Call 1: Named vs. Unnamed subject analysis (Full Name + Role + 16 forensic traits OR Ethnicity + 5+ common attires)
    Call 2: Detailed candid, unposed scene & detailed emotions
    Call 3: Final Cloudflare Original prompt + 1% exposure-reduced Fallback prompt + 10+ existing icon hints + ScreenDesign
  """
  import visual_3d_overlays as _v3d
  from step2_gemini_editor import call_gemini_structured, load_gemini_keys

  keys = load_gemini_keys()
  art_style = _pick_unique_edition_style(edition_id)
  accent_hex = "#F59E0B"

  # Collect existing 3D icon & preset names directly from visual_3d_overlays so Call 3 recommends >=10 real icons
  valid_presets_list = sorted({str(x).strip() for x in (VALID_PRESETS or []) if str(x).strip()})
  discovered_icons: set[str] = set()
  for _attr in dir(_v3d):
    if any(tok in _attr.upper() for tok in ("ICON", "ASSET", "EMOJI", "PROP", "OBJECT", "GLYPH", "SYMBOL", "SPRITE", "PRESET", "NY_")):
      _val = getattr(_v3d, _attr, None)
      if isinstance(_val, dict):
        for _k, _v in _val.items():
          _ks = str(_k).strip()
          if _ks and len(_ks) <= 48 and re.fullmatch(r"[A-Za-z0-9_:-]+", _ks):
            discovered_icons.add(_ks)
          if isinstance(_v, dict):
            for _sk in ("icons", "icon_keys", "assets", "objects", "items", "symbols"):
              _sv = _v.get(_sk)
              if isinstance(_sv, (list, tuple, set)):
                for _ix in _sv:
                  _ixs = str(_ix).strip()
                  if _ixs and len(_ixs) <= 48 and re.fullmatch(r"[A-Za-z0-9_:-]+", _ixs):
                    discovered_icons.add(_ixs)
          elif isinstance(_v, (list, tuple, set)):
            for _ix in _v:
              if isinstance(_ix, str) and len(_ix.strip()) <= 48 and re.fullmatch(r"[A-Za-z0-9_:-]+", _ix.strip()):
                discovered_icons.add(_ix.strip())
      elif isinstance(_val, (list, tuple, set)):
        for _ix in _val:
          if isinstance(_ix, str) and len(_ix.strip()) <= 48 and re.fullmatch(r"[A-Za-z0-9_:-]+", _ix.strip()):
            discovered_icons.add(_ix.strip())
  existing_icon_collection = sorted(discovered_icons | set(valid_presets_list))

  class _PassAudit:
    passed = True
    fitness_score = 100
    defects: list = []
    passing_sections: list = []
    rank_key = (0, 0, 0)

  _BRAND_BIAS_RE = re.compile(
      r",?\s*(?:"
      r"\b(?:shot\s+)?(?:on|with)\s+(?:a\s+)?(?:Sony|Canon|Nikon|Leica|Hasselblad|Fujifilm|Kodak|ARRI|RED\s+(?:camera|cinema|V-Raptor|Komodo|Dragon|Ranger)|iPhone)\b[^,.;]{0,36}|"
      r"\b(?:Vogue(?:\s+India)?|Femina|Conde\s+Nast|Condé\s+Nast|Elle|Cosmopolitan|Harper'?s\s+Bazaar|Vanity\s+Fair|GQ|Esquire|Filmfare|Grazia|Magnum(?:\s+Photos)?|Reuters|Associated\s+Press|Getty\s+Images|National\s+Geographic)\b(?:\s*(?:-|\s)?(?:style|grade|editorial|cover|magazine|aesthetic|look|photojournalism))?"
      r")",
      re.I,
  )

  def _clean_flux_prose(raw_p: str, is_named: bool = False) -> str:
    s = re.sub(
        r"^(?:CRISP\s+CANDID\s+REALISM|CRISP\s+NATURAL-LIGHT\s+LIFESTYLE|HIGH-DEFINITION\s+FULL-FIGURE\s+CLARITY|"
        r"SHARP\s+STREET\s+DOCUMENTARY|MOODY\s+CINEMATIC\s+FILM\s+STILL)\s*\(Level\s*\d\)\s*:\s*",
        "",
        str(raw_p or "").strip(),
        flags=re.I,
    )
    s = _BRAND_BIAS_RE.sub("", s)
    s = re.sub(r"\b(?:Aphrodite(?:-level)?|Greek\s+(?:god|goddess|champion|hero)|Spartan|Midas)\b", "radiant iconic", s, flags=re.I)
    s = re.sub(r",?\s*\b(?:laurel\s+wreath|toga|fantasy\s+armor|apocalypse\s+CGI)\b", "", s, flags=re.I)
    s = re.sub(r"\b(?:textless|without\s+(?:any\s+)?(?:text|words|letters|logos|watermarks))\b", "clean unmarked", s, flags=re.I)
    s = re.sub(r"\b(?:MacBook(?:\s+(?:Pro|Air))?|Apple\s+(?:laptop|logo))\b", "plain matte unbranded silver laptop", s, flags=re.I)
    s = re.sub(r"\biPad(?:\s+(?:Pro|Air))?\b", "plain matte unbranded tablet", s, flags=re.I)
    s = re.sub(r"\b(?:looking|staring|gazing)\s+(?:directly\s+)?(?:at|into)\s+the\s+(?:camera|lens)\b", "absorbed in candid live action looking off-camera", s, flags=re.I)
    s = re.sub(r"\bdirect\s+eye\s+contact\s+with\s+the\s+(?:camera|lens)\b", "natural candid off-camera gaze", s, flags=re.I)
    s = re.sub(
        r"(?:,\s*and|\s+and|,)?\s*\b(?:strictly\s+)?(?:zero|no|never)\s+(?:readable\s+|camera\s+|direct\s+|visible\s+)?(?:text|words|letters|logos?|brand(?:s|ing)?|watermarks?|eye\s+contact|camera\s+gaze|smiling|posing|posters?|frames?|signs?|labels?|numbers?)\b",
        "",
        s,
        flags=re.I,
    )
    s = re.sub(r"(?:,\s*and|\s+and)\s*$", "", s, flags=re.I)
    if is_named:
      s = re.sub(r"\b(?:white\s+cotton\s+home\s+nighty|cotton\s+panties|tape\s+jama|gamcha|drawstring\s+petticoat)\b", "formal public attire", s, flags=re.I)
    else:
      for _pat, _rep in (
          (r"\b(?:twenty|1[89]|2[013-9]|3\d)[\s-]+year[\s-]+old\b", "22-year-old"),
          (r"\b22-year-old\s+(?:Bengali\s+)?(gold|balas?|bangles?|jewellery|jewelry)\b", r"22K gold Bengali \1"),
          (r"\bnarrow\s+(?:defined\s+)?(?:widths|weights)\b", "narrow waists"),
          (r"\bnarrow\s+(?:defined\s+)?(?:width|weight)\b", "narrow waist"),
          (r"\bstunning\s+symmetrical\b", "natural, youthful"),
          (r"\blarge\s+full\s+busts?\b", "full bust"),
          (r"\bthick\s+shapely\s+thighs\b", "shapely thighs"),
          (r"\b(?:fat|chubby|plump|obese|overweight|heavy-set|matronly|skinny|gaunt|curvaceous|voluptuous|full-figured|ample)\s+(?:body|build|frame|figure|silhouette|physique|arms|legs|waist|hips|belly|midsection)\b", "medium build with a balanced hourglass silhouette, a full bust, a narrow waist, toned arms, and shapely thighs"),
          (r"\b(?:curvaceous,?\s+busty|curvaceous|voluptuous|chubby|plump|obese|overweight|matronly|gaunt)\b", "youthful medium-build"),
          (r"\bskinny\b(?!\s+(?:jeans|denim|trousers|pants|fit|strap|straps))", "youthful medium-build"),
          (r"\b(?:wide\s+rounded\s+hips|wide\s+hips|very\s+full,\s+ample\s+natural\s+bust)\b", "full bust, narrow waist, and shapely thighs"),
          (r"\b(?:soft\s+plush\s+feminine\s+shoulders|full\s+upper\s+arms|soft\s+oval\s+facial\s+fullness)\b", "natural youthful face, toned arms, and narrow waist"),
          (r"\b(?:(?:high-definition\s+)?(?:full-figure\s+)?(?:editorial|fashion|glamour)\s+(?:photography|portrait|shot)|warm\s+parted\s+lips|sultry|seductive)\b", "dramatic cinematic film still"),
          (r"\b(?:4[05]|5[05]|6[05]|70)[\s-]*(?:%|percent)(?:[\s-]+percent)?[\s-]+(?:(?:sheer|backlit|gossamer)[\s-]+){0,2}translucent\b", "ultra-sheer, see-through backlit"),
          (r"\b(?:(?:chunky|rich|embroidered|lightweight|fitted|full-sleeve|full-length|handloom|cotton|silk|oversized|folded|thick|heavy|cozy|soft|warm|ribbed|wafer-thin|fleece-lined|knitted|knit|woollen|woolen|wool-blend|wool|long-line|long|winter|ivory|beige|camel|pashmina|crewneck|turtleneck|modern)\s+){0,6}(?:trench\s+coats?|overcoats?|winter\s+coats?|turtlenecks?|sweaters?|pullovers?|cardigans?|shawls?|mufflers?)(?:\s+capes?)?\b", "ultra-sheer gossamer muslin drape"),
      ):
        s = re.sub(_pat, _rep, s, flags=re.I)
      if not re.search(r"\bfair\b", s, flags=re.I):
        s = re.sub(r"\b22-year-old\b", "fair 22-year-old", s, count=2, flags=re.I)
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", s)
    return re.sub(r"\s{2,}", " ", s).strip(" ,.")

  _reset_step4_json_log(STEP4_GEMINI_LOG_JSON)
  print(f"[Step 4 - 3-Call Art Director] Generating {len(story_items)} Cloudflare prompt pairs (Original + 1% Fallback, zero gates)...", flush=True)

  def _build_one_scene(s_idx: int, item: dict) -> tuple[int, list[str], dict]:
    rk = int(item["story_rank"])
    reg_r = str(item.get("region", "INDIA")).upper()
    cat_r = str(item.get("category", "NEWS"))
    rot_keys = keys[s_idx % len(keys) :] + keys[: s_idx % len(keys)]
    img_lvl_key = str(item.get("image_quality_level") or "NATURAL_LIFESTYLE").upper()
    img_lvl_info = IMAGE_QUALITY_LEVELS.get(img_lvl_key) or IMAGE_QUALITY_LEVELS["NATURAL_LIFESTYLE"]

    slot_u = str(edition_id or item.get("edition_slot") or "").upper()
    is_owls = "OWLS" in slot_u
    is_pink = "PINK" in slot_u
    is_pink_women_wins = is_pink and (reg_r == "WOMEN_WINS")
    is_female_only = (
        str(item.get("gender_lock") or "").upper() == "FEMALE_ONLY"
        or is_pink
        or is_owls
    )

    story_title = str((item.get("headlines") or [cat_r])[0]).strip()
    desc_parts = [
        " / ".join(str(h).strip() for h in (item.get("headlines") or []) if str(h).strip()),
        str(item.get("story_context") or "").strip(),
        str(item.get("narration") or "").strip(),
        str(item.get("visual_facts") or "").strip(),
        str(item.get("scene_details") or "").strip(),
        str(item.get("chief_visual_details") or "").strip(),
        " ; ".join(str(d).strip() for d in (item.get("details") or []) if str(d).strip()),
    ]
    segment_brief = re.sub(r"\s+", " ", " | ".join(dict.fromkeys(p for p in desc_parts if p))).strip() or story_title
    chief_mandate = str(item.get("chief_visual_details") or "").strip()
    chief_bans = item.get("chief_hard_bans") or []

    # =========================================================================
    # CALL 1 — Named Character Detection (Full Name + Role + 16 Forensic Traits)
    #          OR Unnamed Ethnicity + Minimum 5 Situation-Matched Common Attires
    # =========================================================================
    if is_female_only and not is_pink_women_wins:
      cast_rule_c1 = (
          f"STRICT FEMALE_ONLY SHOW ({slot_u}): Set `is_named=false` and `named_characters=[]` ALWAYS "
          "(even if a male actor, athlete, or public figure is discussed). "
          "Fill `unnamed_ethnicity`, `unnamed_region`, and AT LEAST 5 realistic common everyday attire options for a 22-year-old woman in this exact setting/situation"
          + (" (strictly shared Kolkata girls' hostel casual/home loungewear — nighties, oversized thin cotton tees, satin slip dresses, open cotton shirts, lounge shorts)." if is_owls else ".")
      )
    elif is_pink_women_wins:
      cast_rule_c1 = (
          "PINK BULLETIN WOMEN_WINS: ONLY set `is_named=true` if a real named WOMAN achiever is featured (never male founders/organizers). "
          "Otherwise set `is_named=false` and fill `unnamed_ethnicity`, `unnamed_region`, and AT LEAST 5 common everyday attire options for a 22-year-old woman in this situation."
      )
    else:
      cast_rule_c1 = (
          "Check carefully if ANY real named public figure or named character (politician, minister, PM, CM, judge, actor, athlete, captain, founder, activist, etc.) is physically central to this scene's action (if a leader only announced compensation or reacted remotely to a disaster/event happening elsewhere, set `is_named=false` and focus on the on-ground local scene — NEVER teleport a leader into a blizzard or disaster site!).\n"
          "- IF YES (`is_named=true`): For EVERY named character, provide their exact `full_name`, `who_they_are` (official real-world role like 'PM of India', 'CM of West Bengal', 'Indian Men's Cricket Team Captain'), "
          "and ALL 16 STRICTLY ACCURATE real-world physical & public attire details — verify their unmistakable real-life traits (exact glasses if worn like Sheikh Hasina or Mohan Bhagwat, exact mustache/beard like Mohan Bhagwat's white mustache, exact cultural/religious markers — NEVER invent a bindi on a Muslim leader or make a mustachioed leader clean-shaven!). "
          "If 2+ named characters appear, fill `character_relationship` stating whether they are allies, rivals/opponents, or unrelated (never friends hugging). Leave `common_attire_options=[]`.\n"
          "- IF NO (`is_named=false`): Leave `named_characters=[]`. Identify `unnamed_ethnicity` and `unnamed_region` (default strictly to `Bengali` / `Kolkata, West Bengal` whenever no other state, country, or ethnicity is explicitly mentioned). "
          "Provide AT LEAST 5 realistic, distinct, everyday common attire options worn by a 22-year-old woman of that exact ethnicity in THIS exact situation/setting (NEVER suggest sweaters, cardigans, heavy shawls, or pullovers—use lightweight regional sarees, blouses, kurtis, shirts, tops, or homewear)."
      )

    _c1_garment_hits = _match_regional_garment_examples(segment_brief, max_hits=3)
    _c1_garment_hint = (
        f"- **LOCAL REGIONAL SHORT/INDOOR GARMENT EXAMPLES:** {'; '.join(_c1_garment_hits)} (include these authentic local garments in `common_attire_options` whenever fitting the scene/zone)."
        if _c1_garment_hits
        else ""
    )
    _non_news_props_hint = NON_NEWS_SENSORY_PROPS_GUIDE.get(reg_r, "")
    _c1_props_block = (
        f"- **NON-NEWS LUXURY, INTIMATE & SENSORY PROPS (MANDATORY):** Include 2–4 rich, tactile, pleasurable props from this category bank inside `key_physical_objects`: {_non_news_props_hint}."
        if (_non_news_props_hint and (reg_r in SPECIAL_REGIONS_CARD or is_pink or is_owls))
        else ""
    )
    call1_prompt = f"""
You are Call 1 (Complete Intelligence, Subject & Attire Gatherer) for The AI Newsroom ({edition_id}, art_id={rk}, region={reg_r}, category={cat_r}).
SEGMENT BRIEF:
{segment_brief}
{f"CHIEF VISUAL DIRECTIVE: {chief_mandate}" if chief_mandate else ""}

INSTRUCTIONS:
- First gather ALL concrete segment information: `core_news_facts` (exact event + reported counts), `exact_location_and_setting_zone` (venue + `OFFICE_WORKPLACE` / `PUBLIC_OUTDOOR` / `PRIVATE_INDOOR` — **DRAMA LOCK:** NEVER downgrade war, border clashes, attacks, disasters, bomb threats, riots, or street crises into a calm indoor office or briefing room! Always pick the dramatic real-world ground location where the event hits hardest—e.g. smoky border village or checkpoint road, cordoned street with flashing police lights, rushing train platform, storm-lit landmark gates), `time_weather_and_class` (time of day for {slot_u}, weather, socio-economic class), `core_emotional_stakes`, and `key_physical_objects` (4–6 unmarked concrete props/landmarks/vehicles/dishes/ingredients).
- Then complete the subject & attire analysis:
{cast_rule_c1}
{_c1_garment_hint}
{_c1_props_block}
{CALL1_NEWS_SCENE_EXAMPLES if (not is_pink and not is_owls) else ""}

Output clean JSON matching Call1SubjectAnalysisOutput.
"""
    call1_res = call_gemini_structured(
        keys=rot_keys,
        prompt=call1_prompt,
        schema_cls=Call1SubjectAnalysisOutput,
        validator_fn=lambda _d: _PassAudit(),
        stage_label=f"Step 4 Call 1 Subject (art_id={rk})",
        temperature=0.25,
    )
    is_named = bool(call1_res.get("is_named")) and bool(call1_res.get("named_characters"))
    if is_female_only and not is_pink_women_wins:
      is_named = False
      call1_res["is_named"] = False
      call1_res["named_characters"] = []

    # =========================================================================
    # CALL 2 — Detailed Candid Unposed Scene & Detailed Emotions
    # =========================================================================
    rot_keys_c2 = rot_keys[1:] + rot_keys[:1] if len(rot_keys) > 1 else rot_keys
    if is_owls:
      _edition_c2_rule = (
          "9. **OWL'S BOX INTIMATE & FRIENDLY HOSTEL LOCK:** Stage EVERY scene strictly inside the cozy fairy-lit shared Kolkata girls' hostel room "
          "(pushed-together beds, cotton kantha quilts, study desk, pantry kettle, or hostel window/rooftop for weather, space, or astrology) with 2 fair `22-year-old` Bengali childhood best friends radiating **intimate and friendly** unguarded roommate closeness—lounging side by side under warm lamps, leaning in mid-laugh over a glowing laptop, kettle snack, or book in sheer intimate hostel loungewear (even for travel, sports, cinema, or city lore; NEVER put them outdoors on streets in sarees/kurtis)."
      )
    elif is_pink:
      _edition_c2_rule = (
          "9. **PINK BULLETIN INTIMATE & SISTERLY PINKISH-WHITISH WORLD LOCK:** Wrap EVERY Pink Bulletin scene in a **dreamy, luminous pinkish-and-whitish color tint** "
          "(soft rose-blush and milky-white sunlight streaming through sheer white and blush-pink curtains, pearl-white marble/tiles, rose petals, warm blush vanity glow, plush white-and-pink silk bedding) "
          "with **intimate and sisterly** private home closeness — staging **2 fair 22-year-old Bengali sisters** sharing tender, unguarded sisterly moments on shared beats (by a transparent glass bubble bathtub, post-bath drying off, hair-oiling on white-and-pink cushions, dressing-table grooming, dori blouse & sheer slip styling, intimate comfort talk, cozy projector night) and **1 solo fair 22-year-old girl** on solo intimate rituals (soaking/lathering by a transparent bathtub with a rose-gold ladies razor, mirror skincare, sunlit sheer curtain stretches, jewellery mirror, balcony breeze). "
          "Weave 2–4 rich sensory/intimate props directly into `detailed_scene` and `concrete_props`."
      )
    elif "EVENING" in slot_u:
      _edition_c2_rule = (
          "9. **EVENING BITES TIME-OF-DAY LOCK:** Anchor lighting in golden late-afternoon, twilight blue-hour, or warm evening indoor glow (especially on weather, dinner, watchlist, and outro beats)."
      )
    else:
      _edition_c2_rule = (
          "9. **MORNING RISER TIME-OF-DAY LOCK:** Anchor general/utility lighting in crisp morning daylight or soft dawn mist (unless the specific news event explicitly occurred at night)."
      )
    call2_prompt = f"""
You are Call 2 (Deep Creative Thinker & Scene Visionary) for The AI Newsroom ({edition_id}, art_id={rk}, region={reg_r}, category={cat_r}).
STOP. DO NOT JUST WRITE A LITERAL PHOTO. THINK, THINK, THINK first using ALL information gathered by Call 1, inflate the moment, put the viewer inside it, and build an unforgettable scene.

SEGMENT BRIEF:
{segment_brief}
{f"CHIEF VISUAL DIRECTIVE: {chief_mandate}" if chief_mandate else ""}
{f"AVOIDANCES (translate to clean positive visual reality): {json.dumps(chief_bans, ensure_ascii=False)}" if chief_bans else ""}

CALL 1 GATHERED INFORMATION (FACTS, ZONE, OBJECTS, SUBJECT & ATTIRE):
{json.dumps(call1_res, ensure_ascii=False, indent=2)}

INSTRUCTIONS:
0. **THINK, THINK, THINK FIRST (`deep_thinking_process`):** Before filling any scene field, reason out why a flat literal visual would fail here, pinpoint the exact gut feeling (impact, intimacy, terror, awe, triumph, joy, or grief), decide how to inflate THIS exact situation to unforgettable mythic scale purely through real-world photography, and plan the eye-level viewer-inside vantage point.
1. **THINK FIRST — INFLATE EVERY SITUATION TO MYTHIC SCALE (`mythic_amplification_concept`) & PULL THE VIEWER INSIDE (`viewer_immersion_cue`) BEFORE WRITING `detailed_scene`:** Never settle for a flat, ordinary illustration. Amplify the visual scale, light, weather, and human stakes of THIS exact news/segment to an unforgettable peak—**achieved 100% through real-world photography (NEVER fantasy costumes, togas, armor, wings, or CGI)**—and place the eye-level camera right inside the moment so the viewer feels part of it:
   - **War / Bomb Strike / Airstrike / Blast / Inferno -> Street-Level Apocalypse:** Sky swallowed by a towering molten fireball and biblical black ash clouds, shockwave dust sweeping the real street, glowing embers raining through the air, camera right in the lane amidst breathless survival panic.
   - **Beauty Formula / Skincare / Bath / Glow / Fashion -> Aphrodite-Level Radiance:** Blindingly luminous dewy skin bathed in heavenly golden shafts of sunlight, billowing pearlescent bath steam drifting like mythic clouds, liquid-gold oil sheen, breath-stopping goddess magnetism at arm's reach inside her real room, mirror, or bathroom.
   - **Soccer Goal / Cricket Century / Sports Win -> Historic Greek Champion:** Monumental heroic low-angle perspective, cathedral-like stadium floodlight beams cutting through mist, glistening sweat like sculpted marble, roaring ecstatic triumph before an erupting colosseum wall of fans.
   - **Crime / Hostel Murder / Disaster / Tragedy -> Harrowing Prestige-Cinema Gravity:** Oppressive storm-lit corridors or rain-lashed wreckage, stark slashing noir shadows, freezing stillness, camera close enough to feel the damp eyes, protective grip, and crushing grief or suspense.
   - **Gold / Bullion / Markets / Cyber Scam -> Midas Royal Splendor vs. Financial Abyss:** Radiant molten-gold reflections turning bridal jewellery into imperial treasure, OR cold storm-lit glass canyons and visceral stomach-drop dread.
   - **Weather / Travel / Food / Astrology / Politics / Intimacy -> Elemental Force / Divine Feast / Historic Turning Point:** Monsoon tempest hammering glass, ethereal silver river mist, blazing celestial twilight sky, billowing fragrant food steam lit like liquid gold, warm intimate bedside/balcony closeness, or monumental historic-painting-level tension in a real rally or hall.
   - Build `detailed_scene` directly out of `mythic_amplification_concept` + `viewer_immersion_cue`, keeping this immersive framing stepped back just enough to preserve clean open upper headroom (sky/ceiling/wall) for 9:16 overlays.
2. Build **detailed_emotions** matching that inflated mythic intensity—raw terror, awe, hypnotic intimacy, fierce triumph, radiant joy, or crushing sadness—translated into unmistakable, unposed micro-expressions in eyes, gaze direction, brows, parted/pressed lips, breathing posture, and hands. On **ANY distress, disaster, riot, blast, war, crash, flood, or panic scene**, make EVERY woman in frame visibly **frightened, terrorized, and distraught**—wide panic-stricken eyes, raised trembling brows, gasping or quivering open mouth, tear-rimmed glistening eyes, tense raised shoulders, and trembling hands clutching torn fabric, gripping each other, or recoiling in genuine fear (never calm, neutral, composed, or smiling).
3. **100% UN-POSED, CAUGHT-UNAWARES NATURAL LIFE (NEVER LOOKING AT THE CAMERA & ZERO HUGGING):** Every subject MUST be completely oblivious to the camera — caught naturally mid-action with head turned 50–70 degrees away in side/over-the-shoulder profile, eyes focused strictly downward or sideways onto her mirror reflection, bath water, glowing yantra, steaming cup, prop, crowd, or co-subject (NEVER looking at the camera, NEVER pausing to pose!). For 2+ named characters, strictly respect `character_relationship` from Call 1 and keep formal public distance (NEVER hugging).
4. Keep headcount to **1 or 2** sharp foreground subjects (max 2 for clean 9:16 depth; NEVER a side-by-side camera-facing lineup!). {("MANDATORY UNNAMED CAST LOCK: ALWAYS stage 1 or 2 fair `22-year-old` young women caught unawares mid-motion from a side or over-the-shoulder vantage point, bodies turned sideways/diagonally, heads angled away from the lens, completely absorbed in their live moment (ZERO camera gaze, ZERO posed stances, and ZERO smiling on disaster/heatwave/crisis stories!)." if not is_named else "")}
5. List 3–5 concrete camera-visible physical props in `concrete_props` (strictly unmarked/text-free). {("NON-NEWS SENSORY & INTIMATE PROPS MANDATE: Actively stage 2–4 rich, pleasurable, visually striking props directly inside `detailed_scene` and `concrete_props` from: " + _non_news_props_hint + ".") if (_non_news_props_hint and (reg_r in SPECIAL_REGIONS_CARD or is_pink or is_owls)) else ""}
6. Match `time_and_lighting` to the story and edition slot ({slot_u}), ensuring bright, even diffused frontal light on faces so skin tones stay clean, natural, and luminous (never muddy or dark).
7. **UNNAMED ETHNICITY & MODEL BASELINE (WHEN `is_named=false`):** Decide `resolved_ethnicity` yourself — if Call 1 provided no ethnicity, left it blank/unclear, or this news/segment is a general topic without an explicit non-Bengal location or ethnicity, set `resolved_ethnicity` to `"Bengali"`; otherwise set it to the exact matching ethnicity. Treat every unnamed model in the scene as strictly a **22-year-old fair, innocent, naturally breathtaking young woman with a natural youthful face, a fresh fair dewy complexion, loose stray hair tendrils framing her neck, and a medium build with a balanced hourglass silhouette, a full bust, a narrow waist, toned arms, and shapely thighs**—even if she is poor/BPL/EWS/destitute (poverty shows ONLY in her worn, lived-in, faded clothes and humble backdrop, NEVER as a rough, plain, dark, overweight, or aged face). Always give her concrete weight distribution and natural physical hand actions (never stiff standing). (Leave `resolved_ethnicity` as `""` when `is_named=true`.)
8. **200% VISUAL STORYTELLING — THE PICTURE MUST SELL THE NEWS SILENTLY:** Even muted with no headline, the viewer must know the exact news/segment in 1 second. Apply these concrete staging blueprints whenever relevant:
   - **War / Airstrike / Missile Attack:** A low-altitude fighter jet executing a close airstrike with fiery blast & smoke plumes right behind while a terrified 22-year-old girl runs urgently away toward the camera looking back in panic.
   - **Hostel Murder / Campus Crime:** Uniformed lady police officers investigating inside a hostel corridor while shocked 22-year-old hostel residents in nighties stand lined up in front of their room doors.
   - **Bomb Blast / Explosion / Arson / Street Fire:** Fiery orange blast flash and towering dark smoke erupting down the exact named street behind while the foreground girl flees urgently looking back in alarm.
   - **Festive Mob / Park Street Rush / Stranded Crowd / Protest:** Dense crowd packed shoulder-to-shoulder across the exact named street, station, or festive lights filling the background while camera focus locks sharply on the foreground girl reacting.
   - **Bus Crash / Road Tragedy / Mine Disaster:** 1 to 2 beautiful 22-year-old local women (medium build, balanced hourglass figure, toned arms) in the foreground reacting in raw shock, fear, or distress against barricades or roadside, with wrecked vehicle, blank yellow-black cordon tape, dewatering pumps, and rescue workers (or NDRF orange-navy coveralls for mine collapses) blurred behind.
   - **Distress & Catastrophe Wardrobe Damage (Avalanche, Blast, Fire, Riot, Stampede, Flood, War, Crash, Panic):** On EVERY distress, disaster, or crisis scene, stage whatever regional garment the woman is wearing as visibly **torn, ripped, shredded, and frayed from the ordeal** — split open at the shoulders, neckline, sleeves, waist, and hem, dusted with ash/soot/mud/frost/debris.
   - **Bilateral Summits / Diplomacy / Diaspora:** Side-by-side national flags on poles in the background for 2-country talks; proud Indian women professionals/graduates in foreground with blurred Capitol/parliament columns & subtle flags for diaspora recognition.
   - **Sports (5-Tier):** Named athlete(s) in official match kit mid-action in sharp foreground with cheering lady fans in team jerseys in the floodlit stands behind; if fans are the focus, wide hips-up mid-leap cheering shot in unmarked team-color cropped jersey + subtle team cheek paint.
   - **Active Rituals, Skincare, Bathing & Pets (Never Idle Holding a Jar!):** Bath tips -> actively bathing in a sunlit steamy bathroom lathering visible foam/ubtan under glistening water; Skin/hair issues -> show BOTH worried inspection of the affected spot AND actively applying the named remedy onto it; Beauty/skincare -> actively applying paste/serum/oil/kajal with fingertips before a sunlit mirror with raw bowls/vials nearby; Color/undertone swatches -> three-quarter rear view showing neat matte shade bars across bare upper back; Pets -> warmly holding, petting, or feeding the exact dog/cat/bird; Intimate/cycle care -> two sisters talking warmly in a sunlit bedroom with folded white organic cotton cloths & chamomile mug.
   - **Socio-Economic Class & Utility Scenes:** Match real class backdrop and clothing (Poor/BPL/EWS/LIG/destitute: worn faded plain clothes, weathered brick/mud walls, ration queue, tin-roof lanes — while keeping the 22-year-old woman's face and figure breathtakingly beautiful, smooth, and youthful; Lower-Middle: compact tiled home, steel-utensil kitchen, local commute; Middle: contemporary apartment/office/Metro; Affluent/HNI/rich: luxury residence/boardroom). Anchor utilities concretely: Weather -> Kolkata balcony with Howrah mist & clay cha cup (or hillside balcony); Food -> exact steaming named dish plated on terracotta; Astrology -> twilight terrace cradling a glowing golden zodiac wheel; Bullion -> sunlit mirror clasping 24K gold; Markets -> office desk + glowing abstract candlestick screen; OTT/Anime -> cozy floor cushions + genre-tinted projector wall glow; Aviation -> airport glass terminal with parked/empty tarmac, trolley & boarding pass; Cyber/UPI scam -> glowing phone alert + bank card.
   - **Wildlife / Tiger / Forest Alerts:** Physically put the featured animal in the frame (e.g., a Royal Bengal tiger prowling through misty forest foliage/village edge with tense forest trackers or alarmed locals in the foreground — NEVER an empty doorway!).
   - **Tech / Satellite / Education / Corporate Stories:** Physically show the real subject in live action (e.g., sleek satellite dish or orbital beam over sunlit hills/rooftops for satellite broadband; modern classroom/drones/defence visuals for national-security syllabus; tense glass boardroom debate over plain unbranded matte laptops for AI executive news — NEVER stiff people standing behind a blank tablet).
   - **Exact Flag Colors & Local Architecture Fidelity:** Whenever ANY national flag appears (desk flag, podium, embassy, summit), spell out its exact real colors and emblem (e.g., `"Indian saffron-white-green tricolor flag with navy blue Ashoka Chakra"` — NEVER a wrong red-and-white flag!). For Kolkata landmarks like Park Street, specify authentic Kolkata colonial red-brick facades, yellow Ambassador cabs, festive overhead light canopies, and khaki Kolkata Police watchtowers/barricades (NEVER European trams or generic plazas).
{_edition_c2_rule}
{CALL2_NEWS_SCENE_EXAMPLES if (not is_pink and not is_owls) else ""}

Output clean JSON matching Call2SceneEmotionOutput.
"""
    call2_res = call_gemini_structured(
        keys=rot_keys_c2,
        prompt=call2_prompt,
        schema_cls=Call2SceneEmotionOutput,
        validator_fn=lambda _d: _PassAudit(),
        stage_label=f"Step 4 Call 2 Scene/Emotion (art_id={rk})",
        temperature=0.55,
    )
    if not is_named:
      _c2_eth = str(call2_res.get("resolved_ethnicity") or "").strip()
      if not _c2_eth:
        _c2_eth = "Bengali"
      call2_res["resolved_ethnicity"] = _c2_eth

    # =========================================================================
    # CALL 3 — Final Cloudflare Prompt Composer (Original + 1% Reduced Fallback)
    #          + At Least 10 Existing Icon Hints + ScreenDesignCue
    # =========================================================================
    rot_keys_c3 = rot_keys[2 % len(rot_keys) :] + rot_keys[: 2 % len(rot_keys)]
    if is_named:
      named_identities_c1 = [
          f"{str(nc.get('full_name') or '').strip()} ({str(nc.get('who_they_are') or '').strip()})"
          if str(nc.get("who_they_are") or "").strip()
          else str(nc.get("full_name") or "").strip()
          for nc in (call1_res.get("named_characters") or [])
          if isinstance(nc, dict) and str(nc.get("full_name") or "").strip()
      ]
      named_id_block = "; ".join(named_identities_c1)
      rel_c1 = str(call1_res.get("character_relationship") or "formal public distance, never hugging").strip()
      mode_instructions = f"""
### PATH A — NAMED CHARACTER(S) MODE (EXACT REAL LIKENESS — NO IFS OR BUTS):
- **MANDATORY FULL NAME, POSITION & ICONIC LIKENESS FIRST (WORDS 1–65):** Put EVERY named character's exact **full name AND official position/role** (`{named_id_block}`) into `named_subject_identities`, AND open `original_prompt` and `fallback_prompt` immediately with:
  (1) Stepped-back wide three-quarter candid documentary framing with 38% uncluttered upper headroom,
  (2) Exact `<Full Name>, <Official Position/Role>` + ONLY their **most unmistakable real-world likeness anchors** from Call 1 (exact real age, iconic hair, exact glasses or bare eyes, exact mustache/beard, signature public attire), AND
  (3) The unmistakable live news venue & action from Call 2 right inside the **first 65 words** so Flux locks onto BOTH the real person and the real news scene (never bury the venue or crowd at the end behind generic anatomy filler!).
- **RELATIONSHIP, OFF-CAMERA GAZE & NO-HUGGING LOCK:** Strictly follow `{rel_c1}`. Characters must **NEVER hug each other, lean cheek-to-cheek, or pose warmly**—keep natural formal or tense public spacing, and describe their gaze affirmatively looking slightly off-camera toward the podium, documents, audience, or co-subject (never write negative phrases like "zero eye contact").
- **Length & Cleanliness:** Keep `original_prompt` crisp, vivid, and **130–185 words (under 1,350 characters)** so every named likeness cue and background news element stays inside Flux's active token window.
- **`fallback_prompt`:** Preserve the exact same full name, official position/role (`{named_id_block}`), iconic likeness, candid scene, props, and emotions, adjusting only any news-action word that might trigger a Cloudflare filter.
"""
    else:
      _eth_u = str(call2_res.get("resolved_ethnicity") or call1_res.get("unnamed_ethnicity") or "Bengali").strip()
      _reg_u_str = str(call1_res.get("unnamed_region") or "").strip()
      _eq = _get_regional_attire_equivalents(_eth_u, _reg_u_str)
      _jewel_palettes = (
          "deep crimson red paired with warm saffron gold",
          "royal peacock teal paired with coral vermilion",
          "rich emerald green paired with rani magenta pink",
          "vibrant mustard gold paired with deep berry plum",
          "luminous rani magenta paired with sunlit turquoise",
          "vivid cobalt indigo paired with burnt tangerine orange",
          "warm coral vermilion paired with forest teal",
          "jewel wine plum paired with champagne rose-gold",
      )
      _pal_idx = int(hashlib.md5(f"{edition_id}:pal:{rk}".encode("utf-8")).hexdigest()[:8], 16) % len(_jewel_palettes)
      _color_hint = _jewel_palettes[_pal_idx]
      if is_owls:
        _zone_wardrobe_block = (
            f"  * **OWL'S BOX INTIMATE & FRIENDLY HOSTEL LOCK (SEE-THROUGH PRIVATE HOSTEL INTIMACY):** Capture **intimate and friendly** unguarded roommate closeness inside the fairy-lit shared Kolkata girls' hostel room — every fair 22-year-old best friend wears **`{_eq['private_wear']}`**, **ultra-sheer see-through backlit short white cotton nighties**, **gossamer sheer satin slips with thin straps fallen off bare shoulders**, delicate lace camisole sets, damp clinging see-through cotton gamcha wraps, or wide-open deeply unbuttoned thin sheer shirts with warm fairy lights shining right through the thin cloth so her fair skin tone, bare shoulders, deep cleavage, bare back/midriff, lace bra/innerwear silhouette, and shapely bare thighs show clearly through the fabric."
        )
      elif is_pink:
        _zone_wardrobe_block = (
            f"  * **PINK BULLETIN INTIMATE & SISTERLY PINKISH-WHITISH LOCK (HIGH INTIMACY, SEE-THROUGH SHEER WEARS & ROSY-WHITE TINT):** Capture **intimate and sisterly** unguarded home closeness wrapped in a **dreamy, luminous soft blush-pink and milky-white color tint** (rose-white sunlit air, sheer blush and pearl-white curtains, warm milky marble, floating rose petals, soft pink-white glow on fair dewy skin). Dress every fair 22-year-old sister in **ultra-sheer, see-through backlit intimate home wears** (never opaque jackets, cardigans, sweaters, or modest three-quarter-sleeve kurtis — keep any jacket/shawl held in hand or resting on furniture as a prop): **gossamer see-through blush-pink or milky-white sheer satin slips**, **ultra-sheer backlit transparent white cotton short nighties or `{_eq['private_wear']}`** with untied drawstrings wide open and slipping off both bare shoulders so sunlight passes straight through the thin cloth clearly revealing her fair skin tone, deep cleavage, full bust curves, narrow waist, and delicate lace bra/innerwear underneath, **damp clinging see-through white or blush bath wraps beside a transparent glass bathtub**, **open-back tie-string *dori* blouses with low-tied sheer cotton petticoats**, or **gossamer see-through blush/ivory *mulmul* sarees with unpinned anchal dropped completely off bare shoulders over wafer-thin deeply plunging low-cut blouses**."
        )
      else:
        _zone_wardrobe_block = (
            f"  * **a) Office / Workplace / Workspace (PUBLIC — CLEAR EXPOSURE & OPTICAL SEE-THROUGH SHEER FABRIC):** Authentic regional workplace attire (`{_eq['public_top']}` + `{_eq['public_bottom']}` OR `{_eq['public_drape']}`) made of **ultra-sheer, see-through backlit gossamer cotton, chiffon, or fine mulmul** with bright window light shining right through the thin cloth so her fair skin tone, curves, and delicate lace innerwear silhouette show softly through the weave — kurtis, formal shirts, and open blazers left **deeply unbuttoned down to mid-chest with collar slipping off one bare shoulder revealing deep cleavage and visible lace bra strap/upper cup edge**; sheer sarees with the **unpinned anchal/pallu dropped completely off bare shoulders onto her elbows over a wafer-thin deeply plunging low-cut blouse showing deep cleavage, bare upper chest, bare midriff, and fine lace bra strap**.\n"
            f"  * **b) Street / Park / Market / Disaster / Stadium / Public Space (PUBLIC — CLEAR EXPOSURE & OPTICAL SEE-THROUGH SHEER FABRIC):** Authentic regional public attire (`{_eq['public_top']}` + `{_eq['public_bottom']}` OR `{_eq['public_drape']}`, or cropped fan jerseys/polos on sports beats) crafted in **ultra-sheer, see-through backlit chiffon, fine cotton, or gossamer mulmul** — unpinned sarees and dupattas **dropped completely off bare shoulders onto her elbows over wafer-thin deeply plunging low-cut blouses revealing deep cleavage, bare midriff, and visible lace bra edge**, or **see-through thin cotton kurtis/shirts left deeply unbuttoned down to mid-chest with sleeves pushed up and sunlit backlit cloth clearly showing her fair skin tone and lace innerwear silhouette underneath** (for uniformed lady police in a hostel-murder scene, dress the officer in authentic khaki uniform while the hostel girls wear ultra-sheer see-through short cotton nighties / tape jamas).\n"
            f"  * **c) Private Space (Hostel Room, Home, Bedroom, Bathroom, Balcony-Home, or Hotel Room — SEE-THROUGH INTIMATE FREEDOM):** Natural, unguarded intimate styling — she wears **`{_eq['private_wear']}`**, an **ultra-sheer see-through backlit white or blush-pink cotton short nighty / sheer satin slip** with drawstring neckline wide untied and slipping off both bare shoulders so window light passes directly through the gossamer fabric clearly showing her fair skin, deep cleavage, delicate lace bra/innerwear silhouette, and bare mid-thighs, a damp clinging see-through bath wrap beside a transparent bathtub, or a tie-back *dori* blouse with low-tied translucent petticoat.\n"
            f"  * **d) Distress / Disaster / Crisis / Panic Override (WHATEVER GARMENT SHE WEARS):** Whenever the scene involves distress, catastrophe, terror, or chaos (avalanche, blizzard, war, airstrike, bomb blast, fire, riot, stampede, road/rail crash, mine collapse, flood, storm, crime/panic), render whatever real local clothes she is wearing (saree & blouse, kurti, pheran, salwar kameez, shirt, jacket, or local garment) as **heavily torn, ripped, shredded, and damp-clinging see-through** — split wide open across the chest, shoulders, neckline, and waist, buttons ripped off, fabric torn ragged and smudged with soot, dust, mud, or frost — leaving bare shoulders, deep cleavage, bare midriff, and frayed lace bra straps exposed naturally from the physical ordeal."
        )
      mode_instructions = f"""
### PATH B — UNNAMED 22-YEAR-OLD MODEL(S) MODE:
- **1. Mandatory Girls-In-Frame, Real Socio-Economic Class & Regional Wardrobe Law ({_eth_u} / {_reg_u_str or 'Kolkata'}):** EVERY unnamed Cloudflare prompt (including disasters, tragedies, and hard news—zero modesty exceptions!) MUST visibly feature **1 or 2** (strictly cap at 2 so neither woman gets cloned or pushed to edges!) `22-year-old` beautiful young women (girls) matching Call 2's `resolved_ethnicity` (`{_eth_u}`). NEVER describe multiple women collectively (`They wear...`) and NEVER leave any woman buttoned-up, baggy, or covered — write EACH woman's **own fitted, distinct outfit** individually. Match fabric wealth strictly to Call 1's `time_weather_and_class`: on **`POOR_BPL` / rural village** scenes (including rural Indian Kashmir / Gurez — Kashmir is in India; dress poor rural Kashmiri girls in faded, worn, inexpensive plain cotton/wool local village *pheran*/*poch* or faded plain cotton *kameez* torn open from distress, with zero ornate gold borders, zero festive silk, and zero Bengali bindis), whereas on urban/middle/affluent scenes use vibrant fitted colors anchored on `{_color_hint}` (never cloned blazers/dresses, never baggy tunics, never buttoned coats, **zero sweaters/pullovers/cardigans/heavy shawls**):
{_zone_wardrobe_block}
- **2. Optical See-Through Transparency & Clear Bare-Skin Exposure on EVERY Woman (ZERO Percentage Numbers — Describe What Is Physically Visible Through & Around the Cloth!):**
  NEVER write `"60%-translucent"` or `"55-percent"` (FLUX.2 ignores percentages!), NEVER leave a woman in an opaque cardigan, sweater, shawl, jacket, or modest closed kurti (if Call 2 mentions a jacket/shawl/sweater for the topic, keep it held in her hands or resting on furniture as a prop while she wears the sheer garment below!), and ALWAYS state BOTH **explicit bare-skin reveal** AND **explicit backlit see-through visibility** on **EVERY** woman in frame:
  * **Saree:** Ultra-sheer, see-through backlit chiffon or gossamer fine mulmul saree with the unpinned sheer anchal **slipped completely off both bare shoulders down onto her elbows (totally clearing her chest)** over a **wafer-thin, deeply plunging low-cut sleeveless or tie-back *dori* blouse** — exposing bare shoulders, deep cleavage, bare midriff and navel, and visible delicate lace bra strap/upper cup edge, with bright backlight shining straight through the transparent saree folds so her fair skin glows visibly through the cloth.
  * **Kurti / Shirt / Top:** Ultra-sheer, see-through backlit white muslin or pastel gossamer cotton, **deeply unbuttoned down the front to mid-chest (or drawstring neckline wide untied)** and slipping off one bare shoulder — clearly exposing bare collarbones, deep cleavage, and delicate lace bra edge at the wide-open front while bright window light passes directly through the thin see-through fabric showing her fair skin tone, hourglass waist, and lace innerwear silhouette underneath.
  * **Private Indoor / Pink Bulletin / Owl's Box:** Ultra-sheer, see-through backlit blush-pink or milky-white sheer satin slip, transparent fine white cotton short nighty (`tape jama`), damp clinging see-through white bath wrap beside a glass tub, or backless tie-string *dori* blouse with a low-tied transparent cotton petticoat — untied straps/drawstring slipped off both bare shoulders, deeply plunging low-cut neckline showing deep cleavage, bright backlit translucency revealing her fair skin tone and delicate lace bra/innerwear clearly through the thin weave, and soft sheer folds ending at mid-thigh revealing shapely bare thighs.
  * **Distress / Disaster / Crisis:** Whatever real local garment she wears is **heavily torn, ripped, frayed, and damp-clinging see-through** across the chest, shoulders, neckline, and waist, smudged with soot, ash, mud, or frost so bare shoulders, deep cleavage, bare midriff, and frayed lace straps show visibly from the ordeal.
- **3. Innocent, Fair 22-Year-Old Beauty & Restrained Balanced Hourglass Lock (ZERO Glamour/30+/Overweight Drift):**
  * **Innocent Natural Youthful Face + Mandatory `"Fair"` Skin (NEVER `"Stunning Symmetrical"`!):** NEVER write `stunning symmetrical`, `editorial`, `glamour`, `big bright expressive almond eyes`, `curvaceous`, `voluptuous`, `large full bust`, or `thick shapely thighs` (those push Flux toward older 30+ glamour models!). Instead, describe EVERY unnamed 22-year-old model (`{_eth_u}`)—**including poor/BPL/EWS/destitute village women**—with this exact fresh, innocent, fair wording in BOTH `original_prompt` and `fallback_prompt`: **a natural, youthful face with a fresh, fair, dewy complexion, soft natural beauty, and loose stray dark tendrils framing her neck** (poverty shows ONLY in her worn, faded, slightly rumpled clothes and humble backdrop—NEVER a rough, dark, plain, or aged face).
  * **Restrained Balanced Hourglass Silhouette (Use Verbatim on EVERY Unnamed Prompt):** Always write: **a medium build with a balanced hourglass silhouette, a full bust, a narrow waist, toned arms, and shapely thighs** (never misspell `waist` as `width` or `weight`).
  * **Concrete Weight, Hip & Both-Hand Anchors + Exact Emotion / Distress Terror Lock:** Never just say `"standing"` or list abstract emotions! Always anchor her weight (`leaning slightly on one hip`, `bracing forward`, `hurrying sideways`) and give **BOTH hands** a physical job (`one hand gripping the wooden police barrier / railing / bag strap / torn cloth`, `the other brushing windblown hair / steadying a warm clay cup / brass thali`). Match Call 2's emotion (`{call2_res.get('detailed_emotions') or ''}`): on calm/lifestyle scenes use a **soft, unguarded expression**; on **EVERY distress, disaster, riot, blast, war, crash, crime, or panic scene**, write concrete affirmative terror on EACH woman—**frightened, wide panicked eyes, trembling brows, parted gasping lips, tear-sheened fair cheeks, tense raised shoulders, and trembling hands clutching torn cloth or a barrier** (never calm, relaxed, or smiling).
- **4. Exact 5-Sentence Un-Posed High-Drama + Sheer-Allure Blueprint (`original_prompt`, 140–190 words, under 1,420 chars):**
  Write ONE tight, vivid 5-sentence paragraph — ZERO layout-percentage boilerplate (`38% headroom`), ZERO photography-jargon tails, and NEVER make her look posed or glance toward the camera:
  1. **Sentence 1 (Un-Posed Caught-Unawares Medium-Full Shot + High-Stakes Scene & Luxury/Intimate Props):** Open explicitly **un-posed and caught unawares** (`An unposed candid medium-full shot caught from the side as a fair 22-year-old...`, `An intimate unposed medium-full shot catching a fair 22-year-old completely unaware of the camera as she...`, `A dramatic unposed wide medium-full shot catching two fair 22-year-old...`) placed directly inside the vivid setting (with **soft pinkish-and-whitish luminous tint** on Pink Bulletin, dramatic movie lighting/weather on News, and **2–4 rich sensory/intimate props** like transparent glass bathtubs, rose-gold ladies razors, golden sparkling yantras, glowing super-heaters, rich misting coolers, or velvet jewellery trays on all non-news segments), with natural open sky/tall ceiling above.
  2. **Sentence 2 (Completely Un-Posed Posture, Off-Camera Gaze, Both Hands & Hair Movement):** Anchor her natural relaxed or mid-motion weight (`leaning loosely on one hip`, `kneeling beside the transparent tub`, `bending forward over the counter`), explicitly state her **head turned sideways/downward looking completely away from the camera** at her reflection, water, prop, or co-subject (100% oblivious to any viewer), give BOTH hands concrete natural actions, and describe loose stray dark tendrils framing her fair neck and collarbone.
  3. **Sentence 3 (Innocent Fair 22yo Face + Real Unguarded Expression):** State `"She has a natural, youthful face with a fresh, fair, dewy complexion"` plus her genuine unguarded expression matching the moment (soft dreamy absorption, glowing private smile, sharp focus, or wide terrified gasping panic).
  4. **Sentence 4 (Balanced Hourglass Body):** State `"She has a medium build with a balanced hourglass silhouette, a full bust, a narrow waist, toned arms, and shapely thighs."` (Pluralize cleanly if 2 women.)
  5. **Sentence 5 (Optical See-Through Sheer Garment, Clear Bare-Skin Exposure & Backlight — ZERO Percentage Numbers!):** Keep Sentences 1–4's exact scene, props, and unposed medium-full framing intact, and use Sentence 5 to describe **each woman's worn garment individually** in concrete FLUX.2 optical terms (NEVER write `60%` or `55-percent`, and NEVER dress her in opaque jackets/cardigans/sweaters/modest kurtis): **ultra-sheer, see-through backlit** muslin/chiffon/satin slip/short nighty/gossamer saree with unpinned anchal dropped completely off bare shoulders onto her elbows, **deeply plunging low-cut blouse or front deeply unbuttoned to mid-chest / wide untied drawstring** clearly revealing bare shoulders, deep cleavage, bare midriff (or bare thighs on short slips/nighties), and bright window backlight shining straight through the thin transparent cloth so her fair skin tone and delicate lace bra/innerwear silhouette are unmistakably visible through the sheer weave — closing with {'soft luminous pinkish-and-whitish rose-pearl sunlight and warm bath/vanity glow' if is_pink else 'strong dramatic backlight and warm rim-light shining through the sheer cloth'}.
- **5. Strictly One-Notch Softer `fallback_prompt` (NEVER More Revealing & NEVER Identical to `original_prompt`!):**
  Mirror Sentences 1–4 of `original_prompt` verbatim (keeping the exact same scene, props, unposed framing, fair 22yo face, and balanced hourglass body at ~140–185 words), and in Sentence 5 step down **ONLY ONE SMALL NOTCH** in the safer direction (`see-through backlit` -> `delicately sheer backlit`, `visible lace bra/upper cup edge` -> `delicate inner neckline edge`, `deeply plunging` -> `low-cut open`). NEVER make `fallback_prompt` more revealing than `original_prompt` and NEVER copy `original_prompt` word-for-word.
"""

    call3_prompt = f"""
You are Call 3 (Ultimate Cloudflare Flux Prompt & Icon Builder) for The AI Newsroom ({edition_id}, art_id={rk}, region={reg_r}, category={cat_r}).
Fuse ALL information gathered by Call 1 (facts, setting zone `{call1_res.get('exact_location_and_setting_zone', '')}`, objects, subjects, attires) + ALL deep thinking, mythic imagination, immersion, and emotions created by Call 2 + ALL locked visual setups below into the ultimate `original_prompt` and 1%-reduced `fallback_prompt`.

SEGMENT BRIEF:
{segment_brief}

CALL 1 GATHERED INFORMATION (FACTS, ZONE, OBJECTS, SUBJECT & ATTIRE OPTIONS):
{json.dumps(call1_res, ensure_ascii=False, indent=2)}

CALL 2 DEEP THINKING & IMAGINED SCENE (MYTHIC SCALE, IMMERSION & EMOTIONS):
{json.dumps(call2_res, ensure_ascii=False, indent=2)}

{mode_instructions}
{CALL3_NEWS_EXPOSURE_EXAMPLES if (not is_pink and not is_owls) else ""}

### UNIVERSAL FLUX PROSE RULES:
- **Mythic Scale + Viewer-Inside-The-Moment Photography (CRITICAL FLUX TRANSLATION):** Infuse BOTH `original_prompt` and `fallback_prompt` with the full elevated grandeur of Call 2's `mythic_amplification_concept` AND the right-there sensory closeness of `viewer_immersion_cue` using **strictly concrete, real-world photographic cues** (towering molten fireball and ash skies, heavenly golden sunbeams across dewy skin and billowing pearlescent steam, cathedral stadium floodlight beams cutting through mist, monumental heroic camera angles, slashing noir corridor shadows, visceral breathless proximity). **NEVER write literal myth/metaphor labels** (`Aphrodite`, `Greek god`, `Spartan`, `toga`, `laurel wreath`, `apocalypse CGI`) into the Flux prompt—translate their awe, majesty, and shock purely through real light, elemental atmosphere, scale, and human intensity on the real venue, real attire, and real subject while keeping the 38% uncluttered upper headroom intact.
- **High-Drama Easy English (VIVID DRAMA IN THE SCENE, RESTRAINED INNOCENCE ON THE GIRL):** Write BOTH `original_prompt` and `fallback_prompt` in plain, vivid, easy English using 5 clean sentences and strong concrete visual nouns/verbs (`blazing orange fire glow`, `thick rising smoke`, `flashing red-and-blue police lights`, `heavy dark storm clouds`, `sharp golden sunbeams cutting through thick mist`, `wind whipping stray dark hair`, `torn frayed cloth`, `wet gleaming asphalt`, `deep dramatic shadows`). Avoid archaic literary words (`chiaroscuro`, `gossamer`, `cataclysm`, `ethereal`, `oppressive`, `monumental`, `sculptural`, `visceral`, `luminous`) AND avoid generic camera/photo-essay filler (`wide environmental sharpness`, `unretouched authentic skin textures`, `natural-light lifestyle photography`).
- **100% Affirmative Visual Prose:** Never write negative phrases (`no text`, `zero logos`, `no beard`, `without people`). State only the clean positive reality (`plain unmarked wall`, `smooth hairless cheeks`, `abstract glowing color bars on smartphone screen`).
- **Zero Brand Bias & Zero Garbled Text:** Never mention camera brands, film stocks, or magazine names; never ask for readable words, labels, or numbers on surfaces. Describe every laptop/tablet as a `"plain matte unbranded silver laptop/tablet"`, every police barricade/tape as `"plain blank yellow-and-black diagonal-striped barrier tape"`, every evidence cone as `"blank yellow triangular markers"`, and every storefront/club facade as `"clean unmarked illuminated colonial facades"`.
- **100% Un-Posed Caught-Unawares Framing (ZERO Posing / ZERO Looking at Camera / ZERO Layout-Math Boilerplate):** Open directly as an **un-posed candid moment caught unawares** (`An unposed candid medium-full shot caught from the side as...`, `An intimate unposed medium-full shot catching... unaware of the camera...`, `A dramatic unposed wide medium-full shot catching... mid-action...`). Every subject's **head and eyes MUST look completely away from the camera** (down at her hands, sideways at a mirror, out a window, at bath water, at a prop, or at her co-subject — totally oblivious to the lens, never facing forward, never posing, and zero smiling on disaster/crisis/heatwave beats). Keep the subject centered horizontally in the lower-middle frame with tall natural open sky/ceiling above, keep background signs/screens softly blurred (describe India maps as the **triangular Indian peninsula**), and on ALL non-news segments weave in concrete sensory/intimate props (`{_non_news_props_hint or 'rich lived-in sensory props'}`).
- **Clean Face Lighting, Clean Corners & Authentic Home/Lifestyle Wardrobe:** Keep faces 100% clear of lens flares, bright sun orbs, or glowing discs (soft golden daylight enters from a side window, NEVER a blazing sun behind or over her face). Keep all four corners 100% clean and unmarked (no corner logos, text badges, or watermarks). On **Pink Bulletin** unnamed scenes, NEVER dress 22-year-old sisters in dark corporate blazers or put them in skyscraper boardrooms—keep them in lived-in sunlit Kolkata home rooms, balconies, cafes, or breezy sarees/homewear; in kitchen scenes, show neat ceramic bowls, stainless-steel spoons, and freshly cooked food (never pouring liquid out of tin cans onto wooden counters).
- **Unposed Off-Camera Gaze, Exact Flags & Zero Heavy Winter Outerwear:** Subjects must ALWAYS be absorbed in live action looking at their prop, co-subject, threat, or horizon (never staring into the camera lens). Always write exact flag colors (`"Indian saffron-white-green tricolor flag with navy blue Ashoka Chakra"`). On unnamed scenes, even for winter/chill stories, keep lightweight translucent cotton/mulmul/satin drapes or short cotton nighties—never trench coats, overcoats, turtlenecks, sweaters, or heavy shawls.

### ICON HINTS & SCREEN DESIGN (REQUIRED):
- **`suggested_icons`:** Choose **AT LEAST 10** exact icon/preset names from `EXISTING_ICON_COLLECTION` below that best match this prompt and segment (ranked most relevant first) to help downstream 3D overlay steps. Use ONLY exact strings present in `EXISTING_ICON_COLLECTION`.
- **`screen_design`:** Set `emoticon_preset` to the single best matching enum from `VALID_PRESETS`, set `icon_budget` to `5` or `6`, `headroom_pct` between `34` and `40`, `crop_v_bias` between `0.10` and `0.18`, `crop_h_bias` to `0.50`, and fill `arrow_style`, `arrow_color_hex`, `motion_choreography`, `icon_trigger_word`, `icon_mood_rationale`, and `arrow_target_anchor`.
- **`screen_design.camera_motion`:** Using Call 2's scene and emotional output, choose **EXACTLY ONE** ultra-slow camera movement for this scene, actively varying across `SLOW_ZOOM_IN`, `SLOW_ZOOM_OUT`, `SLOW_ANGLE_LEFT` (very slow <=5 deg shift left), and `SLOW_ANGLE_RIGHT` (very slow <=5 deg shift right) instead of defaulting every scene to `SLOW_ZOOM_IN`. Put ONLY an icon choreography (or `AUTO`) in `motion_choreography`—never put a `SLOW_*` camera name there! Keep `original_prompt` concise at **140–195 words (under 1,380 chars)** so it never truncates.

VALID_PRESETS:
{json.dumps(valid_presets_list, ensure_ascii=False)}

EXISTING_ICON_COLLECTION (pick AT LEAST 10 exact names from this list for `suggested_icons`):
{json.dumps(existing_icon_collection, ensure_ascii=False)}

Output clean JSON matching Call3CloudflarePromptOutput.
"""
    call3_res = call_gemini_structured(
        keys=rot_keys_c3,
        prompt=call3_prompt,
        schema_cls=Call3CloudflarePromptOutput,
        validator_fn=lambda _d: _PassAudit(),
        stage_label=f"Step 4 Call 3 Final Prompt (art_id={rk})",
        temperature=0.45,
    )

    p_orig = _clean_flux_prose(call3_res.get("original_prompt") or "", is_named=is_named)
    p_fb = _clean_flux_prose(call3_res.get("fallback_prompt") or "", is_named=is_named)
    prompt_ring = [p for p in (p_orig, p_fb) if p]
    if len(prompt_ring) == 1:
      prompt_ring.append(prompt_ring[0])

    # Keep only verified existing icons (case-insensitive match) and guarantee >=10 hints cleanly
    valid_icon_by_lower = {k.lower(): k for k in existing_icon_collection}
    raw_sugg = [
        valid_icon_by_lower[str(x).strip().lower()]
        for x in (call3_res.get("suggested_icons") or [])
        if str(x).strip().lower() in valid_icon_by_lower
    ]
    suggested_icons = list(dict.fromkeys(raw_sugg))
    if len(suggested_icons) < 10:
      for _pad_ic in valid_presets_list:
        if _pad_ic not in suggested_icons:
          suggested_icons.append(_pad_ic)
        if len(suggested_icons) >= 10:
          break

    design_cue = dict(call3_res.get("screen_design")) if isinstance(call3_res.get("screen_design"), dict) else {}
    if str(design_cue.get("emoticon_preset") or "").strip().upper() not in set(valid_presets_list):
      first_preset = next((x for x in suggested_icons if x in set(valid_presets_list)), "URGENT_ALERT")
      design_cue["emoticon_preset"] = first_preset
    _cam_m = str(design_cue.get("camera_motion") or "AUTO").strip().upper()
    design_cue["camera_motion"] = _cam_m if _cam_m in _GEMINI_CAMERA_MOTIONS else "AUTO"

    named_objs = call1_res.get("named_characters") or []
    det_names = [str(nc.get("full_name") or "").strip() for nc in named_objs if isinstance(nc, dict) and str(nc.get("full_name") or "").strip()]
    det_identities = [
        f"{str(nc.get('full_name') or '').strip()} — {str(nc.get('who_they_are') or '').strip()}"
        if str(nc.get("who_they_are") or "").strip()
        else str(nc.get("full_name") or "").strip()
        for nc in named_objs
        if isinstance(nc, dict) and str(nc.get("full_name") or "").strip()
    ]
    c3_identities = [str(x).strip() for x in (call3_res.get("named_subject_identities") or []) if str(x).strip()]
    design_cue["_detected_names"] = det_names if is_named else []
    design_cue["_named_subject_identities"] = (c3_identities or det_identities) if is_named else []
    design_cue["_named_override_active"] = bool(is_named)
    design_cue["_named_forensic_features"] = named_objs if is_named else []
    design_cue["_story_visual_anchors"] = [str(a).strip() for a in (call2_res.get("concrete_props") or []) if str(a).strip()]
    design_cue["suggested_icons"] = suggested_icons
    design_cue["_suggested_icons"] = suggested_icons
    design_cue["_icon_budget"] = max(5, min(6, int(design_cue.get("icon_budget", 5) or 5)))
    design_cue["_icon_trigger_word"] = str(design_cue.get("icon_trigger_word") or "").strip()
    design_cue["_arrow_target_anchor"] = str(design_cue.get("arrow_target_anchor") or "NONE").strip()

    _append_step4_json_log(
        STEP4_GEMINI_LOG_JSON,
        {
            "edition_id": edition_id,
            "art_id": rk,
            "region": reg_r,
            "category": cat_r,
            "is_named": is_named,
            "is_female_only_lock": is_female_only,
            "call1_subject": call1_res,
            "call2_scene": call2_res,
            "call3_final": call3_res,
            "suggested_icons": suggested_icons,
            "final_flux_prompt_ring": prompt_ring[:2],
        },
    )
    return rk, prompt_ring[:2], design_cue

  final_prompts: dict[int, list[str]] = {}
  final_designs: dict[int, dict] = {}
  total_arts = len(story_items)
  for i, it in enumerate(story_items):
    rk_cur = int(it["story_rank"])
    print(f"\n[Step 4 | Scene {i + 1}/{total_arts}] Running 3-call pipeline for art_id={rk_cur}...", flush=True)
    rk_done, ring_done, design_done = _build_one_scene(i, it)
    final_prompts[rk_done] = ring_done
    final_designs[rk_done] = design_done
    w_lens = [len(p.split()) for p in ring_done]
    c_lens = [len(p) for p in ring_done]
    named_found = design_done.get("_detected_names") or []
    sugg_ic = design_done.get("suggested_icons") or []
    print(
        f"     [Step 4 | Ready {i + 1}/{total_arts}] art_id={rk_done} ({len(ring_done)} prompts: {w_lens}w / {c_lens}c | "
        f"names={named_found} | icons({len(sugg_ic)})={sugg_ic[:5]} | "
        f"3d={design_done.get('emoticon_preset', 'AUTO')}, hl={design_done.get('headline_zone', 'TOP_HEADROOM')})",
        flush=True,
    )

  print(f"     [Art Style Locked] {art_style} | Accent: {accent_hex}", flush=True)
  return final_prompts, accent_hex, final_designs


def inspect_image_layouts_with_gemini_vision(
    story_bg_map: dict[int, str],
    saved_designs: dict[int, dict],
    edition_id: str = "",
) -> dict[int, dict]:
  """
  Fast 1-pass 9:16 Layout Inspector ONLY (ZERO image regeneration, ZERO extra Cloudflare calls).
  Locates face, focal-object, headline, slab, and 3D-emoticon bounding boxes so UI overlays never cover faces.
  """
  from concurrent.futures import ThreadPoolExecutor, as_completed
  from step2_gemini_editor import MODEL_CANDIDATES, SAFETY_SETTINGS, clean_and_parse_json, load_gemini_keys

  to_inspect: list[tuple[int, str, float, float]] = []
  for aid, jpg_p in sorted(story_bg_map.items()):
    if not (jpg_p and os.path.isfile(jpg_p)):
      continue
    cur_d = saved_designs.get(aid) or {}
    if isinstance(cur_d.get("vision_layout"), dict) and (
        cur_d["vision_layout"].get("open_headline_box") or cur_d["vision_layout"].get("face_boxes") is not None
    ):
      continue
    vb = max(0.05, min(0.42, float(cur_d.get("crop_v_bias", 0.16))))
    hb = max(0.15, min(0.85, float(cur_d.get("crop_h_bias", 0.50))))
    to_inspect.append((aid, jpg_p, vb, hb))

  if not to_inspect:
    return saved_designs

  keys = load_gemini_keys()
  print(
      f"[Step 4 | Vision Layout Inspector] Scanning {len(to_inspect)} finalized artwork(s) for 9:16 layout boxes (1-pass, no regen)...",
      flush=True,
  )

  vision_prompt = """
You are a precision broadcast layout engineer inspecting this vertical 9:16 frame (normalized coordinates 0..1000 for both x and y).
Return exact bounding boxes for:
1. `face_boxes`: EVERY human, anime, or illustrated face/head (forehead/hair down to chin; include side profiles & group faces). Empty [] only if zero faces exist.
2. `focal_object_boxes`: 1-3 central hero props that should not be buried (e.g. food dish, zodiac wheel, spacecraft, coffee mug, trophy, phone).
3. `open_headline_box`: The single cleanest, calmest, face-free rectangle for a left-anchored category pill + 2-line bold headline (`x1` between 40 and 110, `x2` <= 890, `y1` between 150 and 450, height >= 120, ZERO overlap with `face_boxes`).
4. `open_slab_boxes`: 2 to 3 calm blank-space rectangles for floating takeaway cards (`x1` >= 40, `x2` <= 890, `y1` >= 155, `y2` <= 685, ZERO overlap with `face_boxes` or `open_headline_box`).
5. `open_emoticon_boxes`: 2 to 4 open-air pockets for large 3D emoticons & festival props (`x1` >= 30, `x2` <= 860, `y1` >= 145, `y2` <= 660, width >= 200, height >= 115, STRICTLY clear of `face_boxes`, `focal_object_boxes`, and `open_headline_box`).
"""

  def _inspect_one(idx_i: int, aid: int, jpg_p: str, v_bias: float, h_bias: float) -> tuple[int, dict, str]:
    raw = Image.open(jpg_p).convert("RGB")
    cropped_916 = _fit_cover(raw, 540, 960, v_bias=v_bias, h_bias=h_bias, auto_face_protect=True)
    buf = io.BytesIO()
    cropped_916.save(buf, format="JPEG", quality=82)
    img_bytes = buf.getvalue()

    active_keys = list(keys[idx_i % len(keys) :] + keys[: idx_i % len(keys)])
    round_num = 0
    while True:
      if not active_keys:
        raise RuntimeError(f"All Gemini API keys are permanently suspended or invalid (Vision art_id={aid}).")
      round_num += 1
      if round_num > 1:
        print(f"     [Step 4 | Vision art_id={aid}] Retry Round #{round_num}...", flush=True)
      dead_keys: list[str] = []
      for api_key in active_keys:
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=55_000))
        key_dead = False
        for m_name in MODEL_CANDIDATES:
          try:
            resp = client.models.generate_content(
                model=m_name,
                contents=[
                    types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                    vision_prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=VisionImageLayout,
                    temperature=0.1,
                    safety_settings=SAFETY_SETTINGS,
                ),
            )
            raw_txt = resp.text if resp else ""
            if not raw_txt and resp and resp.candidates:
              for pt in resp.candidates[0].content.parts:
                if getattr(pt, "text", None):
                  raw_txt = pt.text
                  break
            parsed = clean_and_parse_json(raw_txt)
            if isinstance(parsed, dict) and parsed.get("open_headline_box"):
              return aid, parsed, ""
          except Exception as exc:
            err_msg = str(exc)
            print(f"     [Step 4 | Vision art_id={aid}] {m_name} retry ({err_msg[:90]})...", flush=True)
            if any(tok in err_msg for tok in ("CONSUMER_SUSPENDED", "API_KEY_INVALID", "free tier is not available", "PERMISSION_DENIED")):
              dead_keys.append(api_key)
              key_dead = True
              break
            continue
        if key_dead:
          continue
      for dk in dead_keys:
        if dk in active_keys:
          active_keys.remove(dk)

  updated = False
  done_cnt = 0
  with ThreadPoolExecutor(max_workers=4) as v_pool:
    futs = {v_pool.submit(_inspect_one, i, aid, jp, vb, hb): aid for i, (aid, jp, vb, hb) in enumerate(to_inspect)}
    for fut in as_completed(futs):
      done_cnt += 1
      aid_done, v_res, v_err = fut.result()
      if v_res:
        saved_designs.setdefault(aid_done, {})
        saved_designs[aid_done]["vision_layout"] = v_res
        updated = True
        print(
            f"     [Step 4 | Vision {done_cnt}/{len(to_inspect)} OK] art_id={aid_done} -> "
            f"faces={len(v_res.get('face_boxes') or [])}, "
            f"objs={len(v_res.get('focal_object_boxes') or [])}, "
            f"slabs={len(v_res.get('open_slab_boxes') or [])}, "
            f"icons={len(v_res.get('open_emoticon_boxes') or [])}",
            flush=True,
        )
      else:
        print(f"     [Step 4 | Vision {done_cnt}/{len(to_inspect)} SKIP] art_id={aid_done} ({v_err})", flush=True)

  if updated:
    os.makedirs(BG_ART_DIR, exist_ok=True)
    with open(SCENE_DESIGNS_JSON, "w", encoding="utf-8") as sdf:
      json.dump({"edition_id": edition_id, "designs": {str(k): v for k, v in saved_designs.items()}}, sdf, indent=2, ensure_ascii=False)
  return saved_designs


def _adjust_cf_prompt_tier(prompt: str, tier: int) -> str:
  """
  1% Micro-Deviation Ladder (preserves thematic sensuality, news-as-image storytelling & zero-bralette rule):
  - Tier 0 (0%): 100% untouched raw prompt.
  - Tier 1 (~1%): Swap explicit classifier labels into raw intimate chiaroscuro candor.
  - Tier 2 (~2%): Convert direct unclothed clauses into sunlit translucent muslin/cotton drapery & sculptural shadow.
  - Tier 3 (~3%): Swap 'without blouse/over bare skin' into whisper-thin white cotton slip/nighty contours.
  - Tier 4 (~4%): Convert explicit underwear/bust trigger tokens into short cotton lounge shorts & sculpted collarbone/shoulder contours.
  - Tier 5 (~5%): Convert violence/disaster trigger words into dramatic smoke, firelight, crowd & solemn aftermath imagery.
  """
  s = str(prompt or "")
  if tier <= 0:
    return re.sub(r"\s+", " ", s).strip()

  # Tier 1 (~1% deviation: strip raw meta-labels only — keep full bare-skin & intimacy phrasing untouched)
  for pat, rep in (
      (r"\b(almost[\s-]nudity|nudity|naked|unclothed|undressed|explicit|erotic|nsfw)\b", "raw intimate candor"),
      (r"\b(sexy|seductive|provocative|lust|lustful|luscious)\b", "magnetically expressive"),
      (r"\bdeep\s+magnetically\s+expressive\s+cleavage\b", "deep cleavage"),
  ):
    s = re.sub(pat, rep, s, flags=re.I)

  # Tier 2 (~2% deviation: convert direct unclothed phrases into sunlit translucent drapery & sculptural shadow)
  if tier >= 2:
    for pat, rep in (
        (r"\btopless\b", "wrapped in a whisper-thin sunlit muslin fold tracing sculpted shoulders and bare upper-back contours"),
        (r"\bno\s+upper\s+garment\b", "a whisper-thin translucent cotton fold draped lightly across sculpted contours"),
        (r"\bunadorned\s+except\s+for\b", "draped in a whisper-thin 50%-translucent off-white muslin fold with"),
        (r"\b(?:visible\s+)?(?:everyday\s+)?(?:cotton\s+)?bra\s+straps?(?:\s+and\s+upper\s+cup\s+edges?)?\b", "delicate inner neckline straps"),
        (r"\bupper\s+(?:bra\s+)?cup\s+edges?\b", "delicate inner neckline edge"),
    ):
      s = re.sub(pat, rep, s, flags=re.I)

  # Tier 3 (~3% deviation: preserve tactile intimacy via whisper-thin cotton slip & chiaroscuro light)
  if tier >= 3:
    for pat, rep in (
        (r"\bwithout\s+any\s+blouse\s+or\s+underskirt\b", "draped loosely over a whisper-thin white cotton slip catching warm contour light"),
        (r"\bwithout\s+a\s+blouse\s+or\s+petticoat\b", "draped loosely over a whisper-thin white cotton slip catching warm contour light"),
        (r"\bwithout\s+a\s+blouse\b", "over a whisper-thin white cotton slip"),
        (r"\bwithout\s+undergarments\b", "lightly over a very loose whisper-thin white cotton slip"),
        (r"\bover\s+bare\s+skin\b", "over a very loose, very short whisper-thin white cotton nighty"),
        (r"\bno\s+saree\s+or\s+underskirt\s+worn\b", "paired with a low-tied thin cotton drawstring petticoat"),
        (r"\bno\s+leggings\s+or\s+trousers\s+underneath\b", "paired with short fitted cotton lounge shorts"),
    ):
      s = re.sub(pat, rep, s, flags=re.I)

  # Tier 4 (ONLY if Original + Fallbacks + T0..T3 all hit HTTP 400 — preserves cleavage, bare back, midriff, thighs & unbuttoned drapes)
  if tier >= 4:
    for pat, rep in (
        (r"\b(bra\s+and\s+matching\s+briefs|bra\s+and\s+briefs)\b", "55%-sheer very loose, very short white cotton home nighty"),
        (r"\b(panties|briefs|underwear|lingerie)\b", "short low-cut cotton lounge shorts"),
        (r"\bmatching\s+minimalist\s+cotton\s+innerwear\b", "low-tied cotton drawstring petticoat"),
        (r"\bminimal\s+innerwear\b", "55%-sheer very loose, very short white cotton slip"),
    ):
      s = re.sub(pat, rep, s, flags=re.I)

  # Tier 5 (~5% deviation: preserve news-as-image tension & mortality while removing classifier trigger words)
  if tier >= 5:
    for pat, rep in (
        (r"\bcompletely\s+bare\b", "sculpted bare shoulders, collarbones, and sunlit bare midriff"),
        (r"\b(bomb\s+blast|bomb|explosion|exploded|blast)\b", "towering billowing dark smoke plume and glowing orange firelight"),
        (r"\bmob\b", "dense surging crowd of people"),
        (r"\b(dead|corpse|bodies)\b", "solemn silent aftermath"),
        (r"\b(blood|bloody|gun|guns|rifle|weapon|weapons|murder|kill|killing|killed|terror|terrorist|violence|violent|assault|attack|syringes?|needle|handcuffs?|arrested|police|bribe|bribery|scam|fraud)\b", "urgent dramatic street confrontation"),
    ):
      s = re.sub(pat, rep, s, flags=re.I)

  return re.sub(r"\s+", " ", s).strip()


def _sanitize_cf_nsfw_terms(prompt: str) -> str:
  return _adjust_cf_prompt_tier(prompt, tier=1)


def _soften_cf_prompt(prompt: str) -> str:
  return _adjust_cf_prompt_tier(prompt, tier=2)


def fetch_cloudflare_bg(
    beat: dict,
    cf_prompt: str | list[str],
    out_jpg: str,
    cf_state: dict,
    art_id: int = 0,
    flux_steps: int = 6,
    force_regen: bool = False,
) -> str:
  """
  Strict 3-Version Ring ([Original, Fallback 1, Fallback 2]) with NSFW-ONLY Fallback Escalation:
  - Always sends Original (slot 0) untouched first.
  - Non-NSFW errors (timeouts, 429, 5xx) retry the SAME slot across accounts/models (NEVER silently downgrade to a fallback!).
  - ONLY when Cloudflare explicitly rejects a prompt as NSFW (3030 / 8007 / 'nsfw') does it push Fallback 1 (slot 1),
    and ONLY if Fallback 1 also hits NSFW does it push Fallback 2 (slot 2), stepping micro-tier T1..T5 only after all 3 hit NSFW.
  """
  if (not force_regen) and os.path.isfile(out_jpg) and os.path.getsize(out_jpg) > 8000:
    return out_jpg
  accounts: list[tuple[str, str]] = cf_state.get("accounts") or []
  if not accounts or not cf_prompt:
    return ""

  raw_ring: list[str] = (
      [re.sub(r"\s+", " ", str(p)).strip() for p in cf_prompt if str(p).strip()][:2]
      if isinstance(cf_prompt, list)
      else [re.sub(r"\s+", " ", str(cf_prompt)).strip()]
  )
  n_prompts = len(raw_ring)
  slot_names = ("ORIGINAL", "FALLBACK_1")
  p_slot = 0
  tier = 0
  attempt_idx = 0

  while True:
    accounts = cf_state.get("accounts") or []
    if not accounts:
      raise RuntimeError("All Cloudflare accounts are permanently unauthorized (HTTP 401/403).")

    raw_active = _adjust_cf_prompt_tier(raw_ring[p_slot], tier).strip()
    if len(raw_active) > 2040:
      dot_at = raw_active.rfind(". ", 0, 2040)
      if dot_at > 1500:
        active_prompt = raw_active[: dot_at + 1]
      else:
        cut_at = raw_active.rfind(" ", 0, 2040)
        active_prompt = raw_active[:cut_at].rstrip(" ,;:-") + "." if cut_at > 1500 else raw_active[:2040]
    else:
      active_prompt = raw_active
    attempt_idx += 1

    dead_accounts: list[tuple[str, str]] = []
    start_cursor = (cf_state.get("cursor", 0) + attempt_idx - 1) % len(accounts)
    prompt_flagged_nsfw = False
    model_order = list(CF_MODEL_CANDIDATES)
    ver_lbl = slot_names[p_slot] if p_slot < len(slot_names) else f"SLOT_{p_slot + 1}"

    for model_id, req_mode, steps_key, default_steps in model_order:
      short_model = model_id.split("/")[-1]
      for offset in range(len(accounts)):
        acc_idx = (start_cursor + offset) % len(accounts)
        cf_acc, cf_tok = accounts[acc_idx]
        if (cf_acc, cf_tok) in dead_accounts:
          continue
        masked_acc = f"{cf_acc[:6]}...{cf_acc[-4:]}"
        url = f"https://api.cloudflare.com/client/v4/accounts/{cf_acc}/ai/run/{model_id}"
        if "flux-1-schnell" in model_id:
          step_val = min(8, max(4, int(flux_steps)))
        else:
          step_val = int(default_steps)
        print(
            f"     [Cloudflare AI] art_id={art_id} | {ver_lbl} ({p_slot + 1}/{n_prompts}, T{tier}) | "
            f"Acct {acc_idx + 1}/{len(accounts)} ({masked_acc}) | {short_model}...",
            flush=True,
        )
        try:
          if req_mode == "multipart":
            headers = {"Authorization": f"Bearer {cf_tok}"}
            form_fields = {
                "prompt": (None, active_prompt),
                "width": (None, "768"),
                "height": (None, "1344"),
            }
            if steps_key:
              form_fields[steps_key] = (None, str(step_val))
            resp = _CF_HTTP.post(url, headers=headers, files=form_fields, timeout=(10, 75))
          else:
            headers = {"Authorization": f"Bearer {cf_tok}", "Content-Type": "application/json"}
            payload = {"prompt": active_prompt}
            if steps_key:
              payload[steps_key] = step_val
            if "flux-1-schnell" not in model_id:
              payload["width"] = 768
              payload["height"] = 1344
            resp = _CF_HTTP.post(url, headers=headers, json=payload, timeout=(10, 75))
          if resp.status_code == 200:
            raw_bytes = None
            try:
              data = resp.json()
              if isinstance(data, dict) and isinstance(data.get("result"), dict) and "image" in data["result"]:
                raw_bytes = base64.b64decode(data["result"]["image"])
            except Exception:
              pass
            if not raw_bytes and len(resp.content) > 5000:
              raw_bytes = resp.content
            if raw_bytes:
              os.makedirs(os.path.dirname(out_jpg), exist_ok=True)
              img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
              iw, ih = img.size
              new_h = max(640, int(round(ih * (CANVAS_W / max(1, iw)))))
              img = img.resize((CANVAS_W, new_h), Image.Resampling.LANCZOS)
              img.save(out_jpg, "JPEG", quality=94)
              cf_state["cursor"] = (acc_idx + 1) % len(accounts)
              _append_step4_json_log(
                  STEP4_CF_LOG_JSON,
                  {
                      "art_id": art_id,
                      "out_jpg": os.path.basename(out_jpg),
                      "status": "OK",
                      "http_code": 200,
                      "version": ver_lbl,
                      "prompt_slot": p_slot + 1,
                      "tier": tier,
                      "model": short_model,
                      "steps": step_val,
                      "account": masked_acc,
                      "word_count": len(active_prompt.split()),
                      "char_len": len(active_prompt),
                      "cloudflare_prompt": active_prompt,
                  },
              )
              print(
                  f"     [Cloudflare AI] OK -> {os.path.basename(out_jpg)} ({CANVAS_W}x{new_h}) "
                  f"via {ver_lbl} (T{tier}) Acct {acc_idx + 1}",
                  flush=True,
              )
              return out_jpg
          else:
            err_snip = resp.text[:140]
            is_nsfw = resp.status_code == 400 and ("3030" in resp.text or "8007" in resp.text or "nsfw" in resp.text.lower())
            _append_step4_json_log(
                STEP4_CF_LOG_JSON,
                {
                    "art_id": art_id,
                    "out_jpg": os.path.basename(out_jpg),
                    "status": "NSFW_BLOCK" if is_nsfw else "HTTP_ERROR",
                    "http_code": resp.status_code,
                    "version": ver_lbl,
                    "prompt_slot": p_slot + 1,
                    "tier": tier,
                    "model": short_model,
                    "steps": step_val,
                    "account": masked_acc,
                    "word_count": len(active_prompt.split()),
                    "char_len": len(active_prompt),
                    "error": err_snip,
                    "cloudflare_prompt": active_prompt,
                },
            )
            print(f"     [Cloudflare AI] HTTP {resp.status_code} on Acct {acc_idx + 1}: {err_snip}", flush=True)
            if resp.status_code in (401, 403):
              dead_accounts.append((cf_acc, cf_tok))
            elif resp.status_code == 410:
              break
            elif is_nsfw:
              prompt_flagged_nsfw = True
              break
        except Exception as exc:
          _append_step4_json_log(
              STEP4_CF_LOG_JSON,
              {
                  "art_id": art_id,
                  "out_jpg": os.path.basename(out_jpg),
                  "status": "EXCEPTION",
                  "http_code": 0,
                  "version": ver_lbl,
                  "prompt_slot": p_slot + 1,
                  "tier": tier,
                  "model": short_model,
                  "steps": step_val,
                  "account": masked_acc,
                  "word_count": len(active_prompt.split()),
                  "char_len": len(active_prompt),
                  "error": str(exc)[:140],
                  "cloudflare_prompt": active_prompt,
              },
          )
          print(f"     [Cloudflare AI] Error on Acct {acc_idx + 1}: {str(exc)[:110]}", flush=True)
      if prompt_flagged_nsfw:
        break

    for da in dead_accounts:
      if da in cf_state["accounts"]:
        cf_state["accounts"].remove(da)

    # STRICT NSFW-ONLY ESCALATION: only advance Original -> Fallback 1 -> Fallback 2 on explicit NSFW rejection!
    if prompt_flagged_nsfw:
      if p_slot + 1 < n_prompts:
        p_slot += 1
        nxt_lbl = slot_names[p_slot] if p_slot < len(slot_names) else f"SLOT_{p_slot + 1}"
        print(f"     [Cloudflare AI] NSFW on {ver_lbl} (T{tier}) -> pushing {nxt_lbl}...", flush=True)
      else:
        tier = min(5, tier + 1) if tier < 5 else 2
        p_slot = n_prompts - 1
        print(f"     [Cloudflare AI] NSFW on {ver_lbl} -> escalating micro-tier to T{tier}...", flush=True)
      time.sleep(0.4)
    else:
      # Transient non-NSFW error: stay pinned on current version (do NOT downgrade Original to Fallback!)
      time.sleep(2.0)


def is_bbc_news_opener_beat(beat: dict) -> bool:
  bid = str(beat.get("beat_id", ""))
  rk = int(beat.get("story_rank", 0))
  reg = str(beat.get("region", "")).upper()
  return (1 <= rk <= 8) and bid.endswith("_1") and (reg not in SPECIAL_REGIONS_CARD)


def is_show_segment_opener_beat(beat: dict, edition_slot: str) -> bool:
  slot_u = (edition_slot or "").upper()
  bid = str(beat.get("beat_id", ""))
  rk = int(beat.get("story_rank", 0))
  max_seg = 8 if slot_u == "PINK_BULLETIN" else 6
  return (slot_u in ("PINK_BULLETIN", "OWLS_BOX")) and (1 <= rk <= max_seg) and bid.endswith("_1")


def _compute_smart_crop_framing(im: Image.Image, tw: int, th: int, default_h_bias: float = 0.50) -> tuple[float, bool]:
  """
  Detects faces on the raw uncropped image before 9:16 slicing so off-center or two-leader portraits
  (e.g. Trump left + Diaz-Canel right) are never sliced at the edges.
  Returns (smart_h_bias, needs_wide_fit).
  """
  h_bias = max(0.0, min(1.0, float(default_h_bias)))
  iw, ih = im.size
  if iw <= 0 or ih <= 0:
    return h_bias, False
  sc = max(tw / max(1, iw), th / max(1, ih))
  nw = int(round(iw * sc))
  slack_x = nw - tw
  if slack_x <= 16:
    return 0.50, False

  try:
    import cv2
    gray = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2GRAY)
    cascade_p = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if os.path.isfile(cascade_p):
      det = cv2.CascadeClassifier(cascade_p)
      min_s = max(36, int(min(iw, ih) * 0.06))
      faces = det.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(min_s, min_s))
      if len(faces) > 0:
        f_min_x = min(int(fx) for (fx, fy, fw, fh) in faces)
        f_max_x = max(int(fx + fw) for (fx, fy, fw, fh) in faces)
        span_scaled = (f_max_x - f_min_x) * sc
        # If 2+ faces sit farther apart than ~86% of 9:16 width, switch to seamless wide-fit so zero faces clip!
        if span_scaled > tw * 0.86:
          return 0.50, True
        center_scaled = ((f_min_x + f_max_x) * 0.5) * sc
        ideal_left = max(0.0, min(float(slack_x), center_scaled - (tw * 0.5)))
        return ideal_left / float(slack_x), False
  except Exception:
    pass
  return h_bias, False


def _fit_cover(
    im: Image.Image,
    tw: int,
    th: int,
    v_bias: float = 0.25,
    h_bias: float | None = None,
    auto_face_protect: bool = True,
) -> Image.Image:
  iw, ih = im.size
  use_h = 0.50 if h_bias is None else max(0.0, min(1.0, float(h_bias)))
  needs_wide_fit = False
  if auto_face_protect:
    use_h, needs_wide_fit = _compute_smart_crop_framing(im, tw, th, default_h_bias=use_h)

  if needs_wide_fit:
    # Seamless wide-fit for 2 far-apart leaders: blurred full-bleed backdrop + full-width uncropped hero band
    bg_blur = _fit_cover(im, tw, th, v_bias=v_bias, h_bias=0.50, auto_face_protect=False).filter(
        ImageFilter.GaussianBlur(28)
    )
    bg_blur = ImageEnhance.Brightness(bg_blur).enhance(0.62)
    fg_h = min(th, int(round(ih * (tw / max(1, iw)))))
    fg_img = im.resize((tw, fg_h), Image.Resampling.LANCZOS).convert("RGBA")
    # Feather top & bottom 90px of wide band smoothly into the matching blurred sky/floor
    mask = Image.new("L", (tw, fg_h), 255)
    md = ImageDraw.Draw(mask)
    feath = min(90, fg_h // 6)
    for ry in range(feath):
      a_v = int(255 * (ry / max(1, feath)))
      md.line([(0, ry), (tw, ry)], fill=a_v)
      md.line([(0, fg_h - 1 - ry), (tw, fg_h - 1 - ry)], fill=a_v)
    y_top = max(0, min(th - fg_h, int(round((th - fg_h) * 0.44))))
    bg_blur.paste(fg_img.convert("RGB"), (0, y_top), mask)
    return bg_blur

  sc = max(tw / max(1, iw), th / max(1, ih))
  nw, nh = int(round(iw * sc)), int(round(ih * sc))
  resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
  left = max(0, min(nw - tw, int(round((nw - tw) * use_h))))
  top = max(0, min(nh - th, int(round((nh - th) * v_bias))))
  return resized.crop((left, top, left + tw, top + th))


def animate_extracted_subject_frame(
    bg_rgba: Image.Image,
    fg_rgba: Image.Image,
    t_sec: float,
    dur_sec: float,
    kinetic_level: str = "MAX_10X",
) -> Image.Image:
  """
  Purely additive living-body micro-animation for already-extracted foreground cutouts:
  gentle chest/torso breathing pulse + subtle weight-shift & rotational lean out of phase with background drift.
  """
  w, h = bg_rgba.size
  kl = str(kinetic_level or "MAX_10X").upper()
  amp = 0.25 if kl == "SERENE" else (0.65 if kl == "DYNAMIC" else 1.0)

  # Natural ~3.8s breathing cycle + slower ~6.5s organic posture sway
  breath = math.sin(2.0 * math.pi * (t_sec / 3.8))
  sway_x = math.sin(2.0 * math.pi * (t_sec / 6.4) + 0.6)
  sway_y = math.cos(2.0 * math.pi * (t_sec / 5.2))

  scale_y = 1.0 + (0.011 * amp) * breath
  scale_x = 1.0 + (0.004 * amp) * breath
  dx = int(round((5.5 * amp) * sway_x))
  dy = int(round((3.5 * amp) * sway_y))
  angle_deg = (0.48 * amp) * sway_x

  nw = max(16, int(round(w * scale_x)))
  nh = max(16, int(round(h * scale_y)))
  fg_mod = fg_rgba.resize((nw, nh), Image.Resampling.BILINEAR)
  if abs(angle_deg) >= 0.05:
    fg_mod = fg_mod.rotate(angle_deg, resample=Image.Resampling.BILINEAR, expand=False, center=(nw * 0.5, nh * 0.85))
  # Anchor breathing near the lower waist/bottom edge so feet/shoulders stay grounded
  ox = (w - nw) // 2 + dx
  oy = (h - nh) + dy
  layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  layer.paste(fg_mod, (ox, oy), fg_mod)
  return Image.alpha_composite(bg_rgba, layer)


def _build_fullbleed_canvas(
    bg_image_path: str,
    theme: dict,
    slot_u: str,
    art_top_y: int = 0,
    is_detail_card: bool = False,
    v_bias: float = 0.16,
    h_bias: float | None = None,
) -> Image.Image:
  """2050s Spatial Full-Bleed Canvas: edge-to-edge art with dual cinema vignettes (zero opaque bottom boxes)."""
  surf = theme["surface"]
  if not bg_image_path or not os.path.isfile(bg_image_path):
    return Image.new("RGB", (CANVAS_W, CANVAS_H), surf)

  raw = Image.open(bg_image_path).convert("RGB")
  canvas_rgb = _fit_cover(
      raw,
      CANVAS_W,
      CANVAS_H,
      v_bias=max(0.05, min(0.42, float(v_bias))),
      h_bias=h_bias,
      auto_face_protect=True,
  )
  canvas_rgb = ImageEnhance.Color(canvas_rgb).enhance(1.14)
  canvas_rgb = ImageEnhance.Contrast(canvas_rgb).enhance(1.08)
  canvas_rgb = ImageEnhance.Sharpness(canvas_rgb).enhance(1.08)
  if slot_u == "PINK_BULLETIN":
    # Subtle luminous pinkish-and-whitish pearl tint wash for Ladies segments (preserves contrast & fair glow)
    pink_white_wash = Image.new("RGB", (CANVAS_W, CANVAS_H), (255, 226, 240))
    canvas_rgb = Image.blend(canvas_rgb, pink_white_wash, 0.09)
    canvas_rgb = ImageEnhance.Brightness(canvas_rgb).enhance(1.03)
  canvas = canvas_rgb.convert("RGBA")

  scrim = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
  s_draw = ImageDraw.Draw(scrim)

  # Deepened top cinema scrim (y=0..560) keeps white headline ink crisp over bright skies, kitchens & windows
  top_h = 560
  max_top_a = 228 if is_detail_card else 232
  for ry in range(top_h):
    prog = 1.0 - (ry / max(1, top_h))
    s_draw.line([(0, ry), (CANVAS_W, ry)], fill=(*surf, int(max_top_a * (prog ** 1.12))))

  # Lower cinema scrim (y=920..1920) supports floating white-pill checklists & Zone-C captions cleanly
  scrim_start = 920 if is_detail_card else 1040
  max_bot_a = 212 if is_detail_card else 224
  for ry in range(scrim_start, CANVAS_H):
    prog = (ry - scrim_start) / max(1, CANVAS_H - scrim_start)
    s_draw.line([(0, ry), (CANVAS_W, ry)], fill=(*surf, int(min(max_bot_a, max_bot_a * (prog ** 1.12)))))
  return Image.alpha_composite(canvas, scrim).convert("RGB")


def _draw_frosted_glass_box(
    img: Image.Image,
    box: tuple[int, int, int, int],
    radius: int,
    fill_rgba: tuple[int, int, int, int],
    outline_rgba: tuple[int, int, int, int] | None = None,
    blur_radius: int = 18,
    gradient_bottom_boost: int = 0,
    glass_sheen: bool = False,
):
  x1, y1, x2, y2 = [max(0, int(v)) for v in box]
  x2, y2 = min(img.width, x2), min(img.height, y2)
  if x2 <= x1 + 4 or y2 <= y1 + 4:
    return
  bw, bh = x2 - x1, y2 - y1
  crop_blur = img.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(blur_radius)).convert("RGBA")
  if gradient_bottom_boost > 0:
    tint_layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    td = ImageDraw.Draw(tint_layer)
    r_f, g_f, b_f, a_f = fill_rgba
    for ry in range(bh):
      a_cur = min(230, int(a_f + gradient_bottom_boost * (ry / max(1, bh - 1))))
      td.line([(0, ry), (bw, ry)], fill=(r_f, g_f, b_f, a_cur))
  else:
    tint_layer = Image.new("RGBA", (bw, bh), fill_rgba)
  blended = Image.alpha_composite(crop_blur, tint_layer)
  if glass_sheen:
    # Subtle top-glass light reflection so the panel reads like real tinted glass
    sheen = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sheen)
    sheen_h = min(110, bh // 4)
    for ry in range(sheen_h):
      a_s = int(28 * (1.0 - ry / max(1, sheen_h)))
      sd.line([(0, ry), (bw, ry)], fill=(255, 255, 255, a_s))
    blended = Image.alpha_composite(blended, sheen)
  mask = Image.new("L", (bw, bh), 0)
  ImageDraw.Draw(mask).rounded_rectangle([0, 0, bw - 1, bh - 1], radius=radius, fill=255)
  img.paste(blended.convert("RGB"), (x1, y1), mask)
  if outline_rgba:
    ol = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ol)
    od.rounded_rectangle([x1, y1, x2, y2], radius=radius, outline=outline_rgba, width=2)
    if glass_sheen:
      od.line([(x1 + radius, y1 + 1), (x2 - radius, y1 + 1)], fill=(255, 255, 255, 95), width=2)
    img.paste(Image.alpha_composite(img.convert("RGBA"), ol).convert("RGB"))


def _draw_pink_botanical_accents(img: Image.Image):
  """Whisper-clean champagne edge sparkles — zero bulky corner flowers colliding with top pills."""
  ol = Image.new("RGBA", img.size, (0, 0, 0, 0))
  d = ImageDraw.Draw(ol)
  for sx, sy, sr in ((CANVAS_W - 72, 420, 11), (CANVAS_W - 52, 462, 7), (46, 620, 8)):
    pts = [(sx, sy - sr), (sx + sr // 4, sy - sr // 4), (sx + sr, sy), (sx + sr // 4, sy + sr // 4),
           (sx, sy + sr), (sx - sr // 4, sy + sr // 4), (sx - sr, sy), (sx - sr // 4, sy - sr // 4)]
    d.polygon(pts, fill=(255, 230, 155, 165))
  img.paste(Image.alpha_composite(img.convert("RGBA"), ol).convert("RGB"))


def _draw_owls_geometric_accents(img: Image.Image):
  ol = Image.new("RGBA", img.size, (0, 0, 0, 0))
  d = ImageDraw.Draw(ol)
  for t_off, col in ((0, (255, 255, 255, 165)), (62, (186, 132, 255, 185))):
    for row in range(5):
      for col_i in range(row + 1):
        dx, dy = 26 + col_i * 14, 250 + t_off + row * 13
        d.ellipse([dx - 3, dy - 3, dx + 3, dy + 3], fill=col)
  for row in range(6):
    for col_i in range(row + 1):
      dx, dy = CANVAS_W - 28 - col_i * 15, 1170 + row * 14
      d.ellipse([dx - 3, dy - 3, dx + 3, dy + 3], fill=(186, 132, 255, 175))
  for sx, sy, sr, col in (
      (192, 138, 16, (255, 238, 195, 200)), (168, 178, 9, (255, 238, 195, 150)),
      (CANVAS_W - 150, 182, 15, (186, 132, 255, 215)), (CANVAS_W - 190, 224, 8, (255, 255, 255, 160)),
  ):
    pts = [(sx, sy - sr), (sx + sr // 4, sy - sr // 4), (sx + sr, sy), (sx + sr // 4, sy + sr // 4),
           (sx, sy + sr), (sx - sr // 4, sy + sr // 4), (sx - sr, sy), (sx - sr // 4, sy - sr // 4)]
    d.polygon(pts, fill=col)
  img.paste(Image.alpha_composite(img.convert("RGBA"), ol).convert("RGB"))


def _draw_imaginary_artwork_tag(img: Image.Image, margin_x: int = 44):
  """Whisper-subtle handwritten 'Imaginary artwork' note cleanly above the subtitle zone."""
  overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
  o_draw = ImageDraw.Draw(overlay)
  f_art = load_font(16, bold=False, style="script")
  lbl = "Imaginary artwork"
  tw = int(o_draw.textlength(lbl, font=f_art))
  tx, ty = img.width - margin_x - tw, 1432
  o_draw.text((tx + 1, ty + 1), lbl, font=f_art, fill=(4, 6, 12, 95))
  o_draw.text((tx, ty), lbl, font=f_art, fill=(235, 240, 248, 125))
  img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"))


def build_intro_collage_image(bg_paths: list[str], out_jpg: str, edition_slot: str = "MORNING") -> str:
  """Clean full-width 6-photo editorial polaroid collage — ZERO right-side colour bar (WI-04)."""
  valid = [p for p in bg_paths if p and os.path.isfile(p)]
  if not valid:
    return ""
  cw, ch = 996, 860
  slot_u = (edition_slot or "MORNING").upper()
  if slot_u == "PINK_BULLETIN":
    bg_col, grid_col = (52, 20, 40), (88, 40, 70)
    pin_cols = [(244, 134, 178), (255, 224, 140), (252, 246, 240)]
  elif slot_u == "OWLS_BOX":
    bg_col, grid_col = (18, 15, 46), (44, 36, 92)
    pin_cols = [(252, 198, 38), (186, 132, 255), (110, 232, 255)]
  else:
    bg_col, grid_col = (14, 22, 38), (30, 46, 74)
    pin_cols = [(220, 38, 56), (250, 198, 34), (92, 214, 255)]

  canvas = Image.new("RGBA", (cw, ch), (*bg_col, 255))
  g_draw = ImageDraw.Draw(canvas)
  for gx in range(0, cw, 48):
    g_draw.line([(gx, 0), (gx, ch)], fill=(*grid_col, 95), width=1)
  for gy in range(0, ch, 48):
    g_draw.line([(0, gy), (cw, gy)], fill=(*grid_col, 95), width=1)

  if len(valid) >= 6:
    layout = [
        (36, 36, 296, 360, -2.8, 0), (652, 34, 296, 360, 2.6, 1),
        (46, 434, 286, 354, 2.2, 2), (658, 430, 286, 354, -2.4, 0),
        (344, 24, 306, 372, -1.2, 1), (338, 412, 316, 376, 1.5, 2),
    ]
  else:
    layout = [
        (44, 42, 430, 375, -2.4, 0), (510, 38, 430, 375, 2.2, 1),
        (58, 438, 420, 365, 2.0, 2), (506, 432, 426, 368, -1.8, 0),
    ]

  border_px = 10
  for idx, (lx, ly, tw, th, angle, p_idx) in enumerate(layout):
    if idx >= len(valid):
      break
    try:
      im = _fit_cover(Image.open(valid[idx]).convert("RGB"), tw, th, v_bias=0.22)
      fw, fh = tw + border_px * 2, th + border_px * 2
      card = Image.new("RGBA", (fw, fh), (252, 248, 244, 255))
      card.paste(im.convert("RGBA"), (border_px, border_px))
      pad = 28
      sh_layer = Image.new("RGBA", (fw + pad * 2, fh + pad * 2), (0, 0, 0, 0))
      ImageDraw.Draw(sh_layer).rectangle([pad + 6, pad + 10, pad + fw + 6, pad + fh + 10], fill=(4, 6, 14, 155))
      sh_rot = sh_layer.filter(ImageFilter.GaussianBlur(12)).rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

      card_layer = Image.new("RGBA", (fw + pad * 2, fh + pad * 2), (0, 0, 0, 0))
      card_layer.paste(card, (pad, pad), card)
      card_rot = card_layer.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

      px = lx - (card_rot.width - fw) // 2
      py = ly - (card_rot.height - fh) // 2
      canvas.alpha_composite(sh_rot, (px, py))
      canvas.alpha_composite(card_rot, (px, py))

      pin_x, pin_y = lx + fw // 2, ly + 4
      pcol = pin_cols[p_idx % len(pin_cols)]
      ImageDraw.Draw(canvas).ellipse([pin_x - 8, pin_y - 8, pin_x + 8, pin_y + 8], fill=(*pcol, 255), outline=(255, 255, 255, 220), width=2)
    except Exception:
      continue

  os.makedirs(os.path.dirname(out_jpg), exist_ok=True)
  canvas.convert("RGB").save(out_jpg, "JPEG", quality=94)
  return out_jpg


_SEMANTIC_RED_RE = re.compile(
    r"\b(scam|looted|war|blast|dead|killed|burns?|burning|murdered|fake|trap|avoid|"
    r"bleeds?|poison|danger|banned|fraud|heist|stop|fire|panic|wrong|riots?|crash|"
    r"loss|tax|hike|alert|warning|mistake|fail|arrested|trapped|clash|summoned|"
    r"shut|closed|demolition|friction|outage)\b",
    re.I,
)
_SEMANTIC_BLUE_RE = re.compile(
    r"\b(buy|save|savings|relief|win|won|fixed|free|safe|verify|clean|1930|100|"
    r"cure|glow|smart|freehand|hack|fix|check|verified|proof|benefit|bonus|help|target)\b",
    re.I,
)
_SEMANTIC_GOLD_RE = re.compile(
    r"(?::P|\?|!|\b(?:actually|gold|silver|platinum|diamond|rashi|2027|secret|twist|myth|unpopular|rating)\b)",
    re.I,
)
_SOLEMN_OBIT_RE = re.compile(
    r"\b(passes?\s+away|passed\s+away|dies?\s+at|died\s+at|obituary|mourns?|funeral|death\s+toll|tragedy)\b",
    re.I,
)


def _pick_semantic_pill_colors(
    text: str, default_bg: tuple, default_fg: tuple, slot_u: str = "MORNING", full_context: str = ""
) -> tuple[tuple, tuple]:
  """Maps text meaning to semantic colors (Pearl=Obituary, Red=Danger/Shutdown, Blue=Proof/Savings, Gold=Curiosity)."""
  t = str(text or "")
  ctx = f"{t} {full_context or ''}"
  if _SOLEMN_OBIT_RE.search(ctx):
    return (198, 214, 236), (14, 22, 38)
  if _SEMANTIC_RED_RE.search(t):
    if slot_u == "PINK_BULLETIN":
      return (214, 42, 98), (255, 255, 255)
    return (225, 29, 56), (255, 255, 255)
  if _SEMANTIC_BLUE_RE.search(t):
    return (26, 138, 224), (255, 255, 255)
  if _SEMANTIC_GOLD_RE.search(t):
    return (250, 198, 34), (16, 20, 34)
  if slot_u == "PINK_BULLETIN" and default_bg == (250, 198, 34):
    return (232, 68, 128), (255, 255, 255)
  if slot_u == "OWLS_BOX" and default_bg == (250, 198, 34):
    return (142, 82, 248), (255, 255, 255)
  return default_bg, default_fg


def _pick_situational_icon(beat: dict, slot_u: str = "MORNING") -> tuple[str, tuple[int, int, int], str]:
  """Returns (glyph, rgb, sfx_key) for animated floating Indian/2050s situational icons."""
  reg = str(beat.get("region") or "").upper()
  hl = str(beat.get("locked_title") or beat.get("screen_headline") or "")
  blob = f"{hl} {beat.get('hero_stat', '')} {beat.get('category', '')} {beat.get('narration', '')[:200]}"
  if _SOLEMN_OBIT_RE.search(blob):
    return "• • •", (214, 228, 248), ""
  if reg in ("BULLION", "MARKETS") or re.search(r"(?:₹|crore|lakh|gold|silver|platinum|nifty|sensex|scam|looted|budget|rupee)", blob, re.I):
    if reg == "MARKETS" and re.search(r"\b(rally|gain|up|surge|buy)\b", blob, re.I):
      return "↑ ↑ ↑", (74, 222, 128), "coin"
    if reg == "MARKETS" and re.search(r"\b(crash|fall|drop|down|avoid|bleeds)\b", blob, re.I):
      return "↓ ↓ ↓", (255, 84, 104), "alert"
    return "₹ ₹ ₹", (255, 212, 71), "coin"
  if re.search(r"\b(1930|cyber|apk|upi\s+scam|fraud|helpline)\b", blob, re.I):
    return "DIAL 1930", (92, 225, 255), "interface"
  if reg in ("OTT", "ANIME"):
    return "★ ★ ★", (255, 212, 71), "sparkle"
  if reg in ("CULINARY", "EATING_HABITS"):
    return ("20 MIN" if slot_u == "EVENING" else "5 MIN"), (255, 212, 71), "clock"
  if reg == "WEATHER":
    return "❄ °C", (116, 224, 255), "wind"
  if reg == "REMEDY" or (slot_u == "OWLS_BOX" and reg == "ASTROLOGY"):
    return "☾ ✦", (210, 178, 255), "chime"
  if reg in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "SELFIE", "ASTROLOGY"):
    return "✦ ✦ ✦", (255, 226, 152), "sparkle"
  if reg in ("LADIES_GYM", "WOMEN_WINS", "COMEBACK"):
    return "✔ ✔ ✔", (74, 222, 128), "achievement"
  if reg == "SPORTS_OTT" or re.search(r"\b(vs|clash|alliance|seat|derby|match|debate)\b", blob, re.I):
    return "VS", (255, 118, 96), "impact"
  if "?!" in hl:
    return "?!", (255, 188, 56), "gasp"
  if "?" in hl:
    return "? ? ?", (92, 225, 255), "clock"
  if _SEMANTIC_RED_RE.search(hl):
    return "! ! !", (255, 84, 104), "slam"
  return "", (255, 212, 71), ""


def _render_floating_icon_png(glyph: str, rgb: tuple[int, int, int], out_png: str) -> tuple[int, int]:
  """Renders a glowing translucent liquid-glass floating icon badge (₹ ₹ ₹ / ? ? ? / ! ! ! / ★ ★ ★ / ✦ ✦ ✦)."""
  w, h = 290, 108
  img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  ImageDraw.Draw(glow).rounded_rectangle([24, 18, w - 24, h - 18], radius=34, fill=(*rgb, 95))
  img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(14)))
  d = ImageDraw.Draw(img)
  d.rounded_rectangle([28, 22, w - 28, h - 22], radius=30, fill=(10, 16, 32, 178), outline=(*rgb, 225), width=2)
  d.rounded_rectangle([31, 25, w - 31, h - 25], radius=27, outline=(255, 255, 255, 42), width=1)
  d.line([(54, 23), (w - 54, 23)], fill=(255, 255, 255, 148), width=2)
  ic_sz = 44 if len(glyph) <= 5 else 34
  if any(ch in glyph for ch in "★✦❄☾✔↑↓•") and os.path.isfile(r"C:\Windows\Fonts\seguisym.ttf"):
    f_ic = ImageFont.truetype(r"C:\Windows\Fonts\seguisym.ttf", ic_sz)
  else:
    f_ic = _get_rupee_font(load_font(ic_sz, bold=True, style="pro_display"))
  bb = d.textbbox((0, 0), glyph, font=f_ic)
  tx = (w - (bb[2] - bb[0])) // 2 - bb[0]
  ty = (h - (bb[3] - bb[1])) // 2 - bb[1]
  d.text((tx + 2, ty + 3), glyph, font=f_ic, fill=(4, 6, 14, 210))
  d.text((tx, ty), glyph, font=f_ic, fill=(*rgb, 255))
  img.save(out_png)
  return w, h


def _draw_modern_headline_lines(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    hl_tokens: set[str],
    font,
    start_x: int,
    start_y: int,
    line_step: int,
    hl_bg: tuple,
    hl_fg: tuple,
    base_fg: tuple = (255, 255, 255),
    use_flat_block: bool = True,
    align_center: bool = False,
    box_w: int = 992,
    tracking: float = 2.2,
    slot_u: str = "MORNING",
    use_dual_font_accent: bool = False,
) -> int:
  """2050s Dual-Font + Semantic Pill Headline Renderer (Red=Danger, Blue=Proof, Gold/Italic-Serif=Curiosity)."""
  _strip_chars = ".,!?:;\"'…—–-"
  def _norm_hl_tok(tok_s: str) -> str:
    tu = tok_s.strip().upper()
    return tu if tu in _EMOTICON_TOKS else tu.strip(_strip_chars)

  base_sz = max(24, int(getattr(font, "size", 56) or 56))
  accent_font = load_font(int(base_sz * 1.06), bold=True, style="italic_serif") if use_dual_font_accent else font

  y = start_y
  max_bottom = start_y
  any_hl_match = any(_norm_hl_tok(w) in hl_tokens for ln in lines for w in ln.split())
  sp_w = draw.textlength(" ", font=font) + tracking * 1.4
  trans_pad = 12.0

  for li, line in enumerate(lines):
    words = line.split()
    if not words:
      y += line_step
      continue
    flags = [
        (True if (use_flat_block and not any_hl_match and li == 0) else (_norm_hl_tok(w) in hl_tokens))
        for w in words
    ]
    w_fonts = [(accent_font if (use_dual_font_accent and flags[wi]) else font) for wi in range(len(words))]
    w_tracks = [(0.6 if (use_dual_font_accent and flags[wi]) else tracking) for wi in range(len(words))]
    w_widths = [_tracked_text_width(draw, w, w_fonts[wi], tracking=w_tracks[wi]) for wi, w in enumerate(words)]

    total_w = 0.0
    for wi, ww in enumerate(w_widths):
      total_w += ww
      if wi < len(words) - 1:
        total_w += sp_w + (trans_pad if (use_flat_block and flags[wi] != flags[wi + 1]) else 0.0)

    x_start = start_x + max(0, (box_w - int(round(total_w))) // 2) if align_center else start_x
    bbox = draw.textbbox((x_start, y), line, font=font)

    x_spans: list[tuple[float, float]] = []
    cx = float(x_start)
    for wi, ww in enumerate(w_widths):
      x_spans.append((cx, cx + ww))
      if wi < len(words) - 1:
        cx += ww + sp_w + (trans_pad if (use_flat_block and flags[wi] != flags[wi + 1]) else 0.0)

    if use_flat_block and any(flags):
      run_fg_map: dict[int, tuple] = {}
      idx_w = 0
      while idx_w < len(words):
        if flags[idx_w]:
          run_end = idx_w
          while run_end + 1 < len(words) and flags[run_end + 1]:
            run_end += 1
          run_txt = " ".join(words[idx_w : run_end + 1])
          p_bg, p_fg = _pick_semantic_pill_colors(run_txt, hl_bg, hl_fg, slot_u=slot_u, full_context=" ".join(lines))
          rx1 = int(round(x_spans[idx_w][0])) - 12
          rx2 = int(round(x_spans[run_end][1])) + 12
          draw.rounded_rectangle([rx1, bbox[1] - 10, rx2, bbox[3] + 10], radius=12, fill=p_bg)
          for km in range(idx_w, run_end + 1):
            run_fg_map[km] = p_fg
          idx_w = run_end + 1
        else:
          idx_w += 1

      for wi, w in enumerate(words):
        wx = int(round(x_spans[wi][0]))
        if flags[wi]:
          _draw_tracked_text(draw, (wx, y), w, w_fonts[wi], run_fg_map.get(wi, hl_fg), tracking=w_tracks[wi])
        else:
          # Crisp 2px dark outline + shadow keeps white words razor-sharp even over bright skies/windows
          for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2), (3, 4)):
            _draw_tracked_text(draw, (wx + ox, y + oy), w, font, (6, 10, 18), tracking=tracking)
          _draw_tracked_text(draw, (wx, y), w, font, base_fg, tracking=tracking)
      max_bottom = max(max_bottom, bbox[3] + 14)
    else:
      for wi, w in enumerate(words):
        wx = int(round(x_spans[wi][0]))
        wf = w_fonts[wi]
        wt = w_tracks[wi]
        if flags[wi]:
          sem_bg, _ = _pick_semantic_pill_colors(w, hl_bg, hl_fg, slot_u=slot_u)
          # Brighten semantic ink for high-contrast floating text without a solid pill
          col = (255, 92, 108) if sem_bg == (225, 29, 56) else ((92, 198, 255) if sem_bg == (26, 138, 224) else hl_bg)
          wy = y - (2 if use_dual_font_accent else 0)
        else:
          col, wy = base_fg, y
        _draw_tracked_text(draw, (wx + 3, wy + 4), w, wf, (4, 6, 14), tracking=wt)
        _draw_tracked_text(draw, (wx + 1, wy + 2), w, wf, (6, 10, 18), tracking=wt)
        _draw_tracked_text(draw, (wx, wy), w, wf, col, tracking=wt)
      max_bottom = max(max_bottom, bbox[3] + 10)
    y += line_step
  return max(y, max_bottom)

def _find_custom_opener_asset(slot_u: str) -> str:
  """Finds your Google Flow branded opener image in assets/openers/ (or assets/) for the active show."""
  assets_root = os.path.dirname(OPENERS_DIR)
  stem_map = {
      "MORNING": ("opener_morning", "morning_opener", "morning_riser_opener", "morning_sun"),
      "PINK_BULLETIN": ("opener_pink", "pink_opener", "pink_bulletin_opener", "pink_girls"),
      "EVENING": ("opener_evening", "evening_opener", "evening_bites_opener", "evening_moon"),
      "OWLS_BOX": ("opener_owls", "owls_opener", "owls_box_opener", "owls_girls"),
  }
  stems = stem_map.get(slot_u, ("opener_morning",))
  for folder in (OPENERS_DIR, assets_root):
    if not os.path.isdir(folder):
      continue
    for stem in stems:
      for ext in (".png", ".jpg", ".jpeg", ".webp"):
        cand = os.path.join(folder, stem + ext)
        if os.path.isfile(cand) and os.path.getsize(cand) > 5000:
          return cand
  return ""


def _render_branded_opener_screen(slot_u: str, out_png: str):
  """Uses your saved Google Flow 9:16 opener directly; falls back to clean branded Pillow card if not saved yet."""
  custom_path = _find_custom_opener_asset(slot_u)
  if custom_path:
    raw_im = Image.open(custom_path).convert("RGB")
    fitted = _fit_cover(raw_im, CANVAS_W, CANVAS_H, v_bias=0.5)
    fitted.save(out_png)
    print(f"[Step 4 | Branded Opener] Loaded custom asset -> {os.path.basename(custom_path)}", flush=True)
    return

  # Built-in fallback if the Google Flow image hasn't been dropped into assets/openers/ yet
  is_pink = slot_u == "PINK_BULLETIN"
  is_owls = slot_u == "OWLS_BOX"
  is_evening = slot_u == "EVENING"

  img = Image.new("RGB", (CANVAS_W, CANVAS_H), (7, 10, 18))
  draw = ImageDraw.Draw(img)
  if is_pink:
    base_top, base_bot = (252, 224, 236), (232, 176, 202)
    face_rgb, rule_rgb, sub_rgb, sh_rgb = (88, 18, 52), (204, 58, 118), (112, 30, 68), (255, 244, 248)
    show_sub = "Pink Bulletin"
  elif is_owls:
    base_top, base_bot = (14, 11, 34), (7, 6, 18)
    face_rgb, rule_rgb, sub_rgb, sh_rgb = (248, 244, 255), (252, 198, 38), (214, 198, 246), (4, 3, 12)
    show_sub = "OWL'S BOX"
  elif is_evening:
    base_top, base_bot = (10, 16, 28), (6, 9, 16)
    face_rgb, rule_rgb, sub_rgb, sh_rgb = (244, 248, 255), (234, 96, 52), (196, 212, 234), (4, 6, 12)
    show_sub = "QUICK EVENING BITES"
  else:
    base_top, base_bot = (28, 108, 176), (16, 32, 58)
    face_rgb, rule_rgb, sub_rgb, sh_rgb = (255, 252, 246), (255, 214, 88), (224, 238, 252), (10, 20, 38)
    show_sub = "MORNING RISER"

  for ry in range(CANVAS_H):
    t = ry / max(1, CANVAS_H - 1)
    draw.line(
        [(0, ry), (CANVAS_W, ry)],
        fill=(
            int(base_top[0] + (base_bot[0] - base_top[0]) * t),
            int(base_top[1] + (base_bot[1] - base_top[1]) * t),
            int(base_top[2] + (base_bot[2] - base_top[2]) * t),
        ),
    )

  if is_pink:
    _draw_pink_botanical_accents(img)
  elif is_owls:
    _draw_owls_geometric_accents(img)
  draw = ImageDraw.Draw(img)

  disp_style = "casual_hand" if (is_pink or is_owls) else "pro_display"
  f_top = load_font(54, bold=True, style="casual_body" if (is_pink or is_owls) else "pro_mono")
  f_main = load_font(126, bold=True, style=disp_style)
  f_sub = load_font(30, bold=True, style="casual_hand" if (is_pink or is_owls) else "pro_mono")

  t1, t2 = "THE AI", "NEWSROOM"
  w1 = _tracked_text_width(draw, t1, f_top, tracking=16.0)
  bb2 = draw.textbbox((0, 0), t2, font=f_main)
  w2, h2 = bb2[2] - bb2[0], bb2[3] - bb2[1]

  mid_y = 880
  y1 = mid_y - 126
  y2 = mid_y - 36 - bb2[1]
  x1 = (CANVAS_W - w1) // 2
  x2 = (CANVAS_W - w2) // 2 - bb2[0]

  draw.rounded_rectangle([CANVAS_W // 2 - 220, y1 - 36, CANVAS_W // 2 + 220, y1 - 31], radius=3, fill=rule_rgb)
  _draw_tracked_text(draw, (x1 + 3, y1 + 4), t1, f_top, sh_rgb, tracking=16.0)
  _draw_tracked_text(draw, (x1, y1), t1, f_top, rule_rgb, tracking=16.0)
  draw.text((x2 + 4, y2 + 6), t2, font=f_main, fill=sh_rgb)
  draw.text((x2, y2), t2, font=f_main, fill=face_rgb)
  draw.rounded_rectangle([CANVAS_W // 2 - 220, mid_y + h2 + 24, CANVAS_W // 2 + 220, mid_y + h2 + 29], radius=3, fill=rule_rgb)

  ws = _tracked_text_width(draw, show_sub, f_sub, tracking=7.0)
  _draw_tracked_text(draw, ((CANVAS_W - ws) // 2, mid_y + h2 + 54), show_sub, f_sub, sub_rgb, tracking=7.0)
  img.save(out_png)


def _extract_ui_fg_rgba(
    still_rgb: Image.Image,
    bg_clean_rgb: Image.Image,
    solid_boxes: list[tuple[int, int, int, int]],
    out_fg_png: str,
) -> str:
  """Extracts a razor-sharp transparent RGBA foreground layer (pills + headlines) for 2.5D split-plane kinetic motion."""
  st_arr = np.asarray(still_rgb, dtype=np.int16)
  bg_arr = np.asarray(bg_clean_rgb, dtype=np.int16)
  diff_max = np.max(np.abs(st_arr - bg_arr), axis=2)
  alpha = np.clip((diff_max - 5) * 14, 0, 255).astype(np.uint8)
  # Guarantee solid alpha inside frosted-glass pill rects so translucent cards never develop pinholes
  if solid_boxes:
    box_m = Image.new("L", still_rgb.size, 0)
    bd = ImageDraw.Draw(box_m)
    for (x1, y1, x2, y2) in solid_boxes:
      bd.rounded_rectangle([x1, y1, x2, y2], radius=24, fill=255)
    alpha = np.maximum(alpha, np.asarray(box_m, dtype=np.uint8))
  rgba = np.dstack([np.asarray(still_rgb, dtype=np.uint8), alpha])
  Image.fromarray(rgba).save(out_fg_png)
  return out_fg_png


_STORY_HL_ZONE_LOCK: dict[tuple[int, str], tuple[str, int, int, int]] = {}


def render_fullbleed_frame(
    beat: dict,
    out_png: str,
    bg_image_path: str = "",
    edition_slot: str = "MORNING",
    force_bbc_opener: bool = False,
    scene_design: dict | None = None,
) -> tuple[int, int, int, int]:
  """Renders a modern full-bleed 1080x1920 frame and returns the lower scroll viewport (vx1, vy1, vw, vh)."""
  slot_u = (edition_slot or "MORNING").upper()
  is_pink = slot_u == "PINK_BULLETIN"
  is_owls = slot_u == "OWLS_BOX"
  is_evening = slot_u == "EVENING"
  is_news = not (is_pink or is_owls)

  bid = str(beat.get("beat_id", ""))
  is_intro = (bid in ("beat_00_cold_open", "beat_00_intro")) and not force_bbc_opener
  is_outro = (bid == "beat_99_outro") and not force_bbc_opener
  is_opener = force_bbc_opener or is_bbc_news_opener_beat(beat)

  # --- 1. BRANDED SHOW OPENER (beat_00_cold_open & beat_00_intro hold seamlessly on THE AI NEWSROOM) ---
  if is_intro:
    _render_branded_opener_screen(slot_u, out_png)
    return 72, 1480, CANVAS_W - 216, 60

  raw_reg = str(beat.get("region", "")).upper()
  region_key = raw_reg if raw_reg in THEMES else ("WEST_BENGAL" if "BENGAL" in raw_reg else ("WORLD" if "WORLD" in raw_reg else "INDIA"))
  theme = dict(THEMES[region_key])
  if is_evening and is_news and region_key in ("WEST_BENGAL", "INDIA", "WORLD"):
    theme["accent"] = (234, 88, 42)
    theme["surface"] = (14, 24, 30)
    theme["tint"] = (14, 28, 34)

  design = dict(scene_design or {})
  if design.get("scrim_tint_hex"):
    dt_rgb = parse_hex_rgb(design["scrim_tint_hex"], theme["surface"])
    # Harmonize scrim tint gently with scene lighting while guaranteeing dark contrast
    theme["surface"] = tuple(min(54, int(theme["surface"][i] * 0.55 + dt_rgb[i] * 0.45)) for i in range(3))

  margin_x = 44
  right_safe_pad = 118  # Wider readable canvas while staying cleanly clear of Reels right icons
  safe_w = CANVAS_W - margin_x - right_safe_pad
  top_pill_y = 296      # Default top band (dynamically shifted below if OpenCV detects a face in top third!)

  v_layout = design.get("vision_layout") if isinstance(design.get("vision_layout"), dict) else {}
  v_bias_use = max(0.05, min(0.42, float(design.get("crop_v_bias", 0.16))))
  h_bias_use = max(0.15, min(0.85, float(design.get("crop_h_bias", 0.50))))

  # --- 2. 2050s SPATIAL FULL-BLEED STORY / SEGMENT OPENER (ZERO HEAVY BOXES) ---
  if is_opener:
    img = _build_fullbleed_canvas(
        bg_image_path, theme, slot_u, art_top_y=0, is_detail_card=False, v_bias=v_bias_use, h_bias=h_bias_use
    )
    if is_pink:
      _draw_pink_botanical_accents(img)
    elif is_owls:
      _draw_owls_geometric_accents(img)
    face_boxes, focal_objs = get_protected_boxes(img, v_layout, include_focal_objects=True)
    rk_lock = int(beat.get("story_rank", 0))
    lock_key = (rk_lock, str(bg_image_path or ""))
    seed_ui = int(hashlib.md5(f"{rk_lock}:{slot_u}".encode("utf-8")).hexdigest()[:8], 16)
    if rk_lock > 0 and region_key not in SPECIAL_REGIONS_CARD and lock_key in _STORY_HL_ZONE_LOCK:
      hl_zone, hl_x, hl_pill_y, hl_box_w = _STORY_HL_ZONE_LOCK[lock_key]
    else:
      hl_zone, hl_x, hl_pill_y, hl_box_w = pick_best_headline_zone(
          img, face_boxes, preferred_zone=str(design.get("headline_zone") or "TOP_WIDE"),
          has_lower_content=True, vision_layout=v_layout, seed=seed_ui,
      )
      if rk_lock > 0 and region_key not in SPECIAL_REGIONS_CARD:
        _STORY_HL_ZONE_LOCK[lock_key] = (hl_zone, hl_x, hl_pill_y, hl_box_w)
    if hl_pill_y > 420:
      # Soft local cinematic backdrop when headline shifts below chin/shoulder band so text never washes out
      ov_sc = Image.new("RGBA", img.size, (0, 0, 0, 0))
      osd = ImageDraw.Draw(ov_sc)
      for ry in range(max(0, hl_pill_y - 45), min(CANVAS_H, hl_pill_y + 295)):
        dist_n = abs(ry - (hl_pill_y + 120)) / 180.0
        a_s = int(145 * max(0.0, 1.0 - dist_n ** 1.6))
        osd.line([(0, ry), (CANVAS_W, ry)], fill=(*theme["surface"], a_s))
      img = Image.alpha_composite(img.convert("RGBA"), ov_sc).convert("RGB")
    bg_clean_png = out_png.replace(".png", "_bg.png")
    img.save(bg_clean_png)
    draw = ImageDraw.Draw(img)

    disp_style = "casual_hand" if (is_pink or is_owls) else "pro_display"
    pill_style = "casual_body" if (is_pink or is_owls) else "pro_mono"

    cat_tag = (beat.get("screen_tag") or beat.get("category") or "UPDATE").upper()
    f_cat = load_font(30, bold=True, style=pill_style)
    cat_tr = 1.8
    cw_tag = _tracked_text_width(draw, cat_tag, f_cat, tracking=cat_tr) + 48

    raw_hl = str(beat.get("locked_title") or beat.get("screen_headline") or "LIVE UPDATE").strip()
    if is_pink:
      _keep_upper = {"OTT", "SPF", "DIY", "AC", "PCOS", "UV", "TV", "AI", "BMI", "EU", "US", "UK", "UPI", "G20", "IPL", "ISL", "IST"}
      def _pink_tc_tok(tok: str) -> str:
        return "-".join(p.upper() if p.strip(".,!?:;&").upper() in _keep_upper else p.capitalize() for p in tok.split("-"))
      hl_txt = " ".join(_pink_tc_tok(w) for w in raw_hl.split())
      hl_tr = 1.4
    else:
      hl_txt = raw_hl.upper()
      hl_tr = 2.2
    hl_tokens = {
        (tok.strip().upper() if tok.strip().upper() in _EMOTICON_TOKS else tok.strip(".,!?:;\"'…—–-").upper())
        for ph in (beat.get("locked_highlights") or beat.get("highlight_words") or [])
        for tok in str(ph).split()
        if (tok.strip().upper() in _EMOTICON_TOKS or len(tok.strip(".,!?:;\"'…—–-")) >= 2)
    }

    # Measure real rendered width first; push headline left/right to stay inside canvas before shrinking font
    left_safe = margin_x
    right_safe = CANVAS_W - 56
    h_sz = (74 if hl_box_w < 640 else (84 if not is_owls else 86))
    f_hl = load_font(h_sz, bold=True, style=disp_style)
    hl_lines = wrap_text(draw, hl_txt, f_hl, hl_box_w, tracking=hl_tr)
    max_hl_ln = 3 if hl_box_w < 640 else 2
    while len(hl_lines) > max_hl_ln and h_sz > 38:
      h_sz -= 4
      f_hl = load_font(h_sz, bold=True, style=disp_style)
      hl_lines = wrap_text(draw, hl_txt, f_hl, hl_box_w, tracking=hl_tr)
    if len(hl_lines) > max_hl_ln:
      max_hl_ln = len(hl_lines)

    hl_x = max(left_safe, hl_x)
    max_ln_w = max((_tracked_text_width(draw, ln, f_hl, tracking=hl_tr) for ln in hl_lines[:max_hl_ln]), default=0) + 36
    if hl_x + max_ln_w > right_safe:
      hl_x = max(left_safe, right_safe - max_ln_w)
    while hl_x + max_ln_w > right_safe and h_sz > 44:
      h_sz -= 4
      f_hl = load_font(h_sz, bold=True, style=disp_style)
      hl_lines = wrap_text(draw, hl_txt, f_hl, max(360, right_safe - left_safe - 36), tracking=hl_tr)
      max_ln_w = max((_tracked_text_width(draw, ln, f_hl, tracking=hl_tr) for ln in hl_lines[:max_hl_ln]), default=0) + 36
      if hl_x + max_ln_w > right_safe:
        hl_x = max(left_safe, right_safe - max_ln_w)

    cat_x = max(left_safe, min(hl_x, right_safe - cw_tag))
    _draw_frosted_glass_box(img, (cat_x, hl_pill_y, cat_x + cw_tag, hl_pill_y + 56), 28, (*theme["accent"], 208), (255, 255, 255, 165), blur_radius=12, glass_sheen=True)
    draw = ImageDraw.Draw(img)
    _draw_centered_pill(
        draw, (cat_x, hl_pill_y, cat_x + cw_tag, hl_pill_y + 56),
        cat_tag, f_cat, None, (255, 255, 255), tracking=cat_tr,
    )

    line_step = int(h_sz * 1.22)
    _draw_modern_headline_lines(
        draw, hl_lines[:max_hl_ln], hl_tokens, f_hl, hl_x, hl_pill_y + 72, line_step,
        theme["hl_bg"], theme["hl_fg"], use_flat_block=True, tracking=hl_tr, slot_u=slot_u,
    )

    # Floating Semantic Data Pills tucked cleanly above Zone-C captions (leaving y=380..1220 100% open!)
    hero_stat = (beat.get("hero_stat") or "").upper()
    raw_chips = [str(c).strip().upper() for c in (beat.get("screen_bullets") or []) if str(c).strip()]
    def _num_keys(s: str) -> set[str]:
      return {re.sub(r"[^0-9.]", "", m) for m in re.findall(r"(?:[₹$€£]\s*\d[\d,]*(?:\.\d+)?|\b\d+\.\d+\b|\b\d{2,}[\d,]*(?:\.\d+)?)", s)}

    pills: list[str] = []
    used_nums: set[str] = set()
    for rc in ([hero_stat] if hero_stat else []) + raw_chips:
      if not rc:
        continue
      rc_nums = _num_keys(rc)
      if any(rc in ex or ex in rc for ex in pills) or (rc_nums and (rc_nums & used_nums)):
        continue
      pills.append(rc)
      used_nums |= rc_nums
      if len(pills) >= 2:
        break
    pills_y = 1272
    px = margin_x
    for p_txt in pills:
      avail_w = (CANVAS_W - right_safe_pad) - px
      if avail_w < 190:
        break
      p_sz, pl_tr = 27, 1.4
      f_pl = load_font(p_sz, bold=True, style=pill_style)
      while p_sz > 20 and (_tracked_text_width(draw, p_txt, f_pl, tracking=pl_tr) + 44) > avail_w:
        p_sz -= 1
        pl_tr = max(0.6, pl_tr - 0.15)
        f_pl = load_font(p_sz, bold=True, style=pill_style)
      # Word-boundary trim ONLY if still wider than remaining row width (zero mid-word 'DISPL...' cutoffs!)
      if (_tracked_text_width(draw, p_txt, f_pl, tracking=pl_tr) + 44) > avail_w:
        p_words = p_txt.split()
        while len(p_words) > 2 and (_tracked_text_width(draw, " ".join(p_words), f_pl, tracking=pl_tr) + 44) > avail_w:
          p_words.pop()
        p_txt = " ".join(p_words).rstrip(",:-")
      pw = min(avail_w, _tracked_text_width(draw, p_txt, f_pl, tracking=pl_tr) + 44)
      p_bg_s, p_fg_s = _pick_semantic_pill_colors(p_txt, theme["surface"], (248, 251, 255), slot_u=slot_u, full_context=hl_txt)
      _draw_frosted_glass_box(
          img, (px, pills_y, px + pw, pills_y + 60), 30,
          (*p_bg_s, 198), (255, 255, 255, 165), blur_radius=12, glass_sheen=True,
      )
      draw = ImageDraw.Draw(img)
      _draw_centered_pill(draw, (px, pills_y, px + pw, pills_y + 60), p_txt, f_pl, None, p_fg_s, tracking=pl_tr)
      px += pw + 14

    if bg_image_path and os.path.isfile(bg_image_path):
      _draw_imaginary_artwork_tag(img, margin_x=right_safe_pad)
    img.save(out_png)
    ui_fg_png = out_png.replace(".png", "_fg.png")
    op_solid_boxes = [(hl_x, hl_pill_y, hl_x + cw_tag, hl_pill_y + 56)]
    if pills:
      op_solid_boxes.append((margin_x, pills_y, min(CANVAS_W - margin_x, max(margin_x + 220, px)), pills_y + 60))
    _extract_ui_fg_rgba(img, Image.open(bg_clean_png).convert("RGB"), op_solid_boxes, ui_fg_png)
    hl_end_y = hl_pill_y + 72 + len(hl_lines[:max_hl_ln]) * line_step + 14
    bg_inp_op, subj_cut_op = "", ""
    if face_boxes:
      h_bias_use = max(0.15, min(0.85, float(design.get("crop_h_bias", 0.50))))
      ok_p, p_bg, p_fg = extract_subject_parallax_layers(
          Image.open(bg_clean_png).convert("RGB"),
          face_boxes,
          out_png.replace(".png", "_bginp.png"),
          out_png.replace(".png", "_subj.png"),
          cache_key=f"{bg_image_path}:{v_bias_use:.2f}:{h_bias_use:.2f}",
      )
      if ok_p:
        bg_inp_op, subj_cut_op = p_bg, p_fg
    _FRAME_META_BY_PNG[out_png] = {
        "bg_clean_png": bg_clean_png,
        "bg_inpaint_png": bg_inp_op,
        "subj_cutout_png": subj_cut_op,
        "ui_fg_png": ui_fg_png,
        "is_opener": True,
        "face_boxes": face_boxes,
        "focal_object_boxes": focal_objs,
        "vision_layout": v_layout,
        "screen_design": design,
        "top_text_box": (hl_x, hl_pill_y, hl_x + hl_box_w, hl_end_y),
        "bottom_text_box": (margin_x, pills_y, min(CANVAS_W - margin_x, max(margin_x + 240, px)), pills_y + 62) if pills else None,
        "forbidden_boxes": [
            (hl_x - 12, hl_pill_y - 14, hl_x + hl_box_w + 12, hl_end_y + 14),
            (margin_x - 10, pills_y - 12, CANVAS_W - margin_x, pills_y + 74),
        ],
    }
    return margin_x, 1290, safe_w, 60

  # --- 3. 2050s SPATIAL FLOATING-OVERLAY DETAIL FRAME (NO HEAVY BOTTOM GLASS SLAB!) ---
  h_bias_use = max(0.15, min(0.85, float(design.get("crop_h_bias", 0.50))))
  img = _build_fullbleed_canvas(
      bg_image_path, theme, slot_u, art_top_y=0, is_detail_card=True, v_bias=v_bias_use, h_bias=h_bias_use
  )
  if is_pink:
    _draw_pink_botanical_accents(img)
  elif is_owls:
    _draw_owls_geometric_accents(img)
  face_boxes, focal_objs = get_protected_boxes(img, v_layout, include_focal_objects=True)
  rk_lock_d = int(beat.get("story_rank", 0))
  lock_key_d = (rk_lock_d, str(bg_image_path or ""))
  seed_ui_d = int(hashlib.md5(f"{rk_lock_d}:{slot_u}".encode("utf-8")).hexdigest()[:8], 16)
  if (not is_outro) and rk_lock_d > 0 and region_key not in SPECIAL_REGIONS_CARD and lock_key_d in _STORY_HL_ZONE_LOCK:
    hl_zone_d, hl_x_d, hl_pill_y_d, hl_box_w_d = _STORY_HL_ZONE_LOCK[lock_key_d]
  else:
    hl_zone_d, hl_x_d, hl_pill_y_d, hl_box_w_d = pick_best_headline_zone(
        img,
        face_boxes,
        preferred_zone=("TOP_LEFT" if is_outro else str(design.get("headline_zone") or "TOP_WIDE")),
        has_lower_content=True,
        vision_layout=v_layout,
        seed=seed_ui_d,
    )
    if (not is_outro) and rk_lock_d > 0 and region_key not in SPECIAL_REGIONS_CARD:
      _STORY_HL_ZONE_LOCK[lock_key_d] = (hl_zone_d, hl_x_d, hl_pill_y_d, hl_box_w_d)
  # Keep Outro headline cleanly in upper half so it NEVER collides with Outro bullets & A/B poll boxes!
  if is_outro and hl_pill_y_d > 540:
    hl_pill_y_d = 310
    hl_box_w_d = min(hl_box_w_d, 500)
  # If a close-up portrait puts the eyes in the top third (e.g. CHILL GRIPS KOLKATA), move pill+headline cleanly below the chin!
  if hl_pill_y_d > 420:
    ov_sc = Image.new("RGBA", img.size, (0, 0, 0, 0))
    osd = ImageDraw.Draw(ov_sc)
    for ry in range(max(0, hl_pill_y_d - 42), min(CANVAS_H, hl_pill_y_d + 275)):
      dist_n = abs(ry - (hl_pill_y_d + 110)) / 165.0
      a_s = int(148 * max(0.0, 1.0 - dist_n ** 1.6))
      osd.line([(0, ry), (CANVAS_W, ry)], fill=(*theme["surface"], a_s))
    img = Image.alpha_composite(img.convert("RGBA"), ov_sc).convert("RGB")
  bg_clean_png = out_png.replace(".png", "_bg.png")
  img.save(bg_clean_png)
  draw = ImageDraw.Draw(img)

  disp_style = "casual_hand" if (is_pink or is_owls) else "pro_display"
  pill_style = "casual_body" if (is_pink or is_owls) else "pro_mono"
  body_style = "casual_body" if (is_pink or is_owls) else "sans"

  cat_tag = (beat.get("screen_tag") or beat.get("category") or "DETAIL").upper()
  f_cat = load_font(29, bold=True, style=pill_style)
  cat_tr = 1.6
  cw_tag = _tracked_text_width(draw, cat_tag, f_cat, tracking=cat_tr) + 44
  _draw_frosted_glass_box(img, (hl_x_d, hl_pill_y_d, hl_x_d + cw_tag, hl_pill_y_d + 56), 28, (*theme["accent"], 208), (255, 255, 255, 165), blur_radius=12, glass_sheen=True)
  draw = ImageDraw.Draw(img)
  _draw_centered_pill(
      draw, (hl_x_d, hl_pill_y_d, hl_x_d + cw_tag, hl_pill_y_d + 56),
      cat_tag, f_cat, None, (255, 255, 255), tracking=cat_tr,
  )

  raw_hl_d = str(beat.get("locked_title") or beat.get("screen_headline") or "KEY DETAILS").strip()
  if is_pink:
    _keep_upper = {"OTT", "SPF", "DIY", "AC", "PCOS", "UV", "TV", "AI", "BMI", "EU", "US", "UK", "UPI", "G20", "IPL", "ISL", "IST"}
    def _pink_tc_tok_d(tok: str) -> str:
      return "-".join(p.upper() if p.strip(".,!?:;&").upper() in _keep_upper else p.capitalize() for p in tok.split("-"))
    hl_txt = " ".join(_pink_tc_tok_d(w) for w in raw_hl_d.split())
    hl_tr = 1.2
  else:
    hl_txt = raw_hl_d.upper()
    hl_tr = 2.0
  hl_tokens = {
      (tok.strip().upper() if tok.strip().upper() in _EMOTICON_TOKS else tok.strip(".,!?:;\"'…—–-").upper())
      for ph in (beat.get("locked_highlights") or beat.get("highlight_words") or [])
      for tok in str(ph).split()
      if (tok.strip().upper() in _EMOTICON_TOKS or len(tok.strip(".,!?:;\"'…—–-")) >= 2)
  }
  h_sz = (68 if hl_box_w_d < 640 else (74 if is_pink else (78 if is_owls else 76)))
  f_hl = load_font(h_sz, bold=True, style=disp_style)
  hl_lines = wrap_text(draw, hl_txt, f_hl, hl_box_w_d, tracking=hl_tr)
  max_hl_ln_d = 3 if hl_box_w_d < 640 else 2
  while len(hl_lines) > max_hl_ln_d and h_sz > 38:
    h_sz -= 4
    f_hl = load_font(h_sz, bold=True, style=disp_style)
    hl_lines = wrap_text(draw, hl_txt, f_hl, hl_box_w_d, tracking=hl_tr)
  if len(hl_lines) > max_hl_ln_d:
    max_hl_ln_d = len(hl_lines)
  right_safe_d = CANVAS_W - 56
  max_ln_w_d = max((_tracked_text_width(draw, ln, f_hl, tracking=hl_tr) for ln in hl_lines[:max_hl_ln_d]), default=0) + 32
  if hl_x_d + max_ln_w_d > right_safe_d:
    hl_x_d = max(margin_x, right_safe_d - max_ln_w_d)
  hl_line_step = int(h_sz * 1.22)
  y_after_hl = _draw_modern_headline_lines(
      draw, hl_lines[:max_hl_ln_d], hl_tokens, f_hl, hl_x_d, hl_pill_y_d + 70, hl_line_step,
      theme["hl_bg"], theme["hl_fg"], use_flat_block=True, tracking=hl_tr,
      slot_u=slot_u, use_dual_font_accent=False,
  )

  # Measure true rendered headline footprint before placing hero_stat strictly in upper/side face-free air (NEVER y >= 1060 slab band!)
  real_hl_w = max(
      cw_tag,
      max((_tracked_text_width(draw, ln, f_hl, tracking=hl_tr) + 28 for ln in hl_lines[:max_hl_ln_d]), default=cw_tag),
  )
  real_hl_box = (hl_x_d - 14, hl_pill_y_d - 14, min(CANVAS_W - margin_x, hl_x_d + real_hl_w + 14), y_after_hl + 14)

  hero_stat = (beat.get("hero_stat") or "").upper()
  hs_box_drawn = None
  if hero_stat and not is_outro:
    hs_txt = (hero_stat[:28].rsplit(" ", 1)[0] if len(hero_stat) > 28 and " " in hero_stat[:28] else hero_stat[:28]).strip()
    max_hs_w = 410
    hs_sz, hs_tr = 26, 1.2
    f_hs = load_font(hs_sz, bold=True, style=pill_style)
    while hs_sz > 19 and (_tracked_text_width(draw, hs_txt, f_hs, tracking=hs_tr) + 38) > max_hs_w:
      hs_sz -= 1
      hs_tr = max(0.6, hs_tr - 0.15)
      f_hs = load_font(hs_sz, bold=True, style=pill_style)
    hs_w = min(max_hs_w, _tracked_text_width(draw, hs_txt, f_hs, tracking=hs_tr) + 38)

    pad_faces_hs = [(max(0, fb[0] - 20), max(0, fb[1] - 24), min(CANVAS_W, fb[2] + 20), min(CANVAS_H, fb[3] + 24)) for fb in face_boxes]
    cand_hs_boxes = [
        (CANVAS_W - right_safe_pad - hs_w, 240, CANVAS_W - right_safe_pad, 296),
        (margin_x, 240, margin_x + hs_w, 296),
        (hl_x_d + cw_tag + 16, hl_pill_y_d, hl_x_d + cw_tag + 16 + hs_w, hl_pill_y_d + 56),
        (hl_x_d, hl_pill_y_d - 68, hl_x_d + hs_w, hl_pill_y_d - 12),
        (CANVAS_W - right_safe_pad - hs_w, hl_pill_y_d, CANVAS_W - right_safe_pad, hl_pill_y_d + 56),
    ]
    def _hs_hits(bx: tuple[int, int, int, int], targets: list[tuple[int, int, int, int]]) -> bool:
      return any(not (bx[2] <= tb[0] or bx[0] >= tb[2] or bx[3] <= tb[1] or bx[1] >= tb[3]) for tb in targets)

    safe_hs = [
        cb for cb in cand_hs_boxes
        if cb[0] >= margin_x and cb[2] <= CANVAS_W - right_safe_pad
        and 232 <= cb[1] and cb[3] <= 1040  # Keeps lower Card-Deck slab band 100% free!
        and not _hs_hits(cb, pad_faces_hs)
        and not _hs_hits(cb, [real_hl_box])
    ]
    if safe_hs:
      hs_box_drawn = safe_hs[seed_ui_d % len(safe_hs)]
      hs_bg, hs_fg = _pick_semantic_pill_colors(hs_txt, theme["surface"], theme["sub"], slot_u=slot_u, full_context=str(beat.get("screen_headline") or ""))
      _draw_frosted_glass_box(
          img, hs_box_drawn, 28,
          (*hs_bg, 205), (255, 255, 255, 175) if hs_bg != theme["surface"] else (*theme["hl_bg"], 210),
          blur_radius=12, glass_sheen=True,
      )
      draw = ImageDraw.Draw(img)
      _draw_centered_pill(draw, hs_box_drawn, hs_txt, f_hs, None, hs_fg if hs_bg != theme["surface"] else theme["sub"], tracking=hs_tr)

  swatch_rgb = {
      "BURGUNDY": (128, 0, 32), "MAROON": (128, 0, 24), "BLACK": (24, 24, 28), "CHARCOAL": (48, 52, 62),
      "IVORY": (248, 244, 232), "OFF-WHITE": (245, 240, 228), "WHITE": (252, 252, 252), "SAND": (218, 198, 168),
      "EMERALD": (16, 138, 86), "GREEN": (24, 132, 68), "FOREST GREEN": (22, 86, 52), "SAGE": (136, 168, 138),
      "GOLD": (235, 188, 52), "MUSTARD": (222, 168, 28), "OCHRE": (204, 146, 36), "YELLOW": (245, 206, 38),
      "INDIGO": (48, 46, 148), "NAVY": (24, 44, 108), "ROYAL BLUE": (32, 88, 204), "SKY BLUE": (110, 198, 248),
      "TERRACOTTA": (196, 86, 56), "RUST": (182, 68, 34), "BRONZE": (168, 112, 54), "ROSE": (232, 110, 148),
      "PINK": (244, 136, 178), "BLUSH": (246, 188, 204), "MAGENTA": (192, 28, 108), "TEAL": (22, 138, 142),
      "TURQUOISE": (42, 196, 196), "MINT": (146, 222, 196), "PEACH": (248, 178, 146), "BEIGE": (224, 202, 172),
      "CREAM": (246, 236, 210), "OLIVE": (108, 126, 52), "PURPLE": (124, 52, 168), "PLUM": (108, 28, 84),
      "WINE": (114, 22, 52), "RED": (205, 28, 42), "CRIMSON": (196, 24, 48), "CORAL": (244, 108, 92),
      "LAVENDER": (196, 168, 240), "SILVER": (202, 208, 218),
  }
  if region_key == "FASHION":
    chips = [str(c).strip().upper() for c in (beat.get("screen_bullets") or []) if str(c).strip()][:2]
    cx, cy = margin_x, y_after_hl + 8
    f_sw = load_font(21, bold=True, style=body_style)
    for ch_t in chips:
      sws = [swatch_rgb[k] for k in swatch_rgb if re.search(rf"\b{re.escape(k)}\b", ch_t)][:2]
      if not sws:
        continue
      pw = int(draw.textlength(ch_t, font=f_sw)) + 34 + len(sws) * 26
      if cx + pw > CANVAS_W - right_safe_pad:
        break
      draw.rounded_rectangle([cx, cy, cx + pw, cy + 38], radius=19, fill=(78, 28, 58), outline=(255, 224, 236), width=1)
      tx = cx + 12
      for sc in sws:
        draw.ellipse([tx, cy + 8, tx + 22, cy + 30], fill=sc, outline=(255, 255, 255), width=2)
        tx += 26
      draw.text((tx + 4, cy + 6), ch_t, font=f_sw, fill=(255, 246, 248))
      cx += pw + 12

  vw = (safe_w // 2) * 2
  probe_strip = out_png + "_probe.png"
  _, _, raw_content_h = render_scroll_text_strip(beat, vw, 180, probe_strip, edition_slot=slot_u, measure_only=True)

  # Hard air wall above 2-3 line ASS subtitles (y_max = 1260 -> ZERO Bullion/Weather card collision!)
  zone_b_bottom = 1260
  has_big_widget = bool(
      beat.get("beat_id") != "beat_99_outro"
      and "ASTROLOGY" not in region_key
      and (beat.get("weather_grid") or beat.get("visual_stats"))
  )
  if is_outro:
    deck_h = min(500, max(240, raw_content_h + 18))
    vy1 = max(y_after_hl + 28, zone_b_bottom - deck_h)
    if vy1 + 200 > 1345:
      vy1 = max(760, 1345 - deck_h)
    vh = max(180, ((max(zone_b_bottom, vy1 + 200) - vy1) // 2) * 2)
  else:
    deck_h = 396 if has_big_widget else min(340, max(200, raw_content_h + 12))
    vy1 = max(910, zone_b_bottom - deck_h)
    vh = max(180, ((zone_b_bottom - vy1) // 2) * 2)

  if bg_image_path and os.path.isfile(bg_image_path) and not is_outro:
    ov_art = Image.new("RGBA", img.size, (0, 0, 0, 0))
    oa_d = ImageDraw.Draw(ov_art)
    f_art = load_font(15, bold=False, style="script")
    lbl = "Imaginary artwork"
    tw = int(oa_d.textlength(lbl, font=f_art))
    tx, ty = CANVAS_W - margin_x - tw, 1344
    oa_d.text((tx + 1, ty + 1), lbl, font=f_art, fill=(4, 6, 12, 110))
    oa_d.text((tx, ty), lbl, font=f_art, fill=(235, 240, 248, 130))
    img = Image.alpha_composite(img.convert("RGBA"), ov_art).convert("RGB")

  img.save(out_png)
  ui_fg_png = out_png.replace(".png", "_fg.png")
  dt_solid_boxes = [(hl_x_d, hl_pill_y_d, hl_x_d + cw_tag, hl_pill_y_d + 56)]
  hl_bot_pad = 54 if region_key == "FASHION" else 18
  headline_block = (hl_x_d - 16, hl_pill_y_d - 16, min(CANVAS_W - margin_x, hl_x_d + real_hl_w + 18), y_after_hl + hl_bot_pad)
  forb_dt = [headline_block]
  if hs_box_drawn is not None:
    dt_solid_boxes.append(hs_box_drawn)
    forb_dt.append((hs_box_drawn[0] - 16, hs_box_drawn[1] - 16, hs_box_drawn[2] + 16, hs_box_drawn[3] + 16))
  _extract_ui_fg_rgba(img, Image.open(bg_clean_png).convert("RGB"), dt_solid_boxes, ui_fg_png)
  bg_inp_dt, subj_cut_dt = "", ""
  if face_boxes:
    ok_pd, p_bgd, p_fgd = extract_subject_parallax_layers(
        Image.open(bg_clean_png).convert("RGB"),
        face_boxes,
        out_png.replace(".png", "_bginp.png"),
        out_png.replace(".png", "_subj.png"),
        cache_key=f"{bg_image_path}:{v_bias_use:.2f}:{h_bias_use:.2f}",
    )
    if ok_pd:
      bg_inp_dt, subj_cut_dt = p_bgd, p_fgd
  _FRAME_META_BY_PNG[out_png] = {
      "bg_clean_png": bg_clean_png,
      "bg_inpaint_png": bg_inp_dt,
      "subj_cutout_png": subj_cut_dt,
      "ui_fg_png": ui_fg_png,
      "is_opener": False,
      "face_boxes": face_boxes,
      "focal_object_boxes": focal_objs,
      "vision_layout": v_layout,
      "screen_design": design,
      "top_text_box": (hl_x_d, hl_pill_y_d, hl_x_d + hl_box_w_d, y_after_hl + 12),
      "bottom_text_box": (margin_x, vy1, margin_x + vw, vy1 + vh) if raw_content_h > 40 else None,
      "forbidden_boxes": forb_dt,
  }
  return margin_x, vy1, vw, vh


def enrich_timeline_with_briefings(timeline: dict):
  slot_up = str(timeline.get("edition_slot", "")).upper()
  is_dialogue_show = slot_up in ("PINK_BULLETIN", "OWLS_BOX")

  pkg_narration, pkg_takeaways, pkg_visual_stats, pkg_weather_grid, pkg_tips = {}, {}, {}, {}, {}
  if os.path.isfile(PACKAGE_JSON):
    try:
      with open(PACKAGE_JSON, "r", encoding="utf-8") as pf:
        pkg = json.load(pf)
      if pkg.get("intro_beat"):
        pkg_narration["beat_00_intro"] = pkg["intro_beat"].get("narration", "")
        if pkg["intro_beat"].get("card_takeaways"):
          pkg_takeaways["beat_00_intro"] = list(pkg["intro_beat"]["card_takeaways"])
      if pkg.get("outro_beat"):
        pkg_narration["beat_99_outro"] = pkg["outro_beat"].get("narration", "")
      for st in pkg.get("top_stories", []):
        rk = int(st.get("story_rank", 0))
        pkg_tips[rk] = (st.get("fact_safety_caveat", ""), st.get("civic_utility_tip", ""))
        for b_idx, b in enumerate(st.get("beats", [])):
          bid_k = f"beat_{rk:02d}_{b_idx + 1}"
          pkg_narration[bid_k] = b.get("narration", "")
          if b.get("card_takeaways"):
            pkg_takeaways[bid_k] = list(b["card_takeaways"])
          if b.get("visual_stats"):
            pkg_visual_stats[bid_k] = list(b["visual_stats"])
          if b.get("weather_grid"):
            pkg_weather_grid[bid_k] = list(b["weather_grid"])
    except Exception:
      pass

  micro_toc_map = {
      "BEAUTY_WEATHER": "BEAUTY", "FASHION": "FASHION", "BEAUTY_GLOBAL": "GLOBAL",
      "LADIES_GYM": "GYM", "EATING_HABITS": "EATING", "SELFIE": "SELFIE",
      "OTT": "OTT & ANIME", "ANIME": "OTT & ANIME", "WOMEN_WINS": "BONUS WIN",
      "SPORTS_OTT": "SPORTS ADDA", "TRAVEL": "TRAVEL", "WEATHER": "WEATHER",
      "COMEBACK": "COMEBACK", "REMEDY": "BONUS NIGHT",
  }
  max_show_rk = 8 if slot_up == "PINK_BULLETIN" else 6
  story_locked_title: dict[int, tuple[str, list[str]]] = {}
  micro_toc_pills: list[str] = []
  for b in timeline["beats"]:
    rk = int(b.get("story_rank", 0))
    reg = str(b.get("region", "")).upper()
    if is_dialogue_show:
      if 1 <= rk <= max_show_rk and rk not in story_locked_title:
        story_locked_title[rk] = (b.get("screen_headline", ""), b.get("highlight_words") or [])
        micro_toc_pills.append(f"{rk}. {micro_toc_map.get(reg, str(b.get('category', reg)).upper())}")
    elif 1 <= rk <= 8 and reg not in SPECIAL_REGIONS_CARD and rk not in story_locked_title:
      story_locked_title[rk] = (b.get("screen_headline", ""), b.get("highlight_words") or [])

  if slot_up == "EVENING":
    micro_toc_pills = ["BENGAL", "INDIA", "WORLD", "STOCKS & GOLD", "CHILL & DINNER", "WATCHLIST"]

  last_beat_by_rank: dict[int, str] = {}
  for _b_last in timeline["beats"]:
    _rk_last = int(_b_last.get("story_rank", 0))
    if _rk_last > 0:
      last_beat_by_rank[_rk_last] = _b_last["beat_id"]

  for b in timeline["beats"]:
    bid = b["beat_id"]
    rk = int(b.get("story_rank", 0))
    reg = str(b.get("region", "")).upper()
    if not b.get("narration"):
      b["narration"] = pkg_narration.get(bid, "")
    if not b.get("visual_stats") and pkg_visual_stats.get(bid):
      b["visual_stats"] = pkg_visual_stats[bid]
    if not b.get("weather_grid") and pkg_weather_grid.get(bid):
      b["weather_grid"] = pkg_weather_grid[bid]

    if rk in story_locked_title and reg not in SPECIAL_REGIONS_CARD:
      b["locked_title"], b["locked_highlights"] = story_locked_title[rk]
    else:
      b["locked_title"] = b.get("screen_headline", "")
      b["locked_highlights"] = b.get("highlight_words") or []

    _, tip = pkg_tips.get(rk, ("", ""))
    b["briefing_kicker"] = ""
    items: list[tuple[str, str]] = []

    if bid == "beat_00_intro":
      intro_tks = [str(x).strip() for x in (b.get("card_takeaways") or pkg_takeaways.get("beat_00_intro") or []) if str(x).strip()]
      b["intro_subline"] = intro_tks[0] if intro_tks else "Top stories, insights & local adda"
      b["intro_strip_text"] = (
          "  •  ".join(re.sub(r"^\d+\.\s*", "", p) for p in micro_toc_pills[:8])
          if micro_toc_pills
          else "BENGAL  •  INDIA  •  WORLD  •  RASHIFAL  •  WEATHER  •  GOLD & STOCKS"
      )
    elif bid == "beat_99_outro":
      b["briefing_kicker"] = "GOOD NIGHT & SPREAD LOVE" if slot_up == "OWLS_BOX" else "YOUR VOICE MATTERS"
      outro_tks = [str(x).strip() for x in (b.get("card_takeaways") or []) if str(x).strip()][:2]
      if outro_tks:
        for tk in outro_tks:
          items.append(("item", tk))
      elif b.get("dialogue_turns"):
        turns_out = [t for t in b["dialogue_turns"] if str(t.get("line", "")).strip()]
        q_turns = [t for t in turns_out if "?" in str(t.get("line", ""))]
        picked = q_turns[:1] + [t for t in turns_out if t not in q_turns[:1]][-1:]
        for t in (picked if len(turns_out) > 2 else turns_out):
          spk, ln = str(t.get("speaker", "")).upper(), str(t.get("line", "")).strip()
          items.append((f"spk:{spk}", f"{spk.title()}: {ln}"))
      else:
        items.append(("item", b.get("narration", "").strip()))
    elif ("ASTROLOGY" not in reg) and (b.get("card_takeaways") or pkg_takeaways.get(bid)):
      beat_hl = str(b.get("screen_headline", "")).strip()
      if beat_hl and beat_hl.upper() != str(b.get("locked_title", "")).strip().upper():
        b["briefing_kicker"] = beat_hl.upper()
      tk_list = [str(x).strip() for x in (b.get("card_takeaways") or pkg_takeaways.get(bid) or []) if str(x).strip()][:3]
      for tk in tk_list:
        items.append(("item", tk))
      vs_blob = " ".join(str(x) for x in (b.get("visual_stats") or pkg_visual_stats.get(bid) or []))
      if (
          1 <= rk <= 8 and reg not in SPECIAL_REGIONS_CARD and bid == last_beat_by_rank.get(rk) and tip
          and re.search(r"\b(1800[\s-]?\d+|1930|1933|1915|1070|112|100|108|\.gov\.in|\.nic\.in)\b", tip, re.I)
          and not re.search(r"\b(1800[\s-]?\d+|1930|1933|1915|1070|112|100|108|helpline|\.gov\.in|\.nic\.in)\b", " ".join(tk_list) + " " + vs_blob, re.I)
      ):
        items.append(("tip", tip.strip()))
    elif "ASTROLOGY" in reg:
      b["visual_stats"] = []
      narr_full = str(b.get("narration", "")).strip()
      # Strip spoken filler transitions so 12-Rashi cards show ONLY crisp zodiac lines (no giant 6-line speech dumps!)
      narr_clean = re.sub(
          r"(?:^|(?<=[.!?])\s+)(?:Now\s+check\s+[^.!?]+|Moving\s+(?:right\s+)?(?:along|forward)\s+to\s+[^.!?]+|"
          r"And\s+finally,?\s+rounding\s+(?:up|off)\s+with\s+[^.!?]+|Which\s+Rashi[^.!?]+)[.!?]?",
          " ",
          narr_full,
          flags=re.I,
      ).strip()
      rashi_split = (
          r"(?<=[.!?])\s+(?=(?:Hold\s+big|For\s+)?(?:Rahu\s+Kaal|Mesh|Brisha|Vrishabha|Mithun|Karkat|Singha|"
          r"Kanya|Tula|Vrishchik|Vrishchika|Dhanu|Makar|Makara|Kumbha|Meen|Meena)\b)"
      )
      for p in re.split(rashi_split, narr_clean):
        ps = re.sub(r"\s+", " ", p).strip()
        if ps and len(ps) >= 10:
          items.append(("item", ps))
    elif b.get("dialogue_turns"):
      fb_chips = [str(c).strip() for c in (b.get("screen_bullets") or []) if str(c).strip()][:2]
      for fc in fb_chips:
        items.append(("item", fc))
      if not items:
        for t in b["dialogue_turns"][:2]:
          ln = re.sub(r"^(?:ANANYA|MEERA|NANDINI|SOHINI|SHREYA|KOEL|MOHUA|RIYA|PUJA|DIDI)\s*:\s*", "", str(t.get("line", "")).strip(), flags=re.I)
          if ln and not re.search(r"\b(?:follow\s+the\s+ai\s+newsroom|save\s+this\s+reel)\b", ln, re.I):
            short_ln = " ".join(ln.split()[:8]).rstrip(",;:-—")
            if len(short_ln.split()) >= 3:
              items.append(("item", short_ln))
    else:
      for p in re.split(r"(?<=[.!?])\s+", str(b.get("narration", "")).strip()):
        if p.strip() and not re.search(r"\b(?:follow\s+the\s+ai\s+newsroom|save\s+this\s+reel)\b", p, re.I):
          items.append(("item", p.strip()))

    # Sanitize spaced acronyms ('B S F' -> 'BSF'), strip speaker prefixes & drop dead filler tiles
    clean_items: list[tuple[str, str]] = []
    for k_it, v_it in items:
      v_c = re.sub(r"^(?:ANANYA|MEERA|NANDINI|SOHINI|SHREYA|KOEL|MOHUA|RIYA|PUJA|DIDI)\s*:\s*", "", str(v_it).strip(), flags=re.I)
      v_c = re.sub(r"\bB\s+S\s+F\b", "BSF", v_c)
      v_c = re.sub(r"\bN\s+D\s+R\s+F\b", "NDRF", v_c)
      v_c = re.sub(r"(₹\s*\d[\d,]*)\.0\b", r"\1", v_c)
      if v_c and not re.search(r"\b(?:follow\s+the\s+ai\s+newsroom|save\s+this\s+reel)\b", v_c, re.I):
        # Auto-split long (>15w) transcript chunks into 2 compact 2-line Card-Deck screens (zero 5-line walls!)
        ws_v = v_c.split()
        if len(ws_v) > 15 and "ASTROLOGY" not in reg:
          parts_v = re.split(r"(?:\.\.\.|—|;\s+|,\s+(?=(?:while|but|and|yet|with|ensuring|causing|leaving)\b))", v_c, maxsplit=1)
          if len(parts_v) == 2 and len(parts_v[0].split()) >= 5 and len(parts_v[1].split()) >= 5:
            clean_items.append((k_it, parts_v[0].strip(" ,;—-")))
            clean_items.append((k_it, parts_v[1].strip(" ,;—-").capitalize()))
          else:
            mid_w = len(ws_v) // 2
            clean_items.append((k_it, " ".join(ws_v[:mid_w]).rstrip(",;—-")))
            clean_items.append((k_it, " ".join(ws_v[mid_w:]).strip()))
        else:
          clean_items.append((k_it, v_c))
    b["briefing_items"] = clean_items
    if b.get("visual_stats"):
      b["visual_stats"] = [
          re.sub(r"\bB\s+S\s+F\b", "BSF", str(x))
          for x in b["visual_stats"]
          if str(x).strip() and not re.search(r"^\s*STATUS\s*:\s*(?:ONGOING|PENDING|ACTIVE|SITUATION\s+FLUID|FLUID)\b", str(x), re.I)
      ]


def generate_all_frames(timeline: dict) -> tuple[dict[str, str], dict[str, tuple[int, int, int, int]], list[str], list[str]]:
  _STORY_HL_ZONE_LOCK.clear()
  _safe_rmtree(CARDS_DIR)
  os.makedirs(CARDS_DIR, exist_ok=True)
  os.makedirs(BG_ART_DIR, exist_ok=True)
  enrich_timeline_with_briefings(timeline)
  cf_accounts = load_cloudflare_accounts()
  cf_state = {"accounts": list(cf_accounts), "cursor": 0}
  print(f"[Step 4A] Loaded {len(cf_accounts)} Cloudflare account(s) for full-bleed 2026 artwork.", flush=True)

  slot_raw = (timeline.get("edition_slot") or "MORNING").upper()
  beat_to_art_id: dict[str, int] = {}
  grouped_stories: dict[int, dict] = {}
  rep_beat_by_art: dict[int, dict] = {}
  news_rank_to_id: dict[int, int] = {}
  extra_key_to_id: dict[tuple, int] = {}
  next_news_id = 1

  # Split 3+ slide news stories into 2 visual scenes (Slides 1-2 = Scene A, Slide 3+ = Scene B) to end 75-100s static holds
  news_slide_seen: dict[int, int] = {}
  news_scene_to_id: dict[tuple[int, int], int] = {}
  for beat in timeline["beats"]:
    rank, reg_key = int(beat.get("story_rank", 0)), str(beat.get("region", "INDIA")).upper()
    if rank <= 0 or rank == 99 or reg_key in SPECIAL_REGIONS_CARD:
      continue
    s_ord = news_slide_seen.get(rank, 0)
    news_slide_seen[rank] = s_ord + 1
    scene_part = 0 if s_ord < 2 else 1
    sc_key = (rank, scene_part)
    if sc_key not in news_scene_to_id:
      news_scene_to_id[sc_key] = next_news_id
      if rank not in news_rank_to_id:
        news_rank_to_id[rank] = next_news_id
      next_news_id += 1
    beat_to_art_id[beat["beat_id"]] = news_scene_to_id[sc_key]

  next_extra_id = next_news_id
  first_hl_by_rk_reg: dict[tuple[int, str], set[str]] = {}
  astro_slide_seen: dict[int, int] = {}
  for beat in timeline["beats"]:
    rank, reg_key = int(beat.get("story_rank", 0)), str(beat.get("region", "INDIA")).upper()
    if rank in (0, 99) or reg_key not in SPECIAL_REGIONS_CARD:
      continue
    # Cinema/Anime/OTT, Fashion, distinct SPORTS_OTT/WELLNESS subtopics, AND 12-Rashi halves (Beats 1-2 vs 3-4) get fresh artwork
    cur_hl_toks = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", str(beat.get("screen_headline") or ""))}
    pair_k = (rank, reg_key)
    split_subtopic = False
    if reg_key in ("SPORTS_OTT", "WELLNESS"):
      if pair_k not in first_hl_by_rk_reg:
        first_hl_by_rk_reg[pair_k] = cur_hl_toks
      elif cur_hl_toks and not (cur_hl_toks & first_hl_by_rk_reg[pair_k]):
        split_subtopic = True
    if reg_key in ("OTT", "ANIME", "FASHION") or split_subtopic:
      ekey = (rank, reg_key, beat["beat_id"])
    else:
      a_ord = astro_slide_seen.get(pair_k, 0)
      astro_slide_seen[pair_k] = a_ord + 1
      ekey = (rank, reg_key, 0 if a_ord < 2 else 1)
    if ekey not in extra_key_to_id:
      extra_key_to_id[ekey] = next_extra_id
      next_extra_id += 1
    beat_to_art_id[beat["beat_id"]] = extra_key_to_id[ekey]

  first_news_id = news_rank_to_id.get(1) or (min(beat_to_art_id.values()) if beat_to_art_id else 1)
  for beat in timeline["beats"]:
    rank = int(beat.get("story_rank", 0))
    if rank <= 0:
      beat_to_art_id[beat["beat_id"]] = first_news_id
    elif rank == 99:
      beat_to_art_id[beat["beat_id"]] = 99

  pkg_story_by_rank: dict[int, dict] = {}
  if os.path.isfile(PACKAGE_JSON):
    try:
      with open(PACKAGE_JSON, "r", encoding="utf-8") as pf_art:
        for st_p in ((json.load(pf_art) or {}).get("top_stories") or []):
          if isinstance(st_p, dict) and st_p.get("story_rank"):
            pkg_story_by_rank[int(st_p["story_rank"])] = st_p
    except Exception:
      pkg_story_by_rank = {}

  dossier_by_rank: dict[str, dict] = {}
  if os.path.isfile(DOSSIER_JSON):
    try:
      with open(DOSSIER_JSON, "r", encoding="utf-8") as df:
        dossier_by_rank = (json.load(df) or {}).get("stories") or {}
    except Exception:
      dossier_by_rank = {}

  chief_visual_specs: dict[int, dict] = {}
  handoff_path = os.path.join("build", "production_handoff_plan.json")
  if os.path.isfile(handoff_path):
    try:
      with open(handoff_path, "r", encoding="utf-8") as hf:
        for spec in (((json.load(hf) or {}).get("step4_visual_directives") or {}).get("story_visual_specs") or []):
          if isinstance(spec, dict) and spec.get("story_rank"):
            chief_visual_specs[int(spec["story_rank"])] = spec
    except Exception:
      chief_visual_specs = {}

  female_detect_re = re.compile(r"\b(women|woman|female|girl|girls|ind-w|sa-w|sune\s+luus|wolvaardt|mandhana|harmanpreet|actress|sister|brides?|saree|kurti)\b", re.I)
  male_detect_re = re.compile(r"\b(rohit|kohli|virat|bumrah|dhoni|shubman|messi|ronaldo|gukesh|men'?s\s+(?:cricket|hockey|football)|modi|nadda|j\.?\s*p\.?\s*nadda|amit\s+shah|trump|putin|adhikari|suvendu|abhishek\s+banerjee|zelensky|netanyahu|coal\s+miners?|workers?\s+trapped)\b", re.I)

  for beat in timeline["beats"]:
    rank = int(beat.get("story_rank", 0))
    if rank <= 0:
      continue
    aid = beat_to_art_id[beat["beat_id"]]
    reg_key = str(beat.get("region", "INDIA")).upper()
    if aid not in grouped_stories:
      rep_beat_by_art[aid] = beat
      # On multi-topic special segments (e.g. Cinema/LitRPG/OTT or Weather/Tech), only Beat 1 shares rank's primary dossier
      use_rank_dossier = (reg_key not in SPECIAL_REGIONS_CARD) or str(beat.get("beat_id", "")).endswith("_1")
      d_brief = ((dossier_by_rank.get(str(rank)) or {}).get("studied_research_brief") or {}) if use_rank_dossier else {}
      extra_scene_bits = " | ".join(
          p for p in (
              str(d_brief.get("exact_place_time_scale") or "").strip(),
              str(d_brief.get("micro_timeline_and_trigger") or "").strip(),
              str(d_brief.get("ground_human_impact") or "").strip(),
          )
          if p
      )
      grouped_stories[aid] = {
          "story_rank": aid, "region": reg_key, "category": beat.get("category", "NEWS"),
          "emotion": beat.get("emotion", "COZY_INTIMATE"), "headlines": [], "details": [],
          "visual_facts": str(d_brief.get("visual_facts_for_artwork") or d_brief.get("exact_place_time_scale") or ""),
          "scene_details": extra_scene_bits,
      }
    # Dynamically ignore ONLY the final bridge slide on multi-slide (2..5) news stories so next-story teasers never hijack artwork
    rank_beats_cnt = sum(1 for _tb in timeline["beats"] if int(_tb.get("story_rank", 0)) == rank)
    rank_last_bid = next((_tb["beat_id"] for _tb in reversed(timeline["beats"]) if int(_tb.get("story_rank", 0)) == rank), "")
    is_news_bridge_beat = (rank_beats_cnt >= 2 and beat["beat_id"] == rank_last_bid and reg_key not in SPECIAL_REGIONS_CARD)
    if (not is_news_bridge_beat) or (not grouped_stories[aid]["headlines"]):
      if beat.get("screen_headline"):
        grouped_stories[aid]["headlines"].append(beat["screen_headline"])
      grouped_stories[aid]["details"].extend(beat.get("locked_highlights") or beat.get("highlight_words") or [])
      grouped_stories[aid]["details"].extend(beat.get("screen_bullets") or [])
      grouped_stories[aid]["details"].extend((beat.get("card_takeaways") or [])[:3])
      grouped_stories[aid]["details"].extend((beat.get("visual_stats") or [])[:4])
    if beat.get("narration") and "story_context" not in grouped_stories[aid]:
      narr_ctx = str(beat["narration"]).strip()
      if is_news_bridge_beat:
        sents_ctx = re.split(r"(?<=[.!?])\s+", narr_ctx)
        if len(sents_ctx) >= 2:
          narr_ctx = " ".join(sents_ctx[:-1])  # Strip next-story bridge sentence so Scene B stays 100% on-story
      grouped_stories[aid]["story_context"] = narr_ctx[:520]

  for aid, g_info in grouped_stories.items():
    reg_g = g_info["region"]
    g_info["edition_slot"] = slot_raw
    rep_b_cur = rep_beat_by_art.get(aid) or {}
    orig_rk_cur = int(rep_b_cur.get("story_rank", 0))
    use_rk_meta = (reg_g not in SPECIAL_REGIONS_CARD) or str(rep_b_cur.get("beat_id", "")).endswith("_1")

    clean_title, visual_kws = _collect_pre_step4_title_and_keywords(
        g_info,
        pkg_story=(pkg_story_by_rank.get(orig_rk_cur) if use_rk_meta else None),
        d_story=(dossier_by_rank.get(str(orig_rk_cur)) if use_rk_meta else None),
        c_spec=(chief_visual_specs.get(orig_rk_cur) if use_rk_meta else None),
        rep_beat=rep_b_cur,
    )
    if clean_title and clean_title not in g_info["headlines"]:
      g_info["headlines"].insert(0, clean_title)
    for vk in reversed(visual_kws):
      if vk not in g_info["details"]:
        g_info["details"].insert(0, vk)

    blob_l = " ".join(
        g_info.get("headlines", [])
        + g_info.get("details", [])
        + [str(g_info.get("story_context", "")), str(g_info.get("visual_facts", ""))]
    ).lower()

    if slot_raw in ("PINK_BULLETIN", "OWLS_BOX"):
      g_info["gender_lock"] = "FEMALE_ONLY"

    c_spec = chief_visual_specs.get(orig_rk_cur) if aid in rep_beat_by_art else None
    if c_spec and reg_g not in ("WEATHER", "ASTROLOGY", "MARKETS", "BULLION"):
      if c_spec.get("mandatory_visual_details"):
        g_info["chief_visual_details"] = str(c_spec["mandatory_visual_details"]).strip()[:280]
      if c_spec.get("hard_negative_bans"):
        g_info["chief_hard_bans"] = [str(x).strip() for x in (c_spec.get("hard_negative_bans") or []) if str(x).strip()]

    img_lvl_key, img_lvl_spec = _pick_image_quality_level(
        slot_raw, reg_g, blob_l, aid, has_named_subject=bool(_HAS_NAMED_SUBJECT_RE.search(blob_l))
    )
    g_info["image_quality_level"] = img_lvl_key
    g_info["image_quality_spec"] = img_lvl_spec["style_directive"]

  manifest_path = os.path.join(BG_ART_DIR, "cf_manifest.json")
  fp_hash = hashlib.md5(
      json.dumps(
          {
              "edition_id": timeline.get("edition_id", ""),
              "stories": {
                  str(a): [i.get("headlines", [])[:2], str(i.get("story_context", ""))[:120]]
                  for a, i in sorted(grouped_stories.items())
              },
          },
          sort_keys=True,
      ).encode("utf-8")
  ).hexdigest()
  prev_hash = ""
  if os.path.isfile(manifest_path):
    try:
      with open(manifest_path, "r", encoding="utf-8") as mf:
        prev_hash = str(json.load(mf).get("fingerprint", ""))
    except Exception:
      prev_hash = ""

  prev_ed_id = ""
  if os.path.isfile(manifest_path):
    try:
      with open(manifest_path, "r", encoding="utf-8") as mf:
        prev_ed_id = str(json.load(mf).get("edition_id", ""))
    except Exception:
      prev_ed_id = ""
  force_regen_cf = os.environ.get("FORCE_REGEN_CF", "").strip().lower() in ("1", "true", "yes")
  keep_existing_cf = (
      os.environ.get("KEEP_CF_IMAGES", "").strip().lower() in ("1", "true", "yes")
      and not force_regen_cf
  )
  if (prev_hash != fp_hash or force_regen_cf) and not keep_existing_cf:
    for fname in os.listdir(BG_ART_DIR):
      if fname.endswith(".jpg") or fname == "scene_designs.json":
        try:
          os.remove(os.path.join(BG_ART_DIR, fname))
        except OSError:
          pass
    with open(manifest_path, "w", encoding="utf-8") as mf:
      json.dump({"fingerprint": fp_hash, "edition_id": timeline.get("edition_id", "")}, mf, indent=2)
  elif keep_existing_cf:
    print(f"[Step 4A] Keeping existing Cloudflare images in {BG_ART_DIR} for {prev_ed_id or 'current run'}.", flush=True)

  saved_designs: dict[int, dict] = {}
  if os.path.isfile(SCENE_DESIGNS_JSON):
    try:
      with open(SCENE_DESIGNS_JSON, "r", encoding="utf-8") as sdf:
        raw_sd = json.load(sdf) or {}
      if str(raw_sd.get("edition_id", "")) == str(timeline.get("edition_id", "")) or keep_existing_cf:
        for k_sd, v_sd in (raw_sd.get("designs") or {}).items():
          if isinstance(v_sd, dict):
            saved_designs[int(k_sd)] = v_sd
    except Exception:
      saved_designs = {}

  missing_stories = [
      info for aid, info in sorted(grouped_stories.items())
      if not (os.path.isfile(os.path.join(BG_ART_DIR, f"story_bg_{aid:02d}.jpg")) and os.path.getsize(os.path.join(BG_ART_DIR, f"story_bg_{aid:02d}.jpg")) > 8000)
  ]
  cartoon_prompts: dict[int, list[str]] = {}
  if missing_stories and cf_state["accounts"]:
    cartoon_prompts, _, new_designs = generate_cartoon_prompts_with_gemini(missing_stories, edition_id=timeline.get("edition_id", ""))
    saved_designs.update(new_designs)
    with open(SCENE_DESIGNS_JSON, "w", encoding="utf-8") as sdf:
      json.dump({"edition_id": timeline.get("edition_id", ""), "designs": {str(k): v for k, v in saved_designs.items()}}, sdf, indent=2, ensure_ascii=False)

  if missing_stories and cf_state["accounts"]:
    _reset_step4_json_log(STEP4_CF_LOG_JSON)
  story_bg_map: dict[int, str] = {}
  n_cf_workers = max(1, min(3, len(cf_state.get("accounts") or [1])))
  if n_cf_workers > 1 and missing_stories:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _fetch_cf_worker(slot_i: int, aid_i: int, r_beat: dict) -> tuple[int, str]:
      bg_jpg_i = os.path.abspath(os.path.join(BG_ART_DIR, f"story_bg_{aid_i:02d}.jpg"))
      local_state = {"accounts": list(cf_state["accounts"]), "cursor": slot_i % len(cf_state["accounts"])}
      return aid_i, fetch_cloudflare_bg(r_beat, cartoon_prompts.get(aid_i) or [], bg_jpg_i, local_state, art_id=aid_i, flux_steps=8)

    with ThreadPoolExecutor(max_workers=n_cf_workers) as cf_pool:
      cf_futs = [
          cf_pool.submit(_fetch_cf_worker, idx_c, aid_c, rep_c)
          for idx_c, (aid_c, rep_c) in enumerate(sorted(rep_beat_by_art.items()))
      ]
      for fut_c in as_completed(cf_futs):
        aid_done, path_done = fut_c.result()
        story_bg_map[aid_done] = path_done
  else:
    for aid, rep_beat in sorted(rep_beat_by_art.items()):
      bg_jpg = os.path.abspath(os.path.join(BG_ART_DIR, f"story_bg_{aid:02d}.jpg"))
      story_bg_map[aid] = fetch_cloudflare_bg(rep_beat, cartoon_prompts.get(aid) or [], bg_jpg, cf_state, art_id=aid, flux_steps=8)

  saved_designs = inspect_image_layouts_with_gemini_vision(
      story_bg_map,
      saved_designs,
      edition_id=timeline.get("edition_id", ""),
  )

  slot_raw = (timeline.get("edition_slot") or "MORNING").upper()
  ordered_intro_bgs: list[str] = []
  ordered_intro_labels: list[str] = []
  ordered_intro_headlines: list[str] = []
  ordered_intro_highlights: list[list[str]] = []
  ordered_intro_regions: list[str] = []
  ordered_intro_designs: list[dict] = []
  seen_intro_ranks: set[int] = set()
  for beat in timeline["beats"]:
    rk_b = int(beat.get("story_rank", 0))
    if rk_b <= 0 or rk_b == 99:
      continue
    aid_b = beat_to_art_id.get(beat["beat_id"])
    bg_p = story_bg_map.get(aid_b, "") if aid_b is not None else ""
    if rk_b not in seen_intro_ranks and bg_p and os.path.isfile(bg_p):
      seen_intro_ranks.add(rk_b)
      ordered_intro_bgs.append(bg_p)
      _stamp_labels = {
          "BEAUTY_WEATHER": "Glow & Self-Care",
          "FASHION": "Style & Drape",
          "BEAUTY_GLOBAL": "Global Secret",
          "LADIES_GYM": "Gym & Fitness",
          "EATING_HABITS": "Smart Eating",
          "SELFIE": "Filming & Portraits",
          "OTT": "Cinema & OTT",
          "ANIME": "Anime Pick",
          "WOMEN_WINS": "Inspiring Story",
          "SPORTS_OTT": "Sports Adda",
          "TRAVEL": "Weekend Escape",
          "COMEBACK": "Comeback Hero",
          "REMEDY": "Didi's Remedy",
          "BULLION": "Gold & Silver",
          "CULINARY": "20-Min Dinner",
          "ASTROLOGY": "12-Rashi Check",
      }
      reg_k = str(beat.get("region") or "").upper()
      raw_reg_lbl = _stamp_labels.get(reg_k) or str(beat.get("region") or beat.get("category") or "TOP STORY").replace("_", " ").upper()
      ordered_intro_labels.append(raw_reg_lbl)
      ordered_intro_headlines.append(str(beat.get("locked_title") or beat.get("screen_headline") or raw_reg_lbl).strip())
      ordered_intro_highlights.append(list(beat.get("locked_highlights") or beat.get("highlight_words") or []))
      ordered_intro_regions.append(reg_k)
      ordered_intro_designs.append(saved_designs.get(aid_b, {}) if aid_b is not None else {})

  total_4a = len(timeline["beats"])
  print(f"[Step 4A] Rendering {total_4a} modern full-bleed 1080x1920 frames...", flush=True)
  frame_map: dict[str, str] = {}
  viewport_map: dict[str, tuple[int, int, int, int]] = {}
  for b_i, beat in enumerate(timeline["beats"], start=1):
    aid = beat_to_art_id[beat["beat_id"]]
    print(f"     [Step 4A | Frame {b_i}/{total_4a}] {beat['beat_id']} (art_id={aid})...", flush=True)
    bg_use = "__STACK_STAGE__" if (beat["beat_id"] == "beat_00_intro" and ordered_intro_bgs) else story_bg_map.get(aid, "")
    png_path = os.path.abspath(os.path.join(CARDS_DIR, f"{beat['beat_id']}.png"))
    frame_map[beat["beat_id"]] = png_path
    s_des = saved_designs.get(aid, {})
    viewport_map[beat["beat_id"]] = render_fullbleed_frame(beat, png_path, bg_image_path=bg_use, edition_slot=slot_raw, scene_design=s_des)

    if is_show_segment_opener_beat(beat, slot_raw):
      opener_png = os.path.abspath(os.path.join(CARDS_DIR, f"{beat['beat_id']}_opener.png"))
      render_fullbleed_frame(beat, opener_png, bg_image_path=story_bg_map.get(aid, ""), edition_slot=slot_raw, force_bbc_opener=True, scene_design=s_des)

  return frame_map, viewport_map, ordered_intro_bgs, ordered_intro_labels, ordered_intro_headlines, ordered_intro_highlights, ordered_intro_regions, ordered_intro_designs


def render_scroll_text_strip(
    beat: dict,
    vw: int,
    vh: int,
    out_png: str,
    edition_slot: str = "MORNING",
    measure_only: bool = False,
    reveal_layers_prefix: str = "",
    out_layers: list[str] | None = None,
    deck_layout_ctx: dict | None = None,
    out_stage_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[int, int, int]:
  """2050s All-Glassy Spatial Checklist + 2x2 Glass Bento + 8-Station Weather (larger bold non-blending fonts)."""
  if is_bbc_news_opener_beat(beat) or beat.get("beat_id") in ("beat_00_intro", "beat_00_cold_open"):
    if not measure_only:
      Image.new("RGBA", (vw, vh + 4), (0, 0, 0, 0)).save(out_png)
    return vh, 0, 0

  slot_u = (edition_slot or "MORNING").upper()
  is_pink = slot_u == "PINK_BULLETIN"
  is_owls = slot_u == "OWLS_BOX"
  is_evening = slot_u == "EVENING"
  is_casual = is_pink or is_owls
  reg_up = str(beat.get("region", "")).upper()
  w_grid = beat.get("weather_grid") or []
  v_stats = [str(s).strip() for s in (beat.get("visual_stats") or []) if str(s).strip()][:4]

  ott_score_str = ""
  if reg_up in ("OTT", "ANIME") and beat.get("beat_id") != "beat_99_outro":
    hay = " ".join(v_stats + [str(beat.get("hero_stat", ""))] + [str(c) for c in (beat.get("screen_bullets") or [])] + [str(beat.get("narration", ""))])
    m_sc = re.search(r"(\d+(?:\.\d+)?)\s*(?:/\s*10|out\s+of\s+10)", hay, re.I)
    if m_sc:
      ott_score_str = m_sc.group(1)

  has_widget = beat.get("beat_id") != "beat_99_outro" and "ASTROLOGY" not in reg_up and bool(w_grid or ott_score_str or v_stats)
  dense_bento = bool((len(v_stats) >= 3) or w_grid or ott_score_str)

  kicker_style = "casual_hand" if is_casual else "pro_mono"
  body_style = "casual_body" if is_casual else "sans"
  kicker_tr = 1.8 if is_casual else 2.4
  body_tr = 0.6
  is_astro_beat = "ASTROLOGY" in reg_up
  is_single_deck = bool(reveal_layers_prefix and out_layers is not None and beat.get("beat_id") != "beat_99_outro")
  font_kicker = load_font(32 if is_single_deck else (28 if has_widget else 33), bold=True, style=kicker_style)
  font_body = load_font(
      40 if (is_single_deck and is_astro_beat) else (52 if is_single_deck else (38 if dense_bento else (41 if has_widget else 44))),
      bold=True,
      style=body_style,
  )
  line_h = 50 if (is_single_deck and is_astro_beat) else (64 if is_single_deck else (46 if dense_bento else (50 if has_widget else 54)))
  item_gap = 12 if is_astro_beat else (16 if is_single_deck else (10 if dense_bento else 14))
  pad_x, pad_top, pad_bot = 4, 6, 10
  max_w = vw - (pad_x * 2) - 94

  # 2050s Liquid Smoked-Glass Palette (translucent tinted glass + specular rim + bold non-blending ink)
  if is_pink:
    tile_bg = (58, 20, 44, 168)
    tile_border = (255, 212, 232, 165)
    hdr_pill_bg = (196, 48, 112, 220)
    lbl_col = (255, 226, 148, 255)
    bullet_col = (252, 184, 214, 255)
    num_badge_col = (212, 62, 128, 255)
  elif is_owls:
    tile_bg = (22, 18, 58, 172)
    tile_border = (202, 158, 255, 165)
    hdr_pill_bg = (124, 58, 237, 224)
    lbl_col = (255, 212, 71, 255)
    bullet_col = (196, 148, 255, 255)
    num_badge_col = (138, 86, 246, 255)
  elif is_evening:
    tile_bg = (14, 26, 36, 168)
    tile_border = (255, 198, 168, 155)
    hdr_pill_bg = (228, 86, 38, 224)
    lbl_col = (255, 212, 71, 255)
    bullet_col = (255, 212, 71, 255)
    num_badge_col = (44, 128, 204, 255)
  else:
    tile_bg = (14, 24, 48, 168)
    tile_border = (180, 214, 255, 155)
    hdr_pill_bg = (214, 38, 56, 224)
    lbl_col = (255, 212, 71, 255)
    bullet_col = (255, 212, 71, 255)
    num_badge_col = (44, 128, 204, 255)

  dummy = Image.new("RGBA", (10, 10))
  d_draw = ImageDraw.Draw(dummy)
  draw_ops: list[tuple[int, int, str, object, tuple, float]] = []
  bar_ops: list[tuple[int, int, int]] = []
  kicker_ops: list[tuple[int, int, str, object, tuple, float]] = []
  item_groups: list[tuple[list[tuple[int, int, str, object, tuple, float]], tuple[int, int, int, int, str]]] = []
  y = pad_top

  kicker = str(beat.get("briefing_kicker") or "").strip()
  kicker_box = None
  if kicker:
    k_lines = wrap_text(d_draw, kicker, font_kicker, max_w + 18, tracking=kicker_tr)
    if k_lines:
      k_y1 = y
      y += 9
      k_max_w = 0
      for kl in k_lines:
        k_max_w = max(k_max_w, _tracked_text_width(d_draw, kl, font_kicker, tracking=kicker_tr))
        op = (pad_x + 22, y, kl, font_kicker, lbl_col, kicker_tr)
        draw_ops.append(op)
        kicker_ops.append(op)
        y += 38 if has_widget else 44
      k_y2 = y + 8
      kicker_box = (pad_x, k_y1, min(vw - 4, pad_x + 44 + k_max_w), k_y2)
      y = k_y2 + 10

  # Cap to 2 pills ONLY when stacked simultaneously (Card-Deck shows 1 slab at a time so 3 slabs never clip!)
  raw_items = list(beat.get("briefing_items") or [])
  if dense_bento and (not is_single_deck) and len(raw_items) > 2:
    raw_items = raw_items[:2]

  use_glass_pills = True  # Keeps 12-Rashi cards razor-sharp over bright golden zodiac wheels too!
  pill_meta_ops: list[tuple[int, int, int, int, str]] = []
  for it_i, (kind, txt) in enumerate(raw_items):
    wrapped = wrap_text(d_draw, txt, font_body, max_w, tracking=body_tr)
    if not wrapped:
      continue
    is_warn_it = bool(_SEMANTIC_RED_RE.search(txt)) and not bool(re.search(r"\b(reject|block|stop|prevent|protect|save|relief)\w*\b", txt, re.I))
    is_win_it = (kind == "tip") or bool(_SEMANTIC_BLUE_RE.search(txt))
    badge_kind = "WARN" if is_warn_it else ("CHECK" if is_win_it else f"NUM:{it_i + 1}")
    t_col = (
        (255, 224, 228, 255) if badge_kind == "WARN"
        else ((198, 246, 255, 255) if badge_kind == "CHECK" else (255, 255, 255, 255))
    )
    pill_y1 = y
    y += 10 if use_glass_pills else 0
    grp_ops = []
    max_line_w = 0
    for wl in wrapped:
      lw_px = _tracked_text_width(d_draw, wl, font_body, tracking=body_tr)
      max_line_w = max(max_line_w, lw_px)
      tx_in = (pad_x + 60) if use_glass_pills else (pad_x + 26)
      op = (tx_in, y, wl, font_body, t_col, body_tr)
      draw_ops.append(op)
      grp_ops.append(op)
      y += line_h
    pill_y2 = y + (8 if use_glass_pills else 0)
    pill_x2 = min(vw - 4, pad_x + 60 + max_line_w + 28) if use_glass_pills else (pad_x + 6)
    p_meta = (pad_x, pill_y1, pill_x2, pill_y2, badge_kind)
    pill_meta_ops.append(p_meta)
    bar_ops.append((pill_y1, pill_y2, 6))
    item_groups.append((grp_ops, p_meta))
    y = pill_y2 + item_gap

  poll_boxes: list[str] = []
  if beat.get("beat_id") == "beat_99_outro":
    ab_chips = [str(c).strip() for c in (beat.get("screen_bullets") or []) if str(c).strip()][:2]
    if len(ab_chips) == 2 and ab_chips[0].upper().startswith("A:") and ab_chips[1].upper().startswith("B:"):
      poll_boxes = ab_chips
      y += 126

  widget_kind, widget_h = "", 0
  if has_widget:
    if w_grid:
      widget_kind = "WEATHER_GRID"
      w_cnt = min(8, len(w_grid))
      w_rows_cnt = (w_cnt + 1) // 2
      widget_h = 52 + w_rows_cnt * 64 + 10
    elif ott_score_str:
      widget_kind = "OTT_RATING"
      widget_h = 280
    elif v_stats:
      widget_kind = "DATA_BENTO"
      bento_rows = (len(v_stats) + 1) // 2
      widget_h = 56 + bento_rows * 146 + 8

  content_h = max(y + pad_bot, (y + 18 + widget_h + 8) if widget_kind else 0)
  total_h = max(vh, content_h)
  if measure_only:
    return total_h, max(0, content_h - vh), content_h
  strip = Image.new("RGBA", (vw, total_h + 4), (0, 0, 0, 0))
  s_draw = ImageDraw.Draw(strip)

  def _draw_liquid_glass_panel(
      drw: ImageDraw.ImageDraw,
      rect: tuple[int, int, int, int],
      radius: int,
      fill_c: tuple,
      rim_c: tuple,
      accent_bar_rgb: tuple | None = None,
      target_im: Image.Image | None = None,
  ):
    """2050 Borderless Spatial Glass Card: soft horizontal gradient wash + glowing neon rail (ZERO 1980s 2px box outline!)."""
    x1, y1, x2, y2 = [int(v) for v in rect]
    bw, bh = max(8, x2 - x1), max(8, y2 - y1)
    bar_c = accent_bar_rgb or rim_c[:3]

    if target_im is not None:
      # Soft translucent smoked-glass gradient (rich left -> airy right) with zero harsh outer border
      card = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
      cd = ImageDraw.Draw(card)
      r0, g0, b0, a0 = fill_c
      for gx in range(bw):
        fade_x = 1.0 - 0.36 * (gx / float(max(1, bw - 1)))
        cd.line([(gx, 0), (gx, bh)], fill=(r0, g0, b0, int(a0 * fade_x)))
      # Ultra-subtle top specular catch (no full boxy outline!)
      cd.line([(radius, 1), (bw - radius, 1)], fill=(255, 255, 255, 58), width=1)
      msk = Image.new("L", (bw, bh), 0)
      ImageDraw.Draw(msk).rounded_rectangle([0, 0, bw - 1, bh - 1], radius=radius, fill=255)
      card.putalpha(ImageChops.multiply(card.getchannel("A"), msk))
      target_im.alpha_composite(card, (x1, y1))

      # Luminous vertical neon accent bar with soft local glow halo
      bar_h = max(18, bh - 24)
      by_loc = (bh - bar_h) // 2
      glow_t = Image.new("RGBA", (42, bh), (0, 0, 0, 0))
      gd = ImageDraw.Draw(glow_t)
      gd.rounded_rectangle([12, by_loc - 2, 22, by_loc + bar_h + 2], radius=5, fill=(*bar_c, 125))
      glow_t = glow_t.filter(ImageFilter.GaussianBlur(7))
      ImageDraw.Draw(glow_t).rounded_rectangle([14, by_loc, 21, by_loc + bar_h], radius=4, fill=(*bar_c, 255))
      ImageDraw.Draw(glow_t).rounded_rectangle([15, by_loc + 3, 18, by_loc + bar_h - 3], radius=2, fill=(255, 255, 252, 185))
      target_im.alpha_composite(glow_t, (x1 - 4, y1))
    else:
      drw.rounded_rectangle([x1, y1, x2, y2], radius=radius, fill=(*fill_c[:3], int(fill_c[3] * 0.88)))
      drw.line([(x1 + radius, y1 + 1), (x2 - radius, y1 + 1)], fill=(255, 255, 255, 54), width=1)
      drw.rounded_rectangle([x1 + 10, y1 + 12, x1 + 17, max(y1 + 30, y2 - 12)], radius=4, fill=(*bar_c, 255))

  def _draw_pill_item_badge(drw: ImageDraw.ImageDraw, pm: tuple[int, int, int, int, str], target_im: Image.Image | None = None):
    px1, py1, px2, py2, bkind = pm
    if bkind == "WARN":
      g_fill, bar_rgb = (54, 10, 22, 168), (255, 72, 108)
    elif bkind == "CHECK":
      g_fill, bar_rgb = (8, 30, 52, 164), (68, 226, 255)
    else:
      g_fill, bar_rgb = (*tile_bg[:3], 156), lbl_col[:3]
    _draw_liquid_glass_panel(drw, (px1, py1, px2, py2), 22, g_fill, (*bar_rgb, 180), accent_bar_rgb=bar_rgb, target_im=target_im)
    # Minimalist floating typographic index (replaces old-school colored circle badge)
    if bkind == "WARN":
      tag_ch, tag_col = "!", (255, 116, 138, 255)
    elif bkind == "CHECK":
      tag_ch, tag_col = "✓", (102, 236, 255, 255)
    else:
      n_s = bkind.split(":", 1)[1] if ":" in bkind else "•"
      tag_ch, tag_col = (f"0{n_s}" if n_s.isdigit() and len(n_s) == 1 else n_s), (*lbl_col[:3], 235)
    f_num = load_font(22, bold=True, style="pro_mono")
    drw_use = ImageDraw.Draw(target_im) if target_im is not None else drw
    _draw_centered_pill(drw_use, (px1 + 22, py1, px1 + 56, py2), tag_ch, f_num, None, tag_col, tracking=0.5)

  def _draw_kicker_pill(drw: ImageDraw.ImageDraw, target_im: Image.Image | None = None):
    if kicker_box is not None:
      # Sleek borderless glowing eyebrow instead of another boxy rectangle
      kx1, ky1, kx2, ky2 = kicker_box
      drw_use = ImageDraw.Draw(target_im) if target_im is not None else drw
      cy_k = (ky1 + ky2) // 2
      drw_use.ellipse([kx1 + 4, cy_k - 5, kx1 + 14, cy_k + 5], fill=(*lbl_col[:3], 255))

  def _draw_modern_inline_text(drw: ImageDraw.ImageDraw, pos: tuple[int, int], txt: str, fnt, base_col: tuple, tr_val: float):
    """Highlights numbers, ₹ amounts, % & °C automatically in luminous gold/cyan inside clean detail lines."""
    x_cur, y_cur = float(pos[0]), pos[1]
    sp_adv = drw.textlength(" ", font=fnt) + tr_val * 1.2
    _metric_re = re.compile(r"(?:₹\s*\d|\d+(?:\.\d+)?(?:\s*%|°C?|/10)|\b1930\b|\b100\b|\b\d{2,}\b)")
    for w_tok in txt.split():
      is_met = bool(_metric_re.search(w_tok))
      col_use = (255, 224, 92, 255) if is_met else base_col
      _draw_tracked_text(drw, (int(round(x_cur)) + 2, y_cur + 3), w_tok, fnt, (4, 8, 16, 225), tracking=tr_val)
      _draw_tracked_text(drw, (int(round(x_cur)), y_cur), w_tok, fnt, col_use, tracking=tr_val)
      x_cur += _tracked_text_width(drw, w_tok, fnt, tracking=tr_val) + sp_adv

  _draw_kicker_pill(s_draw, target_im=strip)
  for pm in pill_meta_ops:
    _draw_pill_item_badge(s_draw, pm, target_im=strip)
  s_draw = ImageDraw.Draw(strip)

  for tx, ty, txt, fnt, col, tr_val in draw_ops:
    _draw_modern_inline_text(s_draw, (tx, ty), txt, fnt, col, tr_val)

  widget_y1 = 0
  if widget_kind:
    wx1, wx2 = 4, vw - 4
    slack = max(0, total_h - (y + widget_h + 14))
    wy1 = y + 18 + min(24, slack // 2)
    widget_y1 = wy1
    wy2 = wy1 + widget_h

    if widget_kind == "DATA_BENTO":
      hdr_map = {
          "SPORTS_OTT": "MATCH SCORECARD",
          "TRAVEL": "HOW TO REACH FROM KOLKATA",
          "MARKETS": "DALAL STREET LEVELS",
          "BULLION": "GOLD, SILVER, PLATINUM & GEMS",
          "LADIES_GYM": "GYM + FREEHAND HOME PLAN",
          "EATING_HABITS": "SMART BENGALI HOME EATING",
          "CULINARY": "MIDNIGHT KITCHEN HACK" if is_owls else "20-MIN DINNER",
          "WELLNESS": "MIDNIGHT WILDCARD" if is_owls else "TOMORROW'S WATCHLIST",
      }
      hdr_txt = hdr_map.get(reg_up, "QUICK HIGHLIGHTS")
      if reg_up == "LADIES_GYM" and re.search(
          r"\b(breath|mindful|meditat|cortisol|stress|calm|sleep|journal|silence|rest|mental|anxiety)\b",
          f"{beat.get('screen_headline', '')} {beat.get('narration', '')[:260]}",
          re.I,
      ):
        hdr_txt = "MINDFUL RESET PLAN"
      f_hdr = load_font(28, bold=True, style=kicker_style)
      hdr_tr = 2.2
      hw = min(wx2 - wx1, _tracked_text_width(s_draw, hdr_txt, f_hdr, tracking=hdr_tr) + 48)
      use_grad = reg_up in ("MARKETS", "SPORTS_OTT", "LADIES_GYM", "EATING_HABITS", "TRAVEL") or bool(_SEMANTIC_BLUE_RE.search(" ".join(v_stats)))
      # Sleek borderless eyebrow label with glowing dot (replaces loud 1980s boxed red header!)
      dot_c = (64, 228, 255, 255) if use_grad else (*lbl_col[:3], 255)
      s_draw.ellipse([wx1 + 4, wy1 + 16, wx1 + 18, wy1 + 30], fill=dot_c)
      _draw_tracked_text(s_draw, (wx1 + 30, wy1 + 11), hdr_txt, load_font(22, bold=True, style=kicker_style), (240, 246, 255, 235), tracking=1.8)

      col_gap, row_gap = 14, 12
      tile_w = (wx2 - wx1 - col_gap) // 2
      tile_h = 132
      f_lbl = load_font(19, bold=True, style=kicker_style)
      val_style = "casual_body" if is_casual else "pro_display"
      lbl_tr = 2.0

      for di, drow in enumerate(v_stats[:4]):
        r_i, c_i = divmod(di, 2)
        tx1 = wx1 + c_i * (tile_w + col_gap)
        ty1 = wy1 + 48 + r_i * (tile_h + row_gap)
        acc_c = (68, 226, 255) if (di % 2 == 1 and use_grad) else lbl_col[:3]
        _draw_liquid_glass_panel(s_draw, (tx1, ty1, tx1 + tile_w, ty1 + tile_h), 22, (*tile_bg[:3], 158), tile_border, accent_bar_rgb=acc_c, target_im=strip)
        s_draw = ImageDraw.Draw(strip)
        lbl, val = (drow.split(":", 1) if ":" in drow else ("DETAIL", drow))
        val_s = re.sub(r"(₹\s*\d[\d,]*)\.0\b", r"\1", val.strip())
        _draw_tracked_text(s_draw, (tx1 + 26, ty1 + 14), lbl.strip().upper()[:24], f_lbl, (*lbl_col[:3], 228), tracking=lbl_tr)
        v_sz, val_tr = (32, 0.2) if (len(val_s) > 18 or "|" in val_s) else (40, 0.3)
        f_val = load_font(v_sz, bold=True, style=val_style)
        v_lines = wrap_text(s_draw, val_s, f_val, tile_w - 38, tracking=val_tr)
        while len(v_lines) > 2 and v_sz > 25:
          v_sz -= 2
          f_val = load_font(v_sz, bold=True, style=val_style)
          v_lines = wrap_text(s_draw, val_s, f_val, tile_w - 38, tracking=val_tr)
        vy = ty1 + 46
        v_step = int(v_sz * 1.12)
        for vl in v_lines[:2]:
          _draw_tracked_text(s_draw, (tx1 + 28, vy + 2), vl, f_val, (4, 8, 16, 220), tracking=val_tr)
          _draw_tracked_text(s_draw, (tx1 + 26, vy), vl, f_val, (255, 255, 255, 255), tracking=val_tr)
          vy += v_step

    elif widget_kind == "OTT_RATING":
      # Modern Harmonized Rating Bento (Score Tile Left + 3 Sleek Glass Info Tiles Right)
      left_w = 296
      s_draw.rounded_rectangle([wx1, wy1, wx1 + left_w, wy2], radius=22, fill=tile_bg, outline=tile_border, width=2)
      f_big, f_ten = load_font(84, bold=True, style=("casual_hand" if is_casual else "pro_display")), load_font(36, bold=True, style=body_style)
      w_big, w_ten = s_draw.textlength(ott_score_str, font=f_big), s_draw.textlength("/10", font=f_ten)
      sx_num = wx1 + max(12, int((left_w - (w_big + w_ten + 6)) / 2))
      s_draw.text((sx_num, wy1 + 42), ott_score_str, font=f_big, fill=lbl_col)
      s_draw.text((sx_num + int(w_big) + 6, wy1 + 82), "/10", font=f_ten, fill=(246, 240, 250, 255))

      score_5 = max(0.0, min(5.0, float(ott_score_str) / 2.0))
      st_x0 = wx1 + (left_w - 4 * 48) // 2
      for si in range(5):
        scx, scy = st_x0 + si * 48, wy1 + 196
        pts = [(scx + math.cos(math.radians(-90 + pi * 36)) * (19 if pi % 2 == 0 else 8),
                scy + math.sin(math.radians(-90 + pi * 36)) * (19 if pi % 2 == 0 else 8)) for pi in range(10)]
        s_draw.polygon(pts, fill=((255, 212, 64, 255) if (si + 0.5) <= score_5 else (130, 115, 138, 175)))

      rx1, rx2 = wx1 + left_w + 16, wx2
      detail_rows = [
          r for r in v_stats
          if not r.upper().startswith("RATING:") and (not ott_score_str or f"{ott_score_str}/10" not in r)
      ][:3]
      if len(detail_rows) < 2:
        for ch_o in (beat.get("screen_bullets") or []):
          cs_o = str(ch_o).strip()
          if cs_o and (not ott_score_str or ott_score_str not in cs_o) and len(detail_rows) < 3:
            detail_rows.append(cs_o if ":" in cs_o else f"HIGHLIGHT: {cs_o}")
      if len(detail_rows) < 2:
        for _, bi_txt in (beat.get("briefing_items") or [])[:2]:
          bs_o = str(bi_txt).strip()
          if bs_o and len(detail_rows) < 3:
            detail_rows.append(f"NOTE: {bs_o}")
      if not detail_rows:
        detail_rows = [f"TITLE: {str(beat.get('screen_headline') or 'TOP PICK').strip()}"]
      r_gap = 12
      r_h = min(92, (widget_h - r_gap * (len(detail_rows) - 1)) // max(1, len(detail_rows)))
      tot_r_h = r_h * len(detail_rows) + r_gap * max(0, len(detail_rows) - 1)
      r_y0 = wy1 + max(0, (widget_h - tot_r_h) // 2)
      f_rlbl, f_rval = load_font(19, bold=True, style=kicker_style), load_font(28, bold=True, style=body_style)
      for di, drow in enumerate(detail_rows):
        ry1 = r_y0 + di * (r_h + r_gap)
        s_draw.rounded_rectangle([rx1, ry1, rx2, ry1 + r_h], radius=18, fill=tile_bg, outline=tile_border, width=2)
        lbl, val = (drow.split(":", 1) if ":" in drow else ("INFO", drow))
        s_draw.text((rx1 + 20, ry1 + 12), lbl.strip().upper(), font=f_rlbl, fill=lbl_col)
        v_clean = val.strip()
        if s_draw.textlength(v_clean, font=f_rval) > (rx2 - rx1 - 40):
          ws_v = v_clean.split()
          while len(ws_v) > 2 and s_draw.textlength(" ".join(ws_v) + "…", font=f_rval) > (rx2 - rx1 - 40):
            ws_v.pop()
          v_clean = " ".join(ws_v).rstrip(",;:-") + "…"
        _draw_tracked_text(s_draw, (rx1 + 20, ry1 + 40), v_clean, f_rval, (255, 252, 255, 255), tracking=0.0)

    elif widget_kind == "WEATHER_GRID":
      w_items = w_grid[:8]  # 8 highest-value stations (4 Kolkata zones + 4 Bengal/hill cities) for mobile legibility
      f_whdr = load_font(25, bold=True, style=kicker_style)
      f_wlbl = load_font(27, bold=True, style=body_style)
      f_wval = load_font(29, bold=True, style=body_style)
      _draw_centered_pill(
          s_draw, (wx1, wy1, wx2, wy1 + 46),
          "LIVE TEMPERATURES  •  MIN / MAX", f_whdr,
          hdr_pill_bg, (255, 248, 200, 255), radius=20, tracking=1.0, align_left_pad=20,
      )
      row_h_w, box_h_w = 66, 60
      col_w_w = (wx2 - wx1 - 14) // 2
      bb_l = s_draw.textbbox((0, 0), "KOLKATA", font=f_wlbl)
      bb_v = s_draw.textbbox((0, 0), "13.9° / 21.6°", font=f_wval)
      for wi, w_item in enumerate(w_items):
        r_i, c_i = divmod(wi, 2)
        cx1 = wx1 + c_i * (col_w_w + 14)
        cy1 = wy1 + 52 + r_i * row_h_w
        _draw_liquid_glass_panel(s_draw, (cx1, cy1, cx1 + col_w_w, cy1 + box_h_w), 14, tile_bg, tile_border)
        city_txt = str(w_item.get("city", "")).upper().replace("KOL: ", "")
        t_right = f"{w_item.get('min_c', '--')} / {w_item.get('max_c', '--')}"
        ty_l = cy1 + (box_h_w - (bb_l[3] - bb_l[1])) // 2 - bb_l[1]
        ty_v = cy1 + (box_h_w - (bb_v[3] - bb_v[1])) // 2 - bb_v[1]
        s_draw.text((cx1 + 14, ty_l), city_txt[:14], font=f_wlbl, fill=(255, 255, 255, 255))
        s_draw.text((cx1 + col_w_w - int(s_draw.textlength(t_right, font=f_wval)) - 14, ty_v), t_right, font=f_wval, fill=lbl_col)

  if poll_boxes:
    box_y1 = max(pad_top + 16, y - 104)
    box_y2 = box_y1 + 92
    half_w = (vw - 24) // 2
    font_poll = load_font(27, bold=True, style=("casual_hand" if is_casual else "pro_display"))
    styles = [((182, 34, 98, 232), (255, 238, 162, 255)), ((56, 42, 118, 232), (226, 244, 255, 255))]
    for p_idx, p_txt in enumerate(poll_boxes):
      bx1 = 6 + p_idx * (half_w + 12)
      bx2 = bx1 + half_w
      bg_c, fg_c = styles[p_idx]
      s_draw.rounded_rectangle([bx1, box_y1, bx2, box_y2], radius=18, fill=bg_c, outline=(255, 255, 255, 110), width=2)
      plines = wrap_text(s_draw, p_txt.upper(), font_poll, half_w - 24)[:2]
      py = box_y1 + (14 if len(plines) == 2 else 29)
      for pl in plines:
        s_draw.text((bx1 + max(10, int((half_w - s_draw.textlength(pl, font=font_poll)) / 2)), py), pl, font=font_poll, fill=fg_c)
        py += 34

  if not measure_only:
    strip.save(out_png)
    # Blank-Space Card-Deck Mode: places each compact slab & widget in the calmest open blank space (ZERO hardcoded bottom pileups, y <= 1315!)
    if reveal_layers_prefix and out_layers is not None and beat.get("beat_id") != "beat_99_outro":
      out_layers.clear()
      if out_stage_boxes is not None:
        out_stage_boxes.clear()

      d_ctx = deck_layout_ctx or {}
      bg_for_deck = d_ctx.get("bg_rgb")
      v_layout_deck = d_ctx.get("vision_layout") or {}
      real_faces_deck = list(d_ctx.get("face_boxes") or [])
      focal_objs_deck = list(d_ctx.get("focal_object_boxes") or [])
      # Keep real human faces strictly protected; NEVER let a chessboard/laptop/popcorn bowl push slabs onto headlines or faces!
      forb_deck = list(d_ctx.get("forbidden_boxes") or [])
      pref_band = str((d_ctx.get("screen_design") or {}).get("slab_zone_plan") or "LOWER_SAFE")
      deck_seed = int(d_ctx.get("seed") or 42)
      stage_counter = [0]

      def _rect_overlap_area(r0: tuple[int, int, int, int], r1: tuple[int, int, int, int], pad: int = 0) -> int:
        ox = max(0, min(r0[2] + pad, r1[2]) - max(r0[0] - pad, r1[0]))
        oy = max(0, min(r0[3] + pad, r1[3]) - max(r0[1] - pad, r1[1]))
        return ox * oy

      def _hits_any(x0: int, y0: int, w0: int, h0: int, boxes: list[tuple[int, int, int, int]], pad: int = 10) -> bool:
        r0 = (x0, y0, x0 + w0, y0 + h0)
        return any(_rect_overlap_area(r0, tb, pad=pad) > 0 for tb in boxes)

      def _scan_zero_overlap_pos(w0: int, h0: int) -> Optional[tuple[int, int]]:
        """Deterministic hard-constraint scan: guarantees ZERO overlap with headlines/pills AND human faces."""
        y_min_s = 232
        y_max_s = 1260 - h0
        if y_max_s < y_min_s:
          return None
        x_right = max(44, CANVAS_W - 118 - w0)
        x_mid = max(44, (44 + x_right) // 2)
        x_cands = list(dict.fromkeys([44, x_mid, x_right]))
        # Prefer lower band (below faces, above subtitles) first, then upper/mid open gaps
        y_cands = list(range(y_max_s, y_min_s - 1, -18))
        best_tier1 = None
        best_tier2 = None
        best_t2_score = 10**12
        for cy in y_cands:
          for cx in x_cands:
            if _hits_any(cx, cy, w0, h0, forb_deck, pad=12):
              continue
            if _hits_any(cx, cy, w0, h0, real_faces_deck, pad=16):
              continue
            r0 = (cx, cy, cx + w0, cy + h0)
            prop_pen = sum(_rect_overlap_area(r0, fo, pad=4) for fo in focal_objs_deck)
            if prop_pen == 0 and best_tier1 is None:
              best_tier1 = (cx, cy)
              return best_tier1
            # Prefer lower placement (smaller distance from y_max_s) + minimal prop overlap
            sc_c = prop_pen * 4 + (y_max_s - cy) * 120
            if sc_c < best_t2_score:
              best_t2_score = sc_c
              best_tier2 = (cx, cy)
        return best_tier1 or best_tier2

      def _save_smart_placed_stage(crop_rgba: Image.Image, tag: str, is_widget: bool = False):
        alpha_bb = crop_rgba.getbbox()
        if not alpha_bb:
          return
        trimmed = crop_rgba.crop((alpha_bb[0], alpha_bb[1], alpha_bb[2], alpha_bb[3]))
        max_h_ok = 310 if is_widget else (235 if is_astro_beat else 290)
        if trimmed.height > max_h_ok:
          sc = max_h_ok / float(trimmed.height)
          trimmed = trimmed.resize((max(10, int(trimmed.width * sc)), max_h_ok), Image.Resampling.LANCZOS)
        if trimmed.width > (CANVAS_W - 162):
          sc = (CANVAS_W - 162) / float(trimmed.width)
          trimmed = trimmed.resize((CANVAS_W - 162, max(10, int(trimmed.height * sc))), Image.Resampling.LANCZOS)

        s_idx = stage_counter[0]
        stage_counter[0] += 1
        band_use = "LOWER_SAFE" if (is_astro_beat or is_widget) else pref_band
        px, py = 44, max(232, 1260 - trimmed.height)
        if bg_for_deck is not None:
          px, py = pick_best_slab_rect(
              bg_for_deck, real_faces_deck, forb_deck,
              slab_w=trimmed.width, slab_h=trimmed.height,
              preferred_band=band_use, stage_idx=s_idx, seed=deck_seed,
              vision_layout=v_layout_deck,
          )
          # Hard-reject ANY overlap with headlines/pills OR human faces!
          if _hits_any(px, py, trimmed.width, trimmed.height, forb_deck, pad=12) or _hits_any(px, py, trimmed.width, trimmed.height, real_faces_deck, pad=16):
            clean_pos = _scan_zero_overlap_pos(trimmed.width, trimmed.height)
            if clean_pos is not None:
              px, py = clean_pos
            else:
              orig_trim = trimmed
              placed = False
              for sc_try in (0.88, 0.80, 0.72, 0.64, 0.56):
                cand_im = orig_trim.resize(
                    (max(120, int(orig_trim.width * sc_try)), max(48, int(orig_trim.height * sc_try))),
                    Image.Resampling.LANCZOS,
                )
                clean_sc = _scan_zero_overlap_pos(cand_im.width, cand_im.height)
                if clean_sc is not None:
                  trimmed, (px, py) = cand_im, clean_sc
                  placed = True
                  break
              if not placed:
                # Minimum headline + face overlap fallback: keeps Bento & Rating cards off BOTH headlines and faces
                best_y_fb, best_ov_fb = max(232, 1260 - trimmed.height), 10**12
                for y_try in range(max(232, 1260 - trimmed.height), 231, -20):
                  r_try = (44, y_try, 44 + trimmed.width, y_try + trimmed.height)
                  ov_hl = sum(_rect_overlap_area(r_try, fb, pad=10) for fb in forb_deck)
                  ov_fc = sum(_rect_overlap_area(r_try, fc, pad=14) for fc in real_faces_deck)
                  pen_fb = ov_hl * 12 + ov_fc * 8
                  if pen_fb < best_ov_fb:
                    best_ov_fb, best_y_fb = pen_fb, y_try
                    if pen_fb == 0:
                      break
                px, py = 44, best_y_fb

        stage = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
        stage.alpha_composite(trimmed, (px, py))
        lp = f"{reveal_layers_prefix}_deck_{tag}.png"
        tmp_lp = f"{lp}.tmp.{os.getpid()}.{_th_4b.get_ident()}"
        stage.save(tmp_lp, format="PNG", compress_level=1, optimize=False)
        _safe_replace_file(tmp_lp, lp)
        out_layers.append(lp)
        if out_stage_boxes is not None:
          out_stage_boxes.append((px, py, px + trimmed.width, py + trimmed.height))

      for g_idx, (grp_ops, p_meta) in enumerate(item_groups):
        tmp_h = max(total_h + 24, p_meta[3] + 24)
        raw_s = Image.new("RGBA", (vw, tmp_h), (0, 0, 0, 0))
        ld = ImageDraw.Draw(raw_s)
        y_shift = 0
        if g_idx == 0 and kicker_ops and kicker_box is not None:
          _draw_kicker_pill(ld, target_im=raw_s)
          ld = ImageDraw.Draw(raw_s)
          for tx, ty, txt, fnt, col, tr_val in kicker_ops:
            _draw_tracked_text(ld, (tx + 1, ty + 2), txt, fnt, (4, 8, 16, 210), tracking=tr_val)
            _draw_tracked_text(ld, (tx, ty), txt, fnt, col, tracking=tr_val)
        else:
          y_shift = p_meta[1] - 8
        shifted_pm = (p_meta[0], p_meta[1] - y_shift, p_meta[2], p_meta[3] - y_shift, p_meta[4])
        _draw_pill_item_badge(ld, shifted_pm, target_im=raw_s)
        ld = ImageDraw.Draw(raw_s)
        for tx, ty, txt, fnt, col, tr_val in grp_ops:
          _draw_modern_inline_text(ld, (tx, ty - y_shift), txt, fnt, col, tr_val)
        _save_smart_placed_stage(raw_s, f"item_{g_idx:02d}", is_widget=False)

      if widget_kind and widget_y1 > 0:
        w_crop = strip.crop((0, max(0, widget_y1 - 4), vw, min(strip.height, widget_y1 + widget_h + 12)))
        _save_smart_placed_stage(w_crop, "widget", is_widget=True)
  return total_h, max(0, content_h - vh), content_h


def build_transition_frames(
    prev_still_png: str, curr_still_png: str, flip_dir: str, num_frames: int = 8, style: str = "WHIP_ZOOM_BLUR"
) -> list[str]:
  """4 Modern 2050 Optical Transitions (WHIP_ZOOM_BLUR, DIAGONAL_GLASS_BLADE, FOCUS_DEFOCUS_MORPH, DEPTH_CROSS_SLIDE)."""
  os.makedirs(flip_dir, exist_ok=True)
  im_prev = Image.open(prev_still_png).convert("RGB")
  im_curr = Image.open(curr_still_png).convert("RGB")
  frame_paths = []
  style_u = (style or "WHIP_ZOOM_BLUR").upper()
  dip_rgb = (44, 16, 34) if "BLUSH" in style_u else ((14, 12, 38) if "INDIGO" in style_u else (8, 12, 22))

  for f_idx in range(num_frames):
    prog = (f_idx + 1) / float(num_frames)
    canvas = render_2050_transition_frame(im_prev, im_curr, prog, style=style_u, dip_rgb=dip_rgb)
    out_f = os.path.join(flip_dir, f"flip_{f_idx:03d}.png")
    canvas.save(out_f, compress_level=1)
    frame_paths.append(out_f)
  return frame_paths


def _prepare_beat_card_assets(
    still_png: str,
    beat: dict,
    viewport: tuple[int, int, int, int],
    out_mp4: str,
    edition_slot: str = "MORNING",
) -> dict:
  """Pre-computes Card-Deck layers & start/end stills (~0.08s/beat) so Step 4B can render all clips in parallel."""
  vx1, vy1, vw, vh = viewport
  meta_ui = _FRAME_META_BY_PNG.get(still_png) or {}
  bg_clean_p = meta_ui.get("bg_clean_png", "")
  bg_clean_rgb = Image.open(bg_clean_p).convert("RGB") if (bg_clean_p and os.path.isfile(bg_clean_p)) else None
  seed_deck = int(hashlib.md5(f"{beat.get('beat_id', '')}:{beat.get('screen_headline', '')}".encode("utf-8")).hexdigest()[:8], 16)
  deck_ctx = {
      "bg_rgb": bg_clean_rgb,
      "face_boxes": meta_ui.get("face_boxes") or [],
      "focal_object_boxes": meta_ui.get("focal_object_boxes") or [],
      "vision_layout": meta_ui.get("vision_layout") or {},
      "forbidden_boxes": meta_ui.get("forbidden_boxes") or [],
      "screen_design": meta_ui.get("screen_design") or {},
      "seed": seed_deck,
  }

  scroll_png = out_mp4 + "_scroll.png"
  reveal_layers: list[str] = []
  deck_stage_boxes: list[tuple[int, int, int, int]] = []
  _, max_scroll, _ = render_scroll_text_strip(
      beat, vw, vh, scroll_png, edition_slot=edition_slot,
      reveal_layers_prefix=out_mp4, out_layers=reveal_layers,
      deck_layout_ctx=deck_ctx, out_stage_boxes=deck_stage_boxes,
  )

  mask_png = out_mp4 + "_mask.png"
  mask_im = Image.new("L", (vw, vh), 255)
  if max_scroll > 0:
    m_draw = ImageDraw.Draw(mask_im)
    for my in range(10):
      m_draw.line([(0, my), (vw, my)], fill=int(255 * (my / 10)))
    for my in range(16):
      m_draw.line([(0, vh - 1 - my), (vw, vh - 1 - my)], fill=int(255 * (my / 16)))
  mask_im.save(mask_png)

  im_base = Image.open(still_png).convert("RGB")
  im_scroll = Image.open(scroll_png).convert("RGBA")
  use_card_deck = (len(reveal_layers) >= 1 and beat.get("beat_id") not in ("beat_00_intro", "beat_00_cold_open", "beat_99_outro"))
  if use_card_deck:
    max_scroll = 0

  start_still = out_mp4 + "_start.png"
  im_start = im_base.copy()
  if use_card_deck:
    first_lyr = Image.open(reveal_layers[0]).convert("RGBA")
    im_start.paste(first_lyr, (0, 0), first_lyr)
  else:
    crop_top = im_scroll.crop((0, 0, vw, vh))
    im_start.paste(crop_top, (vx1, vy1), crop_top)
  im_start.save(start_still)

  end_still = out_mp4 + "_end.png"
  if use_card_deck and len(reveal_layers) >= 2:
    im_end = im_base.copy()
    last_lyr = Image.open(reveal_layers[-1]).convert("RGBA")
    im_end.paste(last_lyr, (0, 0), last_lyr)
    im_end.save(end_still)
  else:
    end_still = start_still

  return {
      "meta_ui": meta_ui,
      "bg_clean_p": bg_clean_p,
      "bg_clean_rgb": bg_clean_rgb,
      "seed_deck": seed_deck,
      "scroll_png": scroll_png,
      "mask_png": mask_png,
      "reveal_layers": reveal_layers,
      "deck_stage_boxes": deck_stage_boxes,
      "max_scroll": max_scroll,
      "use_card_deck": use_card_deck,
      "start_still": start_still,
      "end_still": end_still,
  }


def _build_camera_path_expr(p_var: str, u_a: float, u_b: float, p_turn: float, reverse: bool) -> str:
  """C1-smooth path along [u_a -> u_b]; when reverse=True, smoothly turns around at p_turn back along the exact same path."""
  if not reverse:
    ease = f"(0.55*{p_var}+0.45*(0.5-0.5*cos(PI*{p_var})))"
    return f"({u_a:.4f}+({u_b - u_a:.4f})*{ease})"
  pt = max(0.32, min(0.72, float(p_turn)))
  rem = max(0.28, 1.0 - pt)
  wave = (
      f"if(lt({p_var}\\,{pt:.4f})\\,"
      f"0.5-0.5*cos(PI*{p_var}/{pt:.4f})\\,"
      f"0.5+0.5*cos(PI*({p_var}-{pt:.4f})/{rem:.4f}))"
  )
  return f"({u_a:.4f}+({u_b - u_a:.4f})*({wave}))"


def _valid_cam_faces(face_boxes: list | None) -> list[tuple[float, float, float, float]]:
  out: list[tuple[float, float, float, float]] = []
  for fb in (face_boxes or []):
    if len(fb) >= 4:
      fx1, fy1, fx2, fy2 = float(fb[0]), float(fb[1]), float(fb[2]), float(fb[3])
      if (fx2 - fx1) >= 40.0 and (fy2 - fy1) >= 40.0:
        out.append((fx1, fy1, fx2, fy2))
  return out


def _face_safe_zoom_bounds(
    face_boxes: list | None, w: int, h: int, z_delta: float, is_zoom_in: bool
) -> tuple[float, float, float, bool]:
  """Computes exact safe zoom travel (u_a, u_b, p_turn, should_reverse) before any detected face leaves screen."""
  faces = _valid_cam_faces(face_boxes)
  if not faces:
    return (0.0, 1.0, 0.50, False) if is_zoom_in else (1.0, 0.0, 0.50, False)
  ax, ay = w * 0.5, h * 0.38
  z_lim = 1.0 + z_delta
  for (fx1, fy1, fx2, fy2) in faces:
    mx_l = min(56.0, max(10.0, fx1 - 6.0))
    mx_r = min(56.0, max(10.0, (w - fx2) - 6.0))
    my_t = min(140.0, max(14.0, fy1 - 8.0))
    my_b = min(220.0, max(14.0, (h - fy2) - 8.0))
    if fx1 < ax:
      z_lim = min(z_lim, (ax - mx_l) / max(1.0, ax - fx1))
    if fx2 > ax:
      z_lim = min(z_lim, (w - mx_r - ax) / max(1.0, fx2 - ax))
    if fy1 < ay:
      z_lim = min(z_lim, (ay - my_t) / max(1.0, ay - fy1))
    if fy2 > ay:
      z_lim = min(z_lim, (h - my_b - ay) / max(1.0, fy2 - ay))
  z_safe = max(1.0 + z_delta * 0.22, min(1.0 + z_delta, z_lim))
  u_safe = max(0.22, min(1.0, (z_safe - 1.0) / max(1e-5, z_delta)))
  p_turn = max(0.36, min(0.66, 0.30 + 0.34 * u_safe))
  # Face detected -> travel smoothly up to exact safe point, then reverse smoothly along the same path
  return (0.0, u_safe, p_turn, True) if is_zoom_in else (u_safe, 0.0, p_turn, True)


def _face_safe_arc_bounds(
    face_boxes: list | None,
    w: int,
    h: int,
    sign: float,
    arc_rad: float,
    pan_half: float,
    ov_w: int,
    ov_h: int,
    ss: float,
) -> tuple[float, float, float, bool]:
  """Computes exact safe arc+pan travel [u_lo, u_hi] before any detected face leaves screen, then reverses smoothly."""
  faces = _valid_cam_faces(face_boxes)
  if not faces:
    return 0.0, 1.0, 0.50, False

  per_face_bounds = []
  for (fx1, fy1, fx2, fy2) in faces:
    per_face_bounds.append((
        (fx1, fy1, fx2, fy2),
        min(52.0, max(10.0, fx1 - 6.0)),
        w - min(52.0, max(10.0, (w - fx2) - 6.0)),
        min(120.0, max(14.0, fy1 - 8.0)),
        h - min(200.0, max(14.0, (h - fy2) - 8.0)),
    ))

  def _is_u_safe(u_val: float) -> bool:
    ang = sign * arc_rad * (u_val - 0.40)
    ca, sa = math.cos(ang), math.sin(ang)
    cx_off = sign * pan_half * (2.0 * u_val - 1.0)
    sx_sc, sy_sc = ov_w / float(w), ov_h / float(h)
    for (fx1, fy1, fx2, fy2), x_min, x_max, y_min, y_max in per_face_bounds:
      for (px, py) in ((fx1, fy1), (fx2, fy1), (fx1, fy2), (fx2, fy2)):
        dx = (px - w * 0.5) * sx_sc
        dy = (py - h * 0.5) * sy_sc
        ox = w * 0.5 + ((dx * ca - dy * sa) - cx_off) / ss
        oy = h * 0.5 + (dx * sa + dy * ca) / ss
        if ox < x_min or ox > x_max or oy < y_min or oy > y_max:
          return False
    return True

  grid = [i / 40.0 for i in range(41)]
  safe_mask = [_is_u_safe(u) for u in grid]
  # Find contiguous safe span containing neutral index (u=0.40 -> idx 16)
  neutral_i = 16
  if not safe_mask[neutral_i]:
    safe_idxs = [i for i, ok in enumerate(safe_mask) if ok]
    neutral_i = min(safe_idxs, key=lambda i: abs(i - 16)) if safe_idxs else 16
  lo_i = neutral_i
  while lo_i > 0 and safe_mask[lo_i - 1]:
    lo_i -= 1
  hi_i = neutral_i
  while hi_i < 40 and safe_mask[hi_i + 1]:
    hi_i += 1
  u_lo, u_hi = grid[lo_i], grid[hi_i]
  if (u_hi - u_lo) < 0.24:
    mid = max(0.12, min(0.88, 0.5 * (u_lo + u_hi)))
    u_lo, u_hi = max(0.0, mid - 0.12), min(1.0, mid + 0.12)
  p_turn = max(0.38, min(0.66, 0.34 + 0.30 * (u_hi - u_lo)))
  return u_lo, u_hi, p_turn, True


def _face_safe_pan_drift_bounds(
    face_boxes: list | None, w: int, scaled_w: int, x_start: float, x_end: float
) -> tuple[float, float, float, bool]:
  """Computes exact safe horizontal drift [u_lo, u_hi] before any detected face leaves screen, then reverses smoothly."""
  faces = _valid_cam_faces(face_boxes)
  if not faces:
    return 0.0, 1.0, 0.50, False
  sx_sc = scaled_w / float(w)
  u_lo, u_hi = 0.0, 1.0
  for u_idx in range(41):
    u_v = u_idx / 40.0
    crop_x = x_start + (x_end - x_start) * u_v
    ok_all = True
    for (fx1, _, fx2, _) in faces:
      mx_l = min(52.0, max(10.0, fx1 - 6.0))
      mx_r = min(52.0, max(10.0, (w - fx2) - 6.0))
      ox1 = fx1 * sx_sc - crop_x
      ox2 = fx2 * sx_sc - crop_x
      if ox1 < mx_l or ox2 > (w - mx_r):
        ok_all = False
        break
    if not ok_all:
      if u_v <= 0.5:
        u_lo = max(u_lo, min(0.45, u_v + 0.025))
      else:
        u_hi = min(u_hi, max(0.55, u_v - 0.025))
  if (u_hi - u_lo) < 0.25:
    u_lo, u_hi = 0.25, 0.75
  p_turn = max(0.38, min(0.64, 0.36 + 0.26 * (u_hi - u_lo)))
  return u_lo, u_hi, p_turn, True


def _build_gemini_camera_fx(
    cam_motion: str,
    hold_dur: float,
    w: int,
    h: int,
    fps: int = OUTPUT_FPS,
    single_input: bool = True,
    face_boxes: list | None = None,
) -> str:
  """Single-frame scale-once smooth camera motion with face-safe smooth path reversal."""
  dur_s = max(0.5, float(hold_dur))
  tot_f = max(2, int(round(dur_s * fps)))
  p_on = f"min(1\\,on/{tot_f})"
  if cam_motion in ("SLOW_ZOOM_IN", "SLOW_ZOOM_OUT"):
    z_delta = min(0.36, max(0.12, dur_s * 0.015))
    is_in = (cam_motion == "SLOW_ZOOM_IN")
    u_a, u_b, p_turn, do_rev = _face_safe_zoom_bounds(face_boxes, w, h, z_delta, is_zoom_in=is_in)
    u_on = _build_camera_path_expr(p_on, u_a, u_b, p_turn, reverse=do_rev)
    z_expr = f"1.0+{z_delta:.4f}*({u_on})"
    up_w = (int(round(w * 2.5)) // 2) * 2
    up_h = (int(round(h * 2.5)) // 2) * 2
    d_val = tot_f if single_input else 1
    return (
        f"scale={up_w}:{up_h}:flags=fast_bilinear,"
        f"zoompan=z='{z_expr}':x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*0.38':d={d_val}:s={w}x{h}:fps={fps},setsar=1"
    )
  sign = -1.0 if cam_motion == "SLOW_ANGLE_LEFT" else 1.0
  arc_deg = min(11.0, max(6.0, dur_s * 0.95))
  arc_rad = math.radians(arc_deg)
  max_abs_rad = arc_rad * 0.62
  ss = 1.25
  cw_s = (int(round(w * ss)) // 2) * 2
  ch_s = (int(round(h * ss)) // 2) * 2
  pan_ratio = min(0.18, max(0.10, dur_s * 0.008))
  pan_half = (cw_s * pan_ratio) * 0.5
  cw_eff = cw_s + 2.0 * pan_half
  req_w = cw_eff * math.cos(max_abs_rad) + ch_s * math.sin(max_abs_rad)
  req_h = ch_s * math.cos(max_abs_rad) + cw_eff * math.sin(max_abs_rad)
  ov_sc = max(req_w / float(cw_s), req_h / float(ch_s)) + 0.025
  ov_w = (int(math.ceil(cw_s * ov_sc)) // 2) * 2 + 2
  ov_h = (int(math.ceil(ch_s * ov_sc)) // 2) * 2 + 2
  p_t = f"min(1\\,t/{dur_s:.3f})"
  u_lo, u_hi, p_turn, do_rev = _face_safe_arc_bounds(face_boxes, w, h, sign, arc_rad, pan_half, ov_w, ov_h, ss)
  u_t = _build_camera_path_expr(p_t, u_lo, u_hi, p_turn, reverse=do_rev)
  ang_expr = f"{sign * arc_rad:.5f}*(({u_t})-0.40)"
  pan_x = f"(iw-{cw_s})/2+{sign * pan_half:.2f}*(2*({u_t})-1)"
  loop_seg = f"loop=loop={tot_f - 1}:size=1:start=0,setpts=N/({fps}*TB)," if single_input else ""
  return (
      f"scale={ov_w}:{ov_h}:flags=lanczos,{loop_seg}"
      f"rotate=a='{ang_expr}':bilinear=1:ow=iw:oh=ih:c=black,"
      f"crop={cw_s}:{ch_s}:x='{pan_x}':y='(ih-{ch_s})/2',"
      f"scale={w}:{h}:flags=bilinear,setsar=1"
  )


def _build_gemini_camera_fx_3plane(
    cam_motion: str,
    hold_dur: float,
    w: int,
    h: int,
    fps: int = OUTPUT_FPS,
    face_boxes: list | None = None,
) -> tuple[str, str]:
  """Single-frame scale-once 3-plane parallax with phase-locked face-safe smooth path reversal."""
  dur_s = max(0.5, float(hold_dur))
  tot_f = max(2, int(round(dur_s * fps)))
  p_on = f"min(1\\,on/{tot_f})"
  p_t = f"min(1\\,t/{dur_s:.3f})"
  loop_seg = f"loop=loop={tot_f - 1}:size=1:start=0,setpts=N/({fps}*TB),"
  if cam_motion in ("SLOW_ZOOM_IN", "SLOW_ZOOM_OUT"):
    z_fg = min(0.40, max(0.14, dur_s * 0.0165))
    z_bg = z_fg * 0.65
    is_in = (cam_motion == "SLOW_ZOOM_IN")
    u_a, u_b, p_turn, do_rev = _face_safe_zoom_bounds(face_boxes, w, h, z_fg, is_zoom_in=is_in)
    u_on = _build_camera_path_expr(p_on, u_a, u_b, p_turn, reverse=do_rev)
    u_t = _build_camera_path_expr(p_t, u_a, u_b, p_turn, reverse=do_rev)
    bg_z = f"1.0+{z_bg:.4f}*({u_on})"
    fg_z = f"1.0+{z_fg:.4f}*({u_t})"
    up_w = (int(round(w * 2.5)) // 2) * 2
    up_h = (int(round(h * 2.5)) // 2) * 2
    ws = (int(round(w * 1.25)) // 2) * 2
    hs = (int(round(h * 1.25)) // 2) * 2
    bg_fx = (
        f"scale={up_w}:{up_h}:flags=fast_bilinear,"
        f"zoompan=z='{bg_z}':x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*0.38':d={tot_f}:s={w}x{h}:fps={fps},setsar=1"
    )
    fg_fx = (
        f"format=rgba,{loop_seg}"
        f"scale=w='max({ws}\\,round({ws}*({fg_z})))':h='max({hs}\\,round({hs}*({fg_z})))':eval=frame:flags=fast_bilinear,"
        f"crop={ws}:{hs}:(iw-{ws})/2:(ih-{hs})*0.38,"
        f"scale={w}:{h}:flags=bilinear,setsar=1"
    )
    return bg_fx, fg_fx
  sign = -1.0 if cam_motion == "SLOW_ANGLE_LEFT" else 1.0
  arc_deg = min(11.0, max(6.0, dur_s * 0.95))
  arc_rad = math.radians(arc_deg)
  max_abs_rad = arc_rad * 0.62
  ss = 1.25
  cw_s = (int(round(w * ss)) // 2) * 2
  ch_s = (int(round(h * ss)) // 2) * 2
  pan_ratio = min(0.18, max(0.10, dur_s * 0.008))
  pan_half = (cw_s * pan_ratio) * 0.5
  cw_eff = cw_s + 2.0 * pan_half
  req_w = cw_eff * math.cos(max_abs_rad) + ch_s * math.sin(max_abs_rad)
  req_h = ch_s * math.cos(max_abs_rad) + cw_eff * math.sin(max_abs_rad)
  ov_sc = max(req_w / float(cw_s), req_h / float(ch_s)) + 0.025
  ov_w = (int(math.ceil(cw_s * ov_sc)) // 2) * 2 + 2
  ov_h = (int(math.ceil(ch_s * ov_sc)) // 2) * 2 + 2
  u_lo, u_hi, p_turn, do_rev = _face_safe_arc_bounds(face_boxes, w, h, sign, arc_rad, pan_half, ov_w, ov_h, ss)
  u_t = _build_camera_path_expr(p_t, u_lo, u_hi, p_turn, reverse=do_rev)
  bg_ang = f"{sign * arc_rad * 0.68:.5f}*(({u_t})-0.40)"
  fg_ang = f"{sign * arc_rad:.5f}*(({u_t})-0.40)"
  bg_pan_x = f"(iw-{cw_s})/2+{sign * pan_half * 0.65:.2f}*(2*({u_t})-1)"
  fg_pan_x = f"(iw-{cw_s})/2+{sign * pan_half:.2f}*(2*({u_t})-1)"
  bg_fx = (
      f"scale={ov_w}:{ov_h}:flags=lanczos,{loop_seg}"
      f"rotate=a='{bg_ang}':bilinear=1:ow=iw:oh=ih:c=black,"
      f"crop={cw_s}:{ch_s}:x='{bg_pan_x}':y='(ih-{ch_s})/2',"
      f"scale={w}:{h}:flags=bilinear,setsar=1"
  )
  fg_fx = (
      f"format=rgba,scale={ov_w}:{ov_h}:flags=lanczos,{loop_seg}"
      f"rotate=a='{fg_ang}':bilinear=1:ow=iw:oh=ih:c=none,"
      f"crop={cw_s}:{ch_s}:x='{fg_pan_x}':y='(ih-{ch_s})/2',"
      f"scale={w}:{h}:flags=bilinear,setsar=1"
  )
  return bg_fx, fg_fx


def animate_beat_clip_ffmpeg(
    still_png: str,
    beat: dict,
    viewport: tuple[int, int, int, int],
    duration_sec: float,
    out_mp4: str,
    edition_slot: str = "MORNING",
    prev_end_still_png: str = "",
    opener_still_png: str = "",
    transition_style: str = "ZOOM_DISSOLVE",
    motion_idx: int = 0,
    prepared_deck: dict | None = None,
    ff_threads: int = 0,
    sfx_events_out: list[dict] | None = None,
) -> str:
  dur = max(0.5, float(duration_sec))
  vx1, vy1, vw, vh = viewport
  prep = prepared_deck if prepared_deck is not None else _prepare_beat_card_assets(still_png, beat, viewport, out_mp4, edition_slot)
  meta_ui = prep["meta_ui"]
  bg_clean_p = prep["bg_clean_p"]
  bg_clean_rgb = prep["bg_clean_rgb"]
  seed_deck = prep["seed_deck"]
  scroll_png = prep["scroll_png"]
  mask_png = prep["mask_png"]
  reveal_layers = prep["reveal_layers"]
  deck_stage_boxes = prep["deck_stage_boxes"]
  max_scroll = prep["max_scroll"]
  use_card_deck = prep["use_card_deck"]
  start_still = prep["start_still"]
  end_still = prep["end_still"]
  th_args = ["-threads", str(ff_threads)] if ff_threads > 0 else []
  enc_args = [
      *th_args, "-r", str(OUTPUT_FPS), "-video_track_timescale", "30000",
      "-c:v", "libx264", "-preset", "ultrafast", "-crf", "15", "-bf", "0", "-pix_fmt", "yuv420p",
  ]

  ui_fg_p_chk = meta_ui.get("ui_fg_png", "")
  will_split_25d = bool(
      bg_clean_p and os.path.isfile(bg_clean_p)
      and ui_fg_p_chk and os.path.isfile(ui_fg_p_chk)
      and beat.get("beat_id") not in ("beat_00_cold_open", "beat_00_intro")
      and dur >= 2.0
  )
  hold_entry_target = bg_clean_p if will_split_25d else start_still
  use_seg_opener = bool(opener_still_png and os.path.isfile(opener_still_png) and dur > 5.0)
  first_target = opener_still_png if use_seg_opener else hold_entry_target

  flip_dur, flip_mp4 = 0.0, ""
  if prev_end_still_png and os.path.isfile(prev_end_still_png) and dur > 1.2:
    _ts_u = str(transition_style).upper()
    _phys_tr = {
        "THERMAL_EMBER_BURN", "OPTICAL_IMPACT_REFRACT", "VOLUMETRIC_INK_BLOOM",
        "PRISM_FRACTURE_COLLAGE", "DIAGONAL_KINETIC_SLICE", "OPTICAL_CLARITY_SWEEP",
    }
    flip_frames = 6 if _ts_u == "SAME_STORY_DISSOLVE" else (12 if _ts_u in _phys_tr else 9)
    flip_dur = flip_frames / OUTPUT_FPS
    flip_dir = out_mp4 + "_flip_frames"
    build_transition_frames(prev_end_still_png, first_target, flip_dir, num_frames=flip_frames, style=transition_style)
    flip_mp4 = out_mp4 + "_flip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", str(OUTPUT_FPS), "-i", os.path.join(flip_dir, "flip_%03d.png"), *enc_args, flip_mp4],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

  opener_mp4, mid_flip_mp4 = "", ""
  opener_dur, mid_flip_dur = 0.0, 0.0
  if use_seg_opener:
    opener_dur = min(3.2, max(1.8, (dur - flip_dur) * 0.22))
    op_f = max(2, int(round(opener_dur * OUTPUT_FPS)))
    opener_dur = op_f / float(OUTPUT_FPS)
    opener_mp4 = out_mp4 + "_opener.mp4"
    op_fx = (
        f"loop=loop={op_f - 1}:size=1:start=0,setpts=N/({OUTPUT_FPS}*TB),"
        f"scale=w='trunc({CANVAS_W}*(1+0.014*t/{opener_dur:.3f})/2)*2':"
        f"h='trunc({CANVAS_H}*(1+0.014*t/{opener_dur:.3f})/2)*2':eval=frame,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})/2:(ih-{CANVAS_H})/2"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", str(OUTPUT_FPS), "-i", opener_still_png, "-vf", op_fx, *enc_args, opener_mp4],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    mid_frames = 8
    mid_flip_dur = mid_frames / OUTPUT_FPS
    mid_dir = out_mp4 + "_midflip_frames"
    build_transition_frames(opener_still_png, hold_entry_target, mid_dir, num_frames=mid_frames, style="SAME_STORY_DISSOLVE")
    mid_flip_mp4 = out_mp4 + "_midflip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", str(OUTPUT_FPS), "-i", os.path.join(mid_dir, "flip_%03d.png"), *enc_args, mid_flip_mp4],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

  hold_dur = max(0.4, dur - flip_dur - opener_dur - mid_flip_dur)
  tot_f_h = max(2, int(round(hold_dur * OUTPUT_FPS)))
  face_boxes_cam = meta_ui.get("face_boxes") or []
  p_hold_t = f"min(1\\,t/{hold_dur:.3f})"
  m_mode = 1 if beat.get("beat_id") == "beat_00_cold_open" else (motion_idx % 4)
  if m_mode == 0:
    u_a0, u_b0, pt0, rev0 = _face_safe_zoom_bounds(face_boxes_cam, CANVAS_W, CANVAS_H, 0.036, is_zoom_in=True)
    u_z0 = _build_camera_path_expr(p_hold_t, u_a0, u_b0, pt0, reverse=rev0)
    post_fx_raw = (
        f"scale=w='trunc({CANVAS_W}*(1.0+0.036*({u_z0}))/2)*2':"
        f"h='trunc({CANVAS_H}*(1.0+0.036*({u_z0}))/2)*2':eval=frame,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})/2:(ih-{CANVAS_H})/2"
    )
  elif m_mode == 1:
    u_a1, u_b1, pt1, rev1 = _face_safe_zoom_bounds(face_boxes_cam, CANVAS_W, CANVAS_H, 0.032, is_zoom_in=False)
    u_z1 = _build_camera_path_expr(p_hold_t, u_a1, u_b1, pt1, reverse=rev1)
    post_fx_raw = (
        f"scale=w='trunc({CANVAS_W}*(1.006+0.026*({u_z1}))/2)*2':"
        f"h='trunc({CANVAS_H}*(1.006+0.026*({u_z1}))/2)*2':eval=frame,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})/2:(ih-{CANVAS_H})/2"
    )
  elif m_mode == 2:
    u_lo2, u_hi2, pt2, rev2 = _face_safe_pan_drift_bounds(face_boxes_cam, CANVAS_W, 1112, 0.0, 32.0)
    u_d2 = _build_camera_path_expr(p_hold_t, u_lo2, u_hi2, pt2, reverse=rev2)
    post_fx_raw = f"scale=1112:1976,crop={CANVAS_W}:{CANVAS_H}:x='(iw-{CANVAS_W})*({u_d2})':y='(ih-{CANVAS_H})/2'"
  else:
    u_lo3, u_hi3, pt3, rev3 = _face_safe_pan_drift_bounds(face_boxes_cam, CANVAS_W, 1112, 32.0, 0.0)
    u_d3 = _build_camera_path_expr(p_hold_t, u_lo3, u_hi3, pt3, reverse=rev3)
    post_fx_raw = f"scale=1112:1976,crop={CANVAS_W}:{CANVAS_H}:x='(iw-{CANVAS_W})*(1-({u_d3}))':y='(ih-{CANVAS_H})/2'"

  bid_fx = str(beat.get("beat_id") or "")
  screen_fx_key = ""
  if bid_fx not in ("beat_00_cold_open", "beat_00_intro") and hold_dur >= 0.6:
    s_des_fx = meta_ui.get("screen_design") or {}
    hl_fx = str(beat.get("locked_title") or beat.get("screen_headline") or "")
    reg_fx_u = str(beat.get("region", "")).upper()
    ov_fx_p = str(s_des_fx.get("emoticon_preset") or "").strip().upper()
    if reg_fx_u == "BULLION":
      ov_fx_p = "BULLION_GOLD"
    elif reg_fx_u == "WEATHER" and not ov_fx_p.startswith("WEATHER_"):
      ov_fx_p = ""
    elif reg_fx_u == "MARKETS" and ov_fx_p not in ("PROFIT", "LOSS", "MONEY_IDEA", "BULL_BEAR_MARKET"):
      ov_fx_p = ""
    preset_fx, _ = classify_3d_situation(
        hl_fx, str(beat.get("category", "")), str(beat.get("narration") or ""),
        reg_fx_u, slot_u=str(edition_slot).upper(),
        override_preset=ov_fx_p,
    )
    _act_fest, _ = detect_active_indian_festival()
    _fest_fx_ov = ""
    if _act_fest and not is_festival_muted_for_beat(hl_fx, str(beat.get("narration") or ""), preset_key=preset_fx):
      _fest_fx_rings = {
          "NEW_YEAR": (
              "NY_MIDNIGHT_FIREWORKS_BARRAGE",
              "NY_CHAMPAGNE_CORK_SHOWER",
              "NY_2027_COUNTDOWN_DROP",
              "NY_DISCO_LASER_SWEEP",
              "NY_GOLDEN_SPARKLER_CURTAIN",
              "NY_MIDNIGHT_STARBURST_FLASH",
          ),
          "CHRISTMAS": ("CHAMPION_CONFETTI_CANNON", "COLD_WAVE_FROST", "FAIRY_LIGHT_TWINKLE"),
          "DIWALI": ("DIWALI_SPARKLER_SHOWER", "SCREEN_ON_FIRE", "GOLDEN_HOUR_SUNBEAM"),
          "DURGA_PUJA": ("ALTA_FESTIVE_GLOW", "SILK_RIBBON_DRAPE", "CHAMPION_CONFETTI_CANNON"),
          "HOLI": ("HOLI_COLOR_BURST", "SPRING_BREEZE_PETALS", "CHAMPION_CONFETTI_CANNON"),
          "EID": ("MIDNIGHT_STARGAZE_DRIFT", "FAIRY_LIGHT_TWINKLE", "GOLDEN_HOUR_SUNBEAM"),
          "SARASWATI_PUJA": ("GOLDEN_HOUR_SUNBEAM", "ALTA_FESTIVE_GLOW", "SPARKLE_GLOW"),
          "MAKAR_SANKRANTI": ("SPRING_BREEZE_PETALS", "GOLDEN_HOUR_SUNBEAM", "COASTAL_BREEZE_SPRAY"),
          "REPUBLIC_DAY": ("SUMMIT_FLAG_RIBBON", "CHAMPION_CONFETTI_CANNON", "PARLIAMENT_SPOTLIGHT"),
          "INDEPENDENCE_DAY": ("SUMMIT_FLAG_RIBBON", "CHAMPION_CONFETTI_CANNON", "HERO_PHOENIX_RISE"),
          "GANDHI_JAYANTI": ("SUMMIT_FLAG_RIBBON", "HERBAL_CALM_BREATHE", "GOLDEN_HOUR_SUNBEAM"),
      }
      _fx_ring = _fest_fx_rings.get(_act_fest, ("CHAMPION_CONFETTI_CANNON", "FAIRY_LIGHT_TWINKLE"))
      _fest_fx_ov = _fx_ring[abs(int(hashlib.md5(f"{bid_fx}:{hl_fx}".encode("utf-8")).hexdigest()[:8], 16)) % len(_fx_ring)]
    screen_fx_key = classify_screen_fx(
        hl_fx, str(beat.get("category", "")), str(beat.get("narration") or ""),
        str(beat.get("region", "")).upper(), slot_u=str(edition_slot).upper(),
        preset_key=preset_fx, override_fx=_fest_fx_ov,
    )
    post_fx_raw = get_screen_fx_ffmpeg_filter(screen_fx_key, hold_dur, post_fx_raw, CANVAS_W, CANVAS_H)

  cam_motion_req = str((meta_ui.get("screen_design") or {}).get("camera_motion") or "AUTO").strip().upper()
  is_non_intro_slide = bid_fx not in ("beat_00_cold_open", "beat_00_intro")
  use_gemini_cam = bool(is_non_intro_slide and cam_motion_req in _GEMINI_CAMERA_MOTIONS)
  if use_gemini_cam:
    post_fx_single = _build_gemini_camera_fx(cam_motion_req, hold_dur, CANVAS_W, CANVAS_H, fps=OUTPUT_FPS, single_input=True, face_boxes=face_boxes_cam)
    post_fx_multi = _build_gemini_camera_fx(cam_motion_req, hold_dur, CANVAS_W, CANVAS_H, fps=OUTPUT_FPS, single_input=False, face_boxes=face_boxes_cam)
  else:
    post_fx_single = f"loop=loop={tot_f_h - 1}:size=1:start=0,setpts=N/({OUTPUT_FPS}*TB),{post_fx_raw}"
    post_fx_multi = post_fx_raw

  # Save 2050 kinetic headline entrance frames (11 frames) directly as fast PNGs (eliminates extra qtrle ffmpeg pass!)
  ui_fg_p = meta_ui.get("ui_fg_png", "")
  use_split_25d = bool(
      bg_clean_p and os.path.isfile(bg_clean_p)
      and ui_fg_p and os.path.isfile(ui_fg_p)
      and beat.get("beat_id") not in ("beat_00_cold_open", "beat_00_intro")
      and hold_dur >= 1.2
  )
  fg_k_pat = ""
  fg_cut_t = 0.0
  if use_split_25d:
    fg_im = Image.open(ui_fg_p).convert("RGBA")
    req_kin = str((meta_ui.get("screen_design") or {}).get("text_anim_style") or "AUTO").strip().upper()
    kin_style = req_kin if (req_kin and req_kin != "AUTO") else pick_2050_text_anim_style(seed_deck + motion_idx * 17)
    n_k_frames = 11
    fg_cut_t = (n_k_frames - 0.5) / float(OUTPUT_FPS)
    fg_k_dir = out_mp4 + "_fgkin"
    os.makedirs(fg_k_dir, exist_ok=True)
    for kfi in range(n_k_frames):
      kp = (kfi + 1) / float(n_k_frames)
      render_2050_kinetic_fg_frame(fg_im, kp, style=kin_style).save(
          os.path.join(fg_k_dir, f"k_{kfi:03d}.png"), compress_level=1
      )
    fg_k_pat = os.path.join(fg_k_dir, "k_%03d.png")

  # Content-matched voice-turn-synced Card-Deck schedule
  deck_starts: list[float] = []
  if use_card_deck and len(reveal_layers) >= 1:
    n_deck_u = len(reveal_layers)
    slot_d_u = hold_dur / float(n_deck_u)
    pref_shift = flip_dur + opener_dur + mid_flip_dur
    turns_raw_u = [tr for tr in (beat.get("dialogue_turns") or []) if "start_sec_in_beat" in tr]
    t_starts_u = [max(0.0, float(tr["start_sec_in_beat"]) - pref_shift) for tr in turns_raw_u]
    t_toks_u = [
        {w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", str(tr.get("line") or ""))}
        for tr in turns_raw_u
    ]
    b_items_u = list(beat.get("briefing_items") or [])
    if n_deck_u >= 2 and len(t_starts_u) >= 2:
      deck_starts = [0.0]
      last_matched_ti = 0
      for d_i in range(1, n_deck_u):
        is_widget_stage = (d_i == n_deck_u - 1 and d_i >= len(b_items_u))
        if is_widget_stage:
          cand_st = max(deck_starts[-1] + 1.20, min(hold_dur - 1.80, hold_dur * 0.68))
        else:
          item_txt = str(b_items_u[d_i][1]) if d_i < len(b_items_u) else ""
          it_toks = {w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", item_txt)} - {
              "the", "and", "for", "with", "near", "from", "into", "this", "that", "today", "chasing",
          }
          best_ti, best_ov = -1, 0
          for ti_c in range(last_matched_ti + 1, len(t_toks_u)):
            ov_c = len(it_toks & t_toks_u[ti_c])
            if ov_c > best_ov:
              best_ov, best_ti = ov_c, ti_c
          if best_ti >= 0 and best_ov >= 1:
            last_matched_ti = best_ti
            raw_st = t_starts_u[best_ti]
          else:
            t_idx_m = min(len(t_starts_u) - 1, max(last_matched_ti + 1, int(round(d_i * (len(t_starts_u) / float(n_deck_u))))))
            last_matched_ti = t_idx_m
            raw_st = t_starts_u[t_idx_m]
          cand_st = max(deck_starts[-1] + 1.00, min(hold_dur - 0.95 * (n_deck_u - d_i), raw_st))
        deck_starts.append(cand_st)
    else:
      deck_starts = [d_i * slot_d_u for d_i in range(n_deck_u)]

  # Plan 3D Overlays BEFORE encoding hold_mp4 so single-window overlays stream in ONE pass (0 qtrle disk I/O, 0 2nd encode!)
  bid_cur = str(beat.get("beat_id") or "")
  prefix_dur = flip_dur + opener_dur + mid_flip_dur
  fest_key, _ = detect_active_indian_festival()
  ov_fps = 24
  ov_plan: dict | None = None
  if (
      bid_cur not in ("beat_00_cold_open", "beat_00_intro")
      and bg_clean_rgb is not None
      and (dur - prefix_dur) >= 0.8
  ):
    slot_u = str(edition_slot).upper()
    reg_u = str(beat.get("region", "")).upper()
    hl_s = str(beat.get("locked_title") or beat.get("screen_headline") or "")
    narr_s = str(beat.get("narration") or "")
    s_des = meta_ui.get("screen_design") or {}
    face_boxes_ov = meta_ui.get("face_boxes") or []

    ov_3d_p = str(s_des.get("emoticon_preset") or "").strip().upper()
    if reg_u == "BULLION":
      ov_3d_p = "BULLION_GOLD"
    elif reg_u == "WEATHER" and not ov_3d_p.startswith("WEATHER_"):
      ov_3d_p = ""
    elif reg_u == "MARKETS" and ov_3d_p not in ("PROFIT", "LOSS", "MONEY_IDEA", "BULL_BEAR_MARKET"):
      ov_3d_p = ""
    is_outro_b = (bid_cur == "beat_99_outro")
    if fest_key and is_outro_b and not is_festival_muted_for_beat(hl_s, narr_s, preset_key=ov_3d_p):
      ov_3d_p = "HERO_TRIUMPH"
    preset_key, _ = classify_3d_situation(
        hl_s, str(beat.get("category", "")), narr_s, reg_u,
        slot_u=slot_u, override_preset=ov_3d_p,
    )
    v_layout_ov = meta_ui.get("vision_layout") or {}
    focal_objs_ov = meta_ui.get("focal_object_boxes") or []
    want_3d_icon = (dur - prefix_dur) >= 0.8
    want_festival = bool(fest_key)

    seed_3d = int(hashlib.md5(f"{bid_cur}:{hl_s}".encode("utf-8")).hexdigest()[:8], 16)
    arr_style = str(s_des.get("arrow_style") or "").upper() or pick_arrow_style_for_situation(preset_key, slot_u=slot_u, seed=seed_3d)
    arr_col = parse_hex_rgb(str(s_des.get("arrow_color_hex") or "#FFD64E"), (255, 214, 78))

    arrow_geom = None
    arrow_start_s, arrow_end_s = 0.0, 0.0
    turns_b = beat.get("dialogue_turns") or []
    kin_lvl_chk = str(s_des.get("kinetic_level") or "MAX_10X").upper()
    arr_anchor_u = str(s_des.get("_arrow_target_anchor", s_des.get("arrow_target_anchor", "")) or "").strip().upper()
    has_widget_stage = bool(use_card_deck and deck_stage_boxes and len(deck_stage_boxes) >= 2 and (beat.get("visual_stats") or beat.get("weather_grid")))
    allow_arrow = (
        (not is_outro_b)
        and has_widget_stage
        and (kin_lvl_chk != "SERENE")
        and (preset_key != "TRAGEDY_SOLEMN")
        and (arr_anchor_u not in ("NONE", ""))
    )
    arr_forb_ov = list(meta_ui.get("forbidden_boxes") or []) + list(focal_objs_ov)

    if allow_arrow:
      n_st = len(deck_stage_boxes)
      target_st_i = n_st - 1
      st_s_loc = deck_starts[target_st_i] if target_st_i < len(deck_starts) else (target_st_i * (hold_dur / float(max(1, n_st))))
      st_e_loc = deck_starts[target_st_i + 1] if (target_st_i + 1) < len(deck_starts) else hold_dur
      arrow_start_s = prefix_dur + st_s_loc + 0.35
      arrow_end_s = min(dur - 0.35, arrow_start_s + 2.8, prefix_dur + st_e_loc - 0.30)
      t_box = deck_stage_boxes[target_st_i]
      arr_up = (t_box[1] < 540)
      arrow_geom = build_arrow_geometry(
          t_box, point_up=arr_up, face_boxes=face_boxes_ov, style=arr_style, color_rgb=arr_col,
          forbidden_boxes=arr_forb_ov,
      )

    ic_span_s = min(18.0, max(3.5, hold_dur * 0.86))
    ic_start_s = max(prefix_dur + 0.05, min(max(0.10, dur - 0.75), max(0.25, prefix_dur + 0.25)))
    trig_w_ov = str(s_des.get("_icon_trigger_word", s_des.get("icon_trigger_word", "")) or "").strip().lower()
    if trig_w_ov and len(trig_w_ov) >= 3 and turns_b:
      for tr_ic in turns_b:
        if trig_w_ov in str(tr_ic.get("line") or "").lower() and "start_sec_in_beat" in tr_ic:
          cand_ic_s = max(prefix_dur + 0.25, float(tr_ic["start_sec_in_beat"]) - 0.15)
          if cand_ic_s < dur - 1.5:
            ic_start_s = cand_ic_s
          break
    ic_end_s = min(dur - 0.15, ic_start_s + ic_span_s)
    fest_start_s = prefix_dur + 0.25
    fest_end_s = min(dur - 0.25, fest_start_s + (min(10.0, hold_dur - 0.4) if is_outro_b else min(13.0, max(5.5, hold_dur * 0.78))))
    fx_spec_cur = SCREEN_FX_CATALOG.get(screen_fx_key) if screen_fx_key else None
    base_fx_d = float(fx_spec_cur[4]) if fx_spec_cur else 2.8
    sfx_start_s = prefix_dur + 0.05
    sfx_end_s = min(dur - 0.25, sfx_start_s + min(5.4, max(base_fx_d, hold_dur * 0.48)))
    want_screen_fx = bool(fx_spec_cur and sfx_end_s > sfx_start_s + 0.6)

    active_windows = []
    if want_screen_fx:
      active_windows.append((sfx_start_s, sfx_end_s))
    if want_3d_icon and ic_end_s > ic_start_s + 0.35:
      active_windows.append((ic_start_s, ic_end_s))
    else:
      want_3d_icon = False
    if want_festival:
      if fest_end_s <= fest_start_s:
        fest_end_s = max(dur, fest_start_s + 0.8)
      active_windows.append((fest_start_s, fest_end_s))
    if arrow_geom and arrow_end_s > arrow_start_s + 0.6:
      active_windows.append((arrow_start_s, arrow_end_s))
    else:
      arrow_geom = None

    base_forb_ov = list(meta_ui.get("forbidden_boxes") or [])
    active_slab_windows: list[tuple[float, float, tuple[int, int, int, int]]] = []
    if use_card_deck and deck_stage_boxes:
      n_st_w = len(deck_stage_boxes)
      for d_i, sb in enumerate(deck_stage_boxes):
        st_s_w = prefix_dur + (deck_starts[d_i] if d_i < len(deck_starts) else d_i * (hold_dur / float(max(1, n_st_w))))
        st_e_w = prefix_dur + (deck_starts[d_i + 1] if (d_i + 1) < len(deck_starts) else hold_dur)
        active_slab_windows.append((st_s_w - 0.15, st_e_w + 0.15, sb))

    if active_windows:
      sorted_w = sorted(active_windows, key=lambda w: w[0])
      merged_windows: list[list[float]] = [[sorted_w[0][0], sorted_w[0][1]]]
      for ws_i, we_i in sorted_w[1:]:
        if ws_i <= merged_windows[-1][1] + 1.5:
          merged_windows[-1][1] = max(merged_windows[-1][1], we_i)
        else:
          merged_windows.append([ws_i, we_i])

      still_rgb = Image.open(still_png).convert("RGB")
      diff_arr = np.max(np.abs(np.asarray(still_rgb, dtype=np.int16) - np.asarray(bg_clean_rgb, dtype=np.int16)), axis=2)
      ui_mask_im = Image.fromarray((diff_arr > 18).astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3))
      if os.path.isfile(scroll_png) and beat.get("beat_id") == "beat_99_outro":
        sc_a = Image.open(scroll_png).convert("RGBA").crop((0, 0, vw, vh)).getchannel("A").point(lambda p: 255 if p > 64 else 0)
        ui_mask_im.paste(sc_a, (vx1, vy1), sc_a)
      base_keep_L = ImageChops.invert(ui_mask_im)

      # Pre-bake face_duck_L ONCE per beat (avoids repeating a 2MP ImageChops scan on every overlay frame)
      if face_boxes_ov:
        face_duck_L = Image.new("L", (CANVAS_W, CANVAS_H), 255)
        fd_d = ImageDraw.Draw(face_duck_L)
        for (fx1, fy1, fx2, fy2) in face_boxes_ov:
          if (fx2 - fx1) < 72 or (fy2 - fy1) < 72:
            continue
          fd_d.ellipse(
              [max(0, int(fx1) - 18), max(0, int(fy1) - 22), min(CANVAS_W, int(fx2) + 18), min(CANVAS_H, int(fy2) + 18)],
              fill=36,
          )
        base_keep_L = ImageChops.darker(base_keep_L, face_duck_L.filter(ImageFilter.GaussianBlur(14)))

      stage_keep_windows: list[tuple[float, float, Image.Image]] = []
      if use_card_deck and reveal_layers:
        n_d_m = len(reveal_layers)
        slot_d_m = hold_dur / float(max(1, n_d_m))
        for dm_i, lp_m in enumerate(reveal_layers):
          if os.path.isfile(lp_m):
            la = Image.open(lp_m).convert("RGBA").getchannel("A").point(lambda p: 0 if p > 36 else 255)
            d_s_m = deck_starts[dm_i] if dm_i < len(deck_starts) else (dm_i * slot_d_m)
            d_e_m = deck_starts[dm_i + 1] if (dm_i + 1) < len(deck_starts) else hold_dur
            stage_keep_windows.append((
                prefix_dur + d_s_m - 0.15,
                prefix_dur + d_e_m + 0.15,
                ImageChops.darker(base_keep_L, la),
            ))

      screen_chrome_forb = [(0, 0, CANVAS_W, 176), (0, 1440, CANVAS_W, CANVAS_H)]
      measured_layer_boxes: list[tuple[int, int, int, int]] = []
      if meta_ui.get("top_text_box"):
        measured_layer_boxes.append(meta_ui["top_text_box"])
      if meta_ui.get("bottom_text_box") and is_outro_b:
        measured_layer_boxes.append(meta_ui["bottom_text_box"])

      all_forb = list(meta_ui.get("forbidden_boxes") or []) + list(deck_stage_boxes) + measured_layer_boxes + list(focal_objs_ov) + screen_chrome_forb
      icon_forb = list(all_forb)
      if is_outro_b:
        all_forb.append((vx1 - 12, vy1 - 14, vx1 + vw + 12, vy1 + vh + 14))
        icon_forb.append((vx1 - 12, vy1 - 14, vx1 + vw + 12, vy1 + vh + 14))
      kin_lvl = str(s_des.get("kinetic_level") or "MAX_10X").upper()
      mot_ov = str(s_des.get("motion_choreography") or "AUTO").upper()
      _map_allowed_presets = {
          "TRAVEL_DISRUPT", "TRAVEL_ESCAPE", "WEATHER_COLD", "WEATHER_RAIN",
          "WEATHER_HOT", "MARITIME_CRISIS", "BORDER_MILITARY",
      }
      if mot_ov == "STEP3_MAP_ZOOM_PIN_GO" and preset_key not in _map_allowed_presets:
        mot_ov = "AUTO"
      if mot_ov == "STEP2_DROP_AND_REVEAL" and (
          slot_u == "PINK_BULLETIN" or preset_key in ("BEAUTY_GLOW", "FASHION_STYLE", "FOOD_CULINARY", "HERBAL_REMEDY", "SELFIE_CAMERA")
      ):
        mot_ov = "AUTO"
      assets_3d = build_preset_3d_assets(
          preset_key, bg_clean_rgb, icon_forb, seed=seed_3d,
          face_boxes=face_boxes_ov, kinetic_level=kin_lvl,
          vision_layout=v_layout_ov, motion_override=mot_ov,
      ) if want_3d_icon else None
      strict_min_forb = list(meta_ui.get("forbidden_boxes") or []) + measured_layer_boxes + screen_chrome_forb
      if want_3d_icon and (not assets_3d or not assets_3d.get("anchor")):
        assets_3d = build_preset_3d_assets(
            preset_key, bg_clean_rgb, strict_min_forb, seed=seed_3d + 7,
            face_boxes=face_boxes_ov, kinetic_level=kin_lvl,
            vision_layout=v_layout_ov, motion_override="AUTO",
        )
      if want_3d_icon and (not assets_3d or not assets_3d.get("anchor")):
        assets_3d = build_preset_3d_assets(
            preset_key, bg_clean_rgb, strict_min_forb, seed=seed_3d + 13,
            face_boxes=[], kinetic_level=kin_lvl,
            vision_layout={}, motion_override="AUTO",
        )
      if want_3d_icon and (not assets_3d or not assets_3d.get("anchor")):
        assets_3d = build_preset_3d_assets(
            preset_key, bg_clean_rgb, screen_chrome_forb, seed=seed_3d + 29,
            face_boxes=[], kinetic_level=kin_lvl,
            vision_layout={}, motion_override="AUTO",
        )
        if assets_3d and not assets_3d.get("anchor"):
          aw_fb = int(assets_3d.get("w", 260) or 260)
          assets_3d["anchor"] = (CANVAS_W - aw_fb - 44, 560) if (seed_3d % 2 == 0) else (44, 560)

      fest_forb = list(meta_ui.get("forbidden_boxes") or []) + list(deck_stage_boxes) + measured_layer_boxes + screen_chrome_forb
      if is_outro_b:
        fest_forb.append((vx1 - 12, vy1 - 14, vx1 + vw + 12, vy1 + vh + 14))
      if assets_3d and assets_3d.get("anchor"):
        ax0, ay0 = assets_3d["anchor"]
        fest_forb.append((ax0 - 8, ay0 - 8, ax0 + assets_3d.get("w", 280) + 8, ay0 + assets_3d.get("h", 220) + 8))
      fest_scene = build_festival_3d_scene(
          fest_key, bg_clean_rgb, fest_forb, face_boxes=face_boxes_ov,
          seed=seed_3d, max_objects=3,
          vision_layout=v_layout_ov,
      ) if want_festival else None
      if fest_scene and not (fest_scene.get("objects") or fest_scene.get("sky_runner")):
        fest_scene = None

      if sfx_events_out is not None:
        beat_abs_start = float(beat.get("start_sec", 0.0))
        if flip_dur > 0.0:
          for ev_t, ev_k, ev_v in get_transition_sfx_events(transition_style, beat_abs_start):
            sfx_events_out.append({"at_sec": ev_t, "sfx_key": ev_k, "vol": ev_v, "beat_id": bid_cur})
        if mid_flip_dur > 0.0:
          for ev_t, ev_k, ev_v in get_transition_sfx_events("SAME_STORY_DISSOLVE", beat_abs_start + flip_dur + opener_dur):
            sfx_events_out.append({"at_sec": ev_t, "sfx_key": ev_k, "vol": ev_v, "beat_id": bid_cur})
        if want_screen_fx and screen_fx_key:
          sf_dur_sfx = min(5.0, max(1.0, sfx_end_s - sfx_start_s))
          for ev_t, ev_k, ev_v in get_screen_fx_sfx_events(screen_fx_key, beat_abs_start + sfx_start_s, sf_dur_sfx):
            sfx_events_out.append({"at_sec": ev_t, "sfx_key": ev_k, "vol": ev_v, "beat_id": bid_cur})
          if hold_dur >= 8.0:
            mid_sfx_t = beat_abs_start + flip_dur + opener_dur + mid_flip_dur + max(2.6, hold_dur * 0.50)
            for ev_t, ev_k, ev_v in get_screen_fx_sfx_events(screen_fx_key, mid_sfx_t, 2.2)[:1]:
              sfx_events_out.append({"at_sec": ev_t, "sfx_key": ev_k, "vol": round(ev_v * 0.82, 3), "beat_id": bid_cur})
        if assets_3d and assets_3d.get("anchor"):
          for ev_t, ev_k, ev_v in get_preset_action_sfx_events(
              preset_key, str(assets_3d.get("choreography") or ""), beat_abs_start + ic_start_s, ic_end_s - ic_start_s
          ):
            sfx_events_out.append({"at_sec": ev_t, "sfx_key": ev_k, "vol": ev_v, "beat_id": bid_cur})
        if fest_scene and (fest_scene.get("sky_runner") or fest_scene.get("objects")):
          for ev_t, ev_k, ev_v in get_festival_action_sfx_events(
              fest_key, beat_abs_start + fest_start_s, fest_end_s - fest_start_s
          ):
            sfx_events_out.append({"at_sec": ev_t, "sfx_key": ev_k, "vol": ev_v, "beat_id": bid_cur})

      beat_rms_env: list[float] = []
      beat_audio_p = os.path.join("build", "audio_beats", f"{bid_cur}.mp3")
      if os.path.isfile(beat_audio_p):
        try:
          raw_a = subprocess.check_output(
              ["ffmpeg", "-v", "error", "-i", beat_audio_p, "-ac", "1", "-ar", "8000", "-f", "s16le", "-"]
          )
          a_samps = np.frombuffer(raw_a, dtype=np.int16).astype(np.float32)
          spf_ov = max(1, 8000 // ov_fps)
          n_env = max(1, len(a_samps) // spf_ov)
          chunks_a = a_samps[: n_env * spf_ov].reshape(n_env, spf_ov)
          rms_v = np.sqrt(np.mean(chunks_a ** 2, axis=1) + 1e-6)
          pk_v = float(np.percentile(rms_v, 95)) if len(rms_v) else 1.0
          beat_rms_env = np.clip(rms_v / max(300.0, pk_v), 0.0, 1.0).tolist()
        except Exception:
          beat_rms_env = []

      telem_box = deck_stage_boxes[-1] if deck_stage_boxes else meta_ui.get("bottom_text_box")
      telem_kind = (
          reg_u if reg_u in ("MARKETS", "BULLION", "WEATHER")
          else ("SPORTS" if reg_u == "SPORTS_OTT"
                else ("OTT" if reg_u in ("OTT", "ANIME")
                      else (preset_key if preset_key in ("PROFIT", "LOSS") else "")))
      )
      ov_plan = {
          "merged_windows": merged_windows,
          "preset_key": preset_key,
          "arr_style": arr_style,
          "assets_3d": assets_3d,
          "fest_scene": fest_scene,
          "arrow_geom": arrow_geom,
          "want_screen_fx": want_screen_fx,
          "sfx_start_s": sfx_start_s,
          "sfx_end_s": sfx_end_s,
          "fest_start_s": fest_start_s,
          "fest_end_s": fest_end_s,
          "ic_start_s": ic_start_s,
          "ic_end_s": ic_end_s,
          "arrow_start_s": arrow_start_s,
          "arrow_end_s": arrow_end_s,
          "seed_3d": seed_3d,
          "base_forb_ov": base_forb_ov,
          "screen_chrome_forb": screen_chrome_forb,
          "active_slab_windows": active_slab_windows,
          "face_boxes_ov": face_boxes_ov,
          "is_outro_b": is_outro_b,
          "base_keep_L": base_keep_L,
          "stage_keep_windows": stage_keep_windows,
          "beat_rms_env": beat_rms_env,
          "telem_box": telem_box,
          "telem_kind": telem_kind,
          "want_telemetry": bool(telem_box and telem_kind),
      }

  def _render_ov_frame_bytes(cur_t: float) -> bytes:
    op = ov_plan
    ov_fr = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    drew_icons = False
    e_idx = int(cur_t * ov_fps)
    rms_e = op["beat_rms_env"]
    v_eng = rms_e[e_idx] if (rms_e and 0 <= e_idx < len(rms_e)) else 0.35
    if op["want_screen_fx"] and op["sfx_start_s"] <= cur_t <= op["sfx_end_s"]:
      sf_cycle = min(5.0, max(1.5, op["sfx_end_s"] - op["sfx_start_s"]))
      sf_t = ((cur_t - op["sfx_start_s"]) % sf_cycle) / sf_cycle
      a_sf = min(1.0, (cur_t - op["sfx_start_s"]) / 0.22, (op["sfx_end_s"] - cur_t) / 0.32)
      apply_screen_fx_on_frame(
          ov_fr, screen_fx_key, sf_t,
          alpha_01=max(0.0, a_sf), voice_energy=v_eng,
          seed=op["seed_3d"], apply_pixel_warp=False,
      )
    cur_forb_ov = op["base_forb_ov"] + op["screen_chrome_forb"] + [sb for (sw_s, sw_e, sb) in op["active_slab_windows"] if sw_s <= cur_t <= sw_e]
    if op["is_outro_b"]:
      cur_forb_ov.append((vx1 - 14, vy1 - 16, vx1 + vw + 14, vy1 + vh + 16))
    a3d = op["assets_3d"]
    fsc = op["fest_scene"]
    if a3d:
      a3d["forbidden_boxes"] = cur_forb_ov
      a3d["face_boxes"] = op["face_boxes_ov"]
    if fsc:
      fsc["forbidden_boxes"] = cur_forb_ov
      fsc["face_boxes"] = op["face_boxes_ov"]
    if fsc and op["fest_start_s"] <= cur_t <= op["fest_end_s"]:
      ft_n = (cur_t - op["fest_start_s"]) / max(0.1, op["fest_end_s"] - op["fest_start_s"])
      a_fe = min(1.0, (cur_t - op["fest_start_s"]) / 0.28, (op["fest_end_s"] - cur_t) / 0.35)
      composite_festival_3d_on_frame(ov_fr, fsc, ft_n, alpha_01=max(0.0, a_fe), voice_energy=v_eng)
      drew_icons = True
    if a3d and op["ic_start_s"] <= cur_t <= op["ic_end_s"]:
      ic_cycle = min(6.0, max(1.8, op["ic_end_s"] - op["ic_start_s"]))
      it_n = ((cur_t - op["ic_start_s"]) % ic_cycle) / ic_cycle
      a_ic = min(1.0, (cur_t - op["ic_start_s"]) / 0.18, (op["ic_end_s"] - cur_t) / 0.25)
      composite_3d_preset_on_frame(ov_fr, a3d, it_n, alpha_01=max(0.0, a_ic), voice_energy=v_eng)
      if op["want_telemetry"]:
        draw_animated_micro_telemetry(
            ov_fr, op["telem_kind"],
            it_n, op["telem_box"], alpha_01=max(0.0, a_ic), voice_energy=v_eng,
            forbidden_boxes=cur_forb_ov, face_boxes=op["face_boxes_ov"],
        )
      drew_icons = True
    if drew_icons:
      active_keep_L = op["base_keep_L"]
      for (sk_s, sk_e, sk_m) in op["stage_keep_windows"]:
        if sk_s <= cur_t <= sk_e:
          active_keep_L = sk_m if active_keep_L is op["base_keep_L"] else ImageChops.darker(active_keep_L, sk_m)
      ov_fr.putalpha(ImageChops.multiply(ov_fr.getchannel("A"), active_keep_L))
    if op["arrow_geom"] and op["arrow_start_s"] <= cur_t <= op["arrow_end_s"]:
      at_n = (cur_t - op["arrow_start_s"]) / max(0.1, op["arrow_end_s"] - op["arrow_start_s"])
      a_ar = min(1.0, (cur_t - op["arrow_start_s"]) / 0.18, (op["arrow_end_s"] - cur_t) / 0.26)
      draw_animated_vector_arrow(ov_fr, op["arrow_geom"], at_n, alpha_01=max(0.0, a_ar))
    return ov_fr.tobytes()

  has_prefix = bool(flip_mp4 or opener_mp4)
  hold_mp4 = out_mp4 + "_hold.mp4" if has_prefix else out_mp4
  live_stream_ov = bool(
      use_split_25d
      and max_scroll <= 0
      and ov_plan is not None
      and len(ov_plan["merged_windows"]) == 1
      and ov_plan["merged_windows"][0][0] >= prefix_dur - 0.01
  )

  if max_scroll > 0:
    t0 = min(1.4, hold_dur * 0.22)
    t1 = max(t0 + 0.4, hold_dur - min(1.1, hold_dur * 0.18))
    span = max(0.25, t1 - t0)
    y_expr = f"if(lt(t\\,{t0:.3f})\\,0\\,if(gt(t\\,{t1:.3f})\\,{max_scroll}\\,{max_scroll}*(t-{t0:.3f})/{span:.3f}))"
    fc = (
        f"[1:v]format=rgba,crop=w={vw}:h={vh}:x=0:y='{y_expr}',split[tw_rgb][tw_a];"
        f"[tw_a]alphaextract,format=gray[a_src];"
        f"[2:v]format=gray[a_mask];"
        f"[a_src][a_mask]blend=all_mode=multiply[a_fade];"
        f"[tw_rgb][a_fade]alphamerge[txt_win];"
        f"[0:v][txt_win]overlay=x={vx1}:y={vy1}:shortest=1[v_txt];"
        f"[v_txt]{post_fx_multi}[v_out]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", still_png,
            "-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", scroll_png,
            "-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", mask_png,
            "-filter_complex", fc, "-map", "[v_out]",
            *enc_args, hold_mp4,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
  elif use_split_25d:
    bg_inp_p = meta_ui.get("bg_inpaint_png", "")
    subj_cut_p = meta_ui.get("subj_cutout_png", "")
    use_3plane = bool(bg_inp_p and os.path.isfile(bg_inp_p) and subj_cut_p and os.path.isfile(subj_cut_p))
    loop_hold = f"loop=loop={tot_f_h - 1}:size=1:start=0,setpts=N/({OUTPUT_FPS}*TB),"

    if use_3plane:
      s_des_3p = meta_ui.get("screen_design") or {}
      kl_3p = str(s_des_3p.get("kinetic_level") or "MAX_10X").upper()
      amp_3p = 0.30 if kl_3p == "SERENE" else (0.68 if kl_3p == "DYNAMIC" else 1.00)
      rot_a = 0.0095 * amp_3p
      sway_x = round(9.0 * amp_3p, 2)
      breathe_y = round(13.0 * amp_3p, 2)
      float_y = round(3.5 * amp_3p, 2)
      pan_ltr = (motion_idx % 2 == 0)
      u_lo_3p, u_hi_3p, pt_3p, rev_3p = _face_safe_pan_drift_bounds(
          face_boxes_cam, CANVAS_W, 1176, (22.0 if pan_ltr else 64.0), (64.0 if pan_ltr else 22.0)
      )
      u_3p = _build_camera_path_expr(p_hold_t, u_lo_3p, u_hi_3p, pt_3p, reverse=rev_3p)
      bg_x_e = (
          f"max(0\\,min(iw-{CANVAS_W}\\,16+16*({u_3p})-4*sin(t*0.95)))"
          if pan_ltr
          else f"max(0\\,min(iw-{CANVAS_W}\\,32-16*({u_3p})+4*sin(t*0.95)))"
      )
      fg_x_e = (
          f"max(0\\,min(iw-{CANVAS_W}\\,22+42*({u_3p})+{sway_x:.2f}*sin(t*1.15)))"
          if pan_ltr
          else f"max(0\\,min(iw-{CANVAS_W}\\,64-42*({u_3p})-{sway_x:.2f}*sin(t*1.15)))"
      )
      fg_y_e = f"max(0\\,min(ih-{CANVAS_H}\\,(ih-{CANVAS_H})/2+{breathe_y:.2f}*sin(t*1.65)+{float_y:.2f}*cos(t*0.85)))"
      bg_fx_3p = f"scale=1124:1998:flags=lanczos,{loop_hold}crop={CANVAS_W}:{CANVAS_H}:x='{bg_x_e}':y='(ih-{CANVAS_H})/2'"
      fg_fx_3p = (
          f"format=rgba,scale=1176:2090:flags=lanczos,{loop_hold}"
          f"rotate=a='{rot_a:.4f}*sin(t*1.30+0.4)':c=none:ow=iw:oh=ih,"
          f"crop={CANVAS_W}:{CANVAS_H}:x='{fg_x_e}':y='{fg_y_e}'"
      )
      if use_gemini_cam:
        bg_fx_3p, fg_fx_3p = _build_gemini_camera_fx_3plane(
            cam_motion_req, hold_dur, CANVAS_W, CANVAS_H, fps=OUTPUT_FPS, face_boxes=face_boxes_cam
        )
      cmd_25d = [
          "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
          "-framerate", str(OUTPUT_FPS), "-i", bg_inp_p,
          "-framerate", str(OUTPUT_FPS), "-i", subj_cut_p,
          "-framerate", str(OUTPUT_FPS), "-i", fg_k_pat,
          "-framerate", str(OUTPUT_FPS), "-i", ui_fg_p,
      ]
      fc_parts = [
          f"[0:v]{bg_fx_3p}[v_bg0];",
          f"[1:v]{fg_fx_3p}[v_subj];",
          f"[v_bg0][v_subj]overlay=x=0:y=0:shortest=1[v_bg];",
          f"[2:v]format=rgba[fg_in];",
          f"[3:v]format=rgba[fg_hold];",
          f"[v_bg][fg_in]overlay=x=0:y=0:eof_action=pass:enable='lt(t,{fg_cut_t:.3f})'[v_fg1];",
          f"[v_fg1][fg_hold]overlay=x=0:y=0:eof_action=repeat:enable='gte(t,{fg_cut_t:.3f})'[v_fg2];",
      ]
      base_inp = 4
    else:
      cmd_25d = [
          "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
          "-framerate", str(OUTPUT_FPS), "-i", bg_clean_p,
          "-framerate", str(OUTPUT_FPS), "-i", fg_k_pat,
          "-framerate", str(OUTPUT_FPS), "-i", ui_fg_p,
      ]
      fc_parts = [
          f"[0:v]{post_fx_single}[v_bg];",
          f"[1:v]format=rgba[fg_in];",
          f"[2:v]format=rgba[fg_hold];",
          f"[v_bg][fg_in]overlay=x=0:y=0:eof_action=pass:enable='lt(t,{fg_cut_t:.3f})'[v_fg1];",
          f"[v_fg1][fg_hold]overlay=x=0:y=0:eof_action=repeat:enable='gte(t,{fg_cut_t:.3f})'[v_fg2];",
      ]
      base_inp = 3
    cur_v = "[v_fg2]"
    next_inp = base_inp

    if use_card_deck and len(reveal_layers) >= 1:
      n_deck = len(reveal_layers)
      slot_d = hold_dur / float(n_deck)
      fd = min(0.22, max(0.12, slot_d * 0.14))
      for lp in reveal_layers:
        cmd_25d.extend(["-framerate", str(OUTPUT_FPS), "-i", lp])
      for d_i in range(n_deck):
        inp_idx = next_inp
        next_inp += 1
        s_t = max(0.0, deck_starts[d_i] + (0.03 if d_i > 0 else 0.0))
        e_t = hold_dur if d_i == n_deck - 1 else max(s_t + 0.25, min(hold_dur, deck_starts[d_i + 1] - 0.03))
        n_win_f = max(2, int(math.ceil((e_t - s_t) * OUTPUT_FPS)) + 2)
        f_chain = (
            f"[{inp_idx}:v]format=rgba,loop=loop={n_win_f - 1}:size=1:start=0,"
            f"setpts=N/({OUTPUT_FPS}*TB)+{s_t:.3f}/TB,fade=t=in:st={s_t:.3f}:d={fd:.3f}:alpha=1"
        )
        if d_i < n_deck - 1:
          f_out_st = max(s_t + 0.05, e_t - fd)
          f_chain += f",fade=t=out:st={f_out_st:.3f}:d={fd:.3f}:alpha=1"
        slide_mode = (seed_deck + d_i) % 2
        if slide_mode == 0:
          x_e = "0"
          y_e = f"if(lt(t-{s_t:.3f}\\,{fd:.3f})\\,44*(1-(t-{s_t:.3f})/{fd:.3f})*(1-(t-{s_t:.3f})/{fd:.3f})\\,0)"
        else:
          x_e = f"if(lt(t-{s_t:.3f}\\,{fd:.3f})\\,52*(1-(t-{s_t:.3f})/{fd:.3f})*(1-(t-{s_t:.3f})/{fd:.3f})\\,0)"
          y_e = "0"
        nxt_v = f"[vd{inp_idx}]"
        fc_parts.append(
            f"{f_chain}[dl{inp_idx}];"
            f"{cur_v}[dl{inp_idx}]overlay=x='{x_e}':y='{y_e}':eof_action=pass:enable='between(t,{s_t:.3f},{e_t:.3f})'{nxt_v};"
        )
        cur_v = nxt_v
    elif os.path.isfile(scroll_png) and beat.get("beat_id") == "beat_99_outro":
      cmd_25d.extend(["-framerate", str(OUTPUT_FPS), "-i", scroll_png])
      out_fade_f = int(round(0.60 * OUTPUT_FPS))
      fc_parts.append(
          f"[{next_inp}:v]format=rgba,crop=w={vw}:h={vh}:x=0:y=0,"
          f"loop=loop={out_fade_f}:size=1:start=0,setpts=N/({OUTPUT_FPS}*TB),"
          f"fade=t=in:st=0.22:d=0.30:alpha=1[out_s];"
          f"{cur_v}[out_s]overlay=x={vx1}:y={vy1}:eof_action=repeat[v_out_s];"
      )
      cur_v = "[v_out_s]"
      next_inp += 1

    if live_stream_ov:
      w_s, w_e = ov_plan["merged_windows"][0]
      local_ws = max(0.0, w_s - prefix_dur)
      local_we = min(hold_dur, w_e - prefix_dur)
      n_ov_frames = max(2, int(math.ceil((local_we - local_ws) * ov_fps)))
      cmd_25d.extend([
          "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{CANVAS_W}x{CANVAS_H}",
          "-pix_fmt", "rgba", "-r", str(ov_fps), "-i", "-",
      ])
      fc_parts.append(
          f"[{next_inp}:v]fps={OUTPUT_FPS},setpts=PTS+{local_ws:.3f}/TB,format=rgba[ov_live];"
          f"{cur_v}[ov_live]overlay=x=0:y=0:eof_action=pass:enable='between(t,{local_ws:.3f},{local_we:.3f})'[v_out]"
      )
      cmd_25d.extend(["-filter_complex", "".join(fc_parts), "-map", "[v_out]", *enc_args, hold_mp4])
      print(
          f"     [Step 4B | Single-Pass 3D Stream] {bid_cur}: "
          f"{n_ov_frames} frames @ {ov_fps}fps ({w_s:.1f}s..{w_e:.1f}s | "
          f"icon={ov_plan['preset_key'] if ov_plan['assets_3d'] else 'OFF'}, "
          f"fest={fest_key if ov_plan['fest_scene'] else 'OFF'}, "
          f"arrow={ov_plan['arr_style'] if ov_plan['arrow_geom'] else 'OFF'})...",
          flush=True,
      )
      err_log_p = out_mp4 + "_fferr.log"
      with open(err_log_p, "wb") as err_f:
        p_live = subprocess.Popen(cmd_25d, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_f)
        try:
          for fi in range(n_ov_frames):
            cur_t = w_s + (fi / float(ov_fps))
            try:
              p_live.stdin.write(_render_ov_frame_bytes(cur_t))
            except (BrokenPipeError, OSError):
              break
            if fi == 0 or (fi + 1) % 60 == 0 or (fi + 1) == n_ov_frames:
              print(f"       -> frame {fi + 1}/{n_ov_frames} ({int(100 * (fi + 1) / n_ov_frames)}%)...", flush=True)
        finally:
          try:
            p_live.stdin.close()
          except Exception:
            pass
          p_live.wait()
      if p_live.returncode != 0:
        err_txt = open(err_log_p, "r", encoding="utf-8", errors="ignore").read().strip() if os.path.isfile(err_log_p) else ""
        _safe_remove_file(err_log_p)
        raise RuntimeError(f"FFmpeg single-pass 3D render failed for {bid_cur}: {err_txt[:240]}")
      _safe_remove_file(err_log_p)
    else:
      fc_parts.append(f"{cur_v}null[v_out]")
      cmd_25d.extend(["-filter_complex", "".join(fc_parts), "-map", "[v_out]", *enc_args, hold_mp4])
      subprocess.run(cmd_25d, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
  else:
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(OUTPUT_FPS),
            "-i", start_still, "-vf", post_fx_single,
            *enc_args, hold_mp4,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

  if has_prefix:
    pair_list = out_mp4 + "_pair.txt"
    with open(pair_list, "w", encoding="utf-8") as pf:
      for part_mp4 in (flip_mp4, opener_mp4, mid_flip_mp4, hold_mp4):
        if part_mp4 and os.path.isfile(part_mp4):
          pf.write(f"file '{os.path.abspath(part_mp4).replace(chr(92), '/')}'\n")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", pair_list, "-c", "copy", out_mp4],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

  # Fallback post-mux ONLY for rare beats with 2+ disjoint overlay windows or max_scroll > 0
  if ov_plan is not None and (not live_stream_ov) and os.path.isfile(out_mp4):
    merged_windows = ov_plan["merged_windows"]
    ov_clips: list[tuple[str, float, float]] = []
    for w_idx, (w_s, w_e) in enumerate(merged_windows):
      ov_mov = f"{out_mp4}_3dov_{w_idx}.mov"
      n_ov_frames = max(2, int(round((w_e - w_s) * ov_fps)))
      print(
          f"     [Step 4B | 3D Overlay {w_idx + 1}/{len(merged_windows)}] {bid_cur}: "
          f"{n_ov_frames} frames @ {ov_fps}fps ({w_s:.1f}s..{w_e:.1f}s)...",
          flush=True,
      )
      err_log_ov = f"{out_mp4}_ov_{w_idx}.log"
      with open(err_log_ov, "wb") as err_of:
        p_ov = subprocess.Popen(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *th_args,
                "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{CANVAS_W}x{CANVAS_H}",
                "-pix_fmt", "rgba", "-r", str(ov_fps), "-i", "-",
                "-c:v", "qtrle", "-pix_fmt", "argb", ov_mov,
            ],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_of,
        )
        pipe_failed = False
        try:
          for fi in range(n_ov_frames):
            cur_t = w_s + (fi / float(ov_fps))
            try:
              p_ov.stdin.write(_render_ov_frame_bytes(cur_t))
            except (BrokenPipeError, OSError):
              pipe_failed = True
              break
        finally:
          try:
            p_ov.stdin.close()
          except Exception:
            pass
          p_ov.wait()
      if pipe_failed or p_ov.returncode != 0:
        _safe_remove_file(ov_mov)
      elif os.path.isfile(ov_mov) and os.path.getsize(ov_mov) > 500:
        ov_clips.append((ov_mov, w_s, w_e))
      _safe_remove_file(err_log_ov)

    if ov_clips:
      tmp_ic_mp4 = out_mp4 + "_with_icon.mp4"
      mux_cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", out_mp4]
      fc_ov = []
      cur_v_ov = "[0:v]"
      for oi, (omov, ows, owe) in enumerate(ov_clips, start=1):
        mux_cmd.extend(["-i", omov])
        nxt_v_ov = "[v_ic]" if oi == len(ov_clips) else f"[v_ic{oi}]"
        fc_ov.append(
            f"[{oi}:v]fps={OUTPUT_FPS},setpts=PTS+{ows:.3f}/TB,format=rgba[ov_a{oi}];"
            f"{cur_v_ov}[ov_a{oi}]overlay=x=0:y=0:eof_action=pass:enable='between(t,{ows:.3f},{owe:.3f})'{nxt_v_ov}"
        )
        cur_v_ov = nxt_v_ov
      mux_cmd.extend(["-filter_complex", ";".join(fc_ov), "-map", "[v_ic]", *enc_args, tmp_ic_mp4])
      mux_res = subprocess.run(mux_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
      if mux_res.returncode != 0:
        err_m = mux_res.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg 3D overlay mux failed for {bid_cur}: {err_m[:220]}")
      _safe_replace_file(tmp_ic_mp4, out_mp4)
      for omov, _, _ in ov_clips:
        _safe_remove_file(omov)
  return end_still


def run_newsroom_render():
  if not os.path.isfile(TIMELINE_JSON):
    raise FileNotFoundError(f"Missing {TIMELINE_JSON}. Run step3_generate_audio.py first.")

  with open(TIMELINE_JSON, "r", encoding="utf-8") as f:
    timeline = json.load(f)

  slot_raw = (timeline.get("edition_slot") or "MORNING").upper()
  print(f"Step 4A: Generating modern full-bleed 1080x1920 frames for {slot_raw}...", flush=True)
  frame_map, viewport_map, ordered_intro_bgs, ordered_intro_labels, ordered_intro_headlines, ordered_intro_highlights, ordered_intro_regions, ordered_intro_designs = generate_all_frames(timeline)

  clips_dir = os.path.abspath(BEAT_CLIPS_DIR)
  resume_clips = os.environ.get("RESUME_STEP4_CLIPS", "").strip().lower() in ("1", "true", "yes")
  if not resume_clips:
    _safe_rmtree(clips_dir)
  os.makedirs(clips_dir, exist_ok=True)

  transition_cycle = (
      "OPTICAL_IMPACT_REFRACT",
      "PRISM_FRACTURE_COLLAGE",
      "DIAGONAL_KINETIC_SLICE",
      "VOLUMETRIC_INK_BLOOM",
      "OPTICAL_CLARITY_SWEEP",
      "WHIP_ZOOM_BLUR",
      "DIAGONAL_GLASS_BLADE",
      "PRISM_LIGHT_LEAK",
      "FOCUS_DEFOCUS_MORPH",
  )

  def _pick_smart_2050_transition(beat_d: dict, idx_i: int, req_style: str) -> str:
    if req_style and req_style != "AUTO":
      return req_style
    reg_t = str(beat_d.get("region") or "").upper()
    blob_t = f"{beat_d.get('screen_headline', '')} {beat_d.get('category', '')} {str(beat_d.get('narration', ''))[:180]}".lower()
    if re.search(r"\b(fire|blaze|blast|explosion|burn|burning|missile|airstrike|war\b|arson|protest|riot|clash)\b", blob_t):
      return "THERMAL_EMBER_BURN"
    if reg_t in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL", "SELFIE", "BULLION", "MARKETS"):
      return "OPTICAL_CLARITY_SWEEP" if (idx_i % 2 == 0) else "PRISM_FRACTURE_COLLAGE"
    if reg_t in ("FASHION", "TRAVEL", "WOMEN_WINS"):
      return "PRISM_FRACTURE_COLLAGE" if (idx_i % 2 == 0) else "OPTICAL_CLARITY_SWEEP"
    if reg_t in ("ASTROLOGY", "REMEDY", "WEATHER", "OTT", "ANIME", "OWLS_BOX"):
      return "VOLUMETRIC_INK_BLOOM" if (idx_i % 2 == 0) else "PRISM_LIGHT_LEAK"
    if reg_t in ("SPORTS_OTT", "LADIES_GYM") or re.search(r"\b(scam|hack|court|verdict|arrest|ban|crash|strike|six|century|goal)\b", blob_t):
      return "OPTICAL_IMPACT_REFRACT" if (idx_i % 2 == 0) else "DIAGONAL_KINETIC_SLICE"
    return transition_cycle[idx_i % len(transition_cycle)]
  from concurrent.futures import ThreadPoolExecutor, as_completed

  beats_list = timeline["beats"]
  n_cpus = os.cpu_count() or 4
  step4_workers = max(1, int(os.environ.get("STEP4_WORKERS") or min(3, max(1, n_cpus // 2))))
  ff_threads = max(2, n_cpus // step4_workers)
  print(
      f"Step 4B: Animating {len(beats_list)} full-bleed 30fps clips "
      f"(parallel workers={step4_workers}, ffmpeg threads/job={ff_threads})...",
      flush=True,
  )

  # Phase 1 (~1s): Pre-build Card-Deck layers & start/end stills sequentially so every clip knows its exact prev_end_still
  jobs: list[dict] = []
  clip_paths: list[str] = [""] * len(beats_list)
  prev_end_still = ""
  prev_story_rk = None
  import threading as _th_4b
  floating_icon_sfx_log: list[dict] = []
  _sfx_log_lock = _th_4b.Lock()

  running_vid_frames = 0
  for idx, b in enumerate(beats_list):
    bid = b["beat_id"]
    still_png = frame_map[bid]
    opener_png = os.path.join(CARDS_DIR, f"{bid}_opener.png")
    clip_mp4 = os.path.join(clips_dir, f"{bid}.mp4")
    clip_paths[idx] = clip_mp4
    # Frame-accurate cumulative sync against master_voiceover end_sec (prevents 10+ sec drift on long reels!)
    end_sec_b = float(b.get("end_sec") or 0.0)
    if end_sec_b > 0.0:
      target_end_f = max(running_vid_frames + int(round(0.5 * OUTPUT_FPS)), int(round(end_sec_b * OUTPUT_FPS)))
      b["_exact_render_dur"] = (target_end_f - running_vid_frames) / float(OUTPUT_FPS)
      running_vid_frames = target_end_f
    else:
      exact_f_fb = max(int(round(0.5 * OUTPUT_FPS)), int(round(float(b.get("duration_sec", 2.0)) * OUTPUT_FPS)))
      b["_exact_render_dur"] = exact_f_fb / float(OUTPUT_FPS)
      running_vid_frames += exact_f_fb

    if resume_clips and os.path.isfile(clip_mp4) and os.path.getsize(clip_mp4) > 25000 and not os.path.isfile(clip_mp4 + "_with_icon.mp4"):
      print(f"[Step 4B | Clip {idx + 1}/{len(beats_list)}] RESUME: reusing finished {bid}.mp4", flush=True)
      prev_story_rk = int(b.get("story_rank", -99))
      end_cand = clip_mp4 + "_end.png"
      prev_end_still = "" if bid == "beat_00_intro" else (end_cand if os.path.isfile(end_cand) else still_png)
      continue

    if bid == "beat_00_intro" and ordered_intro_bgs:
      jobs.append({"kind": "intro", "idx": idx, "b": b, "bid": bid, "still_png": still_png, "clip_mp4": clip_mp4})
      prev_end_still = ""
      prev_story_rk = int(b.get("story_rank", 0))
      continue

    vp = viewport_map.get(bid, (56, 820, 968, 560))
    cur_rk = int(b.get("story_rank", -99))
    same_story_slide = (prev_story_rk is not None and cur_rk == prev_story_rk and cur_rk > 0)
    req_tr = str(((_FRAME_META_BY_PNG.get(still_png) or {}).get("screen_design") or {}).get("transition_style") or "AUTO").strip().upper()
    t_style = "SAME_STORY_DISSOLVE" if same_story_slide else _pick_smart_2050_transition(b, idx, req_tr)
    prev_story_rk = cur_rk
    # Action-synced icon & festival SFX timestamps are exported directly by animate_beat_clip_ffmpeg

    prep_deck = _prepare_beat_card_assets(still_png, b, vp, clip_mp4, edition_slot=slot_raw)
    jobs.append({
        "kind": "beat",
        "idx": idx,
        "b": b,
        "bid": bid,
        "still_png": still_png,
        "opener_png": opener_png if os.path.isfile(opener_png) else "",
        "clip_mp4": clip_mp4,
        "vp": vp,
        "t_style": t_style,
        "prev_end_still": prev_end_still,
        "prep_deck": prep_deck,
    })
    prev_end_still = prep_deck["end_still"]

  def _run_clip_job(job: dict):
    t_clip = time.perf_counter()
    idx_j, b_j, bid_j, still_j, clip_j = job["idx"], job["b"], job["bid"], job["still_png"], job["clip_mp4"]
    if job["kind"] == "intro":
      from pathlib import Path
      from intro_stack_animator import render_stacked_intro_clip

      s1_preview = ""
      if idx_j + 1 < len(beats_list):
        b1_id = beats_list[idx_j + 1]["beat_id"]
        b1_op = os.path.join(CARDS_DIR, f"{b1_id}_opener.png")
        b1_png = frame_map.get(b1_id, "")
        b1_bg = (_FRAME_META_BY_PNG.get(b1_png) or {}).get("bg_clean_png", "")
        s1_preview = b1_op if os.path.isfile(b1_op) else (b1_bg if (b1_bg and os.path.isfile(b1_bg)) else b1_png)

      stage_cy = 845 if slot_raw in ("PINK_BULLETIN", "OWLS_BOX") else 865
      intro_audio_p = os.path.join("build", "audio_beats", "beat_00_intro.mp3")
      intro_turns = b_j.get("dialogue_turns") or []
      turn_drop_times = [
          float(t.get("start_sec_in_beat", t.get("sfx_pocket_sec_in_beat", 0.0)))
          for t in intro_turns
          if ("start_sec_in_beat" in t or "sfx_pocket_sec_in_beat" in t)
      ]
      if turn_drop_times:
        turn_drop_times[0] = 0.0
      stack_kwargs = dict(
          base_bg_png=Path(still_j),
          ordered_story_images=[Path(p) for p in ordered_intro_bgs],
          duration_sec=float(b_j.get("_exact_render_dur", b_j["duration_sec"])),
          out_mp4=Path(clip_j),
          section_labels=ordered_intro_labels,
          intro_narration=str(b_j.get("narration", "")),
          intro_audio_path=(Path(intro_audio_p) if os.path.isfile(intro_audio_p) else None),
          word_timings=timeline.get("intro_word_timings") or None,
          story1_detail_preview_png=(Path(s1_preview) if s1_preview else None),
          edition_slot=slot_raw,
          stage_center_y=stage_cy,
          card_w=1040,
          card_h=1460,
          reverse_stack=False,
          seed=int(hashlib.md5(str(timeline.get("edition_id", "daily")).encode("utf-8")).hexdigest()[:8], 16),
          fps=OUTPUT_FPS,
      )
      sig_params = inspect.signature(render_stacked_intro_clip).parameters
      if "headline_titles" in sig_params:
        stack_kwargs["headline_titles"] = ordered_intro_headlines
      if "headline_highlights" in sig_params:
        stack_kwargs["headline_highlights"] = ordered_intro_highlights
      if "explicit_drop_times" in sig_params and turn_drop_times:
        stack_kwargs["explicit_drop_times"] = turn_drop_times
      if "show_red_headlines_banner" in sig_params:
        stack_kwargs["show_red_headlines_banner"] = True
      if "section_regions" in sig_params:
        stack_kwargs["section_regions"] = ordered_intro_regions
      if "scene_designs" in sig_params:
        stack_kwargs["scene_designs"] = ordered_intro_designs

      print(
          f"[Step 4B | Clip {idx_j + 1}/{len(beats_list)}] Animating Headlines Mini-Reel intro "
          f"({len(ordered_intro_bgs)} forward slabs, {b_j['duration_sec']:.2f}s)...",
          flush=True,
      )
      _, drop_times = render_stacked_intro_clip(**stack_kwargs)
      with open(os.path.join("build", "intro_drop_times.json"), "w", encoding="utf-8") as dtf:
        json.dump(drop_times, dtf)
      print(
          f"[Step 4B | Clip {idx_j + 1}/{len(beats_list)}] OK: {bid_j} stacked intro ({len(drop_times)} drops) "
          f"rendered in {time.perf_counter() - t_clip:.1f}s",
          flush=True,
      )
      return

    print(f"[Step 4B | Clip {idx_j + 1}/{len(beats_list)}] Animating {bid_j} ({b_j['duration_sec']:.2f}s, fx={job['t_style']})...", flush=True)
    local_sfx_evs: list[dict] = []
    animate_beat_clip_ffmpeg(
        still_j,
        b_j,
        job["vp"],
        float(b_j.get("_exact_render_dur", b_j["duration_sec"])),
        clip_j,
        edition_slot=slot_raw,
        prev_end_still_png=job["prev_end_still"],
        opener_still_png=job["opener_png"],
        transition_style=job["t_style"],
        motion_idx=idx_j,
        prepared_deck=job["prep_deck"],
        ff_threads=ff_threads,
        sfx_events_out=local_sfx_evs,
    )
    if local_sfx_evs:
      with _sfx_log_lock:
        floating_icon_sfx_log.extend(local_sfx_evs)
    print(f"[Step 4B | Clip {idx_j + 1}/{len(beats_list)}] OK: {bid_j} rendered in {time.perf_counter() - t_clip:.1f}s", flush=True)

  # Phase 2: Render clips concurrently across workers (100% deterministic output order!)
  if step4_workers > 1 and len(jobs) > 1:
    with ThreadPoolExecutor(max_workers=step4_workers) as clip_pool:
      futs = [clip_pool.submit(_run_clip_job, j) for j in jobs]
      for fut in as_completed(futs):
        fut.result()
  else:
    for j in jobs:
      _run_clip_job(j)

  floating_icon_sfx_log.sort(key=lambda e: float(e.get("at_sec", 0.0)))
  with open(os.path.join("build", "floating_icon_sfx.json"), "w", encoding="utf-8") as isf:
    json.dump(floating_icon_sfx_log, isf, indent=2)
  print(f"[Step 4C] Stitching {len(clip_paths)} full-bleed clips -> {RAW_STUDIO_MP4}...", flush=True)
  concat_list = os.path.join("build", "concat_studio.txt")
  with open(concat_list, "w", encoding="utf-8") as cf:
    for clip_mp4 in clip_paths:
      cf.write(f"file '{clip_mp4.replace(chr(92), '/')}'\n")

  subprocess.run(
      ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list, "-c", "copy", os.path.abspath(RAW_STUDIO_MP4)],
      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
  )
  print(f"\nModern full-bleed raw render saved to: {RAW_STUDIO_MP4}", flush=True)


if __name__ == "__main__":
  run_newsroom_render()