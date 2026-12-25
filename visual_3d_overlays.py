from datetime import datetime, timedelta, timezone
import hashlib
import math
import os
import random
import re
import threading
from typing import Optional
from urllib.parse import quote

_IST = timezone(timedelta(hours=5, minutes=30))

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
import requests

try:
  import cv2
  CV2_AVAILABLE = True
except Exception:
  cv2 = None
  CV2_AVAILABLE = False

try:
  import mediapipe as mp
  MEDIAPIPE_AVAILABLE = True
except Exception:
  mp = None
  MEDIAPIPE_AVAILABLE = False

try:
  from ultralytics import YOLO
  YOLO_AVAILABLE = True
except Exception:
  YOLO = None
  YOLO_AVAILABLE = False

try:
  from opensimplex import OpenSimplex
  OPENSIMPLEX_AVAILABLE = True
except Exception:
  OpenSimplex = None
  OPENSIMPLEX_AVAILABLE = False

try:
  import pymunk
  PYMUNK_AVAILABLE = True
except Exception:
  pymunk = None
  PYMUNK_AVAILABLE = False

try:
  from rembg import new_session as rembg_new_session, remove as rembg_remove
  REMBG_AVAILABLE = True
except Exception:
  rembg_new_session = None
  rembg_remove = None
  REMBG_AVAILABLE = False

_SIMPLEX_CACHE: dict[int, object] = {}
_REMBG_SESSION = None
_REMBG_INIT_DONE = False
_REMBG_LOCK = threading.Lock()


def organic_noise_1d(seed: int, x: float) -> float:
  """Smooth organic Simplex noise in [-1.0, 1.0] (falls back cleanly to multi-harmonic sine if opensimplex absent)."""
  s_int = int(seed) & 0xFFFF
  if OPENSIMPLEX_AVAILABLE and OpenSimplex is not None:
    gen = _SIMPLEX_CACHE.get(s_int)
    if gen is None:
      gen = OpenSimplex(seed=s_int)
      if len(_SIMPLEX_CACHE) < 128:
        _SIMPLEX_CACHE[s_int] = gen
    return float(gen.noise2(float(x), 0.37))
  return 0.62 * math.sin(x * 1.15 + s_int * 0.13) + 0.38 * math.cos(x * 2.41 + s_int * 0.29)


def _simulate_pymunk_cliff_fall(
    start_x: float,
    start_y: float,
    t_dir: int,
    floor_y: float,
    n_samples: int = 36,
) -> list[tuple[float, float, float]]:
  """Pre-computes a real 2D rigid-body tumble & floor bounce using pymunk (<1ms); returns [(x, y, deg), ...]."""
  if not PYMUNK_AVAILABLE or pymunk is None:
    return []
  try:
    space = pymunk.Space()
    space.gravity = (0.0, 1650.0)
    floor = pymunk.Segment(space.static_body, (-200.0, floor_y), (CANVAS_W + 200.0, floor_y), 4.0)
    floor.elasticity = 0.52
    floor.friction = 0.45
    space.add(floor)

    mass, radius = 1.0, 56.0
    body = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0, radius))
    body.position = (float(start_x), float(start_y))
    body.velocity = (float(t_dir * 230.0), -85.0)
    body.angular_velocity = float(t_dir * 7.5)
    shape = pymunk.Circle(body, radius)
    shape.elasticity = 0.56
    shape.friction = 0.35
    space.add(body, shape)

    pts: list[tuple[float, float, float]] = []
    dt = 1.15 / float(max(1, n_samples))
    for _ in range(n_samples):
      pts.append((float(body.position.x), float(body.position.y), float(math.degrees(body.angle))))
      space.step(dt)
    return pts
  except Exception:
    return []


_MATTE_MEM_CACHE: dict[str, "np.ndarray"] = {}


def extract_subject_parallax_layers(
    bg_clean_rgb: Image.Image,
    face_boxes: list[tuple[int, int, int, int]],
    out_bg_inpaint_png: str,
    out_fg_cutout_png: str,
    cache_key: str = "",
) -> tuple[bool, str, str]:
  """
  Splits portrait frames into an inpainted background + crisp foreground cutout for halo-free 3-plane parallax.
  Caches the ONNX alpha matte per unique source artwork so multi-slide stories run rembg ONLY ONCE (~3x faster).
  """
  global _REMBG_SESSION, _REMBG_INIT_DONE
  if not (REMBG_AVAILABLE and CV2_AVAILABLE and face_boxes and rembg_remove is not None):
    return False, "", ""
  if os.path.isfile(out_bg_inpaint_png) and os.path.isfile(out_fg_cutout_png):
    return True, out_bg_inpaint_png, out_fg_cutout_png

  with _REMBG_LOCK:
    if not _REMBG_INIT_DONE:
      _REMBG_INIT_DONE = True
      if rembg_new_session is not None:
        for m_name in ("isnet-general-use", "u2netp"):
          try:
            _REMBG_SESSION = rembg_new_session(m_name)
            print(f"     [Step 4 | 3-Plane Parallax] Loaded rembg model '{m_name}'.", flush=True)
            break
          except Exception:
            continue

  try:
    w, h = bg_clean_rgb.size
    mw, mh = 384, 682  # ~2x faster CPU ONNX matting than 540x960 with identical feathered shoulder/hair edges
    small_rgb = bg_clean_rgb.resize((mw, mh), Image.Resampling.BILINEAR)
    alpha_small = _MATTE_MEM_CACHE.get(cache_key) if cache_key else None

    if alpha_small is None:
      cut_small = rembg_remove(small_rgb, session=_REMBG_SESSION) if _REMBG_SESSION is not None else rembg_remove(small_rgb)
      if cut_small.mode != "RGBA":
        cut_small = cut_small.convert("RGBA")
      alpha_small = np.asarray(cut_small.getchannel("A"), dtype=np.uint8)
      if cache_key:
        _MATTE_MEM_CACHE[cache_key] = alpha_small

    fg_ratio = float(np.mean(alpha_small > 128))
    if not (0.10 <= fg_ratio <= 0.76):
      return False, "", ""

    alpha_full = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha_full = cv2.GaussianBlur(alpha_full, (3, 3), 0.7)

    fg_rgba = bg_clean_rgb.convert("RGBA")
    fg_rgba.putalpha(Image.fromarray(alpha_full))
    fg_rgba.save(out_fg_cutout_png)

    bg_bgr_sm = cv2.cvtColor(np.asarray(small_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    mask_dil = cv2.dilate((alpha_small > 72).astype(np.uint8) * 255, np.ones((15, 15), np.uint8), iterations=1)
    inp_sm = cv2.inpaint(bg_bgr_sm, mask_dil, 6, cv2.INPAINT_TELEA)
    inp_sm = cv2.GaussianBlur(inp_sm, (5, 5), 0.9)
    inp_full = cv2.cvtColor(cv2.resize(inp_sm, (w, h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    blend_m = cv2.GaussianBlur(cv2.resize(mask_dil, (w, h), interpolation=cv2.INTER_LINEAR), (21, 21), 0) / 255.0
    bg_orig_np = np.asarray(bg_clean_rgb, dtype=np.float32)
    bg_clean_out = np.clip(
        bg_orig_np * (1.0 - blend_m[:, :, None]) + inp_full.astype(np.float32) * blend_m[:, :, None], 0, 255
    ).astype(np.uint8)
    Image.fromarray(bg_clean_out).save(out_bg_inpaint_png)
    return True, out_bg_inpaint_png, out_fg_cutout_png
  except Exception:
    return False, "", ""


def draw_animated_micro_telemetry(
    frame_rgba: Image.Image,
    kind: str,
    t_norm: float,
    anchor_box: tuple[int, int, int, int],
    alpha_01: float = 1.0,
    voice_energy: float = 0.0,
) -> None:
  """Draws sleek 24fps audio-reactive micro-telemetry (live market sparkline / radial OTT glow) along active data cards."""
  if alpha_01 <= 0.04 or not anchor_box:
    return
  x1, y1, x2, y2 = anchor_box
  k_u = str(kind or "").upper()
  if k_u in ("MARKETS", "BULLION", "PROFIT", "LOSS"):
    w_s, h_s = min(220, max(120, (x2 - x1) // 3)), 46
    ox, oy = min(CANVAS_W - w_s - 56, x2 - w_s - 12), max(220, y1 - h_s - 8)
    col = (255, 78, 108) if k_u == "LOSS" else ((255, 214, 68) if k_u == "BULLION" else (64, 245, 152))
    tile = Image.new("RGBA", (w_s, h_s), (0, 0, 0, 0))
    td = ImageDraw.Draw(tile)
    td.rounded_rectangle([0, 0, w_s - 1, h_s - 1], radius=12, fill=(10, 18, 34, int(155 * alpha_01)), outline=(*col, int(140 * alpha_01)), width=1)
    n_pts = 18
    draw_n = max(2, int(round(n_pts * min(1.0, t_norm / 0.55))))
    pts = []
    for i in range(draw_n):
      u = i / float(n_pts - 1)
      trend = (0.75 - 0.55 * u) if k_u == "LOSS" else (0.72 - 0.45 * u)
      if k_u == "LOSS":
        trend = 0.25 + 0.55 * u
      n_jit = 0.14 * organic_noise_1d(901 if k_u == "LOSS" else 707, u * 5.2 + t_norm * 1.4)
      px = 12 + int((w_s - 24) * u)
      py = max(8, min(h_s - 8, int(h_s * (trend + n_jit))))
      pts.append((px, py))
    if len(pts) >= 2:
      td.line(pts, fill=(*col, int(235 * alpha_01)), width=3, joint="curve")
      lx, ly = pts[-1]
      pr = 4 + int(3 * voice_energy)
      td.ellipse([lx - pr - 2, ly - pr - 2, lx + pr + 2, ly + pr + 2], fill=(*col, int(110 * alpha_01)))
      td.ellipse([lx - 3, ly - 3, lx + 3, ly + 3], fill=(255, 255, 248, int(245 * alpha_01)))
    _paste_with_alpha(frame_rgba, tile, ox, oy, 1.0)

CANVAS_W = 1080
CANVAS_H = 1920

ICONS_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icons_3d")
MODELS_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "models")
_ICON_MEM_CACHE: dict[tuple[str, int], Image.Image] = {}
_FAILED_ICON_KEYS: set[str] = set()
_ICON_LOCK = threading.Lock()
_LOCAL_DETECT_CACHE: dict[str, tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]] = {}
_FACE_CASCADES: list = []
_MP_FACE_DETECTOR = None
_MP_MODE: str = ""
_YOLO_POSE_MODEL = None
_YOLO_OBJ_MODEL = None
_DETECTORS_INIT_DONE: dict[str, bool] = {}
_HTTP = requests.Session()

# COCO object classes treated as hero focal props (kept clear of 3D emoticons & festival icons)
_YOLO_FOCAL_PROP_CLASSES = {
    2, 4, 5, 6, 8, 14, 15, 16, 24, 26, 28, 32, 38, 39, 40, 41,
    45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 58, 63, 67, 73, 74,
}

# Verified Microsoft Fluent 3D Emoji paths: key -> (Folder Name, file_slug, has_default_skin_subdir)
FLUENT_3D_CATALOG: dict[str, tuple[str, str, bool]] = {
    # Expressive 3D Faces
    "face_grimace": ("Grimacing face", "grimacing_face", False),
    "face_money": ("Money-mouth face", "money-mouth_face", False),
    "face_cool": ("Smiling face with sunglasses", "smiling_face_with_sunglasses", False),
    "face_star": ("Star-struck", "star-struck", False),
    "face_angry": ("Enraged face", "enraged_face", False),
    "face_thinking": ("Thinking face", "thinking_face", False),
    "face_tense": ("Angry face", "angry_face", False),
    "face_shocked": ("Face with open mouth", "face_with_open_mouth", False),
    "face_scream": ("Face screaming in fear", "face_screaming_in_fear", False),
    "face_weary": ("Weary face", "weary_face", False),
    "face_anxious": ("Anxious face with sweat", "anxious_face_with_sweat", False),
    "face_party": ("Partying face", "partying_face", False),
    "face_mindblown": ("Exploding head", "exploding_head", False),
    "face_cold": ("Cold face", "cold_face", False),
    "face_hot": ("Hot face", "hot_face", False),
    "face_love": ("Smiling face with hearts", "smiling_face_with_hearts", False),
    "face_yummy": ("Face savoring food", "face_savoring_food", False),
    "face_winking_tongue": ("Winking face with tongue", "winking_face_with_tongue", False),
    "face_smirk": ("Smirking face", "smirking_face", False),
    "face_relieved": ("Relieved face", "relieved_face", False),
    "face_tears": ("Face holding back tears", "face_holding_back_tears", False),
    # Expressive 3D Objects & Symbols
    "chart_down": ("Chart decreasing", "chart_decreasing", False),
    "chart_up": ("Chart increasing", "chart_increasing", False),
    "bulb": ("Light bulb", "light_bulb", False),
    "gem": ("Gem stone", "gem_stone", False),
    "excl_red": ("Red exclamation mark", "red_exclamation_mark", False),
    "quest_red": ("Red question mark", "red_question_mark", False),
    "siren": ("Police car light", "police_car_light", False),
    "shield": ("Shield", "shield", False),
    "scales": ("Balance scale", "balance_scale", False),
    "prohibited": ("Prohibited", "prohibited", False),
    "plane": ("Airplane", "airplane", False),
    "train": ("High-speed train", "high-speed_train", False),
    "ship": ("Ship", "ship", False),
    "sos": ("SOS button", "sos_button", False),
    "cricket": ("Cricket game", "cricket_game", False),
    "trophy": ("Trophy", "trophy", False),
    "fire": ("Fire", "fire", False),
    "robot": ("Robot", "robot", False),
    "bolt": ("High voltage", "high_voltage", False),
    "snowflake": ("Snowflake", "snowflake", False),
    "cloud_rain": ("Cloud with rain", "cloud_with_rain", False),
    "sun": ("Sun", "sun", False),
    "candle": ("Candle", "candle", False),
    "folded_hands": ("Folded hands", "folded_hands", True),
    "sparkles": ("Sparkles", "sparkles", False),
    "popcorn": ("Popcorn", "popcorn", False),
    "star": ("Star", "star", False),
    "badminton": ("Badminton", "badminton", False),
    "soccer_ball": ("Soccer ball", "soccer_ball", False),
    "crown": ("Crown", "crown", False),
    "battery": ("Battery", "battery", False),
    "mobile_phone": ("Mobile phone", "mobile_phone", False),
    "rocket": ("Rocket", "rocket", False),
    "ringed_planet": ("Ringed planet", "ringed_planet", False),
    "video_game": ("Video game", "video_game", False),
    "headphone": ("Headphone", "headphone", False),
    "crossed_swords": ("Crossed swords", "crossed_swords", False),
    "crystal_ball": ("Crystal ball", "crystal_ball", False),
    "clapper_board": ("Clapper board", "clapper_board", False),
    "hot_beverage": ("Hot beverage", "hot_beverage", False),
    "herb": ("Herb", "herb", False),
    "honey_pot": ("Honey pot", "honey_pot", False),
    "camera_flash": ("Camera with flash", "camera_with_flash", False),
    "dress": ("Dress", "dress", False),
    "luggage": ("Luggage", "luggage", False),
    "pot_food": ("Pot of food", "pot_of_food", False),
    "warning": ("Warning", "warning", False),
    # Indian & Global Festival 3D Objects
    "fest_santa": ("Santa Claus", "santa_claus", True),
    "fest_snowman": ("Snowman", "snowman", False),
    "fest_xmas_tree": ("Christmas tree", "christmas_tree", False),
    "fest_gift": ("Wrapped gift", "wrapped_gift", False),
    "fest_bell": ("Bell", "bell", False),
    "fest_popper": ("Party popper", "party_popper", False),
    "fest_fireworks": ("Fireworks", "fireworks", False),
    "fest_diya": ("Diya lamp", "diya_lamp", False),
    "fest_hibiscus": ("Hibiscus", "hibiscus", False),
    "fest_lotus": ("Lotus", "lotus", False),
    "fest_crescent": ("Crescent moon", "crescent_moon", False),
    "fest_lantern": ("Red paper lantern", "red_paper_lantern", False),
    "fest_kite": ("Kite", "kite", False),
    "fest_palette": ("Artist palette", "artist_palette", False),
    "fest_books": ("Books", "books", False),
    "fest_ribbon": ("Ribbon", "ribbon", False),
    "fest_deer": ("Deer", "deer", False),
    "fest_sled": ("Sled", "sled", False),
    "fest_glow_star": ("Glowing star", "glowing_star", False),
    "fest_firecracker": ("Firecracker", "firecracker", False),
    "fest_sparkler": ("Sparkler", "sparkler", False),
    "fest_drum": ("Drum", "drum", False),
    "fest_dancer": ("Woman dancing", "woman_dancing", True),
    "fest_water_pistol": ("Water pistol", "water_pistol", False),
    "fest_champagne": ("Bottle with popping cork", "bottle_with_popping_cork", False),
    "fest_mosque": ("Mosque", "mosque", False),
    "fest_music_notes": ("Musical notes", "musical_notes", False),
    "fest_balloon": ("Balloon", "balloon", False),
    "fest_confetti_ball": ("Confetti ball", "confetti_ball", False),
    "fest_sunflower": ("Sunflower", "sunflower", False),
    # Expanded News, World, Tech, Weather & Travel 3D Icons
    "globe_asia": ("Globe showing Asia-Australia", "globe_showing_asia-australia", False),
    "newspaper": ("Newspaper", "newspaper", False),
    "satellite": ("Satellite", "satellite", False),
    "megaphone": ("Megaphone", "megaphone", False),
    "package": ("Package", "package", False),
    "magnifying_glass": ("Magnifying glass tilted left", "magnifying_glass_tilted_left", False),
    "ufo": ("Flying saucer", "flying_saucer", False),
    "sun_behind_cloud": ("Sun behind cloud", "sun_behind_cloud", False),
    "fallen_leaf": ("Fallen leaf", "fallen_leaf", False),
    "rainbow": ("Rainbow", "rainbow", False),
    "traffic_light": ("Vertical traffic light", "vertical_traffic_light", False),
    "microscope": ("Microscope", "microscope", False),
    "dna": ("Dna", "dna", False),
    "calendar": ("Tear-off calendar", "tear-off_calendar", False),
    "stopwatch": ("Stopwatch", "stopwatch", False),
    "antenna": ("Satellite antenna", "satellite_antenna", False),
    "compass": ("Compass", "compass", False),
    "telescope": ("Telescope", "telescope", False),
    "dove": ("Dove", "dove", False),
    "eagle": ("Eagle", "eagle", False),
    # Expanded Money, Finance & Business 3D Icons
    "money_bag": ("Money bag", "money_bag", False),
    "banknote": ("Dollar banknote", "dollar_banknote", False),
    "money_wings": ("Money with wings", "money_with_wings", False),
    "credit_card": ("Credit card", "credit_card", False),
    "magnet": ("Magnet", "magnet", False),
    "hourglass": ("Hourglass not done", "hourglass_not_done", False),
    "briefcase": ("Briefcase", "briefcase", False),
    "receipt": ("Receipt", "receipt", False),
    "key": ("Key", "key", False),
    "locked": ("Locked", "locked", False),
    "shopping_cart": ("Shopping cart", "shopping_cart", False),
    "scissors": ("Scissors", "scissors", False),
    "bull": ("Ox", "ox", False),
    "bear": ("Bear", "bear", False),
    "medal_gold": ("1st place medal", "1st_place_medal", False),
    "delivery_truck": ("Delivery truck", "delivery_truck", False),
    "bar_chart": ("Bar chart", "bar_chart", False),
    # Expanded Sports & Athletics 3D Icons
    "basketball": ("Basketball", "basketball", False),
    "tennis": ("Tennis", "tennis", False),
    "racing_car": ("Racing car", "racing_car", False),
    "boxing_glove": ("Boxing glove", "boxing_glove", False),
    "golf": ("Flag in hole", "flag_in_hole", False),
    "volleyball": ("Volleyball", "volleyball", False),
    "bow_arrow": ("Bow and arrow", "bow_and_arrow", False),
    "bullseye": ("Bullseye", "bullseye", False),
    "ping_pong": ("Ping pong", "ping_pong", False),
    "ice_hockey": ("Ice hockey", "ice_hockey", False),
    "rugby": ("Rugby football", "rugby_football", False),
    "bowling": ("Bowling", "bowling", False),
    "chess_pawn": ("Chess pawn", "chess_pawn", False),
    "martial_arts": ("Martial arts uniform", "martial_arts_uniform", False),
    # Expanded Astrology & Cosmic 3D Icons
    "comet": ("Comet", "comet", False),
    "nazar_amulet": ("Nazar amulet", "nazar_amulet", False),
    "milky_way": ("Milky way", "milky_way", False),
    # Expanded Beauty, Skincare & Fashion 3D Icons
    "lipstick": ("Lipstick", "lipstick", False),
    "bubbles": ("Bubbles", "bubbles", False),
    "mirror": ("Mirror", "mirror", False),
    "cherry_blossom": ("Cherry blossom", "cherry_blossom", False),
    "nail_polish": ("Nail polish", "nail_polish", True),
    "sunglasses": ("Sunglasses", "sunglasses", False),
    "high_heel": ("High-heeled shoe", "high-heeled_shoe", False),
    "ring": ("Ring", "ring", False),
    "butterfly": ("Butterfly", "butterfly", False),
    "handbag": ("Handbag", "handbag", False),
    "rose": ("Rose", "rose", False),
    "sunhat": ("Womans hat", "womans_hat", False),
    "sewing_needle": ("Sewing needle", "sewing_needle", False),
    "lotion_bottle": ("Lotion bottle", "lotion_bottle", False),
    # Expanded OTT, Cinema & Entertainment 3D Icons
    "film_frames": ("Film frames", "film_frames", False),
    "film_projector": ("Film projector", "film_projector", False),
    "ticket": ("Admission tickets", "admission_tickets", False),
    "performing_arts": ("Performing arts", "performing_arts", False),
    "television": ("Television", "television", False),
    "microphone": ("Microphone", "microphone", False),
    "cup_straw": ("Cup with straw", "cup_with_straw", False),
    "videocassette": ("Videocassette", "videocassette", False),
    # Expanded Hero Stories & Inspirational Achievers 3D Icons
    "mountain_sunrise": ("Sunrise over mountains", "sunrise_over_mountains", False),
    "seedling": ("Seedling", "seedling", False),
    "chains": ("Chains", "chains", False),
    "handshake": ("Handshake", "handshake", False),
    "clapping_hands": ("Clapping hands", "clapping_hands", True),
    "sailboat": ("Sailboat", "sailboat", False),
}

VALID_PRESETS = {
    "MONEY_IDEA", "PROFIT", "LOSS", "BULLION_GOLD", "BORDER_MILITARY", "COURT_BAN_LEGAL",
    "TRAVEL_DISRUPT", "MARITIME_CRISIS", "SPORTS_COLLAPSE", "SPORTS_WIN", "SPORTS_RACKET",
    "SPORTS_FOOTBALL", "TECH_AI", "PHONE_TECH_HACK", "SPACE_COSMOS", "GAMING_MUSIC",
    "FANTASY_CHAOS", "INDIE_CINEMA", "OTT_CINEMA", "ASTROLOGY_RASHI", "HERBAL_REMEDY",
    "WEATHER_COLD", "WEATHER_RAIN", "WEATHER_HOT", "TRAGEDY_SOLEMN", "ANGER_QUESTIONS",
    "CHEEKY_SNUB", "FOOD_CULINARY", "BEAUTY_GLOW", "SELFIE_CAMERA", "FASHION_STYLE",
    "TRAVEL_ESCAPE", "HERO_TRIUMPH", "URGENT_ALERT",
    # 14 Expanded Situational Presets
    "GLOBAL_BROADCAST", "MEDIA_VIRAL_BUZZ", "SCIENCE_DNA_DISCOVERY", "TRAFFIC_TRANSIT_ALERT",
    "BANK_VAULT_HEIST", "BULL_BEAR_MARKET", "BUDGET_WALLET_SQUEEZE", "SPORTS_BOXING_COMBAT",
    "SPORTS_RACING_SPEED", "COSMIC_ECLIPSE_TAROT", "BEAUTY_MAKEUP_GLAM", "FASHION_RUNWAY_DRAPE",
    "CINEMA_THEATRE_NIGHT", "HERO_RISING_PHOENIX",
}

VALID_ARROW_STYLES = {
    "LOOP_SWOOP", "ARC_EDITORIAL", "ELBOW_HUD", "DOTTED_ROUTE", "DOUBLE_CHEVRON", "SKETCH_MARKER",
}


# =============================================================================
# 1. OPENCV FACE DETECTION & NEGATIVE-SPACE SALIENCY ENGINE
# =============================================================================
def _get_face_cascades() -> list:
  global _FACE_CASCADES
  if _FACE_CASCADES or not CV2_AVAILABLE:
    return _FACE_CASCADES
  base = getattr(cv2.data, "haarcascades", "")
  for fn in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
    fp = os.path.join(base, fn)
    if os.path.isfile(fp):
      cc = cv2.CascadeClassifier(fp)
      if not cc.empty():
        _FACE_CASCADES.append(cc)
  return _FACE_CASCADES


def vision_rect_to_px(
    box: dict | list | tuple | None,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
    pad_px: int = 0,
) -> Optional[tuple[int, int, int, int]]:
  """Converts a normalized 0..1000 Gemini Vision box ({x1,y1,x2,y2} or [x1,y1,x2,y2]) into pixel coordinates."""
  if not box:
    return None
  try:
    if isinstance(box, dict):
      x1, y1, x2, y2 = float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])
    elif isinstance(box, (list, tuple)) and len(box) == 4:
      x1, y1, x2, y2 = [float(v) for v in box]
    else:
      return None
  except Exception:
    return None
  if x2 <= x1 or y2 <= y1:
    return None
  if max(x2, y2) <= 1005.0 and max(x2, y2) > 1.0:
    px1, py1 = int(round((x1 / 1000.0) * canvas_w)), int(round((y1 / 1000.0) * canvas_h))
    px2, py2 = int(round((x2 / 1000.0) * canvas_w)), int(round((y2 / 1000.0) * canvas_h))
  elif max(x2, y2) <= 1.05:
    px1, py1, px2, py2 = int(round(x1 * canvas_w)), int(round(y1 * canvas_h)), int(round(x2 * canvas_w)), int(round(y2 * canvas_h))
  else:
    px1, py1, px2, py2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
  px1, py1 = max(0, px1 - pad_px), max(0, py1 - pad_px)
  px2, py2 = min(canvas_w, px2 + pad_px), min(canvas_h, py2 + pad_px)
  return (px1, py1, px2, py2) if (px2 > px1 + 12 and py2 > py1 + 12) else None


def _get_mediapipe_face_detector():
  """Lazily initializes MediaPipe Face Detection (supports both mp.solutions and modern mp.tasks API)."""
  global _MP_FACE_DETECTOR, _MP_MODE
  if _DETECTORS_INIT_DONE.get("mp"):
    return _MP_FACE_DETECTOR, _MP_MODE
  _DETECTORS_INIT_DONE["mp"] = True
  if not MEDIAPIPE_AVAILABLE or mp is None:
    return None, ""

  # 1. Classic mp.solutions API (full-range model_selection=1 handles close-ups & mid-shots)
  if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
    try:
      _MP_FACE_DETECTOR = mp.solutions.face_detection.FaceDetection(
          model_selection=1, min_detection_confidence=0.40
      )
      _MP_MODE = "solutions"
      return _MP_FACE_DETECTOR, _MP_MODE
    except Exception:
      pass

  # 2. Modern MediaPipe Tasks API (auto-downloads lightweight 230KB BlazeFace .tflite once)
  try:
    from mediapipe.tasks import python as mp_py
    from mediapipe.tasks.python import vision as mp_vis

    os.makedirs(MODELS_CACHE_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_CACHE_DIR, "blaze_face_short_range.tflite")
    if not (os.path.isfile(model_path) and os.path.getsize(model_path) > 50_000):
      print("     [Detector] Downloading MediaPipe BlazeFace model...", flush=True)
      url = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
      r = _HTTP.get(url, timeout=(6, 15))
      if r.status_code == 200 and len(r.content) > 50_000:
        with open(model_path, "wb") as f:
          f.write(r.content)
    if os.path.isfile(model_path) and os.path.getsize(model_path) > 50_000:
      opts = mp_vis.FaceDetectorOptions(
          base_options=mp_py.BaseOptions(model_asset_path=model_path),
          min_detection_confidence=0.38,
      )
      _MP_FACE_DETECTOR = mp_vis.FaceDetector.create_from_options(opts)
      _MP_MODE = "tasks"
  except Exception:
    _MP_FACE_DETECTOR, _MP_MODE = None, ""
  return _MP_FACE_DETECTOR, _MP_MODE


def _get_yolo_models():
  """Lazily loads Ultralytics YOLO11-pose (head keypoints) + YOLO11n (focal objects) into assets/models/."""
  global _YOLO_POSE_MODEL, _YOLO_OBJ_MODEL
  if _DETECTORS_INIT_DONE.get("yolo"):
    return _YOLO_POSE_MODEL, _YOLO_OBJ_MODEL
  _DETECTORS_INIT_DONE["yolo"] = True
  if not YOLO_AVAILABLE or YOLO is None:
    return None, None

  os.makedirs(MODELS_CACHE_DIR, exist_ok=True)
  for fname in ("yolo11n-pose.pt", "yolov8n-pose.pt"):
    try:
      print(f"     [Detector] Loading Ultralytics {fname}...", flush=True)
      _YOLO_POSE_MODEL = YOLO(os.path.join(MODELS_CACHE_DIR, fname))
      break
    except Exception:
      continue

  for fname in ("yolo11n.pt", "yolov8n.pt"):
    try:
      print(f"     [Detector] Loading Ultralytics {fname}...", flush=True)
      _YOLO_OBJ_MODEL = YOLO(os.path.join(MODELS_CACHE_DIR, fname))
      break
    except Exception:
      continue
  return _YOLO_POSE_MODEL, _YOLO_OBJ_MODEL


def _merge_overlapping_boxes(
    boxes: list[tuple[int, int, int, int]], iou_thresh: float = 0.35
) -> list[tuple[int, int, int, int]]:
  """Merges duplicate face detections across MediaPipe, YOLO-Pose, Haar & Vision without double-inflating."""
  if len(boxes) <= 1:
    return list(boxes)
  merged: list[tuple[int, int, int, int]] = []
  for b in boxes:
    b_area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    matched = False
    for i, m in enumerate(merged):
      ov = _overlap_area(b, m)
      if ov <= 0:
        continue
      m_area = max(1, (m[2] - m[0]) * (m[3] - m[1]))
      iou = ov / float(max(1, b_area + m_area - ov))
      contain = ov / float(min(b_area, m_area))
      if iou >= iou_thresh or contain >= 0.60:
        merged[i] = (min(m[0], b[0]), min(m[1], b[1]), max(m[2], b[2]), max(m[3], b[3]))
        matched = True
        break
    if not matched:
      merged.append(b)
  return merged


def _run_local_mp_yolo_detectors(
    img_rgb: Image.Image,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
  """
  Runs MediaPipe Face Detection + Ultralytics YOLO11-Pose (head keypoints for profiles/anime/groups)
  + Ultralytics YOLO11n (focal props), cached per image fingerprint for zero duplicate compute.
  """
  iw, ih = img_rgb.size
  fp = hashlib.md5(img_rgb.resize((32, 32), Image.Resampling.BILINEAR).tobytes()).hexdigest()
  cache_key = f"{iw}x{ih}:{fp}"
  if cache_key in _LOCAL_DETECT_CACHE:
    return _LOCAL_DETECT_CACHE[cache_key]

  tw = min(iw, 640)
  sc = iw / float(tw)
  th = max(1, int(round(ih / sc)))
  small_rgb = img_rgb.resize((tw, th), Image.Resampling.BILINEAR)
  rgb_np = np.asarray(small_rgb, dtype=np.uint8)

  face_boxes: list[tuple[int, int, int, int]] = []
  prop_boxes: list[tuple[int, int, int, int]] = []

  # 1. MediaPipe Face Detection (sharp frontal & slight-angle faces)
  mp_det, mp_mode = _get_mediapipe_face_detector()
  if mp_det is not None:
    try:
      if mp_mode == "solutions":
        res = mp_det.process(rgb_np)
        for det in (getattr(res, "detections", None) or []):
          bb = det.location_data.relative_bounding_box
          fx, fy, fw, fh = bb.xmin * iw, bb.ymin * ih, bb.width * iw, bb.height * ih
          if fw > 24 and fh > 24:
            face_boxes.append((
                max(0, int(fx - fw * 0.16)),
                max(0, int(fy - fh * 0.34)),  # Generous forehead/hair clearance
                min(iw, int(fx + fw * 1.16)),
                min(ih, int(fy + fh * 1.18)),
            ))
      elif mp_mode == "tasks":
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_np)
        res = mp_det.detect(mp_img)
        for det in (getattr(res, "detections", None) or []):
          bb = det.bounding_box
          fx, fy, fw, fh = bb.origin_x * sc, bb.origin_y * sc, bb.width * sc, bb.height * sc
          if fw > 24 and fh > 24:
            face_boxes.append((
                max(0, int(fx - fw * 0.16)),
                max(0, int(fy - fh * 0.34)),
                min(iw, int(fx + fw * 1.16)),
                min(ih, int(fy + fh * 1.18)),
            ))
    except Exception:
      pass

  # 2. Ultralytics YOLO11-Pose (catches 3/4 side profiles, dark portraits, stylized/anime & 4-person couches!)
  yolo_pose, yolo_obj = _get_yolo_models()
  if yolo_pose is not None:
    try:
      results = yolo_pose.predict(rgb_np, imgsz=640, conf=0.25, verbose=False)
      for r in (results or []):
        kpts_obj = getattr(r, "keypoints", None)
        boxes_obj = getattr(r, "boxes", None)
        if kpts_obj is None or kpts_obj.data is None or boxes_obj is None:
          continue
        kpts_all = kpts_obj.data.cpu().numpy()
        xyxy_all = boxes_obj.xyxy.cpu().numpy()
        for pi in range(len(kpts_all)):
          kp = kpts_all[pi]  # shape (17, 3): [x, y, conf]
          px1, py1, px2, py2 = [float(v) * sc for v in xyxy_all[pi][:4]]
          pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)

          # COCO head keypoints: 0=nose, 1=L_eye, 2=R_eye, 3=L_ear, 4=R_ear; shoulders: 5=L_sh, 6=R_sh
          head_pts = [(float(kp[k][0]) * sc, float(kp[k][1]) * sc) for k in range(5) if kp[k][2] >= 0.25 and (kp[k][0] > 1 or kp[k][1] > 1)]
          sh_pts = [(float(kp[k][0]) * sc, float(kp[k][1]) * sc) for k in (5, 6) if kp[k][2] >= 0.25 and (kp[k][0] > 1 or kp[k][1] > 1)]

          if head_pts:
            xs = [p[0] for p in head_pts]
            ys = [p[1] for p in head_pts]
            hcx, hcy = (min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5
            span_x = max(xs) - min(xs)
            sh_w = math.hypot(sh_pts[0][0] - sh_pts[1][0], sh_pts[0][1] - sh_pts[1][1]) if len(sh_pts) == 2 else 0.0
            rad = max(span_x * 0.95, sh_w * 0.34, ph * 0.11, 52.0)
            rad = min(rad, pw * 0.52, iw * 0.28)
            face_boxes.append((
                max(0, int(hcx - rad * 1.10)),
                max(0, int(hcy - rad * 1.38)),  # Extra headroom for hair/crown
                min(iw, int(hcx + rad * 1.10)),
                min(ih, int(hcy + rad * 1.12)),
            ))
          elif ph > 140:
            # Back-of-head / fully occluded face fallback (protects head top 22% cleanly)
            face_boxes.append((
                max(0, int(px1 + pw * 0.18)),
                max(0, int(py1)),
                min(iw, int(px2 - pw * 0.18)),
                min(ih, int(py1 + min(ph * 0.24, pw * 0.85))),
            ))
    except Exception:
      pass

  # 3. Ultralytics YOLO11n Focal Object Protection (food plates, mugs, rackets, phones, boats, sports balls)
  if yolo_obj is not None:
    try:
      o_res = yolo_obj.predict(rgb_np, imgsz=640, conf=0.35, verbose=False)
      for r in (o_res or []):
        if r.boxes is None:
          continue
        xyxy_o = r.boxes.xyxy.cpu().numpy()
        cls_o = r.boxes.cls.cpu().numpy().astype(int)
        for bi in range(len(cls_o)):
          if int(cls_o[bi]) not in _YOLO_FOCAL_PROP_CLASSES:
            continue
          ox1, oy1, ox2, oy2 = [int(round(float(v) * sc)) for v in xyxy_o[bi][:4]]
          area_ratio = ((ox2 - ox1) * (oy2 - oy1)) / float(max(1, iw * ih))
          # Ignore giant background furniture (>38% of frame) so calm walls/tables stay usable
          if 0.008 <= area_ratio <= 0.38:
            prop_boxes.append((max(0, ox1 - 10), max(0, oy1 - 10), min(iw, ox2 + 10), min(ih, oy2 + 10)))
    except Exception:
      pass

  # 4. OpenCV Haar fallback ONLY if neither MediaPipe nor YOLO found anything
  if not face_boxes:
    cascades = _get_face_cascades()
    if cascades and CV2_AVAILABLE:
      ctw = 360
      csc = iw / float(ctw)
      cth = max(1, int(round(ih / csc)))
      gray_np = np.asarray(img_rgb.convert("L").resize((ctw, cth), Image.Resampling.BILINEAR), dtype=np.uint8)
      for cc in cascades:
        dets = cc.detectMultiScale(gray_np, scaleFactor=1.10, minNeighbors=4, minSize=(32, 32))
        if len(dets) > 0:
          for (fx, fy, fw, fh) in dets:
            face_boxes.append((
                max(0, int((fx - fw * 0.18) * csc)),
                max(0, int((fy - fh * 0.28) * csc)),
                min(iw, int((fx + fw * 1.18) * csc)),
                min(ih, int((fy + fh * 1.22) * csc)),
            ))
          break

  merged_faces = _merge_overlapping_boxes(face_boxes, iou_thresh=0.35)
  merged_props = _merge_overlapping_boxes(prop_boxes, iou_thresh=0.45)[:4]
  _LOCAL_DETECT_CACHE[cache_key] = (merged_faces, merged_props)
  return merged_faces, merged_props


def detect_face_and_saliency_boxes(img_rgb: Image.Image) -> list[tuple[int, int, int, int]]:
  """Detects faces/heads on a 1080x1920 RGB image via MediaPipe + Ultralytics YOLO11-Pose (+ Haar fallback)."""
  faces, _ = _run_local_mp_yolo_detectors(img_rgb)
  return list(faces)


def get_protected_boxes(
    img_rgb: Image.Image,
    vision_layout: Optional[dict] = None,
    include_focal_objects: bool = True,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
  """
  Combines local MediaPipe + YOLO11-Pose + YOLO11-Objects with optional Gemini Vision detections
  so real faces, 3/4 profiles, anime characters & hero props stay 100% unobstructed.
  """
  iw, ih = img_rgb.size
  vl = vision_layout or {}
  local_faces, local_props = _run_local_mp_yolo_detectors(img_rgb)

  all_faces = list(local_faces)
  for fb in (vl.get("face_boxes") or []):
    px = vision_rect_to_px(fb, iw, ih, pad_px=16)
    if px:
      all_faces.append(px)
  all_faces = _merge_overlapping_boxes(all_faces, iou_thresh=0.35)

  focal_objs: list[tuple[int, int, int, int]] = []
  if include_focal_objects:
    focal_objs.extend(local_props)
    for ob in (vl.get("focal_object_boxes") or []):
      px = vision_rect_to_px(ob, iw, ih, pad_px=12)
      if px:
        focal_objs.append(px)
    focal_objs = _merge_overlapping_boxes(focal_objs, iou_thresh=0.45)[:6]
  return all_faces, focal_objs


def expand_portrait_subject_boxes(
    face_boxes: list[tuple[int, int, int, int]],
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> list[tuple[int, int, int, int]]:
  """Protects shoulders, chest/cleavage & midriff directly below every detected face (NEVER relaxed onto the subject)."""
  protected: list[tuple[int, int, int, int]] = []
  for (fx1, fy1, fx2, fy2) in (face_boxes or []):
    fw = max(48, fx2 - fx1)
    fh = max(48, fy2 - fy1)
    tx1 = max(0, int(fx1 - fw * 0.52))
    ty1 = max(0, int(fy2 - fh * 0.06))
    tx2 = min(canvas_w, int(fx2 + fw * 0.52))
    ty2 = min(canvas_h, int(fy2 + fh * 2.15))
    if tx2 > tx1 + 20 and ty2 > ty1 + 20:
      protected.append((tx1, ty1, tx2, ty2))
  return protected


def _edge_complexity_map(img_rgb: Image.Image, sw: int = 135, sh: int = 240) -> np.ndarray:
  gray = img_rgb.convert("L").resize((sw, sh), Image.Resampling.BILINEAR)
  return np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=np.float32)


def _rect_overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 10) -> bool:
  return not (a[2] + pad <= b[0] or a[0] - pad >= b[2] or a[3] + pad <= b[1] or a[1] - pad >= b[3])


def _overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
  ox = max(0, min(a[2], b[2]) - max(a[0], b[0]))
  oy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
  return ox * oy


def pick_best_headline_zone(
    bg_rgb: Image.Image,
    face_boxes: list[tuple[int, int, int, int]],
    preferred_zone: str = "TOP_WIDE",
    has_lower_content: bool = True,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
    vision_layout: Optional[dict] = None,
    seed: int = 0,
) -> tuple[str, int, int, int]:
  """
  Returns (zone_name, start_x, start_y, max_w) strictly avoiding EVERY face & upper chest,
  and randomizing across ALL verified zero-collision pockets (top, mid-left, mid-right, lower band) per beat seed.
  """
  sw, sh = 135, 240
  sx, sy = canvas_w / float(sw), canvas_h / float(sh)
  edge_arr = _edge_complexity_map(bg_rgb, sw, sh)
  rng = random.Random(int(seed) + 503)

  expanded_faces = [
      (max(0, fb[0] - 18), max(0, fb[1] - 22), min(canvas_w, fb[2] + 18), min(canvas_h, fb[3] + 22))
      for fb in (face_boxes or [])
  ]
  torso_boxes = expand_portrait_subject_boxes(face_boxes or [], canvas_w, canvas_h)

  slot_defs = [
      ("TOP_WIDE", 44, 248, canvas_w - 44 - 118, 215),
      ("TOP_LEFT", 44, 248, 468, 230),
      ("TOP_RIGHT", 494, 248, 468, 230),
      ("MID_LEFT", 44, 595, 430, 235),
      ("MID_RIGHT", 522, 595, 438, 235),
      ("MID_LEFT", 44, 735, 430, 230),
      ("MID_RIGHT", 522, 735, 438, 230),
      ("CHIN_SHOULDER_BAND", 44, 835, canvas_w - 44 - 122, 205),
  ]
  if not has_lower_content:
    slot_defs.append(("LOWER_OPEN", 44, 980, canvas_w - 44 - 122, 210))

  vl = vision_layout or {}
  v_hl_px = vision_rect_to_px(vl.get("open_headline_box"), canvas_w, canvas_h, pad_px=0)
  if v_hl_px is not None:
    vx1, vy1, vx2, vy2 = v_hl_px
    cx = max(44, min(520, vx1))
    cy = max(248, min(840, vy1))
    cmw = max(420, min(canvas_w - cx - 118, vx2 - cx))
    slot_defs.append(("VISION_OPEN", cx, cy, cmw, 220))

  scored: list[tuple[float, float, tuple[str, int, int, int]]] = []
  for z_key, x, y, mw, ah in slot_defs:
    rect = (x, y, x + mw, y + ah)
    gx1, gy1 = max(0, int(x / sx)), max(0, int(y / sy))
    gx2, gy2 = min(sw, max(gx1 + 1, int((x + mw) / sx))), min(sh, max(gy1 + 1, int((y + ah) / sy)))
    edge_cost = float(np.mean(edge_arr[gy1:gy2, gx1:gx2]))
    face_pen = 0.0
    for fb in expanded_faces:
      ov = _overlap_area(rect, fb)
      if ov > 0:
        fb_area = max(1, (fb[2] - fb[0]) * (fb[3] - fb[1]))
        face_pen += 5000.0 + 9000.0 * (ov / float(fb_area))
    torso_pen = 0.0
    for tb in torso_boxes:
      ov = _overlap_area(rect, tb)
      if ov > 0:
        t_area = max(1, (tb[2] - tb[0]) * (tb[3] - tb[1]))
        torso_pen += 220.0 * (ov / float(t_area))
    total_cost = edge_cost + face_pen + torso_pen
    out_z = "MID_LEFT" if z_key == "VISION_OPEN" and mw <= 500 and x < 300 else ("MID_RIGHT" if z_key == "VISION_OPEN" and x >= 300 else z_key)
    scored.append((face_pen, total_cost, (out_z, x, y, mw)))

  # Randomize among ALL clean zero-face-collision zones (within 45 pts of cleanest) so positions vary every beat!
  zero_face = [item for item in scored if item[0] == 0.0]
  if zero_face:
    zero_face.sort(key=lambda it: it[1])
    best_c = zero_face[0][1]
    pool = [it[2] for it in zero_face if it[1] <= best_c + 48.0]
    return rng.choice(pool)
  scored.sort(key=lambda it: it[1])
  return scored[0][2]


def pick_best_slab_rect(
    bg_rgb: Image.Image,
    face_boxes: list[tuple[int, int, int, int]],
    forbidden_boxes: list[tuple[int, int, int, int]],
    slab_w: int,
    slab_h: int,
    preferred_band: str = "AUTO",
    stage_idx: int = 0,
    seed: int = 0,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
    vision_layout: Optional[dict] = None,
) -> tuple[int, int]:
  """Finds blank-space (x, y) with y + slab_h <= 1345 strictly avoiding faces (including chin/jaw) & headlines."""
  min_y = 290
  max_y = max(min_y, 1345 - slab_h)
  max_x = max(44, (canvas_w - 118) - slab_w)

  # Expand face boxes slightly downward so slabs NEVER clip lips, chin, or beard
  padded_faces = [
      (
          max(0, fb[0] - 10),
          max(0, fb[1] - 10),
          min(canvas_w, fb[2] + 10),
          min(canvas_h, fb[3] + int((fb[3] - fb[1]) * 0.16) + 14),
      )
      for fb in (face_boxes or [])
  ]

  vl = vision_layout or {}
  v_slabs = [b for b in (vision_rect_to_px(r, canvas_w, canvas_h, 0) for r in (vl.get("open_slab_boxes") or [])) if b is not None]
  if v_slabs:
    ordered_vs = [v_slabs[(stage_idx + k) % len(v_slabs)] for k in range(len(v_slabs))]
    for (vx1, vy1, vx2, vy2) in ordered_vs:
      px = max(44, min(max_x, vx1))
      py = max(min_y, min(max_y, vy1 + max(0, ((vy2 - vy1) - slab_h) // 2)))
      rect = (px, py, px + slab_w, py + slab_h)
      if not any(_rect_overlaps(rect, fb, pad=12) for fb in forbidden_boxes) and not any(
          _rect_overlaps(rect, fbox, pad=10) for fbox in padded_faces
      ):
        return px, py

  sw, sh = 135, 240
  sx, sy = canvas_w / float(sw), canvas_h / float(sh)
  edge_arr = _edge_complexity_map(bg_rgb, sw, sh)
  torso_blocks = expand_portrait_subject_boxes(face_boxes or [], canvas_w, canvas_h)
  rng = random.Random(seed + stage_idx * 97)
  if max_x <= 64:
    x_cands = [44]
  else:
    x_cands = list(range(44, max_x, 48))
    if not x_cands or x_cands[-1] != max_x:
      x_cands.append(max_x)

  pad_forb = [
      (max(0, fb[0] - 14), max(0, fb[1] - 14), min(canvas_w, fb[2] + 14), min(canvas_h, fb[3] + 14))
      for fb in (forbidden_boxes or [])
  ]
  scored_pts: list[tuple[float, float, int, int]] = []
  for y in range(236, max(236, max_y) + 1, 16):
    for x in x_cands:
      rect = (x, y, x + slab_w, y + slab_h)
      forb_pen = 0.0
      for fb in pad_forb:
        ov_h = _overlap_area(rect, fb)
        if ov_h > 0:
          forb_pen += 95000.0 + ov_h * 0.45
      face_pen = 0.0
      for fbox in padded_faces:
        ov_f = _overlap_area(rect, fbox)
        if ov_f > 0:
          f_area = max(1, (fbox[2] - fbox[0]) * (fbox[3] - fbox[1]))
          face_pen += 80000.0 + 40000.0 * (ov_f / float(f_area))
      torso_pen = 0.0
      for tbox in torso_blocks:
        ov_t = _overlap_area(rect, tbox)
        if ov_t > 0:
          t_area = max(1, (tbox[2] - tbox[0]) * (tbox[3] - tbox[1]))
          torso_pen += 350.0 * (ov_t / float(t_area))
      gx1, gy1 = max(0, int(x / sx)), max(0, int(y / sy))
      gx2, gy2 = min(sw, max(gx1 + 1, int((x + slab_w) / sx))), min(sh, max(gy1 + 1, int((y + slab_h) / sy)))
      edge_c = float(np.mean(edge_arr[gy1:gy2, gx1:gx2]))
      # Favor lower hip/foreground band when portrait faces sit upper/mid so faces & busts stay open
      band_adj = -32.0 if (padded_faces and y >= 940) else 0.0
      total_c = edge_c + forb_pen + face_pen + torso_pen + band_adj
      scored_pts.append((face_pen + forb_pen, total_c, x, y))

  if not scored_pts:
    return (44, max_y)
  clean_pts = [p for p in scored_pts if p[0] == 0.0]
  if clean_pts:
    clean_pts.sort(key=lambda p: p[1])
    best_c = clean_pts[0][1]
    near_best = [p for p in clean_pts if p[1] <= best_c + 45.0]
    pick = rng.choice(near_best)
    return (pick[2], pick[3])
  scored_pts.sort(key=lambda p: p[1])
  return (scored_pts[0][2], scored_pts[0][3])


def can_place_left_headline(img_rgb: Image.Image, vision_layout: Optional[dict] = None) -> bool:
  """Permits LEFT intro title ONLY when left side has zero detected faces AND calm open space."""
  faces, _ = get_protected_boxes(img_rgb, vision_layout, include_focal_objects=False)
  left_rect = (40, 500, 495, 1080)
  if any(_rect_overlaps(left_rect, fb, pad=18) for fb in faces):
    return False
  small = img_rgb.convert("L").resize((180, 320), Image.Resampling.BILINEAR)
  arr = np.asarray(small.filter(ImageFilter.FIND_EDGES), dtype=np.float32)
  left_energy = float(np.mean(arr[95:210, 8:76]))
  right_energy = float(np.mean(arr[70:225, 96:172]))
  return (left_energy < 22.0) and (right_energy > left_energy * 1.38)


def is_image_right_heavy(img_rgb: Image.Image) -> bool:
  return can_place_left_headline(img_rgb)


# =============================================================================
# 2. GLOSSY FLUENT 3D ICON & METALLIC RUPEE COIN ENGINE
# =============================================================================
def _add_soft_drop_shadow(rgba_img: Image.Image, offset: tuple[int, int] = (6, 12), blur: int = 12, alpha: int = 135) -> Image.Image:
  w, h = rgba_img.size
  pad = blur * 2 + max(abs(offset[0]), abs(offset[1]))
  out = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
  sh = Image.new("RGBA", out.size, (0, 0, 0, 0))
  a_ch = rgba_img.getchannel("A")
  sh_fill = Image.new("RGBA", (w, h), (4, 8, 18, alpha))
  sh_mask = a_ch.point(lambda p: int(p * (alpha / 255.0)))
  sh.paste(sh_fill, (pad + offset[0], pad + offset[1]), sh_mask)
  out = Image.alpha_composite(out, sh.filter(ImageFilter.GaussianBlur(blur)))
  out.alpha_composite(rgba_img, (pad, pad))
  return out


def _extract_vibrant_neon_rgb(rgba_img: Image.Image) -> tuple[int, int, int]:
  """Extracts the icon's dominant colorful hue and pushes it into a bright 2050 neon accent."""
  arr = np.asarray(rgba_img.resize((40, 40), Image.Resampling.BILINEAR), dtype=np.float32)
  alpha = arr[:, :, 3]
  rgb = arr[:, :, :3]
  mx = np.max(rgb, axis=2)
  mn = np.min(rgb, axis=2)
  chroma = mx - mn
  valid = (alpha > 140) & (chroma > 26)
  if np.count_nonzero(valid) < 8:
    return (88, 224, 255)  # Electric cyan fallback for monochrome/white icons
  weights = (chroma[valid] ** 2) * (mx[valid] / 255.0 + 0.25)
  mean_rgb = np.average(rgb[valid], axis=0, weights=weights)
  # Stretch chroma to vibrant neon brightness
  c_min, c_max = float(np.min(mean_rgb)), float(np.max(mean_rgb))
  span = max(1.0, c_max - c_min)
  boosted = np.clip(((mean_rgb - c_min) / span) * 205.0 + 50.0, 45, 255)
  return (int(boosted[0]), int(boosted[1]), int(boosted[2]))


def _stylize_modern_3d_icon(
    rgba_img: Image.Image,
    glow_rgb: Optional[tuple[int, int, int]] = None,
    sat_boost: float = 1.44,
    contrast_boost: float = 1.14,
) -> Image.Image:
  """
  Upgrades any 3D emoji into a 2050 hyper-vibrant VisionOS/Pixar look (runs once per cached icon):
  1. Vivid color saturation + crisp contrast pop
  2. Top-left liquid-glass specular sheen masked to the icon silhouette
  3. Dual-layer soft neon backglow + crisp luminous rim-light + floating elevation shadow
  """
  w, h = rgba_img.size
  a_orig = rgba_img.getchannel("A")
  rgb_im = rgba_img.convert("RGB")
  rgb_im = ImageEnhance.Color(rgb_im).enhance(sat_boost)
  rgb_im = ImageEnhance.Contrast(rgb_im).enhance(contrast_boost)
  rgb_im = ImageEnhance.Brightness(rgb_im).enhance(1.05)
  vivid = rgb_im.convert("RGBA")
  vivid.putalpha(a_orig)

  # Subtle top-left glossy specular glaze masked cleanly inside the icon alpha
  yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
  u = xx / float(max(1, w - 1))
  v = yy / float(max(1, h - 1))
  glaze = np.exp(-(((u - 0.30) / 0.34) ** 2 + ((v - 0.24) / 0.24) ** 2))
  glaze_a = np.clip(glaze * 64.0 * (np.asarray(a_orig, dtype=np.float32) / 255.0), 0, 255).astype(np.uint8)
  glaze_arr = np.zeros((h, w, 4), dtype=np.uint8)
  glaze_arr[:, :, :3] = 255
  glaze_arr[:, :, 3] = glaze_a
  vivid = Image.alpha_composite(vivid, Image.fromarray(glaze_arr))

  neon_c = glow_rgb or _extract_vibrant_neon_rgb(vivid)
  pad = 28
  out = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))

  # 1. Deep floating drop shadow
  sh = Image.new("RGBA", out.size, (0, 0, 0, 0))
  sh.paste(Image.new("RGBA", (w, h), (4, 8, 20, 140)), (pad + 5, pad + 11), a_orig.point(lambda p: int(p * 0.56)))
  out = Image.alpha_composite(out, sh.filter(ImageFilter.GaussianBlur(11)))

  # 2. Luminous neon backglow aura matching the icon's vivid hue
  aura = Image.new("RGBA", out.size, (0, 0, 0, 0))
  aura_mask = a_orig.filter(ImageFilter.MaxFilter(7)).point(lambda p: int(p * 0.52))
  aura.paste(Image.new("RGBA", (w, h), (*neon_c, 255)), (pad, pad), aura_mask)
  out = Image.alpha_composite(out, aura.filter(ImageFilter.GaussianBlur(13)))

  # 3. Tight crisp pastel-neon rim edge separating the icon from dark/busy photos
  rim_c = tuple(min(255, int(c * 0.55 + 115)) for c in neon_c)
  rim = Image.new("RGBA", out.size, (0, 0, 0, 0))
  rim_mask = a_orig.filter(ImageFilter.MaxFilter(5)).point(lambda p: int(p * 0.72))
  rim.paste(Image.new("RGBA", (w, h), (*rim_c, 255)), (pad, pad), rim_mask)
  out = Image.alpha_composite(out, rim.filter(ImageFilter.GaussianBlur(2)))

  # 4. Crisp hyper-vibrant 3D icon on top
  out.alpha_composite(vivid, (pad, pad))
  return out


def _load_bold_font(size: int):
  fonts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
  for p in (
      r"C:\Windows\Fonts\segoeuib.ttf",
      os.path.join(fonts_dir, "Manrope-ExtraBold.ttf"),
      os.path.join(fonts_dir, "Montserrat-ExtraBold.ttf"),
      r"C:\Windows\Fonts\arialbd.ttf",
  ):
    if os.path.isfile(p):
      return ImageFont.truetype(p, size)
  return ImageFont.load_default()


def _render_glossy_vector_star_orb(size: int, top_rgb: tuple[int, int, int], bot_rgb: tuple[int, int, int]) -> Image.Image:
  """Pure geometric 2x-supersampled glossy 3D orb with vector 5-point star (ZERO missing-glyph '□' risk!)."""
  ss = size * 2
  yy, xx = np.mgrid[0:ss, 0:ss].astype(np.float32)
  cx, cy, rad = ss * 0.5, ss * 0.5, ss * 0.44
  dx, dy = (xx - cx) / rad, (yy - cy) / rad
  r2 = dx * dx + dy * dy
  inside = r2 <= 1.0
  nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
  ndotl = np.clip(-0.38 * dx - 0.45 * dy + 0.81 * nz, 0.0, 1.0)
  spec = np.power(np.clip(-0.22 * dx - 0.34 * dy + 0.91 * nz, 0.0, 1.0), 18.0) * 150.0
  rim = np.power(np.clip(1.0 - nz, 0.0, 1.0), 3.0) * 45.0
  arr = np.zeros((ss, ss, 4), dtype=np.uint8)
  for ci in range(3):
    base = bot_rgb[ci] + (top_rgb[ci] - bot_rgb[ci]) * (0.28 + 0.72 * ndotl)
    arr[:, :, ci] = np.clip(base + spec + rim, 0, 255).astype(np.uint8)
  edge_aa = np.clip((1.0 - np.sqrt(r2)) * 28.0, 0.0, 1.0)
  arr[:, :, 3] = np.where(inside, (edge_aa * 255.0).astype(np.uint8), 0)
  orb = Image.fromarray(arr)
  d = ImageDraw.Draw(orb)
  r_out, r_in = ss * 0.24, ss * 0.105
  pts_sh, pts_fg = [], []
  for pi in range(10):
    ang = math.radians(-90 + pi * 36)
    rr = r_out if pi % 2 == 0 else r_in
    px, py = cx + math.cos(ang) * rr, cy + math.sin(ang) * rr
    pts_sh.append((px + 3, py + 6))
    pts_fg.append((px, py))
  d.polygon(pts_sh, fill=(8, 12, 24, 125))
  d.polygon(pts_fg, fill=(255, 252, 238, 255))
  return _add_soft_drop_shadow(orb.resize((size, size), Image.Resampling.LANCZOS))


def fetch_fluent_3d_icon(key: str, size: int = 200) -> Image.Image:
  cache_k = (key, size)
  cached = _ICON_MEM_CACHE.get(cache_k)
  if cached is not None:
    return cached
  with _ICON_LOCK:
    return _fetch_fluent_3d_icon_unlocked(key, size)


def _fetch_fluent_3d_icon_unlocked(key: str, size: int = 200) -> Image.Image:
  cache_k = (key, size)
  if cache_k in _ICON_MEM_CACHE:
    return _ICON_MEM_CACHE[cache_k]

  os.makedirs(ICONS_CACHE_DIR, exist_ok=True)
  local_png = os.path.join(ICONS_CACHE_DIR, f"{key}.png")

  if key not in _FAILED_ICON_KEYS and not (os.path.isfile(local_png) and os.path.getsize(local_png) > 1500):
    spec = FLUENT_3D_CATALOG.get(key)
    if spec:
      print(f"     [3D Icon] Downloading '{key}'...", flush=True)
      folder, slug, has_skin = spec
      enc_folder = quote(folder)
      rel_paths = (
          [
              f"{enc_folder}/Default/3D/{slug}_3d_default.png",
              f"{enc_folder}/Light/3D/{slug}_3d_light.png",
              f"{enc_folder}/3D/{slug}_3d.png",
          ]
          if has_skin
          else [
              f"{enc_folder}/3D/{slug}_3d.png",
              f"{enc_folder}/Default/3D/{slug}_3d_default.png",
          ]
      )
      bases = (
          "https://raw.githubusercontent.com/microsoft/fluentui-emoji/main/assets/",
          "https://cdn.jsdelivr.net/gh/microsoft/fluentui-emoji@main/assets/",
      )
      for base_u in bases:
        saved = False
        for rp in rel_paths:
          try:
            r = _HTTP.get(base_u + rp, timeout=(4, 8))
            if r.status_code == 200 and len(r.content) > 1500 and r.content[:4] == b"\x89PNG":
              with open(local_png, "wb") as f:
                f.write(r.content)
              saved = True
              break
          except Exception:
            continue
        if saved:
          break

  if os.path.isfile(local_png) and os.path.getsize(local_png) > 1500:
    try:
      raw = Image.open(local_png).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
      final_im = _stylize_modern_3d_icon(raw)
      _ICON_MEM_CACHE[cache_k] = final_im
      return final_im
    except Exception:
      pass

  _FAILED_ICON_KEYS.add(key)
  fb = _render_glossy_vector_star_orb(size, (255, 228, 120), (228, 152, 24))
  _ICON_MEM_CACHE[cache_k] = fb
  return fb


def render_glossy_rupee_coin(palette: str = "GOLD", size: int = 136) -> Image.Image:
  cache_k = (f"coin_{palette}", size)
  cached = _ICON_MEM_CACHE.get(cache_k)
  if cached is not None:
    return cached
  with _ICON_LOCK:
    if cache_k in _ICON_MEM_CACHE:
      return _ICON_MEM_CACHE[cache_k]
    return _render_glossy_rupee_coin_unlocked(palette, size)


def _render_glossy_rupee_coin_unlocked(palette: str = "GOLD", size: int = 136) -> Image.Image:
  cache_k = (f"coin_{palette}", size)

  pal_map = {
      "GOLD": ((255, 244, 168), (224, 152, 18), (146, 88, 8), (255, 252, 225)),
      "GREEN": ((156, 255, 198), (16, 174, 86), (8, 92, 46), (235, 255, 242)),
      "RED": ((255, 150, 162), (214, 24, 48), (118, 12, 26), (255, 238, 242)),
  }
  top_c, bot_c, rim_c, ink_c = pal_map.get(palette.upper(), pal_map["GOLD"])

  ss = size * 2
  yy, xx = np.mgrid[0:ss, 0:ss].astype(np.float32)
  cx, cy, rad = ss * 0.5, ss * 0.5, ss * 0.45
  dx, dy = (xx - cx) / rad, (yy - cy) / rad
  r = np.sqrt(dx * dx + dy * dy)
  inside = r <= 1.0
  nz = np.sqrt(np.clip(1.0 - r * r, 0.0, 1.0))

  diag_sheen = np.exp(-((dx + dy + 0.35) / 0.48) ** 2) * 58.0
  spec_spot = np.power(np.clip(-0.35 * dx - 0.45 * dy + 0.82 * nz, 0.0, 1.0), 14.0) * 115.0
  ring_groove = (r > 0.78) & (r < 0.88)

  arr = np.zeros((ss, ss, 4), dtype=np.uint8)
  for ci in range(3):
    ch = bot_c[ci] + (top_c[ci] - bot_c[ci]) * (0.25 + 0.75 * nz) + diag_sheen + spec_spot
    ch = np.where(ring_groove, ch * 0.82 + rim_c[ci] * 0.18, ch)
    ch = np.where(r >= 0.88, ch * 0.72 + top_c[ci] * 0.28, ch)
    arr[:, :, ci] = np.clip(ch, 0, 255).astype(np.uint8)
  aa = np.clip((1.0 - r) * 32.0, 0.0, 1.0)
  arr[:, :, 3] = np.where(inside, (aa * 255.0).astype(np.uint8), 0)

  coin = Image.fromarray(arr)
  d = ImageDraw.Draw(coin)
  fnt = _load_bold_font(int(ss * 0.52))
  bb = d.textbbox((0, 0), "₹", font=fnt)
  tx, ty = (ss - (bb[2] - bb[0])) // 2 - bb[0], (ss - (bb[3] - bb[1])) // 2 - bb[1] - 4
  d.text((tx + 4, ty + 6), "₹", font=fnt, fill=(*rim_c, 185))
  d.text((tx, ty), "₹", font=fnt, fill=(*ink_c, 255))

  glow_map = {"GOLD": (255, 212, 56), "GREEN": (46, 244, 142), "RED": (255, 68, 104)}
  out = _stylize_modern_3d_icon(
      coin.resize((size, size), Image.Resampling.LANCZOS),
      glow_rgb=glow_map.get(palette.upper(), (255, 212, 56)),
      sat_boost=1.22,
      contrast_boost=1.10,
  )
  _ICON_MEM_CACHE[cache_k] = out
  return out


def parse_hex_rgb(hex_str: str, fallback: tuple[int, int, int] = (255, 214, 78)) -> tuple[int, int, int]:
  s = str(hex_str or "").strip().lstrip("#")
  if len(s) == 6 and all(c in "0123456789abcdefABCDEF" for c in s):
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
  return fallback


# =============================================================================
# 3. 6 MODERN PROGRESSIVE DRAW-ON VECTOR ARROW STYLES (NO STUBBY BLOCK ARROWS!)
# =============================================================================
def _sample_cubic_bezier(p0, p1, p2, p3, n: int = 36) -> list[tuple[float, float]]:
  pts = []
  for i in range(n + 1):
    t = i / float(n)
    mt = 1.0 - t
    x = (mt ** 3) * p0[0] + 3 * (mt ** 2) * t * p1[0] + 3 * mt * (t ** 2) * p2[0] + (t ** 3) * p3[0]
    y = (mt ** 3) * p0[1] + 3 * (mt ** 2) * t * p1[1] + 3 * mt * (t ** 2) * p2[1] + (t ** 3) * p3[1]
    pts.append((x, y))
  return pts


def _sample_quad_bezier(p0, p1, p2, n: int = 32) -> list[tuple[float, float]]:
  pts = []
  for i in range(n + 1):
    t = i / float(n)
    mt = 1.0 - t
    x = (mt ** 2) * p0[0] + 2 * mt * t * p1[0] + (t ** 2) * p2[0]
    y = (mt ** 2) * p0[1] + 2 * mt * t * p1[1] + (t ** 2) * p2[1]
    pts.append((x, y))
  return pts


def pick_arrow_style_for_situation(preset_key: str, slot_u: str = "MORNING", seed: int = 0) -> str:
  k = str(preset_key or "").upper()
  if slot_u in ("PINK_BULLETIN", "OWLS_BOX"):
    return ["SKETCH_MARKER", "LOOP_SWOOP", "ARC_EDITORIAL", "DOUBLE_CHEVRON"][seed % 4]
  if k in ("LOSS", "PROFIT", "MONEY_IDEA", "BULLION_GOLD", "TECH_AI", "PHONE_TECH_HACK", "COURT_BAN_LEGAL"):
    return "ELBOW_HUD" if (seed % 2 == 0) else "DOUBLE_CHEVRON"
  if k in ("TRAVEL_DISRUPT", "TRAVEL_ESCAPE", "WEATHER_COLD", "WEATHER_RAIN", "WEATHER_HOT", "MARITIME_CRISIS", "SPACE_COSMOS"):
    return "DOTTED_ROUTE"
  if k in ("BORDER_MILITARY", "SPORTS_WIN", "SPORTS_COLLAPSE", "SPORTS_RACKET", "SPORTS_FOOTBALL"):
    return "LOOP_SWOOP" if (seed % 2 == 0) else "ARC_EDITORIAL"
  return ["LOOP_SWOOP", "ARC_EDITORIAL", "ELBOW_HUD", "DOUBLE_CHEVRON"][seed % 4]


def build_arrow_geometry(
    target_box: tuple[int, int, int, int],
    point_up: bool,
    face_boxes: list[tuple[int, int, int, int]],
    style: str = "LOOP_SWOOP",
    color_rgb: tuple[int, int, int] = (255, 214, 78),
    forbidden_boxes: Optional[list[tuple[int, int, int, int]]] = None,
) -> dict:
  """Dynamically picks the cleanest open approach (BELOW->UP, ABOVE->DOWN, RIGHT->LEFT, LEFT->RIGHT) avoiding faces & headlines."""
  tx1, ty1, tx2, ty2 = target_box
  st = str(style or "LOOP_SWOOP").upper()
  if st not in VALID_ARROW_STYLES:
    st = "LOOP_SWOOP"

  forb_list = list(forbidden_boxes or [])
  left_tip_x = max(76, min(420, tx1 + int((tx2 - tx1) * 0.22)))
  right_tip_x = max(460, min(840, tx1 + int((tx2 - tx1) * 0.72)))
  mid_y = (ty1 + ty2) // 2

  # Candidate approaches: (name, is_up, tip_x, tip_y, tail_x, tail_y, side_dir)
  cands = []
  # 1. From BELOW pointing UP (ideal when open space exists below slab, e.g. y < 1220)
  if ty2 + 125 <= 1350:
    by_tail = min(1345, ty2 + 205)
    cands.append(("BELOW_L", True, left_tip_x, ty2 + 16, max(72, left_tip_x - 85), by_tail, -1.0))
    cands.append(("BELOW_R", True, right_tip_x, ty2 + 16, min(880, right_tip_x + 85), by_tail, 1.0))
  # 2. From ABOVE pointing DOWN (only wins if clear of headline & faces)
  if ty1 - 125 >= 275:
    ay_tail = max(280, ty1 - 195)
    cands.append(("ABOVE_L", False, left_tip_x, ty1 - 16, max(72, left_tip_x - 85), ay_tail, -1.0))
    cands.append(("ABOVE_R", False, right_tip_x, ty1 - 16, min(880, right_tip_x + 85), ay_tail, 1.0))
  # 3. From RIGHT pointing LEFT (great for compact single-line slabs!)
  if tx2 + 150 <= 935:
    cands.append(("RIGHT", True, tx2 + 16, mid_y, min(925, tx2 + 195), min(1320, mid_y + 95), 1.0))
  # 4. From LEFT pointing RIGHT
  if tx1 - 150 >= 44:
    cands.append(("LEFT", True, tx1 - 16, mid_y, max(54, tx1 - 195), min(1320, mid_y + 95), -1.0))

  if not cands:
    cands.append(("FALLBACK", True, left_tip_x, min(1290, ty2 + 14), max(72, left_tip_x - 75), min(1345, ty2 + 165), -1.0))

  def _score_cand(c):
    _, is_u, tpx, tpy, tlx, tly, _ = c
    bx1, by1 = min(tpx, tlx) - 24, min(tpy, tly) - 24
    bx2, by2 = max(tpx, tlx) + 24, max(tpy, tly) + 24
    path_rect = (int(bx1), int(by1), int(bx2), int(by2))
    pen = 0.0
    for fb in face_boxes:
      ov = _overlap_area(path_rect, fb)
      if ov > 0:
        pen += 800.0 + ov * 0.02
    for hb in forb_list:
      ov = _overlap_area(path_rect, hb)
      if ov > 0:
        pen += 1200.0 + ov * 0.03  # Never shoot through the headline!
    if is_u == point_up:
      pen -= 10.0
    return pen

  best = min(cands, key=_score_cand)
  _, point_up, tip_x, tip_y, tail_x, tail_y, side_dir = best

  # Build polyline path per style
  if st == "LOOP_SWOOP":
    # Swooping loop-de-loop curve matching user's sketched modern editorial arrow!
    mid_x = tail_x - side_dir * 26
    mid_y = (tail_y + tip_y) * 0.52
    loop_r = 34.0
    p_tail = (float(tail_x), float(tail_y))
    p_entry = (mid_x + side_dir * loop_r * 0.4, mid_y + (26 if point_up else -26))
    p_top_l = (mid_x - side_dir * loop_r * 1.15, mid_y - (18 if point_up else -18))
    p_cross = (mid_x + side_dir * loop_r * 0.85, mid_y - (4 if point_up else -4))
    p_tip = (float(tip_x), float(tip_y))
    pts = (
        _sample_quad_bezier(p_tail, (tail_x - side_dir * 55, (tail_y + mid_y) * 0.5), p_entry, 14)
        + _sample_cubic_bezier(p_entry, (mid_x + side_dir * 56, mid_y - (44 if point_up else -44)), p_top_l, p_cross, 20)[1:]
        + _sample_quad_bezier(p_cross, (tip_x - side_dir * 42, (mid_y + tip_y) * 0.5), p_tip, 14)[1:]
    )
  elif st == "ELBOW_HUD":
    elbow_x = tail_x
    elbow_y = tip_y + (58 if point_up else -58)
    pts = []
    for k in range(18):
      t = k / 17.0
      pts.append((tail_x + (elbow_x - tail_x) * t, tail_y + (elbow_y - tail_y) * t))
    for k in range(1, 18):
      t = k / 17.0
      pts.append((elbow_x + (tip_x - elbow_x) * t, elbow_y + (tip_y - elbow_y) * t))
  else:
    # Smooth expressive Bezier arc for ARC_EDITORIAL, DOTTED_ROUTE, DOUBLE_CHEVRON, SKETCH_MARKER
    ctrl_x = (tail_x + tip_x) * 0.5 - side_dir * 96
    ctrl_y = (tail_y + tip_y) * 0.5
    pts = _sample_quad_bezier((float(tail_x), float(tail_y)), (ctrl_x, ctrl_y), (float(tip_x), float(tip_y)), 36)

  return {
      "style": st,
      "pts": pts,
      "color": color_rgb,
      "point_up": point_up,
  }


def draw_animated_vector_arrow(
    frame_rgba: Image.Image,
    geom: dict,
    t_norm: float,
    alpha_01: float = 1.0,
) -> None:
  """Draws a crisp anti-aliased modern vector arrow progressively from tail to tip with subtle pulse."""
  if not geom or alpha_01 <= 0.02:
    return
  pts = geom.get("pts") or []
  if len(pts) < 4:
    return
  st = geom.get("style", "LOOP_SWOOP")
  col = geom.get("color", (255, 214, 78))

  # Draw-on over first 22% of visible window; gentle breathing nudge while held
  draw_p = min(1.0, max(0.06, t_norm / 0.22))
  n_vis = max(2, int(round(len(pts) * draw_p)))
  vis_pts = pts[:n_vis]

  pulse = math.sin(t_norm * 5.0 * math.pi)
  nudge_y = int(6 * pulse) if draw_p >= 0.99 else 0
  shifted_raw = [(p[0], p[1] + nudge_y) for p in vis_pts]
  fw, fh = frame_rgba.size
  pad_bb = 68
  bx1 = max(0, int(min(p[0] for p in shifted_raw)) - pad_bb)
  by1 = max(0, int(min(p[1] for p in shifted_raw)) - pad_bb)
  bx2 = min(fw, int(max(p[0] for p in shifted_raw)) + pad_bb)
  by2 = min(fh, int(max(p[1] for p in shifted_raw)) + pad_bb)
  if bx2 <= bx1 + 4 or by2 <= by1 + 4:
    return
  shifted = [(x - bx1, y - by1) for x, y in shifted_raw]

  ov = Image.new("RGBA", (bx2 - bx1, by2 - by1), (0, 0, 0, 0))
  d = ImageDraw.Draw(ov)

  sh_a = int(130 * alpha_01)
  glow_a = int(95 * alpha_01)
  main_a = int(248 * alpha_01)
  core_a = int(215 * alpha_01)

  if st == "DOUBLE_CHEVRON":
    tip = shifted[-1]
    prev = shifted[-min(len(shifted), 4)]
    ang = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
    for ci, back in enumerate((0.0, 28.0)):
      cx = tip[0] - math.cos(ang) * (back - 7.0 * pulse)
      cy = tip[1] - math.sin(ang) * (back - 7.0 * pulse)
      ca = int(main_a * (1.0 if ci == 0 else 0.72))
      for side in (-1.0, 1.0):
        wa = ang + math.pi + side * 0.62
        p_w = (cx + math.cos(wa) * 34, cy + math.sin(wa) * 34)
        d.line([(cx + 3, cy + 5), (p_w[0] + 3, p_w[1] + 5)], fill=(4, 8, 18, int(ca * 0.55)), width=12, joint="curve")
        d.line([(cx, cy), p_w], fill=(*col, ca), width=9, joint="curve")
        d.line([(cx, cy), p_w], fill=(255, 252, 236, int(ca * 0.85)), width=3, joint="curve")
    frame_rgba.alpha_composite(ov, (bx1, by1))
    return

  if st == "DOTTED_ROUTE":
    phase_off = int(t_norm * 18) % 3
    for pi, (px, py) in enumerate(shifted[:-2]):
      if (pi + phase_off) % 3 == 0:
        d.ellipse([px - 6, py - 4, px + 8, py + 10], fill=(4, 8, 18, sh_a))
        d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(*col, main_a))
  else:
    sh_pts = [(x + 4, y + 6) for x, y in shifted]
    d.line(sh_pts, fill=(4, 8, 18, sh_a), width=14, joint="curve")
    d.line(shifted, fill=(*col, glow_a), width=16, joint="curve")
    d.line(shifted, fill=(*col, main_a), width=8, joint="curve")
    d.line(shifted, fill=(255, 252, 238, core_a), width=3, joint="curve")
    if st == "SKETCH_MARKER":
      off_pts = [(x + 3, y - 3) for x, y in shifted]
      d.line(off_pts, fill=(*col, int(main_a * 0.55)), width=4, joint="curve")
    if st == "ELBOW_HUD":
      ox, oy = shifted[0]
      pr = int(12 + 5 * abs(pulse))
      d.ellipse([ox - pr, oy - pr, ox + pr, oy + pr], outline=(*col, int(main_a * 0.6)), width=3)
      d.ellipse([ox - 7, oy - 7, ox + 7, oy + 7], fill=(255, 252, 238, main_a))

  if len(shifted) >= 2:
    tip = shifted[-1]
    prev = shifted[-min(len(shifted), 4)]
    ang = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
    head_len = 30.0
    wings = []
    for side in (-1.0, 1.0):
      wa = ang + math.pi + side * 0.56
      wings.append((tip[0] + math.cos(wa) * head_len, tip[1] + math.sin(wa) * head_len))
    for w_pt in wings:
      d.line([(tip[0] + 4, tip[1] + 6), (w_pt[0] + 4, w_pt[1] + 6)], fill=(4, 8, 18, sh_a), width=12, joint="curve")
      d.line([tip, w_pt], fill=(*col, main_a), width=8, joint="curve")
      d.line([tip, w_pt], fill=(255, 252, 238, core_a), width=3, joint="curve")

  frame_rgba.alpha_composite(ov, (bx1, by1))


# Backward-compatible wrappers (so legacy callers never break)
def render_3d_slanted_arrow(point_up: bool = True, size: int = 148) -> dict:
  return {"point_up": point_up, "size": size, "style": "LOOP_SWOOP"}


def composite_slanted_arrow_on_frame(
    frame_rgba: Image.Image,
    arrow_img,
    target_box: tuple[int, int, int, int],
    point_up: bool,
    t_norm: float,
    alpha_01: float = 1.0,
    face_boxes: Optional[list[tuple[int, int, int, int]]] = None,
    color_rgb: tuple[int, int, int] = (255, 214, 78),
) -> None:
  st = arrow_img.get("style", "LOOP_SWOOP") if isinstance(arrow_img, dict) else "LOOP_SWOOP"
  geom = build_arrow_geometry(target_box, point_up, face_boxes or [], style=st, color_rgb=color_rgb)
  draw_animated_vector_arrow(frame_rgba, geom, t_norm, alpha_01=alpha_01)


# =============================================================================
# 4. 16-SCENARIO CLASSIFIER + 10x KINETIC 3D EMOTICONS WITH MICRO-PARTICLES
# =============================================================================
def classify_3d_situation(
    title_txt: str,
    section_label: str = "",
    narration: str = "",
    region: str = "",
    slot_u: str = "MORNING",
    override_preset: str = "",
) -> tuple[str, str]:
  """Honors Gemini's `override_preset` when valid; falls back to accurate 31-scenario classifier."""
  sfx_by_preset = {
      "CHEEKY_SNUB": "disappointed", "SPORTS_COLLAPSE": "disappointed", "SPORTS_WIN": "cheer",
      "SPORTS_RACKET": "cheer", "SPORTS_FOOTBALL": "cheer",
      "BULLION_GOLD": "coin", "LOSS": "alert", "PROFIT": "coin", "MONEY_IDEA": "coin",
      "TRAGEDY_SOLEMN": "heartbeat", "TRAVEL_DISRUPT": "screech", "MARITIME_CRISIS": "heartbeat",
      "BORDER_MILITARY": "wardrum", "COURT_BAN_LEGAL": "slam", "ANGER_QUESTIONS": "gasp",
      "TECH_AI": "interface", "PHONE_TECH_HACK": "interface", "SPACE_COSMOS": "whoosh",
      "GAMING_MUSIC": "levelup", "FANTASY_CHAOS": "sparkle", "INDIE_CINEMA": "chime",
      "OTT_CINEMA": "sparkle", "ASTROLOGY_RASHI": "bells", "HERBAL_REMEDY": "heartwarm",
      "WEATHER_RAIN": "rain", "WEATHER_HOT": "wind", "WEATHER_COLD": "wind",
      "FOOD_CULINARY": "cooking", "BEAUTY_GLOW": "sparkle", "SELFIE_CAMERA": "sparkle",
      "FASHION_STYLE": "sparkle", "TRAVEL_ESCAPE": "wind", "HERO_TRIUMPH": "achievement",
      "URGENT_ALERT": "slam",
      "GLOBAL_BROADCAST": "interface", "MEDIA_VIRAL_BUZZ": "whoosh",
      "SCIENCE_DNA_DISCOVERY": "sparkle", "TRAFFIC_TRANSIT_ALERT": "screech",
      "BANK_VAULT_HEIST": "slam", "BULL_BEAR_MARKET": "coin",
      "BUDGET_WALLET_SQUEEZE": "alert", "SPORTS_BOXING_COMBAT": "impact",
      "SPORTS_RACING_SPEED": "whoosh", "COSMIC_ECLIPSE_TAROT": "bells",
      "BEAUTY_MAKEUP_GLAM": "sparkle", "FASHION_RUNWAY_DRAPE": "sparkle",
      "CINEMA_THEATRE_NIGHT": "chime", "HERO_RISING_PHOENIX": "achievement",
  }
  ov_u = str(override_preset or "").strip().upper()
  if ov_u in VALID_PRESETS:
    return ov_u, sfx_by_preset.get(ov_u, "slam")

  reg = str(region or "").upper()
  hl = str(title_txt or "")
  sec_clean = str(section_label or "")
  narr_clean = re.sub(r"\b(?:follow\s+)?the\s+ai\s+newsroom\b", "", str(narration or "")[:320], flags=re.I)
  blob = f"{hl} {sec_clean} {narr_clean}"

  if ":P" in hl.upper() or re.search(r"\b(snub|snubs|snubbed|troll|trolled|roast)\b", hl, re.I):
    return "CHEEKY_SNUB", "disappointed"

  if re.search(r"\b(badminton|shuttle|sindhu|lakshya|satwik|chirag|tennis|table\s+tennis|racket)\b", blob, re.I):
    return "SPORTS_RACKET", "cheer"
  if re.search(r"\b(ronaldo|messi|mbappe|football|soccer|mohun\s+bagan|east\s+bengal|isl|derby|premier\s+league|ucl|fifa|goal|striker)\b", blob, re.I):
    return "SPORTS_FOOTBALL", "cheer"
  is_sports = (
      reg == "SPORTS_OTT"
      or bool(re.search(r"\b(cricket|ipl|wpl|kkr|rcb|csk|bcci|icc|odi|t20|test\s+match|wicket|century|innings|cuttack|barabati|eden\s+gardens|stokes|kohli|rohit|bumrah|gill|mandhana|chess|gukesh)\b", blob, re.I))
  )
  if is_sports:
    if re.search(r"\b(collapse|collapsed|all\s+out|defeat|lost|thrashing|shock|crash\s+out|slump|bowled\s+out|duck|disappoint)\b", blob, re.I):
      return "SPORTS_COLLAPSE", "disappointed"
    return "SPORTS_WIN", "cheer"

  if re.search(r"\b(spacecraft|mercury|bepicolombo|isro|nasa|esa|jaxa|orbit|planet|rocket|satellite|moon|mars|asteroid|cosmos|galaxy|telescope)\b", blob, re.I):
    return "SPACE_COSMOS", "whoosh"
  if re.search(r"\b(gta\s*6|gta|video\s+game|gaming|esports|playstation|xbox|soundtrack|music\s+score|album|concert|spotify|duo\s+scores)\b", blob, re.I):
    return "GAMING_MUSIC", "levelup"
  if re.search(r"\b(battery|storage|smartphone|phone\s+slow|phone\s+hack|charging|android|iphone|cache|app\s+drain)\b", blob, re.I):
    return "PHONE_TECH_HACK", "interface"
  if reg == "ASTROLOGY" or re.search(r"\b(rashi|rashifal|zodiac|panchang|rahu\s+kaal|mesh|brisha|karkat|singha|kanya|makar)\b", blob, re.I):
    return "ASTROLOGY_RASHI", "bells"
  if reg == "REMEDY" or re.search(r"\b(remedy|throat|cough|gargle|ajwain|tulsi|ginger|honey|mulethi|kadha|acidity|bloat|sleep\s+reset)\b", blob, re.I):
    return "HERBAL_REMEDY", "heartwarm"

  if reg == "BULLION" or re.search(r"\b(gold\s+rate|gold,\s*silver|silver\s+rate|platinum|diamond|bullion|jewellery|24k|22k|gold\s+window|gold\s+surges)\b", blob, re.I):
    return "BULLION_GOLD", "coin"

  is_money = (
      reg == "MARKETS"
      or bool(re.search(r"\b(dalal\s+street|nifty|sensex|markets?|share\s+market|stock\s+market|stocks?|rupee|crore|lakh|sip|mutual\s+fund|budget|salary|income|profit|loss|fine|penalty|scam|looted|fraud|tax|bill|fare|price)\b|₹", blob, re.I))
  )
  if is_money:
    if re.search(r"\b(lower|closes?\s+lower|down|slip|slips|slipped|red|fall|falls|fell|drop|drops|crash|bleeds?|loss|losses|deficit|penalty|fine|scam|looted|fraud|tax\s+hike|avoid|dip)\b", blob, re.I):
      return "LOSS", "alert"
    if re.search(r"\b(higher|closes?\s+higher|rally|surge|jump|gain|gainers|bull|record\s+high|profit|profits|buy\s+on\s+dips|up\s+\d|green)\b", blob, re.I):
      return "PROFIT", "coin"
    return "MONEY_IDEA", "coin"

  if re.search(r"\b(bus\s+crash|lives\s+lost|death\s+toll|passes?\s+away|passed\s+away|died\s+at|obituary|funeral|mourns?|fatal|tragedy|miners?\s+trapped|bodies\s+recovered)\b", blob, re.I):
    return "TRAGEDY_SOLEMN", "heartbeat"
  if re.search(r"\b(flights?\s+cancel|cancelled|airport|fog\s+grounds|indigo|air\s+india|dgca|runway|metro\s+halt|train\s+cancel|freight\s+suspended|stranded)\b", blob, re.I):
    return "TRAVEL_DISRUPT", "screech"
  if re.search(r"\b(tanker|tankers|oil\s+ship|vessel|strait\s+of\s+hormuz|missing\s+at\s+sea|maritime|naval|cargo\s+ship)\b", blob, re.I):
    return "MARITIME_CRISIS", "heartbeat"
  if re.search(r"\b(bunkers?|benapole|border|bsf|bgb|troops|army|military|airstrike|missile|war|invasion|shelling|ceasefire|security\s+alert)\b", blob, re.I):
    return "BORDER_MILITARY", "wardrum"
  if re.search(r"\b(banned|ban\b|supreme\s+court|high\s+court|verdict|jailed|prison|jail\s+term|law\b|bill\s+passed|arrested|summoned|legal|probe|court\s+order)\b", blob, re.I):
    return "COURT_BAN_LEGAL", "slam"
  if (
      "?!" in hl
      or re.search(r"\b(no\s+answers?|who\s+is\s+to\s+blame|outrage|fury|protest|burning|scandal|accountability|murdered|justice\?|actually\?)\b", blob, re.I)
      or ("?" in hl and re.search(r"\b(fail|wrong|trap|poison|burns|shut|crisis|why)\b", blob, re.I))
  ):
    return "ANGER_QUESTIONS", "gasp"
  if re.search(r"\b(chatgpt|openai|nvidia|meta\s+glasses|smart\s+glasses|artificial\s+intelligence|\bai\b|cyber|apk|upi\s+scam|chip|tech|software|data\s+risk)\b", blob, re.I):
    return "TECH_AI", "interface"

  if reg == "WEATHER" or re.search(r"\b(weather|chill|cold\s+wave|fog|mist|rain|monsoon|cyclone|heatwave|temperature|°c)\b", blob, re.I):
    if re.search(r"\b(rain|storm|cyclone|monsoon|shower|flood)\b", blob, re.I):
      return "WEATHER_RAIN", "rain"
    if re.search(r"\b(heatwave|scorching|hot|summer\s+heat)\b", blob, re.I):
      return "WEATHER_HOT", "wind"
    return "WEATHER_COLD", "wind"

  if reg in ("CULINARY", "EATING_HABITS") or re.search(r"\b(dinner|kitchen|recipe|roll|khichuri|pulao|chaat|soup|food|eating|nutrition|snack)\b", blob, re.I):
    return "FOOD_CULINARY", "cooking"

  if reg == "ANIME" or re.search(r"\b(litrpg|isekai|dungeon|cultivation|xianxia|anime|manga|magic\s+system|fantasy\s+chaos|solo\s+leveling|frieren)\b", blob, re.I):
    return "FANTASY_CHAOS", "sparkle"
  if reg == "OTT" or re.search(r"\b(ott|cinema|film|movie|web\s+series|netflix|hoichoi|prime\s+video|rating|/10)\b", blob, re.I):
    if re.search(r"\b(indie|drama|emotional|art[\s-]house|bengali\s+cinema|malayalam|slice[\s-]of[\s-]life|review)\b", blob, re.I):
      return "INDIE_CINEMA", "chime"
    return "OTT_CINEMA", "sparkle"

  if reg == "SELFIE":
    return "SELFIE_CAMERA", "sparkle"
  if reg == "FASHION":
    return "FASHION_STYLE", "sparkle"
  if reg == "TRAVEL":
    return "TRAVEL_ESCAPE", "wind"
  if reg in ("WOMEN_WINS", "COMEBACK", "LADIES_GYM"):
    return "HERO_TRIUMPH", "achievement"
  if re.search(r"\b(boxing|ufc|mma|wrestling|karate|fencing|knockout|punch|heavyweight)\b", blob, re.I):
    return "SPORTS_BOXING_COMBAT", "impact"
  if re.search(r"\b(formula\s*1|f1\b|grand\s+prix|motorsport|racing|chess|gukesh|archery|javelin|bowling|marathon|sprint)\b", blob, re.I):
    return "SPORTS_RACING_SPEED", "whoosh"
  if re.search(r"\b(dna|gene|microscope|vaccine|medical\s+breakthrough|cancer\s+cure|biotech|lab\s+discover|scientist)\b", blob, re.I):
    return "SCIENCE_DNA_DISCOVERY", "sparkle"
  if re.search(r"\b(metro|bullet\s+train|vande\s+bharat|traffic|highway|toll|commut|expressway|signal)\b", blob, re.I):
    return "TRAFFIC_TRANSIT_ALERT", "screech"
  if re.search(r"\b(heist|vault|siphoned|money\s+launder|bank\s+fraud|rbi\s+fine|ed\s+raid|seized\s+cash|crore\s+scam)\b", blob, re.I):
    return "BANK_VAULT_HEIST", "slam"
  if re.search(r"\b(bull\s+run|bear\s+market|sensex\s+surge|nifty\s+rally|ipo\s+boom|market\s+crash)\b", blob, re.I):
    return "BULL_BEAR_MARKET", "coin"
  if re.search(r"\b(inflation|emi\s+hike|credit\s+card|tax\s+burden|wallet|electricity\s+bill|price\s+hike|grocery\s+bill)\b", blob, re.I):
    return "BUDGET_WALLET_SQUEEZE", "alert"
  if re.search(r"\b(satellite|diplomacy|summit|un\s+council|g20|global\s+pact|world\s+leaders|embassy|radar)\b", blob, re.I):
    return "GLOBAL_BROADCAST", "interface"
  if re.search(r"\b(viral|megaphone|broadcast|headline|newspaper|press\s+conference|social\s+media\s+storm)\b", blob, re.I):
    return "MEDIA_VIRAL_BUZZ", "whoosh"
  if re.search(r"\b(eclipse|comet|tarot|evil\s+eye|chakra|nebula|horoscope)\b", blob, re.I):
    return "COSMIC_ECLIPSE_TAROT", "bells"
  if re.search(r"\b(lipstick|makeup|kajal|eyeliner|perfume|nail\s+polish|serum|skincare|facial|mirror)\b", blob, re.I):
    return "BEAUTY_MAKEUP_GLAM", "sparkle"
  if re.search(r"\b(saree|blouse|kurti|handloom|jamdani|runway|heels|handbag|jewelry|jewellery|ribbon|stitch)\b", blob, re.I):
    return "FASHION_RUNWAY_DRAPE", "sparkle"
  if re.search(r"\b(box\s+office|theatre|theater|ticket|popcorn|filmstrip|vinyl|podcast|music\s+video|red\s+carpet)\b", blob, re.I):
    return "CINEMA_THEATRE_NIGHT", "chime"
  if re.search(r"\b(comeback|breakthrough|overcame|against\s+all\s+odds|from\s+nothing|phoenix|inspires|grassroots|medal)\b", blob, re.I):
    return "HERO_RISING_PHOENIX", "achievement"

  if reg in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL") or slot_u in ("PINK_BULLETIN", "OWLS_BOX"):
    return "BEAUTY_GLOW", "sparkle"

  return "URGENT_ALERT", "slam"


def find_safe_icon_spots(
    bg_rgb: Image.Image,
    forbidden_boxes: list[tuple[int, int, int, int]],
    icon_w: int,
    icon_h: int,
    count: int = 1,
    seed: int = 0,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
    face_boxes: Optional[list[tuple[int, int, int, int]]] = None,
    vision_layout: Optional[dict] = None,
    relax_props: bool = False,
) -> list[tuple[int, int]]:
  """Finds blank-space spots avoiding HUD, text, subtitles, Reels buttons, faces & optional focal props."""
  v_faces, v_objs = get_protected_boxes(bg_rgb, vision_layout, include_focal_objects=not relax_props)
  all_faces = list(face_boxes) if face_boxes is not None else v_faces
  for vf in v_faces:
    if vf not in all_faces:
      all_faces.append(vf)

  pad_block = 4
  pad_pick = 8
  # Face & upper-torso/cleavage boxes are ALWAYS protected — relax_props ONLY relaxes minor background YOLO objects!
  torso_blocks = expand_portrait_subject_boxes(all_faces, canvas_w, canvas_h)
  extra_blocks = list(torso_blocks) if relax_props else (v_objs + torso_blocks)

  hard_blocks = list(forbidden_boxes) + all_faces + extra_blocks + [
      (0, 0, canvas_w, 240),
      (0, 1320, canvas_w, canvas_h),
      (944, 0, canvas_w, canvas_h),
      (0, 0, 16, canvas_h),
  ]
  picked: list[tuple[int, int]] = []
  picked_boxes: list[tuple[int, int, int, int]] = []
  max_x = max(24, 944 - icon_w)
  max_y = max(248, 1310 - icon_h)

  # 1. Prioritize Gemini Vision's verified open_emoticon_boxes first
  vl = vision_layout or {}
  v_spots = [b for b in (vision_rect_to_px(r, canvas_w, canvas_h, 0) for r in (vl.get("open_emoticon_boxes") or [])) if b is not None]
  if v_spots:
    rng_v = random.Random(seed + 37)
    rng_v.shuffle(v_spots)
    for (vx1, vy1, vx2, vy2) in v_spots:
      cx = max(24, min(max_x, vx1 + max(0, ((vx2 - vx1) - icon_w) // 2)))
      cy = max(248, min(max_y, vy1 + max(0, ((vy2 - vy1) - icon_h) // 2)))
      cbox = (cx, cy, cx + icon_w, cy + icon_h)
      if any(_rect_overlaps(cbox, fb, pad=pad_block) for fb in hard_blocks):
        continue
      if any(_rect_overlaps(cbox, pb, pad=pad_pick) for pb in picked_boxes):
        continue
      picked.append((cx, cy))
      picked_boxes.append(cbox)
      if len(picked) >= count:
        return picked

  # 2. Finer saliency grid search strictly outside faces & text blocks
  sw, sh = 135, 240
  sx, sy = canvas_w / float(sw), canvas_h / float(sh)
  edge_arr = _edge_complexity_map(bg_rgb, sw, sh)
  soft_center_face = (320, 420, 760, 880)
  rng = random.Random(seed)
  candidates: list[tuple[float, int, int]] = []

  for y in range(248, max_y + 1, 36):
    for x in range(24, max_x + 1, 34):
      cand_box = (x, y, x + icon_w, y + icon_h)
      if any(_rect_overlaps(cand_box, fb, pad=pad_block) for fb in hard_blocks):
        continue
      gx1, gy1 = max(0, int(x / sx)), max(0, int(y / sy))
      gx2, gy2 = min(sw, max(gx1 + 1, int((x + icon_w) / sx))), min(sh, max(gy1 + 1, int((y + icon_h) / sy)))
      score = float(np.mean(edge_arr[gy1:gy2, gx1:gx2]))
      if not all_faces and _rect_overlaps(cand_box, soft_center_face, pad=0):
        score += 80.0
      candidates.append((score + rng.uniform(0.0, 12.0), x, y))

  candidates.sort(key=lambda item: item[0])
  for score, cx, cy in candidates:
    if count > 1 and len(picked) >= 4 and score > 140.0:
      break
    cbox = (cx, cy, cx + icon_w, cy + icon_h)
    if any(_rect_overlaps(cbox, pb, pad=pad_pick) for pb in picked_boxes):
      continue
    picked.append((cx, cy))
    picked_boxes.append(cbox)
    if len(picked) >= count:
      break
  return picked


def build_preset_3d_assets(
    preset_key: str,
    bg_rgb: Image.Image,
    forbidden_boxes: list[tuple[int, int, int, int]],
    seed: int = 0,
    face_boxes: Optional[list[tuple[int, int, int, int]]] = None,
    kinetic_level: str = "MAX_10X",
    vision_layout: Optional[dict] = None,
    motion_override: str = "",
) -> dict:
  rng = random.Random(seed)
  key = str(preset_key or "URGENT_ALERT").upper()
  kin = str(kinetic_level or "MAX_10X").upper()

  if key == "ANGER_QUESTIONS":
    ex_lg = fetch_fluent_3d_icon("excl_red", 168)
    qu_lg = fetch_fluent_3d_icon("quest_red", 168)
    f_ang = fetch_fluent_3d_icon("face_angry", 162)
    f_thk = fetch_fluent_3d_icon("face_thinking", 162)
    spots = find_safe_icon_spots(
        bg_rgb, forbidden_boxes, icon_w=178, icon_h=178, count=7, seed=seed,
        face_boxes=face_boxes, vision_layout=vision_layout,
    )
    if not spots:
      spots = find_safe_icon_spots(
          bg_rgb, face_boxes or [], icon_w=160, icon_h=160, count=4, seed=seed + 19,
          face_boxes=face_boxes, vision_layout=vision_layout, relax_props=True,
      )
    items = []
    for idx, (sx, sy) in enumerate(spots):
      sp, knd = (f_ang, "EXCL") if idx == 0 else ((f_thk, "QUES") if idx == 1 else ((ex_lg, "EXCL") if idx % 2 == 0 else (qu_lg, "QUES")))
      items.append({
          "kind": knd,
          "img": sp.rotate(rng.uniform(-16.0, 16.0), resample=Image.Resampling.BICUBIC, expand=True),
          "x": sx, "y": sy, "delay": round(idx * 0.055, 3),
      })
    return {"preset": key, "kinetic": kin, "choreography": "FURY_SCATTER", "scatter_items": items}

  if key == "MONEY_IDEA":
    coin = render_glossy_rupee_coin("GOLD", 124)
    sprites, cw, ch, choreo = [coin, coin, coin, fetch_fluent_3d_icon("face_cool", 140), fetch_fluent_3d_icon("bulb", 130)], 310, 228, "MONEY_CLINK"
  elif key == "PROFIT":
    coin = render_glossy_rupee_coin("GREEN", 124)
    sprites, cw, ch, choreo = [coin, coin, coin, fetch_fluent_3d_icon("face_money", 144), fetch_fluent_3d_icon("chart_up", 130)], 310, 236, "COIN_FOUNTAIN"
  elif key == "LOSS":
    coin = render_glossy_rupee_coin("RED", 124)
    sprites, cw, ch, choreo = [coin, coin, coin, fetch_fluent_3d_icon("face_grimace", 144), fetch_fluent_3d_icon("chart_down", 130)], 310, 236, "COIN_TUMBLE"
  elif key == "BULLION_GOLD":
    sprites, cw, ch, choreo = [render_glossy_rupee_coin("GOLD", 132), fetch_fluent_3d_icon("gem", 164), fetch_fluent_3d_icon("face_star", 146)], 294, 226, "SHUTTER_FLASH_BURST"
  elif key == "BORDER_MILITARY":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("siren", 180), fetch_fluent_3d_icon("shield", 160), fetch_fluent_3d_icon("face_tense", 146)], 298, 226, "STROBE_BEACON"
  elif key == "COURT_BAN_LEGAL":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("scales", 178), fetch_fluent_3d_icon("prohibited", 160), fetch_fluent_3d_icon("face_shocked", 146)], 298, 226, "STAMP_SLAM_SHOCKWAVE"
  elif key == "TRAVEL_DISRUPT":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("plane", 178), fetch_fluent_3d_icon("prohibited", 150), fetch_fluent_3d_icon("face_weary", 148)], 298, 226, "STALL_RECOIL"
  elif key == "MARITIME_CRISIS":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("ship", 180), fetch_fluent_3d_icon("sos", 150), fetch_fluent_3d_icon("face_anxious", 148)], 298, 226, "WAVE_PITCH_RADAR"
  elif key == "SPORTS_COLLAPSE":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("cricket", 182), fetch_fluent_3d_icon("face_scream", 164)], 280, 222, "COLLAPSE_SHOCK"
  elif key == "SPORTS_WIN":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("trophy", 182), fetch_fluent_3d_icon("fire", 148), fetch_fluent_3d_icon("face_party", 152)], 298, 226, "CONFETTI_FOUNTAIN"
  elif key == "SPORTS_RACKET":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("badminton", 182), fetch_fluent_3d_icon("trophy", 148), fetch_fluent_3d_icon("face_party", 150)], 298, 226, "PARABOLIC_SMASH_TRAIL"
  elif key == "SPORTS_FOOTBALL":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("soccer_ball", 174), fetch_fluent_3d_icon("fire", 150), fetch_fluent_3d_icon("face_party", 150)], 298, 226, "PARABOLIC_SMASH_TRAIL"
  elif key == "SPACE_COSMOS":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("rocket", 180), fetch_fluent_3d_icon("ringed_planet", 162), fetch_fluent_3d_icon("face_star", 144)], 300, 230, "ORBIT_SLINGSHOT"
  elif key == "GAMING_MUSIC":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("video_game", 178), fetch_fluent_3d_icon("headphone", 156), fetch_fluent_3d_icon("face_mindblown", 148)], 300, 228, "BASS_BOUNCE_EQ"
  elif key == "PHONE_TECH_HACK":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("battery", 174), fetch_fluent_3d_icon("mobile_phone", 156), fetch_fluent_3d_icon("face_cool", 144)], 300, 228, "CHARGE_SURGE"
  elif key == "TECH_AI":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("robot", 178), fetch_fluent_3d_icon("bolt", 150), fetch_fluent_3d_icon("face_mindblown", 150)], 298, 226, "CHARGE_SURGE"
  elif key == "FANTASY_CHAOS":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("crossed_swords", 176), fetch_fluent_3d_icon("crystal_ball", 158), fetch_fluent_3d_icon("face_mindblown", 146)], 298, 228, "PORTAL_SWIRL"
  elif key == "INDIE_CINEMA":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("clapper_board", 180), fetch_fluent_3d_icon("star", 144), fetch_fluent_3d_icon("face_tears", 150)], 298, 226, "SPOTLIGHT_CLAP"
  elif key == "OTT_CINEMA":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("popcorn", 178), fetch_fluent_3d_icon("star", 146), fetch_fluent_3d_icon("face_star", 152)], 298, 226, "SPOTLIGHT_CLAP"
  elif key == "ASTROLOGY_RASHI":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("crystal_ball", 180), fetch_fluent_3d_icon("fest_crescent", 148), fetch_fluent_3d_icon("sparkles", 136)], 296, 226, "ZODIAC_ORBIT"
  elif key == "HERBAL_REMEDY":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("hot_beverage", 180), fetch_fluent_3d_icon("herb", 146), fetch_fluent_3d_icon("face_relieved", 148)], 296, 226, "RISING_STEAM_WISPS"
  elif key == "FOOD_CULINARY":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("pot_food", 182), fetch_fluent_3d_icon("sparkles", 128), fetch_fluent_3d_icon("face_yummy", 154)], 292, 224, "RISING_STEAM_WISPS"
  elif key == "WEATHER_COLD":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("face_cold", 180), fetch_fluent_3d_icon("snowflake", 162), fetch_fluent_3d_icon("snowflake", 64)], 280, 224, "SHIVER_SNOWFALL"
  elif key == "WEATHER_RAIN":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("cloud_rain", 188), fetch_fluent_3d_icon("face_weary", 152)], 278, 224, "TWIN_BANTER_PINGPONG"
  elif key == "WEATHER_HOT":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("face_hot", 180), fetch_fluent_3d_icon("sun", 162)], 278, 224, "SHUTTER_FLASH_BURST"
  elif key == "TRAGEDY_SOLEMN":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("candle", 180), fetch_fluent_3d_icon("folded_hands", 160)], 268, 222, "CANDLE_HALO"
    kin = "SERENE"
  elif key == "CHEEKY_SNUB":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("face_winking_tongue", 182), fetch_fluent_3d_icon("face_smirk", 154)], 274, 218, "TWIN_BANTER_PINGPONG"
  elif key == "SELFIE_CAMERA":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("camera_flash", 182), fetch_fluent_3d_icon("sparkles", 146), fetch_fluent_3d_icon("face_star", 150)], 296, 224, "SHUTTER_FLASH_BURST"
  elif key == "FASHION_STYLE":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("dress", 180), fetch_fluent_3d_icon("gem", 146), fetch_fluent_3d_icon("face_love", 150)], 296, 224, "SHUTTER_FLASH_BURST"
  elif key == "TRAVEL_ESCAPE":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("luggage", 174), fetch_fluent_3d_icon("train", 162), fetch_fluent_3d_icon("face_cool", 146)], 298, 226, "PARABOLIC_SMASH_TRAIL"
  elif key == "HERO_TRIUMPH":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("crown", 176), fetch_fluent_3d_icon("trophy", 158), fetch_fluent_3d_icon("face_party", 152)], 298, 226, "CONFETTI_FOUNTAIN"
  elif key == "BEAUTY_GLOW":
    b_var = seed % 4
    if b_var == 0:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("lipstick", 174), fetch_fluent_3d_icon("sparkles", 140), fetch_fluent_3d_icon("face_love", 148)], 292, 224, "LIPSTICK_SPARKLE_GLIDE"
    elif b_var == 1:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("bubbles", 172), fetch_fluent_3d_icon("lotion_bottle", 156), fetch_fluent_3d_icon("cherry_blossom", 120)], 290, 224, "RISING_BUBBLES_POP"
    elif b_var == 2:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("butterfly", 172), fetch_fluent_3d_icon("rose", 144), fetch_fluent_3d_icon("face_love", 148)], 292, 224, "ZIGZAG_BEAM_SWOOP"
    else:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("sparkles", 184), fetch_fluent_3d_icon("face_love", 158)], 278, 222, "TWIN_BANTER_PINGPONG"
  elif key == "GLOBAL_BROADCAST":
    g_var = seed % 3
    if g_var == 0:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("globe_asia", 184), fetch_fluent_3d_icon("satellite", 146), fetch_fluent_3d_icon("sparkles", 120)], 298, 226, "GLOBE_ZOOM_ORBIT"
    elif g_var == 1:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("antenna", 178), fetch_fluent_3d_icon("globe_asia", 152), fetch_fluent_3d_icon("siren", 136)], 296, 226, "MEGAPHONE_WAVE_BLAST"
    else:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("compass", 176), fetch_fluent_3d_icon("telescope", 154), fetch_fluent_3d_icon("globe_asia", 146)], 296, 226, "MAGNIFY_SWEEP_SCAN"
  elif key == "MEDIA_VIRAL_BUZZ":
    m_var = seed % 3
    if m_var == 0:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("megaphone", 182), fetch_fluent_3d_icon("excl_red", 146), fetch_fluent_3d_icon("face_shocked", 144)], 298, 226, "MEGAPHONE_WAVE_BLAST"
    elif m_var == 1:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("newspaper", 168), fetch_fluent_3d_icon("calendar", 144), fetch_fluent_3d_icon("sparkles", 120)], 296, 226, "DIGITAL_RAIN_CASCADE"
    else:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("magnifying_glass", 178), fetch_fluent_3d_icon("newspaper", 148), fetch_fluent_3d_icon("face_thinking", 144)], 296, 226, "MAGNIFY_SWEEP_SCAN"
  elif key == "SCIENCE_DNA_DISCOVERY":
    sc_var = seed % 3
    if sc_var == 0:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("dna", 172), fetch_fluent_3d_icon("microscope", 162), fetch_fluent_3d_icon("sparkles", 124)], 296, 226, "DIGITAL_RAIN_CASCADE"
    elif sc_var == 1:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("bolt", 176), fetch_fluent_3d_icon("microscope", 158), fetch_fluent_3d_icon("face_mindblown", 146)], 296, 226, "LIGHTNING_ZIGZAG_FLASH"
    else:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("magnifying_glass", 176), fetch_fluent_3d_icon("dna", 154), fetch_fluent_3d_icon("bulb", 140)], 296, 226, "MAGNIFY_SWEEP_SCAN"
  elif key == "TRAFFIC_TRANSIT_ALERT":
    tr_var = seed % 3
    if tr_var == 0:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("traffic_light", 180), fetch_fluent_3d_icon("stopwatch", 146), fetch_fluent_3d_icon("face_anxious", 144)], 296, 226, "TRAFFIC_LIGHT_CYCLE"
    elif tr_var == 1:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("train", 182), fetch_fluent_3d_icon("stopwatch", 144), fetch_fluent_3d_icon("bolt", 136)], 298, 226, "BULL_CHARGE_SWEEP"
    else:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("delivery_truck", 178), fetch_fluent_3d_icon("package", 146), fetch_fluent_3d_icon("warning", 140)], 296, 226, "BULL_CHARGE_SWEEP"
  elif key == "BANK_VAULT_HEIST":
    hv = seed % 4
    if hv == 0:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("locked", 178), fetch_fluent_3d_icon("money_bag", 156), fetch_fluent_3d_icon("face_shocked", 146)], 298, 226, "SAFE_DROP_SLAM"
    elif hv == 1:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("magnet", 178), render_glossy_rupee_coin("GOLD", 122), fetch_fluent_3d_icon("banknote", 146)], 300, 226, "MAGNET_COIN_PULL"
    elif hv == 2:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("key", 168), fetch_fluent_3d_icon("locked", 172), fetch_fluent_3d_icon("sparkles", 132)], 298, 226, "KEY_UNLOCK_FLASH"
    else:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("banknote", 166), render_glossy_rupee_coin("RED", 122), fetch_fluent_3d_icon("face_grimace", 146)], 298, 226, "DIGITAL_RAIN_CASCADE"
  elif key == "BULL_BEAR_MARKET":
    mv = seed % 3
    if mv == 0:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("bull", 184), fetch_fluent_3d_icon("chart_up", 148), render_glossy_rupee_coin("GREEN", 120)], 300, 228, "BULL_CHARGE_SWEEP"
    elif mv == 1:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("bar_chart", 176), fetch_fluent_3d_icon("money_bag", 156), fetch_fluent_3d_icon("face_money", 146)], 298, 228, "BAR_GRAPH_RISE"
    else:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("money_bag", 176), fetch_fluent_3d_icon("rocket", 164), fetch_fluent_3d_icon("face_cool", 144)], 298, 228, "ROCKET_VERTICAL_BLAST"
  elif key == "BUDGET_WALLET_SQUEEZE":
    wv = seed % 3
    if wv == 0:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("money_wings", 180), fetch_fluent_3d_icon("receipt", 150), fetch_fluent_3d_icon("face_weary", 148)], 298, 226, "ZIGZAG_BEAM_SWOOP"
    elif wv == 1:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("credit_card", 176), fetch_fluent_3d_icon("chart_down", 150), fetch_fluent_3d_icon("face_grimace", 148)], 298, 226, "CLIFF_DROP_LOSS"
    else:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("scissors", 174), fetch_fluent_3d_icon("banknote", 152), fetch_fluent_3d_icon("face_anxious", 146)], 298, 226, "CLASH_COLLIDE_BURST"
  elif key == "SPORTS_BOXING_COMBAT":
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("boxing_glove", 176), fetch_fluent_3d_icon("boxing_glove", 176), fetch_fluent_3d_icon("fire", 148)], 300, 226, "CLASH_COLLIDE_BURST"
  elif key == "SPORTS_RACING_SPEED":
    rv = seed % 3
    if rv == 0:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("racing_car", 186), fetch_fluent_3d_icon("fire", 146), fetch_fluent_3d_icon("trophy", 148)], 300, 226, "BULL_CHARGE_SWEEP"
    elif rv == 1:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("bow_arrow", 176), fetch_fluent_3d_icon("bullseye", 168), fetch_fluent_3d_icon("face_party", 146)], 300, 226, "RAINBOW_ARCH_SWEEP"
    else:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("bowling", 176), fetch_fluent_3d_icon("chess_pawn", 150), fetch_fluent_3d_icon("medal_gold", 148)], 298, 226, "FULLSCREEN_SMASH_ARC"
  elif key == "COSMIC_ECLIPSE_TAROT":
    cv = seed % 3
    if cv == 0:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("comet", 180), fetch_fluent_3d_icon("milky_way", 158), fetch_fluent_3d_icon("sparkles", 132)], 298, 226, "ZIGZAG_BEAM_SWOOP"
    elif cv == 1:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("nazar_amulet", 180), fetch_fluent_3d_icon("crystal_ball", 156), fetch_fluent_3d_icon("fest_crescent", 144)], 298, 226, "GLOBE_ZOOM_ORBIT"
    else:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("sun", 172), fetch_fluent_3d_icon("fest_crescent", 158), fetch_fluent_3d_icon("ringed_planet", 148)], 298, 226, "ZODIAC_ORBIT"
  elif key == "BEAUTY_MAKEUP_GLAM":
    gl_v = seed % 3
    if gl_v == 0:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("lipstick", 176), fetch_fluent_3d_icon("mirror", 156), fetch_fluent_3d_icon("sparkles", 136)], 296, 226, "LIPSTICK_SPARKLE_GLIDE"
    elif gl_v == 1:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("nail_polish", 176), fetch_fluent_3d_icon("cherry_blossom", 146), fetch_fluent_3d_icon("face_love", 146)], 296, 226, "RISING_BUBBLES_POP"
    else:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("bubbles", 174), fetch_fluent_3d_icon("lotion_bottle", 158), fetch_fluent_3d_icon("rose", 140)], 296, 226, "RISING_BUBBLES_POP"
  elif key == "FASHION_RUNWAY_DRAPE":
    fv = seed % 3
    if fv == 0:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("high_heel", 176), fetch_fluent_3d_icon("handbag", 156), fetch_fluent_3d_icon("ring", 144)], 298, 226, "RAINBOW_ARCH_SWEEP"
    elif fv == 1:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("sunglasses", 178), fetch_fluent_3d_icon("sunhat", 156), fetch_fluent_3d_icon("sparkles", 136)], 298, 226, "LIPSTICK_SPARKLE_GLIDE"
    else:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("dress", 180), fetch_fluent_3d_icon("sewing_needle", 146), fetch_fluent_3d_icon("rose", 144)], 298, 226, "SHUTTER_FLASH_BURST"
  elif key == "CINEMA_THEATRE_NIGHT":
    cnv = seed % 3
    if cnv == 0:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("clapper_board", 180), fetch_fluent_3d_icon("film_frames", 156), fetch_fluent_3d_icon("popcorn", 148)], 298, 226, "FILMSTRIP_POPCORN_SHOW"
    elif cnv == 1:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("performing_arts", 178), fetch_fluent_3d_icon("ticket", 154), fetch_fluent_3d_icon("star", 142)], 298, 226, "CLASH_COLLIDE_BURST"
    else:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("film_projector", 178), fetch_fluent_3d_icon("microphone", 152), fetch_fluent_3d_icon("cup_straw", 144)], 298, 226, "MEGAPHONE_WAVE_BLAST"
  elif key == "HERO_RISING_PHOENIX":
    hrv = seed % 4
    if hrv == 0:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("eagle", 182), fetch_fluent_3d_icon("mountain_sunrise", 158), fetch_fluent_3d_icon("fire", 142)], 298, 226, "ROCKET_VERTICAL_BLAST"
    elif hrv == 1:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("chains", 172), fetch_fluent_3d_icon("bolt", 156), fetch_fluent_3d_icon("crown", 152)], 298, 226, "CLASH_COLLIDE_BURST"
    elif hrv == 2:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("seedling", 176), fetch_fluent_3d_icon("dove", 158), fetch_fluent_3d_icon("medal_gold", 148)], 298, 226, "ROCKET_VERTICAL_BLAST"
    else:
      sprites, cw, ch, choreo = [fetch_fluent_3d_icon("handshake", 178), fetch_fluent_3d_icon("clapping_hands", 158), fetch_fluent_3d_icon("medal_gold", 148)], 298, 226, "CLASH_COLLIDE_BURST"
  else:
    sprites, cw, ch, choreo = [fetch_fluent_3d_icon("warning", 180), fetch_fluent_3d_icon("excl_red", 160), fetch_fluent_3d_icon("face_shocked", 150)], 296, 224, "STROBE_BEACON"

  # Multi-variant seed rotation across existing + new full-screen narrative paths (keeps old choreos + adds rich variety!)
  variant_pools = {
      "PROFIT": ("MONEY_STEPS", "BAR_GRAPH_RISE", "ROCKET_VERTICAL_BLAST", "MAGNET_COIN_PULL"),
      "MONEY_IDEA": ("MONEY_STEPS", "KEY_UNLOCK_FLASH", "BAR_GRAPH_RISE"),
      "BULLION_GOLD": ("MONEY_STEPS", "SHUTTER_FLASH_BURST", "MAGNET_COIN_PULL"),
      "LOSS": ("CLIFF_DROP_LOSS", "SAFE_DROP_SLAM", "ZIGZAG_BEAM_SWOOP"),
      "SPORTS_COLLAPSE": ("CLIFF_DROP_LOSS", "SAFE_DROP_SLAM"),
      "TRAVEL_DISRUPT": ("FULLSCREEN_STREAK", "TRAFFIC_LIGHT_CYCLE"),
      "TRAVEL_ESCAPE": ("FULLSCREEN_STREAK", "RAINBOW_ARCH_SWEEP", "ZIGZAG_BEAM_SWOOP"),
      "SPACE_COSMOS": ("FULLSCREEN_STREAK", "ROCKET_VERTICAL_BLAST", "GLOBE_ZOOM_ORBIT", "ZIGZAG_BEAM_SWOOP"),
      "MARITIME_CRISIS": ("FULLSCREEN_STREAK", "MAGNIFY_SWEEP_SCAN"),
      "SPORTS_WIN": ("FULLSCREEN_SMASH_ARC", "CLASH_COLLIDE_BURST", "CONFETTI_FOUNTAIN"),
      "SPORTS_RACKET": ("FULLSCREEN_SMASH_ARC", "PARABOLIC_SMASH_TRAIL"),
      "SPORTS_FOOTBALL": ("FULLSCREEN_SMASH_ARC", "RAINBOW_ARCH_SWEEP"),
      "HERO_TRIUMPH": ("FULLSCREEN_SMASH_ARC", "ROCKET_VERTICAL_BLAST", "CLASH_COLLIDE_BURST"),
      "WEATHER_COLD": ("FULLSCREEN_WEATHER_SWEEP", "DIGITAL_RAIN_CASCADE"),
      "WEATHER_RAIN": ("FULLSCREEN_WEATHER_SWEEP", "RAINBOW_ARCH_SWEEP"),
      "WEATHER_HOT": ("FULLSCREEN_WEATHER_SWEEP", "GLOBE_ZOOM_ORBIT"),
      "TECH_AI": ("CHARGE_SURGE", "DIGITAL_RAIN_CASCADE", "LIGHTNING_ZIGZAG_FLASH"),
      "PHONE_TECH_HACK": ("CHARGE_SURGE", "LIGHTNING_ZIGZAG_FLASH", "KEY_UNLOCK_FLASH"),
      "COURT_BAN_LEGAL": ("STAMP_SLAM_SHOCKWAVE", "SAFE_DROP_SLAM"),
      "OTT_CINEMA": ("SPOTLIGHT_CLAP", "FILMSTRIP_POPCORN_SHOW"),
      "INDIE_CINEMA": ("SPOTLIGHT_CLAP", "FILMSTRIP_POPCORN_SHOW"),
      "FASHION_STYLE": ("SHUTTER_FLASH_BURST", "RAINBOW_ARCH_SWEEP", "LIPSTICK_SPARKLE_GLIDE"),
      "ASTROLOGY_RASHI": ("ZODIAC_ORBIT", "GLOBE_ZOOM_ORBIT", "ZIGZAG_BEAM_SWOOP"),
      "URGENT_ALERT": ("STROBE_BEACON", "MEGAPHONE_WAVE_BLAST", "LIGHTNING_ZIGZAG_FLASH"),
  }
  if motion_override and str(motion_override).upper() != "AUTO" and key != "TRAGEDY_SOLEMN":
    choreo = str(motion_override).upper()
  elif key in variant_pools:
    vp = variant_pools[key]
    choreo = vp[abs(int(seed)) % len(vp)]

  spots = find_safe_icon_spots(
      bg_rgb, forbidden_boxes, icon_w=cw, icon_h=ch, count=1, seed=seed,
      face_boxes=face_boxes, vision_layout=vision_layout,
  )
  if not spots:
    spots = find_safe_icon_spots(
        bg_rgb, face_boxes or [], icon_w=cw, icon_h=ch, count=1, seed=seed + 19,
        face_boxes=face_boxes, vision_layout=vision_layout, relax_props=True,
    )
  anchor = spots[0] if spots else (36, 1060)
  all_faces_use = list(face_boxes or [])
  corridor_y = _pick_open_sky_corridor_y(all_faces_use, forbidden_boxes, band_h=175)
  # Pick left-to-right or right-to-left based on where faces sit so steps/cliffs frame the open side cleanly
  face_mean_x = (sum((fb[0] + fb[2]) * 0.5 for fb in all_faces_use) / len(all_faces_use)) if all_faces_use else (CANVAS_W * 0.5)
  travel_dir = 1 if (face_mean_x >= CANVAS_W * 0.52 or (abs(face_mean_x - CANVAS_W * 0.5) < 60 and seed % 2 == 0)) else -1
  cliff_phys: list[tuple[float, float, float]] = []
  if choreo == "CLIFF_DROP_LOSS":
    cy_init = max(460, min(720, corridor_y + 150))
    edge_init = 560 if travel_dir > 0 else 460
    cliff_phys = _simulate_pymunk_cliff_fall(edge_init, cy_init, travel_dir, floor_y=1215.0, n_samples=40)

  return {
      "preset": key,
      "kinetic": kin,
      "choreography": choreo,
      "sprites": sprites,
      "anchor": anchor,
      "w": cw,
      "h": ch,
      "corridor_y": corridor_y,
      "travel_dir": travel_dir,
      "seed": seed,
      "cliff_physics_path": cliff_phys,
  }


def get_preset_action_sfx_events(
    preset_key: str,
    choreography: str,
    start_sec: float,
    duration_sec: float,
) -> list[tuple[float, str, float]]:
  """Returns exact [(abs_sec, sfx_key, vol)] cues timed to full-screen icon actions (step hops, cliff fall, smash, streak)."""
  ch = str(choreography or "").upper()
  pk = str(preset_key or "").upper()
  dur = max(0.8, float(duration_sec))
  if pk == "TRAGEDY_SOLEMN":
    return [(round(start_sec + 0.15, 3), "heartbeat", 0.22)]
  if ch == "MONEY_STEPS":
    return [
        (round(start_sec + dur * 0.14, 3), "coin", 0.28),
        (round(start_sec + dur * 0.36, 3), "coin", 0.30),
        (round(start_sec + dur * 0.58, 3), "coin", 0.32),
        (round(start_sec + dur * 0.78, 3), "sparkle", 0.30),
    ]
  if ch == "CLIFF_DROP_LOSS":
    return [
        (round(start_sec + dur * 0.42, 3), "clock", 0.26),
        (round(start_sec + dur * 0.72, 3), "thud", 0.36),
        (round(start_sec + dur * 0.78, 3), "alert", 0.28),
    ]
  if ch == "FULLSCREEN_STREAK":
    if pk == "TRAVEL_DISRUPT":
      return [
          (round(start_sec + dur * 0.12, 3), "whoosh", 0.30),
          (round(start_sec + dur * 0.48, 3), "screech", 0.34),
          (round(start_sec + dur * 0.54, 3), "slam", 0.32),
      ]
    return [
        (round(start_sec + dur * 0.12, 3), "whoosh", 0.30),
        (round(start_sec + dur * 0.68, 3), "sparkle", 0.28),
    ]
  if ch == "FULLSCREEN_SMASH_ARC":
    return [
        (round(start_sec + dur * 0.12, 3), "whoosh", 0.30),
        (round(start_sec + dur * 0.66, 3), "impact", 0.34),
        (round(start_sec + dur * 0.74, 3), "cheer", 0.30),
    ]
  if ch == "FULLSCREEN_WEATHER_SWEEP":
    w_key = "rain" if pk == "WEATHER_RAIN" else "wind"
    return [(round(start_sec + dur * 0.18, 3), w_key, 0.24)]
  if ch == "STAMP_SLAM_SHOCKWAVE":
    return [(round(start_sec + dur * 0.28, 3), "slam", 0.34)]
  if ch == "SHUTTER_FLASH_BURST":
    return [(round(start_sec + dur * 0.22, 3), "sparkle", 0.30)]
  if ch in ("PORTAL_SWIRL", "ZODIAC_ORBIT"):
    return [(round(start_sec + dur * 0.20, 3), "bells" if pk == "ASTROLOGY_RASHI" else "sparkle", 0.28)]
  if ch == "RISING_STEAM_WISPS":
    return [(round(start_sec + dur * 0.20, 3), "cooking" if pk == "FOOD_CULINARY" else "heartwarm", 0.28)]
  if ch == "FURY_SCATTER":
    return [(round(start_sec + dur * 0.14, 3), "gasp", 0.30), (round(start_sec + dur * 0.48, 3), "slam", 0.28)]
  if ch == "SAFE_DROP_SLAM":
    return [(round(start_sec + dur * 0.28, 3), "slam", 0.36), (round(start_sec + dur * 0.34, 3), "thud", 0.30)]
  if ch == "CLASH_COLLIDE_BURST":
    return [(round(start_sec + dur * 0.16, 3), "whoosh", 0.26), (round(start_sec + dur * 0.44, 3), "impact", 0.36)]
  if ch == "LIGHTNING_ZIGZAG_FLASH":
    return [(round(start_sec + dur * 0.22, 3), "thunder", 0.34)]
  if ch == "KEY_UNLOCK_FLASH":
    return [(round(start_sec + dur * 0.48, 3), "chime", 0.32), (round(start_sec + dur * 0.56, 3), "sparkle", 0.30)]
  if ch == "ROCKET_VERTICAL_BLAST":
    return [(round(start_sec + dur * 0.15, 3), "whoosh", 0.32), (round(start_sec + dur * 0.65, 3), "sparkle", 0.28)]
  if ch == "BULL_CHARGE_SWEEP":
    return [(round(start_sec + dur * 0.15, 3), "whoosh", 0.30), (round(start_sec + dur * 0.52, 3), "rumble", 0.28)]
  if ch == "MAGNET_COIN_PULL":
    return [(round(start_sec + dur * 0.22, 3), "coin", 0.30), (round(start_sec + dur * 0.54, 3), "coin", 0.30)]
  if ch == "BAR_GRAPH_RISE":
    return [(round(start_sec + dur * 0.18, 3), "levelup", 0.30), (round(start_sec + dur * 0.62, 3), "coin", 0.28)]
  if ch == "TRAFFIC_LIGHT_CYCLE":
    return [(round(start_sec + dur * 0.18, 3), "clock", 0.26), (round(start_sec + dur * 0.58, 3), "interface", 0.30)]
  if ch in ("LIPSTICK_SPARKLE_GLIDE", "RISING_BUBBLES_POP", "RAINBOW_ARCH_SWEEP"):
    return [(round(start_sec + dur * 0.20, 3), "sparkle", 0.28)]
  if ch == "FILMSTRIP_POPCORN_SHOW":
    return [(round(start_sec + dur * 0.18, 3), "slam", 0.28), (round(start_sec + dur * 0.52, 3), "sparkle", 0.28)]
  if ch in ("GLOBE_ZOOM_ORBIT", "MEGAPHONE_WAVE_BLAST", "MAGNIFY_SWEEP_SCAN", "DIGITAL_RAIN_CASCADE"):
    return [(round(start_sec + dur * 0.16, 3), "interface", 0.28)]
  return [(round(start_sec + dur * 0.18, 3), "interface" if pk in ("TECH_AI", "PHONE_TECH_HACK") else "whoosh", 0.26)]


def get_festival_action_sfx_events(
    festival_key: str,
    start_sec: float,
    duration_sec: float,
) -> list[tuple[float, str, float]]:
  """Returns exact [(abs_sec, sfx_key, vol)] cues synced to running reindeer/sleigh, rockets, kites & festive sweeps."""
  fk = str(festival_key or "").upper()
  dur = max(1.0, float(duration_sec))
  if fk == "CHRISTMAS":
    return [
        (round(start_sec + dur * 0.16, 3), "bells", 0.30),
        (round(start_sec + dur * 0.56, 3), "bells", 0.28),
    ]
  if fk in ("DIWALI", "NEW_YEAR"):
    return [
        (round(start_sec + dur * 0.16, 3), "whoosh", 0.28),
        (round(start_sec + dur * 0.72, 3), "sparkle", 0.32),
    ]
  if fk in ("DURGA_PUJA", "SARASWATI_PUJA"):
    return [(round(start_sec + dur * 0.22, 3), "bells", 0.28)]
  if fk == "MAKAR_SANKRANTI":
    return [(round(start_sec + dur * 0.20, 3), "wind", 0.24)]
  if fk:
    return [(round(start_sec + dur * 0.22, 3), "chime", 0.26)]
  return []


def _paste_with_alpha(canvas: Image.Image, sprite: Image.Image, x: int, y: int, alpha_scale: float = 1.0) -> None:
  if alpha_scale <= 0.02:
    return
  cw, ch = canvas.size
  ow, oh = sprite.size
  sx1, sy1 = max(0, -x), max(0, -y)
  sx2, sy2 = min(ow, cw - x), min(oh, ch - y)
  if sx2 <= sx1 or sy2 <= sy1:
    return
  crop = sprite.crop((sx1, sy1, sx2, sy2))
  if alpha_scale < 0.99:
    r, g, b, a = crop.split()
    a = a.point(lambda p: int(p * alpha_scale))
    crop = Image.merge("RGBA", (r, g, b, a))
  canvas.alpha_composite(crop, (max(0, x), max(0, y)))


def _spring_squash_scale(t_norm: float) -> tuple[float, float]:
  """Elastic Pixar-style pop-in (0 -> 1.24 -> 0.92 -> 1.0) & snap-out squash-and-stretch."""
  if t_norm < 0.14:
    p = t_norm / 0.14
    if p < 0.55:
      k = p / 0.55
      s = 0.25 + 0.99 * (1.0 - (1.0 - k) ** 3)
      return s * 1.08, s * 0.92
    k = (p - 0.55) / 0.45
    s = 1.24 - 0.24 * math.sin(k * math.pi * 0.5)
    return s * 0.96, s * 1.04
  if t_norm > 0.90:
    p = (1.0 - t_norm) / 0.10
    s = max(0.15, p)
    return s * 1.06, s * 0.94
  return 1.0, 1.0


def _transform_sprite(sp: Image.Image, sx: float, sy: float, angle: float = 0.0) -> Image.Image:
  nw = max(8, int(round(sp.width * sx)))
  nh = max(8, int(round(sp.height * sy)))
  out = sp.resize((nw, nh), Image.Resampling.BILINEAR)
  if abs(angle) > 0.6:
    out = out.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True)
  return out


_PRISM_2050_PALETTE = (
    (64, 232, 255),   # Electric Cyan
    (255, 86, 178),   # Hyper Magenta
    (255, 218, 68),   # Solar Gold
    (96, 252, 168),   # Neon Mint
    (184, 118, 255),  # Vivid Violet
)


def _draw_ring_burst(frame_rgba: Image.Image, cx: int, cy: int, prog: float, rgb: tuple[int, int, int], max_r: int = 120, alpha_01: float = 1.0):
  """Dual-tone 2050 glowing neon shockwave ring using fast localized crop blur."""
  p = prog % 1.0
  r = max(10, int(22 + (max_r - 22) * p))
  a = int(195 * (1.0 - p) * alpha_01)
  if a <= 6:
    return
  pad = r + 24
  box_s = pad * 2
  # Outer neon bloom on compact local tile (15x faster than full-canvas blur!)
  glow = Image.new("RGBA", (box_s, box_s), (0, 0, 0, 0))
  gd = ImageDraw.Draw(glow)
  w_outer = max(4, int(12 * (1.0 - p)))
  gd.ellipse([pad - r, pad - r, pad + r, pad + r], outline=(*rgb, int(a * 0.85)), width=w_outer)
  r2 = max(6, int(r * 0.78))
  comp_c = (min(255, 255 - rgb[0] // 2 + 80), min(255, rgb[2] // 2 + 120), min(255, rgb[1] // 2 + 120))
  gd.ellipse([pad - r2, pad - r2, pad + r2, pad + r2], outline=(*comp_c, int(a * 0.55)), width=max(2, w_outer // 2))
  glow = glow.filter(ImageFilter.GaussianBlur(6))
  # Razor-sharp luminous core ring
  cd = ImageDraw.Draw(glow)
  cd.ellipse([pad - r, pad - r, pad + r, pad + r], outline=(255, 252, 245, int(a * 0.90)), width=max(2, int(3 * (1.0 - p))))
  _paste_with_alpha(frame_rgba, glow, cx - pad, cy - pad, 1.0)


def _draw_sparkle_particles(frame_rgba: Image.Image, cx: int, cy: int, t_c: float, rgb: tuple[int, int, int], count: int = 7, alpha_01: float = 1.0):
  """Prismatic multi-hue 2050 4-point sparkles drawn on a fast compact local tile."""
  half = 185
  tile = Image.new("RGBA", (half * 2, half * 2), (0, 0, 0, 0))
  d = ImageDraw.Draw(tile)
  for pi in range(count):
    ang = (pi / float(count)) * 2.0 * math.pi + t_c * 2.4
    p_loc = (t_c * 2.5 + pi * 0.19) % 1.0
    dist = 36 + 116 * p_loc
    px = int(half + math.cos(ang) * dist)
    py = int(half + math.sin(ang) * dist - 26 * p_loc)
    rad = max(3, int(13 * math.sin(math.pi * p_loc)))
    pa = int(240 * math.sin(math.pi * p_loc) * alpha_01)
    if pa <= 8:
      continue
    col = rgb if (pi % 3 == 0) else _PRISM_2050_PALETTE[(pi + int(t_c * 4)) % len(_PRISM_2050_PALETTE)]
    hr = rad + 4
    d.ellipse([px - hr, py - hr, px + hr, py + hr], fill=(*col, int(pa * 0.35)))
    star = [(px, py - rad), (px + rad // 3, py - rad // 3), (px + rad, py), (px + rad // 3, py + rad // 3),
            (px, py + rad), (px - rad // 3, py + rad // 3), (px - rad, py), (px - rad // 3, py - rad // 3)]
    d.polygon(star, fill=(*col, pa))
    cr = max(2, rad // 2)
    core = [(px, py - cr), (px + cr // 3, py - cr // 3), (px + cr, py), (px + cr // 3, py + cr // 3),
            (px, py + cr), (px - cr // 3, py + cr // 3), (px - cr, py), (px - cr // 3, py - cr // 3)]
    d.polygon(core, fill=(255, 255, 252, int(pa * 0.92)))
  _paste_with_alpha(frame_rgba, tile, cx - half, cy - half, 1.0)


def _draw_cluster_neon_backlight(frame_rgba: Image.Image, cx: int, cy: int, t_c: float, preset_key: str, alpha_01: float = 1.0):
  """Cached dual-tone ambient neon backlight (computes GaussianBlur ONCE per preset instead of per frame!)."""
  if preset_key == "TRAGEDY_SOLEMN" or alpha_01 <= 0.05:
    return
  cache_k = (f"backlight_{preset_key}", 320)
  base_glow = _ICON_MEM_CACHE.get(cache_k)
  if base_glow is None:
    palette_by_key = {
        "PROFIT": ((38, 245, 148), (255, 218, 72)),
        "LOSS": ((255, 58, 96), (255, 142, 54)),
        "BORDER_MILITARY": ((255, 48, 78), (52, 148, 255)),
        "COURT_BAN_LEGAL": ((255, 62, 92), (255, 208, 74)),
        "SPACE_COSMOS": ((68, 224, 255), (174, 96, 255)),
        "GAMING_MUSIC": ((188, 78, 255), (56, 236, 255)),
        "FANTASY_CHAOS": ((212, 82, 255), (255, 198, 68)),
        "PHONE_TECH_HACK": ((48, 242, 212), (76, 152, 255)),
        "TECH_AI": ((56, 228, 255), (156, 102, 255)),
        "BEAUTY_GLOW": ((255, 96, 178), (255, 216, 118)),
        "FASHION_STYLE": ((255, 78, 162), (186, 112, 255)),
        "SELFIE_CAMERA": ((255, 198, 82), (255, 96, 172)),
        "ASTROLOGY_RASHI": ((176, 102, 255), (255, 212, 68)),
        "WEATHER_COLD": ((72, 224, 255), (146, 184, 255)),
        "FOOD_CULINARY": ((255, 156, 56), (255, 222, 88)),
        "HERBAL_REMEDY": ((82, 236, 156), (255, 216, 108)),
    }
    c1, c2 = palette_by_key.get(preset_key, ((64, 224, 255), (255, 96, 178)))
    box_s, mid, rad = 320, 160, 116
    ov = Image.new("RGBA", (box_s, box_s), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.ellipse([mid - rad - 18, mid - rad + 8, mid + rad - 18, mid + rad + 8], fill=(*c1, 66))
    od.ellipse([mid - int(rad * 0.85) + 24, mid - int(rad * 0.85) - 10, mid + int(rad * 0.85) + 24, mid + int(rad * 0.85) - 10], fill=(*c2, 54))
    base_glow = ov.filter(ImageFilter.GaussianBlur(28))
    _ICON_MEM_CACHE[cache_k] = base_glow
  pulse = 0.72 + 0.28 * math.sin(t_c * 9.0)
  _paste_with_alpha(frame_rgba, base_glow, cx - 160, cy - 160, alpha_scale=pulse * alpha_01)


def _draw_confetti_fountain(frame_rgba: Image.Image, cx: int, cy: int, t_c: float, alpha_01: float = 1.0):
  cols = [(255, 214, 56), (255, 82, 138), (68, 224, 255), (104, 244, 148), (192, 128, 255)]
  half_x, half_y = 175, 220
  tile = Image.new("RGBA", (half_x * 2, half_y * 2), (0, 0, 0, 0))
  d = ImageDraw.Draw(tile)
  for ci in range(14):
    p = (t_c * 1.9 + ci * 0.09) % 1.0
    px = int(half_x + math.cos(ci * 1.7) * 145.0 * p)
    py = int(half_y + (-185.0 - (ci % 4) * 28.0) * p + 220.0 * (p ** 2))
    ca = int(235 * math.sin(math.pi * p) * alpha_01)
    if ca > 8:
      wr, hr = (12, 6) if (ci % 2 == 0) else (8, 12)
      d.rounded_rectangle([px - wr // 2, py - hr // 2, px + wr // 2, py + hr // 2], radius=2, fill=(*cols[ci % len(cols)], ca))
  _paste_with_alpha(frame_rgba, tile, cx - half_x, cy - half_y, 1.0)


def _draw_steam_wisps(frame_rgba: Image.Image, cx: int, cy: int, t_c: float, alpha_01: float = 1.0):
  w_t, h_t = 180, 220
  tile = Image.new("RGBA", (w_t, h_t), (0, 0, 0, 0))
  d = ImageDraw.Draw(tile)
  for wi in range(3):
    p = (t_c * 1.6 + wi * 0.33) % 1.0
    pts = [
        (w_t // 2 + (wi - 1) * 26 + int(16 * math.sin((k / 9.0) * 5.0 + t_c * 10.0 + wi)),
         h_t - 12 - int(18 + 115 * p + (k / 9.0) * 52))
        for k in range(10)
    ]
    wa = int(125 * math.sin(math.pi * p) * alpha_01)
    if wa > 6:
      d.line(pts, fill=(242, 248, 255, wa), width=7, joint="curve")
  _paste_with_alpha(frame_rgba, tile.filter(ImageFilter.GaussianBlur(4)), cx - w_t // 2, cy - h_t + 12, 1.0)


def _draw_starburst_flash(frame_rgba: Image.Image, cx: int, cy: int, prog: float, rgb: tuple[int, int, int], alpha_01: float = 1.0):
  p = prog % 1.0
  flash = math.sin(math.pi * min(1.0, p / 0.35)) if p < 0.35 else 0.0
  if flash <= 0.04:
    return
  rad, fa = int(35 + 95 * flash), int(210 * flash * alpha_01)
  half = rad + 20
  tile = Image.new("RGBA", (half * 2, half * 2), (0, 0, 0, 0))
  d = ImageDraw.Draw(tile)
  for ai in range(8):
    ang = ai * (math.pi / 4.0)
    d.line([(half, half), (half + math.cos(ang) * rad, half + math.sin(ang) * rad)], fill=(*rgb, fa), width=5)
  d.ellipse([half - 24, half - 24, half + 24, half + 24], fill=(255, 255, 248, fa))
  _paste_with_alpha(frame_rgba, tile.filter(ImageFilter.GaussianBlur(3)), cx - half, cy - half, 1.0)


def composite_3d_preset_on_frame(
    frame_rgba: Image.Image,
    assets: dict,
    t_norm: float,
    alpha_01: float = 1.0,
    voice_energy: float = 0.0,
) -> None:
  """12 Dynamic 24fps Kinetic 3D Physics Choreographies (strictly behind text & face-safe)."""
  if not assets or alpha_01 <= 0.02:
    return
  t_c = max(0.0, min(1.0, float(t_norm)))
  key = assets.get("preset", "")
  choreo = str(assets.get("choreography") or "").upper()
  kin = assets.get("kinetic", "MAX_10X")
  amp = 0.45 if kin == "SERENE" else (0.78 if kin == "DYNAMIC" else 1.0)

  if key == "ANGER_QUESTIONS":
    for idx, it in enumerate(assets.get("scatter_items") or []):
      loc = (t_c - it["delay"]) / max(0.25, 1.0 - it["delay"])
      if loc <= 0.0:
        continue
      sx_e, sy_e = _spring_squash_scale(loc)
      sp = it["img"]
      if it["kind"] == "EXCL":
        dx = int(11 * amp * math.sin(loc * 56.0 + idx))
        dy = int(5 * amp * math.cos(loc * 44.0))
        ang = 9.0 * amp * math.sin(loc * 40.0 + idx)
        if idx == 0:
          _draw_ring_burst(frame_rgba, it["x"] + sp.width // 2, it["y"] + sp.height // 2, loc * 3.0, (255, 62, 78), 115, alpha_01)
      else:
        ang = 18.0 * amp * math.sin(loc * 18.0 + idx)
        dx = int(8 * amp * math.cos(loc * 14.0 + idx))
        dy = int(12 * amp * math.sin(loc * 14.0 + idx))
      sp_use = _transform_sprite(sp, sx_e, sy_e, ang)
      _paste_with_alpha(
          frame_rgba, sp_use,
          it["x"] + (sp.width - sp_use.width) // 2 + dx,
          it["y"] + (sp.height - sp_use.height) // 2 + dy,
          alpha_scale=alpha_01 * min(1.0, loc / 0.08),
      )
    return

  anchor = assets.get("anchor")
  sprites = assets.get("sprites") or []
  if not anchor or not sprites:
    return
  ax, ay = anchor
  corr_y = int(assets.get("corridor_y", 260))
  t_dir = int(assets.get("travel_dir", 1))
  beat_phase = t_c * 3.0
  sx_e, sy_e = _spring_squash_scale(t_c)

  # --- FULL-SCREEN NARRATIVE CHOREOGRAPHIES (COVERING THE ENTIRE 1080x1920 STAGE!) ---
  if choreo == "MONEY_STEPS" and len(sprites) >= 3:
    # Money/Gold hopping up 4 glowing translucent staircase steps across the full screen width!
    hero_sp = sprites[0]
    side_face = sprites[3] if len(sprites) >= 4 else sprites[-1]
    peak_sp = sprites[4] if len(sprites) >= 5 else sprites[1]
    base_y = max(760, min(1190, ay + 140))
    step_pts = [
        (95, base_y),
        (320, base_y - 115),
        (555, base_y - 230),
        (775, base_y - 345),
    ]
    if t_dir < 0:
      step_pts = [(CANVAS_W - 140 - x, y) for (x, y) in step_pts]

    step_col = (64, 245, 152) if key == "PROFIT" else (255, 214, 68)
    st_draw = ImageDraw.Draw(frame_rgba, "RGBA")
    for si, (sx_p, sy_p) in enumerate(step_pts):
      step_vis = max(0.0, min(1.0, (t_c - si * 0.08) / 0.14))
      if step_vis > 0.02:
        sa = int(175 * step_vis * alpha_01)
        st_draw.rounded_rectangle([sx_p - 28, sy_p + 84, sx_p + 132, sy_p + 104], radius=10, fill=(10, 20, 38, int(sa * 0.85)), outline=(*step_col, sa), width=3)
        st_draw.line([(sx_p - 18, sy_p + 86), (sx_p + 122, sy_p + 86)], fill=(255, 255, 245, int(sa * 0.9)), width=2)

    # Hop from step 0 -> 1 -> 2 -> 3 with parabolic arc & squash-and-stretch on each step
    hop_u = min(3.0, t_c * 3.85)
    seg_i = min(2, int(hop_u))
    loc_f = hop_u - seg_i
    p_a, p_b = step_pts[seg_i], step_pts[seg_i + 1]
    arc_h = 4.0 * loc_f * (1.0 - loc_f)
    cx_h = int(p_a[0] + (p_b[0] - p_a[0]) * loc_f)
    cy_h = int(p_a[1] + (p_b[1] - p_a[1]) * loc_f - 130 * arc_h)
    sq_x = sx_e * (1.16 if (loc_f < 0.12 or loc_f > 0.88) else (0.92 if 0.35 < loc_f < 0.65 else 1.0))
    sq_y = sy_e * (0.86 if (loc_f < 0.12 or loc_f > 0.88) else (1.12 if 0.35 < loc_f < 0.65 else 1.0))
    if loc_f < 0.18:
      _draw_ring_burst(frame_rgba, p_a[0] + 55, p_a[1] + 88, loc_f / 0.18, step_col, 95, alpha_01)
    # Ghost trail behind jumping coin
    if arc_h > 0.25:
      _paste_with_alpha(frame_rgba, _transform_sprite(hero_sp, 0.88, 0.88, 12.0 * t_dir), int(cx_h - 24 * t_dir), cy_h + 22, alpha_01 * 0.28)
    _paste_with_alpha(frame_rgba, _transform_sprite(hero_sp, sq_x, sq_y, 24.0 * math.sin(loc_f * math.pi) * t_dir), cx_h - 14, cy_h - 24, alpha_01)
    if t_c >= 0.68:
      pk_x, pk_y = step_pts[-1]
      _draw_sparkle_particles(frame_rgba, pk_x + 60, pk_y + 10, t_c, step_col, 9, alpha_01)
      pk_pop = min(1.0, (t_c - 0.68) / 0.18)
      _paste_with_alpha(frame_rgba, _transform_sprite(peak_sp, pk_pop * 1.06, pk_pop * 1.06, 10.0 * math.sin(t_c * 14.0)), pk_x + 28, pk_y - 98, alpha_01 * pk_pop)
    _paste_with_alpha(frame_rgba, _transform_sprite(side_face, sx_e, sy_e, 8.0 * math.sin(beat_phase * math.pi)), step_pts[0][0] - 12, step_pts[0][1] - 48, alpha_01 * 0.95)
    return

  if choreo == "CLIFF_DROP_LOSS" and len(sprites) >= 2:
    # Red coins / loss icon walks to a glowing crimson cliff edge, wobbles, and plunges down the screen!
    hero_sp = sprites[0]
    face_sp = sprites[3] if len(sprites) >= 4 else sprites[-1]
    chart_sp = sprites[4] if len(sprites) >= 5 else (sprites[1] if len(sprites) > 1 else hero_sp)
    cliff_y = max(460, min(720, corr_y + 150))
    ledge_x1, ledge_x2 = (44, 560) if t_dir > 0 else (460, 960)
    edge_x = ledge_x2 if t_dir > 0 else ledge_x1
    st_draw = ImageDraw.Draw(frame_rgba, "RGBA")
    la = int(185 * alpha_01)
    st_draw.rounded_rectangle([ledge_x1, cliff_y + 92, ledge_x2, cliff_y + 114], radius=10, fill=(58, 12, 22, la), outline=(255, 68, 96, la), width=3)
    st_draw.line([(edge_x, cliff_y + 112), (edge_x, min(1280, cliff_y + 390))], fill=(255, 68, 96, int(la * 0.45)), width=3)

    if t_c < 0.40:
      # Marching toward cliff edge
      wp = t_c / 0.40
      mx = int((ledge_x1 + 30) + (edge_x - ledge_x1 - 75) * wp) if t_dir > 0 else int((ledge_x2 - 90) - (ledge_x2 - edge_x - 45) * wp)
      bob = abs(math.sin(wp * 4.0 * math.pi))
      _paste_with_alpha(frame_rgba, _transform_sprite(hero_sp, sx_e, sy_e, 14.0 * math.sin(wp * 8.0 * math.pi)), mx, cliff_y - int(22 * bob), alpha_01)
    elif t_c < 0.56:
      # Dramatic teeter / wobble right at the cliff precipice!
      wb = (t_c - 0.40) / 0.16
      shk = int(12 * math.sin(wb * 34.0))
      _paste_with_alpha(frame_rgba, _transform_sprite(hero_sp, sx_e, sy_e, 32.0 * math.sin(wb * 20.0) * t_dir), edge_x - 36 + shk, cliff_y - 4, alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(face_sp, sx_e * 1.06, sy_e * 1.06, -12.0 * math.sin(wb * 18.0)), edge_x - 160 * t_dir, cliff_y - 92, alpha_01)
    else:
      # Real pymunk 2D rigid-body tumble & floor bounce (falls back cleanly to parabolic gravity if pymunk absent)
      fp = min(1.0, (t_c - 0.56) / 0.44)
      phys_pts = assets.get("cliff_physics_path") or []
      if phys_pts:
        p_idx = min(len(phys_pts) - 1, int(fp * (len(phys_pts) - 1)))
        fx, fy, fang = int(phys_pts[p_idx][0]), min(1215, int(phys_pts[p_idx][1])), -float(phys_pts[p_idx][2])
      else:
        fp_g = min(1.0, fp / 0.78)
        fx, fy, fang = int(edge_x + t_dir * (95 * fp_g)), min(1210, int(cliff_y + 520 * (fp_g ** 2))), -165.0 * fp_g * t_dir
      _paste_with_alpha(frame_rgba, _transform_sprite(hero_sp, sx_e * 0.96, sy_e * 1.08, fang), fx - 42, fy - 42, alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(chart_sp, sx_e, sy_e, -24.0 * fp * t_dir), edge_x - 135 * t_dir, cliff_y - 68, alpha_01 * 0.92)
      if fp >= 0.58:
        _draw_ring_burst(frame_rgba, fx + 20, min(1240, fy + 40), (fp - 0.58) / 0.42, (255, 58, 86), 145, alpha_01)
        _paste_with_alpha(frame_rgba, _transform_sprite(face_sp, sx_e * 1.08, sy_e * 1.08, 12.0 * math.sin(t_c * 44.0)), fx - 125 * t_dir, min(1150, fy - 65), alpha_01)
    return

  if choreo == "FULLSCREEN_STREAK" and len(sprites) >= 2:
    # Plane / Train / Rocket / Ship streaks all the way across the open horizontal corridor!
    lead_sp, mid_sp = sprites[0], sprites[1]
    face_sp = sprites[2] if len(sprites) >= 3 else None
    if t_dir < 0 and key in ("TRAVEL_DISRUPT", "TRAVEL_ESCAPE", "MARITIME_CRISIS"):
      lead_sp = lead_sp.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if key == "TRAVEL_DISRUPT":
      # Flies across to mid-screen barrier, slams into red 🚫 and recoils!
      if t_c < 0.48:
        p1 = t_c / 0.48
        lx = int(-120 + 540 * p1) if t_dir > 0 else int(1040 - 540 * p1)
        ly = corr_y + int(18 * math.sin(p1 * 4.0 * math.pi))
        _paste_with_alpha(frame_rgba, _transform_sprite(lead_sp, sx_e, sy_e, -6.0 * t_dir), lx, ly, alpha_01)
      else:
        p2 = (t_c - 0.48) / 0.52
        rec = math.sin(min(1.0, p2 * 2.2) * math.pi)
        lx = int(420 - t_dir * 130 * rec) if t_dir > 0 else int(500 + t_dir * 130 * rec)
        ly = corr_y + int(45 * (p2 ** 1.5))
        _draw_ring_burst(frame_rgba, 520, corr_y + 72, p2, (255, 58, 78), 145, alpha_01)
        _paste_with_alpha(frame_rgba, _transform_sprite(lead_sp, sx_e, sy_e, -28.0 * rec * t_dir), lx, ly, alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(mid_sp, sx_e * (1.0 + 0.16 * abs(math.sin(t_c * 14.0))), sy_e * (1.0 + 0.16 * abs(math.sin(t_c * 14.0))), 0.0), 475, corr_y - 6, alpha_01)
      if face_sp is not None:
        _paste_with_alpha(frame_rgba, _transform_sprite(face_sp, sx_e, sy_e, 8.0 * math.sin(t_c * 16.0)), ax, ay, alpha_01 * 0.92)
    else:
      # Clean edge-to-edge streak with luminous stardust trail + companion planet/destination
      lx = int(-130 + 1140 * t_c) if t_dir > 0 else int(1020 - 1140 * t_c)
      ly = corr_y + int(42 * math.sin(t_c * 2.0 * math.pi)) - (int(110 * t_c) if key == "SPACE_COSMOS" else 0)
      ly = max(210, min(1180, ly))
      _draw_sparkle_particles(frame_rgba, lx - t_dir * 45, ly + 72, t_c, (96, 226, 255), 8, alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(lead_sp, 0.88, 0.88, -14.0 * t_dir), lx - t_dir * 34, ly + 10, alpha_01 * 0.28)
      _paste_with_alpha(frame_rgba, _transform_sprite(lead_sp, sx_e, sy_e, -14.0 * t_dir + 8.0 * math.sin(t_c * 14.0)), lx, ly, alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(mid_sp, sx_e, sy_e, 14.0 * math.sin(t_c * 8.0)), ax, ay, alpha_01 * 0.95)
    return

  if choreo == "FULLSCREEN_SMASH_ARC" and len(sprites) >= 2:
    # Full-width parabolic sports smash/trophy launch from one edge to the other -> landing burst + confetti!
    ball_sp, sub_sp = sprites[0], sprites[1]
    face_sp = sprites[2] if len(sprites) >= 3 else None
    p_arc = min(1.0, t_c / 0.72)
    x0, x1 = (70, 820) if t_dir > 0 else (820, 70)
    y_ground = max(620, min(1120, ay + 60))
    for gi in (3, 2, 1):
      gp = max(0.0, p_arc - gi * 0.05)
      ah = 4.0 * gp * (1.0 - gp)
      gx = int(x0 + (x1 - x0) * gp)
      gy = int(y_ground - 340 * ah)
      _paste_with_alpha(frame_rgba, _transform_sprite(ball_sp, 0.84, 0.84, gp * 380.0 * t_dir), gx, gy, alpha_01 * (0.28 / gi))
    ah_c = 4.0 * p_arc * (1.0 - p_arc)
    bx = int(x0 + (x1 - x0) * p_arc)
    by = int(y_ground - 340 * ah_c)
    _paste_with_alpha(frame_rgba, _transform_sprite(ball_sp, sx_e, sy_e, p_arc * 380.0 * t_dir), bx, by, alpha_01)
    if t_c >= 0.65:
      bp = (t_c - 0.65) / 0.35
      _draw_ring_burst(frame_rgba, x1 + 75, y_ground + 65, bp, (255, 214, 68), 160, alpha_01)
      _draw_confetti_fountain(frame_rgba, x1 + 75, y_ground + 35, t_c, alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(sub_sp, sx_e * 1.12, sy_e * 1.12, 12.0 * math.sin(t_c * 18.0)), x1 - 24, y_ground - 90, alpha_01)
    if face_sp is not None:
      _paste_with_alpha(frame_rgba, _transform_sprite(face_sp, sx_e, sy_e, 10.0 * math.sin(beat_phase * math.pi)), ax, ay, alpha_01 * 0.92)
    return

  if choreo == "FULLSCREEN_WEATHER_SWEEP" and len(sprites) >= 2:
    # Sweeping weather atmosphere across the entire open frame + shivering/reactive anchor cluster!
    face_sp, w_sp = sprites[0], sprites[1]
    sm_fl = sprites[2] if len(sprites) >= 3 else w_sp
    if key == "WEATHER_COLD":
      sd_w = int(assets.get("seed", 42))
      for si in range(9):
        fp = (t_c * 1.25 + si * 0.13) % 1.0
        gust = int(58 * organic_noise_1d(sd_w + si * 7, t_c * 2.6 + si))
        fx = int(50 + ((si * 137 + int(t_c * 210) + gust) % 880))
        fy = int(215 + 980 * fp)
        _paste_with_alpha(frame_rgba, _transform_sprite(sm_fl, 0.72, 0.72, fp * 320.0 + si * 35), fx, fy, alpha_01 * 0.85 * math.sin(math.pi * fp))
      shiv_x = int(9 * math.sin(t_c * 72.0))
      _paste_with_alpha(frame_rgba, _transform_sprite(face_sp, sx_e * 1.04, sy_e * 0.96, 6.0 * math.sin(t_c * 44.0)), ax + shiv_x, ay + 12, alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(w_sp, sx_e, sy_e, t_c * 240.0), ax + 112, ay + 24, alpha_01)
    elif key == "WEATHER_RAIN":
      rd = ImageDraw.Draw(frame_rgba, "RGBA")
      for ri in range(18):
        rp = (t_c * 1.9 + ri * 0.09) % 1.0
        rx_r = 60 + ((ri * 79) % 860) - int(42 * rp)
        ry_r = 220 + int(980 * rp)
        ra = int(175 * math.sin(math.pi * rp) * alpha_01)
        if ra > 6:
          rd.line([(rx_r, ry_r), (rx_r - 12, ry_r + 34)], fill=(124, 218, 255, ra), width=4)
      cx_w = int(-80 + 1060 * t_c) if t_dir > 0 else int(980 - 1060 * t_c)
      _paste_with_alpha(frame_rgba, _transform_sprite(face_sp, sx_e, sy_e, 6.0 * math.sin(t_c * 10.0)), cx_w, corr_y, alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(w_sp, sx_e, sy_e, -8.0 * math.sin(t_c * 12.0)), ax, ay, alpha_01)
    else:
      _draw_starburst_flash(frame_rgba, ax + 140, ay + 70, beat_phase, (255, 206, 72), alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(face_sp, sx_e, sy_e, 8.0 * math.sin(t_c * 16.0)), ax, ay + 12, alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(w_sp, sx_e * 1.06, sy_e * 1.06, t_c * 120.0), ax + 116, ay - 6, alpha_01)
    return

  # --- 18 EXPANDED FULL-LIBRARY KINETIC CHOREOGRAPHIES (NEWS, MONEY, SPORTS, COSMIC, BEAUTY, OTT & HEROES) ---
  sp0 = sprites[0]
  sp1 = sprites[1] if len(sprites) > 1 else sp0
  sp2 = sprites[2] if len(sprites) > 2 else sp1

  if choreo == "GLOBE_ZOOM_ORBIT":
    # Zooms in smoothly along the open corridor with concentric pulse rings and orbiting satellite/moon
    z_sc = 0.65 + 0.55 * math.sin(math.pi * t_c)
    gx = int(70 + 720 * t_c) if t_dir > 0 else int(790 - 720 * t_c)
    gy = corr_y + int(36 * math.sin(t_c * 2.0 * math.pi))
    _draw_ring_burst(frame_rgba, gx + 80, gy + 80, t_c * 3.0, (64, 224, 255), 140, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e * z_sc, sy_e * z_sc, 18.0 * math.sin(t_c * 3.0 * math.pi)), gx, gy, alpha_01)
    orb_a = t_c * 4.0 * math.pi
    _paste_with_alpha(frame_rgba, _transform_sprite(sp1, 0.72, 0.72, -22.0 * math.cos(orb_a)), gx + 65 + int(95 * math.cos(orb_a)), gy + 45 + int(48 * math.sin(orb_a)), alpha_01 * 0.92)
    return

  if choreo == "MEGAPHONE_WAVE_BLAST":
    # Megaphone / broadcast tower slides in from open edge and blasts expanding soundwave arcs across the corridor
    in_p = min(1.0, t_c / 0.22)
    mx = int(-140 + 205 * (1.0 - (1.0 - in_p) ** 3))
    my = corr_y
    vib = int(6 * math.sin(t_c * 42.0))
    od = ImageDraw.Draw(frame_rgba, "RGBA")
    for wi in range(4):
      wp = (t_c * 2.2 + wi * 0.25) % 1.0
      rad = int(65 + 520 * wp)
      wa = int(210 * (1.0 - wp) * alpha_01)
      if wa > 8:
        bx_c, by_c = mx + 145, my + 82
        od.arc([bx_c - rad, by_c - int(rad * 0.55), bx_c + rad, by_c + int(rad * 0.55)], start=-42, end=42, fill=(255, 212, 72, wa), width=7)
        od.arc([bx_c - rad + 4, by_c - int(rad * 0.55) + 4, bx_c + rad - 4, by_c + int(rad * 0.55) - 4], start=-38, end=38, fill=(64, 224, 255, int(wa * 0.8)), width=3)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e * (1.0 + 0.08 * abs(math.sin(t_c * 22.0))), sy_e, 10.0 * math.sin(t_c * 22.0)), mx + vib, my, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp1, sx_e, sy_e, -10.0 * math.sin(t_c * 14.0)), ax, ay, alpha_01 * 0.92)
    return

  if choreo == "DIGITAL_RAIN_CASCADE":
    # Cascading nodes / pages / petals / banknotes drifting down from top edge to bottom safe rail
    for ci in range(7):
      cp = (t_c * 1.35 + ci * 0.15) % 1.0
      cx_c = int(60 + ((ci * 142) % 830) + 34 * math.sin(cp * 5.0 + ci))
      cy_c = int(205 + 985 * cp)
      c_sp = sp0 if (ci % 2 == 0) else sp1
      _paste_with_alpha(frame_rgba, _transform_sprite(c_sp, 0.56, 0.56, cp * 220.0 * (1 if ci % 2 == 0 else -1)), cx_c, cy_c, alpha_01 * 0.85 * math.sin(math.pi * cp))
    _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e, sy_e, 8.0 * math.sin(beat_phase * 2.0 * math.pi)), ax, ay, alpha_01)
    return

  if choreo == "LIGHTNING_ZIGZAG_FLASH":
    # Electric neon blue lightning zig-zag + bright local strike burst
    od = ImageDraw.Draw(frame_rgba, "RGBA")
    lp = (t_c * 2.4) % 1.0
    flash = math.sin(math.pi * min(1.0, lp / 0.45)) if lp < 0.45 else 0.0
    if flash > 0.06:
      lx0 = ax + 110
      pts_l = [(lx0, 210), (lx0 - 52, 410), (lx0 + 44, 590), (lx0 - 46, 790), (lx0 + 36, 980), (lx0 - 18, 1210)]
      n_seg = max(2, int(len(pts_l) * min(1.0, lp / 0.25)))
      od.line(pts_l[:n_seg], fill=(64, 210, 255, int(145 * flash * alpha_01)), width=18, joint="curve")
      od.line(pts_l[:n_seg], fill=(245, 252, 255, int(245 * flash * alpha_01)), width=6, joint="curve")
      _draw_ring_burst(frame_rgba, lx0, corr_y + 90, lp / 0.45, (64, 224, 255), 145, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e * (1.0 + 0.16 * flash), sy_e * (1.0 + 0.16 * flash), 12.0 * math.sin(t_c * 32.0)), ax, ay, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp1, sx_e, sy_e, -8.0 * flash), ax + 118, ay + 28, alpha_01)
    return

  if choreo == "MAGNIFY_SWEEP_SCAN":
    # Magnifying glass / radar sweeps across the open corridor pinging glowing target blips
    sx_m = int(60 + 740 * t_c) if t_dir > 0 else int(800 - 740 * t_c)
    sy_m = corr_y + int(28 * math.sin(t_c * 3.0 * math.pi))
    _draw_ring_burst(frame_rgba, sx_m + 78, sy_m + 78, t_c * 4.0, (92, 245, 198), 115, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e, sy_e, 14.0 * math.sin(t_c * 8.0)), sx_m, sy_m, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp1, sx_e, sy_e, -8.0 * math.sin(beat_phase * math.pi)), ax, ay, alpha_01 * 0.90)
    return

  if choreo == "ROCKET_VERTICAL_BLAST":
    # Blasts straight up from bottom safe rail through top edge with rising ember/sparkle plume
    rp = min(1.0, t_c * 1.15)
    rx_b = max(64, min(790, ax))
    ry_b = int(1220 - 1060 * (rp ** 1.35))
    shk_b = int(7 * math.sin(t_c * 60.0)) if rp < 0.25 else 0
    _draw_sparkle_particles(frame_rgba, rx_b + 82, min(1240, ry_b + 135), t_c, (255, 196, 68), 9, alpha_01)
    _draw_ring_burst(frame_rgba, rx_b + 82, 1210, min(1.0, rp * 2.2), (255, 152, 56), 135, alpha_01 * max(0.0, 1.0 - rp))
    _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e * 0.94, sy_e * 1.10, shk_b * 0.8), rx_b + shk_b, ry_b, alpha_01 * math.sin(math.pi * min(0.96, max(0.04, rp))) ** 0.25)
    if sp1 is not sp0:
      _paste_with_alpha(frame_rgba, _transform_sprite(sp1, sx_e, sy_e, 8.0 * math.sin(beat_phase * math.pi)), ax + (120 if ax < 620 else -120), ay, alpha_01 * 0.92)
    return

  if choreo == "ZIGZAG_BEAM_SWOOP":
    # Erratic diagonal swoop (UFO / comet / butterfly / winged wallet / doves) with shimmering trail
    zx = int(50 + 820 * t_c) if t_dir > 0 else int(870 - 820 * t_c)
    zy = max(210, min(1150, corr_y + int(115 * math.sin(t_c * 3.5 * math.pi))))
    _draw_sparkle_particles(frame_rgba, zx - t_dir * 38, zy + 75, t_c, (124, 232, 255), 7, alpha_01)
    for gi in (2, 1):
      gp = max(0.0, t_c - gi * 0.045)
      gx_t = int(50 + 820 * gp) if t_dir > 0 else int(870 - 820 * gp)
      gy_t = max(210, min(1150, corr_y + int(115 * math.sin(gp * 3.5 * math.pi))))
      _paste_with_alpha(frame_rgba, _transform_sprite(sp0, 0.84, 0.84, 16.0 * math.cos(gp * 3.5 * math.pi)), gx_t, gy_t, alpha_01 * (0.28 / gi))
    _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e, sy_e, 22.0 * math.cos(t_c * 3.5 * math.pi)), zx, zy, alpha_01)
    if sp1 is not sp0:
      _paste_with_alpha(frame_rgba, _transform_sprite(sp1, sx_e, sy_e, 8.0 * math.sin(beat_phase * math.pi)), ax, ay, alpha_01 * 0.88)
    return

  if choreo == "RAINBOW_ARCH_SWEEP":
    # Luminous parabolic rainbow / ribbon / arrow arch sweeping gracefully across open sky band
    od = ImageDraw.Draw(frame_rgba, "RGBA")
    arch_p = min(1.0, t_c / 0.72)
    n_arc = max(2, int(28 * arch_p))
    base_y_a = corr_y + 120
    arc_cols = ((255, 86, 152), (255, 212, 68), (64, 228, 255))
    for ci, ac in enumerate(arc_cols):
      pts_a = []
      for k in range(n_arc):
        u = k / 27.0
        px = int(64 + 860 * u) if t_dir > 0 else int(924 - 860 * u)
        py = int(base_y_a - 145 * (4.0 * u * (1.0 - u))) + ci * 9
        pts_a.append((px, py))
      if len(pts_a) >= 2:
        od.line(pts_a, fill=(*ac, int(175 * alpha_01)), width=7, joint="curve")
    u_tip = arch_p
    tx_a = int(64 + 860 * u_tip) if t_dir > 0 else int(924 - 860 * u_tip)
    ty_a = int(base_y_a - 145 * (4.0 * u_tip * (1.0 - u_tip))) - 65
    _draw_sparkle_particles(frame_rgba, tx_a + 60, ty_a + 65, t_c, (255, 224, 128), 7, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e, sy_e, -18.0 * (1.0 - 2.0 * u_tip) * t_dir), tx_a - 20, ty_a, alpha_01)
    if t_c >= 0.65 and sp1 is not sp0:
      _draw_ring_burst(frame_rgba, tx_a + 55, ty_a + 75, (t_c - 0.65) / 0.35, (255, 214, 72), 125, alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(sp1, sx_e, sy_e, 10.0 * math.sin(t_c * 16.0)), ax, ay, alpha_01)
    return

  if choreo == "TRAFFIC_LIGHT_CYCLE":
    # Drops smoothly from top into safe anchor, cycles glowing Red -> Yellow -> Green beacon rings, then lifts back
    drop_p = min(1.0, t_c / 0.18)
    exit_p = max(0.0, (t_c - 0.82) / 0.18)
    ty_t = int(ay - 220 * (1.0 - (1.0 - drop_p) ** 3) * (0.0 if drop_p >= 1.0 else 1.0) - 240 * (exit_p ** 2))
    ty_t = ay - int(240 * (1.0 - (1.0 - drop_p) ** 3) if drop_p < 1.0 else 0) - int(260 * (exit_p ** 2))
    phase_c = int(t_c * 3.0) % 3
    sig_col = ((255, 58, 78), (255, 212, 56), (56, 242, 138))[phase_c]
    _draw_ring_burst(frame_rgba, ax + 90, ty_t + 90, (t_c * 3.0) % 1.0, sig_col, 135, alpha_01)
    shk_t = int(6 * math.sin(t_c * 52.0)) if phase_c == 2 else 0
    _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e, sy_e, shk_t * 0.7), ax + shk_t, ty_t, alpha_01)
    if sp1 is not sp0:
      _paste_with_alpha(frame_rgba, _transform_sprite(sp1, sx_e, sy_e, 10.0 * math.sin(beat_phase * 2.0 * math.pi)), ax + 124, ty_t + 26, alpha_01)
    return

  if choreo == "SAFE_DROP_SLAM":
    # Heavy safe / stamp drops from above anchor and slams with squash + shockwave + micro-shake
    if t_c < 0.28:
      dp = t_c / 0.28
      sy_d = int(ay - 380 * (1.0 - dp ** 2))
      _paste_with_alpha(frame_rgba, _transform_sprite(sp0, 0.92, 1.14, 0.0), ax, sy_d, alpha_01)
    else:
      ip = (t_c - 0.28) / 0.72
      reb = math.exp(-ip * 6.5) * math.sin(ip * 22.0)
      shk_s = int(12 * math.exp(-ip * 7.0) * math.sin(ip * 45.0))
      _draw_ring_burst(frame_rgba, ax + 95, ay + 125, min(1.0, ip * 2.4), (255, 86, 98), 160, alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(sp0, 1.0 + 0.22 * max(0.0, -reb), 1.0 - 0.18 * max(0.0, -reb), shk_s * 0.5), ax + shk_s, ay - int(24 * abs(reb)), alpha_01)
      if sp1 is not sp0:
        _paste_with_alpha(frame_rgba, _transform_sprite(sp1, sx_e, sy_e, 14.0 * math.sin(ip * 12.0)), ax + 124, ay - int(28 * abs(reb)), alpha_01)
    return

  if choreo == "MAGNET_COIN_PULL":
    # Horseshoe magnet sweeps across open corridor pulling golden coins & banknotes straight into it
    mx_p = int(70 + 720 * t_c) if t_dir > 0 else int(790 - 720 * t_c)
    my_p = corr_y
    _draw_ring_burst(frame_rgba, mx_p + 85, my_p + 85, t_c * 3.5, (255, 214, 68), 110, alpha_01 * 0.85)
    for ci in range(4):
      lag = max(0.0, t_c - (ci + 1) * 0.07)
      cx_m = int(70 + 720 * lag) if t_dir > 0 else int(790 - 720 * lag)
      cy_m = my_p + int(32 * math.sin(t_c * 14.0 + ci * 1.6))
      _paste_with_alpha(frame_rgba, _transform_sprite(sp1 if ci % 2 == 0 else sp2, 0.72, 0.72, t_c * 240.0 + ci * 40), cx_m - t_dir * (38 + ci * 22), cy_m + 18, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e, sy_e, -14.0 * t_dir), mx_p, my_p, alpha_01)
    return

  if choreo == "BAR_GRAPH_RISE":
    # Glowing emerald/gold bar columns grow upward from the safe anchor base like skyscrapers
    od = ImageDraw.Draw(frame_rgba, "RGBA")
    bar_cols = ((64, 224, 255), (56, 242, 148), (255, 212, 68), (96, 255, 168))
    max_hs = (86, 128, 168, 214)
    base_by = min(1245, ay + 205)
    for bi in range(4):
      bp = max(0.0, min(1.0, (t_c - bi * 0.08) / 0.36))
      bh_c = int(max_hs[bi] * (1.0 - (1.0 - bp) ** 3))
      if bh_c > 4:
        bx1 = ax + 18 + bi * 58
        od.rounded_rectangle([bx1, base_by - bh_c, bx1 + 42, base_by], radius=8, fill=(*bar_cols[bi], int(195 * alpha_01)), outline=(255, 255, 252, int(175 * alpha_01)), width=2)
    _draw_sparkle_particles(frame_rgba, ax + 210, base_by - 190, t_c, (96, 255, 168), 7, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp1, sx_e, sy_e, 10.0 * math.sin(beat_phase * math.pi)), ax + 140, max(230, base_by - 255), alpha_01)
    return

  if choreo == "KEY_UNLOCK_FLASH":
    # Golden key flies in from left into padlock, unlocking with a bright radial starburst flash
    kp = min(1.0, t_c / 0.48)
    kx = int(ax - 240 + 260 * (1.0 - (1.0 - kp) ** 3))
    unlock_p = max(0.0, (t_c - 0.48) / 0.52)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp1, sx_e * (1.0 + 0.16 * math.sin(unlock_p * math.pi)), sy_e * (1.0 + 0.16 * math.sin(unlock_p * math.pi)), 12.0 * unlock_p), ax + 95, ay + 12, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e, sy_e, -18.0 * unlock_p), kx, ay + 24, alpha_01)
    if unlock_p > 0.02:
      _draw_starburst_flash(frame_rgba, ax + 165, ay + 95, unlock_p, (255, 232, 118), alpha_01)
      _draw_ring_burst(frame_rgba, ax + 165, ay + 95, unlock_p, (255, 214, 68), 150, alpha_01)
    return

  if choreo == "BULL_CHARGE_SWEEP":
    # Charging bull / F1 car / bullet train streaks edge-to-edge kicking up glowing speed puffs
    lead_b = sp0.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if t_dir > 0 else sp0
    bx_s = int(-150 + 1160 * t_c) if t_dir > 0 else int(1040 - 1160 * t_c)
    by_s = corr_y + int(10 * abs(math.sin(t_c * 24.0)))
    od = ImageDraw.Draw(frame_rgba, "RGBA")
    for di in range(4):
      dp = (t_c * 3.0 + di * 0.25) % 1.0
      dx_p = bx_s - t_dir * int(45 + 115 * dp)
      dy_p = by_s + 110 - int(35 * dp)
      dr_p = int(14 + 22 * dp)
      da_p = int(125 * (1.0 - dp) * alpha_01)
      if da_p > 6:
        od.ellipse([dx_p - dr_p, dy_p - dr_p, dx_p + dr_p, dy_p + dr_p], fill=(245, 238, 224, da_p))
    _paste_with_alpha(frame_rgba, _transform_sprite(lead_b, 0.90, 0.90, 0.0), bx_s - t_dir * 38, by_s + 4, alpha_01 * 0.28)
    _paste_with_alpha(frame_rgba, _transform_sprite(lead_b, sx_e, sy_e, -6.0 * t_dir), bx_s, by_s, alpha_01)
    return

  if choreo == "CLASH_COLLIDE_BURST":
    # Two sprites fly in from left & right edges, collide in the open pocket with a comic starburst & recoil
    if t_c < 0.44:
      cp = t_c / 0.44
      ease_c = cp ** 2
      lx_c = int(ax - 240 + 240 * ease_c)
      rx_c = int(ax + 360 - 240 * ease_c)
      _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e, sy_e, 14.0 * ease_c), lx_c, ay + 12, alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(sp1.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if sp1 is sp0 else sp1, sx_e, sy_e, -14.0 * ease_c), rx_c, ay + 12, alpha_01)
    else:
      bp = (t_c - 0.44) / 0.56
      rec = int(42 * math.sin(min(1.0, bp * 2.0) * math.pi))
      _draw_starburst_flash(frame_rgba, ax + 145, ay + 96, bp, (255, 224, 92), alpha_01)
      _draw_ring_burst(frame_rgba, ax + 145, ay + 96, bp, (255, 86, 118), 155, alpha_01)
      _draw_sparkle_particles(frame_rgba, ax + 145, ay + 96, t_c, (255, 214, 72), 9, alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e, sy_e, -16.0 * bp), ax - rec, ay + 12, alpha_01)
      _paste_with_alpha(frame_rgba, _transform_sprite(sp1.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if sp1 is sp0 else sp1, sx_e, sy_e, 16.0 * bp), ax + 120 + rec, ay + 12, alpha_01)
    return

  if choreo == "LIPSTICK_SPARKLE_GLIDE":
    # Glides across corridor painting a glossy rose-gold ribbon streak bursting into sparkles
    od = ImageDraw.Draw(frame_rgba, "RGBA")
    gp = min(1.0, t_c / 0.78)
    n_s = max(2, int(24 * gp))
    pts_g = []
    for k in range(n_s):
      u = k / 23.0
      px = int(75 + 790 * u) if t_dir > 0 else int(865 - 790 * u)
      py = int(corr_y + 95 + 32 * math.sin(u * 3.0 * math.pi))
      pts_g.append((px, py))
    if len(pts_g) >= 2:
      od.line(pts_g, fill=(244, 78, 146, int(135 * alpha_01)), width=22, joint="curve")
      od.line(pts_g, fill=(255, 218, 232, int(215 * alpha_01)), width=6, joint="curve")
    lx_g, ly_g = pts_g[-1]
    _draw_sparkle_particles(frame_rgba, lx_g, ly_g, t_c, (255, 198, 224), 8, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e, sy_e, -24.0 * t_dir), lx_g - 65, ly_g - 110, alpha_01)
    return

  if choreo == "RISING_BUBBLES_POP":
    # Translucent pastel bubbles / petals / sky lanterns float smoothly upward popping into sparkles
    od = ImageDraw.Draw(frame_rgba, "RGBA")
    for bi in range(8):
      bp = (t_c * 1.25 + bi * 0.14) % 1.0
      bx_b = int(70 + ((bi * 124) % 830) + 26 * math.sin(bp * 5.0 + bi))
      by_b = int(1220 - 990 * bp)
      br_b = 18 + (bi % 3) * 9
      ba_b = int(165 * math.sin(math.pi * bp) * alpha_01)
      if ba_b > 6:
        col_b = _PRISM_2050_PALETTE[bi % len(_PRISM_2050_PALETTE)]
        od.ellipse([bx_b - br_b, by_b - br_b, bx_b + br_b, by_b + br_b], fill=(*col_b, int(ba_b * 0.35)), outline=(255, 255, 255, ba_b), width=3)
        od.ellipse([bx_b - br_b // 2, by_b - br_b // 2, bx_b - br_b // 6, by_b - br_b // 6], fill=(255, 255, 255, int(ba_b * 0.9)))
    _draw_sparkle_particles(frame_rgba, ax + 115, ay + 85, t_c, (255, 212, 236), 7, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e, sy_e, 10.0 * math.sin(beat_phase * math.pi)), ax, ay + int(16 * math.sin(beat_phase * 2.0 * math.pi)), alpha_01)
    if sp1 is not sp0:
      _paste_with_alpha(frame_rgba, _transform_sprite(sp1, sx_e, sy_e, -10.0 * math.sin(beat_phase * math.pi)), ax + 118, ay + 24 - int(14 * math.sin(beat_phase * 2.0 * math.pi)), alpha_01)
    return

  if choreo == "FILMSTRIP_POPCORN_SHOW":
    # Scrolling translucent cinema filmstrip along corridor + snapping clapperboard & star burst
    od = ImageDraw.Draw(frame_rgba, "RGBA")
    fy1, fy2 = corr_y + 24, corr_y + 116
    od.rectangle([0, fy1, CANVAS_W, fy2], fill=(12, 16, 28, int(145 * alpha_01)))
    off_x = int(t_c * 720) % 64
    for sx_f in range(-64, CANVAS_W + 64, 64):
      fx_k = sx_f - off_x
      od.rounded_rectangle([fx_k, fy1 + 8, fx_k + 26, fy1 + 22], radius=3, fill=(255, 218, 86, int(195 * alpha_01)))
      od.rounded_rectangle([fx_k, fy2 - 22, fx_k + 26, fy2 - 8], radius=3, fill=(255, 218, 86, int(195 * alpha_01)))
    clap_ang = -24.0 * math.sin(min(1.0, (beat_phase % 1.0) / 0.25) * math.pi) if (beat_phase % 1.0) < 0.25 else 0.0
    _draw_starburst_flash(frame_rgba, ax + 135, ay + 75, beat_phase, (255, 226, 118), alpha_01 * 0.85)
    _paste_with_alpha(frame_rgba, _transform_sprite(sp0, sx_e, sy_e, clap_ang), ax, ay + 12, alpha_01)
    if sp2 is not sp0:
      _paste_with_alpha(frame_rgba, _transform_sprite(sp2, sx_e, sy_e, 12.0 * math.sin(beat_phase * 2.0 * math.pi)), ax + 124, ay + 18 - int(20 * abs(math.sin(beat_phase * math.pi))), alpha_01)
    return

  _draw_cluster_neon_backlight(
      frame_rgba, ax + assets.get("w", 280) // 2, ay + assets.get("h", 220) // 2,
      t_c, key, min(1.0, alpha_01 * (0.88 + 0.34 * ve_boost)),
  )

  if choreo == "ORBIT_SLINGSHOT" and len(sprites) >= 3:
    rocket, planet, face = sprites[:3]
    orb_a = t_c * 3.0 * math.pi
    rk_p = (t_c * 1.8) % 1.0
    rk_x, rk_y = ax - 24 + int(175 * rk_p), ay + 122 - int(118 * rk_p)
    _draw_sparkle_particles(frame_rgba, rk_x + 48, rk_y + 115, t_c, (112, 224, 255), 8, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(planet, sx_e, sy_e, 14.0 * math.sin(orb_a)), ax + 112 + int(42 * math.cos(orb_a)), ay + 48 + int(22 * math.sin(orb_a)), alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(rocket, sx_e, sy_e, -12.0 + 8.0 * math.sin(t_c * 18.0)), rk_x, rk_y, alpha_01 * (math.sin(math.pi * rk_p) ** 0.35))
    _paste_with_alpha(frame_rgba, _transform_sprite(face, sx_e, sy_e, 8.0 * math.sin(beat_phase * math.pi)), ax + 104, ay + 82, alpha_01)
    return

  if choreo == "BASS_BOUNCE_EQ" and len(sprites) >= 3:
    s0, s1, face = sprites[:3]
    cyc = (beat_phase * 1.5) % 1.0
    thump = math.sin(min(1.0, cyc / 0.22) * math.pi) if cyc < 0.22 else (0.75 * math.sin(min(1.0, (cyc - 0.26) / 0.20) * math.pi) if 0.26 <= cyc < 0.46 else 0.0)
    _draw_ring_burst(frame_rgba, ax + 145, ay + 105, beat_phase * 1.5, (164, 96, 255), 140, alpha_01)
    _draw_ring_burst(frame_rgba, ax + 145, ay + 105, beat_phase * 1.5 + 0.35, (64, 224, 255), 115, alpha_01 * 0.85)
    _paste_with_alpha(frame_rgba, _transform_sprite(s0, sx_e * (1.0 + 0.22 * thump), sy_e * (1.0 - 0.14 * thump), 12.0 * math.sin(beat_phase * 2 * math.pi)), ax, ay + 10 - int(20 * thump), alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(s1, sx_e * (1.0 + 0.18 * thump), sy_e * (1.0 + 0.18 * thump), -14.0 * thump), ax + 118, ay - 6 - int(14 * thump), alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(face, sx_e * (1.0 + 0.10 * thump), sy_e * (1.0 + 0.10 * thump), 0.0), ax + 82, ay + 78 - int(10 * thump), alpha_01)
    return

  if choreo == "CHARGE_SURGE" and len(sprites) >= 3:
    p0, p1, p2 = sprites[0], sprites[1], sprites[-1]
    surge = abs(math.sin(beat_phase * math.pi * 1.3))
    _draw_ring_burst(frame_rgba, ax + 142, ay + 102, t_c * 3.8, (72, 238, 255), 130, alpha_01)
    _draw_sparkle_particles(frame_rgba, ax + 142, ay + 95, t_c, (124, 255, 198), 8, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(p0, sx_e * (0.96 + 0.18 * surge), sy_e * (0.96 + 0.18 * surge), 8.0 * math.sin(t_c * 24.0)), ax, ay + 14 - int(18 * surge), alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(p1, sx_e, sy_e, -14.0 * math.sin(t_c * 20.0)), ax + 118, ay - 4 - int(14 * surge), alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(p2, sx_e, sy_e, 6.0 * math.sin(beat_phase * 2 * math.pi)), ax + 88, ay + 76, alpha_01)
    return

  if choreo == "PORTAL_SWIRL" and len(sprites) >= 3:
    swords, orb, face = sprites[:3]
    swirl_a = t_c * 2.8 * math.pi
    _draw_ring_burst(frame_rgba, ax + 145, ay + 105, t_c * 3.2, (192, 92, 255), 145, alpha_01)
    _draw_ring_burst(frame_rgba, ax + 145, ay + 105, t_c * 3.2 + 0.5, (255, 206, 86), 115, alpha_01)
    _draw_sparkle_particles(frame_rgba, ax + 145, ay + 105, t_c, (226, 152, 255), 9, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(orb, sx_e * (1.0 + 0.12 * math.sin(swirl_a)), sy_e * (1.0 + 0.12 * math.sin(swirl_a)), 0.0), ax + 110, ay + 6, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(swords, sx_e, sy_e, 24.0 * math.sin(swirl_a)), ax + int(18 * math.cos(swirl_a)), ay + 18 + int(18 * math.sin(swirl_a)), alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(face, sx_e, sy_e, -10.0 * math.sin(swirl_a)), ax + 82, ay + 78, alpha_01)
    return

  if choreo == "SPOTLIGHT_CLAP" and len(sprites) >= 3:
    hero, star, face = sprites[:3]
    cyc = beat_phase % 1.0
    clap_ang = -24.0 * math.sin(min(1.0, cyc / 0.25) * math.pi) if cyc < 0.25 else 0.0
    _draw_starburst_flash(frame_rgba, ax + 195, ay + 55, beat_phase, (255, 224, 112), alpha_01 * 0.85)
    _draw_sparkle_particles(frame_rgba, ax + 145, ay + 95, t_c, (255, 226, 128), 7, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(hero, sx_e, sy_e, clap_ang), ax, ay + 14 - int(18 * abs(math.sin(cyc * math.pi))), alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(star, sx_e, sy_e, t_c * 180.0), ax + 124, ay - 8, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(face, sx_e, sy_e, 8.0 * math.sin(beat_phase * 2 * math.pi)), ax + 90, ay + 76, alpha_01)
    return

  if choreo == "ZODIAC_ORBIT" and len(sprites) >= 3:
    orb, moon, spk = sprites[:3]
    ang = t_c * 2.4 * math.pi
    _draw_ring_burst(frame_rgba, ax + 115, ay + 105, t_c * 2.0, (252, 206, 78), 135, alpha_01 * 0.8)
    _draw_sparkle_particles(frame_rgba, ax + 115, ay + 105, t_c, (255, 228, 128), 8, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(orb, sx_e * (1.0 + 0.08 * math.sin(ang)), sy_e * (1.0 + 0.08 * math.sin(ang)), 0.0), ax + 24, ay + 24, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(moon, sx_e, sy_e, 14.0 * math.sin(ang)), ax + 88 + int(68 * math.cos(ang)), ay + 48 + int(42 * math.sin(ang)), alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(spk, sx_e, sy_e, -18.0 * math.cos(ang)), ax + 88 - int(62 * math.cos(ang)), ay + 48 - int(38 * math.sin(ang)), alpha_01)
    return

  if choreo == "RISING_STEAM_WISPS" and len(sprites) >= 3:
    vessel, accent_p, face = sprites[:3]
    bob = int(12 * math.sin(beat_phase * 2.0 * math.pi))
    _draw_steam_wisps(frame_rgba, ax + 92, ay + 36, t_c, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(vessel, sx_e, sy_e, 6.0 * math.sin(beat_phase * math.pi)), ax, ay + 28 + bob // 2, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(accent_p, sx_e, sy_e, -14.0 * math.sin(beat_phase * 2 * math.pi)), ax + 124, ay - 6 - bob // 2, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(face, sx_e, sy_e, 8.0 * math.sin(beat_phase * math.pi)), ax + 96, ay + 74 - bob // 2, alpha_01)
    return

  if choreo == "PARABOLIC_SMASH_TRAIL" and len(sprites) >= 3:
    ball, sub, face = sprites[:3]
    cyc = beat_phase % 1.0
    for gi in (3, 2, 1):
      gp = max(0.0, cyc - gi * 0.055)
      arc_h = 4.0 * gp * (1.0 - gp)
      _paste_with_alpha(frame_rgba, _transform_sprite(ball, 0.85, 0.85, gp * 260.0), ax - 18 + int(85 * gp), ay + 76 - int(96 * arc_h), alpha_01 * (0.28 / gi))
    arc_cur = 4.0 * cyc * (1.0 - cyc)
    bx, by = ax - 18 + int(85 * cyc), ay + 76 - int(96 * arc_cur)
    land_sq = 1.18 if (cyc < 0.08 or cyc > 0.92) else 1.0
    if cyc < 0.15:
      _draw_ring_burst(frame_rgba, bx + 85, by + 110, cyc / 0.15, (255, 214, 72), 115, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(sub, sx_e, sy_e, 10.0 * math.sin(beat_phase * 2 * math.pi)), ax + 122, ay - 6, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(ball, sx_e * land_sq, sy_e / land_sq, cyc * 260.0), bx, by, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(face, sx_e, sy_e, -8.0 * math.sin(beat_phase * math.pi)), ax + 98, ay + 82 - int(16 * arc_cur), alpha_01)
    return

  if choreo == "SHUTTER_FLASH_BURST" and len(sprites) >= 2:
    s0, s1 = sprites[0], sprites[1]
    s2 = sprites[2] if len(sprites) >= 3 else None
    _draw_starburst_flash(frame_rgba, ax + 108, ay + 68, beat_phase, (255, 248, 210), alpha_01)
    _draw_sparkle_particles(frame_rgba, ax + 140, ay + 100, t_c, (255, 224, 128), 8, alpha_01)
    hop = abs(math.sin(beat_phase * math.pi))
    _paste_with_alpha(frame_rgba, _transform_sprite(s0, sx_e * (0.96 + 0.14 * hop), sy_e * (0.96 + 0.14 * hop), -10.0 * hop), ax, ay + 12 - int(16 * hop), alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(s1, sx_e, sy_e, 18.0 * math.sin(beat_phase * 2 * math.pi)), ax + 122, ay - 4, alpha_01)
    if s2 is not None:
      _paste_with_alpha(frame_rgba, _transform_sprite(s2, sx_e, sy_e, 8.0 * math.sin(beat_phase * math.pi)), ax + 92, ay + 78 - int(12 * hop), alpha_01)
    return

  if choreo == "CONFETTI_FOUNTAIN" and len(sprites) >= 3:
    p0, p1, p2 = sprites[:3]
    hop = abs(math.sin(beat_phase * math.pi))
    _draw_confetti_fountain(frame_rgba, ax + 145, ay + 105, t_c, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(p0, sx_e * (0.96 + 0.18 * hop), sy_e * (0.96 + 0.18 * hop), 10.0 * math.sin(beat_phase * 2 * math.pi)), ax, ay + 14 - int(28 * hop), alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(p1, sx_e, sy_e, -16.0 * math.sin(beat_phase * 2 * math.pi)), ax + 122, ay - 6 - int(18 * hop), alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(p2, sx_e, sy_e, 10.0 * math.sin(beat_phase * math.pi)), ax + 90, ay + 76 - int(14 * hop), alpha_01)
    return

  if choreo == "TWIN_BANTER_PINGPONG" and len(sprites) >= 2:
    s0, s1 = sprites[0], sprites[1]
    turn0, turn1 = max(0.0, math.sin(beat_phase * math.pi)), max(0.0, -math.sin(beat_phase * math.pi))
    if key in ("BEAUTY_GLOW", "CHEEKY_SNUB"):
      _draw_sparkle_particles(frame_rgba, ax + 135, ay + 100, t_c, (255, 224, 158), 6, alpha_01 * 0.85)
    _paste_with_alpha(frame_rgba, _transform_sprite(s0, sx_e * (0.96 + 0.18 * turn0), sy_e * (0.96 + 0.18 * turn0), 14.0 * turn0), ax + int(14 * turn0), ay + 18 - int(24 * turn0), alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(s1, sx_e * (0.96 + 0.18 * turn1), sy_e * (0.96 + 0.18 * turn1), -14.0 * turn1), ax + 104 - int(14 * turn1), ay + 34 - int(24 * turn1), alpha_01)
    return

  if key == "MONEY_IDEA":
    c0, c1, c2, face, bulb = sprites[:5]
    bump = max(0.0, math.sin(beat_phase * math.pi)) ** 2
    # Radial bulb flash burst + clinking golden ₹ coins + glint stars
    _draw_ring_burst(frame_rgba, ax + 210, ay + 45, beat_phase, (255, 224, 96), 110, alpha_01 * 0.85)
    _draw_sparkle_particles(frame_rgba, ax + 145, ay + 105, t_c, (255, 232, 120), 6, alpha_01)
    b_sp = _transform_sprite(bulb, sx_e * (1.0 + 0.18 * bump), sy_e * (1.0 + 0.18 * bump), 12.0 * math.sin(beat_phase * 2 * math.pi))
    f_sp = _transform_sprite(face, sx_e * (1.0 + 0.08 * bump), sy_e * (1.0 - 0.06 * bump), 7.0 * math.sin(beat_phase * 2 * math.pi))
    _paste_with_alpha(frame_rgba, b_sp, ax + 144, ay - 20 - int(18 * bump), alpha_01)
    _paste_with_alpha(frame_rgba, f_sp, ax + 18, ay - 14 + int(10 * math.sin(beat_phase * 2 * math.pi)), alpha_01)
    xs = [ax - 12 + int(24 * bump), ax + 76, ax + 164 - int(24 * bump)]
    ys = [ay + 84 - int(12 * bump), ay + 72 - int(26 * bump), ay + 84 - int(12 * bump)]
    for i, sp in enumerate((c0, c1, c2)):
      sc = 1.0 + (0.16 if i == 1 else 0.08) * bump
      sp_s = _transform_sprite(sp, sx_e * sc, sy_e * sc, (14.0 if i == 0 else (-14.0 if i == 2 else 0.0)) * bump)
      _paste_with_alpha(frame_rgba, sp_s, xs[i], ys[i], alpha_01)

  elif key == "PROFIT":
    c0, c1, c2, face, chart = sprites[:5]
    pop = abs(math.sin(beat_phase * math.pi))
    _draw_sparkle_particles(frame_rgba, ax + 150, ay + 90, t_c, (118, 255, 168), 8, alpha_01)
    ch_sp = _transform_sprite(chart, sx_e * (1.0 + 0.14 * pop), sy_e * (1.0 + 0.14 * pop), 8.0 * pop)
    f_sp = _transform_sprite(face, sx_e * (1.0 + 0.12 * pop), sy_e * (1.0 - 0.08 * pop), 10.0 * math.sin(beat_phase * 2 * math.pi))
    _paste_with_alpha(frame_rgba, ch_sp, ax + 148, ay - 18 - int(26 * pop), alpha_01)
    _paste_with_alpha(frame_rgba, f_sp, ax + 20, ay - 16 - int(22 * pop), alpha_01)
    for i, sp in enumerate((c0, c1, c2)):
      loc_p = (beat_phase - i * 0.18) % 1.0
      hop = math.sin(math.pi * max(0.0, min(1.0, loc_p * 1.25))) if loc_p < 0.8 else 0.0
      dy = int(116 - 96 * hop)
      sp_t = _transform_sprite(sp, sx_e * (1.0 - 0.10 * hop), sy_e * (1.0 + 0.16 * hop), 18.0 * math.sin(loc_p * 2 * math.pi))
      _paste_with_alpha(frame_rgba, sp_t, ax - 8 + i * 82, ay + dy, alpha_01)

  elif key == "LOSS":
    c0, c1, c2, face, chart = sprites[:5]
    dip_g = abs(math.sin(beat_phase * math.pi))
    wince = int(8 * math.sin(t_c * 48.0) * dip_g)
    ch_sp = _transform_sprite(chart, sx_e, sy_e, -14.0 * dip_g)
    f_sp = _transform_sprite(face, sx_e * (1.0 + 0.08 * dip_g), sy_e * (1.0 - 0.08 * dip_g), -8.0 * math.sin(beat_phase * 2 * math.pi))
    _paste_with_alpha(frame_rgba, ch_sp, ax + 148, ay - 14 + int(26 * dip_g), alpha_01)
    _paste_with_alpha(frame_rgba, f_sp, ax + 20 + wince, ay - 10 + int(16 * dip_g), alpha_01)
    for i, sp in enumerate((c0, c1, c2)):
      loc_p = (beat_phase - i * 0.18) % 1.0
      dip = math.sin(math.pi * max(0.0, min(1.0, loc_p * 1.25))) if loc_p < 0.8 else 0.0
      dy = int(28 + 88 * dip)
      sp_r = _transform_sprite(sp, sx_e * (1.0 + 0.12 * dip), sy_e * (1.0 - 0.10 * dip), -24.0 * dip)
      _paste_with_alpha(frame_rgba, sp_r, ax - 8 + i * 82, ay + dy, alpha_01)

  elif key == "BORDER_MILITARY":
    siren, shield, face = sprites[:3]
    pulse = abs(math.sin(beat_phase * math.pi))
    # Alternating red & blue police/military strobe beacon flare behind siren!
    strobe_col = (255, 48, 68) if (int(t_c * 14) % 2 == 0) else (48, 138, 255)
    _draw_ring_burst(frame_rgba, ax + 90, ay + 90, t_c * 4.5, strobe_col, 135, alpha_01)
    shudder = int(9 * math.sin(t_c * 58.0) * pulse)
    h_s = _transform_sprite(siren, sx_e * (0.94 + 0.20 * pulse), sy_e * (0.94 + 0.20 * pulse), 12.0 * math.sin(t_c * 32.0))
    sh_s = _transform_sprite(shield, sx_e * (1.0 + 0.14 * pulse), sy_e * (1.0 + 0.14 * pulse), -8.0 * pulse)
    f_s = _transform_sprite(face, sx_e, sy_e, 8.0 * math.sin(t_c * 36.0))
    _paste_with_alpha(frame_rgba, h_s, ax + shudder, ay - int(12 * pulse), alpha_01)
    _paste_with_alpha(frame_rgba, sh_s, ax + 114, ay + 12 + int(10 * pulse), alpha_01)
    _paste_with_alpha(frame_rgba, f_s, ax + 68 + shudder // 2, ay + 78 - int(10 * pulse), alpha_01)

  elif key == "COURT_BAN_LEGAL":
    scales, prohib, face = sprites[:3]
    # Heavy stamp-slam on '🚫' from 1.55x -> 1.0x with crimson shockwave ring!
    slam_p = (beat_phase % 1.0)
    slam_sc = 1.55 - 0.55 * min(1.0, slam_p / 0.28) if slam_p < 0.35 else (0.92 + 0.08 * min(1.0, (slam_p - 0.35) / 0.2))
    if slam_p >= 0.26:
      _draw_ring_burst(frame_rgba, ax + 190, ay + 95, (slam_p - 0.26) / 0.74, (238, 46, 68), 125, alpha_01)
    sc_s = _transform_sprite(scales, sx_e, sy_e, 14.0 * math.sin(beat_phase * 2 * math.pi))
    pr_s = _transform_sprite(prohib, sx_e * slam_sc, sy_e * slam_sc, -10.0 * (slam_sc - 1.0))
    f_jump = int(-20 * max(0.0, math.sin(slam_p * math.pi)))
    f_s = _transform_sprite(face, sx_e, sy_e, 0.0)
    _paste_with_alpha(frame_rgba, sc_s, ax, ay + 10, alpha_01)
    _paste_with_alpha(frame_rgba, pr_s, ax + 112 - int((pr_s.width - prohib.width) * 0.5), ay + 12 - int((pr_s.height - prohib.height) * 0.5), alpha_01)
    _paste_with_alpha(frame_rgba, f_s, ax + 68, ay + 82 + f_jump, alpha_01)

  elif key == "TRAVEL_DISRUPT":
    plane, prohib, face = sprites[:3]
    # Plane flies in & recoils off '🚫' with jittery stall
    cyc = beat_phase % 1.0
    fly_x = int(-42 + 64 * math.sin(min(1.0, cyc * 1.4) * math.pi))
    stall_ang = -18.0 * math.sin(cyc * math.pi)
    pl_s = _transform_sprite(plane, sx_e, sy_e, stall_ang)
    pr_s = _transform_sprite(prohib, sx_e * (1.0 + 0.16 * abs(math.sin(cyc * math.pi))), sy_e * (1.0 + 0.16 * abs(math.sin(cyc * math.pi))), 0.0)
    f_s = _transform_sprite(face, sx_e, sy_e, -10.0 * math.sin(cyc * math.pi))
    _paste_with_alpha(frame_rgba, pl_s, ax + fly_x, ay + int(14 * math.sin(cyc * 2 * math.pi)), alpha_01)
    _paste_with_alpha(frame_rgba, pr_s, ax + 122, ay + 4, alpha_01)
    _paste_with_alpha(frame_rgba, f_s, ax + 72, ay + 82 + int(14 * math.sin(cyc * math.pi)), alpha_01)

  elif key == "MARITIME_CRISIS":
    ship, sos, face = sprites[:3]
    rock = 16.0 * math.sin(beat_phase * 2.0 * math.pi)
    _draw_ring_burst(frame_rgba, ax + 195, ay + 65, t_c * 3.5, (255, 76, 88), 130, alpha_01)
    s_rot = _transform_sprite(ship, sx_e, sy_e, rock)
    sos_sc = 0.92 + 0.22 * abs(math.sin(beat_phase * math.pi))
    sos_s = _transform_sprite(sos, sx_e * sos_sc, sy_e * sos_sc, 0.0)
    f_s = _transform_sprite(face, sx_e, sy_e, -rock * 0.45)
    _paste_with_alpha(frame_rgba, s_rot, ax, ay + int(16 * math.sin(beat_phase * 2 * math.pi)), alpha_01)
    _paste_with_alpha(frame_rgba, sos_s, ax + 128, ay - 8, alpha_01)
    _paste_with_alpha(frame_rgba, f_s, ax + 102, ay + 78, alpha_01)

  elif key == "WEATHER_COLD":
    face, flake, sm_flake = sprites[:3]
    # Rapid teeth-chattering shiver on 🥶 + 4 falling spinning snowflakes!
    shiv_x = int(9 * math.sin(t_c * 72.0))
    shiv_y = int(4 * math.cos(t_c * 64.0))
    f_s = _transform_sprite(face, sx_e * 1.04, sy_e * 0.96, 6.0 * math.sin(t_c * 44.0))
    fl_s = _transform_sprite(flake, sx_e, sy_e, t_c * 240.0)
    _paste_with_alpha(frame_rgba, f_s, ax + shiv_x, ay + 14 + shiv_y, alpha_01)
    _paste_with_alpha(frame_rgba, fl_s, ax + 108, ay + 24 + int(18 * math.sin(beat_phase * 2 * math.pi)), alpha_01)
    for fi in range(4):
      fp = (t_c * 1.8 + fi * 0.27) % 1.0
      fx = ax + 20 + fi * 68 + int(18 * math.sin(fp * 6.0 + fi))
      fy = ay - 30 + int(230 * fp)
      sf = _transform_sprite(sm_flake, 0.75, 0.75, fp * 360.0)
      _paste_with_alpha(frame_rgba, sf, fx, fy, alpha_01 * math.sin(math.pi * fp))

  elif key == "SPORTS_COLLAPSE":
    cric, face = sprites[:2]
    drop = abs(math.sin(beat_phase * math.pi))
    _draw_ring_burst(frame_rgba, ax + 140, ay + 105, beat_phase, (255, 112, 82), 120, alpha_01 * 0.75)
    c_r = _transform_sprite(cric, sx_e, sy_e, -28.0 * drop)
    f_s = _transform_sprite(face, sx_e * (0.94 + 0.20 * drop), sy_e * (0.94 + 0.20 * drop), 10.0 * math.sin(t_c * 40.0))
    _paste_with_alpha(frame_rgba, c_r, ax, ay + int(26 * drop), alpha_01)
    _paste_with_alpha(frame_rgba, f_s, ax + 98, ay + 28 - int(18 * drop), alpha_01)

  elif key in ("SPORTS_WIN", "BULLION_GOLD", "TECH_AI", "OTT_CINEMA"):
    p0, p1, p2 = sprites[:3]
    hop = abs(math.sin(beat_phase * math.pi))
    p_col = (96, 226, 255) if key == "TECH_AI" else (255, 224, 96)
    _draw_sparkle_particles(frame_rgba, ax + 145, ay + 100, t_c, p_col, 8, alpha_01)
    p0_s = _transform_sprite(p0, sx_e * (0.95 + 0.18 * hop), sy_e * (0.95 + 0.18 * hop), 10.0 * math.sin(beat_phase * 2 * math.pi))
    p1_s = _transform_sprite(p1, sx_e * (1.0 + 0.14 * hop), sy_e * (1.0 + 0.14 * hop), 22.0 * math.sin(beat_phase * 2 * math.pi))
    p2_s = _transform_sprite(p2, sx_e, sy_e, -10.0 * math.sin(beat_phase * 2 * math.pi))
    _paste_with_alpha(frame_rgba, p0_s, ax, ay + 12 - int(28 * hop), alpha_01)
    _paste_with_alpha(frame_rgba, p1_s, ax + 124, ay - 6 - int(16 * hop), alpha_01)
    _paste_with_alpha(frame_rgba, p2_s, ax + 94, ay + 74 - int(14 * hop), alpha_01)

  elif key == "TRAGEDY_SOLEMN":
    candle, hands = sprites[:2]
    flicker = 0.96 + 0.06 * math.sin(t_c * 14.0)
    halo_base = _ICON_MEM_CACHE.get(("solemn_candle_halo", 240))
    if halo_base is None:
      ht = Image.new("RGBA", (240, 240), (0, 0, 0, 0))
      ImageDraw.Draw(ht).ellipse([52, 52, 188, 188], fill=(255, 206, 118, 62))
      halo_base = ht.filter(ImageFilter.GaussianBlur(18))
      _ICON_MEM_CACHE[("solemn_candle_halo", 240)] = halo_base
    _paste_with_alpha(frame_rgba, halo_base, ax + 90 - 120, ay + 55 - 120, alpha_scale=flicker * alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(candle, flicker, flicker, 0.0), ax + 6, ay + 10, alpha_01)
    _paste_with_alpha(frame_rgba, hands, ax + 102, ay + 36, alpha_01)

  elif key == "URGENT_ALERT":
    warn, excl, face = sprites[:3]
    pulse = abs(math.sin(beat_phase * math.pi))
    shudder = int(10 * math.sin(t_c * 58.0) * pulse)
    _draw_ring_burst(frame_rgba, ax + 145, ay + 100, beat_phase, (255, 76, 82), 130, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(warn, sx_e * (1.0 + 0.16 * pulse), sy_e * (1.0 + 0.16 * pulse), 8.0 * math.sin(t_c * 32.0)), ax + shudder, ay - int(10 * pulse), alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(excl, sx_e, sy_e, -14.0 * pulse), ax + 118, ay + 12, alpha_01)
    _paste_with_alpha(frame_rgba, _transform_sprite(face, sx_e, sy_e, 0.0), ax + 72, ay + 80 - int(10 * pulse), alpha_01)

  else:
    # 2-sprite expressive pair (Beauty, Food, Cheeky Snub, Rain/Hot Weather)
    s0, s1 = sprites[0], sprites[1]
    hop = math.sin(beat_phase * 2.0 * math.pi)
    if key in ("BEAUTY_GLOW", "FOOD_CULINARY", "CHEEKY_SNUB"):
      _draw_sparkle_particles(frame_rgba, ax + 135, ay + 105, t_c, (255, 224, 152), 6, alpha_01 * 0.85)
    s0_r = _transform_sprite(s0, sx_e * (1.0 + 0.10 * abs(hop)), sy_e * (1.0 - 0.06 * abs(hop)), 14.0 * hop)
    s1_r = _transform_sprite(s1, sx_e * (1.0 - 0.06 * abs(hop)), sy_e * (1.0 + 0.12 * abs(hop)), -18.0 * hop)
    _paste_with_alpha(frame_rgba, s0_r, ax, ay + int(22 * hop), alpha_01)
    _paste_with_alpha(frame_rgba, s1_r, ax + 104, ay + 32 - int(16 * hop), alpha_01)


# =============================================================================
# 5. BUILT-IN INDIAN FESTIVAL CALENDAR & LARGE MULTI-OBJECT 3D FESTIVAL ENGINE
# =============================================================================
SOLEMN_FESTIVAL_MUTE_RE = re.compile(
    r"\b(death\s+toll|dead|killed|lives\s+lost|passes?\s+away|passed\s+away|died\s+at|"
    r"obituary|funeral|mourns?|fatal|tragedy|bus\s+crash|miners?\s+trapped|bodies\s+recovered|"
    r"bunkers?|war\b|airstrike|missile|shelling|terror|blast|murder|rape|suicide)\b",
    re.I,
)


def detect_active_indian_festival(now_ist: Optional[datetime] = None) -> tuple[str, str]:
  """Returns (festival_key, festival_name) for today's IST date or FORCE_FESTIVAL env var, else ('', '')."""
  forced = os.environ.get("FORCE_FESTIVAL", "").strip().upper()
  if forced in ("NONE", "OFF", "0", "FALSE"):
    return "", ""
  if forced:
    return forced, forced.replace("_", " ").title()
  dt = now_ist or datetime.now(_IST)
  md = (dt.month, dt.day)
  ymd = dt.strftime("%Y-%m-%d")
  fixed_map = {
      (12, 24): ("CHRISTMAS", "Christmas Eve"),
      (12, 25): ("CHRISTMAS", "Christmas"),
      (12, 31): ("NEW_YEAR", "New Year's Eve"),
      (1, 1): ("NEW_YEAR", "New Year"),
      (1, 14): ("MAKAR_SANKRANTI", "Makar Sankranti"),
      (1, 15): ("MAKAR_SANKRANTI", "Poush Sankranti"),
      (1, 26): ("REPUBLIC_DAY", "Republic Day"),
      (4, 14): ("POHELA_BOISHAKH", "Pohela Boishakh"),
      (4, 15): ("POHELA_BOISHAKH", "Pohela Boishakh"),
      (8, 15): ("INDEPENDENCE_DAY", "Independence Day"),
      (10, 2): ("GANDHI_JAYANTI", "Gandhi Jayanti"),
  }
  lunar_map = {
      "2026-01-23": ("SARASWATI_PUJA", "Saraswati Puja"),
      "2026-03-03": ("HOLI", "Dol Jatra"),
      "2026-03-04": ("HOLI", "Holi"),
      "2026-03-20": ("EID", "Eid-ul-Fitr"),
      "2026-03-21": ("EID", "Eid-ul-Fitr"),
      "2026-05-27": ("EID", "Eid-ul-Adha"),
      "2026-08-28": ("RAKSHA_BANDHAN", "Raksha Bandhan"),
      "2026-09-04": ("JANMASHTAMI", "Janmashtami"),
      "2026-09-14": ("GANESH_CHATURTHI", "Ganesh Chaturthi"),
      "2026-10-17": ("DURGA_PUJA", "Durga Puja"),
      "2026-10-18": ("DURGA_PUJA", "Durga Puja"),
      "2026-10-19": ("DURGA_PUJA", "Durga Puja"),
      "2026-10-20": ("DURGA_PUJA", "Durga Puja"),
      "2026-10-21": ("DURGA_PUJA", "Bijoya Dashami"),
      "2026-11-08": ("DIWALI", "Kali Puja & Diwali"),
      "2026-11-09": ("DIWALI", "Diwali"),
      "2026-11-15": ("CHHATH_PUJA", "Chhath Puja"),
      "2027-02-11": ("SARASWATI_PUJA", "Saraswati Puja"),
      "2027-03-22": ("HOLI", "Holi"),
      "2027-10-06": ("DURGA_PUJA", "Durga Puja"),
      "2027-10-07": ("DURGA_PUJA", "Durga Puja"),
      "2027-10-08": ("DURGA_PUJA", "Durga Puja"),
      "2027-10-09": ("DURGA_PUJA", "Durga Puja"),
      "2027-10-10": ("DURGA_PUJA", "Bijoya Dashami"),
      "2027-10-29": ("DIWALI", "Diwali"),
  }
  return lunar_map.get(ymd) or fixed_map.get(md) or ("", "")


def is_festival_muted_for_beat(title_txt: str, narration: str = "", preset_key: str = "") -> bool:
  """Silences festive props on fatal, tragic, obituary, or military hard-news beats."""
  if str(preset_key or "").upper() in ("TRAGEDY_SOLEMN", "BORDER_MILITARY", "MARITIME_CRISIS"):
    return True
  return bool(SOLEMN_FESTIVAL_MUTE_RE.search(f"{title_txt} {narration[:300]}"))


def render_waving_indian_flag_3d(size: int = 230) -> Image.Image:
  """Supersampled glossy waving 3D Indian Tricolor Flag with Ashoka Chakra (Republic & Independence Day)."""
  cache_k = ("fest_india_flag", size)
  if cache_k in _ICON_MEM_CACHE:
    return _ICON_MEM_CACHE[cache_k]

  w, h = size * 2, int(size * 1.44)
  pad = 36
  img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
  arr = np.zeros((h + pad * 2, w + pad * 2, 4), dtype=np.uint8)
  stripes = [(255, 153, 51), (252, 252, 252), (19, 136, 8)]
  band_h = h / 3.0

  for x in range(w):
    u = x / float(max(1, w - 1))
    wave_y = int(round(14.0 * math.sin(u * 2.0 * math.pi)))
    shade = 0.88 + 0.16 * math.cos(u * 2.0 * math.pi - 0.5)
    for y in range(h):
      si = min(2, int(y / band_h))
      base = stripes[si]
      yy = pad + y + wave_y
      xx = pad + x
      if 0 <= yy < arr.shape[0] and 0 <= xx < arr.shape[1]:
        arr[yy, xx, 0] = int(min(255, base[0] * shade))
        arr[yy, xx, 1] = int(min(255, base[1] * shade))
        arr[yy, xx, 2] = int(min(255, base[2] * shade))
        arr[yy, xx, 3] = 255

  img = Image.fromarray(arr)
  d = ImageDraw.Draw(img)
  # Crisp Ashoka Chakra in center white band
  cx = pad + w // 2
  cy = pad + h // 2 + int(round(14.0 * math.sin(math.pi)))
  cr = int(band_h * 0.36)
  navy = (12, 34, 138, 255)
  d.ellipse([cx - cr, cy - cr, cx + cr, cy + cr], outline=navy, width=5)
  d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=navy)
  for sp_i in range(24):
    ang = math.radians(sp_i * 15)
    d.line([(cx, cy), (cx + math.cos(ang) * cr, cy + math.sin(ang) * cr)], fill=navy, width=2)

  # Sleek golden flagpole along left edge
  d.rounded_rectangle([pad - 10, pad - 18, pad + 2, pad + h + 32], radius=6, fill=(238, 188, 56, 255), outline=(142, 92, 16, 255), width=2)
  d.ellipse([pad - 14, pad - 28, pad + 6, pad - 8], fill=(255, 224, 96, 255))

  out = _add_soft_drop_shadow(img.resize((size, int(size * 0.78)), Image.Resampling.LANCZOS), offset=(5, 10), blur=10, alpha=130)
  _ICON_MEM_CACHE[cache_k] = out
  return out


def _pick_open_sky_corridor_y(
    face_boxes: list[tuple[int, int, int, int]],
    forbidden_boxes: list[tuple[int, int, int, int]],
    band_h: int = 155,
    strict_portrait: bool = False,
) -> int:
  """Finds a clean top-sky or bottom-edge corridor; returns -1 in strict_portrait mode if every band cuts across face/chest."""
  cands = (195, 225, 1185, 1215, 260)
  torso_boxes = expand_portrait_subject_boxes(face_boxes or [])
  best_y, best_pen = 215, 1e12
  for y in cands:
    band = (40, y, 930, y + band_h)
    pen = 0.0
    for fb in (face_boxes or []):
      ov = _overlap_area(band, fb)
      if ov > 0:
        pen += 28000.0 + ov * 0.25
    for tb in torso_boxes:
      ov = _overlap_area(band, tb)
      if ov > 0:
        pen += 12000.0 + ov * 0.12
    for hb in (forbidden_boxes or []):
      ov = _overlap_area(band, hb)
      if ov > 0:
        pen += 450.0 + ov * 0.008
    if pen < best_pen:
      best_pen, best_y = pen, y
  if strict_portrait and best_pen >= 12000.0:
    return -1
  return best_y


def build_festival_3d_scene(
    festival_key: str,
    bg_rgb: Image.Image,
    forbidden_boxes: list[tuple[int, int, int, int]],
    face_boxes: Optional[list[tuple[int, int, int, int]]] = None,
    seed: int = 0,
    max_objects: int = 3,
    vision_layout: Optional[dict] = None,
) -> dict:
  """
  Builds lively theatrical 3D festival props + dynamic moving sky-runners across all Indian & global occasions:
  - Christmas: Dancing Santa, Swinging Twinkling Tree, Ringing Bell, Hopping Gift + Running Reindeer & Sleigh!
  - Diwali: Flickering Diya, Bursting Rocket, Sparkling Fireworks!
  - Durga Puja: Dancing Dhak Drum, Swinging Temple Bell, Swaying Hibiscus/Lotus!
  - Holi: Pichkari Color Splash, Dancing Party Poppers, Rainbow Rings!
  - New Year: Popping Champagne, Bursting Fireworks, Confetti Ball!
  - Republic/Independence Day: Waving 3D Tricolor Flag + Flying Tricolor Ribbon Dash!
  - Eid: Swinging Glowing Lantern, Crescent Moon, Twinkling Stars!
  - Makar Sankranti: Soaring Kite across sky + Radiant Sun!
  """
  fkey = str(festival_key or "").upper()
  if not fkey:
    return {}

  runner_spec = None
  if fkey == "CHRISTMAS":
    specs = [
        ("fest_santa", 214, "DANCE_GROOVE"),
        ("fest_xmas_tree", 224, "SWING_TREE_TWINKLE"),
        ("fest_bell", 192, "PENDULUM_CLINK"),
        ("fest_gift", 196, "HOP"),
        ("fest_snowman", 204, "DANCE_GROOVE"),
    ]
    runner_spec = ("GALLOP_DASH", "fest_deer", "fest_sled", 156, (255, 224, 112))
    particles = ("SNOW_GOLD", (255, 232, 148))
  elif fkey == "NEW_YEAR":
    specs = [
        ("fest_champagne", 216, "POP_BURST"),
        ("fest_fireworks", 224, "ROCKET_BURST"),
        ("fest_confetti_ball", 206, "DANCE_GROOVE"),
        ("fest_popper", 208, "POP_BURST"),
    ]
    runner_spec = ("ROCKET_STREAK", "fest_fireworks", "fest_sparkler", 150, (255, 214, 72))
    particles = ("CONFETTI", (255, 218, 86))
  elif fkey in ("REPUBLIC_DAY", "INDEPENDENCE_DAY", "GANDHI_JAYANTI"):
    specs = [
        ("INDIA_FLAG", 232, "WAVE"),
        ("fest_drum", 204, "DANCE_GROOVE"),
        ("fest_fireworks", 212, "ROCKET_BURST"),
    ]
    runner_spec = ("TRICOLOR_FLYBY", "fest_balloon", "sparkles", 142, (255, 153, 51))
    particles = ("TRICOLOR", (255, 153, 51))
  elif fkey == "DURGA_PUJA":
    specs = [
        ("fest_drum", 214, "DANCE_GROOVE"),
        ("fest_diya", 216, "GLOW_BOB"),
        ("fest_hibiscus", 206, "SWING_TREE_TWINKLE"),
        ("fest_bell", 202, "PENDULUM_CLINK"),
    ]
    runner_spec = ("PETAL_GLIDE", "fest_lotus", "fest_hibiscus", 140, (255, 192, 86))
    particles = ("EMBERS", (255, 198, 88))
  elif fkey == "DIWALI":
    specs = [
        ("fest_diya", 218, "GLOW_BOB"),
        ("fest_firecracker", 212, "ROCKET_BURST"),
        ("fest_fireworks", 224, "ROCKET_BURST"),
        ("fest_sparkler", 204, "DANCE_GROOVE"),
    ]
    runner_spec = ("ROCKET_STREAK", "fest_firecracker", "fest_sparkler", 148, (255, 196, 68))
    particles = ("EMBERS", (255, 214, 92))
  elif fkey == "HOLI":
    specs = [
        ("fest_water_pistol", 212, "HOLI_SPLASH_ARC"),
        ("fest_palette", 210, "DANCE_GROOVE"),
        ("fest_popper", 206, "POP_BURST"),
        ("fest_dancer", 210, "DANCE_GROOVE"),
    ]
    runner_spec = ("HOLI_SPLASH_DASH", "fest_water_pistol", "fest_confetti_ball", 146, (255, 76, 178))
    particles = ("HOLI_RINGS", (248, 72, 168))
  elif fkey == "EID":
    specs = [
        ("fest_lantern", 218, "SWING_LANTERN_GLOW"),
        ("fest_crescent", 214, "GLOW_BOB"),
        ("fest_mosque", 212, "GLOW_BOB"),
        ("fest_glow_star", 198, "PULSE_SPIN"),
    ]
    runner_spec = ("LANTERN_DRIFT", "fest_lantern", "fest_glow_star", 142, (255, 224, 128))
    particles = ("EMBERS", (255, 226, 134))
  elif fkey == "SARASWATI_PUJA":
    specs = [
        ("fest_lotus", 214, "SWING_TREE_TWINKLE"),
        ("fest_music_notes", 206, "DANCE_GROOVE"),
        ("fest_books", 208, "HOP"),
        ("fest_diya", 204, "GLOW_BOB"),
    ]
    runner_spec = ("PETAL_GLIDE", "fest_music_notes", "fest_sunflower", 138, (255, 218, 78))
    particles = ("EMBERS", (255, 224, 96))
  elif fkey == "MAKAR_SANKRANTI":
    specs = [
        ("fest_kite", 220, "KITE_SOAR"),
        ("sun", 208, "PULSE_SPIN"),
        ("fest_drum", 202, "DANCE_GROOVE"),
    ]
    runner_spec = ("KITE_SOAR_DASH", "fest_kite", "fest_glow_star", 154, (255, 206, 86))
    particles = ("CONFETTI", (255, 206, 86))
  else:
    specs = [
        ("fest_diya", 214, "GLOW_BOB"),
        ("fest_drum", 206, "DANCE_GROOVE"),
        ("fest_lotus", 208, "SWING_TREE_TWINKLE"),
        ("fest_sunflower", 202, "SWAY"),
    ]
    runner_spec = ("PETAL_GLIDE", "fest_balloon", "sparkles", 138, (255, 218, 108))
    particles = ("EMBERS", (255, 218, 108))

  rng = random.Random(seed + 709)
  pool_specs = list(specs)
  rng.shuffle(pool_specs)
  chosen_specs = pool_specs[:max(1, min(3, max_objects))]

  # Try normal size first, then graceful compact 172px fallback with relax_props=True so festive props always fit!
  spots = find_safe_icon_spots(
      bg_rgb, forbidden_boxes, icon_w=212, icon_h=212,
      count=len(chosen_specs), seed=seed + 911, face_boxes=face_boxes,
      vision_layout=vision_layout,
  )
  size_scale = 1.0
  if not spots:
    spots = find_safe_icon_spots(
        bg_rgb, forbidden_boxes, icon_w=172, icon_h=172,
        count=min(2, len(chosen_specs)), seed=seed + 977, face_boxes=face_boxes,
        vision_layout=vision_layout, relax_props=True,
    )
    size_scale = 0.82

  objects = []
  for idx, (sx, sy) in enumerate(spots):
    ik, isz, motion = chosen_specs[idx]
    use_sz = max(136, int(isz * size_scale))
    im = render_waving_indian_flag_3d(use_sz) if ik == "INDIA_FLAG" else fetch_fluent_3d_icon(ik, use_sz)
    objects.append({"img": im, "x": sx, "y": sy, "motion": motion, "phase": idx * 0.31})

  # Build dynamic sky-runner (e.g. Running Reindeer + Sleigh, Soaring Kite, Shooting Diwali Rocket)
  sky_runner = None
  if runner_spec is not None:
    r_mot, r_lead_k, r_trail_k, r_sz, r_col = runner_spec
    ry = _pick_open_sky_corridor_y(face_boxes or [], forbidden_boxes, band_h=150, strict_portrait=bool(face_boxes))
    if ry < 0:
      runner_spec = None
  if runner_spec is not None:
    r_dir_init = 1 if (seed % 2 == 0) else -1
    lead_im = fetch_fluent_3d_icon(r_lead_k, r_sz)
    trail_im = fetch_fluent_3d_icon(r_trail_k, int(r_sz * 0.88)) if r_trail_k else None
    if r_dir_init > 0 and r_mot in ("GALLOP_DASH", "HOLI_SPLASH_DASH"):
      lead_im = lead_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
      if trail_im is not None:
        trail_im = trail_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    sky_runner = {
        "motion": r_mot,
        "lead_img": lead_im,
        "trail_img": trail_im,
        "y": ry,
        "color": r_col,
        "dir": r_dir_init,
    }

  sm_snow = fetch_fluent_3d_icon("snowflake", 56) if particles[0] == "SNOW_GOLD" else None
  return {
      "festival_key": fkey,
      "objects": objects,
      "sky_runner": sky_runner,
      "particle_kind": particles[0],
      "particle_rgb": particles[1],
      "snow_sprite": sm_snow,
  }


def composite_festival_3d_on_frame(
    frame_rgba: Image.Image,
    fest_scene: dict,
    t_norm: float,
    alpha_01: float = 1.0,
    voice_energy: float = 0.0,
) -> None:
  """Composites theatrical animated 3D festival objects (dancing Santa, running reindeer, swinging twinkling tree, etc.)."""
  if not fest_scene or alpha_01 <= 0.02:
    return
  t_c = max(0.0, min(1.0, float(t_norm)))
  sx_e, sy_e = _spring_squash_scale(t_c)
  p_kind = fest_scene.get("particle_kind", "EMBERS")
  p_rgb = fest_scene.get("particle_rgb", (255, 224, 112))

  # 1. Ambient festival particles across calm pockets
  if p_kind == "SNOW_GOLD":
    sm_fl = fest_scene.get("snow_sprite")
    bokeh_dot = _ICON_MEM_CACHE.get(("gold_bokeh_dot", 36))
    if bokeh_dot is None:
      bd_im = Image.new("RGBA", (36, 36), (0, 0, 0, 0))
      ImageDraw.Draw(bd_im).ellipse([8, 8, 28, 28], fill=(255, 226, 134, 115))
      bokeh_dot = bd_im.filter(ImageFilter.GaussianBlur(4))
      _ICON_MEM_CACHE[("gold_bokeh_dot", 36)] = bokeh_dot
    for bi in range(8):
      bx = 70 + (bi * 124) % 860
      by = 250 + ((bi * 173 + int(t_c * 140)) % 960)
      b_scale = (0.45 + 0.55 * abs(math.sin(t_c * 9.0 + bi))) * alpha_01
      _paste_with_alpha(frame_rgba, bokeh_dot, bx - 18, by - 18, b_scale)
    if sm_fl is not None:
      for si in range(6):
        fp = (t_c * 1.35 + si * 0.19) % 1.0
        fx = 60 + ((si * 165) % 820) + int(28 * math.sin(fp * 5.0 + si))
        fy = 210 + int(980 * fp)
        fl_r = _transform_sprite(sm_fl, 0.72, 0.72, fp * 300.0 + si * 40)
        _paste_with_alpha(frame_rgba, fl_r, fx, fy, alpha_01 * 0.85 * math.sin(math.pi * fp))
  elif p_kind == "TRICOLOR":
    tri_cols = [(255, 153, 51), (255, 255, 255), (19, 136, 8)]
    od = ImageDraw.Draw(frame_rgba, "RGBA")
    for ci in range(12):
      fp = (t_c * 1.4 + ci * 0.11) % 1.0
      fx = 55 + ((ci * 83) % 860) + int(22 * math.sin(fp * 7.0 + ci))
      fy = 230 + int(960 * fp)
      ca = int(200 * math.sin(math.pi * fp) * alpha_01)
      if ca > 4:
        od.rounded_rectangle([fx, fy, fx + 14, fy + 7], radius=3, fill=(*tri_cols[ci % 3], ca))
  elif p_kind == "HOLI_RINGS":
    holi_cols = [(248, 62, 164), (255, 212, 46), (42, 214, 248), (64, 226, 122)]
    for hi, obj in enumerate(fest_scene.get("objects") or []):
      _draw_ring_burst(
          frame_rgba,
          obj["x"] + obj["img"].width // 2,
          obj["y"] + obj["img"].height // 2,
          t_c * 2.5 + hi * 0.31,
          holi_cols[hi % len(holi_cols)],
          145,
          alpha_01 * 0.85,
      )
  elif p_kind in ("CONFETTI", "EMBERS"):
    for oi, obj in enumerate(fest_scene.get("objects") or []):
      _draw_sparkle_particles(
          frame_rgba,
          obj["x"] + obj["img"].width // 2,
          obj["y"] + obj["img"].height // 2,
          t_c + oi * 0.25,
          p_rgb,
          count=6,
          alpha_01=alpha_01 * 0.85,
      )

  # 2. Dynamic Sky-Runner (Running Reindeer + Sleigh, Soaring Kite, Diwali Rocket, Holi Splash Dash!)
  runner = fest_scene.get("sky_runner")
  if runner is not None:
    lead_im = runner["lead_img"]
    trail_im = runner.get("trail_img")
    r_mot = runner["motion"]
    r_y = int(runner["y"])
    r_col = runner["color"]
    r_dir = int(runner.get("dir", 1))
    # Sprites are already oriented once in build_festival_3d_scene for zero per-frame flip overhead

    prog_r = (t_c * 1.15) % 1.0
    fade_r = math.sin(math.pi * prog_r) ** 0.35
    x_span = 980
    rx = int(-110 + x_span * prog_r) if r_dir > 0 else int(980 - x_span * prog_r)

    if r_mot == "GALLOP_DASH":
      # Bounding reindeer gallop arc + trailing Santa sleigh + glowing golden stardust trail
      gallop = abs(math.sin(t_c * 16.0))
      ry_cur = r_y - int(32 * gallop)
      tilt = (-12.0 + 22.0 * gallop) * r_dir
      _draw_sparkle_particles(frame_rgba, rx - r_dir * 75, ry_cur + 72, t_c, r_col, 7, alpha_01 * fade_r)
      if trail_im is not None:
        sleigh_bob = int(12 * math.sin(t_c * 14.0 - 0.8))
        tr_t = _transform_sprite(trail_im, 1.0, 1.0, 6.0 * math.sin(t_c * 12.0))
        _paste_with_alpha(frame_rgba, tr_t, rx - r_dir * 138, r_y + 12 + sleigh_bob, alpha_01 * fade_r * 0.96)
      # Ghost speed afterimage behind galloping reindeer
      _paste_with_alpha(frame_rgba, _transform_sprite(lead_im, 0.92, 0.92, tilt * 0.7), rx - r_dir * 26, ry_cur + 8, alpha_01 * fade_r * 0.28)
      ld_t = _transform_sprite(lead_im, 1.0 + 0.08 * gallop, 1.0 - 0.05 * gallop, tilt)
      _paste_with_alpha(frame_rgba, ld_t, rx, ry_cur, alpha_01 * fade_r)
    elif r_mot == "ROCKET_STREAK":
      # Diagonal rocket streak rising & popping into a bright neon shockwave ring!
      rk_x = int(140 + 680 * prog_r) if r_dir > 0 else int(820 - 680 * prog_r)
      rk_y = int(r_y + 90 - 150 * prog_r)
      if prog_r > 0.72:
        _draw_ring_burst(frame_rgba, rk_x + 70, rk_y + 70, (prog_r - 0.72) / 0.28, r_col, 145, alpha_01)
        _draw_sparkle_particles(frame_rgba, rk_x + 70, rk_y + 70, t_c, (255, 112, 186), 9, alpha_01)
      else:
        _draw_sparkle_particles(frame_rgba, rk_x + 40, rk_y + 95, t_c, r_col, 6, alpha_01 * fade_r)
        _paste_with_alpha(frame_rgba, _transform_sprite(lead_im, 1.0, 1.0, -24.0 * r_dir), rk_x, rk_y, alpha_01 * fade_r)
    elif r_mot == "KITE_SOAR_DASH":
      # Swooping Makar Sankranti kite darting across the sky
      ky = r_y + int(48 * math.sin(prog_r * 3.0 * math.pi))
      kang = 24.0 * math.cos(prog_r * 3.0 * math.pi)
      _draw_sparkle_particles(frame_rgba, rx - r_dir * 40, ky + 85, t_c, r_col, 6, alpha_01 * fade_r)
      _paste_with_alpha(frame_rgba, _transform_sprite(lead_im, 1.05, 1.05, kang), rx, ky, alpha_01 * fade_r)
    else:
      # Smooth festive glide (Holi splash / Durga Puja petal / Eid lantern / Tricolor flyby)
      gy = r_y + int(24 * math.sin(prog_r * 2.5 * math.pi))
      _draw_sparkle_particles(frame_rgba, rx + 50, gy + 65, t_c, r_col, 6, alpha_01 * fade_r)
      if r_mot == "HOLI_SPLASH_DASH":
        _draw_ring_burst(frame_rgba, rx + r_dir * 65, gy + 55, t_c * 3.5, _PRISM_2050_PALETTE[int(t_c * 8) % len(_PRISM_2050_PALETTE)], 115, alpha_01 * fade_r)
      _paste_with_alpha(frame_rgba, _transform_sprite(lead_im, 1.0, 1.0, 14.0 * math.sin(t_c * 12.0)), rx, gy, alpha_01 * fade_r)

  # 3. Large theatrical 3D festival objects in their calm pockets
  for obj in (fest_scene.get("objects") or []):
    sp = obj["img"]
    ph = t_c * 3.2 + obj["phase"]
    mot = obj["motion"]
    dx, dy, ang, sc_x, sc_y = 0, 0, 0.0, sx_e, sy_e
    cx_o, cy_o = obj["x"] + sp.width // 2, obj["y"] + sp.height // 2

    if mot == "DANCE_GROOVE":
      # Joyful Dancing Santa / Snowman / Dhak Drum: hip-sway + double-hop + squash-and-stretch + sparkles!
      groove = math.sin(ph * 2.0 * math.pi)
      hop = abs(math.sin(ph * 2.0 * math.pi))
      dx = int(26 * groove)
      dy = int(-34 * hop)
      ang = 18.0 * groove
      sc_x = sx_e * (1.0 - 0.10 * hop + 0.08 * (1.0 - hop))
      sc_y = sy_e * (1.0 + 0.14 * hop - 0.06 * (1.0 - hop))
      _draw_sparkle_particles(frame_rgba, cx_o + dx, cy_o + dy, t_c, p_rgb, 5, alpha_01 * 0.85)
    elif mot == "SWING_TREE_TWINKLE":
      # Swinging Christmas Tree / Hibiscus / Lotus: wide joyful pendulum swing + twinkling colored fairy-lights!
      sw = math.sin(ph * 1.8 * math.pi)
      ang = 22.0 * sw
      dx = int(18 * sw)
      dy = int(-8 * abs(sw))
      sp_t = _transform_sprite(sp, sx_e * (1.0 + 0.05 * abs(sw)), sy_e * (1.0 + 0.05 * abs(sw)), ang)
      px_o = obj["x"] + (sp.width - sp_t.width) // 2 + dx
      py_o = obj["y"] + (sp.height - sp_t.height) // 2 + dy
      _paste_with_alpha(frame_rgba, sp_t, px_o, py_o, alpha_01)
      # Pulsing multi-color fairy lights twinkling directly over the swinging tree
      tw_ov = Image.new("RGBA", (220, 220), (0, 0, 0, 0))
      td = ImageDraw.Draw(tw_ov)
      bulb_pts = ((110, 48), (86, 88), (134, 92), (74, 134), (114, 128), (146, 138))
      ve_f = max(0.0, min(1.0, float(voice_energy)))
      for bi_l, (bx_l, by_l) in enumerate(bulb_pts):
        glow_on = min(1.0, max(0.0, math.sin(t_c * 14.0 + bi_l * 1.4)) * (0.75 + 0.45 * ve_f) + 0.18 * ve_f)
        if glow_on > 0.25:
          bc = _PRISM_2050_PALETTE[(bi_l + int(t_c * 4)) % len(_PRISM_2050_PALETTE)]
          td.ellipse([bx_l - 10, by_l - 10, bx_l + 10, by_l + 10], fill=(*bc, int(155 * glow_on * alpha_01)))
          td.ellipse([bx_l - 4, by_l - 4, bx_l + 4, by_l + 4], fill=(255, 255, 245, int(235 * glow_on * alpha_01)))
      _paste_with_alpha(frame_rgba, tw_ov, cx_o + dx - 110, cy_o + dy - 110, 1.0)
      continue
    elif mot == "ROCKET_BURST":
      cyc = ph % 1.0
      rise = math.sin(math.pi * min(1.0, cyc / 0.65)) if cyc < 0.65 else 0.0
      dy = int(-38 * rise)
      sc_x = sx_e * (0.92 + 0.24 * rise)
      sc_y = sy_e * (0.92 + 0.24 * rise)
      ang = 16.0 * math.sin(ph * 2.0 * math.pi)
      if cyc >= 0.45:
        _draw_ring_burst(frame_rgba, cx_o, cy_o + dy, (cyc - 0.45) / 0.55, p_rgb, 135, alpha_01)
    elif mot == "HOLI_SPLASH_ARC":
      sw = math.sin(ph * 2.0 * math.pi)
      ang = 24.0 * sw
      dx = int(16 * sw)
      dy = int(-16 * abs(sw))
      _draw_ring_burst(frame_rgba, cx_o + dx, cy_o + dy, t_c * 3.0, _PRISM_2050_PALETTE[int(t_c * 9) % len(_PRISM_2050_PALETTE)], 130, alpha_01)
    elif mot == "SWING_LANTERN_GLOW":
      sw = math.sin(ph * 1.6 * math.pi)
      ang = 24.0 * sw
      dx = int(16 * sw)
      _draw_sparkle_particles(frame_rgba, cx_o + dx, cy_o, t_c, (255, 224, 128), 5, alpha_01 * 0.8)
    elif mot == "KITE_SOAR":
      dx = int(28 * math.sin(ph * 2.0 * math.pi))
      dy = int(24 * math.sin(ph * 4.0 * math.pi))
      ang = 22.0 * math.cos(ph * 2.0 * math.pi)
    elif mot == "BOUNCE":
      hop = abs(math.sin(ph * math.pi))
      dy = int(-28 * hop)
      sc_x, sc_y = sx_e * (1.0 - 0.07 * hop), sy_e * (1.0 + 0.11 * hop)
      ang = 8.0 * math.sin(ph * 2.0 * math.pi)
    elif mot in ("RING", "PENDULUM_CLINK"):
      ang = 30.0 * math.sin(ph * 2.0 * math.pi)
      dx = int(16 * math.sin(ph * 2.0 * math.pi))
      dy = int(-12 * abs(math.sin(ph * math.pi)))
      if abs(math.sin(ph * 2.0 * math.pi)) > 0.85:
        _draw_sparkle_particles(frame_rgba, cx_o + dx, cy_o + dy, t_c, (255, 232, 138), 5, alpha_01 * 0.85)
    elif mot == "SWAY":
      ang = 16.0 * math.sin(ph * 2.0 * math.pi)
      dy = int(14 * math.sin(ph * math.pi))
    elif mot == "HOP":
      hop = abs(math.sin(ph * math.pi))
      dy = int(-38 * hop)
      ang = 16.0 * math.sin(ph * math.pi)
      if hop > 0.8:
        _draw_sparkle_particles(frame_rgba, cx_o, cy_o + dy, t_c, p_rgb, 5, alpha_01 * 0.85)
    elif mot == "WAVE":
      ang = 12.0 * math.sin(ph * 2.0 * math.pi)
      dx = int(12 * math.cos(ph * 2.0 * math.pi))
      dy = int(12 * math.sin(ph * 2.0 * math.pi))
    elif mot == "POP_BURST":
      pop = abs(math.sin(ph * math.pi))
      sc_x, sc_y = sx_e * (0.94 + 0.22 * pop), sy_e * (0.94 + 0.22 * pop)
      ang = -16.0 * math.sin(ph * math.pi)
      _draw_confetti_fountain(frame_rgba, cx_o, cy_o - 20, t_c, alpha_01 * 0.85)
    elif mot == "PULSE_SPIN":
      pop = abs(math.sin(ph * math.pi))
      sc_x, sc_y = sx_e * (0.92 + 0.20 * pop), sy_e * (0.92 + 0.20 * pop)
      ang = 20.0 * math.sin(ph * 2.0 * math.pi)
    elif mot == "GLOW_BOB":
      dy = int(14 * math.sin(ph * 2.0 * math.pi))
      sc_x = sx_e * (0.97 + 0.08 * math.sin(t_c * 14.0))
      sc_y = sy_e * (0.97 + 0.08 * math.sin(t_c * 14.0))

    sp_t = _transform_sprite(sp, sc_x, sc_y, ang)
    _paste_with_alpha(
        frame_rgba, sp_t,
        obj["x"] + (sp.width - sp_t.width) // 2 + dx,
        obj["y"] + (sp.height - sp_t.height) // 2 + dy,
        alpha_01,
    )


# =============================================================================
# 6. RANDOMIZED 2050 KINETIC TEXT ENTRANCES & MODERN 2050 SCREEN TRANSITIONS
# =============================================================================
KINETIC_2050_TEXT_STYLES = (
    "MASK_WIPE_UP",
    "BLUR_FOCUS_SNAP",
    "LIQUID_HIGHLIGHT_SWEEP",
    "TRACKING_CINEMA_SETTLE",
    "GLASS_SPRING_SHIMMER",
)


def pick_2050_text_anim_style(seed: int) -> str:
  return KINETIC_2050_TEXT_STYLES[abs(int(seed)) % len(KINETIC_2050_TEXT_STYLES)]


def render_2050_kinetic_fg_frame(
    fg_rgba: Image.Image,
    prog: float,
    style: str = "MASK_WIPE_UP",
) -> Image.Image:
  """Renders 1 frame (prog in 0..1) of a 2050 kinetic typography entrance for a transparent RGBA UI layer."""
  p = max(0.0, min(1.0, float(prog)))
  if p >= 0.995:
    return fg_rgba.copy()
  ease = 1.0 - (1.0 - p) ** 3
  w, h = fg_rgba.size
  bb = fg_rgba.getbbox()
  if not bb:
    return Image.new("RGBA", (w, h), (0, 0, 0, 0))
  bx1, by1, bx2, by2 = bb
  bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
  sub = fg_rgba.crop(bb)
  out = Image.new("RGBA", (w, h), (0, 0, 0, 0))

  st = str(style or "MASK_WIPE_UP").upper()
  if st == "MASK_WIPE_UP":
    # Smooth Apple/Vogue vertical clip-mask rise from invisible baseline
    dy = int(round((1.0 - ease) * min(92, max(44, bh * 0.45))))
    vis_h = max(1, int(round(bh * ease)))
    cropped = sub.crop((0, 0, bw, min(bh, vis_h)))
    r, g, b, a = cropped.split()
    a = a.point(lambda v: int(v * min(1.0, p * 1.8)))
    out.alpha_composite(Image.merge("RGBA", (r, g, b, a)), (bx1, by1 + dy))
    return out

  if st == "BLUR_FOCUS_SNAP":
    # VisionOS optical rack-focus from 1.09x blurred into razor-sharp lock
    sc = 1.09 - 0.09 * ease
    blur_r = max(0.0, 11.0 * (1.0 - ease))
    nw, nh = max(2, int(round(bw * sc))), max(2, int(round(bh * sc)))
    s_im = sub.resize((nw, nh), Image.Resampling.BILINEAR)
    if blur_r >= 0.6:
      s_im = s_im.filter(ImageFilter.GaussianBlur(blur_r))
    r, g, b, a = s_im.split()
    a = a.point(lambda v: int(v * min(1.0, p * 1.5)))
    px = bx1 + (bw - nw) // 2
    py = by1 + (bh - nh) // 2
    _paste_with_alpha(out, Image.merge("RGBA", (r, g, b, a)), px, py, 1.0)
    return out

  if st == "LIQUID_HIGHLIGHT_SWEEP":
    # Left-to-right liquid reveal + luminous white glare bar sweeping across the headline
    vis_w = max(2, int(round(bw * ease)))
    cropped = sub.crop((0, 0, vis_w, bh))
    out.alpha_composite(cropped, (bx1, by1))
    gl_x = bx1 + vis_w - 28
    gl = Image.new("RGBA", (64, bh), (0, 0, 0, 0))
    gd = ImageDraw.Draw(gl)
    for gx in range(64):
      ga = int(145 * math.sin(math.pi * gx / 63.0) ** 2 * (1.0 - p * 0.4))
      gd.line([(gx, 0), (gx, bh)], fill=(255, 250, 224, ga))
    _paste_with_alpha(out, gl, gl_x, by1, 1.0)
    return out

  if st == "TRACKING_CINEMA_SETTLE":
    # Horizontal cinematic tracking settle (1.13x wide -> 1.0x crisp lock)
    sc_x = 1.13 - 0.13 * ease
    nw = max(2, int(round(bw * sc_x)))
    s_im = sub.resize((nw, bh), Image.Resampling.BILINEAR)
    r, g, b, a = s_im.split()
    a = a.point(lambda v: int(v * min(1.0, p * 1.7)))
    _paste_with_alpha(out, Image.merge("RGBA", (r, g, b, a)), bx1, by1, 1.0)
    return out

  # GLASS_SPRING_SHIMMER: Elastic micro-overshoot (0.91 -> 1.025 -> 1.0) + diagonal glare sweep
  if p < 0.65:
    k = p / 0.65
    sc = 0.91 + 0.115 * (1.0 - (1.0 - k) ** 3)
  else:
    k = (p - 0.65) / 0.35
    sc = 1.025 - 0.025 * k
  nw, nh = max(2, int(round(bw * sc))), max(2, int(round(bh * sc)))
  s_im = sub.resize((nw, nh), Image.Resampling.BILINEAR)
  r, g, b, a = s_im.split()
  a = a.point(lambda v: int(v * min(1.0, p * 2.0)))
  s_a = Image.merge("RGBA", (r, g, b, a))
  px = bx1 + (bw - nw) // 2
  py = by1 + (bh - nh) // 2
  _paste_with_alpha(out, s_a, px, py, 1.0)
  # Diagonal glass glare sweep across non-transparent foreground pixels
  sheen = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  sd = ImageDraw.Draw(sheen)
  sx_c = bx1 - 60 + int((bw + 120) * ease)
  sd.polygon([(sx_c - 34, by1), (sx_c + 12, by1), (sx_c - 38, by2), (sx_c - 84, by2)], fill=(255, 255, 255, int(110 * math.sin(math.pi * p))))
  sheen_masked = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  sheen_masked.paste(sheen, (0, 0), out.getchannel("A"))
  return Image.alpha_composite(out, sheen_masked)


def render_2050_transition_frame(
    im_prev: Image.Image,
    im_curr: Image.Image,
    prog: float,
    style: str,
    dip_rgb: tuple[int, int, int] = (8, 12, 22),
) -> Image.Image:
  """4 Modern 2050 Optical Screen Transitions (WHIP_ZOOM_BLUR, DIAGONAL_GLASS_BLADE, FOCUS_DEFOCUS_MORPH, DEPTH_CROSS_SLIDE)."""
  w, h = im_prev.size
  st = str(style or "WHIP_ZOOM_BLUR").upper()
  p = max(0.0, min(1.0, float(prog)))
  ease = p * p * (3.0 - 2.0 * p)

  if st == "SAME_STORY_DISSOLVE":
    return Image.blend(im_prev, im_curr, ease)

  if st == "WHIP_ZOOM_BLUR":
    # Optical push-zoom out of previous clip -> snap zoom into incoming clip
    if p <= 0.5:
      k = p * 2.0
      z = 1.0 + 0.16 * (k ** 2)
      nw, nh = int(w * z), int(h * z)
      crop = im_prev.resize((nw, nh), Image.Resampling.BILINEAR).crop(((nw - w) // 2, (nh - h) // 2, (nw + w) // 2, (nh + h) // 2))
      blur_r = 14.0 * k
      out = crop.filter(ImageFilter.GaussianBlur(blur_r)) if blur_r >= 1.0 else crop
      return Image.blend(out, Image.new("RGB", (w, h), dip_rgb), 0.35 * k)
    k = (p - 0.5) * 2.0
    z = 1.14 - 0.14 * (1.0 - (1.0 - k) ** 3)
    nw, nh = int(w * z), int(h * z)
    crop = im_curr.resize((nw, nh), Image.Resampling.BILINEAR).crop(((nw - w) // 2, (nh - h) // 2, (nw + w) // 2, (nh + h) // 2))
    blur_r = 14.0 * (1.0 - k)
    out = crop.filter(ImageFilter.GaussianBlur(blur_r)) if blur_r >= 1.0 else crop
    return Image.blend(Image.new("RGB", (w, h), dip_rgb), out, 0.65 + 0.35 * k)

  if st == "DIAGONAL_GLASS_BLADE":
    # Sleek angled 16-degree frosted luminous blade sweeping cleanly across the frame
    skew = 260
    cut_x = int(round((w + skew) * (1.0 - ease)))
    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    md.polygon([(cut_x, 0), (w + skew, 0), (w + skew, h), (cut_x - skew, h)], fill=255)
    comp = Image.composite(im_curr, im_prev, mask).convert("RGBA")
    blade = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(blade)
    bd.polygon(
        [(cut_x - 28, 0), (cut_x + 28, 0), (cut_x - skew + 28, h), (cut_x - skew - 28, h)],
        fill=(235, 246, 255, int(145 * math.sin(math.pi * p))),
    )
    return Image.alpha_composite(comp, blade.filter(ImageFilter.GaussianBlur(10))).convert("RGB")

  if st == "FOCUS_DEFOCUS_MORPH":
    # Cinematic camera rack-focus blur handoff (zero hard black flash!)
    if p <= 0.5:
      k = p * 2.0
      return im_prev.filter(ImageFilter.GaussianBlur(max(0.5, 18.0 * k)))
    k = (p - 0.5) * 2.0
    b_prev = im_prev.filter(ImageFilter.GaussianBlur(18.0))
    b_curr = im_curr.filter(ImageFilter.GaussianBlur(max(0.5, 18.0 * (1.0 - k))))
    return Image.blend(b_prev, b_curr, min(1.0, k * 1.35))

  # DEPTH_CROSS_SLIDE: Modern staggered depth slide with subtle luminous divider
  shift = int(round(w * (1.0 - (1.0 - p) ** 3)))
  canvas = Image.new("RGBA", (w, h), (*dip_rgb, 255))
  if shift < w:
    prev_part = im_prev.crop((int(shift * 0.55), 0, w, h)).resize((w - shift, h), Image.Resampling.BILINEAR)
    canvas.paste(prev_part.convert("RGBA"), (0, 0))
  if shift > 0:
    canvas.paste(im_curr.crop((0, 0, shift, h)).convert("RGBA"), (w - shift, 0))
  div_x = w - shift
  if 4 < div_x < w - 4:
    ImageDraw.Draw(canvas).rectangle([div_x - 3, 0, div_x + 3, h], fill=(255, 252, 240, int(165 * math.sin(math.pi * p))))
  return canvas.convert("RGB")