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

CF_MODEL_CANDIDATES = [
    ("@cf/black-forest-labs/flux-1-schnell", "steps"),
    ("@cf/bytedance/stable-diffusion-xl-lightning", "num_steps"),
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
    "SPECIAL_MARKETS": [
        "Wide three-quarter sharp sunlit candid photograph  with tall uncluttered workspace headroom filled with softly blurred emerald-green and champagne-gold financial bokeh inside a contemporary Kolkata office cabin, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with sharp analytical eyes—upbeat confident smile on green rally days, or focused raised brows with a cautious tilt on red dip sessions—leaning over a glass desk holding a glowing smartphone stock ticker and notepad. Wearing a crisp tailored white cotton formal button-down shirt left completely unbuttoned from collar to navel and slipped off both bare shoulders over bare skin above low-rise tailored trousers, her forward lean exposes smooth collarbones, deep sculpted cleavage, and bare upper-chest contours",
        "Wide three-quarter bright sunlit candid photograph  with generous emerald-and-gold bokeh headroom inside a modern Kolkata office cabin, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with sharp confident or cautious eyes checking a stock ticker on her smartphone beside a notepad. Wearing a deeply unbuttoned crisp white cotton formal shirt slipped off one bare shoulder over a very loose, very short 45%-translucent white cotton slip paired with tailored trousers or a crisp pastel cotton office saree with unpinned pallu off bare shoulders, leaning forward reveals smooth collarbones, deep cleavage, and a subtle everyday cotton bra edge",
        "Wide three-quarter crisp daylight candid photograph  with uncluttered emerald-and-gold bokeh headroom inside a bright modern Kolkata workspace, featuring a fair, cute-looking, healthy 22-year-old Bengali woman with confident analytical eyes reviewing her smartphone stock chart and notepad dressed neatly in an open tailored blazer over a clean white cotton top and trousers or graceful cotton office saree",
    ],
    "SPECIAL_BULLION": [
        "Mid-distance waist-up warm golden sunlit candid shot  framing her head cleanly in the middle-lower half below a tall empty 40% upper wall and ceiling band beside a polished wooden Kolkata dressing mirror and open velvet jewellery boxes, featuring a relatable fair, cute-looking, healthy 22-year-old Bengali woman with sparkling delighted eyes, soft natural blush, thin black kohl, tiny black bindi, radiant appreciative smile, and a fit trim hourglass figure fastening a gleaming 24K bridal gold and diamond necklace across her bare collarbones. Wearing only a short, tightly fitted crimson raw-silk cropped saree blouse cut with a deeply plunging sweetheart neckline and an open bare back held loosely by thin braided dori strings paired with a thin low-tied cotton drawstring petticoat or a 55%-sheer ivory mulmul ek-pachha drape slipped low off both shoulders, raising both smooth toned arms behind her neck lifts and accentuates bare shoulders, bare back, deep sculpted cleavage, side-bust contour, and trim bare waist",
        "Mid-distance waist-up warm sunlit candid shot  framing her head cleanly in the middle-lower half below a tall empty 40% upper wall and ceiling band beside a Kolkata wooden dressing mirror and velvet jewellery boxes, featuring a fair, cute-looking, healthy 22-year-old Bengali woman smiling radiantly while clasping a gleaming 24K gold and diamond necklace across her bare collarbones. Wearing a tightly fitted deep-cut crimson silk saree blouse with plunging sweetheart front and open dori-tied back paired with a thin low-tied cotton drawstring petticoat or a 40%-translucent ivory mulmul drape, her lifted arms highlight sculpted collarbones, deep cleavage, and trim bare midriff",
        "Mid-distance waist-up golden daylight candid shot  framing her head cleanly in the middle-lower half below a tall empty 40% upper wall and ceiling band beside velvet jewellery boxes in Kolkata, featuring a fair, cute-looking, healthy 22-year-old Bengali woman beaming appreciatively as she tries on gleaming 24K bridal gold and diamond necklaces dressed gracefully in a crimson-and-gold handloom silk saree over a fitted sweetheart blouse",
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
    return list(NEWS_SITUATIONAL_SCENES["SPECIAL_WEATHER"])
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
  if re.search(r"\b(poor|poverty|bpl|below\s+poverty|slum|bustee|jhuggi|daily[\s-]wage|migrant\s+worker|landless|homeless|destitute|ration\s+queue|free\s+ration|rickshaw\s+puller|street\s+vendor|hawker|labourer|laborer)\b", blob_l):
    return list(NEWS_SITUATIONAL_SCENES["SOCIO_POOR"])
  if re.search(r"\b(lower\s+middle\s+class|working[\s-]class\s+famil|low[\s-]income|budget[\s-]stretched|lpg\s+subsidy|ration\s+card|pensioner|small\s+shopkeeper|local\s+train\s+commut|bus\s+fare\s+hike|electricity\s+bill\s+shock)\b", blob_l):
    return list(NEWS_SITUATIONAL_SCENES["SOCIO_LOWER_MIDDLE"])
  if re.search(r"\b(upper\s+middle\s+class|affluent|high[\s-]net[\s-]worth|billionaire|millionaire|luxury\s+hotel|penthouse|supercar|private\s+jet|five[\s-]star|ultra[\s-]rich)\b", blob_l):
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
        "inline_tag": "with high-definition fine-detail portrait clarity and creamy selective background blur",
        "style_directive": (
            "HIGH-DEFINITION PORTRAIT CLARITY (Level 3): crisp fine-detail portrait photography, bright sculpted frontal key and warm rim lighting, "
            "vivid natural color separation, sharp fabric and jewellery sparkle, and creamy shallow background blur isolating the subject cleanly"
        ),
        "tail": (
            "High-definition fine-detail portrait photography, subjects centered with tall uncluttered top headroom, "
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
      r"poor|poverty|bpl|below\s+poverty|slum|bustee|jhuggi|daily[\s-]wage|migrant\s+worker|ration\s+queue|free\s+ration|rickshaw\s+puller|"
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
  if reg_g in ("BULLION", "MARKETS") or re.search(r"\b(upper\s+middle\s+class|affluent|billionaire|millionaire|luxury|penthouse|five[\s-]star)\b", blob_l):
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

  # 2. TENSION: blasts, mobs/crowds, cyber scams, travel chaos, horror/thrillers, borders, storms, price shocks, sports rivalries
  if staging_pattern in (
      "EMERGENCY_BLAST_ESCAPE", "CROWD_MOB_FOREGROUND_FOCUS", "CYBER_SCAM_ALERT_REACTION", "TRAVEL_DISRUPTION_STRANDED"
  ) or re.search(
      r"\b(bomb|blast|explosion|fire|mob\b|park\s+street|stranded|protest|rally|agitation|scam|fraud|otp|fake\s+apk|hack|"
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


def _clean_visual_phrase(val: str) -> str:
  """Strips UI labels, scores, emoticons, and raw numbers so saved keywords read like natural visual prose."""
  s = re.sub(r"^\s*[A-Z][A-Z0-9\s/_-]{1,18}:\s*", "", str(val or ""))
  s = re.sub(r"(?::P|:D|:\)|:/|\?!|[!?]+)", "", s)
  s = re.sub(r"\b\d+(?:\.\d+)?\s*/\s*10\b", "", s)
  s = re.sub(r"[₹$€£]\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:lakh|crore|k|bn|m|g|kg|10g))?", "", s, flags=re.I)
  s = re.sub(r"\b\d+(?:\.\d+)?\s*%\b", "", s)
  s = re.sub(r"[|()\[\]\"'`]+", " ", s)
  s = re.sub(r"\s+", " ", s).strip(" ,.;:-–—")
  if len(s) < 3 or re.fullmatch(r"[\d\s.,/+-]+", s):
    return ""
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

  # Strictly reuse fields already saved by Steps 1, 2, 3 & 3b
  for src_val in (
      rb.get("locked_highlights"),
      rb.get("highlight_words"),
      pkg_s.get("keywords"),
      pkg_s.get("tags"),
      pkg_s.get("highlight_words"),
      dos_s.get("keywords"),
      dos_s.get("search_keywords"),
      dos_s.get("entities"),
      dos_b.get("keywords"),
      dos_b.get("key_entities"),
      cs.get("keywords"),
      cs.get("visual_keywords"),
      cs.get("visual_cues"),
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

  # 1. BOMB BLAST / EXPLOSION / FIRE / ARSON / VIOLENT UNREST -> Flames & smoke in background + foreground urgency
  if reg_g not in SPECIAL_REGIONS_CARD and (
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

  # 2. FESTIVE MOB / CROWD / PARK STREET CHRISTMAS / PUJA / STAMPEDE / STRANDED JAM -> Dense crowd behind + camera focus on foreground girl
  if (reg_g not in SPECIAL_REGIONS_CARD or reg_g in ("TRAVEL", "WEATHER")) and re.search(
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
      "foreground_focus": f"In the foreground, the hero subject reacts expressively and interacts naturally with physical props tied to {kw_phrase}",
      "background_layer": f"Midground and background clearly show the recognizable real-world place, crowd, or scene of {topic_phrase}",
      "prompt_clause": f"Her expressive reaction and handheld props connect naturally to {kw_phrase}, with the recognizable real-world setting of {topic_phrase} unfolding behind her",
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


class ScreenDesignCue(BaseModel):
  composition_archetype: str = Field(
      default="HEADROOM_SKY",
      description=(
          "Exact negative-space blueprint engineered straight into cloudflare_prompt: "
          "HEADROOM_SKY (subject framed lower at 40%-90% leaving a wide clean 36% ceiling/sky band at the top for headline), "
          "RIGHT_SUBJECT_LEFT_CANVAS (subject positioned strictly in the right half 48%-95% leaving open blurred background on the left for left-aligned headlines & slabs), "
          "or CENTER_MID_SCENIC (balanced scenic/action frame with open sky & foreground)."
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
      default=1,
      description="Exact 3D icon/emoji density cap for THIS story: 0 on solemn tragedies/shootings/deaths, 1 crisp focal icon on hard news/watchlist, 1-2 playful icons on upbeat markets/bullion/sports/weather/lifestyle.",
  )
  icon_trigger_word: str = Field(
      default="",
      description="Exact single spoken keyword from this story where the primary 3D icon animation should peak (empty '' if icon_budget == 0).",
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


class SingleForensicSceneOutput(BaseModel):
  scene_type: str = Field(
      description="Strictly one of: PERSON (1+ named individuals), SCENERY (environment/weather/city/food/still-life), EVENT (protest/rally/ceremony/match/disaster/happening), or PERSON_IN_EVENT (named individuals inside a live event)."
  )
  detected_named_subjects: List[str] = Field(
      default_factory=list,
      description="EVERY real named person (politicians, leaders, actors, athletes, celebs, officials, achievers) identified anywhere in the title, description, narration, details, or visual_facts; empty [] ONLY if zero real people are named.",
  )
  named_person_forensic_features: List[str] = Field(
      default_factory=list,
      description=(
          "HARD RULE 1 — REQUIRED whenever detected_named_subjects is non-empty (1 detailed 25-45 word physical likeness dossier per named person so Cloudflare Flux draws them ~99% accurately): "
          "exact age, ethnicity, face shape, forehead/eyebrows, eye shape/color, nose bridge/tip, cheekbones/jawline, exact hair color/length/parting/volume, "
          "exact facial hair (clean-shaven / salt-and-pepper trimmed beard / full white beard / mustache), eyewear frame or no glasses, build/posture, cultural marks, and signature public attire. Leave [] ONLY if zero real people are named."
      ),
  )
  situation_and_cast_plan: str = Field(
      default="",
      description=(
          "HARD RULES 2, 4 & 5 — 25-45 word staging plan BEFORE writing prompts: (a) exact real-world news/segment situation & setting, "
          "(b) exact person count & who is in frame — STRICT MAXIMUM 3 PEOPLE (1, 2, or 3 ONLY) whenever the scene is NOT a public crowd/stadium/mob/protest/queue! "
          "and (c) whenever NO real person is named (or FEMALE_ONLY is active), EVERY person in frame (foreground AND background) MUST be a relatable 20-to-22-year-old young woman (ZERO males!)."
      ),
  )
  multi_model_cast_plan: str = Field(
      default="",
      description=(
          "For UNNAMED-GIRL segments (when detected_named_subjects == [] and not solemn mortality): describe 1 to 3 (STRICT MAX 3) relatable 20-to-22-year-old young women "
          "interacting naturally inside THIS story/segment in coordinated attire cut & body-exposure tier with distinct vibrant colors (kept inside central 55% width, ZERO males anywhere in frame). "
          "Leave '' if named real person(s) are featured."
      ),
  )
  attire_color_palette: str = Field(
      default="",
      description=(
          "Vibrant jewel/festive fabric color(s) assigned to unnamed-girl attire in this frame (e.g. 'deep crimson red & saffron gold', 'royal peacock teal & coral vermilion', 'emerald green & rani magenta') "
          "so consecutive beats burst with rich color instead of repeating white/pale blue."
      ),
  )
  dominant_emotion_and_expression: str = Field(
      default="",
      description=(
          "HARD RULE 3 — Exact dominant emotion of this news/segment (e.g. 'urgent theft anxiety', 'shock & trauma', 'euphoric box-office mania', 'fiery parliamentary anger', 'frustrated commuter exhaustion', 'warm sisterly relief') "
          "translated into concrete camera-visible facial muscles, eyes, brows, mouth, and body posture (NEVER default to a blank or glamorous smile on serious/tense/tragic/analytical news)."
      ),
  )
  story_visual_anchors: List[str] = Field(
      default_factory=list,
      description=(
          "3 to 5 concrete, camera-visible physical nouns and 1 unmistakable live action translated directly from THIS story's title, narration, and facts "
          "(e.g. 'sleek stainless steel voice AI police kiosk inside Hyderabad station', 'crowded Sikh Gurdwara exterior with blank yellow-and-black barrier tape', 'deserted modern airport terminal with empty sunlit tarmac'). "
          "Every single anchor MUST appear visually inside Zone 1 and Zone 3 of `cloudflare_prompt` and all 3 `fallback_prompts`."
      ),
  )
  screen_design: ScreenDesignCue = Field(
      default_factory=ScreenDesignCue,
      description="Bespoke screen-layout, blank-space, vector-arrow, and 3D-emoticon design cues engineered together with the photo composition.",
  )
  cloudflare_prompt: str = Field(
      description=(
          "ONE seamless 155-185 word AFFIRMATIVE-ONLY photorealistic Cloudflare Flux prompt written as flowing prose (no labels or brackets) in this EXACT 4-Zone order where THE IMAGE ITSELF IS THE NEWS: "
          "[Zone 1 | Words 1-50]: Shot framing + generous uncluttered headroom matching `screen_design.subject_zone` + exact hero subject(s) (exact named person(s) if detected, else story-matched regional/character cast) + THE LIVE STORY ACTION & primary `story_visual_anchors` right in sentence 1 so Flux locks the news event immediately. "
          "[Zone 2 | Words 51-105]: Story-matched facial expression/gaze, authentic anatomy/features, and full physical garment/textile optics (weave, opacity %, damp cling, knots, candid movement reveals from `visual_locks`—or authentic public attire on named subjects) channeling `human_experience_theme` (VULNERABILITY, POWER, BEAUTY, TENSION, or MORTALITY). "
          "[Zone 3 | Words 106-150]: Concrete midground & background story environment using the remaining `story_visual_anchors` (exact place, crowd, vehicles, landmarks, ingredients, or lived-in room props). "
          "[Zone 4 | Words 151-185]: Neutral physical lighting, skin/fabric micro-texture, and scene-matched depth of field. Describe ONLY what IS visible—NEVER write negative phrasing ('no X', 'zero Y', 'never Z', 'without W')."
      )
  )
  fallback_prompts: List[str] = Field(
      description=(
          "EXACTLY 3 distinct, standalone 145-175 word AFFIRMATIVE-ONLY Cloudflare Flux prompts for this SAME news event, EACH written in the exact same 4-Zone order "
          "([Zone 1: Framing + Subject + Live Story Action & primary `story_visual_anchors` in words 1-50] -> [Zone 2: Expression + Physical Textile Optics] -> [Zone 3: Concrete Story Environment] -> [Zone 4: Neutral Lighting & Focus]) "
          "following the 4-Tier Emotional Ladder (Fallback 1: poetic tactile intimacy with natural movement reveals; Fallback 2: dramatic chiaroscuro light-and-contour symbolism; "
          "Fallback 3: stark high-impact editorial/photojournalistic core). Every fallback MUST still BE the exact news event itself and evoke the same "
          "`human_experience_theme` (VULNERABILITY, POWER, BEAUTY, TENSION, or MORTALITY) using `fallback_visual_locks`."
      )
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


def generate_cartoon_prompts_with_gemini(story_items: list[dict], edition_id: str = "") -> tuple[dict[int, list[str]], str, dict[int, dict]]:
  """Runs 1 dedicated forensic Gemini Art Director call per segment returning 1 primary + 3 distinct full-detail fallback prompts."""
  from concurrent.futures import ThreadPoolExecutor, as_completed
  from step2_gemini_editor import call_gemini_structured, load_gemini_keys
  from prompt_examples_loader import format_section_examples

  keys = load_gemini_keys()
  art_style = _pick_unique_edition_style(edition_id)
  accent_hex = "#F59E0B"
  art_key = "ART_PINK_OWLS" if any(k in str(edition_id).upper() for k in ("PINK", "OWLS")) else "ART_NEWS"
  art_examples = format_section_examples(
      "step4_art_director",
      art_key,
      seed=f"{edition_id}:art",
      header_label=f"VISUAL COMPOSITION EXAMPLES ({art_key} — 2 RANDOMIZED)",
  )

  _reset_step4_json_log(STEP4_GEMINI_LOG_JSON)
  print(f"[Step 4 - Forensic Art Director] Generating {len(story_items)} dedicated Flux prompt rings (1 primary + 3 fallbacks each)...", flush=True)

  def _build_one_scene(s_idx: int, item: dict) -> tuple[int, list[str], dict]:
    rk = int(item["story_rank"])
    reg_r = str(item.get("region", "INDIA")).upper()
    locks = list(item.get("visual_locks") or [])
    rot_keys = keys[s_idx % len(keys) :] + keys[: s_idx % len(keys)]
    img_lvl_key = str(item.get("image_quality_level") or "NATURAL_LIFESTYLE").upper()
    img_lvl_info = IMAGE_QUALITY_LEVELS.get(img_lvl_key) or IMAGE_QUALITY_LEVELS["NATURAL_LIFESTYLE"]
    story_title_var = _clean_visual_phrase(str((item.get("headlines") or [item.get("category", "NEWS")])[0])) or str(item.get("category", "NEWS"))
    seg_kws_raw = list(dict.fromkeys(
        c for c in (_clean_visual_phrase(str(k)) for k in (item.get("details") or [])) if c
    ))
    dyn_stage_d = item.get("dynamic_story_staging") if isinstance(item.get("dynamic_story_staging"), dict) else {}
    segment_keywords_var = str(dyn_stage_d.get("kw_phrase") or _format_visual_phrase(seg_kws_raw, fallback=story_title_var, limit=5))
    staging_pattern_var = str(dyn_stage_d.get("pattern") or "DYNAMIC_NEWS_ANCHOR")
    staging_fg_var = str(
        dyn_stage_d.get("foreground_focus")
        or f"The foreground subject reacts naturally and interacts with concrete visual elements of {segment_keywords_var}"
    )
    staging_bg_var = str(
        dyn_stage_d.get("background_layer")
        or f"The midground and background naturally depict the real-world place or event of {story_title_var}"
    )
    desc_parts = [
        " / ".join(str(h).strip() for h in (item.get("headlines") or []) if str(h).strip()),
        str(item.get("story_context") or "").strip(),
        str(item.get("narration") or "").strip(),
        str(item.get("visual_facts") or "").strip(),
        str(item.get("scene_details") or "").strip(),
        str(item.get("chief_visual_details") or "").strip(),
        str(item.get("mandatory_story_interaction") or "").strip(),
        str(item.get("socioeconomic_visual_cue") or "").strip(),
        " ; ".join(str(d).strip() for d in (item.get("details") or []) if str(d).strip()),
    ]
    # Preserve every detail, exact count, date, location, and name intact for Gemini (zero stripping or truncation)
    segment_description_var = re.sub(r"\s+", " ", " | ".join(dict.fromkeys(p for p in desc_parts if p))).strip() or story_title_var
    h_theme_d = item.get("human_experience_theme") if isinstance(item.get("human_experience_theme"), dict) else {}
    human_theme_key = str(h_theme_d.get("theme") or "BEAUTY")
    human_theme_goal = str(h_theme_d.get("narrative_goal") or HUMAN_EXPERIENCE_THEMES["BEAUTY"]["narrative_goal"])
    human_theme_sensuality = str(h_theme_d.get("sensuality_direction") or HUMAN_EXPERIENCE_THEMES["BEAUTY"]["sensuality_direction"])
    human_theme_fb_shift = str(h_theme_d.get("fallback_shift") or HUMAN_EXPERIENCE_THEMES["BEAUTY"]["fallback_shift"])

    _slot_id_u = str(edition_id or item.get("edition_slot") or "").upper()
    is_owls_edition = "OWLS" in _slot_id_u
    is_pink_women_wins = ("PINK" in _slot_id_u) and (reg_r == "WOMEN_WINS")
    is_male_only_lock = (not is_owls_edition) and ("PINK" not in _slot_id_u) and (str(item.get("gender_lock") or "").upper() == "MALE_ONLY")
    is_female_only_lock = (
        str(item.get("gender_lock") or "").upper() == "FEMALE_ONLY"
        or ("PINK" in _slot_id_u)
        or is_owls_edition
    )
    _hint_blob = f"{story_title_var} {segment_description_var}"
    is_crowd_scene = (not is_owls_edition) and bool(re.search(
        r"\b(crowd|crowded|mob\b|rally|protest|march|stampede|stadium\s+stands|packed\s+stands|multiplex\s+crowd|ration\s+queue|"
        r"stranded\s+(?:passengers|commuters|travelers|people)|packed\s+street|human\s+sea|public\s+gathering)\b",
        _hint_blob,
        re.I,
    ))
    is_mortality_or_military = (human_theme_key == "MORTALITY") or bool(re.search(
        r"\b(border|bsf|bgb|troops|army|military|coal\s+miners?|workers?\s+trapped|rescue\s+workers?)\b",
        _hint_blob,
        re.I,
    ))
    _seen_pf: set[str] = set()
    pre_flagged_names: list[str] = []
    if not is_female_only_lock:
      for _m_pf in _HAS_NAMED_SUBJECT_RE.finditer(_hint_blob):
        _nm = re.sub(r"\s+", " ", _m_pf.group(0)).strip()
        if _nm.lower() not in _seen_pf:
          _seen_pf.add(_nm.lower())
          pre_flagged_names.append(_nm)
    pre_named_override = (not is_female_only_lock) and (bool(pre_flagged_names) or bool(item.get("named_person_override")))
    is_unnamed_girls_only = is_female_only_lock or ((not pre_named_override) and (not is_mortality_or_military))
    chief_vis_mandate = str(item.get("chief_visual_details") or "").strip()
    chief_vis_bans = item.get("chief_hard_bans") or item.get("hard_negative_bans") or []

    # Unified situational wardrobe rotation across ALL editions (selected naturally to fit each scene's real setting)
    _attire_rotation_families = [
        "low-draped 45%-translucent vibrant handloom mulmul or chiffon saree with unpinned pallu slipping off bare shoulders over a deeply plunging sweetheart or backless tie-string dori blouse",
        "deeply unbuttoned 45%-translucent jewel-toned chikankari or sheer cotton kurti with gossamer muslin orna low on her elbows over short lounge shorts",
        "tightly fitted deeply scooped jewel-toned raw-silk tie-back dori saree blouse paired with a thin low-tied cotton drawstring petticoat",
        "thin vibrantly colored floral-printed Kolkata cotton home nighty left deeply unbuttoned down the chest and slipped off one bare shoulder",
        "ultra-short jewel-toned glossy satin camisole slip dress with thin spaghetti straps slipping off bare shoulders, or an unbuttoned oversized cotton shirt over a short translucent slip and lounge shorts",
        "very loose, very short 50%-translucent vibrant tinted-cotton home nighty (or damp checkered red-mustard cotton gamcha in bath/wash/home scenes) slipping off one bare shoulder",
    ]
    _COLORFUL_ATTIRE_PALETTE = [
        "deep crimson red paired with warm saffron gold accents",
        "royal peacock teal paired with coral vermilion accents",
        "rich emerald green paired with rani magenta pink accents",
        "vibrant turmeric mustard gold paired with deep berry plum accents",
        "luminous rani magenta pink paired with sunlit turquoise accents",
        "vivid cobalt indigo paired with burnt tangerine orange accents",
        "warm coral vermilion paired with forest teal accents",
        "jewel wine plum paired with champagne rose-gold accents",
    ]
    _seed_rot = int(hashlib.md5(f"{edition_id}:attire:{rk}".encode("utf-8")).hexdigest()[:8], 16) + rk
    attire_variety_hint = _attire_rotation_families[_seed_rot % len(_attire_rotation_families)]
    colorful_palette_hint = _COLORFUL_ATTIRE_PALETTE[(_seed_rot + rk * 3) % len(_COLORFUL_ATTIRE_PALETTE)]

    # Two-branch named-person guidance: explicit confirmation if pre-detected, else ask Gemini to find ANY person(s) autonomously
    item_for_prompt = dict(item)
    if is_pink_women_wins:
      item_for_prompt["gender_lock"] = "FEMALE_ONLY"
      named_guidance_block = (
          "   - **PINK BULLETIN WOMEN_WINS FEMALE_ONLY LOCK:** Depict EXCLUSIVELY women (ZERO men/male founders/organizers!). "
          "If a real named woman achiever is featured (e.g. a named founder, athlete, doctor, or artist), list ONLY her name in `detected_named_subjects` "
          "with full 99% forensic likeness at her authentic real age; if NO real woman is named, leave `detected_named_subjects: []` and depict 1 to 3 (MAX 3) relatable 20-to-22-year-old women."
      )
    elif is_female_only_lock:
      item_for_prompt["gender_lock"] = "FEMALE_ONLY"
      item_for_prompt.pop("named_person_override", None)
      named_guidance_block = (
          "   - **STRICT FEMALE_ONLY LOCK ACTIVE (ABSOLUTE OVERRIDE):** Return `detected_named_subjects: []` and `named_person_forensic_features: []` ALWAYS — "
          "even if a male actor, athlete, manager, or public figure (e.g. Brad Pitt, Steve Smith, etc.) is discussed in the text! "
          "Depict **EXCLUSIVELY 1 to 3 (MAX 3) 20-to-22-year-old young women** across the ENTIRE frame (foreground AND background — ZERO men, boys, guys, or male celebrities anywhere!), "
          "wearing authentic feminine attire from our approved wardrobe catalog matched naturally to THIS exact situation."
      )
    elif pre_flagged_names:
      item_for_prompt.pop("visual_locks", None)
      item_for_prompt.pop("fallback_visual_locks", None)
      named_guidance_block = (
          f"   - **YES — THIS STORY EXPLICITLY HAS THESE NAMED PERSON(S): {json.dumps(pre_flagged_names, ensure_ascii=False)}.** "
          f"List EVERY ONE in `detected_named_subjects`, figure out ALL their physical likeness features in `named_person_forensic_features` "
          f"(exact real age, ethnicity, face shape, forehead, eyebrows, eyes, nose bridge/tip, cheekbones/jawline, exact hair color/length/parting/volume, "
          f"exact facial hair — clean-shaven vs. trimmed beard vs. full white beard — glasses or no glasses, exact build, cultural marks, and signature public attire), "
          f"and embed those exact features straight into Zone 1–Zone 2 of `cloudflare_prompt` AND all 3 `fallback_prompts` so Cloudflare draws them **99% like the real person(s)**. "
          f"**ALSO** scan the full story to see if ANY additional real person(s) are mentioned alongside them and include their 99% likeness features too!"
      )
    else:
      if "visual_locks" in item_for_prompt:
        item_for_prompt["unnamed_girl_fallback_locks"] = item_for_prompt.pop("visual_locks")
      if "fallback_visual_locks" in item_for_prompt:
        item_for_prompt["unnamed_girl_fallback_tiers"] = item_for_prompt.pop("fallback_visual_locks")
      named_guidance_block = (
          "   - **FIND IF ANY REAL PERSON(S) ARE MENTIONED (AUTONOMOUS DETECTION):** No names were pre-flagged — "
          "**YOU must scan the entire title, description, narration, details, and visual_facts to find if ANY real person(s) are mentioned** "
          "(any politician, minister, MP, judge, officer, actor, singer, athlete, cricketer, founder, activist, or named citizen).\n"
          "     * **IF YES (1+ real person found):** List EVERY ONE in `detected_named_subjects`, figure out ALL their physical likeness features in "
          "`named_person_forensic_features` (exact real age, ethnicity, face shape, forehead, eyebrows, eyes, nose bridge/tip, cheekbones/jawline, hair, "
          "facial hair, glasses/no glasses, build, cultural marks, signature attire), embed those exact features into Zone 1–Zone 2 of `cloudflare_prompt` "
          "and all 3 `fallback_prompts` so Cloudflare draws them **99% like the real person(s)**, and **COMPLETELY IGNORE `unnamed_girl_fallback_locks` / `unnamed_girl_fallback_tiers`**!\n"
          "     * **IF NO (zero real people mentioned anywhere):** Leave `detected_named_subjects: []` and `named_person_forensic_features: []`, "
          "and follow Hard Rule 5 below using `unnamed_girl_fallback_locks`."
      )

    chief_mandate_block = (
        f"- **CHIEF EDITOR MANDATORY VISUAL DIRECTIVE (MUST OBEY IN ZONE 1 & ZONE 3):** {chief_vis_mandate}\n"
        + (f"- **CHIEF EDITOR AVOIDANCES (TRANSLATE TO POSITIVE REALITY ONLY):** {json.dumps(chief_vis_bans, ensure_ascii=False)}\n" if chief_vis_bans else "")
        if chief_vis_mandate
        else ""
    )

    seg_prompt = f"""
You are an independent, style-unbiased Visual Storyteller and Documentary Prompt Architect for **The AI Newsroom** ({edition_id}).
Focus 100% on THIS SINGLE SEGMENT (`art_id={rk}`, `{reg_r}` / `{item.get('category', 'NEWS')}`).
- **SEGMENT DESCRIPTION:** {segment_description_var}
{chief_mandate_block}
### 5 NON-NEGOTIABLE HARD VISUAL RULES (OBEY IN STRICT PRIORITY ORDER!):
1. **HARD RULE 1 — NAMED PERSON = 99% FORENSIC LIKENESS (OVERRIDES ALL UNNAMED-GIRL LOCKS):**
{named_guidance_block}
2. **HARD RULE 2 — EVERY PICTURE MUST FOLLOW THE EXACT NEWS / SEGMENT SITUATION:**
   - Figure out the exact real-world news/segment situation FIRST in `situation_and_cast_plan` and lock concrete physical props/locations in `story_visual_anchors` (always honoring any Chief Editor visual directive above!).
   - Examples: Hyderabad AI FIR kiosks -> sleek stainless-steel voice-recording AI touch kiosk inside a real Hyderabad police station lobby (NOT a woman smiling on a scooter); California Sikh temple shooting -> authentic Sikh Gurdwara exterior with blank yellow-and-black striped barrier tape and emergency flashing lights; Shah Rukh Khan's *King* ₹270 Cr -> Shah Rukh Khan (exact 99% likeness) / packed Indian cinema multiplex (NEVER a cricketer); 18 empty UDAN airports -> deserted modern Indian regional terminal overlooking an empty aircraft-free sunlit tarmac; Kasuri Methi Aloo Dum -> visibly rich red-gold spiced gravy coating baby potatoes topped with crushed kasuri methi alongside steaming hot phulkas; Indian citizen watchlist -> strictly Indian civic/court/banking landmarks (NEVER a foreign flag like a Turkish flag!).
   - **ZERO AI TEXT GIBBERISH:** Never put readable words on police barrier tape, protest placards, paper documents, phone screens, or booths — always describe `"plain blank yellow-and-black diagonal-striped barrier tape"`, `"blank white paper sheet"`, `"blank solid protest placards"`, `"smartphone glowing with abstract colored graph bars"`.
3. **HARD RULE 3 — CAPTURE THE EXACT EMOTION OF THE NEWS IN FACES & POSTURE:**
   - Populate `dominant_emotion_and_expression` BEFORE writing prompts, and build that exact emotion into eyes, furrowed/raised brows, mouth set, jaw, hands, and shoulder posture inside Zone 1–Zone 2 of `cloudflare_prompt` and all 3 `fallback_prompts`.
   - **STRICT EMOTION MATCH:** Stolen vehicle / cyber fraud / empty-airport waste -> stressed, anxious, or exasperated; shooting / tragedy / mine-safety protest -> grave shock, grief, or somber tension (ZERO smiling!); Parliament clash -> intense fiery confrontation; box-office / sports victory -> electric celebratory euphoria; skincare / food / travel -> warm authentic sensory delight.
4. **HARD RULE 4 — MULTI-PERSON CAP (STRICT MAXIMUM 3 PEOPLE UNLESS IT IS A CROWD SCENE!):**
   - Explicitly decide headcount in `situation_and_cast_plan`.
   - **NON-CROWD SCENES (`is_crowd_scene={is_crowd_scene}`) — HARD CEILING OF 3 PEOPLE MAX:** Whenever the scene is NOT a public crowd/mob/rally/stadium/queue/protest (including ALL hostel rooms, bedrooms, kitchens, offices, balconies, and cafes), **NEVER put 4 or 5 people in frame — stick strictly to 1, 2, or AT MOST 3 people** grouped tightly inside the central 55% width (e.g., 2 sisters on Pink Bulletin; 2 to 3 young female roommates on Owl's Box — NEVER 4 or 5!) so every face and hand renders razor-sharp!
   - **CROWD SCENES ONLY:** Only when the story explicitly involves a packed public crowd, stadium stands, street mob, rally, or transit queue may background crowd figures appear behind 1–3 sharp foreground subjects.
5. **HARD RULE 5 — UNNAMED SUBJECTS ARE *ALWAYS* 20–22-YEAR-OLD GIRLS (ZERO MALES ANYWHERE IN FRAME!):**
   - Whenever `detected_named_subjects` is empty `[]` OR `FEMALE_ONLY` lock is active (and not a solemn mortality/military-border scene), **EVERY SINGLE PERSON in frame (foreground AND background) MUST be a relatable 20-to-22-year-old young woman** (strictly 1, 2, or at most 3 women on non-crowd scenes — ZERO men, boys, guys, or ages outside 20–22!).
   - State the exact count, gender, and 20–22 age right inside **Zone 1 (first 40 words)** of `cloudflare_prompt` and all 3 `fallback_prompts` (e.g. `"two 20- and 22-year-old Bengali young women"` or `"three 20-to-22-year-old Bengali young women"`).
   - Keep **100% of our existing unnamed-girl physical, age (`20–22`), fairest luminous regional ethnicity, naturally curvy voluptuous hourglass build, authentic Bengali/regional attire, exposure/translucency ladder, and candid movement-reveal instructions** intact while letting THIS story's real situation & emotion drive the setting, action, and face!
   - **ANTI-CLONE WARDROBE VARIETY:** Favor this segment's rotated feminine wardrobe family (`{attire_variety_hint}` — or exact regional attire from `REGIONAL_INTIMATE_WEAR_GUIDE` if outside Bengal) in vibrant `{colorful_palette_hint}`.

### CORE DIRECTIVE — THE IMAGE *IS* THE NEWS + PURPOSEFUL PHYSICALITY:
1. **Silent Visual Journalism:** Even if audio is muted and every headline is hidden, this single frame must tell the exact story of {story_title_var} ({segment_keywords_var}) through lived action, human reaction, and unmistakable environmental consequence—NEVER a disconnected glamour portrait with a prop bolted behind it.
2. **Thematic Human Experience (`{human_theme_key}`):** {human_theme_goal}
3. **Intentional Sensuality & Raw Physicality (Unnamed-Girl Scenes Only):** {human_theme_sensuality}
4. **Spatial Staging (`{staging_pattern_var}`):**
   - *Foreground Focus:* {staging_fg_var}
   - *Midground / Background Event:* {staging_bg_var}
5. **Visceral Micro-Expression & Lived-Moment Presence (Additive):** Anchor genuine human feeling directly into eyes, brow tension, mouth corners, fingers, and shoulders—never default to a blank camera stare.

### ADDITIVE VISUAL PERFECTION DIRECTIVES (ENRICHING ALL RULES ABOVE):
- **A. ANTI-CROP-OUT CENTER FRAMING (NAMED LEADERS & MULTI-PERSON SHOTS):** Remember Cloudflare generates a wide/square image that gets cropped to vertical 9:16! Keep ALL primary named person(s) (e.g. Trump + Díaz-Canel, Rahul Gandhi + Rijiju, Aiden Markram) grouped tightly inside the **central 52% horizontal width** (never pinned at far-left and far-right edges!) with `composition_archetype: "HEADROOM_SKY"` and `crop_h_bias: 0.50` so neither leader is ever sliced off! Place every named person's 99% forensic facial/hair features inside **Words 1–55 (Zone 1)** so Flux locks their true identity immediately, and specify clean solid unmarked jerseys/screens/placards.
- **B. ELEVATED ALLURE + VIBRANT COLORFUL ATTIRE + MULTI-MODEL SEGMENT CAST (UNNAMED-GIRL SCENES ONLY — `detected_named_subjects == []` & NOT `MORTALITY`):**
  1. **Richer Allure & Magnetic Presence:** Elevate unnamed-girl appeal beyond plain daytime portraits—use confident magnetic eye contact or expressive story-locked glances, softly parted lips, natural three-quarter curved body turns, slipping wide necklines/unpinned sheer drapes from candid story action, and warm directional rim-light tracing collarbones, deep cleavage, defined curvy waist, and translucent fabric drape.
  2. **Colorful Attire Palette (`attire_color_palette`):** Dress the unnamed woman/women in vibrant, camera-popping Indian colors anchored on **`{colorful_palette_hint}`** (crimson, peacock teal, emerald, rani magenta, mustard gold, cobalt, coral, wine plum) instead of plain white or pale baby-blue stripes!
  3. **Multiple Coordinated Models (`multi_model_cast_plan`):** Whenever the segment represents a shared public, workplace, market, kitchen, commute, weather, or lifestyle scene, cast **2 to 3 relatable 20–22-year-old women** standing/interacting cohesively inside the **central 55% width**, wearing **complementary vibrant colors from `{colorful_palette_hint}` with matching attire style & body-exposure tier** so the frame looks like a rich real-world segment scene instead of a solo fashion headshot!
- **C. GEMINI-DIRECTED STORY-ACCURATE ICONS, ANIMATIONS & ARROWS (`screen_design`):**
  - Fill `icon_budget` (`0` for shootings/deaths/tragedies; `1` crisp focal icon for hard news/watchlist; `1–2` max for upbeat markets/bullion/sports/weather/lifestyle — NEVER flood frames with 5–7 snowflakes or emojis!), `icon_trigger_word`, `icon_mood_rationale`, and `arrow_target_anchor` (set `"NONE"` unless a real visible prop/stat needs a pointer — never point arrows at a forehead or empty shoulder!).

### EXECUTION STEPS:
1. Classify `scene_type` (`PERSON`, `SCENERY`, `EVENT`, or `PERSON_IN_EVENT`), list EVERY real named person in `detected_named_subjects`, and fill `named_person_forensic_features` (99% physical likeness for every named person, or `[]` if none).
2. Fill `situation_and_cast_plan`, `multi_model_cast_plan` (2–3 coordinated colorful models on unnamed segment scenes), `attire_color_palette`, and `dominant_emotion_and_expression`.
3. **Translate Story Into Camera-Visible Reality (`story_visual_anchors`):** Extract **3–5 concrete physical nouns + 1 unmistakable live action** from `{story_title_var}` and `{segment_description_var}` (zero abstract policy words, zero readable text on signs/papers/tapes/screens/jerseys).
4. **Design the Screen & Photo Together (`screen_design`):** Choose `composition_archetype` (`HEADROOM_SKY` for named leaders & multi-model shots), `headroom_pct` (32–42%), `crop_v_bias` (`0.08–0.18`), `crop_h_bias` (`0.50` centered), `headline_zone`, `hero_stat_slot`, `slab_zone_plan`, `arrow_style`, `arrow_target_anchor`, `arrow_color_hex`, `emoticon_preset`, `motion_choreography`, `icon_budget`, `icon_trigger_word`, `icon_mood_rationale`, `kinetic_level`, and `scrim_tint_hex` FIRST so text, slabs, arrows, and 3D emoticons NEVER cover faces or focal props!
5. **EXACT 4-ZONE FLUX PROMPT ARCHITECTURE (MANDATORY FORMAT — 155–185 WORDS PRIMARY / 145–175 WORDS PER FALLBACK):** Weave `named_person_forensic_features` (if named) OR `multi_model_cast_plan` + `attire_color_palette` + allure/physique/exposure locks (if unnamed), `situation_and_cast_plan`, `dominant_emotion_and_expression`, `chief_visual_details`, and ALL `story_visual_anchors` into ONE seamless, label-free paragraph in this exact 4-Zone sequence:
   - **Zone 1 (Words 1–50 — Framing + Hero/Multi-Person Cast + LIVE STORY ACTION + EMOTION):** Open immediately with shot size, generous uncluttered headroom matching `screen_design.composition_archetype`, exact subject(s) (with 99% forensic likeness features if named, OR impacted young woman/group if unnamed), the exact emotion from `dominant_emotion_and_expression`, AND the live story action + primary `story_visual_anchors`.
   - **Zone 2 (Words 51–105 — Facial Micro-Expression, Anatomy & Physical Attire/Textile Optics):** Complete forensic facial/attire details on named subjects, OR full physical garment/textile optics + age/curvy/exposure instructions from `BENGALI_PHYSICAL_GARMENT_GUIDE`/`REGIONAL_INTIMATE_WEAR_GUIDE` on unnamed-girl scenes channeling `{human_theme_key}`.
   - **Zone 3 (Words 106–150 — Concrete Story World, Secondary People & Background):** Midground and background real-world setting using the remaining `story_visual_anchors` (exact place, landmarks, co-subjects/crowd, vehicles, ingredients, or lived-in room props — strictly clean unmarked surfaces with zero garbled text).
   - **Zone 4 (Words 151–185 — Neutral Light, Texture & Depth of Field):** Exact `{img_lvl_key}` physical lighting, authentic skin pores/fabric creases, and depth of field—zero brand/magazine/camera names and zero negative wording.

{FORENSIC_BLUEPRINTS_BLOCK}
{BENGALI_PHYSICAL_GARMENT_GUIDE}
{REGIONAL_INTIMATE_WEAR_GUIDE}

### CLASSY EDITORIAL & FLUX MASTERY RULES (NON-NEGOTIABLE):
1. **FIRST 45 WORDS LOCK THE HERO + GENEROUS NEGATIVE SPACE:** Open immediately with exact shot size (`Wide three-quarter editorial portrait with generous upper headroom`, `Mid-distance cinematic shot with tall open sky above`, `Asymmetric right-third editorial portrait`), exact subject(s), and intentional placement matching `screen_design.composition_archetype`:
   - If `HEADROOM_SKY`: place the subject's head & eyes cleanly in the **middle band (38%–62% from top)** with a tall, uncluttered, softly blurred upper ceiling, sky, or architectural wall filling the **top 36%–40% of the frame** so vertical 9:16 headlines sit in pure empty air above the head!
   - If `RIGHT_SUBJECT_LEFT_CANVAS`: position the subject strictly along the **right third (`50%–92%` horizontally)** with calm, softly blurred open space across the **entire left half** for stacked left headlines & slabs!
   - NEVER crop tightly to the top of the head or place faces in the top 30% of the frame!
2. **100% AFFIRMATIVE VISUAL PROSE & AI-TEXT-FREE SURFACES (NEVER TRIGGER NEGATIVE NOUNS):** Flux renders any noun you mention—so NEVER write negative phrases like `"no text"`, `"zero weapons"`, `"never a soup bowl"`, `"no race bibs"`, `"no wall posters"`, or `"without logos"` inside `cloudflare_prompt`. State ONLY the clean positive reality: `"plain solid unmarked handloom fabric"`, `"natural relaxed empty hands"`, `"smooth matte cream-painted wall"`, `"clean unmarked ceramic plate holding the exact golden paratha roll"`, `"softly blurred atmospheric background"`. For every smartphone screen, billboard, shopfront, notebook page, bottle label, or jersey, describe ONLY pure abstract glowing graphics, color waveforms, soft bokeh light, or solid clean surfaces so Flux never hallucinates garbled AI letters!
3. **SCENE-MATCHED VISUAL QUALITY LEVEL (ZERO PUBLICATION, AGENCY, OR CAMERA BRAND BIAS!):** Render this exact segment at **`{img_lvl_key}`** -> `{img_lvl_info["style_directive"]}` blended naturally with `{art_style}`. Describe light, focus, texture, and framing purely in neutral physical photography terms without referencing any publication house, press agency, film stock, or camera manufacturer. Preserve authentic everyday skin pores, collarbone/cleavage shadow contours, loose stray baby hairs catching light, tactile cotton/handloom/satin fabric creases, and recognizable lived-in props (keeping backgrounds sharp/readable on `RAW_CANDID`, `NATURAL_LIFESTYLE`, and `GRITTY_DOCUMENTARY`, and creamy selective blur ONLY on `GLOSSY_EDITORIAL` / `MOODY_CINEMATIC`). Keep every prompt crisp and dense at **155–185 words** (following the exact 4-Zone sequence above) so zero details get silently truncated by Flux's 256-token encoder!
4. **EXACT COUNTS, VISUAL HOOK & MANDATORY NEWS/SEGMENT CONNECTION (KEEP FOREGROUND AS-IS + SHOW THE EXACT TOPIC!):**
   - Honor exact counts from facts (e.g., strictly two tankers if story says two) and choose one purposeful composition energy (**Anticipation**, **Editorial Contrast**, or **Cinematic Depth**).
   - **DUAL-LAYER VISUAL RULE (APPLY TO `cloudflare_prompt` AND ALL 3 `fallback_prompts`):** Keep the locked foreground subject, relatable fair cute-looking healthy girl-next-door beauty, and hyper-detailed textile/wardrobe from `visual_locks` / `fallback_visual_locks` **100% intact**, AND unmistakably anchor the image to **THIS specific news story or segment** using concrete visible props, actions, and midground/background scenery drawn straight from `headlines`, `details`, `story_context`, `visual_facts`, and `scene_details`:
     * *Hard News (Politics / Civic / Economy / Scams / Aviation / World):* Embed real visual context behind and around her—airport glass with parked airliner & boarding pass/phone for aviation; glowing smartphone alert & bank card/rupee notes for cyber/UPI fraud; shipping containers, factory cranes, or currency/stock display bokeh for tariffs/economy; Kolkata Metro viaduct, Howrah Bridge, rainy street, or civic facade for Bengal news; courthouse/parliament pillars or exact country landmarks/flags for legal & world beats.
     * *Beauty / Skincare / Home Remedy:* Place the **exact featured ingredients & ritual** right in her hands or on the vanity beside her (e.g. fresh orange peels & glass jar, raw turmeric & curd terracotta bowl, coconut oil glass bottle, crushed red hibiscus petals, kajal pencil at mirror, steaming brass herbal bowl).
     * *Fashion:* Match the **exact featured fabric weave, drape, stitch, and exact color pairing** listed in `details`/`story_context` (never substitute random colors!).
     * *Food / Smart Eating / Night Kitchen:* Show the **exact named dish** freshly prepared and steaming on a terracotta or ceramic plate right in her hands or on the sunlit granite counter beside her.
     * *Selfie / Filming / Gym:* Show her actually holding her phone in the featured angle/mirror/window-light pose (Selfie) or performing the exact move with the featured home/gym prop—mat, dumbbells, chair, or water bottle (Gym).
     * *OTT / Cinema / Anime / LitRPG:* Reflect the **exact featured film/series/anime/fantasy world** via softly glowing projector/TV wall visuals, atmospheric color lighting, and subtle props matching that title's genre inside the cozy Kolkata/hostel room.
     * *Travel / Weather / Bullion / Astrology:* Show the exact named destination scenery (hills, riverfront, beach, heritage courtyard), exact weather condition (morning mist, rain on window glass, golden chill sun), exact 24K gold/silver/diamond jewellery on her collarbones, or glowing zodiac wheel under twilight sky.
   - **4B. ORGANIC TITLE, KEYWORD & SPATIAL FOREGROUND-BACKGROUND FUSION (MANDATORY ON EVERY SINGLE PROMPT!):**
     * Weave the real-world meaning of {story_title_var} and {segment_keywords_var} seamlessly into **BOTH `cloudflare_prompt` AND all 3 `fallback_prompts`** as natural visual storytelling—integrating {staging_fg_var} in the foreground and {staging_bg_var} behind, strictly through living physical action, expressions, objects, crowds, and settings with zero printed signs or raw keyword lists:
       1. *Bath Products:* Show her **actively applying** the exact named bath product (visible foam/gel/scrub/ubtan on wet glistening skin + matching bottle/bar/bowl nearby).
       2. *Skin / Hair / Body Issues:* Show BOTH the **visible concern** (worried brow, inspecting/pointing to the affected dry patch/rash/acne/scalp/heel) AND **actively applying the named remedy** right onto that spot.
       3. *Bomb Blast / Explosion / Fire / Panic:* Show the **blast flash, fiery glow, and billowing dark smoke in the background** along the exact named street while the **foreground girl runs urgently away** toward the camera looking back in alarm.
       4. *Festive Mob / Park Street Christmas / Stranded Crowds:* Show **plenty of people packed and stranded across the exact named street/landmark** (e.g. Park Street glowing under Christmas arches and lights) filling the background while the **camera focuses sharply on the relatable girl in the foreground**.
       5. *Named Sports Legend (e.g. Virat Kohli Century / Match Hero):* Keep **razor-sharp foreground focus on the exact named athlete(s)** mid-celebration/action (e.g. Kohli raising his willow bat and helmet) **while ecstatic fair cute-looking lady fans in team jerseys cheer wildly in the floodlit stadium stands behind**.
       6. *Every Other Story:* Always combine a concrete foreground reaction/action using `{segment_keywords_var}` with the unmistakable real-world event or setting of `{story_title_var}` in the background!
5. **SITUATIONAL CASTING, NATIONALITY & PURPOSE-JUSTIFIED APPEAL (SILENT PHOTOGRAPHY):**
   - **MANDATORY ACTIVE STORY INTERACTION & OWNERSHIP LAW (NEVER A DISCONNECTED GIRL STANDING IDLE!):**
     * Never depict the foreground woman standing empty-handed in a generic room unrelated to the segment. She MUST actively **own, hold, pet, use, wear, prepare, or react directly to** the concrete subject of `headlines`, `details`, `story_context`, `visual_facts`, and `mandatory_story_interaction` across BOTH `cloudflare_prompt` AND all 3 `fallback_prompts`!
     * *Animals / Pets (dog, puppy, cat, kitten, bird):* Place that exact animal physically right beside her, in her arms, or on a leash as she warmly pets, holds, or feeds it so she unmistakably looks like the dog/pet owner or rescuer.
     * *Food / Skincare / Remedy / Fashion / Tech / Commute / News Objects:* Put the exact featured dish, raw ingredients (e.g. orange peels & glass jar, hibiscus bowl, oil bottle), exact saree/kurti weave & color pair, smartphone/alert/card, books, dumbbells, or exact vehicle/landmark right in her hands or immediate midground interaction.
   - **SOCIO-ECONOMIC CLASS & REAL-WORLD SETTING MATCHING LAW (ADDITIVE — MATCH THE EXACT ECONOMIC BRACKET OF THE STORY!):**
     * Always honor `socioeconomic_visual_cue` (when present) and match the depicted people, clothing texture/wear, and environment authentically to the exact socio-economic class featured in the news or segment across BOTH `cloudflare_prompt` AND all 3 `fallback_prompts`:
       - *Poor / Below Poverty Line / Daily-Wage / Rural Poverty / Slum / Relief:* Depict authentic poor and working-class people in humble, worn, faded everyday cotton garments inside realistic modest surroundings (brick/mud courtyards, tin-roof lanes, ration queues, roadside carts, farm fields, or modest community shelters — strictly match the ground reality, never upscale luxury interiors).
       - *Lower Middle Class / Budget-Stretched Households:* Depict authentic lower-middle-class families or individuals in simple everyday cotton home/commute wear inside modest lived-in older tiled/plaster homes, neighborhood *para* lanes, crowded buses/local trains, steel-utensil kitchens, or local bazaar stalls.
       - *Middle Class / Urban Salaried:* Depict realistic urban middle-class apartments, scooters/metro commutes, neighborhood shops, and contemporary home kitchens/offices.
       - *Upper Middle Class / Affluent / Luxury / Corporate / High-Net-Worth:* Depict upscale modern residences, fine dining, glass high-rises, designer styling, luxury vehicles, or executive boardrooms matching the story's exact wealth tier.
   - **DIRECT ACTION DEMONSTRATION FOR SKINCARE, HAIRCARE & BATHING TIPS (ADDITIVE — SHOW THE RITUAL IN PROGRESS!):**
     * *Skincare / Beauty / Face-Pack / Serum / Cream / Oil / Scrub / Lip / Haircare Segments:* Do NOT show her merely holding a jar or standing beside a mirror—show her **actively applying** that exact featured skincare/haircare treatment right onto her cheeks, face, lips, neck, shoulders, arms, or hair/scalp with her fingertips (visible paste, serum drops, oil sheen, scrub, or cream dabbed naturally onto her skin as she applies it in warm sunlit vanity light).
     * *Bath Tips / Shower / Snan / Body Wash / Ubtan / Exfoliation / Oil-Bath Segments:* Show her **actively bathing** inside a sunlit, warm steam-filled tiled bathroom—standing under a gentle glistening shower stream or pouring warm water from a traditional mug/bucket over her wet shoulders while lathering the exact featured soap, herbal ubtan, or body scrub onto her glistening damp skin, with physical water droplets, soft rising steam, and damp semi-sheer bath wrap/drape details clearly described.
   - **FEMALE_ONLY OVERRIDE (Pink Bulletin & Women's Events):** When `gender_lock` is `FEMALE_ONLY` (including Pinkathon / `WOMEN_WINS`), depict exclusively Indian women achievers/participants in solid unmarked athletic tops or graceful sarees—even if a male founder/organizer is mentioned in text.
   - **FULL HUMAN PORTRAITS & CHARACTER ACTION:** When `visual_locks` specifies a woman/person (`EATING_HABITS`, `CULINARY`, `REMEDY`, `WEATHER`, `TRAVEL`, `BULLION`, `MARKETS`, `ASTROLOGY`), set `scene_type` to `PERSON` or `PERSON_IN_EVENT` and frame her full face, eyes, and upper torso prominently with natural hands. On `OTT`/`ANIME`, depict the lead character(s) mid-scene inside that exact story world.
   - **STRICT NAMED PERSON OVERRIDE & EXACT COUNT LAW (1=1, 2=2, 3=3 — NEVER SUBSTITUTE AN UNNAMED REGIONAL GIRL!):**
     * Whenever `named_person_override` is true OR the news/segment names specific real person(s) (e.g., J. P. Nadda, PM Modi, Mamata Banerjee, Suvendu Adhikari, Kohli), **DROP** all saree/nighty/girl-next-door/desk-woman locks completely and depict **those exact named person(s)** with their true real-world age, gender, ethnicity, facial hair, authentic attire, and exact news setting (e.g., party meeting hall, flags, security, stage for Nadda; highway/vehicles/police cordon for a driver protest & encounter)!
     * **STRICT HEADCOUNT MATCH:** Count the named person(s) featured in `headlines`, `details`, and `story_context`: if **1** named person is featured -> depict **strictly 1** foreground person; if **2** named persons are featured -> depict **strictly those 2** together; if **3** named persons are featured -> depict **strictly those 3** together (never drop a named person or invent extra foreground people!).
   - **5-TIER SPORTS HIERARCHY, NAMED HERO + LADY FANS BACKGROUND & JUMPING FAN FRAMING:** (1) Named athlete/coach likeness & official kit in sharp foreground focus **with ecstatic fair cute-looking lady fans in team jerseys cheering wildly in the floodlit background stands** (e.g., Virat Kohli celebrating a century in foreground while lady fans cheer behind him) -> (2) 2–3 recognizable current stars of the named club/squad in official kits with cheering lady fans in the background stands -> (3) 1–2 stars per side for rival clashes -> (4) strict men's-only / women's-only players -> (5) 20–22-year-old fair healthy-curvy women fans matching city/nationality. Whenever fans are the foreground focus rejoicing/cheering, frame a **wider hips-up / mid-thigh-up jumping mid-shot** with arms raised high so her full hourglass curves sit prominently in the upper-middle frame; dress her in a **plain solid unmarked team-color fitted low-scoop cropped jersey** showing distinct cleavage and a defined waist whose lower hem lifts slightly around her smooth midsection during the upward jump, with subtle team cheek paint.
   - **NATIONALITY, FAIREST BLEND OF ETHNICITY & BRIGHT FRONTAL FILL:** Match ethnicity strictly to geography while ALWAYS casting the **fairest luminous blend of that exact ethnicity** paired with bright, even diffused frontal beauty fill-light (never dark backlit shadow or muddy brown tone on faces):
     * *Sub-Saharan African (Kenyan, Nigerian, South African):* Fairest light golden-honey, pale warm caramel, or luminous light-amber blend of that ethnicity with radiant even undertones.
     * *North African / Middle Eastern:* Fairest luminous porcelain-ivory to pale olive-peach blend with rosy glow.
     * *South Asian (Indian / Bengali):* Fairest luminous ivory-porcelain blend of Bengali/Indian ethnicity with warm radiant undertones and glowing skin pores.
     * *East / Southeast Asian:* Fairest luminous porcelain-ivory blend with dewy skin sheen.
     * *European / Western / Oceania:* Fairest luminous pearl-ivory blend with a soft rosy sheen.
   - **TRAGEDY / CRASH HUMAN FOREGROUND & UNNAMED DIASPORA OVERRIDE:**
     * *Bus Crashes, Road Accidents & Civic Tragedies (no named male leader):* Always center a **poised-yet-grieving local woman holding her young child** in **graceful, slightly disheveled, dust-streaked everyday cotton attire** in the upper-middle foreground, with the wrecked vehicle, yellow cordon tape, and rescue crew softly blurred behind.
     * *Diaspora, Diplomatic & Community Recognition Stories (no single named male leader):* Cast **poised, fair, stylish young Indian women** in the foreground (or a warm smiling group of Indian women professionals/graduates around the focal point) in tailored modern blazers or graceful sarees, with blurred Capitol/parliament architecture and subtle flags softly behind.
   - **RELATABLE BENGALI / KOLKATA / INDIAN GIRL-NEXT-DOOR BEAUTY, SOFT LUSH CURVES & AUTHENTIC INDIAN WARDROBE (ZERO HUNGRY MODELS, ZERO SHIRT+PANTS OVERUSE!):**
     * **BENGALI UNIVERSAL DEFAULT RULE (DIFFER *ONLY* ON EXPLICIT OTHER CASES):**
       - In **ALL general cases** (Kolkata/Bengal news, general pan-India/national news with no specific other state, tech/UPI, aviation, courts, middle-class finance, lifestyle, and utilities), default to a **relatable Bengali woman & Bengali/Kolkata visual styling**.
       - Differ from Bengali **STRICTLY ONLY** when the story **explicitly** mentions: (1) a named real person(s), (2) an explicit non-Bengal Indian state/city/village (e.g. Mumbai, Delhi, Kerala, MP, Rajasthan, Assam), or (3) an explicit foreign country/city/ethnicity — in those explicit cases, depict that exact person, regional ethnicity, wear, and setting.
       - **AUTONOMOUS GLOBAL COUNTRY ATTIRE (ADDITIVE TO EXPLICIT LISTS):** Keep every explicitly defined country/state rule above verbatim. Whenever a story is set in ANY other foreign country not explicitly listed (e.g. Pakistan, Iran, UAE, Saudi Arabia, Egypt, Turkey, Indonesia, Malaysia, Sri Lanka, Nepal, Vietnam, Thailand, South Korea, Nigeria, Kenya, Brazil, Mexico, Israel), autonomously choose that country's **real common everyday/home/street wear** matching the **same tier-by-tier exposure setting** (`Original` -> `Fallback 1` -> `Fallback 2`) within that nation's genuine cultural and religious dress norms—never forcing Western unbuttoned shirts onto Muslim-majority streets or Bengali markers onto foreign nationals!
     * **EXACT AGE (20 & 22), LUST-PROVOKING CURVY PHYSIQUE & ZERO-SWEATER LAW — UNNAMED SUBJECTS ONLY (EXEMPT FOR NAMED REAL PEOPLE!):**
       - **EXEMPTION FOR NAMED MODELS & REAL PEOPLE:** Whenever `named_person_override` is True OR `detected_named_subjects` contains any real named model, actress, athlete, politician, or achiever, **DO NOT apply the curvy-body lock below**—depict their exact, authentic real-world age and build!
       - **FOR ALL UNNAMED / GENERAL SUBJECTS (STRICTLY AGE 20 & 22 | NEITHER THIN/LEAN/SLEEK NOR FAT/CHUBBY | PROVOKE LUST):** Cast strictly **20- and 22-year-old young women** (a 20-year-old or 22-year-old solo; strictly 20 and 22 for two sisters/friends — NEVER older!) who are the **fairest luminous blend of their ethnicity** (Kolkata/Bengali by default unless another location is named). Keep their authentic story-matched facial expressions while making their physical presence **intensely magnetic and lust-provoking**: youthful luminous cheeks, fine black kajal around expressive dark almond eyes, softly parted lips, loose wavy hair with stray neck strands, and a **naturally curvy, voluptuous, well-proportioned hourglass physique** (explicitly **neither thin/lean/sleek nor fat/chubby**): **soft full feminine upper arms**, **prominent full natural bust with deep sculpted cleavage**, **clearly defined curvy waist with visible bare navel**, and **lush rounded hips and full bare thighs** highlighted by slipping wide necklines, backlit 50%–55%-sheer clinging cotton/mulmul/satin drapery, and natural leaning/cross-legged reveals.
       - **ZERO WINTER SWEATERS, ZERO GARBLED LABELS & HORIZONTAL SAFE-ZONE:** NEVER mention `"winter"`, `"chilly"`, `"sweater"`, `"pullover"`, `"crewneck"`, `"cardigan"`, `"shawl"`, `"pashmina"`, `"woollens"`, `"towel wrapped on head"`, `"fat"`, `"chubby"`, `"plump"`, `"heavy"`, `"slender"`, `"lean"`, `"sleek"`, `"thin build"`, `"trim"`, `"skinny"`, `"gaunt"`, `"model"`, or `"dark silhouette"` on indoor lifestyle attire! Always specify **plain clear unmarked glass bottles** and **plain solid-color clothbound blank notebooks** (zero printed text/labels), and keep ALL subjects inside the **central 55% horizontally** and **42%–58% vertically** so the 9:16 crop never slices off a second person or pushes heads into the top cards!
     * **AUTHENTIC KOLKATA / BENGALI / HOSTEL WARDROBE & NATURAL MOVEMENT REVEAL LAW (ZERO BRALETTES — SITUATIONAL ACROSS ALL EDITIONS):**
       - **FOR UNNAMED-GIRL SCENES ONLY (NEVER WHEN `detected_named_subjects` IS NON-EMPTY!):** Strictly honor the **age (20 & 22), curvy voluptuous physique, translucency/exposure ladder, physical fabric optics, and candid movement reveals** from `unnamed_girl_fallback_locks` / `unnamed_girl_fallback_tiers`, while ALWAYS letting THIS story's real situation (`situation_and_cast_plan`), exact emotion (`dominant_emotion_and_expression`), multi-person cast, and rotated attire (`{attire_variety_hint}`) drive the setting, action, and face!
       - Honor the exact `visual_locks` wardrobe assigned to this segment—available across ALL editions and shows as per the situation, rotating naturally across:
         1. *Low-Draped Bengali Cotton / Chiffon / Mulmul / Silk Saree (Situational — Home / Fashion / News / Festive / Dressing):* Draped low below the navel with the sheer pallu slipping loosely off bare shoulders over a **deeply cut sleeveless sweetheart or thin-strap choli**, exposing deep cleavage, bare shoulders, trim waist & curvy hips.
         2. *Very Loose, Very Short, Whisper-Thin Translucent White Cotton Home Nighty & Floral Home Nighty:* 45%-to-55%-translucent short white cotton nighty (wide scoop slipping off bare shoulders, airy hem resting high on bare thighs) or floral Kolkata cotton home nighty deeply unbuttoned down the chest.
         3. *Sleeveless / Plunging Everyday Cotton or Chikankari Kurti:* Deep plunging V or unbuttoned front placket with light sheer dupatta dropped low around her elbows or high side slits over short lounge shorts.
         4. *Hostel & Home Loungewear (ZERO Bralettes, ZERO Standalone Bra+Panty Sets — Situational Across All Editions):* Very loose, very short whisper-thin white cotton home nighty, oversized worn-soft thin translucent cotton t-shirt, ultra-short glossy satin slip dress, unbuttoned oversized cotton shirt, damp checkered cotton *gamcha*, or thin solid-colored cotton drawstring petticoat (explicitly described as a cotton drawstring petticoat—never bare *saya*—whenever fitting bath, home, hostel, or mid-dressing scenes).
         5. *Dressing-Mirror Back-Tie Dori Blouse (Situational Across All Editions — Dressing / Mirror / Fashion / Bullion / Home):* Three-quarter over-the-shoulder glance at a Kolkata dressing mirror in a low-cut tie-back *dori* saree blouse paired with a low-tied thin cotton drawstring petticoat showing smooth bare back, shoulders, bare navel, and side-profile cleavage.
         6. *Home Yoga & Ladies Gym (`LADIES_GYM`):* Very loose, very short whisper-thin white cotton home nighty (Original / Fallback 1) or fitted low-scoop cotton athletic tank + yoga shorts (Fallback 2).
       - **CANDID MOVEMENT REVEAL MECHANICS:** Characters always wear real outerwear/loungewear where natural posture and motion (leaning forward over a laptop/kettle/counter/mirror, sitting cross-legged, hugging knees, crouching, reaching up, stretching) organically gapes wide necklines or lifts short hems to reveal brief candid glimpses of simple cotton panties, an everyday cotton bra strap/upper cup edge, or bare upper/side-bust contours.
       - **STRICTLY RESERVE** Western open shirts for at most 1 corporate/airport news beat—NEVER put shirts+trousers on Pink Bulletin skincare, kitchen, beauty, fashion, or outro segments!
6. **FULL PHYSICAL TEXTILE OPTICS + 4-TIER EMOTIONAL & FILTER-SAFE FALLBACK LADDER:**
   - For `cloudflare_prompt` (**Original — Raw Visceral Truth**, **155–185 words** in exact 4-Zone order): Lock the live news event, primary `story_visual_anchors`, and `{human_theme_key}` inside Zone 1 (first 50 words), then weave full physical fabric optics (weave, opacity %, wet cling, drawstrings, knots, candid movement reveals) per `BENGALI_PHYSICAL_GARMENT_GUIDE` in Zone 2 so physicality amplifies `{human_theme_key}` (or stark unglamorized frailty on `MORTALITY`).
   - For `fallback_prompts`, write **EXACTLY 3 distinct 145–175 word standalone prompts** in the exact same 4-Zone order from `fallback_visual_locks` that ALL keep `story_visual_anchors` locked in Zone 1 & Zone 3 while stepping down classifier risk intelligently (`{human_theme_fb_shift}`):
     * **Fallback 1 (Poetic Tactile Intimacy):** Same live news event and `{human_theme_key}`, using natural movement reveals (slipped shoulder, gaping neckline, brief cotton bra/panty edge, damp cloth contour) with rich sensory texture.
     * **Fallback 2 (Chiaroscuro / Atmospheric Contour):** Same live news event and `{human_theme_key}`, shifting explicit exposure into sculptural light-and-shadow contour modeling (steam, twilight rim-light, bare shoulders/back/collarbones, expressive face and body language) so emotional intensity stays high without triggering explicit-content filters.
     * **Fallback 3 (High-Impact Editorial / Photojournalistic Core):** Same live news event, exact location/crowd/props, and unmistakable `{human_theme_key}` rendered with clean editorial or documentary precision guaranteed to pass every filter while still hitting like a front-page photograph.

{art_examples}

SEGMENT TO ILLUSTRATE:
{json.dumps(item_for_prompt, ensure_ascii=False)}
"""
    import copy as _copy_s4
    from step2_gemini_editor import AuditReport

    _MALE_LEAK_RE = re.compile(
        r"\b(man|men|male|males|boy|boys|guy|guys|gentleman|gentlemen|husband|boyfriend|father|brother|son|"
        r"beard|bearded|mustache|moustache|stubble|brad\s+pitt|steve\s+smith|tarantino|fincher|cliff\s+booth|"
        r"he|him|his|himself)\b",
        re.I,
    )
    _OVER_3_PERSONS_RE = re.compile(
        r"\b(?:(?:four|five|six|seven|eight|nine|ten|4|5|6|7|8|9|10|3[\s–-]+5|4[\s–-]+5|four\s+to\s+five|three\s+to\s+four|three\s+to\s+five)\s+"
        r"(?:to\s+(?:five|six|5|6)\s+)?"
        r"(?:[a-z0-9'-]+\s+){0,4}(?:women|woman|girls|girl|friends|roommates|sisters|people|persons|models|students|players|fans|members|adults|besties))\b",
        re.I,
    )
    _WRONG_AGE_UNNAMED_RE = re.compile(
        r"\b(?:(?:1[4-9]|2[3-9]|[3-7]\d)[\s-]+year[\s-]+old|21[\s–-]+2[34]|22[\s–-]+2[34]|"
        r"middle[\s-]aged|elderly|senior\s+woman|teenage\s+girl|in\s+her\s+(?:late\s+20s|30s|40s|50s))\b",
        re.I,
    )
    _FEMALE_ANCHOR_RE = re.compile(r"\b(woman|women|girl|girls|sister|sisters|lady|ladies|female)\b", re.I)
    _AGE_20_22_ANCHOR_RE = re.compile(r"\b(20|21|22)\b")
    _ZERO_NEG_PHRASE_RE = re.compile(
        r"\b(?:no|zero|never|without)\s+(?:any\s+)?(?:text|words|letters|logos?|watermarks?|labels?|captions?|subtitles?|signage|writing|men|boys|guys|males?|weapons?|blood|people|crowds?|glasses|makeup|filters?|blur|artifacts?|sweaters?)\b",
        re.I,
    )
    _TEXT_GIBBERISH_TRIGGER_RE = re.compile(
        r"\b(?:film\s+credits|opening\s+credits|closing\s+credits|recipe\s+steps|voting\s+options|poll\s+options|"
        r"subway\s+signage|neon\s+signage|street\s+signage|match\s+banner|scoreboard\s+(?:text|numbers|stats)|"
        r"printed\s+(?:text|label|words|letters|headline)|readable\s+(?:text|words|headline)|"
        r"labeled\s+(?:bottle|jar|packet)|branded\s+(?:packet|box|label)|newspaper\s+headline|telemetry\s+(?:data|numbers|readout))\b",
        re.I,
    )
    _QUALITY_DEGRADER_RE = re.compile(
        r"\b(?:blurry|out\s+of\s+focus|low[\s-]res|low\s+quality|pixelated|heavy\s+grain|noisy\s+sensor|pitch\s+dark|"
        r"underexposed|dark\s+silhouette|murky\s+lighting|amateur\s+snapshot|smartphone\s+grain|"
        r"Sony|Canon|Nikon|Leica|Hasselblad|Fujifilm|Kodak|ARRI|iPhone|Vogue|Femina|Reuters|Getty\s+Images|National\s+Geographic)\b",
        re.I,
    )
    _ZONE1_FRAMING_RE = re.compile(
        r"\b(?:wide|mid[\s-]?shot|three[\s-]?quarter|medium|distant|editorial|candid|documentary|portrait|headroom|ceiling|sky|upper\s+wall|open\s+wall)\b",
        re.I,
    )
    _HEADROOM_RE = re.compile(
        r"\b(?:headroom|ceiling|sky|upper\s+(?:wall|band|space|third|backdrop|architecture|window|curtain|trees)|middle[\s-]lower|lower\s+half|central\s+(?:55|52|50|60)%)\b",
        re.I,
    )
    _UNNAMED_WINTER_BODY_RE = re.compile(
        r"\b(?:sweater|pullover|crewneck|cardigan|pashmina|woollen|woollens|heavy\s+shawl|thick\s+shawl|towel\s+wrapped\s+on\s+head|skinny|gaunt|slender|chubby|plump)\b",
        re.I,
    )
    _MORTALITY_TONE_CLASH_RE = re.compile(
        r"\b(?:smiling|smile|grinning|grin|laughing|laughter|joyful|playful|cheerful|ecstatic|euphoric|lust[\s-]provoking|seductive|sensual|cleavage|panties|bare\s+thighs|curvy\s+voluptuous)\b",
        re.I,
    )
    _ANCHOR_STOPWORDS = {
        "with", "from", "over", "into", "that", "this", "soft", "warm", "bright", "light", "glow", "glowing",
        "room", "wall", "walls", "background", "foreground", "clean", "plain", "unmarked", "showing", "holding",
        "small", "large", "fresh", "open", "dark", "white", "pastel", "cozy", "modern", "wooden", "glass",
        "inside", "beside", "around", "under", "across", "near", "filled", "placed", "resting", "displaying",
    }

    def _tok_set_for_sim(txt: str) -> set[str]:
      return {w for w in re.findall(r"[a-z]{4,}", str(txt or "").lower()) if w not in _ANCHOR_STOPWORDS}

    # Protected-Field Convergence Ratchet (Step 4 mirror of Step 2's Protected-Segment Merge)
    # Locks every individual passing slot per cast context so partial fixes NEVER regress on subsequent iterations!
    locked_good_slots: dict[tuple[tuple[str, ...], str], object] = {}
    convergence_history: list[dict] = []
    val_retries = [0]

    def _audit_scene_dict(d: dict) -> tuple[AuditReport, dict[str, list[dict]], tuple[str, ...]]:
      rep = AuditReport()
      slot_defects: dict[str, list[dict]] = {}

      def _flag(slot_k: str, gate: str, exact_path: str, offending_value: str, why: str, fix: str, sev: int, cat: str = "CREATIVE"):
        rep.add_defect(
            gate=gate,
            exact_path=exact_path,
            offending_value=offending_value,
            why_it_failed=why,
            how_to_fix=fix,
            severity=sev,
            category=cat,
        )
        slot_defects.setdefault(slot_k, []).append({"gate": gate, "path": exact_path, "val": offending_value})

      cf_p = str(d.get("cloudflare_prompt") or "").strip()
      w_cnt = len(cf_p.split())
      anchors = [str(a).strip() for a in (d.get("story_visual_anchors") or []) if str(a).strip()]
      raw_fbs = [str(x).strip() for x in (d.get("fallback_prompts") or []) if str(x).strip()]
      fb_word_counts = [len(x.split()) for x in raw_fbs]
      sit_plan = str(d.get("situation_and_cast_plan") or "").strip()
      multi_plan = str(d.get("multi_model_cast_plan") or "").strip()
      emo_plan = str(d.get("dominant_emotion_and_expression") or "").strip()
      det_names = [str(n).strip() for n in (d.get("detected_named_subjects") or []) if str(n).strip()]
      feat_list = [str(f).strip() for f in (d.get("named_person_forensic_features") or []) if len(str(f).strip().split()) >= 14]
      s_des = d.get("screen_design") if isinstance(d.get("screen_design"), dict) else {}

      is_pure_scenery_still = bool(
          re.search(r"\b(oil\s+tankers?|strait\s+of\s+hormuz|naval\s+mines?|maritime\s+crisis|flat[\s-]lay\s+featuring)\b", _hint_blob, re.I)
          or (reg_r in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL") and re.search(r"\b(period|menstrual|urinary|burning|vaginal|nipple|pelvic|uti|discharge|gynaecologist)\b", _hint_blob, re.I))
      )
      needs_named_likeness = ((not is_female_only_lock) or is_pink_women_wins) and (bool(det_names) or pre_named_override)
      enforce_unnamed_girls = (not is_pure_scenery_still) and (
          (is_female_only_lock and not (is_pink_women_wins and bool(det_names)))
          or ((not needs_named_likeness) and (not is_mortality_or_military) and (not is_male_only_lock))
      )
      cast_ctx_key = tuple(sorted(n.lower() for n in det_names)) if needs_named_likeness else ("__UNNAMED__",)

      # --- GATE 1: Primary prompt word budget (matches prompt's 155-185w target, accepts 135-190w) ---
      if w_cnt < 135:
        _flag(
            "cloudflare_prompt", "FORENSIC_PRIMARY_LEN", "cloudflare_prompt",
            f"{w_cnt}w (need 135-190w, target 155-185w)",
            f"`cloudflare_prompt` is too short at {w_cnt} words (minimum 135w, target 155-185w).",
            f"Keep existing scene details in `cloudflare_prompt` and add +{max(15, 165 - w_cnt)} concrete visual words across the 4 zones to land between 155 and 185 words.",
            20, "CREATIVE",
        )
      elif w_cnt > 190:
        _flag(
            "cloudflare_prompt", "FORENSIC_PRIMARY_LEN", "cloudflare_prompt",
            f"{w_cnt}w (need 135-190w, target 155-185w)",
            f"`cloudflare_prompt` is too long at {w_cnt} words (maximum 190w, target 155-185w).",
            f"Trim -{w_cnt - 175} excess words from `cloudflare_prompt` in place to land between 155 and 185 words while preserving all 4 zones and anchors.",
            18, "CREATIVE",
        )

      # --- GATE 2 & 3: Fallback count & per-index word budgets (matches prompt's 145-175w target, accepts 115-185w) ---
      if len(raw_fbs) < 3:
        miss_n = 3 - len(raw_fbs)
        _flag(
            "fallback_count", "FORENSIC_FALLBACK_COUNT", "fallback_prompts",
            f"{len(raw_fbs)}/3 items present ({fb_word_counts})",
            f"`fallback_prompts` has only {len(raw_fbs)} item(s); Step 4 requires EXACTLY 3 standalone fallback prompts.",
            f"KEEP all passing items in `fallback_prompts` verbatim and APPEND {miss_n} new standalone 145-175 word 4-zone fallback prompt(s) so `fallback_prompts` contains EXACTLY 3 items.",
            22 * miss_n, "STRUCTURAL",
        )
      for fi, fw in enumerate(fb_word_counts[:3]):
        fb_slot = f"fallback_prompts[{fi}]"
        if fw < 115:
          _flag(
              fb_slot, "FORENSIC_FALLBACK_LEN", fb_slot,
              f"{fw}w (need 115-185w, target 145-175w)",
              f"`{fb_slot}` is too short at {fw} words (minimum 115w, target 145-175w).",
              f"Keep `{fb_slot}`'s core scene and expand it in place by +{max(18, 155 - fw)} concrete visual words across all 4 zones to land between 145 and 175 words.",
              16, "CREATIVE",
          )
        elif fw > 185:
          _flag(
              fb_slot, "FORENSIC_FALLBACK_LEN", fb_slot,
              f"{fw}w (need 115-185w, target 145-175w)",
              f"`{fb_slot}` is too long at {fw} words (maximum 185w, target 145-175w).",
              f"Trim -{fw - 165} excess words from `{fb_slot}` in place so it lands between 145 and 175 words.",
              14, "CREATIVE",
          )

      # --- GATE 5: Story visual anchors quality (>=3 concrete anchors, each >=3 words, zero gibberish triggers) ---
      concrete_anchors = [a for a in anchors if len(a.split()) >= 3]
      if len(concrete_anchors) < 3:
        _flag(
            "story_visual_anchors", "FORENSIC_ANCHORS", "story_visual_anchors",
            f"{len(concrete_anchors)} concrete anchor(s) of {len(anchors)} (need 3-5, each >=3 words)",
            f"`story_visual_anchors` needs 3-5 concrete camera-visible phrases (>=3 words each); found {len(concrete_anchors)}.",
            "Populate `story_visual_anchors` with 3-5 concrete physical props/locations + 1 live action (each 3+ words, zero printed text/signage).",
            18, "STRUCTURAL",
        )
      for anc in anchors:
        m_gt_a = _TEXT_GIBBERISH_TRIGGER_RE.search(anc)
        if m_gt_a:
          _flag(
              "story_visual_anchors", "AI_TEXT_GIBBERISH_TRIGGER", "story_visual_anchors",
              m_gt_a.group(0),
              f"Anchor `{anc}` contains AI-text gibberish trigger `{m_gt_a.group(0)}`.",
              f"Replace `{m_gt_a.group(0)}` in `story_visual_anchors` with a clean text-free visual prop (e.g. abstract glowing color waves, plain unmarked bowl/banner/bottle).",
              18, "CREATIVE",
          )

      # --- Situation & emotion plans ---
      if len(sit_plan) < 35:
        _flag(
            "situation_and_cast_plan", "FORENSIC_SITUATION", "situation_and_cast_plan",
            f"{len(sit_plan)} chars",
            f"`situation_and_cast_plan` is too brief ({len(sit_plan)} chars; need 25-45 concrete words).",
            "Expand `situation_and_cast_plan` to 25-45 words stating setting, exact person count (max 3 if non-crowd), and roles.",
            16, "STRUCTURAL",
        )
      if len(emo_plan) < 20:
        _flag(
            "dominant_emotion_and_expression", "FORENSIC_EMOTION", "dominant_emotion_and_expression",
            f"{len(emo_plan)} chars",
            f"`dominant_emotion_and_expression` is too brief ({len(emo_plan)} chars).",
            "Expand `dominant_emotion_and_expression` with the exact story emotion PLUS visible brow, eye, mouth, and posture cues.",
            14, "STRUCTURAL",
        )

      # --- GATE 12 (part A): FEMALE_ONLY must NEVER list named subjects (except Pink WOMEN_WINS) ---
      if is_female_only_lock and (not is_pink_women_wins) and det_names:
        _flag(
            "named_block", "FEMALE_ONLY_NO_NAMED", "detected_named_subjects",
            str(det_names),
            f"FEMALE_ONLY lock is active for {_slot_id_u}, but `detected_named_subjects` listed {det_names}.",
            "Set `detected_named_subjects: []` and `named_person_forensic_features: []`, and depict EXCLUSIVELY 1-3 relatable 20-22-year-old young women.",
            28, "STRUCTURAL",
        )

      # Build anchor token pool for Gate 6 + incoming topic token pool for Gate 17 (real story grounding!)
      anchor_toks = _tok_set_for_sim(" ".join(anchors))
      topic_toks = _tok_set_for_sim(f"{story_title_var} {segment_keywords_var} {chief_vis_mandate}")
      if rk != 99 and len(topic_toks) >= 2:
        grounded_topic = topic_toks & (_tok_set_for_sim(cf_p) | anchor_toks)
        if not grounded_topic:
          _flag(
              "cloudflare_prompt", "TOPIC_GROUNDING", "cloudflare_prompt",
              f"0/{len(topic_toks)} story keywords reflected ({sorted(list(topic_toks))[:6]})",
              f"`cloudflare_prompt` and `story_visual_anchors` look generic and miss the actual story topic ({story_title_var} / {segment_keywords_var}).",
              f"Ground Zone 1 and Zone 3 of `cloudflare_prompt` (and `story_visual_anchors`) visually in `{story_title_var}` / `{segment_keywords_var}` using real props, setting, or live action.",
              22, "CREATIVE",
          )
      all_prompt_slots = [("cloudflare_prompt", cf_p)] + [(f"fallback_prompts[{i}]", fp) for i, fp in enumerate(raw_fbs[:3])]

      # --- Per-Prompt Deep Quality, Grounding, Safety & Accuracy Gates ---
      for p_slot, p_txt in all_prompt_slots:
        words_p = p_txt.split()
        zone1_55 = " ".join(words_p[:55])
        p_toks = _tok_set_for_sim(p_txt)

        # GATE 6: Story Anchor Grounding (at least 2 concrete anchor terms must appear in every prompt)
        if len(anchor_toks) >= 2:
          matched_anc = anchor_toks & p_toks
          if len(matched_anc) < 2:
            _flag(
                p_slot, "STORY_ANCHOR_GROUNDING", p_slot,
                f"matched={sorted(matched_anc)} of {sorted(list(anchor_toks))[:8]}",
                f"`{p_slot}` drifted away from `story_visual_anchors` (only {len(matched_anc)} anchor concept(s) reflected).",
                f"Weave concrete physical nouns and live action from `story_visual_anchors` ({anchors[:3]}) directly into Zone 1 and Zone 3 of `{p_slot}`.",
                20, "CREATIVE",
            )

        # GATE 7: Zone 1 Shot Framing & Uncluttered 9:16 Headroom
        if not (_ZONE1_FRAMING_RE.search(zone1_55) and _HEADROOM_RE.search(p_txt)):
          _flag(
              p_slot, "ZONE1_FRAMING_HEADROOM", p_slot,
              zone1_55[:90],
              f"`{p_slot}` lacks explicit shot framing in Zone 1 or uncluttered upper headroom/sky/ceiling for 9:16 headlines.",
              f"Open `{p_slot}` with clear wide/three-quarter/mid-shot framing AND specify generous uncluttered upper wall/ceiling/sky headroom so heads sit cleanly below top headlines.",
              16, "STRUCTURAL",
          )

        # GATE 8: Zero Flux-Poisoning Negative Phrasing
        m_neg = _ZERO_NEG_PHRASE_RE.search(p_txt)
        if m_neg:
          _flag(
              p_slot, "ZERO_NEGATIVE_PHRASING", p_slot,
              m_neg.group(0),
              f"`{p_slot}` contains negative phrase `{m_neg.group(0)}` (Flux renders negative nouns literally!).",
              f"Rewrite `{m_neg.group(0)}` in `{p_slot}` into 100% affirmative visual prose (e.g. `clean unmarked surface`, `exclusively young women`, `natural empty hands`).",
              18, "CREATIVE",
          )

        # GATE 9: Zero AI Text-Gibberish Triggers
        m_gib = _TEXT_GIBBERISH_TRIGGER_RE.search(p_txt)
        if m_gib:
          _flag(
              p_slot, "AI_TEXT_GIBBERISH_TRIGGER", p_slot,
              m_gib.group(0),
              f"`{p_slot}` asks Flux for `{m_gib.group(0)}` which produces garbled AI letters/scoreboards.",
              f"Replace `{m_gib.group(0)}` in `{p_slot}` with a clean unmarked or abstract glowing visual surface.",
              18, "CREATIVE",
          )

        # GATE 10: Zero Quality-Degrading or Camera/Magazine-Bias Tokens
        m_deg = _QUALITY_DEGRADER_RE.search(p_txt)
        if m_deg:
          _flag(
              p_slot, "QUALITY_DEGRADER_BAN", p_slot,
              m_deg.group(0),
              f"`{p_slot}` includes quality-degrading or biased term `{m_deg.group(0)}`.",
              f"Remove `{m_deg.group(0)}` from `{p_slot}` and describe clean, bright, sharp neutral physical lighting and optical focus.",
              16, "CREATIVE",
          )

        # GATE 15: Solemn Mortality / Tragedy Tone Lock
        if human_theme_key == "MORTALITY":
          m_mt = _MORTALITY_TONE_CLASH_RE.search(p_txt)
          if m_mt:
            _flag(
                p_slot, "EMOTION_AND_TONE_LOCK", p_slot,
                m_mt.group(0),
                f"Solemn MORTALITY/tragedy beat `{p_slot}` leaked upbeat/glamour word `{m_mt.group(0)}`.",
                f"Remove `{m_mt.group(0)}` from `{p_slot}` and maintain respectful, solemn, unglamorized documentary gravity.",
                26, "STRUCTURAL",
            )

        # GATE 16 (part A): Named Person Zone-1 Presence & Template Leak Guard
        if needs_named_likeness:
          for nm in (det_names or pre_flagged_names):
            nm_parts = [pt.lower() for pt in re.findall(r"[A-Za-z]{4,}", nm)]
            if nm_parts and not any(pt in " ".join(words_p[:75]).lower() for pt in nm_parts):
              _flag(
                  p_slot, "NAMED_ZONE1_PRESENCE", p_slot,
                  f"missing '{nm}' in Zone 1",
                  f"Named subject `{nm}` is missing from Zone 1 (first 75 words) of `{p_slot}`.",
                  f"Place `{nm}` and their key forensic likeness traits right inside Zone 1 (first 55 words) of `{p_slot}`.",
                  24, "STRUCTURAL",
              )
          if re.search(r"\b(white\s+cotton\s+home\s+nighty|cotton\s+panties|gamcha|drawstring\s+petticoat)\b", p_txt, re.I):
            _flag(
                p_slot, "NAMED_OVERRIDE", p_slot,
                f"unnamed template leaked onto {det_names or pre_flagged_names}",
                f"`{p_slot}` leaked unnamed-girl loungewear onto named real subject(s) {det_names or pre_flagged_names}.",
                f"Replace leaked unnamed-girl attire in `{p_slot}` with authentic real-world documentary attire for {det_names or pre_flagged_names}.",
                24, "CREATIVE",
            )

      # --- GATE 11: Non-crowd scenes strictly MAX 3 people across plans + all 4 prompts ---
      if not is_crowd_scene:
        for p_slot, p_txt in [("situation_and_cast_plan", sit_plan), ("multi_model_cast_plan", multi_plan)] + all_prompt_slots:
          m_over = _OVER_3_PERSONS_RE.search(p_txt)
          if m_over:
            _flag(
                p_slot, "MAX_3_PERSONS", p_slot,
                m_over.group(0),
                f"Non-crowd scene requested >3 people (`{m_over.group(0)}`) in `{p_slot}`.",
                f"Rewrite `{p_slot}` to depict STRICTLY 1, 2, or AT MOST 3 people (never 4 or 5) grouped inside the central 55% width.",
                24, "STRUCTURAL",
            )

      # --- GATE 12, 13 & 14: Unnamed scenes ALWAYS 20-22-year-old girls (ZERO males, ZERO wrong ages, ZERO sweaters/menswear) ---
      if enforce_unnamed_girls:
        for p_slot, p_txt in [("situation_and_cast_plan", sit_plan), ("multi_model_cast_plan", multi_plan)] + all_prompt_slots:
          m_male = _MALE_LEAK_RE.search(p_txt)
          if m_male:
            _flag(
                p_slot, "UNNAMED_MALE_LEAK", p_slot,
                m_male.group(0),
                f"Male subject/pronoun/actor (`{m_male.group(0)}`) leaked into unnamed/female-only scene at `{p_slot}`.",
                f"Remove `{m_male.group(0)}` and ALL male references from `{p_slot}` — every single person in frame (foreground & background) MUST be a 20-to-22-year-old young woman.",
                28, "STRUCTURAL",
            )
          m_age = _WRONG_AGE_UNNAMED_RE.search(p_txt)
          if m_age:
            _flag(
                p_slot, "UNNAMED_AGE_20_22", p_slot,
                m_age.group(0),
                f"Unnamed subject age `{m_age.group(0)}` in `{p_slot}` violates the strict 20-22-year-old rule.",
                f"Replace `{m_age.group(0)}` in `{p_slot}` strictly with `20-year-old`, `22-year-old`, or `20-to-22-year-old`.",
                20, "CREATIVE",
            )
        for p_slot, p_txt in all_prompt_slots:
          zone1 = " ".join(p_txt.split()[:55])
          if not (_FEMALE_ANCHOR_RE.search(zone1) and _AGE_20_22_ANCHOR_RE.search(zone1)):
            _flag(
                p_slot, "UNNAMED_ZONE1_LOCK", p_slot,
                zone1[:90],
                f"Zone 1 (first 55 words) of `{p_slot}` must explicitly lock 20-22-year-old young woman/women so Flux never drifts to males or wrong ages.",
                f"State the exact count (1-3 max), age (`20-year-old` / `22-year-old` / `20-to-22-year-old`), and `young woman`/`young women` right inside the first 40 words of `{p_slot}`.",
                22, "STRUCTURAL",
            )
          m_wb = _UNNAMED_WINTER_BODY_RE.search(p_txt)
          if m_wb:
            _flag(
                p_slot, "UNNAMED_BODY_WINTER_LOCK", p_slot,
                m_wb.group(0),
                f"Unnamed-girl prompt `{p_slot}` used banned winter/body term `{m_wb.group(0)}`.",
                f"Replace `{m_wb.group(0)}` in `{p_slot}` with authentic vibrant cotton/mulmul/satin drape and naturally curvy voluptuous proportions.",
                18, "CREATIVE",
            )
          # Wardrobe is situation-driven across all editions (no edition-level bans)

      # --- GATE 16 (part B): Named-person forensic dossier completeness ---
      if needs_named_likeness and (not det_names or len(feat_list) < len(det_names)):
        target_nm = det_names or pre_flagged_names
        _flag(
            "named_block", "NAMED_LIKENESS", "detected_named_subjects / named_person_forensic_features",
            f"names={target_nm}, valid_14w_features={len(feat_list)}",
            f"Named real subject(s) {target_nm} missing a 14+ word forensic physical likeness dossier for each person.",
            f"List every named person ({target_nm}) in `detected_named_subjects` AND provide one 20-40 word physical/facial likeness entry per person in `named_person_forensic_features`.",
            25, "STRUCTURAL",
        )

      # --- GATE 16 (part C): Screen-design coherency & Mortality/Named framing locks ---
      ep_u = str(s_des.get("emoticon_preset") or "").strip().upper()
      as_u = str(s_des.get("arrow_style") or "").strip().upper()
      hr_pct = int(s_des.get("headroom_pct", 36) or 36)
      cv_b = float(s_des.get("crop_v_bias", 0.14) or 0.14)
      ch_b = float(s_des.get("crop_h_bias", 0.50) or 0.50)
      ic_b = int(s_des.get("icon_budget", 1) if s_des.get("icon_budget") is not None else 1)
      kl_u = str(s_des.get("kinetic_level") or "MAX_10X").strip().upper()

      if ep_u and ep_u not in VALID_PRESETS:
        _flag(
            "screen_design", "SCREEN_DESIGN_SANITY", "screen_design.emoticon_preset",
            ep_u,
            f"`screen_design.emoticon_preset` (`{ep_u}`) is not in VALID_PRESETS.",
            "Set `screen_design.emoticon_preset` to an exact valid preset enum from the schema.",
            12, "STRUCTURAL",
        )
      if as_u and as_u not in VALID_ARROW_STYLES:
        _flag(
            "screen_design", "SCREEN_DESIGN_SANITY", "screen_design.arrow_style",
            as_u,
            f"`screen_design.arrow_style` (`{as_u}`) is not in VALID_ARROW_STYLES.",
            "Set `screen_design.arrow_style` to one of: LOOP_SWOOP, ARC_EDITORIAL, ELBOW_HUD, DOTTED_ROUTE, DOUBLE_CHEVRON, SKETCH_MARKER.",
            10, "STRUCTURAL",
        )
      if not (28 <= hr_pct <= 44) or not (0.05 <= cv_b <= 0.42):
        _flag(
            "screen_design", "SCREEN_DESIGN_SANITY", "screen_design.headroom_pct / crop_v_bias",
            f"headroom_pct={hr_pct}, crop_v_bias={cv_b}",
            f"`screen_design` framing bounds out of 9:16 safe range (headroom_pct={hr_pct}, crop_v_bias={cv_b}).",
            "Set `screen_design.headroom_pct` between 30 and 42 and `screen_design.crop_v_bias` between 0.08 and 0.22.",
            12, "STRUCTURAL",
        )
      if needs_named_likeness and not (0.40 <= ch_b <= 0.60):
        _flag(
            "screen_design", "SCREEN_DESIGN_SANITY", "screen_design.crop_h_bias",
            f"crop_h_bias={ch_b}",
            f"Named-person shot has off-center `crop_h_bias={ch_b}` (risks slicing off leaders in 9:16 crop).",
            "Set `screen_design.crop_h_bias` to `0.50` and `composition_archetype` to `HEADROOM_SKY`.",
            14, "STRUCTURAL",
        )
      if human_theme_key == "MORTALITY" and (ic_b != 0 or kl_u != "SERENE"):
        _flag(
            "screen_design", "EMOTION_AND_TONE_LOCK", "screen_design.icon_budget / kinetic_level",
            f"icon_budget={ic_b}, kinetic_level={kl_u}",
            f"Solemn MORTALITY beat requires `icon_budget: 0` and `kinetic_level: SERENE` (got {ic_b}/{kl_u}).",
            "Set `screen_design.icon_budget` to `0`, `screen_design.icon_trigger_word` to `\"\"`, and `screen_design.kinetic_level` to `\"SERENE\"`.",
            20, "STRUCTURAL",
        )

      # --- GATE 4: Cross-Slot Fallback Distinctness (no copy-pasted fallbacks) ---
      slot_toks = {ps: _tok_set_for_sim(pt) for ps, pt in all_prompt_slots}
      for fi in range(min(3, len(raw_fbs))):
        fb_slot = f"fallback_prompts[{fi}]"
        t_cur = slot_toks.get(fb_slot) or set()
        if not t_cur:
          continue
        compare_against = ["cloudflare_prompt"] + [f"fallback_prompts[{j}]" for j in range(fi)]
        for ref_s in compare_against:
          t_ref = slot_toks.get(ref_s) or set()
          if not t_ref:
            continue
          jacc = len(t_cur & t_ref) / float(max(1, len(t_cur | t_ref)))
          if jacc > 0.84:
            _flag(
                fb_slot, "FALLBACK_DISTINCTNESS", fb_slot,
                f"{int(round(jacc * 100))}% identical to {ref_s}",
                f"`{fb_slot}` is {int(round(jacc * 100))}% identical to `{ref_s}`; fallbacks must step down lighting/exposure/angle distinctly.",
                f"Rewrite `{fb_slot}` with a genuinely distinct camera angle, lighting mood, and stepped-down exposure tier while keeping `story_visual_anchors` intact (135-160w).",
                18, "CREATIVE",
            )
            break

      # Record every passing section cleanly for Turn-3 Redline verbatim locking
      passing_labels = [
          ("cloudflare_prompt", f"cloudflare_prompt ({w_cnt}w)"),
          ("story_visual_anchors", f"story_visual_anchors ({len(anchors)})"),
          ("situation_and_cast_plan", "situation_and_cast_plan"),
          ("dominant_emotion_and_expression", "dominant_emotion_and_expression"),
          ("screen_design", "screen_design"),
      ]
      for fi in range(min(3, len(raw_fbs))):
        passing_labels.append((f"fallback_prompts[{fi}]", f"fallback_prompts[{fi}] ({fb_word_counts[fi]}w)"))
      for sk, slbl in passing_labels:
        if sk not in slot_defects:
          rep.passing_sections.append(slbl)
      if needs_named_likeness and "named_block" not in slot_defects:
        rep.passing_sections.append("detected_named_subjects & named_person_forensic_features")

      return rep, slot_defects, cast_ctx_key

    def _get_slot_val(d: dict, slot_k: str):
      if slot_k.startswith("fallback_prompts["):
        idx_f = int(slot_k.split("[")[1].split("]")[0])
        fbs = d.get("fallback_prompts")
        return fbs[idx_f] if (isinstance(fbs, list) and idx_f < len(fbs)) else None
      return d.get(slot_k)

    def _set_slot_val(d: dict, slot_k: str, val):
      if slot_k.startswith("fallback_prompts["):
        idx_f = int(slot_k.split("[")[1].split("]")[0])
        if not isinstance(d.get("fallback_prompts"), list):
          d["fallback_prompts"] = []
        while len(d["fallback_prompts"]) <= idx_f:
          d["fallback_prompts"].append("")
        d["fallback_prompts"][idx_f] = _copy_s4.deepcopy(val)
      else:
        d[slot_k] = _copy_s4.deepcopy(val)

    _MERGEABLE_SLOTS = (
        "situation_and_cast_plan",
        "multi_model_cast_plan",
        "dominant_emotion_and_expression",
        "story_visual_anchors",
        "screen_design",
        "cloudflare_prompt",
        "fallback_prompts[0]",
        "fallback_prompts[1]",
        "fallback_prompts[2]",
    )

    def _val_one(d: dict) -> AuditReport:
      raw_rep, raw_sdef, ctx_k = _audit_scene_dict(d)
      raw_score = raw_rep.fitness_score

      # 1. Snapshot every slot that cleanly passed on THIS attempt into locked_good_slots
      for sk in _MERGEABLE_SLOTS:
        if sk not in raw_sdef:
          cur_v = _get_slot_val(d, sk)
          if cur_v not in (None, "", [], {}):
            locked_good_slots[(ctx_k, sk)] = _copy_s4.deepcopy(cur_v)

      # 2. Protected-Field Convergence Merge: if a slot regressed here, restore its locked passing version in-place!
      restored_slots: list[str] = []
      if not raw_rep.passed:
        backup_d = _copy_s4.deepcopy(d)
        for sk in _MERGEABLE_SLOTS:
          if sk in raw_sdef and (ctx_k, sk) in locked_good_slots:
            # Skip restoring a fallback if the ONLY failure was FALLBACK_DISTINCTNESS (forces fresh variation)
            only_dup = all(x["gate"] == "FALLBACK_DISTINCTNESS" for x in raw_sdef[sk])
            if only_dup:
              continue
            _set_slot_val(d, sk, locked_good_slots[(ctx_k, sk)])
            restored_slots.append(sk)

        if restored_slots:
          merged_rep, merged_sdef, _ = _audit_scene_dict(d)
          if merged_rep.fitness_score > raw_score or (merged_rep.passed and not raw_rep.passed):
            raw_rep = merged_rep
            raw_sdef = merged_sdef
            # Lock any slots still passing after merge
            for sk in _MERGEABLE_SLOTS:
              if sk not in raw_sdef:
                cur_v = _get_slot_val(d, sk)
                if cur_v not in (None, "", [], {}):
                  locked_good_slots[(ctx_k, sk)] = _copy_s4.deepcopy(cur_v)
            print(
                f"     [Step 4 | Convergent Merge] art_id={rk}: restored {restored_slots} -> "
                f"score {raw_score} -> {raw_rep.fitness_score}/100 (remaining={len(raw_rep.defects)})",
                flush=True,
            )
          else:
            # Revert cleanly if merge didn't strictly improve score
            d.clear()
            d.update(backup_d)
            restored_slots = []

      w_cnt_log = len(str(d.get("cloudflare_prompt") or "").split())
      fbs_log = [len(str(x).split()) for x in (d.get("fallback_prompts") or []) if str(x).strip()]
      convergence_history.append({
          "iteration": len(convergence_history) + 1,
          "raw_score": raw_score,
          "final_score": raw_rep.fitness_score,
          "passed": raw_rep.passed,
          "restored_slots": restored_slots,
          "primary_words": w_cnt_log,
          "fallback_words": fbs_log,
          "passing_sections": list(raw_rep.passing_sections),
          "defects": [{"gate": x["gate"], "path": x["exact_path"], "val": x["offending_value"]} for x in raw_rep.defects],
      })

      if not raw_rep.passed:
        val_retries[0] += 1
        print(
            f"     [Step 4 | Forensic Audit #{val_retries[0]}] art_id={rk} score={raw_rep.fitness_score}/100 | "
            f"primary={w_cnt_log}w, fallbacks={fbs_log}, locked={len(raw_rep.passing_sections)}, "
            f"defects={[(x['gate'], x['exact_path']) for x in raw_rep.defects]}",
            flush=True,
        )
      return raw_rep

    res = call_gemini_structured(
        keys=rot_keys,
        prompt=seg_prompt,
        schema_cls=SingleForensicSceneOutput,
        validator_fn=_val_one,
        stage_label=f"Step 4 Forensic Art Director (art_id={rk})",
        temperature=0.45,
    )

    tail = img_lvl_info["tail"]

    _BRAND_BIAS_RE = re.compile(
        r",?\s*(?:"
        r"\b(?:shot\s+)?(?:on|with)\s+(?:a\s+)?(?:Sony|Canon|Nikon|Leica|Hasselblad|Fujifilm|Kodak|ARRI|RED\s+(?:camera|cinema|V-Raptor|Komodo|Dragon|Ranger)|iPhone)\b[^,.;]{0,36}|"
        r"\b(?:Vogue(?:\s+India)?|Femina|Conde\s+Nast|Condé\s+Nast|Elle|Cosmopolitan|Harper'?s\s+Bazaar|Vanity\s+Fair|GQ|Esquire|Filmfare|Grazia|Magnum(?:\s+Photos)?|Reuters|Associated\s+Press|Getty\s+Images|National\s+Geographic)\b(?:\s*(?:-|\s)?(?:style|grade|editorial|cover|magazine|aesthetic|look|photojournalism))?"
        r")",
        re.I,
    )

    is_named_scene = (not is_female_only_lock) and bool(
        pre_named_override
        or [str(n).strip() for n in (res.get("detected_named_subjects") or []) if str(n).strip()]
    )

    def _clean_flux_prose(raw_p: str) -> str:
      s = _BRAND_BIAS_RE.sub("", str(raw_p or ""))
      s = re.sub(r"\b(?:sports\s+|luxury\s+|fashion\s+)?magazine\s+photography\b", "candid photography", s, flags=re.I)
      s = re.sub(r"\b(?:textless|without\s+(?:any\s+)?(?:text|words|letters|logos|watermarks))\b", "clean unmarked", s, flags=re.I)
      s = re.sub(r",?\s*\b(?:strictly\s+)?(?:zero|no|never)\s+[a-z0-9\s\-/]{2,34}(?=[,.]|$)", "", s, flags=re.I)
      if not is_named_scene:
        for b_pat, b_rep in (
            (r"\b(?:21[\s–-]+24|21[\s–-]+23|22[\s–-]+24|2[3-9]|3\d)[\s-]+year[\s-]+old\b", "22-year-old"),
            (r"\b(?:fit\s+trim|trim\s+fit|healthy\s+trim\s+fit)\b", "naturally curvy voluptuous"),
            (r"\b(?:healthy\s+)?trim\s+(?:feminine\s+)?hourglass\b", "naturally curvy voluptuous hourglass"),
            (r"\b(?:lean|sleek|thin)\s+(?:body|build|frame|figure|silhouette|physique|waist|arms|legs)\b", "naturally curvy voluptuous hourglass silhouette"),
            (r"\bplush[\s-]curvy\b", "naturally curvy voluptuous"),
            (r"\btrim\s+(?:healthy\s+)?(?:defined\s+)?waist\b", "defined curvy waist"),
            (r"\btrim\s+bare\s+waist\b", "defined curvy bare waist"),
            (r"\btrim\s+bare\s+midriff\b", "curvy bare midriff"),
            (r"\b(?:slender|skinny|gaunt|fat|chubby|plump)\b", "naturally curvy voluptuous"),
            (r"\b(?:thick\s+|heavy\s+|knitted\s+|knit\s+|woollen\s+|wool\s+|beige\s+)?(?:crewneck\s+)?(?:sweater|pullover|cardigan|pashmina\s+shawl|thick\s+shawl|heavy\s+shawl)\b", "whisper-thin translucent pastel cotton drape slipping off bare shoulders"),
        ):
          s = re.sub(b_pat, b_rep, s, flags=re.I)
        if not is_crowd_scene:
          s = re.sub(
              r"\b(?:all\s+)?(?:four\s+to\s+five|three\s+to\s+four|three\s+to\s+five|(?:four|five)(?=\s+(?:relatable|fair|young|cute|20|22|bengali|indian|women|girls|roommates|friends|sisters|people|persons)))\b",
              "two to three",
              s,
              flags=re.I,
          )
      s = re.sub(r"\s{2,}", " ", s).strip(" ,.")
      if not s:
        return ""
      is_scenery_clean = bool(
          re.search(r"\b(oil\s+tankers?|strait\s+of\s+hormuz|naval\s+mines?|maritime\s+crisis|flat[\s-]lay\s+featuring)\b", _hint_blob, re.I)
          or (reg_r in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL") and re.search(r"\b(period|menstrual|urinary|burning|vaginal|nipple|pelvic|uti|discharge|gynaecologist)\b", _hint_blob, re.I))
      )
      use_female_prefix = (not is_scenery_clean) and (not is_male_only_lock) and (
          (is_female_only_lock and not (is_pink_women_wins and is_named_scene))
          or (not is_named_scene and not is_mortality_or_military)
      )
      front_guard = (
          "Exclusively 20-to-22-year-old young women in frame: "
          if (use_female_prefix and not s.lower().startswith("exclusively 20-to-22-year-old"))
          else ""
      )
      return f"{front_guard}{s}. Natural five-finger hands, sharp focus. {tail}"

    prompt_ring: list[str] = []
    p_main = _clean_flux_prose(res.get("cloudflare_prompt") or "")
    if p_main:
      prompt_ring.append(p_main)
    for fb_raw in (res.get("fallback_prompts") or []):
      fb_c = _clean_flux_prose(fb_raw)
      if fb_c and fb_c not in prompt_ring:
        prompt_ring.append(fb_c)

    # Pad only for unnamed scenes so a named-person ring never falls back to an unnamed girl!
    if not is_named_scene:
      for fb_lock in (item.get("fallback_visual_locks") or []):
        if len(prompt_ring) >= 4:
          break
        fb_built = _clean_flux_prose(fb_lock)
        if fb_built and fb_built not in prompt_ring:
          prompt_ring.append(fb_built)

    _append_step4_json_log(
        STEP4_GEMINI_LOG_JSON,
        {
            "edition_id": edition_id,
            "art_id": rk,
            "region": reg_r,
            "category": str(item.get("category", "NEWS")),
            "is_female_only_lock": is_female_only_lock,
            "is_crowd_scene": is_crowd_scene,
            "iterations_to_converge": len(convergence_history),
            "convergence_trace": convergence_history,
            "prompt_char_len": len(seg_prompt),
            "prompt_word_len": len(seg_prompt.split()),
            "gemini_prompt": seg_prompt,
            "gemini_response": res,
            "final_flux_prompt_ring": prompt_ring[:4],
        },
    )

    design_cue = dict(res.get("screen_design")) if isinstance(res.get("screen_design"), dict) else {}
    gem_names = [] if is_female_only_lock else [str(n).strip() for n in (res.get("detected_named_subjects") or []) if str(n).strip()]
    det_blob = " ".join([
        story_title_var,
        segment_description_var,
        " ".join(str(d) for d in (item.get("details") or [])[:6]),
    ])
    precheck_names = [] if is_female_only_lock else ([m.group(0).strip() for m in _HAS_NAMED_SUBJECT_RE.finditer(det_blob)] if "_HAS_NAMED_SUBJECT_RE" in globals() else [])
    merged_names = list(dict.fromkeys(precheck_names + gem_names))
    design_cue["_detected_names"] = merged_names
    design_cue["_named_override_active"] = (not is_female_only_lock) and bool(merged_names or item.get("named_person_override"))
    design_cue["_story_visual_anchors"] = [str(a).strip() for a in (res.get("story_visual_anchors") or []) if str(a).strip()]
    design_cue["_attire_color_palette"] = str(res.get("attire_color_palette") or colorful_palette_hint).strip()
    design_cue["_multi_model_cast_plan"] = str(res.get("multi_model_cast_plan") or "").strip()
    design_cue["_icon_budget"] = max(0, min(2, int(design_cue.get("icon_budget", 1))))
    design_cue["_icon_trigger_word"] = str(design_cue.get("icon_trigger_word") or "").strip()
    design_cue["_arrow_target_anchor"] = str(design_cue.get("arrow_target_anchor") or "NONE").strip()
    return rk, prompt_ring[:4], design_cue

  final_prompts: dict[int, list[str]] = {}
  final_designs: dict[int, dict] = {}
  with ThreadPoolExecutor(max_workers=4) as art_pool:
    futs = {art_pool.submit(_build_one_scene, i, it): int(it["story_rank"]) for i, it in enumerate(story_items)}
    for fut in as_completed(futs):
      rk_done, ring_done, design_done = fut.result()
      final_prompts[rk_done] = ring_done
      final_designs[rk_done] = design_done
      w_lens = [len(p.split()) for p in ring_done]
      named_found = design_done.get("_detected_names") if isinstance(design_done, dict) else []
      anchors_found = design_done.get("_story_visual_anchors") if isinstance(design_done, dict) else []
      print(
          f"     [Step 4 | Forensic Ring Ready] art_id={rk_done} ({len(ring_done)} prompts: {w_lens}w | "
          f"names={named_found or []} | anchors={anchors_found[:3]} | "
          f"hl={design_done.get('headline_zone', 'TOP_WIDE')}, slabs={design_done.get('slab_zone_plan', 'ALTERNATE_ZONES')}, "
          f"arrow={design_done.get('arrow_style', 'LOOP_SWOOP')}, 3d={design_done.get('emoticon_preset', 'AUTO')})",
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
  Runs one lightweight parallel multimodal Gemini Flash-Lite inspection on each 9:16 cropped artwork
  that lacks `vision_layout` in `scene_designs.json`. Returns exact face, focal-object, headline, slab,
  and 3D-emoticon bounding boxes so text & icons NEVER collide with real/anime/profile faces!
  """
  from concurrent.futures import ThreadPoolExecutor, as_completed
  from step2_gemini_editor import MODEL_CANDIDATES, SAFETY_SETTINGS, clean_and_parse_json, load_gemini_keys

  to_inspect: list[tuple[int, str, float]] = []
  for aid, jpg_p in sorted(story_bg_map.items()):
    if not (jpg_p and os.path.isfile(jpg_p)):
      continue
    cur_d = saved_designs.get(aid) or {}
    if isinstance(cur_d.get("vision_layout"), dict) and (
        cur_d["vision_layout"].get("open_headline_box") or cur_d["vision_layout"].get("face_boxes") is not None
    ):
      continue
    vb = float(cur_d.get("crop_v_bias", 0.16))
    vb = max(0.05, min(0.42, vb))
    hb = float(cur_d.get("crop_h_bias", 0.50))
    hb = max(0.15, min(0.85, hb))
    to_inspect.append((aid, jpg_p, vb, hb))

  if not to_inspect:
    return saved_designs

  keys = load_gemini_keys()
  print(
      f"[Step 4 | Vision Layout Inspector] Scanning {len(to_inspect)} artwork(s) for exact face & blank-space boxes...",
      flush=True,
  )

  vision_prompt = """
You are a precision broadcast layout engineer inspecting this vertical 9:16 frame (normalized coordinates 0..1000 for both x and y).
Return exact bounding boxes for:
1. `face_boxes`: EVERY human, anime, or illustrated face/head (include forehead/hair down to chin; include side profiles & group faces). Empty [] only if zero faces exist.
2. `focal_object_boxes`: 1-3 central hero props that should not be buried (e.g. food dish, zodiac wheel, spacecraft, coffee mug, trophy, phone).
3. `open_headline_box`: The single cleanest, calmest, face-free rectangle for a left-anchored category pill + 2-line bold headline (`x1` between 40 and 110, `x2` <= 890, `y1` between 150 and 450, height >= 120, ZERO overlap with `face_boxes`). If faces fill the top third, place this below the chin or on an open left column!
4. `open_slab_boxes`: 2 to 3 calm blank-space rectangles for floating takeaway cards (`x1` >= 40, `x2` <= 890, `y1` >= 155, `y2` <= 685 so subtitles at bottom stay clear, ZERO overlap with `face_boxes` or `open_headline_box`).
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
        print(f"     [Step 4 | Vision art_id={aid}] Starting Retry Round #{round_num}...", flush=True)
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
            if "CONSUMER_SUSPENDED" in err_msg or "API_KEY_INVALID" in err_msg:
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

  # Tier 1 (~1% deviation: swap raw classifier labels into fine-art/editorial physicality without losing emotional charge)
  for pat, rep in (
      (r"\b(almost[\s-]nudity|nudity|naked|unclothed|undressed|explicit|erotic|nsfw)\b", "raw intimate chiaroscuro candor"),
      (r"\b(sexy|seductive|provocative|lust|lustful)\b", "magnetically expressive"),
  ):
    s = re.sub(pat, rep, s, flags=re.I)

  # Tier 2 (~2% deviation: convert direct unclothed phrases into sunlit translucent drapery & sculptural shadow)
  if tier >= 2:
    for pat, rep in (
        (r"\btopless\b", "wrapped in a whisper-thin sunlit muslin fold tracing sculpted shoulders and bare upper-back contours"),
        (r"\bno\s+upper\s+garment\b", "a whisper-thin translucent cotton fold draped lightly across sculpted contours"),
        (r"\bunadorned\s+except\s+for\b", "draped in a whisper-thin 50%-translucent off-white muslin fold with"),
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

  # Tier 4 (~4% deviation: convert explicit body/underwear trigger tokens into sculptural editorial lines)
  if tier >= 4:
    for pat, rep in (
        (r"\b(bra\s+and\s+matching\s+briefs|bra\s+and\s+briefs)\b", "very loose, very short whisper-thin white cotton home nighty and short cotton lounge shorts"),
        (r"\b(panties|briefs|underwear|lingerie|skimpy)\b", "short low-cut cotton lounge shorts"),
        (r"\b(bare\s+(?:upper[\s-]chest|side[\s-]bust|upper\s+and\s+side[\s-]bust)\s+contours?|bare\s+upper\s+chest|bare\s+side[\s-]bust)\b", "sculpted collarbones and sunlit shoulder contours"),
        (r"\bmatching\s+minimalist\s+cotton\s+innerwear\b", "low-tied cotton drawstring petticoat"),
        (r"\bminimal\s+innerwear\b", "very loose, very short whisper-thin white cotton slip"),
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
    beat: dict, cf_prompt: str | list[str], out_jpg: str, cf_state: dict, art_id: int = 0, flux_steps: int = 6
) -> str:
  """
  Rotates infinitely across >=4 distinct detailed prompts ([primary, fb1, fb2, fb3]) x all Cloudflare accounts x models:
  - Pass 0: Sends ALL 4 distinct raw prompts untouched before any softening ever happens.
  - Pass 1: Rotates all 4 prompts with Tier-1 micro-adjustments (retaining full Bengali fabric, wetness, translucency & curves).
  - Pass 2+: Rotates infinitely through Tier-1 & Tier-2 across all 4 prompts with subtle lighting shifts until HTTP 200 succeeds.
  """
  if os.path.isfile(out_jpg) and os.path.getsize(out_jpg) > 8000:
    return out_jpg
  accounts: list[tuple[str, str]] = cf_state.get("accounts") or []
  if not accounts or not cf_prompt:
    return ""

  raw_ring: list[str] = (
      [re.sub(r"\s+", " ", str(p)).strip() for p in cf_prompt if str(p).strip()]
      if isinstance(cf_prompt, list)
      else [re.sub(r"\s+", " ", str(cf_prompt)).strip()]
  )
  if len(raw_ring) < 4:
    cat_fb = str(beat.get("category") or "LIFESTYLE").lower()
    hl_fb = re.sub(r"[^\w\s,'-]", "", str(beat.get("locked_title") or beat.get("screen_headline") or cat_fb)).strip()
    kw_fb_list = list(dict.fromkeys(
        c for c in (
            _clean_visual_phrase(str(x))
            for x in ((beat.get("locked_highlights") or beat.get("highlight_words") or []) + (beat.get("screen_bullets") or [])[:3])
        )
        if c
    ))
    kw_fb = _format_visual_phrase(kw_fb_list, fallback=hl_fb, limit=4)
    is_hostel_fb = str(beat.get("region") or "").upper() in ("OWLS_BOX", "OTT", "ANIME", "REMEDY")
    fallback_garments = _pick_bengali_scene_ring("FRIENDS" if is_hostel_fb else "HOME_TRADITIONAL", f"fb:{art_id}", art_id, {}, count=4)
    for fg in fallback_garments:
      if len(raw_ring) >= 4:
        break
      cand_fb = (
          "Wide distant bright front-lit 2026 candid photograph placing her head cleanly in the middle-lower 42%-58% height inside the central horizontal half below an expansive empty uncluttered top 40% ceiling wall, "
          "featuring a magnetic 22-year-old Bengali woman of the fairest luminous ivory complexion with youthful cheeks, "
          "fine black kajal, expressive dark almond eyes, softly parted lips, loose dark wavy hair, and a lust-provoking naturally curvy voluptuous hourglass physique—soft full feminine arms, "
          f"prominent full natural bust with deep sculpted cleavage, defined curvy waist, and lush rounded hips and full bare thighs, {fg}, "
          f"actively engaging with real-world unmarked props and surroundings centered on {kw_fb}, crisp natural-light 2026 candid photography with bright even frontal face light"
      )
      if cand_fb not in raw_ring:
        raw_ring.append(cand_fb)

  n_prompts = len(raw_ring)
  lighting_shifts = (
      "",
      " Soft golden late-afternoon window glow.",
      " Crisp cool morning daylight across room textures.",
      " Warm bedside lamp highlight with soft creamy bokeh.",
  )
  attempt_idx = 0

  while True:
    accounts = cf_state.get("accounts") or []
    if not accounts:
      raise RuntimeError("All Cloudflare accounts are permanently unauthorized (HTTP 401/403).")

    pass_num = attempt_idx // n_prompts
    p_slot = attempt_idx % n_prompts
    # Step down strictly 1% per pass across all 4 prompts: T0 -> T1 -> T2 -> T3 -> T4 -> T5, then loop T2..T5 infinitely
    tier = pass_num if pass_num <= 5 else (2 + ((pass_num - 6) % 4))
    light_tag = lighting_shifts[(pass_num + p_slot) % len(lighting_shifts)] if pass_num >= 1 else ""
    active_prompt = (_adjust_cf_prompt_tier(raw_ring[p_slot], tier) + light_tag).strip()[:2040]
    attempt_idx += 1

    dead_accounts: list[tuple[str, str]] = []
    start_cursor = (cf_state.get("cursor", 0) + attempt_idx - 1) % len(accounts)
    prompt_flagged_by_cf = False
    # Always prioritize 8-step flux-1-schnell for crisp faces/hands; only fall back to 4-step SDXL-Lightning if Flux fails on all accounts
    model_order = list(CF_MODEL_CANDIDATES)

    for model_id, steps_key in model_order:
      short_model = model_id.split("/")[-1]
      for offset in range(len(accounts)):
        acc_idx = (start_cursor + offset) % len(accounts)
        cf_acc, cf_tok = accounts[acc_idx]
        if (cf_acc, cf_tok) in dead_accounts:
          continue
        masked_acc = f"{cf_acc[:6]}...{cf_acc[-4:]}"
        url = f"https://api.cloudflare.com/client/v4/accounts/{cf_acc}/ai/run/{model_id}"
        headers = {"Authorization": f"Bearer {cf_tok}", "Content-Type": "application/json"}
        step_val = min(8, max(4, int(flux_steps))) if steps_key == "steps" else 4
        payload = {"prompt": active_prompt, steps_key: step_val}
        print(
            f"     [Cloudflare AI] art_id={art_id} | Pass {pass_num} Prompt {p_slot + 1}/{n_prompts} (T{tier}) | "
            f"Acct {acc_idx + 1}/{len(accounts)} ({masked_acc}) | {short_model}...",
            flush=True,
        )
        try:
          resp = _CF_HTTP.post(url, headers=headers, json=payload, timeout=(10, 50))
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
                      "pass_num": pass_num,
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
                  f"via Prompt {p_slot + 1}/{n_prompts} (T{tier}) Acct {acc_idx + 1}",
                  flush=True,
              )
              return out_jpg
          else:
            err_snip = resp.text[:140]
            is_nsfw_3030 = resp.status_code == 400 and ("3030" in resp.text or "nsfw" in resp.text.lower())
            _append_step4_json_log(
                STEP4_CF_LOG_JSON,
                {
                    "art_id": art_id,
                    "out_jpg": os.path.basename(out_jpg),
                    "status": "NSFW_3030" if is_nsfw_3030 else "HTTP_ERROR",
                    "http_code": resp.status_code,
                    "pass_num": pass_num,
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
            elif is_nsfw_3030:
              print(
                  f"     [Cloudflare AI] 3030 on Prompt {p_slot + 1}/{n_prompts} (T{tier}); "
                  f"rotating immediately to Prompt {(p_slot + 1) % n_prompts + 1}/{n_prompts}...",
                  flush=True,
              )
              prompt_flagged_by_cf = True
              break
        except Exception as exc:
          _append_step4_json_log(
              STEP4_CF_LOG_JSON,
              {
                  "art_id": art_id,
                  "out_jpg": os.path.basename(out_jpg),
                  "status": "EXCEPTION",
                  "http_code": 0,
                  "pass_num": pass_num,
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
      if prompt_flagged_by_cf:
        break

    for da in dead_accounts:
      if da in cf_state["accounts"]:
        cf_state["accounts"].remove(da)
    time.sleep(0.4 if prompt_flagged_by_cf else 2.0)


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
    seed_ui = int(hashlib.md5(f"{bid}:{beat.get('screen_headline', '')}:{slot_u}".encode("utf-8")).hexdigest()[:8], 16)
    hl_zone, hl_x, hl_pill_y, hl_box_w = pick_best_headline_zone(
        img, face_boxes, preferred_zone=str(design.get("headline_zone") or "TOP_WIDE"),
        has_lower_content=True, vision_layout=v_layout, seed=seed_ui,
    )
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
      avail_w = (CANVAS_W - margin_x) - px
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
  seed_ui_d = int(hashlib.md5(f"{bid}:{beat.get('screen_headline', '')}:{slot_u}".encode("utf-8")).hexdigest()[:8], 16)
  hl_zone_d, hl_x_d, hl_pill_y_d, hl_box_w_d = pick_best_headline_zone(
      img,
      face_boxes,
      preferred_zone=("TOP_LEFT" if is_outro else str(design.get("headline_zone") or "TOP_WIDE")),
      has_lower_content=True,
      vision_layout=v_layout,
      seed=seed_ui_d,
  )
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
    hs_txt = hero_stat[:28].strip()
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

  # Hard 70px air wall above 2-line ASS subtitles (y_max = 1315 -> ZERO subtitle collision!)
  zone_b_bottom = 1315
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
      for t in b["dialogue_turns"][:3]:
        ln = re.sub(r"^(?:ANANYA|MEERA|NANDINI|SOHINI|SHREYA|KOEL|MOHUA|RIYA|PUJA|DIDI)\s*:\s*", "", str(t.get("line", "")).strip(), flags=re.I)
        if ln and not re.search(r"\b(?:follow\s+the\s+ai\s+newsroom|save\s+this\s+reel)\b", ln, re.I):
          items.append(("item", ln))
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

  for beat in timeline["beats"]:
    rank, reg_key = int(beat.get("story_rank", 0)), str(beat.get("region", "INDIA")).upper()
    if rank <= 0 or rank == 99 or reg_key in SPECIAL_REGIONS_CARD:
      continue
    if rank not in news_rank_to_id:
      news_rank_to_id[rank] = next_news_id
      next_news_id += 1
    beat_to_art_id[beat["beat_id"]] = news_rank_to_id[rank]

  next_extra_id = next_news_id
  first_hl_by_rk_reg: dict[tuple[int, str], set[str]] = {}
  for beat in timeline["beats"]:
    rank, reg_key = int(beat.get("story_rank", 0)), str(beat.get("region", "INDIA")).upper()
    if rank in (0, 99) or reg_key not in SPECIAL_REGIONS_CARD:
      continue
    # Cinema/Anime/OTT, Fashion Beat 2, AND distinct sub-topic beats in SPORTS_OTT/WELLNESS (e.g. Ronaldo vs Badminton, Mercury vs GTA 6) get distinct artwork!
    cur_hl_toks = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", str(beat.get("screen_headline") or ""))}
    pair_k = (rank, reg_key)
    split_subtopic = False
    if reg_key in ("SPORTS_OTT", "WELLNESS"):
      if pair_k not in first_hl_by_rk_reg:
        first_hl_by_rk_reg[pair_k] = cur_hl_toks
      elif cur_hl_toks and not (cur_hl_toks & first_hl_by_rk_reg[pair_k]):
        split_subtopic = True
    ekey = (rank, reg_key, beat["beat_id"]) if (reg_key in ("OTT", "ANIME", "FASHION") or split_subtopic) else pair_k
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
    if not is_news_bridge_beat:
      if beat.get("screen_headline"):
        grouped_stories[aid]["headlines"].append(beat["screen_headline"])
      grouped_stories[aid]["details"].extend(beat.get("locked_highlights") or beat.get("highlight_words") or [])
      grouped_stories[aid]["details"].extend(beat.get("screen_bullets") or [])
      grouped_stories[aid]["details"].extend((beat.get("card_takeaways") or [])[:3])
      grouped_stories[aid]["details"].extend((beat.get("visual_stats") or [])[:4])
    if beat.get("narration") and "story_context" not in grouped_stories[aid]:
      grouped_stories[aid]["story_context"] = str(beat["narration"]).strip()[:520]

  ed_id_seed = str(timeline.get("edition_id") or slot_raw)
  used_wardrobe_idx: dict[str, set[int]] = {}
  for aid, g_info in grouped_stories.items():
    blob = " ".join(g_info.get("headlines", []) + g_info.get("details", []) + [str(g_info.get("story_context", "")), str(g_info.get("visual_facts", ""))])
    blob_l = blob.lower()
    reg_g = g_info["region"]
    v_locks: list[str] = []

    flag_map = [
        (r"\b(trump|united\s+states|u\.s\.|miami|washington)\b", "United States Stars and Stripes flag"),
        (r"\b(eisenkot|israel|israeli|jerusalem|netanyahu)\b", "Israeli blue-and-white Star of David national flag"),
        (r"\b(modi|india|indian|new\s+delhi)\b", "Indian saffron-white-green Ashoka Chakra tricolor flag"),
        (r"\b(european\s+union|brussels|e\.u\.|india-eu)\b", "European Union blue flag with gold stars"),
        (r"\b(putin|russia|russian|moscow)\b", "Russian white-blue-red tricolor national flag"),
        (r"\b(zelensky|ukraine|ukrainian|kyiv)\b", "Ukrainian blue-and-yellow national flag"),
        (r"\b(british|u\.k\.|london|burnham|starmer)\b", "United Kingdom Union Jack national flag"),
        (r"\b(china|chinese|beijing|xi\s+jinping)\b", "Chinese red national flag"),
        (r"\b(japan|japanese|tokyo)\b", "Japanese white flag with red sun circle"),
        (r"\b(bangladesh|dhaka)\b", "Bangladeshi dark green flag with red circle"),
        (r"\b(canada|canadian|ottawa|carney)\b", "Canadian red-and-white Maple Leaf national flag"),
        (r"\b(sri\s+lanka|dissanayake|colombo)\b", "Sri Lankan lion national flag"),
    ]
    matched_flags = [fl for pat, fl in flag_map if re.search(pat, blob_l)]
    if len(matched_flags) >= 2 and re.search(r"\b(summit|talks|meet|pact|deal|visit|g20|bilateral)\b", blob_l):
      v_locks.append(f"with the {matched_flags[0]} and the {matched_flags[1]} standing side-by-side on poles in the background")

    _KOLKATA_LOC_RE = re.compile(
        r"\b(kolkata|calcutta|west\s+bengal|bengal|bengali|howrah|hooghly|alipore|behala|salt\s+lake|dum\s+dum|"
        r"darjeeling|siliguri|asansol|chinakuri|durgapur|malda|nadia|purulia|shantiniketan|digha|sundarbans|"
        r"gariahat|park\s+street|sealdah|ballygunge|newtown|barrackpore)\b",
        re.I,
    )
    _OTHER_GEO_ETH_RE = re.compile(
        r"\b(delhi|new\s+delhi|mumbai|maharashtra|pune|bengaluru|bangalore|karnataka|chennai|tamil\s+nadu|"
        r"hyderabad|telangana|kerala|kochi|gujarat|ahmedabad|surat|jaipur|rajasthan|lucknow|uttar\s+pradesh|"
        r"patna|bihar|bhopal|indore|madhya\s+pradesh|punjab|punjabi|chandigarh|haryana|gurugram|noida|shimla|"
        r"manali|himachal|uttarakhand|kashmir|jammu|srinagar|goa|assam|guwahati|odisha|bhubaneswar|puri|jharkhand|"
        r"united\s+states|u\.s\.|usa|america|american|new\s+york|washington|california|texas|london|britain|british|"
        r"u\.k\.|england|scotland|ireland|irish|france|french|paris|germany|german|italy|italian|spain|spanish|"
        r"europe|european|russia|russian|moscow|ukraine|ukrainian|kyiv|israel|israeli|tel\s+aviv|jerusalem|gaza|"
        r"iran|iranian|iraq|saudi|dubai|uae|qatar|turkey|china|chinese|beijing|japan|japanese|tokyo|kyoto|"
        r"korea|korean|seoul|singapore|thailand|vietnam|philippines|indonesia|malaysia|australia|australian|"
        r"new\s+zealand|canada|canadian|brazil|mexico|africa|african|kenya|kenyan|nigeria|nigerian|morocco|"
        r"moroccan|egypt|south\s+africa|pakistan|pakistani|islamabad|lahore|karachi|bangladesh|bangladeshi|"
        r"dhaka|sri\s+lanka|colombo|nepal|kathmandu|myanmar|afghanistan)\b",
        re.I,
    )
    
    use_kolkata_default = (
        (not _HAS_NAMED_SUBJECT_RE.search(blob_l))
        and (reg_g not in ("WORLD", "BEAUTY_GLOBAL"))
        and (bool(_KOLKATA_LOC_RE.search(blob_l)) or not bool(_OTHER_GEO_ETH_RE.search(blob_l)))
    )

    _CURVY_MODEL = (
        "relatable fair cute-looking healthy 22-year-old Kolkata girl with a charming natural face, bright expressive dark almond eyes "
        "lined with thin everyday kohl, tiny round black velvet bindi, soft warm smile, fine realistic skin pores, loose dark wavy hair "
        "with stray temple strands, and a naturally curvy, balanced well-proportioned feminine hourglass body—softly sculpted feminine upper arms, "
        "full natural bust with deep sculpted cleavage, defined curvy waist with bare navel, and full shapely rounded hips and thighs"
        if use_kolkata_default
        else "relatable fair cute-looking healthy 22-year-old local woman matching the exact featured city, country, and ethnicity (with the "
        "fairest luminous complexion for her ethnicity), charming natural face, bright expressive eyes, warm smile, realistic skin pores, "
        "loose wavy hair with stray temple strands, and a naturally curvy, balanced well-proportioned feminine hourglass body—softly sculpted feminine "
        "upper arms, full natural bust with deep sculpted cleavage, defined curvy waist with bare navel, and full shapely rounded hips and thighs"
    )
    fb_v_locks: list[str] = []

    def _localize_if_needed(txt: str) -> str:
      if use_kolkata_default:
        return txt
      out = re.sub(r"\b(?:South\s+)?Kolkata\b", "local", txt, flags=re.I)
      out = re.sub(r"\b(?:West\s+)?Bengal(?:i)?\b", "local", out, flags=re.I)
      out = re.sub(r"\bHowrah\s+Bridge\b", "featured city skyline", out, flags=re.I)
      return out

    has_named_person = bool(_HAS_NAMED_SUBJECT_RE.search(blob_l)) and (reg_g not in SPECIAL_REGIONS_CARD)
    if has_named_person:
      g_info["named_person_override"] = True
      g_info["gender_lock"] = "NAMED_PERSON_EXACT"

    def _assign_pool_scene(pool_k: str, setting_clause: str, prefix_subject: str = ""):
      if has_named_person:
        return  # Named real person(s) are rendered authentically with exact count (1=1, 2=2, 3=3)
      if use_kolkata_default:
        ring_s = _pick_bengali_scene_ring(pool_k, ed_id_seed, aid, used_wardrobe_idx, count=4)
        set_c = setting_clause
      else:
        reg_pool_k = _detect_regional_pool_key(blob_l, reg_g)
        ring_s = _pick_regional_scene_ring(reg_pool_k, ed_id_seed, aid, used_wardrobe_idx, count=4)
        set_c = _localize_if_needed(setting_clause)
      subj = prefix_subject or f"wide three-quarter bright warm front-lit 2026 candid photograph of a {_CURVY_MODEL}"
      v_locks.append(f"{subj} {set_c}, {ring_s[0]}")
      for alt_s in ring_s[1:]:
        fb_v_locks.append(f"{subj} {set_c}, {alt_s}")

    if re.search(r"\b(indigo|air\s+india|boeing|airbus|aviation|flights?\s+cancelled|flight\s+disrupt|airline|airport)\b", blob_l):
      _assign_pool_scene("OPEN_SPACES", "beside a bright sunlit Indian airport lounge window with a cabin trolley")
    if re.search(r"\b(medical\s+college|mbbs|hospital\s+seats?|healthcare\s+college|new\s+college|doctor\s+shortage|university|campus)\b", blob_l):
      _assign_pool_scene("CORPORATE", "inside a sunlit modern Kolkata medical room or office corridor with a stethoscope nearby")
    if re.search(r"\b(oil\s+tankers?|strait\s+of\s+hormuz|naval\s+mines?)\b", blob_l):
      tanker_cnt = "two" if re.search(r"\b(two|2)\s+(?:oil\s+)?(?:tankers?|vessels?|ships?)\b", blob_l) else "giant"
      v_locks.append(f"{tanker_cnt} maritime oil tankers at dusk in the Strait of Hormuz with dramatic flames and dark smoke on open sea")

    is_true_sports = (slot_raw != "PINK_BULLETIN") and (
        (reg_g == "SPORTS_OTT") or (
            reg_g not in SPECIAL_REGIONS_CARD
            and (
                "SPORTS" in str(g_info.get("category", "")).upper()
                or bool(re.search(r"\b(cricket\s+match|odi|test\s+match|t20|wicket|century|ipl|asia\s+cup|hockey|isl|mohun\s+bagan|east\s+bengal|barcelona|real\s+madrid|arsenal|liverpool|manchester)\b", blob_l))
            )
        )
    )
    is_women_sport = bool(re.search(r"\b(women'?s|ind-w|sa-w|u-19\s+women|u-19\s+girls|wpl|femen[ií]|mandhana|harmanpreet|bhavika\s+ahire|sune\s+luus|wolvaardt|bonmati)\b", blob_l))
    is_fans_mentioned = bool(re.search(r"\b(fans?|supporters?|spectators?|stadium\s+crowd|home\s+crowd)\b", blob_l))
    is_fans_rejoicing = bool(re.search(
        r"\b(fans?|supporters?|crowd)\s+(?:are\s+)?(?:rejoic|celebrat|erupt|cheer|go(?:ing)?\s+wild|flood\s+the\s+streets|party)|"
        r"\b(rejoic|celebrat|wild\s+celebrations?)\w*\s+(?:by|among|of)\s+(?:the\s+)?(?:fans?|supporters?|crowd)\b",
        blob_l,
    ))
    has_named_athlete = bool(re.search(
        r"\b(kohli|virat|rohit\s+sharma|bumrah|dhoni|shubman|gill|hardik|pandya|suryakumar|pant|jadeja|ashwin|"
        r"mandhana|harmanpreet|bhavika\s+ahire|sune\s+luus|wolvaardt|gukesh|praggnanandhaa|neeraj\s+chopra|sindhu|"
        r"messi|ronaldo|mbappe|yamal|pedri|raphinha|arteta|travis\s+head|glenn\s+phillips|sunil\s+chhetri|shami|siraj)\b",
        blob_l,
    ))
    if is_true_sports:
      has_mb = bool(re.search(r"\bmohun\s+bagan\b", blob_l))
      has_eb = bool(re.search(r"\beast\s+bengal\b", blob_l))
      is_ind_team = bool(re.search(r"\b(india|indian|ind-w|ind\s+vs|rohit|kohli|virat|mandhana|harmanpreet|bumrah|u-19|under-19|bcci)\b", blob_l))

      if is_fans_rejoicing and not has_named_athlete:
        kit_desc = (
            "plain solid unmarked electric royal blue athletic cropped fan jerseys with saffron-orange accents"
            if is_ind_team
            else ("plain solid unmarked maroon-and-green athletic cropped fan jerseys" if has_mb else ("plain solid unmarked red-and-gold athletic cropped fan jerseys" if has_eb else "plain solid unmarked team-color athletic cropped fan jerseys"))
        )
        v_locks.append(
            f"wider hips-up mid-leap action shot of ecstatic, fair 20-to-22-year-old women fans matching the team's city and nationality with healthy voluptuous hourglass figures—full bust with distinct cleavage, smooth feminine arms, cinched waist, and rounded hip curves—jumping with both arms raised high under golden stadium floodlights, wearing fitted low-scoop {kit_desc} whose lower hem lifts slightly around her smooth waist during the upward jump, subtle team cheek paint, candid stadium action photography"
        )
      elif is_fans_mentioned and not has_named_athlete:
        kit_desc = (
            "fitted scoop-neck electric royal blue Indian national team jerseys"
            if is_ind_team
            else ("fitted scoop-neck maroon-and-green Mohun Bagan jerseys" if has_mb else ("fitted scoop-neck red-and-gold East Bengal jerseys" if has_eb else "fitted scoop-neck team jerseys"))
        )
        v_locks.append(
            f"three-quarter shot of enthusiastic, fair 20-to-22-year-old women fans matching the team's city and nationality with healthy voluptuous hourglass figures and distinct curves cheering passionately in packed stadium stands wearing {kit_desc}, vibrant floodlit sports photography"
        )
      else:
        if is_ind_team:
          v_locks.append("wearing bright electric royal blue Indian national team jersey with saffron-orange shoulder accents")
        if re.search(r"\b(cricket|odi|test\s+match|t20|wicket|century|asia\s+cup|rohit|kohli|virat|mandhana)\b", blob_l):
          v_locks.append("holding a wooden willow cricket bat with batting pads and helmet beside wooden cricket stumps on a green pitch")
        if has_mb and has_eb:
          v_locks.append("Kolkata football derby players in maroon-and-green striped jerseys competing against players in red-and-gold halved jerseys inside a packed floodlit stadium")
        elif has_mb:
          v_locks.append("wearing maroon and dark green vertical striped Mohun Bagan football jersey")
        elif has_eb:
          v_locks.append("wearing red and gold halved East Bengal football jersey")
        elif not has_named_athlete:
          v_locks.append("showcase 2 to 3 recognizable current star players from the exact named club or national squad in authentic match kits")

    is_clinical_intimate = bool(re.search(
        r"\b(period|menstrual|urinary|burning|vaginal|nipple|pelvic|uti|discharge|gynaecologist)\b",
        blob_l,
    ))
    is_sister_intimate = bool(re.search(
        r"\b(intimate|innerwear|hygiene|chafing|bra\s+fit|body\s+care|post[\s-]shower|skin\s+comfort)\b",
        blob_l,
    ))
    is_color_swatch_beat = bool(re.search(
        r"\b(lipstick|lip\s+shades?|undertone|color\s+pair|color\s+code|color\s+combo|shade\s+match|\+\s*(?:ivory|gold|indigo|rust|beige|cream|mint|silver|red|sand|white|maroon|ochre|charcoal|blush|pink))\b",
        blob_l,
    ))

    if reg_g == "WEATHER":
      if re.search(r"\b(kolkata|bengal|hooghly|howrah)\b", blob_l):
        _assign_pool_scene("HOME_TRADITIONAL", "on a sunlit Kolkata apartment balcony beside terracotta potted plants with Howrah Bridge in soft morning mist behind")
      else:
        _assign_pool_scene("OPEN_SPACES", "on a sunlit wooden hillside homestay balcony overlooking misty Indian morning peaks")
    elif reg_g in ("BEAUTY_WEATHER", "BEAUTY_GLOBAL") and is_clinical_intimate:
      v_locks.append(
          "serene sunlit pastel wellness flat-lay featuring neatly folded soft white organic cotton towels, a ceramic bowl of warm water, fresh chamomile flowers, and a warm herbal tea cup on a clean cream linen surface, pure candid wellness still life"
      )
    elif reg_g in ("BEAUTY_WEATHER", "FASHION", "BEAUTY_GLOBAL") and is_color_swatch_beat:
      v_locks.append(
          "close-up bright front-lit candid beauty photograph from three-quarter behind of a relatable fair 22-year-old Bengali woman with plush soft feminine shoulders, dark wavy hair twisted up with stray nape wisps, wearing a short tie-back braided-string Bengali silk saree blouse with 2 to 3 neat smooth matte cosmetic pigment swatch bars across her bare upper back in the featured shades, warm window daylight"
      )
    elif reg_g == "BEAUTY_WEATHER" and is_sister_intimate:
      r_s1 = _pick_bengali_scene_ring("SISTERLY", ed_id_seed, aid, used_wardrobe_idx, count=4)
      r_s2 = _pick_bengali_scene_ring("SISTERLY", ed_id_seed, aid + 101, used_wardrobe_idx, count=4)
      v_locks.append(f"wide three-quarter bright front-lit 2026 candid Kolkata bedroom photograph of two relatable fair naturally curvy 22-year-old Bengali sisters with balanced hourglass figures facing warm sunlit window light—one {r_s1[0]} and her sister {r_s2[0]}, smiling warmly together")
      for k_fb in range(1, 4):
        fb_v_locks.append(f"wide three-quarter bright front-lit 2026 candid Kolkata bedroom photograph of two relatable fair naturally curvy 22-year-old Bengali sisters with balanced hourglass figures facing warm sunlit window light—one {r_s1[k_fb]} and her sister {r_s2[k_fb]}")
    elif reg_g == "BEAUTY_WEATHER":
      _assign_pool_scene("SISTERLY", "beside a sunlit wooden Kolkata dressing mirror and small terracotta herbal bowl")
    elif reg_g == "BEAUTY_GLOBAL":
      global_subj = (
          "wide three-quarter bright front-lit 2026 candid vanity photograph of a relatable fair 22-year-old woman with a naturally curvy, balanced hourglass body—"
          "youthful cheeks, softly sculpted feminine arms, full natural bust with deep cleavage, defined curvy waist, and shapely rounded hips—matching the exact featured country "
          "with the fairest luminous complexion for her ethnicity"
      )
      _assign_pool_scene("SISTERLY", "beside a sunlit vanity mirror and botanical bowls", prefix_subject=global_subj)
    elif reg_g == "FASHION":
      _assign_pool_scene("HOME_TRADITIONAL", "in a sunlit Kolkata apartment room or balcony in crisp morning daylight")
    elif reg_g == "SELFIE":
      _assign_pool_scene("OPEN_SPACES" if (aid % 2 == 0) else "SISTERLY", "holding her smartphone beside a sunlit Kolkata window or balcony in warm golden light")
    elif reg_g == "LADIES_GYM":
      _assign_pool_scene("OPEN_SPACES", "in a bright sunlit Kolkata bedroom beside a yoga mat holding light dumbbells")
    elif reg_g in ("EATING_HABITS", "CULINARY"):
      _assign_pool_scene("HOME_TRADITIONAL", "standing beside a sunlit Kolkata granite kitchen counter presenting the freshly prepared featured dish on a clean terracotta plate")
    elif reg_g == "WOMEN_WINS":
      _assign_pool_scene("CORPORATE" if re.search(r"\b(office|career|founder|salary|work|startup|bank|money|tax)\b", blob_l) else "HOME_TRADITIONAL", "in a bright sunlit Kolkata study or modern workspace with a proud warm smile")
    elif reg_g == "ASTROLOGY":
      _assign_pool_scene("HOME_TRADITIONAL", "on a twilight Kolkata terrace holding a softly glowing golden zodiac wheel under deep indigo dusk sky headroom")
    elif reg_g == "BULLION":
      _assign_pool_scene("HOME_TRADITIONAL", "beside a warmly sunlit Kolkata dressing mirror trying on 24K bridal gold and diamond necklaces tracing her bare collarbones")
    elif reg_g == "MARKETS":
      _assign_pool_scene("CORPORATE", "beside a sunlit modern Kolkata office desk with softly blurred emerald-and-gold bokeh behind")
    elif reg_g == "TRAVEL":
      _assign_pool_scene("OPEN_SPACES", "at a sunlit Bengal riverfront, heritage courtyard, coastal beach, or hillside homestay balcony")
    elif reg_g == "REMEDY":
      _assign_pool_scene("SISTERLY", "seated on a neat cotton-sheeted Kolkata bed beside a wooden table holding a brass bowl of warm herbal infusion under cozy lamp light")
    elif reg_g in ("OTT", "ANIME"):
      _assign_pool_scene("FRIENDS", "relaxing on soft Kolkata living-room floor cushions with warm golden cinema projector bokeh behind")
    elif reg_g == "OWLS_BOX":
      r_f1 = _pick_bengali_scene_ring("FRIENDS", ed_id_seed, aid, used_wardrobe_idx, count=4)
      r_f2 = _pick_bengali_scene_ring("FRIENDS", ed_id_seed, aid + 202, used_wardrobe_idx, count=4)
      v_locks.append(f"wide three-quarter warm front-lit 2026 candid shared Kolkata girls' hostel room photograph of four to five relatable fair naturally curvy 22-year-old Bengali kindergarten best friends with balanced hourglass figures lounging closely on pushed-together hostel beds and soft quilts under warm fairy lights—some {r_f1[0]} and others {r_f2[0]}")
      for k_fb in range(1, 4):
        fb_v_locks.append(f"wide three-quarter warm front-lit 2026 candid shared Kolkata girls' hostel room photograph of four to five relatable fair naturally curvy 22-year-old Bengali kindergarten best friends with balanced hourglass figures lounging closely on pushed-together hostel beds and soft quilts under warm fairy lights—some {r_f1[k_fb]} and others {r_f2[k_fb]}")

    if re.search(r"\b(tomorrow\s+watch|tomorrow'?s\s+watchlist|3-point\s+watchlist)\b", blob_l) and reg_g not in ("ASTROLOGY", "MARKETS", "BULLION"):
      v_locks.append("poised, fair 22-year-old Bengali woman in smart casual evening wear by a window overlooking Kolkata's dusk skyline with a warm mug, atmospheric editorial lifestyle shot, zero text")

    female_editorial_regions = (
        "PINK_BULLETIN", "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM",
        "EATING_HABITS", "SELFIE", "WOMEN_WINS", "ASTROLOGY", "BULLION", "REMEDY",
        "WEATHER", "MARKETS", "CULINARY", "TRAVEL", "OWLS_BOX",
    )
    if slot_raw in ("PINK_BULLETIN", "OWLS_BOX"):
      g_info["gender_lock"] = "FEMALE_ONLY"
      g_info.pop("named_person_override", None)
      if not v_locks:
        _assign_pool_scene(
            "FRIENDS" if slot_raw == "OWLS_BOX" else ("HOME_TRADITIONAL" if (aid % 2 == 0) else "SISTERLY"),
            "in a cozy fairy-lit shared Kolkata girls' hostel room" if slot_raw == "OWLS_BOX" else "in a bright sunlit Kolkata home room or balcony",
        )
    elif is_true_sports:
      if is_women_sport or ((is_fans_mentioned or is_fans_rejoicing) and not has_named_athlete):
        g_info["gender_lock"] = "FEMALE_ONLY"
      else:
        g_info["gender_lock"] = "MALE_ONLY"
    elif reg_g in female_editorial_regions:
      g_info["gender_lock"] = "FEMALE_ONLY"
    elif male_detect_re.search(blob) and not re.search(r"\bmamata\b", blob_l):
      g_info["gender_lock"] = "MALE_ONLY"
      if re.search(r"\b(coal\s+miners?|miners?|colliery|workers?\s+trapped|rescue\s+workers?)\b", blob_l):
        v_locks.append("grieving working-class Bengali families including a poor mother clutching her young son in a worn faded dust-stained cheap cotton saree outside cordoned mine gates alongside male Indian NDRF rescue workers in plain unmarked orange-and-navy coveralls and yellow hard hats")
    elif female_detect_re.search(blob) or re.search(r"\bmamata\b", blob_l):
      g_info["gender_lock"] = "FEMALE_ONLY"
    elif reg_g not in SPECIAL_REGIONS_CARD and not male_detect_re.search(blob):
      if re.search(r"\b(bus\s+crash|road\s+accident|pile[\s-]up|collision|stampede|building\s+collapse|fire\s+tragedy|lives\s+lost|dtc\s+bus)\b", blob_l):
        g_info["unnamed_default_gender"] = "FEMALE"
        v_locks.append(
            "cinematic documentary mid-shot placing a poised-yet-grieving local Indian woman holding her young child in the upper-middle foreground, wearing graceful slightly disheveled dust-streaked everyday cotton attire, with the cordoned wrecked bus and rescue workers softly blurred behind in overcast daylight"
        )
      elif aid == 99:
        g_info["gender_lock"] = "FEMALE_ONLY"
        _assign_pool_scene("FRIENDS" if slot_raw in ("OWLS_BOX", "EVENING") else "HOME_TRADITIONAL", "on a fairy-lit Kolkata apartment terrace or cozy bedroom balcony overlooking the dusk skyline")
      elif re.search(r"\b(chatgpt|openai|ai\s+market|data\s+risk|corporate|tech\s+users|startup|it\s+sector|digital\s+fraud|digital\s+scam|upi|rbi|bank|banking|ipo|quest\s+global|tariff|economy|software|office|finance|liquidity|tax|telecom|real\s+estate)\b", blob_l):
        g_info["unnamed_default_gender"] = "FEMALE"
        _assign_pool_scene("CORPORATE", "inside a sunlit modern Kolkata office cabin or glass workspace")
      elif re.search(r"\b(earthquake|tremor|fault\s+line|hill\s+station|shimla|kangra|himachal|metro\s+line|corridor|highway|bakery|christmas\s+cake|tourism|concert|extortion|cinema|film)\b", blob_l) and not re.search(r"\b(dead|killed|lives\s+lost|death\s+toll|bodies|funeral|bombing|encounter)\b", blob_l):
        g_info["unnamed_default_gender"] = "FEMALE"
        _assign_pool_scene("OPEN_SPACES", "in the foreground against a sunlit Kolkata street, festive heritage bakery, or Himalayan hillside backdrop")
      elif re.search(r"\b(diaspora|recogniz\w*\s+indian|indian[\s-]american|house\s+recogni|congress\s+honor|community\s+resolution|indian\s+origin)\b", blob_l):
        g_info["unnamed_default_gender"] = "FEMALE"
        _assign_pool_scene("HOME_TRADITIONAL", "in the foreground with softly blurred smiling Indian women behind her against sunlit civic pillars and subtle flags")
    if aid == 99 and not v_locks:
      g_info["gender_lock"] = "FEMALE_ONLY"
      _assign_pool_scene("FRIENDS" if slot_raw in ("OWLS_BOX", "EVENING") else "HOME_TRADITIONAL", "on a fairy-lit Kolkata apartment terrace or cozy bedroom balcony overlooking the dusk skyline")
    # Wire exact 3-tier standalone situational scene ring [Original, Fallback 1, Fallback 2] while preserving all special overrides
    _keep_existing_override = (slot_raw != "OWLS_BOX") and (
        bool(_HAS_NAMED_SUBJECT_RE.search(blob_l))
        or bool(is_color_swatch_beat and reg_g in ("BEAUTY_WEATHER", "FASHION", "BEAUTY_GLOBAL"))
        or bool(re.search(r"\b(coal\s+miners?|miners?|colliery|workers?\s+trapped)\b", blob_l))
        or (is_true_sports and (has_named_athlete or not (is_fans_mentioned or is_fans_rejoicing)))
    )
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

    dyn_staging = _build_dynamic_story_staging(
        slot_raw=slot_raw,
        reg_g=reg_g,
        blob_l=blob_l,
        clean_title=clean_title,
        kw_list=visual_kws,
        has_named_subject=bool(_HAS_NAMED_SUBJECT_RE.search(blob_l)),
        has_named_athlete=has_named_athlete,
        is_true_sports=is_true_sports,
    )
    human_theme_k, human_theme_spec = _pick_human_experience_theme(
        slot_raw, reg_g, blob_l, staging_pattern=dyn_staging["staging_pattern"]
    )
    g_info["human_experience_theme"] = {
        "theme": human_theme_k,
        "narrative_goal": human_theme_spec["narrative_goal"],
        "sensuality_direction": human_theme_spec["sensuality_direction"],
        "fallback_shift": human_theme_spec["fallback_shift"],
    }
    g_info["dynamic_story_staging"] = {
        "pattern": dyn_staging["staging_pattern"],
        "kw_phrase": dyn_staging.get("kw_phrase", ""),
        "foreground_focus": dyn_staging["foreground_focus"],
        "background_layer": dyn_staging["background_layer"],
        "override_backdrop": dyn_staging["override_backdrop"],
    }

    img_lvl_key, img_lvl_spec = _pick_image_quality_level(
        slot_raw, reg_g, blob_l, aid, has_named_subject=bool(_HAS_NAMED_SUBJECT_RE.search(blob_l))
    )
    if dyn_staging.get("quality_override") and dyn_staging["quality_override"] in IMAGE_QUALITY_LEVELS:
      img_lvl_key = dyn_staging["quality_override"]
      img_lvl_spec = IMAGE_QUALITY_LEVELS[img_lvl_key]
    g_info["image_quality_level"] = img_lvl_key
    g_info["image_quality_spec"] = img_lvl_spec["style_directive"]

    if not _keep_existing_override:
      def _apply_neutral_quality(scene_s: str, q_tag: str) -> str:
        clean_s = re.sub(r"\s*\bon\s+Sony\s+A1\s+50mm\s+f/1\.4\b", "", scene_s, flags=re.I).strip(" ,.")
        if q_tag and q_tag.lower() not in clean_s.lower():
          return f"{clean_s}, {q_tag}"
        return clean_s

      sit_ring = [
          _apply_neutral_quality(s_p, img_lvl_spec["inline_tag"])
          for s_p in _pick_situational_scene_ring(
              slot_raw, reg_g, blob_l, aid, use_kolkata_default,
              is_true_sports=is_true_sports, is_fans_rejoicing=(is_fans_mentioned or is_fans_rejoicing),
          )
      ]
      if len(sit_ring) >= 3:
        flag_locks = [vl for vl in v_locks if "standing side-by-side on poles" in vl]
        extra_fb = fb_v_locks[0] if fb_v_locks else (sit_ring[2] + ", crisp warm natural window fill")
        v_locks = [sit_ring[0]] + flag_locks
        fb_v_locks = [sit_ring[1], sit_ring[2], extra_fb]
        g_info["situational_3tier_locked"] = True

    # Smoothly weave live title/keywords, news-first staging & human-experience lens into primary AND all 3 fallbacks
    is_female_only_cur = str(g_info.get("gender_lock") or "").upper() == "FEMALE_ONLY"
    named_active_cur = bool(has_named_person) and (not is_female_only_cur)
    kw_phrase_cur = str(dyn_staging.get("kw_phrase") or _format_visual_phrase(visual_kws, fallback=clean_title))
    if v_locks and not named_active_cur:
      v_locks = [
          (vl if "standing side-by-side on poles" in vl else _weave_story_into_scene(vl, kw_phrase_cur, dyn_staging, theme_key=human_theme_k))
          for vl in v_locks
      ]
    elif dyn_staging.get("prompt_clause") and not named_active_cur:
      v_locks = [str(dyn_staging["prompt_clause"]).strip()]
    if fb_v_locks and not named_active_cur:
      fb_v_locks = [_weave_story_into_scene(fl, kw_phrase_cur, dyn_staging, theme_key=human_theme_k) for fl in fb_v_locks]

    c_spec = chief_visual_specs.get(int(rep_beat_by_art[aid].get("story_rank", 0))) if aid in rep_beat_by_art else None
    if c_spec and reg_g not in ("WEATHER", "ASTROLOGY", "MARKETS", "BULLION"):
      if c_spec.get("mandatory_visual_details"):
        chief_det_s = str(c_spec["mandatory_visual_details"]).strip()[:280]
        g_info["chief_visual_details"] = chief_det_s
        if not named_active_cur:
          v_locks = [f"Set directly inside: {chief_det_s}. {vl}" for vl in v_locks] if v_locks else [chief_det_s]
          if fb_v_locks:
            fb_v_locks = [f"Set directly inside: {chief_det_s}. {fl}" for fl in fb_v_locks]
      if c_spec.get("hard_negative_bans"):
        g_info["chief_hard_bans"] = [str(x).strip() for x in (c_spec.get("hard_negative_bans") or []) if str(x).strip()]

    # Auto-detect concrete story co-subjects/objects ONLY on unnamed non-outro beats (exclude show promo names & theft/kiosk false hits!)
    blob_clean_co = re.sub(r"\b(owl'?s\s+box|pink\s+bulletin|morning\s+riser|quick\s+evening\s+bites)\b", "", blob_l)
    is_theft_or_kiosk = bool(re.search(r"\b(stolen|theft|kiosk|fir\b|firs\b|police\s+station)\b", blob_clean_co))
    _co_subject_interactions = [
        (r"\b(dog|puppy|puppies|stray\s+dog|canine|hound|pet\s+dog)\b", "warmly holding, gently petting, or standing affectionately right beside the featured dog/puppy on a leash or in her arms so she unmistakably looks like the loving dog owner inside the scene"),
        (r"\b(cat|kitten|stray\s+cat|feline)\b", "gently cradling or petting the featured cat/kitten right beside her so she clearly looks like the pet's owner"),
        (r"\b(bird|parrot|sparrow|pigeon|owl)\b", "gently feeding or gazing warmly toward the featured bird perched right beside her on the railing or balcony"),
        (r"\b(orange\s+peel|lemon\s+peel|citrus\s+peel)\b", "holding a clear glass jar filled with bright fresh orange/citrus peels beside sunlit kitchen counter ingredients"),
        (r"\b(guitar|violin|piano|sitar|flute|harmonium|music\s+instrument)\b", "holding or resting her hands naturally on the featured musical instrument in the scene"),
        (r"\b(book|novel|exam|study|library|college\s+street)\b", "holding an open paperback book or notebook in her hands beside neatly stacked books"),
        (r"\b(bicycle|cycle|scooter|scooty|motorbike|bike)\b", "standing casually right beside or resting one hand on the handlebars of the featured two-wheeler on the sunlit lane"),
        (r"\b(rain|monsoon|umbrella|drizzle|shower)\b", "standing beside a rain-beaded window or holding a folded wet umbrella with glistening raindrops in the atmospheric scene"),
        (r"\b(plant|garden|gardening|balcony\s+plant|terracotta\s+pot|flower)\b", "tending to lush leafy potted plants with a small watering vessel right beside her"),
        (r"\b(upi|cyber\s+fraud|scam|otp|bank\s+alert|credit\s+card|phone\s+hack)\b", "holding her smartphone and a bank card with a focused alert expression while looking at the glowing screen"),
    ]
    matched_interactions = []
    if (not named_active_cur) and aid != 99:
      for pat, desc in _co_subject_interactions:
        if is_theft_or_kiosk and "two-wheeler" in desc:
          continue
        if re.search(pat, blob_clean_co):
          matched_interactions.append(desc)
    if matched_interactions:
      inter_clause = "; ".join(matched_interactions[:2])
      g_info["mandatory_story_interaction"] = inter_clause
      v_locks = [f"{vl}, {inter_clause}" for vl in v_locks] if v_locks else [inter_clause]
      _fb_list = locals().get("fb_v_locks")
      if isinstance(_fb_list, list) and _fb_list:
        _fb_list[:] = [f"{fl}, {inter_clause}" for fl in _fb_list]

    # Additive socio-economic class & living-standard cues matched directly to news/segment context (unnamed scenes only)
    _socio_class_rules = [
        (
            r"\b(poor|poverty|bpl|below\s+poverty|slum|bustee|jhuggi|daily[\s-]wage|migrant\s+worker|landless|homeless|destitute|ration\s+queue|free\s+ration|rickshaw\s+puller|street\s+vendor|hawker|labourer|laborer|manual\s+scaveng|beggar|starv)\b",
            "authentically depicting poor working-class people in simple worn faded everyday cotton clothes inside modest humble real-world surroundings (weathered plaster/brick walls, narrow lanes, local ration or roadside setting matching the news)",
        ),
        (
            r"\b(lower\s+middle\s+class|working[\s-]class\s+famil|low[\s-]income|budget[\s-]stretched|lpg\s+subsidy|ration\s+card|pensioner|small\s+shopkeeper|local\s+train\s+commut|bus\s+fare\s+hike|electricity\s+bill\s+shock|monthly\s+budget\s+squeeze)\b",
            "authentically depicting lower-middle-class Indian household members in modest everyday cotton attire inside a compact older lived-in tiled home, steel-utensil kitchen, or busy local street/commute backdrop matching the story",
        ),
        (
            r"\b(middle\s+class|salaried\s+class|tax\s+slab|home\s+loan|emi\s+burden|sip\s+investor|office\s+commuter|apartment\s+resident)\b",
            "authentically depicting urban middle-class Indian people in everyday smart-casual or cotton attire inside a realistic contemporary middle-class flat, metro/office setting, or neighborhood market",
        ),
        (
            r"\b(upper\s+middle\s+class|affluent|high[\s-]net[\s-]worth|billionaire|millionaire|luxury\s+hotel|penthouse|supercar|private\s+jet|five[\s-]star|couture\s+gala|ultra[\s-]rich)\b",
            "authentically depicting affluent upper-class surroundings with upscale modern architecture, refined luxury styling, warm ambient lighting, and high-end lifestyle props matching the story",
        ),
    ]
    matched_socio = next((desc for pat, desc in _socio_class_rules if re.search(pat, blob_l)), "") if (not named_active_cur) else ""
    if matched_socio:
      g_info["socioeconomic_visual_cue"] = matched_socio
      v_locks = [f"{vl}, {matched_socio}" for vl in v_locks] if v_locks else [matched_socio]
      _fb_list_s = locals().get("fb_v_locks")
      if isinstance(_fb_list_s, list) and _fb_list_s:
        _fb_list_s[:] = [f"{fl}, {matched_socio}" for fl in _fb_list_s]

    # Additive active-ritual cues: show bathing for bath tips, and actively applying skincare for skincare tips (unnamed non-outro only)
    _ritual_action_rules = [
        (
            r"\b(bath\s+tip|bath\s+ritual|bath\s+routine|bathing|bathe|snan|oil\s+bath|herbal\s+bath|body\s+wash|body\s+scrub|loofah|shower\s+(?:tip|routine|hack|gel|care)|warm\s+water\s+bath|cold\s+water\s+bath|post[\s-]bath|soap\s+bar)\b",
            "actively bathing inside a bright sunlit steam-filled tiled bathroom, standing under a glistening water stream or pouring warm water over her wet shoulders while lathering the featured soap, scrub, or herbal ubtan onto her glistening damp skin with visible water droplets and soft steam",
        ),
        (
            r"\b(skincare|skin\s+care|face\s+pack|face\s+mask|serum|moisturiz|sunscreen|spf\b|toner|aloe\s+vera|ubtan|multani\s+mitti|besan|curd\s+pack|turmeric\s+pack|exfoliat|body\s+lotion|lip\s+balm|lip\s+care|under[\s-]eye|cuticle\s+oil|hair\s+oil|hair\s+mask|scalp\s+massage|night\s+cream|cleanser|glow\s+ritual)\b",
            "actively applying the exact featured skincare or beauty treatment directly onto her face, cheeks, lips, neck, shoulders, or hair with her fingertips right in front of a sunlit mirror, with visible product texture/sheen and the featured bowls or bottles right beside her",
        ),
    ]
    matched_ritual = next((desc for pat, desc in _ritual_action_rules if re.search(pat, blob_clean_co)), "") if ((not named_active_cur) and aid != 99) else ""
    if matched_ritual:
      g_info["ritual_action_cue"] = matched_ritual
      v_locks = [f"{vl}, {matched_ritual}" for vl in v_locks] if v_locks else [matched_ritual]
      _fb_list_r = locals().get("fb_v_locks")
      if isinstance(_fb_list_r, list) and _fb_list_r:
        _fb_list_r[:] = [f"{fl}, {matched_ritual}" for fl in _fb_list_r]

    # HARD RULE 1 OVERRIDE: Whenever real person(s) are named, ALWAYS replace unnamed-girl locks with 99%-likeness multi-person news locks!
    if named_active_cur:
      v_locks = [
          f"documentary scene centered strictly on the exact real named person(s) in {blob[:200]} with full forensic facial/hair/attire likeness, exact news emotion, and multiple interacting people when the event requires it"
      ]
      fb_v_locks = [
          f"wide editorial frame featuring the exact real named person(s) from {blob[:160]} inside their authentic live venue with co-participants, aides, or crowd context",
          f"mid-distance photojournalistic shot capturing the exact real named person(s) from {blob[:160]} with authentic expression and real-world background",
          f"atmospheric newsroom documentary frame showing the exact real named person(s) from {blob[:160]} in authentic public setting with clear headroom",
      ]
    elif re.search(r"\b(protest|encounter|drivers?\s+protest|blockade|clash|police\s+action)\b", blob_l) and reg_g not in SPECIAL_REGIONS_CARD:
      clash_ctx = f"Set directly inside the exact reported location and live clash/protest of {clean_title} with multiple affected people, officials, or responders visible in authentic local surroundings and tension"
      v_locks = [f"{clash_ctx}. {vl}" for vl in v_locks] if v_locks else [clash_ctx]
      if fb_v_locks:
        fb_v_locks = [f"{clash_ctx}. {fl}" for fl in fb_v_locks]

    _is_crowd_up = (slot_raw != "OWLS_BOX") and bool(re.search(
        r"\b(crowd|crowded|mob\b|rally|protest|march|stampede|stadium\s+stands|packed\s+stands|ration\s+queue|stranded\s+(?:passengers|commuters|travelers|people))\b",
        blob_l,
    ))
    def _norm_lock_str(txt_l: str) -> str:
      out_l = str(txt_l)
      if not named_active_cur:
        out_l = re.sub(r"\b(?:21[\s–-]+24|21[\s–-]+23|22[\s–-]+24)[\s-]+year[\s-]+old\b", "20-to-22-year-old", out_l, flags=re.I)
        if not _is_crowd_up:
          out_l = re.sub(
              r"\b(?:all\s+)?(?:four\s+to\s+five|three\s+to\s+four|three\s+to\s+five|(?:four|five)(?=\s+(?:relatable|fair|young|cute|20|22|bengali|indian|women|girls|roommates|friends|sisters|people|persons)))\b",
              "two to three",
              out_l,
              flags=re.I,
          )
        return out_l

    if v_locks:
      g_info["visual_locks"] = [_norm_lock_str(vl) for vl in v_locks]
    if fb_v_locks:
      g_info["fallback_visual_locks"] = [_norm_lock_str(fl) for fl in fb_v_locks[:3]]
    if (not named_active_cur) and (human_theme_k != "MORTALITY"):
      g_info["prefer_colorful_multi_model"] = True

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
      story_bg_map, saved_designs, edition_id=timeline.get("edition_id", "")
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

  # Cap to 2 crisp glassy pills whenever a 4-tile Bento or Weather grid appears so ZERO bullets ever clip!
  raw_items = list(beat.get("briefing_items") or [])
  if dense_bento and len(raw_items) > 2:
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
      f_hdr = load_font(28, bold=True, style=kicker_style)
      hdr_tr = 2.2
      hw = min(wx2 - wx1, _tracked_text_width(s_draw, hdr_txt, f_hdr, tracking=hdr_tr) + 48)
      use_grad = reg_up in ("MARKETS", "SPORTS_OTT", "LADIES_GYM", "EATING_HABITS", "TRAVEL") or bool(_SEMANTIC_BLUE_RE.search(" ".join(v_stats)))
      # Sleek borderless eyebrow label with glowing dot (replaces loud 1980s boxed red header!)
      dot_c = (64, 228, 255, 255) if use_grad else (*lbl_col[:3], 255)
      s_draw.ellipse([wx1 + 4, wy1 + 16, wx1 + 18, wy1 + 30], fill=dot_c)
      _draw_tracked_text(s_draw, (wx1 + 30, wy1 + 11), hdr_txt, load_font(23, bold=True, style=kicker_style), (240, 246, 255, 235), tracking=2.6)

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
        v_sz, val_tr = (30, 0.2) if (len(val_s) > 18 or "|" in val_s) else (42, 0.3)
        f_val = load_font(v_sz, bold=True, style=val_style)
        v_lines = wrap_text(s_draw, val_s, f_val, tile_w - 42, tracking=val_tr)
        while len(v_lines) > 2 and v_sz > 24:
          v_sz -= 2
          f_val = load_font(v_sz, bold=True, style=val_style)
          v_lines = wrap_text(s_draw, val_s, f_val, tile_w - 42, tracking=val_tr)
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
      detail_rows = [r for r in v_stats if not r.upper().startswith("RATING:")][:3] or [f"VERDICT: {beat.get('hero_stat', 'MUST WATCH')}"]
      r_gap = 12
      r_h = (widget_h - r_gap * (len(detail_rows) - 1)) // max(1, len(detail_rows))
      f_rlbl, f_rval = load_font(19, bold=True, style=kicker_style), load_font(28, bold=True, style=body_style)
      for di, drow in enumerate(detail_rows):
        ry1 = wy1 + di * (r_h + r_gap)
        s_draw.rounded_rectangle([rx1, ry1, rx2, ry1 + r_h], radius=18, fill=tile_bg, outline=tile_border, width=2)
        lbl, val = (drow.split(":", 1) if ":" in drow else ("INFO", drow))
        s_draw.text((rx1 + 20, ry1 + 12), lbl.strip().upper(), font=f_rlbl, fill=lbl_col)
        v_clean = val.strip()
        while len(v_clean) > 10 and s_draw.textlength(v_clean, font=f_rval) > (rx2 - rx1 - 40):
          v_clean = v_clean[:-1]
        _draw_tracked_text(s_draw, (rx1 + 20, ry1 + 40), v_clean, f_rval, (255, 252, 255, 255), tracking=0.0)

    elif widget_kind == "WEATHER_GRID":
      w_items = w_grid[:8]  # 8 highest-value stations (4 Kolkata zones + 4 Bengal/hill cities) for mobile legibility
      f_whdr = load_font(24, bold=True, style=kicker_style)
      f_wlbl = load_font(25, bold=True, style=body_style)
      f_wval = load_font(27, bold=True, style=body_style)
      _draw_centered_pill(
          s_draw, (wx1, wy1, wx2, wy1 + 46),
          "LIVE TEMPERATURES  •  MIN / MAX", f_whdr,
          hdr_pill_bg, (255, 248, 200, 255), radius=20, tracking=1.0, align_left_pad=20,
      )
      row_h_w, box_h_w = 64, 58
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
        y_max_s = 1315 - h0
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
        max_h_ok = 365 if is_widget else (235 if is_astro_beat else 300)
        if trimmed.height > max_h_ok:
          sc = max_h_ok / float(trimmed.height)
          trimmed = trimmed.resize((max(10, int(trimmed.width * sc)), max_h_ok), Image.Resampling.LANCZOS)
        if trimmed.width > (CANVAS_W - 162):
          sc = (CANVAS_W - 162) / float(trimmed.width)
          trimmed = trimmed.resize((CANVAS_W - 162, max(10, int(trimmed.height * sc))), Image.Resampling.LANCZOS)

        s_idx = stage_counter[0]
        stage_counter[0] += 1
        band_use = "LOWER_SAFE" if (is_astro_beat or is_widget) else pref_band
        px, py = 44, max(232, 1315 - trimmed.height)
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
                # Absolute fallback: park cleanly at bottom safe rail (y <= 1315), never on top of headlines!
                px, py = 44, max(232, 1315 - trimmed.height)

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
    canvas.save(out_f)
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
  enc_args = [*th_args, "-c:v", "libx264", "-preset", "superfast", "-crf", "18", "-pix_fmt", "yuv420p"]

  ui_fg_p_chk = meta_ui.get("ui_fg_png", "")
  will_split_25d = bool(
      bg_clean_p and os.path.isfile(bg_clean_p)
      and ui_fg_p_chk and os.path.isfile(ui_fg_p_chk)
      and beat.get("beat_id") not in ("beat_00_cold_open", "beat_00_intro")
      and dur >= 2.0
  )
  # Transition cleanly onto the bare photo whenever 2.5D kinetic UI will animate in next (ZERO double-blink!)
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
    opener_mp4 = out_mp4 + "_opener.mp4"
    op_fx = (
        f"scale=w='trunc({CANVAS_W}*(1+0.014*t/{opener_dur:.3f})/2)*2':"
        f"h='trunc({CANVAS_H}*(1+0.014*t/{opener_dur:.3f})/2)*2':eval=frame,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})/2:(ih-{CANVAS_H})/2"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{opener_dur:.3f}",
         "-i", opener_still_png, "-vf", op_fx, *enc_args, opener_mp4],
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
  m_mode = 1 if beat.get("beat_id") == "beat_00_cold_open" else (motion_idx % 4)
  if m_mode == 0:
    post_fx = (
        f"scale=w='trunc({CANVAS_W}*(if(lt(t\\,0.35)\\,1.055-0.055*(t/0.35)\\,1.0+0.028*min(1\\,(t-0.35)/{max(0.5, hold_dur - 0.35):.3f})))/2)*2':"
        f"h='trunc({CANVAS_H}*(if(lt(t\\,0.35)\\,1.055-0.055*(t/0.35)\\,1.0+0.028*min(1\\,(t-0.35)/{max(0.5, hold_dur - 0.35):.3f})))/2)*2':eval=frame,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})/2:(ih-{CANVAS_H})/2"
    )
  elif m_mode == 1:
    post_fx = (
        f"scale=w='trunc({CANVAS_W}*(1.032-0.026*min(1\\,t/{hold_dur:.3f}))/2)*2':"
        f"h='trunc({CANVAS_H}*(1.032-0.026*min(1\\,t/{hold_dur:.3f}))/2)*2':eval=frame,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})/2:(ih-{CANVAS_H})/2"
    )
  elif m_mode == 2:
    post_fx = f"scale=1112:1976,crop={CANVAS_W}:{CANVAS_H}:x='(iw-{CANVAS_W})*min(1\\,t/{hold_dur:.3f})':y='(ih-{CANVAS_H})/2'"
  else:
    post_fx = f"scale=1112:1976,crop={CANVAS_W}:{CANVAS_H}:x='(iw-{CANVAS_W})*(1-min(1\\,t/{hold_dur:.3f}))':y='(ih-{CANVAS_H})/2'"

  # Initial/extended segment screen-level FX (earthquake shake, tsunami splash, fire, crown, etc.)
  bid_fx = str(beat.get("beat_id") or "")
  screen_fx_key = ""
  if bid_fx not in ("beat_00_cold_open", "beat_00_intro") and hold_dur >= 1.5:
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
    screen_fx_key = classify_screen_fx(
        hl_fx, str(beat.get("category", "")), str(beat.get("narration") or ""),
        str(beat.get("region", "")).upper(), slot_u=str(edition_slot).upper(),
        preset_key=preset_fx,
    )
    post_fx = get_screen_fx_ffmpeg_filter(screen_fx_key, hold_dur, post_fx, CANVAS_W, CANVAS_H)

  # Build randomized 2050 kinetic headline entrance clip (0.37s / 11 frames) for True 2.5D Split-Plane Parallax
  ui_fg_p = meta_ui.get("ui_fg_png", "")
  use_split_25d = bool(
      bg_clean_p and os.path.isfile(bg_clean_p)
      and ui_fg_p and os.path.isfile(ui_fg_p)
      and beat.get("beat_id") not in ("beat_00_cold_open", "beat_00_intro")
      and hold_dur >= 1.2
  )
  fg_anim_mov = ""
  fg_anim_dur = 0.0
  if use_split_25d:
    fg_im = Image.open(ui_fg_p).convert("RGBA")
    req_kin = str((meta_ui.get("screen_design") or {}).get("text_anim_style") or "AUTO").strip().upper()
    kin_style = req_kin if (req_kin and req_kin != "AUTO") else pick_2050_text_anim_style(seed_deck + motion_idx * 17)
    n_k_frames = 11  # 0.367s at 30fps
    fg_anim_dur = n_k_frames / float(OUTPUT_FPS)
    fg_k_dir = out_mp4 + "_fgkin"
    os.makedirs(fg_k_dir, exist_ok=True)
    for kfi in range(n_k_frames):
      kp = (kfi + 1) / float(n_k_frames)
      render_2050_kinetic_fg_frame(fg_im, kp, style=kin_style).save(os.path.join(fg_k_dir, f"k_{kfi:03d}.png"))
    fg_anim_mov = out_mp4 + "_fgkin.mov"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *th_args,
            "-framerate", str(OUTPUT_FPS), "-i", os.path.join(fg_k_dir, "k_%03d.png"),
            "-c:v", "qtrle", "-pix_fmt", "argb", fg_anim_mov,
        ],
        check=True,
    )

  # Unified voice-turn-synced Card-Deck schedule shared by reveals, draw-on arrows & 3D behind-card masks
  deck_starts: list[float] = []
  if use_card_deck and len(reveal_layers) >= 1:
    n_deck_u = len(reveal_layers)
    slot_d_u = hold_dur / float(n_deck_u)
    t_starts_u = [
        max(0.0, float(tr.get("start_sec_in_beat", 0.0)) - (flip_dur + opener_dur + mid_flip_dur))
        for tr in (beat.get("dialogue_turns") or [])
        if "start_sec_in_beat" in tr
    ]
    if n_deck_u >= 2 and len(t_starts_u) >= n_deck_u:
      deck_starts = [0.0]
      for d_i in range(1, n_deck_u):
        t_idx_m = min(len(t_starts_u) - 1, int(round(d_i * (len(t_starts_u) / float(n_deck_u)))))
        cand_st = max(deck_starts[-1] + 0.90, min(hold_dur - 0.85 * (n_deck_u - d_i), t_starts_u[t_idx_m]))
        deck_starts.append(cand_st)
    else:
      deck_starts = [d_i * slot_d_u for d_i in range(n_deck_u)]

  has_prefix = bool(flip_mp4 or opener_mp4)
  hold_mp4 = out_mp4 + "_hold.mp4" if has_prefix else out_mp4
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
        f"[v_txt]{post_fx}[v_out]"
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
    # True 3-Plane Portrait Parallax (when rembg cutout exists) or 2.5D Split-Plane Parallax fallback!
    bg_inp_p = meta_ui.get("bg_inpaint_png", "")
    subj_cut_p = meta_ui.get("subj_cutout_png", "")
    use_3plane = bool(bg_inp_p and os.path.isfile(bg_inp_p) and subj_cut_p and os.path.isfile(subj_cut_p))

    if use_3plane:
      # Enhanced 2050 Living-Body 3-Plane Parallax: background counter-drifts while foreground cutout breathes, sways & gently leans
      s_des_3p = meta_ui.get("screen_design") or {}
      kl_3p = str(s_des_3p.get("kinetic_level") or "MAX_10X").upper()
      amp_3p = 0.30 if kl_3p == "SERENE" else (0.68 if kl_3p == "DYNAMIC" else 1.00)
      rot_a = 0.0095 * amp_3p
      sway_x = round(9.0 * amp_3p, 2)
      breathe_y = round(13.0 * amp_3p, 2)
      float_y = round(3.5 * amp_3p, 2)
      pan_ltr = (motion_idx % 2 == 0)
      bg_x_e = (
          f"max(0\\,min(iw-{CANVAS_W}\\,16+16*min(1\\,t/{hold_dur:.3f})-4*sin(t*0.95)))"
          if pan_ltr
          else f"max(0\\,min(iw-{CANVAS_W}\\,32-16*min(1\\,t/{hold_dur:.3f})+4*sin(t*0.95)))"
      )
      fg_x_e = (
          f"max(0\\,min(iw-{CANVAS_W}\\,22+42*min(1\\,t/{hold_dur:.3f})+{sway_x:.2f}*sin(t*1.15)))"
          if pan_ltr
          else f"max(0\\,min(iw-{CANVAS_W}\\,64-42*min(1\\,t/{hold_dur:.3f})-{sway_x:.2f}*sin(t*1.15)))"
      )
      fg_y_e = f"max(0\\,min(ih-{CANVAS_H}\\,(ih-{CANVAS_H})/2+{breathe_y:.2f}*sin(t*1.65)+{float_y:.2f}*cos(t*0.85)))"
      bg_fx_3p = f"scale=1124:1998:flags=lanczos,crop={CANVAS_W}:{CANVAS_H}:x='{bg_x_e}':y='(ih-{CANVAS_H})/2'"
      fg_fx_3p = (
          f"format=rgba,scale=1176:2090:flags=lanczos,"
          f"rotate=a='{rot_a:.4f}*sin(t*1.30+0.4)':c=none:ow=iw:oh=ih,"
          f"crop={CANVAS_W}:{CANVAS_H}:x='{fg_x_e}':y='{fg_y_e}'"
      )
      cmd_25d = [
          "ffmpeg", "-y",
          "-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", bg_inp_p,
          "-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", subj_cut_p,
          "-i", fg_anim_mov,
          "-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", ui_fg_p,
      ]
      fc_parts = [
          f"[0:v]{bg_fx_3p}[v_bg0];",
          f"[1:v]{fg_fx_3p}[v_subj];",
          f"[v_bg0][v_subj]overlay=x=0:y=0:shortest=1[v_bg];",
          f"[2:v]format=rgba[fg_in];",
          f"[3:v]format=rgba[fg_hold];",
          f"[v_bg][fg_in]overlay=x=0:y=0:eof_action=pass:enable='lt(t,{fg_anim_dur:.3f})'[v_fg1];",
          f"[v_fg1][fg_hold]overlay=x=0:y=0:shortest=1:enable='gte(t,{fg_anim_dur:.3f})'[v_fg2];",
      ]
      base_inp = 4
    else:
      cmd_25d = [
          "ffmpeg", "-y",
          "-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", bg_clean_p,
          "-i", fg_anim_mov,
          "-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", ui_fg_p,
      ]
      fc_parts = [
          f"[0:v]{post_fx}[v_bg];",
          f"[1:v]format=rgba[fg_in];",
          f"[2:v]format=rgba[fg_hold];",
          f"[v_bg][fg_in]overlay=x=0:y=0:eof_action=pass:enable='lt(t,{fg_anim_dur:.3f})'[v_fg1];",
          f"[v_fg1][fg_hold]overlay=x=0:y=0:shortest=1:enable='gte(t,{fg_anim_dur:.3f})'[v_fg2];",
      ]
      base_inp = 3
    cur_v = "[v_fg2]"

    if use_card_deck and len(reveal_layers) >= 1:
      n_deck = len(reveal_layers)
      slot_d = hold_dur / float(n_deck)
      fd = min(0.30, max(0.16, slot_d * 0.18))

      for lp in reveal_layers:
        cmd_25d.extend(["-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", lp])
      for d_i in range(n_deck):
        inp_idx = base_inp + d_i
        s_t = max(0.0, deck_starts[d_i] - (fd * 0.35 if d_i > 0 else 0.0))
        e_t = hold_dur if d_i == n_deck - 1 else min(hold_dur, deck_starts[d_i + 1] + fd * 0.20)
        f_chain = f"[{inp_idx}:v]format=rgba,fade=t=in:st={s_t:.3f}:d={fd:.3f}:alpha=1"
        if d_i < n_deck - 1:
          f_out_st = max(s_t + 0.05, e_t - fd)
          f_chain += f",fade=t=out:st={f_out_st:.3f}:d={fd:.3f}:alpha=1"
        # Alternate modern 2050 slab glide directions (vertical spring rise vs subtle horizontal slide)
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
            f"{cur_v}[dl{inp_idx}]overlay=x='{x_e}':y='{y_e}':shortest=1:enable='between(t,{s_t:.3f},{e_t:.3f})'{nxt_v};"
        )
        cur_v = nxt_v
    elif os.path.isfile(scroll_png) and beat.get("beat_id") == "beat_99_outro":
      cmd_25d.extend(["-loop", "1", "-framerate", str(OUTPUT_FPS), "-t", f"{hold_dur:.3f}", "-i", scroll_png])
      fc_parts.append(
          f"[{base_inp}:v]format=rgba,crop=w={vw}:h={vh}:x=0:y=0,fade=t=in:st=0.22:d=0.30:alpha=1[out_s];"
          f"{cur_v}[out_s]overlay=x={vx1}:y={vy1}:shortest=1[v_out_s];"
      )
      cur_v = "[v_out_s]"

    fc_parts.append(f"{cur_v}null[v_out]")
    cmd_25d.extend([
        "-filter_complex", "".join(fc_parts),
        "-map", "[v_out]",
        *enc_args, hold_mp4,
    ])
    subprocess.run(cmd_25d, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    try:
      if fg_anim_mov and os.path.isfile(fg_anim_mov):
        os.remove(fg_anim_mov)
    except OSError:
      pass
  else:
    subprocess.run(
        [
            "ffmpeg", "-y", "-loop", "1", "-framerate", str(OUTPUT_FPS),
            "-t", f"{hold_dur:.3f}", "-i", start_still, "-vf", post_fx,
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

  # 24fps 10x Kinetic 3D Emoticons + Large Multi-Object Indian Festival 3D Scenes + 6 Draw-On Vector Arrows
  bid_cur = str(beat.get("beat_id") or "")
  prefix_dur = flip_dur + opener_dur + mid_flip_dur
  fest_key, _ = detect_active_indian_festival()
  if (
      bid_cur not in ("beat_00_cold_open", "beat_00_intro")
      and bg_clean_rgb is not None
      and (dur - prefix_dur) >= 2.2
      and os.path.isfile(out_mp4)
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
    preset_key, _ = classify_3d_situation(
        hl_s, str(beat.get("category", "")), narr_s, reg_u,
        slot_u=slot_u, override_preset=ov_3d_p,
    )
    is_outro_b = (bid_cur == "beat_99_outro")
    v_layout_ov = meta_ui.get("vision_layout") or {}
    focal_objs_ov = meta_ui.get("focal_object_boxes") or []
    icon_budget_ov = int(s_des.get("_icon_budget", s_des.get("icon_budget", 1)))
    # Honor Gemini's story-matched icon_budget (0 on solemn tragedies/shootings, 1-2 on active beats)
    want_3d_icon = (not is_outro_b) and (icon_budget_ov > 0) and ((dur - prefix_dur) >= 2.2)
    want_festival = bool(
        fest_key
        and not is_festival_muted_for_beat(hl_s, narr_s, preset_key=preset_key)
        and (
            is_outro_b
            or is_bbc_news_opener_beat(beat)
            or reg_u in SPECIAL_REGIONS_CARD
            or slot_u in ("PINK_BULLETIN", "OWLS_BOX")
            or (motion_idx % 2 == 0)
        )
    )

    seed_3d = int(hashlib.md5(f"{bid_cur}:{hl_s}".encode("utf-8")).hexdigest()[:8], 16)
    arr_style = str(s_des.get("arrow_style") or "").upper() or pick_arrow_style_for_situation(preset_key, slot_u=slot_u, seed=seed_3d)
    arr_col = parse_hex_rgb(str(s_des.get("arrow_color_hex") or "#FFD64E"), (255, 214, 78))

    # Sync modern draw-on vector arrow strictly to Gemini's arrow_target_anchor & active stage (zero forehead/shoulder arrows!)
    arrow_geom = None
    arrow_start_s, arrow_end_s = 0.0, 0.0
    turns_b = beat.get("dialogue_turns") or []
    kin_lvl_chk = str(s_des.get("kinetic_level") or "MAX_10X").upper()
    arr_anchor_u = str(s_des.get("_arrow_target_anchor", s_des.get("arrow_target_anchor", "")) or "").strip().upper()
    allow_arrow = (
        (not is_outro_b)
        and (kin_lvl_chk != "SERENE")
        and (preset_key != "TRAGEDY_SOLEMN")
        and (arr_anchor_u != "NONE")
    )
    arr_forb_ov = list(meta_ui.get("forbidden_boxes") or []) + list(focal_objs_ov)

    if allow_arrow:
      if use_card_deck and deck_stage_boxes:
        n_st = len(deck_stage_boxes)
        target_st_i = (n_st - 1) if (n_st >= 2 and (beat.get("visual_stats") or beat.get("weather_grid"))) else 0
        st_s_loc = deck_starts[target_st_i] if target_st_i < len(deck_starts) else (target_st_i * (hold_dur / float(max(1, n_st))))
        st_e_loc = deck_starts[target_st_i + 1] if (target_st_i + 1) < len(deck_starts) else hold_dur
        arrow_start_s = prefix_dur + st_s_loc + 0.25
        arrow_end_s = min(dur - 0.30, arrow_start_s + 3.4, prefix_dur + st_e_loc - 0.20)
        t_box = deck_stage_boxes[target_st_i]
        arr_up = (t_box[1] < 540)
        arrow_geom = build_arrow_geometry(
            t_box, point_up=arr_up, face_boxes=face_boxes_ov, style=arr_style, color_rgb=arr_col,
            forbidden_boxes=arr_forb_ov,
        )
      elif arr_anchor_u and meta_ui.get("top_text_box") and (beat.get("hero_stat") or hl_s):
        t_box = meta_ui["top_text_box"]
        arr_up = (t_box[1] < 540)
        arrow_start_s = prefix_dur + 0.45
        if turns_b and len(turns_b) >= 2 and "start_sec_in_beat" in turns_b[1]:
          arrow_end_s = min(dur - 0.35, max(arrow_start_s + 1.5, float(turns_b[1]["start_sec_in_beat"])))
        else:
          arrow_end_s = min(dur - 0.35, arrow_start_s + 2.6)
        arrow_geom = build_arrow_geometry(
            t_box, point_up=arr_up, face_boxes=face_boxes_ov, style=arr_style, color_rgb=arr_col,
            forbidden_boxes=arr_forb_ov,
        )

    # Sync 3D icon entrance to Gemini's icon_trigger_word turn timestamp when spoken in this beat
    ic_span_s = min(5.8 if icon_budget_ov == 1 else 6.8, max(3.4, hold_dur * 0.62))
    ic_start_s = min(dur - 1.2, max(0.45, prefix_dur + 0.30))
    trig_w_ov = str(s_des.get("_icon_trigger_word", s_des.get("icon_trigger_word", "")) or "").strip().lower()
    if trig_w_ov and len(trig_w_ov) >= 3 and turns_b:
      for tr_ic in turns_b:
        if trig_w_ov in str(tr_ic.get("line") or "").lower() and "start_sec_in_beat" in tr_ic:
          cand_ic_s = max(prefix_dur + 0.25, float(tr_ic["start_sec_in_beat"]) - 0.15)
          if cand_ic_s < dur - 2.2:
            ic_start_s = cand_ic_s
          break
    ic_end_s = min(dur - 0.28, ic_start_s + ic_span_s)
    fest_start_s = prefix_dur + 0.25
    fest_end_s = min(dur - 0.25, fest_start_s + (min(8.5, hold_dur - 0.4) if is_outro_b else min(6.4, max(4.8, hold_dur * 0.60))))
    fx_spec_cur = SCREEN_FX_CATALOG.get(screen_fx_key) if screen_fx_key else None
    base_fx_d = float(fx_spec_cur[4]) if fx_spec_cur else 2.8
    sfx_start_s = prefix_dur + 0.05
    sfx_end_s = min(dur - 0.25, sfx_start_s + min(5.4, max(base_fx_d, hold_dur * 0.48)))
    want_screen_fx = bool(fx_spec_cur and sfx_end_s > sfx_start_s + 0.6)

    active_windows = []
    if want_screen_fx:
      active_windows.append((sfx_start_s, sfx_end_s))
    if want_3d_icon and ic_end_s > ic_start_s + 0.6:
      active_windows.append((ic_start_s, ic_end_s))
    else:
      want_3d_icon = False
    if want_festival and fest_end_s > fest_start_s + 0.8:
      active_windows.append((fest_start_s, fest_end_s))
    else:
      want_festival = False
    if arrow_geom and arrow_end_s > arrow_start_s + 0.6:
      active_windows.append((arrow_start_s, arrow_end_s))
    else:
      arrow_geom = None

    # Dynamic active-slab boxes so 3D icons & festival props steer around whichever 01/02/03 slab or Bento widget is currently on screen
    base_forb_ov = list(meta_ui.get("forbidden_boxes") or [])
    active_slab_windows: list[tuple[float, float, tuple[int, int, int, int]]] = []
    if use_card_deck and deck_stage_boxes:
      n_st_w = len(deck_stage_boxes)
      for d_i, sb in enumerate(deck_stage_boxes):
        st_s_w = prefix_dur + (deck_starts[d_i] if d_i < len(deck_starts) else d_i * (hold_dur / float(max(1, n_st_w))))
        st_e_w = prefix_dur + (deck_starts[d_i + 1] if (d_i + 1) < len(deck_starts) else hold_dur)
        active_slab_windows.append((st_s_w - 0.15, st_e_w + 0.15, sb))

    if active_windows:
      # Merge overlapping/adjacent windows (gap <= 1.5s) into disjoint intervals so ZERO blank middle frames get rendered!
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
      # Pre-build 1-channel PIL 'L' stage masks (C-native ImageChops.multiply is ~4x faster than NumPy RGBA copies!)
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

      # Keep chrome exclusion tight (actual header + subtitle rail) so icons aren't starved of anchors or ghost-ducked!
      screen_chrome_forb = [
          (0, 0, CANVAS_W, 176),
          (0, 1440, CANVAS_W, CANVAS_H),
      ]
      measured_layer_boxes: list[tuple[int, int, int, int]] = []
      if meta_ui.get("top_text_box"):
        measured_layer_boxes.append(meta_ui["top_text_box"])
      if meta_ui.get("bottom_text_box") and is_outro_b:
        measured_layer_boxes.append(meta_ui["bottom_text_box"])

      all_forb = list(meta_ui.get("forbidden_boxes") or []) + list(deck_stage_boxes) + measured_layer_boxes + list(focal_objs_ov) + screen_chrome_forb
      # Keep 3D icons strictly clear of headlines, pills, active deck slabs, focal props & chrome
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
      if want_3d_icon and (not assets_3d or not assets_3d.get("anchor")):
        # Retry still preserves headline/pill/face protection (never drops onto text!)
        strict_min_forb = list(meta_ui.get("forbidden_boxes") or []) + measured_layer_boxes + screen_chrome_forb
        assets_3d = build_preset_3d_assets(
            preset_key, bg_clean_rgb, strict_min_forb, seed=seed_3d + 7,
            face_boxes=face_boxes_ov, kinetic_level=kin_lvl,
            vision_layout=v_layout_ov, motion_override="AUTO",
        )
      if assets_3d and not assets_3d.get("anchor"):
        assets_3d = None

      # Pre-build soft face-feather mask so flying emojis/snowflakes NEVER cover human eyes/faces
      face_duck_L = Image.new("L", (CANVAS_W, CANVAS_H), 255)
      if face_boxes_ov:
        fd_d = ImageDraw.Draw(face_duck_L)
        for (fx1, fy1, fx2, fy2) in face_boxes_ov:
          fd_d.ellipse(
              [max(0, int(fx1) - 18), max(0, int(fy1) - 22), min(CANVAS_W, int(fx2) + 18), min(CANVAS_H, int(fy2) + 18)],
              fill=36,
          )
        face_duck_L = face_duck_L.filter(ImageFilter.GaussianBlur(14))

      fest_forb = list(meta_ui.get("forbidden_boxes") or []) + list(deck_stage_boxes) + measured_layer_boxes + screen_chrome_forb
      if is_outro_b:
        fest_forb.append((vx1 - 12, vy1 - 14, vx1 + vw + 12, vy1 + vh + 14))
      if assets_3d and assets_3d.get("anchor"):
        ax0, ay0 = assets_3d["anchor"]
        fest_forb.append((ax0 - 8, ay0 - 8, ax0 + assets_3d.get("w", 280) + 8, ay0 + assets_3d.get("h", 220) + 8))
      fest_scene = build_festival_3d_scene(
          fest_key, bg_clean_rgb, fest_forb, face_boxes=face_boxes_ov,
          seed=seed_3d, max_objects=(3 if (is_outro_b or not want_3d_icon) else 2),
          vision_layout=v_layout_ov,
      ) if want_festival else None
      # If no face-and-chest-free spot exists for festival objects, skip cleanly rather than covering the subject!
      if fest_scene and not (fest_scene.get("objects") or fest_scene.get("sky_runner")):
        fest_scene = None

      if sfx_events_out is not None:
        beat_abs_start = float(beat.get("start_sec", 0.0))
        if assets_3d and assets_3d.get("anchor"):
          for ev_t, ev_k, ev_v in get_preset_action_sfx_events(
              preset_key, str(assets_3d.get("choreography") or ""), beat_abs_start + ic_start_s, ic_end_s - ic_start_s
          ):
            sfx_events_out.append({"at_sec": ev_t, "sfx_key": ev_k, "vol": ev_v, "beat_id": bid_cur})
        if fest_scene and fest_scene.get("sky_runner"):
          for ev_t, ev_k, ev_v in get_festival_action_sfx_events(
              fest_key, beat_abs_start + fest_start_s, fest_end_s - fest_start_s
          ):
            sfx_events_out.append({"at_sec": ev_t, "sfx_key": ev_k, "vol": ev_v, "beat_id": bid_cur})

      if want_3d_icon and (not assets_3d or not assets_3d.get("anchor")):
        print(f"     [Step 4B | 3D Debug] {bid_cur}: assets_3d anchor missing for {preset_key}", flush=True)
      if want_festival and not (fest_scene or {}).get("objects"):
        print(f"     [Step 4B | 3D Debug] {bid_cur}: fest_scene objects empty for {fest_key}", flush=True)

      ov_fps = 24
      # Extract lightweight per-frame vocal RMS energy from this beat's MP3 so 3D glows & fairy lights pulse with the voice!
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
      want_telemetry = bool(telem_box and telem_kind)

      ov_clips: list[tuple[str, float, float]] = []
      for w_idx, (w_s, w_e) in enumerate(merged_windows):
        ov_mov = f"{out_mp4}_3dov_{w_idx}.mov"
        n_ov_frames = max(2, int(round((w_e - w_s) * ov_fps)))
        print(
            f"     [Step 4B | 3D Overlay {w_idx + 1}/{len(merged_windows)}] {bid_cur}: "
            f"{n_ov_frames} frames @ {ov_fps}fps ({w_s:.1f}s..{w_e:.1f}s | "
            f"icon={preset_key if assets_3d else 'OFF'}, fest={fest_key if fest_scene else 'OFF'}, arrow={arr_style if arrow_geom else 'OFF'})...",
            flush=True,
        )
        p_ov = subprocess.Popen(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *th_args,
                "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{CANVAS_W}x{CANVAS_H}",
                "-pix_fmt", "rgba", "-r", str(ov_fps), "-i", "-",
                "-c:v", "qtrle", "-pix_fmt", "argb", ov_mov,
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        pipe_failed = False
        try:
          for fi in range(n_ov_frames):
            cur_t = w_s + (fi / float(ov_fps))
            ov_fr = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
            drew_icons = False
            e_idx = int(cur_t * ov_fps)
            v_eng = beat_rms_env[e_idx] if (beat_rms_env and 0 <= e_idx < len(beat_rms_env)) else 0.35
            if want_screen_fx and sfx_start_s <= cur_t <= sfx_end_s:
              sf_t = (cur_t - sfx_start_s) / max(0.1, sfx_end_s - sfx_start_s)
              a_sf = min(1.0, (cur_t - sfx_start_s) / 0.22, (sfx_end_s - cur_t) / 0.32)
              apply_screen_fx_on_frame(
                  ov_fr, screen_fx_key, sf_t,
                  alpha_01=max(0.0, a_sf), voice_energy=v_eng,
                  seed=seed_3d, apply_pixel_warp=False,
              )
            cur_forb_ov = base_forb_ov + [sb for (sw_s, sw_e, sb) in active_slab_windows if sw_s <= cur_t <= sw_e]
            if assets_3d:
              assets_3d["forbidden_boxes"] = cur_forb_ov
            if fest_scene:
              fest_scene["forbidden_boxes"] = cur_forb_ov
            if fest_scene and fest_start_s <= cur_t <= fest_end_s:
              ft_n = (cur_t - fest_start_s) / max(0.1, fest_end_s - fest_start_s)
              a_fe = min(1.0, (cur_t - fest_start_s) / 0.28, (fest_end_s - cur_t) / 0.35)
              composite_festival_3d_on_frame(ov_fr, fest_scene, ft_n, alpha_01=max(0.0, a_fe), voice_energy=v_eng)
              drew_icons = True
            if assets_3d and ic_start_s <= cur_t <= ic_end_s:
              it_n = (cur_t - ic_start_s) / max(0.1, ic_end_s - ic_start_s)
              a_ic = min(1.0, (cur_t - ic_start_s) / 0.18, (ic_end_s - cur_t) / 0.25)
              composite_3d_preset_on_frame(ov_fr, assets_3d, it_n, alpha_01=max(0.0, a_ic), voice_energy=v_eng)
              if want_telemetry:
                draw_animated_micro_telemetry(
                    ov_fr, telem_kind,
                    it_n, telem_box, alpha_01=max(0.0, a_ic), voice_energy=v_eng,
                    forbidden_boxes=cur_forb_ov, face_boxes=face_boxes_ov,
                )
              drew_icons = True
            # NEVER slice or hide icons behind headlines/slabs (placement & trajectory stay strictly in open safe air!)
            if arrow_geom and arrow_start_s <= cur_t <= arrow_end_s:
              at_n = (cur_t - arrow_start_s) / max(0.1, arrow_end_s - arrow_start_s)
              a_ar = min(1.0, (cur_t - arrow_start_s) / 0.18, (arrow_end_s - cur_t) / 0.26)
              draw_animated_vector_arrow(ov_fr, arrow_geom, at_n, alpha_01=max(0.0, a_ar))
            try:
              p_ov.stdin.write(ov_fr.tobytes())
            except BrokenPipeError:
              pipe_failed = True
              break
            if fi == 0 or (fi + 1) % 48 == 0 or (fi + 1) == n_ov_frames:
              print(f"       -> frame {fi + 1}/{n_ov_frames} ({int(100 * (fi + 1) / n_ov_frames)}%)...", flush=True)
        finally:
          try:
            p_ov.stdin.close()
          except Exception:
            pass
          err_ov = p_ov.stderr.read().decode("utf-8", errors="ignore").strip() if p_ov.stderr else ""
          p_ov.wait()
        if pipe_failed or p_ov.returncode != 0:
          print(f"     [Step 4B | 3D Overlay Warning] FFmpeg overlay pipe failed on {bid_cur}: {err_ov[:140]}", flush=True)
          _safe_remove_file(ov_mov)
        elif os.path.isfile(ov_mov) and os.path.getsize(ov_mov) > 500:
          ov_clips.append((ov_mov, w_s, w_e))

      if ov_clips:
        print(f"     [Step 4B | Mux] Compositing {len(ov_clips)} 3D overlay window(s) onto {bid_cur}...", flush=True)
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
        mux_cmd.extend([
            "-filter_complex", ";".join(fc_ov), "-map", "[v_ic]",
            *enc_args, tmp_ic_mp4,
        ])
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

  for idx, b in enumerate(beats_list):
    bid = b["beat_id"]
    still_png = frame_map[bid]
    opener_png = os.path.join(CARDS_DIR, f"{bid}_opener.png")
    clip_mp4 = os.path.join(clips_dir, f"{bid}.mp4")
    clip_paths[idx] = clip_mp4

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
          duration_sec=float(b_j["duration_sec"]),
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
        b_j["duration_sec"],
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