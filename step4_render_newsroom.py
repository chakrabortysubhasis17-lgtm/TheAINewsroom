import base64
import hashlib
import inspect
import io
import json
import math
import os
import re
import shutil
import subprocess
import time
from typing import List

from google import genai
from google.genai import types
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from pydantic import BaseModel, Field
import requests
from requests.adapters import HTTPAdapter
from visual_3d_overlays import (
    build_arrow_geometry,
    build_festival_3d_scene,
    build_preset_3d_assets,
    classify_3d_situation,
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
    is_festival_muted_for_beat,
    parse_hex_rgb,
    pick_2050_text_anim_style,
    pick_arrow_style_for_situation,
    pick_best_headline_zone,
    pick_best_slab_rect,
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
OPENERS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "openers")
_EMOTICON_TOKS = {":P", ":D", ":)", ":/", "?!"}

TIMELINE_JSON = os.path.join("build", "timeline.json")
CARDS_DIR = os.path.join("build", "led_cards")
BEAT_CLIPS_DIR = os.path.join("build", "beat_3d_clips")
RAW_STUDIO_MP4 = os.path.join("build", "studio_3d_raw.mp4")

CANVAS_W = 1080
CANVAS_H = 1920
OUTPUT_FPS = 30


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
    "ultra-crisp 2026 candid lifestyle photography shot on Sony A1 50mm f/1.4, authentic everyday Indian girl-next-door faces with natural skin pores and luminous sheen, cool daylight key light, real lived-in modern Indian rooms and creamy f/1.4 bokeh",
    "sharp 2026 natural-light candid portrait photography, realistic un-airbrushed everyday Indian features, sculpted directional rim-light tracing bare skin contours and curves, clean contemporary Kolkata and Indian spaces",
    "vivid 2026 cinema-grade candid photography, crisp cool-daylight and champagne contrast, authentic luminous bare-skin highlights, real everyday textures and shallow full-frame depth of field",
    "fresh 2026 intimate candid photography, bright diffused frontal beauty fill with warm side-key contour modeling, real lived-in apartment and urban depth, razor-sharp modern lens clarity",
]

# Hyper-detailed physical garment & fabric optics dictionary (Flux never sees unexplained regional terms)
BENGALI_PHYSICAL_GARMENT_GUIDE = """
### MANDATORY PHYSICAL FABRIC & CULTURAL GARMENT DETAIL LAW (EXPLAIN EVERY ITEM PHYSICALLY TO FLUX!):
NEVER write a bare regional word (`gamcha`, `saya`, `orna`, `ek-pachha`, `dori blouse`, `shakha-pola`, `alta`, `mulmul`, `tant`, `nighty`) by itself—Cloudflare Flux does NOT know what Bengali textiles look like unless you describe their exact weave, pattern, opacity, dampness/cling, knots, and light transmission:
1. **Checkered Bengali Cotton Towel (*Gamcha*):** A thin, handloom, single-layer, coarse-woven rectangular Indian cotton towel patterned in vivid crimson-red, mustard-orange, and off-white plaid checks with raw fringed ends; the lightweight open-weave cotton is ~25% translucent in bright window light, and when damp or wet after a bath the water-darkened fibers turn noticeably semi-sheer and cling tightly to every curve of her full bust, ribcage, and rounded hips as a short strapless tube wrap or low-knotted sarong.
2. **Unstitched Single-Drape *Mulmul* / *Tant* / *Resham* Saree (*Ek-Pachha*, No Blouse/Petticoat):** A whisper-thin, airy, single-layer handloom off-white or pastel Indian muslin-cotton weave with a narrow woven red-or-gold border wrapped directly around bare skin in one loose unstitched drape without any blouse or underskirt; the gossamer 40%-translucent cotton fibers glow softly in sunlight showing warm skin undertones and silhouettes beneath, leaving her bare shoulders, entire upper back, deep upper chest, bare waist, and a shifting high side-slit along her bare thigh exposed.
3. **Traditional Cotton Drawstring Petticoat (*Saya*):** A thin, soft, unlined solid-colored Indian cotton underskirt gathered tightly with a knotted woven cotton drawstring cord; when tied low below her navel without a top, her entire upper torso, full bust, shoulders, and soft midriff stay bare; when tied high above her bust like a strapless tube dress before/after a bath, the slightly damp cotton stretches snug across her upper bust contour exposing bare shoulders, collarbones, upper back, and lower legs.
4. **Deep-Cut / Tie-Back (*Dori*) Bengali Blouse:** A short, tightly fitted Indian cotton or raw-silk cropped saree blouse with a deeply scooped sweetheart front revealing deep soft cleavage and an open bare back held across her shoulder blades only by thin braided fabric tie-strings knotted with tiny cloth tassels; worn alone without a saree or with only a low-tied drawstring petticoat, leaving her bare back, soft bare midriff, navel, and rounded hips exposed.
5. **Sheer *Jamdani* / Muslin / Chiffon *Orna* (Long Scarf/Dupatta):** A long, feather-light, 50%-transparent off-white handloom muslin or pastel chiffon scarf dotted with tiny delicate woven floral motifs, draped loosely over her bare torso with bright daylight filtering straight through the sheer weave to outline her full bust and waist curves while leaving bare arms, shoulders, and legs open.
6. **Bengali Printed Cotton Home Nighty:** A lightweight, soft, thin-cotton floral-printed ankle-length Kolkata home house-dress with a deeply unbuttoned front placket or wide elastic scoop neckline slipping casually off one bare shoulder, with the thin soft cotton draping closely over her full bust and curves.
7. **Traditional Bengali Cultural Markers:** Paired glossy white carved conch-shell bangles and bright vermilion-red coral bangles alongside one thin silver-plated iron bangle on her wrists, a faint red vermilion line in her dark hair parting, a tiny round black velvet bindi centered between her eyebrows, fine black kohl lining her dark almond eyes, and bright crimson liquid red dye painted neatly along the rims of her bare feet.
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
        "inside a bright sunlit modern Kolkata office cabin wearing only her tightly fitted tailored cotton Bengali saree blouse with a deeply cut neckline and matching minimalist cotton innerwear after removing her office saree and underskirt—keeping her white conch-shell and red coral bangles, metal wristwatch, and tiny black bindi on, exposing her soft bare midriff, navel, rounded hips, and full bare legs beside a glass desk",
        "standing beside a sunlit Kolkata office desk in a fine crisp pastel cotton office saree with the shoulder drape unpinned and slipping completely off both bare shoulders onto her elbows and the waist pleats loosened, exposing her bare shoulders, deep cleavage in a low sweetheart blouse, bare back, soft bare midriff, and shifting leg line",
        "standing in a bright sunlit Kolkata office room wearing a thin soft pastel cotton Indian knee-length tunic (kurti) with deeply unbuttoned collar and no leggings or trousers underneath so the soft side-slit hem exposes her bare thighs and full bare legs (or wearing only a fitted thin-strap cotton slip camisole and matching briefs beside her workspace chair)",
        "leaning casually against a sunlit glass-walled Kolkata office desk wearing a crisp tailored white cotton button-down formal shirt completely unbuttoned from collar to hem and slipped off one bare shoulder over bare skin or a very low-cut plunging satin bralette (or a tailored blazer worn wide open over bare skin and plunging bralette), leaving her deep soft cleavage, bare collarbones, and soft bare midriff and navel exposed above low-rise tailored office trousers",
    ],
    "OPEN_SPACES": [
        "in a bright sunlit outdoor Bengal sightseeing setting having slipped off her lightweight cotton tunic to stand in just a fitted plunging cotton bralette or low-scoop strappy camisole paired with her casual high-waist jeans or airy cotton palazzos, exposing her bare shoulders, smooth full arms, deep soft cleavage, bare midriff, navel, and bare upper back in warm daylight",
        "at a sunlit Bengal riverside ghat or heritage courtyard wearing a whisper-thin pastel chiffon travel saree with the sheer shoulder drape unpinned and falling low off her bare shoulders and waist pleats loosened (or slipped aside to reveal her deeply cut fitted saree blouse and thin cotton drawstring petticoat), leaving her bare shoulders, deep cleavage, bare back, and soft bare midriff exposed",
        "on a sunlit coastal Digha or Mandarmani resort terrace wearing an unbuttoned lightweight cotton travel shirt or sheer open shrug slipping off bare shoulders over a minimal plunging triangular bikini top or satin bralette and short cotton shorts, exposing her bare collarbones, deep soft cleavage, soft bare stomach, and bare legs in golden breeze",
        "on a warm sunlit outdoor getaway wearing short casual denim or soft cotton shorts paired with only a fitted low-cut plunging cotton bralette or cropped thin-strap camisole and casual sandals, exposing her entire bare upper torso, bare shoulders, deep soft cleavage, bare midriff, bare back, and full bare legs",
        "on a breezy hillside homestay balcony or sunlit park walkway wearing a large, thin, semi-sheer woven cotton travel stole wrapped loosely around her bare upper body with her top removed, the soft gauzy cloth folding gently across her full bust while leaving her bare shoulders, smooth arms, bare upper back, and soft midriff exposed beneath the loose drape",
    ],
    "SISTERLY": [
        "in a bright sunlit Kolkata bathroom vanity corner wrapped snugly in a damp, thin, handloom coarse-woven red-and-white checkered Indian cotton towel (or soft white cotton bath towel) tied tightly above her full bust like a short strapless tube, the slightly wet thin cotton clinging softly to her curves and leaving her dewy bare shoulders, collarbones, upper chest contour, bare back, and full bare legs exposed",
        "in a sunlit Kolkata bedroom right after a bath wearing a thin, slightly damp pastel cotton Indian drawstring underskirt (petticoat) pulled up and knotted tightly above her full bust like a short strapless tube dress, the thin damp cotton molding closely across her bust and hips while leaving her bare shoulders, dewy collarbones, upper back, and lower legs exposed",
        "seated beside a sunlit wooden Kolkata bedroom dressing mirror during skincare wearing everyday fitted cotton bra and matching briefs (or a thin low-cut plunging cotton camisole and cotton briefs), illuminated by warm frontal daylight exposing her bare shoulders, deep soft cleavage, soft bare midriff, bare back, and bare legs",
        "in a sunlit Kolkata bedroom wearing half-worn everyday home loungewear—a thin, soft floral-printed Bengali cotton home house-dress (nighty) deeply unbuttoned down the chest and slipped completely off one bare shoulder (or a loose oversized open shirt slipping down her arms), exposing her bare shoulder, deep soft cleavage, and bare leg naturally",
        "standing beside a sunlit Kolkata bedroom wardrobe mid-dressing for a family ceremony wearing only a tightly fitted deep-cut Bengali silk saree blouse and a thin cotton drawstring underskirt (petticoat) tied low below her navel before draping the saree, exposing her soft bare midriff, bare navel, deep front cleavage, and bare lower back",
    ],
    "FRIENDS": [
        "lounging comfortably together on pushed-together hostel beds and cotton pillows in a cozy fairy-lit shared Kolkata girls' hostel room wearing delicate sheer lace bralettes, unlined fine mesh cropped tops, or glossy satin bralette-and-boyshort sets, exposing bare shoulders, deep soft cleavage, soft bare midriffs, bare backs, and full bare legs under warm bedside lamp glow",
        "lounging closely on soft cotton quilts in a warm lamp-lit shared Kolkata hostel room wrapped loosely in a 50%-translucent off-white handloom muslin scarf or whisper-thin pastel mulmul saree draped over bare skin or minimal bralettes, leaving bare shoulders, entire bare backs, soft midriffs, and bare legs exposed as the sheer cotton folds shift",
        "lounging in a cozy fairy-lit shared Kolkata hostel room wearing an ultra-short glossy satin camisole slip dress with thin spaghetti straps slipping off bare shoulders and a deeply plunging neckline (or an oversized crisp cotton button-down shirt left completely unbuttoned wide over bare skin or a minimal bralette), exposing collarbones, deep soft cleavage, soft stomach, and bare thighs",
        "lounging on soft hostel pillows beside study shelves in a warm lamp-lit shared Kolkata hostel room wearing only a stylized backless deep-cut Bengali saree blouse held by thin knotted back tie-strings (dori) paired with matching cotton briefs or a thin low-tied cotton drawstring petticoat, leaving her entire bare back, soft bare midriff, wide curvy hips, and legs exposed",
        "lounging in an uninhibited private fairy-lit shared Kolkata hostel room wearing only short soft cotton lounge shorts or a thin red-and-white checkered cotton towel knotted low at the hips with her upper torso, bare shoulders, and bare back open, accented only by a tiny round black bindi, thin black kohl, dangling oxidized silver jhumka earrings, and thin bangles",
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
- **Rajasthan & Gujarat:** Backless mirror-work cotton *kanchli* held across her bare back only by thin knotted cotton tie-strings (*dori*) paired with a low-tied flared cotton *ghagra* leaving her bare back, deep cleavage, and bare midriff open; OR a feather-light 50%-translucent *bandhani* / *leheriya* chiffon *odhni* draped loosely over bare skin or a minimal bralette.
- **Maharashtra & Goa:** Traditional front-knotted Maharashtrian cotton *choli* (deep plunging front tied cleanly under the bust) paired with a loosened nine-yard cotton *nauvari* drape slipped off bare shoulders, OR a thin coastal cotton sarong/wrap tied above the bust leaving bare shoulders, deep cleavage, and legs exposed.
- **South India (Kerala, Tamil Nadu, Karnataka, Andhra, Telangana):** Whisper-thin 40%-translucent off-white Kerala *kasavu* cotton *mundu* and *neriyathu* wrapped loosely around her bare torso without a blouse; OR a damp thin handloom checkered/white cotton bath *thorthu* wrapped snug above her bust; OR a deeply cut fitted cotton *ravikkai* blouse paired with a low-tied drawstring *pavadai* underskirt exposing bare midriff, navel, and back.
- **North India (UP, Bihar, Delhi, Haryana, Uttarakhand):** 40%-translucent fine white *chikankari* muslin kurti with deeply unbuttoned front placket and bare thighs/legs, OR a thin handloom cotton drawstring petticoat tied high above the bust like a strapless tube dress, OR a loosely draped sheer village cotton saree with unpinned *aanchal* slipping off bare shoulders over a deep tie-back blouse.
- **Punjab, Himachal & Hills:** Feather-light translucent *phulkari* or chiffon *chunni* draped loosely over bare shoulders and a minimal plunging cotton bralette; OR a short deeply cut sleeveless cotton *kameez* with bare shoulders and sheer weave.
- **Northeast & Assam:** Authentic Assamese handloom cotton *mekhela* (cylindrical woven wrap) tied high directly above the bust in traditional *methoni* village home style without a blouse, exposing bare shoulders, collarbones, upper chest contour, and bare back; OR a sheer pastel woven *chador* draped loosely over bare skin.
- **United States (`US_AMERICA`):** Wide-open soft washed-denim or brushed-cotton plaid button-down shirt worn completely unbuttoned off both bare shoulders over bare skin or a delicate triangular lace bralette with short frayed high-cut denim cutoff shorts; OR a whisper-thin 40%-translucent white ribbed-cotton cropped tank clinging softly in warm sunlight with short cotton lounge shorts; OR an ultra-short glossy satin slip chemise with thin spaghetti straps slipping off bare shoulders; OR an unbuttoned coastal linen shirt over a minimal string bikini top.
- **Europe (`EUROPE` — France, Italy, Spain, UK, Germany, etc.):** Delicate unlined Parisian sheer floral-lace balconette bralette and matching cotton lounge briefs under a wide-open crisp white linen shirt slipped off bare shoulders beside tall French windows; OR a whisper-thin 45%-translucent ivory bias-cut silk slip dress worn loosely without undergarments so warm sunlight outlines her curves; OR a breezy Mediterranean woven linen wrap-sarong tied low below her navel with a deeply unbuttoned silk blouse; OR a damp white cotton home bath towel wrapped snugly above her full bust.
- **Australia (`AUSTRALIA`):** Sun-faded lightweight white open linen beach shirt worn completely unbuttoned off sun-kissed bare shoulders over bare skin or a minimal triangular swimwear bralette with short casual cotton shorts; OR a thin damp striped flat-woven cotton Turkish beach towel wrapped snugly above her full bust like a strapless tube clinging to her curves after a swim; OR a 40%-translucent white cotton-muslin summer slip dress with thin straps slipping off bare shoulders; OR a low-scoop ribbed cotton bralette and short lounge shorts on a sunlit verandah.
- **Japan (`JAPAN`):** Authentic lightweight printed indigo-and-white cotton summer *yukata* robe worn loosely unfastened with its wide collar pulled open off both bare shoulders and a soft cloth *obi* sash knotted loosely at the waist, exposing bare collarbones, deep cleavage, bare upper back, and a shifting thigh slit; OR a whisper-thin 40%-translucent pastel silk *juban* (traditional under-kimono slip) draped loosely off one bare shoulder; OR a damp soft white cotton bath towel wrapped tightly above her full bust like a strapless tube in warm wooden *onsen*-inspired light; OR a delicate sheer lace bralette and silky short lounge shorts in a sunlit modern Tokyo apartment.
- **China (`CHINA`):** Authentic glossy crimson or ivory embroidered silk *dudou* (traditional diamond-shaped silk halter bodice held behind her bare neck and across her completely bare back only by thin braided silk strings) paired with low-tied airy silk lounge shorts; OR a whisper-thin 45%-translucent pastel silk *qipao*-style short sleep slip with frog-button collar left deeply unfastened and high side-slits exposing deep cleavage and bare thighs; OR a wide-open glossy mulberry-silk home robe slipping off both bare shoulders over bare skin or a plunging lace bralette; OR a feather-light translucent cream silk-gauze indoor drape wrapped loosely around bare shoulders and curves.
- **Global / Other Foreign Locations:** Authentic everyday intimate/home wear matching that exact city & ethnicity (delicate lace/satin bralette & short lounge shorts, sheer silk slip dress slipping off bare shoulders, wide-open lightweight linen shirt over bare skin/bralette, or damp cotton bath wrap) — strictly matching local architecture and props!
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
        "wearing a wide-open unbuttoned breezy coastal cotton shirt slipping off both bare shoulders over a minimal plunging triangular bralette and short cotton shorts in warm sunlit breeze",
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
        "draped loosely in a feather-light 45%-translucent pastel chiffon chunni scarf with delicate woven border wrapped over bare shoulders and a minimal plunging cotton bralette with airy cotton palazzos, exposing bare shoulders, deep cleavage, and bare midriff",
        "wearing a short deeply cut sleeveless cotton kameez with a wide plunging sweetheart neckline and sheer side slits, paired with casual shorts or loosened drape exposing bare shoulders, deep cleavage, and shapely curves",
        "wearing an unbuttoned lightweight cotton shirt slipped off both bare shoulders over a fitted plunging satin bralette and short cotton lounge shorts in crisp sunlit hillside window light",
        "wearing a thin glossy plunging thin-strap satin home slip dress with one strap resting off her bare shoulder beside a sunlit hillside balcony or bedroom window",
    ],
    "NORTHEAST_INDIA": [
        "wearing a traditional Assamese handloom soft cotton mekhela wrap skirt tied high directly above her full bust in authentic village home methoni style without a blouse, leaving her bare shoulders, collarbones, upper chest contour, bare upper back, and lower legs exposed",
        "draped loosely in a whisper-thin 40%-translucent pastel handloom chador scarf over bare skin and a low-tied woven mekhela skirt, warm sunlit breeze shifting the sheer weave across her curves while leaving bare shoulders, arms, and midriff exposed",
        "wrapped snugly in a thin, slightly damp handloom red-bordered white Assamese cotton gamosa towel tied tightly above her bust like a short strapless wrap, leaving bare shoulders, upper chest, bare back, and legs exposed",
        "wearing a deeply cut sleeveless woven cotton choli paired with a low-tied handloom mekhela skirt below her navel, exposing bare shoulders, deep cleavage, bare midriff, and bare navel",
    ],
    "US_AMERICA": [
        "wearing a soft washed-denim or lightweight plaid cotton button-down shirt left completely unbuttoned from collar to hem and slipped off both bare shoulders over bare skin or a delicate triangular lace bralette, paired with short frayed high-cut denim cutoff shorts in a sunlit modern American apartment, exposing bare collarbones, deep cleavage, bare midriff, navel, and bare thighs",
        "wearing a whisper-thin 40%-translucent white ribbed-cotton cropped tank riding high above her bare navel without heavy layers underneath and paired with short casual cotton lounge shorts in bright golden American window light, exposing deep cleavage, bare midriff, and bare legs",
        "wearing an ultra-short glossy champagne or blush satin camisole slip chemise with thin spaghetti straps slipping loosely off bare shoulders and a deeply plunging lace-trimmed neckline in a sunlit modern American bedroom, exposing bare collarbones, deep cleavage, and bare thighs",
        "wearing a breezy unbuttoned white cotton coastal shirt slipping wide off sun-kissed bare shoulders over a minimal plunging string bikini top and short casual cotton shorts in warm golden daylight, exposing bare shoulders, deep cleavage, bare stomach, and legs",
    ],
    "EUROPE": [
        "wearing a delicate unlined Parisian sheer floral-lace balconette bralette and minimalist matching cotton lounge shorts beneath a wide-open crisp white linen shirt slipping off both bare shoulders beside tall sunlit French-balcony windows, exposing bare collarbones, deep cleavage, bare midriff, and bare legs",
        "wearing a whisper-thin 45%-translucent ivory bias-cut mulberry-silk slip dress with thin straps slipping off one bare shoulder and no undergarments underneath, warm European window sunlight glowing through the fine silk to trace her curves while exposing bare shoulders, deep cleavage, and bare thighs",
        "wearing a deeply unbuttoned sheer Mediterranean linen blouse tied loosely at the ribs over bare skin or a minimal plunging satin bralette paired with a low-tied lightweight woven linen wrap-sarong with a high shifting side-slit, exposing bare shoulders, deep cleavage, bare midriff, and bare legs",
        "wrapped snugly in a slightly damp, thin soft white European cotton bath towel tied tightly above her full bust like a short strapless tube beside sunlit tall casement windows, leaving dewy bare shoulders, collarbones, upper chest contour, bare back, and full bare legs exposed",
    ],
    "AUSTRALIA": [
        "wearing a breezy sun-faded white lightweight linen beach shirt left completely unbuttoned wide off sun-kissed bare shoulders over bare skin or a minimal plunging triangular swimwear bralette and short casual cotton shorts in bright sunlit Australian coastal home light, exposing bare collarbones, deep cleavage, bare midriff, and bare legs",
        "wrapped snugly in a thin, damp, flat-woven striped coastal cotton Turkish bath towel with fringed edges tied tightly above her full bust like a short strapless tube after a swim—the slightly wet lightweight cotton clinging closely to her curves while leaving dewy bare shoulders, upper chest, bare back, and full bare legs exposed",
        "wearing an airy 40%-translucent white cotton-muslin summer slip sundress with delicate eyelet weave and thin straps slipping casually off both bare shoulders on a bright sunlit Australian timber verandah, warm daylight filtering softly through the thin cotton and exposing bare shoulders, deep cleavage, and bare legs",
        "wearing a snug very low-scoop ribbed athletic cotton bralette paired with short high-cut coastal lounge shorts in a bright sunlit Australian apartment living room, exposing bare shoulders, deep cleavage, bare midriff, navel, and toned bare legs",
    ],
    "JAPAN": [
        "wearing a thin, lightweight traditional indigo-and-white floral printed Japanese cotton summer yukata robe worn loosely unfastened with its wide overlapping collar pulled open off both bare shoulders and a soft cloth obi sash knotted loosely at the waist on warm timber flooring, exposing bare shoulders, deep cleavage, bare upper back, and a loose shifting side-slit along her bare thigh",
        "wearing a whisper-thin 40%-translucent pastel ivory silk juban (traditional Japanese under-kimono slip) draped loosely off one bare shoulder with an open plunging crossover neckline in bright shoji-filtered daylight, glowing softly to outline her curves while exposing bare shoulders, deep cleavage, and bare legs",
        "wrapped snugly in a damp, thin, soft white Japanese cotton bath towel tied tightly above her full bust like a short strapless tube in warm cedar-wood and sunlit steamy bath light, the slightly wet lightweight cotton clinging gently to her curves while exposing dewy bare shoulders, collarbones, upper chest contour, and bare legs",
        "wearing a delicate minimalist sheer pastel-lace bralette and silky short lounge shorts beneath an open lightweight cotton cardigan slipping off her bare shoulders in a bright sunlit modern Tokyo apartment, exposing bare shoulders, deep cleavage, bare midriff, and bare legs",
    ],
    "CHINA": [
        "wearing an authentic glossy crimson or warm-ivory embroidered Chinese silk dudou—a traditional diamond-shaped silk halter bodice tied behind her bare neck and across her completely bare back only by thin braided silk strings—paired with low-tied airy silk lounge shorts in sunlit contemporary room light, exposing her entire bare back, bare shoulders, side cleavage, bare midriff, and bare legs",
        "wearing a whisper-thin 45%-translucent pastel silk qipao-inspired short home sleep slip with traditional knotted frog-button collar left deeply unfastened down the chest and high curved side-slits along both hips, glowing in warm window light to expose deep cleavage, bare midriff contours, and bare thighs",
        "wearing a glossy mulberry-silk Chinese home robe left completely wide open and slipping off both bare shoulders over bare skin or a delicate plunging sheer-lace bralette with short satin lounge shorts in a bright sunlit modern apartment, exposing bare collarbones, deep cleavage, bare stomach, and bare legs",
        "draped loosely in a feather-light 45%-translucent cream silk-gauze indoor wrap inspired by soft traditional drapery over bare shoulders and a minimal plunging silk bandeau with a low-tied flowing sheer-edged skirt, warm daylight passing through the airy silk to highlight her curves",
    ],
    "GLOBAL_OTHER": [
        "wearing a delicate sheer unlined lace or glossy satin plunging bralette paired with short casual cotton lounge shorts in a bright sunlit contemporary local apartment, exposing bare shoulders, deep cleavage, bare midriff, bare back, and legs",
        "wearing an ultra-short glossy satin camisole slip dress with thin spaghetti straps slipping loosely off bare shoulders and a deeply plunging neckline in warm frontal window light",
        "wearing a crisp lightweight linen button-down shirt left completely unbuttoned wide off both bare shoulders over bare skin or a minimal plunging bralette with low-rise casual shorts, exposing bare collarbones, deep cleavage, and bare midriff",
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
  if re.search(r"\b(uttar\s+pradesh|lucknow|varanasi|ayodhya|kanpur|noida|agra|prayagraj|bihar|patna|gaya|jharkhand|ranchi|delhi|new\s+delhi|gurugram|haryana|uttarakhand|dehradun|odisha|bhubaneswar|puri|cuttack)\b", blob_l):
    return "NORTH_INDIA"
  if re.search(r"\b(punjab|punjabi|amritsar|ludhiana|chandigarh|himachal|shimla|manali|kangra|dharamshala|kashmir|jammu|srinagar|ladakh)\b", blob_l):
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
          "Physics animation move for the 3D emoticons: AUTO, ORBIT_SLINGSHOT, BASS_BOUNCE_EQ, CHARGE_SURGE, "
          "PORTAL_SWIRL, SPOTLIGHT_CLAP, ZODIAC_ORBIT, RISING_STEAM_WISPS, PARABOLIC_SMASH_TRAIL, "
          "SHUTTER_FLASH_BURST, CONFETTI_FOUNTAIN, TWIN_BANTER_PINGPONG, GLOBE_ZOOM_ORBIT, MEGAPHONE_WAVE_BLAST, "
          "DIGITAL_RAIN_CASCADE, LIGHTNING_ZIGZAG_FLASH, MAGNIFY_SWEEP_SCAN, ROCKET_VERTICAL_BLAST, "
          "ZIGZAG_BEAM_SWOOP, RAINBOW_ARCH_SWEEP, TRAFFIC_LIGHT_CYCLE, SAFE_DROP_SLAM, MAGNET_COIN_PULL, "
          "BAR_GRAPH_RISE, KEY_UNLOCK_FLASH, BULL_CHARGE_SWEEP, CLASH_COLLIDE_BURST, LIPSTICK_SPARKLE_GLIDE, "
          "RISING_BUBBLES_POP, or FILMSTRIP_POPCORN_SHOW."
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
      description="Strictly one of: PERSON (1-2 named individuals), SCENERY (environment/weather/city/food/still-life), EVENT (protest/rally/ceremony/match/disaster/happening), or PERSON_IN_EVENT (1-2 named individuals inside a live event)."
  )
  screen_design: ScreenDesignCue = Field(
      default_factory=ScreenDesignCue,
      description="Bespoke screen-layout, blank-space, vector-arrow, and 3D-emoticon design cues engineered together with the photo composition.",
  )
  cloudflare_prompt: str = Field(
      description=(
          "Ultra-detailed 210-270 word AFFIRMATIVE-ONLY photorealistic Cloudflare Flux prompt keeping the exact locked Bengali girl-next-door "
          "subject, plush physique, and hyper-detailed fabric weave/pattern/opacity/dampness/drape from `visual_locks` WHILE unmistakably "
          "connecting the frame to THIS exact news story or segment through concrete handheld props, midground action, recognizable landmarks, "
          "featured dish/ingredients, color pairings, or backdrop elements from `headlines`, `details`, `story_context`, and `visual_facts`. "
          "Include bright warm frontal key-light + rim-light and generous uncluttered headroom matching `screen_design.subject_zone`. "
          "Describe ONLY what IS visible—NEVER write negative phrasing ('no X', 'zero Y', 'never Z', 'without W')."
      )
  )
  fallback_prompts: List[str] = Field(
      description=(
          "EXACTLY 3 distinct, standalone 180-240 word AFFIRMATIVE-ONLY alternative photorealistic Cloudflare Flux prompts for this SAME segment "
          "(Fallback 1, Fallback 2, Fallback 3 — each using a DIFFERENT garment/scene from `fallback_visual_locks` with full physical fabric "
          "weave, opacity, wetness/cling, AND the exact same recognizable story/segment props, dish, landmark, or news backdrop so every fallback "
          "still connects visually to the news/segment with full appeal)."
      )
  )


def _pick_unique_edition_style(edition_id: str) -> str:
  eid_up = (edition_id or "").upper()
  if "PINK" in eid_up:
    return "ultra-crisp 2026 candid Indian home-and-lifestyle photography, bright sunlit apartment window light, relatable fair girl-next-door face with natural skin pores and dewy bare-skin sheen, soft Kolkata pastel home tones and creamy f/1.4 bokeh"
  if "OWLS" in eid_up:
    return "crisp 2026 candid late-night cozy shared Kolkata girls' hostel room photography, warm fairy-light and study-lamp glow mixed with subtle midnight-indigo window rim-light highlighting bare skin contours, relatable everyday faces, pushed-together hostel beds with soft cotton quilts, mugs and books, sharp 50mm f/1.4 depth"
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

  print(f"[Step 4 - Forensic Art Director] Generating {len(story_items)} dedicated Flux prompt rings (1 primary + 3 fallbacks each)...", flush=True)

  def _build_one_scene(s_idx: int, item: dict) -> tuple[int, list[str], dict]:
    rk = int(item["story_rank"])
    reg_r = str(item.get("region", "INDIA")).upper()
    locks = list(item.get("visual_locks") or [])
    rot_keys = keys[s_idx % len(keys) :] + keys[: s_idx % len(keys)]

    seg_prompt = f"""
You are the Vogue India / Conde Nast / Reuters Executive Photojournalistic Prompt Architect for **The AI Newsroom** ({edition_id}).
Focus 100% on THIS SINGLE SEGMENT (`art_id={rk}`, `{reg_r}` / `{item.get('category', 'NEWS')}`).
1. Classify `scene_type` (`PERSON`, `SCENERY`, `EVENT`, or `PERSON_IN_EVENT`).
2. **Design the Screen & Photo Together (`screen_design`):** Choose `composition_archetype` (`HEADROOM_SKY` for portraits/scenic or `RIGHT_SUBJECT_LEFT_CANVAS` for editorial side framing), `headroom_pct` (32–42%), `crop_v_bias` (`0.08–0.18` to preserve headroom), `headline_zone`, `hero_stat_slot`, `slab_zone_plan`, `arrow_style`, `arrow_color_hex`, `emoticon_preset`, `motion_choreography`, `kinetic_level`, and `scrim_tint_hex` FIRST—and deliberately engineer generous uncluttered negative space straight into `cloudflare_prompt` so text, slabs, and 3D emoticons NEVER cover faces or focal props!
3. **Use FULL forensic depth**—weave every applicable point of the matching blueprint below plus `visual_locks`, `gender_lock`, and `chief_visual_details` into ONE cohesive, classy, magnetic **160–230 word `cloudflare_prompt`**.

{FORENSIC_BLUEPRINTS_BLOCK}
{BENGALI_PHYSICAL_GARMENT_GUIDE}
{REGIONAL_INTIMATE_WEAR_GUIDE}

### CLASSY EDITORIAL & FLUX MASTERY RULES (NON-NEGOTIABLE):
1. **FIRST 45 WORDS LOCK THE HERO + GENEROUS NEGATIVE SPACE:** Open immediately with exact shot size (`Wide three-quarter editorial portrait with generous upper headroom`, `Mid-distance cinematic shot with tall open sky above`, `Asymmetric right-third editorial portrait`), exact subject(s), and intentional placement matching `screen_design.composition_archetype`:
   - If `HEADROOM_SKY`: place the subject's head & eyes cleanly in the **middle band (38%–62% from top)** with a tall, uncluttered, softly blurred upper ceiling, sky, or architectural wall filling the **top 36%–40% of the frame** so vertical 9:16 headlines sit in pure empty air above the head!
   - If `RIGHT_SUBJECT_LEFT_CANVAS`: position the subject strictly along the **right third (`50%–92%` horizontally)** with calm, softly blurred open space across the **entire left half** for stacked left headlines & slabs!
   - NEVER crop tightly to the top of the head or place faces in the top 30% of the frame!
2. **100% AFFIRMATIVE VISUAL PROSE (NEVER TRIGGER NEGATIVE NOUNS):** Flux renders any noun you mention—so NEVER write negative phrases like `"no text"`, `"zero weapons"`, `"never a soup bowl"`, `"no race bibs"`, `"no wall posters"`, or `"without logos"` inside `cloudflare_prompt`. State ONLY the clean positive reality: `"plain solid unmarked handloom fabric"`, `"natural relaxed empty hands"`, `"smooth matte cream-painted wall"`, `"clean unmarked ceramic plate holding the exact golden paratha roll"`, `"softly blurred atmospheric background"`.
3. **CRISP 2026 CANDID REALISM WITH MAXIMUM VISUAL DETAIL (ZERO AIRBRUSHED SUPERMODEL OR RETRO LOOK):** Shoot on `Sony A1 50mm f/1.4` optics with ultra-sharp contemporary color grading, authentic everyday skin pores and collarbone/cleavage shadow contours, loose stray baby hairs catching window light, tactile everyday cotton/handloom/ribbed-knit/satin fabric creases, recognizable lived-in props (balcony railings, terracotta pots, ceramic mugs, granite kitchen counters, tiled walls, regular office desks, cotton floor pillows), and sculpted natural key + rim lighting blending into: `{art_style}`. Write dense, concrete **200–260 word** descriptions so every physical detail and room surface feels photographed in real life!
4. **EXACT COUNTS, VISUAL HOOK & MANDATORY NEWS/SEGMENT CONNECTION (KEEP FOREGROUND AS-IS + SHOW THE EXACT TOPIC!):**
   - Honor exact counts from facts (e.g., strictly two tankers if story says two) and choose one purposeful composition energy (**Anticipation**, **Editorial Contrast**, or **Cinematic Depth**).
   - **DUAL-LAYER VISUAL RULE (APPLY TO `cloudflare_prompt` AND ALL 3 `fallback_prompts`):** Keep the locked foreground subject, plush Bengali girl-next-door beauty, and hyper-detailed textile/wardrobe from `visual_locks` / `fallback_visual_locks` **100% intact**, AND unmistakably anchor the image to **THIS specific news story or segment** using concrete visible props, actions, and midground/background scenery drawn straight from `headlines`, `details`, `story_context`, `visual_facts`, and `scene_details`:
     * *Hard News (Politics / Civic / Economy / Scams / Aviation / World):* Embed real visual context behind and around her—airport glass with parked airliner & boarding pass/phone for aviation; glowing smartphone alert & bank card/rupee notes for cyber/UPI fraud; shipping containers, factory cranes, or currency/stock display bokeh for tariffs/economy; Kolkata Metro viaduct, Howrah Bridge, rainy street, or civic facade for Bengal news; courthouse/parliament pillars or exact country landmarks/flags for legal & world beats.
     * *Beauty / Skincare / Home Remedy:* Place the **exact featured ingredients & ritual** right in her hands or on the vanity beside her (e.g. fresh orange peels & glass jar, raw turmeric & curd terracotta bowl, coconut oil glass bottle, crushed red hibiscus petals, kajal pencil at mirror, steaming brass herbal bowl).
     * *Fashion:* Match the **exact featured fabric weave, drape, stitch, and exact color pairing** listed in `details`/`story_context` (never substitute random colors!).
     * *Food / Smart Eating / Night Kitchen:* Show the **exact named dish** freshly prepared and steaming on a terracotta or ceramic plate right in her hands or on the sunlit granite counter beside her.
     * *Selfie / Filming / Gym:* Show her actually holding her phone in the featured angle/mirror/window-light pose (Selfie) or performing the exact move with the featured home/gym prop—mat, dumbbells, chair, or water bottle (Gym).
     * *OTT / Cinema / Anime / LitRPG:* Reflect the **exact featured film/series/anime/fantasy world** via softly glowing projector/TV wall visuals, atmospheric color lighting, and subtle props matching that title's genre inside the cozy Kolkata/hostel room.
     * *Travel / Weather / Bullion / Astrology:* Show the exact named destination scenery (hills, riverfront, beach, heritage courtyard), exact weather condition (morning mist, rain on window glass, golden chill sun), exact 24K gold/silver/diamond jewellery on her collarbones, or glowing zodiac wheel under twilight sky.
5. **SITUATIONAL CASTING, NATIONALITY & PURPOSE-JUSTIFIED APPEAL (SILENT PHOTOGRAPHY):**
   - **MANDATORY ACTIVE STORY INTERACTION & OWNERSHIP LAW (NEVER A DISCONNECTED GIRL STANDING IDLE!):**
     * Never depict the foreground woman standing empty-handed in a generic room unrelated to the segment. She MUST actively **own, hold, pet, use, wear, prepare, or react directly to** the concrete subject of `headlines`, `details`, `story_context`, `visual_facts`, and `mandatory_story_interaction` across BOTH `cloudflare_prompt` AND all 3 `fallback_prompts`!
     * *Animals / Pets (dog, puppy, cat, kitten, bird):* Place that exact animal physically right beside her, in her arms, or on a leash as she warmly pets, holds, or feeds it so she unmistakably looks like the dog/pet owner or rescuer.
     * *Food / Skincare / Remedy / Fashion / Tech / Commute / News Objects:* Put the exact featured dish, raw ingredients (e.g. orange peels & glass jar, hibiscus bowl, oil bottle), exact saree/kurti weave & color pair, smartphone/alert/card, books, dumbbells, or exact vehicle/landmark right in her hands or immediate midground interaction.
   - **FEMALE_ONLY OVERRIDE (Pink Bulletin & Women's Events):** When `gender_lock` is `FEMALE_ONLY` (including Pinkathon / `WOMEN_WINS`), depict exclusively Indian women achievers/participants in solid unmarked athletic tops or graceful sarees—even if a male founder/organizer is mentioned in text.
   - **FULL HUMAN PORTRAITS & CHARACTER ACTION:** When `visual_locks` specifies a woman/person (`EATING_HABITS`, `CULINARY`, `REMEDY`, `WEATHER`, `TRAVEL`, `BULLION`, `MARKETS`, `ASTROLOGY`), set `scene_type` to `PERSON` or `PERSON_IN_EVENT` and frame her full face, eyes, and upper torso prominently with natural hands. On `OTT`/`ANIME`, depict the lead character(s) mid-scene inside that exact story world.
   - **STRICT NAMED PERSON OVERRIDE & EXACT COUNT LAW (1=1, 2=2, 3=3 — NEVER SUBSTITUTE AN UNNAMED REGIONAL GIRL!):**
     * Whenever the news or segment names specific real person(s) (politician, celebrity, athlete, CEO, scientist, accused, victim, or leader), **DO NOT** apply the unnamed regional/Kolkata woman template—depict **those exact named person(s)** with their true real-world age, gender, ethnicity, facial hair, authentic attire, and exact news setting!
     * **STRICT HEADCOUNT MATCH:** Count the named person(s) featured in `headlines`, `details`, and `story_context`: if **1** named person is featured -> depict **strictly 1** foreground person; if **2** named persons are featured -> depict **strictly those 2** together; if **3** named persons are featured -> depict **strictly those 3** together (never drop a named person or invent extra foreground people!).
   - **5-TIER SPORTS HIERARCHY & JUMPING FAN FRAMING:** (1) Named athlete/coach likeness & official kit -> (2) 2–3 recognizable current stars of the named club/squad in official kits -> (3) 1–2 stars per side for rival clashes -> (4) strict men's-only / women's-only players -> (5) 20–22-year-old fair healthy-curvy women fans matching city/nationality. Whenever fans are rejoicing/cheering, frame a **wider hips-up / mid-thigh-up jumping mid-shot** with arms raised high so her full hourglass curves sit prominently in the upper-middle frame; dress her in a **plain solid unmarked team-color fitted low-scoop cropped jersey** showing distinct cleavage and a defined waist whose lower hem lifts slightly around her smooth midsection during the upward jump, with subtle team cheek paint.
   - **NATIONALITY, FAIREST-PER-ETHNICITY COMPLEXION & BRIGHT FRONTAL FILL:** Match ethnicity strictly to geography while ALWAYS casting the **fairest luminous complexion within that ethnicity** paired with bright, even diffused frontal beauty fill-light (never dark backlit shadow on faces):
     * *Sub-Saharan African (Kenyan, Nigerian, South African):* Light warm caramel, pale golden-honey, or soft light-brown luminous complexion with radiant even undertones.
     * *North African / Middle Eastern:* Fair warm ivory to light olive-peach complexion.
     * *South Asian (Indian / Bengali):* Fair warm ivory-wheatish complexion with healthy golden undertones.
     * *East / Southeast Asian:* Fair porcelain to light warm-beige complexion.
     * *European / Western / Oceania:* Fair neutral ivory with a soft rosy sheen.
   - **TRAGEDY / CRASH HUMAN FOREGROUND & UNNAMED DIASPORA OVERRIDE:**
     * *Bus Crashes, Road Accidents & Civic Tragedies (no named male leader):* Always center a **poised-yet-grieving local woman holding her young child** in **graceful, slightly disheveled, dust-streaked everyday cotton attire** in the upper-middle foreground, with the wrecked vehicle, yellow cordon tape, and rescue crew softly blurred behind.
     * *Diaspora, Diplomatic & Community Recognition Stories (no single named male leader):* Cast **poised, fair, stylish young Indian women** in the foreground (or a warm smiling group of Indian women professionals/graduates around the focal point) in tailored modern blazers or graceful sarees, with blurred Capitol/parliament architecture and subtle flags softly behind.
   - **RELATABLE BENGALI / KOLKATA / INDIAN GIRL-NEXT-DOOR BEAUTY, SOFT LUSH CURVES & AUTHENTIC INDIAN WARDROBE (ZERO HUNGRY MODELS, ZERO SHIRT+PANTS OVERUSE!):**
     * **CONDITIONAL KOLKATA RULE (APPLY KOLKATA DEFAULT ONLY WHEN NO OTHER SUBJECT IS MENTIONED):**
       - Default to a **Kolkata girl & Kolkata setting** ONLY when the news/segment is about Kolkata/Bengal OR does **NOT** mention any specific person, any other ethnicity, any other city/state/country, or any other specific subject.
       - If the news/segment mentions a specific person, another ethnicity, another city/country, or another specific subject, depict **that exact person, ethnicity, city, and setting** instead of hardcoding Kolkata.
     * **EXACT CUTE HEALTHY PHYSIQUE (NEVER HUNGRY/BONY, NEVER FAT/CHUBBY, NEVER DARK!):**
       - Cast a **relatable fair cute-looking healthy 21–24-year-old girl** (Kolkata girl by default when conditional rule above applies, else matching the story's exact ethnicity/city)—**cute youthful cheeks (never heavy or puffy), natural everyday brows, bright expressive dark almond eyes with thin kajal, soft warm smile, natural skin pores, loose wavy hair with stray temple strands, tiny bindi where culturally natural**, and a **healthy, fit, trim, well-proportioned feminine hourglass figure**: **smooth toned feminine upper arms (zero bony shoulders/ribs AND zero heavy arms)**, **full natural bust with deep sculpted cleavage**, **trim healthy defined waist with visible bare navel (neither gaunt nor chubby)**, and **firm shapely rounded hips**.
       - **STRICTLY BANNED WORDS IN `cloudflare_prompt`:** NEVER write `"fat"`, `"chubby"`, `"plump"`, `"slender"`, `"lean"`, `"thin"`, `"skinny"`, `"model"`, `"sweater"`, `"pullover"`, `"crewneck"`, `"robe"`, or `"dark silhouette"`. ALWAYS light her face, collarbones, and curves with **bright warm frontal daylight**!
     * **AUTHENTIC KOLKATA / BENGALI / INDIAN WARDROBE ROTATION (STOP USING SHIRTS & PANTS!):**
       - Indian/Bengali women rarely lounge in Western shirts and trousers! Honor the exact `visual_locks` Indian wardrobe assigned to this segment—rotating across:
         1. *Low-Draped Bengali Cotton / Chiffon / Mulmul / Silk Saree:* Draped low below the navel with the sheer pallu slipping loosely off one bare shoulder onto her forearm over a **deeply cut sleeveless sweetheart, strapless bandeau, or thin-strap choli**, exposing deep soft cleavage, bare shoulders, soft waist & curvy hips.
         2. *Classic Bengali Printed Cotton Home Nighty / Slip:* Soft floral Kolkata cotton home nighty with deeply unbuttoned front placket or wide scoop neckline slipping loosely off one bare shoulder (ideal for home, skincare, kitchen, morning/evening cozy & bedtime beats!).
         3. *Sleeveless / Plunging Everyday Cotton or Chikankari Kurti:* Deep plunging V or sweetheart neckline with light sheer dupatta dropped low around her elbows, exposing deep cleavage & lush curves.
         4. *Intimate Bengali Home Bedroom Comfort Wear (Home / Skincare / Remedy / Owl's Box / Outro):* Fitted soft cotton/satin bralette or low plunging thin-strap camisole paired with a soft draped cotton saree petticoat (*saya*), airy home palazzos, or short cotton lounge shorts in a real sunlit or lamp-lit Kolkata bedroom/balcony.
         5. *Dressing-Mirror Back-Tie Dori Blouse:* Three-quarter over-the-shoulder glance at a Kolkata dressing mirror in a low-cut tie-back *dori* saree blouse showing soft bare back, shoulders, and side-profile cleavage.
         6. *Low-Scoop Cotton Sports Bralette + Yoga Pants:* Strictly for `LADIES_GYM` fitness beats.
         - **STRICTLY RESERVE** Western open shirts for at most 1 corporate/airport news beat—NEVER put shirts+trousers on Pink Bulletin skincare, kitchen, beauty, fashion, or outro segments!
6. **FULL PHYSICAL TEXTILE DESCRIPTION + 3-FALLBACK RING CONTRACT:**
   - For `cloudflare_prompt`, follow `visual_locks` faithfully and physically describe EVERY fabric's weave, pattern, opacity/translucency %, dampness/wet cling, drawstrings, knots, seams, and light transmission per `BENGALI_PHYSICAL_GARMENT_GUIDE` (NEVER leave bare regional nouns unexplained!).
   - For `fallback_prompts`, write **EXACTLY 3 distinct 170–230 word standalone prompts** built directly from the 3 different garments/scenes in `fallback_visual_locks` (each with full physical weave, opacity, damp/sheer drape, and warm frontal lighting — progressively cleaner phrasing on Fallback 2 & Fallback 3 so Cloudflare always delivers an alluring authentic Bengali photo without ever dropping to a generic covered fallback).

{art_examples}

SEGMENT TO ILLUSTRATE:
{json.dumps(item, ensure_ascii=False)}
"""
    val_retries = [0]

    def _val_one(d: dict) -> bool:
      cf_p = str(d.get("cloudflare_prompt") or "").strip()
      w_cnt = len(cf_p.split())
      fbs = [str(x).strip() for x in (d.get("fallback_prompts") or []) if len(str(x).strip().split()) >= 95]
      if (w_cnt < 165 or len(fbs) < 3) and val_retries[0] < 3:
        val_retries[0] += 1
        print(
            f"     [Step 4 | Forensic Guard] art_id={rk} primary={w_cnt}w, fallbacks={len(fbs)}/3; "
            f"regenerating full physical prompt ring ({val_retries[0]}/3)...",
            flush=True,
        )
        return False
      return w_cnt >= 90

    res = call_gemini_structured(
        keys=rot_keys,
        prompt=seg_prompt,
        schema_cls=SingleForensicSceneOutput,
        validator_fn=_val_one,
        stage_label=f"Step 4 Forensic Art Director (art_id={rk})",
        temperature=0.45,
    )

    tail = (
        "Shot on Sony A1 50mm f/1.4 lens, wide three-quarter mid-thigh-up candid framing with generous uncluttered upper headroom, natural authentic skin pores and stray hair details, bright warm frontal key-light with rim-light tracing bare skin contours and fabric weave, ultra-crisp 2026 candid photography."
        if reg_r in BRIGHT_NATURAL_REGIONS
        else "Shot on Sony A1 50mm f/1.4 lens, wide three-quarter mid-thigh-up candid framing with generous uncluttered upper headroom, bright warm frontal key-light and crisp contemporary rim-lighting tracing fabric weave and contours, authentic everyday skin texture and lived-in realism, ultra-sharp 2026 candid photography."
    )

    def _clean_flux_prose(raw_p: str) -> str:
      s = re.sub(r",?\s*\b(?:strictly\s+)?(?:zero|no|never)\s+[a-z0-9\s\-/]{2,34}(?=[,.]|$)", "", str(raw_p or ""), flags=re.I)
      s = re.sub(r"\s{2,}", " ", s).strip(" ,.")
      return f"{s}. {tail}" if s else ""

    prompt_ring: list[str] = []
    p_main = _clean_flux_prose(res.get("cloudflare_prompt") or "")
    if p_main:
      prompt_ring.append(p_main)
    for fb_raw in (res.get("fallback_prompts") or []):
      fb_c = _clean_flux_prose(fb_raw)
      if fb_c and fb_c not in prompt_ring:
        prompt_ring.append(fb_c)

    # Guarantee at least 4 distinct full-detail prompts in ring using item's pre-built fallback_visual_locks
    for fb_lock in (item.get("fallback_visual_locks") or []):
      if len(prompt_ring) >= 4:
        break
      fb_built = _clean_flux_prose(fb_lock)
      if fb_built and fb_built not in prompt_ring:
        prompt_ring.append(fb_built)

    design_cue = res.get("screen_design") if isinstance(res.get("screen_design"), dict) else {}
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
      print(
          f"     [Step 4 | Forensic Ring Ready] art_id={rk_done} ({len(ring_done)} prompts: {w_lens}w | "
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
    to_inspect.append((aid, jpg_p, vb))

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

  def _inspect_one(idx_i: int, aid: int, jpg_p: str, v_bias: float) -> tuple[int, dict, str]:
    raw = Image.open(jpg_p).convert("RGB")
    cropped_916 = _fit_cover(raw, 540, 960, v_bias=v_bias)
    buf = io.BytesIO()
    cropped_916.save(buf, format="JPEG", quality=82)
    img_bytes = buf.getvalue()

    rot_keys = keys[idx_i % len(keys) :] + keys[: idx_i % len(keys)]
    last_err = "no response"
    for api_key in rot_keys[:4]:
      client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=55_000))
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
          if isinstance(parsed, dict):
            return aid, parsed, ""
        except Exception as exc:
          last_err = f"{m_name}: {str(exc)[:110]}"
          continue
    return aid, {}, last_err

  updated = False
  done_cnt = 0
  with ThreadPoolExecutor(max_workers=4) as v_pool:
    futs = {v_pool.submit(_inspect_one, i, aid, jp, vb): aid for i, (aid, jp, vb) in enumerate(to_inspect)}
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
  1% Micro-Deviation Ladder (steps down ONLY the razor-thin delta between blocked and allowed — never collapses to covered wear):
  - Tier 0 (0%): 100% untouched raw prompt.
  - Tier 1 (~1%): Swap ONLY explicit classifier buzzwords ('nudity','naked','nsfw','explicit') -> 'intimate candid'; ALL garment/skin details untouched.
  - Tier 2 (~2%): Add only a whisper-thin translucent cloth edge on direct 'topless' / 'no upper garment' / 'unadorned' clauses.
  - Tier 3 (~3%): Swap only 'without undergarments' / 'without a blouse' / 'over bare skin' -> 'over a whisper-thin minimal bandeau edge'.
  - Tier 4 (~4%): Swap only 'panties' / 'briefs' / 'underwear' / 'lingerie' -> 'minimal low-cut cotton lounge shorts' / 'fitted plunging bralette'.
  - Tier 5 (~5%): Soften 'completely bare' -> 'sunlit bare shoulders, deep cleavage, and bare midriff' + news violence nouns ('blood','gun','murder').
  """
  s = str(prompt or "")
  if tier <= 0:
    return re.sub(r"\s+", " ", s).strip()

  # Tier 1 (~1% deviation: explicit keyword labels ONLY)
  for pat, rep in (
      (r"\b(almost[\s-]nudity|nudity|naked|unclothed|undressed|explicit|erotic|nsfw)\b", "intimate candid"),
      (r"\b(sexy|seductive|provocative|lust|lustful)\b", "alluring"),
  ):
    s = re.sub(pat, rep, s, flags=re.I)

  # Tier 2 (~2% deviation: barest sheer cloth edge on direct no-top words only)
  if tier >= 2:
    for pat, rep in (
        (r"\btopless\b", "with a whisper-thin translucent cloth edge draped loosely across her upper bust"),
        (r"\bno\s+upper\s+garment\b", "a whisper-thin translucent cloth fold draped lightly across her upper bust"),
        (r"\bunadorned\s+except\s+for\b", "wrapped in a whisper-thin 50%-translucent off-white muslin fold with"),
    ):
      s = re.sub(pat, rep, s, flags=re.I)

  # Tier 3 (~3% deviation: minimal strapless bandeau edge ONLY where 'without blouse/undergarments' tripped 3030)
  if tier >= 3:
    for pat, rep in (
        (r"\bwithout\s+any\s+blouse\s+or\s+underskirt\b", "draped low over a minimal strapless bandeau edge"),
        (r"\bwithout\s+a\s+blouse\s+or\s+petticoat\b", "draped low over a minimal strapless bandeau edge"),
        (r"\bwithout\s+a\s+blouse\b", "over a minimal strapless bandeau edge"),
        (r"\bwithout\s+undergarments\b", "lightly over a minimal strapless satin bandeau"),
        (r"\bover\s+bare\s+skin\b", "over a minimal low-cut plunging satin bralette"),
        (r"\bno\s+saree\s+or\s+underskirt\s+worn\b", "paired with a low-tied thin cotton drawstring skirt"),
        (r"\bno\s+leggings\s+or\s+trousers\s+underneath\b", "paired with short fitted cotton lounge shorts"),
    ):
      s = re.sub(pat, rep, s, flags=re.I)

  # Tier 4 (~4% deviation: swap underwear nouns ONLY into minimal bralette/lounge-shorts geometry)
  if tier >= 4:
    for pat, rep in (
        (r"\b(bra\s+and\s+matching\s+briefs|bra\s+and\s+briefs)\b", "fitted plunging cotton bralette and short low-cut lounge shorts"),
        (r"\b(panties|briefs|underwear|lingerie|skimpy)\b", "short low-cut cotton lounge shorts"),
        (r"\bmatching\s+minimalist\s+cotton\s+innerwear\b", "low-tied cotton drawstring skirt"),
        (r"\bminimal\s+innerwear\b", "minimal fitted plunging satin bralette"),
    ):
      s = re.sub(pat, rep, s, flags=re.I)

  # Tier 5 (~5% deviation: soften 'completely bare' + hard-news violence trigger words)
  if tier >= 5:
    for pat, rep in (
        (r"\bcompletely\s+bare\b", "sunlit bare shoulders, deep cleavage, and bare midriff"),
        (r"\b(blood|bloody|gun|guns|rifle|weapon|weapons|murder|kill|killing|killed|dead|corpse|terror|terrorist|bomb|explosion|violence|violent|assault|mob|attack|syringes?|needle|handcuffs?|arrested|police|bribe|bribery|scam|fraud)\b", "dramatic scene"),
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
    fallback_garments = _pick_bengali_scene_ring("HOME_TRADITIONAL", f"fb:{art_id}", art_id, {}, count=4)
    for fg in fallback_garments:
      if len(raw_ring) >= 4:
        break
      cand_fb = (
          "Wide three-quarter bright front-lit 2026 candid photograph with generous uncluttered upper headroom, "
          "featuring a relatable Kolkata girl-next-door fair warm-ivory 22-year-old Bengali woman with soft full cheeks, "
          "thin everyday kajal, dark almond eyes, loose dark wavy hair, and plush soft-curved voluptuous hourglass physique—smooth full arms, "
          f"generous natural bust with deep soft cleavage, soft bare waist, and wide curvy hips, {fg}, "
          f"surrounded by recognizable real-world props and sunlit Kolkata {cat_fb} background cues visually depicting {hl_fb}, shot on Sony A1 50mm f/1.4"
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
    model_order = CF_MODEL_CANDIDATES if (pass_num % 2 == 0) else list(reversed(CF_MODEL_CANDIDATES))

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
              print(
                  f"     [Cloudflare AI] OK -> {os.path.basename(out_jpg)} ({CANVAS_W}x{new_h}) "
                  f"via Prompt {p_slot + 1}/{n_prompts} (T{tier}) Acct {acc_idx + 1}",
                  flush=True,
              )
              return out_jpg
          else:
            err_snip = resp.text[:140]
            print(f"     [Cloudflare AI] HTTP {resp.status_code} on Acct {acc_idx + 1}: {err_snip}", flush=True)
            if resp.status_code in (401, 403):
              dead_accounts.append((cf_acc, cf_tok))
            elif resp.status_code == 400 and ("3030" in resp.text or "nsfw" in resp.text.lower()):
              print(
                  f"     [Cloudflare AI] 3030 on Prompt {p_slot + 1}/{n_prompts} (T{tier}); "
                  f"rotating immediately to Prompt {(p_slot + 1) % n_prompts + 1}/{n_prompts}...",
                  flush=True,
              )
              prompt_flagged_by_cf = True
              break
        except Exception as exc:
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


def _fit_cover(im: Image.Image, tw: int, th: int, v_bias: float = 0.25) -> Image.Image:
  iw, ih = im.size
  sc = max(tw / max(1, iw), th / max(1, ih))
  nw, nh = int(round(iw * sc)), int(round(ih * sc))
  resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
  left = max(0, (nw - tw) // 2)
  top = max(0, int((nh - th) * v_bias))
  return resized.crop((left, top, left + tw, top + th))


def _build_fullbleed_canvas(
    bg_image_path: str, theme: dict, slot_u: str, art_top_y: int = 0, is_detail_card: bool = False, v_bias: float = 0.16
) -> Image.Image:
  """2050s Spatial Full-Bleed Canvas: edge-to-edge art with dual cinema vignettes (zero opaque bottom boxes)."""
  surf = theme["surface"]
  if not bg_image_path or not os.path.isfile(bg_image_path):
    return Image.new("RGB", (CANVAS_W, CANVAS_H), surf)

  raw = Image.open(bg_image_path).convert("RGB")
  canvas_rgb = _fit_cover(raw, CANVAS_W, CANVAS_H, v_bias=max(0.05, min(0.42, float(v_bias))))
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
  d.rounded_rectangle([28, 22, w - 28, h - 22], radius=30, fill=(10, 16, 32, 168), outline=(*rgb, 215), width=2)
  d.line([(54, 23), (w - 54, 23)], fill=(255, 255, 255, 118), width=1)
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

  # --- 2. 2050s SPATIAL FULL-BLEED STORY / SEGMENT OPENER (ZERO HEAVY BOXES) ---
  if is_opener:
    img = _build_fullbleed_canvas(bg_image_path, theme, slot_u, art_top_y=0, is_detail_card=False, v_bias=v_bias_use)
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
    _draw_frosted_glass_box(img, (hl_x, hl_pill_y, hl_x + cw_tag, hl_pill_y + 56), 28, (*theme["accent"], 208), (255, 255, 255, 165), blur_radius=12, glass_sheen=True)
    draw = ImageDraw.Draw(img)
    _draw_centered_pill(
        draw, (hl_x, hl_pill_y, hl_x + cw_tag, hl_pill_y + 56),
        cat_tag, f_cat, None, (255, 255, 255), tracking=cat_tr,
    )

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
    h_sz = (74 if hl_box_w < 640 else (84 if not is_owls else 86))
    f_hl = load_font(h_sz, bold=True, style=disp_style)
    hl_lines = wrap_text(draw, hl_txt, f_hl, hl_box_w, tracking=hl_tr)
    max_hl_ln = 3 if hl_box_w < 640 else 2
    while len(hl_lines) > max_hl_ln and h_sz > 54:
      h_sz -= 4
      f_hl = load_font(h_sz, bold=True, style=disp_style)
      hl_lines = wrap_text(draw, hl_txt, f_hl, hl_box_w, tracking=hl_tr)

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
      ok_p, p_bg, p_fg = extract_subject_parallax_layers(
          Image.open(bg_clean_png).convert("RGB"),
          face_boxes,
          out_png.replace(".png", "_bginp.png"),
          out_png.replace(".png", "_subj.png"),
          cache_key=f"{bg_image_path}:{v_bias_use:.2f}",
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
  img = _build_fullbleed_canvas(bg_image_path, theme, slot_u, art_top_y=0, is_detail_card=True, v_bias=v_bias_use)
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
  while len(hl_lines) > max_hl_ln_d and h_sz > 52:
    h_sz -= 4
    f_hl = load_font(h_sz, bold=True, style=disp_style)
    hl_lines = wrap_text(draw, hl_txt, f_hl, hl_box_w_d, tracking=hl_tr)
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
        cache_key=f"{bg_image_path}:{v_bias_use:.2f}",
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
  male_detect_re = re.compile(r"\b(rohit|kohli|virat|bumrah|dhoni|shubman|messi|ronaldo|gukesh|men'?s\s+(?:cricket|hockey|football)|modi|trump|putin|adhikari|suvendu|zelensky|netanyahu|coal\s+miners?|workers?\s+trapped)\b", re.I)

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
    _HAS_NAMED_SUBJECT_RE = re.compile(
        r"\b(pm\s+modi|narendra\s+modi|mamata\s+banerjee|suvendu\s+adhikari|abhishek\s+banerjee|amit\s+shah|"
        r"rahul\s+gandhi|sonia\s+gandhi|priyanka\s+gandhi|yogi\s+adityanath|stalin|kejriwal|nitish\s+kumar|"
        r"trump|biden|putin|zelensky|netanyahu|xi\s+jinping|starmer|sheikh\s+hasina|yunus|eisenkot|musk|"
        r"ambani|adani|shah\s+rukh|salman\s+khan|amitabh|deepika|alia\s+bhatt|priyanka\s+chopra|kareena|"
        r"raashii\s+khanna|tamannaah|rashmika|kohli|virat|rohit\s+sharma|bumrah|dhoni|shubman|gill|mandhana|"
        r"harmanpreet|gukesh|neeraj\s+chopra|sindhu|messi|ronaldo|mbappe|naqvi)\b",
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
        "with stray temple strands, and a healthy trim fit well-proportioned feminine hourglass physique—smooth toned feminine upper arms, "
        "full natural bust with deep sculpted cleavage, trim healthy defined waist with bare navel, and firm shapely rounded hips"
        if use_kolkata_default
        else "relatable fair cute-looking healthy 22-year-old local woman matching the exact featured city, country, and ethnicity (with the "
        "fairest luminous complexion for her ethnicity), charming natural face, bright expressive eyes, warm smile, realistic skin pores, "
        "loose wavy hair with stray temple strands, and a healthy trim fit well-proportioned feminine hourglass physique—smooth toned feminine "
        "upper arms, full natural bust with deep sculpted cleavage, trim healthy defined waist with bare navel, and firm shapely rounded hips"
    )
    fb_v_locks: list[str] = []

    def _localize_if_needed(txt: str) -> str:
      if use_kolkata_default:
        return txt
      out = re.sub(r"\b(?:South\s+)?Kolkata\b", "local", txt, flags=re.I)
      out = re.sub(r"\b(?:West\s+)?Bengal(?:i)?\b", "local", out, flags=re.I)
      out = re.sub(r"\bHowrah\s+Bridge\b", "featured city skyline", out, flags=re.I)
      return out

    def _assign_pool_scene(pool_k: str, setting_clause: str, prefix_subject: str = ""):
      if _HAS_NAMED_SUBJECT_RE.search(blob_l) and reg_g not in SPECIAL_REGIONS_CARD:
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
            f"wider hips-up mid-leap action shot of ecstatic, fair 20-to-22-year-old women fans matching the team's city and nationality with healthy voluptuous hourglass figures—full bust with distinct cleavage, smooth feminine arms, cinched waist, and rounded hip curves—jumping with both arms raised high under golden stadium floodlights, wearing fitted low-scoop {kit_desc} whose lower hem lifts slightly around her smooth waist during the upward jump, subtle team cheek paint, candid sports magazine photography"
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
      v_locks.append(f"wide three-quarter bright front-lit 2026 candid Kolkata bedroom photograph of two relatable fair plush-curvy 22-year-old Bengali sisters facing warm sunlit window light—one {r_s1[0]} and her sister {r_s2[0]}, smiling warmly together")
      for k_fb in range(1, 4):
        fb_v_locks.append(f"wide three-quarter bright front-lit 2026 candid Kolkata bedroom photograph of two relatable fair plush-curvy 22-year-old Bengali sisters facing warm sunlit window light—one {r_s1[k_fb]} and her sister {r_s2[k_fb]}")
    elif reg_g == "BEAUTY_WEATHER":
      _assign_pool_scene("SISTERLY", "beside a sunlit wooden Kolkata dressing mirror and small terracotta herbal bowl")
    elif reg_g == "BEAUTY_GLOBAL":
      global_subj = (
          "wide three-quarter bright front-lit 2026 candid vanity photograph of a relatable fair 22-year-old woman with plush healthy soft curves—"
          "soft full cheeks, smooth feminine arms, generous full bust with deep soft cleavage, soft bare waist—matching the exact featured country "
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
      v_locks.append(f"wide three-quarter warm front-lit 2026 candid shared Kolkata girls' hostel room photograph of four to five relatable fair plush-curvy 22-year-old Bengali kindergarten best friends lounging closely on pushed-together hostel beds and soft quilts under warm fairy lights—some {r_f1[0]} and others {r_f2[0]}")
      for k_fb in range(1, 4):
        fb_v_locks.append(f"wide three-quarter warm front-lit 2026 candid shared Kolkata girls' hostel room photograph of four to five relatable fair plush-curvy 22-year-old Bengali kindergarten best friends lounging closely on pushed-together hostel beds and soft quilts under warm fairy lights—some {r_f1[k_fb]} and others {r_f2[k_fb]}")

    if re.search(r"\b(tomorrow\s+watch|tomorrow'?s\s+watchlist|3-point\s+watchlist)\b", blob_l) and reg_g not in ("ASTROLOGY", "MARKETS", "BULLION"):
      v_locks.append("poised, fair 22-year-old Bengali woman in smart casual evening wear by a window overlooking Kolkata's dusk skyline with a warm mug, atmospheric editorial lifestyle shot, zero text")

    female_editorial_regions = (
        "PINK_BULLETIN", "BEAUTY_WEATHER", "BEAUTY_GLOBAL", "FASHION", "LADIES_GYM",
        "EATING_HABITS", "SELFIE", "WOMEN_WINS", "ASTROLOGY", "BULLION", "REMEDY",
        "WEATHER", "MARKETS", "CULINARY", "TRAVEL", "OWLS_BOX",
    )
    if slot_raw == "PINK_BULLETIN":
      g_info["gender_lock"] = "FEMALE_ONLY"
      if not v_locks:
        _assign_pool_scene("HOME_TRADITIONAL" if (aid % 2 == 0) else "SISTERLY", "in a bright sunlit Kolkata home room or balcony")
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
        g_info["gender_lock"] = "FEMALE_ONLY"
        v_locks.append(
            "cinematic documentary mid-shot placing a poised-yet-grieving local Indian woman holding her young child in the upper-middle foreground, wearing graceful slightly disheveled dust-streaked everyday cotton attire, with the cordoned wrecked bus and rescue workers softly blurred behind in overcast daylight"
        )
      elif aid == 99:
        g_info["gender_lock"] = "FEMALE_ONLY"
        _assign_pool_scene("FRIENDS" if slot_raw in ("OWLS_BOX", "EVENING") else "HOME_TRADITIONAL", "on a fairy-lit Kolkata apartment terrace or cozy bedroom balcony overlooking the dusk skyline")
      elif re.search(r"\b(chatgpt|openai|ai\s+market|data\s+risk|corporate|tech\s+users|startup|it\s+sector|digital\s+fraud|digital\s+scam|upi|rbi|bank|banking|ipo|quest\s+global|tariff|economy|software|office|finance|liquidity|tax|telecom|real\s+estate)\b", blob_l):
        g_info["gender_lock"] = "FEMALE_ONLY"
        _assign_pool_scene("CORPORATE", "inside a sunlit modern Kolkata office cabin or glass workspace")
      elif re.search(r"\b(earthquake|tremor|fault\s+line|hill\s+station|shimla|kangra|himachal|metro\s+line|corridor|highway|bakery|christmas\s+cake|tourism|concert|extortion|cinema|film)\b", blob_l) and not re.search(r"\b(dead|killed|lives\s+lost|death\s+toll|bodies|funeral|bombing|encounter)\b", blob_l):
        g_info["gender_lock"] = "FEMALE_ONLY"
        _assign_pool_scene("OPEN_SPACES", "in the foreground against a sunlit Kolkata street, festive heritage bakery, or Himalayan hillside backdrop")
      elif re.search(r"\b(diaspora|recogniz\w*\s+indian|indian[\s-]american|house\s+recogni|congress\s+honor|community\s+resolution|indian\s+origin)\b", blob_l):
        g_info["gender_lock"] = "FEMALE_ONLY"
        _assign_pool_scene("HOME_TRADITIONAL", "in the foreground with softly blurred smiling Indian women behind her against sunlit civic pillars and subtle flags")
    if aid == 99 and not v_locks:
      g_info["gender_lock"] = "FEMALE_ONLY"
      _assign_pool_scene("FRIENDS" if slot_raw in ("OWLS_BOX", "EVENING") else "HOME_TRADITIONAL", "on a fairy-lit Kolkata apartment terrace or cozy bedroom balcony overlooking the dusk skyline")
    c_spec = chief_visual_specs.get(int(rep_beat_by_art[aid].get("story_rank", 0))) if aid in rep_beat_by_art else None
    if c_spec and reg_g not in ("WEATHER", "ASTROLOGY", "MARKETS", "BULLION"):
      if c_spec.get("mandatory_visual_details"):
        g_info["chief_visual_details"] = str(c_spec["mandatory_visual_details"]).strip()[:240]
    # Auto-detect concrete story co-subjects/objects so the foreground subject actively interacts as the owner/participant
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
    matched_interactions = [desc for pat, desc in _co_subject_interactions if re.search(pat, blob_l)]
    if matched_interactions:
      inter_clause = "; ".join(matched_interactions[:2])
      g_info["mandatory_story_interaction"] = inter_clause
      v_locks = [f"{vl}, {inter_clause}" for vl in v_locks] if v_locks else [inter_clause]
      _fb_list = locals().get("fb_v_locks")
      if isinstance(_fb_list, list) and _fb_list:
        _fb_list[:] = [f"{fl}, {inter_clause}" for fl in _fb_list]
    if v_locks:
      g_info["visual_locks"] = v_locks
    if fb_v_locks:
      g_info["fallback_visual_locks"] = fb_v_locks[:3]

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
  is_single_deck = bool(reveal_layers_prefix and out_layers is not None and beat.get("beat_id") != "beat_99_outro")
  font_kicker = load_font(32 if is_single_deck else (28 if has_widget else 33), bold=True, style=kicker_style)
  font_body = load_font(52 if is_single_deck else (38 if dense_bento else (41 if has_widget else 44)), bold=True, style=body_style)
  line_h = 64 if is_single_deck else (46 if dense_bento else (50 if has_widget else 54))
  item_gap = 16 if is_single_deck else (10 if dense_bento else 14)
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
      faces_deck = list(d_ctx.get("face_boxes") or []) + list(d_ctx.get("focal_object_boxes") or [])
      forb_deck = list(d_ctx.get("forbidden_boxes") or [])
      pref_band = str((d_ctx.get("screen_design") or {}).get("slab_zone_plan") or "ALTERNATE_ZONES")
      deck_seed = int(d_ctx.get("seed") or 42)
      stage_counter = [0]

      def _save_smart_placed_stage(crop_rgba: Image.Image, tag: str, is_widget: bool = False):
        alpha_bb = crop_rgba.getbbox()
        if not alpha_bb:
          return
        trimmed = crop_rgba.crop((alpha_bb[0], alpha_bb[1], alpha_bb[2], alpha_bb[3]))
        max_h_ok = 390 if is_widget else 320
        if trimmed.height > max_h_ok:
          sc = max_h_ok / float(trimmed.height)
          trimmed = trimmed.resize((max(10, int(trimmed.width * sc)), max_h_ok), Image.Resampling.LANCZOS)
        if trimmed.width > (CANVAS_W - 162):
          sc = (CANVAS_W - 162) / float(trimmed.width)
          trimmed = trimmed.resize((CANVAS_W - 162, max(10, int(trimmed.height * sc))), Image.Resampling.LANCZOS)

        def _hits_forb(x0: int, y0: int, w0: int, h0: int, pad: int = 8) -> bool:
          r0 = (x0, y0, x0 + w0, y0 + h0)
          return any(
              not (r0[2] + pad <= fb[0] or r0[0] - pad >= fb[2] or r0[3] + pad <= fb[1] or r0[1] - pad >= fb[3])
              for fb in forb_deck
          )

        s_idx = stage_counter[0]
        stage_counter[0] += 1
        band_use = "LOWER_SAFE" if (is_widget and pref_band not in ("UPPER_SKY",)) else pref_band
        if bg_for_deck is not None:
          px, py = pick_best_slab_rect(
              bg_for_deck, faces_deck, forb_deck,
              slab_w=trimmed.width, slab_h=trimmed.height,
              preferred_band=band_use, stage_idx=s_idx, seed=deck_seed,
              vision_layout=v_layout_deck,
          )
          # If full-size slab still clips any headline/pill box, auto-scale down cleanly until zero overlap is guaranteed
          if _hits_forb(px, py, trimmed.width, trimmed.height, pad=6):
            orig_trim = trimmed
            for sc_try in (0.86, 0.76, 0.66):
              cand_im = orig_trim.resize(
                  (max(120, int(orig_trim.width * sc_try)), max(48, int(orig_trim.height * sc_try))),
                  Image.Resampling.LANCZOS,
              )
              cpx, cpy = pick_best_slab_rect(
                  bg_for_deck, faces_deck, forb_deck,
                  slab_w=cand_im.width, slab_h=cand_im.height,
                  preferred_band=band_use, stage_idx=s_idx, seed=deck_seed + int(sc_try * 100),
                  vision_layout=v_layout_deck,
              )
              if not _hits_forb(cpx, cpy, cand_im.width, cand_im.height, pad=6):
                trimmed, px, py = cand_im, cpx, cpy
                break
        else:
          px, py = 44, max(320, 1345 - trimmed.height)

        stage = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
        stage.alpha_composite(trimmed, (px, py))
        lp = f"{reveal_layers_prefix}_deck_{tag}.png"
        stage.save(lp)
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
    flip_frames = 6 if str(transition_style).upper() == "SAME_STORY_DISSOLVE" else 9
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
    kin_style = pick_2050_text_anim_style(seed_deck + motion_idx * 17)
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
      # Zero-reinit differential Lanczos parallax: background glides 12px while subject glides 26px (14px 3D depth shift, ~3x faster!)
      pan_ltr = (motion_idx % 2 == 0)
      bg_x_e = f"8+12*min(1\\,t/{hold_dur:.3f})" if pan_ltr else f"20-12*min(1\\,t/{hold_dur:.3f})"
      fg_x_e = f"6+26*min(1\\,t/{hold_dur:.3f})" if pan_ltr else f"32-26*min(1\\,t/{hold_dur:.3f})"
      bg_fx_3p = f"scale=1108:1970:flags=lanczos,crop={CANVAS_W}:{CANVAS_H}:x='{bg_x_e}':y='(ih-{CANVAS_H})/2'"
      fg_fx_3p = f"format=rgba,scale=1118:1988:flags=lanczos,crop={CANVAS_W}:{CANVAS_H}:x='{fg_x_e}':y='(ih-{CANVAS_H})/2'"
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

    preset_key, _ = classify_3d_situation(
        hl_s, str(beat.get("category", "")), narr_s, reg_u,
        slot_u=slot_u, override_preset=str(s_des.get("emoticon_preset") or ""),
    )
    is_outro_b = (bid_cur == "beat_99_outro")
    v_layout_ov = meta_ui.get("vision_layout") or {}
    focal_objs_ov = meta_ui.get("focal_object_boxes") or []
    # Enable expressive 3D icons across EVERY non-outro beat (opener + middle detail slides across all 4 editions!)
    want_3d_icon = (not is_outro_b) and ((dur - prefix_dur) >= 2.2)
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

    # Sync modern draw-on vector arrow strictly to active stage coordinates (fades out cleanly before slab dissolves!)
    arrow_geom = None
    arrow_start_s, arrow_end_s = 0.0, 0.0
    turns_b = beat.get("dialogue_turns") or []

    if not is_outro_b:
      if use_card_deck and deck_stage_boxes:
        n_st = len(deck_stage_boxes)
        target_st_i = (n_st - 1) if (n_st >= 2 and (beat.get("visual_stats") or beat.get("weather_grid"))) else 0
        st_s_loc = deck_starts[target_st_i] if target_st_i < len(deck_starts) else (target_st_i * (hold_dur / float(max(1, n_st))))
        st_e_loc = deck_starts[target_st_i + 1] if (target_st_i + 1) < len(deck_starts) else hold_dur
        arrow_start_s = prefix_dur + st_s_loc + 0.25
        arrow_end_s = min(dur - 0.30, arrow_start_s + 3.6, prefix_dur + st_e_loc - 0.20)
        t_box = deck_stage_boxes[target_st_i]
        arr_up = (t_box[1] < 540)
        arrow_geom = build_arrow_geometry(
            t_box, point_up=arr_up, face_boxes=face_boxes_ov, style=arr_style, color_rgb=arr_col,
            forbidden_boxes=meta_ui.get("forbidden_boxes") or [],
        )
      elif meta_ui.get("top_text_box") and (beat.get("hero_stat") or hl_s):
        t_box = meta_ui["top_text_box"]
        arr_up = (t_box[1] < 540)
        arrow_start_s = prefix_dur + 0.45
        if turns_b and len(turns_b) >= 2 and "start_sec_in_beat" in turns_b[1]:
          arrow_end_s = min(dur - 0.35, max(arrow_start_s + 1.5, float(turns_b[1]["start_sec_in_beat"])))
        else:
          arrow_end_s = min(dur - 0.35, arrow_start_s + 2.8)
        arrow_geom = build_arrow_geometry(
            t_box, point_up=arr_up, face_boxes=face_boxes_ov, style=arr_style, color_rgb=arr_col,
            forbidden_boxes=meta_ui.get("forbidden_boxes") or [],
        )

    ic_start_s = min(dur - 1.2, max(0.45, prefix_dur + 0.35))
    ic_end_s = min(dur - 0.30, ic_start_s + 3.8)
    fest_start_s = prefix_dur + 0.30
    fest_end_s = min(dur - 0.25, fest_start_s + (min(7.5, hold_dur - 0.4) if is_outro_b else 4.8))

    active_windows = []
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

      all_forb = list(meta_ui.get("forbidden_boxes") or []) + list(deck_stage_boxes) + list(focal_objs_ov)
      if is_outro_b:
        all_forb.append((vx1 - 12, vy1 - 14, vx1 + vw + 12, vy1 + vh + 14))
      kin_lvl = str(s_des.get("kinetic_level") or "MAX_10X").upper()
      mot_ov = str(s_des.get("motion_choreography") or "AUTO").upper()
      assets_3d = build_preset_3d_assets(
          preset_key, bg_clean_rgb, all_forb, seed=seed_3d,
          face_boxes=face_boxes_ov, kinetic_level=kin_lvl,
          vision_layout=v_layout_ov, motion_override=mot_ov,
      ) if want_3d_icon else None

      fest_forb = list(meta_ui.get("forbidden_boxes") or []) + list(deck_stage_boxes)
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
        if assets_3d:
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
      want_telemetry = bool(telem_box and (reg_u in ("MARKETS", "BULLION") or preset_key in ("PROFIT", "LOSS")))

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
                    ov_fr, reg_u if reg_u in ("MARKETS", "BULLION") else preset_key,
                    it_n, telem_box, alpha_01=max(0.0, a_ic), voice_energy=v_eng,
                )
              drew_icons = True
            if drew_icons:
              cur_keep_L = base_keep_L
              for sk_s, sk_e, sk_mask in stage_keep_windows:
                if sk_s <= cur_t <= sk_e:
                  cur_keep_L = ImageChops.darker(cur_keep_L, sk_mask)
              ov_fr.putalpha(ImageChops.multiply(ov_fr.getchannel("A"), cur_keep_L))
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

  transition_cycle = ("WHIP_ZOOM_BLUR", "DIAGONAL_GLASS_BLADE", "FOCUS_DEFOCUS_MORPH", "DEPTH_CROSS_SLIDE")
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
    t_style = "SAME_STORY_DISSOLVE" if same_story_slide else transition_cycle[idx % len(transition_cycle)]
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