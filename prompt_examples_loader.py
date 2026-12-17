import json
import os
import random
import re
from typing import Any, Optional

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EXAMPLES_PATH = os.path.join(_BASE_DIR, "assets", "prompt_examples.json")

_CACHE: dict[str, Any] = {"path": "", "mtime": 0.0, "data": {}}

_REGION_LENS = {
    "WEST_BENGAL": (
        "Region lens (WEST_BENGAL): Anchor stakes in Kolkata Metro, local roads, household bills, "
        "and everyday para/family reality."
    ),
    "INDIA": (
        "Region lens (INDIA): Anchor stakes in middle-class EMIs, train/flight tickets, UPI/taxes, "
        "and monthly household budgets."
    ),
    "WORLD": (
        "Region lens (WORLD): Connect distant global shocks to Indian petrol, gold, flight routes, "
        "visa wait times, or diaspora families."
    ),
}


def load_examples_bank(path: str = DEFAULT_EXAMPLES_PATH) -> dict:
  target = path if os.path.isfile(path) else os.path.join("assets", "prompt_examples.json")
  if not os.path.isfile(target):
    return {}
  try:
    mt = os.path.getmtime(target)
    if _CACHE["path"] == target and _CACHE["mtime"] == mt and _CACHE["data"]:
      return _CACHE["data"]
    with open(target, "r", encoding="utf-8-sig") as f:
      data = json.load(f)
    if isinstance(data, dict):
      _CACHE["path"] = target
      _CACHE["mtime"] = mt
      _CACHE["data"] = data
      return data
  except Exception as exc:
    print(f"[Examples Loader Warning] Could not load {target}: {exc}", flush=True)
  return {}


def new_episode_state() -> dict:
  return {"direct_warning_used": 0, "used_ids": set()}


def format_global_guardrails(path: str = DEFAULT_EXAMPLES_PATH) -> str:
  bank = load_examples_bank(path)
  rules = ((bank.get("meta") or {}).get("global_guardrails")) or []
  if not rules:
    return ""
  lines = ["### GLOBAL ARTICULATION & GROUNDING GUARDRAILS (APPLY TO EVERY LINE):"]
  for r in rules:
    lines.append(f"- {r}")
  return "\n".join(lines) + "\n"


def _select_pair(
    pool: list[dict],
    seed: str,
    max_n: int = 2,
    state: Optional[dict] = None,
    max_direct_warning: int = 1,
    subtopic_filter: str = "",
    exclude_subtopics: tuple[str, ...] = (),
) -> list[dict]:
  if not pool or max_n <= 0:
    return []

  rng = random.Random(seed)
  st = state if state is not None else new_episode_state()
  warn_used = int(st.get("direct_warning_used", 0))

  # Subtopic scoping (prevents intimate-hygiene examples leaking into skincare/eyeliner)
  working = list(pool)
  if subtopic_filter:
    sf_u = subtopic_filter.strip().upper()
    matched = [x for x in working if str(x.get("subtopic_tag") or "").upper() == sf_u]
    others = [
        x for x in working
        if str(x.get("subtopic_tag") or "").upper() != sf_u
        and str(x.get("subtopic_tag") or "").upper() not in {e.upper() for e in exclude_subtopics}
    ]
    if len(matched) >= max_n:
      working = matched
    elif matched:
      rng.shuffle(others)
      working = matched + others[: max(0, max_n - len(matched) + 1)]
    elif others:
      working = others
  elif exclude_subtopics:
    ex_u = {e.upper() for e in exclude_subtopics}
    safe = [x for x in working if str(x.get("subtopic_tag") or "").upper() not in ex_u]
    if len(safe) >= max_n:
      working = safe

  # Enforce episode-wide DIRECT_WARNING ('STOP...') budget when enough non-warning items exist
  if warn_used >= max_direct_warning:
    non_warn = [x for x in working if str(x.get("interrupt_angle") or "").upper() != "DIRECT_WARNING"]
    if len(non_warn) >= min(max_n, len(working)):
      working = non_warn

  if len(working) <= max_n:
    picked = working
  else:
    # Keep subtopic-locked lead first if only 1 exact subtopic matched
    if subtopic_filter:
      sf_u = subtopic_filter.strip().upper()
      exact = [x for x in working if str(x.get("subtopic_tag") or "").upper() == sf_u]
      rest = [x for x in working if str(x.get("subtopic_tag") or "").upper() != sf_u]
      rng.shuffle(exact)
      rng.shuffle(rest)
      shuffled = exact + rest
    else:
      shuffled = list(working)
      rng.shuffle(shuffled)

    picked = [shuffled[0]]
    used_angles = {str(shuffled[0].get("interrupt_angle") or "").upper()}
    for cand in shuffled[1:]:
      if len(picked) >= max_n:
        break
      ang = str(cand.get("interrupt_angle") or "").upper()
      if ang == "DIRECT_WARNING" and (warn_used + sum(1 for p in picked if str(p.get("interrupt_angle") or "").upper() == "DIRECT_WARNING")) >= max_direct_warning:
        continue
      if ang and ang in used_angles:
        continue
      picked.append(cand)
      if ang:
        used_angles.add(ang)
    if len(picked) < max_n:
      for cand in shuffled[1:]:
        if cand not in picked:
          picked.append(cand)
          if len(picked) >= max_n:
            break

  for item in picked:
    if str(item.get("interrupt_angle") or "").upper() == "DIRECT_WARNING":
      st["direct_warning_used"] = int(st.get("direct_warning_used", 0)) + 1
    if item.get("id"):
      st.setdefault("used_ids", set()).add(item["id"])
  return picked[:max_n]


def _format_single_example(section: str, ex: dict, idx: int) -> str:
  if section == "step3a_voice_direction":
    bad_s = json.dumps(ex.get("bad", {}), ensure_ascii=False)
    good_s = json.dumps(ex.get("good", {}), ensure_ascii=False)
    ctx = str(ex.get("context") or "").strip()
    return (
        f"  Example {idx} ({ctx}):\n"
        f"    WEAK/WRONG: {bad_s}\n"
        f"    TARGET:     {good_s}"
    )

  if section == "step6_social_desc":
    bad_s = str(ex.get("bad") or "").strip()
    g_obj = ex.get("good") or {}
    if isinstance(g_obj, dict):
      vis = str(g_obj.get("visible_top_400_chars") or "").strip().replace("\n", " \\n ")
      why = str(g_obj.get("why") or "").strip()
      return (
          f"  Example {idx}:\n"
          f"    DRY:    {bad_s}\n"
          f"    BETTER (top <=400 chars): {vis}\n"
          f"    WHY:    {why}"
      )
    return f"  Example {idx}:\n    DRY: {bad_s}\n    BETTER: {g_obj}"

  if "boring" in ex and "catchy" in ex:
    ang = str(ex.get("interrupt_angle") or "").strip()
    ang_lbl = f" [{ang}]" if ang else ""
    why = str(ex.get("why") or "").strip()
    return (
        f"  Example {idx}{ang_lbl}:\n"
        f"    DRY:    {ex['boring']}\n"
        f"    BETTER: {ex['catchy']}\n"
        f"    WHY:    {why}"
    )

  # step2_call1_prioritization & step4_art_director (bad/good/why)
  why = str(ex.get("why") or "").strip()
  return (
      f"  Example {idx}:\n"
      f"    WEAK:   {ex.get('bad', '')}\n"
      f"    BETTER: {ex.get('good', '')}\n"
      f"    WHY:    {why}"
  )


def format_section_examples(
    section: str,
    key: str,
    seed: str,
    state: Optional[dict] = None,
    subtopic_filter: str = "",
    exclude_subtopics: tuple[str, ...] = (),
    header_label: str = "",
    path: str = DEFAULT_EXAMPLES_PATH,
) -> str:
  bank = load_examples_bank(path)
  meta = bank.get("meta") or {}
  max_n = min(2, int(meta.get("max_examples_per_prompt", 2)))
  max_warn = int(meta.get("max_direct_warning_per_episode", 1))
  pool = ((bank.get(section) or {}).get(key)) or []
  picked = _select_pair(
      pool,
      seed=seed,
      max_n=max_n,
      state=state,
      max_direct_warning=max_warn,
      subtopic_filter=subtopic_filter,
      exclude_subtopics=exclude_subtopics,
  )
  if not picked:
    return ""
  title = header_label or f"STYLE CONTRAST ({key} — FRAMING ONLY, DO NOT COPY SAMPLE FACTS)"
  lines = [f"- **{title}:**"]
  for i, ex in enumerate(picked, start=1):
    lines.append(_format_single_example(section, ex, i))
  return "\n".join(lines)


def classify_news_example_category(brief: dict) -> str:
  cat = str(brief.get("category") or "").upper()
  tier = str(brief.get("front_page_tier") or "").upper()
  blob = f"{brief.get('category_slug', '')} {brief.get('flashpoint_summary', '')}".lower()

  if cat in ("DISASTER", "AVIATION"):
    return "DISASTER_HAZARD"
  if cat == "CRIME":
    return "CRIME_COURT"
  if cat == "ECONOMY":
    return "ECONOMY_STOCKS"
  if cat == "SPORTS":
    return "SPORTS"
  if cat in ("HEALTH", "SCIENCE & TECH"):
    return "HEALTH_SCIENCE"
  if cat in ("WORLD AFFAIRS", "DEFENSE"):
    return "WORLD_GEOPOLITICS"
  if cat == "POLITICS":
    if tier == "SCANDAL_CRIME_FRAUD" or re.search(r"\b(arrest|bail|court|verdict|scam|fraud|bribe|raid)\b", blob):
      return "CRIME_COURT"
    return "POLICY_TAX_POLITICS"

  if tier == "SCANDAL_CRIME_FRAUD" or re.search(r"\b(cyber|apk|scam|fraud|murder|assault|fir|arrest|bail)\b", blob):
    return "CRIME_COURT"
  if tier == "HOUSEHOLD_HEALTH_CLIMATE":
    if re.search(r"\b(blast|explosion|mine|flood|earthquake|flight|crash|fire|cyclone)\b", blob):
      return "DISASTER_HAZARD"
    return "HEALTH_SCIENCE"
  if tier == "BORDER_GEOPOLITICS_CYBER":
    return "WORLD_GEOPOLITICS"
  if tier == "CULTURE_SPORTS_VIRAL":
    return "SPORTS"
  return "POLICY_TAX_POLITICS"


def format_news_examples(
    brief: dict,
    seed: str,
    state: Optional[dict] = None,
    path: str = DEFAULT_EXAMPLES_PATH,
) -> str:
  ex_cat = classify_news_example_category(brief)
  reg = str(brief.get("region") or "INDIA").upper()
  lens_line = _REGION_LENS.get(reg, _REGION_LENS["INDIA"])
  body = format_section_examples(
      section="step2_news_categories",
      key=ex_cat,
      seed=seed,
      state=state,
      header_label=f"ARTICULATION EXAMPLES ({ex_cat} — BORROW STRUCTURE & RHYTHM ONLY, NEVER COPY SAMPLE FACTS/NUMBERS)",
      path=path,
  )
  if not body:
    return ""
  return f"\n### STORY-MATCHED EXAMPLES (2 RANDOMIZED PAIRS — ZERO 'STOP' MONOTONY):\n{lens_line}\n{body}\n"


def resolve_pink_beauty_subtopic(blueprint: dict) -> tuple[str, tuple[str, ...]]:
  """Maps today's drawn Pink BEAUTY_WEATHER broad category to the matching example subtopic filter."""
  cat_txt = str(((blueprint.get("bone_categories") or {}).get("BEAUTY_WEATHER")) or "").lower()
  if re.search(r"\b(intimate|urinary|burning|nipple|breast|menstrual|period|reproductive|midlife)\b", cat_txt):
    return "INTIMATE_HYGIENE", ()
  if re.search(r"\b(kajal|eyeliner|hair|nail|mehendi|alta|eyebrow|lash)\b", cat_txt):
    return "EYELINER_HAIR", ("INTIMATE_HYGIENE",)
  return "SKINCARE", ("INTIMATE_HYGIENE",)