import argparse
from datetime import datetime, timedelta, timezone
import json
import os
import subprocess
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IST = timezone(timedelta(hours=5, minutes=30))


def resolve_edition_slot(explicit_slot: str = "") -> str:
  raw = (explicit_slot or "").strip().upper()
  if raw == "MORNING":
    return "MORNING"
  if raw == "EVENING":
    return "EVENING"
  if raw in ("AFTERNOON", "PINK", "PINK_BULLETIN"):
    return "PINK_BULLETIN"
  if raw in ("NIGHTLY", "OWLS", "OWLS_BOX"):
    return "OWLS_BOX"
  hr = datetime.now(IST).hour
  if 5 <= hr < 12:
    return "MORNING"
  if 12 <= hr < 17:
    return "PINK_BULLETIN"
  if 17 <= hr < 21:
    return "EVENING"
  return "OWLS_BOX"


def verify_artifacts(paths: list[str], step_name: str):
  for rel_path in paths:
    full_path = os.path.join(BASE_DIR, rel_path)
    if not os.path.isfile(full_path) or os.path.getsize(full_path) == 0:
      raise RuntimeError(
          f"[{step_name}] Completed with code 0, but required artifact is"
          f" missing or empty: {rel_path}"
      )


def run_step(
    step_num: int,
    title: str,
    script_name: str,
    args: list[str],
    expected_outputs: list[str],
):
  script_path = os.path.join(BASE_DIR, script_name)
  if not os.path.isfile(script_path):
    raise FileNotFoundError(f"Pipeline script not found: {script_path}")

  print("\n" + "=" * 72)
  print(f"STEP {step_num}/6: {title}")
  print("=" * 72, flush=True)

  t0 = time.perf_counter()
  cmd = [sys.executable, "-u", script_path, *args]
  env = dict(os.environ, PYTHONUNBUFFERED="1")
  subprocess.run(cmd, cwd=BASE_DIR, env=env, check=True)

  verify_artifacts(expected_outputs, f"Step {step_num}")
  elapsed = time.perf_counter() - t0
  print(f"\n[OK] Step {step_num} finished in {elapsed:.1f}s.", flush=True)


def main():
  parser = argparse.ArgumentParser(
      description="End-to-End Automated 3-Minute AI Newsroom Runner"
  )
  parser.add_argument(
      "slot",
      nargs="?",
      default="",
      help="Optional edition override: morning | pink | evening | owls",
  )
  parser.add_argument(
      "--start-step",
      type=int,
      default=1,
      choices=[1, 2, 3, 4, 5, 6],
      help="Resume pipeline from a specific step (default: 1)",
  )
  args = parser.parse_args()

  slot = resolve_edition_slot(args.slot)
  pipeline_start = time.perf_counter()

  print("=" * 72)
  print(
      f"AI NEWSROOM PIPELINE | EDITION: {slot} |"
      f" {datetime.now(IST).strftime('%Y-%m-%d %I:%M %p IST')}"
  )
  print("=" * 72, flush=True)

  steps = [
      (
          1,
          f"Ingest Live Feeds ({slot} Edition Only)",
          "step1_ingest_news.py",
          [slot],
          ["news_pipeline.db"],
      ),
      (
          2,
          f"Gemini Virality Ranking & Original Script ({slot})",
          "step2_gemini_editor.py",
          [slot],
          ["broadcast_package.json"],
      ),
      (
          3,
          "Indian-English Female Voiceover & Word Timestamps",
          "step3_generate_audio.py",
          [],
          [
              os.path.join("build", "master_voiceover.mp3"),
              os.path.join("build", "broadcast_subtitles.ass"),
              os.path.join("build", "timeline.json"),
          ],
      ),
      (
          4,
          "3D Blender Studio Keyframes & Motion Clips",
          "step4_render_newsroom.py",
          [],
          [os.path.join("build", "studio_3d_raw.mp4")],
      ),
      (
          5,
          "Final Broadcast Compositor (Header, Ticker, Subtitles & Audio)",
          "step5_final_compositor.py",
          [],
          [os.path.join("build", "timeline.json")],
      ),
      (
          6,
          "Generate Facebook & Instagram Descriptions (desc.txt)",
          "step6_generate_social_desc.py",
          [],
          ["desc.txt"],
      ),
  ]

  if args.start_step == 1:
    stale_files = [
        os.path.join(BASE_DIR, "broadcast_package.json"),
        os.path.join(BASE_DIR, "desc.txt"),
        os.path.join(BASE_DIR, "build", "timeline.json"),
        os.path.join(BASE_DIR, "build", "broadcast_subtitles.ass"),
        os.path.join(BASE_DIR, "build", "master_voiceover.mp3"),
        os.path.join(BASE_DIR, "build", "master_bgm.wav"),
        os.path.join(BASE_DIR, "build", "master_sfx.wav"),
        os.path.join(BASE_DIR, "build", "chapter_fill.png"),
        os.path.join(BASE_DIR, "build", "chapter_grid.png"),
        os.path.join(BASE_DIR, "build", "studio_3d_raw.mp4"),
        os.path.join(BASE_DIR, "build", "studio_theme.json"),
        os.path.join(BASE_DIR, "build", "deep_research_dossier.json"),
    ]
    for sf in stale_files:
      if os.path.isfile(sf):
        try:
          os.remove(sf)
        except OSError:
          pass
    import shutil as _shutil
    for stale_dir in (
        os.path.join(BASE_DIR, "build", "cf_backgrounds"),
        os.path.join(BASE_DIR, "build", "led_cards"),
        os.path.join(BASE_DIR, "build", "beat_3d_stills"),
        os.path.join(BASE_DIR, "build", "beat_3d_clips"),
        os.path.join(BASE_DIR, "build", "audio_beats"),
        os.path.join(BASE_DIR, "build", "bgm_segments"),
    ):
      if os.path.isdir(stale_dir):
        _shutil.rmtree(stale_dir, ignore_errors=True)
    print("[CLEAN] Purged previous edition artifacts, cards, audio & Cloudflare backgrounds.", flush=True)

  try:
    for step_num, title, script, step_args, outputs in steps:
      if step_num < args.start_step:
        print(f"[SKIP] Step {step_num}: {title}")
        continue
      run_step(step_num, title, script, step_args, outputs)

    # Read final metadata for summary
    timeline_path = os.path.join(BASE_DIR, "build", "timeline.json")
    with open(timeline_path, "r", encoding="utf-8") as f:
      tl = json.load(f)

    edition_id = tl.get("edition_id", "final_news")
    final_video = os.path.join(BASE_DIR, "output", f"{edition_id}_reel.mp4")
    verify_artifacts(
        [os.path.join("output", f"{edition_id}_reel.mp4")], "Final Output"
    )

    total_time = time.perf_counter() - pipeline_start
    print("\n" + "#" * 72)
    print(f"BROADCAST COMPLETE in {total_time:.1f}s")
    print(f"Video File : {final_video}")
    print(f"Duration   : {tl.get('total_duration_sec')}s (Max {tl.get('max_seconds', 470)}s)")
    print(f"Post Title : {tl.get('bulletin_title')}")
    print(f"Caption    : {tl.get('social_caption')}")
    print("#" * 72)

  except subprocess.CalledProcessError as exc:
    print(
        f"\n[PIPELINE STOPPED] Command failed with exit code {exc.returncode}:"
        f" {' '.join(exc.cmd)}",
        file=sys.stderr,
    )
    sys.exit(exc.returncode)
  except Exception as exc:
    print(f"\n[PIPELINE ERROR] {exc}", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
  main()