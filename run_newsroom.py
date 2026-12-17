import argparse
from datetime import datetime, timedelta, timezone
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(BASE_DIR, "news_pipeline.db")
BACKUP_DIR = os.path.join(BASE_DIR, "backups")
IST = timezone(timedelta(hours=5, minutes=30))


def _sqlite_atomic_copy(src_db: str, dst_db: str):
  os.makedirs(os.path.dirname(dst_db), exist_ok=True)
  src_conn = sqlite3.connect(src_db)
  dst_conn = sqlite3.connect(dst_db)
  try:
    src_conn.backup(dst_conn)
  finally:
    dst_conn.close()
    src_conn.close()


def backup_database_before_run(slot: str):
  """Saves atomic rolling DB snapshots (last_backup + pre_<SLOT>) right before Step 1 fetches news."""
  if not os.path.isfile(DB_FILE) or os.path.getsize(DB_FILE) == 0:
    print("[BACKUP] No existing news_pipeline.db yet; skipping pre-run snapshot.", flush=True)
    return
  last_bk = os.path.join(BACKUP_DIR, "news_pipeline_last_backup.db")
  slot_bk = os.path.join(BACKUP_DIR, f"news_pipeline_pre_{slot}.db")
  _sqlite_atomic_copy(DB_FILE, last_bk)
  _sqlite_atomic_copy(DB_FILE, slot_bk)
  print(f"[BACKUP] Updated rolling DB backups -> {os.path.basename(last_bk)} & {os.path.basename(slot_bk)}", flush=True)


def restore_database_backup(explicit_slot: str = "") -> str:
  """Restores pre-<SLOT> backup if explicit_slot was passed and exists, else restores last_backup."""
  candidates = []
  if explicit_slot:
    resolved = resolve_edition_slot(explicit_slot)
    candidates.append(os.path.join(BACKUP_DIR, f"news_pipeline_pre_{resolved}.db"))
  candidates.append(os.path.join(BACKUP_DIR, "news_pipeline_last_backup.db"))

  chosen = next((p for p in candidates if os.path.isfile(p) and os.path.getsize(p) > 0), "")
  if not chosen:
    raise FileNotFoundError(f"No DB backup found in {BACKUP_DIR}. Run the pipeline once first to create a snapshot.")

  for sidecar in (DB_FILE + "-wal", DB_FILE + "-shm", DB_FILE + "-journal"):
    if os.path.isfile(sidecar):
      try:
        os.remove(sidecar)
      except OSError:
        pass
  _sqlite_atomic_copy(chosen, DB_FILE)
  print(f"[RESTORE] Reverted news_pipeline.db cleanly from {os.path.basename(chosen)}", flush=True)
  return chosen


def purge_previous_build(slot: str = ""):
  """Completely wipes build/ and root run artifacts so ZERO stale clips, audio, or _opener.png survive."""
  build_dir = os.path.join(BASE_DIR, "build")
  if os.path.isdir(build_dir):
    shutil.rmtree(build_dir, ignore_errors=True)
  os.makedirs(build_dir, exist_ok=True)

  for root_f in ("broadcast_package.json", "desc.txt", "caption_short.txt", "first_comment.txt"):
    fp = os.path.join(BASE_DIR, root_f)
    if os.path.isfile(fp):
      try:
        os.remove(fp)
      except OSError:
        pass

  # Remove today's stale output reel for this exact slot so fresh runs never confuse old vs new output
  if slot:
    today_str = datetime.now(IST).strftime("%Y-%m-%d")
    old_reel = os.path.join(BASE_DIR, "output", f"{today_str}_{slot}_reel.mp4")
    if os.path.isfile(old_reel):
      try:
        os.remove(old_reel)
      except OSError:
        pass

  print("[CLEAN] Completely wiped build/, broadcast_package.json, desc.txt & stale slot reel.", flush=True)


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
  parser.add_argument(
      "--revert",
      action="store_true",
      help="Restore DB from pre-run backup, clean build/ and exit (e.g. python run_newsroom.py morning --revert)",
  )
  parser.add_argument(
      "--revert-run",
      action="store_true",
      help="Restore DB from pre-run backup, clean build/ and immediately re-run from Step 1",
  )
  args = parser.parse_args()

  slot = resolve_edition_slot(args.slot)
  pipeline_start = time.perf_counter()

  if args.revert:
    restore_database_backup(args.slot)
    purge_previous_build(slot)
    print("[OK] Database reverted and build folder cleaned. Ready for your next run.", flush=True)
    return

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

  if args.revert_run:
    restore_database_backup(args.slot)
    purge_previous_build(slot)
    args.start_step = 1
  elif args.start_step == 1:
    backup_database_before_run(slot)
    purge_previous_build(slot)

  if args.start_step == 1:
    from evergreen_rotation import lock_episode_blueprint
    lock_episode_blueprint(slot)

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