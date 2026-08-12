#!/usr/bin/env python3
"""Download and analyze tracks with resumable high-water-mark tracking.

Usage:
    python analysis_pipeline.py
    python analysis_pipeline.py --fresh
    python analysis_pipeline.py "optional filter 1" "optional filter 2" ...

Resume state is derived from the latest successfully saved analysis row in the
analysis database.
"""

from __future__ import annotations
import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from get_tracks import (
    MAX_RANK,
    apply_rank_filter,
    download_entry,
    find_match,
    get_tracks as fetch_source_tracks,
    resolve_download_paths,
)
from output import load_latest_analysis_state
from core.config import load_config, resolve_source_db_path

DEFAULT_CONFIG_PATH = "config.toml"
DEFAULT_PRIVATE_CONFIG_PATH = "private_config.toml"
DEFAULT_ANALYSE_SCRIPT = "analyse_track.py"


def run(
    cmd: list[str], env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)




def resolve_analysis_db_path(cfg: dict[str, Any]) -> Path:
    """Resolve analysis DB path from config relative to Analyse/."""
    db_path = str(cfg.get("potato_db", "output/analysis_results.db"))
    analyse_dir = Path(__file__).resolve().parent
    candidate = Path(db_path)
    if not candidate.is_absolute():
        candidate = analyse_dir / candidate
    return candidate.resolve()




def download_track_from_source(
    artist: str, track: str, rank: int | None
) -> tuple[Path | None, str | None]:
    """Download one matched track and return the file path and YouTube URL."""
    match = find_match(artist, track)
    if not match:
        return None, None

    youtube_url_obj = match.get("webpage_url") or match.get("url")
    youtube_url = str(youtube_url_obj) if isinstance(youtube_url_obj, str) else None

    out_dir, archive_path = resolve_download_paths()

    before = {p.resolve() for p in out_dir.iterdir() if p.is_file()}
    download_entry(match, out_dir, archive_path, rank=rank)
    after = [p.resolve() for p in out_dir.iterdir() if p.is_file()]

    new_files = [p for p in after if p not in before and p.name != ".downloaded.txt"]
    if new_files:
        return max(new_files, key=lambda p: p.stat().st_mtime), youtube_url

    # Fallback: if file already existed due to archive/history, pick most recent audio file.
    audio_exts = {".flac", ".wav", ".m4a", ".mp3", ".ogg", ".opus", ".webm"}
    candidates = [p for p in after if p.suffix.lower() in audio_exts]
    if candidates:
        return max(candidates, key=lambda p: p.stat().st_mtime), youtube_url
    return None, youtube_url


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Load tracks from source DB, download each, analyze with analyse_track.py, then delete it."
    )
    parser.add_argument(
        "tracks",
        nargs="*",
        help="Optional filter string(s); only DB tracks matching any filter are processed",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore existing analysis DB state and process tracks from the beginning",
    )
    args = parser.parse_args()

    cfg = load_config(DEFAULT_CONFIG_PATH)
    analysis_db_path = resolve_analysis_db_path(cfg)

    db_path = resolve_source_db_path(cfg)
    source_tracks: list[dict[str, Any]] = apply_rank_filter(
        fetch_source_tracks(db_path)
    )
    if args.tracks:
        filters = [f.lower().strip() for f in args.tracks if f.strip()]
        source_tracks = [
            t
            for t in source_tracks
            if any(
                flt in f"{t.get('artist', '')} - {t.get('track', '')}".lower()
                for flt in filters
            )
        ]

    tracks_to_process: list[dict[str, Any]] = [
        t for t in source_tracks if t.get("artist") and t.get("track")
    ]

    if isinstance(MAX_RANK, int):
        print(f"Applying source track rank filter: max_rank={MAX_RANK}")

    track_keys = [f"{t['artist']} - {t['track']}" for t in tracks_to_process]

    if args.fresh:
        if analysis_db_path.exists():
            try:
                os.remove(analysis_db_path)
                print(f"Deleted existing analysis database: {analysis_db_path}")
            except OSError as exc:
                sys.stderr.write(f"Warning: failed to delete '{analysis_db_path}': {exc}\n")
                
        out_dir, _ = resolve_download_paths()
        if out_dir.exists():
            try:
                import shutil
                shutil.rmtree(out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                print(f"Cleared downloads directory: {out_dir}")
            except OSError as exc:
                sys.stderr.write(f"Warning: failed to clear downloads directory '{out_dir}': {exc}\n")
    else:
        state = load_latest_analysis_state(str(analysis_db_path))
        if state is not None:
            last_track = state.get("track")
            last_artist = state.get("artist")
            last_title = state.get("title")
            last_rank = state.get("rank")
            last_youtube_url = state.get("youtube_url")
            if last_track in track_keys:
                start_idx = track_keys.index(last_track) + 1
                tracks_to_process = tracks_to_process[start_idx:]
                last_label = (
                    f"{last_artist} - {last_title}"
                    if isinstance(last_artist, str) and isinstance(last_title, str)
                    else str(last_track)
                )
                rank_text = f", rank={last_rank}" if isinstance(last_rank, int) else ""
                url_text = (
                    f", youtube_url='{last_youtube_url}'"
                    if isinstance(last_youtube_url, str) and last_youtube_url
                    else ""
                )
                print(
                    "Resuming after last successful item: "
                    f"track='{last_label}'{rank_text}{url_text}"
                )
            else:
                print(
                    "Analysis DB state found but high-water-mark track is not in this run list; "
                    "processing full input list."
                )

    if not tracks_to_process:
        print(
            "Nothing to do: all requested tracks are already past the high-water-mark."
        )
        return 0

    for idx, track_entry in enumerate(tracks_to_process, start=1):
        artist = str(track_entry["artist"])
        title = str(track_entry["track"])
        rank_obj = track_entry.get("rank")
        rank = int(rank_obj) if isinstance(rank_obj, int) else None
        duration = track_entry.get("duration")
        track_key = f"{artist} - {title}"

        print(f"[{idx}/{len(tracks_to_process)}] Processing: {track_key}")

        downloaded_file, youtube_url = download_track_from_source(artist, title, rank)

        if not downloaded_file:
            sys.stderr.write(
                f"Could not find or download an audio file for '{track_key}'. Skipping.\n"
            )
            continue

        analyse_cmd = [sys.executable, DEFAULT_ANALYSE_SCRIPT, str(downloaded_file)]
        analyse_env = os.environ.copy()
        analyse_env["AEMGEN_ARTIST"] = artist
        analyse_env["AEMGEN_TRACK"] = title
        if youtube_url:
            analyse_env["AEMGEN_YOUTUBE_URL"] = youtube_url
        else:
            analyse_env.pop("AEMGEN_YOUTUBE_URL", None)
        if rank is not None:
            analyse_env["AEMGEN_RANK"] = str(rank)
        else:
            analyse_env.pop("AEMGEN_RANK", None)
        if duration is not None:
            analyse_env["AEMGEN_EXPECTED_DURATION"] = str(duration)
        else:
            analyse_env.pop("AEMGEN_EXPECTED_DURATION", None)
        analyse_res = run(analyse_cmd, env=analyse_env)

        # Always attempt cleanup after analysis attempt.
        try:
            if downloaded_file.exists():
                os.remove(downloaded_file)
        except OSError as exc:
            sys.stderr.write(f"Warning: failed to delete '{downloaded_file}': {exc}\n")

        sys.stdout.write(analyse_res.stdout)
        sys.stderr.write(analyse_res.stderr)
        if analyse_res.returncode != 0:
            return analyse_res.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
