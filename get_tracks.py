#!/usr/bin/env python3
"""Download and match music tracks from a corpus database using YouTube search."""

import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import yt_dlp

from core.config import load_config, resolve_source_db_path

# Load configuration
_config = load_config()
_source_tracks_config = _config.get("source_tracks", {})

MAX_RANK = _source_tracks_config.get("max_rank")
MIN_DURATION = _source_tracks_config.get("min_duration", 30)
MAX_DURATION = _source_tracks_config.get("max_duration", 1200)
SEARCH_RESULTS = _source_tracks_config.get("search_results", 8)
SOURCE_DATABASE = _source_tracks_config.get(
    "source_database", "sources/IDM_Corpus_export.sqlite3"
)
DOWNLOAD_DIR = _source_tracks_config.get("download_dir", "downloaded_tracks")
DOWNLOAD_ARCHIVE = _source_tracks_config.get(
    "download_archive", "downloaded_tracks/.downloaded.txt"
)


def normalize(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def token_set(text: str) -> set:
    return {t for t in normalize(text).split() if len(t) >= 3}


def overlap_ratio(needle: str, haystack: str) -> float:
    n = token_set(needle)
    h = token_set(haystack)
    if not n:
        return 0.0
    return len(n & h) / len(n)


def resolve_download_paths() -> tuple[Path, Path]:
    """Resolve output and archive paths from config."""
    analyse_dir = Path(__file__).resolve().parent

    out_dir = Path(DOWNLOAD_DIR)
    if not out_dir.is_absolute():
        out_dir = analyse_dir / out_dir
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    archive_path = Path(DOWNLOAD_ARCHIVE)
    if not archive_path.is_absolute():
        archive_path = analyse_dir / archive_path
    archive_path = archive_path.resolve()
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    return out_dir, archive_path


def apply_rank_filter(tracks: List[Dict]) -> List[Dict]:
    """Filter tracks by configured max_rank when present."""
    if not isinstance(MAX_RANK, int):
        return tracks
    return [
        track
        for track in tracks
        if isinstance(track.get("rank"), int) and int(track["rank"]) <= MAX_RANK
    ]


def get_tracks(db_path: Path) -> List[Dict]:
    """Fetch tracks from database with Artist, Track, and Rank columns."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        query = "SELECT Artist, Track, Rank, Duration FROM tracks"
        rows = conn.execute(query).fetchall()

        out = []
        for row in rows:
            out.append(
                {
                    "rank": int(row["Rank"]) if row["Rank"] else None,
                    "artist": str(row["Artist"] or "").strip(),
                    "track": str(row["Track"] or "").strip(),
                    "duration": float(row["Duration"]) / 1000.0 if row["Duration"] else None,
                }
            )
        return out
    finally:
        conn.close()


def find_match(artist: str, track: str) -> Optional[Dict]:
    """Find best matching YouTube video for given artist/track."""
    query = f"{artist} {track} audio"

    search_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": False,
        "noplaylist": True,
    }

    with yt_dlp.YoutubeDL(search_opts) as ydl:
        try:
            info = ydl.extract_info(
                f"ytsearch{SEARCH_RESULTS}:{query}", download=False)
        except Exception:
            return None

    entries = info.get("entries", []) if info else []
    best: Optional[Tuple[float, Dict]] = None

    for e in entries:
        if not e:
            continue
        duration = e.get("duration") or 0
        if not (MIN_DURATION < duration < MAX_DURATION):
            continue

        title = e.get("title") or ""
        uploader = e.get("uploader") or ""
        channel = e.get("channel") or ""
        e_artist = e.get("artist") or ""
        e_track = e.get("track") or ""

        artist_text = " ".join([title, uploader, channel, e_artist])
        track_text = " ".join([title, e_track])

        artist_ratio = overlap_ratio(artist, artist_text)
        track_ratio = overlap_ratio(track, track_text)

        # Require partial presence for both artist and track.
        if artist_ratio <= 0 or track_ratio <= 0:
            continue

        score = (artist_ratio * 0.45) + (track_ratio * 0.55)
        if not best or score > best[0]:
            best = (score, e)

    return best[1] if best else None


def download_entry(
    entry: Dict, out_dir: Path, archive_path: Path, rank: Optional[int] = None
) -> None:
    """Download YouTube audio entry.

    Args:
        entry: yt-dlp info dict
        out_dir: Output directory
        archive_path: Path to download archive file
        rank: Optional rank for filename formatting
    """
    url = entry.get("webpage_url") or entry.get("url")
    if not url:
        return

    # Format filename as "<Rank> - <Artist> - <Track>" if rank is available
    if rank is not None:
        artist = entry.get("artist") or "Unknown"
        track = entry.get("track") or entry.get("title") or "Unknown"
        outtmpl = str(out_dir / f"{rank} - {artist} - {track}.%(ext)s")
    else:
        outtmpl = str(out_dir / "%(uploader)s - %(title)s [%(id)s].%(ext)s")

    dl_opts = {
        "quiet": False,
        "no_warnings": True,
        "noplaylist": True,
        "outtmpl": outtmpl,
        "download_archive": str(archive_path),
        "format": "bestaudio/best",
    }

    with yt_dlp.YoutubeDL(dl_opts) as ydl:
        try:
            ydl.download([url])
        except Exception as e:
            print(f"  Error downloading {url}: {e}")


def main() -> None:
    db_path = resolve_source_db_path(_config)
    out_dir, archive_path = resolve_download_paths()

    tracks = apply_rank_filter(get_tracks(db_path))
    print(f"Loaded {len(tracks)} tracks from {db_path}")

    for i, t in enumerate(tracks, start=1):
        rank = t.get("rank")
        artist = t["artist"]
        track = t["track"]
        if not artist or not track:
            continue

        label = f"{artist} - {track}"
        rank_str = f"#{rank} " if rank else ""
        print(f"[{i}/{len(tracks)}] {rank_str}Searching: {label}")

        match = find_match(artist, track)
        if not match:
            print("  No acceptable match found.")
            continue

        duration = match.get("duration")
        title = match.get("title")
        uploader = match.get("uploader")
        print(f"  Match: {title} | {uploader} | {duration}s")
        download_entry(match, out_dir, archive_path, rank)


if __name__ == "__main__":
    main()
