"""Potato DB (SQLite) persistence for analysis results."""

import json
import sqlite3
from pathlib import Path
from uuid import uuid4
from datetime import datetime
from typing import Dict, Any, Optional
import re


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS analyses (
            id TEXT PRIMARY KEY,
            artist TEXT,
            track TEXT,
            rank INTEGER,
            youtube_url TEXT,
            created_at TEXT NOT NULL,
            duration REAL,
            bpm REAL,
            time_signature TEXT,
            result_json TEXT
        )
        """
    )


def _migrate_filename_to_artist_track_rank(conn: sqlite3.Connection) -> None:
    """Migrate legacy schema with `filename` column to artist/track/rank columns."""
    cur = conn.execute("PRAGMA table_info(analyses)")
    cols = [str(row[1]) for row in cur.fetchall()]
    if not cols:
        _create_schema(conn)
        conn.commit()
        return

    has_legacy = "filename" in cols
    has_new = all(c in cols for c in ("artist", "track", "rank"))
    if not has_legacy or has_new:
        return

    conn.execute("ALTER TABLE analyses RENAME TO analyses_old")
    _create_schema(conn)
    conn.execute(
        """
        INSERT INTO analyses (id, artist, track, rank, youtube_url, created_at, duration, bpm, time_signature, result_json)
        SELECT id, NULL, NULL, NULL, NULL, created_at, duration, bpm, time_signature, result_json
        FROM analyses_old
        """
    )
    conn.execute("DROP TABLE analyses_old")
    conn.commit()


def _ensure_column(conn: sqlite3.Connection, name: str, definition: str) -> None:
    cur = conn.execute("PRAGMA table_info(analyses)")
    cols = {str(row[1]) for row in cur.fetchall()}
    if name not in cols:
        conn.execute(f"ALTER TABLE analyses ADD COLUMN {name} {definition}")


def _parse_metadata_from_path(
    source_path: str,
) -> tuple[Optional[str], Optional[str], Optional[int]]:
    """Parse '<rank> - <artist> - <track>' from source filename when available."""
    stem = Path(source_path).stem if source_path else ""
    m = re.match(r"^\s*(\d+)\s*-\s*(.*?)\s*-\s*(.*?)\s*$", stem)
    if not m:
        return None, None, None
    rank_val = None
    try:
        rank_val = int(m.group(1))
    except Exception:
        rank_val = None
    artist = m.group(2).strip() or None
    track = m.group(3).strip() or None
    return artist, track, rank_val


def ensure_potato_db(conn: sqlite3.Connection) -> None:
    """Create the simple potato DB schema if it doesn't exist."""
    _create_schema(conn)
    _migrate_filename_to_artist_track_rank(conn)
    _ensure_column(conn, "youtube_url", "TEXT")
    conn.commit()
    # helpful indexes for common queries
    try:
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analyses_bpm ON analyses(bpm)")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_analyses_duration ON analyses(duration)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_analyses_artist_track ON analyses(artist, track)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analyses_rank ON analyses(rank)")
        conn.commit()
    except Exception:
        # ignore index creation failures on older SQLite versions
        pass


def save_to_potato_db(
    db_path: str,
    source_path: str,
    results: Dict[str, Any],
    store_mode: str = "full",
    artist: Optional[str] = None,
    track: Optional[str] = None,
    rank: Optional[int] = None,
    youtube_url: Optional[str] = None,
) -> str:
    """Persist the analysis `results` into the SQLite potato DB.

    The function stores a compact record with artist/track/rank, timestamp, duration, bpm,
    time_signature (JSON string) and the full result JSON.

    Args:
        db_path: Path to SQLite database file
        source_path: Path to source audio file
        results: Analysis results dictionary
        store_mode: "full" or "summary" storage mode
        artist: Optional artist metadata
        track: Optional track metadata
        rank: Optional rank metadata
        youtube_url: Optional source YouTube URL

    Returns:
        The inserted row id (uuid string)
    """
    rid = str(uuid4())
    now = datetime.utcnow().isoformat() + "Z"
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        ensure_potato_db(conn)

        # safe extraction of summary fields
        duration = None
        try:
            duration = float(results.get("generic_metadata", {}).get("duration"))
        except Exception:
            duration = None
        bpm = None
        try:
            bpm = float(results.get("track_metadata", {}).get("tempo"))
        except Exception:
            bpm = None
        ts = results.get("track_metadata", {}).get("time_signature") or results.get(
            "track_metadata", {}
        ).get("inferred_time_signature")
        ts_json = None
        try:
            ts_json = json.dumps(ts, ensure_ascii=False)
        except Exception:
            try:
                ts_json = str(ts)
            except Exception:
                ts_json = None

        if store_mode == "summary":
            try:
                summary = {"duration": duration, "bpm": bpm, "time_signature": ts}
                result_blob = json.dumps(summary, ensure_ascii=False)
            except Exception:
                result_blob = None
        else:
            try:
                result_blob = json.dumps(results, ensure_ascii=False)
            except Exception:
                result_blob = None

        gm = results.get("generic_metadata", {}) if isinstance(results, dict) else {}
        meta_artist = artist
        if not meta_artist and isinstance(gm, dict):
            ga = gm.get("artist")
            if (
                isinstance(ga, str)
                and ga.strip()
                and ga.strip().lower() != "unknown artist"
            ):
                meta_artist = ga.strip()

        meta_track = track
        if not meta_track and isinstance(gm, dict):
            gt = gm.get("track_title")
            if isinstance(gt, str) and gt.strip():
                meta_track = gt.strip()

        meta_rank = rank
        if meta_artist is None or meta_track is None or meta_rank is None:
            p_artist, p_track, p_rank = _parse_metadata_from_path(source_path)
            if meta_artist is None:
                meta_artist = p_artist
            if meta_track is None:
                meta_track = p_track
            if meta_rank is None:
                meta_rank = p_rank

        conn.execute(
            "INSERT INTO analyses (id, artist, track, rank, youtube_url, created_at, duration, bpm, time_signature, result_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                rid,
                meta_artist,
                meta_track,
                meta_rank,
                youtube_url,
                now,
                duration,
                bpm,
                ts_json,
                result_blob,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return rid


def load_latest_analysis_state(db_path: str) -> Optional[Dict[str, Any]]:
    """Load the most recent analyzed track from the analysis DB for resume state."""
    db_file = Path(db_path)
    if not db_file.exists():
        return None

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        ensure_potato_db(conn)
        row = conn.execute(
            """
            SELECT artist, track, rank, youtube_url, created_at
            FROM analyses
            WHERE artist IS NOT NULL AND track IS NOT NULL
            ORDER BY created_at DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        return {
            "artist": row["artist"],
            "title": row["track"],
            "rank": row["rank"],
            "youtube_url": row["youtube_url"],
            "track": f"{row['artist']} - {row['track']}",
        }
    finally:
        conn.close()
