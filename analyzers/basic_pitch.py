"""Basic-pitch (Spotify) based audio analyzer."""

import os
import sys
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, Any, Optional, TypeVar, Mapping, cast
import csv
from features.pitch import midi_to_note_name
from analyzers.base import AudioAnalyzer

T = TypeVar("T")


class BasicPitchAnalyzer(AudioAnalyzer):
    """Analyzer using Spotify's basic-pitch transcription model."""

    def analyze(self, filename: str) -> Dict[str, Any]:
        """Attempt to run Spotify's basic-pitch transcription on `filename`.

        This function is defensive: it will try to import `basic_pitch` and call a
        likely entrypoint. If the package is not installed or the API is different,
        the function will raise a RuntimeError with an instructive message.

        The returned dict follows the minimal structure:
        {filename, samplerate, onsets, beats, tempo, pitches, score}
        where `pitches` is a list of dicts with time/hz/midi/note where available.
        """

        def first_non_none(*values: Optional[T]) -> Optional[T]:
            """Return the first value that is not None (keeps valid numeric zeroes)."""
            for val in values:
                if val is not None:
                    return val
            return None

        def parse_optional_midi(raw_value: Any) -> Optional[int]:
            """Parse optional MIDI values, returning None for missing/blank values."""
            if raw_value is None:
                return None
            if isinstance(raw_value, str) and raw_value.strip() == "":
                return None
            try:
                return int(float(raw_value))
            except (TypeError, ValueError):
                return None

        def parse_optional_float(raw_value: Any) -> Optional[float]:
            """Parse optional float values, returning None for missing/blank values."""
            if raw_value is None:
                return None
            if isinstance(raw_value, str) and raw_value.strip() == "":
                return None
            try:
                return float(raw_value)
            except (TypeError, ValueError):
                return None

        pitches: list[Dict[str, Any]] = []
        samplerate = None

        # Try import-first (fast, if the package API is present)
        try:
            import importlib

            bp_mod = None
            try:
                bp_mod = importlib.import_module("basic_pitch")
            except ImportError:
                bp_mod = None

            # Favour a transcribe-style helper when available
            if bp_mod and hasattr(bp_mod, "transcribe_file"):
                try:
                    res = bp_mod.transcribe_file(filename)
                    if isinstance(res, dict) and "notes" in res:
                        res_map = cast(Mapping[str, Any], res)
                        notes = res_map.get("notes", [])
                        if not isinstance(notes, list):
                            notes = []
                        for n_any in notes:
                            if not isinstance(n_any, dict):
                                continue
                            n = cast(Mapping[str, Any], n_any)
                            t = parse_optional_float(
                                first_non_none(n.get("start"), n.get("time"), 0.0)
                            )
                            if t is None:
                                continue
                            dur = parse_optional_float(
                                first_non_none(n.get("duration"), 0.0)
                            )
                            if dur is None:
                                dur = 0.0
                            midi = parse_optional_midi(
                                first_non_none(n.get("pitch"), n.get("midi"))
                            )
                            hz = None
                            try:
                                hz = (
                                    440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))
                                    if midi is not None
                                    else None
                                )
                            except Exception:
                                hz = None
                            note = (
                                midi_to_note_name(int(midi))
                                if midi is not None
                                else None
                            )
                            pitches.append(
                                {
                                    "time": float(t),
                                    "duration": float(dur),
                                    "midi": midi,
                                    "note": note,
                                    "hz": hz,
                                }
                            )
                except (RuntimeError, ValueError, OSError):
                    # If import API exists but fails, fall through to subprocess fallback
                    pass
            elif bp_mod and hasattr(bp_mod, "predict"):
                try:
                    out = bp_mod.predict(filename)
                    if isinstance(out, list):
                        for el_any in out:
                            if isinstance(el_any, dict):
                                el = cast(Mapping[str, Any], el_any)
                                t = parse_optional_float(
                                    first_non_none(el.get("start"), el.get("time"), 0.0)
                                )
                                if t is None:
                                    continue
                                midi = parse_optional_midi(
                                    first_non_none(el.get("midi"), el.get("pitch"))
                                )
                                hz = None
                                try:
                                    hz = (
                                        440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))
                                        if midi is not None
                                        else None
                                    )
                                except (RuntimeError, ValueError, OSError):
                                    hz = None
                                note = (
                                    midi_to_note_name(int(midi))
                                    if midi is not None
                                    else None
                                )
                                pitches.append(
                                    {
                                        "time": float(t),
                                        "midi": midi,
                                        "note": note,
                                        "hz": hz,
                                    }
                                )
                except Exception:
                    pass
            # If import succeeded and we have pitches, return them
            if pitches:
                return {
                    "filename": os.path.basename(filename),
                    "samplerate": samplerate,
                    "onsets": [],
                    "beats": [],
                    "tempo": {"bpm": None},
                    "pitches": pitches,
                    "score": {"notes": []},
                }
        except Exception:
            # import failed — we will fall back to subprocess approach
            pass

        # Subprocess fallback: invoke `python -m basic_pitch.predict`
        py = sys.executable
        with TemporaryDirectory() as td:
            outdir = Path(td)
            # basic-pitch predict expects: output_dir audio_paths...
            cmd = [
                py,
                "-m",
                "basic_pitch.predict",
                str(outdir),
                filename,
                "--save-note-events",
            ]
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as e:
                raise RuntimeError(
                    f"basic-pitch subprocess failed: {e.stderr or e.stdout}"
                ) from e

            # look for CSV file(s) in outdir: pattern *_basic_pitch.csv
            csvs = list(outdir.glob("*_basic_pitch.csv"))
            if not csvs:
                # also accept *_basic-pitch.csv or any .csv
                csvs = list(outdir.glob("*.csv"))
            if not csvs:
                raise RuntimeError(
                    "basic-pitch produced no CSV note-event output in subprocess run"
                )

            # parse all CSVs and collect pitch events
            for csvf in csvs:
                try:
                    with csvf.open("r", encoding="utf8", errors="ignore") as fh:
                        rdr = csv.DictReader(fh)
                        for row in rdr:
                            start = parse_optional_float(
                                first_non_none(
                                    row.get("start_time_s"),
                                    row.get("start"),
                                    row.get("start_time"),
                                )
                            )
                            if start is None:
                                continue
                            midi = parse_optional_midi(
                                first_non_none(row.get("pitch_midi"), row.get("pitch"))
                            )
                            hz = None
                            note = None
                            if midi is not None:
                                try:
                                    hz = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
                                    note = midi_to_note_name(midi)
                                except Exception:
                                    hz = None
                                    note = None
                            pitches.append(
                                {
                                    "time": start,
                                    "hz": float(hz) if hz is not None else None,
                                    "midi": int(midi) if midi is not None else None,
                                    "note": note,
                                }
                            )
                except Exception:
                    # ignore malformed CSVs but continue with others
                    continue

        return {
            "filename": os.path.basename(filename),
            "samplerate": samplerate,
            "onsets": [],
            "beats": [],
            "tempo": {"bpm": None},
            "pitches": pitches,
            "score": {"notes": []},
        }
