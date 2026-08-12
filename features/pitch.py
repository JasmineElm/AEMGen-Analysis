"""Pitch processing and note aggregation utilities."""

from typing import List, Optional, Dict, Any
import numpy as np


NOTE_NAMES = [
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
]


def hz_to_midi(hz: float) -> Optional[int]:
    """Convert frequency in Hz to MIDI note number."""
    return int(round(69 + 12 * np.log2(hz / 440.0))) if hz and hz > 0 else None


def midi_to_note_name(midi: int) -> str:
    """Convert MIDI note number to note name (e.g., C4, A#5)."""
    octave = midi // 12 - 1
    name = NOTE_NAMES[midi % 12]
    return f"{name}{octave}"


def aggregate_notes(
    pitches: List[Dict[str, Any]], min_duration: float = 0.05
) -> List[Dict[str, Any]]:
    """Aggregate contiguous frame-wise pitch detections into note events.

    Each pitch in `pitches` is expected to be a dict with keys: time, hz, midi, note.
    Groups consecutive entries with the same midi into a single note event with
    start, end, duration, midi, note, and median_hz.
    """
    if not pitches:
        return []

    # sort by time just in case
    pitches_sorted = sorted(pitches, key=lambda p: p.get("time", 0.0))
    times = [p.get("time", 0.0) for p in pitches_sorted]
    if len(times) >= 2:
        diffs = [j - i for i, j in zip(times[:-1], times[1:])]
        hop = float(np.median(diffs)) if diffs else 0.05
    else:
        hop = 0.05

    events = []
    cur_group = [pitches_sorted[0]]
    for p in pitches_sorted[1:]:
        prev = cur_group[-1]
        time_diff = p.get("time", 0.0) - prev.get("time", 0.0)
        
        # group by identical midi (exact match) and tolerate up to 1 missing frame
        if p.get("midi") == cur_group[0].get("midi") and time_diff <= hop * 2.5:
            cur_group.append(p)
        else:
            start = cur_group[0]["time"]
            end = cur_group[-1]["time"] + hop
            duration = max(0.0, end - start)
            hz_vals = [x.get("hz") for x in cur_group]
            median_hz = float(np.median(hz_vals)) if hz_vals else None
            midi = cur_group[0].get("midi")
            note = cur_group[0].get("note")
            if duration >= min_duration:
                events.append(
                    {
                        "start": float(start),
                        "end": float(end),
                        "duration": float(duration),
                        "midi": int(midi) if midi is not None else None,
                        "note": note,
                        "median_hz": median_hz,
                    }
                )
            cur_group = [p]

    # finalize last group
    if cur_group:
        start = cur_group[0]["time"]
        end = cur_group[-1]["time"] + hop
        duration = max(0.0, end - start)
        hz_vals = [x.get("hz") for x in cur_group]
        median_hz = float(np.median(hz_vals)) if hz_vals else None
        midi = cur_group[0].get("midi")
        note = cur_group[0].get("note")
        if duration >= min_duration:
            events.append(
                {
                    "start": float(start),
                    "end": float(end),
                    "duration": float(duration),
                    "midi": int(midi) if midi is not None else None,
                    "note": note,
                    "median_hz": median_hz,
                }
            )

    return events


def dedupe_merged_events(
    merged_events: List[Dict[str, Any]],
    time_tolerance: float = 0.03,
    midi_tolerance: int = 0,
) -> List[Dict[str, Any]]:
    """Collapse near-duplicate merged events.

    - If a `note` (duration>0) and a `pitch_frame` occur within time_tolerance and share the same MIDI
      (or one lacks MIDI), prefer the `note` and drop the `pitch_frame`.
    - If two `note` events overlap/are close and share the same MIDI, merge them into a single event
      taking min(start) and max(end).
    - For other conflicts, keep the earlier/longer event.

    Returns a new list of cleaned events sorted by time.
    """
    if not merged_events:
        return []

    # sort by time
    evs = sorted(merged_events, key=lambda e: float(e.get("time", 0.0)))
    kept: list[dict[str, Any]] = []

    def same_midi(a, b):
        ma = a.get("midi")
        mb = b.get("midi")
        if ma is None or mb is None:
            return True
        try:
            return abs(int(ma) - int(mb)) <= int(midi_tolerance)
        except Exception:
            return False

    for e in evs:
        if not kept:
            kept.append(e.copy())
            continue
        k = kept[-1]
        # compute durations and interval endpoints
        dur_e = float(e.get("duration", 0.0) or 0.0)
        dur_k = float(k.get("duration", 0.0) or 0.0)
        s_e = float(e.get("start", e.get("time", 0.0)))
        e_e = float(e.get("end", e.get("time", s_e)))
        s_k = float(k.get("start", k.get("time", 0.0)))
        e_k = float(k.get("end", k.get("time", s_k)))

        # If either is a zero-duration pitch_frame and the other is a note at same midi/time -> prefer note
        if abs(s_e - s_k) <= time_tolerance:
            if (dur_k > 0 and dur_e == 0) and same_midi(e, k):
                # skip e (pitch_frame)
                continue
            if (dur_e > 0 and dur_k == 0) and same_midi(e, k):
                # replace k with e (prefer note)
                kept[-1] = e.copy()
                continue

        # merge two notes if their intervals overlap (within tolerance) and share MIDI
        if dur_e > 0 and dur_k > 0 and same_midi(e, k):
            # intervals overlap if s_e <= e_k + tol and e_e >= s_k - tol
            if (s_e <= e_k + time_tolerance) and (e_e >= s_k - time_tolerance):
                new_start = min(s_k, s_e)
                new_end = max(e_k, e_e)
                merged = k.copy()
                merged["start"] = float(new_start)
                merged["end"] = float(new_end)
                merged["duration"] = float(max(0.0, new_end - new_start))
                if merged.get("midi") is None and e.get("midi") is not None:
                    merged["midi"] = e.get("midi")
                if merged.get("note") is None and e.get("note") is not None:
                    merged["note"] = e.get("note")
                if merged.get("median_hz") is None and e.get("median_hz") is not None:
                    merged["median_hz"] = e.get("median_hz")
                kept[-1] = merged
                continue

        # If times are extremely close (but not overlapping), prefer longer duration
        if abs(s_e - s_k) <= time_tolerance:
            if dur_e > dur_k:
                kept[-1] = e.copy()
            continue

        # default: keep as new event
        kept.append(e.copy())

    # final sort and return
    return sorted(kept, key=lambda e: float(e.get("time", 0.0)))
