"""Complexity metric computation."""

from typing import Dict, Any, Optional, Tuple
import numpy as np


def safe_div(a: float, b: float) -> float:
    """Safely divide, return 0 on division by zero."""
    try:
        return a / b if b else 0.0
    except Exception:
        return 0.0


def compute_complexity_metric(
    results: Dict[str, Any],
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Compute a complexity metric (0..100) from analysis results.

    We compute several normalized sub-scores (0..1):
        - bpm_score: higher BPM -> higher complexity
        - heterogeneity: variability of note durations (CV)
        - polyphony: average concurrent notes (higher -> more complex)
        - melody_range: range in semitones (higher -> more complex)
        - density: notes per second
        - dynamics: variability of volume (CV)

    weights: dict with keys matching the above. Missing keys use defaults.
    Returns (score_0_100, breakdown_dict)
    """
    # Defaults
    default_weights = {
        "bpm": 0.20,
        "heterogeneity": 0.20,
        "polyphony": 0.20,
        "melody": 0.20,
        "density": 0.10,
        "dynamics": 0.10,
    }
    if weights:
        w = default_weights.copy()
        w.update(weights)
        weights = w
    else:
        weights = default_weights

    duration = None
    try:
        duration = float(results.get("generic_metadata", {}).get("duration"))
    except Exception:
        duration = None

    score_notes = (results.get("score") or {}).get("notes", [])
    # fallback: use pitches if no aggregated notes
    if not score_notes:
        score_notes = results.get("pitches", []) or []

    # collect durations, midis, volumes
    starts = []
    ends = []
    midis = []
    vols = []
    for n in score_notes:
        try:
            s = float(n.get("start", n.get("time", 0.0)))
            e = float(n.get("end", s))
        except Exception:
            continue
        starts.append(s)
        ends.append(e)
        if n.get("midi") is not None:
            try:
                midis.append(float(n.get("midi")))
            except Exception:
                pass
        if n.get("volume") is not None:
            try:
                vols.append(float(n.get("volume")))
            except Exception:
                pass

    total_notes = len(starts)
    if duration is None and ends:
        duration = max(ends)
    if not duration or duration <= 0:
        duration = None

    # BPM score
    bpm = None
    try:
        bpm = float(
            results.get("track_metadata", {}).get("tempo")
            or results.get("tempo", {}).get("bpm")
        )
    except Exception:
        bpm = None
    # normalize bpm between 40 and 200
    if bpm is None:
        bpm_score = 0.0
    else:
        bpm_score = (bpm - 40.0) / (200.0 - 40.0)
        bpm_score = max(0.0, min(1.0, bpm_score))

    # heterogeneity: coefficient of variation of note durations
    durations = [e - s for s, e in zip(starts, ends) if e > s]
    hetero_score = 0.0
    if durations:
        mean_d = float(np.mean(durations))
        std_d = float(np.std(durations))
        cv = safe_div(std_d, mean_d)
        # normalize: cv=0 -> 0, cv=2 -> 1
        hetero_score = max(0.0, min(1.0, cv / 2.0))

    # polyphony: average concurrent notes
    poly_score = 0.0
    if total_notes > 0:
        # compute average concurrency by sampling midpoints
        concs = []
        for s, e in zip(starts, ends):
            mid = (s + e) / 2.0
            c = sum(1 for a, b in zip(starts, ends) if a <= mid < b)
            concs.append(c)
        avg_conc = float(np.mean(concs)) if concs else 0.0
        # map average concurrency 1..6 -> 0..1 (1 -> 0, 6 -> 1)
        poly_score = max(0.0, min(1.0, (avg_conc - 1.0) / 5.0))

    # melody: range in semitones normalized to 48 semitones
    melody_score = 0.0
    if midis:
        midi_range = float(max(midis) - min(midis))
        melody_score = max(0.0, min(1.0, midi_range / 48.0))

    # density: notes per second, normalize 0..10 notes/sec
    density_score = 0.0
    if duration and duration > 0:
        nps = total_notes / duration
        density_score = max(0.0, min(1.0, nps / 10.0))

    # dynamics: variability of volume (CV)
    dynamics_score = 0.0
    if vols:
        mean_v = float(np.mean(vols))
        std_v = float(np.std(vols))
        cvv = safe_div(std_v, mean_v)
        dynamics_score = max(0.0, min(1.0, cvv / 1.0))

    # weighted sum
    total_w = sum(weights.values())
    if total_w <= 0:
        total_w = 1.0
    # Map keys to scores
    score_map = {
        "bpm": bpm_score,
        "heterogeneity": hetero_score,
        "polyphony": poly_score,
        "melody": melody_score,
        "density": density_score,
        "dynamics": dynamics_score,
    }
    weighted = 0.0
    for k, wk in weights.items():
        weighted += score_map.get(k, 0.0) * float(wk)
    normalized = weighted / float(total_w)

    metric_0_100 = float(max(0.0, min(100.0, normalized * 100.0)))

    breakdown = {
        "bpm_score": bpm_score,
        "heterogeneity_score": hetero_score,
        "polyphony_score": poly_score,
        "melody_score": melody_score,
        "density_score": density_score,
        "dynamics_score": dynamics_score,
        "weights": weights,
        "raw_normalized": normalized,
    }

    return metric_0_100, breakdown
