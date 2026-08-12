"""SPEAC Analysis implementation based on David Cope's concepts."""

from typing import List, Dict, Any, Optional

def normalize_velocities(notes: List[Dict[str, Any]]) -> List[float]:
    """Normalize note velocities to [0, 1]."""
    vels = [n.get("velocity", 0.0) for n in notes if n.get("velocity") is not None]
    if not vels:
        return [0.0] * len(notes)
    max_v = max(vels)
    if max_v == 0:
        max_v = 1.0
    return [(n.get("velocity", 0.0) or 0.0) / max_v for n in notes]

def get_chroma_val(note_midi: Optional[int], beat_chroma: Optional[List[float]]) -> float:
    """Get the normalized presence of the note's pitch class in the underlying harmony."""
    if note_midi is None or not beat_chroma or len(beat_chroma) != 12:
        return 0.5 # Neutral fallback
    pitch_class = note_midi % 12
    return beat_chroma[pitch_class]

def compute_speac(notes: List[Dict[str, Any]], beats: List[Dict[str, Any]], track_metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Groups notes by measure, computes tension, and maps to SPEAC sequences.
    Returns the meta dict and rules list.
    """
    if not notes:
        return {"meta": {}, "rules": []}

    # Prepare meta block
    assumed_key = track_metadata.get("assumed_key", "C")
    base_note = assumed_key
    tempo = track_metadata.get("tempo")
    ts = track_metadata.get("time_signature", {})
    ts_str = f"{ts.get('numerator', 4)}/{ts.get('denominator', 4)}"
    
    meta = {
        "key": assumed_key,
        "base_note": base_note,
        "bpm": tempo,
        "time_signature": ts_str
    }

    # Map beats by their metrical position for fast lookup of chroma
    beat_map = {}
    for b in beats:
        pos = b.get("metrical_position", {})
        key = (pos.get("measure"), pos.get("beat"))
        beat_map[key] = b.get("chroma")

    norm_vels = normalize_velocities(notes)
    
    # 1. Annotate notes with tension
    for i, n in enumerate(notes):
        pos = n.get("metrical_position", {})
        m, b, frac = pos.get("measure"), pos.get("beat"), pos.get("fraction", 0.0)
        
        # Get underlying chroma
        chroma = beat_map.get((m, b))
        chroma_val = get_chroma_val(n.get("midi"), chroma)
        dissonance = 1.0 - chroma_val
        
        norm_v = norm_vels[i]
        
        # Metrical tension (upbeats are tense, downbeats are stable)
        metric_tension = 0.5
        if frac > 0.0:
            metric_tension = 0.8
        elif b in (1, 3):
            metric_tension = 0.2
            
        # Weighted Tension (Harmony 40%, Velocity 40%, Metrical 20%)
        tension = (dissonance * 0.4) + (norm_v * 0.4) + (metric_tension * 0.2)
        n["_tension"] = tension

    # 2. Group notes by measure
    measures: dict[int, list[dict[str, Any]]] = {}
    for n in notes:
        m = n.get("metrical_position", {}).get("measure", 1)
        if m not in measures:
            measures[m] = []
        measures[m].append(n)
        
    # 3. Analyze SPEAC for each measure and group by contour
    rules_dict: dict[str, dict[str, Any]] = {}
    
    for m, m_notes in measures.items():
        if not m_notes:
            continue
            
        # Identify Accent (highest tension)
        max_tension = max([n.get("_tension", 0.0) for n in m_notes])
        
        speac_seq: list[str] = []
        contours: list[str] = []
        intervals: list[int | None] = []
        
        accent_passed = False
        for n in m_notes:
            t = n.get("_tension", 0.0)
            c = n.get("contour", "same")
            inv = n.get("interval")
            contours.append(c)
            intervals.append(inv)
            
            # SPEAC mapping
            if c == "same" and len(speac_seq) > 0:
                s = "E"
            elif t >= max_tension and not accent_passed and len(m_notes) > 1:
                s = "A"
                accent_passed = True
            elif accent_passed:
                s = "C"
            elif c != "same":
                s = "P"
            else:
                s = "S"
            speac_seq.append(s)

        # Build unique signature based strictly on contours for deduplication
        # Filter None from contours (first note has "same" by default)
        sig = ",".join([str(c) for c in contours])
        
        pos = m_notes[0].get("metrical_position", {})
        occurrence = {
            "measure": pos.get("measure"),
            "beat": pos.get("beat"),
            "fraction": pos.get("fraction", 0.0)
        }
        
        if sig not in rules_dict:
            rules_dict[sig] = {
                "id": f"motif_{len(rules_dict) + 1}",
                "speac_sequence": speac_seq,
                "intervals": intervals,
                "contours": contours,
                "occurrences": [occurrence]
            }
        else:
            rules_dict[sig]["occurrences"].append(occurrence)
            
    # Format output
    speac_rules = list(rules_dict.values())
    
    # cleanup internal keys
    for n in notes:
        n.pop("_tension", None)
        
    return {
        "meta": meta,
        "rules": speac_rules
    }
