"""Time signature estimation from beat events."""

from typing import List, Dict, Any, Optional, Tuple, Sequence
import numpy as np


def estimate_time_signature(
    events: List[Dict[str, Any]],
    y: Optional[Sequence[float]] = None,
    sr: Optional[int] = None,
    global_onset_env: Optional[Sequence[float]] = None,
    hop: int = 512,
    min_n: int = 2,
    max_n: int = 8,
) -> Tuple[int, int, float]:
    """Estimate a likely time signature from a list of merged events.

    Args:
      events: list of merged events (the merged_sorted used in save_results).
      y, sr: optional full-audio waveform and sample rate.
      global_onset_env: optional onset envelope (frames at hop samples).
      hop: hop length used when sampling onset_env (default 512).
      min_n/max_n: range of numerators to consider.

    Returns:
      (numerator, denominator, confidence) where denominator is typically 4 and confidence in [0,1].
    """
    try:
        # collect beat times
        beats = [
            float(e.get("time", 0.0))
            for e in events
            if isinstance(e, dict) and e.get("type") == "beat"
        ]
        # reference y to avoid unused-argument lint (no-op)
        _ = y
        if len(beats) < 2:
            return 4, 4, 0.0

        ibis = np.diff(np.array(beats))
        if ibis.size == 0:
            return 4, 4, 0.0

        med = float(np.median(ibis))

        # detect boundaries where the IBI is substantially larger than median
        boundary_idx = list(np.where(ibis > (1.4 * med))[0])
        if boundary_idx:
            # boundaries are indices of gaps; convert to beat counts per segment
            bpos = [i + 1 for i in boundary_idx]
            all_pos = [0] + bpos + [len(beats)]
            seg_lengths = [
                all_pos[i + 1] - all_pos[i]
                for i in range(len(all_pos) - 1)
                if all_pos[i + 1] - all_pos[i] > 0
            ]
            if seg_lengths:
                numerator = int(max(1, int(round(float(np.median(seg_lengths))))))
                numerator = max(min_n, min(max_n, numerator))
                # confidence scaled by how many boundaries we found vs expected
                conf = min(0.95, 0.2 + 0.15 * len(boundary_idx))
                return numerator, 4, float(conf)

        # No clear boundaries: fallback to onset-envelope shifted-correlation
        seq = None
        if global_onset_env is not None and sr is not None:
            try:
                # sample onset_env at beat frames
                frames = (np.array(beats) * sr / float(hop)).round().astype(int)
                frames = np.clip(frames, 0, len(global_onset_env) - 1)
                seq = np.array([float(global_onset_env[i]) for i in frames])
            except Exception:
                seq = None

        if seq is None or seq.size < 4:
            # insufficient info -> default 4/4 with low confidence
            return 4, 4, 0.05

        best_n = 4
        best_score = -1.0
        for n in range(min_n, max_n + 1):
            if seq.size <= n + 1:
                continue
                
            s1 = seq[n:]
            s2 = seq[:-n]
            
            if np.std(s1) < 1e-6 or np.std(s2) < 1e-6:
                continue
                
            corr = np.corrcoef(s1, s2)[0, 1]
            if corr > best_score:
                best_score = float(corr)
                best_n = n

        # confidence is the correlation bounded to [0, 1]
        conf = float(max(0.0, min(1.0, best_score)))
        return int(best_n), 4, float(conf)
    except Exception:
        return 4, 4, 0.0
