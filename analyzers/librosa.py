"""Librosa-based audio analyzer."""

import os
from typing import Dict, Any, Optional
import numpy as np
from features.pitch import hz_to_midi, midi_to_note_name, aggregate_notes
from analyzers.base import AudioAnalyzer

# Optional librosa import
HAS_LIBROSA = False
try:
    import librosa  # type: ignore

    HAS_LIBROSA = True
except ImportError:
    librosa = None  # type: ignore


def parse_musical_resolution(res: str) -> float:
    """Parse a musical resolution string (e.g., '1/16', '1/8T') into a fraction of a beat (quarter note)."""
    res = res.strip().lower()
    is_triplet = res.endswith("t")
    if is_triplet:
        res = res[:-1]
    
    try:
        if "/" in res:
            num, den = res.split("/")
            val = float(num) / float(den)
        else:
            val = float(res)
    except ValueError:
        val = 1.0 / 16.0  # default 16th note
        
    # Standard resolution strings like "1/16" refer to a 16th note, which is 0.25 of a quarter note beat
    # So we multiply the fraction by 4.0 to get the duration in beats.
    beat_fraction = val * 4.0
    
    if is_triplet:
        beat_fraction = beat_fraction * (2.0 / 3.0)
        
    return beat_fraction


class LibrosaAnalyzer(AudioAnalyzer):
    """Analyzer using librosa for pitch and onset detection."""

    def analyze(
        self,
        filename: str,
        hop_length: int = 512,
        fmin: float = 65.4,
        fmax: float = 2093.0,
        use_musical_resolution: bool = False,
        musical_resolution: str = "1/16",
    ) -> Dict[str, Any]:
        """Estimate pitches using librosa and return a results dict.

        Returns a dict with keys: filename, samplerate, onsets, beats, tempo, pitches, score
        where score is {"notes": [...] } and each note is {start,end,duration,midi,note,median_hz}.
        """
        if not HAS_LIBROSA:
            raise RuntimeError("librosa is not installed")

        y, sr = librosa.load(filename, sr=None, mono=True)

        # default diagnostics shape used when features cannot be computed
        results = []

        # 1. Compute onsets and beats at the default fast hop_length
        base_hop_length = hop_length
        try:
            onset_frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=base_hop_length)
            onsets = librosa.frames_to_time(onset_frames, sr=sr, hop_length=base_hop_length).tolist()
        except (ValueError, TypeError, RuntimeError, OSError):
            onsets = []

        try:
            tempo_val, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=base_hop_length)
            beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=base_hop_length).tolist()
            if tempo_val is not None:
                try:
                    tempo_bpm = float(np.squeeze(tempo_val))
                except Exception:
                    tempo_bpm = float(tempo_val)
            else:
                tempo_bpm = None
        except (ValueError, TypeError, RuntimeError, OSError):
            beats = []
            tempo_bpm = None

        # 2. Compute dynamic hop length if requested
        pitch_hop_length = base_hop_length
        if use_musical_resolution and tempo_bpm and tempo_bpm > 0:
            beat_duration_sec = 60.0 / tempo_bpm
            beat_fraction = parse_musical_resolution(musical_resolution)
            frame_duration_sec = beat_duration_sec * beat_fraction
            pitch_hop_length = max(1, int(frame_duration_sec * sr))

        # 3. First try librosa.pyin (better for monophonic F0)
        try:
            f0, voiced_flag, _voiced_probs = librosa.pyin(
                y, fmin=fmin, fmax=fmax, sr=sr, hop_length=pitch_hop_length
            )
            times = librosa.times_like(f0, sr=sr, hop_length=pitch_hop_length)
            for t, hz, v in zip(times, f0, voiced_flag):
                if v and hz is not None and not np.isnan(hz):
                    midi = hz_to_midi(hz)
                    note = midi_to_note_name(midi) if midi is not None else None
                    results.append(
                        {
                            "time": float(t),
                            "hz": float(hz),
                            "midi": int(midi) if midi is not None else None,
                            "note": note,
                        }
                    )
            
            score_notes = aggregate_notes(results)
            score_obj = {"notes": score_notes}

            return {
                "filename": os.path.basename(filename),
                "samplerate": sr,
                "onsets": onsets,
                "beats": beats,
                "tempo": {"bpm": tempo_bpm},
                "pitches": results,
                "score": score_obj,
            }

        except (ValueError, TypeError, RuntimeError, OSError):
            # fallback to piptrack if pyin fails
            S = np.abs(librosa.stft(y, hop_length=pitch_hop_length))
            pitches_mat, mags = librosa.piptrack(
                S=S, sr=sr, hop_length=pitch_hop_length, fmin=fmin, fmax=fmax
            )
            times = librosa.frames_to_time(
                np.arange(pitches_mat.shape[1]), sr=sr, hop_length=pitch_hop_length
            )
            for i, t in enumerate(times):
                col = pitches_mat[:, i]
                magcol = mags[:, i]
                if magcol.size == 0:
                    continue
                idx = int(magcol.argmax())
                hz = float(col[idx])
                if hz <= 0:
                    continue
                midi = hz_to_midi(hz)
                note = midi_to_note_name(midi) if midi is not None else None
                results.append(
                    {
                        "time": float(t),
                        "hz": hz,
                        "midi": int(midi) if midi is not None else None,
                        "note": note,
                    }
                )

            score_notes = aggregate_notes(results)
            score_obj = {"notes": score_notes}

            return {
                "filename": os.path.basename(filename),
                "samplerate": sr,
                "onsets": onsets,
                "beats": beats,
                "tempo": {"bpm": tempo_bpm},
                "pitches": results,
                "score": score_obj,
            }
