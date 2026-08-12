#!/usr/bin/env python3
"""Analyze audio file using aubio/librosa/basic-pitch and dump results to JSON.

Outputs:
- results.json: {"onsets": [...], "tempo": {...}, "pitches": [...]} (timestamps in seconds)
- summary.txt: human-readable summary

Usage: python analyse_audio.py "<your file.flac>"
"""

# pylint: disable=wrong-import-position,invalid-name,broad-exception-caught,too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-nested-blocks,too-many-branches,too-many-statements,too-many-return-statements

import sys
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence, cast
# pyrefly: ignore [missing-import]
import numpy as np

# Set up sys.path to allow imports from subdirectories
# This enables the script to be run directly as `python analyse_audio.py`
_analyse_dir = Path(__file__).parent
if str(_analyse_dir) not in sys.path:
    sys.path.insert(0, str(_analyse_dir))

# Import modular components
from core import load_config, get_config_value
from analyzers import AubioAnalyzer, LibrosaAnalyzer, BasicPitchAnalyzer
from features import (
    hz_to_midi,
    aggregate_notes,
    dedupe_merged_events,
    compute_complexity_metric,
    estimate_time_signature,
    infer_sound_type_for_segment,
)
from output import save_to_potato_db

# Optional librosa import for full audio analysis in save_results
HAS_LIBROSA = False
try:
    import librosa  # type: ignore

    HAS_LIBROSA = True
except ImportError:
    librosa = None  # type: ignore


def calculate_assumed_key(score_notes: Sequence[Mapping[str, Any]]) -> str:
    from collections import Counter
    if not score_notes:
        return "Unknown"
    
    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    note_classes = []
    
    for n in score_notes:
        midi = n.get("midi")
        if midi is not None:
            note_classes.append(int(midi) % 12)
            
    if not note_classes:
        return "Unknown"
        
    counts = Counter(note_classes)
    most_common_idx = counts.most_common(1)[0][0]
    return f"{note_names[most_common_idx]} major"


def save_results(
    results: dict[str, Any],
    source_path: str | None = None,
    complexity_weights: Any | None = None,
    dedupe_time_tol: float = 0.03,
    dedupe_midi_tol: int = 0,
    artist: str = "Unknown Artist",
    track_title: str | None = None,
    assessed_video: str | None = None,
    expected_duration: float | None = None,
) -> None:
    """Build final analysis output with metadata, score, rules, and sound type inference."""

    def as_mapping_list(value: Any) -> list[Mapping[str, Any]]:
        if not isinstance(value, list):
            return []
        value_list: list[Any] = [cast(Any, item) for item in value]
        out: list[Mapping[str, Any]] = []
        for _, item_any in enumerate(value_list):
            if isinstance(item_any, dict):
                out.append(cast(Mapping[str, Any], item_any))
        return out

    # 1) Generic metadata
    duration: float | None = None
    if source_path and HAS_LIBROSA and librosa is not None:
        try:
            lib = cast(Any, librosa)
            duration = float(lib.get_duration(path=source_path))
        except Exception:
            duration = None

    # Fallback: estimate duration from available timestamps
    if duration is None:
        max_t: float | None = None
        for k in ("onsets", "beats", "pitches"):
            arr: list[Any] = list(results.get(k, []) or [])
            if not arr:
                continue
            if k == "pitches":
                times: list[float] = [
                    float(cast(Mapping[str, Any], p).get("time", 0.0))
                    for p in arr
                    if isinstance(p, dict)
                ]
            else:
                times = [float(t) for t in arr]
            if times:
                local_max: float = float(max(times))
                max_t = local_max if max_t is None else max(max_t, local_max)
        if max_t is not None:
            duration = float(max_t)

    if track_title is None:
        track_title = results.get("filename") or (Path(source_path).stem if source_path else "Unknown Title")

    generic_metadata: dict[str, Any] = {
        "artist": artist,
        "track_title": track_title,
        "duration": duration,
        "expected_duration": expected_duration,
        "assessed_video": assessed_video,
    }

    # 2) Track metadata
    tempo_val: float | None = None
    try:
        raw_tempo = results.get("tempo", {}).get("bpm")
        if raw_tempo is not None:
            tempo_val = float(raw_tempo)
    except Exception:
        tempo_val = None

    if (tempo_val is None or tempo_val <= 0.0) and source_path and HAS_LIBROSA:
        try:
            lib = cast(Any, librosa)
            y_tempo, sr_tempo = lib.load(source_path, sr=None, mono=True)
            tempo_estimate, _beat_frames = lib.beat.beat_track(y=y_tempo, sr=sr_tempo)
            tempo_fallback = float(np.squeeze(tempo_estimate))
            if tempo_fallback > 0.0:
                tempo_val = tempo_fallback
                results.setdefault("tempo", {})["bpm"] = tempo_fallback
        except Exception:
            pass

    score_obj = results.get("score")
    score_map: Mapping[str, Any] = (
        cast(Mapping[str, Any], score_obj) if isinstance(score_obj, dict) else {}
    )
    score_notes: list[Mapping[str, Any]] = as_mapping_list(score_map.get("notes", []))
    num_events: int = len(score_notes)
    if num_events == 0:
        num_events = (
            len(results.get("pitches", [])) if results.get("pitches") is not None else 0
        )
    unique_midis: int = len(
        {e.get("midi") for e in score_notes if e.get("midi") is not None}
    )
    heterogeneity: float = (unique_midis / num_events) if num_events > 0 else 0.0
    complexity_metric: float = float(num_events * heterogeneity)

    track_metadata: dict[str, Any] = {
        "tempo": tempo_val,
        "assumed_key": "Unknown",  # will be updated later
        "complexity_metric": complexity_metric,
    }

    # 3) Score: Build JSON object of Note information
    score: list[dict[str, Any]] = []
    score_notes = as_mapping_list(score_map.get("notes", []))
    y: Any | None = None
    sr: int | None = None
    if source_path and HAS_LIBROSA and score_notes and librosa is not None:
        try:
            lib = cast(Any, librosa)
            y_loaded, sr_loaded = lib.load(source_path, sr=None, mono=True)
            y = y_loaded
            sr = int(sr_loaded)
        except Exception:
            y = None
            sr = None

    for i, ne in enumerate(score_notes):
        start: Any = ne.get("start")
        end: Any = ne.get("end")
        dur: Any = ne.get("duration")
        midi: Any = ne.get("midi")
        note: Any = ne.get("note")
        median_hz: Any = ne.get("median_hz")
        
        volume = None
        velocity = None
        decay = None
        
        if y is not None and sr is not None and start is not None and end is not None and end > start:
            try:
                s = int(max(0, round(start * sr)))
                e = int(round(end * sr))
                seg = y[s:e]
                if getattr(seg, "size", 0) > 0:
                    lib = cast(Any, librosa)
                    np_mod = cast(Any, np)
                    
                    rms = lib.feature.rms(y=seg)[0]
                    volume = float(np_mod.mean(rms))
                    
                    # Velocity (peak RMS in first 100ms)
                    first_100ms_samples = int(0.1 * sr)
                    vel_seg = seg[:first_100ms_samples] if len(seg) > first_100ms_samples else seg
                    if len(vel_seg) > 0:
                        vel_rms = lib.feature.rms(y=vel_seg)[0]
                        velocity = float(np_mod.max(vel_rms))
                    else:
                        velocity = volume
                        
                    # Decay (end volume / start volume)
                    last_100ms_samples = int(0.1 * sr)
                    end_seg = seg[-last_100ms_samples:] if len(seg) > last_100ms_samples else seg
                    if len(end_seg) > 0 and velocity is not None and velocity > 0:
                        end_rms = lib.feature.rms(y=end_seg)[0]
                        end_volume = float(np_mod.mean(end_rms))
                        decay = float(end_volume / velocity)
                    else:
                        decay = 1.0
            except Exception:
                pass

        # Interval and Contour
        interval = None
        contour = "same"
        if i > 0:
            prev_midi = score_notes[i-1].get("midi")
            if midi is not None and prev_midi is not None:
                interval = int(midi) - int(prev_midi)
                if interval > 0:
                    contour = "up"
                elif interval < 0:
                    contour = "down"

        score.append(
            {
                "start": float(start),
                "duration": float(dur),
                "pitch_hz": median_hz,
                "midi": midi,
                "note": note,
                "volume": volume,
                "velocity": velocity,
                "decay": decay,
                "interval": interval,
                "contour": contour,
            }
        )

    # 4) Rules: simple inferred placeholders
    rules: list[str] = []
    if track_metadata.get("tempo"):
        if track_metadata["tempo"] > 140:
            rules.append("fast_tempo")
        elif track_metadata["tempo"] < 60:
            rules.append("slow_tempo")
        else:
            rules.append("moderate_tempo")

    if complexity_metric > 50:
        rules.append("dense_eventing")
    elif complexity_metric > 10:
        rules.append("moderate_eventing")
    else:
        rules.append("sparse_eventing")

    # Merge beats and our computed score notes into a unified score.notes list.
    existing_notes: list[dict[str, Any]] = score

    merged: list[dict[str, Any]] = []

    # Add existing aggregated notes first
    for n in existing_notes:
        merged.append(
            {
                "type": "note",
                "time": float(n.get("start", 0.0)),
                "start": float(n.get("start", 0.0)),
                "end": float(n.get("start", 0.0)) + float(n.get("duration", 0.0)),
                "duration": float(n.get("duration", 0.0)),
                "midi": n.get("midi"),
                "note": n.get("note"),
                "median_hz": n.get("pitch_hz"),
                "volume": n.get("volume"),
                "velocity": n.get("velocity"),
                "decay": n.get("decay"),
                "interval": n.get("interval"),
                "contour": n.get("contour"),
            }
        )

    # Insert beats as zero-duration markers
    beats_raw = results.get("beats", [])
    beats_list: list[Any] = (
        [cast(Any, b) for b in beats_raw] if isinstance(beats_raw, list) else []
    )
    for _, b in enumerate(beats_list):
        try:
            tb = float(b)
            merged.append(
                {
                    "type": "beat",
                    "time": tb,
                    "start": tb,
                    "end": tb,
                    "duration": 0.0,
                }
            )
        except Exception:
            continue

    # Sort merged events by time
    merged_sorted: list[dict[str, Any]] = sorted(
        merged, key=lambda e: float(e.get("time", 0.0))
    )

    # Deduplicate / collapse near-duplicate events coming from different sources
    try:
        merged_sorted = dedupe_merged_events(
            merged_sorted,
            time_tolerance=dedupe_time_tol,
            midi_tolerance=dedupe_midi_tol,
        )
    except Exception:
        # if dedupe fails for any reason, continue with original merged list
        pass

    # Infer sound type around each beat (if librosa available and audio path provided)
    y = None
    sr = None
    if source_path and HAS_LIBROSA and librosa is not None:
        try:
            lib = cast(Any, librosa)
            y_loaded, sr_loaded = lib.load(source_path, sr=None, mono=True)
            y = y_loaded
            sr = int(sr_loaded)
        except Exception:
            y = None
            sr = None

    # Precompute some global normalizers if we have the full audio
    global_onset_env: Any | None = None
    global_rms: float | None = None
    if y is not None and sr is not None:
        try:
            lib = cast(Any, librosa)
            global_onset_env = lib.onset.onset_strength(y=y, sr=sr)
            np_mod = cast(Any, np)
            global_rms = float(np_mod.mean(lib.feature.rms(y=y)))
            # avoid zero
            if global_rms == 0:
                global_rms = None
        except Exception:
            global_onset_env = None
            global_rms = None

    # Now that we may have a global onset envelope, estimate time signature
    try:
        num, den, ts_conf = estimate_time_signature(
            merged_sorted, y=y, sr=sr, global_onset_env=global_onset_env, hop=512
        )
        track_metadata["time_signature"] = {
            "numerator": int(num),
            "denominator": int(den),
            "confidence": float(ts_conf),
        }
    except Exception:
        pass

    # Compute chromagram
    chroma = None
    chroma_hop = 512
    if y is not None and sr is not None:
        try:
            lib = cast(Any, librosa)
            chroma = lib.feature.chroma_cqt(y=y, sr=sr, hop_length=chroma_hop)
        except Exception:
            pass

    # Analyze each beat event
    ts_num = track_metadata.get("time_signature", {}).get("numerator", 4)
    beats_list = [ev for ev in merged_sorted if ev.get("type") == "beat"]
    
    # 1. Assign measure/beat grid to beats naively
    for i, b_ev in enumerate(beats_list):
        measure = (i // ts_num) + 1
        beat_in_m = (i % ts_num) + 1
        b_ev["metrical_position"] = {
            "measure": measure,
            "beat": beat_in_m,
            "fraction": 0.0
        }
        
        if chroma is not None and sr is not None:
            try:
                np_mod = cast(Any, np)
                ev_time = float(b_ev.get("time", 0.0))
                next_time = float(beats_list[i+1].get("time", ev_time + 0.5)) if i + 1 < len(beats_list) else ev_time + 0.5
                start_frame = int(round((ev_time * sr) / chroma_hop))
                end_frame = int(round((next_time * sr) / chroma_hop))
                start_frame = max(0, min(start_frame, chroma.shape[1] - 1))
                end_frame = max(start_frame + 1, min(end_frame, chroma.shape[1]))
                
                chroma_seg = chroma[:, start_frame:end_frame]
                b_ev["chroma"] = [float(x) for x in np_mod.median(chroma_seg, axis=1)]
            except Exception:
                pass
        
    # 2. Assign positions to non-beat events
    import bisect
    beat_times = [float(b.get("time", 0.0)) for b in beats_list]
    for ev in merged_sorted:
        if ev.get("type") != "beat":
            ev_time = float(ev.get("time", 0.0))
            if beats_list:
                idx = bisect.bisect_right(beat_times, ev_time) - 1
                if idx < 0:
                    idx = 0  # attach to first beat if before
                
                b_ev = beats_list[idx]
                pos = b_ev["metrical_position"]
                measure = pos["measure"]
                beat_in_m = pos["beat"]
                b_time = beat_times[idx]
                
                fraction = 0.0
                if idx + 1 < len(beats_list):
                    next_b_time = beat_times[idx + 1]
                    if next_b_time > b_time:
                        fraction = (ev_time - b_time) / (next_b_time - b_time)
                
                fraction = float(max(0.0, min(0.999, fraction)))
                
                ev["metrical_position"] = {
                    "measure": measure,
                    "beat": beat_in_m,
                    "fraction": fraction
                }
            else:
                ev["metrical_position"] = {
                    "measure": 1,
                    "beat": 1,
                    "fraction": 0.0
                }

    # analyze each beat event
    for ev in merged_sorted:
        if ev.get("type") == "beat":
            ev_time = float(ev.get("time", 0.0))
            sound_type = "unknown"
            sound_conf = 0.0
            diagnostics: dict[str, Any] = {}
            if y is not None and sr is not None:
                # Adaptive window sizing based on local onset envelope width
                pre = 0.10
                post = 0.30
                try:
                    if global_onset_env is not None:
                        goe = global_onset_env
                        hop = 512
                        # map ev_time to frame index
                        frame_idx = int(round((ev_time * sr) / hop))
                        half_win_frames = int(round(0.5 * sr / hop))
                        lo = max(0, frame_idx - half_win_frames)
                        hi = min(len(goe) - 1, frame_idx + half_win_frames)
                        local_env = goe[lo : hi + 1]
                        if getattr(local_env, "size", 0) > 0:
                            peak = float(local_env.max())
                            if peak > 0:
                                # width where envelope > 50% peak
                                mask = local_env >= (0.5 * peak)
                                if bool(mask.any()):
                                    np_mod = cast(Any, np)
                                    indices = np_mod.where(mask)[0]
                                    width_frames = indices[-1] - indices[0] + 1
                                    width_seconds = float(width_frames * hop / sr)
                                    # allocate pre/post proportionally
                                    total = max(0.1, min(1.0, width_seconds))
                                    pre = total * 0.25
                                    post = total * 0.75
                except Exception:
                    pass

                s_idx = int(max(0, round((ev_time - pre) * sr)))
                e_idx = int(min(y.shape[0], round((ev_time + post) * sr)))
                seg = y[s_idx:e_idx]
                res = infer_sound_type_for_segment(
                    seg,
                    sr,
                    ev_time=ev_time,
                    global_onset_env=global_onset_env,
                    global_rms=global_rms,
                )
                sound_type, sound_conf, diagnostics = res
            ev["sound_type"] = sound_type
            ev["sound_confidence"] = float(sound_conf)
            # attach diagnostics for tuning
            ev["sound_diagnostics"] = diagnostics

    # Replace score.notes with the merged list and remove separate beats/pitches keys
    results.setdefault("score", {})
    results["score"]["notes"] = merged_sorted
    if "beats" in results:
        del results["beats"]
    if "pitches" in results:
        del results["pitches"]
        
    track_metadata["assumed_key"] = calculate_assumed_key(merged_sorted)

    # Attach the other metadata. Compute final complexity metric now.
    results.setdefault("generic_metadata", generic_metadata)
    results.setdefault("track_metadata", track_metadata)

    # Compute complexity metric using the merged/annotated score.notes
    try:
        metric_val, breakdown = compute_complexity_metric(
            results, weights=complexity_weights
        )
        results["track_metadata"]["complexity_metric"] = metric_val
        results["track_metadata"]["complexity_breakdown"] = breakdown
    except Exception:
        # If computation fails, keep existing complexity value
        results["track_metadata"].setdefault(
            "complexity_metric", track_metadata.get("complexity_metric")
        )

    try:
        from features.speac import compute_speac
        note_events = [ev for ev in merged_sorted if ev.get("type") == "note"]
        beats_list = [ev for ev in merged_sorted if ev.get("type") == "beat"]
        speac_analysis = compute_speac(note_events, beats_list, track_metadata)
        results["speac_analysis"] = speac_analysis
    except Exception as e:
        import traceback
        traceback.print_exc()
        import sys
        sys.stderr.write(f"Warning: SPEAC analysis failed: {e}\n")

    results.setdefault("rules", rules)


def main(argv: Sequence[str]) -> int:
    """Run CLI flow for analyzer selection, processing, and output export to potato DB."""
    if len(argv) < 2:
        print("Usage: python analyse_audio.py <file.flac>")
        return 2

    args: list[str] = list(argv[1:])

    # Determine config path: precedence CLI --config > AEMGEN_CONFIG env > config.toml
    config_path: str | None = os.environ.get("AEMGEN_CONFIG")
    if "--config" in args:
        idx = args.index("--config")
        if idx + 1 < len(args):
            config_path = args[idx + 1]
        args.pop(idx)
        if idx < len(args):
            args.pop(idx)

    if not config_path:
        config_path = "config.toml"

    cfg = load_config(config_path)

    # CLI flags for analyzer selection
    use_librosa = "--librosa" in args
    if use_librosa:
        args.remove("--librosa")

    use_basic_pitch = bool(get_config_value(cfg, "enable_basic_pitch", False))
    if "--basic-pitch" in args:
        use_basic_pitch = True
        args.remove("--basic-pitch")
    if "--no-basic-pitch" in args:
        use_basic_pitch = False
        args.remove("--no-basic-pitch")

    # Complexity weights
    complexity_weights: Any | None = get_config_value(cfg, "complexity_weights", None)
    if "--complexity-weights" in args:
        idx = args.index("--complexity-weights")
        if idx + 1 >= len(args):
            print("Error: --complexity-weights requires a JSON string or file path")
            return 2
        val = args[idx + 1]
        args.pop(idx)
        args.pop(idx)
        try:
            complexity_weights = json.loads(val)
        except Exception:
            p = Path(val)
            if p.exists():
                try:
                    complexity_weights = json.loads(p.read_text(encoding="utf8"))
                except Exception as e:
                    print(f"Error: failed to parse JSON from file '{val}': {e}")
                    return 2
            else:
                print(f"Error: --complexity-weights file not found: '{val}'")
                return 2

    # Dedupe tolerances
    dedupe_time_tol: float = float(get_config_value(cfg, "dedupe_time_tol", 0.03))
    dedupe_midi_tol: int = int(get_config_value(cfg, "dedupe_midi_tol", 0))

    if "--dedupe-time-tol" in args:
        idx = args.index("--dedupe-time-tol")
        if idx + 1 >= len(args):
            print("Error: --dedupe-time-tol requires a numeric value in seconds")
            return 2
        try:
            dedupe_time_tol = float(args[idx + 1])
        except Exception:
            print("Error: --dedupe-time-tol value must be a float")
            return 2
        args.pop(idx)
        args.pop(idx)

    if not args:
        print("Usage: python analyse_audio.py <file.flac>")
        return 2

    filename: str = args[0]

    if "--dedupe-midi-tol" in args:
        idx = args.index("--dedupe-midi-tol")
        if idx + 1 >= len(args):
            print("Error: --dedupe-midi-tol requires an integer value")
            return 2
        try:
            dedupe_midi_tol = int(args[idx + 1])
        except Exception:
            print("Error: --dedupe-midi-tol value must be an integer")
            return 2
        args.pop(idx)
        args.pop(idx)

    if not Path(filename).exists():
        print(f"File not found: {filename}")
        return 1

    print(f"Analysing {filename}...")

    # Choose analyzer
    use_musical_resolution = bool(get_config_value(cfg, "use_musical_resolution", False))
    musical_resolution = str(get_config_value(cfg, "musical_resolution", "1/16"))

    if use_librosa:
        if not HAS_LIBROSA:
            print("librosa not available; cannot run --librosa")
            return 1
        print("Using librosa for pitch extraction...")
        analyzer: Any = LibrosaAnalyzer()
        results: dict[str, Any] = analyzer.analyze(
            filename,
            use_musical_resolution=use_musical_resolution,
            musical_resolution=musical_resolution,
        )
    else:
        print("Using aubio for analysis...")
        analyzer = AubioAnalyzer()
        results = analyzer.analyze(filename)

    # If user didn't request librosa but librosa is available, supplement pitches
    if not use_librosa and HAS_LIBROSA:
        try:
            print(
                "librosa available — adding librosa pitch estimates as supplemental data..."
            )
            lib_analyzer = LibrosaAnalyzer()
            lib_results: dict[str, Any] = lib_analyzer.analyze(
                filename,
                use_musical_resolution=use_musical_resolution,
                musical_resolution=musical_resolution,
            )
            # merge pitches into main results (append)
            results.setdefault("pitches", [])
            results["pitches"].extend(lib_results.get("pitches", []))
            
            if "score" in lib_results and "notes" in lib_results["score"]:
                results.setdefault("score", {})
                results["score"].setdefault("notes", [])
                results["score"]["notes"].extend(lib_results["score"]["notes"])
                
            if not results.get("samplerate") and lib_results.get("samplerate"):
                results["samplerate"] = lib_results.get("samplerate")
        except Exception:
            # ignore librosa failures and keep original results
            pass

    # Optionally run basic-pitch and merge its pitches if requested
    if use_basic_pitch:
        try:
            print("Using basic-pitch for additional pitch transcription...")
            bp_analyzer = BasicPitchAnalyzer()
            bp_res: dict[str, Any] = bp_analyzer.analyze(filename)
            results.setdefault("pitches", [])
            results["pitches"].extend(bp_res.get("pitches", []))
            # Aggregate basic-pitch events into note events
            try:
                bp_notes = aggregate_notes(bp_res.get("pitches", []) or [])
                if bp_notes:
                    results.setdefault("score", {}).setdefault("notes", [])
                    results["score"]["notes"].extend(bp_notes)
            except Exception:
                # if aggregation fails, continue with raw pitches
                pass
        except Exception as e:
            print(f"basic-pitch analysis failed: {e}")
            print(
                "Install basic-pitch or omit --basic-pitch flag to continue without it."
            )
            return 2

    # Build final analysis output
    db_artist = os.environ.get("AEMGEN_ARTIST")
    db_track = os.environ.get("AEMGEN_TRACK")
    db_youtube_url = os.environ.get("AEMGEN_YOUTUBE_URL")
    db_rank_raw = os.environ.get("AEMGEN_RANK")
    db_expected_duration_raw = os.environ.get("AEMGEN_EXPECTED_DURATION")
    
    db_expected_duration: float | None = None
    if db_expected_duration_raw:
        try:
            db_expected_duration = float(db_expected_duration_raw)
        except Exception:
            db_expected_duration = None
            
    db_rank: int | None = None
    if db_rank_raw:
        try:
            db_rank = int(db_rank_raw)
        except Exception:
            db_rank = None

    # Build final analysis output
    save_results(
        results,
        source_path=filename,
        complexity_weights=complexity_weights,
        dedupe_time_tol=dedupe_time_tol,
        dedupe_midi_tol=dedupe_midi_tol,
        artist=db_artist or "Unknown Artist",
        track_title=db_track,
        assessed_video=db_youtube_url,
        expected_duration=db_expected_duration,
    )

    # Export to potato DB (default mode from config)
    pota_db: str = str(get_config_value(cfg, "potato_db", "potato.db"))
    pota_mode: str = str(get_config_value(cfg, "potatodb_mode", "full"))

    try:
        rid = save_to_potato_db(
            pota_db,
            filename,
            results,
            store_mode=pota_mode,
            artist=db_artist,
            track=db_track,
            rank=db_rank,
            youtube_url=db_youtube_url,
        )
        print(f"Saved analysis to potato DB {pota_db} (id={rid}, mode={pota_mode})")
    except Exception as e:
        print(f"Error: failed to save to potato DB: {e}")
        return 2

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
