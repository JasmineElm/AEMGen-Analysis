"""Sound type inference (noise, monophonic, polyphonic, percussive)."""

from typing import Optional, Tuple, Dict, Any, Sequence
import warnings
import numpy as np

# Optional librosa import
HAS_LIBROSA = False
try:
    import librosa  # type: ignore

    HAS_LIBROSA = True
except ImportError:
    librosa = None  # type: ignore


def infer_sound_type_for_segment(
    seg: Sequence[float],
    sr_local: Optional[int],
    global_onset_env: Optional[Sequence[float]] = None,
    global_rms: Optional[float] = None,
    ev_time: Optional[float] = None,
) -> Tuple[str, float, Dict[str, Any]]:
    """Return (label, confidence, diagnostics) using HPSS and feature-based softmax classifier.

    This function extracts feature summaries from the segment and returns a
    softmaxed probability over classes: noise, monophonic, polyphonic. It also has a
    percussive override when percussive energy dominates.
    """
    if not HAS_LIBROSA:
        # librosa not available
        diagnostics_default = {
            "spectral_flatness": None,
            "rms": None,
            "spectral_centroid": None,
            "onset_strength": None,
            "harmonic_energy": None,
            "percussive_energy": None,
            "harmonic_ratio": None,
            "peak_count": 0,
            "percussive_ratio": None,
            "raw_scores": {"noise": 0.0, "mono": 0.0, "poly": 0.0},
            "probs": {"noise": 0.0, "mono": 0.0, "poly": 0.0},
        }
        return "unknown", 0.0, diagnostics_default

    try:
        if seg is None or getattr(seg, "size", 0) <= 0 or sr_local is None:
            diagnostics: dict[str, Any] = {
                "spectral_flatness": None,
                "rms": None,
                "spectral_centroid": None,
                "onset_strength": None,
                "harmonic_energy": None,
                "percussive_energy": None,
                "harmonic_ratio": None,
                "peak_count": 0,
                "percussive_ratio": None,
                "raw_scores": {"noise": 0.0, "mono": 0.0, "poly": 0.0},
                "probs": {"noise": 0.0, "mono": 0.0, "poly": 0.0},
            }
            return "unknown", 0.0, diagnostics

        # segment length
        try:
            seg_len = len(seg)
        except Exception:
            seg_len = 0

        if seg_len < 16:
            # too tiny to compute meaningful spectral stats
            diagnostics = {
                "spectral_flatness": None,
                "rms": None,
                "spectral_centroid": None,
                "onset_strength": None,
                "harmonic_energy": None,
                "percussive_energy": None,
                "harmonic_ratio": None,
                "peak_count": 0,
                "percussive_ratio": None,
                "raw_scores": {"noise": 0.0, "mono": 0.0, "poly": 0.0},
                "probs": {"noise": 0.0, "mono": 0.0, "poly": 0.0},
            }
            return "unknown", 0.0, diagnostics

        # choose FFT sizes adaptively
        desired_n_fft = 2048
        if seg_len >= desired_n_fft:
            n_fft = desired_n_fft
        else:
            p = 1 << (int(np.floor(np.log2(seg_len)))) if seg_len > 0 else 16
            n_fft = max(16, int(p))
        hop_length = max(64, int(n_fft // 4))

        # compute features (suppress librosa n_fft warnings for short frames)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"n_fft=.* too large for input signal of length=.*",
                    category=UserWarning,
                )

                try:
                    sf = float(
                        librosa.feature.spectral_flatness(
                            y=seg, n_fft=n_fft, hop_length=hop_length
                        ).mean()
                    )
                except Exception:
                    sf = 0.5

                try:
                    rms_val = float(
                        np.mean(
                            librosa.feature.rms(
                                y=seg, frame_length=n_fft, hop_length=hop_length
                            )
                        )
                    )
                except Exception:
                    try:
                        np_seg = np.array(seg)
                        rms_val = float(np.sqrt(np.mean(np_seg * np_seg)))
                    except Exception:
                        rms_val = 0.0

                try:
                    sc = float(
                        np.mean(
                            librosa.feature.spectral_centroid(
                                y=seg, sr=sr_local, n_fft=n_fft, hop_length=hop_length
                            )
                        )
                    )
                except Exception:
                    sc = 0.0

                try:
                    onset_env_seg = librosa.onset.onset_strength(
                        y=seg, sr=sr_local, hop_length=hop_length
                    )
                    onset_strength = (
                        float(onset_env_seg.mean())
                        if getattr(onset_env_seg, "size", 0) > 0
                        else 0.0
                    )
                except Exception:
                    onset_strength = 0.0

                try:
                    S = np.abs(librosa.stft(seg, n_fft=n_fft, hop_length=hop_length))
                    h, p = librosa.effects.hpss(S)
                    harm_energy = float(h.sum())
                    perc_energy = float(p.sum())
                    harm_ratio = (
                        harm_energy / (harm_energy + perc_energy)
                        if (harm_energy + perc_energy) > 0
                        else 0.0
                    )
                except Exception:
                    S = None
                    harm_energy = 0.0
                    perc_energy = 0.0
                    harm_ratio = 0.0

        except Exception:
            # feature computation failed — fall back to safe defaults
            sf = 0.5
            rms_val = 0.0
            sc = 0.0
            onset_strength = 0.0
            S = None
            harm_energy = 0.0
            perc_energy = 0.0
            harm_ratio = 0.0

        # peak count
        try:
            if S is not None:
                mean_spec = S.mean(axis=1)
                thresh = mean_spec.max() * 0.20 if mean_spec.size > 0 else 0.0
                peaks = np.where(mean_spec > thresh)[0]
                peak_count = int(peaks.size)
            else:
                peak_count = 0
        except Exception:
            peak_count = 0

        # normalization
        rms_norm = (
            (rms_val / global_rms)
            if (global_rms and global_rms > 0)
            else min(1.0, rms_val / (np.max(seg) + 1e-9))
        )
        centroid_norm = sc / (sr_local / 2.0) if sr_local else 0.0
        onset_norm = 0.0
        if global_onset_env is not None and ev_time is not None:
            try:
                hop_val = 512
                frame_idx = int(round((ev_time * sr_local) / hop_val))
                frame_idx = max(0, min(len(global_onset_env) - 1, frame_idx))
                onset_norm = float(global_onset_env[frame_idx]) / (
                    np.max(global_onset_env) + 1e-9
                )
            except Exception:
                onset_norm = min(1.0, onset_strength)
        else:
            onset_norm = min(1.0, onset_strength)

        # compute heuristic scores and softmax
        noise_score = 1.5 * sf + 0.8 * onset_norm + 0.5 * (1.0 - harm_ratio)
        mono_score = (
            1.2 * harm_ratio + 0.8 * (1.0 / (1.0 + peak_count)) + 0.5 * rms_norm
        )
        poly_score = (
            1.0 * (peak_count / (peak_count + 2.0))
            + 0.8 * centroid_norm
            + 0.3 * rms_norm
        )

        scores = np.array([noise_score, mono_score, poly_score], dtype=float)
        exp = np.exp(scores - np.max(scores))
        probs = exp / (np.sum(exp) + 1e-12)

        classes = ["noise", "monophonic", "polyphonic"]
        idx = int(np.argmax(probs))
        label = classes[idx]
        confidence = float(probs[idx])

        percussive_ratio = 0.0
        if (harm_energy + perc_energy) > 0:
            percussive_ratio = perc_energy / (harm_energy + perc_energy)
        if percussive_ratio > 0.6 and onset_norm > 0.4:
            label = "percussive"
            confidence = max(confidence, float(0.5 + 0.5 * min(1.0, percussive_ratio)))

        diagnostics = {
            "spectral_flatness": float(sf),
            "rms": float(rms_val),
            "spectral_centroid": float(sc),
            "onset_strength": float(onset_strength),
            "harmonic_energy": float(harm_energy),
            "percussive_energy": float(perc_energy),
            "harmonic_ratio": float(harm_ratio),
            "peak_count": int(peak_count),
            "percussive_ratio": float(percussive_ratio),
            "raw_scores": {
                "noise": float(noise_score),
                "mono": float(mono_score),
                "poly": float(poly_score),
            },
            "probs": {
                "noise": float(probs[0]),
                "mono": float(probs[1]),
                "poly": float(probs[2]),
            },
        }

        return label, float(confidence), diagnostics

    except Exception:
        diagnostics_default_local = {
            "spectral_flatness": None,
            "rms": None,
            "spectral_centroid": None,
            "onset_strength": None,
            "harmonic_energy": None,
            "percussive_energy": None,
            "harmonic_ratio": None,
            "peak_count": 0,
            "percussive_ratio": None,
            "raw_scores": {"noise": 0.0, "mono": 0.0, "poly": 0.0},
            "probs": {"noise": 0.0, "mono": 0.0, "poly": 0.0},
        }
        return "unknown", 0.0, diagnostics_default_local
