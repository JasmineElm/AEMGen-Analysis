"""Aubio-based audio analyzer (Python binding and CLI fallback)."""

import os
import shutil
import subprocess
import statistics
from typing import Dict, Any
from features.pitch import hz_to_midi, midi_to_note_name
from analyzers.base import AudioAnalyzer

# Optional aubio import
HAS_PYAUBIO = False
try:
    import aubio as _aubio  # type: ignore

    HAS_PYAUBIO = True
except ImportError:
    _aubio = None  # type: ignore


class AubioAnalyzer(AudioAnalyzer):
    """Analyzer using the Python aubio binding or CLI fallback."""

    def analyze(self, filename: str) -> Dict[str, Any]:
        """Analyze using aubio (Python binding preferred, CLI fallback)."""
        if HAS_PYAUBIO:
            return self._analyze_with_pyaubio(filename)
        else:
            return self._analyze_with_cli(filename)

    @staticmethod
    def _analyze_with_pyaubio(filename: str) -> Dict[str, Any]:
        """Analyze using the Python aubio binding when available."""
        if not HAS_PYAUBIO:
            return AubioAnalyzer._analyze_with_cli(filename)

        try:
            import aubio as _aubio  # type: ignore

            win_s = 1024
            hop_s = 512
            src = _aubio.source(filename)
            samplerate = int(src.samplerate)

            # onset detection
            o = _aubio.onset("default", win_s, hop_s, samplerate)
            onsets = []
            total_frames = 0
            while True:
                samples, read = src()
                if o(samples):
                    onsets.append(float(total_frames / float(samplerate)))
                total_frames += read
                if read < hop_s:
                    break

            # pitch detection (frame-based)
            src2 = _aubio.source(filename)
            pitch_o = _aubio.pitch("default", win_s, hop_s, samplerate)
            pitches = []
            total_frames = 0
            while True:
                samples, read = src2()
                pitch = float(pitch_o(samples)[0])
                if pitch and pitch > 0:
                    midi = hz_to_midi(pitch)
                    pitches.append(
                        {
                            "time": float(total_frames / float(samplerate)),
                            "hz": float(pitch),
                            "midi": int(midi) if midi is not None else None,
                            "note": midi_to_note_name(midi)
                            if midi is not None
                            else None,
                        }
                    )
                total_frames += read
                if read < hop_s:
                    break

            tempo_bpm = None
            if len(onsets) >= 4:
                intervals = [j - i for i, j in zip(onsets[:-1], onsets[1:])]
                med = statistics.median(intervals)
                if med > 0:
                    tempo_bpm = 60.0 / med

            return {
                "filename": os.path.basename(filename),
                "samplerate": samplerate,
                "onsets": onsets,
                "beats": [],
                "tempo": {"bpm": float(tempo_bpm) if tempo_bpm else None},
                "pitches": pitches,
            }
        except Exception:
            # fallback to CLI-based analyzer on any failure
            return AubioAnalyzer._analyze_with_cli(filename)

    @staticmethod
    def _analyze_with_cli(filename: str) -> Dict[str, Any]:
        """Fallback using installed aubio CLI tools (aubioonset)."""
        onsets = []
        aubioonset = shutil.which("aubioonset") or shutil.which(
            "/opt/homebrew/bin/aubioonset"
        )
        if aubioonset:
            p = subprocess.run(
                [aubioonset, "-i", filename],
                capture_output=True,
                text=True,
                check=False,
            )
            if p.returncode == 0:
                for line in p.stdout.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        onsets.append(float(line))
                    except ValueError:
                        # ignore unparsable lines
                        pass

        # Try to collect a rough tempo estimate by computing median inter-onset interval
        tempo_bpm = None
        if len(onsets) >= 4:
            intervals = [j - i for i, j in zip(onsets[:-1], onsets[1:])]
            # median interval (s) -> bpm
            med = statistics.median(intervals)
            if med > 0:
                tempo_bpm = 60.0 / med

        return {
            "filename": os.path.basename(filename),
            "samplerate": None,
            "onsets": onsets,
            "beats": [],
            "tempo": {"bpm": float(tempo_bpm) if tempo_bpm else None},
            "pitches": [],
        }
