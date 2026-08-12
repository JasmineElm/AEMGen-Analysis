"""Abstract base class for audio analyzers."""

from abc import ABC, abstractmethod
from typing import Dict, Any


class AudioAnalyzer(ABC):
    """Abstract base class for audio analyzers."""

    @abstractmethod
    def analyze(self, filename: str) -> Dict[str, Any]:
        """Analyze an audio file and return results dict.

        Returns:
            {
                "filename": basename,
                "samplerate": sr or None,
                "onsets": [times...],
                "beats": [times...],
                "tempo": {"bpm": value or None},
                "pitches": [{"time": t, "hz": hz, "midi": m, "note": n}, ...],
                "score": {"notes": [...]}
            }
        """
        pass
