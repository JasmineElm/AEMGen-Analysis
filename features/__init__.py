"""Features module: pitch, metrics, time signature, and sound type inference."""

from .pitch import hz_to_midi, midi_to_note_name, aggregate_notes, dedupe_merged_events
from .metrics import compute_complexity_metric
from .time_signature import estimate_time_signature
from .sound_type import infer_sound_type_for_segment

__all__ = [
    "hz_to_midi",
    "midi_to_note_name",
    "aggregate_notes",
    "dedupe_merged_events",
    "compute_complexity_metric",
    "estimate_time_signature",
    "infer_sound_type_for_segment",
]
