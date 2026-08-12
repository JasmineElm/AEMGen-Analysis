"""Configuration loading and management."""

import sys
from pathlib import Path
from typing import Dict, Any


def load_config(path: str = "config.toml") -> Dict[str, Any]:
    """Load configuration from TOML. Prefer tomllib (py3.11+) else fall back to toml package.

    Raises FileNotFoundError if config file is missing. Returns empty dict on parse failure.
    """
    p = Path(path)
    candidates = [Path("private_config.toml"), p] if p.name == "config.toml" else [p]
    selected = next((candidate for candidate in candidates if candidate.exists()), None)
    if selected is None:
        raise FileNotFoundError(f"config.toml not found at {p}")
    try:
        if sys.version_info >= (3, 11):
            import tomllib as _tomllib

            with selected.open("rb") as fh:
                return _tomllib.load(fh)
        else:
            import toml as _toml

            return _toml.load(str(selected))
    except Exception as exc:  # pragma: no cover - defensive
        print(f"Warning: failed to load config {path}: {exc}", file=sys.stderr)
        return {}


def get_config_value(config: Dict[str, Any], key: str, default: Any = None) -> Any:
    """Safely get a nested or top-level config value."""
    try:
        return config.get(key, default)
    except Exception:
        return default


def resolve_source_db_path(cfg: Dict[str, Any]) -> Path:
    """Resolve source DB path from config, preferring paths relative to Analyse/."""
    source_cfg = cfg.get("source_tracks", {})
    source_db = str(
        source_cfg.get("source_database", "sources/IDM_Corpus_export.sqlite3")
    )

    analyse_dir = Path(__file__).resolve().parent.parent
    candidates = [
        analyse_dir / source_db,
        analyse_dir.parent / source_db,
        Path(source_db),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        "Source database not found. Checked: "
        + ", ".join(str(c.resolve()) for c in candidates)
    )
