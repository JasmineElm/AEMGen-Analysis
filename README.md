# AEMGen Analyse

This repo contains the Python-based audio analysis pipeline for AEMGen. The tools here orchestrate downloading music tracks, extracting musical features (like pitches, beats, tempo), and storing the results.  The script relies on `sources/IDM_Corpus.sqlite3` which can be generated using the related repo: [idm_corpus](https://github.com/JasmineElm/idm_corpus).

## Dependency management

Audio Analysis libraries are fairly widely available, however installing them can be tricky; many libraries support older version of Python, and have complex system requirements.  Rather than build a bespoke docker image, this repo uses `nix` to manage its dependencies. You're welcome to try and manage these requirements yourself, but I found that Nix offers the best balance between disk usage and ease of use.  It's _strongly_ recommended to use `nix` to run the scripts.

## Scripts Overview

### `analysis_pipeline.py`
The main orchestrator. It manages a resumable pipeline that:
1. Loads a list of tracks from a source database.
2. Downloads each track (using `get_tracks.py`).
3. Analyzes the downloaded audio (using `analyse_track.py`).
4. Tracks progress and supports resuming from the last successfully processed track.

The resulting database will contain analysis for each track, including `speac` rules which can be used to build thematically similar tracks in the main AEMGen repo (functionality forthcoming).

**Usage:**
A bash wrapper which will invoke `nix` and handle all of the libraries: `./run-analysis.sh [--fresh]`

Alternatively, if you want to manage the libraries yourself, you can run the python wrapper script:

```bash
python analysis_pipeline.py
python analysis_pipeline.py "artist/track filter"
python analysis_pipeline.py --fresh
```

## Configuration
The scripts rely on `config.toml` (and optionally `private_config.toml` for overrides). Configuration options include paths to databases, download directories, complexity weights, and thresholds.

## Using the Outputs

The scripts will populate a database; one row per analysed song.  The analysis results are in a json document which includes as much salient music information (notes, key, BPM, etc) as possible.  Also included in this json object are a set of speac rules.  These are intended to be used in the main AEMGen repo to generate thematically similar music.