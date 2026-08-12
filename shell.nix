{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
    # 📦 System/Non-Python Dependencies
    buildInputs = [
        # Existing CLI / tooling dependencies
        pkgs.git
        pkgs.p7zip
        pkgs.sqlfluff

        # Native libraries needed by the analyzers
        pkgs.ffmpeg
        pkgs.cacert
        pkgs.libsndfile

        # 🐍 Python 3.11 base + uv for managing a local virtualenv
        pkgs.python311
        pkgs.uv
    ];
    # 🔗 Shell Hooks for Environment Setup
    shellHook = ''
        export PATH="${pkgs.python311}/bin:$PATH"
        export PGPASSFILE=$PWD/.pgpass

        # Create and activate a Python 3.11 venv managed by uv.
        if [ ! -d "$PWD/.venv-analyse" ]; then
            uv venv --python "${pkgs.python311}/bin/python3.11" "$PWD/.venv-analyse"
        fi
        . "$PWD/.venv-analyse/bin/activate"

        # Install Python dependencies when key modules are missing.
        if ! python -c "import importlib.util,sys; mods=('librosa','plotly','basic_pitch','yt_dlp'); sys.exit(0 if all(importlib.util.find_spec(m) for m in mods) else 1)"; then
            uv pip install -r "$PWD/requirements.txt"
        fi
    '';
}
