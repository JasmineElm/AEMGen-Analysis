#!/usr/bin/env bash
set -e

# Change to the directory of the script to ensure paths resolve correctly
cd "$(dirname "${BASH_SOURCE[0]}")"

# Prevent 'uv' and other tools from getting confused by stale activated virtual environments
unset VIRTUAL_ENV

# Invoke nix-shell and run the python script, passing along any arguments
exec nix-shell shell.nix --run "python analysis_pipeline.py $@"
