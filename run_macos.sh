#!/bin/zsh
set -e

PROJECT_DIR="${0:A:h}"
DEMO="${1:-demo_liveview.py}"
if (( $# > 0 )); then
  shift
fi

cd "$PROJECT_DIR"
export KIVY_HOME="$PROJECT_DIR/.runtime/kivy"
mkdir -p "$KIVY_HOME"

exec conda run --no-capture-output -n gsrobotics python "$DEMO" "$@"
