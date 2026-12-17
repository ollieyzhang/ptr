#!/usr/bin/env bash
# visualize.sh — view the built ptr_doc Sphinx site.
#
# Usage:
#   ./visualize.sh open  [port]   # open the already-built HTML directly in a browser (file://)
#   ./visualize.sh serve [port]   # serve _build/html over plain HTTP (default port 8000)
#   ./visualize.sh live  [port]   # live-reload: rebuild on save + auto-open browser (default port 8000)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${1:-}"
PORT="${2:-8000}"

usage() {
    cat <<EOF
Usage: $0 {open|serve|live} [port]

  open   Open the already-built _build/html/index.html directly in your browser.
  serve  Serve _build/html over HTTP at http://localhost:PORT (default 8000).
  live   Live-reload: rebuild on every saved edit, auto-open a browser tab (default port 8000).
EOF
    exit 1
}

require_build() {
    if [[ ! -f "_build/html/index.html" ]]; then
        echo "No build found at _build/html/index.html — building now..."
        .venv-docs/bin/sphinx-build -W --keep-going -b html . _build/html
    fi
}

case "$MODE" in
    open)
        require_build
        INDEX="$SCRIPT_DIR/_build/html/index.html"
        echo "Opening $INDEX"
        if command -v xdg-open >/dev/null 2>&1; then
            xdg-open "$INDEX"
        elif command -v open >/dev/null 2>&1; then
            open "$INDEX"
        else
            echo "No xdg-open/open found. Open this path manually in a browser:"
            echo "  file://$INDEX"
        fi
        ;;
    serve)
        require_build
        echo "Serving _build/html at http://localhost:$PORT (Ctrl-C to stop)"
        cd _build/html
        python3 -m http.server "$PORT"
        ;;
    live)
        if [[ ! -x ".venv-docs/bin/sphinx-autobuild" ]]; then
            echo "sphinx-autobuild not found in .venv-docs/. Set it up first:"
            echo "  uv venv --python 3.10 .venv-docs"
            echo "  uv pip install --python .venv-docs/bin/python -r requirements.txt"
            exit 1
        fi
        echo "Starting live-reload docs server at http://localhost:$PORT (Ctrl-C to stop)"
        .venv-docs/bin/sphinx-autobuild --port "$PORT" . _build/html
        ;;
    *)
        usage
        ;;
esac
