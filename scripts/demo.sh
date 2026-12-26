#!/usr/bin/env bash
# The website on the mock archive, on a CPU:  scripts/demo.sh [options of arxives-web]
# The first start downloads a small CLIP model (about 600 MB).  With --no-parts the part detector
# is not loaded.  A model is optional: see scripts/serve_navigator.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f mock_archive/archive.pkl ] || python -m arxives.data.build mock_archive --out mock_archive/archive.pkl
exec python -m arxives.web.app --paths mock_archive/paths.yaml --demo mock_archive/demo.json \
    --device cpu "$@"
