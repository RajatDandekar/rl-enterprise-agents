#!/usr/bin/env bash
# site/report.html -> site/report.pdf with headless Chrome (run build_site.py first).
# Set CHROME if Chrome lives elsewhere, e.g. CHROME=google-chrome on Linux.
set -euo pipefail
cd "$(dirname "$0")/site"
CHROME=${CHROME:-"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"}
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --virtual-time-budget=15000 --print-to-pdf=report.pdf report.html 2>/dev/null
echo "wrote site/report.pdf"
