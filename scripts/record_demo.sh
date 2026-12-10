#!/usr/bin/env bash
# Record assets/demo.gif.
#   Option A (preferred): vhs  -> brew install vhs
#   Option B: asciinema + agg  -> brew install asciinema agg
#   Option C (no extra tools): python scripts/render_demo_gif.py   (renders real CLI output with Pillow)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p assets

Q1='Our UP shop employees can only work 8 hours a day and overtime is capped at 50 hours a quarter, right?'
Q2='An employee earning Rs 19,000 per month: is ESIC applicable and what are the contributions?'

if command -v vhs >/dev/null 2>&1; then
  cat > /tmp/lcc_demo.tape <<EOF
Output assets/demo.gif
Set FontSize 15
Set Width 1300
Set Height 800
Set TypingSpeed 35ms
Set Theme "Catppuccin Mocha"
Type "lcc ingest" Enter
Sleep 2s
Type "lcc ask \"$Q1\" --trace --fault-rate 1.0" Enter
Sleep 6s
Type "lcc ask \"$Q2\"" Enter
Sleep 5s
Type "lcc extract data/samples/up_se_amendment_2025_summary.txt | head -25" Enter
Sleep 5s
EOF
  vhs /tmp/lcc_demo.tape
elif command -v asciinema >/dev/null 2>&1 && command -v agg >/dev/null 2>&1; then
  asciinema rec -q --overwrite /tmp/lcc_demo.cast -c "bash -c '
    lcc ingest; sleep 1;
    lcc ask \"$Q1\" --trace --fault-rate 1.0; sleep 2;
    lcc ask \"$Q2\"; sleep 2;
    lcc extract data/samples/up_se_amendment_2025_summary.txt | head -25; sleep 2'"
  agg --font-size 15 /tmp/lcc_demo.cast assets/demo.gif
else
  python scripts/render_demo_gif.py
fi
echo "wrote assets/demo.gif"
