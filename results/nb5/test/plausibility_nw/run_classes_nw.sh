#!/usr/bin/env bash
# D79 item 2: per-class version tests at h = 1 with the Newey-West DM variance (stored predictions; new folders only)
cd "$(dirname "$0")/../../../.."
LOG=results/nb5/test/plausibility_nw/runs.log
for c in plausible implausible undetermined; do
  for f in A B; do
    echo "$(date +%T) start $c $f" >> "$LOG"
    python -E -P -X utf8 -W ignore tools/nb5_analysis.py --fold "$f" --scoring-pass --rep-class "$c" \
      --parts versions --levels building --horizons h1 --dm-lag nw --boot 1000 \
      --out "results/nb5/test/plausibility_nw/$c/$f" >> "$LOG" 2>&1
    echo "$(date +%T) end $c $f exit $?" >> "$LOG"
  done
done
echo "$(date +%T) all done" >> "$LOG"
