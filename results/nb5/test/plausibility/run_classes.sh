#!/usr/bin/env bash
# D77: H2b and the training/input split per plausibility class (buildings; stored predictions, new folders only)
cd "$(dirname "$0")/../../../.."
LOG=results/nb5/test/plausibility/runs.log
for c in plausible implausible undetermined; do
  for f in A B; do
    echo "$(date +%T) start $c $f" >> "$LOG"
    python -E -P -X utf8 -W ignore tools/nb5_analysis.py --fold "$f" --scoring-pass --rep-class "$c" \
      --parts peaks,versions,decomposition --levels building --boot 1000 \
      --out "results/nb5/test/plausibility/$c/$f" >> "$LOG" 2>&1
    echo "$(date +%T) end $c $f exit $?" >> "$LOG"
  done
done
echo "$(date +%T) all done" >> "$LOG"
