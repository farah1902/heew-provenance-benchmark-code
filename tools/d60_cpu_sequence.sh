#!/bin/bash
# Reference copy of data/interim/d60_seq/seq2.sh (git-ignored there; <repo> = this repository, <home> = the user folder).
# Replaces the D68 sequence (seq.sh: NB6 -> D61 -> swaps; NB6 ended 2026-12-15 13:59, exit 0).
# D69 sequence (2026-12-15): the remaining D61 Cooling files (injected cells + the fixed 10 % sample), then the swapped
# predictions of fold A, then fold B (LightGBM seed 0, D68; E^rep, E^del-cell + the sample, D69); one job at a time
# (RAM, D68), 4 threads.
export PATH="/c/Python312:/c/Python312/Scripts:/usr/bin:$PATH"
export APPDATA='<home>\AppData\Roaming' LOCALAPPDATA='<home>\AppData\Local' USERPROFILE='<home>'
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "<repo>" || exit 1
L=data/interim/d60_seq/seq.log
echo "D69 sequence start $(date +%FT%T)" >> $L
D=data/interim/nb3_forecast/run.log
echo "d61 predict start (D69: injected + sample) $(date +%FT%T)" >> $D
python -E -P -X utf8 -W ignore tools/nb3_forecast_run.py --predict --threads 4 >> $D 2>&1
rc=$?
echo "d61 predict end $(date +%FT%T) exit $rc" >> $D
echo "D61 prediction process ended $(date +%FT%T) exit $rc" >> $L
if [ $rc -ne 0 ]; then echo "sequence end $(date +%FT%T) STOP: D61 exit $rc" >> $L; exit $rc; fi
V=data/interim/nb4_version_effect/run_ab.log
echo "swapped A, B predict-only, LightGBM seed 0, D69 cells start $(date +%FT%T)" >> $V
python -E -P -X utf8 -W ignore tools/nb4_version_effect.py --fold A --predict-only --seeds 0 --threads 4 >> $V 2>&1 && python -E -P -X utf8 -W ignore tools/nb4_version_effect.py --fold B --predict-only --seeds 0 --threads 4 >> $V 2>&1
rc=$?
echo "swapped A, B predict-only end $(date +%FT%T) exit $rc" >> $V
echo "sequence end $(date +%FT%T) swaps exit $rc" >> $L
