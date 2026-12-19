#!/bin/bash
# Reference copy of data/interim/nb4_version_effect/run_ab.sh (git-ignored there; <repo> = this repository).
# D64/D65: CPU swapped-input predictions of test folds A then B (no score), 3 threads beside the D61 and NB6 runs.
export PATH="/c/Python312:/c/Python312/Scripts:/usr/bin:$PATH"
# user site-packages (numpy) need these under a WMI-started process; <home> = the user folder
export APPDATA='<home>\AppData\Roaming' LOCALAPPDATA='<home>\AppData\Local' USERPROFILE='<home>'
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
cd "<repo>" || exit 1
L=data/interim/nb4_version_effect/run_ab.log
echo "swapped A, B predict-only start $(date +%FT%T)" >> $L
python -E -P -X utf8 -W ignore tools/nb4_version_effect.py --fold A --predict-only --threads 3 >> $L 2>&1 && python -E -P -X utf8 -W ignore tools/nb4_version_effect.py --fold B --predict-only --threads 3 >> $L 2>&1
rc=$?
echo "swapped A, B predict-only end $(date +%FT%T) exit $rc" >> $L
