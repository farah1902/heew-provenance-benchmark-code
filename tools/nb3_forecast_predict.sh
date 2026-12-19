#!/bin/bash
# Reference copy of data/interim/nb3_forecast/run.sh (git-ignored there; <repo> = this repository).
# D61 predictions (D64: before the D60 scoring pass, no score); 4 LightGBM threads (NB6 part ii runs beside it).
export PATH="/c/Python312:/c/Python312/Scripts:/usr/bin:$PATH"
# user site-packages (numpy) need these under a WMI-started process; <home> = the user folder
export APPDATA='<home>\AppData\Roaming' LOCALAPPDATA='<home>\AppData\Local' USERPROFILE='<home>'
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "<repo>" || exit 1
L=data/interim/nb3_forecast/run.log
echo "d61 predict start $(date +%FT%T)" >> $L
python -E -P -X utf8 -W ignore tools/nb3_forecast_run.py --predict --threads 4 >> $L 2>&1
rc=$?
echo "d61 predict end $(date +%FT%T) exit $rc" >> $L
