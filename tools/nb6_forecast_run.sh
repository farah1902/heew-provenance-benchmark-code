#!/bin/bash
# Reference copy of data/interim/nb6_bdg2/forecast_run.sh (git-ignored there; <repo> = this repository).
# NB6 part (ii) predictions (D62, D63, D64: no score); 4 LightGBM threads (the D61 predictions run beside it).
export PATH="/c/Python312:/c/Python312/Scripts:/usr/bin:$PATH"
# user site-packages (numpy) need these under a WMI-started process; <home> = the user folder
export APPDATA='<home>\AppData\Roaming' LOCALAPPDATA='<home>\AppData\Local' USERPROFILE='<home>'
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "<repo>" || exit 1
L=data/interim/nb6_bdg2/forecast.log
echo "nb6 forecast start $(date +%FT%T)" >> $L
python -E -P -X utf8 -W ignore tools/nb6_forecast_run.py --threads 4 >> $L 2>&1
rc=$?
echo "nb6 forecast end $(date +%FT%T) exit $rc" >> $L
