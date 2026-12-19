#!/bin/bash
# Reference copy of data/interim/nb6_bdg2/run.sh (git-ignored there; <repo> = this repository, <home> = the user folder;
# local paths replaced by placeholders, D75).
# NB6 part (i) (D62): BDG2 injection and cleaners, seeds 0-9, run once; one thread (the NB4 run keeps the CPU).
export PATH="/c/Python312:/c/Python312/Scripts:/usr/bin:$PATH"
export APPDATA='<home>\AppData\Roaming' LOCALAPPDATA='<home>\AppData\Local' USERPROFILE='<home>' HOME=<home>
cd "<repo>" || exit 1
L=data/interim/nb6_bdg2/run.log
echo "nb6 start $(date +%FT%T)" >> $L
/c/Python312/python -E -P -X utf8 -W ignore tools/nb6_injection_run.py --workers 1 >> $L 2>&1
rc=$?
echo "nb6 end $(date +%FT%T) exit $rc" >> $L
