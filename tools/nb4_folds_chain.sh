#!/bin/bash
# Reference copy of data/interim/nb4_folds/chain.sh (the copy the run uses; git-ignored there).
# Placeholders: <repo> = this repository, <user profile>/<home> = the Windows user folder (Windows/POSIX form).
# D51/D57/D58 chain: (1) seasonal naives, Ridge and LightGBM V0-V2 (LightGBM seeds 0-1, D58 item 3): every unit's dev
# fold (reproduction check), then test folds A (train 2014-2017, predict 2018-2019) and B (train 2014-2019, predict
# 2020-2022), per fold in the order naive, ridge, lgbm; (2) LightGBM V3 control refit on the development fold (V1
# configuration, seed 0, no search; D58 item 2); (3) LightGBM V3 dev fold check, then A and B (seed 0).
# Stops at the first failure. Time stamps: local time of this machine.
export PATH="/c/Python312:/c/Python312/Scripts:/usr/bin:$PATH"
export APPDATA='<user profile>\AppData\Roaming' LOCALAPPDATA='<user profile>\AppData\Local' USERPROFILE='<user profile>' HOME=<home>
cd "<repo>" || exit 1
L=data/interim/nb4_folds/run.log
echo "chain start $(date +%FT%T) (local; D58: folds dev, A, B; LightGBM seeds 0-1; V3 control)" >> $L
/c/Python312/python -E -P -X utf8 -W ignore tools/nb4_fold_run.py --families naive,ridge,lgbm --versions V0,V1,V2 --folds dev,A,B --seeds 0,1 >> $L 2>&1 && \
echo "step 1 done $(date +%FT%T)" >> $L && \
/c/Python312/python -E -P -X utf8 -W ignore tools/nb4_dev_run.py --families lgbm --versions V3 --config-from V1 --seeds 0 >> data/interim/nb4_dev/run.log 2>&1 && \
echo "step 2 done $(date +%FT%T)" >> $L && \
/c/Python312/python -E -P -X utf8 -W ignore tools/nb4_fold_run.py --families lgbm --versions V3 --folds dev,A,B --seeds 0 >> $L 2>&1 && \
echo "step 3 done $(date +%FT%T)" >> $L
rc=$?                                   # before $(date): a command substitution resets $?
echo "chain end $(date +%FT%T) exit $rc" >> $L
