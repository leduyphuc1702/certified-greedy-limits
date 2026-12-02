#!/bin/bash
# run_all.sh MODEL TAG   -> calibration, test, real-implementation check for all six cells of one model.
# Set KT_DEV=cuda on a GPU and KT_STORE=compact when two FP32 copies of the model do not fit.
set -e
model=$1; tag=$2
cells="fp8 int4 int8 head-int4 int8-lastq int8-lasth"
python run.py "$model" "$tag" calib $cells
python run.py "$model" "$tag" test $cells
for c in fp8 int4; do python realcheck.py "$model" "$tag" test $c; done
python score.py "$tag"
