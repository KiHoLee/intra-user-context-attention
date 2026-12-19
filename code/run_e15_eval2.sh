#!/bin/bash
# E15 evaluation chain, second form (GPU 1): talks at fixed gain start at once (they need no
# E15 network), the shadowing part s starts once all E15 training has ended.
cd ~/ctx18
export CTX_CACHE=~/ctx18/cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4
PY=~/sse_rev/venv/bin/python
run() { local name=$1; shift
  for try in 1 2 3 4; do "$@" > logs/$name.log 2>&1 && return 0; sleep 300; done; return 1; }
( X_DB=-24,-22,-20,-18,-16,-15,-14,-13,-12,-11.5,-11,-10.5,-10,-9.5,-9,-8.5,-8,-7.5,-7,-6.5,-6,-5.5,-5,-4.5,-4,-3 run e15_talks $PY code/exp15_talks.py; echo done > logs/e15_talks_done.txt ) &
until [ -f logs/e15_train_done.txt ]; do sleep 300; done
CTX_SUF=S run e15_dlg_s $PY code/exp15_dialogue.py s
wait
echo "E15 EVAL DONE $(date)" > logs/e15_eval_done.txt
