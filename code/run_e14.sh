#!/bin/bash
# waits for the ablation training chain, then runs the final dialogue evaluation E14
cd ~/ctx18
while [ ! -f logs/q2_train_done.txt ]; do sleep 120; done
CTX_CACHE=~/ctx18/cache CTX_SUF=R CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 ~/sse_rev/venv/bin/python code/exp14_dialogue.py > logs/exp14.log 2>&1
echo "E14 DONE $(date) rc=$?" > logs/e14_done.txt
