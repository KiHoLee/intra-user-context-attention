#!/bin/bash
# E16 (review round 2): coded index link on talks. Trains the three prior networks on the
# coded link (kb, kbn, dfo; five seeds; the schedule of run_rev_train.sh) on GPU 1, then
# evaluates every scheme (exp16_coded.py).
cd ~/ctx18
export CTX_CACHE=~/ctx18/cache
PY=~/sse_rev/venv/bin/python
K=${K:-3}
JOBS=()
for s in 0 1 2 3 4; do for v in kb kbn dfo; do JOBS+=("$v $s"); done; done
worker() {
  local k=$1 i=0
  for j in "${JOBS[@]}"; do
    if [ $((i % K)) -eq $k ]; then
      set -- $j
      tag=ted_pmi_${1}cR_s$2
      [ -f ckpt/$tag.pt ] || CTX_LINK=coded VAL_N=32 CUDA_VISIBLE_DEVICES=1 $PY code/train_pmi.py $1 16 15000 $2 $tag > logs/$tag.log 2>&1
    fi
    i=$((i+1))
  done
}
for k in $(seq 0 $((K-1))); do worker $k & done
wait
echo "E16 TRAIN DONE $(date)" > logs/e16_train_done.txt
CTX_SUF=R CUDA_VISIBLE_DEVICES=1 $PY code/exp16_coded.py > logs/e16_eval.log 2>&1
echo "E16 EVAL DONE $(date)" > logs/e16_done.txt
