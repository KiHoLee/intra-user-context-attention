#!/bin/bash
# E12 training: RCA-Q (current-token query), RCA-Q0 (no past), controls RCA-K/MemF-K/DF-K
# (current soft decision in the current path), RCA-QN (no reliability); five seeds each, the revision schedule; K workers share GPU 1, RCA-Q seeds first.
cd ~/ctx18
export CTX_CACHE=~/ctx18/cache
PY=~/sse_rev/venv/bin/python
K=${K:-6}
JOBS=()
for v in kbrq kbrq0 kbrk lmnk dfok kbrqn; do for s in 0 1 2 3 4; do JOBS+=("$v $s"); done; done
worker() {
  local k=$1 i=0
  for j in "${JOBS[@]}"; do
    if [ $((i % K)) -eq $k ]; then
      set -- $j
      tag=woz_int_${1}R_s$2
      [ -f ckpt/$tag.pt ] || SELECT=err VAL_N=64 CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 $PY code/train_intent.py $1 8 15000 $2 $tag > logs/$tag.log 2>&1
    fi
    i=$((i+1))
  done
}
for k in $(seq 0 $((K-1))); do worker $k & done
wait
echo "Q TRAIN DONE $(date)" > logs/q_train_done.txt
CTX_SUF=R CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 $PY code/exp12_query.py > logs/exp12.log 2>&1
echo "E12 DONE $(date)" > logs/e12_done.txt
