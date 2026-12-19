#!/bin/bash
# E15 training (round-1 review): current-query conventional schemes MemF-Q (lmnq) and DF-Q (dfoq),
# and the per-slot shadowing scenario (SHADOW_DB=8, tags *S_s<seed>): RCA (kbrq), RCA-NR (kbrqn),
# MemF-Q, DF-Q and the per-sentence network (kbrq0). Five seeds each, revision schedule, GPU 1.
cd ~/ctx18
export CTX_CACHE=~/ctx18/cache
PY=~/sse_rev/venv/bin/python
K=${K:-3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
JOBS=()
for s in 0 1 2 3 4; do for v in lmnq dfoq; do JOBS+=("$v $s R 0"); done; done
for s in 0 1 2 3 4; do for v in kbrq kbrqn lmnq dfoq kbrq0; do JOBS+=("$v $s S 8"); done; done
worker() {
  local k=$1 i=0
  for j in "${JOBS[@]}"; do
    if [ $((i % K)) -eq $k ]; then
      set -- $j
      tag=woz_int_${1}${3}_s$2
      for try in 1 2 3 4 5 6; do          # GPU 1 is shared: retry after an out-of-memory failure
        [ -f ckpt/$tag.pt ] && break
        SHADOW_DB=$4 SELECT=err VAL_N=64 CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 $PY code/train_intent.py $1 8 15000 $2 $tag > logs/$tag.log 2>&1 || sleep 120
      done
    fi
    i=$((i+1))
  done
}
for k in $(seq 0 $((K-1))); do worker $k & done
wait
echo "E15 TRAIN DONE $(date)" > logs/e15_train_done.txt
