#!/bin/bash
# Extra E15 shadowing workers (GPU 1) that take the jobs of run_e15_train.sh from the end of its list.
# A job whose checkpoint or log already exists is skipped, so started jobs are not taken twice.
cd ~/ctx18
export CTX_CACHE=~/ctx18/cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=~/sse_rev/venv/bin/python
K=2
JOBS=()
for s in 4 3 2 1 0; do for v in kbrq0 dfoq lmnq kbrqn kbrq; do JOBS+=("$v $s"); done; done
worker() {
  local k=$1 i=0
  for j in "${JOBS[@]}"; do
    if [ $((i % K)) -eq $k ]; then
      set -- $j; tag=woz_int_${1}S_s$2
      if [ ! -f ckpt/$tag.pt ] && [ ! -f logs/$tag.log ]; then
        for try in 1 2 3; do
          [ -f ckpt/$tag.pt ] && break
          SHADOW_DB=8 SELECT=err VAL_N=64 CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 $PY code/train_intent.py $1 8 15000 $2 $tag > logs/$tag.log 2>&1 || sleep 120
        done
      fi
    fi
    i=$((i+1))
  done
}
worker 0 & worker 1 & wait
