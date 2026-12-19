#!/bin/bash
# E17 (round-3 review, R2 M1): early-fusion receiver EF (kbref), five seeds, revision schedule
# (15,000 one-cycle steps, error-rate checkpoint on 64 validation batches), GPU 1, two workers;
# then the dialogue evaluation (parts a and i, draws and seeds of E15) and the statistics.
cd ~/ctx18
export CTX_CACHE=~/ctx18/cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=~/sse_rev/venv/bin/python
JOBS=(0 1 2 3 4)
worker() {
  local k=$1 i=0
  for s in "${JOBS[@]}"; do
    if [ $((i % 2)) -eq $k ]; then
      tag=woz_int_kbrefR_s$s
      for try in 1 2 3 4 5 6; do          # GPU 1 is shared: retry after an out-of-memory failure
        [ -f ckpt/$tag.pt ] && break
        SELECT=err VAL_N=64 CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 $PY code/train_intent.py kbref 8 15000 $s $tag > logs/$tag.log 2>&1 || sleep 120
      done
    fi
    i=$((i+1))
  done
}
worker 0 & worker 1 & wait
echo "E17 TRAIN DONE $(date)" > logs/e17_train_done.txt
run() { local name=$1; shift
  for try in 1 2 3 4; do "$@" > logs/$name.log 2>&1 && return 0; sleep 300; done; return 1; }
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4
run e17_a $PY code/exp17_early.py a
run e17_i $PY code/exp17_early.py i
echo "E17 EVAL DONE $(date)" > logs/e17_eval_done.txt
