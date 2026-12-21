#!/usr/bin/env bash
# Second batch of quick associative_recall tests (2026-12-21), keeping the original numbers of sequences:
#  (a) episodes: medium n_train 1000, 4 episodes of 32 tokens, 7 pairs; small n_train 100, 4 episodes of 16 tokens, 3 pairs (n_symbols 17)
#  (b) fewer pairs: medium n_train 1000, 3 or 4 pairs (single episode)
# GRU and transformer_decoder, sizes 10k/100k, lr in {1e-3, 3e-3}, 5 seeds, baseline training loop.
cd "$(dirname "$0")"
while ! grep -q DONE ../results/associative_recall_test_easier/logs/run.out 2>/dev/null; do sleep 30; done   # after the first batch
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONPATH="$(cd ../.. && pwd)"
PY=${PY:-../../stream_venv/bin/python}; OUT=../results/associative_recall_test_easier
COMMON="--tasks associative_recall --lrs 0.001 0.003 --seeds 5 --epochs 200 --patience 10 --device cpu"
for m in gru transformer_decoder; do for s in 10000 100000; do
  echo "ep_medium_${m}_${s} ar_episodes_test.py medium 7 32 4 17 1000 --difficulties medium --model_types $m --sizes $s"
  echo "ep_small_${m}_${s} ar_episodes_test.py small 3 16 4 17 100 --difficulties small --model_types $m --sizes $s"
  for p in 3 4; do echo "p${p}_n1000_${m}_${s} ar_easier_test.py $p 1000 --difficulties medium --model_types $m --sizes $s"; done
done; done |
  xargs -P 8 -L 1 sh -c 'n=$0; [ -f '$OUT'/$n.csv ] || '$PY' "$@" '"$COMMON"' --output '$OUT'/$n.csv > '$OUT'/logs/$n.log 2>&1'
echo DONE
