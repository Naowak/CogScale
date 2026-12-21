#!/usr/bin/env bash
# Easier associative_recall medium test: num_pairs in {4,5} x n_train in {2000,3000}; GRU and transformer_decoder,
# sizes 10k/100k, lr in {1e-3, 3e-3}, 5 seeds; same training loop as the baseline (batch 10, 200 epochs, patience 10).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONPATH="$(cd ../.. && pwd)"
PY=${PY:-../../stream_venv/bin/python}; OUT=../results/associative_recall_test_easier
for p in 4 5; do for n in 2000 3000; do for m in gru transformer_decoder; do for s in 10000 100000; do
  echo "$p $n $m $s"; done; done; done; done |
  xargs -P 8 -L 1 sh -c '[ -f '$OUT'/p$0_n$1_$2_$3.csv ] || '$PY' ar_easier_test.py $0 $1 --model_types $2 --tasks associative_recall \
    --difficulties medium --sizes $3 --lrs 0.001 0.003 --seeds 5 --epochs 200 --patience 10 --device cpu \
    --output '$OUT'/p$0_n$1_$2_$3.csv > '$OUT'/logs/p$0_n$1_$2_$3.log 2>&1'
echo DONE
