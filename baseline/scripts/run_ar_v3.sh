#!/usr/bin/env bash
# associative_recall v3 (commits db9912d + 060071e + 0a9f6df: 10x training sequences; small re-run after 2eb384b, n_symbols 16): CogScale baseline protocol, small + medium.
# Trained models: 3 sizes (1k, 10k, 100k) x 5 learning rates x 10 seeds, Adam, batch 10,
# up to 200 epochs with early stopping (patience 10) on the validation score. CPU, one job per (model, difficulty, size).
# Mamba and xLSTM need CUDA (mamba_ssm, xlstm kernels) and are not run here.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
export PYTHONPATH="$(cd ../.. && pwd)"   # use this checkout of cogscale, not the installed one
PY=${PY:-../../stream_venv/bin/python}
OUT=../results/associative_recall_v3
for d in ${DIFFS:-small medium}; do for m in lstm gru transformer_decoder transformer_encdec; do for s in 1000 10000 100000; do
  echo "$m $d $s"; done; done; done |
  xargs -P ${JOBS:-8} -L 1 sh -c '[ -f '$OUT'/results_$0_$1_$2.csv ] || '$PY' run.py --model_types $0 --tasks associative_recall \
    --difficulties $1 --sizes $2 --seeds 10 --epochs 200 --patience 10 --device cpu \
    --output '$OUT'/results_$0_$1_$2.csv > '$OUT'/logs/$0_$1_$2.log 2>&1'
echo DONE
