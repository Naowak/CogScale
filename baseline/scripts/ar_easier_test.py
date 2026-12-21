"""Quick test (2026-12-21): easier associative_recall medium with fewer training sequences.
Usage: python ar_easier_test.py <num_pairs> <n_train> <run.py args...>
Overrides the medium associative_recall config (num_pairs, num_queries = num_pairs, n_train), then runs run.py unchanged."""
import sys
import cogscale as cog
P, n = int(sys.argv[1]), int(sys.argv[2])
cog.evals.cogscale_medium['associative_recall']['params'].update(num_pairs=P, num_queries=P, n_train=n)
import run
sys.argv = ['run.py'] + sys.argv[3:]
run.run_experiment()
