"""Quick test (2026-12-21): associative_recall with several independent episodes per sequence.
Each episode: START, num_pairs key-value pairs, SEP, then a padded region where every key is queried once (random
positions and order); the value is predicted at each query. A new episode uses new pairs (old ones must be forgotten).
Vocabulary: keys [0, n_keys), values [n_keys, n_symbols - 3), PAD, SEP, START (last three symbols).
Usage: python ar_episodes_test.py <difficulty> <num_pairs> <episode_length> <n_episodes> <n_symbols> <n_train> <run.py args...>"""
import sys
import numpy as np
import cogscale as cog
from cogscale.tasks import _generate_train_test_samples

def generate_ar_episodes(n_train, n_valid, n_test, num_pairs, episode_length, n_episodes, n_symbols, seed=None, **_):
    rng = np.random.default_rng(seed)
    PAD, SEP, START = n_symbols - 3, n_symbols - 2, n_symbols - 1
    n_keys = (n_symbols - 3) // 2
    n_values = n_symbols - 3 - n_keys
    slots = episode_length - 2 * num_pairs - 2
    assert n_keys >= num_pairs and n_values >= num_pairs and slots >= num_pairs
    L = episode_length * n_episodes
    def one():
        tok = np.full(L, PAD, dtype=np.int64)
        tgt = np.full((L, n_symbols), -100.0)
        for e in range(n_episodes):
            o = e * episode_length
            keys = rng.choice(n_keys, num_pairs, replace=False)
            vals = n_keys + rng.choice(n_values, num_pairs, replace=False)
            tok[o] = START
            tok[o + 1:o + 1 + 2 * num_pairs:2] = keys
            tok[o + 2:o + 2 + 2 * num_pairs:2] = vals
            tok[o + 1 + 2 * num_pairs] = SEP
            q = o + 2 + 2 * num_pairs + np.sort(rng.choice(slots, num_pairs, replace=False))
            idx = rng.permutation(num_pairs)
            tok[q] = keys[idx]
            tgt[q] = np.eye(n_symbols)[vals[idx]]
        return np.eye(n_symbols)[tok], tgt
    return _generate_train_test_samples(n_train, n_valid, n_test, one, category='classification')

if __name__ == '__main__':
    d, P, Le, k, S, n = sys.argv[1], *map(int, sys.argv[2:7])
    cfg = getattr(cog.evals, 'cogscale_' + d)['associative_recall']
    cfg['fct'] = generate_ar_episodes
    cfg['params'] = dict(n_train=n, n_valid=cfg['params']['n_valid'], n_test=cfg['params']['n_test'],
                         num_pairs=P, episode_length=Le, n_episodes=k, n_symbols=S)
    import run
    sys.argv = ['run.py'] + sys.argv[7:]
    run.run_experiment()
