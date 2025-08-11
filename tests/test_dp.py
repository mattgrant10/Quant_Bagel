import numpy as np
import torch
from ah.math.dp import pb_mass_at_5_batch

def brute_mass_at_5(pi):
    # pi: 1D numpy array of length K
    K = len(pi)
    # Probability of exactly 5 successes
    from itertools import combinations
    prob = 0.0
    for idxs in combinations(range(K), 5):
        # 5 successes at positions idxs
        p = 1.0
        for k in range(K):
            if k in idxs:
                p *= pi[k]
            else:
                p *= (1 - pi[k])
        prob += p
    return prob

def test_dp_matches_brute_force():
    rng = np.random.default_rng(42)
    # test for varying K (>=5)
    for K in [5, 6, 7]:
        pis = rng.uniform(0.1, 0.9, size=(3, K))
        pi_torch = torch.tensor(pis, dtype=torch.float64)
        dp_res = pb_mass_at_5_batch(pi_torch).numpy()
        for b in range(3):
            brute = brute_mass_at_5(pis[b])
            assert abs(dp_res[b] - brute) < 1e-10
