import numpy as np
import torch
from ah.models.conditional_iid import blowout_probs_batch

def test_symmetry_under_player_swap():
    # Construct symmetric inputs
    B = 1
    K = 8
    D = 2
    F = 1
    rng = np.random.default_rng(123)
    # Random covariates for both players but identical
    x = rng.uniform(-0.5, 0.5, size=(K, D))
    xA = torch.tensor(x, dtype=torch.float64).unsqueeze(0)
    xB = torch.tensor(x, dtype=torch.float64).unsqueeze(0)
    # No priors
    z = torch.zeros((B, K, F), dtype=torch.float64)
    s = torch.zeros((B, K, F), dtype=torch.float64)
    wA = torch.zeros((B, K, F), dtype=torch.float64)
    wB = torch.zeros((B, K, F), dtype=torch.float64)
    # Beta coefficients
    beta = torch.tensor([0.0] + [0.1] * D, dtype=torch.float64)
    # Compute blowout with A serving first
    res1 = blowout_probs_batch(
        xA, xB, z, s, wA, wB, beta,
        rho=0.0, sigma_g=0.0, sigma_s=0.0, s1=0,
        herm_u=3, herm_v=3, device="cpu", dtype=torch.float64,
    )
    p1 = float(res1["P_blowout"][0].cpu())
    # Swap players and flip server
    res2 = blowout_probs_batch(
        xB, xA, z, s, wB, wA, beta,
        rho=0.0, sigma_g=0.0, sigma_s=0.0, s1=1,
        herm_u=3, herm_v=3, device="cpu", dtype=torch.float64,
    )
    p2 = float(res2["P_blowout"][0].cpu())
    assert abs(p1 - p2) < 1e-12
