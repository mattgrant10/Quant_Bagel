import numpy as np
import torch
from ah.math.special import g_of_p

def test_g_of_p_monotonic_and_bounds():
    # generate probabilities from 0.01 to 0.99
    ps = torch.linspace(0.01, 0.99, steps=50)
    gs = g_of_p(ps)
    # g_of_p should be between 0 and 1
    assert torch.all(gs >= 0)
    assert torch.all(gs <= 1)
    # g_of_p should be increasing in p
    gs_np = gs.numpy()
    assert np.all(np.diff(gs_np) > -1e-6)
