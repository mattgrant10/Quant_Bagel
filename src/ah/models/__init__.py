"""Model definitions for the blowout project."""

def __getattr__(name):
    if name == "blowout_probs_batch":
        from .conditional_iid import blowout_probs_batch
        return blowout_probs_batch
    raise AttributeError(name)


from .payoff import implied_p, kelly_fraction, portfolio_payoff

__all__ = [
    "blowout_probs_batch",
    "implied_p",
    "kelly_fraction",
    "portfolio_payoff",
]
