from ah.models.payoff import implied_p, kelly_fraction, portfolio_payoff

def test_implied_probability():
    assert implied_p(2.0) == 0.5
    assert implied_p(4.0) == 0.25

def test_kelly_fraction():
    # For p=0.6 and odds 2.0, b=1, fraction=(1*0.6 - 0.4)/1 = 0.2
    assert abs(kelly_fraction(0.6, 2.0) - 0.2) < 1e-12
    # Negative edge should return 0
    assert kelly_fraction(0.4, 2.0) == 0.0

def test_portfolio_payoff():
    # Win case
    pnl = portfolio_payoff(outcome_idx=1, picks=[1], prices=[3.0], stakes=[0.1])
    # Stake 0.1 returns 0.1*(3-1) minus stake = 0.1
    assert abs(pnl - 0.1) < 1e-12
    # Loss case
    pnl = portfolio_payoff(outcome_idx=0, picks=[1], prices=[3.0], stakes=[0.1])
    assert abs(pnl + 0.1) < 1e-12
