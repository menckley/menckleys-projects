"""Cohérence des trois pricers du notebook (BSM, binomial CRR, Monte Carlo) avec q≠0."""

import numpy as np
import pytest

from pricing import binomial_tree_crr, black_scholes, monte_carlo, monte_carlo_with_error

S0, K, T, R, SIGMA, Q = 100.0, 100.0, 1.0, 0.05, 0.2, 0.03


@pytest.fixture(scope="module")
def pricers():
    """Pricers du paquet `pricing` (importés par le notebook)."""
    return black_scholes, binomial_tree_crr


def test_put_call_parity_with_dividend(pricers):
    bs, _ = pricers
    call = bs(S0, K, T, R, SIGMA, "call", Q)
    put = bs(S0, K, T, R, SIGMA, "put", Q)
    assert call - put == pytest.approx(S0 * np.exp(-Q * T) - K * np.exp(-R * T))


def test_q_zero_is_default_and_unchanged(pricers):
    bs, _ = pricers
    assert bs(S0, K, T, R, SIGMA, "call") == bs(S0, K, T, R, SIGMA, "call", 0.0)
    assert bs(S0, K, T, R, SIGMA, "call") == pytest.approx(10.4505835722, abs=1e-8)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_binomial_matches_bsm_with_dividend(pricers, option_type):
    bs, bt = pricers
    ref = bs(S0, K, T, R, SIGMA, option_type, Q)
    assert bt(S0, K, T, R, SIGMA, 500, option_type, Q) == pytest.approx(ref, abs=0.02)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_monte_carlo_drift_matches_bsm_with_dividend(pricers, option_type):
    bs, _ = pricers
    price, err = monte_carlo_with_error(S0, K, T, R, SIGMA, 400_000, option_type, Q, seed=0)
    assert abs(price - bs(S0, K, T, R, SIGMA, option_type, Q)) < 4 * err
    assert monte_carlo(S0, K, T, R, SIGMA, 400_000, option_type, Q, seed=0) == price
