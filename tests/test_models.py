import numpy as np
from llm_theory_eval.models.eut import crra_utility, action_values as eut_vals, choice_probs as eut_probs
from llm_theory_eval.models.pt import value_function, prelec_weight, action_values as pt_vals, choice_probs as pt_probs


def test_crra_basic():
    x = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    u = crra_utility(x, rho=0.5)
    assert np.allclose(u[2], 0.0)
    assert u[0] < 0 and abs(u[0]) > abs(u[1])


def test_value_prelec():
    x = np.array([-1.0, 0.0, 1.0])
    v = value_function(x, sigma=0.8, lamb=2.0)
    assert v[2] > 0 and v[0] < 0 and abs(v[0]) > v[2]
    p = np.array([0.01, 0.5, 0.99])
    w = prelec_weight(p, gamma_pw=0.7)
    assert w.shape == p.shape


def _dummy_cards():
    # risk_p, benefit_go, benefit_mask, cost_mask, cost_stay, infection_loss
    return np.array([
        [0.1, 0.6, 0.55, 0.1, 0.3, 1.2],
        [0.8, 0.6, 0.55, 0.1, 0.3, 1.2],
    ])


def test_choice_probs_shape():
    cards = _dummy_cards()
    pe = eut_probs(cards, {"rho": 0.8, "tau": 0.2})
    pp = pt_probs(cards, {"sigma": 0.9, "lambda": 2.0, "gamma_pw": 0.7, "tau": 0.2})
    assert pe.shape == (2, 3)
    assert pp.shape == (2, 3)
    assert np.allclose(pe.sum(axis=1), 1.0)
    assert np.allclose(pp.sum(axis=1), 1.0)
