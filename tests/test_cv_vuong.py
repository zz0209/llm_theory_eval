import numpy as np
import pandas as pd
from llm_theory_eval.fit.cv import kfold_indices
from llm_theory_eval.fit.fit_models import vuong_test, fit_eut, fit_pt


def test_kfold_determinism():
    idx1 = list(kfold_indices(100, 6, seed=123))
    idx2 = list(kfold_indices(100, 6, seed=123))
    for (tr1, va1), (tr2, va2) in zip(idx1, idx2):
        assert np.array_equal(tr1, tr2)
        assert np.array_equal(va1, va2)


def test_vuong_zero_when_equal():
    d = np.zeros(100)
    z = vuong_test(d)
    assert abs(z) < 1e-8


def test_synthetic_recovery_small():
    # Create tiny synthetic dataset with strong masking preference under PT
    cards = pd.DataFrame({
        "risk_p": [0.1, 0.4, 0.7, 0.2],
        "benefit_go": [0.6, 0.6, 0.6, 0.6],
        "benefit_mask": [0.58, 0.58, 0.58, 0.58],
        "cost_mask": [0.05, 0.05, 0.05, 0.05],
        "cost_stay": [0.3, 0.3, 0.3, 0.3],
        "infection_loss": [2.0, 2.0, 2.0, 2.0],
    })
    # Simulated choices: mostly choose mask
    actions = ["Go out with mask", "Go out with mask", "Stay home", "Go out with mask"]
    df = cards.copy()
    df["action"] = actions
    df["choice_idx"] = df["action"].map({"Go out":0, "Go out with mask":1, "Stay home":2})

    eut_fit = fit_eut(df, df["choice_idx"].to_numpy())
    pt_fit = fit_pt(df, df["choice_idx"].to_numpy())

    assert pt_fit.ll >= eut_fit.ll - 1e-6  # PT should not be worse on this synthetic set
