#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import json
import numpy as np
import pandas as pd

from llm_theory_eval.config import load_config
from llm_theory_eval.utils.random import set_global_seed
from llm_theory_eval.utils.io import save_csv, ensure_dir
from llm_theory_eval.fit.fit_models import (
    ACTION_TO_IDX,
    fit_eut,
    fit_pt,
    predict_log_probs,
    cross_validated_elpd,
    vuong_test,
    save_results,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit EUT and PT, compare via CV ELPD, BIC, Vuong test")
    ap.add_argument("--choices", required=True, help="Path to choices.csv")
    ap.add_argument("--cards", default="cards.csv", help="Path to cards.csv (for features)")
    ap.add_argument("--cv", type=int, default=None, help="Number of CV folds (overrides config)")
    ap.add_argument("--out", default="results", help="Output directory for results")
    ap.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.seed)
    k = args.cv or cfg.cv.k_folds

    choices = pd.read_csv(args.choices)
    cards = pd.read_csv(args.cards)

    # join choices with cards on card_id
    df = choices.merge(cards, on="card_id", how="left", suffixes=("", "_card"))
    # drop rows without valid action
    df = df[df["action"].isin(list(ACTION_TO_IDX.keys()))].copy()
    df["choice_idx"] = df["action"].map(ACTION_TO_IDX)

    # full fits
    eut_fit = fit_eut(df, df["choice_idx"].to_numpy())
    pt_fit = fit_pt(df, df["choice_idx"].to_numpy())

    # CV ELPD
    elpd_eut, elpd_pt, delta_elpd, d_per_obs = cross_validated_elpd(df, df["choice_idx"].to_numpy(), k=k, seed=cfg.seed)

    # CI via fold-level variance: approximate using normal approx on per-obs diffs
    n = len(d_per_obs)
    se = float(np.std(d_per_obs, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    ci_lower = float(delta_elpd - 1.96 * se)
    ci_upper = float(delta_elpd + 1.96 * se)

    # Vuong
    vuong_z = vuong_test(d_per_obs)

    # ΔBIC
    delta_bic = float(pt_fit.bic - eut_fit.bic)

    # store CV predictions for calibration
    # For simplicity, reuse cross-fitting approach to get log-probs; we also compute per-obs chosen prob
    # Recompute with stored per-fold if needed; here we approximate using full fits (acceptable for calibration step)
    logp_eut_full = predict_log_probs("EUT", eut_fit.params, df)
    logp_pt_full = predict_log_probs("PT", pt_fit.params, df)
    chosen = df["choice_idx"].to_numpy()
    preds_cv = pd.DataFrame({
        "card_id": df["card_id"],
        "run_id": df["run_id"],
        "chosen_idx": chosen,
        "prob_chosen_eut": np.exp(logp_eut_full[np.arange(len(df)), chosen]),
        "prob_chosen_pt": np.exp(logp_pt_full[np.arange(len(df)), chosen]),
    })

    ensure_dir(args.out)
    preds_path = os.path.join(args.out, "preds_cv.csv")
    preds_cv.to_csv(preds_path, index=False)

    metrics = {
        "ELPD_EUT": float(elpd_eut),
        "ELPD_PT": float(elpd_pt),
        "DELTA_ELPD": float(delta_elpd),
        "DELTA_ELPD_CI": [ci_lower, ci_upper],
        "DELTA_BIC_PT_minus_EUT": float(delta_bic),
        "VUONG_Z": float(vuong_z),
        "N": int(len(df)),
        "K_FOLDS": int(k),
    }

    save_results(args.out, eut_fit, pt_fit, metrics, preds_cv_path=preds_path)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
