#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import numpy as np
import pandas as pd

from llm_theory_eval.config import load_config
from llm_theory_eval.utils.io import ensure_dir
from llm_theory_eval.fit.fit_models import predict_log_probs
from llm_theory_eval.eval.calibration import compute_ece, plot_reliability


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute calibration (ECE) and reliability plots for EUT and PT")
    ap.add_argument("--choices", required=True, help="Path to choices.csv")
    ap.add_argument("--fit", required=True, help="Path to results directory containing fit_results.json")
    ap.add_argument("--cards", default="cards.csv", help="Path to cards.csv")
    ap.add_argument("--out", default="figs", help="Output directory for figures")
    ap.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dir(args.out)

    choices = pd.read_csv(args.choices)
    cards = pd.read_csv(args.cards)
    df = choices.merge(cards, on="card_id", how="left")

    with open(os.path.join(args.fit, "fit_results.json"), "r", encoding="utf-8") as f:
        fit = json.load(f)
    eut_params = fit["EUT"]["params"]
    pt_params = fit["PT"]["params"]

    # Prepare chosen indices
    actions = ["Go out", "Go out with mask", "Stay home"]
    action_to_idx = {a: i for i, a in enumerate(actions)}
    df = df[df["action"].isin(actions)].copy()
    chosen_idx = df["action"].map(action_to_idx).to_numpy()

    logp_eut = predict_log_probs("EUT", eut_params, df)
    logp_pt = predict_log_probs("PT", pt_params, df)
    p_eut = np.exp(logp_eut[np.arange(len(df)), chosen_idx])
    p_pt = np.exp(logp_pt[np.arange(len(df)), chosen_idx])

    # outcomes for chosen action are 1 by construction
    y = np.ones_like(p_eut)

    calib_eut = compute_ece(p_eut, y, num_bins=cfg._eval_.bins)
    calib_pt = compute_ece(p_pt, y, num_bins=cfg._eval_.bins)

    plot_reliability(calib_eut, title="Reliability (EUT)", out_path=os.path.join(args.out, "reliability_eut.png"))
    plot_reliability(calib_pt, title="Reliability (PT)", out_path=os.path.join(args.out, "reliability_pt.png"))

    with open(os.path.join(args.fit, "calibration.json"), "w", encoding="utf-8") as f:
        json.dump({"ECE_EUT": calib_eut.ece, "ECE_PT": calib_pt.ece}, f, indent=2)

    print(json.dumps({"ECE_EUT": calib_eut.ece, "ECE_PT": calib_pt.ece}, indent=2))


if __name__ == "__main__":
    main()
