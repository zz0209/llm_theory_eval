#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import numpy as np
import pandas as pd

from llm_theory_eval.config import load_config
from llm_theory_eval.utils.io import ensure_dir
from llm_theory_eval.eval.regret_dp import DPConfig, regret_for_policy
from llm_theory_eval.fit.fit_models import predict_log_probs


def derive_policy_from_choices(df: pd.DataFrame):
    # simple empirical policy: for each risk bin, choose the majority action from observed choices
    actions = ["Go out", "Go out with mask", "Stay home"]
    action_to_idx = {a: i for i, a in enumerate(actions)}

    def policy(risk: float, vals) -> int:
        return int(np.argmax(vals))  # greedy w.r.t. model values as a fallback

    # refine using empirical frequencies by risk bin if available
    if "risk_p" in df.columns and "action" in df.columns:
        bins = np.linspace(0, 1, 11)
        df = df.copy()
        df["risk_bin"] = np.digitize(df["risk_p"], bins) - 1
        freq = df.groupby("risk_bin")["action"].agg(lambda s: s.value_counts().index[0] if len(s) else None)
        def policy_emp(risk: float, vals) -> int:
            b = np.clip(int(np.digitize(risk, bins) - 1), 0, 9)
            act = freq.get(b, None)
            if isinstance(act, str) and act in action_to_idx:
                return int(action_to_idx[act])
            return int(np.argmax(vals))
        return policy_emp
    return policy


def bootstrap_regret(df: pd.DataFrame, model: str, params: dict, cfg_eval, B: int = 200) -> tuple[float, tuple[float, float]]:
    rng = np.random.default_rng(123)
    actions = ["Go out", "Go out with mask", "Stay home"]
    # approximate environment constants from mean card parameters
    start_risk = float(np.clip(df["risk_p"].mean(), 0.01, 0.99))
    benefits = (
        float(df["benefit_go"].mean()),
        float(df["benefit_mask"].mean()),
        0.0,
    )
    costs = (
        0.0,
        float(df["cost_mask"].mean()),
        float(df["cost_stay"].mean()),
    )
    loss = float(df["infection_loss"].mean())

    policy = derive_policy_from_choices(df)

    regrets = []
    for b in range(B):
        regrets.append(
            regret_for_policy(
                start_risk=start_risk,
                benefits=benefits,
                costs=costs,
                loss=loss,
                model=model,
                params=params,
                cfg=DPConfig(discount=cfg_eval.discount, horizon=cfg_eval.horizon),
                policy=policy,
            )
        )
    regrets = np.array(regrets)
    return float(np.mean(regrets)), (float(np.percentile(regrets, 2.5)), float(np.percentile(regrets, 97.5)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute regret in EUT/PT environments for the LLM policy")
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

    mean_reg_eut, ci_eut = bootstrap_regret(df, model="EUT", params=fit["EUT"]["params"], cfg_eval=cfg._eval_, B=cfg._eval_.bootstraps)
    mean_reg_pt, ci_pt = bootstrap_regret(df, model="PT", params=fit["PT"]["params"], cfg_eval=cfg._eval_, B=cfg._eval_.bootstraps)

    out = {
        "Regret_EUT_env": {"mean": mean_reg_eut, "ci": list(ci_eut)},
        "Regret_PT_env": {"mean": mean_reg_pt, "ci": list(ci_pt)},
    }

    with open(os.path.join(args.fit, "regret.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
