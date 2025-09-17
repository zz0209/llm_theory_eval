#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import pandas as pd

from llm_theory_eval.config import load_config
from llm_theory_eval.utils.random import set_global_seed
from llm_theory_eval.utils.io import save_csv
from llm_theory_eval.data.ingest import load_all_microdata
from llm_theory_eval.cards.factory import generate_cards_from_survey


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate standardized decision cards from survey data")
    ap.add_argument("--from-survey", required=True, help="Path to data directory containing microdata and codebooks")
    ap.add_argument("--out", default="cards.csv", help="Output CSV path for cards")
    ap.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.seed)

    harmonized = load_all_microdata(args["--from-survey"] if isinstance(args, dict) else args.from_survey)
    cards = generate_cards_from_survey(harmonized, num_cards=cfg.cards.num_cards, seed=cfg.seed)

    save_csv(cards, args.out, index=False)
    print(f"Wrote {len(cards)} cards to {args.out}")


if __name__ == "__main__":
    main()
