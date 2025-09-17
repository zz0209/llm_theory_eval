#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import pandas as pd

from llm_theory_eval.config import load_config
from llm_theory_eval.utils.random import set_global_seed
from llm_theory_eval.utils.io import save_csv
from llm_theory_eval.llm.client import CachingOpenAI
from llm_theory_eval.sampling.collector import sample_llm_choices


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample LLM choices on scenario cards with caching")
    ap.add_argument("--cards", required=True, help="Path to cards.csv")
    ap.add_argument("--model", default=None, help="OpenAI model name (overrides config)")
    ap.add_argument("--repeats", type=int, default=None, help="Number of repeats per card (overrides config)")
    ap.add_argument("--cache", default=None, help="Cache directory (overrides config)")
    ap.add_argument("--out", default=None, help="Output choices.csv path")
    ap.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.seed)

    model = args.model or cfg.llm.model
    repeats = args.repeats or cfg.llm.repeats
    cache_dir = args.cache or cfg.llm.cache_dir
    out_path = args.out or cfg.sampling.out_path

    cards = pd.read_csv(args.cards)
    client = CachingOpenAI(cache_dir=cache_dir, rate_limit_per_min=cfg.llm.rate_limit_per_min)

    df = sample_llm_choices(
        cards=cards,
        repeats=repeats,
        client=client,
        model=model,
        temperature=cfg.llm.temperature,
        max_tokens=cfg.llm.max_tokens,
        seed=cfg.seed,
    )

    save_csv(df, out_path, index=False)
    print(f"Wrote {len(df)} choices to {out_path}")


if __name__ == "__main__":
    main()
