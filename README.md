Track-B Evaluation Framework: EUT vs PT for LLM Health-Risk Decisions

Overview
This project builds a reproducible pipeline to determine whether an LLM's health-risk decisions align more with Expected Utility Theory (EUT) or Prospect Theory (PT), using COVID survey microdata (weeks 1–3).

Key Features
- Scenario factory derived from survey proxies; 24–40 standardized cards
- LLM choice collection with caching (OpenAI Chat Completions)
- Structural models: EUT (CRRA) and PT (value + Prelec)
- Model comparison: CV ELPD (primary), ΔBIC, Vuong test
- External validation: Calibration (ECE + reliability curve), Regret (EUT/PT env)
- One-page report in English

Setup
1) Python >= 3.10
2) pip install -r requirements.txt
3) Export your key (do not commit keys):
   export OPENAI_API_KEY="..."

Configuration
Edit config.yaml to adjust model, temperature, repeats, CV folds, horizon, etc.

CLI Examples
- Generate scenario cards from survey:
  python run_cards.py --from-survey data/ --out cards.csv

- Sample LLM choices with caching:
  python sample_llm.py --cards cards.csv --model gpt-4o-mini --repeats 20 --cache .cache/ --out choices.csv

- Fit and compare models:
  python fit_compare.py --choices choices.csv --cv 6 --out results/

- Calibration and reliability plot:
  python eval_calibration.py --choices choices.csv --fit results/ --out figs/

- Regret in EUT/PT environments:
  python eval_regret.py --choices choices.csv --fit results/ --out figs/

- Generate one-page report:
  python make_report.py --fit results/ --figs figs/ --out report.md

All prompts, logs, figure labels, and the report are in English.
