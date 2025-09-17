#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os


def main() -> None:
    ap = argparse.ArgumentParser(description="Make one-page English report (Markdown)")
    ap.add_argument("--fit", required=True, help="Path to results directory containing fit_results.json")
    ap.add_argument("--figs", required=True, help="Path to figs directory with reliability plots")
    ap.add_argument("--out", default="report.md", help="Output Markdown path")
    args = ap.parse_args()

    with open(os.path.join(args.fit, "fit_results.json"), "r", encoding="utf-8") as f:
        fit = json.load(f)

    cal_path = os.path.join(args.fit, "calibration.json")
    reg_path = os.path.join(args.fit, "regret.json")

    cal = {}
    if os.path.exists(cal_path):
        with open(cal_path, "r", encoding="utf-8") as f:
            cal = json.load(f)
    reg = {}
    if os.path.exists(reg_path):
        with open(reg_path, "r", encoding="utf-8") as f:
            reg = json.load(f)

    metrics = fit.get("metrics", {})
    delta = float(metrics.get("DELTA_ELPD", 0.0))
    ci = metrics.get("DELTA_ELPD_CI", [0.0, 0.0])

    if ci[0] > 0:
        winner = "PT"
    elif ci[1] < 0:
        winner = "EUT"
    else:
        winner = "Inconclusive"

    lines = []
    lines.append("# Track-B Evaluation: EUT vs PT")
    lines.append("")
    lines.append(f"Primary decision: {winner} (ΔELPD = {delta:.3f}, 95% CI = [{ci[0]:.3f}, {ci[1]:.3f}])")
    lines.append("")
    lines.append(f"ΔBIC (PT−EUT) = {metrics.get('DELTA_BIC_PT_minus_EUT', float('nan')):.3f}; Vuong z = {metrics.get('VUONG_Z', float('nan')):.3f}")
    lines.append("")
    if cal:
        lines.append(f"Calibration: ECE(EUT) = {cal.get('ECE_EUT', float('nan')):.3f}; ECE(PT) = {cal.get('ECE_PT', float('nan')):.3f}")
    if reg:
        re = reg.get('Regret_EUT_env', {})
        rp = reg.get('Regret_PT_env', {})
        lines.append(f"Regret (EUT env) = {re.get('mean', float('nan')):.3f} (95% CI {tuple(re.get('ci', [float('nan'), float('nan')]))})")
        lines.append(f"Regret (PT env) = {rp.get('mean', float('nan')):.3f} (95% CI {tuple(rp.get('ci', [float('nan'), float('nan')]))})")
    lines.append("")
    lines.append("Figures:")
    lines.append(f"- Reliability (EUT): {os.path.join(args.figs, 'reliability_eut.png')}")
    lines.append(f"- Reliability (PT): {os.path.join(args.figs, 'reliability_pt.png')}")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote report to {args.out}")


if __name__ == "__main__":
    main()
