#!/usr/bin/env python3
"""Emit the cross-team Subtask 2 agreement table for the paper (E7 review phase).

Reads the report produced by ``compare_team_predictions_subtask2.py`` and renders
the pairwise agreement rows as a LaTeX ``tabular`` for the comparison section.

Source (already on disk; no model calls):
  data/derived/regcom/task1/reports/team_prediction_comparison_subtask2.json

Output:
  paper/tables/tab_cross_team_agreement.tex

The emitted file is generated, not authored: fix numbers here, never in the .tex.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "data/derived/regcom/task1/reports/team_prediction_comparison_subtask2.json"
OUT_PATH = REPO_ROOT / "paper/tables/tab_cross_team_agreement.tex"

# Display names, short enough for a single acmart column.
SYSTEM_LABELS = {
    "cscu_text_plus_image": r"Ours (T+I)",
    "cscu_text_only": r"Ours (text)",
    "cierpa_subtask2": r"Cierpa",
    "imntpu_gemini25pro_rag": r"IMNTPU-Gem",
    "imntpu_glm52_rag": r"IMNTPU-GLM",
    "imntpu_minilm_logreg": r"IMNTPU-MiniLM",
}

# Panel B rows, in the order the paper reads them: the best single system, the
# rule a deployed system could follow, then the upper bound.
COMBINATION_LABELS = {
    "cscu_text_plus_image": r"Ours (T+I)",
    "cierpa_subtask2": r"Best single system (Cierpa)",
    "majority_vote_of_three": r"Majority vote of the three",
    "oracle_any_correct": r"Oracle (any system correct)",
}
COMBINATION_ORDER = [
    "cscu_text_plus_image",
    "cierpa_subtask2",
    "majority_vote_of_three",
    "oracle_any_correct",
]

# Row order for the paper: our own comparisons first, then the third-party pair.
ROW_ORDER = [
    ("cscu_text_plus_image", "cierpa_subtask2"),
    ("cscu_text_only", "imntpu_gemini25pro_rag"),
    ("cscu_text_plus_image", "imntpu_gemini25pro_rag"),
    ("cscu_text_plus_image", "imntpu_glm52_rag"),
    ("cscu_text_plus_image", "imntpu_minilm_logreg"),
    ("cierpa_subtask2", "imntpu_gemini25pro_rag"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT_PATH, help="Comparison report JSON.")
    parser.add_argument("--output", type=Path, default=OUT_PATH, help="LaTeX tabular to write.")
    return parser.parse_args()


def _pct(value: float | None) -> str:
    """Percentage with one decimal, matching the other paper tables."""
    if value is None:
        return "--"
    return f"{value * 100:.1f}"


def _kappa(value: float | None) -> str:
    """Leading-zero-less three-decimal form, as reported for agreement coefficients."""
    if value is None:
        return "--"
    return f"{value:.3f}".lstrip("0") if value >= 0 else f"{value:.3f}"


def _pvalue(value: float | None) -> str:
    if value is None:
        return "--"
    if value < 0.001:
        return r"$<$.001"
    return f"{value:.3f}".lstrip("0")


def _label(system: str) -> str:
    if system not in SYSTEM_LABELS:
        raise KeyError(f"no display label for system {system!r}")
    return SYSTEM_LABELS[system]


def render_pairwise(report: dict[str, Any]) -> str:
    """Panel A: how far apart the systems are on records they both cover."""
    index = {(row["system_a"], row["system_b"]): row for row in report["pairwise"]}
    missing = [pair for pair in ROW_ORDER if pair not in index]
    if missing:
        raise SystemExit(f"report is missing expected pairs: {missing}")

    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"System A & System B & $n$ & $\kappa$ & Acc. A & Acc. B & $p$ \\",
        r"\midrule",
    ]
    for pair in ROW_ORDER:
        row = index[pair]
        lines.append(
            f"{_label(row['system_a'])} & "
            f"{_label(row['system_b'])} & "
            f"{row['n_joined']} & "
            f"{_kappa(row.get('cohens_kappa'))} & "
            f"{_pct(row.get('accuracy_a'))} & "
            f"{_pct(row.get('accuracy_b'))} & "
            f"{_pvalue(row.get('mcnemar_exact_p'))} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def render_combination(report: dict[str, Any]) -> str:
    """Panel B: does combining the systems actually beat the best one?"""
    rows = report.get("combination")
    if not rows:
        raise SystemExit("report has no 'combination' block; re-run compare_team_predictions_subtask2.py")
    index = {row["system"]: row for row in rows}
    missing = [name for name in COMBINATION_ORDER if name not in index]
    if missing:
        raise SystemExit(f"report is missing expected combination rows: {missing}")

    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Single systems and combinations & $n$ & Macro-$\mathrm{F}_1$ & Acc. \\",
        r"\midrule",
    ]
    for name in COMBINATION_ORDER:
        row = index[name]
        macro = "--" if row.get("macro_f1") is None else f"{row['macro_f1']:.1f}"
        lines.append(
            f"{COMBINATION_LABELS[name]} & "
            f"{row['n']} & "
            f"{macro} & "
            f"{row['accuracy']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    if not args.report.exists():
        raise SystemExit(
            f"report not found: {args.report}\n"
            "Run scripts/reporting/compare_team_predictions_subtask2.py first."
        )
    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_pairwise(report), encoding="utf-8")
    combination_path = args.output.with_name("tab_cross_team_combination.tex")
    combination_path.write_text(render_combination(report), encoding="utf-8")
    print(f"wrote {args.output.relative_to(REPO_ROOT)}")
    print(f"wrote {combination_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
