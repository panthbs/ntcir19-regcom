#!/usr/bin/env python3
"""Emit the complete Subtask 2 verifier-comparison table (paper Table 4).

Before this script the ``.tex`` was assembled by hand from three sources — the
per-modality run summaries, the trivial baselines in ``paper_stats_supplement``,
and manual bolding — which contradicts the repo rule that result tables are
generated, never hand-edited. Everything now comes from stored artifacts:

  modality rows  data/runs/regcom/task1/<run_id>/results.json
  few-shot rows  data/derived/regcom/task1/reports/fewshot_vs_zeroshot_<mode>.json
  baselines      paper/tables/paper_stats_supplement.json

All rows are scored on the same 967 retained records (the Thai TISCO
source-alignment anomaly excluded), so the columns are directly comparable.

Output: paper/tables/tab_subtask2_verifier_comparison.tex
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "data/runs/regcom/task1"
REPORTS_DIR = REPO_ROOT / "data/derived/regcom/task1/reports"
PAPER_TABLES = REPO_ROOT / "paper/tables"

LABELS = ("yes", "yes but not complete", "no")
TISCO_CID = "tisco"

# The runs behind the numbers reported in the submitted draft; pinned so a later
# run can never silently replace a published row.
REPORTED_RUNS = {
    "text_only": "task1_subtask2_20260621T171747Z",
    "image_only": "task1_subtask2_20260621T182658Z",
    "text_plus_image": "task1_subtask2_20260621T195958Z",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-run", default=REPORTED_RUNS["text_only"])
    parser.add_argument("--image-run", default=REPORTED_RUNS["image_only"])
    parser.add_argument("--text-image-run", default=REPORTED_RUNS["text_plus_image"])
    parser.add_argument(
        "--skip-fewshot",
        action="store_true",
        help="Emit only the zero-shot rows (for reproducing the submitted draft).",
    )
    parser.add_argument(
        "--with-baselines",
        action="store_true",
        help=(
            "Include the majority-class and uniform-random rows. Off by default: at the paper's "
            "page limit the two rows cost three lines, and Section 6 already reports both macro "
            "F1 values in prose (full numbers stay in paper_stats_supplement.json)."
        ),
    )
    parser.add_argument("--output", type=Path, default=PAPER_TABLES / "tab_subtask2_verifier_comparison.tex")
    return parser.parse_args()


def _score(pairs: Sequence[tuple[str, str]]) -> dict[str, float]:
    precisions, recalls, f1s = [], [], []
    for label in LABELS:
        tp = sum(1 for gold, pred in pairs if gold == label and pred == label)
        fp = sum(1 for gold, pred in pairs if gold != label and pred == label)
        fn = sum(1 for gold, pred in pairs if gold == label and pred != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {
        "precision": 100 * sum(precisions) / len(LABELS),
        "recall": 100 * sum(recalls) / len(LABELS),
        "macro_f1": 100 * sum(f1s) / len(LABELS),
        "accuracy": 100 * sum(1 for gold, pred in pairs if gold == pred) / len(pairs),
        "records": len(pairs),
    }


def _run_scores(run_id: str, expected_mode: str, expect_exemplars: str) -> dict[str, float]:
    payload = json.loads((RUNS_DIR / run_id / "results.json").read_text(encoding="utf-8"))
    config = payload["config"]
    if config.get("verifier_input_mode") != expected_mode:
        raise SystemExit(f"run {run_id} is {config.get('verifier_input_mode')}, expected {expected_mode}")
    if str(config.get("exemplars") or "none") != expect_exemplars:
        raise SystemExit(f"run {run_id} has exemplars={config.get('exemplars')}, expected {expect_exemplars}")
    pairs = [
        (record["label"], record["predicted_label"])
        for record in payload["records"]
        if TISCO_CID not in str(record.get("cid") or "").lower()
    ]
    return _score(pairs)


def _fewshot_run_id(mode: str) -> str:
    report_path = REPORTS_DIR / f"fewshot_vs_zeroshot_{mode}.json"
    if not report_path.exists():
        raise SystemExit(
            f"missing {report_path.relative_to(REPO_ROOT)}; run scripts/reporting/analyze_fewshot_run.py first"
        )
    return json.loads(report_path.read_text(encoding="utf-8"))["provenance"]["few_shot_run"]


def _mean_prompt_tokens(mode: str) -> float:
    """Mean prompt tokens per record for a few-shot arm, as measured by the runner.

    Only the few-shot runs carry usage: per-record token accounting was added to the
    runner after the three zero-shot configurations had already been run, so their
    counts do not exist and must not be estimated. The two few-shot arms share a prompt
    version and exemplar digest and differ only in whether the page image is attached,
    so the gap between these two numbers is the measured token price of the image --
    quoted in the Table 4 caption and in Section 6.2, not carried as a table column
    that would be empty for three of five rows.
    """
    report_path = REPORTS_DIR / f"fewshot_vs_zeroshot_{mode}.json"
    usage = json.loads(report_path.read_text(encoding="utf-8"))["usage"]
    return usage["mean_prompt_tokens"]


def _baselines() -> dict[str, dict[str, float]]:
    payload = json.loads((PAPER_TABLES / "paper_stats_supplement.json").read_text(encoding="utf-8"))
    block = payload["subtask2_baselines"]
    return {"majority": block["majority"], "random_uniform": block["random_uniform"]}


def _fmt(value: float, best: bool) -> str:
    text = f"{value:.1f}"
    return rf"\textbf{{{text}}}" if best else text


def render(rows: list[tuple[str, dict[str, float], bool]]) -> str:
    """Rows are (label, scores, is_system). Best value per column is bolded across systems."""
    system_rows = [scores for _, scores, is_system in rows if is_system]
    best = {
        key: max(scores[key] for scores in system_rows)
        for key in ("precision", "recall", "macro_f1", "accuracy")
    }
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Input & $P$ & $R$ & Macro-$\mathrm{F}_1$ & Acc. \\",
        r"\midrule",
    ]
    previous_is_system = True
    for label, scores, is_system in rows:
        if is_system != previous_is_system:
            lines.append(r"\midrule")
            previous_is_system = is_system
        lines.append(
            f"{label} & "
            + " & ".join(
                _fmt(scores[key], is_system and abs(scores[key] - best[key]) < 1e-9)
                for key in ("precision", "recall", "macro_f1", "accuracy")
            )
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    measured_tokens: dict[str, float] = {}
    rows: list[tuple[str, dict[str, Any], bool]] = [
        ("Text-only", _run_scores(args.text_run, "text_only", "none"), True),
        ("Image-only", _run_scores(args.image_run, "image_only", "none"), True),
        # "(T+I)" binds the abbreviation Table 5 uses for this same configuration.
        ("Text + image (T+I)", _run_scores(args.text_image_run, "text_plus_image", "none"), True),
    ]
    if not args.skip_fewshot:
        for mode, label in (
            ("text_only", r"\quad + few-shot (text)"),
            ("text_plus_image", r"\quad + few-shot (text + image)"),
        ):
            scores = _run_scores(_fewshot_run_id(mode), mode, "tfidf_top3")
            measured_tokens[mode] = _mean_prompt_tokens(mode)
            rows.append((label, scores, True))

    if args.with_baselines:
        baselines = _baselines()
        rows.append((r"Majority class (\textit{no})", {**baselines["majority"], "records": 967}, False))
        rows.append(("Random (uniform)", {**baselines["random_uniform"], "records": 967}, False))

    record_counts = {int(scores["records"]) for _, scores, _ in rows}
    if len(record_counts) != 1:
        raise SystemExit(f"rows disagree on record count: {sorted(record_counts)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(rows), encoding="utf-8")

    if len(measured_tokens) == 2:
        text_only = measured_tokens["text_only"]
        with_image = measured_tokens["text_plus_image"]
        delta = with_image - text_only
        print(
            "  measured token price of the page image (few-shot pair, identical prompt "
            f"version and exemplar digest): {text_only:,.0f} -> {with_image:,.0f} "
            f"= +{delta:,.0f} prompt tokens/record (+{100 * delta / text_only:.0f}%)"
        )
    try:
        shown = args.output.relative_to(REPO_ROOT)
    except ValueError:
        shown = args.output
    print(f"wrote {shown} ({record_counts.pop()} records per row)")
    for label, scores, _ in rows:
        print(f"  {label:34s} P={scores['precision']:.1f} R={scores['recall']:.1f} "
              f"F1={scores['macro_f1']:.1f} Acc={scores['accuracy']:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
