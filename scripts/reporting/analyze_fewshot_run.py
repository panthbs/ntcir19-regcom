#!/usr/bin/env python3
"""Score a few-shot Subtask 2 run against its zero-shot counterpart.

Compares the two runs on exactly the records they share, applying the paper's
TISCO exclusion, and runs the leakage subgroup analysis registered in
``preregistrations/fewshot_verifier_v1.md``: the official split reuses document
identities, so an exemplar can be drawn from the very report being judged, and a
gain concentrated in that subgroup is a property of the split rather than of
exemplar conditioning.

No model calls; everything is post-hoc over stored run artifacts.

Output: data/derived/regcom/task1/reports/fewshot_vs_zeroshot_<mode>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "data/runs/regcom/task1"
OUT_DIR = REPO_ROOT / "data/derived/regcom/task1/reports"

LABELS = ("yes", "yes but not complete", "no")
TISCO_CID = "tisco"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero-shot-run", required=True, help="Run id of the reported zero-shot run.")
    parser.add_argument("--few-shot-run", required=True, help="Run id of the few-shot run.")
    parser.add_argument("--mode", required=True, help="Verifier input mode label used in the output filename.")
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    return parser.parse_args()


def _load(run_id: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    payload = json.loads((RUNS_DIR / run_id / "results.json").read_text(encoding="utf-8"))
    return payload["config"], {record["id"]: record for record in payload["records"]}


def _scores(pairs: Sequence[tuple[str, str]]) -> dict[str, float | int]:
    """Macro precision/recall/F1 and accuracy over the three labels."""
    if not pairs:
        return {"records": 0, "macro_precision": 0.0, "macro_recall": 0.0, "macro_f1": 0.0, "accuracy": 0.0}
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
        "records": len(pairs),
        "macro_precision": 100 * sum(precisions) / len(LABELS),
        "macro_recall": 100 * sum(recalls) / len(LABELS),
        "macro_f1": 100 * sum(f1s) / len(LABELS),
        "accuracy": 100 * sum(1 for gold, pred in pairs if gold == pred) / len(pairs),
    }


def _pairs(records: dict[str, dict[str, Any]], ids: Iterable[str]) -> list[tuple[str, str]]:
    return [(records[i]["label"], records[i]["predicted_label"]) for i in ids]


def _comparison(zero: dict[str, dict[str, Any]], few: dict[str, dict[str, Any]], ids: Sequence[str]) -> dict[str, Any]:
    zero_scores = _scores(_pairs(zero, ids))
    few_scores = _scores(_pairs(few, ids))
    return {
        "zero_shot": zero_scores,
        "few_shot": few_scores,
        "delta_macro_f1": few_scores["macro_f1"] - zero_scores["macro_f1"],
        "delta_accuracy": few_scores["accuracy"] - zero_scores["accuracy"],
    }


def main() -> int:
    args = parse_args()
    zero_config, zero = _load(args.zero_shot_run)
    few_config, few = _load(args.few_shot_run)

    if str(few_config.get("exemplars") or "none") == "none":
        raise SystemExit(f"--few-shot-run {args.few_shot_run} has exemplars=none; wrong run id?")
    if str(zero_config.get("exemplars") or "none") != "none":
        raise SystemExit(f"--zero-shot-run {args.zero_shot_run} is not a zero-shot run")
    if zero_config.get("verifier_input_mode") != few_config.get("verifier_input_mode"):
        raise SystemExit("runs use different verifier input modes; the comparison would not be paired")

    shared = [i for i in few if i in zero and TISCO_CID not in str(few[i].get("cid") or "").lower()]
    shared.sort()
    if not shared:
        raise SystemExit("no shared records between the two runs")

    languages = sorted({str(few[i].get("language") or "") for i in shared})
    with_leak = [i for i in shared if few[i].get("exemplar_same_document")]
    without_leak = [i for i in shared if not few[i].get("exemplar_same_document")]

    prompt_tokens = [few[i].get("prompt_tokens") for i in shared if few[i].get("prompt_tokens")]
    completion_tokens = [few[i].get("completion_tokens") for i in shared if few[i].get("completion_tokens")]

    report = {
        "provenance": {
            "script": "scripts/reporting/analyze_fewshot_run.py",
            "zero_shot_run": args.zero_shot_run,
            "few_shot_run": args.few_shot_run,
            "verifier_input_mode": few_config.get("verifier_input_mode"),
            "exemplars": few_config.get("exemplars"),
            "exemplar_k": few_config.get("exemplar_k"),
            "exemplar_digest": few_config.get("exemplar_digest"),
            "prompt_version": few_config.get("prompt_version"),
            "model": few_config.get("model"),
            "tisco_excluded": True,
            "pre_registration": "preregistrations/fewshot_verifier_v1.md",
        },
        "overall": _comparison(zero, few, shared),
        "per_language": {
            language: _comparison(zero, few, [i for i in shared if few[i].get("language") == language])
            for language in languages
        },
        "leakage_subgroup": {
            "records_with_same_document_exemplar": len(with_leak),
            "records_without": len(without_leak),
            "share_with": 100 * len(with_leak) / len(shared),
            "with_same_document_exemplar": _comparison(zero, few, with_leak) if with_leak else None,
            "without_same_document_exemplar": _comparison(zero, few, without_leak) if without_leak else None,
        },
        "usage": {
            "records_with_usage": len(prompt_tokens),
            "mean_prompt_tokens": sum(prompt_tokens) / len(prompt_tokens) if prompt_tokens else None,
            "mean_completion_tokens": sum(completion_tokens) / len(completion_tokens) if completion_tokens else None,
            "total_prompt_tokens": sum(prompt_tokens) if prompt_tokens else None,
        },
        "classifier_status": {
            "ok": sum(1 for i in shared if few[i].get("classifier_status") == "ok"),
            "not_ok": sum(1 for i in shared if few[i].get("classifier_status") != "ok"),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"fewshot_vs_zeroshot_{args.mode}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    overall = report["overall"]
    print(f"wrote {out_path.relative_to(REPO_ROOT)}")
    print(f"records={overall['zero_shot']['records']} (TISCO excluded)")
    print(
        f"  zero-shot macroF1={overall['zero_shot']['macro_f1']:.1f} acc={overall['zero_shot']['accuracy']:.1f}\n"
        f"  few-shot  macroF1={overall['few_shot']['macro_f1']:.1f} acc={overall['few_shot']['accuracy']:.1f}\n"
        f"  delta     macroF1={overall['delta_macro_f1']:+.1f} acc={overall['delta_accuracy']:+.1f}"
    )
    leak = report["leakage_subgroup"]
    print(f"  same-document exemplar in {leak['share_with']:.1f}% of records")
    for key in ("with_same_document_exemplar", "without_same_document_exemplar"):
        block = leak[key]
        if block:
            print(f"    {key:34s} n={block['few_shot']['records']:4d} delta macroF1={block['delta_macro_f1']:+.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
