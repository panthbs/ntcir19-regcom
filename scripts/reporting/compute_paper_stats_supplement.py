#!/usr/bin/env python3
"""Supplementary Subtask 1 statistics for the RegCOM paper.

This script reuses the alignment and diagnostic helpers from
``export_task1_paper_assets.py`` so that the significance test and bootstrap
confidence interval are computed on *exactly* the same paired metric set that
produces the headline improved/tied/regressed counts in the paper. It also
reports the unfiltered aggregates (Thai TISCO included) and config-derived cost
proxies. No new model calls are made; this is pure post-hoc analysis of stored
run artifacts.

Run map is reconstructed from ``tables/paper_metrics.json`` (the multilingual
VLM-guided comparison). Output is printed and written to
``tables/paper_stats_supplement.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

import export_task1_paper_assets as ex  # same directory; sets up config.settings on import


REFERENCE_RUNS = {
    "english": "task1_toc_20260607T151202Z",
    "chinese": "task1_toc_20260607T151533Z",
    "french": "task1_toc_20260607T151247Z",
    "japanese": "task1_toc_20260607T151300Z",
    "korean": "task1_toc_20260607T151424Z",
    "thai": "task1_toc_20260607T151433Z",
}
GUIDED_RUNS = {
    "english": "task1_vlm_toc_20260611T164037Z",
    "chinese": "task1_vlm_toc_20260611T205850Z",
    "french": "task1_vlm_toc_20260611T173337Z",
    "japanese": "task1_vlm_toc_20260611T180012Z",
    "korean": "task1_vlm_toc_20260611T183116Z",
    "thai": "task1_vlm_toc_20260611T185800Z",
}
SUBTASK2_RUN = "task1_subtask2_20260621T171747Z"
# Verifier-mode runs behind the Subtask 2 comparison table (matched to the paper
# numbers: text 55.9/62.9, image 60.5/67.4, text+image 62.4/67.9).
SUBTASK2_RUNS = {
    "text_only": "task1_subtask2_20260621T171747Z",
    "image_only": "task1_subtask2_20260621T182658Z",
    "text_plus_image": "task1_subtask2_20260621T185517Z",
}
EXCLUDED = {"thai::tisco"}
BOOTSTRAP_SEED = 20260624
BOOTSTRAP_ITERS = 10000
OUTPUT_PATH = ex.DEFAULT_PAPER_DIR / "tables" / "paper_stats_supplement.json"
SUMMARY_TABLE_PATH = ex.DEFAULT_PAPER_DIR / "tables" / "tab_vlm_multilingual_summary.tex"


def _f1(row: dict) -> float:
    return float(row.get("scores", {}).get("f1") or 0.0)


def _build_pairs(excluded: set[str]) -> list[tuple[dict, dict]]:
    ref_bundles = {lang: ex._find_run_by_id(rid, allow_missing=False) for lang, rid in REFERENCE_RUNS.items()}
    guided_bundles = {lang: ex._find_run_by_id(rid, allow_missing=False) for lang, rid in GUIDED_RUNS.items()}
    pairs: list[tuple[dict, dict]] = []
    for lang in ex.LANGUAGES:
        pairs.extend(ex._aligned_subtask1_metrics(ref_bundles.get(lang), guided_bundles.get(lang), excluded))
    return pairs


def _subtask1_aggregate(excluded: set[str]) -> dict:
    pairs = _build_pairs(excluded)
    deltas = np.array([_f1(g) - _f1(r) for r, g in pairs], dtype=float)
    ref_rows = [r for r, _ in pairs]
    guided_rows = [g for _, g in pairs]
    docs = len({str(g.get("doc_id") or "") for g in guided_rows})
    return {
        "paired_metrics": len(pairs),
        "documents": docs,
        "reference_macro_f1": ex._macro_from_metric_rows(ref_rows)["f1"],
        "guided_macro_f1": ex._macro_from_metric_rows(guided_rows)["f1"],
        "improved": int((deltas > 1e-12).sum()),
        "tied": int((np.abs(deltas) <= 1e-12).sum()),
        "worse": int((deltas < -1e-12).sum()),
        "mean_delta_f1": float(deltas.mean()) if deltas.size else None,
        "_deltas": deltas,
    }


def _significance(deltas: np.ndarray) -> dict:
    improved = int((deltas > 1e-12).sum())
    worse = int((deltas < -1e-12).sum())
    # Wilcoxon signed-rank (drops exact zeros), normal approximation for the z-statistic.
    try:
        wil = stats.wilcoxon(deltas, alternative="two-sided", zero_method="wilcox", method="approx")
        wil_stat = float(wil.statistic)
        wil_p = float(wil.pvalue)
        wil_z = float(getattr(wil, "zstatistic", float("nan")))
    except TypeError:  # older scipy without method=
        wil = stats.wilcoxon(deltas, alternative="two-sided", zero_method="wilcox")
        wil_stat = float(wil.statistic)
        wil_p = float(wil.pvalue)
        wil_z = float("nan")
    sign = stats.binomtest(improved, improved + worse, 0.5, alternative="two-sided")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = deltas.size
    boot_means = deltas[rng.integers(0, n, size=(BOOTSTRAP_ITERS, n))].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_pairs": int(n),
        "n_nonzero": int(improved + worse),
        "wilcoxon_statistic": wil_stat,
        "wilcoxon_z": wil_z,
        "wilcoxon_p_value": wil_p,
        "sign_test_p_value": float(sign.pvalue),
        "mean_delta_f1_points": float(deltas.mean() * 100.0),
        "bootstrap_ci95_points": [float(ci_low * 100.0), float(ci_high * 100.0)],
        "bootstrap_iterations": BOOTSTRAP_ITERS,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }


def _subtask2_aggregate(excluded: set[str]) -> dict:
    bundle = ex._find_run_by_id(SUBTASK2_RUN, allow_missing=False)
    rows = ex._subtask2_records(bundle, excluded_doc_ids=excluded)
    summary = ex._summarize_subtask2_records(rows)
    docs = len({str(r.get("doc_id") or "") for r in rows})
    return {
        "records": len(rows),
        "documents": docs,
        "macro_f1": summary.get("macro", {}).get("f1"),
        "weighted_f1": summary.get("weighted_f1"),
        "accuracy": summary.get("accuracy"),
    }


SUBTASK2_LABEL_INDEX = {label: i for i, label in enumerate(ex.SUBTASK2_LABELS)}


def _st2_code_arrays(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Encode gold/predicted labels as integer codes for vectorized scoring.

    Gold labels map to 0..2 in ``ex.SUBTASK2_LABELS`` order; predicted labels
    outside that set (e.g. failed generations) map to 3 so they count as wrong
    without inflating any class, matching ``_summarize_subtask2_records``.
    """
    gold = np.array([SUBTASK2_LABEL_INDEX[str(r.get("label") or "")] for r in rows], dtype=np.int64)
    pred = np.array([SUBTASK2_LABEL_INDEX.get(str(r.get("predicted_label") or ""), 3) for r in rows], dtype=np.int64)
    return gold, pred


def _macro_pra_acc(gold: np.ndarray, pred: np.ndarray) -> tuple[float, float, float, float]:
    """Macro precision/recall/F1 and accuracy over the three Subtask 2 labels.

    Reproduces ``_summarize_subtask2_records`` exactly (verified against it on the
    full sample) but vectorized so bootstrap resampling is cheap.
    """
    n = gold.size
    cells = np.bincount(gold * 4 + pred, minlength=12).reshape(3, 4).astype(float)
    tp = np.array([cells[i, i] for i in range(3)])
    fp = cells[:, :3].sum(axis=0) - tp
    fn = cells.sum(axis=1) - tp
    precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
    recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    return float(precision.mean()), float(recall.mean()), float(f1.mean()), float(tp.sum() / n)


def _st2_bootstrap_ci(rows: list[dict], iters: int = BOOTSTRAP_ITERS, seed: int = BOOTSTRAP_SEED) -> dict:
    """Percentile bootstrap 95% CIs for macro-F1 and accuracy over page records."""
    gold, pred = _st2_code_arrays(rows)
    n = gold.size
    rng = np.random.default_rng(seed)
    f1s = np.empty(iters)
    accs = np.empty(iters)
    for i in range(iters):
        sample = rng.integers(0, n, size=n)
        _, _, f1s[i], accs[i] = _macro_pra_acc(gold[sample], pred[sample])
    return {
        "macro_f1_ci95_points": [float(np.percentile(f1s, 2.5) * 100.0), float(np.percentile(f1s, 97.5) * 100.0)],
        "accuracy_ci95_points": [float(np.percentile(accs, 2.5) * 100.0), float(np.percentile(accs, 97.5) * 100.0)],
    }


def _st2_baselines(rows: list[dict], seed: int = BOOTSTRAP_SEED, draws: int = BOOTSTRAP_ITERS) -> dict:
    """Trivial Subtask 2 baselines from gold labels: majority-class and uniform random."""
    gold, _ = _st2_code_arrays(rows)
    n = gold.size
    majority_class = int(np.bincount(gold, minlength=3).argmax())
    mp, mr, mf, ma = _macro_pra_acc(gold, np.full(n, majority_class, dtype=np.int64))
    rng = np.random.default_rng(seed)
    totals = np.zeros(4)
    for _ in range(draws):
        totals += _macro_pra_acc(gold, rng.integers(0, 3, size=n))
    rp, rr, rf, ra = totals / draws
    pct = lambda value: float(value * 100.0)
    return {
        "records": n,
        "majority_class": ex.SUBTASK2_LABELS[majority_class],
        "majority": {"precision": pct(mp), "recall": pct(mr), "macro_f1": pct(mf), "accuracy": pct(ma)},
        "random_uniform": {
            "precision": pct(rp), "recall": pct(rr), "macro_f1": pct(rf), "accuracy": pct(ra), "draws": draws,
        },
    }


def _subtask2_modes(excluded: set[str]) -> dict:
    """Per-mode point estimates plus bootstrap CIs for the verifier comparison."""
    modes: dict[str, dict] = {}
    for mode, run_id in SUBTASK2_RUNS.items():
        bundle = ex._find_run_by_id(run_id, allow_missing=False)
        rows = ex._subtask2_records(bundle, excluded_doc_ids=excluded)
        gold, pred = _st2_code_arrays(rows)
        precision, recall, f1, accuracy = _macro_pra_acc(gold, pred)
        modes[mode] = {
            "run_id": bundle.run_id,
            "records": len(rows),
            "precision": precision * 100.0,
            "recall": recall * 100.0,
            "macro_f1": f1 * 100.0,
            "accuracy": accuracy * 100.0,
            **_st2_bootstrap_ci(rows),
        }
    return modes


def _write_multilingual_summary_table(excluded: set[str]) -> str:
    ref_bundles = {lang: ex._find_run_by_id(rid, allow_missing=False) for lang, rid in REFERENCE_RUNS.items()}
    guided_bundles = {lang: ex._find_run_by_id(rid, allow_missing=False) for lang, rid in GUIDED_RUNS.items()}
    payload = ex._vlm_multilingual_payload(ref_bundles, guided_bundles, excluded)
    table_tex = ex._render_vlm_multilingual_summary_table(payload)
    ex._write_text(SUMMARY_TABLE_PATH, table_tex)
    return table_tex


def _cost_proxies() -> dict:
    guided = {lang: ex._find_run_by_id(rid, allow_missing=False) for lang, rid in GUIDED_RUNS.items()}
    total_docs = sum(int(b.summary.get("documents") or 0) for b in guided.values())
    dates = sorted({str(b.config.get("created_at") or "")[:10] for b in guided.values() if b.config.get("created_at")})
    sample = guided["english"].config
    st2 = ex._find_run_by_id(SUBTASK2_RUN, allow_missing=False)
    return {
        "subtask1_documents_processed": total_docs,
        "subtask1_vlm_backed_stages": 2,
        "subtask1_vlm_stage_roles": ["vlm_toc_section_reasoning", "azure_openai_vision__listwise_evidence"],
        "subtask1_run_dates": dates,
        "subtask2_documents_processed": int(st2.summary.get("documents") or 0),
        "subtask2_records_processed": int(st2.summary.get("records") or 0),
        "subtask2_vlm_backed_stages": 1,
        "subtask2_run_date": str(st2.config.get("created_at") or "")[:10],
        "model": sample.get("model"),
        "page_render_dpi": sample.get("page_dpi"),
        "toc_search_pages_per_doc_max": sample.get("max_toc_search_pages"),
        "verifier_compare_top_k_pages": sample.get("verifier_compare_top_k"),
        "max_verified_pages": sample.get("max_verified_pages"),
    }


def main() -> int:
    filtered = _subtask1_aggregate(EXCLUDED)
    unfiltered = _subtask1_aggregate(set())
    significance = _significance(filtered["_deltas"])
    st2_filtered = _subtask2_aggregate(EXCLUDED)
    st2_unfiltered = _subtask2_aggregate(set())
    st2_modes = _subtask2_modes(EXCLUDED)
    st2_text_rows = ex._subtask2_records(
        ex._find_run_by_id(SUBTASK2_RUNS["text_only"], allow_missing=False), excluded_doc_ids=EXCLUDED
    )
    st2_baselines = _st2_baselines(st2_text_rows)
    cost = _cost_proxies()
    _write_multilingual_summary_table(EXCLUDED)
    for block in (filtered, unfiltered):
        block.pop("_deltas", None)

    payload = {
        "description": "Supplementary Subtask 1 significance, unfiltered aggregates, and cost proxies for the RegCOM paper.",
        "excluded_doc_ids": sorted(EXCLUDED),
        "subtask1_filtered": filtered,
        "subtask1_unfiltered": unfiltered,
        "subtask1_significance": significance,
        "subtask2_filtered": st2_filtered,
        "subtask2_unfiltered": st2_unfiltered,
        "subtask2_modes": st2_modes,
        "subtask2_baselines": st2_baselines,
        "cost_proxies": cost,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def pct(value: float | None) -> str:
        return "--" if value is None else f"{value * 100:.1f}"

    print("=== Subtask 1 (filtered, excl. thai::tisco) ===")
    print(
        f"  paired={filtered['paired_metrics']} docs={filtered['documents']} "
        f"ref_F1={pct(filtered['reference_macro_f1'])} vlm_F1={pct(filtered['guided_macro_f1'])} "
        f"improved={filtered['improved']} tied={filtered['tied']} worse={filtered['worse']} "
        f"mean_delta={pct(filtered['mean_delta_f1'])}"
    )
    print("=== Subtask 1 (unfiltered, incl. thai::tisco) ===")
    print(
        f"  paired={unfiltered['paired_metrics']} docs={unfiltered['documents']} "
        f"ref_F1={pct(unfiltered['reference_macro_f1'])} vlm_F1={pct(unfiltered['guided_macro_f1'])} "
        f"improved={unfiltered['improved']} tied={unfiltered['tied']} worse={unfiltered['worse']} "
        f"mean_delta={pct(unfiltered['mean_delta_f1'])}"
    )
    print("=== Significance (filtered deltas) ===")
    print(
        f"  Wilcoxon W={significance['wilcoxon_statistic']:.1f} z={significance['wilcoxon_z']:.2f} "
        f"p={significance['wilcoxon_p_value']:.3e} | sign-test p={significance['sign_test_p_value']:.3e}"
    )
    print(
        f"  mean_delta={significance['mean_delta_f1_points']:.1f} pts  "
        f"bootstrap95=[{significance['bootstrap_ci95_points'][0]:.1f}, {significance['bootstrap_ci95_points'][1]:.1f}] pts"
    )
    print("=== Subtask 2 ===")
    print(f"  filtered:   records={st2_filtered['records']} docs={st2_filtered['documents']} macroF1={pct(st2_filtered['macro_f1'])}")
    print(f"  unfiltered: records={st2_unfiltered['records']} docs={st2_unfiltered['documents']} macroF1={pct(st2_unfiltered['macro_f1'])}")
    print("=== Subtask 2 verifier modes (filtered) with 95% bootstrap CIs ===")
    for mode, m in st2_modes.items():
        print(
            f"  {mode:15s} F1={m['macro_f1']:.1f} "
            f"CI[{m['macro_f1_ci95_points'][0]:.1f},{m['macro_f1_ci95_points'][1]:.1f}]  "
            f"Acc={m['accuracy']:.1f} "
            f"CI[{m['accuracy_ci95_points'][0]:.1f},{m['accuracy_ci95_points'][1]:.1f}]"
        )
    print("=== Subtask 2 trivial baselines (filtered) ===")
    print(
        f"  majority({st2_baselines['majority_class']}): "
        f"P={st2_baselines['majority']['precision']:.1f} R={st2_baselines['majority']['recall']:.1f} "
        f"F1={st2_baselines['majority']['macro_f1']:.1f} Acc={st2_baselines['majority']['accuracy']:.1f}"
    )
    print(
        f"  random-uniform:  "
        f"P={st2_baselines['random_uniform']['precision']:.1f} R={st2_baselines['random_uniform']['recall']:.1f} "
        f"F1={st2_baselines['random_uniform']['macro_f1']:.1f} Acc={st2_baselines['random_uniform']['accuracy']:.1f}"
    )
    print("=== Cost proxies ===")
    print(f"  {json.dumps(cost, ensure_ascii=False)}")
    print(f"\nWrote {ex._repo_relative(OUTPUT_PATH)}")
    print(f"Wrote {ex._repo_relative(SUMMARY_TABLE_PATH)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
