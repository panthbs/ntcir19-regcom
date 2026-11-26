# NTCIR-19 RegCOM — Source Code, Predictions, and Analysis

This repository accompanies our NTCIR-19 RegCOM paper. It releases the source
code, evaluation/table-export scripts, model output predictions for both
subtasks, the standardized task records, the run artifacts, and the post-hoc
analysis scripts that reproduce the reported bootstrap confidence intervals,
significance tests, the pre-registered few-shot verifier comparison, and the
cross-team agreement analysis.

> **The official RegCOM dataset is distributed by the task organizers** and is
> **not** redistributed here. Only our derived artifacts and predictions ship in
> this repo. To re-run the pipelines end to end you must obtain the dataset
> separately and place it under `data/raw/regcom/ntcir19/task1/`.

## Pre-registrations

The analysis plans for the table-of-contents retrieval ladder and for the few-shot
verifier experiment were committed before those runs and are published verbatim under
[`preregistrations/`](preregistrations/), including a pilot gate that **failed** and the
reasoning for continuing anyway. The paper cites them from footnotes 3 and 4.

## Layout

```text
config/settings.py          # path configuration; anchors everything at this repo root
scripts/
  run_task1_toc_pipeline.py        # Subtask 1: ToC-first localization pipeline
  run_task1_vlm_toc_pipeline.py    # Subtask 1: VLM-guided localization pipeline
  pipeline/run_task1_subtask2_pipeline.py   # Subtask 2: verifier pipeline
  splits/build_task1_strict_split.py        # strict non-overlapping document split
  build_task1_manifests.py / build_task1_release_inventory.py  # task records
  reporting/
    export_task1_paper_assets.py            # builds the paper's tables from run artifacts
    export_task1_subtask2_summary.py
    export_task1_baseline_summary.py
    compute_paper_stats_supplement.py       # bootstrap CIs + significance tests
    analyze_fewshot_run.py                  # few-shot vs zero-shot verifier (Sec. 6.2)
    export_subtask2_verifier_table.py       # verifier table incl. few-shot rows
    compare_team_predictions_subtask2.py    # cross-team agreement (Sec. 7); needs other teams' packages
    export_cross_team_table.py              # cross-team tables from the released aggregate report
    reproduce_paper_tables.sh               # every paper table, with the exact v12 arguments
  pipeline/exemplar_retrieval.py            # TF-IDF exemplar retrieval for the few-shot verifier
research/core/src/lsr/      # vendored core library used by the pipelines
data/
  runs/regcom/task1/        # run artifacts (config/summary/results per run)
  derived/regcom/task1/     # manifests (task records), gold, splits, baselines, diagnostics,
                            #   reports/ (few-shot and cross-team analysis outputs)
  processed/task1/          # model output predictions (both subtasks)
paper/tables/               # exported LaTeX tables + paper_metrics.json + stats supplement
preregistrations/           # analysis plans committed before the runs they govern
```

## Quick start (reproduce the reported statistics)

The reporting/analysis scripts run with no API keys, purely on the stored
artifacts under `data/`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # the "Analysis & reporting" block suffices

# Rebuild every table of the camera-ready paper (v12) from the run artifacts,
# with the exact arguments used for the paper, then see what changed
bash scripts/reporting/reproduce_paper_tables.sh
git diff --stat paper/tables
```

`paper/tables/` holds the files the camera-ready paper was built from. Re-running the
script reproduces every number in them (checked 2026-11-26). `git diff` then shows the
`generated_at` timestamp in `paper_metrics.json` and two files whose typesetting was
edited by hand after export (`tab_dataset_audit.tex`: header wording and `\phantom`;
`tab_vlm_multilingual_summary.tex`: bold row maxima), with identical numbers.
`git checkout paper/tables` restores them. Two arguments matter: the paper excludes one
Thai report with a verified source-alignment anomaly (`--exclude-doc-ids thai::tisco`),
and the Subtask 1 VLM comparison uses per-language run ids (listed in the script).

The supplement script regenerates `paper/tables/paper_stats_supplement.json`
bit-for-bit, including the Subtask 2 verifier-mode results (text 55.9/62.9,
image 60.5/67.4, text+image 62.4/67.9) and the Subtask 1 bootstrap 95% CI.

## Few-shot verifier (Sec. 6.2)

The two pre-registered few-shot runs (`task1_subtask2_20260823T232605Z` text only,
`task1_subtask2_20260823T235405Z` text + image) ship under `data/runs/` beside the
zero-shot runs they are compared with; `analyze_fewshot_run.py` regenerates
`data/derived/regcom/task1/reports/fewshot_vs_zeroshot_<mode>.json` from them.
Re-running the few-shot pipeline itself (`--exemplars tfidf_top3`) needs the raw dataset.

## Cross-team agreement (Sec. 7)

The comparison joins our predictions with those of the other two participating teams.
**Their prediction packages are not redistributed here**; they were shared among task
participants for the review phase. `compare_team_predictions_subtask2.py` therefore takes
their locations as arguments (`--imntpu-dir`, `--cierpa-results-dir`) and by default lists
no per-record predictions of other teams (`--examples 0`). The released report
`data/derived/regcom/task1/reports/team_prediction_comparison_subtask2.json` is the one the
paper's tables were built from, with the 15 per-record example rows removed and the two
package paths replaced; every statistic is unchanged, so `export_cross_team_table.py`
rebuilds both cross-team tables from it.

## What was trimmed from the run artifacts

`results.json` files carry two fields copied from the organizers' report PDFs and gold:
`page_text_excerpt` and `value`. In this release both are cut to their first 117
characters followed by `…[truncated]`. No released script reads the cut text.

## Re-running the pipelines

To regenerate predictions from the raw dataset:

1. Obtain the official RegCOM dataset and place it under
   `data/raw/regcom/ntcir19/task1/`.
2. Copy `.env.example` to `.env` and fill in your model/endpoint credentials.
3. `pip install -r requirements.txt` (full file, including the Pipeline block).
4. Run e.g. `python scripts/run_task1_vlm_toc_pipeline.py` (see `--help`).

## License

See [LICENSE](LICENSE).
