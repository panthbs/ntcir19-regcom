# NTCIR-19 RegCOM — Source Code, Predictions, and Analysis

This repository accompanies our NTCIR-19 RegCOM paper. It releases the source
code, evaluation/table-export scripts, model output predictions for both
subtasks, the standardized task records, the run artifacts, and the post-hoc
analysis script that reproduces the reported bootstrap confidence intervals and
significance tests.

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
research/core/src/lsr/      # vendored core library used by the pipelines
data/
  runs/regcom/task1/        # run artifacts (config/summary/results per run)
  derived/regcom/task1/     # manifests (task records), gold, splits, baselines, diagnostics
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

# Reproduce bootstrap CIs + significance tests (writes paper/tables/paper_stats_supplement.json)
python scripts/reporting/compute_paper_stats_supplement.py

# Rebuild the paper's tables from the run artifacts
python scripts/reporting/export_task1_paper_assets.py --allow-partial
```

The supplement script regenerates `paper/tables/paper_stats_supplement.json`
bit-for-bit, including the Subtask 2 verifier-mode results (text 55.9/62.9,
image 60.5/67.4, text+image 62.4/67.9) and the Subtask 1 bootstrap 95% CI.

## Re-running the pipelines

To regenerate predictions from the raw dataset:

1. Obtain the official RegCOM dataset and place it under
   `data/raw/regcom/ntcir19/task1/`.
2. Copy `.env.example` to `.env` and fill in your model/endpoint credentials.
3. `pip install -r requirements.txt` (full file, including the Pipeline block).
4. Run e.g. `python scripts/run_task1_vlm_toc_pipeline.py` (see `--help`).

## License

See [LICENSE](LICENSE).
