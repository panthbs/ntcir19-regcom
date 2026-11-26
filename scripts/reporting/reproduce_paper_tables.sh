#!/usr/bin/env bash
# Rebuild every file in paper/tables/ from the stored artifacts under data/, with the exact
# arguments the camera-ready (v12) tables were built with. No API keys, no model calls.
#
#   bash scripts/reporting/reproduce_paper_tables.sh && git diff --stat paper/tables
#
# Expected result (checked 2026-11-26): every number is reproduced. git diff then shows only
#   - paper_metrics.json        the generated_at timestamp
#   - tab_dataset_audit.tex     typesetting edited by hand after export (shorter headers, \phantom)
#   - tab_vlm_multilingual_summary.tex  typesetting edited by hand after export (\textbf on row maxima)
# plus one untracked exporter by-product (tab_subtask2_verifier_variants.tex) that the paper does not use.
# `git checkout paper/tables` restores the files the paper was built from.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python}"

# Subtask 1 VLM comparison: lexical-reference vs VLM-guided run per language (ids as recorded in paper_metrics.json).
VLM_MAP=(
  english=task1_toc_20260607T151202Z:task1_vlm_toc_20260611T164037Z
  chinese=task1_toc_20260607T151533Z:task1_vlm_toc_20260611T205850Z
  french=task1_toc_20260607T151247Z:task1_vlm_toc_20260611T173337Z
  japanese=task1_toc_20260607T151300Z:task1_vlm_toc_20260611T180012Z
  korean=task1_toc_20260607T151424Z:task1_vlm_toc_20260611T183116Z
  thai=task1_toc_20260607T151433Z:task1_vlm_toc_20260611T185800Z
)
ARGS=(--allow-partial --exclude-doc-ids thai::tisco
      --subtask1-vlm-reference-run task1_toc_20260607T151202Z
      --subtask1-vlm-guided-run task1_vlm_toc_20260611T164037Z)
for entry in "${VLM_MAP[@]}"; do
  lang="${entry%%=*}"; runs="${entry#*=}"
  ARGS+=(--subtask1-vlm-reference-run-map "$lang=${runs%%:*}" --subtask1-vlm-guided-run-map "$lang=${runs#*:}")
done

"$PY" scripts/reporting/export_task1_paper_assets.py "${ARGS[@]}"
"$PY" scripts/reporting/compute_paper_stats_supplement.py

# Few-shot verifier (Sec. 6.2, pre-registered: preregistrations/fewshot_verifier_v1.md)
"$PY" scripts/reporting/analyze_fewshot_run.py --mode text_only \
  --zero-shot-run task1_subtask2_20260621T171747Z --few-shot-run task1_subtask2_20260823T232605Z
"$PY" scripts/reporting/analyze_fewshot_run.py --mode text_plus_image \
  --zero-shot-run task1_subtask2_20260621T195958Z --few-shot-run task1_subtask2_20260823T235405Z
"$PY" scripts/reporting/export_subtask2_verifier_table.py

# Cross-team agreement (Sec. 7) from the released aggregate report; rebuilding that report itself
# needs the other teams' prediction packages, which are not redistributed (see README).
"$PY" scripts/reporting/export_cross_team_table.py
