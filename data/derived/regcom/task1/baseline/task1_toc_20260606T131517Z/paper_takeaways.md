# RegCOM Task 1 E2 Heuristic ToC Baseline — Paper Takeaways

Generated at 2026-06-06T14:02:36.604292+00:00 from baseline artifacts in `data/derived/regcom/task1/baseline/task1_toc_20260606T131517Z`.

## Main findings
- Canonical run id: `task1_toc_20260606T131517Z` on split `test` and language `english`.
- This run should be used as the heuristic ToC reference point for later VLM-guided ToC comparisons.
- Macro precision / recall / F1 = 0.043 / 0.092 / 0.054 across 9 documents and 74 metric cases.
- Candidate-stage mean recall is 0.149, while final mean recall is 0.092.
- Full-document fallback accounts for 23.0% of metric cases in the selected run.

## Interpretation boundary
- Under E0, this heuristic ToC baseline must be described as seen-document / unseen-query rather than unseen-document generalization.
- Under E1, any later comparison must still carry dataset sparsity and metadata caveats before broader claims are made.

## Next-step handoff
- E3 Strict Split: Current heuristic ToC baseline remains seen-document / unseen-query under E0 framing (Needed for unseen-document claim)
- E5 Verifier and Reporting: The pipeline appears to lose useful signal after candidate generation (Candidate recall exceeds final recall by 0.056)

## Linked artifacts
- `data/derived/regcom/task1/baseline/task1_toc_20260606T131517Z/macro_summary.csv`
- `data/derived/regcom/task1/baseline/task1_toc_20260606T131517Z/document_summary.csv`
- `data/derived/regcom/task1/baseline/task1_toc_20260606T131517Z/metric_details.csv`
- `data/derived/regcom/task1/baseline/task1_toc_20260606T131517Z/locator_profile.csv`
- `data/derived/regcom/task1/baseline/task1_toc_20260606T131517Z/error_breakdown.csv`
- `data/runs/regcom/task1/task1_toc_20260606T131517Z/results.json`
