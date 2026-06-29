# RegCOM Task 1 E1 Data Profile — Paper Takeaways

Generated at 2026-05-30T11:41:09.547295+00:00 from canonical manifests in `data/derived/regcom/task1/manifests`.

## Main findings
- The official release contains 62 train documents and 62 test documents across six languages.
- Across all subtask-2 records, label proportions are yes=41.1%, yes but not complete=15.3%, and no=43.6%.
- The combined official dataset covers 110 unique topics, 304 unique metrics, and 6 industries after deduplication.
- Among split-language slices where evidence text is present, median evidence-text length ranges from 28 to 319 characters.
- The largest per-language unique document inventory is 15 shared document identities for chinese.
- The strongest company concentration signal is 31.8% for french / test.
- The highest missing-heading rate is 100.0% for chinese / test.
- Industry metadata is completely absent for chinese, korean, thai; SASB-standard metadata is completely absent for chinese, japanese, korean, thai.
- `heading_or_fragment` is fully missing in both splits for chinese, korean, thai, while document-page numbers are materially available only for thai.

## Paper guidance
- Use these counts to support the data and setup sections, not to replace the split-framing caveat already established in E0.
- Keep language-level imbalance and metadata sparsity visible when interpreting any later baseline result.
- In particular, do not treat missing industry, missing SASB-standard metadata, or missing evidence text as uniform across languages; they are strongly language-specific.

## Linked artifacts
- Macro summary: `data/derived/regcom/task1/data_profile/macro_dataset_summary.csv`
- Label distribution: `data/derived/regcom/task1/data_profile/label_distribution_by_language_split.csv`
- Gold-page profile: `data/derived/regcom/task1/data_profile/gold_page_profile_by_language_split.csv`
- SASB coverage: `data/derived/regcom/task1/data_profile/sasb_coverage_by_language.csv`
- Company concentration: `data/derived/regcom/task1/data_profile/company_concentration_by_language_split.csv`
- Evidence characteristics: `data/derived/regcom/task1/data_profile/evidence_characteristics_by_language_split.csv`
- Anomaly profile: `data/derived/regcom/task1/data_profile/anomaly_profile_by_language_split.csv`
