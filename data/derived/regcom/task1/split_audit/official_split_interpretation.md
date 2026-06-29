# RegCOM Task 1 Official Split Interpretation

Generated at 2026-05-30T10:53:54.164257+00:00 from canonical manifests in `data/derived/regcom/task1/manifests`.

## Core finding
Train and test share the same document identities across the canonical manifest views (`doc_id`, `cid`, and `pdf_path`).

## Evidence
- Document overlap by `doc_id`: 62 shared identities, versus 62 unique train documents and 62 unique test documents.
- Document overlap by `cid`: 62 shared identifiers, versus 62 unique train identifiers and 62 unique test identifiers.
- Document overlap by `pdf_path`: 62 shared paths, versus 62 unique train paths and 62 unique test paths.
- Query-group overlap by `(language, cid, sid)`: 348 shared groups, covering 81.9% of train groups and 78.2% of test groups.
- Page-level overlap by `(language, cid, sid, page)`: 1 shared tuples, covering 0.1% of train page tuples and 0.1% of test page tuples.

## Paper guidance
Official Task 1 scores should therefore be described as seen-document, unseen-query evaluation rather than unseen-document generalization.

## Recommended wording
The official RegCOM Task 1 split should be interpreted as a seen-document evaluation protocol, with query/group and page-level differences layered on top of overlapping PDF identities.

## Linked artifacts
- Overall overlap table: `data/derived/regcom/task1/split_audit/official_split_overlap_overall.csv`
- Per-language overlap table: `data/derived/regcom/task1/split_audit/official_split_overlap_by_language.csv`
- Shared-document examples: `data/derived/regcom/task1/split_audit/official_split_overlap_examples.csv`
