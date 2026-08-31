> **Publication note (2026-09-01).** This is the pre-registration exactly as it was
> registered on 2026-08-30; the body below is unedited. Two pointers in it
> (`Materials/04_supervisor_meeting_2026-08-24.md`, `Materials/02_papers/e2e_retrieval_design.md`)
> are internal planning documents that are not part of this release. Of the five structure
> sources registered here, the paper reports three: the two third-party pseudo-ToC arms need an
> apparatus the paper does not describe. Referenced from footnote 3 of the paper.

# Pre-registration — structure-source retrieval ladder, pilot v1

**Registered 2026-08-30, evening.** Follows the supervisor meeting of 2026-08-24
(`Materials/04_supervisor_meeting_2026-08-24.md`, W1–W4). Scope: a **pilot**. It is not the
experiment described in `Materials/02_papers/e2e_retrieval_design.md`, whose §7 is still open
with the advisor; it exists to produce a first honest reading and to find out what breaks.

## 1. Question

Given a document, does a **real** table of contents make a better retrieval index than a
**synthesized** one — and at what cost and speed? The retrieval component is held fixed across
every arm and is deliberately unoptimised (W2), so the only variable is where the structure
came from.

## 2. Why a bare macro-F1 cannot be the headline

Measured before designing the arms, on the frozen manifest: a system that **never answers**
scores macro-F1 **0.2494** under the shared task's scorer, because 111 of 445 records have empty
gold and both-empty scores 1.0. Our published lexical reference (0.1476) is *below* that floor,
and our published ToC-first system (0.3051) beats it by 5.6 points while losing to it on three
of six languages. A perfect retriever constrained to emit five pages has a ceiling of **0.3195**.

**Therefore the headline metric is `candidate recall@12` on the 334 gold-nonempty records** —
independent of abstention behaviour and of the output cap. Macro-F1 is reported for every arm
under three **named** output policies (`top1_never_abstain`, `top5_never_abstain`, `always5`),
pooled over 445 and restricted to the 334, never alone.

## 3. Arms (structure sources)

| arm | index | LLM tonight | LLM upstream |
|---|---|---|---|
| **A** `A_no_structure` | every page's text | none | none |
| **B** `B_pageindex_noembedded` | PageIndex 0.2.12 Flash, `summary=False, optimize=False, use_embedded_toc=False` | none | none |
| **B′** `B_pageindex_embedded` | same, `use_embedded_toc=True` | none | none |
| **C0** `C0_our_toc_free` | our heuristic ToC, replayed from six pinned `task1_toc_20260607*` runs | none | none |
| **C** `C_our_toc_vlm` | our ToC, replayed from the six pinned `task1_vlm_toc_20260611*` runs that reproduce the published 0.3051 | none | **gpt-5.4** |

Structure sources are pinned by full run id. Selecting the best run per document would be
maximisation over the evaluation set and is forbidden here.

**B vs C0 is the method-matched comparison** (no LLM on either side). B vs C is a cost comparison.
**B vs B′ isolates how much PageIndex gains from bookmarks the publisher already embedded** — only
15 of 62 RegCOM PDFs have any, distributed 4/9 Korean and 1/15 Chinese, so this is reported per
language or not at all.

## 4. Retrieval (held fixed)

- **lexical** — TF-IDF cosine, fitted per document, no corpus statistics shared.
- **dense** — BGE-M3, one multilingual encoder, no fine-tuning, no instruction prefix.

The RegCOM query is the SASB topic + metric text, which is **English for every language** while the
documents are in six. The lexical/dense gap is therefore a direct measurement of the cross-lingual
question in W8.

Two routing modes, both reported:
- `title_only` — candidates are the pages of the top-ranked units, in unit-rank order.
- `route_then_read` — the structure selects a region (4× the budget), then the *same* retriever
  ranks the pages inside it. This is what a reader does with a table of contents, and it is what
  makes a short-title index comparable to arm A's full page text.

Fixed for every arm: **candidate budget 12 pages** (the incumbent's "top 12 reranked candidate
pages"), truncated in rank order; mean pre-truncation page count and truncation rate reported.
A document whose arm yields no structure falls through to arm A's page index and is marked
`locator_source=fallback`, the same rule for every arm.

## 5. Cost guarantee

Every step runs inside `unshare -rn` with all credentials scrubbed. $0 is structural, not a claim
about which keys happened to be unset.

## 6. Decision rules, fixed before reading the ladder

- If **arm A** matches or beats arm C on candidate recall@12 at comparable cost, structure is not
  buying retrieval quality on this data. Report it (W3).
- If **B ≈ C0**, a free pseudo-ToC is as good as our free real ToC, and the contribution has to
  come from cost, speed or coverage rather than accuracy.
- If **C > B**, the intrinsic layer must show *why* — better structure, not a luckier match.
- **Per-language results are always reported individually.** An aggregate that hides a language at
  zero is the failure the RegCOM paper already had to correct.
- Everything is labelled seen-document/unseen-query: train and test share all 62 documents.

## 7. Reported as N/A, never 0.0

- `page_label_acc` in the intrinsic leg — gold carries printed labels, PageIndex emits physical
  indices; they are different quantities.
- ToC-page localization from a tree — a node's start page is a body page, not the page the ToC is
  printed on. It cannot be derived and is not reported.

## 8. Gates passed before the unattended run

| gate | result |
|---|---|
| S0 replay of the six pinned runs | **PASS** — pooled macro-F1 0.3051, 62 docs, 445 records |
| S1 artifact shim accepted by `export_task1_baseline_summary.py` | **PASS** — bit-identical macro-F1 |
| S2 network kill-switch | **PASS** — `URLError [Errno 101]` inside the wrapper, 200 outside |
| S4 `use_embedded_toc` switch is not inert | **PASS** — `toc_source` changes |
| S5 Thai repair | **PASS** — 163,013 defects → 1 (known out-of-scope residual, §9) |
| S7 candidate hit rate strictly in (0,1) | **PASS** |
| S8 off-by-one probe | **PASS after a fix** — see Addendum 1 |

## 9. Addendum 1 — deviations and fixes recorded during the gate phase

1. **Base-index fix (found by S8).** `ToCEntry.pdf_page_start` is 0-based physical; RegCOM gold is
   1-based physical. The adapter now adds 1. Evidence: on 946 stored entries the title is present
   on page `start+1` in 414 cases against `start` in 26. The incumbent pipeline consumes the same
   field as if it were 1-based, but expands a section to up to 12 pages, which masks the shift —
   on its published artifacts, shifting its candidate pages by +1 moves the candidate hit rate
   only 0.500 → 0.506, in opposite directions per language. **This is a conversion the narrow
   per-entry index here needs, not a defect in the published numbers.**
2. **`route_then_read` added after the first lexical run.** The title-only design gave arm A full
   page text and the ToC arms five-word titles, which measures unit length as much as structure
   quality. Both modes are now run and both are reported; the title-only numbers are not discarded.
3. **Thai repair residual.** One defect survives: `cpall` p.301 `น้้ำำตาล` doubles SARA AM (U+0E33),
   a spacing vowel the ratified character class deliberately excludes. Widening the class would be
   an un-registered amendment, so it is recorded, not fixed.
4. **PageIndex crashes on Thai.** `page_index_flash` raises
   `TypeError: bidirectional() argument must be a unicode character, not str` on 8 of 62 documents
   (7 of 11 Thai, 1 English) because the char-merging step hands a Thai base plus its combining
   marks to `unicodedata.bidirectional`. Both the unpatched crash rate **and** the results under a
   disclosed one-line guard (use the first codepoint) are reported; the guard's firing count is
   recorded per document.
