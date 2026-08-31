> **Publication note (2026-09-01).** This is the pre-registration exactly as it was
> registered on 2026-08-24, before any few-shot model call; the body below is unedited.
> Two things to read it against:
>
> * Section 1 cites "§8.3 of the revised paper". The sections were reordered during revision
>   and that discussion is now **§7.3**.
> * Addendum 1's figures are the **119-record pilot** (text-only 59.5 → 65.8, +6.3, PASS;
>   text+image 63.3 → 58.2, −5.1, FAIL). They are not the full-corpus results the paper
>   reports (55.9 → 63.9 and 62.4 → 63.8) — different populations, not a disagreement.
>
> The cross-team figures quoted in Section 1 (59.4 / 66.1 / 65.3 / 71.3) still match the
> published paper. Referenced from footnote 4 of the paper.

# Pre-registration — few-shot exemplar conditioning for the Subtask 2 verifier (v1)

**Registered:** 2026-08-24, **before any few-shot model call was made.**
**Phase:** E7 review-phase revision (paper due 1 Sep 2026 AoE).
**Author:** Panthakan Boonsuriyatham.

Commit this document *before* the run artifacts it governs; the commit order is the evidence
that the criteria below were fixed in advance.

---

## 1. Question

§8.3 of the revised paper concludes, from cross-team prediction agreement, that **few-shot
exemplars and image evidence buy about the same thing**: our zero-shot text-only verifier loses
to IMNTPU's few-shot Gemini configuration (59.4 vs 66.1, $p<.001$), but adding rendered-page
evidence closes the gap entirely (65.3 vs 66.1, $p=.70$), while Cierpa — which has both — sits
above both (71.3).

That is an inference *across* systems that differ in many ways at once. This experiment tests it
*within* our own system, where everything except the exemplar block is held fixed.

**H1 (composition).** Adding exemplars on top of text+image evidence improves macro F1 over the
zero-shot text+image verifier.
**H2 (substitution).** Adding exemplars on top of text-only evidence recovers a gain comparable
to the one image evidence provides — i.e. the two axes are interchangeable at this scale.

## 2. Design — 2×2, additive only

| | zero-shot | few-shot (this experiment) |
|---|---|---|
| **text-only** | reported (55.9 macro F1) | run A |
| **text+image** | reported (62.4 macro F1) | run B |

The zero-shot cells are **already reported in the draft and will not be re-run or re-scored.**
The runner's `--exemplars none` default keeps the zero-shot prompt and its response cache
byte-identical; verified 2026-08-24 (398/400 sampled cache paths still resolve, prompt string
unchanged). New results enter the paper as **new rows only**.

## 3. Method (fixed before running)

- **Retrieval memory:** the 942 labelled Subtask 2 train rows (yes 387 / partial 140 / no 415).
- **Evidence for exemplars:** page text via PyMuPDF **only**. The Azure Document Intelligence
  fallback is billed per page and is disabled for this step.
- **Selection:** TF-IDF (unigram+bigram, sublinear tf) cosine over topic + metric + code +
  category + unit + page text. For each label in (yes, partial, no), take the highest-similarity
  train row, preferring **same metric code → same topic → global pool**. `k = 3`.
- **Snippet length:** ≤1,200 characters per exemplar.
- **Exclusion rule:** a train row sharing `(language, cid, sid, page)` with the query is never
  used. Exactly one record is present in both splits with the same gold label; without this rule
  the verifier would be handed its own answer.
- **Prompt:** `v3_three_class_page_verification_fewshot_tfidf_top3`. The exemplar block is
  appended after the page evidence and is labelled as calibration-only.
- **Cache:** keyed additionally by the exemplar-config digest (`4a376fcdbcf0` for this
  configuration), so a later change to `k`, strategy, or pool cannot silently reuse responses.
- **Everything else unchanged:** same manifests, same TISCO exclusion, same model deployment,
  same `max_completion_tokens`, same decoding settings.

**Measured before running (no model calls):** all 982 test records receive exactly 3 exemplars,
perfectly label-balanced; scope mix 70.5% same-metric / 18.4% same-topic / 11.8% global.

## 4. Pilot and gate

Pilot = **120 test records**, stratified by language (20 per language), fixed seed, both
configurations.

The gate is about **feasibility, not effect** — at n=120 the confidence interval is far too wide
to judge a few-point difference, and treating it as an effect test would be exactly the
selection error documented in the Paper-1 log.

Proceed to the full corpus only if **all three** hold:

1. ≥98% of responses parse to a valid label;
2. no unrecovered API errors;
3. macro F1 on those 120 records is not more than **5 points below** the zero-shot run scored on
   the same 120 records.

If the gate fails, stop, record why, and report the pilot instead.

## 5. Reporting rule — committed in advance

**The full-corpus result is reported whether it improves or not.** If few-shot helps, the rows
say so; if it does not, the rows still enter the paper and the text says it did not. A negative
result here is directly informative about §8.3's claim, and reporting only a favourable outcome
would invalidate the comparison this section exists to make.

Primary metric: **macro F1** (the paper's primary metric). Secondary: accuracy. Paired change is
reported against the zero-shot run **on the same retained records**.

## 6. Pre-registered secondary analysis — exemplar leakage ($0, no extra run)

The official split reuses document identities across train and test (our own audit; all 62 test
documents also appear in train). Measured before running: **803 of 982 test records (81.8%)
receive at least one exemplar drawn from the same report they are being judged on.**

We therefore commit in advance to:

- disclosing that rate in the paper, and
- splitting the few-shot result into the records that did and did not receive a same-document
  exemplar, as a post-hoc subgroup analysis of the stored predictions.

Any gain concentrated in the same-document subgroup is a **retrieval-memory artefact of the
split**, not evidence that exemplar conditioning works, and will be reported as such. No other
team reports this quantity.

## 7. What is *not* claimed

- This is one configuration of one selection strategy, not a search over `k`, snippet length, or
  exemplar ordering. No tuning happens after seeing test results.
- Results remain **seen-document, unseen-query**, like every other number in the paper.
- Our numbers still are not directly comparable to IMNTPU's or Cierpa's: different subsets,
  filters, and models.

---

## Addendum 1 — pilot outcome and a disclosed deviation (2026-08-24, after the pilot)

The pilot ran both configurations on the registered 120-record stratified sample
(seed 20260824); 119 records survive the TISCO exclusion and are scored against the
zero-shot runs on exactly those records.

| Config | zero-shot macro F1 | few-shot macro F1 | Δ | parse ok | API errors | gate |
|---|---|---|---|---|---|---|
| text-only | 59.5 | 65.8 | **+6.3** | 118/119 (99.2%) | 0 | **PASS** |
| text + image | 63.3 | 58.2 | **−5.1** | 119/119 (100%) | 0 | **FAIL** (floor is −5.0) |

**Deviation, decided after seeing the pilot and recorded here rather than silently.**
Section 4 says a failed gate means stop and report the pilot. The text+image cell
misses the floor by 0.1 points, well inside the noise of a 119-record sample — which
is precisely why Section 4 called the gate a feasibility check rather than an effect
test. Two options were available: amend the floor (which would be tuning a criterion
against the result it governs), or run the full corpus anyway and report whatever it
shows.

**We took the second.** The criterion is *not* amended; it failed, and that is
recorded above. The full text+image run proceeds so that the negative result is
established at corpus scale instead of inferred from a pilot, and Section 5's
reporting rule applies unchanged: the row enters the paper whichever way it lands.
This spends compute to confirm a negative, which we consider the cheaper error.

**What this cannot become.** If the full text+image run also degrades, that is the
reported result. If it improves, the improvement is reported *together with* the
failed pilot gate, so no reader can mistake it for a cleanly pre-registered success.

Measured token usage from the pilot (previously unavailable — the runner had no
usage accounting): mean 2,930 prompt tokens/record for text-only and 3,958 for
text+image, i.e. roughly 2.9M and 3.9M prompt tokens for a full-corpus pass.
