# Pre-registrations

Analysis plans committed **before** the runs they govern. They are published so the paper's
claims can be checked against what was actually fixed in advance — including where we deviated.

Each file is the registered text **verbatim**; the only addition is a dated publication note at
the top. Nothing in the registered body has been edited after the fact.

| File | Registered | Governs | Outcome |
|---|---|---|---|
| [`ladder_pilot_v1.md`](ladder_pilot_v1.md) | 2026-08-30 | RQ1 — does a real table of contents make a better retrieval index than ignoring structure? Arms pinned by run identifier, no per-document selection, fallback rule fixed in advance. | Registered headline was candidate recall at a budget of 12 (59.0 / 42.8 / 38.9). The paper reports the conventional cutoffs *k* ∈ {1, 5, 10} as a post-hoc substitution over the same stored lists. Three of five registered structure sources are reported. |
| [`fewshot_verifier_v1.md`](fewshot_verifier_v1.md) | 2026-08-24 | RQ3 — do few-shot exemplars help the Subtask 2 verifier on top of richer page evidence? Pilot gate, sample, seed and stopping rule fixed before any model call. | **Gate passed for text-only, failed for text-plus-image** (−5.1 against a −5.0 floor, on 119 records). Both full configurations were run anyway; the deviation and its reasoning are recorded in Addendum 1 of the file rather than silently resolved. |

## Where these are cited

- Footnote 3 of the paper → `preregistrations/ladder_pilot_v1.md`
- Footnote 4 of the paper → `preregistrations/fewshot_verifier_v1.md`

## A note on the few-shot deviation

The text-plus-image pilot missed its pre-registered floor by 0.1 points on a 119-record sample
and, under the rule as written, should have stopped there. It did not: both full configurations
were run and both are reported. Amending the floor after seeing the result would have been
tuning a criterion against the result it governs, so the floor was left alone and the departure
was written down instead. That is the honest reading, and it is why this file is published.
