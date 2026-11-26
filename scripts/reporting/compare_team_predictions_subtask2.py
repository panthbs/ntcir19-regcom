#!/usr/bin/env python3
"""Cross-team Subtask 2 prediction comparison (E7 review phase).

Joins our stored Subtask 2 run predictions with the released predictions of the
other two NTCIR-19 RegCom teams and reports agreement / error-overlap statistics.

Sources (all already on disk; no model calls):
  - Ours:   data/runs/regcom/task1/<run_id>/results.json  (per-record traces)
  - IMNTPU: <--imntpu-dir>/outputs/*/predictions_*.csv  (793 non-Chinese rows per system)
  - Cierpa: <--cierpa-results-dir>/{lang}_test_submission.json
            (982 rows, subtask2_prediction field; gold in `label`)

The other teams' prediction packages are NOT redistributed in this repository; they were
shared among task participants for the review phase. Point the two arguments at your own
copies. The released report (data/derived/regcom/task1/reports/) omits their per-record
predictions and keeps only the aggregate statistics the paper prints.

Join key: (language, doc stem, metric code, normalized page). Keys that are
non-unique on either side of a pair are dropped and counted, so every reported
number comes from unambiguous 1:1 matches.

Output: data/derived/regcom/task1/reports/team_prediction_comparison_subtask2.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "data/runs/regcom/task1"
OUT_PATH = REPO_ROOT / "data/derived/regcom/task1/reports/team_prediction_comparison_subtask2.json"

# Paper-run IDs (traced from paper/tables/paper_metrics.json)
OUR_RUNS = {
    "cscu_text_only": "task1_subtask2_20260621T171747Z",
    "cscu_text_plus_image": "task1_subtask2_20260621T195958Z",
}
# Pre-registered few-shot runs (PREREG_fewshot_v1.md). Opt-in via --include-fewshot:
# these are NOT part of the submitted system, so they must never silently enter
# the report the paper's cross-team section reads.
FEWSHOT_RUNS = {
    "cscu_text_only_fewshot": "task1_subtask2_20260823T232605Z",
    "cscu_text_plus_image_fewshot": "task1_subtask2_20260823T235405Z",
}
FEWSHOT_OUT_PATH = OUT_PATH.with_name("team_prediction_comparison_subtask2_fewshot.json")
IMNTPU_DIR: Path  # set from --imntpu-dir in main()
IMNTPU_SYSTEM_FILES = {
    "imntpu_gemini25pro_rag": "outputs/gemini_25_pro_rag_top3_no_zh/predictions_793_gemini_25_pro_no_zh.csv",
    "imntpu_glm52_rag": "outputs/glm5_2_rag_top3_no_zh/predictions_793_no_zh_combined.csv",
    "imntpu_minilm_logreg": "outputs/minilm_logreg_baseline_no_zh/predictions_793_minilm_no_zh_793.csv",
}
CIERPA_RESULTS_DIR: Path  # set from --cierpa-results-dir in main()
LANGS = ["english", "chinese", "french", "japanese", "korean", "thai"]
LABELS = ["yes", "yes but not complete", "no"]
TISCO_CID = "tisco"  # excluded from our paper evaluation (source-alignment anomaly)


def norm_label(s: str) -> str | None:
    if s is None:
        return None
    t = re.sub(r"\s+", " ", str(s)).strip().lower()
    if t in {"yes but not complete", "ybn", "ybnc"}:
        return "yes but not complete"
    if t in {"yes", "no"}:
        return t
    return None


def norm_page(p) -> str:
    t = str(p).strip()
    try:
        return str(int(float(t)))
    except ValueError:
        return t


def norm_stem(s: str) -> str:
    t = str(s).strip().lower()
    if t.endswith(".pdf"):
        t = t[:-4]
    return t


def norm_sid(s) -> str:
    """Official `sid` semantics vary by language (numeric for Chinese, metric
    description text for Korean, SASB code elsewhere) but are consistent across
    all three teams' files — normalize whitespace/case only."""
    t = re.sub(r"\s+", " ", str(s)).strip().lower()
    try:
        return str(int(float(t)))
    except ValueError:
        return t


def key_of(lang, cid, sid, page):
    return (lang.strip().lower(), norm_stem(cid), norm_sid(sid), norm_page(page))


def load_ours(run_id: str):
    data = json.load(open(RUNS_DIR / run_id / "results.json"))
    recs = data["records"] if isinstance(data, dict) else data
    out = {}
    for r in recs:
        k = key_of(r["language"], r["cid"], r["sid"], r["page"])
        out.setdefault(k, []).append(
            {"pred": norm_label(r["predicted_label"]), "gold": norm_label(r["label"]), "cid": r["cid"]}
        )
    return out


def load_imntpu(path: Path):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k = key_of(row["lang"], row["cid"], row["sid"], row["page"])
            out.setdefault(k, []).append({"pred": norm_label(row["pred_label"]), "gold": None})
    return out


def load_cierpa():
    """Cierpa preserves each language's raw schema but appends normalized
    lowercase `cid`/`sid`-or-`code`/`page` fields consistent with the official
    ids (e.g. Japanese raw `Page` is the printed number; lowercase `page` is the
    physical one). Always prefer the lowercase fields."""
    out = {}
    for lang in LANGS:
        p = CIERPA_RESULTS_DIR / f"{lang}_test_submission.json"
        if not p.exists():
            continue
        for rec in json.load(open(p)):
            cid = rec.get("cid") or rec.get("symbol")
            sid = rec.get("sid") or rec.get("code") or rec.get("Code")
            page = rec.get("page") or rec.get("file_page_number") or rec.get("Page")
            if cid is None or sid is None or page is None:
                continue
            k = key_of(lang, cid, sid, page)
            out.setdefault(k, []).append(
                {
                    "pred": norm_label(rec.get("subtask2_prediction")),
                    "gold": norm_label(rec.get("label")),
                }
            )
    return out


def unique_only(keymap):
    return {k: v[0] for k, v in keymap.items() if len(v) == 1}


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in LABELS)
    return (po - pe) / (1 - pe) if pe < 1 else None


def mcnemar_binom_p(b: int, c: int):
    """Two-sided exact binomial test on discordant pairs (A-only-correct vs B-only-correct)."""
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * cdf)


def compare(a_map, b_map, name_a, name_b, gold_map, exclude_tisco=True):
    keys = sorted(set(a_map) & set(b_map) & set(gold_map))
    if exclude_tisco:
        keys = [k for k in keys if TISCO_CID not in k[1]]
    pairs, per_lang = [], defaultdict(list)
    cont = Counter()  # both_correct / a_only / b_only / both_wrong
    both_wrong_agree = 0
    for k in keys:
        pa, pb, g = a_map[k]["pred"], b_map[k]["pred"], gold_map[k]
        if pa is None or pb is None or g is None:
            continue
        pairs.append((pa, pb))
        per_lang[k[0]].append((pa, pb, g))
        ca, cb = pa == g, pb == g
        cont["both_correct" if ca and cb else "a_only_correct" if ca else "b_only_correct" if cb else "both_wrong"] += 1
        if not ca and not cb and pa == pb:
            both_wrong_agree += 1
    n = len(pairs)
    res = {
        "system_a": name_a,
        "system_b": name_b,
        "n_joined": n,
        "agreement_rate": round(sum(1 for a, b in pairs if a == b) / n, 4) if n else None,
        "cohens_kappa": round(kappa(pairs), 4) if n else None,
        "accuracy_a": round((cont["both_correct"] + cont["a_only_correct"]) / n, 4) if n else None,
        "accuracy_b": round((cont["both_correct"] + cont["b_only_correct"]) / n, 4) if n else None,
        "contingency_vs_gold": dict(cont),
        "both_wrong_same_prediction": both_wrong_agree,
        "mcnemar_exact_p": mcnemar_binom_p(cont["a_only_correct"], cont["b_only_correct"]),
        "per_language": {},
    }
    for lang, rows in sorted(per_lang.items()):
        m = len(rows)
        res["per_language"][lang] = {
            "n": m,
            "agreement": round(sum(1 for a, b, _ in rows if a == b) / m, 4),
            "acc_a": round(sum(1 for a, _, g in rows if a == g) / m, 4),
            "acc_b": round(sum(1 for _, b, g in rows if b == g) / m, 4),
        }
    return res


def macro_f1(pairs):
    """Macro F1 over the three labels from (gold, pred) pairs."""
    total = 0.0
    for label in LABELS:
        tp = sum(1 for g, p in pairs if g == label and p == label)
        fp = sum(1 for g, p in pairs if g != label and p == label)
        fn = sum(1 for g, p in pairs if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        total += 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return 100 * total / len(LABELS)


def combination_rows(systems, tri, common, gold, fallback_system, extra_singles=()):
    """Combination views over the three-way common subset.

    Answers the question the pairwise table raises but cannot settle: if the
    systems make complementary errors, does combining them actually help?

    Tie rule, fixed in advance: with three systems and three labels a tie means
    all three disagree, and the tie is broken by ``fallback_system`` -- a rule a
    deployed system could actually follow, unlike an oracle.

    ``extra_singles`` scores further systems of ours on the very same subset --
    read-only extras, so the panel the paper renders (COMBINATION_ORDER in
    export_cross_team_table.py, which selects by name) cannot move. A system
    that does not cover every key is skipped rather than scored on fewer
    records, which would make its row incomparable with the rest.
    """
    keys = sorted(common)
    rows = []

    scored = list(tri) + [n for n in extra_singles
                          if n in systems and all(k in systems[n] for k in keys)]
    for name in scored:
        pairs = [(gold[k], systems[name][k]["pred"]) for k in keys]
        rows.append({
            "system": name,
            "kind": "single",
            "n": len(keys),
            "macro_f1": macro_f1(pairs),
            "accuracy": 100 * sum(1 for g, p in pairs if g == p) / len(keys),
        })

    vote_pairs = []
    ties = 0
    for k in keys:
        votes = Counter(systems[s][k]["pred"] for s in tri)
        top = votes.most_common()
        if len(top) > 1 and top[0][1] == top[1][1]:
            ties += 1
            pred = systems[fallback_system][k]["pred"]
        else:
            pred = top[0][0]
        vote_pairs.append((gold[k], pred))
    rows.append({
        "system": "majority_vote_of_three",
        "kind": "combination",
        "n": len(keys),
        "macro_f1": macro_f1(vote_pairs),
        "accuracy": 100 * sum(1 for g, p in vote_pairs if g == p) / len(keys),
        "ties_broken_by_fallback": ties,
        "fallback_system": fallback_system,
    })

    oracle_correct = sum(1 for k in keys if any(systems[s][k]["pred"] == gold[k] for s in tri))
    rows.append({
        "system": "oracle_any_correct",
        "kind": "upper_bound",
        "n": len(keys),
        "macro_f1": None,  # undefined: the oracle picks per record, not by a rule
        "accuracy": 100 * oracle_correct / len(keys),
    })
    return rows


def main():
    ap = argparse.ArgumentParser(description="Cross-team Subtask 2 prediction comparison.")
    ap.add_argument("--include-fewshot", action="store_true",
                    help="also score the pre-registered few-shot runs against the other "
                         "teams (writes to a separate report; the submitted-system "
                         "numbers the paper cites are unaffected)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output path (default: the submitted-system report, or the "
                         "few-shot report when --include-fewshot is given)")
    ap.add_argument("--imntpu-dir", type=Path, required=True,
                    help="IMNTPU's Subtask 2 package (contains outputs/); not redistributed here")
    ap.add_argument("--cierpa-results-dir", type=Path, required=True,
                    help="Cierpa's Results/ directory ({lang}_test_submission.json); not redistributed here")
    ap.add_argument("--examples", type=int, default=0,
                    help="list this many all-three-wrong records with every team's label (default 0: "
                         "per-record predictions of other teams must not be published)")
    args = ap.parse_args()
    global IMNTPU_DIR, CIERPA_RESULTS_DIR
    IMNTPU_DIR, CIERPA_RESULTS_DIR = args.imntpu_dir, args.cierpa_results_dir
    IMNTPU_SYSTEMS = {name: IMNTPU_DIR / rel for name, rel in IMNTPU_SYSTEM_FILES.items()}

    our_runs = dict(OUR_RUNS)
    if args.include_fewshot:
        missing = [f"{name} -> {rid}" for name, rid in FEWSHOT_RUNS.items()
                   if not (RUNS_DIR / rid / "results.json").exists()]
        if missing:
            sys.exit("--include-fewshot: run artifacts are not on this machine:\n  "
                     + "\n  ".join(missing)
                     + f"\nExpected under {RUNS_DIR}. data/runs/ is gitignored, so copy "
                       "results.json from the machine that ran them.")
        our_runs.update(FEWSHOT_RUNS)
    out_path = args.out or (FEWSHOT_OUT_PATH if args.include_fewshot else OUT_PATH)

    ours = {name: unique_only(load_ours(run_id)) for name, run_id in our_runs.items()}
    imntpu = {name: unique_only(load_imntpu(p)) for name, p in IMNTPU_SYSTEMS.items()}
    cierpa = unique_only(load_cierpa())

    # Gold reference from our run traces; cross-check against Cierpa's gold field.
    gold = {k: v["gold"] for k, v in ours["cscu_text_plus_image"].items() if v["gold"]}
    gold_mismatch = sum(
        1 for k, v in cierpa.items() if k in gold and v["gold"] is not None and v["gold"] != gold[k]
    )

    systems = {**ours, "cierpa_subtask2": {k: {"pred": v["pred"]} for k, v in cierpa.items()}, **imntpu}
    dropped = {
        "ours_nonunique_keys": len(load_ours(OUR_RUNS["cscu_text_plus_image"])) - len(ours["cscu_text_plus_image"]),
        "cierpa_nonunique_keys": len(load_cierpa()) - len(cierpa),
    }

    pairings = [
        ("cscu_text_plus_image", "cierpa_subtask2"),
        ("cscu_text_plus_image", "imntpu_gemini25pro_rag"),
        ("cscu_text_only", "imntpu_gemini25pro_rag"),
        ("cierpa_subtask2", "imntpu_gemini25pro_rag"),
        ("cscu_text_plus_image", "imntpu_glm52_rag"),
        ("cscu_text_plus_image", "imntpu_minilm_logreg"),
    ]
    if args.include_fewshot:
        # Same joined subset as the rows above, so the few-shot system is read
        # against the other teams on exactly the ground the submitted one was.
        pairings += [
            ("cscu_text_plus_image_fewshot", "imntpu_gemini25pro_rag"),
            ("cscu_text_only_fewshot", "imntpu_gemini25pro_rag"),
            ("cscu_text_plus_image_fewshot", "cierpa_subtask2"),
            # paired within our own system: what few-shot bought on this subset
            ("cscu_text_plus_image_fewshot", "cscu_text_plus_image"),
            ("cscu_text_only_fewshot", "cscu_text_only"),
        ]
    comparisons = [compare(systems[a], systems[b], a, b, gold) for a, b in pairings]

    # Three-way hard core on the common non-Chinese subset
    tri = ["cscu_text_plus_image", "cierpa_subtask2", "imntpu_gemini25pro_rag"]
    # Our other configurations, scored on that same subset so a slide or a
    # reviewer can read every one of our systems against the other teams in the
    # paper's primary metric, not just in accuracy.
    extra_singles = ["cscu_text_only"] + ([n for n in FEWSHOT_RUNS] if args.include_fewshot else [])
    common = set(gold)
    for s in tri:
        common &= set(systems[s])
    common = {k for k in common if TISCO_CID not in k[1] and all(systems[s][k]["pred"] for s in tri)}
    all_wrong = [k for k in common if all(systems[s][k]["pred"] != gold[k] for s in tri)]
    all_right = [k for k in common if all(systems[s][k]["pred"] == gold[k] for s in tri)]
    hard_by_gold = Counter(gold[k] for k in all_wrong)
    hard_by_lang = Counter(k[0] for k in all_wrong)

    report = {
        "provenance": {
            "script": "scripts/reporting/compare_team_predictions_subtask2.py",
            "our_runs": our_runs,
            "imntpu_package": "caller-supplied (--imntpu-dir); not redistributed",
            "cierpa_package": "caller-supplied (--cierpa-results-dir); not redistributed",
            "join_key": "(language, pdf stem, metric code, normalized page); non-unique keys dropped",
            "tisco_excluded": True,
            "gold_source": "our run traces; cross-checked against Cierpa label field",
            "gold_mismatches_vs_cierpa": gold_mismatch,
            "dropped_nonunique": dropped,
        },
        "pairwise": comparisons,
        "combination": combination_rows(systems, tri, common, gold, "cscu_text_plus_image",
                                        extra_singles=extra_singles),
        "three_way_common_subset": {
            "systems": tri,
            "n_common": len(common),
            "all_three_correct": len(all_right),
            "all_three_wrong": len(all_wrong),
            "all_wrong_by_gold_label": dict(hard_by_gold),
            "all_wrong_by_language": dict(hard_by_lang),
            "all_wrong_examples": [
                {"language": k[0], "doc": k[1], "code": k[2], "page": k[3], "gold": gold[k],
                 "preds": {s: systems[s][k]["pred"] for s in tri}}
                for k in sorted(all_wrong)[:args.examples]
            ],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(out_path, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {out_path}")
    for c in comparisons:
        print(f"{c['system_a']} vs {c['system_b']}: n={c['n_joined']} agree={c['agreement_rate']} "
              f"kappa={c['cohens_kappa']} accA={c['accuracy_a']} accB={c['accuracy_b']} "
              f"p={c['mcnemar_exact_p'] if c['mcnemar_exact_p'] is None else round(c['mcnemar_exact_p'],4)}")
    for row in report["combination"]:
        macro = "--" if row["macro_f1"] is None else f"{row['macro_f1']:.1f}"
        print(f"{row['system']:26s} kind={row['kind']:12s} n={row['n']} macroF1={macro} acc={row['accuracy']:.1f}")
    t = report["three_way_common_subset"]
    print(f"three-way common n={t['n_common']} all-correct={t['all_three_correct']} all-wrong={t['all_three_wrong']}")


if __name__ == "__main__":
    sys.exit(main())
