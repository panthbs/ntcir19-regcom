#!/usr/bin/env python3
"""Build 5a hierarchy gold artifacts from RegCom4a reviewed visible ToC rows.

5a is the hierarchy-building/export stage. It consumes the reviewed flat 4a ToC
rows and derives explicit parent-child links using the agreed rule:

- level == 1   -> parent is document root
- level == L>1 -> parent is nearest previous row in the same document with
                  level == L - 1

The script validates the freeze contract before writing hierarchy artifacts.
By default, blocking validation issues stop the export. Use --allow-blocking to
write artifacts for debugging only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

_BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[1]

if str(_BOOTSTRAP_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_REPO_ROOT))


from config.settings import settings


REPO_ROOT = settings.repo_root
TASK1_DIR = settings.regcom_task1_legacy_dir
RAW_PDFS_ROOT = settings.pdf_dir
DEFAULT_MANIFEST = TASK1_DIR / "financial_2568_train_manifest.json"
DEFAULT_GOLD = TASK1_DIR / "toc_entry_extraction_4a/review/4a_reviewed_visible_gold.csv"
DEFAULT_REVIEW_LOG = TASK1_DIR / "toc_entry_extraction_4a/review/4a_page_visual_review_log.csv"
DEFAULT_OUT = TASK1_DIR / "toc_hierarchy_5a"
DEFAULT_GT_DOC_ROOT = settings.ground_truth_dir / "documents"

PARENT_DERIVATION_RULE = "level=1 attaches to DOCROOT; level=L>1 attaches to nearest previous row in same doc with level=L-1."

NODE_COLUMNS = [
    "doc_id",
    "toc_page_pdf",
    "entry_id",
    "node_id",
    "parent_entry_id",
    "parent_node_id",
    "depth_from_root",
    "preorder_index",
    "level",
    "sibling_index",
    "section_number",
    "title",
    "page_label",
    "page_number",
    "is_group_header",
    "parse_status",
    "source_method",
    "confidence",
    "section_number_bbox",
    "title_bbox",
    "page_label_bbox",
    "page_number_bbox",
    "raw_cache_path",
    "notes",
    "gold_source",
]

EDGE_COLUMNS = [
    "doc_id",
    "parent_node_id",
    "parent_entry_id",
    "child_node_id",
    "child_entry_id",
    "child_level",
    "edge_type",
]

ISSUE_COLUMNS = [
    "severity",
    "code",
    "doc_id",
    "toc_page_pdf",
    "entry_id",
    "message",
]

BLOCKING_SEVERITIES = {"error"}


@dataclass(frozen=True)
class Issue:
    severity: str
    code: str
    doc_id: str = ""
    toc_page_pdf: str = ""
    entry_id: str = ""
    message: str = ""

    def as_row(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "code": self.code,
            "doc_id": self.doc_id,
            "toc_page_pdf": self.toc_page_pdf,
            "entry_id": self.entry_id,
            "message": self.message,
        }


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def parse_int(value: Any) -> int | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def natural_key(value: Any) -> tuple[Any, ...]:
    text = str(value or "")
    parts = re.split(r"(\d+)", text)
    key: list[Any] = []
    for part in parts:
        key.append(int(part) if part.isdigit() else part)
    return tuple(key)


def row_sort_key(row: dict[str, str]) -> tuple[Any, ...]:
    return (
        parse_int(row.get("toc_page_pdf")) if parse_int(row.get("toc_page_pdf")) is not None else 10**9,
        natural_key(row.get("entry_id")),
    )


def load_manifest_records(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [item for item in data if item.get("cid")]


def load_manifest_cids(path: Path) -> list[str]:
    return [item["cid"] for item in load_manifest_records(path)]


def repo_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def pdf_ground_truth_path(pdf_path: Path, gt_doc_root: Path) -> Path:
    rel_pdf = pdf_path.resolve().relative_to(RAW_PDFS_ROOT.resolve())
    return gt_doc_root / rel_pdf.with_suffix(".json")


def latest_review_status(log_rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    latest: dict[tuple[str, str], dict[str, str]] = {}
    for row in log_rows:
        key = (row.get("doc_id", ""), row.get("toc_page_pdf", ""))
        if not key[0] or not key[1]:
            continue
        latest[key] = row
    return latest


def validate_rows(
    rows_by_doc: dict[str, list[dict[str, str]]],
    manifest_cids: list[str],
    review_status: dict[tuple[str, str], dict[str, str]],
) -> list[Issue]:
    issues: list[Issue] = []
    manifest_set = set(manifest_cids)

    missing_docs = [cid for cid in manifest_cids if cid not in rows_by_doc]
    for doc_id in missing_docs:
        issues.append(Issue("error", "missing_doc_rows", doc_id=doc_id, message="No 4a reviewed rows found for manifest doc."))

    for doc_id, rows in rows_by_doc.items():
        if doc_id not in manifest_set:
            issues.append(Issue("warning", "non_manifest_doc", doc_id=doc_id, message="Row doc_id is not in the selected manifest."))
            continue

        seen_entry_ids: set[str] = set()
        stack_by_level: dict[int, dict[str, str]] = {}
        last_level = 0

        pages = sorted({str(r.get("toc_page_pdf", "")).strip() for r in rows if str(r.get("toc_page_pdf", "")).strip()}, key=natural_key)
        for page in pages:
            latest = review_status.get((doc_id, page))
            if not latest:
                issues.append(Issue("error", "missing_review_status", doc_id=doc_id, toc_page_pdf=page, message="No review log status for this ToC page."))
            elif latest.get("status") != "ok":
                issues.append(
                    Issue(
                        "error",
                        "non_ok_review_status",
                        doc_id=doc_id,
                        toc_page_pdf=page,
                        message=f"Latest review status is {latest.get('status')!r}, expected 'ok'.",
                    )
                )

        for idx, row in enumerate(rows):
            doc = row.get("doc_id", "")
            page = row.get("toc_page_pdf", "")
            entry = row.get("entry_id", "")
            title = str(row.get("title", "")).strip()
            parse_status = str(row.get("parse_status", "")).strip()
            level = parse_int(row.get("level"))

            if not entry:
                issues.append(Issue("error", "missing_entry_id", doc, page, entry, "Missing entry_id."))
            elif entry in seen_entry_ids:
                issues.append(Issue("error", "duplicate_entry_id", doc, page, entry, "Duplicate entry_id within document."))
            seen_entry_ids.add(entry)

            if not title:
                issues.append(Issue("error", "missing_title", doc, page, entry, "Missing title."))
            if parse_status and parse_status != "ok":
                issues.append(Issue("error", "non_ok_parse_status", doc, page, entry, f"parse_status is {parse_status!r}."))
            if level is None or level < 1:
                issues.append(Issue("error", "invalid_level", doc, page, entry, f"Invalid level {row.get('level')!r}."))
                continue
            if idx == 0 and level != 1:
                issues.append(Issue("error", "first_row_not_root", doc, page, entry, f"First row level is {level}, expected 1."))
            if level > last_level + 1 and last_level != 0:
                issues.append(Issue("error", "level_jump", doc, page, entry, f"Level jumps from {last_level} to {level}."))
            if level > 1 and (level - 1) not in stack_by_level:
                issues.append(Issue("error", "missing_parent_level", doc, page, entry, f"No previous row with level {level - 1}."))

            for old_level in list(stack_by_level):
                if old_level >= level:
                    del stack_by_level[old_level]
            stack_by_level[level] = row
            last_level = level

    return issues


def build_hierarchy(rows_by_doc: dict[str, list[dict[str, str]]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    trees: dict[str, Any] = {}

    for doc_id, rows in rows_by_doc.items():
        root_id = f"DOCROOT:{doc_id}"
        by_node_id: dict[str, dict[str, Any]] = {
            root_id: {
                "node_id": root_id,
                "entry_id": None,
                "title": "Document",
                "level": 0,
                "children": [],
            }
        }
        stack_by_level: dict[int, dict[str, Any]] = {}
        child_counts: defaultdict[str, int] = defaultdict(int)

        for preorder_index, row in enumerate(rows, start=1):
            level = parse_int(row.get("level")) or 1
            node_id = f"{doc_id}::{row.get('entry_id', '')}"
            if level == 1:
                parent_entry_id = ""
                parent_node_id = root_id
            else:
                parent_row = stack_by_level[level - 1]
                parent_entry_id = parent_row["entry_id"]
                parent_node_id = parent_row["node_id"]

            child_counts[parent_node_id] += 1
            node = {**row}
            node.update(
                {
                    "node_id": node_id,
                    "parent_entry_id": parent_entry_id,
                    "parent_node_id": parent_node_id,
                    "depth_from_root": level,
                    "preorder_index": preorder_index,
                    "level": level,
                    "sibling_index": child_counts[parent_node_id],
                }
            )
            nodes.append(node)
            edges.append(
                {
                    "doc_id": doc_id,
                    "parent_node_id": parent_node_id,
                    "parent_entry_id": parent_entry_id,
                    "child_node_id": node_id,
                    "child_entry_id": row.get("entry_id", ""),
                    "child_level": level,
                    "edge_type": "root_child" if level == 1 else "toc_child",
                }
            )

            tree_node = {
                "node_id": node_id,
                "entry_id": row.get("entry_id", ""),
                "title": row.get("title", ""),
                "section_number": row.get("section_number", ""),
                "page_label": row.get("page_label", ""),
                "page_number": row.get("page_number", ""),
                "toc_page_pdf": row.get("toc_page_pdf", ""),
                "level": level,
                "children": [],
            }
            by_node_id[node_id] = tree_node
            by_node_id[parent_node_id]["children"].append(tree_node)

            for old_level in list(stack_by_level):
                if old_level >= level:
                    del stack_by_level[old_level]
            stack_by_level[level] = {"entry_id": row.get("entry_id", ""), "node_id": node_id}

        trees[doc_id] = by_node_id[root_id]

    return nodes, edges, trees


def write_document_ground_truth(
    *,
    gt_doc_root: Path,
    manifest_records: list[dict[str, Any]],
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    trees: dict[str, Any],
    issues: list[Issue],
    generated_at: str,
    inputs: dict[str, str],
    input_sha256: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gt_doc_root.mkdir(parents=True, exist_ok=True)
    nodes_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    edges_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    issues_by_doc: dict[str, list[dict[str, str]]] = defaultdict(list)

    for node in nodes:
        nodes_by_doc[str(node.get("doc_id", ""))].append(node)
    for edge in edges:
        edges_by_doc[str(edge.get("doc_id", ""))].append(edge)
    for issue in issues:
        if issue.doc_id:
            issues_by_doc[issue.doc_id].append(issue.as_row())

    coverage_rows: list[dict[str, Any]] = []
    manifest_docs: list[dict[str, Any]] = []
    commit = git_commit()

    for record in manifest_records:
        doc_id = record["cid"]
        pdf_path = Path(record["pdf_path"])
        gt_path = pdf_ground_truth_path(pdf_path, gt_doc_root)
        doc_nodes = sorted(nodes_by_doc.get(doc_id, []), key=lambda row: int(row.get("preorder_index") or 0))
        doc_edges = edges_by_doc.get(doc_id, [])
        doc_issues = issues_by_doc.get(doc_id, [])
        status = "ok" if doc_nodes and not doc_issues else "has_issues" if doc_issues else "missing_rows"

        gt_path.parent.mkdir(parents=True, exist_ok=True)
        doc_json = {
            "schema_version": "document_ground_truth.v1",
            "doc_id": doc_id,
            "source_pdf": repo_relative(pdf_path),
            "source_pdf_sha256": file_sha256(pdf_path) if pdf_path.exists() else None,
            "ground_truth_json": repo_relative(gt_path),
            "document_metadata": {k: v for k, v in record.items() if k not in {"cid", "pdf_path"}},
            "toc": {
                "schema_version": "5a.v1",
                "stage": "5a_toc_hierarchy_gold",
                "parent_derivation_rule": PARENT_DERIVATION_RULE,
                "entries": doc_nodes,
                "edges": doc_edges,
                "tree": trees.get(doc_id),
            },
            "provenance": {
                "generated_at": generated_at,
                "git_commit": commit,
                "producer": repo_relative(Path(__file__)),
                "inputs": inputs,
                "input_sha256": input_sha256,
            },
            "validation": {
                "status": status,
                "issues": doc_issues,
            },
        }
        gt_path.write_text(json.dumps(doc_json, ensure_ascii=False, indent=2), encoding="utf-8")

        coverage_row = {
            "doc_id": doc_id,
            "source_pdf": repo_relative(pdf_path),
            "ground_truth_json": repo_relative(gt_path),
            "status": status,
            "node_count": len(doc_nodes),
            "edge_count": len(doc_edges),
            "issue_count": len(doc_issues),
            "generated_at": generated_at,
        }
        coverage_rows.append(coverage_row)
        manifest_docs.append(coverage_row)

    index = {
        "schema_version": "ground_truth_documents_manifest.v1",
        "stage": "5a_toc_hierarchy_gold",
        "generated_at": generated_at,
        "git_commit": commit,
        "document_count": len(manifest_docs),
        "node_count": sum(int(row["node_count"]) for row in coverage_rows),
        "edge_count": sum(int(row["edge_count"]) for row in coverage_rows),
        "documents": manifest_docs,
    }
    (gt_doc_root / "manifest.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(
        gt_doc_root / "coverage.csv",
        coverage_rows,
        ["doc_id", "source_pdf", "ground_truth_json", "status", "node_count", "edge_count", "issue_count", "generated_at"],
    )
    return coverage_rows, index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--gold-csv", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--review-log", type=Path, default=DEFAULT_REVIEW_LOG)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--gt-doc-root", type=Path, default=DEFAULT_GT_DOC_ROOT)
    parser.add_argument("--allow-blocking", action="store_true", help="Write hierarchy artifacts even when validation has blocking issues.")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_records = load_manifest_records(args.manifest)
    manifest_cids = [item["cid"] for item in manifest_records]
    manifest_order = {cid: i for i, cid in enumerate(manifest_cids)}

    all_gold_rows = read_csv(args.gold_csv)
    rows = [r for r in all_gold_rows if r.get("doc_id") in manifest_order]
    rows.sort(key=lambda r: (manifest_order.get(r.get("doc_id", ""), 10**9), row_sort_key(r)))

    rows_by_doc: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        rows_by_doc[row.get("doc_id", "")].append(row)

    review_rows = read_csv(args.review_log)
    review_status = latest_review_status(review_rows)
    issues = validate_rows(rows_by_doc, manifest_cids, review_status)
    blocking = [issue for issue in issues if issue.severity in BLOCKING_SEVERITIES]

    write_csv(out_dir / "5a_validation_report.csv", [i.as_row() for i in issues], ISSUE_COLUMNS)

    generated_at = datetime.now(timezone.utc).isoformat()
    should_export = not blocking or args.allow_blocking
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    trees: dict[str, Any] = {}
    inputs = {
        "manifest": repo_relative(args.manifest),
        "gold_csv": repo_relative(args.gold_csv),
        "review_log": repo_relative(args.review_log),
    }
    input_sha256 = {
        "manifest": file_sha256(args.manifest),
        "gold_csv": file_sha256(args.gold_csv),
        "review_log": file_sha256(args.review_log),
    }
    gt_coverage_rows: list[dict[str, Any]] = []

    if should_export:
        nodes, edges, trees = build_hierarchy(dict(rows_by_doc))
        write_csv(out_dir / "5a_hierarchy_nodes.csv", nodes, NODE_COLUMNS)
        write_csv(out_dir / "5a_hierarchy_edges.csv", edges, EDGE_COLUMNS)
        (out_dir / "5a_hierarchy_trees.json").write_text(
            json.dumps(trees, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        gt_coverage_rows, _ = write_document_ground_truth(
            gt_doc_root=args.gt_doc_root,
            manifest_records=manifest_records,
            nodes=nodes,
            edges=edges,
            trees=trees,
            issues=issues,
            generated_at=generated_at,
            inputs=inputs,
            input_sha256=input_sha256,
        )

    summary = {
        "stage": "5a_toc_hierarchy_gold",
        "schema_version": "5a.v1",
        "generated_at": generated_at,
        "git_commit": git_commit(),
        "strict_export": not args.allow_blocking,
        "export_written": should_export,
        "doc_count_manifest": len(manifest_cids),
        "doc_count_with_rows": len(rows_by_doc),
        "row_count": len(rows),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "issue_count": len(issues),
        "blocking_issue_count": len(blocking),
        "inputs": inputs,
        "input_sha256": input_sha256,
        "outputs": {
            "validation_report": repo_relative(out_dir / "5a_validation_report.csv"),
            "hierarchy_nodes": repo_relative(out_dir / "5a_hierarchy_nodes.csv") if should_export else None,
            "hierarchy_edges": repo_relative(out_dir / "5a_hierarchy_edges.csv") if should_export else None,
            "hierarchy_trees": repo_relative(out_dir / "5a_hierarchy_trees.json") if should_export else None,
            "ground_truth_documents_root": repo_relative(args.gt_doc_root) if should_export else None,
            "ground_truth_documents_manifest": repo_relative(args.gt_doc_root / "manifest.json") if should_export else None,
            "ground_truth_documents_coverage": repo_relative(args.gt_doc_root / "coverage.csv") if should_export else None,
            "ground_truth_document_count": len(gt_coverage_rows),
        },
        "parent_derivation_rule": PARENT_DERIVATION_RULE,
    }
    (out_dir / "5a_run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if blocking and not args.allow_blocking:
        print(f"Blocking validation issues found: {len(blocking)}. See {out_dir / '5a_validation_report.csv'}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
