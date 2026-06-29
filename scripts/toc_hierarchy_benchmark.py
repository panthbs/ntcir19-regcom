from __future__ import annotations

import ast
import json
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import pandas as pd

try:
	from dotenv import dotenv_values
except ImportError:
	dotenv_values = None


_BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[1]
_BOOTSTRAP_CORE_SRC = _BOOTSTRAP_REPO_ROOT / "research" / "core" / "src"

if str(_BOOTSTRAP_REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(_BOOTSTRAP_REPO_ROOT))
if str(_BOOTSTRAP_CORE_SRC) not in sys.path:
	sys.path.insert(0, str(_BOOTSTRAP_CORE_SRC))


from config.settings import settings
from lsr.document_loader import load_from_fitz
from lsr.hierarchy.toc_hierarchy_builder import ToCHierarchyBuilder
from lsr.hierarchy.toc_models import ToCEntry, parse_page_label
from lsr.models import DocumentGraph


REPO_ROOT = settings.repo_root
CORE_SRC = settings.core_dir / "src"
TASK1_DIR = settings.regcom_task1_legacy_dir
DEFAULT_MANIFEST_PATH = TASK1_DIR / "financial_2568_train_manifest.json"
DEFAULT_REVIEWED_ROWS_PATH = (
	TASK1_DIR / "toc_entry_extraction_4a" / "review" / "4a_reviewed_visible_gold.csv"
)
DEFAULT_REVIEW_LOG_PATH = (
	TASK1_DIR / "toc_entry_extraction_4a" / "review" / "4a_page_visual_review_log.csv"
)
DEFAULT_OUT_DIR = TASK1_DIR / "toc_hierarchy_5a"
DEFAULT_NODES_PATH = DEFAULT_OUT_DIR / "5a_hierarchy_nodes.csv"
DEFAULT_EDGES_PATH = DEFAULT_OUT_DIR / "5a_hierarchy_edges.csv"
DEFAULT_TREES_PATH = DEFAULT_OUT_DIR / "5a_hierarchy_trees.json"
DEFAULT_VALIDATION_PATH = DEFAULT_OUT_DIR / "5a_validation_report.csv"
DEFAULT_GT_DOC_ROOT = settings.ground_truth_dir / "documents"
DEFAULT_GT_MANIFEST_PATH = DEFAULT_GT_DOC_ROOT / "manifest.json"
DEFAULT_GT_COVERAGE_PATH = DEFAULT_GT_DOC_ROOT / "coverage.csv"
DEFAULT_METHODS = ("numeric_prefix", "indentation", "vlm")
_RUNTIME_ENV_FILES = (
	settings.repo_root / ".env",
	settings.regcom_dir / ".env",
	settings.annotation_dir / ".env",
)
_VLM_ENV_ALIASES = {
	"endpoint": ("AZURE_OPENAI_ENDPOINT", "GPT_54_ENDPOINT", "OPENAI_ENDPOINT"),
	"api_key": ("AZURE_OPENAI_API_KEY", "GPT_54_KEY", "OPENAI_API_KEY"),
	"deployment": ("AZURE_OPENAI_DEPLOYMENT", "GPT_54_DEPLOYMENT", "OPENAI_DEPLOYMENT"),
}
_VLM_FALLBACK_MARKER = "falling back to numeric prefix"


@dataclass(frozen=True)
class BenchmarkBundle:
	manifest_df: pd.DataFrame
	reviewed_rows_df: pd.DataFrame
	review_log_df: pd.DataFrame
	gold_nodes_df: pd.DataFrame
	gold_edges_df: pd.DataFrame
	gold_trees: dict[str, Any]
	validation_df: pd.DataFrame
	gt_manifest: dict[str, Any]
	gt_coverage_df: pd.DataFrame
	pdf_root: Path
	doc_ids: tuple[str, ...]


HierarchyBuildFn = Callable[[list[ToCEntry], list[Any], DocumentGraph], Any]


@dataclass(frozen=True)
class HierarchyMethodSpec:
	name: str
	build: HierarchyBuildFn
	render_images: bool = False
	description: str = ""


MethodLike = str | HierarchyMethodSpec


def _coerce_int(value: Any) -> Optional[int]:
	if value is None or (isinstance(value, float) and pd.isna(value)):
		return None
	text = str(value).strip()
	if not text:
		return None
	try:
		return int(float(text))
	except ValueError:
		return None


def _coerce_float(value: Any, default: float = 0.0) -> float:
	if value is None or (isinstance(value, float) and pd.isna(value)):
		return default
	try:
		return float(value)
	except (TypeError, ValueError):
		return default


def _coerce_text(value: Any) -> str:
	if value is None or (isinstance(value, float) and pd.isna(value)):
		return ""
	return str(value).strip()


def _coerce_bool(value: Any) -> bool:
	if isinstance(value, bool):
		return value
	text = _coerce_text(value).lower()
	if not text:
		return False
	return text in {"1", "true", "yes", "y"}


def _coerce_bbox(value: Any) -> Optional[dict[str, float]]:
	if value is None or (isinstance(value, float) and pd.isna(value)):
		return None
	if isinstance(value, dict):
		parsed = value
	else:
		text = _coerce_text(value)
		if not text:
			return None
		try:
			parsed = ast.literal_eval(text)
		except (SyntaxError, ValueError):
			return None
	if not isinstance(parsed, dict):
		return None
	try:
		return {
			"x": float(parsed["x"]),
			"y": float(parsed["y"]),
			"w": float(parsed.get("w", parsed.get("width", 0.0))),
			"h": float(parsed.get("h", parsed.get("height", 0.0))),
		}
	except (KeyError, TypeError, ValueError):
		return None


def _natural_sort_key(value: Any) -> tuple[Any, ...]:
	text = _coerce_text(value)
	parts: list[Any] = []
	current = ""
	in_digits = False
	for char in text:
		if char.isdigit():
			if not in_digits and current:
				parts.append(current)
				current = ""
			in_digits = True
			current += char
		else:
			if in_digits and current:
				parts.append(int(current))
				current = ""
			in_digits = False
			current += char
	if current:
		parts.append(int(current) if in_digits else current)
	return tuple(parts)


def _row_sort_key(row: pd.Series) -> tuple[Any, ...]:
	toc_page = _coerce_int(row.get("toc_page_pdf"))
	return (
		toc_page if toc_page is not None else 10**9,
		_natural_sort_key(row.get("entry_id")),
	)


def _is_under_root(path: Path, root: Path) -> bool:
	try:
		path.resolve().relative_to(root.resolve())
		return True
	except ValueError:
		return False


def _build_latest_review_status(review_log_df: pd.DataFrame) -> pd.DataFrame:
	if review_log_df.empty:
		return review_log_df.copy()
	latest = review_log_df.copy()
	if "timestamp_utc" in latest.columns:
		latest = latest.sort_values("timestamp_utc")
	latest["doc_id"] = latest["doc_id"].map(_coerce_text)
	latest["toc_page_pdf"] = latest["toc_page_pdf"].map(_coerce_int)
	latest = latest.drop_duplicates(subset=["doc_id", "toc_page_pdf"], keep="last")
	return latest


def _validate_manifest_paths(manifest_df: pd.DataFrame, pdf_root: Path) -> pd.DataFrame:
	rows = manifest_df.copy()
	rows["doc_id"] = rows.get("cid", rows.get("doc_id", "")).map(_coerce_text)
	rows["pdf_path"] = rows["pdf_path"].map(_coerce_text)

	resolved_paths: list[str] = []
	exists_flags: list[bool] = []
	canonical_flags: list[bool] = []

	for raw_path in rows["pdf_path"]:
		path = Path(raw_path)
		resolved = path.resolve()
		resolved_paths.append(str(resolved))
		exists_flags.append(resolved.exists())
		canonical_flags.append(resolved.exists() and _is_under_root(resolved, pdf_root))

	rows["pdf_path_canonical"] = resolved_paths
	rows["pdf_exists"] = exists_flags
	rows["pdf_source_ok"] = canonical_flags
	return rows


def _load_runtime_env() -> dict[str, str]:
	env: dict[str, str] = {}
	if dotenv_values is not None:
		for env_path in _RUNTIME_ENV_FILES:
			if not env_path.exists():
				continue
			for key, value in dotenv_values(env_path).items():
				if value is not None:
					env[key] = value

	for key, value in os.environ.items():
		if value:
			env[key] = value
	return env


def _resolve_alias(env: dict[str, str], aliases: Sequence[str]) -> tuple[str, str]:
	for key in aliases:
		value = env.get(key, "")
		if value:
			return value, key
	return "", ""


def _resolve_vlm_env(propagate: bool = False) -> dict[str, str | bool]:
	env = _load_runtime_env()
	endpoint, endpoint_source = _resolve_alias(env, _VLM_ENV_ALIASES["endpoint"])
	api_key, api_key_source = _resolve_alias(env, _VLM_ENV_ALIASES["api_key"])
	deployment, deployment_source = _resolve_alias(env, _VLM_ENV_ALIASES["deployment"])

	if not deployment:
		deployment = "gpt-4.1"
		deployment_source = deployment_source or "default:gpt-4.1"

	if propagate:
		if endpoint and not os.environ.get("AZURE_OPENAI_ENDPOINT"):
			os.environ["AZURE_OPENAI_ENDPOINT"] = endpoint
		if api_key and not os.environ.get("AZURE_OPENAI_API_KEY"):
			os.environ["AZURE_OPENAI_API_KEY"] = api_key
		if deployment and not os.environ.get("AZURE_OPENAI_DEPLOYMENT"):
			os.environ["AZURE_OPENAI_DEPLOYMENT"] = deployment

	return {
		"endpoint": endpoint,
		"api_key": api_key,
		"deployment": deployment,
		"endpoint_source": endpoint_source,
		"api_key_source": api_key_source,
		"deployment_source": deployment_source,
		"vlm_ready": bool(endpoint and api_key and deployment),
	}


def get_vlm_status(propagate: bool = False) -> dict[str, Any]:
	resolved = _resolve_vlm_env(propagate=propagate)
	return {
		"azure_openai_endpoint_set": bool(resolved["endpoint"]),
		"azure_openai_api_key_set": bool(resolved["api_key"]),
		"azure_openai_deployment_set": bool(resolved["deployment"]),
		"endpoint_source": resolved["endpoint_source"],
		"api_key_source": resolved["api_key_source"],
		"deployment_source": resolved["deployment_source"],
		"vlm_ready": bool(resolved["vlm_ready"]),
	}


def load_benchmark_bundle(
	manifest_path: Path = DEFAULT_MANIFEST_PATH,
	reviewed_rows_path: Path = DEFAULT_REVIEWED_ROWS_PATH,
	review_log_path: Path = DEFAULT_REVIEW_LOG_PATH,
	nodes_path: Path = DEFAULT_NODES_PATH,
	edges_path: Path = DEFAULT_EDGES_PATH,
	trees_path: Path = DEFAULT_TREES_PATH,
	validation_path: Path = DEFAULT_VALIDATION_PATH,
	gt_manifest_path: Path = DEFAULT_GT_MANIFEST_PATH,
	gt_coverage_path: Path = DEFAULT_GT_COVERAGE_PATH,
	doc_ids: Optional[Sequence[str]] = None,
	strict_pdf_policy: bool = True,
) -> BenchmarkBundle:
	manifest_records = json.loads(manifest_path.read_text(encoding="utf-8"))
	manifest_df = _validate_manifest_paths(pd.DataFrame(manifest_records), settings.pdf_dir)

	invalid_manifest = manifest_df.loc[~manifest_df["pdf_source_ok"]]
	if strict_pdf_policy and not invalid_manifest.empty:
		sample = invalid_manifest[["doc_id", "pdf_path_canonical"]].head(5).to_dict("records")
		raise ValueError(
			"Found non-canonical or missing PDFs outside data/raw/pdfs: "
			f"{sample}"
		)

	review_log_df = pd.read_csv(review_log_path)
	latest_review_df = _build_latest_review_status(review_log_df)

	reviewed_rows_df = pd.read_csv(reviewed_rows_path)
	reviewed_rows_df["doc_id"] = reviewed_rows_df["doc_id"].map(_coerce_text)
	reviewed_rows_df["entry_id"] = reviewed_rows_df["entry_id"].map(_coerce_text)
	reviewed_rows_df["section_number"] = reviewed_rows_df["section_number"].map(_coerce_text)
	reviewed_rows_df["title"] = reviewed_rows_df["title"].map(_coerce_text)
	reviewed_rows_df["page_label"] = reviewed_rows_df["page_label"].map(_coerce_text)
	reviewed_rows_df["toc_page_pdf"] = reviewed_rows_df["toc_page_pdf"].map(_coerce_int)
	reviewed_rows_df["page_number"] = reviewed_rows_df["page_number"].map(_coerce_int)
	reviewed_rows_df["confidence"] = reviewed_rows_df["confidence"].map(_coerce_float)
	reviewed_rows_df["is_group_header"] = reviewed_rows_df["is_group_header"].map(_coerce_bool)
	reviewed_rows_df["has_section_number"] = reviewed_rows_df["section_number"].ne("")

	reviewed_rows_df = reviewed_rows_df.merge(
		latest_review_df[["doc_id", "toc_page_pdf", "status"]],
		how="left",
		on=["doc_id", "toc_page_pdf"],
	)

	manifest_doc_ids = set(manifest_df["doc_id"])
	reviewed_rows_df = reviewed_rows_df.loc[
		reviewed_rows_df["doc_id"].isin(manifest_doc_ids)
	].copy()
	reviewed_rows_df = reviewed_rows_df.loc[
		reviewed_rows_df["status"].fillna("").eq("ok")
	].copy()
	reviewed_rows_df = reviewed_rows_df.sort_values(
		by=["doc_id", "toc_page_pdf", "entry_id"],
		key=lambda series: series.map(_natural_sort_key),
	)

	gold_nodes_df = pd.read_csv(nodes_path)
	gold_nodes_df["doc_id"] = gold_nodes_df["doc_id"].map(_coerce_text)
	gold_nodes_df["entry_id"] = gold_nodes_df["entry_id"].map(_coerce_text)
	gold_nodes_df["parent_entry_id"] = gold_nodes_df["parent_entry_id"].map(_coerce_text)
	gold_nodes_df["level"] = gold_nodes_df["level"].map(_coerce_int)
	gold_nodes_df["is_group_header"] = gold_nodes_df["is_group_header"].map(_coerce_bool)
	gold_nodes_df["section_number"] = gold_nodes_df["section_number"].map(_coerce_text)
	gold_nodes_df["page_number"] = gold_nodes_df["page_number"].map(_coerce_int)

	gold_edges_df = pd.read_csv(edges_path)
	gold_edges_df["doc_id"] = gold_edges_df["doc_id"].map(_coerce_text)
	gold_edges_df["parent_entry_id"] = gold_edges_df["parent_entry_id"].map(_coerce_text)
	gold_edges_df["child_entry_id"] = gold_edges_df["child_entry_id"].map(_coerce_text)

	gold_trees = json.loads(trees_path.read_text(encoding="utf-8"))
	validation_df = pd.read_csv(validation_path)
	gt_manifest = json.loads(gt_manifest_path.read_text(encoding="utf-8"))
	gt_coverage_df = pd.read_csv(gt_coverage_path)

	eligible_doc_ids = sorted(
		set(reviewed_rows_df["doc_id"])
		& set(gold_nodes_df["doc_id"])
		& set(manifest_df.loc[manifest_df["pdf_source_ok"], "doc_id"]),
		key=_natural_sort_key,
	)
	if doc_ids is not None:
		selected = {_coerce_text(doc_id) for doc_id in doc_ids}
		eligible_doc_ids = [doc_id for doc_id in eligible_doc_ids if doc_id in selected]

	manifest_df = manifest_df.loc[manifest_df["doc_id"].isin(eligible_doc_ids)].copy()
	reviewed_rows_df = reviewed_rows_df.loc[reviewed_rows_df["doc_id"].isin(eligible_doc_ids)].copy()
	gold_nodes_df = gold_nodes_df.loc[gold_nodes_df["doc_id"].isin(eligible_doc_ids)].copy()
	gold_edges_df = gold_edges_df.loc[gold_edges_df["doc_id"].isin(eligible_doc_ids)].copy()
	validation_df = validation_df.loc[validation_df["doc_id"].fillna("").isin(eligible_doc_ids)].copy()

	return BenchmarkBundle(
		manifest_df=manifest_df,
		reviewed_rows_df=reviewed_rows_df,
		review_log_df=review_log_df,
		gold_nodes_df=gold_nodes_df,
		gold_edges_df=gold_edges_df,
		gold_trees=gold_trees,
		validation_df=validation_df,
		gt_manifest=gt_manifest,
		gt_coverage_df=gt_coverage_df,
		pdf_root=settings.pdf_dir,
		doc_ids=tuple(eligible_doc_ids),
	)


def _build_vlm_client() -> tuple[Any, str]:
	resolved = _resolve_vlm_env(propagate=True)
	endpoint = str(resolved["endpoint"])
	api_key = str(resolved["api_key"])
	deployment = str(resolved["deployment"])
	if not endpoint or not api_key:
		raise RuntimeError(
			"build_by_vlm requires a resolvable endpoint and API key from AZURE_OPENAI_*, GPT_54_*, or OPENAI_* environment settings."
		)
	try:
		from openai import OpenAI
	except ImportError as exc:
		raise ImportError("openai is required to run the VLM hierarchy method.") from exc
	return OpenAI(base_url=endpoint, api_key=api_key), deployment


def _builder_for_method(method: str) -> ToCHierarchyBuilder:
	if method != "vlm":
		return ToCHierarchyBuilder()
	client, deployment = _build_vlm_client()
	return ToCHierarchyBuilder(vlm_client=client, vlm_deployment=deployment)


def _method_name(method: MethodLike) -> str:
	if isinstance(method, HierarchyMethodSpec):
		return _coerce_text(method.name)
	return _coerce_text(method)


def _validate_method(method: MethodLike) -> None:
	if isinstance(method, HierarchyMethodSpec):
		if not _method_name(method):
			raise ValueError("custom hierarchy method specs require a non-empty name")
		if not callable(method.build):
			raise TypeError("custom hierarchy method specs require a callable build function")
		return
	if method not in DEFAULT_METHODS:
		raise ValueError(f"method must be one of {DEFAULT_METHODS}, got {method!r}")


def _method_requires_images(method: MethodLike) -> bool:
	if isinstance(method, HierarchyMethodSpec):
		return bool(method.render_images)
	return method == "vlm"


def _run_method(
	method: MethodLike,
	entries: list[ToCEntry],
	toc_pages: list[Any],
	doc_graph: DocumentGraph,
) -> Any:
	if isinstance(method, HierarchyMethodSpec):
		return method.build(entries, toc_pages, doc_graph)

	builder = _builder_for_method(method)
	if method == "numeric_prefix":
		return builder.build_by_numeric_prefix(entries, doc_graph)
	if method == "indentation":
		return builder.build_by_indentation(entries, toc_pages, doc_graph)
	if method == "vlm":
		return builder.build_by_vlm(entries, toc_pages, doc_graph)
	raise ValueError(f"Unsupported hierarchy method: {method!r}")


def _extract_vlm_fallback_messages(
	caught: list[warnings.WarningMessage],
) -> list[str]:
	messages: list[str] = []
	for item in caught:
		message = str(item.message)
		if message.startswith("build_by_vlm:") and _VLM_FALLBACK_MARKER in message:
			messages.append(message)
	return messages


def _reemit_captured_warnings(caught: list[warnings.WarningMessage]) -> None:
	for item in caught:
		warnings.showwarning(
			message=item.message,
			category=item.category,
			filename=item.filename,
			lineno=item.lineno,
			file=item.file,
			line=item.line,
		)


def _row_to_entry(row: pd.Series) -> ToCEntry:
	page_label = _coerce_text(row.get("page_label"))
	page_number = _coerce_int(row.get("page_number"))
	page_scheme = "arabic"
	if page_label:
		parsed = parse_page_label(page_label)
		if parsed is not None:
			page_scheme, parsed_page_number = parsed
			if page_number is None:
				page_number = parsed_page_number

	return ToCEntry(
		title=_coerce_text(row.get("title")),
		page_number=page_number,
		page_label=page_label,
		page_scheme=page_scheme,
		level=1,
		section_number=_coerce_text(row.get("section_number")),
		confidence=_coerce_float(row.get("confidence"), default=1.0),
		section_number_bbox=_coerce_bbox(row.get("section_number_bbox")),
		title_bbox=_coerce_bbox(row.get("title_bbox")),
		page_label_bbox=_coerce_bbox(row.get("page_label_bbox")),
		page_number_bbox=_coerce_bbox(row.get("page_number_bbox")),
		pdf_page_start=_coerce_int(row.get("pdf_page_start")),
		pdf_page_end=_coerce_int(row.get("pdf_page_end")),
	)


def _load_toc_pages(pdf_path: Path, toc_page_numbers: Sequence[int], render_images: bool) -> list[Any]:
	if not toc_page_numbers:
		return []
	max_page = max(toc_page_numbers)
	all_pages = load_from_fitz(str(pdf_path), max_pages=max_page, render_images=render_images)
	pages_by_idx = {page.page_idx: page for page in all_pages}
	toc_pages = []
	for page_number in sorted(set(toc_page_numbers)):
		page = pages_by_idx.get(page_number - 1)
		if page is not None:
			toc_pages.append(page)
	return toc_pages


def _validate_prediction_rows(prediction_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
	issues: list[dict[str, Any]] = []
	stack_levels: set[int] = set()
	last_level = 0
	seen_entry_ids: set[str] = set()

	for row in prediction_rows:
		level = int(row["predicted_level"])
		doc_id = row["doc_id"]
		entry_id = row["entry_id"]

		if entry_id in seen_entry_ids:
			issues.append({
				"method": row["method"],
				"doc_id": doc_id,
				"entry_id": entry_id,
				"severity": "error",
				"code": "duplicate_entry_id",
				"message": "Prediction produced a duplicate entry_id mapping.",
			})
		seen_entry_ids.add(entry_id)

		if not prediction_rows.index(row) and level != 1:
			issues.append({
				"method": row["method"],
				"doc_id": doc_id,
				"entry_id": entry_id,
				"severity": "error",
				"code": "first_row_not_root",
				"message": f"First predicted row has level {level}, expected 1.",
			})

		if level > last_level + 1 and last_level != 0:
			issues.append({
				"method": row["method"],
				"doc_id": doc_id,
				"entry_id": entry_id,
				"severity": "error",
				"code": "level_jump",
				"message": f"Predicted level jumps from {last_level} to {level}.",
			})

		if level > 1 and (level - 1) not in stack_levels:
			issues.append({
				"method": row["method"],
				"doc_id": doc_id,
				"entry_id": entry_id,
				"severity": "error",
				"code": "missing_parent_level",
				"message": f"No previous predicted row with level {level - 1}.",
			})

		stack_levels = {existing for existing in stack_levels if existing < level}
		stack_levels.add(level)
		last_level = level

		if level > 1 and not _coerce_text(row.get("predicted_parent_entry_id")):
			issues.append({
				"method": row["method"],
				"doc_id": doc_id,
				"entry_id": entry_id,
				"severity": "error",
				"code": "orphan_parent_mapping",
				"message": "Predicted row has level > 1 but no parent entry mapping.",
			})

	return issues


def _safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
	if denominator == 0:
		return default
	return numerator / denominator


def _edge_metrics(predicted_edges: set[tuple[str, str]], gold_edges: set[tuple[str, str]]) -> tuple[float, float, float]:
	if not predicted_edges and not gold_edges:
		return 1.0, 1.0, 1.0
	intersection = len(predicted_edges & gold_edges)
	precision = _safe_divide(intersection, len(predicted_edges))
	recall = _safe_divide(intersection, len(gold_edges))
	if precision + recall == 0:
		f1 = 0.0
	else:
		f1 = 2 * precision * recall / (precision + recall)
	return precision, recall, f1


def _benchmark_single_doc(
	bundle: BenchmarkBundle,
	doc_id: str,
	method: MethodLike,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
	method_name = _method_name(method)
	manifest_row = bundle.manifest_df.loc[bundle.manifest_df["doc_id"] == doc_id].iloc[0]
	doc_rows = bundle.reviewed_rows_df.loc[bundle.reviewed_rows_df["doc_id"] == doc_id].copy()
	doc_rows = doc_rows.sort_values(
		by=["toc_page_pdf", "entry_id"],
		key=lambda series: series.map(_natural_sort_key),
	)
	gold_rows = bundle.gold_nodes_df.loc[bundle.gold_nodes_df["doc_id"] == doc_id].copy()
	gold_rows = gold_rows.sort_values("preorder_index") if "preorder_index" in gold_rows.columns else gold_rows

	validation_rows: list[dict[str, Any]] = []
	if doc_rows.empty:
		validation_rows.append({
			"method": method_name,
			"doc_id": doc_id,
			"entry_id": "",
			"severity": "error",
			"code": "missing_reviewed_rows",
			"message": "No reviewed rows are available for this document.",
		})
		return [], {
			"method": method_name,
			"doc_id": doc_id,
			"row_count_pred": 0,
			"row_count_gold": len(gold_rows),
			"row_count_match": False,
			"validation_issue_count": 1,
		}, validation_rows

	pdf_path = Path(manifest_row["pdf_path_canonical"])
	toc_page_numbers = [page for page in doc_rows["toc_page_pdf"].tolist() if page is not None]
	toc_pages = _load_toc_pages(
		pdf_path,
		toc_page_numbers,
		render_images=_method_requires_images(method),
	)
	entries = [_row_to_entry(row) for _, row in doc_rows.iterrows()]

	doc_graph = DocumentGraph(doc_id=doc_id, source=str(pdf_path))
	fallback_messages: list[str] = []
	if method_name == "vlm":
		with warnings.catch_warnings(record=True) as caught:
			warnings.simplefilter("always")
			_run_method(method, entries, toc_pages, doc_graph)
		fallback_messages = _extract_vlm_fallback_messages(caught)
		_reemit_captured_warnings(caught)
	else:
		_run_method(method, entries, toc_pages, doc_graph)
	used_fallback = bool(fallback_messages)
	effective_method = "numeric_prefix" if used_fallback else method_name
	fallback_message = " | ".join(fallback_messages)

	structural_units = [
		unit for unit in doc_graph.structural_units.values()
		if unit.level > 0
	]
	if len(structural_units) != len(doc_rows):
		validation_rows.append({
			"method": method_name,
			"doc_id": doc_id,
			"entry_id": "",
			"severity": "error",
			"code": "row_count_mismatch",
			"message": (
				f"Builder returned {len(structural_units)} structural units for "
				f"{len(doc_rows)} reviewed rows."
			),
		})

	mapped_rows = list(doc_rows.itertuples(index=False))
	id_to_entry_id: dict[str, str] = {}
	prediction_rows: list[dict[str, Any]] = []
	for row, unit in zip(mapped_rows, structural_units):
		id_to_entry_id[unit.id] = row.entry_id

	for row, unit in zip(mapped_rows, structural_units):
		parent_entry_id = ""
		if unit.parent_id and unit.parent_id in id_to_entry_id:
			parent_entry_id = id_to_entry_id[unit.parent_id]

		prediction_rows.append({
			"method": method_name,
			"requested_method": method_name,
			"effective_method": effective_method,
			"used_fallback": used_fallback,
			"fallback_message": fallback_message,
			"doc_id": doc_id,
			"entry_id": row.entry_id,
			"title": row.title,
			"section_number": row.section_number,
			"page_number": _coerce_int(row.page_number),
			"page_label": row.page_label,
			"toc_page_pdf": _coerce_int(row.toc_page_pdf),
			"is_group_header": _coerce_bool(row.is_group_header),
			"has_section_number": _coerce_text(row.section_number) != "",
			"predicted_level": int(unit.level),
			"predicted_parent_entry_id": parent_entry_id,
			"loader_method": "fitz",
			"toc_page_count": len(toc_pages),
		})

	validation_rows.extend(_validate_prediction_rows(prediction_rows))

	predicted_df = pd.DataFrame(prediction_rows)
	gold_df = gold_rows[[
		"doc_id",
		"entry_id",
		"parent_entry_id",
		"level",
		"is_group_header",
		"section_number",
	]].copy()
	gold_df = gold_df.rename(columns={
		"parent_entry_id": "gold_parent_entry_id",
		"level": "gold_level",
		"is_group_header": "gold_is_group_header",
		"section_number": "gold_section_number",
	})

	comparison_df = predicted_df.merge(gold_df, how="left", on=["doc_id", "entry_id"])
	comparison_df["gold_parent_entry_id"] = comparison_df["gold_parent_entry_id"].fillna("")

	level_match = comparison_df["predicted_level"] == comparison_df["gold_level"]
	parent_match = comparison_df["predicted_parent_entry_id"] == comparison_df["gold_parent_entry_id"]
	abs_level_error = (comparison_df["predicted_level"] - comparison_df["gold_level"]).abs()
	root_match = comparison_df["predicted_parent_entry_id"].eq("") == comparison_df["gold_parent_entry_id"].eq("")

	group_header_mask = comparison_df["is_group_header"]
	no_section_mask = comparison_df["has_section_number"].eq(False)

	predicted_edges = {
		(_coerce_text(row["predicted_parent_entry_id"]), _coerce_text(row["entry_id"]))
		for _, row in comparison_df.iterrows()
	}
	gold_edges = {
		(_coerce_text(row["gold_parent_entry_id"]), _coerce_text(row["entry_id"]))
		for _, row in comparison_df.iterrows()
	}
	edge_precision, edge_recall, edge_f1 = _edge_metrics(predicted_edges, gold_edges)

	metric_row = {
		"method": method_name,
		"requested_method": method_name,
		"effective_method": effective_method,
		"used_fallback": used_fallback,
		"fallback_message": fallback_message,
		"doc_id": doc_id,
		"row_count_pred": int(len(prediction_rows)),
		"row_count_gold": int(len(gold_rows)),
		"row_count_match": bool(len(prediction_rows) == len(gold_rows)),
		"level_accuracy": float(level_match.mean()) if len(comparison_df) else 0.0,
		"level_mae": float(abs_level_error.mean()) if len(comparison_df) else 0.0,
		"parent_accuracy": float(parent_match.mean()) if len(comparison_df) else 0.0,
		"root_accuracy": float(root_match.mean()) if len(comparison_df) else 0.0,
		"group_header_level_accuracy": (
			float(level_match.loc[group_header_mask].mean())
			if bool(group_header_mask.any()) else None
		),
		"no_section_level_accuracy": (
			float(level_match.loc[no_section_mask].mean())
			if bool(no_section_mask.any()) else None
		),
		"edge_precision": edge_precision,
		"edge_recall": edge_recall,
		"edge_f1": edge_f1,
		"exact_edge_match": bool(predicted_edges == gold_edges),
		"max_level_pred": int(comparison_df["predicted_level"].max()) if len(comparison_df) else 0,
		"max_level_gold": int(comparison_df["gold_level"].max()) if len(comparison_df) else 0,
		"max_level_delta": (
			int(comparison_df["predicted_level"].max()) - int(comparison_df["gold_level"].max())
			if len(comparison_df) else 0
		),
		"validation_issue_count": len(validation_rows),
		"zero_violation": len(validation_rows) == 0,
		"toc_page_count": len(toc_pages),
		"pdf_path": str(pdf_path),
		"doc_kind": _coerce_text(manifest_row.get("doc_kind")),
		"sector": _coerce_text(manifest_row.get("sector")),
		"subsector": _coerce_text(manifest_row.get("subsector")),
	}
	return prediction_rows, metric_row, validation_rows


def run_method_benchmark(
	bundle: BenchmarkBundle,
	method: MethodLike,
	doc_limit: Optional[int] = None,
	doc_ids: Optional[Sequence[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	_validate_method(method)

	selected_doc_ids = list(bundle.doc_ids)
	if doc_ids is not None:
		wanted = {_coerce_text(doc_id) for doc_id in doc_ids}
		selected_doc_ids = [doc_id for doc_id in selected_doc_ids if doc_id in wanted]
	if doc_limit is not None:
		selected_doc_ids = selected_doc_ids[:doc_limit]

	all_predictions: list[dict[str, Any]] = []
	all_metrics: list[dict[str, Any]] = []
	all_validation: list[dict[str, Any]] = []

	for doc_id in selected_doc_ids:
		predictions, metrics, validation_rows = _benchmark_single_doc(bundle, doc_id, method)
		all_predictions.extend(predictions)
		all_metrics.append(metrics)
		all_validation.extend(validation_rows)

	predictions_df = pd.DataFrame(all_predictions)
	metrics_df = pd.DataFrame(all_metrics)
	validation_df = pd.DataFrame(all_validation)
	return predictions_df, metrics_df, validation_df


def aggregate_method_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
	if metrics_df.empty:
		return pd.DataFrame(
			columns=[
				"method",
				"doc_count",
				"level_accuracy_mean",
				"parent_accuracy_mean",
				"edge_f1_mean",
				"exact_edge_match_rate",
				"zero_violation_rate",
				"level_mae_mean",
			]
		)

	summary = (
		metrics_df.groupby("method", dropna=False)
		.agg(
			doc_count=("doc_id", "count"),
			level_accuracy_mean=("level_accuracy", "mean"),
			parent_accuracy_mean=("parent_accuracy", "mean"),
			edge_f1_mean=("edge_f1", "mean"),
			exact_edge_match_rate=("exact_edge_match", "mean"),
			zero_violation_rate=("zero_violation", "mean"),
			level_mae_mean=("level_mae", "mean"),
			row_count_match_rate=("row_count_match", "mean"),
		)
		.reset_index()
		.sort_values(["edge_f1_mean", "parent_accuracy_mean", "level_accuracy_mean"], ascending=False)
	)
	return summary


def run_all_method_benchmarks(
	bundle: BenchmarkBundle,
	methods: Sequence[MethodLike] = DEFAULT_METHODS,
	doc_limit: Optional[int] = None,
	doc_ids: Optional[Sequence[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	prediction_frames: list[pd.DataFrame] = []
	metric_frames: list[pd.DataFrame] = []
	validation_frames: list[pd.DataFrame] = []

	for method in methods:
		predictions_df, metrics_df, validation_df = run_method_benchmark(
			bundle,
			method=method,
			doc_limit=doc_limit,
			doc_ids=doc_ids,
		)
		prediction_frames.append(predictions_df)
		metric_frames.append(metrics_df)
		validation_frames.append(validation_df)

	all_predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
	all_metrics = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
	all_validation = pd.concat(validation_frames, ignore_index=True) if validation_frames else pd.DataFrame()
	summary = aggregate_method_metrics(all_metrics)
	return all_predictions, all_metrics, all_validation, summary
