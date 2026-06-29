"""Standalone settings shim for the NTCIR-19 RegCOM release repository.

This is a trimmed, self-contained replacement for the workspace-wide
``config.settings`` module the scripts originally imported inside the larger LSR
monorepo. It preserves the exact ``from config.settings import settings``
interface and the ``settings.<attr>`` path names the release scripts reference,
but anchors every path at THIS repository's root and points the RegCOM data
roots at the local ``data/`` tree that ships with this release.

Only the attributes actually used by the released scripts are defined here. The
optional ``.env`` (API keys, never committed) is loaded if present so the
pipeline scripts can make model calls; the reporting/analysis scripts need no
keys and run purely on the stored artifacts under ``data/``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(env_path: Path) -> None:
    """Minimal .env loader (no external deps). Does not overwrite real env vars."""
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


# This file is <repo_root>/config/settings.py → repo root is parents[1].
_REPO_ROOT = Path(__file__).resolve().parents[1]
_load_dotenv(_REPO_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Repository-wide paths, all anchored at this release repo's root."""

    # Repository anchors
    repo_root: Path = _REPO_ROOT
    config_dir: Path = _REPO_ROOT / "config"
    research_dir: Path = _REPO_ROOT  # legacy alias; release has a flat layout
    core_dir: Path = _REPO_ROOT / "research" / "core"
    annotation_dir: Path = _REPO_ROOT / "research" / "annotation"
    regcom_dir: Path = _REPO_ROOT

    # Shared data roots (relocated into this repo's local data/ tree)
    _data_dir: Path = _REPO_ROOT / "data"
    pdf_dir: Path = _REPO_ROOT / "data" / "raw" / "pdfs"
    ground_truth_dir: Path = _REPO_ROOT / "data" / "derived" / "ground_truth"

    # RegCOM Task 1 layout
    regcom_data_dir: Path = _REPO_ROOT / "data"
    regcom_raw_dir: Path = _REPO_ROOT / "data" / "raw" / "regcom"
    regcom_derived_dir: Path = _REPO_ROOT / "data" / "derived" / "regcom"
    regcom_cache_dir: Path = _REPO_ROOT / "data" / "cache" / "regcom"
    regcom_exports_dir: Path = _REPO_ROOT / "data" / "exports" / "regcom"
    regcom_runs_dir: Path = _REPO_ROOT / "data" / "runs" / "regcom"

    regcom_task1_raw_release_dir: Path = _REPO_ROOT / "data" / "raw" / "regcom" / "ntcir19" / "task1"
    regcom_task1_derived_dir: Path = _REPO_ROOT / "data" / "derived" / "regcom" / "task1"
    regcom_task1_legacy_dir: Path = _REPO_ROOT / "data" / "processed" / "task1"
    regcom_task1_manifests_dir: Path = _REPO_ROOT / "data" / "derived" / "regcom" / "task1" / "manifests"
    regcom_task1_by_language_manifests_dir: Path = (
        _REPO_ROOT / "data" / "derived" / "regcom" / "task1" / "manifests" / "by_language"
    )
    regcom_task1_gold_dir: Path = _REPO_ROOT / "data" / "derived" / "regcom" / "task1" / "gold"
    regcom_task1_baseline_dir: Path = _REPO_ROOT / "data" / "derived" / "regcom" / "task1" / "baseline"
    regcom_task1_reports_dir: Path = _REPO_ROOT / "data" / "derived" / "regcom" / "task1" / "reports"
    regcom_task1_runs_dir: Path = _REPO_ROOT / "data" / "runs" / "regcom" / "task1"
    regcom_task1_exports_dir: Path = _REPO_ROOT / "data" / "exports" / "regcom" / "task1"
    regcom_task1_cache_dir: Path = _REPO_ROOT / "data" / "cache" / "regcom" / "task1"
    regcom_task1_llm_cache_dir: Path = _REPO_ROOT / "data" / "cache" / "regcom" / "task1" / "llm"
    regcom_task1_vlm_cache_dir: Path = _REPO_ROOT / "data" / "cache" / "regcom" / "task1" / "vlm"
    regcom_task1_azure_di_cache_dir: Path = _REPO_ROOT / "data" / "cache" / "regcom" / "task1" / "azure_di"


settings = Settings()
