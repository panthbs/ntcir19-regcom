#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


_BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[2]
_BOOTSTRAP_CORE_SRC = _BOOTSTRAP_REPO_ROOT / "research" / "core" / "src"

if str(_BOOTSTRAP_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_REPO_ROOT))
if str(_BOOTSTRAP_CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_CORE_SRC))


from config.settings import settings


LANGUAGES = ["english", "chinese", "french", "japanese", "korean", "thai"]
LANGUAGE_LABELS = {
    "english": "English",
    "chinese": "Chinese",
    "french": "French",
    "japanese": "Japanese",
    "korean": "Korean",
    "thai": "Thai",
}
LABEL_ORDER = ["yes", "yes but not complete", "no"]
LABEL_COLORS = {
    "yes": "#1d8348",
    "yes but not complete": "#d68910",
    "no": "#b03a2e",
}
E0_PAGE_NAME = "e0_split_audit_summary.html"
E1_PAGE_NAME = "e1_data_profile_summary.html"
INDEX_PAGE_NAME = "index.html"

DEFAULT_OUTPUT_DIR = settings.regcom_task1_exports_dir / "reports" / "e0_e1_internal_summary"
SPLIT_AUDIT_DIR = settings.regcom_task1_derived_dir / "split_audit"
DATA_PROFILE_DIR = settings.regcom_task1_derived_dir / "data_profile"

HTML_STYLE = """<!doctype html>
<html lang="th">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    :root {{
      --bg: #f7f4ec;
      --panel: rgba(255, 252, 246, 0.92);
      --panel-strong: #fffaf0;
      --ink: #172426;
      --muted: #5e6b6d;
      --line: #d6d0c4;
      --accent: #0b5d5b;
      --accent-soft: #d6eceb;
      --warm: #c46b3c;
      --warm-soft: #f6e2d7;
      --shadow: 0 18px 40px rgba(23, 36, 38, 0.08);
    }}

    * {{ box-sizing: border-box; }}

    body {{
      margin: 0;
      font-family: "Noto Sans Thai", "IBM Plex Sans Thai", "Sarabun", "Segoe UI", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top right, rgba(196, 107, 60, 0.18), transparent 28%),
        radial-gradient(circle at top left, rgba(11, 93, 91, 0.18), transparent 30%),
        linear-gradient(180deg, #fbf7ef 0%, #f3ede0 100%);
      line-height: 1.65;
    }}

    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}

    .shell {{ max-width: 1200px; margin: 0 auto; padding: 28px 22px 56px; }}

    .nav {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 20px;
    }}

    .nav a {{
      padding: 9px 14px;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.7);
      font-size: 0.95rem;
    }}

    .nav a.active {{
      background: var(--accent);
      color: white;
      border-color: var(--accent);
    }}

    .hero {{
      position: relative;
      overflow: hidden;
      background: linear-gradient(135deg, rgba(11, 93, 91, 0.95), rgba(12, 73, 97, 0.88));
      color: white;
      border-radius: 28px;
      padding: 32px 30px 26px;
      box-shadow: var(--shadow);
      margin-bottom: 22px;
    }}

    .hero::after {{
      content: "";
      position: absolute;
      width: 260px;
      height: 260px;
      right: -60px;
      top: -80px;
      border-radius: 50%;
      background: rgba(255, 255, 255, 0.08);
    }}

    .hero h1 {{
      margin: 0 0 10px;
      font-size: clamp(2rem, 3.4vw, 3.25rem);
      line-height: 1.1;
      font-weight: 760;
      letter-spacing: -0.02em;
      max-width: 760px;
    }}

    .hero p {{
      margin: 0;
      max-width: 780px;
      color: rgba(255, 255, 255, 0.9);
      font-size: 1.02rem;
    }}

    .meta {{
      margin-top: 16px;
      font-size: 0.92rem;
      color: rgba(255, 255, 255, 0.78);
    }}

    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin: 18px 0 28px;
    }}

    .card {{
      background: var(--panel);
      backdrop-filter: blur(6px);
      border: 1px solid rgba(255, 255, 255, 0.28);
      border-radius: 20px;
      padding: 18px;
      box-shadow: var(--shadow);
    }}

    .card-label {{
      color: var(--muted);
      font-size: 0.9rem;
      margin-bottom: 8px;
    }}

    .card-value {{
      font-size: 1.55rem;
      font-weight: 760;
      line-height: 1.1;
      margin-bottom: 8px;
    }}

    .card-note {{
      color: var(--muted);
      font-size: 0.92rem;
    }}

    .section {{
      background: var(--panel-strong);
      border: 1px solid var(--line);
      border-radius: 24px;
      padding: 24px 24px 22px;
      margin-bottom: 18px;
      box-shadow: var(--shadow);
    }}

    .section h2 {{
      margin: 0 0 12px;
      font-size: 1.35rem;
      line-height: 1.2;
    }}

    .section p {{ margin: 0 0 12px; }}
    .section p:last-child {{ margin-bottom: 0; }}

    .bullets {{ margin: 0; padding-left: 20px; }}
    .bullets li {{ margin-bottom: 8px; }}

    .figure-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 18px;
      margin-top: 14px;
    }}

    figure {{
      margin: 0;
      background: white;
      border: 1px solid var(--line);
      border-radius: 20px;
      padding: 12px;
    }}

    figure img {{
      display: block;
      width: 100%;
      border-radius: 12px;
      border: 1px solid #e7e0d2;
    }}

    figcaption {{
      margin-top: 10px;
      color: var(--muted);
      font-size: 0.92rem;
    }}

    .table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.94rem;
      margin-top: 12px;
      background: white;
      overflow: hidden;
      border-radius: 16px;
    }}

    .table th,
    .table td {{
      border: 1px solid #ebe4d8;
      padding: 10px 12px;
      text-align: left;
      vertical-align: top;
    }}

    .table th {{
      background: #f4efe5;
      font-weight: 700;
    }}

    .empty {{ color: var(--muted); font-style: italic; }}

    .callout {{
      border-left: 5px solid var(--warm);
      background: var(--warm-soft);
      border-radius: 16px;
      padding: 16px 18px;
    }}

    .note-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 14px;
      margin-top: 14px;
    }}

    .note-card {{
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 16px;
      background: white;
    }}

    .note-card h3 {{
      margin: 0 0 8px;
      font-size: 1rem;
    }}

    .source-list {{
      margin: 0;
      padding-left: 20px;
    }}

    .page-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 16px;
      margin-top: 14px;
    }}

    .page-card {{
      background: white;
      border: 1px solid var(--line);
      border-radius: 20px;
      padding: 18px;
      box-shadow: var(--shadow);
    }}

    .page-card h3 {{
      margin: 0 0 10px;
      font-size: 1.05rem;
    }}

    .page-card p {{
      color: var(--muted);
      font-size: 0.95rem;
      min-height: 72px;
    }}

    .page-card a {{
      display: inline-block;
      margin-top: 8px;
      font-weight: 700;
    }}

    .footer {{
      margin-top: 24px;
      color: var(--muted);
      font-size: 0.9rem;
    }}

    @media (max-width: 760px) {{
      .shell {{ padding: 18px 14px 40px; }}
      .hero {{ padding: 24px 20px; border-radius: 22px; }}
      .section {{ padding: 18px; border-radius: 20px; }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    {nav}
    {hero}
    {cards}
    {sections}
    <div class="footer">สร้างเมื่อ {generated_at} จาก canonical RegCOM Task 1 artifacts เพื่อการสื่อสารภายใน</div>
  </div>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate internal Thai HTML summaries for RegCOM Task 1 E0 and E1."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the HTML package will be written.",
    )
    return parser.parse_args()


def repo_rel(path: Path) -> str:
    return str(path.resolve().relative_to(settings.repo_root.resolve()))


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def pct_text(value: float) -> str:
    return f"{100 * float(value):.1f}%"


def language_label(language: str) -> str:
    return LANGUAGE_LABELS.get(language, language)


def format_language_list(languages: list[str]) -> str:
    return ", ".join(language_label(language) for language in languages)


def read_markdown(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def html_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if max_rows is not None:
        df = df.head(max_rows)
    if df.empty:
        return '<p class="empty">ไม่มีข้อมูลในส่วนนี้</p>'
    display_df = df.copy()
    for column in display_df.columns:
        if pd.api.types.is_bool_dtype(display_df[column]):
            display_df[column] = display_df[column].map(lambda value: "ใช่" if value else "ไม่ใช่")
        elif pd.api.types.is_float_dtype(display_df[column]):
            display_df[column] = display_df[column].map(lambda value: f"{value:.4f}")
    return display_df.to_html(index=False, border=0, classes="table")


def card_html(label: str, value: str, note: str) -> str:
    return "\n".join(
        [
            '<div class="card">',
            f'<div class="card-label">{escape(label)}</div>',
            f'<div class="card-value">{escape(value)}</div>',
            f'<div class="card-note">{escape(note)}</div>',
            "</div>",
        ]
    )


def note_card_html(title: str, body: str) -> str:
    return "\n".join(
        [
            '<div class="note-card">',
            f"<h3>{escape(title)}</h3>",
            f"<p>{escape(body)}</p>",
            "</div>",
        ]
    )


def figure_html(image_path: str, caption: str) -> str:
    return "\n".join(
        [
            "<figure>",
            f'<img src="{escape(image_path)}" alt="{escape(caption)}">',
            f"<figcaption>{escape(caption)}</figcaption>",
            "</figure>",
        ]
    )


def section_html(title: str, body: str) -> str:
    return f'<section class="section"><h2>{escape(title)}</h2>{body}</section>'


def bullets_html(items: list[str]) -> str:
    lines = ["<ul class=\"bullets\">"]
    for item in items:
        lines.append(f"<li>{escape(item)}</li>")
    lines.append("</ul>")
    return "\n".join(lines)


def nav_html(active_page: str) -> str:
    links = [
        (INDEX_PAGE_NAME, "ภาพรวม"),
        (E0_PAGE_NAME, "E0 Split Audit"),
        (E1_PAGE_NAME, "E1 Data Profile"),
    ]
    items = ['<nav class="nav">']
    for target, label in links:
        class_name = "active" if target == active_page else ""
        items.append(f'<a class="{class_name}" href="{target}">{escape(label)}</a>')
    items.append("</nav>")
    return "\n".join(items)


def render_page(
    *,
    output_path: Path,
    title: str,
    subtitle: str,
    active_page: str,
    hero_cards: list[str],
    sections: list[str],
) -> None:
    hero = "\n".join(
        [
            '<header class="hero">',
            f"<h1>{escape(title)}</h1>",
            f"<p>{escape(subtitle)}</p>",
            f'<div class="meta">แหล่งข้อมูล: canonical artifacts ใต้ <strong>{escape(repo_rel(settings.regcom_task1_derived_dir))}</strong></div>',
            "</header>",
        ]
    )
    cards = f'<div class="cards">{"".join(hero_cards)}</div>'
    output_path.write_text(
        HTML_STYLE.format(
            title=escape(title),
            nav=nav_html(active_page),
            hero=hero,
            cards=cards,
            sections="\n".join(sections),
            generated_at=datetime.now(timezone.utc).isoformat(),
        ),
        encoding="utf-8",
    )


def copy_source_files(output_dir: Path, source_paths: list[Path]) -> dict[str, str]:
    copied: dict[str, str] = {}
    sources_dir = ensure_dir(output_dir / "sources")
    for path in sorted({item.resolve() for item in source_paths}):
        rel = path.relative_to(settings.repo_root.resolve())
        destination = sources_dir / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        copied[repo_rel(path)] = str(destination.relative_to(output_dir))
    return copied


def extract_taxonomy_counts(text: str) -> tuple[int, int, int] | None:
    match = re.search(
        r"covers\s+(\d+)\s+unique topics,\s+(\d+)\s+unique metrics,\s+and\s+(\d+)\s+industries",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def save_figure(fig: plt.Figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def build_e0_overall_chart(overall: pd.DataFrame, image_path: Path) -> str:
    labels = {
        "document_identity_doc_id": "Document\n(doc_id)",
        "document_identity_cid": "Document\n(cid)",
        "document_identity_pdf_path": "Document\n(pdf_path)",
        "query_overlap_language_cid_sid": "Query group\n(lang,cid,sid)",
        "page_overlap_language_cid_sid_page": "Page tuple\n(lang,cid,sid,page)",
    }
    plot_df = overall.copy()
    plot_df["label"] = plot_df["granularity"].map(labels)
    plot_df = plot_df.dropna(subset=["label"])

    x = np.arange(len(plot_df))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 4.8))
    train_vals = plot_df["overlap_rate_train"].to_numpy(dtype=float) * 100
    test_vals = plot_df["overlap_rate_test"].to_numpy(dtype=float) * 100

    train_bars = ax.bar(x - width / 2, train_vals, width, label="Train coverage", color="#0b5d5b")
    test_bars = ax.bar(x + width / 2, test_vals, width, label="Test coverage", color="#c46b3c")

    ax.set_ylabel("Overlap rate (%)")
    ax.set_title("E0: Official split overlap levels")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["label"].tolist())
    ax.set_ylim(0, 110)
    ax.legend(frameon=False)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))

    for bars in (train_bars, test_bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    save_figure(fig, image_path)
    return str(image_path)


def build_e0_language_chart(by_language: pd.DataFrame, image_path: Path) -> str:
    query_df = by_language.loc[
        by_language["granularity"] == "query_overlap_cid_sid_within_language"
    ].copy()
    page_df = by_language.loc[
        by_language["granularity"] == "page_overlap_cid_sid_page_within_language"
    ].copy()

    query_df["language"] = pd.Categorical(query_df["language"], LANGUAGES, ordered=True)
    page_df["language"] = pd.Categorical(page_df["language"], LANGUAGES, ordered=True)
    query_df = query_df.sort_values("language")
    page_df = page_df.sort_values("language")

    x = np.arange(len(query_df))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    axes[0].bar(
        x - width / 2,
        query_df["overlap_rate_train"].to_numpy(dtype=float) * 100,
        width,
        color="#0b5d5b",
        label="Train",
    )
    axes[0].bar(
        x + width / 2,
        query_df["overlap_rate_test"].to_numpy(dtype=float) * 100,
        width,
        color="#c46b3c",
        label="Test",
    )
    axes[0].set_title("Query overlap by language")
    axes[0].set_ylabel("Overlap rate (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([LANGUAGE_LABELS[item] for item in query_df["language"]])
    axes[0].yaxis.set_major_formatter(PercentFormatter(decimals=0))
    axes[0].legend(frameon=False)

    axes[1].bar(
        np.arange(len(page_df)),
        page_df["overlap_count"].to_numpy(dtype=float),
        color="#7d8f69",
    )
    axes[1].set_title("Page-level overlap count by language")
    axes[1].set_ylabel("Shared tuples")
    axes[1].set_xticks(np.arange(len(page_df)))
    axes[1].set_xticklabels([LANGUAGE_LABELS[item] for item in page_df["language"]])

    for axis in axes:
        axis.tick_params(axis="x", rotation=0)

    fig.tight_layout()
    save_figure(fig, image_path)
    return str(image_path)


def build_e1_macro_chart(macro: pd.DataFrame, image_path: Path) -> str:
    plot_df = macro.copy()
    plot_df["language"] = pd.Categorical(plot_df["language"], LANGUAGES, ordered=True)
    plot_df = plot_df.sort_values(["language", "split"])

    docs_pivot = plot_df.pivot(index="language", columns="split", values="documents").reindex(LANGUAGES)
    records_pivot = plot_df.pivot(index="language", columns="split", values="subtask2_records").reindex(LANGUAGES)
    x = np.arange(len(LANGUAGES))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].bar(x - width / 2, docs_pivot["train"], width, label="Train", color="#0b5d5b")
    axes[0].bar(x + width / 2, docs_pivot["test"], width, label="Test", color="#c46b3c")
    axes[0].set_title("Document count by language")
    axes[0].set_ylabel("Documents")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([LANGUAGE_LABELS[item] for item in LANGUAGES])
    axes[0].legend(frameon=False)

    axes[1].bar(x - width / 2, records_pivot["train"], width, label="Train", color="#0b5d5b")
    axes[1].bar(x + width / 2, records_pivot["test"], width, label="Test", color="#c46b3c")
    axes[1].set_title("Subtask-2 records by language")
    axes[1].set_ylabel("Records")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([LANGUAGE_LABELS[item] for item in LANGUAGES])

    fig.tight_layout()
    save_figure(fig, image_path)
    return str(image_path)


def build_e1_label_chart(label_df: pd.DataFrame, image_path: Path) -> str:
    plot_df = label_df.copy()
    plot_df["slice"] = plot_df["split"] + "\n" + plot_df["language"].map(LANGUAGE_LABELS)
    order = [f"train\n{LANGUAGE_LABELS[lang]}" for lang in LANGUAGES] + [f"test\n{LANGUAGE_LABELS[lang]}" for lang in LANGUAGES]
    pivot = (
        plot_df.pivot_table(index="slice", columns="label", values="share", fill_value=0.0)
        .reindex(order)
        .reindex(columns=LABEL_ORDER)
    )

    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    bottom = np.zeros(len(pivot))
    x = np.arange(len(pivot))
    for label in LABEL_ORDER:
        values = pivot[label].to_numpy(dtype=float) * 100
        ax.bar(x, values, bottom=bottom, color=LABEL_COLORS[label], label=label)
        bottom += values

    ax.set_title("Label distribution by split-language")
    ax.set_ylabel("Share (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index.tolist())
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.legend(frameon=False, ncol=3, bbox_to_anchor=(0.5, 1.15), loc="upper center")
    fig.tight_layout()
    save_figure(fig, image_path)
    return str(image_path)


def build_e1_sparse_chart(
    sasb: pd.DataFrame,
    anomaly: pd.DataFrame,
    evidence: pd.DataFrame,
    image_path: Path,
) -> str:
    coverage = sasb.copy().set_index("language").reindex(LANGUAGES)
    missing_heading = (
        anomaly.groupby("language")["missing_heading_rate"].max().reindex(LANGUAGES).fillna(0.0)
    )
    doc_page_presence = (
        evidence.groupby("language")["document_page_number_present_rate"].max().reindex(LANGUAGES).fillna(0.0)
    )
    x = np.arange(len(LANGUAGES))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))

    axes[0].bar(x - width / 2, coverage["unique_industries"], width, color="#0b5d5b", label="Industries")
    axes[0].bar(x + width / 2, coverage["unique_sasb_standards"], width, color="#c46b3c", label="SASB standards")
    axes[0].set_title("Metadata coverage by language")
    axes[0].set_ylabel("Unique values")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([LANGUAGE_LABELS[item] for item in LANGUAGES])
    axes[0].legend(frameon=False)

    axes[1].bar(x - width / 2, missing_heading.to_numpy(dtype=float) * 100, width, color="#b03a2e", label="Missing heading")
    axes[1].bar(x + width / 2, doc_page_presence.to_numpy(dtype=float) * 100, width, color="#2471a3", label="Doc-page available")
    axes[1].set_title("Sparse evidence signals by language")
    axes[1].set_ylabel("Rate (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([LANGUAGE_LABELS[item] for item in LANGUAGES])
    axes[1].yaxis.set_major_formatter(PercentFormatter(decimals=0))
    axes[1].legend(frameon=False)

    fig.tight_layout()
    save_figure(fig, image_path)
    return str(image_path)


def build_index_page(
    *,
    output_dir: Path,
    e0_summary: dict[str, Any],
    e1_summary: dict[str, Any],
    source_files: dict[str, str],
) -> Path:
    cards = [
        card_html("กรอบการอ่านผล", "Seen-document / unseen-query", "ข้อสรุปหลักจาก E0 ที่ควรใช้เป็นภาษากลางของทีม"),
        card_html("ขนาดชุดข้อมูล", f"{e1_summary['train_docs']} train + {e1_summary['test_docs']} test", "จำนวน document entries ที่ควรใช้เป็นฐานคุยในทุกหน้า"),
        card_html("Overlap ระดับหน้า", str(e0_summary["page_overlap_count"]), "ยืนยันว่าความต่างของ official split อยู่ที่ระดับหน้า มากกว่าระดับเอกสาร"),
        card_html("ภาษาที่ต้องระวัง", format_language_list(e1_summary["fully_missing_heading_languages"]), "กลุ่มภาษาที่ evidence text ไม่พร้อมและไม่ควรเทียบคะแนนแบบตรงตัว"),
    ]

    page_cards = "\n".join(
        [
            '<div class="page-grid">',
            "<div class=\"page-card\"><h3>E0 — Split Audit</h3><p>ตอบคำถามพื้นฐานว่า official split วัดอะไร และไม่ควรอ้างอะไรเกินจริงจากคะแนนที่ได้</p><a href=\"e0_split_audit_summary.html\">เปิดหน้าสรุป E0</a></div>",
            "<div class=\"page-card\"><h3>E1 — Data Profile</h3><p>สรุปว่าข้อมูลภาษาไหนพร้อมหรือไม่พร้อม และความต่างของข้อมูลจะกระทบการอ่านผลอย่างไร</p><a href=\"e1_data_profile_summary.html\">เปิดหน้าสรุป E1</a></div>",
            "</div>",
        ]
    )

    caution_bullets = bullets_html(
        [
            "ผล official baseline ควรถูกสื่อว่าเป็นการประเมินบนเอกสารชุดเดิม ไม่ใช่การทดสอบกับเอกสารใหม่",
            "คะแนนที่ต่างกันข้ามภาษาอาจสะท้อนความพร้อมของข้อมูล ไม่ใช่คุณภาพวิธีการอย่างเดียว",
            "Chinese, Korean, และ Thai มี evidence text ไม่พร้อม จึงไม่ควรอ่านเทียบกับ English หรือ French แบบตรงตัว",
            "Thai มี page-number metadata พร้อมกว่าภาษาอื่น จึงอาจได้เปรียบในบางวิธีโดยโครงสร้างข้อมูลเอง",
        ]
    )

    source_items = [
        f'<li><a href="{escape(rel)}">{escape(path)}</a></li>'
        for path, rel in source_files.items()
    ]

    sections = [
        section_html(
            "สาระที่ควรได้จากชุดนี้",
            "<p>สรุปชุดนี้ถูกทำขึ้นเพื่อให้ทีมใช้คุยกันได้เร็วว่า official split วัดอะไร ข้อมูลพร้อมแค่ไหน และผล baseline ควรถูกอ่านภายใต้กรอบใด จุดสำคัญคือ E0 และ E1 ตอบคนละคำถาม แต่จำเป็นต้องถูกอ่านคู่กันเสมอ</p>" + page_cards,
        ),
        section_html(
            "ข้อควรระวังหลักก่อนดูตัวเลขทดลอง",
            caution_bullets,
        ),
        section_html(
            "ไฟล์ canonical ที่ใช้สร้างหน้านี้",
            "<ul class=\"source-list\">" + "".join(source_items) + "</ul>",
        ),
    ]

    output_path = output_dir / INDEX_PAGE_NAME
    render_page(
        output_path=output_path,
        title="RegCOM Task 1 — Internal Summary",
        subtitle="สรุปสำหรับใช้ภายในว่า official split วัดอะไร ข้อมูลพร้อมแค่ไหน และควรอ่านผล baseline ภายใต้กรอบใด",
        active_page=INDEX_PAGE_NAME,
        hero_cards=cards,
        sections=sections,
    )
    return output_path


def build_e0_page(
    *,
    output_dir: Path,
    overall: pd.DataFrame,
    by_language: pd.DataFrame,
    interpretation_text: str,
    source_files: dict[str, str],
) -> tuple[Path, dict[str, Any], list[str]]:
    images_dir = ensure_dir(output_dir / "assets" / "images")
    overall_chart = build_e0_overall_chart(overall, images_dir / "e0_overall_overlap.png")
    language_chart = build_e0_language_chart(by_language, images_dir / "e0_language_overlap.png")

    doc_row = overall.loc[overall["granularity"] == "document_identity_doc_id"].iloc[0]
    query_row = overall.loc[overall["granularity"] == "query_overlap_language_cid_sid"].iloc[0]
    page_row = overall.loc[overall["granularity"] == "page_overlap_language_cid_sid_page"].iloc[0]

    query_table = by_language.loc[
        by_language["granularity"] == "query_overlap_cid_sid_within_language",
        ["language", "train_unique", "test_unique", "overlap_count", "overlap_rate_train", "overlap_rate_test"],
    ].copy()
    query_table["ภาษา"] = query_table["language"].map(LANGUAGE_LABELS)
    query_table["Train coverage (%)"] = query_table["overlap_rate_train"].map(lambda value: round(100 * float(value), 1))
    query_table["Test coverage (%)"] = query_table["overlap_rate_test"].map(lambda value: round(100 * float(value), 1))
    query_table = query_table[["ภาษา", "train_unique", "test_unique", "overlap_count", "Train coverage (%)", "Test coverage (%)"]]
    query_table = query_table.rename(
        columns={
            "train_unique": "Train unique groups",
            "test_unique": "Test unique groups",
            "overlap_count": "Shared groups",
        }
    )

    page_table = by_language.loc[
        by_language["granularity"] == "page_overlap_cid_sid_page_within_language",
        ["language", "train_unique", "test_unique", "overlap_count", "overlap_rate_train", "overlap_rate_test"],
    ].copy()
    page_table["ภาษา"] = page_table["language"].map(LANGUAGE_LABELS)
    page_table["Train coverage (%)"] = page_table["overlap_rate_train"].map(lambda value: round(100 * float(value), 2))
    page_table["Test coverage (%)"] = page_table["overlap_rate_test"].map(lambda value: round(100 * float(value), 2))
    page_table = page_table[["ภาษา", "train_unique", "test_unique", "overlap_count", "Train coverage (%)", "Test coverage (%)"]]
    page_table = page_table.rename(
        columns={
            "train_unique": "Train unique page tuples",
            "test_unique": "Test unique page tuples",
            "overlap_count": "Shared tuples",
        }
    )

    overall_display = overall[[
        "granularity",
        "train_unique",
        "test_unique",
        "overlap_count",
        "overlap_rate_train",
        "overlap_rate_test",
        "jaccard",
    ]].copy()
    overall_display["granularity"] = overall_display["granularity"].map(
        {
            "document_identity_cid": "Document identity by cid",
            "document_identity_doc_id": "Document identity by doc_id",
            "document_identity_pdf_path": "Document identity by pdf_path",
            "query_overlap_language_cid_sid": "Query overlap by (language, cid, sid)",
            "page_overlap_language_cid_sid_page": "Page overlap by (language, cid, sid, page)",
        }
    )
    overall_display["Train coverage (%)"] = overall_display["overlap_rate_train"].map(lambda value: round(100 * float(value), 1))
    overall_display["Test coverage (%)"] = overall_display["overlap_rate_test"].map(lambda value: round(100 * float(value), 1))
    overall_display = overall_display[[
        "granularity",
        "train_unique",
        "test_unique",
        "overlap_count",
        "Train coverage (%)",
        "Test coverage (%)",
        "jaccard",
    ]].rename(
        columns={
            "granularity": "Granularity",
            "train_unique": "Train unique",
            "test_unique": "Test unique",
            "overlap_count": "Shared count",
            "jaccard": "Jaccard",
        }
    )

    page_leader = by_language.loc[
        by_language["granularity"] == "page_overlap_cid_sid_page_within_language"
    ].sort_values("overlap_count", ascending=False).iloc[0]

    hero_cards = [
        card_html("เอกสารชุดเดียวกัน", f"{int(doc_row['overlap_count'])} / {int(doc_row['train_unique'])}", "train และ test ซ้อนกันครบเมื่อดูด้วย doc_id"),
        card_html("กลุ่มคำถามที่ซ้อนกัน", str(int(query_row["overlap_count"])), f"ครอบคลุม train {pct_text(query_row['overlap_rate_train'])} และ test {pct_text(query_row['overlap_rate_test'])}"),
        card_html("หน้า evidence ที่ซ้อนกัน", str(int(page_row["overlap_count"])), "แทบไม่ซ้อนกัน จึงยังมีความใหม่ที่ระดับหน้า"),
        card_html("ภาษาที่ควรใช้สื่อสาร", "Seen-document", "ควรพูดคู่กับ unseen-query เมื่อตีความ official baseline"),
    ]

    findings = bullets_html(
        [
            f"train และ test ใช้ document identities ชุดเดียวกันทั้งหมด ไม่ว่าจะดูด้วย doc_id, cid หรือ pdf_path",
            f"ความต่างของ official split อยู่ที่ระดับ query group มากกว่าระดับเอกสาร โดยยังมีกลุ่มคำถามที่ซ้อนกัน {int(query_row['overlap_count'])} กลุ่ม",
            f"ระดับหน้าแทบไม่ซ้อนกันเลย: มี shared page tuple เพียง {int(page_row['overlap_count'])} จุด และพบจริงเฉพาะ {LANGUAGE_LABELS[str(page_leader['language'])]}",
            "ข้อสรุปเชิงการสื่อสารคือ official score บอกการทำงานบนเอกสารเดิมที่มีคำถามใหม่ มากกว่าความสามารถบนเอกสารใหม่",
        ]
    )

    implications = bullets_html(
        [
            "เวลารายงานผล official baseline ควรใช้คำว่า seen-document / unseen-query เป็นค่าเริ่มต้น",
            "ถ้าผลดีมาก อย่ารีบสรุปว่า method generalize ไปยังเอกสารใหม่ เพราะ official split ไม่ได้ทดสอบจุดนั้นโดยตรง",
            "ถ้าทีมต้องการคุยเรื่อง document-level generalization จริง ต้องอ้างผลจาก split ที่เข้มกว่านี้ ไม่ใช่ official split",
        ]
    )

    figures = "\n".join(
        [
            '<div class="figure-grid">',
            figure_html(str(Path(overall_chart).relative_to(output_dir)), "กราฟแรกบอกว่า overlap เต็มที่ระดับ document แต่ลดลงมากในระดับ query และเกือบศูนย์ในระดับ page"),
            figure_html(str(Path(language_chart).relative_to(output_dir)), "กราฟที่สองช่วยให้ทีมเห็นว่า query overlap สูงต่างกันตามภาษา ขณะที่ page overlap แทบไม่มีทุกภาษา"),
            "</div>",
        ]
    )

    source_items = [
        f'<li><a href="{escape(rel)}">{escape(path)}</a></li>'
        for path, rel in source_files.items()
        if "split_audit" in path
    ]

    sections = [
        section_html(
            "คำถามที่ E0 ตอบ",
            "<p>E0 ตรวจว่า official split แยก train และ test ออกจากกันจริงที่ระดับใด เพื่อกำหนดกรอบการสื่อสารผลทดลองให้ถูกต้องตั้งแต่ต้น</p>",
        ),
        section_html(
            "ข้อค้นพบสำคัญ",
            findings + '<div class="callout"><strong>สรุปภาษากลางที่ควรใช้ต่อ:</strong> official Task 1 ควรถูกอธิบายว่าเป็น <strong>seen-document, unseen-query evaluation</strong> ไม่ใช่ unseen-document generalization</div>',
        ),
        section_html(
            "ตัวเลขที่ควรอ้างอิง",
            figures + html_table(overall_display),
        ),
        section_html(
            "มุมมองรายภาษา",
            "<p>ตารางแรกช่วยดู query overlap รายภาษา ส่วนตารางที่สองช่วยยืนยันว่า page overlap แทบไม่มีในทุกภาษา</p>"
            + html_table(query_table)
            + html_table(page_table),
        ),
        section_html(
            "ผลต่อการอ่านและการสื่อสารผล",
            implications,
        ),
        section_html(
            "แหล่งอ้างอิงที่ใช้สร้างหน้า E0",
            f"<p>{escape(interpretation_text.splitlines()[0])}</p><ul class=\"source-list\">" + "".join(source_items) + "</ul>",
        ),
    ]

    output_path = output_dir / E0_PAGE_NAME
    render_page(
        output_path=output_path,
        title="E0 — Official Split Audit",
        subtitle="สรุปสำหรับใช้ยืนยันว่า official split วัดการทำงานบนเอกสารเดิมที่มีคำถามใหม่ มากกว่าการ generalize ไปยังเอกสารใหม่",
        active_page=E0_PAGE_NAME,
        hero_cards=hero_cards,
        sections=sections,
    )

    summary = {
        "shared_documents": int(doc_row["overlap_count"]),
        "query_overlap_count": int(query_row["overlap_count"]),
        "query_overlap_rate_train": float(query_row["overlap_rate_train"]),
        "query_overlap_rate_test": float(query_row["overlap_rate_test"]),
        "page_overlap_count": int(page_row["overlap_count"]),
    }
    image_paths = [overall_chart, language_chart]
    return output_path, summary, image_paths


def build_e1_page(
    *,
    output_dir: Path,
    macro: pd.DataFrame,
    label_df: pd.DataFrame,
    sasb: pd.DataFrame,
    company: pd.DataFrame,
    evidence: pd.DataFrame,
    anomaly: pd.DataFrame,
    takeaways_text: str,
    source_files: dict[str, str],
) -> tuple[Path, dict[str, Any], list[str]]:
    images_dir = ensure_dir(output_dir / "assets" / "images")
    macro_chart = build_e1_macro_chart(macro, images_dir / "e1_macro_profile.png")
    label_chart = build_e1_label_chart(label_df, images_dir / "e1_label_mix.png")
    sparse_chart = build_e1_sparse_chart(sasb, anomaly, evidence, images_dir / "e1_sparse_signals.png")

    train_docs = int(macro.loc[macro["split"] == "train", "documents"].sum())
    test_docs = int(macro.loc[macro["split"] == "test", "documents"].sum())

    overall_label_mix = (
        label_df.groupby("label")["record_count"].sum().reindex(LABEL_ORDER, fill_value=0)
        / label_df["record_count"].sum()
    )

    taxonomy_counts = extract_taxonomy_counts(takeaways_text)
    coverage_line = ""
    if taxonomy_counts is not None:
        coverage_line = f"{taxonomy_counts[0]} topics / {taxonomy_counts[1]} metrics / {taxonomy_counts[2]} industries"
    else:
        coverage_line = f"{int(sasb['unique_topics'].sum())} topic-language counts"

    peak_company = company.sort_values("top_company_share", ascending=False).iloc[0]
    highest_missing_heading = anomaly.sort_values("missing_heading_rate", ascending=False).iloc[0]
    missing_industry_languages = sorted(sasb.loc[sasb["unique_industries"] == 0, "language"].tolist())
    missing_sasb_languages = sorted(sasb.loc[sasb["unique_sasb_standards"] == 0, "language"].tolist())
    fully_missing_heading_languages = sorted(
        anomaly.groupby("language")["missing_heading_rate"].apply(lambda series: bool((series == 1.0).all())).loc[lambda series: series].index.tolist()
    )
    document_page_languages = sorted(
        evidence.groupby("language")["document_page_number_present_rate"].max().loc[lambda series: series > 0.5].index.tolist()
    )

    sparse_summary = sasb.copy().set_index("language").reindex(LANGUAGES).reset_index()
    sparse_summary["heading missing both splits"] = sparse_summary["language"].isin(fully_missing_heading_languages)
    sparse_summary["doc page available"] = sparse_summary["language"].isin(document_page_languages)
    sparse_summary["ภาษา"] = sparse_summary["language"].map(LANGUAGE_LABELS)
    sparse_summary = sparse_summary[[
        "ภาษา",
        "unique_industries",
        "unique_sasb_standards",
        "unique_topics",
        "unique_metrics",
        "heading missing both splits",
        "doc page available",
    ]].rename(
        columns={
            "unique_industries": "Unique industries",
            "unique_sasb_standards": "Unique SASB standards",
            "unique_topics": "Unique topics",
            "unique_metrics": "Unique metrics",
        }
    )

    macro_table = macro.copy()
    macro_table["ภาษา"] = macro_table["language"].map(LANGUAGE_LABELS)
    macro_table = macro_table[[
        "split",
        "ภาษา",
        "documents",
        "subtask1_groups",
        "subtask2_records",
        "positive_page_records",
    ]].rename(
        columns={
            "split": "Split",
            "documents": "Documents",
            "subtask1_groups": "Subtask-1 groups",
            "subtask2_records": "Subtask-2 records",
            "positive_page_records": "Positive page records",
        }
    )

    concentration_table = company.copy()
    concentration_table["ภาษา"] = concentration_table["language"].map(LANGUAGE_LABELS)
    concentration_table["top_company_share_pct"] = concentration_table["top_company_share"].map(lambda value: round(100 * float(value), 1))
    concentration_table = concentration_table[["split", "ภาษา", "companies", "top_company_share_pct", "top3_company_share", "hhi"]].rename(
        columns={
            "split": "Split",
            "companies": "Companies",
            "top_company_share_pct": "Top company share (%)",
            "top3_company_share": "Top-3 company share",
            "hhi": "HHI",
        }
    )

    hero_cards = [
        card_html("ขนาดชุดข้อมูล", f"{train_docs} train / {test_docs} test", "จำนวน document entries ที่ใช้เป็นฐานของ data profile"),
        card_html("ภาพรวม label", f"Yes {100 * overall_label_mix['yes']:.1f}%", f"Partial {100 * overall_label_mix['yes but not complete']:.1f}% | No {100 * overall_label_mix['no']:.1f}%"),
        card_html("ความกว้างของ taxonomy", coverage_line, "ใช้บอกเพดานของความหลากหลายที่ข้อมูลครอบคลุม"),
        card_html("ภาษาที่ evidence ไม่พร้อม", format_language_list(fully_missing_heading_languages), "กลุ่มภาษาที่ต้องระวังเป็นพิเศษเวลาเทียบผล"),
    ]

    findings = bullets_html(
        [
            f"ในภาพรวม ชุดข้อมูลมีขนาดพอสมควร แต่สภาพข้อมูลไม่สมมาตรระหว่างภาษาอย่างชัดเจน",
            f"label mix รวมอยู่ที่ yes {100 * overall_label_mix['yes']:.1f}% | yes but not complete {100 * overall_label_mix['yes but not complete']:.1f}% | no {100 * overall_label_mix['no']:.1f}% ซึ่งเป็นภาพรวมที่ยังต้องแยกดูรายภาษาอีกชั้น",
            f"industry metadata หายเป็นกลุ่มใน {format_language_list(missing_industry_languages)} และ SASB-standard metadata หายเป็นกลุ่มใน {format_language_list(missing_sasb_languages)} ไม่ได้หายแบบกระจายเท่า ๆ กัน",
            f"Chinese, Korean, และ Thai ไม่มี heading_or_fragment ทั้งสอง split ขณะที่ {format_language_list(document_page_languages)} มี document page number พร้อมกว่าภาษาอื่นอย่างชัดเจน",
            f"สัญญาณ company concentration สูงสุดอยู่ที่ {LANGUAGE_LABELS[str(peak_company['language'])]} / {str(peak_company['split']).title()} ที่ top-company share {pct_text(float(peak_company['top_company_share']))}",
            f"missing heading สูงสุดอยู่ที่ {LANGUAGE_LABELS[str(highest_missing_heading['language'])]} / {str(highest_missing_heading['split']).title()} ที่ {pct_text(float(highest_missing_heading['missing_heading_rate']))}",
        ]
    )

    implications = bullets_html(
        [
            "เวลาทีมเห็น baseline ต่างกันตามภาษา ควรเช็กก่อนว่ากำลังเทียบภาษาที่อยู่ในสภาพข้อมูลใกล้กันหรือไม่",
            "วิธีที่พึ่ง heading, section text, หรือ metadata หนัก อาจเสียเปรียบเชิงโครงสร้างใน Chinese, Korean, และ Thai ตั้งแต่ก่อนเริ่มฝึกหรือประเมิน",
            "Thai เป็น outlier เชิงบวกในมิติ document page number จึงอาจได้ประโยชน์จากวิธีที่ใช้ page anchor มากกว่าภาษาอื่น",
        ]
    )

    figure_grid = "\n".join(
        [
            '<div class="figure-grid">',
            figure_html(str(Path(macro_chart).relative_to(output_dir)), "กราฟนี้ใช้ตอบว่าขนาดข้อมูลและจำนวน page records กระจายตัวอย่างไรตามภาษาและ split"),
            figure_html(str(Path(label_chart).relative_to(output_dir)), "กราฟนี้ใช้เตือนว่าภาษาต่าง ๆ ไม่ได้มี label mix เท่ากัน จึงไม่ควรอ่านคะแนนรวมแบบไร้ caveat"),
            figure_html(str(Path(sparse_chart).relative_to(output_dir)), "กราฟนี้ย้ำสัญญาณที่สำคัญที่สุดสำหรับงานภายใน: metadata availability และ evidence sparsity ไม่เท่ากันตามภาษา"),
            "</div>",
        ]
    )

    note_grid = "\n".join(
        [
            '<div class="note-grid">',
            note_card_html("สิ่งที่หน้า E1 ช่วยตัดสินใจ", "บอกว่าภาษาไหนพร้อมหรือไม่พร้อมสำหรับ baseline และควรระวังอะไรเป็นพิเศษ"),
            note_card_html("สิ่งที่หน้า E1 ไม่ได้สรุป", "หน้า E1 ไม่ได้ตัดสินว่า model ไหนดีกว่า และไม่ควรถูกใช้แทนผลทดลองจริง"),
            note_card_html("สิ่งที่ต้องยกไป E2", "ทุกตารางผลควรอ่านคู่กับ label imbalance, metadata sparsity, และ concentration"),
            "</div>",
        ]
    )

    source_items = [
        f'<li><a href="{escape(rel)}">{escape(path)}</a></li>'
        for path, rel in source_files.items()
        if "data_profile" in path
    ]

    sections = [
        section_html(
            "คำถามที่ E1 ตอบ",
            "<p>E1 ทำหน้าที่สรุปว่าข้อมูลของ official release พร้อมแค่ไหน ไม่สมดุลตรงไหน และข้อจำกัดใดควรถูกพกไปเวลาอ่านผล baseline</p>" + note_grid,
        ),
        section_html(
            "ข้อค้นพบสำคัญ",
            findings,
        ),
        section_html(
            "ตัวเลขและสัญญาณที่ควรดู",
            figure_grid,
        ),
        section_html(
            "ตารางอ้างอิงหลัก",
            "<p>ตารางแรกใช้คุยขนาดข้อมูลต่อภาษา ตารางที่สองชี้ภาษาที่ข้อมูลไม่พร้อม และตารางสุดท้ายเก็บ concentration signal ที่อาจทำให้ผลดูดีเกินจริง</p>"
            + html_table(macro_table)
            + html_table(sparse_summary)
            + html_table(concentration_table),
        ),
        section_html(
            "ผลต่อการอ่านผลทดลอง",
            implications,
        ),
        section_html(
            "แหล่งอ้างอิงที่ใช้สร้างหน้า E1",
            f"<p>{escape(takeaways_text.splitlines()[0])}</p><ul class=\"source-list\">" + "".join(source_items) + "</ul>",
        ),
    ]

    output_path = output_dir / E1_PAGE_NAME
    render_page(
        output_path=output_path,
        title="E1 — Data Profile",
        subtitle="สรุปสำหรับใช้ชี้ว่าภาษาไหนพร้อมหรือไม่พร้อม และความต่างของข้อมูลควรถูกพกไปเวลาอ่านผล baseline อย่างไร",
        active_page=E1_PAGE_NAME,
        hero_cards=hero_cards,
        sections=sections,
    )

    summary = {
        "train_docs": train_docs,
        "test_docs": test_docs,
        "fully_missing_heading_languages": fully_missing_heading_languages,
    }
    image_paths = [macro_chart, label_chart, sparse_chart]
    return output_path, summary, image_paths


def write_manifest(
    output_dir: Path,
    pages: dict[str, Path],
    image_paths: list[str],
    source_files: dict[str, str],
) -> Path:
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "pages": {name: str(path.relative_to(output_dir)) for name, path in pages.items()},
        "images": [str(Path(path).relative_to(output_dir)) for path in image_paths],
        "sources": source_files,
    }
    manifest_path = output_dir / "asset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    ensure_dir(output_dir)
    ensure_dir(output_dir / "assets" / "images")

    e0_paths = {
        "interpretation": SPLIT_AUDIT_DIR / "official_split_interpretation.md",
        "overall": SPLIT_AUDIT_DIR / "official_split_overlap_overall.csv",
        "by_language": SPLIT_AUDIT_DIR / "official_split_overlap_by_language.csv",
        "examples": SPLIT_AUDIT_DIR / "official_split_overlap_examples.csv",
    }
    e1_paths = {
        "takeaways": DATA_PROFILE_DIR / "paper_takeaways.md",
        "macro": DATA_PROFILE_DIR / "macro_dataset_summary.csv",
        "label": DATA_PROFILE_DIR / "label_distribution_by_language_split.csv",
        "coverage": DATA_PROFILE_DIR / "sasb_coverage_by_language.csv",
        "company": DATA_PROFILE_DIR / "company_concentration_by_language_split.csv",
        "evidence": DATA_PROFILE_DIR / "evidence_characteristics_by_language_split.csv",
        "anomaly": DATA_PROFILE_DIR / "anomaly_profile_by_language_split.csv",
    }

    all_sources = list(e0_paths.values()) + list(e1_paths.values())
    missing_sources = [repo_rel(path) for path in all_sources if not path.exists()]
    if missing_sources:
        raise FileNotFoundError(f"Missing canonical sources: {missing_sources}")

    source_files = copy_source_files(output_dir, all_sources)

    overall = pd.read_csv(e0_paths["overall"])
    by_language = pd.read_csv(e0_paths["by_language"])
    interpretation_text = read_markdown(e0_paths["interpretation"])

    macro = pd.read_csv(e1_paths["macro"])
    label_df = pd.read_csv(e1_paths["label"])
    sasb = pd.read_csv(e1_paths["coverage"])
    company = pd.read_csv(e1_paths["company"])
    evidence = pd.read_csv(e1_paths["evidence"])
    anomaly = pd.read_csv(e1_paths["anomaly"])
    takeaways_text = read_markdown(e1_paths["takeaways"])

    e0_page, e0_summary, e0_images = build_e0_page(
        output_dir=output_dir,
        overall=overall,
        by_language=by_language,
        interpretation_text=interpretation_text,
        source_files=source_files,
    )
    e1_page, e1_summary, e1_images = build_e1_page(
        output_dir=output_dir,
        macro=macro,
        label_df=label_df,
        sasb=sasb,
        company=company,
        evidence=evidence,
        anomaly=anomaly,
        takeaways_text=takeaways_text,
        source_files=source_files,
    )
    index_page = build_index_page(
        output_dir=output_dir,
        e0_summary=e0_summary,
        e1_summary=e1_summary,
        source_files=source_files,
    )

    manifest_path = write_manifest(
        output_dir=output_dir,
        pages={"index": index_page, "e0": e0_page, "e1": e1_page},
        image_paths=e0_images + e1_images,
        source_files=source_files,
    )

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "pages": {
                    "index": str(index_page),
                    "e0": str(e0_page),
                    "e1": str(e1_page),
                },
                "manifest": str(manifest_path),
                "image_count": len(e0_images) + len(e1_images),
                "source_count": len(source_files),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()