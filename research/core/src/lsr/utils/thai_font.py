# -*- coding: utf-8 -*-
"""
thai_font.py
============
Configure matplotlib to render mixed Thai + Latin text correctly.

Usage (once, in a notebook setup cell)::

    from lsr.utils.thai_font import configure_thai_font
    configure_thai_font()

Strategy
--------
matplotlib's per-glyph cross-family fallback is unreliable in practice:
putting Times New Roman first and TH Sarabun New second still raises
"Glyph XXXX missing from font(s) Times New Roman" warnings, because
matplotlib attempts to render the *whole* text item from the *first* font
and only issues a warning — it does not silently fall back per-glyph for
the standard Agg/PNG renderer.

The only reliable approach is:
  - Use TH Sarabun New (or equivalent) as the **primary** font.
  - TH Sarabun New ships with a full Latin glyph set, so English text
    renders cleanly too.  The visual difference from Times New Roman for
    Latin characters is negligible in plot labels.
  - Set font.family = "sans-serif" (TH Sarabun New is a sans-serif design)
    and prepend it to the sans-serif list.

Thai font priority
------------------
1. TH Sarabun New  - ships with MS Office on Windows; clean, legible
2. TH Sarabun      - older variant, sometimes present without Office
3. Noto Sans Thai  - free Google font
4. Tahoma          - partial Thai coverage fallback
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.font_manager as fm


_THAI_FONT_PRIORITY = [
    "TH Sarabun New",
    "TH Sarabun",
    "Noto Sans Thai",
    "Noto Sans Thai UI",
    "Tahoma",
]

# Project-local fonts directory (works regardless of system font installation)
_PROJECT_FONTS_DIR = (
    Path(__file__).resolve()          # .../src/lsr/utils/thai_font.py
    .parent.parent.parent.parent      # project root
    / "experiments" / "fonts"
)

_active_font: Optional[str] = None


def _register_project_fonts() -> int:
    """
    Walk experiments/fonts/ and register every .ttf / .otf file with
    matplotlib's font manager so they are available by family name
    without being installed system-wide.

    Returns the number of font files registered.
    """
    if not _PROJECT_FONTS_DIR.exists():
        return 0

    count = 0
    for pattern in ("*.[tT][tT][fF]", "*.[oO][tT][fF]"):
        for font_file in _PROJECT_FONTS_DIR.rglob(pattern):
            # Skip macOS metadata files (._filename) inside __MACOSX/
            if font_file.name.startswith("._") or "__MACOSX" in font_file.parts:
                continue
            try:
                fm.fontManager.addfont(str(font_file))
                count += 1
            except Exception:
                pass  # silently skip corrupt / unreadable font files

    return count


def _find_thai_font() -> Optional[str]:
    available = {f.name for f in fm.fontManager.ttflist}
    for name in _THAI_FONT_PRIORITY:
        if name in available:
            return name
    return None


_LATIN_SERIF_PRIORITY = [
    "Times New Roman",
    "Georgia",
    "Palatino Linotype",
    "Palatino",
]


def _find_latin_serif_fonts() -> list[str]:
    """Return available Latin serif fonts from the priority list (unused but kept for reference)."""
    available = {f.name for f in fm.fontManager.ttflist}
    return [name for name in _LATIN_SERIF_PRIORITY if name in available]


def configure_thai_font(verbose: bool = True) -> Optional[str]:
    """
    Register project-local fonts, pick the best Thai-capable font,
    and apply it globally via matplotlib rcParams.
    """
    global _active_font

    # Step 1: register project-local fonts directly into the live font manager.
    # addfont() appends to ttflist immediately — no cache rebuild needed.
    n_registered = _register_project_fonts()
    if verbose and n_registered > 0:
        print(f"   Registered {n_registered} font file(s) from {_PROJECT_FONTS_DIR}")

    # Step 2: pick best available Thai font (project fonts are now in ttflist)
    font = _find_thai_font()

    if font is None:
        if verbose:
            print(
                "WARNING: No Thai font found.\n"
                "Thai characters will render as boxes.\n"
                "\n"
                "To fix: place .ttf files in:\n"
                f"  {_PROJECT_FONTS_DIR / 'THSarabunNew'}\n"
                "Download from: https://www.f0nt.com/release/th-sarabun-new/\n"
                "Then restart the kernel.\n"
            )
        return None

    # Strategy: use TH Sarabun New (or equivalent) as the PRIMARY font.
    #
    # matplotlib's per-glyph cross-family fallback does not work reliably for
    # the standard PNG/Agg renderer: putting Times New Roman first still raises
    # "Glyph XXXX missing from font(s) Times New Roman" for every Thai glyph.
    # TH Sarabun New ships with a complete Latin glyph set, so English labels
    # render cleanly.  We keep DejaVu Sans as a final unicode safety net.
    sans_stack = [font, "DejaVu Sans"]

    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = sans_stack
    matplotlib.rcParams["axes.unicode_minus"] = False
    _active_font = font

    if verbose:
        print(f"Fonts configured: '{font}' (primary — covers both Thai & Latin)")
        if font == "Tahoma":
            print("WARNING: Tahoma has partial Thai coverage only.")
            print(f"Place TH Sarabun New .ttf files in: {_PROJECT_FONTS_DIR / 'THSarabunNew'}")

    return font


def get_active_font() -> Optional[str]:
    """Return the currently active Thai font name, or None if not configured."""
    return _active_font


def thai_preview(text: str, max_chars: int = 15) -> str:
    """
    Shorten text to at most max_chars characters for use inside plot labels.
    Thai characters are wider than Latin ones, so the default cap is
    smaller than the usual 30-char Latin preview.
    """
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."