"""Shared fixture discovery.

``review_pipeline/data/`` is git-ignored, so corpus-wide tests must skip cleanly when it is
absent. ``data/test/`` IS tracked and serves as the always-present smoke fixture.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PKG = ROOT / "review_pipeline"
CORPUS_A = PKG / "data" / "mds_a"
CORPUS_R = PKG / "data" / "mds_r"
SMOKE = PKG / "data" / "test"
GOLDEN = CORPUS_A / "100.md"


def corpus_files(limit: int | None = None) -> list[Path]:
    files = sorted(CORPUS_A.glob("*.md")) + sorted(CORPUS_R.glob("*.md"))
    return files[:limit] if limit else files


def smoke_files() -> list[Path]:
    return sorted(SMOKE.glob("*.md"))


def any_paper() -> Path | None:
    if GOLDEN.exists():
        return GOLDEN
    files = corpus_files(1) or smoke_files()
    return files[0] if files else None


requires_corpus = unittest.skipUnless(CORPUS_A.exists(), "paper corpus not available")
requires_golden = unittest.skipUnless(GOLDEN.exists(), "golden fixture 100.md not available")
requires_any = unittest.skipUnless(any_paper() is not None, "no paper markdown available")


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")
