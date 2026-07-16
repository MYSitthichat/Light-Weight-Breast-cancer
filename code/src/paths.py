"""Shared path utilities for work1 experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

WORK1_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = WORK1_ROOT.parent


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_from_work1(relative: str | Path) -> Path:
    return (WORK1_ROOT / relative).resolve()


def to_project_relative(path: Path) -> str:
    """Store paths relative to Paper-Project root using forward slashes."""
    resolved = path.resolve()
    return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
