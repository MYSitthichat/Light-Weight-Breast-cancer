"""Path utilities for bach_improve experiment package.

Layout expected on the training machine:

  1_Light-weight/                 <- LIGHTWEIGHT_ROOT (shared metadata/splits)
    metadata/
    splits/
    results/                      <- vanilla V0 (read-only reference)
    bach_improve/                 <- EXP_ROOT (this package; copy this folder)
      code/
      configs/
      results/                    <- M1 / M1N outputs written here
      logs/
    ../data/                      <- PROJECT_ROOT/data (IDC + BACH images)

Image paths inside CSVs are relative to PROJECT_ROOT (parent of 1_Light-weight).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

EXP_ROOT = Path(__file__).resolve().parents[2]  # .../bach_improve
LIGHTWEIGHT_ROOT = EXP_ROOT.parent  # .../1_Light-weight
PROJECT_ROOT = LIGHTWEIGHT_ROOT.parent  # Paper-Project (or 1_New_model_again) root
WORK1_ROOT = LIGHTWEIGHT_ROOT  # alias for shared metadata/splits helpers


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_from_lightweight(relative: str | Path) -> Path:
    return (LIGHTWEIGHT_ROOT / relative).resolve()


def resolve_from_exp(relative: str | Path) -> Path:
    return (EXP_ROOT / relative).resolve()


# Back-compat name used by copied modules
def resolve_from_work1(relative: str | Path) -> Path:
    return resolve_from_lightweight(relative)


def to_project_relative(path: Path) -> str:
    resolved = path.resolve()
    return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
