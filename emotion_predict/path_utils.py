'Core module for persona-aware text emotion recognition.'

from __future__ import annotations

import sys
from pathlib import Path


def project_root() -> Path:
    'English documentation.'
    return Path(__file__).resolve().parents[1]


def ensure_project_root_on_path() -> Path:
    'English documentation.'
    root = project_root()
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.append(root_text)
    return root
