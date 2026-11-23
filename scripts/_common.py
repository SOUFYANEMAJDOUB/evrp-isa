"""Helpers shared by the step scripts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--profile", default=None, help="smoke | pilot | full")
    return p


def banner(title: str) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72, flush=True)
