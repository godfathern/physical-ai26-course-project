"""DIAGNOSTIC / PRESENTATION ONLY. Dev-wide variant of toy_blocks_showcam_eval.py (block positions over the wide
region, Layout C excluded) with the same extra third-person camera. See that file for details."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toy_blocks_showcam_eval  # noqa: E402,F401  (registers both showcam tasks)

TASK_ID = "Diag-ToyBlocks-ShowcamWide-v0"
