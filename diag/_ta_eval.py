"""Load the course's graded evaluation file unchanged, so diagnostic variants can subclass it.

The diagnostic tasks in this folder are NOT the graded evaluation. Each one imports
eval/toy_blocks_collection_eval.py as-is and overrides exactly one thing, so every other
setting (scene, camera, lighting, robot, success ranges) stays identical to the graded task.
"""
import importlib.util
import sys
from pathlib import Path

_TA_PATH = Path(__file__).resolve().parents[1] / "eval" / "toy_blocks_collection_eval.py"
_NAME = "_ta_toy_blocks_collection_eval"

if _NAME in sys.modules:
    ta = sys.modules[_NAME]
else:
    _spec = importlib.util.spec_from_file_location(_NAME, _TA_PATH)
    ta = importlib.util.module_from_spec(_spec)
    sys.modules[_NAME] = ta
    _spec.loader.exec_module(ta)
