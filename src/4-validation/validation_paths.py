"""Resolve experiment inputs and training artifacts for the evaluation scripts."""

import sys
from pathlib import Path

TRAINING_SCRIPTS = Path(__file__).resolve().parent.parent / "3-training"
sys.path.insert(0, str(TRAINING_SCRIPTS))

from prepare_inputs import DETECTORS, RUNS, TRAINING, dump, load_json

INPUTS = TRAINING / "inputs"
DEFAULT_OUTPUT = TRAINING.parent / "validation" / ("reference" if RUNS == TRAINING / "runs" else RUNS.name)
