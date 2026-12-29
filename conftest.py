"""Settings shared by every test suite of the repository.

The tests write figures to files and show none, so they draw with Agg, whatever backend
the machine defaults to (a desktop may default to Qt or Tk). Library modules leave the
backend to their caller.

The repository's command-line scripts live in ``scripts/`` and the runners in
``experiments/neu/`` (the NEU-DET experiments) and ``experiments/strips/`` (the other public
sets), outside any package: their folders are put on the import path so that the tests import
them by name.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent
for folder in (ROOT / "scripts", ROOT / "experiments" / "neu", ROOT / "experiments" / "strips"):
    sys.path.append(str(folder))   # after the libraries
