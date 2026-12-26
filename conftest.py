"""Settings shared by every test suite of the repository.

The tests write figures to files and show none, so they draw with Agg, whatever backend
the machine defaults to (a desktop may default to Qt or Tk). Library modules leave the
backend to their caller.

The repository's command-line scripts live in ``scripts/``, outside any package: their folder
is put on the import path so that the tests import them by name.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
sys.path.append(str(Path(__file__).resolve().parent / "scripts"))   # after the libraries
