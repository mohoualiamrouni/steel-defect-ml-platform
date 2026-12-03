"""Settings shared by every test suite of the repository.

The tests write figures to files and show none, so they draw with Agg, whatever backend
the machine defaults to (a desktop may default to Qt or Tk). Library modules leave the
backend to their caller.
"""
import matplotlib

matplotlib.use("Agg")
