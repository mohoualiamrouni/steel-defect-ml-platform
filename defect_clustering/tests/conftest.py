"""Fixtures of the defect_clustering tests."""
import pytest

from defect_clustering.tests.synthetic_set import small_config


@pytest.fixture(scope="session")
def small_synthetic_set(tmp_path_factory):
    """The directory of a small synthetic set, generated once per session."""
    from defect_clustering.data.generate_synthetic_data import ensure_synthetic_data

    syn = tmp_path_factory.mktemp("synthetic")
    assert ensure_synthetic_data(small_config(syn)) is True
    return syn
