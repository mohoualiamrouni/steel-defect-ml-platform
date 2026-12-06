"""Every category of a plot gets a colour of its own."""
import matplotlib
import numpy as np
import pytest

from defect_clustering.clustering import advanced_viz as defect_viz
from defect_clustering.clustering.colors import categorical_colors as defect_colors
from flatness_clustering.clustering import advanced_viz as flatness_viz
from flatness_clustering.clustering import report as flatness_report
from flatness_clustering.clustering.colors import categorical_colors as flatness_colors


@pytest.mark.parametrize("colors", [flatness_colors, defect_colors], ids=["flatness", "defect"])
@pytest.mark.parametrize("n", [0, 1, 2, 9, 10, 11, 14, 20, 21, 28, 60, 61, 100])
def test_n_categories_get_n_distinct_colours(colors, n):
    rgba = colors(n)
    assert rgba.shape == (n, 4)
    assert len({tuple(np.round(c, 6)) for c in rgba}) == n


def test_both_packages_ship_the_same_module():
    import inspect

    from defect_clustering.clustering import colors as defect_module
    from flatness_clustering.clustering import colors as flatness_module
    assert inspect.getsource(flatness_module) == inspect.getsource(defect_module)


def test_up_to_ten_categories_keep_tab10():
    np.testing.assert_allclose(flatness_colors(4)[:, :3],
                               np.array(matplotlib.colormaps["tab10"].colors[:4]))


@pytest.mark.parametrize("cluster_colors", [flatness_viz._cluster_colors,
                                            flatness_report._cluster_colors,
                                            defect_viz._cluster_colors],
                         ids=["flatness viz", "flatness report", "defect viz"])
def test_the_pipelines_fourteen_clusters_get_fourteen_colours(cluster_colors):
    # tab10 resampled to 14 colours gave 10 distinct ones: four pairs of clusters shared one.
    assert len({tuple(np.round(c, 6)) for c in cluster_colors(14)}) == 14
