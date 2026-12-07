"""A small synthetic set for the tests: a few hundred images instead of 20,000."""
from defect_clustering.config import DefectClusteringConfig

SMALL = dict(synthetic_n_total=300, synthetic_n_groups=10, synthetic_cnn_dim=48,
             synthetic_mask_size=32, synthetic_random_state=0)


def small_config(syn, out=None, **overrides) -> DefectClusteringConfig:
    """A configuration that reads the synthetic set of directory *syn*, with a
    training workload cut to seconds."""
    kwargs = dict(
        synthetic_dir=str(syn), cnn_features_pickle=str(syn / "cnn_features.pkl"),
        masks_dir=str(syn / "masks"), metadata_csv=str(syn / "metadata.csv"),
        output_dir=str(out or syn / "out"), target_k=6, k_range=(3, 8),
        gap_n_references=2, ablation_n_seeds=1, ablation_n_bootstrap=0, n_jobs=1, **SMALL)
    kwargs.update(overrides)
    return DefectClusteringConfig(**kwargs)
