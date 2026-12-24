"""The CI stand-in model, packaged once for the whole session (about half a minute: the export
of the ViT-S/14)."""
import pytest


@pytest.fixture(scope="session")
def ci_folder(tmp_path_factory):
    from steeldefect_serving import ci_model

    folder = tmp_path_factory.mktemp("serving") / "model"
    ci_model.package_ci(folder)
    return folder


@pytest.fixture(scope="session")
def ci_model_loaded(ci_folder):
    from steeldefect_serving.runtime import ServedModel, SessionConfig

    return ServedModel.load(ci_folder, SessionConfig(intra_op_threads=2))


@pytest.fixture(scope="session")
def stand_in():
    from steeldefect_serving import ci_model

    return ci_model.stand_in_backbone(0)
