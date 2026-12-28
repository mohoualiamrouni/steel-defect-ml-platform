"""The severity model that an earlier campaign taught, registered with the images that taught it.

A severity model learns from defects whose severity was measured. In the simulation these are the
images of the simulator's pool (:func:`steeldefect_decision.truth.taught_images`), and the
measurements the severities that the simulator drew. This is the one place where what makes a plan
meets the truth: the decision step (:mod:`steeldefect_decision.step`) loads the registered model
and reads no severity.

The images go to the contract's ``steeldefect.model_training_images``, as a head's do: the contract
then reports a severity model taught by an image of the test or of the A/B slice.
"""
from __future__ import annotations

import inspect
from typing import Mapping, Optional

from steeldefect_decision import regret, severity, truth
from steeldefect_loop.training import write_manifest
from steeldefect_simulator.coils import SOURCE_VERSION

#: The registered severity model of the loop.
MODEL_NAME = "steeldefect_severity"


def register(model: severity.SeverityModel, model_name: str = MODEL_NAME,
             experiment_id: Optional[str] = None) -> int:
    """Log ``model`` in an MLflow run of its own, with its digest and the source of the severities
    that taught it, and register it; its registry version."""
    import mlflow

    with mlflow.start_run(experiment_id=experiment_id, run_name=model_name):
        mlflow.set_tags({"severity_model_sha256": model.sha256, "source_version": SOURCE_VERSION})
        mlflow.log_params({"alpha": severity.ALPHA, "splits": len(model.splits),
                           "calibration_share": severity.CALIBRATION_SHARE,
                           "classes": ", ".join(model.class_names)})
        parameters = inspect.signature(mlflow.sklearn.log_model).parameters
        where = {"name": "model"} if "name" in parameters else {"artifact_path": "model"}
        info = mlflow.sklearn.log_model(model, serialization_format="cloudpickle",
                                        registered_model_name=model_name, **where)
        version = getattr(info, "registered_model_version", None)
        if version is None:   # MLflow versions whose ModelInfo does not carry it
            run_id = mlflow.active_run().info.run_id
            found = mlflow.tracking.MlflowClient().search_model_versions(
                f"name = '{model_name}' and run_id = '{run_id}'")
            version = max(int(v.version) for v in found)
    return int(version)


def teach(store, world, frames: Mapping, model_name: str = MODEL_NAME,
          experiment_id: Optional[str] = None) -> int:
    """Fit the severity model on what the simulator's pool measured, on the world's layout;
    register it, and write to the store which images taught it. Its registry version."""
    images = truth.taught_images(frames, world.alpha)
    version = register(regret.taught_model(images), model_name, experiment_id)
    write_manifest(store, world, model_name, version, sorted(images.image_id))
    return version
