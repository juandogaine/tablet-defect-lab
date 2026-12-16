"""Tablet Defect Lab: synthetic tablet defect images and CNN resolution experiments.

Quick use::

    from tablet_defect_lab import generate_dataset, run_experiment
    generate_dataset("dataset", images_per_class=200)
    result = run_experiment(64, data_dir="dataset", out_dir="outputs")

TensorFlow is imported only when a model-related name is first used.
"""
from .constants import CLASSES

__version__ = "0.1.0"

__all__ = [
    "CLASSES",
    "generate_tablet_image",
    "generate_dataset",
    "dataset_status",
    "ensure_dataset",
    "load_images",
    "load_split",
    "build_cnn",
    "run_experiment",
    "predict_images",
]

_LAZY = {
    "generate_tablet_image": "synthetic",
    "generate_dataset": "synthetic",
    "dataset_status": "synthetic",
    "ensure_dataset": "synthetic",
    "load_images": "data",
    "load_split": "data",
    "build_cnn": "model",
    "run_experiment": "experiment",
    "predict_images": "predict",
}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        module = importlib.import_module(f".{_LAZY[name]}", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
