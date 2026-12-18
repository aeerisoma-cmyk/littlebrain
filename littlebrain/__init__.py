"""littlebrain: watch a tiny neural network learn, in your terminal."""

__version__ = "1.0.0"

from .net import MLP
from .data import make_dataset, DATASETS

__all__ = ["MLP", "make_dataset", "DATASETS", "__version__"]
