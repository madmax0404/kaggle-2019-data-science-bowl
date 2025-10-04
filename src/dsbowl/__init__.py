"""Core package for the 2019 Data Science Bowl portfolio project."""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("2019-data-science-bowl")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

DEFAULT_DATA_DIR = "data/raw"
