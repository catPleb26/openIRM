"""Use the installed distribution version for the API, CLI and experiment records."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("openirm")
except PackageNotFoundError:
    __version__ = "source"
