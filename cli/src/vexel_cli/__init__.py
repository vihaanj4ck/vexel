"""Vexel CLI — deterministic context pruning for LLM agent loops."""

from importlib.metadata import PackageNotFoundError, version as _dist_version


def _read_version() -> str:
    try:
        return _dist_version("vexel-cli")
    except PackageNotFoundError:  # running from a source checkout that is not installed
        return "0.0.0+unknown"


__version__ = _read_version()
