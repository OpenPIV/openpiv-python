from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("OpenPIV")
except PackageNotFoundError:  # not installed (e.g. running from a raw source tree)
    __version__ = "unknown"


def test():
    import pytest

    pytest.main()
