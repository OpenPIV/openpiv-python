from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("OpenPIV")
except PackageNotFoundError:  # not installed (e.g. running from a raw source tree)
    __version__ = "unknown"


def __getattr__(name):
    if name == "PIVResult":
        from openpiv.result import PIVResult

        return PIVResult
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def test():
    import pytest

    pytest.main()
