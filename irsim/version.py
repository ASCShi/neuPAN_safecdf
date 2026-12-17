import importlib.metadata

try:
    __version__ = importlib.metadata.version("ir-sim")
except importlib.metadata.PackageNotFoundError:
    __version__ = "2.12.1"
