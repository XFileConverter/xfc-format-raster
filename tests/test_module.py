import importlib
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def manifest() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)


def test_identity() -> None:
    xfc = manifest()["tool"]["xfc"]
    assert xfc["id"] == "fmt.raster"
    assert xfc["kind"] == "format"


def test_package_imports() -> None:
    importlib.import_module("xfc_format_raster")
