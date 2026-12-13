"""Check the exact pair of distributions built from this checkout (Python 3.11+)."""

import argparse
import re
import tarfile
import zipfile
from pathlib import Path

import tomllib
import yaml

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 100_000_000  # Conservative bound for PyPI's default 100 MB per file.


def check_citation(citation, project):
    """Keep the software record and the preferred paper aligned with PyPI."""
    record = yaml.safe_load(citation)
    if (
        record["version"] != project["version"]
        or record["license"] != project["license"]
        or record["repository-code"] != project["urls"]["Repository"]
    ):
        raise ValueError("CITATION.cff software metadata differs from pyproject.toml")
    article = record["preferred-citation"]
    if (
        article["type"] != "article"
        or f"https://doi.org/{article['doi']}" != project["urls"]["Paper"]
    ):
        raise ValueError("CITATION.cff must prefer the paper linked on PyPI")


def check_dist(directory, tag=None):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    version = project["version"]
    if tag is not None and (
        tag != f"v{version}" or not re.fullmatch(r"v\d+\.\d+\.\d+", tag)
    ):
        raise ValueError(f"Expected stable release tag v{version}, got {tag!r}")

    stem = f"openirm-{version}"
    wheel = directory / f"{stem}-py3-none-any.whl"
    source = directory / f"{stem}.tar.gz"
    if set(directory.iterdir()) != {wheel, source}:
        raise ValueError(f"Expected only {wheel.name} and {source.name} in {directory}")
    for path in (wheel, source):
        size = path.stat().st_size
        print(f"{path.name}  {size:,} bytes")
        if size > MAX_BYTES:
            raise ValueError(f"{path} exceeds the single-file size limit")

    package = ROOT / "openirm"
    files = [
        *package.glob("*.py"),
        *package.glob("data/*.csv"),
        *package.glob("data/*.npz"),
    ]
    with zipfile.ZipFile(wheel) as whl, tarfile.open(source) as sdist:
        for path in files:
            name = path.relative_to(ROOT).as_posix()
            expected = path.read_bytes()
            if (
                whl.read(name) != expected
                or sdist.extractfile(f"{stem}/{name}").read() != expected
            ):
                raise ValueError(f"Distribution content mismatch for {name}")
        whl.getinfo(f"{stem}.dist-info/licenses/LICENSE")
        citation = (ROOT / "CITATION.cff").read_bytes()
        check_citation(citation, project)
        if (
            whl.read(f"{stem}.data/data/share/doc/openirm/CITATION.cff") != citation
            or sdist.extractfile(f"{stem}/CITATION.cff").read() != citation
        ):
            raise ValueError("Citation differs from CITATION.cff")
        for name in (
            "LICENSE",
            "docs/PYPI.md",
            "examples/python/how_to_openIRM.ipynb",
            "examples/R/how_to_openIRM.Rmd",
        ):
            sdist.getmember(f"{stem}/{name}")
    print(f"Verified {len(files)} package files in both archives")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tag", help="Require a matching stable release tag")
    args = parser.parse_args()
    check_dist(args.directory, args.tag)
