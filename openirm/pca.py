"""Centered, unscaled principal components of decimal yield curve levels."""

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np

from .inputs import DATA, numeric_rows
from .market import NSS_FIELDS, nss_basis, source_files

TENORS = tuple(np.arange(1, 109) * 0.25)


def _grid(tenors):
    t = np.asarray(tenors, dtype=float)
    if (
        t.ndim != 1
        or t.size < 3
        or not np.isfinite(t).all()
        or t[0] <= 0
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Expected at least three increasing positive tenors in years")
    return t


@dataclass(frozen=True, eq=False)
class YieldPCA:
    """Three columns of orthonormal loadings, with in-sample fit diagnostics."""

    tenors: np.ndarray
    mean: np.ndarray
    loadings: np.ndarray
    explained_variance_ratio: np.ndarray
    observations: int
    start: str | None = None
    end: str | None = None

    def __post_init__(self):
        n = len(_grid(self.tenors))
        for name, shape in (
            ("tenors", (n,)),
            ("mean", (n,)),
            ("loadings", (n, 3)),
            ("explained_variance_ratio", (3,)),
        ):
            a = np.array(getattr(self, name), dtype=float, copy=True)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Invalid PCA {name}")
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        if not np.allclose(
            self.loadings.T @ self.loadings, np.eye(3), atol=1e-10, rtol=0
        ):
            raise ValueError("PCA loadings must be orthonormal")
        v = self.explained_variance_ratio
        if (
            not isinstance(self.observations, int)
            or self.observations < 4
            or np.any(v <= 0)
            or v.sum() > 1 + 1e-12
            or np.any(np.diff(v) > 0)
        ):
            raise ValueError("Invalid PCA sample size or explained variance")
        if (self.start is None) != (self.end is None) or (
            self.start is not None
            and date.fromisoformat(self.start) > date.fromisoformat(self.end)
        ):
            raise ValueError("Invalid PCA sample period")

    def transform(self, yields):
        """Project one curve or a row matrix onto the three components."""
        y = np.asarray(yields, dtype=float)
        if y.shape[-1:] != self.mean.shape or not np.isfinite(y).all():
            raise ValueError("Expected finite yields on the fitted grid")
        return (y - self.mean) @ self.loadings

    def inverse_transform(self, scores):
        return self.mean + np.asarray(scores) @ self.loadings.T

    def to_json(self, path):
        """Save the fit and return the SHA-256 digest for Parameters.pca_sha256."""
        data = {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in vars(self).items()
        }
        raw = json.dumps(
            {"format": 1, **data}, allow_nan=False, sort_keys=True
        ).encode()
        Path(path).write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def from_json(cls, path, *, sha256=None):
        raw = Path(path).read_bytes()
        if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("PCA file does not match pca_sha256")
        data = json.loads(raw)
        if not isinstance(data, dict) or data.pop("format", None) != 1:
            raise ValueError("Unknown PCA file format")
        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError("Invalid PCA file") from exc


def fit_yield_pca(yields, tenors=TENORS):
    """Fit three components to observations by tenor, in decimal rates."""
    t = _grid(tenors)
    y = np.asarray(yields, dtype=float)
    if y.ndim != 2 or y.shape[1] != len(t) or len(y) < 4 or not np.isfinite(y).all():
        raise ValueError("Expected at least four finite curves on the tenor grid")
    mean = y.mean(axis=0)
    centered = y - mean
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    if singular[2] <= np.finfo(float).eps * max(y.shape) * singular[0]:
        raise ValueError("Yield history has fewer than three independent components")
    loadings = vt[:3].T
    # Match MATLAB's sign convention, important for the asymmetric PC1 shock.
    loadings *= np.sign(loadings[np.abs(loadings).argmax(axis=0), np.arange(3)])
    variance = singular**2
    return YieldPCA(t, mean, loadings, variance[:3] / variance.sum(), len(y))


def fit_source_pca(
    source="OIS_1", *, market_inputs=DATA, start=None, end=None, tenors=TENORS
):
    """Use all NSS observations in the inclusive ISO date range."""
    path = Path(market_inputs) / source_files(source)[1]
    rows = numeric_rows(path, NSS_FIELDS, dated=True)
    lo = date.fromisoformat(start) if start is not None else min(rows)
    hi = date.fromisoformat(end) if end is not None else max(rows)
    days = [day for day in rows if lo <= day <= hi]
    if len(days) < 4:
        raise ValueError("PCA period must contain at least four curves")
    t = _grid(tenors)
    params = np.asarray([rows[d] for d in days])
    if np.any(params[:, 4:] <= 0):
        raise ValueError("Expected positive NSS times")
    curves = [nss_basis(t, *v[4:]) @ v[:4] / 100 for v in params]
    return replace(
        fit_yield_pca(curves, t), start=days[0].isoformat(), end=days[-1].isoformat()
    )
