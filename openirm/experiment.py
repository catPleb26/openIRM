"""Reproducible stream keys, experiment manifests and transactional recovery."""

import hashlib
import io
import json
import platform
import sqlite3
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import numpy as np
import scipy

from .diagnostics import Diagnostics, Estimate
from .inputs import tables
from .market import CALIBRATIONS

BATCH_SIZE = 2048


def scenario_stream(identifier):
    """Preserve historical stream indices and give named scenarios stable keys."""
    name = str(identifier)
    if not name or name.strip() != name:
        raise ValueError("Expected a nonempty scenario_id without surrounding spaces")
    if name.isascii() and name.isdecimal():
        if len(name) > 10 or str(int(name)) != name or int(name) >= 2**32:
            raise ValueError(
                "Numeric scenario_id must be a canonical unsigned 32-bit integer"
            )
        return int(name)
    return 2**32 + int.from_bytes(hashlib.sha256(name.encode()).digest()[:16], "big")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_arrays(arrays):
    digest = hashlib.sha256()
    for array in arrays:
        data = np.ascontiguousarray(array)
        digest.update(str((data.dtype.str, data.shape)).encode())
        digest.update(data)
    return digest.hexdigest()


def _revision():
    root = Path(__file__).resolve().parents[1]
    if (root / ".git").exists():
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                text=True,
                timeout=3,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def _software():
    root = Path(__file__).parent
    sources = {p.name: _hash_file(p) for p in root.glob("*.py")}
    try:
        release = version("openirm")
    except PackageNotFoundError:
        release = "source"
    return {
        "openirm": release,
        "source_sha256": _digest(_json(sources).encode()),
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def specification(
    model,
    stage,
    seed,
    scheme,
    methods,
    counts,
    market_inputs,
    reporting,
    *,
    p_file=None,
    book=None,
):
    """Hash effective model inputs as well as external calibration files."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    p = model.parameters
    inputs = {
        "market_files": {
            name: _hash_file(Path(market_inputs) / name)
            for name in (*CALIBRATIONS[p.calib_source], "stock_params.csv")
        },
        "market": asdict(model.market),
        "opening_book_sha256": _hash_arrays(vars(model.book).values()),
        "opening_balance_sha256": _hash_arrays(vars(model.balance).values()),
        "tables_sha256": _hash_arrays(tables()),
    }
    if model.history_id:
        inputs["history"] = {
            "id": model.history_id,
            "date_convention": "preceding" if model.history_replay else "observed",
        }
    if p.pca_sha256 is not None:
        inputs["market_files"]["pca.json"] = p.pca_sha256
    if p_file is not None:
        inputs["p_csv_sha256"] = _hash_file(p_file)
    if book is not None:
        inputs["year_one_book_sha256"] = _hash_arrays(vars(book).values())
    return {
        "format": 1,
        "stage": stage,
        "day": model.day.isoformat(),
        "seed": int(seed),
        "scheme": scheme,
        "methods": methods,
        "counts": counts,
        "parameters": p.settings(),
        "reporting": {
            **reporting.options(),
            "cohorts": [int(index) for index in reporting.cohorts],
        },
        "inputs": inputs,
        "software": _software(),
        "streams": {
            "bit_generator": type(np.random.default_rng(0).bit_generator).__name__,
            "batch_size": BATCH_SIZE,
            "scenario_key": "scenario_id-v1",
            "draw_columns": "r1..rN",
        },
    }


def write_json(path, data):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staged.replace(path)


def _verify_files(root, files):
    for name, expected in files.items():
        path = root / name
        if path.name != name or not path.is_file() or _hash_file(path) != expected:
            raise ValueError(f"Missing or modified experiment output {name}")


def load_metadata(path, *, verify_outputs=False):
    """Read an experiment manifest and optionally verify every published file."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError("Invalid experiment metadata")
    checksum = data.pop("metadata_sha256", None)
    if checksum != _digest(_json(data).encode()):
        raise ValueError("Invalid experiment metadata checksum")
    if verify_outputs:
        if data.get("status") != "complete":
            raise ValueError("Experiment is incomplete")
        _verify_files(path.parent, data["outputs"])
    return data


def _now():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Batch:
    """One durable unit. Only numeric arrays and JSON cross the disk boundary."""

    size: int
    samples: dict = field(default_factory=dict)
    rows: list | None = None
    trace: dict | None = None
    diagnostics: Diagnostics | None = None
    reports: dict = field(default_factory=dict)

    def pack(self):
        info = {
            "size": self.size,
            "rows": self.rows,
            "reports": self.reports,
            "diagnostics": asdict(self.diagnostics) if self.diagnostics else None,
        }
        stream = io.BytesIO()
        # Preserve P field order and the full centered sums for pooled estimates.
        arrays = {"trace_" + k: v for k, v in (self.trace or {}).items()}
        np.savez(
            stream,
            info=json.dumps(info, allow_nan=False).encode(),
            **self.samples,
            **arrays,
        )
        return stream.getvalue()

    @classmethod
    def unpack(cls, payload):
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            info = json.loads(data["info"].item())
            d = info["diagnostics"]
            if d:
                d["estimates"] = {k: Estimate(**v) for k, v in d["estimates"].items()}
                info["diagnostics"] = Diagnostics(**d)
            trace = {k[6:]: data[k] for k in data if k.startswith("trace_")}
            samples = {k: data[k] for k in data if k in ("direct", "indirect")}
            return cls(**info, trace=trace or None, samples=samples)


class Experiment:
    """The journal commits an entire batch or both estimates of one AC1 row."""

    def __init__(self, prefix, spec, pool, resume):
        self.prefix = prefix
        self.manifest = Path(f"{prefix}_metadata.json")
        self.journal = Path(f"{prefix}_checkpoint.sqlite3")
        self.files = {}
        self.complete = False
        key = _digest(_json(spec).encode())
        if resume:
            if not self.manifest.is_file():
                raise ValueError("No experiment metadata for this output stem")
            self.meta = load_metadata(self.manifest)
            if self.meta["experiment_id"] != key or _json(
                self.meta["specification"]
            ) != _json(spec):
                raise ValueError(
                    "Resume conflicts with the original inputs, settings or software"
                )
            if self.meta["status"] == "complete":
                self.verify(self.meta["outputs"])
                self.complete = True
                return
            if not self.journal.is_file():
                raise ValueError("Missing recovery checkpoint")
        else:
            self.meta = {
                "experiment_id": key,
                "run_id": uuid4().hex,
                "specification": spec,
                "started_utc": _now(),
                "attempts": [],
            }
        self.meta["attempts"].append(
            {
                "started_utc": _now(),
                "workers": pool.workers,
                "backend": pool.backend,
                "resume": resume,
                "git_commit": _revision(),
            }
        )
        self.meta["status"] = "running"

    def write(self):
        checksum = _digest(_json(self.meta).encode())
        write_json(self.manifest, {**self.meta, "metadata_sha256": checksum})

    def verify(self, files):
        _verify_files(self.prefix.parent, files)
        self.files.update(files)

    def record(self, paths):
        if isinstance(paths, Path):
            paths = [paths]
        hashes = {p.name: _hash_file(p) for p in paths}
        self.files.update(hashes)
        return hashes

    def open(self, resume):
        if not resume and self.journal.exists():
            raise ValueError(
                "Unfinished checkpoint exists. Resume it or choose another output stem"
            )
        self.db = sqlite3.connect(self.journal, timeout=1)
        self.db.execute("PRAGMA locking_mode=EXCLUSIVE")
        with self.db:
            self.db.execute("BEGIN EXCLUSIVE")
            if not resume:
                self.db.execute("CREATE TABLE experiment (run_id TEXT)")
                self.db.execute(
                    "CREATE TABLE units (stage TEXT, idx INTEGER, payload BLOB, sha TEXT, PRIMARY KEY(stage,idx))"
                )
                self.db.execute(
                    "INSERT INTO experiment VALUES (?)", (self.meta["run_id"],)
                )
            if self.db.execute("SELECT run_id FROM experiment").fetchall() != [
                (self.meta["run_id"],)
            ]:
                raise ValueError("Checkpoint does not belong to this experiment")
        self.write()

    def restore(self, stage):
        rows = self.db.execute(
            "SELECT idx,payload,sha FROM units WHERE stage=? ORDER BY idx", (stage,)
        )
        for expected, (idx, payload, sha) in enumerate(rows):
            if expected != idx or self.checksum(stage, idx, payload) != sha:
                raise ValueError(f"Corrupt {stage} checkpoint at unit {expected}")
            batch = Batch.unpack(payload)
            self.verify(batch.reports)
            yield batch

    def checksum(self, stage, idx, payload):
        digest = hashlib.sha256(f"{self.meta['run_id']}:{stage}:{idx}:".encode())
        digest.update(payload)
        return digest.hexdigest()

    def commit(self, stage, idx, batch):
        payload = batch.pack()
        with self.db:
            self.db.execute(
                "INSERT INTO units VALUES (?,?,?,?)",
                (stage, idx, payload, self.checksum(stage, idx, payload)),
            )

    def finish(self, status):
        self.meta.update(
            status=status,
            updated_utc=_now(),
            units=dict(
                self.db.execute("SELECT stage,count(*) FROM units GROUP BY stage")
            ),
        )
        if status == "complete":
            self.meta["outputs"] = self.files
        self.write()


@contextmanager
def experiment(prefix, spec, pool, resume):
    run = Experiment(prefix, spec, pool, resume)
    if run.complete:
        yield run
        return
    try:
        run.open(resume)
        try:
            yield run
        except BaseException:
            run.finish("interrupted")
            raise
        run.finish("complete")
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"Cannot access checkpoint {run.journal.name}: {exc}") from exc
    finally:
        if hasattr(run, "db"):
            run.db.close()
    # The checksummed final outputs now supersede the temporary journal.
    run.journal.unlink(missing_ok=True)
