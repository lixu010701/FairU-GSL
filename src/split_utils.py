"""Hash-checked fixed train/validation/test split artifacts.

The benchmark loaders reconstruct their historical split from a deterministic
seed.  For an archival run, however, the actual index arrays should be stored
and checked byte-for-byte.  This module is intentionally small and shared by
``scripts/export_splits.py`` and ``train.py`` so that the writer and consumer
use the same validation rules.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np


SPLIT_KEYS = ("idx_train", "idx_val", "idx_test")
SIDECAR_NAME = "splits.sha256"
SPLIT_SCHEMA_VERSION = 1
CANONICAL_LOADER_SPLIT_SEED = 20
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _checked_digest(value: object, label: str) -> str:
    """Validate and normalize a persisted lower-case SHA-256 digest."""
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{label} must be a lower-case SHA-256 digest")
    return value


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file's exact bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def array_digest(value: Any) -> str:
    """Hash dtype, shape, and C-order bytes of a NumPy-compatible array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def split_index_digest(
    train: Any, validation: Any, test: Any,
) -> str:
    """Hash the three split arrays with names, dtype, shape, and bytes.

    This digest is independent of the NPZ container/compression metadata and
    is therefore useful in cache fingerprints and run provenance.
    """
    payload = {
        key: array_digest(value)
        for key, value in zip(SPLIT_KEYS, (train, validation, test))
    }
    return manifest_digest(payload)


def manifest_digest(entries: Mapping[str, str]) -> str:
    """Digest a path->SHA mapping using the repository's canonical JSON form."""
    payload = json.dumps(dict(entries), sort_keys=True, separators=(",", ":"))
    return sha256_bytes(payload.encode("utf-8"))


def directory_manifest(root: Path) -> dict[str, Any]:
    """Hash all files below ``root`` with repository-relative names.

    The aggregate is compatible with ``train.py``'s dataset provenance hash.
    Symlinks are ignored rather than followed, which keeps an exported
    manifest independent of the host filesystem.
    """
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {root}")
    entries: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        entries[path.relative_to(root).as_posix()] = sha256_file(path)
    if not entries:
        raise FileNotFoundError(f"dataset directory contains no files: {root}")
    return {
        "sha256": manifest_digest(entries),
        "file_count": len(entries),
        "files": entries,
    }


def _sidecar_candidates(split_path: Path) -> tuple[Path, ...]:
    """Return accepted sidecar names in deterministic preference order."""
    candidates = (
        split_path.with_name(SIDECAR_NAME),
        split_path.with_suffix(split_path.suffix + ".sha256"),
        split_path.with_suffix(".sha256"),
    )
    result: list[Path] = []
    for candidate in candidates:
        if candidate not in result:
            result.append(candidate)
    return tuple(result)


def read_sidecar(split_path: Path, *, required: bool = True) -> tuple[str | None, Path | None]:
    """Read a standard ``sha256sum`` sidecar next to ``split_path``.

    Blank lines and comments are ignored.  A line may be either ``HASH`` or
    ``HASH  filename``; when multiple records are present the basename matching
    the split file is preferred.
    """
    split_path = split_path.resolve()
    sidecar = next((item for item in _sidecar_candidates(split_path) if item.is_file()), None)
    if sidecar is None:
        if required:
            names = ", ".join(item.name for item in _sidecar_candidates(split_path))
            raise ValueError(f"split hash sidecar is missing (expected one of: {names})")
        return None, None

    records: list[tuple[str, str | None]] = []
    try:
        lines = sidecar.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise ValueError(f"cannot read split hash sidecar {sidecar}: {error}") from error
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        digest = fields[0].lower()
        if not _SHA256_RE.fullmatch(digest):
            raise ValueError(f"invalid SHA-256 record in {sidecar}: {raw_line!r}")
        filename = fields[-1].lstrip("*") if len(fields) >= 2 else None
        records.append((digest, filename))
    if not records:
        raise ValueError(f"split hash sidecar is empty: {sidecar}")

    basename = split_path.name
    matching = [item for item in records if item[1] and Path(item[1]).name == basename]
    if len(matching) == 1:
        return matching[0][0], sidecar
    if len(records) == 1:
        return records[0][0], sidecar
    raise ValueError(f"split hash sidecar has no unique record for {basename}: {sidecar}")


def verify_sidecar(split_path: Path, *, required: bool = True) -> tuple[str | None, Path | None]:
    """Verify the split file against its sidecar and return hash/path."""
    expected, sidecar = read_sidecar(split_path, required=required)
    observed = sha256_file(split_path)
    if expected is not None and observed != expected:
        raise ValueError(
            f"split file hash mismatch for {split_path.name}: "
            f"expected {expected}, observed {observed}"
        )
    return observed, sidecar


def _archive_scalar(
    archive: Any,
    key: str,
    *,
    required: bool,
    kind: str,
) -> Any | None:
    """Read a metadata scalar and turn malformed NPZ values into ValueError.

    ``np.load`` accepts arrays of any shape for an NPZ member.  Calling
    ``int()`` or ``str()`` on a one-element array happens to work on some
    NumPy versions but is deprecated (and can silently accept the wrong
    payload).  Metadata written by :mod:`scripts.export_splits` is always a
    zero-dimensional scalar, so enforce that representation at the boundary.
    """
    if key not in archive.files:
        if required:
            raise ValueError(f"fixed split archive lacks required {key} metadata")
        return None
    raw = archive[key]
    if not isinstance(raw, np.ndarray) or raw.ndim != 0:
        shape = getattr(raw, "shape", None)
        raise ValueError(
            f"fixed split metadata {key} must be a scalar {kind}; got shape {shape}"
        )
    try:
        value = raw.item()
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(
            f"fixed split metadata {key} must be a scalar {kind}"
        ) from error
    return value


def _archive_integer(
    archive: Any,
    key: str,
    *,
    required: bool,
) -> int | None:
    """Read a strict integer metadata scalar from an NPZ archive."""
    value = _archive_scalar(archive, key, required=required, kind="integer")
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(
            f"fixed split metadata {key} must be an integer scalar; "
            f"got {type(value).__name__}"
        )
    return int(value)


def _archive_string(
    archive: Any,
    key: str,
    *,
    required: bool,
) -> str | None:
    """Read a non-empty UTF-8 string metadata scalar from an NPZ archive."""
    value = _archive_scalar(archive, key, required=required, kind="string")
    if value is None:
        return None
    if isinstance(value, (bytes, np.bytes_)):
        try:
            value = bytes(value).decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(
                f"fixed split metadata {key} must be valid UTF-8 text"
            ) from error
    if not isinstance(value, (str, np.str_)):
        raise ValueError(
            f"fixed split metadata {key} must be a string scalar; "
            f"got {type(value).__name__}"
        )
    value = str(value)
    if not value.strip():
        raise ValueError(f"fixed split metadata {key} must not be empty")
    return value


def _require_integer_array(value: Any, key: str, n_nodes: int) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{key} must be a one-dimensional index array")
    if array.dtype.kind not in "iu":
        raise ValueError(f"{key} must use an integer dtype, got {array.dtype}")
    result = np.asarray(array, dtype=np.int64)
    if result.size and (result < 0).any() or result.size and (result >= n_nodes).any():
        raise ValueError(f"{key} contains an index outside [0, {n_nodes})")
    if np.unique(result).size != result.size:
        raise ValueError(f"{key} contains duplicate indices")
    return result


def load_fixed_split(
    path: str | Path,
    *,
    dataset: str,
    n_nodes: int,
    labels: Any | None = None,
    sensitive: Any | None = None,
    expected_dataset_sha256: str | None = None,
    require_hash: bool = True,
    require_metadata: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load and validate a saved split artifact.

    The returned arrays are sorted only if the artifact itself was sorted; the
    order is preserved because some historical loaders concatenate classes in
    a particular order.  Cross-split overlap, bounds, optional dataset/label
    fingerprints, and the sidecar digest are checked here.
    """
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("dataset must be a non-empty string")
    if isinstance(n_nodes, (bool, np.bool_)) or not isinstance(
        n_nodes, (int, np.integer)
    ) or int(n_nodes) < 1:
        raise ValueError("n_nodes must be a positive integer")
    n_nodes = int(n_nodes)
    split_path = Path(path).resolve()
    if not split_path.is_file():
        raise FileNotFoundError(f"fixed split file not found: {split_path}")
    file_digest, sidecar = verify_sidecar(split_path, required=require_hash)
    try:
        archive = np.load(split_path, allow_pickle=False)
    except (EOFError, OSError, ValueError) as error:
        raise ValueError(f"cannot open fixed split archive {split_path}: {error}") from error
    if not isinstance(archive, np.lib.npyio.NpzFile):
        # A file with an ``.npz`` suffix can still contain a plain ``.npy``
        # payload.  Treat that as a malformed split artifact rather than
        # leaking an AttributeError from the array object below.
        try:
            archive.close()
        except AttributeError:
            pass
        raise ValueError("fixed split file must be an NPZ archive")
    try:
        missing = [key for key in SPLIT_KEYS if key not in archive.files]
        if missing:
            raise ValueError(
                f"fixed split archive is missing required array(s): {', '.join(missing)}"
            )
        arrays = tuple(
            _require_integer_array(archive[key], key, n_nodes) for key in SPLIT_KEYS
        )
        train, validation, test = arrays
        locations: dict[int, str] = {}
        for key, values in zip(SPLIT_KEYS, arrays):
            for index in values.tolist():
                previous = locations.setdefault(int(index), key)
                if previous != key:
                    raise ValueError(
                        f"fixed split arrays overlap at node {index}: {previous} and {key}"
                    )

        # The exporter writes these as zero-dimensional members.  Enforce the
        # same representation at the boundary so malformed arrays or values
        # produce a useful ValueError instead of NumPy conversion warnings.
        metadata: dict[str, Any] = {
            "schema_version": _archive_integer(
                archive,
                "split_schema_version",
                required=require_metadata,
            ),
            "dataset": _archive_string(
                archive,
                "dataset",
                required=require_metadata,
            ),
            "n_nodes": _archive_integer(
                archive,
                "n_nodes",
                required=require_metadata,
            ),
            "loader_split_seed": _archive_integer(
                archive,
                "loader_split_seed",
                required=require_metadata,
            ),
            "dataset_manifest_sha256": _archive_string(
                archive,
                "dataset_manifest_sha256",
                required=False,
            ),
            "labels_sha256": _archive_string(
                archive,
                "labels_sha256",
                required=False,
            ),
            "sensitive_sha256": _archive_string(
                archive,
                "sensitive_sha256",
                required=False,
            ),
        }
        if (
            metadata["schema_version"] is not None
            and metadata["schema_version"] != SPLIT_SCHEMA_VERSION
        ):
            raise ValueError(
                "unsupported fixed split schema_version "
                f"{metadata['schema_version']}; expected {SPLIT_SCHEMA_VERSION}"
            )
    finally:
        archive.close()

    if metadata["dataset"] is None:
        if require_metadata:
            raise ValueError("fixed split archive lacks required dataset metadata")
    elif str(metadata["dataset"]).strip().lower() != str(dataset).strip().lower():
        raise ValueError(
            f"fixed split dataset mismatch: archive={metadata['dataset']!r}, requested={dataset!r}"
        )

    if metadata["n_nodes"] is None:
        if require_metadata:
            raise ValueError("fixed split archive lacks required n_nodes metadata")
    elif metadata["n_nodes"] < 1:
        raise ValueError(
            f"fixed split metadata n_nodes must be positive; got {metadata['n_nodes']}"
        )
    elif metadata["n_nodes"] != n_nodes:
        raise ValueError(
            f"fixed split node-count mismatch: archive={metadata['n_nodes']}, requested={n_nodes}"
        )

    if metadata["loader_split_seed"] is not None:
        if metadata["loader_split_seed"] < 0:
            raise ValueError(
                "fixed split metadata loader_split_seed must be non-negative; "
                f"got {metadata['loader_split_seed']}"
            )
        if (
            require_metadata
            and metadata["loader_split_seed"] != CANONICAL_LOADER_SPLIT_SEED
        ):
            raise ValueError(
                "fixed split loader_split_seed mismatch: "
                f"archive={metadata['loader_split_seed']}, "
                f"current protocol={CANONICAL_LOADER_SPLIT_SEED}"
            )

    # Validate persisted hashes even when the caller does not currently have
    # the corresponding dataset arrays.  This keeps malformed provenance from
    # surviving a permissive/legacy load and gives a field-specific diagnostic.
    for key in (
        "dataset_manifest_sha256",
        "labels_sha256",
        "sensitive_sha256",
    ):
        if metadata[key] is not None:
            metadata[key] = _checked_digest(metadata[key], key)

    if expected_dataset_sha256 is not None:
        expected_dataset_sha256 = _checked_digest(
            expected_dataset_sha256, "expected_dataset_sha256"
        )
        recorded_dataset_hash = metadata["dataset_manifest_sha256"]
        if recorded_dataset_hash is None:
            if require_metadata:
                raise ValueError("fixed split archive lacks dataset_manifest_sha256 metadata")
        else:
            recorded_dataset_hash = _checked_digest(
                str(recorded_dataset_hash), "dataset_manifest_sha256"
            )
        if recorded_dataset_hash is not None and recorded_dataset_hash != expected_dataset_sha256:
            raise ValueError(
                "fixed split was generated from different dataset bytes: "
                f"archive={recorded_dataset_hash}, current={expected_dataset_sha256}"
            )

    if labels is not None:
        recorded = metadata["labels_sha256"]
        if recorded is not None:
            recorded = _checked_digest(str(recorded), "labels_sha256")
        if recorded is not None and recorded != array_digest(labels):
            raise ValueError("fixed split label fingerprint does not match the loaded dataset")
        if require_metadata and recorded is None:
            raise ValueError("fixed split archive lacks labels_sha256 metadata")
    if sensitive is not None:
        recorded = metadata["sensitive_sha256"]
        if recorded is not None:
            recorded = _checked_digest(str(recorded), "sensitive_sha256")
        if recorded is not None and recorded != array_digest(sensitive):
            raise ValueError("fixed split sensitive-attribute fingerprint does not match the loaded dataset")
        if require_metadata and recorded is None:
            raise ValueError("fixed split archive lacks sensitive_sha256 metadata")

    metadata.update({
        "path": split_path.as_posix(),
        "sha256": file_digest,
        "sidecar": sidecar.as_posix() if sidecar is not None else None,
        "counts": {"train": int(train.size), "validation": int(validation.size), "test": int(test.size)},
        "index_digest": split_index_digest(train, validation, test),
        "overlap_checked": True,
    })
    return train, validation, test, metadata


def write_sidecar(split_path: str | Path, *, comments: Mapping[str, Any] | None = None) -> Path:
    """Write a portable ``sha256sum`` sidecar and return its path."""
    path = Path(split_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    sidecar = path.with_name(SIDECAR_NAME)
    lines = ["# FairU-GSL fixed split artifact", f"# file={path.name}"]
    if comments:
        for key in sorted(comments):
            value = str(comments[key]).replace("\n", " ")
            lines.append(f"# {key}={value}")
    lines.append(f"{sha256_file(path)}  {path.name}")
    sidecar.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sidecar


__all__ = [
    "SPLIT_KEYS",
    "SIDECAR_NAME",
    "SPLIT_SCHEMA_VERSION",
    "CANONICAL_LOADER_SPLIT_SEED",
    "array_digest",
    "split_index_digest",
    "directory_manifest",
    "load_fixed_split",
    "manifest_digest",
    "read_sidecar",
    "sha256_file",
    "verify_sidecar",
    "write_sidecar",
]
