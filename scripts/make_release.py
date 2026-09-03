#!/usr/bin/env python3
"""Build a fresh-history anonymous source tree from the checked-out artifact.

The command copies reviewed source and protocol files only.  By default it
creates a code-only release and never copies the checkout's ``.git`` directory,
caches, logs, checkpoints, dataset payloads, or tuning output.  Use
``--include-data`` only after every dataset license and redistribution decision
is recorded in ``dataset/PROVENANCE.md``; unresolved markers make that option
fail closed.
The destination must not already exist, which makes accidental overwrites
explicit and recoverable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SAFE_FILES = (
    ".gitattributes", ".gitignore", "LICENSE", "README.md", "requirements.txt",
    "requirements-lock.txt", "environment.yml", "train.py",
)
SAFE_DIRS = ("src", "models", "configs", "docs", "scripts", "protocol")
# Dataset metadata remains useful in a code-only release: it explains why the
# payload is absent and preserves the byte-level manifest without asserting a
# redistribution right.  The README is replaced below when payloads are
# omitted; provenance/checksum metadata is always copied verbatim.
OPTIONAL_READMES = ("results/README.md", "artifacts/README.md")
DATASET_METADATA = ("dataset/PROVENANCE.md", "dataset/checksums.sha256")
UNRESOLVED_PROVENANCE_RE = re.compile(
    r"(?i)\b(?:PENDING|UNKNOWN|TODO|TBD|UNVERIFIED|NOT\s+VERIFIED)\b"
    r"|未(?:确认|核实)"
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def copy_file(source: Path, destination: Path, copied: list[dict[str, str]]) -> None:
    if not source.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    copied.append({"path": source.relative_to(ROOT).as_posix(), "sha256": digest(source)})


def copy_tree(source: Path, destination: Path, copied: list[dict[str, str]]) -> None:
    if not source.is_dir():
        return
    for item in sorted(source.rglob("*")):
        relative = item.relative_to(ROOT)
        if item.is_dir():
            continue
        if any(part in {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "entropy", "tuning_runs"} for part in relative.parts):
            continue
        if item.suffix.lower() in {".pyc", ".pyo", ".log", ".pt", ".pth", ".ckpt", ".npy", ".npz", ".pkl", ".zip", ".tar", ".gz"}:
            continue
        copy_file(item, destination / relative, copied)


def require_verified_dataset_provenance() -> None:
    """Refuse a data-inclusive release until provenance is explicitly complete.

    A code-only release is useful even while dataset redistribution is being
    reviewed.  Including payloads, however, is an external licensing decision
    that cannot be inferred from a paper citation or a local checksum.  Keep
    this gate deliberately fail-closed: the provenance record must be updated
    and its unresolved markers removed before ``--include-data`` can copy any
    dataset bytes.
    """
    provenance = ROOT / "dataset" / "PROVENANCE.md"
    if not provenance.is_file():
        raise ValueError(
            "dataset/PROVENANCE.md is required before --include-data; "
            "use the default code-only release while provenance is collected"
        )
    try:
        text = provenance.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ValueError(
            f"cannot read dataset/PROVENANCE.md before --include-data: {error}"
        ) from error

    unresolved = [
        line_number
        for line_number, line in enumerate(text.splitlines(), start=1)
        if UNRESOLVED_PROVENANCE_RE.search(line)
    ]
    if unresolved:
        locations = ", ".join(str(number) for number in unresolved[:8])
        if len(unresolved) > 8:
            locations += ", ..."
        raise ValueError(
            "dataset/PROVENANCE.md still contains unresolved provenance "
            f"markers (lines {locations}); complete and verify the source URL, "
            "version, retrieval date, license, redistribution permission, "
            "upstream checksum, and preprocessor first. Use code-only mode "
            "without --include-data until that review is complete."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new destination directory")
    parser.add_argument(
        "--include-data",
        action="store_true",
        help="copy dataset payloads only after PROVENANCE.md is complete",
    )
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        parser.error(f"destination already exists; choose a new path: {output}")
    try:
        output.relative_to(ROOT)
    except ValueError:
        # A sibling directory is recommended, but an in-repository staging
        # directory is also safe because the source tree is copied explicitly.
        try:
            output.relative_to(ROOT.parent)
        except ValueError:
            parser.error("destination must be inside the workspace parent")
    if args.include_data:
        try:
            require_verified_dataset_provenance()
        except ValueError as error:
            parser.error(str(error))
    copied: list[dict[str, str]] = []
    for name in SAFE_FILES:
        copy_file(ROOT / name, output / name, copied)
    for name in SAFE_DIRS:
        copy_tree(ROOT / name, output, copied)
    for name in OPTIONAL_READMES:
        copy_file(ROOT / name, output / name, copied)
    if args.include_data:
        copy_tree(ROOT / "dataset", output, copied)
    else:
        (output / "dataset").mkdir(parents=True, exist_ok=True)
        dataset_readme = output / "dataset" / "README.md"
        dataset_readme.write_text(
            "# Dataset Payloads Omitted\n\n"
            "This code-only release intentionally omits the processed dataset "
            "payloads. Before adding any payload, review the unresolved fields "
            "and redistribution decision in [PROVENANCE.md](PROVENANCE.md).\n\n"
            "The accompanying [checksums.sha256](checksums.sha256) file records "
            "the hashes of the source checkout's payloads; it proves byte "
            "integrity only and does not grant redistribution permission.\n\n"
            "After every dataset's source, version, retrieval date, license, "
            "redistribution permission, upstream checksum, and preprocessor are "
            "independently verified, update the provenance record and rerun "
            "`scripts/make_release.py --include-data`.\n",
            encoding="utf-8",
        )
        copied.append({
            "path": "dataset/README.md",
            "sha256": digest(dataset_readme),
        })
        # Keep provenance and the local checksum manifest even when payloads
        # are withheld.  They document the acquisition/license decision and
        # make a later data-inclusive release independently auditable.
        for name in DATASET_METADATA:
            copy_file(ROOT / name, output / name, copied)
    # Keep the release manifest itself machine-independent: no absolute source
    # or destination paths are recorded.
    release_manifest = {
        "schema_version": 1,
        "artifact_type": "anonymous_source_release",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_tree": "working tree (new history required)",
        "included_data": bool(args.include_data),
        "dataset_policy": (
            "payloads_included_after_provenance_gate"
            if args.include_data
            else "payloads_omitted_code_only"
        ),
        "file_count": len(copied),
        "files": sorted(copied, key=lambda item: item["path"]),
        "post_copy_checks": [
            "python -B scripts/release_check.py --root .",
            "python -B scripts/validate_artifact.py --skip-data",
        ],
    }
    (output / "RELEASE_MANIFEST.json").write_text(
        json.dumps(release_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Created {output} with {len(copied)} copied files")
    print("Run release_check.py in the destination, then initialize a fresh anonymous Git history.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
